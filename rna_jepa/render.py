"""Render only from locked outputs. No model inference."""

import sys
import json
import os
import math
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET
from playwright.sync_api import sync_playwright
from .data import read, digest
from .metrics import metrics


def collect(results):
    m = read(results / "metrics.json")
    rows = read("raw/test.json")
    assert digest(rows) == read("manifest.json")["splits"]["test"]["hash"]
    assert len(rows) == m["n"]
    selected = read(results / "selection.json")
    q = [
        r
        for r in rows
        if 70 <= len(r["s"]) <= 120 and any(j - i >= 30 for i, j in r["p"])
    ]
    q += sorted(
        [r for r in rows if r not in q], key=lambda r: (abs(len(r["s"]) - 95), r["id"])
    )
    gallery = [dict(id=r["id"], s=r["s"], R=dict(pairs=r["p"])) for r in q[:12]]
    for name in selected.get("runs", selected):
        data = read(results / (name + ".predictions.json"))
        assert data["selection"] == digest(selected)
        pred = data["pred"]
        assert len(pred) == len(rows)
        values = []
        for r in rows:
            p = pred[r["id"]]
            pairs = p["pairs"]
            assert all(0 <= i < j < len(r["s"]) and j - i >= 4 for i, j in pairs)
            assert len({i for pair in pairs for i in pair}) == 2 * len(pairs)
            scores = metrics(pairs, r["p"])
            assert list(scores) == p["metrics"]
            values.append(scores)
        for k, col in zip(("f1", "precision", "recall"), zip(*values)):
            assert math.isclose(mean(col), m["runs"][name][k], abs_tol=1e-12)
        if name.startswith("42"):
            for r in gallery:
                r[name[-1]] = pred[r["id"]]
    for t in m["percentage_points"]:
        for arm in "BC":
            assert math.isclose(
                t[arm],
                100 * m["runs"][str(t["seed"]) + arm]["f1"],
                abs_tol=1e-10,
                rel_tol=0,
            )
        assert math.isclose(t["delta"], t["C"] - t["B"], abs_tol=1e-10, rel_tol=0)
    for k, v in m["mean"].items():
        assert math.isclose(
            v, mean(t[k] for t in m["percentage_points"]), abs_tol=1e-12
        )
    return dict(metrics=m, gallery=gallery)


def figure(data, out):
    row = data["gallery"][0]
    m = data["metrics"]
    s = row["s"]
    teal, orange, purple, ink, muted = (
        "#00796e",
        "#bc481e",
        "#7050b5",
        "#142f31",
        "#536b6c",
    )
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900"><rect width="1600" height="900" fill="#f8f8f2"/>'
    ]

    def text(x, y, t, size=22, c=ink, font="DejaVu Sans", anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" fill="{c}" text-anchor="{anchor}">{t}</text>'
        )

    def path(d, c, w=2, dash="none"):
        parts.append(
            f'<path d="{d}" stroke="{c}" fill="none" stroke-width="{w}" stroke-dasharray="{dash}" stroke-linecap="round"/>'
        )

    text(
        70,
        56,
        "RNA-JEPA     /     bpRNA-spot-0     /     SEED 42"
        + ("     /     EXPLORATORY" if "scope" in m else ""),
        20,
        teal,
        "DejaVu Sans Mono",
    )
    text(66, 132, "Which bases pair?", 68, ink, "DejaVu Serif")
    text(1530, 68, row["id"], 23, ink, "DejaVu Sans Mono", "end")
    text(
        1530,
        112,
        f"{len(s)} nucleotides  ·  C with JEPA  ·  F1 {row['C']['metrics'][0] * 100:.2f}%",
        22,
        muted,
        "DejaVu Sans",
        "end",
    )
    pred = set(map(tuple, row["C"]["pairs"]))
    ref = set(map(tuple, row["R"]["pairs"]))

    def x(i):
        return 80 + 1440 * i / (len(s) - 1)

    for k, (pairs, c, dash, label) in enumerate(
        [
            (ref & pred, teal, "none", "Correct"),
            (pred - ref, orange, "9 6", "Extra"),
            (ref - pred, purple, "2 6", "Missed"),
        ]
    ):
        a = [70, 335, 570][k]
        path(f"M{a} 515h50", c, 4, dash)
        text(a + 65, 522, f"{label} · {len(pairs)}", 21, c)
        for i, j in sorted(pairs):
            w = x(j) - x(i)
            path(f"M{x(i)} 409 A{w / 2} {w * 0.154 + 3} 0 0 1 {x(j)} 409", c, 2.4, dash)
    for i, base in enumerate(s):
        text(x(i), 434, base, 18, ink, "DejaVu Sans Mono", "middle")
        if i == 0 or (i + 1) % 10 == 0:
            text(x(i), 463, i + 1, 15, muted, "DejaVu Sans Mono", "middle")
    path("M70 558H1530", "#bdcbc5")
    text(70, 615, "Exact pair F1", 35, ink, "DejaVu Serif")
    text(70, 653, f"Mean over {m['n']:,} test RNAs and three seeds", 22, muted)
    for k, (arm, label) in enumerate([("B", "B · Tuning"), ("C", "C · + JEPA")]):
        a = 70 + 320 * k
        text(a, 732, label, 24, muted)
        text(a, 812, f"{m['mean'][arm]:.2f}%", 58, teal if k else ink)
    text(820, 615, "C − B in percentage points", 32, ink, "DejaVu Serif")
    path("M1200 644V851", muted, 1.6, "4 5")
    text(1200, 878, "0", 18, muted, "DejaVu Sans", "middle")
    rows = m["percentage_points"] + [dict(seed="Mean", **m["mean"])]
    scale = 177 / max(0.01, max(abs(r["delta"]) for r in rows))
    for k, r in enumerate(rows):
        y = 669 + 54 * k
        value = r["delta"]
        c = teal if value >= 0 else orange
        text(822, y + 7, str(r["seed"]), 23)
        path(f"M1200 {y}h{scale * value}", c, 5)
        parts.append(
            f'<circle cx="{1200 + scale * value}" cy="{y}" fill="{c}" r="8" data-delta="{value}"/>'
        )
        text(1530, y + 7, f"{value:+.2f}", 24, c, "DejaVu Sans Mono", "end")
    svg = "".join(parts) + "</svg>"
    root = ET.fromstring(svg)
    assert [
        float(e.attrib["data-delta"]) for e in root if "data-delta" in e.attrib
    ] == [r["delta"] for r in rows]
    (out / "figure.svg").write_text(svg)


def inspect(data, out, results):
    from PIL import Image

    with sync_playwright() as pw:
        binaries = list(
            (Path.home() / ".cache/ms-playwright").glob(
                "chromium_headless_shell-*/*/chrome-headless-shell"
            )
        )
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROME")
            or (str(sorted(binaries)[-1]) if binaries else None)
        )
        page = browser.new_page(viewport={"width": 1600, "height": 900}, offline=True)
        page.goto((out / "figure.svg").resolve().as_uri())
        page.screenshot(path=out / "figure.png")
        assert Image.open(out / "figure.png").size == (1600, 900)
        errors = []
        for mobile, width, height in [(False, 1366, 950), (True, 390, 844)]:
            page = browser.new_page(
                viewport=dict(width=width, height=height),
                has_touch=mobile,
                is_mobile=mobile,
                offline=True,
            )
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto((out / "demo/index.html").resolve().as_uri())
            page.wait_for_selector("[data-i]")
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert page.locator("#gallery option").count() == 12
            page.screenshot(
                path=results / ("mobile.png" if mobile else "desktop.png"),
                full_page=True,
            )
            assert page.eval_on_selector_all(
                "[data-delta]", "els=>els.map(e=>+e.dataset.delta)"
            ) == [e["delta"] for e in data["metrics"]["percentage_points"]] + [
                data["metrics"]["mean"]["delta"]
            ]

            def activate(selector):
                item = page.locator(selector)
                item.tap() if mobile else item.click()

            if mobile:
                assert page.locator("#scroll").evaluate(
                    "el=>el.scrollWidth<=el.clientWidth"
                )
                activate("#fit")
                assert page.locator("#scroll").evaluate(
                    "el=>el.scrollWidth>el.clientWidth"
                )
            activate("[data-v=R]")
            row = data["gallery"][0]
            i, j = row["R"]["pairs"][1]
            base = page.locator(f'[data-i="{i}"]')
            base.tap() if mobile else base.hover()
            assert f"separation {j - i} nt" in page.inner_text("#status")
            assert (
                page.locator(f'#map [data-edge="{i},{j}"]').get_attribute("r") == "5.1"
            )
            assert (
                page.locator(f'#arcs [data-edge="{i},{j}"]').get_attribute(
                    "stroke-width"
                )
                == "3.8"
            )
            for v in "BC":
                activate("[data-v=" + v + "]")
                assert page.locator("#arcs .pair").count() == len(row[v]["pairs"])
                activate("#errors")
                expected = len(set(map(tuple, row[v]["pairs"] + row["R"]["pairs"])))
                assert page.locator("#map circle").count() == expected
                activate("#errors")
            activate("#replay")
            for k, r in enumerate(data["gallery"]):
                page.select_option("#gallery", str(k))
                assert page.locator("[data-i]").count() == len(r["s"])
                assert page.locator("#map circle").count() == len(r["C"]["pairs"])
                scores = page.locator(".score b").all_text_contents()
                assert scores == [
                    f"{x * 100:.2f}%"
                    for v in "BC"
                    for x in (
                        r[v]["metrics"][0],
                        data["metrics"]["runs"]["42" + v]["f1"],
                    )
                ]
            assert not errors, errors
        print("Verified offline desktop and mobile", browser.version)
        browser.close()


def main():
    followup = "--followup" in sys.argv
    out = Path("revision" if followup else ".")
    results = out if followup else Path("results")
    (out / "demo").mkdir(exist_ok=True)
    data = collect(results)
    template = Path(__file__).with_name("demo.html").read_text()
    if followup:
        template = template.replace(
            "bpRNA-spot-0 · TS0", "Exploratory · TS0 revisited"
        ).replace(
            "<footer>",
            "<footer>Both runs use centered features and stem averaging. C adds masked latent prediction. This follow-up reuses the original test set. ",
        )
    (out / "demo/index.html").write_text(
        template.replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))
    )
    figure(data, out)
    inspect(data, out, results)


if __name__ == "__main__":
    main()
