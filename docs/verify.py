"""Check published tables and render the paired-difference plot without ML dependencies."""

import json
import math
import re
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "evidence" / (name + ".json")).read_text())


def number(x):
    return f"{x:+.2f}".replace("-", "−")


def check():
    rows = []
    doc = (ROOT / "README.md").read_text()
    for link in re.findall(r"\]\(([^)]+)\)", doc):
        if not link.startswith(("https://", "#")):
            assert (ROOT / link).exists(), link
    splits = read("splits")
    assert [splits[k]["n"] for k in ("train", "validation", "test")] == [
        10814,
        1300,
        1305,
    ]
    records = read("selection")
    for seed in (17, 42, 73):
        b, c = [records[f"{seed}{arm}"] for arm in "BC"]
        for key in ("initial", "updates"):
            assert b[key] == c[key]
        for record in (b, c):
            assert set(record["thresholds"]) == {"full", "single", "none"}
    for mode, label in [("full", "Up to 12"), ("single", "One"), ("none", "None")]:
        data = read(mode)
        assert data["n"] == splits["test"]["n"]
        assert set(data["runs"]) == set(records)
        b, c = [[data["runs"][f"{seed}{arm}"] for seed in (17, 42, 73)] for arm in "BC"]
        gain = data["gain_points"]
        assert math.isclose(gain, 100 * (mean(c) - mean(b)), abs_tol=1e-10)
        line = next(
            line for line in doc.splitlines() if line.startswith("| [" + label + "]")
        )
        assert [v.strip() for v in line.split("|")[2:5]] == [
            f"{mean(b):.2%}",
            f"{mean(c):.2%}",
            number(gain),
        ]
        lo, hi = data["ci95"]
        if mode == "single":
            assert all(y > x for x, y in zip(b, c, strict=True))
            assert f"{number(lo)} to {number(hi)} points" in doc
        rows.append((label, gain, lo, hi))
    return rows


def chart(rows):
    def pos(x):
        return 390 + 208 * x

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900" role="img" aria-labelledby="title desc">',
        '<title id="title">Change in exact pair F1 with masked context prediction</title>',
        '<desc id="desc">The gain is near zero with full retrieval and largest with no templates. Error bars show paired 95% bootstrap intervals.</desc>',
        '<rect width="1600" height="900" rx="22" fill="#f4f7f3"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#153d3c">',
    ]

    def text(x, y, t, size, weight=400, color="#153d3c", anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{t}</text>'
        )

    text(75, 83, "RNA-JEPA    /    bpRNA-TS0     •     1,305 RNAs", 26, 700, "#006f65")
    text(72, 163, "How much does masked prediction help?", 59, 700)
    text(
        75, 221, "Exact pair F1 with JEPA minus supervised F1, in percentage points", 33
    )
    text(75, 320, "Templates", 29, 700)
    text(1518, 320, "Gain   [95% interval]", 28, 700, anchor="end")
    for j in range(5):
        x = pos(j)
        stroke = "#456664" if j == 0 else "#ccd8d5"
        svg.append(f'<path d="M{x} 343 V703" stroke="{stroke}" stroke-width="2"/>')
        text(x, 742, str(j), 28, anchor="middle")
    for i, (label, v, lo, hi) in enumerate(rows):
        y = 410 + 120 * i
        color = "#006f65" if i else "#465675"
        text(75, y + 9, label, 36, 700)
        svg.append(
            f'<path d="M{pos(lo)} {y} H{pos(hi)} M{pos(lo)} {y - 13}v26 M{pos(hi)} {y - 13}v26" stroke="{color}" stroke-width="6"/>'
        )
        svg.append(
            f'<circle cx="{pos(v)}" cy="{y}" r="13" fill="{color}" stroke="white" stroke-width="3"/>'
        )
        text(1518, y - 2, number(v), 37, 700, color, "end")
        text(1518, y + 37, f"[{number(lo)}, {number(hi)}]", 25, 400, color, "end")
    text(
        75,
        833,
        "Three matched seeds. Intervals resample molecules and hold the trained models fixed.",
        28,
    )
    return "\n".join(svg + ["</g></svg>", ""])


def baseline_chart():
    data = read("baselines")
    single = read("single")

    labels = {
        "transfer": "Direct template transfer",
        "gb_rna": "GB.RNA-1.6B checkpoint",
        "B": "Matched supervised model",
        "C": "RNA-JEPA (one template)",
    }
    docs = (ROOT / "README.md").read_text().splitlines()
    for name, label in labels.items():
        row = next(line for line in docs if line.startswith("| " + label + " |"))
        assert row.split("|")[2].strip() == f"{data[name]:.2%}"
    for arm in "BC":
        assert math.isclose(
            data[arm], mean(v for k, v in single["runs"].items() if k.endswith(arm))
        )
    assert any(
        f"{100 * (data['C'] - data['gb_rna']):.2f} points" in row for row in docs
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="850" viewBox="0 0 1600 850" role="img" aria-labelledby="title desc">',
        '<title id="title">Exact pair F1 on 1,305 TS0 molecules</title>',
        '<desc id="desc">Single-template RNA-JEPA scores 79.30%, compared with 78.80% for matched supervision, 75.76% for GB.RNA and 69.57% for direct transfer.</desc>',
        '<rect width="1600" height="850" rx="24" fill="#f4f7f3"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#153d3c">',
    ]

    def text(x, y, t, size, weight=400, color="#153d3c", anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{t}</text>'
        )

    text(75, 83, "RNA-JEPA    /    bpRNA-TS0     •     1,305 RNAs", 26, 700, "#006f65")
    text(72, 161, "How does RNA-JEPA compare?", 60, 700)
    text(
        75,
        219,
        "Exact pair F1   /   One template for retrieval models, none for GB.RNA",
        33,
    )

    def pos(v):
        return 570 + (v - 68) * 62

    for tick in range(68, 81, 2):
        x = pos(tick)
        svg.append(f'<path d="M{x} 295 V677" stroke="#ccd8d5" stroke-width="2"/>')
        text(x, 721, str(tick) + "%", 25, 400, "#526c68", "middle")
    for i, key in enumerate(("C", "B", "gb_rna", "transfer")):
        y = 344 + 96 * i
        v = data[key] * 100
        color = "#006f65" if not i else "#465675"
        text(75, y + 10, labels[key], 31, 700 if not i else 400, color)
        svg.append(f'<circle cx="{pos(v)}" cy="{y}" r="15" fill="{color}"/>')
        text(1520, y + 11, f"{v:.2f}%", 36, 700, color, "end")
    text(
        75,
        800,
        "The two matched models use the same alignment. Only RNA-JEPA adds masked training.",
        28,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    for filename, build in [
        ("baselines.svg", baseline_chart),
        ("effect-v2.svg", lambda: chart(check())),
    ]:
        out = ROOT / "docs" / filename
        result = build()
        if "--write" in sys.argv:
            out.write_text(result)
        assert out.read_text() == result, "Rebuild with python docs/verify.py --write"
    print("Verified exact F1, paired runs, three settings, baselines, links and plots.")
