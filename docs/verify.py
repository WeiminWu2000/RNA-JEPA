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
    docs = [(ROOT / p).read_text() for p in ("README.md", "blog.md")]
    for doc in docs:
        for link in re.findall(r"\]\(([^)]+)\)", doc):
            if not link.startswith("https://"):
                assert (ROOT / link).is_file(), link
    for mode, label in [("full", "Up to 12"), ("single", "One"), ("none", "None")]:
        m = read(mode)
        assert m["n"] == read("splits")["test"]["n"] == 1305
        stats = m.get("calibrated", m)
        scores = []
        for index, metric in enumerate(("exact", "flexible")):
            values = {}
            for arm in "BC":
                v = [
                    m["runs"][str(seed) + arm]["full_" + metric]
                    for seed in (17, 42, 73)
                ]
                values[arm] = [100 * (x[0] if index == 0 else x) for x in v]
                target = stats["means"][arm]
                if mode == "full":
                    target = [target["full_exact"][0], target["full_flexible"]]
                assert math.isclose(
                    mean(values[arm]), 100 * target[index], abs_tol=1e-10
                )
                scores.append(f"{mean(values[arm]):.2f}%")
            diff = [c - b for b, c in zip(values["B"], values["C"], strict=True)]
            for a, b in zip(diff, stats[metric]["per_seed_17_42_73"], strict=True):
                assert math.isclose(a, b, abs_tol=1e-10)
            assert math.isclose(
                mean(diff), stats[metric]["delta_points"], abs_tol=1e-10
            )
        d = stats["exact"]
        x = d["delta_points"]
        lo, hi = d["conditional_CI"]
        for i, doc in enumerate(docs):
            table_row = next(
                line
                for line in doc.splitlines()
                if line.startswith("|") and label in line
            )
            assert all(t in table_row for t in scores[:2] + [number(x)]), table_row
            if i == 0:
                assert all(
                    t in table_row for t in scores[2:] + [number(lo), number(hi)]
                )
        rows.append((label, x, lo, hi))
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
        text(75, y + 43, "Primary" if i == 0 else "Exploratory", 23, 400, "#536965")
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


if __name__ == "__main__":
    out = ROOT / "docs/effect.svg"
    if "--write" in sys.argv:
        out.touch()
    result = chart(check())
    if "--write" in sys.argv:
        out.write_text(result)
    assert out.read_text() == result, "Rebuild with python docs/verify.py --write"
    print(
        "Verified three paired comparisons, both metrics, article tables, links and SVG."
    )
