"""Rescore every saved test prediction with the pinned upstream F1 code."""

import sys
import numpy as np
from .benchmark import ROOT, read, rows_for
from .raw.rna_ss_utils import ss_f1
from .evaluate import select


def matrix(pairs, n):
    x = np.zeros((n, n), dtype=np.uint8)
    for i, j in pairs:
        assert 0 <= i < j < n
        x[i, j] = x[j, i] = 1
    return x


def main():
    if "ablation" in sys.argv:
        from .ablation import DEST

        folder = DEST
        lock = read(DEST / "selection.json")
    elif "context" in sys.argv:
        from .context_score import OUT, select_context

        lock = select_context()
        folder = OUT
    else:
        lock = select()
        folder = ROOT
    rows = rows_for("test")
    m = read(folder / "metrics.json")
    for name in [*lock["runs"], "reference_test"]:
        data = read(
            (
                folder
                if name.endswith("C") or ("ablation" in sys.argv and name.endswith("B"))
                else ROOT
            )
            / (name + ".predictions.json")
        )
        pred = data.get("pred", data)
        score = m["runs"].get(name, m["reference"])
        assert set(pred) == {r["id"] for r in rows}
        values = []
        for row in rows:
            n = len(row["s"])
            ref = matrix(row["p"], n)
            v = pred[row["id"]]
            strict, flex = [matrix(v[k], n) for k in ("pairs", "official_pairs")]
            for x in (strict, flex):
                assert x.sum(0).max() <= 1
                i, j = np.where(x)
                assert (np.abs(i - j) >= 4).all()
            exact = (
                2 * (strict & ref).sum() / (strict.sum() + ref.sum())
                if strict.any() or ref.any()
                else 1
            )
            relaxed = ss_f1(ref, flex)
            assert (
                abs(exact - v["metrics"][0]) < 1e-12
                and abs(relaxed - v["flex"]) < 1e-12
            )
            values.append([exact, relaxed])
        result = np.mean(values, axis=0)
        np.testing.assert_allclose(
            result, [score["full_exact"][0], score["full_flexible"]], atol=1e-12, rtol=0
        )
        print(name, len(rows), result, flush=True)


if __name__ == "__main__":
    main()
