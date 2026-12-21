"""Compare single-template models against direct transfer and GB.RNA on identical IDs."""

import argparse
from pathlib import Path
import numpy as np
from .benchmark import CANON, relaxed, read, save, digest
from rna_jepa.metrics import metrics


def transfer(pairs, seq):
    # The last channel indicates membership in the highest-identity alignment.
    exact = [(int(i), int(j)) for i, j, *_, flag in pairs if flag == 1]
    assert all(0 <= i < j < len(seq) and j - i >= 4 for i, j in exact)
    assert len(set(k for p in exact for k in p)) == 2 * len(exact)
    return exact, [(i, j) for i, j in exact if seq[i] + seq[j] in CANON]


def compare(root):
    manifest = read(root / "splits.json")
    raw = root / "raw"

    def rows(split):
        data = read(raw / f"{split}.json")
        assert digest(data) == manifest[split]["sha"]
        return sorted(data, key=lambda r: len(r["s"]))

    test = rows("test")
    tm = np.load(raw / "test.templates.npz")
    assert str(tm["split"]) == digest(test) and str(tm["library"]) == digest(
        rows("train")
    )
    assert len(test) == 1305 and sum(tm["sizes"]) == len(tm["pairs"])
    pieces = np.split(tm["pairs"], np.cumsum(tm["sizes"])[:-1])
    values = []
    for r, a in zip(test, pieces, strict=True):
        exact, flex = transfer(a, r["s"])
        values.append([metrics(exact, r["p"])[0], relaxed(flex, r["p"])])
    folder = root / "context/single"
    report = read(folder / "metrics.json")
    lock = digest(read(folder / "selection.json"))

    def score(path, expected, ref=False):
        data = read(path)
        if not ref:
            assert data["lock"] == lock
            data = data["pred"]
        assert set(data) == {r["id"] for r in test}
        scores = np.array(
            [
                [
                    metrics(data[r["id"]]["pairs"], r["p"])[0],
                    relaxed(data[r["id"]]["official_pairs"], r["p"]),
                ]
                for r in test
            ]
        )
        np.testing.assert_allclose(
            scores.mean(0),
            [expected["full_exact"][0], expected["full_flexible"]],
            rtol=0,
            atol=1e-12,
        )
        return scores

    systems = {
        "transfer": np.array(values),
        "gb_rna": score(
            root / "reference_test.predictions.json", report["reference"], True
        ),
    }
    for arm in "BC":
        names = [str(seed) + arm for seed in (17, 42, 73)]
        systems[arm] = np.mean(
            [
                score(folder / (n + ".predictions.json"), report["runs"][n])
                for n in names
            ],
            axis=0,
        )
    result = dict(
        n=len(test), test_sha=manifest["test"]["sha"], seeds=[17, 42, 73], metrics={}
    )
    for j, key in enumerate(("exact", "flexible")):
        scores = {}
        for name, x in systems.items():
            d = (systems["C"][:, j] - x[:, j]) * 100
            boot = np.random.default_rng(42).choice(d, size=(2000, len(d))).mean(1)
            scores[name] = dict(
                f1=float(x[:, j].mean()),
                gain_points=float(d.mean()),
                ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
            )
        np.testing.assert_allclose(
            scores["B"]["ci95"],
            report["calibrated"][key]["conditional_CI"],
            rtol=0,
            atol=1e-10,
        )
        result["metrics"][key] = scores
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("strong"))
    root = parser.parse_args().root
    result = compare(root)
    save(root / "context/baselines.json", result)
    print(result["metrics"])
