"""Compare the registered masked-context runs with the fixed supervised controls."""

import sys
import numpy as np
import torch
from .contextual import OUT, register
from .benchmark import ROOT, GRID, read, save, rows_for, summarize
from .network import Stem
from .store import Dataset
from .train import choose, setup, predict
from rna_jepa.data import sha, digest


def select_context():
    c = register()
    old = read(ROOT / "selection.json")
    runs = {}
    for seed in c["seeds"]:
        order = []
        for arm, folder in [("B", ROOT), ("C", OUT)]:
            name = f"{seed}{arm}"
            state = read(folder / (name + ".json"))
            hist = read(folder / (name + ".epochs.json"))
            assert state["protocol"] == sha(folder / "protocol.json")
            assert state["weights"] == sha(folder / (name + ".pt"))
            assert len(hist) == c["epochs"]
            assert choose(hist) == (
                state["validation"],
                -state["epoch"],
                state["threshold"],
            )
            assert max(zip(hist[state["epoch"] - 1]["flex"], GRID, strict=True)) == (
                state["flex"],
                state["flex_threshold"],
            )
            if arm == "B":
                assert state == old["runs"][name]
            order.append(
                (state["initial"], state["updates"], [e["order"] for e in hist])
            )
            runs[name] = state
        assert order[0] == order[1]
    valid = {
        a: float(np.mean([r["validation"] for r in runs.values() if r["arm"] == a]))
        for a in "BC"
    }
    flex = float(np.mean([r["flex"] for r in runs.values() if r["arm"] == "C"]))
    print("VL0", valid, flex, flush=True)
    # Independent reproductions retain all results, including negative differences.
    selection = dict(
        runs=runs, validation=valid, previous=digest(old), evaluator=sha(__file__)
    )
    path = OUT / "selection.json"
    if path.exists():
        assert read(path) == selection
    else:
        save(path, selection)
    return selection


def paired(deltas):
    x = np.stack(deltas) * 100
    bootstrap = (
        np.random.default_rng(42).choice(x.mean(0), size=(2000, x.shape[1])).mean(1)
    )
    return dict(
        per_seed_17_42_73=x.mean(1).tolist(),
        delta_points=float(x.mean()),
        conditional_CI=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
    )


def test():
    setup()
    selection = select_context()
    test_set = Dataset("test")
    data = {}
    summaries = {}
    for name, state in selection["runs"].items():
        control = name.endswith("B")
        folder = ROOT if control else OUT
        path = folder / (name + ".predictions.json")
        if not control and not path.exists():
            model = Stem().cuda().to(memory_format=torch.channels_last)
            model.load_state_dict(
                torch.load(folder / (name + ".pt"), weights_only=True)
            )
            probabilities = predict(model, test_set, register())
            scores, pred = summarize(
                test_set.rows,
                probabilities,
                state["threshold"],
                state["flex_threshold"],
                read("raw/test.json"),
            )
            save(path, dict(lock=digest(selection), summary=scores, pred=pred))
        d = read(path)
        assert d["lock"] == (selection["previous"] if control else digest(selection))
        summaries[name] = d["summary"]
        data[name] = np.array(
            [
                [d["pred"][r["id"]]["metrics"][0], d["pred"][r["id"]]["flex"]]
                for r in test_set.rows
            ]
        )
        np.testing.assert_allclose(
            data[name].mean(0),
            [summaries[name]["full_exact"][0], summaries[name]["full_flexible"]],
            rtol=0,
            atol=1e-12,
        )
    diff = [data[f"{s}C"] - data[f"{s}B"] for s in [17, 42, 73]]
    means = {
        a: {
            k: np.mean(
                [x[k] for n, x in summaries.items() if n.endswith(a)], axis=0
            ).tolist()
            for k in ("full_exact", "full_flexible", "short_exact")
        }
        for a in "BC"
    }
    report = dict(
        n=len(rows_for("test")),
        runs=summaries,
        means=means,
        reference=read(ROOT / "reference_test.json"),
        exact=paired([d[:, 0] for d in diff]),
        flexible=paired([d[:, 1] for d in diff]),
    )
    save(OUT / "metrics.json", report)
    print(means, report["exact"], report["flexible"])


if __name__ == "__main__":
    if sys.argv[1] == "select":
        select_context()
    elif sys.argv[1] == "test":
        test()
    else:
        raise ValueError(sys.argv[1])
