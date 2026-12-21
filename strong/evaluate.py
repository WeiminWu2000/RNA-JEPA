"""Select on validation. Do not inspect TS0 until all six checkpoints are locked."""

import sys
import numpy as np
import torch
from .benchmark import ROOT, GRID, read, save, summarize, rows_for
from .train import predict, setup, choose, config
from .store import Dataset
from .network import Stem
from rna_jepa.data import sha, digest
from rna_jepa.metrics import metrics


def select():
    c = config()
    runs = {}
    for seed in c["seeds"]:
        paired = []
        for arm in "BC":
            name = f"{seed}{arm}"
            state = read(ROOT / (name + ".json"))
            history = read(ROOT / (name + ".epochs.json"))
            assert state["protocol"] == sha(ROOT / "protocol.json")
            assert sha(ROOT / (name + ".pt")) == state["weights"]
            assert len(history) == c["epochs"]
            assert choose(history) == (
                state["validation"],
                -state["epoch"],
                state["threshold"],
            )
            assert max(zip(history[state["epoch"] - 1]["flex"], GRID)) == (
                state["flex"],
                state["flex_threshold"],
            )
            paired.append(
                (state["initial"], [e["order"] for e in history], state["updates"])
            )
            runs[name] = state
        assert paired[0] == paired[1]
    means = {
        a: np.mean([r["validation"] for r in runs.values() if r["arm"] == a])
        for a in "BC"
    }
    flexible = np.mean([r["flex"] for r in runs.values() if r["arm"] == "C"])
    ref = read(ROOT / "reference_validation.json")
    print("Validation", means, flexible, flush=True)
    # Independent reproductions retain all results, including negative differences.
    lock = dict(
        runs=runs,
        reference=ref,
        evaluator=sha(__file__),
        reference_code=sha(ROOT / "reference.py"),
    )
    if (ROOT / "selection.json").exists():
        assert read(ROOT / "selection.json") == lock
    else:
        save(ROOT / "selection.json", lock)
    return lock


def aggregate(locked):
    rows = rows_for("test")
    short = read("raw/test.json")
    output = {}
    raw = {}
    for name in locked["runs"]:
        d = read(ROOT / (name + ".predictions.json"))
        assert d["lock"] == digest(locked)
        p = d["pred"]
        assert len(p) == len(rows)
        for r in rows:
            a = p[r["id"]]
            assert list(metrics(a["pairs"], r["p"])) == a["metrics"]
            assert len({k for pair in a["pairs"] for k in pair}) == 2 * len(a["pairs"])
        output[name] = d["summary"]
        raw[name] = np.array([p[r["id"]]["metrics"][0] for r in rows])
    deltas = (
        np.stack([raw[f"{seed}C"] - raw[f"{seed}B"] for seed in (17, 42, 73)]) * 100
    )
    rng = np.random.default_rng(42)
    boot = rng.choice(deltas.mean(0), size=(2000, len(rows))).mean(1)
    mean = {
        a: {
            k: np.mean(
                [x[k] for name, x in output.items() if name.endswith(a)], axis=0
            ).tolist()
            for k in ("full_exact", "short_exact", "full_flexible")
        }
        for a in "BC"
    }
    report = dict(
        n=len(rows),
        short_n=len(short),
        runs=output,
        means=mean,
        reference=read(ROOT / "reference_test.json"),
        delta_points=deltas.mean().item(),
        per_seed_17_42_73=deltas.mean(1).tolist(),
        conditional_CI=np.quantile(boot, [0.025, 0.975]).tolist(),
    )
    save(ROOT / "metrics.json", report)
    return report


def evaluate():
    setup()
    locked = select()
    if (ROOT / "metrics.json").exists():
        return read(ROOT / "metrics.json")
    c = config()
    test = Dataset("test")
    for name, state in locked["runs"].items():
        path = ROOT / (name + ".predictions.json")
        if path.exists():
            assert read(path)["lock"] == digest(locked)
            continue
        model = Stem().cuda().to(memory_format=torch.channels_last)
        model.load_state_dict(torch.load(ROOT / (name + ".pt"), weights_only=True))
        probs = predict(model, test, c)
        m, p = summarize(
            test.rows,
            probs,
            state["threshold"],
            state["flex_threshold"],
            read("raw/test.json"),
        )
        save(path, dict(lock=digest(locked), summary=m, pred=p))
    return aggregate(locked)


if __name__ == "__main__":
    if sys.argv[1] == "select":
        select()
    elif sys.argv[1] == "test":
        print(evaluate())
    else:
        raise ValueError(sys.argv[1])
