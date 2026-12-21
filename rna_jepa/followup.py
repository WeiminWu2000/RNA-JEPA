"""Validate frozen choices, then evaluate a single exploratory comparison."""

from pathlib import Path
import sys
import numpy as np
import torch
import yaml
from .data import digest, sha, save, read
from .metrics import decode, metrics
from .train import predictions, best
from .revise import Revised, ROOT
from .store import Store


def select():
    c = yaml.safe_load(Path("protocol.yaml").read_text())
    lock = read(ROOT / "lock.json")
    assert (
        sha("protocol.yaml") == lock["base"] and sha(ROOT / "plan.yaml") == lock["plan"]
    )
    assert sha(Path(__file__).with_name("revise.py")) == lock["implementation"]
    assert c["manifest"] == read("manifest.json")
    assert all(sha("rna_jepa/" + k) == v for k, v in c["code"].items())
    rows = {}
    gains = []
    for seed in c["seeds"]:
        control = read(f"results/{seed}B.json")
        orders = [e["order"] for e in read(f"results/{seed}B.epochs.json")]
        for arm in "BC":
            name = f"{seed}{arm}"
            state = read(ROOT / (name + ".json"))
            assert state["lock"] == sha(ROOT / "lock.json")
            assert sha(ROOT / (name + ".pt")) == state["weights"]
            assert (
                state["initial"] == control["initial"]
                and state["updates"] == control["updates"]
            )
            log = read(ROOT / (name + ".epochs.json"))
            assert [e["order"] for e in log] == orders and len(log) == c["epochs"]
            assert best([e["curve"] for e in log]) == (
                state["validation"],
                -state["epoch"],
                state["threshold"],
            )
            rows[name] = state
        b, r = [rows[str(seed) + a]["validation"] for a in "BC"]
        gains.append([r - control["validation"], r - b])
    gain = np.mean(gains, axis=0)
    print("Validation gains in points vs original B and matched B", 100 * gain)
    if min(gain) <= 0:
        raise RuntimeError("Validation gate failed. No test evaluation.")
    selection = dict(
        runs=rows, validation_gain_points=(100 * gain).tolist(), evaluator=sha(__file__)
    )
    path = ROOT / "selection.json"
    if path.exists():
        assert read(path) == selection
    else:
        save(path, selection)
    return selection


def evaluate():
    locked = select()
    if (ROOT / "metrics.json").exists():
        return read(ROOT / "metrics.json")
    test = Store("test")
    rows = sorted(test.rows, key=lambda r: r["id"])
    assert digest(rows) == read("manifest.json")["splits"]["test"]["hash"]
    summary = {}
    by_id = {}
    for name, state in locked["runs"].items():
        path = ROOT / (name + ".predictions.json")
        if not path.exists():
            model = Revised(test.dim).cuda()
            model.load_state_dict(torch.load(ROOT / (name + ".pt"), weights_only=True))
            pred = {}
            for r, p in predictions(model, test):
                pairs = [[i, j] for i, j, _ in decode(p, state["threshold"])]
                pred[r["id"]] = dict(pairs=pairs, metrics=metrics(pairs, r["p"]))
            save(path, dict(selection=digest(locked), pred=pred))
        data = read(path)
        assert data["selection"] == digest(locked)
        pred = data["pred"]
        values = np.array([metrics(pred[r["id"]]["pairs"], r["p"]) for r in rows])
        assert values.tolist() == [pred[r["id"]]["metrics"] for r in rows]
        by_id[name] = values[:, 0]
        summary[name] = dict(
            zip(["f1", "precision", "recall"], values.mean(0).tolist())
        )
    paired = []
    differences = []
    for seed in (17, 42, 73):
        b, c = [by_id[str(seed) + a] for a in "BC"]
        differences.append((c - b) * 100)
        paired.append(
            dict(
                seed=seed,
                B=100 * b.mean(),
                C=100 * c.mean(),
                delta=100 * (c - b).mean(),
            )
        )
    mean = {k: np.mean([r[k] for r in paired]) for k in ("B", "C", "delta")}
    diffs = np.mean(differences, axis=0)
    bootstrap = np.random.default_rng(42).choice(diffs, (2000, len(rows))).mean(1)
    result = dict(
        n=len(rows),
        runs=summary,
        percentage_points=paired,
        mean=mean,
        conditional_molecule_CI95=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        scope="Exploratory reuse of TS0 after original results. Interval conditional on fitted runs, not independent families.",
    )
    save(ROOT / "metrics.json", result)
    return result


if __name__ == "__main__":
    if sys.argv[1] == "select":
        select()
    elif sys.argv[1] == "evaluate":
        print(evaluate())
    else:
        raise ValueError(sys.argv[1])
