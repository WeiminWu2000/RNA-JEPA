import sys
import time
from pathlib import Path
import yaml
import torch
import numpy as np
from .data import read, save, sha, digest
from .train import best, predictions
from .store import Store
from .metrics import decode, metrics
from .model import Pair


def select(c):
    selected = {}
    for seed in c["seeds"]:
        matched = []
        for arm in c["arms"]:
            name = str(seed) + arm
            path = "results/" + name
            state = read(path + ".json")
            log = read(path + ".epochs.json")
            assert len(log) == c["epochs"] and state["protocol"] == sha("protocol.yaml")
            score, neg, t = best([e["curve"] for e in log])
            assert (score, -neg, t) == (
                state["validation"],
                state["epoch"],
                state["threshold"],
            )
            assert sha(path + ".pt") == state["weights"]
            matched.append(
                (state["initial"], state["updates"], [e["order"] for e in log])
            )
            selected[name] = state
        assert matched[0] == matched[1]
    lock = Path("results/selection.json")
    if lock.exists():
        assert read(lock) == selected
    else:
        save(lock, selected)
    return selected


def evaluate(c):
    assert Path("results/selection.json").exists()
    selected = select(c)
    if Path("results/metrics.json").exists():
        return
    test = Store("test")
    rows = sorted(test.rows, key=lambda r: r["id"])
    assert digest(rows) == c["manifest"]["splits"]["test"]["hash"]
    summary = {}
    for name, state in selected.items():
        output = f"results/{name}.predictions.json"
        if not Path(output).exists():
            start = time.monotonic()
            model = Pair(test.dim).cuda()
            model.load_state_dict(
                torch.load("results/" + name + ".pt", weights_only=True)
            )
            pred = {}
            for r, p in predictions(model, test):
                pairs = [[i, j] for i, j, _ in decode(p, state["threshold"])]
                pred[r["id"]] = dict(pairs=pairs, metrics=metrics(pairs, r["p"]))
            save(
                output,
                dict(
                    selection=digest(selected),
                    pred=pred,
                    seconds=time.monotonic() - start,
                ),
            )
        data = read(output)
        assert data["selection"] == digest(selected) and len(data["pred"]) == len(rows)
        values = [data["pred"][r["id"]]["metrics"] for r in rows]
        summary[name] = dict(
            zip(["f1", "precision", "recall"], np.mean(values, axis=0).tolist())
        )
    by_seed = []
    for seed in c["seeds"]:
        b, d = [summary[str(seed) + arm]["f1"] * 100 for arm in c["arms"]]
        by_seed.append(dict(seed=seed, B=b, C=d, delta=d - b))
    mean = {k: float(np.mean([s[k] for s in by_seed])) for k in ["B", "C", "delta"]}
    result = dict(n=len(rows), runs=summary, percentage_points=by_seed, mean=mean)
    save("results/metrics.json", result)
    print(result)


if __name__ == "__main__":
    c = yaml.safe_load(Path("protocol.yaml").read_text())
    assert all(sha("rna_jepa/" + k) == v for k, v in c["code"].items())
    assert read("manifest.json") == c["manifest"]
    {"select": select, "evaluate": evaluate}[sys.argv[1]](c)
