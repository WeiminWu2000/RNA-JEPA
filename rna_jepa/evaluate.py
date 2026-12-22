"""Calibrate on VL0 and score all three template settings on TS0."""

import sys
import numpy as np
import torch
from .benchmark import ROOT
from .train import setup, predict, choose, config
from .data import read, save, sha, digest
from .metrics import GRID, curve, decode, metrics
from .store import Dataset
from .network import Stem

MODES = ("full", "single", "none")
SEEDS = (17, 42, 73)


def transfer(template):
    return torch.nonzero(
        torch.triu(template[..., 3].bool(), diagonal=4), as_tuple=False
    ).tolist()


def single_template(ds):
    from .templates import TfidfVectorizer, aligned, features, rows_for

    train = rows_for("train")
    vec = TfidfVectorizer(
        analyzer="char", ngram_range=(5, 6), lowercase=False, dtype=np.float32
    )
    db = vec.fit_transform(r["s"] for r in train).T.tocsr()
    lengths = np.array([len(r["s"]) for r in train])
    for group, b in ds.data:
        sim = (vec.transform(r["s"] for r in group) @ db).toarray()
        for k, (row, v) in enumerate(zip(group, sim, strict=True)):
            q = row["s"]
            n = len(q)
            v *= np.minimum(n / lengths, lengths / n)
            candidates = np.argsort(-v, kind="stable")[:32]
            best = max(
                (aligned(q, train[j]["s"])[0], -int(j))
                for j in candidates
                if train[j]["s"] != q
            )
            pairs = features(dict(s=q), train, [-best[1]])
            tm = b["template"][k]
            expected = tm[..., 3].clone()
            tm.zero_()
            if pairs:
                a = np.asarray(pairs, np.float32)
                i, j = a[:, :2].astype(np.int64).T
                tm[i, j] = torch.from_numpy(np.rint(255 * a[:, 2:]).astype("uint8"))
                tm[j, i] = tm[i, j]
            assert torch.equal(expected, tm[..., 3])


def model_for(name, state):
    path = ROOT / (name + ".pt")
    assert sha(path) == state["weights"]
    model = Stem().cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model


def settings(ds):
    yield "full"
    single_template(ds)
    yield "single"
    for _, batch in ds.data:
        batch["template"].zero_()
    yield "none"


def select(c):
    records = {}
    for seed in SEEDS:
        controls = []
        for arm in "BC":
            name = f"{seed}{arm}"
            state = read(ROOT / (name + ".json"))
            hist = read(ROOT / (name + ".epochs.json"))
            assert state["protocol"] == sha(ROOT / "protocol.json")
            assert len(hist) == c["epochs"]
            assert choose(hist) == (
                state["validation"],
                -state["epoch"],
                state["threshold"],
            )
            controls.append(
                (state["initial"], state["updates"], [e["order"] for e in hist])
            )
            records[name] = {
                k: state[k]
                for k in ("seed", "arm", "initial", "updates", "weights", "epoch")
            }
            records[name]["thresholds"] = {"full": state["threshold"]}
        assert controls[0] == controls[1]
    ds = Dataset("validation")
    for mode in settings(ds):
        if mode == "full":
            continue
        for name, state in records.items():
            probs = predict(model_for(name, state), ds, c)
            scores = np.mean(
                [curve(p, r["p"]) for p, r in zip(probs, ds.rows, strict=True)], axis=0
            )
            state["thresholds"][mode] = max(zip(scores.tolist(), GRID, strict=True))[1]
    path = ROOT / "selection.json"
    if path.exists():
        assert read(path) == records
    else:
        save(path, records)
    return records


def summary(values):
    diff = np.array([values[f"{seed}C"] - values[f"{seed}B"] for seed in SEEDS]) * 100
    avg = diff.mean(axis=0)
    boot = np.random.default_rng(42).choice(avg, size=(2000, len(avg))).mean(axis=1)
    return dict(
        n=len(avg),
        runs={k: float(v.mean()) for k, v in values.items()},
        gain_points=float(diff.mean()),
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def score_pairs(rows, pred):
    assert set(pred) == {r["id"] for r in rows}
    values = []
    for r in rows:
        pairs = pred[r["id"]]
        assert all(0 <= i < j < len(r["s"]) and j - i >= 4 for i, j in pairs)
        assert len({x for pair in pairs for x in pair}) == 2 * len(pairs)
        values.append(metrics(pairs, r["p"]))
    return np.array(values)


def evaluate(c, records):
    ds = Dataset("test")
    rows = ds.rows
    for mode in settings(ds):
        values = {}
        if mode == "single":
            direct = {
                r["id"]: transfer(tm)
                for group, b in ds.data
                for r, tm in zip(group, b["template"], strict=True)
            }
            baseline = dict(
                transfer=float(score_pairs(rows, direct).mean()),
                gb_rna=float(
                    score_pairs(
                        rows, read(ROOT / "reference_test.predictions.json")
                    ).mean()
                ),
            )
        for name, state in records.items():
            path = ROOT / f"{mode}-{name}.predictions.json"
            lock = digest([records, mode, read(ROOT / "splits.json")["test"]["sha"]])
            if not path.exists():
                probs = predict(model_for(name, state), ds, c)
                pred = {
                    r["id"]: [
                        [i, j] for i, j, _ in decode(p, state["thresholds"][mode])
                    ]
                    for r, p in zip(rows, probs, strict=True)
                }
                save(path, dict(lock=lock, pred=pred))
            data = read(path)
            assert data["lock"] == lock
            values[name] = score_pairs(rows, data["pred"])
            print(mode, name, values[name].mean(), flush=True)
        report = summary(values)
        save(ROOT / (mode + ".json"), report)
        if mode == "single":
            for arm in "BC":
                baseline[arm] = float(
                    np.mean([report["runs"][f"{s}{arm}"] for s in SEEDS])
                )
            save(ROOT / "baselines.json", baseline)


if __name__ == "__main__":
    setup()
    c = config()
    if sys.argv[1] == "select":
        select(c)
    elif sys.argv[1] == "test":
        evaluate(c, read(ROOT / "selection.json"))
    else:
        raise ValueError(sys.argv[1])
