"""Evaluate frozen checkpoints with either one or zero templates at inference."""

import sys
import numpy as np
import torch
from .benchmark import ROOT, read, save, summarize, GRID, scores, digest
from .train import setup, predict, flexible_curve
from .context_score import OUT, select_context, paired
from .contextual import register
from .store import Dataset
from .network import Stem
from rna_jepa.data import sha

SINGLE = "single" in sys.argv
DEST = OUT / ("single" if SINGLE else "ablation")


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


def run(split):
    setup()
    lock = select_context()
    c = register()
    reg = dict(
        selection=digest(lock),
        code=sha(__file__),
        plan=sha(DEST / "plan.yaml"),
    )
    path = DEST / "selection.json"
    if split == "test":
        selected = read(path)
        assert selected["registration"] == reg
    ds = Dataset(split)
    if SINGLE:
        single_template(ds)
    else:
        for _, batch in ds.data:
            batch["template"].zero_()
    choices = {}
    results = {"fixed": {}, "calibrated": {}}
    for name, state in lock["runs"].items():
        model = Stem().cuda().to(memory_format=torch.channels_last)
        folder = ROOT if name.endswith("B") else OUT
        model.load_state_dict(torch.load(folder / (name + ".pt"), weights_only=True))
        probs = predict(model, ds, c)
        if split == "validation":
            exact, t = max(
                zip(
                    np.mean(
                        [
                            scores(p, r["p"])
                            for p, r in zip(probs, ds.rows, strict=True)
                        ],
                        0,
                    ).tolist(),
                    GRID,
                    strict=True,
                )
            )
            flex, ft = max(
                zip(
                    np.mean(
                        [
                            flexible_curve(p, r)
                            for p, r in zip(probs, ds.rows, strict=True)
                        ],
                        0,
                    ).tolist(),
                    GRID,
                    strict=True,
                )
            )
            choices[name] = dict(exact=exact, flex=flex, threshold=t, flex_threshold=ft)
            print(name, choices[name], flush=True)
        else:
            for label, thresholds in [
                ("fixed", state),
                ("calibrated", selected["choices"][name]),
            ]:
                m, d = summarize(
                    ds.rows,
                    probs,
                    thresholds["threshold"],
                    thresholds["flex_threshold"],
                    read("raw/test.json"),
                )
                results[label][name] = np.array(
                    [[d[r["id"]]["metrics"][0], d[r["id"]]["flex"]] for r in ds.rows]
                )
                if label == "calibrated":
                    save(
                        DEST / (name + ".predictions.json"),
                        dict(lock=digest(selected), summary=m, pred=d),
                    )
    if split == "validation":
        obj = dict(registration=reg, choices=choices, runs=lock["runs"])
        if path.exists():
            assert read(path) == obj
        else:
            save(path, obj)
        return
    report = dict(
        n=len(ds.rows),
        reference=read(ROOT / "reference_test.json"),
        runs={
            name: read(DEST / (name + ".predictions.json"))["summary"]
            for name in lock["runs"]
        },
    )
    for label, values in results.items():
        d = [values[f"{s}C"] - values[f"{s}B"] for s in (17, 42, 73)]
        report[label] = dict(
            means={
                a: np.stack([v for k, v in values.items() if k.endswith(a)])
                .mean((0, 1))
                .tolist()
                for a in "BC"
            },
            exact=paired([x[:, 0] for x in d]),
            flexible=paired([x[:, 1] for x in d]),
        )
        print(label, report[label], flush=True)
    save(DEST / "metrics.json", report)


if __name__ == "__main__":
    assert sys.argv[1] in ("validation", "test")
    run(sys.argv[1])
