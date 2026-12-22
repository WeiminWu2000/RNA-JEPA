"""Length-bucketed immutable tensors backed by the frozen feature cache."""

import numpy as np
import torch
from .features import blocks, BASE, CACHE
from .benchmark import ROOT, RAW, rows_for
from rna_jepa.data import digest, read


def batch_input(group, data, att, views, pairs):
    n = data[0].size(1)
    count = len(group)
    code = torch.zeros(count, n, dtype=torch.uint8)
    y = torch.zeros(count, n, n, dtype=torch.bool)
    tm = torch.zeros(count, n, n, 4, dtype=torch.uint8)
    idx = torch.full((count, 2, round(n * 0.2)), -1, dtype=torch.long)
    for k, (r, v, a) in enumerate(zip(group, views, pairs, strict=True)):
        s = r["s"]
        code[k, : len(s)] = torch.tensor(["-ACGUN".index(c) for c in s])
        if r["p"]:
            i, j = zip(*r["p"])
            y[k, list(i), list(j)] = True
        for view, p in enumerate(v):
            idx[k, view, : len(p)] = torch.tensor(p)
        if len(a):
            i, j = a[:, :2].astype(np.int64).T
            tm[k, i, j] = torch.from_numpy(np.rint(255 * a[:, 2:]).astype("uint8"))
            tm[k, j, i] = tm[k, i, j]
    assert data[0].shape == (count, n, 2048) and att.shape == (count, 24, n, n)
    return dict(
        clean=data[0],
        att=att,
        template=tm,
        code=code,
        y=y,
        idx=idx,
        **{f"mask{i}": h for i, h in enumerate(data[1:])},
    )


class Dataset:
    def __init__(self, split):
        self.rows = rows_for(split)
        meta = read(CACHE / (split + ".json"))
        assert (
            meta["split"] == digest(sorted(self.rows, key=lambda r: r["id"]))
            and meta["base"] == BASE
            and meta["heads"] == read(ROOT / "heads.json")
        )
        templates = np.load(RAW / (split + ".templates.npz"))
        assert str(templates["split"]) == digest(self.rows) and str(
            templates["library"]
        ) == digest(rows_for("train"))
        pairs = np.split(templates["pairs"], np.cumsum(templates["sizes"])[:-1])
        self.data = []
        start = 0
        chosen = {int(k): v for k, v in meta["heads"].items()}
        for group, file in zip(blocks(self.rows), meta["files"], strict=True):
            data, att, views = torch.load(
                CACHE / file, map_location="cpu", weights_only=True, mmap=True
            )
            assert (
                digest(
                    [BASE, chosen, [(r["id"], r["s"], p) for r, p in zip(group, views)]]
                )
                + ".pt"
                == file
            )
            assert len(data) == (3 if split == "train" else 1)
            d = batch_input(group, data, att, views, pairs[start : start + len(group)])
            self.data.append((group, d))
            start += len(group)
        assert start == len(self.rows)

    def order(self, seed, epoch):
        return (
            np.random.default_rng([seed, epoch, 314159])
            .permutation(len(self.data))
            .tolist()
        )

    def batch(self, k, view=None):
        group, d = self.data[k]
        b = {
            key: v.cuda(non_blocking=True)
            for key, v in d.items()
            if key in ("clean", "code", "att", "template", "y")
        }
        if view is not None:
            b.update(
                masked=d[f"mask{view}"].cuda(non_blocking=True),
                idx=d["idx"][:, view].cuda(non_blocking=True),
            )
        return group, b
