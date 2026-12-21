import random
import numpy as np
import torch
from .data import read, digest
from .cache import batches, key


class Store:
    def __init__(self, split):
        index = read("cache/index.json")
        m = read("manifest.json")
        assert index["manifest"] == digest(m)
        chunks = []
        self.rows = []
        views = []
        for rows, f in zip(batches(split), index["splits"][split], strict=True):
            arrays, v = torch.load("cache/" + f, weights_only=True)
            assert f == key(m["checkpoint"], rows, v) + ".pt"
            self.rows += rows
            chunks.append(arrays)
            views += v
        self.features = [torch.cat(x).cuda() for x in zip(*chunks)]
        self.dim = self.features[0].shape[-1]
        self.length = np.array([len(r["s"]) for r in self.rows])
        self.lens = torch.tensor(self.length, device="cuda")
        self.start = self.lens.cumsum(0) - self.lens
        self.pos = torch.arange(256, device="cuda")
        if split == "train":
            ix = np.full((len(views), 2, 52), -1, dtype=np.int64)
            y = np.zeros((len(views), 256, 256), dtype=bool)
            for k, (r, v) in enumerate(zip(self.rows, views)):
                for i, j in r["p"]:
                    y[k, i, j] = True
                for a, p in enumerate(v):
                    ix[k, a, : len(p)] = p
            self.ix = torch.from_numpy(ix).cuda()
            self.y = torch.from_numpy(y).cuda()

    def order(self, seed=None, epoch=0):
        rng = random.Random(digest(["batch", seed, epoch]))
        groups = []
        for start in range(0, len(self.rows), 256):
            ids = list(range(start, min(start + 256, len(self.rows))))
            if seed is not None:
                rng.shuffle(ids)
            groups.extend(ids[i : i + 32] for i in range(0, len(ids), 32))
        if seed is not None:
            rng.shuffle(groups)
        return groups

    def batch(self, ids, view=None):
        n = int(self.length[ids].max())
        b = torch.tensor(ids, device="cuda")
        p = self.pos[:n]
        pad = p >= self.lens[b, None]
        index = (self.start[b, None] + p).masked_fill(pad, 0)
        data = dict(clean=self.features[0][index].float(), pad=pad)
        if hasattr(self, "y"):
            data["y"] = self.y[b, :n, :n]
        if view is not None:
            data.update(
                masked=self.features[view + 1][index].float(),
                idx=self.ix[b, view, : round(0.2 * n)],
            )
        return data
