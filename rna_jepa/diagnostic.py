"""Separate masks on probe molecules, never supplied to either optimizer."""

import os
import torch
from .data import masks, read, sha
from .cache import tokens


@torch.no_grad()
def main():
    import fm

    file = "raw/RNA-FM_pretrained.pth"
    assert (
        sha(file) == "5b5d7d87b37c291ef42c140ef9edf7aea29f255fa2a4fd435f776c52e93d5e99"
    )
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    model, a = fm.pretrained.rna_fm_t12(file)
    model.requires_grad_(False).eval().cuda()
    rows = sorted(read("raw/train.json"), key=lambda r: len(r["s"]))[::303][:32]
    seqs = [r["s"] for r in rows]
    pos = [masks("diagnostic/" + r["id"], len(r["s"]))[0] for r in rows]
    assert all(p not in masks(r["id"], len(r["s"])) for p, r in zip(pos, rows))

    def encode(ps):
        t = tokens(a, seqs, ps)
        return model(t, repr_layers=[12])["representations"][12][:, 1:-1].half().cpu()

    n = max(map(len, seqs))
    pad = torch.arange(n) >= torch.tensor(list(map(len, seqs)))[:, None]
    idx = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(p) for p in pos], batch_first=True, padding_value=-1
    )
    torch.save((encode([[]] * len(rows)), encode(pos), pad, idx), "cache/probe.pt")
    assert not any(p.grad is not None for p in model.parameters())


if __name__ == "__main__":
    main()
