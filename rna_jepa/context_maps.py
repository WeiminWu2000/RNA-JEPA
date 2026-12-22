"""Extract attention maps from the same two pre-encoder masked views."""

import torch
from .features import CACHE, BASE, base_weights, blocks, encode, tokenize, masks
from .benchmark import ROOT, read, rows_for, digest, save


@torch.inference_mode()
def main():
    meta = read(CACHE / "train.json")
    assert meta["base"] == BASE and meta["heads"] == read(ROOT / "heads.json")
    chosen = {int(k): v for k, v in meta["heads"].items()}
    w = base_weights()
    for k, (group, filename) in enumerate(
        zip(blocks(rows_for("train")), meta["files"], strict=True)
    ):
        views = [masks(r["id"], len(r["s"])) for r in group]
        assert (
            digest([BASE, chosen, [(r["id"], r["s"], p) for r, p in zip(group, views)]])
            + ".pt"
            == filename
        )
        path = CACHE / ("context-" + filename)
        if path.exists():
            continue
        out = []
        for v in (0, 1):
            ids = tokenize(group, [p[v] for p in views])
            h, maps = encode(ids, w, chosen)
            if k % 40 == 0:
                stored, _, pos = torch.load(
                    CACHE / filename, weights_only=True, mmap=True
                )
                assert pos == views
                torch.testing.assert_close(
                    h.cpu(), stored[v + 1], atol=0.002, rtol=0.002
                )
            att = torch.cat([a[:, chosen[i]] for i, a in zip(sorted(chosen), maps)], 1)
            assert torch.isfinite(att).all()
            out.append(
                ((att.float().clamp_min(1e-7).log() + 16) * 15.9)
                .round()
                .clamp(0, 255)
                .byte()
                .cpu()
            )
        torch.save((filename, out), path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        if k % 20 == 0:
            print(k, flush=True)
    save(CACHE / "context.json", meta)


if __name__ == "__main__":
    main()
