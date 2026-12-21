import os
import time
from pathlib import Path
import torch
from .data import digest, read, save, masks, sha


def key(checkpoint, rows, views):
    return digest(
        [
            checkpoint,
            "rna-fm-0.2.2-layer12",
            [(r["id"], digest(r["s"]), v) for r, v in zip(rows, views)],
        ]
    )


def batches(split):
    rows = sorted(read(f"raw/{split}.json"), key=lambda r: len(r["s"]))
    for i in range(0, len(rows), 32):
        yield rows[i : i + 32]


def tokens(a, seqs, positions):
    _, _, t = a.get_batch_converter()([(str(i), s) for i, s in enumerate(seqs)])
    for row, s, idx in zip(t, seqs, positions):
        n = len(s)
        assert (
            row[0] == a.cls_idx
            and row[n + 1] == a.eos_idx
            and (row[n + 2 :] == a.padding_idx).all()
        )
        assert row[1 : n + 1].tolist() == [a.get_idx(c) for c in s]
        row[[i + 1 for i in idx]] = a.mask_idx
        assert torch.where(row == a.mask_idx)[0].tolist() == [i + 1 for i in idx]
    return t.cuda()


@torch.no_grad()
def main():
    import fm

    m = read("manifest.json")
    path = "raw/RNA-FM_pretrained.pth"
    assert (
        sha(path)
        == m["checkpoint"]
        == "5b5d7d87b37c291ef42c140ef9edf7aea29f255fa2a4fd435f776c52e93d5e99"
    )
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    model, a = fm.pretrained.rna_fm_t12(path)
    original = torch.load(path, map_location="cpu", weights_only=False)["model"]
    original = {k.split("encoder.")[-1]: v for k, v in original.items()}
    for name, p in model.named_parameters():
        if name.startswith(("layers.", "embed_positions.")):
            assert torch.equal(p, original[name]), name
    del original
    model.requires_grad_(False).eval().cuda()

    def encode(t):
        return model(t, repr_layers=[12])["representations"][12][:, 1:-1]

    rows = sorted(read("raw/train.json"), key=lambda r: len(r["s"]))[::303][:32]
    seqs = [r["s"] for r in rows]
    pos = [masks(r["id"], len(r["s"]))[0] for r in rows]
    changed = [
        "".join(("C" if c == "A" else "A") if i in p else c for i, c in enumerate(s))
        for s, p in zip(seqs, pos)
    ]
    t = tokens(a, seqs, pos)
    assert (t == a.padding_idx).any()
    other = tokens(a, changed, pos)
    assert torch.equal(t, other)
    h = encode(t)
    assert torch.equal(h, encode(other))
    err = 0
    for i, s in enumerate(seqs):
        single = encode(tokens(a, [s], [pos[i]]))[0]
        err = max(err, (single - h[i, : len(s)]).abs().max().item())
    assert err < 0.002, err
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(5):
        encode(t)
    torch.cuda.synchronize()
    speed = 160 / (time.time() - start)
    stats = dict(
        n=len(rows),
        max_padding_error=err,
        hidden_change_error=0,
        dim=h.shape[-1],
        frozen=sum(p.numel() for p in model.parameters()),
        teacher_grads=any(p.grad is not None for p in model.parameters()),
        views_per_second=speed,
        estimated_seconds=(9679 * 3 + 1179 + 1159) / speed,
        gpu=torch.cuda.get_device_name(),
    )
    print(stats, flush=True)
    save("results/probe.json", stats)
    assert stats["estimated_seconds"] < 11 * 3600
    start = time.time()
    index = {}
    for split in ["train", "validation", "test"]:
        index[split] = []
        for b, rows in enumerate(batches(split)):
            seqs = [r["s"] for r in rows]
            views = [
                masks(r["id"], len(r["s"])) if split == "train" else [] for r in rows
            ]
            f = Path("cache") / (key(m["checkpoint"], rows, views) + ".pt")
            index[split].append(f.name)
            if f.exists():
                continue
            data = []
            for v in range(3 if split == "train" else 1):
                pos = [p[v - 1] if v else [] for p in views]
                z = encode(tokens(a, seqs, pos))
                packed = torch.cat([x[: len(s)] for x, s in zip(z, seqs)]).half().cpu()
                assert torch.isfinite(packed).all()
                data.append(packed)
            torch.save((data, views), f.with_suffix(".tmp"))
            f.with_suffix(".tmp").replace(f)
            if b % 25 == 0:
                print(split, b, round(time.time() - start, 2), flush=True)
    assert not any(p.grad is not None for p in model.parameters())
    save(
        "cache/index.json",
        dict(splits=index, manifest=digest(m), seconds=time.time() - start),
    )


if __name__ == "__main__":
    main()
