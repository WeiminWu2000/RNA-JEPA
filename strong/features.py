"""Pretraining-only frozen encoder features. No supervised checkpoint input."""

import time
import sys
import torch
from safetensors.torch import load_file
from .benchmark import RAW, ROOT, rows_for
from .encoder import tokenize, encode
from rna_jepa.data import masks, save, digest, sha, read

BASE = [
    "bc1b809d40e39d378dae16747b47628ce993f36a0bb83c5ef285c6e3c9b508cd",
    "f62d1a1a5f681f3fd5e68b8b97b2768651e327c6de3b09c475c8825063dc0962",
]
CACHE = ROOT / "cache"


def base_weights():
    w = {}
    for i, expected in enumerate(BASE, 1):
        path = RAW / f"pytorch_model-0000{i}-of-00002.safetensors"
        assert sha(path) == expected
        part = load_file(path)
        print("base", i, list(part)[:2], flush=True)
        for k, v in part.items():
            if k.startswith("bert."):
                w[k[5:]] = v.to(device="cuda", dtype=torch.float16)
    assert len(w) == 579, len(w)
    return w


def blocks(rows):
    i = 0
    while i < len(rows):
        size = min(32, max(4, 5200 // len(rows[i]["s"])))
        yield rows[i : i + size]
        i += size


@torch.inference_mode()
def heads(w):
    # Training-only probe to compress 1024 contact channels to 24.
    rows = rows_for("train")[::28]
    masses = []
    for i in range(0, len(rows), 8):
        group = rows[i : i + 8]
        ids = tokenize(group)
        n = ids.size(1) - 2
        y = torch.zeros(len(group), n, n, device="cuda")
        for k, r in enumerate(group):
            if r["p"]:
                a, b = zip(*r["p"])
                y[k, list(a), list(b)] = 1
        y = y + y.transpose(1, 2)
        _, att = encode(ids, w, range(32))
        score = torch.stack([(x * y[:, None]).sum((0, 2, 3)) for x in att])
        masses.append(score)
    mass = torch.stack(masses).sum(0)
    top = mass.flatten().argsort(descending=True).tolist()
    chosen = {}
    for j in top:
        if len(chosen.get(str(j // 32), [])) < 4:
            chosen.setdefault(str(j // 32), []).append(j % 32)
        if sum(map(len, chosen.values())) == 24:
            break
    return chosen


@torch.inference_mode()
def main(splits):
    CACHE.mkdir(exist_ok=True)
    w = base_weights()
    if not (ROOT / "heads.json").exists():
        save(ROOT / "heads.json", heads(w))
    chosen = {int(k): v for k, v in read(ROOT / "heads.json").items()}
    print("heads", chosen, flush=True)
    start = time.time()
    for split in splits:
        index = []
        for k, group in enumerate(blocks(rows_for(split))):
            views = [
                masks(r["id"], len(r["s"])) if split == "train" else [] for r in group
            ]
            key = digest(
                [BASE, chosen, [(r["id"], r["s"], p) for r, p in zip(group, views)]]
            )
            path = CACHE / (key + ".pt")
            index.append(path.name)
            if path.exists():
                continue
            data = []
            for v in range(3 if split == "train" else 1):
                ids = tokenize(group, [p[v - 1] for p in views] if v else None)
                h, maps = encode(ids, w, chosen if v == 0 else ())
                assert torch.isfinite(h).all()
                if v == 0:
                    att = torch.cat(
                        [a[:, chosen[i]] for i, a in zip(sorted(chosen), maps)], 1
                    )
                    # Fixed log encoding preserves weak attention, including long-range links.
                    att = (
                        ((att.float().clamp_min(1e-7).log() + 16) * 15.9)
                        .round()
                        .clamp(0, 255)
                        .byte()
                        .cpu()
                    )
                if k == 0 and v == 1:
                    changed = [
                        dict(
                            s="".join(
                                ("A" if c != "A" else "U") if i in p[0] else c
                                for i, c in enumerate(r["s"])
                            )
                        )
                        for r, p in zip(group, views)
                    ]
                    assert torch.equal(ids, tokenize(changed, [p[0] for p in views]))
                data.append(h.cpu().contiguous())
            torch.save((data, att, views), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            if k % 20 == 0:
                print(split, k, round(time.time() - start, 2), flush=True)
        save(
            CACHE / (split + ".json"),
            dict(
                files=index,
                base=BASE,
                heads=chosen,
                split=read(ROOT / "splits.json")[split]["sha"],
            ),
        )


if __name__ == "__main__":
    main(sys.argv[1:] or ["train", "validation", "test"])
