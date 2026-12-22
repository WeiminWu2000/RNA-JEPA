import sys
import time
import numpy as np
import torch
from .encoder import tokenize, encode, ref_head, reference_weights
from .benchmark import RAW, ROOT, rows_for, read, save
from .metrics import decode, metrics
from .metrics import curve, GRID
from rna_jepa.data import sha


@torch.inference_mode()
def infer(split):
    data = rows_for(split)
    enc, head = reference_weights()

    w = {k: v.to(device="cuda", dtype=torch.float16) for k, v in enc.items()}
    out = []
    start = time.monotonic()
    for i in range(0, len(data), 12):
        rows = data[i : i + 12]
        h, _ = encode(tokenize(rows), w)
        assert torch.isfinite(h).all()
        for r, x in zip(rows, h):
            out.append(ref_head(x[: len(r["s"])].float(), head).sigmoid().cpu().numpy())
        if i % 240 == 0:
            print(split, i, round(time.monotonic() - start, 1), flush=True)
    return data, out


def main(split):
    assert (
        sha(RAW / "model.ckpt")
        == "505203895b3c2bfe8d8c6c7df438e501176ae600a62bec8709fb268cc00e8b48"
    )
    if split == "test":
        assert (ROOT / "selection.json").exists()
    data, out = infer(split)
    if split == "validation":
        scores = np.mean([curve(p, r["p"]) for r, p in zip(data, out)], axis=0)
        score, exact = max(zip(scores.tolist(), GRID))
        print("validation grid", scores)
    else:
        exact = read(ROOT / "reference_validation.json")["threshold"]
    pred = {
        r["id"]: [[i, j] for i, j, _ in decode(p, exact)]
        for r, p in zip(data, out, strict=True)
    }
    m = dict(
        threshold=exact,
        f1=float(np.mean([metrics(pred[r["id"]], r["p"]) for r in data])),
    )
    print(m)
    save(ROOT / f"reference_{split}.json", m)
    save(ROOT / f"reference_{split}.predictions.json", pred)


if __name__ == "__main__":
    main(sys.argv[1])
