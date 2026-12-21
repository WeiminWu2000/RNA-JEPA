import time
import numpy as np
import torch
from .benchmark import RAW, rows_for, ROOT, read, save, digest
from .features import blocks, BASE, CACHE
from .store import batch_input
from .network import Stem, predictor, latent, supervised
from rna_jepa.data import masks


def main():
    rows = rows_for("train")
    chosen = {int(k): v for k, v in read(ROOT / "heads.json").items()}
    samples = list(blocks(rows))
    group = samples[15]
    views = [masks(r["id"], len(r["s"])) for r in group]
    key = digest([BASE, chosen, [(r["id"], r["s"], p) for r, p in zip(group, views)]])
    data, att, v = torch.load(CACHE / (key + ".pt"), weights_only=True)
    assert v == views
    tm = np.load(RAW / "train.templates.npz")
    start = sum(map(len, samples[:15]))
    pairs = np.split(tm["pairs"], np.cumsum(tm["sizes"])[:-1])
    tensors = batch_input(group, data, att, views, pairs[start : start + len(group)])
    tensors["masked"] = tensors["mask0"]
    tensors["idx"] = tensors["idx"][:, 0]
    torch.manual_seed(42)
    torch.backends.mha.set_fastpath_enabled(False)
    net = Stem().cuda().to(memory_format=torch.channels_last)
    head = predictor().cuda()
    params = list(net.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, fused=True)
    report = {}
    for n in [len(group[0]["s"]), 128, 216]:
        b = {}
        length = tensors["clean"].size(1)
        for k, t in tensors.items():
            if k.startswith("mask") and k != "masked":
                continue
            for i, size in enumerate(t.shape):
                if i > 0 and size == length:
                    t = t.index_select(i, torch.arange(n) % size)
            b[k] = t[: min(32, 480000 // n**2)].cuda()
        print("probe", n, b["clean"].shape, flush=True)
        for step in range(9):
            if step == 3:
                torch.cuda.synchronize()
                then = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                j = latent(net, head, b)[0]
                if step == 0:
                    grad = (
                        torch.autograd.grad(j, net.aux_score.weight, retain_graph=True)[
                            0
                        ]
                        .norm()
                        .item()
                    )
                    assert grad > 0 and not b["clean"].requires_grad
                loss = supervised(net(b), b) + 0.2 * j
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1)
            opt.step()
        torch.cuda.synchronize()
        report[n] = dict(
            step_seconds=(time.time() - then) / 6,
            grad=grad,
            loss=loss.item(),
            peak=torch.cuda.max_memory_allocated(),
        )
        print(report[n], flush=True)
    save(ROOT / "timing.json", report)


if __name__ == "__main__":
    main()
