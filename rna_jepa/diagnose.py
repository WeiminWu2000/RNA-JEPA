"""Train-only probes of the original target and mask response."""

from .data import read, save
from .store import Store
import torch
import torch.nn.functional as F
import numpy as np


@torch.no_grad()
def main():
    train = Store("train")
    h, m, pad, idx = torch.load(
        "cache/probe.pt", weights_only=True, map_location="cuda"
    )
    t = F.layer_norm(h.float(), (train.dim,))
    i = torch.arange(len(t), device="cuda")[:, None]
    target = t[i, idx][idx >= 0]
    # Estimate the fixed direction on a disjoint set of training IDs.
    excluded = set(range(0, len(train.rows), 303))
    sums = 0
    count = 0
    for group in train.order():
        b = train.batch([k for k in group if k not in excluded])
        z = F.layer_norm(b["clean"], (train.dim,))
        sums = sums + (z * (~b["pad"]).unsqueeze(-1)).sum((0, 1))
        count += int((~b["pad"]).sum())
    mu = sums / count
    perm = torch.randperm(len(target), generator=torch.Generator().manual_seed(722))
    residual = target - mu
    result = dict(
        constant_cos=F.cosine_similarity(target, mu).mean().item(),
        target_shuffle=F.cosine_similarity(target, target[perm]).mean().item(),
        centered_shuffle=F.cosine_similarity(residual, residual[perm]).mean().item(),
        common_fraction=float(mu.square().sum() / train.dim),
    )
    for arm in ["B", "C"]:
        curves = np.array(
            [
                [max(e["curve"]) for e in read(f"results/{s}{arm}.epochs.json")]
                for s in [17, 42, 73]
            ]
        )
        result[arm] = curves.mean(0).tolist()
    print(result, flush=True)
    # Compare mask response for visible bases whose partner is hidden vs still visible.
    stats = []
    for view in range(2):
        for ids in train.order():
            b = train.batch(ids, view)
            y = b["y"] | b["y"].transpose(1, 2)
            n = y.shape[-1]
            pos = torch.arange(n, device="cuda")
            mask = (pos == b["idx"][:, :, None]).any(1)
            visible = ~mask & ~b["pad"]
            far = ((pos[:, None] - pos).abs() < 6).float()
            eligible = visible & ((mask.float() @ far) == 0) & y.any(2)
            hidden = (y & mask[:, None, :]).any(2)
            change = 1 - F.cosine_similarity(b["clean"], b["masked"], dim=-1)
            a = eligible & hidden
            c = eligible & ~hidden
            stats.append(
                torch.stack([(change * a).sum(), a.sum(), (change * c).sum(), c.sum()])
            )
    a, na, c, nc = torch.stack(stats).sum(0).tolist()
    result.update(
        partner_masked_change=a / na,
        partner_visible_change=c / nc,
        n_masked=na,
        n_visible=nc,
    )
    save("revision/diagnosis.json", result)
    print(result)


if __name__ == "__main__":
    main()
