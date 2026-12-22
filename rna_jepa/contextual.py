"""Masked context prediction through the same stem detector used at inference."""

import torch
import torch.nn.functional as F
from .benchmark import read
from .features import CACHE
from .store import Dataset

from .network import center


class Views(Dataset):
    def __init__(self):
        super().__init__("train")
        manifest = read(CACHE / "context.json")
        assert manifest == read(CACHE / "train.json")
        self.maps = []
        for f in manifest["files"]:
            key, maps = torch.load(
                CACHE / ("context-" + f), weights_only=True, mmap=True
            )
            assert key == f
            self.maps.append(maps)

    def batch(self, k, view=None):
        rows, b = super().batch(k, view)
        if view is not None:
            b["masked_att"] = self.maps[k][view].cuda(non_blocking=True)
        return rows, b


def objective(model, head, b, clean_scores):
    idx, code = b["idx"], b["code"]
    pad = code.eq(0)
    n = code.size(1)
    i = torch.arange(len(code), device=code.device)[:, None]
    hidden = (torch.arange(n, device=code.device) == idx[:, :, None]).any(1)
    masked = dict(
        clean=b["masked"],
        code=code.masked_fill(hidden, 5),
        att=b["masked_att"],
        template=torch.zeros_like(b["template"]),
    )
    pred_scores = model(masked)
    valid = (model.sep[:n, :n].abs() >= 4) & ~pad[:, None, :]

    def weights(scores):
        return F.pad(scores.masked_fill(~valid, -1e4), (0, 1), value=2.0).softmax(-1)[
            ..., :-1
        ]

    with torch.no_grad():
        clean = center(b["clean"].float(), pad)
        target = weights(clean_scores.detach()) @ F.normalize(clean, dim=-1)
    prob = weights(pred_scores)
    context = prob @ F.normalize(center(b["masked"].float(), pad), dim=-1)
    difference = (context.float() - target.float()).square().sum(-1)
    context_loss = (difference * (~pad)).sum(1) / (~pad).sum(1)
    z = model.adapt(b["masked"], pad)
    pred = head(z[i, idx] + prob[i, idx] @ z)
    cos = 1 - F.cosine_similarity(pred.float(), clean[i, idx], -1)
    site_loss = (cos * (idx >= 0)).sum(1) / (idx >= 0).sum(1)
    return (context_loss + 0.25 * site_loss).mean(), pred, context, target
