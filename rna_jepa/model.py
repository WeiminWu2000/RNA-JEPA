import math
import torch
from torch import nn
import torch.nn.functional as F


class Pair(nn.Module):
    def __init__(self, d):
        super().__init__()
        i = torch.arange(256)
        angles = i[:, None] * torch.exp(
            -math.log(10000) * torch.arange(0, 128, 2) / 128
        )
        self.register_buffer(
            "pos", torch.stack((angles.sin(), angles.cos()), -1).flatten(1)
        )
        sep = i[None, :] - i[:, None]
        self.register_buffer("bins", sep.abs().clamp_min(1).log2().long())
        self.register_buffer("eligible", sep >= 4)
        self.project = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128))
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                128, 4, 256, 0.1, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(2)
        )
        self.q = nn.Linear(128, 64)
        self.k = nn.Linear(128, 64)
        self.bias = nn.Parameter(torch.zeros(8))

    def adapt(self, h, pad):
        z = self.project(h) + self.pos[: h.shape[1]]
        for block in self.blocks:
            z = block(z, src_key_padding_mask=pad)
        return z

    def forward(self, h, pad):
        z = self.adapt(h, pad)
        scores = self.q(z) @ self.k(z).transpose(1, 2)
        n = h.shape[1]
        return (scores + scores.transpose(1, 2)) / 16 + self.bias[self.bins[:n, :n]]


def predictor(d):
    return nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Linear(256, d))


def task(model, h, pad, y, weight):
    n = h.shape[1]
    use = model.eligible[:n, :n] & ~pad[:, None, :] & ~pad[:, :, None]
    loss = F.binary_cross_entropy_with_logits(
        model(h, pad), y.float(), pos_weight=weight, reduction="none"
    )
    return ((loss * use).sum((1, 2)) / use.sum((1, 2))).mean()


def auxiliary(model, head, h, masked, pad, idx):
    b = torch.arange(len(h), device=h.device)[:, None]
    pred = head(model.adapt(masked, pad)[b, idx])
    target = F.layer_norm(h.detach()[b, idx], (h.size(-1),))
    loss = 1 - F.cosine_similarity(pred, target, dim=-1)
    valid = idx >= 0
    return ((loss * valid).sum(1) / valid.sum(1)).mean(), pred, target


def infer(model, batch):
    return model(batch["clean"], batch["pad"]).sigmoid()
