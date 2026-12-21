"""A trainable 2-D stem head and a training-only masked latent predictor."""

import torch
from torch import nn
import torch.nn.functional as F
from rna_jepa.revise import center


class SpatialNorm(nn.LayerNorm):
    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            return F.layer_norm(
                x,
                self.normalized_shape,
                self.weight.to(x.dtype),
                self.bias.to(x.dtype),
                self.eps,
            )


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = SpatialNorm(width)
        self.a = nn.Conv2d(
            width, width, 3, padding=dilation, dilation=dilation, bias=False
        )
        self.b = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.out = SpatialNorm(width)

    def forward(self, x, valid):
        a = F.gelu(self.norm(x)).to(x.dtype) * valid
        a = self.a(a.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        a = F.gelu(self.out(a)).to(x.dtype) * valid
        return x + self.b(a.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class Stem(nn.Module):
    def __init__(self, d=2048, width=48):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128))
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                128, 4, 256, 0.1, "gelu", batch_first=True, norm_first=True
            )
            for _ in range(2)
        )
        self.qk = nn.Linear(128, 2 * 16 * 16)
        self.left = nn.Linear(128, 16)
        self.right = nn.Linear(128, 16)
        # Fixed complementary pair types and purine/pyrimidine indicators.
        table = torch.zeros(36, 8)
        for i, a in enumerate("-ACGUN"):
            for j, b in enumerate("-ACGUN"):
                for k, valid in enumerate(("GC", "CG", "AU", "UA", "GU", "UG")):
                    table[6 * i + j, k] = float(a + b == valid)
                table[6 * i + j, 6:] = torch.tensor([a in "AG", b in "AG"])
        self.register_buffer("nt", table)
        self.distance = nn.Embedding(16, 4)
        self.reduce = nn.Linear(16 + 16 + 8 + 4 + 24 + 4, width)
        self.conv = nn.ModuleList(Block(width, dil) for dil in [1, 2, 4, 1])
        self.final = nn.Sequential(SpatialNorm(width), nn.Linear(width, 1))
        self.aux_score = nn.Linear(16, 1, bias=False)
        p = torch.arange(512)
        self.register_buffer("sep", p[None, :] - p[:, None], persistent=False)

    def adapt(self, h, pad):
        z = self.project(center(h.float(), pad))
        for layer in self.layers:
            z = layer(z, src_key_padding_mask=pad)
        return z

    def interactions(self, z):
        b, n, _ = z.shape
        q, k = self.qk(z).view(b, n, 2, 16, 16).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-1, -2)
        return ((scores + scores.transpose(-1, -2)) / 8).permute(0, 2, 3, 1)

    def forward(self, b):
        code = b["code"].long()
        pad = code == 0
        n = code.size(1)
        z = self.adapt(b["clean"], pad)
        pair = self.interactions(z)
        link = self.aux_score(pair).squeeze(-1)
        sep = self.sep[:n, :n]
        ids = code[:, :, None] * 6 + code[:, None, :]
        nt = self.nt[ids]
        dist = self.distance(sep.abs().clamp_max(15)).expand(len(code), -1, -1, -1)
        att = b["att"].permute(0, 2, 3, 1).to(z.dtype)
        att = (att + att.transpose(1, 2) - 320) / 64
        template = b["template"].to(z.dtype) / 64
        outer = self.left(z)[:, :, None] + self.right(z)[:, None, :]
        inp = torch.cat(
            [outer, pair, nt.to(z.dtype), dist.to(z.dtype), att, template], dim=-1
        )
        valid = (~pad[:, None, :] & ~pad[:, :, None])[..., None]
        x = self.reduce(inp)
        for block in self.conv:
            x = block(x, valid)
        score = self.final(x).squeeze(-1).float()
        return 0.5 * (score + score.transpose(1, 2)) + link.float()


def supervised(logits, b):
    n = logits.size(1)
    gold = b["y"]
    live = b["code"].ne(0)
    mask = (
        torch.ones(n, n, device=logits.device, dtype=torch.bool).triu(4)
        & live[:, None, :]
        & live[:, :, None]
    )
    bce = F.binary_cross_entropy_with_logits(
        logits, gold.float(), pos_weight=logits.new_tensor(12.0), reduction="none"
    )
    bce = (bce * mask).sum((1, 2)) / mask.sum((1, 2))
    valid = mask | mask.transpose(1, 2)
    target = (gold | gold.transpose(1, 2)) & valid
    rank = -F.log_softmax(logits.masked_fill(~valid, -1e4), -1)
    rank = (rank * target).sum((1, 2)) / target.sum((1, 2)).clamp_min(1)
    return (bce + 0.04 * rank).mean()


def predictor(d=2048):
    return nn.Sequential(
        nn.LayerNorm(128), nn.Linear(128, 256), nn.GELU(), nn.Linear(256, d)
    )


def latent(model, head, b):
    pad = b["code"].eq(0)
    idx = b["idx"]
    z = model.adapt(b["masked"], pad)
    i = torch.arange(len(z), device=z.device)[:, None]
    n = z.shape[1]
    hidden = (torch.arange(n, device=z.device) == idx[:, :, None]).any(1)
    score = model.aux_score(model.interactions(z)).squeeze(-1)
    valid = (~hidden & ~pad)[:, None, :] & (model.sep[:n, :n].abs() >= 4)
    prob = score[i, idx].masked_fill(~valid[i, idx], -1e4).softmax(-1)
    prediction = head(z[i, idx] + prob @ z)
    target = center(b["clean"].float().detach(), pad)[i, idx]
    error = 1 - F.cosine_similarity(prediction.float(), target, -1)
    # Predict a clean teacher relation distribution from masked states only.
    # Use the same shared link score as the supervised pair map.
    keep = valid[i, idx]
    with torch.no_grad():
        att = b["att"].permute(0, 2, 3, 1)
        logits = (att[i, idx].float() - 254.4) / 15.9
        reverse = (att.transpose(1, 2)[i, idx].float() - 254.4) / 15.9
        mass = (logits.exp() + reverse.exp()).mean(-1) * keep
        teacher = mass / mass.sum(-1, keepdim=True).clamp_min(1e-8)
    log_prob = score[i, idx].float().masked_fill(~keep, -1e4).log_softmax(-1)
    relation = F.kl_div(log_prob, teacher, reduction="none").sum(-1)
    error = error + 0.25 * relation
    return ((error * (idx >= 0)).sum(1) / (idx >= 0).sum(1)).mean(), prediction, target
