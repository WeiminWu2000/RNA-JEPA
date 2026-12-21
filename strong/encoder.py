"""Inference-only GB.RNA, following the pinned GenBio implementation."""

import torch
import torch.nn.functional as F
from .benchmark import RAW


def tokenize(rows, positions=None):
    n = max(len(r["s"]) for r in rows) + 2
    vocab = (RAW / "vocab.txt").read_text().splitlines()
    ids = torch.zeros((len(rows), n), dtype=torch.long)
    for b, r in enumerate(rows):
        s = r["s"]
        ids[b, : len(s) + 2] = torch.tensor([2] + [vocab.index(c) for c in s] + [3])
        if positions is not None:
            ids[b, [i + 1 for i in positions[b]]] = 1
    return ids.cuda()


def norm(x, w, k):
    return F.layer_norm(x, (2048,), w[k + ".weight"], w[k + ".bias"], 1e-5)


def linear(x, w, k):
    return F.linear(x, w[k + ".weight"], w[k + ".bias"])


def encode(ids, w, collect=()):
    x = F.embedding(ids, w["embeddings.word_embeddings.weight"])
    b, n = ids.shape
    pos = torch.arange(n, device=x.device).float()
    freqs = torch.outer(
        pos, 10000.0 ** (-torch.arange(0, 64, 2, device=x.device).float() / 64)
    ).repeat(1, 2)
    cos, sin = freqs.cos().to(x.dtype), freqs.sin().to(x.dtype)
    keep = (ids != 0)[:, None, None, :]

    def rotate(t):
        a, d = t.chunk(2, -1)
        return t * cos + torch.cat((-d, a), -1) * sin

    extras = []
    for i in range(32):
        prefix = f"encoder.layer.{i}."
        z = norm(x, w, prefix + "attention.ln")
        q, k, v = [
            linear(z, w, prefix + "attention.self." + key)
            .view(b, n, 32, 64)
            .transpose(1, 2)
            for key in ("query", "key", "value")
        ]
        q, k = rotate(q), rotate(k)
        if i in collect:
            extras.append(
                ((q @ k.transpose(-2, -1)) / 8)
                .masked_fill(~keep, -1e4)
                .softmax(-1)[:, :, 1:-1, 1:-1]
            )
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        x = x + linear(
            y.transpose(1, 2).reshape(b, n, 2048), w, prefix + "attention.output.dense"
        )
        z = norm(x, w, prefix + "ln")
        x = x + linear(
            F.silu(linear(z, w, prefix + "mlp.gate_proj"))
            * linear(z, w, prefix + "mlp.up_proj"),
            w,
            prefix + "mlp.down_proj",
        )
    return norm(x, w, "encoder.ln")[:, 1:-1], extras


def ref_head(h, w):
    # Split the interleaved outer-concatenation projection into two linear maps.
    weight = w["in_to_conv.weight"]
    left = F.linear(h, weight[:, 0::2], w["in_to_conv.bias"])
    r = F.linear(h, weight[:, 1::2])
    p = torch.arange(len(h), device=h.device)
    x = left[torch.minimum(p[:, None], p)] + r[torch.maximum(p[:, None], p)]
    x = x.permute(2, 0, 1)[None].contiguous()
    for block in range(2):
        u = x
        for k in (0, 3, 6):
            kernel = w[f"resnet.res2D_blocks.{block}.residual_block.{k}.weight"]
            u = F.relu(
                F.instance_norm(F.conv2d(u, kernel, padding=kernel.size(-1) // 2))
            )
        x = x + u
    logits = F.conv2d(
        x, w["conv_to_output.weight"], w["conv_to_output.bias"], padding=1
    )[0, 0].triu(1)
    return logits + logits.T


def reference_weights():
    state = torch.load(
        RAW / "model.ckpt", map_location="cpu", mmap=True, weights_only=True
    )["state_dict"]
    enc = {
        k.removeprefix("backbone.encoder."): v
        for k, v in state.items()
        if k.startswith("backbone.encoder.")
    }
    head = {
        k.removeprefix("adapter."): v.cuda()
        for k, v in state.items()
        if k.startswith("adapter.")
    }
    assert len(enc) == 579 and len(head) == 10, (len(enc), len(head))
    return enc, head, float(state["threshold"])
