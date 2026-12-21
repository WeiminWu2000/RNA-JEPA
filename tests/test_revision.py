import torch
from rna_jepa.revise import Revised, center, stack_logits, latent, strength
from rna_jepa.model import predictor, infer


def test_center_and_stack():
    h = torch.randn(2, 20, 16)
    pad = torch.arange(20) >= torch.tensor([12, 20])[:, None]
    z = center(h, pad)
    torch.testing.assert_close(z[0, :12].mean(0), torch.zeros(16), atol=1e-6, rtol=0)
    torch.testing.assert_close(z[0, :12], center(h[:1, :12], pad[:1, :12])[0])
    scores = torch.zeros(1, 12, 12)
    scores[0, 3, 9] = 4
    valid = torch.ones_like(scores, dtype=torch.bool)
    pooled = stack_logits(scores, valid)
    assert pooled[0, 3, 9] == 2 and pooled[0, 2, 10] == 1 and pooled[0, 4, 8] == 1
    assert pooled[0, 2, 8] == 0 and pooled[0, 4, 10] == 0
    valid[0, 3, 9] = False
    assert not stack_logits(scores, valid).any()
    assert strength(0) == 0 and strength(3) == 1 and strength(10) == strength(12) == 0


def test_latent_path():
    torch.manual_seed(42)
    model = Revised(16).eval()
    head = predictor(16)
    h = torch.randn(2, 30, 16, requires_grad=True)
    m = torch.randn_like(h)
    pad = torch.arange(30) >= torch.tensor([23, 30])[:, None]
    idx = torch.tensor([[5, 6, 7, 8, -1], [10, 11, 12, 13, 14]])
    loss, p, t = latent(model, head, h, m, pad, idx)
    loss.backward()
    assert h.grad is None and not t.requires_grad
    assert all(
        mod.weight.grad.norm() > 0
        for mod in (model.project[1], model.q, model.k, head[0])
    )
    _, p2, t2 = latent(model, head, h.flip(1), m, pad, idx)
    torch.testing.assert_close(p, p2)
    assert not torch.equal(t, t2)
    b = dict(clean=h, pad=pad, masked=m)
    pred = infer(model, b)
    b["masked"] = torch.randn_like(h)
    assert torch.equal(pred, infer(model, b))
    torch.testing.assert_close(pred, pred.transpose(-1, -2))
    torch.testing.assert_close(
        pred[0, :23, :23],
        model(h[:1, :23], pad[:1, :23])[0].sigmoid(),
        atol=1e-6,
        rtol=1e-5,
    )
    assert not pred[0, 23:].any()
