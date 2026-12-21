import torch
import numpy as np
from strong.network import Stem, predictor, latent, supervised
from strong.benchmark import relaxed, official, GRID, scores
from strong.train import flexible_curve, micro
from rna_jepa.metrics import decode, metrics


def test_published_scoring():
    assert relaxed([[0, 9]], [[1, 9]]) == 1
    assert relaxed([[0, 9]], [[1, 8]]) == 0
    assert relaxed([], []) == 0
    rng = np.random.default_rng(100)
    p = rng.random((50, 50), dtype=np.float32)
    p = (p + p.T) / 2
    row = dict(s="AUCGN" * 10, p=[[1, 6], [2, 13], [4, 19], [20, 45]])
    for t, f, g in zip(GRID, scores(p, row["p"]), flexible_curve(p, row)):
        assert metrics([[i, j] for i, j, _ in decode(p, t)], row["p"])[0] == f
        assert g == relaxed(official(p, row["s"], t), row["p"])
    p = np.ones((10, 10), dtype=np.float32) * 0.5
    assert not official(p, "AAAAAUUUUU", 0.5)
    assert not official(p, "AAAAAAAAAA", 0.49)
    assert len(official(p, "AAAAAUUUUU", 0.49)) == 5


def test_strong_paths():
    torch.manual_seed(73)
    model = Stem(16, 16).eval()
    b = dict(
        clean=torch.randn(3, 23, 16, requires_grad=True),
        masked=torch.randn(3, 23, 16),
        code=torch.randint(1, 6, (3, 23)),
        y=torch.zeros(3, 23, 23, dtype=torch.bool),
        idx=torch.tensor([[2, 3, 4, -1], [3, 4, 5, 6], [10, 11, 12, 13]]),
        att=torch.randint(0, 255, (3, 24, 23, 23), dtype=torch.uint8),
        template=torch.zeros(3, 23, 23, 4, dtype=torch.uint8),
    )
    b["code"][0, 17:] = 0
    b["y"][:, 2, 11] = True
    head = predictor(16)
    loss, pred, t = latent(model, head, b)
    loss.backward()
    assert (
        b["clean"].grad is None
        and not t.requires_grad
        and model.aux_score.weight.grad.norm() > 0
        and model.project[1].weight.grad.norm() > 0
    )
    other = dict(
        b,
        clean=b["clean"].flip(1),
        template=torch.ones_like(b["template"]),
        y=~b["y"],
        att=torch.zeros_like(b["att"]),
    )
    torch.testing.assert_close(pred, latent(model, head, other)[1])
    logits = model(b)
    torch.testing.assert_close(logits, logits.transpose(1, 2))
    torch.testing.assert_close(
        logits, model(dict(b, masked=torch.zeros_like(b["masked"]), y=~b["y"]))
    )
    short = dict(
        clean=b["clean"][:1, :17],
        code=b["code"][:1, :17],
        att=b["att"][:1, :, :17, :17],
        template=b["template"][:1, :17, :17],
    )
    torch.testing.assert_close(logits[:1, :17, :17], model(short), atol=2e-5, rtol=1e-5)
    whole = supervised(logits, b)
    separate = sum(supervised(model(x), x) * len(x["code"]) / 3 for x in micro(b, 1100))
    torch.testing.assert_close(whole, separate)


def test_context_prediction():
    from strong.contextual import objective

    torch.manual_seed(123)
    net, head = Stem(16, 16).eval(), predictor(16).eval()
    code = torch.randint(1, 5, (2, 19))
    code[0, 15:] = 0
    idx = torch.tensor([[1, 2, 3, -1], [9, 10, 11, 12]])
    b = dict(
        idx=idx,
        code=code,
        clean=torch.randn(2, 19, 16, requires_grad=True),
        masked=torch.randn(2, 19, 16),
        masked_att=torch.randint(0, 255, (2, 24, 19, 19), dtype=torch.uint8),
        template=torch.randint(0, 255, (2, 19, 19, 4), dtype=torch.uint8),
    )
    scores = torch.randn(2, 19, 19, requires_grad=True)
    loss, pred, context, target = objective(net, head, b, scores)
    assert not target.requires_grad and loss.isfinite()
    loss.backward()
    assert b["clean"].grad is None and scores.grad is None
    for block in net.conv:
        assert block.a.weight.grad.norm() > 0
    assert net.final[1].weight.grad.norm() > 0 and net.project[1].weight.grad.norm() > 0
    alt = code.clone()
    alt[0, 1:4] = 5
    alt[1, 9:13] = 5
    changed = dict(
        b, code=alt, template=torch.zeros_like(b["template"]), clean=b["clean"].flip(1)
    )
    _, pred2, context2, target2 = objective(net, head, changed, -scores)
    assert not torch.allclose(target, target2)
    torch.testing.assert_close(pred, pred2)
    torch.testing.assert_close(context, context2)


def test_best_template_transfer():
    from strong.baselines import transfer

    # A lower-ranked template contributes the third pair only.
    pairs = [[0, 7, 0.9, 0.2, 0.7, 1], [1, 6, 0.9, 0.1, 1, 1], [2, 8, 0.7, 0.1, 1, 0]]
    exact, flexible = transfer(pairs, "AAAAAAAUU")
    assert exact == [(0, 7), (1, 6)]
    assert flexible == [(0, 7)]
    assert transfer([], "ACGU") == ([], [])
