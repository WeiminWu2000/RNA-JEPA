import torch
import numpy as np
import pytest
from rna_jepa.network import Stem, predictor, supervised
from rna_jepa.metrics import GRID, curve, decode, metrics
from rna_jepa.train import micro, choose
from rna_jepa.data import masks, parse
from rna_jepa.evaluate import transfer, score_pairs


def test_base_pairs():
    assert parse("([A{<)]a}>") == [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]
    for invalid in ["(", ")", "Xx]", "?", "a", "(]"]:
        with pytest.raises(ValueError):
            parse(invalid)
    assert metrics([[0, 8]], [[1, 8]]) == 0
    assert metrics([], []) == 1
    assert metrics([[1, 7]], [[1, 7], [2, 6]]) == 2 / 3


def test_masking():
    for n in range(40, 500):
        a, b = masks("example", n)
        assert a != b and len(set(a)) == len(set(b)) == round(0.2 * n)
        assert [a, b] == masks("example", n)


def test_exact_grid():
    p = np.random.default_rng(42).random((30, 30), dtype=np.float32)
    gold = [[0, 18], [2, 8]]
    for t, x in zip(GRID, curve(p, gold), strict=True):
        pairs = [(i, j) for i, j, _ in decode(p, t)]
        assert metrics(pairs, gold) == x
        assert len({v for pair in pairs for v in pair}) == 2 * len(pairs)
    assert choose([dict(epoch=k, exact=[0.5] * len(GRID)) for k in [1, 2]]) == (
        0.5,
        -1,
        0.9,
    )
    with pytest.raises(AssertionError):
        score_pairs([dict(id="a", s="A" * 10, p=gold)], {"a": [[1, 7], [1, 8]]})


def test_pair_model():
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
    from rna_jepa.contextual import objective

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
    tm = torch.zeros(10, 10, 4, dtype=torch.uint8)
    tm[0, 9] = tm[9, 0] = 255
    tm[1, 8, :3] = 255
    assert transfer(tm) == [[0, 9]]
    assert transfer(torch.zeros_like(tm)) == []
