import numpy as np
import pytest
import torch
from rna_jepa.cache import key
from rna_jepa.data import parse, masks, read, digest
from rna_jepa.metrics import decode, metrics, curve, GRID
from rna_jepa.model import infer, auxiliary, predictor, task
from rna_jepa.train import initial, best
from pathlib import Path


def test_parse():
    assert parse("([A{<)]a}>") == [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]
    for x in ["", ".."]:
        assert parse(x) == []
    for x in ["(", ")", "Xx]", "?", "a", "(]"]:
        with pytest.raises(ValueError):
            parse(x)


def test_masks_and_cache():
    for n in range(40, 257):
        a, b = masks("x", n)
        assert a != b and len(set(a)) == len(set(b)) == round(n * 0.2)
        assert [a, b] == masks("x", n)
    rows = [dict(id="x", s="A" * 40)]
    assert (
        len(
            {
                key("a", rows, [[]]),
                key("b", rows, [[]]),
                key("a", rows, [[a, b]]),
                key("a", [dict(id="x", s="U" * 40)], [[]]),
            }
        )
        == 4
    )


def test_decode():
    p = np.zeros((12, 12), dtype=np.float32)
    for i, j in [(0, 6), (1, 7), (0, 8), (2, 3)]:
        p[i, j] = 0.7
    edges = decode(p, 0.7)
    assert [(i, j) for i, j, _ in edges] == [(0, 6), (1, 7)]
    rng = np.random.default_rng(181)
    p = rng.random((50, 50), dtype=np.float32)
    gold = [[0, 6], [2, 7], [4, 5]]
    for t, f in zip(GRID, curve(p, gold)):
        pred = [(i, j) for i, j, _ in decode(p, t)]
        assert len(set(sum(pred, ()))) == 2 * len(pred)
        assert f == metrics(pred, gold)[0]
    assert metrics([], []) == (1, 0, 0)
    assert metrics([(2, 6)], []) == (0, 0, 0)
    assert metrics([(1, 6)], [(1, 6), (1, 7)])[0] == 2 / 3
    assert best([[0.2] * 17] * 2) == (0.2, -1, 0.9)


def test_matched_inference():
    model, h = initial(42, 8)
    other, h2 = initial(42, 8)
    assert h == h2 and all(
        torch.equal(a, b) for a, b in zip(model.parameters(), other.parameters())
    )
    model.eval()
    x = torch.randn(2, 16, 8)
    pad = torch.arange(16) >= torch.tensor([10, 16])[:, None]
    b = dict(clean=x, pad=pad, masked=torch.randn_like(x))
    p = infer(model, b)
    b["masked"].normal_()
    assert torch.equal(p, infer(model, b))
    torch.testing.assert_close(p, p.transpose(1, 2))
    torch.testing.assert_close(
        p[0, :10, :10], model(x[:1, :10], pad[:1, :10]).sigmoid()[0]
    )
    y = torch.zeros_like(p)
    loss = task(model, x, pad, y, torch.tensor(30.0))
    y[:, 1, 2] = 1
    y[0, 0, 12] = 1
    torch.testing.assert_close(loss, task(model, x, pad, y, torch.tensor(30.0)))
    x.requires_grad_()
    j, _, _ = auxiliary(
        model, predictor(8), x, b["masked"], pad, torch.tensor([[1, 2], [3, -1]])
    )
    j.backward()
    assert x.grad is None and model.project[1].weight.grad.norm() > 0


def test_disjointness():
    if not Path("manifest.json").exists():
        pytest.skip("download for split audit")
    seen = set()
    for split, m in read("manifest.json")["splits"].items():
        rows = read("raw/" + split + ".json")
        assert digest(rows) == m["hash"]
        for r in rows:
            assert (
                r["s"] not in seen
                and 40 <= len(r["s"]) <= 256
                and set(r["s"]) <= set("ACGU")
            )
            seen.add(r["s"])


def test_normalization_and_overlap_priority(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rna_jepa import data

    monkeypatch.chdir(tmp_path)
    Path("raw").mkdir()
    monkeypatch.setattr(
        data,
        "sha",
        lambda _: "5b5d7d87b37c291ef42c140ef9edf7aea29f255fa2a4fd435f776c52e93d5e99",
    )

    def row(k, c, db="." * 40):
        return dict(id=k, sequence=c * 40, secondary_structure=db)

    for split, rows in {
        "train": [
            row("c", "t"),
            row("a", "U"),
            row("b", "A"),
            row("d", "C"),
            row("e", "G"),
            row("f", "N"),
            row("g", "A", "." * 39 + "["),
        ],
        "validation": [row("v", "A"), row("w", "C")],
        "test": [row("t", "C")],
    }.items():
        pq.write_table(pa.Table.from_pylist(rows), "raw/" + split + ".parquet")
    data.prepare()
    assert [r["id"] for r in read("raw/train.json")] == ["a", "e"]
    assert read("raw/train.json")[0]["s"] == "U" * 40
    assert [r["id"] for r in read("raw/validation.json")] == ["v"]
    assert read("raw/train.excluded.json") == dict(
        b="higher_priority",
        c="duplicate",
        d="higher_priority",
        f="alphabet",
        g="structure:unclosed",
    )


def test_loss_molecule_average():
    model, _ = initial(73, 16)
    model.eval()
    x = torch.randn(2, 14, 16)
    pad = torch.arange(14) >= torch.tensor([7, 14])[:, None]
    y = torch.zeros(2, 14, 14)
    y[0, 0, 5] = 1
    w = torch.tensor(30.0)
    logits = model(x, pad)
    parts = []
    for k, n in enumerate([7, 14]):
        i, j = torch.triu_indices(n, n, offset=4)
        parts.append(
            torch.nn.functional.binary_cross_entropy_with_logits(
                logits[k, i, j], y[k, i, j], pos_weight=w
            )
        )
    torch.testing.assert_close(task(model, x, pad, y, w), sum(parts) / 2)
