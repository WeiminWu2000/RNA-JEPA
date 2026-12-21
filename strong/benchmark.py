"""Immutable GB.RNA benchmark data, external reference and two explicit scoring protocols."""

import re
import zipfile
from pathlib import Path
import numpy as np
from rna_jepa.data import parse, read, save, sha, digest
from rna_jepa.metrics import decode, metrics

ROOT = Path("strong")
RAW = ROOT / "raw"
CANON = set(["AU", "UA", "GC", "CG", "GU", "UG"])


def prepare():
    path = RAW / "rna_ss_data.zip"
    assert (
        sha(path) == "515a0711a9e05ffb658e1d0e63b84f77121eaf64717849c9925b958e483f5868"
    )
    manifest = {}
    with zipfile.ZipFile(path) as z:
        for split, folder, n in [
            ("train", "train", 10814),
            ("validation", "valid", 1300),
            ("test", "test", 1305),
        ]:
            rows = []
            for fn in sorted(z.namelist()):
                if not fn.startswith(
                    "rna_ss_data/bpRNA/" + folder + "/"
                ) or not fn.endswith(".st"):
                    continue
                s, db = [
                    line.strip()
                    for line in z.read(fn).decode().splitlines()
                    if not line.lstrip().startswith("#")
                ][:2]
                s = re.sub("[^ACGU]", "N", s.upper().replace("T", "U"))
                assert len(s) == len(db)
                rows.append(dict(id=Path(fn).stem, s=s, p=parse(db)))
            rows.sort(key=lambda r: r["id"])
            assert len(rows) == len({r["id"] for r in rows}) == n
            short = {r["id"]: r for r in read(f"raw/{split}.json")}
            overlap = [r for r in rows if r["id"] in short]
            info = dict(
                n=n,
                sha=digest(rows),
                short=len(short),
                same_seq=sum(r["s"] == short[r["id"]]["s"] for r in overlap),
                same_labels=sum(r == short[r["id"]] for r in overlap),
                max_len=max(len(r["s"]) for r in rows),
            )
            manifest[split] = info
            print(split, info)
            save(RAW / (split + ".json"), rows)
    seqs = {s: set(r["s"] for r in read(RAW / (s + ".json"))) for s in manifest}
    manifest["train_eval_intersection"] = len(
        seqs["train"] & (seqs["validation"] | seqs["test"])
    )
    manifest["valid_test_intersection"] = len(seqs["test"] & seqs["validation"])
    print(manifest["train_eval_intersection"], manifest["valid_test_intersection"])
    save(ROOT / "splits.json", manifest)


def relaxed(pred, ref):
    def expand(p):
        return {
            (i + di, j + dj)
            for i, j in p
            for di, dj in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        }

    p, r = set(map(tuple, pred)), set(map(tuple, ref))
    precision = len(p & expand(r)) / max(1, len(p))
    recall = len(r & expand(p)) / max(1, len(r))
    return (
        2 * precision * recall / (precision + recall)
        if precision + recall >= 1e-5
        else 0.0
    )


def official(prob, s, threshold):
    nt = np.frombuffer(s.encode(), dtype=np.uint8)
    allowed = np.zeros((128, 128), bool)
    for a, b in CANON:
        allowed[ord(a), ord(b)] = True
    p = np.where(allowed[nt[:, None], nt[None, :]], prob, 0.0)
    return [
        [i, j]
        for i, j, _ in decode(p, np.nextafter(np.float32(threshold), np.float32(1)))
    ]


def rows_for(split):
    rows = read(RAW / (split + ".json"))
    assert digest(rows) == read(ROOT / "splits.json")[split]["sha"]
    return sorted(rows, key=lambda r: len(r["s"]))


def summarize(rows, probs, exact, flex, short):
    result = {}
    for r, p in zip(rows, probs, strict=True):
        pred = [[i, j] for i, j, _ in decode(p, exact)]
        std = official(p, r["s"], flex)
        result[r["id"]] = dict(
            pairs=pred,
            metrics=metrics(pred, r["p"]),
            official_pairs=std,
            flex=relaxed(std, r["p"]),
        )
    full = np.mean([v["metrics"] for v in result.values()], axis=0)
    subset = np.mean([metrics(result[r["id"]]["pairs"], r["p"]) for r in short], axis=0)
    return dict(
        full_exact=full.tolist(),
        full_flexible=float(np.mean([v["flex"] for v in result.values()])),
        short_exact=subset.tolist(),
    ), result


if __name__ == "__main__":
    prepare()

# Include low probabilities because the public checkpoint uses a cutoff of 0.01.
GRID = [x / 100 for x in list(range(1, 10)) + list(range(10, 91, 5))]


def scores(prob, ref):
    edges = decode(prob, GRID[0])
    gold = set(map(tuple, ref))
    tp = np.cumsum([0] + [int((i, j) in gold) for i, j, _ in edges])
    counts = np.searchsorted(
        -np.asarray([p for _, _, p in edges]),
        -np.asarray(GRID, dtype=np.float32),
        side="right",
    )
    den = counts + len(gold)
    return np.where(den, 2 * tp[counts] / np.maximum(1, den), 1.0)
