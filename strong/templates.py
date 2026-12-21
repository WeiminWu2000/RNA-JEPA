"""Leave-one-sequence-out template features built exclusively from TR0."""

import numpy as np
import parasail
from sklearn.feature_extraction.text import TfidfVectorizer
from .benchmark import RAW, rows_for
from rna_jepa.data import digest

MATRIX = parasail.matrix_create("ACGUN", 2, -1)


def aligned(query, source):
    result = parasail.nw_trace_striped_16(query, source, 4, 1, MATRIX)
    t = result.traceback
    a, b = t.query, t.ref
    x = np.frombuffer(a.encode(), dtype=np.uint8)
    y = np.frombuffer(b.encode(), dtype=np.uint8)
    match = ((x == y) & (x != 78)).astype(np.float32)
    mapping = np.where(x != 45, (x != 45).cumsum() - 1, -1)[y != 45]
    local = np.convolve(match, np.ones(9) / 9, mode="same")[y != 45]
    return match.mean(), mapping, local


def features(r, train, candidates):
    q = r["s"]
    results = []
    for k in candidates:
        src = train[k]
        if q == src["s"]:
            continue
        ident, mapping, local = aligned(q, src["s"])
        results.append((ident, k, mapping, local))
    results.sort(key=lambda z: (-z[0], z[1]))
    a = {}
    for rank, (ident, k, ix, local) in enumerate(results[:12]):
        for i, j in train[k]["p"]:
            lft, rgt = int(ix[i]), int(ix[j])
            if lft < 0 or rgt - lft < 4:
                continue
            v = a.setdefault((lft, rgt), [0.0, 0.0, 0.0, 0.0])
            v[0] = max(v[0], float(ident))
            v[1] += 1 / 12
            v[2] = max(v[2], float(local[i] + local[j]) / 2)
            if rank == 0:
                v[3] = 1.0
    return [[i, j, *v] for (i, j), v in a.items()]


def main():
    train = rows_for("train")
    vector = TfidfVectorizer(
        analyzer="char", ngram_range=(5, 6), lowercase=False, dtype=np.float32
    )
    database = vector.fit_transform(r["s"] for r in train).T.tocsr()
    lengths = np.array([len(r["s"]) for r in train])
    for split in ["train", "validation", "test"]:
        rows = rows_for(split)
        outputs = []
        for i in range(0, len(rows), 128):
            group = rows[i : i + 128]
            sim = (vector.transform(r["s"] for r in group) @ database).toarray()
            for r, v in zip(group, sim):
                n = len(r["s"])
                v *= np.minimum(n / lengths, lengths / n)
                candidates = np.argsort(-v, kind="stable")[:32]
                pairs = features(dict(s=r["s"]), train, candidates)
                outputs.append(np.asarray(pairs, np.float32).reshape(-1, 6))
            if i % 1024 == 0:
                print(split, i, flush=True)
        np.savez(
            RAW / (split + ".templates.npz"),
            pairs=np.concatenate(outputs),
            sizes=[len(x) for x in outputs],
            split=digest(rows),
            library=digest(train),
        )


if __name__ == "__main__":
    main()
