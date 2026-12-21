import numpy as np

GRID = [i / 100 for i in range(10, 91, 5)]


def decode(prob, threshold):
    # Flat row-major indices and a stable sort preserve lexicographic ties.
    n = len(prob)
    candidates = np.flatnonzero(np.triu(prob >= threshold, k=4))
    p = prob.ravel()[candidates]
    used = set()
    chosen = []
    for k in np.argsort(-p, kind="stable"):
        i, j = divmod(int(candidates[k]), n)
        if i not in used and j not in used:
            used.update((i, j))
            chosen.append((i, j, float(p[k])))
    return chosen


def metrics(pred, ref):
    pred, ref = set(map(tuple, pred)), set(map(tuple, ref))
    tp = len(pred & ref)
    return (
        2 * tp / (len(pred) + len(ref)) if pred or ref else 1.0,
        tp / len(pred) if pred else 0.0,
        tp / len(ref) if ref else 0.0,
    )


def curve(prob, ref):
    edges = decode(prob, GRID[0])
    gold = set(map(tuple, ref))
    tp = np.cumsum([0] + [int((i, j) in gold) for i, j, _ in edges])
    counts = np.searchsorted(
        -np.array([p for _, _, p in edges]),
        -np.asarray(GRID, dtype=np.float32),
        side="right",
    )
    den = counts + len(gold)
    return np.where(den, 2 * tp[counts] / np.maximum(1, den), 1.0)
