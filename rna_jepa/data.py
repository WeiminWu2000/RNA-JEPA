import hashlib
import json
import random
import string
from pathlib import Path


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, x):
    p = Path(path)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=2))
    tmp.replace(p)


def read(path):
    return json.loads(Path(path).read_text())


def parse(db):
    tiers = dict(zip("([{<" + string.ascii_uppercase, ")]}>" + string.ascii_lowercase))
    stacks = {c: [] for c in tiers.values()}
    pairs = []
    for i, c in enumerate(db):
        if c in tiers:
            stacks[tiers[c]].append(i)
        elif c in stacks and stacks[c]:
            pairs.append([stacks[c].pop(), i])
        elif c != ".":
            raise ValueError("invalid or unmatched close")
    if any(stacks.values()):
        raise ValueError("unclosed")
    return sorted(pairs)


def masks(name, n):
    views = []
    for v in range(2):
        rng = random.Random(digest([name, v]))
        while True:
            left = round(n * 0.2)
            selected = set()
            while left:
                k = min(left, rng.randint(6, 12))
                options = [
                    i
                    for i in range(n - k + 1)
                    if selected.isdisjoint(range(i - 1, i + k + 1))
                ]
                if not options:
                    break
                i = rng.choice(options)
                selected.update(range(i, i + k))
                left -= k
            if not left and sorted(selected) not in views:
                views.append(sorted(selected))
                break
    return views
