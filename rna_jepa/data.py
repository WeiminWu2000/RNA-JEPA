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


def prepare():
    import pyarrow.parquet as pq

    manifest = dict(
        dataset="multimolecule/bprna-spot-0",
        revision="bc442aa870183cb0bf059f3f1f83ae22fca5c032",
        terms="AGPL-3.0-or-later per component README. Preserve notices and provide corresponding source under applicable terms. Cite Chen & Zhu, MultiMolecule doi:10.5281/zenodo.12638419 and Singh et al. 2019.",
        model="cuhkaih/rnafm@91d4a46d28d8054a7b429955e8fc0c253ba0afd6 RNA-FM_pretrained.pth (MIT per upstream table)",
        checkpoint=sha("raw/RNA-FM_pretrained.pth"),
        splits={},
    )
    assert (
        manifest["checkpoint"]
        == "5b5d7d87b37c291ef42c140ef9edf7aea29f255fa2a4fd435f776c52e93d5e99"
    )
    higher = set()
    for split, source in [("test", "TS0"), ("validation", "VL0"), ("train", "TR0")]:
        path = f"raw/{split}.parquet"
        t = pq.read_table(path)
        assert all(
            str(t.schema.field(c).type) == "string"
            for c in ("id", "sequence", "secondary_structure")
        )
        rows = sorted(t.to_pylist(), key=lambda r: r["id"])
        assert len({r["id"] for r in rows}) == len(rows)
        rejects = {}
        kept = []
        seen = set()
        stages = ["alphabet", "length", "structure", "duplicate", "higher_priority"]
        for r in rows:
            s = r["sequence"].upper().replace("T", "U")
            db = r["secondary_structure"]
            try:
                if set(s) - set("ACGU"):
                    raise ValueError("alphabet")
                if not 40 <= len(s) <= 256:
                    raise ValueError("length")
                if len(db) != len(s):
                    raise ValueError("structure:length mismatch")
                try:
                    pairs = parse(db)
                except ValueError as e:
                    raise ValueError("structure:" + str(e))
                if s in seen:
                    raise ValueError("duplicate")
                seen.add(s)
                if s in higher:
                    raise ValueError("higher_priority")
                kept.append(dict(id=r["id"], s=s, p=pairs))
            except ValueError as e:
                rejects[r["id"]] = str(e)
        higher.update(seen)
        counts = {"raw": len(rows), "normalized": len(rows)}
        n = len(rows)
        for stage in stages:
            n -= sum(x.split(":")[0] == stage for x in rejects.values())
            counts[stage] = n
        assert n == len(kept)
        print(split, counts)
        save(f"raw/{split}.json", kept)
        save(f"raw/{split}.excluded.json", rejects)
        manifest["splits"][split] = dict(
            source=source,
            schema=str(t.schema),
            raw_sha=sha(path),
            counts=counts,
            hash=digest(kept),
            outside=sum(j - i < 4 for r in kept for i, j in r["p"]),
        )
    save("manifest.json", manifest)


if __name__ == "__main__":
    prepare()
