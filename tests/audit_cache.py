"""Optional full audit of saved inputs. Invoke with python -m tests.audit_cache."""

from pathlib import Path
import torch
from rna_jepa.cache import batches, key
from rna_jepa.data import masks, read, digest


def main():
    index = read("cache/index.json")
    manifest = read("manifest.json")
    assert digest(manifest) == index["manifest"]
    dim = read("results/probe.json")["dim"]
    for split, files in index["splits"].items():
        count = 0
        for rows, name in zip(batches(split), files, strict=True):
            data, views = torch.load(
                Path("cache") / name, map_location="cpu", weights_only=True
            )
            expected = [
                masks(r["id"], len(r["s"])) if split == "train" else [] for r in rows
            ]
            assert (
                views == expected
                and key(manifest["checkpoint"], rows, expected) + ".pt" == name
            )
            lengths = [len(r["s"]) for r in rows]
            assert len(data) == (3 if split == "train" else 1)
            for h in data:
                assert (
                    h.shape == (sum(lengths), dim)
                    and h.dtype == torch.float16
                    and torch.isfinite(h).all()
                )
            if split == "train":
                for clean, a, b in zip(*(h.split(lengths) for h in data)):
                    assert (
                        not torch.equal(clean, a)
                        and not torch.equal(clean, b)
                        and not torch.equal(a, b)
                    )
            count += len(rows)
        assert count == manifest["splits"][split]["counts"]["higher_priority"]
        print(split, count, len(files), "shards verified", flush=True)


if __name__ == "__main__":
    main()
