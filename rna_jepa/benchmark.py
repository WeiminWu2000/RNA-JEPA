"""Prepare the three GenBio bpRNA splits."""

import re
import zipfile
from pathlib import Path
from rna_jepa.data import parse, read, save, sha, digest

ROOT = Path("runs")
RAW = ROOT / "raw"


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
            info = dict(
                n=n,
                sha=digest(rows),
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
    assert (
        not manifest["train_eval_intersection"]
        and not manifest["valid_test_intersection"]
    )
    assert manifest == read("evidence/splits.json")
    save(ROOT / "splits.json", manifest)


def rows_for(split):
    rows = read(RAW / (split + ".json"))
    assert digest(rows) == read(ROOT / "splits.json")[split]["sha"]
    return sorted(rows, key=lambda r: len(r["s"]))


if __name__ == "__main__":
    prepare()
