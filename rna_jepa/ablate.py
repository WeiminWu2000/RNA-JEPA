"""Validation only. Isolate inference-time stem averaging on unchanged checkpoints."""

import torch
from .data import read, save, sha
from .train import best, validate
from .model import Pair
from .revise import Revised, ROOT
from .store import Store


class PoolOnly(Revised):
    adapt = Pair.adapt


class CenterOnly(Revised):
    forward = Pair.forward


def main():
    val = Store("validation")
    report = {}
    for seed in [17, 42, 73]:
        row = {}
        for directory, variants in [
            ("results", {"original": Pair, "add_pooling": PoolOnly}),
            ("revision", {"revised": Revised, "remove_pooling": CenterOnly}),
        ]:
            name = f"{directory}/{seed}B"
            state = read(name + ".json")
            assert sha(name + ".pt") == state["weights"]
            params = torch.load(name + ".pt", weights_only=True)
            for label, cls in variants.items():
                model = cls(val.dim).cuda()
                model.load_state_dict(params)
                curve = validate(model, val)
                score, _, threshold = best([curve])
                if label in ("original", "revised"):
                    assert abs(score - state["validation"]) < 1e-6
                row[label] = dict(validation=float(score), threshold=threshold)
        report[str(seed)] = row
        print(seed, row, flush=True)
    save(ROOT / "ablation.json", report)


if __name__ == "__main__":
    main()
