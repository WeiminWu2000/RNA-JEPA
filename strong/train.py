"""Paired training with a resumable, validation-only selection path."""

import time
import math
import hashlib
import sys
import numpy as np
import yaml
import torch
from .benchmark import ROOT, RAW, GRID, read, save, scores, relaxed, official
from .network import Stem, predictor, supervised, latent
from .store import Dataset
from rna_jepa.data import sha, digest
from rna_jepa.revise import strength


def setup():
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(2)


def sync():
    torch.cuda.synchronize()
    return time.monotonic()


def config():
    c = yaml.safe_load((ROOT / "plan.yaml").read_text())
    hashes = {
        f.name: sha(f)
        for f in [
            ROOT / (k + ".py")
            for k in [
                "network",
                "features",
                "store",
                "encoder",
                "templates",
                "benchmark",
                "train",
            ]
        ]
        + [
            ROOT / "plan.yaml",
            ROOT / "heads.json",
            ROOT / "splits.json",
            ROOT / "source.sha256",
            ROOT / "reference_validation.json",
        ]
    }
    lock = ROOT / "protocol.json"
    if not lock.exists():
        save(
            lock,
            dict(
                utc=time.strftime("%FT%TZ", time.gmtime()),
                plan=c,
                hashes=hashes,
                grid=GRID,
                splits=read(ROOT / "splits.json"),
            ),
        )
    reg = read(lock)
    assert reg["hashes"] == hashes and reg["plan"] == c and reg["grid"] == GRID
    return c


def make(seed, arm):
    torch.manual_seed(seed)
    model = Stem()
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().numpy().tobytes())
    signature = h.hexdigest()
    torch.manual_seed(seed + 5000)
    head = predictor().cuda() if arm == "C" else None
    return model.cuda().to(memory_format=torch.channels_last), head, signature


def micro(b, pixels):
    n = b["code"].size(1)
    count = len(b["code"])
    size = max(1, pixels // (n * n))
    for i in range(0, count, size):
        yield {k: v[i : i + size] for k, v in b.items()}


@torch.no_grad()
def predict(model, ds, c):
    model.eval()
    probs = []
    for k in range(len(ds.data)):
        group, b = ds.batch(k)
        p = []
        for chunk in micro(b, c["micro_pixels"] * 2):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p.append(model(chunk).float().sigmoid())
        p = torch.cat(p).cpu().numpy()
        for r, y in zip(group, p, strict=True):
            n = len(r["s"])
            probs.append(y[:n, :n].copy())
    return probs


def flexible_curve(p, r):
    filtered = official(p, r["s"], GRID[0])
    gold = r["p"]
    # Lower thresholds only append to the greedy matching.
    probs = np.array([p[i, j] for i, j in filtered], dtype=np.float32)
    count = np.searchsorted(-probs, -np.array(GRID, dtype=np.float32), side="left")
    values = {n: relaxed(filtered[:n], gold) for n in set(count)}
    return [values[n] for n in count]


def choose(history):
    return max(
        (value, -e["epoch"], t)
        for e in history
        for value, t in zip(e["exact"], GRID, strict=True)
    )


def fit(c, train, val, seed, arm, *, output=ROOT, objective=None):
    name = output / f"{seed}{arm}"
    if name.with_suffix(".json").exists():
        result = read(name.with_suffix(".json"))
        assert result["protocol"] == sha(output / "protocol.json") and result[
            "weights"
        ] == sha(name.with_suffix(".pt"))
        return result
    model, head, initial = make(seed, arm)
    params = list(model.parameters()) + (
        [] if head is None else list(head.parameters())
    )
    opt = torch.optim.AdamW(params, lr=c["lr"], weight_decay=c["decay"], fused=True)
    total = len(train.data) * c["epochs"]
    warm = math.ceil(total * c["warmup"])
    history = []
    resume = RAW / (output.name + "-" + name.name + ".resume.pt")
    if resume.exists():
        checkpoint = torch.load(resume, weights_only=True, map_location="cpu")
        assert checkpoint["protocol"] == sha(output / "protocol.json")
        model.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["opt"])
        if head is not None:
            head.load_state_dict(checkpoint["head"])
        history = checkpoint["history"]
    for epoch in range(len(history), c["epochs"]):
        model.train()
        order = train.order(seed, epoch)
        start = sync()
        log = []
        for j, k in enumerate(order):
            step = epoch * len(order) + j + 1
            scale = (
                step / warm
                if step <= warm
                else 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))
            )
            opt.param_groups[0]["lr"] = c["lr"] * scale
            coef = c["aux"] * strength(step / len(order)) if head is not None else 0.0
            opt.zero_grad(set_to_none=True)
            group, batch = train.batch(k, epoch % 2 if coef else None)
            for chunk, b in enumerate(micro(batch, c["micro_pixels"])):
                stream = seed * 1000000 + step * 32 + chunk
                torch.cuda.manual_seed(stream)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    p = model(b)
                    ce = supervised(p, b)
                    aux = p.new_zeros(())
                    if coef:
                        torch.cuda.manual_seed(stream + 100000000)
                        aux = (
                            latent(model, head, b)[0]
                            if objective is None
                            else objective(model, head, b, p.detach())[0]
                        )
                    loss = (ce + coef * aux) * (len(b["clean"]) / len(group))
                loss.backward()
                log.append(torch.stack([ce.detach(), aux.detach()]))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if j % 100 == 0:
                print(name, epoch + 1, j, round(sync() - start, 1), flush=True)
        elapsed = sync() - start
        start = sync()
        probs = predict(model, val, c)
        curve = np.mean(
            [scores(p, r["p"]) for r, p in zip(val.rows, probs, strict=True)], axis=0
        ).tolist()
        ce, jepa = torch.stack(log).mean(0).tolist()
        assert np.isfinite([ce, jepa]).all()
        history.append(
            dict(
                epoch=epoch + 1,
                order=digest(order),
                exact=curve,
                train_seconds=elapsed,
                task=ce,
                aux=jepa,
            )
        )
        value, neg, t = choose(history)
        if -neg == epoch + 1:
            torch.save(model.state_dict(), name.with_suffix(".tmp"))
            name.with_suffix(".tmp").replace(name.with_suffix(".pt"))
            flex = np.mean(
                [flexible_curve(p, r) for r, p in zip(val.rows, probs, strict=True)],
                axis=0,
            ).tolist()
            history[-1]["flex"] = flex
        history[-1]["validation_seconds"] = sync() - start
        print(
            name,
            "epoch",
            epoch + 1,
            "validation",
            round(max(curve), 6),
            "best",
            round(value, 6),
            "train",
            round(elapsed, 2),
            "loss",
            ce,
            jepa,
            flush=True,
        )
        save(name.with_suffix(".epochs.json"), history)
        torch.save(
            dict(
                model=model.state_dict(),
                opt=opt.state_dict(),
                head=head.state_dict() if head else None,
                history=history,
                protocol=sha(output / "protocol.json"),
            ),
            resume.with_suffix(".tmp"),
        )
        resume.with_suffix(".tmp").replace(resume)
    value, neg, t = choose(history)
    flex, ft = max(zip(history[-neg - 1]["flex"], GRID))
    state = dict(
        seed=seed,
        arm=arm,
        initial=initial,
        validation=value,
        epoch=-neg,
        threshold=t,
        flex=flex,
        flex_threshold=ft,
        weights=sha(name.with_suffix(".pt")),
        protocol=sha(output / "protocol.json"),
        train_seconds=sum(e["train_seconds"] for e in history),
        updates=total,
        trainable=sum(p.numel() for p in params),
    )
    save(name.with_suffix(".json"), state)
    resume.unlink(missing_ok=True)
    return state


def main():
    setup()
    c = config()
    train, val = Dataset("train"), Dataset("validation")
    print("batches", len(train.data), len(val.data), flush=True)
    for seed in c["seeds"]:
        for arm in "BC":
            print(fit(c, train, val, seed, arm), flush=True)
        if "pilot" in sys.argv:
            break


if __name__ == "__main__":
    main()
