import math
import time
import hashlib
from pathlib import Path
import yaml
import numpy as np
import torch
import torch.nn.functional as F
from .data import read, save, digest, sha
from .store import Store
from .model import Pair, predictor, auxiliary, task, infer
from .metrics import curve, GRID


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def initial(seed, d):
    torch.manual_seed(seed)
    model = Pair(d)
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().numpy().tobytes())
    return model, h.hexdigest()


def initialize(seed, d, arm):
    model, signature = initial(seed, d)
    torch.manual_seed(seed + 10000)
    head = predictor(d).cuda() if arm == "C" else None
    return model.cuda(), head, signature


def optimize(model, head, config):
    params = list(model.parameters()) + (
        [] if head is None else list(head.parameters())
    )
    return torch.optim.AdamW(
        params, lr=config["lr"], weight_decay=config["weight_decay"], fused=True
    ), params


def update(model, head, opt, params, b, weight, config, seed):
    opt.zero_grad(set_to_none=True)
    torch.cuda.manual_seed(seed)
    loss = task(model, b["clean"], b["pad"], b["y"], weight)
    if head is not None:
        torch.cuda.manual_seed(seed + 10000000)
        loss = (
            loss
            + config["auxiliary_weight"]
            * auxiliary(model, head, b["clean"], b["masked"], b["pad"], b["idx"])[0]
        )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, config["clip"])
    opt.step()
    return loss.detach()


@torch.no_grad()
def predictions(model, store):
    model.eval()
    for ids in store.order():
        prob = infer(model, store.batch(ids)).cpu().numpy()
        for i, p in zip(ids, prob):
            n = store.length[i]
            yield store.rows[i], p[:n, :n]


def validate(model, val):
    return np.mean([curve(p, r["p"]) for r, p in predictions(model, val)], axis=0)


def monitor(model, head):
    clean, masked, pad, idx = torch.load(
        "cache/probe.pt", map_location="cuda", weights_only=True
    )
    with torch.no_grad():
        _, p, t = auxiliary(model.eval(), head, clean.float(), masked.float(), pad, idx)
        p, t = p[idx >= 0], t[idx >= 0]
        shuffled = torch.randperm(len(t), generator=torch.Generator().manual_seed(722))
        return dict(
            cosine=F.cosine_similarity(p, t).mean().item(),
            shuffled=F.cosine_similarity(p, t[shuffled]).mean().item(),
            variance=p.var(0).mean().item(),
            target_variance=t.var(0).mean().item(),
        )


def register(train, val, config, weight):
    model, head, _ = initialize(42, train.dim, "C")
    opt, params = optimize(model, head, config)
    b = train.batch(train.order()[-2], 0)
    j = auxiliary(model, head, b["clean"], b["masked"], b["pad"], b["idx"])[0]
    j.backward()
    norm = sum(p.grad.norm().item() for p in model.project.parameters())
    assert (
        norm > 0
        and not b["clean"].requires_grad
        and not read("results/probe.json")["teacher_grads"]
    )
    durations = []
    for step, ids in enumerate(train.order(42)[:21]):
        start = sync()
        update(model, head, opt, params, train.batch(ids, 0), weight, config, step)
        durations.append(sync() - start)
    start = sync()
    validate(model, val)
    seconds = sync() - start
    projection = (seconds + np.mean(durations[1:]) * len(train.order())) * 72
    print("Projected hours", projection / 3600, flush=True)
    assert projection < 18 * 3600
    config.update(
        manifest=read("manifest.json"),
        probe=read("results/probe.json"),
        grid=GRID,
        cache_seconds=read("cache/index.json")["seconds"],
        positive_weight=weight.item(),
        gradient_norm=norm,
        validation_seconds=seconds,
        mean_C_step_seconds=float(np.mean(durations[1:])),
        projected_hours=float(projection / 3600),
        registered_utc=time.strftime("%FT%TZ", time.gmtime()),
        code={
            p.name: sha(p)
            for p in Path("rna_jepa").glob("*.py")
            if p.name
            in [
                "train.py",
                "data.py",
                "model.py",
                "metrics.py",
                "cache.py",
                "diagnostic.py",
                "store.py",
                "evaluate.py",
            ]
        },
    )
    with open("protocol.yaml", "x") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def best(curves):
    return max(
        (score, -epoch, t)
        for epoch, scores in enumerate(curves, 1)
        for t, score in zip(GRID, scores, strict=True)
    )


def run(train, val, c, weight, seed, arm):
    name = f"results/{seed}{arm}"
    if Path(name + ".json").exists():
        assert read(name + ".json")["protocol"] == sha("protocol.yaml")
        return
    model, head, signature = initialize(seed, train.dim, arm)
    opt, params = optimize(model, head, c)
    total = len(train.order()) * c["epochs"]
    warm = math.ceil(total * c["warmup"])
    log = []
    step = 0
    for epoch in range(c["epochs"]):
        model.train()
        order = train.order(seed, epoch)
        start = sync()
        losses = []
        for ids in order:
            step += 1
            scale = (
                step / warm
                if step <= warm
                else 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))
            )
            opt.param_groups[0]["lr"] = scale * c["lr"]
            b = train.batch(ids, epoch % 2 if head is not None else None)
            losses.append(
                update(model, head, opt, params, b, weight, c, seed * 100000 + step)
            )
        elapsed = sync() - start
        start = sync()
        scores = validate(model, val).tolist()
        entry = dict(
            epoch=epoch + 1,
            order=digest(order),
            train_seconds=elapsed,
            validation_seconds=sync() - start,
            loss=torch.stack(losses).mean().item(),
            curve=scores,
        )
        assert math.isfinite(entry["loss"])
        if head is not None:
            entry["diagnostics"] = monitor(model, head)
        log.append(entry)
        score, neg, t = best([e["curve"] for e in log])
        if -neg == epoch + 1:
            torch.save(model.state_dict(), name + ".tmp")
            Path(name + ".tmp").replace(name + ".pt")
        print(
            name,
            epoch + 1,
            round(max(scores), 5),
            round(elapsed, 2),
            entry.get("diagnostics", ""),
            flush=True,
        )
        save(name + ".epochs.json", log)
    save(
        name + ".json",
        dict(
            seed=seed,
            arm=arm,
            initial=signature,
            trainable=sum(p.numel() for p in params),
            frozen=c["probe"]["frozen"],
            updates=step,
            epoch=-neg,
            threshold=t,
            validation=score,
            train_seconds=sum(e["train_seconds"] for e in log),
            weights=sha(name + ".pt"),
            protocol=sha("protocol.yaml"),
            peak_bytes=torch.cuda.max_memory_allocated(),
        ),
    )


def main():
    c = yaml.safe_load(Path("config.yaml").read_text())
    train, val = Store("train"), Store("validation")
    pos = sum(j - i >= 4 for r in train.rows for i, j in r["p"])
    all_pairs = sum((n - 3) * (n - 4) // 2 for n in train.length)
    weight = torch.tensor(
        min(30.0, (all_pairs - pos) / max(1, pos)), device="cuda", dtype=torch.float32
    )
    if not Path("protocol.yaml").exists():
        register(train, val, c, weight)
    protocol = yaml.safe_load(Path("protocol.yaml").read_text())
    assert all(protocol[k] == v for k, v in c.items())
    assert protocol["manifest"] == read("manifest.json")
    assert all(sha("rna_jepa/" + k) == v for k, v in protocol["code"].items())
    for seed in c["seeds"]:
        for arm in c["arms"]:
            run(train, val, protocol, weight, seed, arm)


if __name__ == "__main__":
    main()
