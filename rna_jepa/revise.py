"""Follow-up experiment. Original training, selection and results remain immutable."""

import math
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
import yaml
from .data import read, save, sha, digest
from .train import initialize, optimize, best, validate, sync
from .store import Store
from .model import Pair, task

ROOT = Path("revision")


def center(h, pad):
    h = F.layer_norm(h, (h.size(-1),))
    h = h.masked_fill(pad[..., None], 0)
    return h - h.sum(1, keepdim=True) / (~pad).sum(1)[:, None, None]


def stack_logits(scores, valid):
    # Include only existing neighbors (i-1,j+1) and (i+1,j-1).
    def pool(x):
        p = F.pad(x, (1, 1, 1, 1))
        return 2 * x + p[:, :-2, 2:] + p[:, 2:, :-2]

    return pool(scores * valid) / pool(valid.float()).clamp_min(1)


class Revised(Pair):
    def adapt(self, h, pad):
        return super().adapt(center(h, pad), pad)

    def scores(self, z, pad):
        n = z.shape[1]
        s = self.q(z) @ self.k(z).transpose(1, 2)
        raw = (s + s.transpose(1, 2)) / 16 + self.bias[self.bins[:n, :n]]
        eligible = self.eligible[:n, :n]
        possible = (eligible | eligible.T) & ~pad[:, None, :] & ~pad[:, :, None]
        return stack_logits(raw, possible).masked_fill(~possible, -1e4)

    def forward(self, h, pad):
        return self.scores(self.adapt(h, pad), pad)


def latent(model, head, clean, masked, pad, idx):
    b = torch.arange(len(clean), device=clean.device)[:, None]
    z = model.adapt(masked, pad)
    hidden = (torch.arange(z.size(1), device=z.device) == idx[:, :, None]).any(1)
    scores = model.scores(z, pad)[b, idx].masked_fill(hidden[:, None, :], -1e4)
    context = scores.softmax(-1) @ z
    pred = head(z[b, idx] + context)
    target = center(clean.detach(), pad)[b, idx]
    loss = 1 - F.cosine_similarity(pred, target, dim=-1)
    valid = idx >= 0
    return ((loss * valid).sum(1) / valid.sum(1)).mean(), pred, target


def strength(epoch):
    return min(epoch / 3, 1) * (
        0.5 + 0.5 * math.cos(math.pi * min(1, max(0, (epoch - 3) / 7)))
    )


@torch.no_grad()
def probe(model, head):
    h, m, pad, idx = torch.load(
        "cache/probe.pt", weights_only=True, map_location="cuda"
    )
    _, p, t = latent(model.eval(), head, h.float(), m.float(), pad, idx)
    p, t = p[idx >= 0], t[idx >= 0]
    perm = torch.randperm(len(t), generator=torch.Generator().manual_seed(722))
    return dict(
        cosine=F.cosine_similarity(p, t).mean().item(),
        shuffled=F.cosine_similarity(p, t[perm]).mean().item(),
        variance=p.var(0).mean().item(),
        target_variance=t.var(0).mean().item(),
    )


def fit(train, val, c, plan, seed, arm):
    name = ROOT / (str(seed) + arm)
    if name.with_suffix(".json").exists():
        assert read(name.with_suffix(".json"))["lock"] == sha(ROOT / "lock.json")
        return
    model, head, signature = initialize(seed, train.dim, arm)
    assert signature == read(f"results/{seed}B.json")["initial"]
    revised = Revised(train.dim).cuda()
    revised.load_state_dict(model.state_dict())
    model = revised
    opt, params = optimize(model, head, c)
    weight = torch.tensor(c["positive_weight"], device="cuda")
    total = len(train.order()) * c["epochs"]
    warm = math.ceil(total * c["warmup"])
    log = []
    original = read(f"results/{seed}B.epochs.json")
    step = 0
    for epoch in range(c["epochs"]):
        model.train()
        order = train.order(seed, epoch)
        assert digest(order) == original[epoch]["order"]
        start = sync()
        history = []
        for ids in order:
            step += 1
            scale = (
                step / warm
                if step <= warm
                else 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))
            )
            opt.param_groups[0]["lr"] = scale * c["lr"]
            opt.zero_grad(set_to_none=True)
            b = train.batch(ids, epoch % 2 if head is not None else None)
            stream = seed * 100000 + step
            torch.cuda.manual_seed(stream)
            supervised = task(model, b["clean"], b["pad"], b["y"], weight)
            loss = supervised
            aux_weight = (
                plan["aux_weight"] * strength(step * c["epochs"] / total)
                if head is not None
                else 0
            )
            if aux_weight > 0:
                torch.cuda.manual_seed(stream + 10000000)
                aux = latent(model, head, b["clean"], b["masked"], b["pad"], b["idx"])[
                    0
                ]
                loss = loss + aux_weight * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, c["clip"])
            opt.step()
            history.append(supervised.detach())
        elapsed = sync() - start
        start = sync()
        curve = validate(model, val).tolist()
        entry = dict(
            epoch=epoch + 1,
            order=digest(order),
            curve=curve,
            train_seconds=elapsed,
            validation_seconds=sync() - start,
            task=torch.stack(history).mean().item(),
            last_aux_weight=aux_weight,
        )
        assert math.isfinite(entry["task"])
        if head is not None:
            entry["diagnostics"] = probe(model, head)
        log.append(entry)
        score, neg, t = best([e["curve"] for e in log])
        if -neg == epoch + 1:
            torch.save(model.state_dict(), name.with_suffix(".tmp"))
            name.with_suffix(".tmp").replace(name.with_suffix(".pt"))
        print(
            name,
            epoch + 1,
            round(max(curve), 5),
            round(elapsed, 2),
            entry.get("diagnostics", ""),
            flush=True,
        )
        save(name.with_suffix(".epochs.json"), log)
    save(
        name.with_suffix(".json"),
        dict(
            seed=seed,
            arm=arm,
            initial=signature,
            updates=step,
            epoch=-neg,
            threshold=t,
            validation=score,
            train_seconds=sum(e["train_seconds"] for e in log),
            weights=sha(name.with_suffix(".pt")),
            lock=sha(ROOT / "lock.json"),
        ),
    )


def main():
    c = yaml.safe_load(Path("protocol.yaml").read_text())
    plan = yaml.safe_load((ROOT / "plan.yaml").read_text())
    assert c["manifest"] == read("manifest.json")
    assert all(sha("rna_jepa/" + k) == v for k, v in c["code"].items())
    lock = dict(
        base=sha("protocol.yaml"),
        plan=sha(ROOT / "plan.yaml"),
        implementation=sha(__file__),
    )
    if not (ROOT / "lock.json").exists():
        save(ROOT / "lock.json", lock)
    assert read(ROOT / "lock.json") == lock
    train, val = Store("train"), Store("validation")
    for seed in [42, 17, 73]:
        for arm in "BC":
            fit(train, val, c, plan, seed, arm)
        if seed == 42 and "screen" in sys.argv:
            break


if __name__ == "__main__":
    main()
