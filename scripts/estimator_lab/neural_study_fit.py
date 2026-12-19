"""Train on factual randomized labels and monitor a disjoint factual split."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from oci.learned_study.evidence import risk
from oci.learned_study.network import Architecture, Learner

from .confirm_models import digest


def read(root, parts, shards, valid, device):
    """Validation always consists of the first few shards in each part."""
    cfg = json.loads((root / "setup_0.json").read_text())
    if cfg["parts"] != parts or not 0 < valid < shards or valid != cfg.get("valid", valid):
        raise ValueError("invalid training plan")
    grouped = [[], []]
    for i in range(parts):
        previous = cfg["start"] + i
        plan = json.loads((root / f"setup_{i}.json").read_text())
        if plan != cfg:
            raise ValueError("configuration mismatch")
        for j in range(shards):
            path = root / f"batch_{i}_{j}.pt"
            record = torch.load(path, map_location="cpu", weights_only=True)
            if (
                record["plan"] != cfg
                or record["begin"] != previous
                or record["stop"] <= previous
                or (record["stop"] - previous) % parts
                or len(record["label"]["mean"]) != cfg["rows"]
            ):
                raise ValueError("overlapping or inconsistent records")
            previous = record["stop"]
            grouped[int(j < valid)].append(record)

    def stack(blocks, key):
        return {k: torch.cat([b[key][k] for b in blocks]).to(device) for k in blocks[0][key]}

    both = [(stack(rows, "context"), stack(rows, "label")) for rows in grouped]
    return both[0], both[1], cfg


def subset(data, idx):
    return tuple({k: v[idx] for k, v in d.items()} for d in data)


def cases(data):
    return len(data[0]["study"])


def losses(model, data):
    c, label = data
    return risk(*model(c), label)


@torch.no_grad()
def assess(model, data, weights, batch=64):
    model.eval()
    values = torch.cat(
        [losses(model, subset(data, slice(j, j + batch))) for j in range(0, cases(data), batch)]
    )
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite validation score")
    detail = values.mean(0)
    source = data[0]["study"][:, :3].T
    split = (source @ values) / source.sum(1, keepdim=True).clamp_min(1.0)
    return {
        "score": (detail @ weights).item(),
        "by_endpoint": split.tolist(),
        "risk": detail.tolist(),
    }


def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.memory)
    a.out.mkdir(exist_ok=False, parents=True)
    begin = time.monotonic()
    data, valid, plan = read(a.root, a.parts, a.shards, a.valid, device)
    if sum([a.joint, a.paired, bool(a.components)]) > 1:
        raise ValueError("select one architecture")
    if a.joint or a.paired:
        from oci.learned_study import coupling, mixture

        family = mixture if a.paired else coupling
        cfg = family.Architecture(
            steps=a.steps,
            width=a.width,
            refine=bool(plan.get("refine", False)),
            truncate=a.truncate,
        )
        net = (mixture.Paired(cfg) if a.paired else coupling.Joint(cfg)).to(device)
    elif a.components:
        from oci.learned_study import posterior

        cfg = posterior.Architecture(
            components=a.components,
            steps=a.steps,
            width=a.width,
            refine=bool(plan.get("refine", False)),
            truncate=a.truncate,
        )
        net = posterior.Components(cfg).to(device)
    else:
        if a.truncate:
            raise ValueError("gradient truncation only applies to the component model")
        cfg = Architecture(a.steps, a.width, a.damping, refine=bool(plan.get("refine", False)))
        net = Learner(cfg).to(device)
    if a.initial:
        from oci.learned_study.network import load

        other = load(a.initial)
        if other.config != cfg:
            raise ValueError("incompatible starting model")
        net.load_state_dict(other.state_dict())
    opt = torch.optim.AdamW(net.parameters(), a.rate, weight_decay=0.006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.rate * 0.1)
    weights = torch.tensor(a.loss, dtype=torch.float32, device=device)
    if min(a.loss) < 0 or not sum(a.loss) > 0:
        raise ValueError("nonnegative weights required")
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    source = {
        "examples": plan,
        "config": asdict(cfg),
        "training": settings,
        "trainer": digest(Path(__file__)),
        "initial": digest(a.initial) if a.initial else None,
    }
    (a.out / "training.json").write_text(json.dumps(source, sort_keys=True, indent=2) + "\n")
    metrics = a.out / "metrics.jsonl"
    print(
        "train",
        cases(data),
        "dev",
        cases(valid),
        "parameters",
        sum(p.numel() for p in net.parameters()),
        "data",
        round(time.monotonic() - begin, 2),
        flush=True,
    )
    best = float("inf")
    for epoch in range(a.epochs + 1):
        means = torch.zeros(4, device=device)
        largest = torch.zeros((), device=device)
        if epoch:
            net.train()
            for idx in torch.randperm(cases(data), device=device).split(a.batch):
                opt.zero_grad(set_to_none=True)
                risks = losses(net, subset(data, idx))
                objective = risks.mean(0) @ weights
                objective.backward()
                grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 0.04)
                largest = torch.maximum(grad, largest)
                opt.step()
                means += risks.detach().sum(0)
            schedule.step()
        checks = assess(net, valid, weights)
        if checks["score"] < best:
            best = checks["score"]
            net.save(a.out / "best.pt", source={**source, "epoch": epoch})
        row = {
            "epoch": epoch,
            "train": (means / cases(data)).tolist(),
            "grad": largest.item(),
            **checks,
            "elapsed": round(time.monotonic() - begin, 1),
            "running_best": best,
        }
        with metrics.open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        print(
            epoch,
            round(row["elapsed"], 1),
            round(row["score"], 7),
            round(best, 7),
            [round(z, 6) for z in checks["risk"]],
            round(row["grad"], 4),
            flush=True,
        )
    net.save(a.out / "last.pt", source={**source, "epoch": a.epochs})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--shards", type=int, default=32)
    p.add_argument("--valid", type=int, default=4)
    p.add_argument("--seed", type=int, default=9913243)
    p.add_argument("--loss", nargs=4, type=float, default=[1.0, 1.4, 1.0, 3.0])
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=42)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--damping", type=float, default=0.85)
    p.add_argument("--rate", type=float, default=0.002)
    p.add_argument("--memory", type=float, default=0.20)
    p.add_argument("--components", type=int, default=0)
    p.add_argument("--initial", type=Path)
    p.add_argument("--joint", action="store_true")
    p.add_argument("--paired", action="store_true")
    p.add_argument("--truncate", action="store_true")
    train(p.parse_args())
