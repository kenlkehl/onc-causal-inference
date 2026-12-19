"""Train a probabilistic measurement prior from auxiliary randomized tasks."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.utility import WIDTH, Utility


def group(path, i, target, device):
    with np.load(path / (str(i) + ".npz"), allow_pickle=False) as f:
        x = torch.as_tensor(f["profile"], device=device)
        y = torch.as_tensor(f[target], device=device)
    if (
        x.shape != (len(y), WIDTH)
        or y.shape != (len(x), 2, 3, 3)
        or not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
    ):
        raise ValueError("invalid per-unit training data")
    return x, y


def run(a):
    torch.set_num_threads(1)
    start = time.monotonic()
    if min(a.steps, a.every, a.batch, a.patience) < 1 or not 0 < a.lr < 0.1:
        raise ValueError("invalid optimization")
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.12)
    info = json.loads((a.data / "info.json").read_text())
    if not info.get("paired") or set(info["fit"]) & set(info["hold"]):
        raise ValueError("need disjoint groups and paired assessment")
    tr = [group(a.data, i, a.target, device) for i in info["fit"]]
    va = [group(a.data, i, a.target, device) for i in info["hold"]]
    x = torch.cat([f for f, _ in tr])
    y = torch.cat([v for _, v in tr])
    center = x.mean(0)
    scale = x.std(0, correction=0).clamp_min(0.02)
    target_scale = y.square().mean((0, 2, 3)).sqrt().clamp_min(1.0e-6)
    x = ((x - center) / scale).clip(-6, 6)
    y = y / target_scale[None, :, None, None]
    valid = [
        (((f - center) / scale).clip(-6, 6), v / target_scale[None, :, None, None]) for f, v in va
    ]
    config = {
        "width": a.width,
        "dropout": a.dropout,
        "inputs": WIDTH if not a.simple else WIDTH - 24,
    }
    model = Utility(**config).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=a.lr, weight_decay=0.025, fused=device.type == "cuda"
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr / 10.0)
    a.out.mkdir(parents=True, exist_ok=False)
    best = -np.inf
    chosen = 0
    print("targets", a.target, "train", len(y), "scales", target_scale.tolist(), flush=True)
    for step in range(a.steps + 1):
        if step:
            model.train()
            ix = torch.randint(len(y), (a.batch,), device=device)
            estimate = model(x.index_select(0, ix))
            val = y.index_select(0, ix)
            loss = (estimate - val).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if step % a.every == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                components = []
                for xv, yv in valid:
                    p = model(xv)
                    gain = (2 * p * yv - p.square()).mean((0, 2, 3))
                    components.append(gain)
                gains = torch.stack(components).cpu().numpy()
                score = float(gains.mean())
                if not np.isfinite(score):
                    raise FloatingPointError("invalid study loss")
                print(
                    "step",
                    step,
                    "gain",
                    np.round(gains.mean(0), 6),
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
                if score > best:
                    chosen = step
                    best = score
                    meta = {
                        "info": info,
                        "config": config,
                        "controls": {k: v for k, v in vars(a).items() if not isinstance(v, Path)},
                        "selected": step,
                        "valid": gains.tolist(),
                    }
                    tmp = a.out / "best.partial"
                    torch.save(
                        {
                            "meta": meta,
                            "center": center.cpu(),
                            "scale": scale.cpu(),
                            "target_scale": target_scale.cpu(),
                            "weights": {k: v.cpu() for k, v in model.state_dict().items()},
                        },
                        tmp,
                    )
                    tmp.replace(a.out / "best.pt")
                    (a.out / "best.json").write_text(
                        json.dumps(meta, indent=2, allow_nan=False) + "\n"
                    )
                if step - chosen >= a.every * a.patience:
                    break
    print("selected", chosen, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/utility_paired"))
    p.add_argument("--target", choices=["marginal", "additional"], default="additional")
    p.add_argument("--simple", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dropout", type=float, default=0.12)
    p.add_argument("--lr", type=float, default=0.002)
    for flag, value in {
        "seed": 503329,
        "width": 64,
        "steps": 3000,
        "every": 150,
        "patience": 6,
        "batch": 2048,
    }.items():
        p.add_argument("--" + flag, type=int, default=value)
    run(p.parse_args())
