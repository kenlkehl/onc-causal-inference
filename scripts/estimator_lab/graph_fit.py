"""Fit a shared measurement combiner on randomized response associations."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.learned_axes.attention import Axis, Config, value


def batches(a, ids):
    features = []
    matrices = []
    target = []
    for i in ids:
        with np.load(a.data / (str(i) + ".npz")) as f:
            t = torch.as_tensor(f["target"], device=a.device)
            c = torch.as_tensor(f["corr"], device=a.device)
            x = torch.as_tensor(f["features"], device=a.device)
        if t.shape != (len(c), 2, c.size(1), c.size(2)) or len(x) != len(c):
            raise ValueError("malformed graph file")
        # Give the populations approximately equal influence even when
        # response associations are weaker or spread over more columns.
        features.append(x)
        matrices.append(c)
        target.append(t / t[:, :, 0, 0].abs().mean().clamp_min(1.0e-6))
    return tuple(torch.cat(v) for v in (features, matrices, target))


def score(net, batch):
    x, c, t = batch
    weights = net(x, c)
    gain = value(weights, t) - t[:, :, 0, 0]
    anchor = (weights * c[:, 0]).sum(-1)
    return torch.cat([gain, anchor[:, None]], 1)


@torch.no_grad()
def metrics(net, panels, a):
    net.eval()
    scores = torch.cat(
        [score(net, z) for z in zip(*(v.split(a.batch) for v in panels), strict=True)]
    )
    d, p, r = scores.mean(0)
    return float(d + a.effect * p), [round(float(k), 6) for k in (d, p, r)]


def train(a):
    if a.rate <= 0 or min(a.epochs, a.batch) < 1 or a.effect < 0:
        raise ValueError("invalid training parameters")
    start = time.monotonic()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.08)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(a.seed)
    info = json.loads((a.data / "info.json").read_text())
    if set(info["fit"]) & set(info["hold"]):
        raise ValueError("overlapping fitting and stopping panels")
    tr = batches(a, info["fit"])
    va = batches(a, info["hold"])
    net = Axis(Config(a.width, a.heads, a.limit, a.dropout)).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.rate, weight_decay=0.02)
    print(
        "training",
        len(tr[0]),
        "validation",
        len(va[0]),
        "parameters",
        sum(p.numel() for p in net.parameters()),
        flush=True,
    )
    a.out.mkdir(exist_ok=False, parents=True)
    best = -float("inf")
    with (a.out / "trace.jsonl").open("x") as log:
        for epoch in range(a.epochs + 1):
            if epoch:
                net.train()
                for rows in torch.randperm(len(tr[0]), device=a.device).split(a.batch):
                    opt.zero_grad(set_to_none=True)
                    val = score(net, tuple(v[rows] for v in tr))
                    loss = -(val[:, 0] + a.effect * val[:, 1]).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
                    opt.step()
            cur, vg = metrics(net, va, a)
            _, tg = metrics(net, tr, a)
            if cur > best:
                best = cur
                checkpoint = net.record(
                    dict(info, seed=a.seed, effect=a.effect, epoch=epoch, validation=vg)
                )
                torch.save(checkpoint, a.out / "best.pt")
            log.write(
                json.dumps(
                    {"epoch": epoch, "train": tg, "val": vg, "score": cur, "best": best},
                    allow_nan=False,
                )
                + "\n"
            )
            log.flush()
            if epoch % 5 == 0:
                print(
                    epoch,
                    round(time.monotonic() - start, 1),
                    tg,
                    vg,
                    round(cur, 5),
                    round(best, 5),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--limit", type=float, default=0.75)
    p.add_argument("--dropout", type=float, default=0.08)
    p.add_argument("--rate", type=float, default=0.001)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--effect", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=890035)
    p.add_argument("--device", default="cpu")
    train(p.parse_args())
