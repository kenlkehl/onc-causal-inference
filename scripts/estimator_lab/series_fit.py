"""Teach a neural temporal reader patient variation seen in independent trials."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.learned_axes.reader import held_risk, loss
from oci.note_learning.relative import packs
from oci.trajectory_learning import encoder
from oci.trajectory_learning.observations import Records
from oci.trajectory_learning.panel import Scale, Store

from .confirm_models import digest
from .raw_histories import split
from .sequence_trials import digest as people


def partitions(groups):
    ref = []
    tr = []
    va = []
    rng = np.random.default_rng(19351)
    offset = 0
    for _, rows in groups:
        n = len(rows)
        order = rng.permutation(n) + offset
        u, v = round(0.05 * n), round(0.15 * n)
        ref.append(order[:u])
        va.append(order[u:v])
        tr.append(order[v:])
        offset += n
    ids = np.concatenate([p for _, p in groups])
    site = np.repeat(np.arange(len(groups)), [len(p) for _, p in groups])
    if len(ids) != len(np.unique(ids)):
        raise ValueError("duplicate patient history")
    return ids, site, np.concatenate(ref), np.concatenate(tr), np.concatenate(va)


def data(a):
    cohorts = split(a.root, "auxiliary")
    ids, site, r, tr, va = partitions(cohorts)
    with np.load(a.labels) as f:
        info = json.loads(str(f["info"]))
        if info["partitions"] != people(np.r_[tr, va, site]) or not 1 <= a.count <= info["rank"]:
            raise ValueError("wrong person split or task count")
        y = f["labels"][:, : a.count].copy()
        if y.shape != (len(ids), a.count) or not np.isfinite(y).all():
            raise ValueError("invalid training targets")
    for key, idx in [("train", tr), ("valid", va), ("ref", r)]:
        if people(ids[idx]) != info[key + "_sha"]:
            raise ValueError("misaligned records")
    files = [a.data / "auxiliary" / (k + ".npz") for k, _ in cohorts]
    info.update(
        inputs={f.name: digest(f) for f in files},
        labels=digest(a.labels),
        targets=a.count,
        implementation={
            f.name: digest(f) for f in [Path(__file__), *Path(encoder.__file__).parent.glob("*.py")]
        },
    )
    records = [Records.load(f, g[1]) for f, g in zip(files, cohorts, strict=True)]
    train = np.zeros(len(site), bool)
    train[tr] = True
    masks = np.split(train, np.cumsum([obs.n for obs in records])[:-1])
    scale = Scale.fit(records, masks)
    return (
        info,
        scale,
        Store(records, scale, a.device),
        tr,
        va,
        site,
        torch.as_tensor(y, dtype=torch.float32, device=a.device),
    )


@torch.no_grad()
def assess(net, store, val, site, target, batch):
    net.eval()
    output = torch.cat([net(store.batch(val[i : i + batch])) for i in range(0, len(val), batch)])
    expected = target.index_select(0, torch.as_tensor(val, device=store.device))
    return held_risk(output, expected, torch.as_tensor(site[val], device=store.device))


def run(a):
    start = time.monotonic()
    if not (a.epochs > 0 and 0 < a.rate < 0.1 and a.patience >= 1 and a.batch >= 3):
        raise ValueError("invalid fit parameters")
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    gpu = torch.device(a.device).type == "cuda"
    if gpu:
        torch.cuda.set_per_process_memory_fraction(0.21)
    a.out.mkdir(exist_ok=False, parents=True)
    info, scale, store, tr, va, site, target = data(a)
    print(
        "people",
        store.n,
        "events",
        len(store.key),
        "channels",
        store.p,
        "seconds",
        round(time.monotonic() - start, 1),
        flush=True,
    )
    cfg = encoder.Config(store.p, a.count, dropout=a.dropout)
    net = encoder.Encoder(cfg).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.rate, weight_decay=0.01, fused=gpu)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=a.epochs, eta_min=0.10 * a.rate
    )
    best = float("inf")
    chosen = 0
    for epoch in range(a.epochs + 1):
        total = 0.0
        if epoch:
            net.train()
            accum = torch.zeros((), device=a.device)
            batches = packs(tr, site, a.batch, seed=a.seed + epoch)
            for j, ids in enumerate(batches):
                opt.zero_grad(set_to_none=True)
                out = net(store.batch(ids))
                expected = target.index_select(0, torch.as_tensor(ids, device=store.device))
                risk = loss(out, expected).mean()
                risk.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.3)
                opt.step()
                accum += risk.detach() * len(ids)
                if j == 0 or (j + 1) % 100 == 0:
                    print(
                        "fit",
                        epoch,
                        j + 1,
                        len(batches),
                        round(float(risk.detach()), 6),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            schedule.step()
            total = float(accum) / len(tr)
        diff = assess(net, store, va, site, target, a.batch)
        validation = float(diff.mean())
        row = {
            "epoch": epoch,
            "training": total,
            "valid": validation,
            "panels": [float(x.mean()) for x in diff.split(16)],
            "seconds": round(time.monotonic() - start, 1),
        }
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        with (a.out / "scores.jsonl").open("a") as f:
            f.write(line + "\n")
        if validation < best:
            best = validation
            chosen = epoch
            encoder.save(net, scale, {**info, **row}, a.out / "best.pt")
        elif epoch - chosen >= a.patience:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/series/data"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--labels", type=Path, default=Path("lab/chart_tasks/canonical.npz"))
    p.add_argument("--seed", type=int, default=210467)
    p.add_argument("--device", default="cuda")
    p.add_argument("--rate", type=float, default=0.0016)
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.055)
    p.add_argument("--count", type=int, default=96)
    p.add_argument("--batch", type=int, default=320)
    run(p.parse_args())
