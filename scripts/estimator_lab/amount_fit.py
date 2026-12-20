"""Learn numeric types from historical masked text and amounts, with no paired codes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from oci.representation_lab import amount_identity as model
from oci.representation_lab.streams import read_shards

from .confirm_models import digest
from .raw_histories import split
from .sequence_trials import digest as people
from .series_fit import partitions


def sample(a, start):
    groups = split(a.root, "auxiliary")
    ids, _, _, train, valid = partitions(groups)
    tr = ids[train]
    va = ids[valid]
    sampled = [[], []]
    settings = {}
    anchors = []
    values = []
    codes = []
    rng = np.random.default_rng(a.seed)
    for key, expected in groups:
        folder = a.cache / "auxiliary" / key
        with np.load(folder / "000000.npz", allow_pickle=False) as f:
            meta = json.loads(str(f["identity"]))
        raw = a.raw / "auxiliary" / key
        with np.load(raw / "records.npz", allow_pickle=False) as f:
            rows = f["patients"]
        np.testing.assert_array_equal(np.sort(rows), expected)
        if (
            meta["group"] != "auxiliary"
            or digest(raw / "records.npz") != meta["notes"]
            or digest(raw / "tokens.bin") != meta["tokens"]
        ):
            raise ValueError("need unmodified historical patients")
        settings[key] = meta
        for block in read_shards(folder, rows, "auxiliary", stride=a.stride):
            entry = block.mention_ptr[block.patient]
            membership = np.isin(block.rows, tr).astype(int) + 2 * np.isin(
                block.rows, va
            )
            for part in [1, 2]:
                sampled[part - 1].append(block.rows[membership == part])
            part, keep = mentions(rng, entry, membership, a.cap)
            anchors.append(block.anchors[keep])
            codes.append(part)
            values.append(block.values[keep])
        print(
            key,
            sum(len(v) for v in codes),
            round(time.monotonic() - start, 1),
            flush=True,
        )
    if (
        len(
            {
                (v["codec"], v["encoder"], v["code"], v["vocab"])
                for v in settings.values()
            }
        )
        != 1
    ):
        raise ValueError("changed language model or tokenizer")
    members = [np.concatenate(v) for v in sampled]
    if np.intersect1d(*members).size or not all(
        np.unique(v).size == len(v) for v in members
    ):
        raise ValueError("training and validation histories must be disjoint")
    meta = {
        "sources": settings,
        "train": people(members[0]),
        "valid": people(members[1]),
        "train_n": len(members[0]),
        "valid_n": len(members[1]),
        "seed": a.seed,
        "epochs": a.epochs,
        "stride": a.stride,
        "cap": a.cap,
        "slots": a.slots,
        "batch": a.batch,
        "code": digest(Path(__file__)),
        "algorithm": digest(Path(model.__file__)),
    }
    return np.concatenate(anchors), np.concatenate(values), np.concatenate(codes), meta


def mentions(rng, ptr, part, cap):
    kept = []
    labels = []
    for j, label in enumerate(part):
        if label not in (0, 1, 2) or ptr[j] > ptr[j + 1] or cap < 1:
            raise ValueError("invalid split or offsets")
        if label == 0:
            continue
        ids = np.arange(ptr[j], ptr[j + 1])
        if len(ids) > cap:
            ids = np.sort(rng.choice(ids, size=cap, replace=False))
        kept.extend(ids)
        labels.extend([label] * len(ids))
    return np.array(labels, np.int8), np.array(kept, int)


@torch.no_grad()
def evaluate(net, x, t, valid, batch):
    net.eval()
    scores = []
    for ix in torch.split(valid, batch):
        scores.append(F.cross_entropy(net(x[ix]), t[ix], reduction="none"))
    return float(torch.cat(scores).mean())


def run(a):
    if a.out.exists():
        raise ValueError("a new directory is required")
    a.out.mkdir(parents=True)
    torch.set_num_threads(1)
    device = torch.device(a.device)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.set_per_process_memory_fraction(0.15)
    torch.manual_seed(a.seed)
    start = time.monotonic()
    anchors, y, group, metadata = sample(a, start)
    grid = model.buckets(y[group == 1])
    target = np.searchsorted(grid, y)
    hist = np.bincount(target[group == 1], minlength=len(grid) + 1) + 0.5
    base = float(-np.log(hist[target[group == 2]] / hist.sum()).mean())
    x = torch.as_tensor(anchors, device=device)
    t = torch.as_tensor(target, device=device)
    tr, va = (
        torch.as_tensor(np.flatnonzero(group == j), device=device) for j in (1, 2)
    )
    if min(len(tr), len(va)) < a.slots:
        raise ValueError("insufficient patients")
    net = model.Density(len(hist)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.03, fused=gpu)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=0.00015)
    values = []
    best = None
    for epoch in range(1, a.epochs + 1):
        net.train()
        for ids in torch.split(tr[torch.randperm(len(tr), device=device)], a.batch):
            opt.zero_grad(set_to_none=True)
            z = F.cross_entropy(net(x[ids]), t[ids])
            z.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        loss = evaluate(net, x, t, va, a.batch)
        if not np.isfinite(loss):
            raise ValueError("invalid density")
        values.append({"epoch": epoch, "loss": loss, "base": base})
        print(
            epoch,
            round(loss, 6),
            round(base, 6),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        if best is None or loss < best[0]:
            best = (
                loss,
                epoch,
                {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            )
    net.load_state_dict(best[2])
    net.eval()
    with torch.no_grad():
        sub = tr[torch.randperm(len(tr), device=device)[:131072]]
        z = x[sub]
        hidden = model.coordinates(
            z, torch.cat([net(row) for row in torch.split(z, a.batch)])
        )
        centers = {
            k: model.dictionary(h, a.slots, a.seed).cpu() for k, h in hidden.items()
        }
        used = {
            k: int(model.assignment(h, centers[k].to(device))[0].unique().numel())
            for k, h in hidden.items()
        }
    metadata.update(
        {
            "training_mentions": len(tr),
            "valid_mentions": len(va),
            "bins": len(hist),
            "scores": values,
            "choice": best[1],
            "occupied": used,
        }
    )
    state = {
        "net": best[2],
        "grid": torch.as_tensor(grid),
        "meta": metadata,
        "centers": centers,
    }
    torch.save(state, a.out / "model.pt")
    (a.out / "fit.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        "done",
        len(tr),
        len(va),
        len(hist),
        best[:2],
        used,
        round(time.monotonic() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--raw", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--slots", type=int, default=128)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--cap", type=int, default=1024)
    p.add_argument("--stride", type=int, default=24)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--seed", type=int, default=871105)
    args = p.parse_args()
    if min(args.batch, args.cap, args.stride, args.epochs) < 1:
        p.error("settings must be positive")
    run(args)
