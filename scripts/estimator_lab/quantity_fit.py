"""Fit a measurement reader in matched exact-value and masked conditions."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from oci.learned_axes.reader import held_risk, loss
from oci.note_learning.reader import vocabulary
from oci.note_learning.relative import packs
from oci.representation_lab import quantity
from oci.representation_lab.windows import Windows

from . import quantity_extract
from .confirm_models import digest
from .raw_histories import split
from .sequence_trials import digest as people
from .series_fit import partitions


def window(a, group, key, rows, weight):
    path = (a.extra if group == "extra" else a.data / group) / key
    record = quantity_extract.source(path, group, weight["tokenizer"], a.radius)
    file = a.cache / group / (key + ".npz")
    result = quantity_extract.read(file, rows, record, weight["vocab"])
    return result, digest(file)


def population(a):
    groups = split(a.root, "auxiliary")
    ids, site, r, t, v = partitions(groups)
    with np.load(a.labels) as f:
        info = json.loads(str(f["info"]))
        y = f["labels"][:, :96].copy()
    code = digest(a.data / "tokenizer.json")
    if (
        info["partitions"] != people(np.r_[t, v, site])
        or code != info["tokenizer"]
        or y.shape != (len(ids), 96)
        or not np.isfinite(y).all()
    ):
        raise ValueError("unexpected response panel or training records")
    model = json.loads(a.net.with_suffix(".json").read_text())
    chunks = {}
    for name, indices in [("train", t), ("valid", v), ("ref", r)]:
        field = name + "_sha"
        if info[field] != people(ids[indices]) or model[field] != info[field]:
            raise ValueError("different observation assignments")
    if model["tokenizer"] != code or model["trials"] != info["trials"]:
        raise ValueError("different starting language model")
    size = vocabulary(a.data / "tokenizer.json").get_vocab_size()
    meta = {
        "tokenizer": code,
        "vocab": size,
        "trials": info["trials"],
        "labels": digest(a.labels),
        "starting": digest(a.net),
        "source": digest(Path(quantity.__file__)),
        "driver": digest(Path(__file__)),
    }
    blocks = []
    if not 0 < a.sites <= len(groups):
        raise ValueError("unknown population count")
    for key, rows in groups[: a.sites]:
        z, chunks[key] = window(a, "auxiliary", key, rows, meta)
        blocks.append(z)
    total = sum(len(batch.patient) - 1 for batch in blocks)
    if total != sum(len(row) for _, row in groups[: a.sites]):
        raise ValueError("missing auxiliary measurements")
    t, v, r = (k[k < total] for k in (t, v, r))
    meta.update(
        windows=chunks,
        train=people(ids[t]),
        valid=people(ids[v]),
        reference=people(ids[r]),
    )
    data = Windows.concatenate(blocks)
    return meta, data, ids[:total], site[:total], t, v, r, y[:total]


def train(a):
    if (
        a.batch < 3
        or a.epochs < 1
        or a.patience < 1
        or a.lr <= 0.0
        or not np.isfinite(a.lr)
    ):
        raise ValueError("unexpected training schedule")
    torch.manual_seed(a.seed)
    start = time.monotonic()
    meta, windows, ids, site, t, v, _, targets = population(a)
    store = quantity.Store(windows, meta["vocab"], a.device)
    print("training", len(ids), len(windows.amount), len(t), len(v), flush=True)
    del windows
    settings = quantity.Shape(
        meta["vocab"], a.kind == "value", radius=a.radius, slots=a.slots
    )
    net = quantity.Supervised(settings)
    prior = torch.load(a.net, map_location="cpu", weights_only=True)
    net.reader.initialize(prior["reader"]["tokens.weight"])
    dev = torch.device(a.device)
    net.to(dev)
    y = torch.as_tensor(targets, device=dev)
    opt = torch.optim.AdamW(
        [
            {"params": net.reader.tokens.parameters(), "lr": 0.4 * a.lr},
            {
                "params": [
                    p
                    for name, p in net.reader.named_parameters()
                    if not name.startswith("tokens.")
                ],
                "lr": a.lr,
            },
            {"params": net.head.parameters(), "lr": 2 * a.lr},
        ],
        weight_decay=0.035,
        betas=(0.9, 0.98),
        fused=dev.type == "cuda",
    )
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, a.epochs, eta_min=a.lr * 0.08
    )
    plan = {
        k: getattr(a, k)
        for k in ("seed", "batch", "kind", "lr", "epochs", "patience", "sites", "bf16")
    }
    best = float("inf")
    chosen = -1
    a.out.mkdir(exist_ok=False, parents=True)
    for epoch in range(a.epochs + 1):
        total = torch.zeros((), device=dev)
        if epoch:
            net.train()
            count = 0
            for j, rows in enumerate(packs(t, site, a.batch, seed=a.seed + epoch)):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(dev.type, enabled=a.bf16, dtype=torch.bfloat16):
                    pred = net(store.batch(rows))
                value = loss(pred, y[rows]).mean()
                value.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                count += len(rows)
                total += value.detach() * len(rows)
                if j % 500 == 0:
                    print(
                        epoch,
                        j + 1,
                        count,
                        round(total.item() / count, 5),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
            decay.step()
            if count != len(t) or not torch.isfinite(total):
                raise ValueError("missing observations or unstable loss")
        net.eval()
        out = quantity.predict(net, store, v, a.batch)
        scores = held_risk(out, y[v], torch.as_tensor(site[v], device=dev))
        result = scores.mean().item()
        record = {
            "epoch": epoch,
            "loss": total.item() / len(t),
            "validation": result,
            "bands": [round(z.mean().item(), 6) for z in scores.split(16)],
            "seconds": round(time.monotonic() - start, 1),
        }
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        with (a.out / "scores.jsonl").open("a") as f:
            f.write(line + "\n")
        if result < best:
            chosen = epoch
            best = result
            tmp = a.out / "pending"
            torch.save(
                {
                    "reader": net.reader.state_dict(),
                    "meta": meta,
                    "epoch": epoch,
                    "shape": asdict(settings),
                    "settings": plan,
                    "validation": best,
                },
                tmp,
            )
            tmp.replace(a.out / "best.pt")
        if epoch - chosen >= a.patience:
            break
    print("selected", chosen, best, flush=True)


def options(p):
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--net", type=Path, default=Path("lab/neural/parallel/best.pt"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--extra", type=Path, default=Path("lab/reader_work/extra"))
    p.add_argument("--labels", type=Path, default=Path("lab/chart_tasks/canonical.npz"))
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--radius", type=int, default=6)
    p.add_argument("--sites", type=int, default=21)
    p.add_argument("--device", default="cuda")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    options(p)
    p.add_argument("kind", choices=["value", "blank"])
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--slots", type=int, default=64)
    p.add_argument("--seed", type=int, default=218814)
    p.add_argument("--lr", type=float, default=0.0012)
    p.add_argument("--patience", type=int, default=5)
    a = p.parse_args()
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.32)
    train(a)
