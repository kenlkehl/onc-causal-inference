"""Teach the text encoder to predict directions common to two trial panels.

The shared encoder alone transfers. Every training batch is homogeneous
by population, so we can learn to distinguish patients within populations.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.learned_axes.reader import PredictDirections, held_risk, loss
from oci.note_learning.full_text import Architecture, SequenceStore, batches
from oci.note_learning.relative import packs

from .confirm_models import digest as file_id
from .sequence_trials import digest, population, save


def observations(a):
    info, data, tr, va, _, _, site = population(a)
    with np.load(a.directions) as f:
        meta = json.loads(str(f["info"]))
        if meta["partitions"] != digest(np.r_[tr, va, site]) or any(
            meta[k] != info[k] for k in ["tokenizer", "train_sha", "ref_sha", "valid_sha", "vocab"]
        ):
            raise ValueError("different patient partition")
        if info["trials"] == meta["trials"]:
            raise ValueError("repeat trial labels overlap by construction")
        if not 0 < a.count <= meta["rank"]:
            raise ValueError("insufficient target dimensions")
        y = f["labels"][:, : a.count].copy()
        if len(y) != len(site) or not np.isfinite(y).all():
            raise ValueError("misaligned labels")
    # No correlations measured on validation patients enter the learner.
    if a.initial:
        warm = json.loads(a.initial.with_suffix(".json").read_text())
        if any(
            warm[k] != info[k] for k in ["tokenizer", "train_sha", "ref_sha", "valid_sha", "trials"]
        ):
            raise ValueError("unmatched starting point")
        meta.update(initial=file_id(a.initial), earlier_trials=warm["trials"])
    meta.update(targets=file_id(a.directions))
    return meta, data, tr, va, y, site


def diagnostics(d):
    return [round(float(x), 5) for x in torch.stack([v.mean() for v in d.split(16)]).cpu()]


def run(a, *, loader=observations):
    if a.lr <= 0 or min(a.tiles, a.batch, a.length, a.epochs, a.log, a.patience) < 1:
        raise ValueError("invalid training configuration")
    start = time.monotonic()
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    device = torch.device(a.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_per_process_memory_fraction(0.40)
    info, data, tr, va, y, site = loader(a)
    if a.initial:
        prev = torch.load(a.initial, map_location="cpu", weights_only=True)
        spec = Architecture(**prev["config"])
    else:
        spec = Architecture(info["vocab"], a.dim, a.width, a.dropout)
    model = PredictDirections(spec, a.count)
    if a.initial:
        model.reader.load_state_dict(prev["reader"], strict=True)
    model.to(device)
    store = SequenceStore(data, spec.vocab, device=device, cache=cuda)
    sizes = store.sizes(a.length)
    labels = torch.as_tensor(y, device=device)
    if (sizes == 0).any():
        raise ValueError("incomplete histories")
    opt = torch.optim.AdamW(
        [
            {"params": model.reader.parameters(), "lr": a.lr},
            {"params": model.head.parameters(), "lr": a.lr * a.boost},
        ],
        betas=(0.9, 0.98),
        weight_decay=0.05,
        fused=cuda,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=0.1 * a.lr)
    a.out.mkdir(parents=True, exist_ok=False)
    print(
        "loaded", len(tr), len(va), a.count, "start", round(time.monotonic() - start, 1), flush=True
    )
    best = float("inf")
    chosen = 0
    for epoch in range(a.epochs + 1):
        if epoch:
            model.train()
            seen = 0
            total = 0
            tokens = 0
            t = time.monotonic()
            blocks = packs(tr, site, a.batch, seed=a.seed + epoch)
            for j, ix in enumerate(blocks):
                sample = store.pack(ix, a.length)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
                    out = model(sample, limit=a.tiles)
                ground = labels.index_select(0, torch.as_tensor(ix, device=device))
                score = loss(out, ground).mean()
                score.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                seen += len(ix)
                total += len(ix) * score.detach()
                tokens += len(sample.tokens) * a.length
                if not j or (j + 1) % a.log == 0:
                    mean = float(total / seen)
                    elapsed = time.monotonic() - t
                    if not np.isfinite(mean):
                        raise ValueError("nonfinite objective")
                    print(
                        "train",
                        epoch,
                        j + 1,
                        seen,
                        round(mean, 6),
                        "ktok/s",
                        round(tokens / 1.0e3 / elapsed, 1),
                        flush=True,
                    )
            schedule.step()
        model.eval()
        with torch.no_grad():
            test = []
            ids = []
            for rows in batches(va, sizes, patients=a.batch, tiles=a.tiles):
                batch = store.pack(rows, a.length)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
                    test.append(model(batch, limit=a.tiles))
                ids.append(rows)
            ix = np.concatenate(ids)
            loc = torch.as_tensor(ix, device=device)
            metric = held_risk(
                torch.cat(test),
                labels.index_select(0, loc),
                torch.as_tensor(site[ix], device=device),
            )
        value = float(metric.mean())
        if not np.isfinite(value):
            raise ValueError("nonfinite validation loss")
        print(
            "eval",
            epoch,
            round(value, 6),
            diagnostics(metric),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        if value < best:
            best = value
            chosen = epoch
            save(model, a, info, metric.cpu().numpy(), epoch)
            np.save(a.out / "head.npy", model.head[-1].weight.detach().cpu().numpy())
        elif epoch - chosen >= a.patience:
            break
    print("selected", chosen, round(best, 6), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--trials", type=Path, default=Path("lab/chart_tasks/facts.npz"))
    p.add_argument("--directions", type=Path, default=Path("lab/chart_tasks/canonical.npz"))
    p.add_argument("--initial", type=Path)
    p.add_argument("--device", default="cuda")
    p.set_defaults(indices=None)
    for key, val in {
        "count": 96,
        "dim": 48,
        "width": 128,
        "seed": 921407,
        "epochs": 14,
        "patience": 4,
        "batch": 32,
        "length": 128,
        "tiles": 6144,
        "log": 250,
    }.items():
        p.add_argument("--" + key, type=int, default=val)
    for key, val in {"lr": 0.00065, "boost": 3.0, "dropout": 0.12}.items():
        p.add_argument("--" + key, type=float, default=val)
    run(p.parse_args())
