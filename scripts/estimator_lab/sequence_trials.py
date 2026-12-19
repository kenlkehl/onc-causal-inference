"""Fit a hierarchical sequence reader using only observed responses.

The simulator is never imported. Patient labels for the auxiliary tasks are
reduced to single-arm randomized observations before training starts.
"""

import argparse
import dataclasses
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.full_text import (
    Architecture,
    OutcomeReader,
    SequenceStore,
    batches,
)
from oci.note_learning.records import Histories
from oci.note_learning.relative import packs, paired_arms, variation, within_risk
from oci.note_learning.response import labels, objective

from .raw_histories import read_tokenizer, split


def digest(rows):
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def population(a):
    token = a.data / "tokenizer.json"
    vocab = read_tokenizer(token).get_vocab_size()
    slug = hashlib.sha256(token.read_bytes()).hexdigest()
    groups = split(a.root, "auxiliary")
    selected = a.indices if a.indices else list(range(len(groups)))
    if not set(selected).issubset(range(len(groups))) or len(set(selected)) != len(selected):
        raise ValueError("unknown cohort")
    orig = np.sort(np.concatenate([r for k, r in groups]))
    with np.load(a.trials, allow_pickle=False) as f:
        if str(f["identity"]) != digest(orig) or set(f.files) != {
            "identity",
            "treatment",
            "response",
        }:
            raise ValueError("wrong study observations")
        a_all, y_all = f["treatment"], f["response"]
        if len(y_all) != len(orig) or a_all.shape != y_all.shape:
            raise ValueError("inconsistent randomization")
    rng = np.random.default_rng(19351)
    ref, train, valid, ids = [], [], [], []
    docs = []
    base = 0
    for i in selected:
        key, expected = groups[i]
        history, rows = Histories.load(a.data / "auxiliary" / key, slug, "auxiliary")
        pos = np.argsort(rows)
        np.testing.assert_array_equal(rows[pos], expected)
        size = len(rows)
        # Use the same patient partitions as the subword count baseline.
        perm = pos[rng.permutation(size)] + base
        u, v = round(0.05 * size), round(0.15 * size)
        ref.append(perm[:u])
        valid.append(perm[u:v])
        train.append(perm[v:])
        ids.append(rows)
        docs.append(history)
        base += size
    r, tr, va, rows = [np.concatenate(s) for s in (ref, train, valid, ids)]
    np.testing.assert_array_equal(np.sort(np.r_[tr, r, va]), np.arange(len(rows)))
    if len(np.unique(rows)) != len(rows):
        raise ValueError("duplicate patients")
    # For observations all identifiers are discarded after the join.
    j = np.searchsorted(orig, rows)
    np.testing.assert_array_equal(orig[j], rows)
    y = labels(a_all[j], y_all[j], r)
    lengths = np.concatenate([np.diff(t.ptr) for t in docs])
    counts = np.concatenate([np.diff(t.patient) for t in docs])
    data = Histories(
        np.concatenate([t.tokens for t in docs]),
        np.r_[0, lengths.cumsum()],
        np.concatenate([t.dates for t in docs]),
        np.r_[0, counts.cumsum()],
    )
    data.validate()
    info = {
        "tokenizer": slug,
        "trials": str(hashlib.sha256(a.trials.read_bytes()).hexdigest()),
        "vocab": vocab,
        "contexts": len(selected),
        "training": len(tr),
        "valid": len(va),
        "tasks": y.shape[-1],
        "reference": len(r),
        "train_sha": digest(rows[tr]),
        "valid_sha": digest(rows[va]),
        "ref_sha": digest(rows[r]),
    }
    site = np.repeat(np.arange(len(docs)), [d.n for d in docs])
    return info, data, tr, va, y, a_all[j], site


def epoch(
    a, model, store, sizes, order, target, assigned, site, optimizer=None, limit=None, seed=0
):
    train = optimizer is not None
    model.train(train)
    sums = torch.zeros(2, device=store.device)
    start = time.monotonic()
    total = 0
    tokens = 0
    if train and a.relative:
        chunks = packs(order, site, a.batch, seed=seed)
    else:
        chunks = batches(order, sizes, patients=a.batch, tiles=a.tiles)
    held, seen = [], []
    for j, ix in enumerate(chunks):
        if limit and j >= limit:
            break
        b = store.pack(ix, a.length)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            with torch.autocast(
                store.device.type, dtype=torch.bfloat16, enabled=store.device.type == "cuda"
            ):
                output = model(b, limit=a.tiles)
            loc = torch.as_tensor(ix, device=store.device)
            z = target.index_select(0, loc)
            if train and a.relative:
                cost = paired_arms(output, z, assigned.index_select(0, loc))
                parts = variation(output.detach(), z)
            else:
                cost, parts = objective(output, z, a.effect)
            if not train:
                held.append(output)
                seen.append(ix)
            if train:
                cost.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total += len(ix)
        tokens += len(b.tokens) * a.length
        sums += parts * len(ix)
        if train and (j == 0 or (j + 1) % a.log == 0):
            values = (sums / total).cpu().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError("nonfinite sequence loss")
            t = time.monotonic() - start
            print(
                "batch",
                j + 1,
                total,
                "loss",
                *np.round(values, 6),
                round(t, 1),
                "ktok/s",
                round(tokens / t / 1.0e3, 1),
                flush=True,
            )
    values = (sums / total).cpu().numpy()
    if not train:
        rows = np.concatenate(seen)
        selected = site[rows]
        if not a.pilot or np.unique(selected, return_counts=True)[1].min() > 1:
            dev = within_risk(
                torch.cat(held),
                target.index_select(0, torch.as_tensor(rows, device=store.device)),
                selected,
            )
            print("within", *np.round(dev.cpu().numpy(), 6), flush=True)
            if a.relative:
                values = dev.cpu().numpy()
        elif a.relative:
            raise ValueError("pilot needs at least two held patients in each included group")
    if not np.isfinite(values).all():
        raise FloatingPointError("nonfinite epoch")
    return values


def save(model, a, info, valid, epoch):
    state = {k: t.detach().cpu() for k, t in model.reader.state_dict().items()}
    settings = dataclasses.asdict(model.reader.config)
    tmp = a.out / "best.tmp"
    torch.save(
        {"tokenizer": info["tokenizer"], "epoch": epoch, "reader": state, "config": settings}, tmp
    )
    tmp.replace(a.out / "best.pt")
    controls = {k: v for k, v in vars(a).items() if not isinstance(v, Path)}
    meta = dict(**info, epoch=epoch, controls=controls, config=settings, validation=valid.tolist())
    (a.out / "best.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


def run(a):
    start = time.monotonic()
    if (
        min(a.log, a.batch, a.epochs, a.patience, a.length, a.tiles) < 1
        or a.pilot < 0
        or not 0 <= a.effect <= 4
    ):
        raise ValueError("invalid trial training settings")
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_per_process_memory_fraction(0.40)
        if not torch.cuda.is_bf16_supported():
            raise ValueError("need bfloat16 training")
    info, data, tr, va, y, treatment, site = population(a)
    assigned = torch.as_tensor(treatment, device=device)
    if a.relative and a.effect != 0.25:
        raise ValueError("paired randomization objective implies a contrast weight of 1/4")
    print("loaded", info, round(time.monotonic() - start, 1), flush=True)
    a.out.mkdir(exist_ok=False, parents=True)
    config = Architecture(info["vocab"], a.dim, a.width, a.dropout)
    model = OutcomeReader(config, y.shape[-1]).to(device)
    store = SequenceStore(data, info["vocab"], device=device, cache=cuda)
    sizes = store.sizes(a.length)
    target = torch.as_tensor(y, device=device)
    if (sizes == 0).any():
        raise ValueError("training requires complete histories")
    opt = torch.optim.AdamW(
        model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.05, fused=cuda
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=0.1 * a.lr)
    best = np.inf
    chosen = 0
    rng = np.random.default_rng(a.seed)
    print(
        "train",
        sizes[tr].sum(),
        sizes.max(),
        np.quantile(sizes[tr], [0.05, 0.5, 0.95]),
        sum(p.numel() for p in model.reader.parameters()),
        flush=True,
    )
    for i in range(a.epochs + 1):
        if i > 0:
            losses = epoch(
                a,
                model,
                store,
                sizes,
                rng.permutation(tr),
                target,
                assigned,
                site,
                opt,
                limit=a.pilot,
                seed=a.seed + i,
            )
            print("train", i, *np.round(losses, 6), flush=True)
            schedule.step()
        valid = epoch(
            a,
            model,
            store,
            sizes,
            va,
            target,
            assigned,
            site,
            limit=(a.pilot // 4 + 1 if a.pilot else None),
        )
        risk = valid[0] + a.effect * valid[1]
        print(
            "eval",
            i,
            *np.round(valid, 6),
            round(float(risk), 6),
            round(time.monotonic() - start, 1),
            "peakGB",
            round(torch.cuda.max_memory_allocated() / 1e9, 3) if cuda else 0,
            flush=True,
        )
        if risk < best:
            best = float(risk)
            chosen = i
            save(model, a, info, valid, i)
        elif i - chosen >= a.patience:
            break
    print("selected", chosen, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--indices", nargs="+", type=int)
    p.add_argument(
        "--relative",
        action="store_true",
        help="use randomized same-arm pairs, requires --effect 0.25",
    )
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--trials", type=Path, default=Path("lab/chart_tasks/facts.npz"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--device", default="cuda")
    for k, v in {
        "seed": 178411,
        "width": 128,
        "dim": 48,
        "length": 128,
        "tiles": 6144,
        "batch": 32,
        "epochs": 14,
        "patience": 3,
        "pilot": 0,
        "log": 100,
    }.items():
        p.add_argument("--" + k, type=int, default=v)
    for k, v in {"dropout": 0.12, "lr": 0.0015, "effect": 0.5}.items():
        p.add_argument("--" + k, type=float, default=v)
    run(p.parse_args())
