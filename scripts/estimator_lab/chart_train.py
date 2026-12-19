"""Train one shared subword encoder with randomized factual outcome tasks.

Only input rows and the factual arrays are used. A patient contributes to
one row partition. No clinical feature labels enter the training process.
"""

import argparse
import dataclasses
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.response import Multitask, Shape, labels, objective

from .history import cohorts


def sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def load(a):
    meta, index, allowed, _ = cohorts(a.root)
    all_ids = np.flatnonzero(allowed)
    with np.load(a.data / "facts.npz", allow_pickle=False) as f:
        if set(f.files) != {"identity", "response", "treatment"} or str(f["identity"]) != sha(
            all_ids
        ):
            raise ValueError("not an aligned factual training file")
        y = f["response"]
        t = f["treatment"]
        if len(y) != len(all_ids) or y.shape != t.shape:
            raise ValueError("unaligned responses")
    available = np.unique(index[allowed])
    take = np.arange(len(available)) if not a.indices else np.array(a.indices)
    if len(take) != len(set(take)) or take.min() < 0 or take.max() >= len(available):
        raise ValueError("invalid cohort indices")
    rng = np.random.default_rng(19351)
    ids, ref, held, train = [], [], [], []
    x = None
    total = np.isin(index, available[take]).sum()
    offset = 0
    for j in available[take]:
        cohort = meta["cohorts"][j]["cohort"]
        with np.load(a.data / "auxiliary" / (cohort + ".npz"), allow_pickle=False) as g:
            rows = g["rows"]
            np.testing.assert_array_equal(rows, np.flatnonzero(index == j))
            member = rows.shape[0]
            if not allowed[rows].all() or str(g["group"]) != "auxiliary":
                raise ValueError("use only separate auxiliary training families")
            part = g["words"]
            if x is None:
                token = str(g["vocabulary"])
                x = np.empty((total, *part.shape[1:]), dtype=np.float16)
            if str(g["vocabulary"]) != token or len(part) != member:
                raise ValueError("inconsistent vocabulary")
            x[offset : offset + member] = part
        permutation = rng.permutation(member) + offset
        u, v = round(0.05 * member), round(0.15 * member)
        ref.append(permutation[:u])
        held.append(permutation[u:v])
        train.append(permutation[v:])
        ids.append(rows)
        offset += member
    arr = np.concatenate(ids)
    if offset != total or len(np.unique(arr)) != total:
        raise ValueError("nonunique training patients")
    pos = np.searchsorted(all_ids, arr)
    np.testing.assert_array_equal(all_ids[pos], arr)
    ref, held, train = map(np.concatenate, (ref, held, train))
    np.testing.assert_array_equal(np.sort(np.r_[ref, held, train]), np.arange(len(arr)))
    targets = labels(t[pos], y[pos], ref)
    info = {
        "tokenizer": token,
        "training": len(train),
        "valid": len(held),
        "reference": len(ref),
        "tasks": targets.shape[-1],
        "indices": take.tolist(),
        "train_sha": sha(arr[train]),
        "valid_sha": sha(arr[held]),
        "ref_sha": sha(arr[ref]),
    }
    return x, targets, train, held, info


@torch.no_grad()
def validate(model, x, y, batch):
    model.eval()
    out = torch.cat([model(v) for v in x.split(batch)])
    return objective(out, y)[1].cpu().numpy()


def save(a, model, metrics, epoch, info, tag):
    reader = model.patient
    config = dataclasses.asdict(reader.config)
    path = a.out / (tag + ".pt")
    tmp = path.with_suffix(".tmp")
    state = {k: v.detach().cpu() for k, v in reader.state_dict().items()}
    torch.save(
        {"config": config, "reader": state, "tokenizer": info["tokenizer"], "epoch": epoch}, tmp
    )
    tmp.replace(path)
    controls = {k: v for k, v in vars(a).items() if not isinstance(v, Path)}
    meta = dict(**info, epoch=epoch, arch=config, options=controls, validation=metrics)
    (a.out / (tag + ".json")).write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


def run(a):
    start = time.monotonic()
    if not 0 <= a.effect <= 4 or a.epochs < 1 or a.batch < 2:
        raise ValueError("invalid training parameters")
    device = torch.device(a.device)
    gpu = device.type == "cuda"
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    if gpu:
        torch.cuda.set_per_process_memory_fraction(0.30)
        torch.set_float32_matmul_precision("high")
    x, z, tr, va, info = load(a)
    config = Shape(x.shape[-1], a.features, a.width, a.hidden, a.dropout)
    model = Multitask(config, z.shape[-1]).to(device)
    train_x = torch.as_tensor(x[tr, : a.features], device=device)
    train_y = torch.as_tensor(z[tr], device=device)
    val_x = torch.as_tensor(x[va, : a.features], device=device)
    val_y = torch.as_tensor(z[va], device=device)
    del x, z
    model.patient.normalize(train_x)
    optim = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05, fused=gpu)
    steps = a.epochs * ((len(tr) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        optim,
        max_lr=a.lr,
        total_steps=steps,
        pct_start=0.1,
        cycle_momentum=False,
        div_factor=5.0,
        final_div_factor=25.0,
    )
    print("training", info, round(time.monotonic() - start, 1), flush=True)
    a.out.mkdir(exist_ok=False, parents=True)
    best = np.inf
    for epoch in range(a.epochs + 1):
        train = model.patient.avg.new_zeros(2)
        if epoch > 0:
            model.train()
            for indices in torch.randperm(len(tr), device=device).split(a.batch):
                batch = train_x.index_select(0, indices)
                targets = train_y.index_select(0, indices)
                optim.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=gpu):
                    output = model(batch)
                cost, terms = objective(output, targets, a.effect)
                cost.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                sched.step()
                train += terms * len(indices)
        v = validate(model, val_x, val_y, a.batch)
        train = (train / len(tr)).cpu().numpy()
        if not np.isfinite(np.r_[train, v]).all():
            raise FloatingPointError("nonfinite trial loss")
        metrics = {"validation_mid": float(v[0]), "validation_difference": float(v[1])}
        print(
            epoch,
            "train",
            *np.round(train, 5),
            "validation",
            *np.round(v, 5),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        if v[0] + a.effect * v[1] < best:
            best = v[0] + a.effect * v[1]
            save(a, model, metrics, epoch, info, "best")
    save(a, model, metrics, a.epochs, info, "last")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--indices", nargs="+", type=int)
    p.add_argument("--data", type=Path, default=Path("lab/chart_tasks"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--device", default="cuda")
    for k, v in {
        "seed": 841758,
        "width": 128,
        "hidden": 256,
        "batch": 256,
        "features": 2,
        "epochs": 28,
    }.items():
        p.add_argument("--" + k, type=int, default=v)
    for k, v in {"dropout": 0.24, "lr": 0.001, "effect": 0.5}.items():
        p.add_argument("--" + k, type=float, default=v)
    run(p.parse_args())
