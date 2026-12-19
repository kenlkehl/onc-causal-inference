"""Use unlabeled histories to discover the tasks a chart encoder learns.

The same model is asked to recover opposing cues, recurrent counts, and
numeric evidence. No known clinical columns, task outcomes or treatment
labels enter either the encoder or the learned directions.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from oci.estimator_lab.lexical import LexicalEncoder
from oci.estimator_lab.orient import Orientation
from oci.estimator_lab.tokens import Vocabulary

from .history import cohorts
from .pretrain import batches
from .train_text import blocks, export, inputs


def construct(raw, spec):
    if raw.ndim != 2:
        raise ValueError("expected a lexical matrix")
    z = raw[:, spec["presence"]] > 0.0
    return np.column_stack([z, raw[:, spec["counts"]], raw[:, spec["values"]]]).astype(np.float32)


def tasks(a, rows):
    with np.load(a.targets, allow_pickle=False) as f:
        spec = {
            name: f[name][:n]
            for name, n in zip(("presence", "counts", "values"), a.size, strict=True)
        }
    data = []
    start = 0
    for ids, t in blocks(a.root, a.lex, True):
        if not np.array_equal(ids, rows[start : start + len(ids)]):
            raise ValueError("inconsistent observations")
        data.append(construct(t[:, 0], spec))
        start += len(ids)
    if start != len(rows):
        raise ValueError("incomplete observations")
    obs = np.vstack(data)
    mask = np.isfinite(obs)
    center = np.nanmean(obs, axis=0)
    scale = np.nanstd(obs, axis=0)
    y = np.clip((obs - center) / np.maximum(0.0001, scale), -5.0, 5.0)
    if not np.isfinite(center).all() or not np.isfinite(scale).all():
        raise ValueError("empty task")
    w = 1.0 / np.maximum(mask.mean(0), 0.10)
    # Downweight rare, low-reliability measurements and near duplicates.
    z = np.nan_to_num(y)
    norm = z / np.maximum(np.linalg.norm(z, axis=0), 1.0e-6)
    corr = norm.T @ norm
    w /= np.maximum(1.0, (corr**6).sum(1))
    s = 0
    for factor, k in zip(a.mass, spec, strict=True):
        g = slice(s, s + len(spec[k]))
        w[g] *= factor / np.maximum(w[g].sum(), 1.0e-9)
        s += len(spec[k])
    return y, (w / w.mean()).astype(np.float32)


def learn(a, rows, group, target, weights):
    start = time.monotonic()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    vocab = Vocabulary.load(a.lex / "vocab.npz")
    net = LexicalEncoder(vocab, a.dim, a.hidden, a.dropout).to(a.device)
    head = nn.Sequential(nn.LayerNorm(a.dim), nn.Linear(a.dim, target.shape[1])).to(a.device)
    a.ssl = 0.0
    a.reconstruct = float(a.cross > 0)
    data = inputs(net, rows, a)
    y = torch.as_tensor(target, dtype=torch.float32, device=a.device)
    w = torch.as_tensor(weights, dtype=torch.float32, device=a.device)
    params = [*net.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, lr=0.0015, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=5.0e-5)
    log = []
    print("auxiliary", y.shape, data.shape, round(time.monotonic() - start, 1), flush=True)
    for ep in range(a.epochs):
        history = []
        for ix in batches(group, a.batch, rng):
            ids = torch.as_tensor(ix, device=a.device)
            z = data[ids]
            m = len(z)
            hidden = net.latent(z.float().flatten(0, 1))
            pred = head(hidden).reshape(m, z.shape[1], -1)
            observed = y[ids]
            error = (pred - observed.nan_to_num()[:, None, :]) ** 2
            importance = w * torch.isfinite(observed)
            loss = (error * importance[:, None, :]).sum((0, 2)) / importance.sum().clamp_min(0.001)
            value = loss[0] if not a.cross else loss[0] + a.cross * loss[1:].mean()
            opt.zero_grad(set_to_none=True)
            value.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            history.append(loss.detach())
        sched.step()
        out = torch.stack(history).mean(0).tolist()
        if not np.isfinite(out).all():
            raise ValueError("nonfinite loss")
        log.append(out)
        print(ep + 1, np.round(out, 4), round(time.monotonic() - start, 1), flush=True)
    net.eval().save(a.out.with_suffix(".pt"))
    a.out.with_suffix(".json").write_text(
        json.dumps({"settings": vars(a), "trace": log}, default=str, indent=2) + "\n"
    )


def run(a):
    _, cohort, keep, _ = cohorts(a.root)
    rows = np.flatnonzero(keep)
    task, weights = tasks(a, rows)
    if not a.align_only:
        if a.out.with_suffix(".pt").exists():
            raise FileExistsError(a.out)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        learn(a, rows, cohort[rows], task, weights)
        export(a)
    x = np.load(a.out.with_suffix(".npy"))
    align = np.nan_to_num(task)
    for method in a.methods:
        dest = Path(str(a.out) + "_auto_" + method)
        if dest.with_suffix(".npz").exists():
            raise FileExistsError(dest)
        op = Orientation.learn(x[rows], align, cohort[rows], metric=method)
        op.save(dest.with_suffix(".npz"))
        np.save(dest.with_suffix(".npy"), op.apply(x).astype(np.float32))
        print("aligned", dest, op.matrix.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--lex", type=Path, default=Path("lab/lex"))
    p.add_argument("--targets", type=Path, default=Path("lab/lex/auto.npz"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--dim", type=int, default=80)
    p.add_argument("--hidden", type=int, default=240)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--cross", type=float, default=0.35)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--size", type=int, nargs=3, default=(160, 160, 128))
    p.add_argument("--mass", type=float, nargs=3, default=(1.0, 1.0, 1.0))
    p.add_argument("--seed", type=int, default=92189)
    p.add_argument("--align-only", action="store_true")
    p.add_argument("--methods", nargs="+", default=["logcosh", "fourth"])
    a = p.parse_args()
    if min(a.mass) <= 0 or min(a.size) <= 0 or a.cross < 0:
        p.error("invalid weighting")
    if a.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.17)
    torch.set_num_threads(1)
    run(a)
