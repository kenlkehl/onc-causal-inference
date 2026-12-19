"""Discover reconstruction tasks from unlabeled auxiliary histories.

The input channels were learned on other disease families. Find recurring
words and word pairs that travel in opposing groups, numeric descriptions
and time-dependent counts. Define these tasks once. No synthetic outcome,
mechanism, named measurement, or test-disease statistics.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab.tokens import Vocabulary

from .history import cohorts
from .train_text import blocks


def ranks(vocab):
    w = len(vocab.words)
    off = w + vocab.recent
    return (
        np.arange(w),
        np.r_[
            np.arange(off),
            np.arange(off, vocab.dimension - 4, 5),
            np.arange(vocab.dimension - 4, vocab.dimension),
        ],
        np.flatnonzero(np.arange(off, vocab.dimension - 4) % 5 != (off % 5)) + off,
    )


def normalize(x):
    mask = torch.isfinite(x)
    n = mask.sum(0).clamp_min(1)
    z = torch.nan_to_num(x)
    z = (z - z.sum(0) / n) * mask
    z = (z / torch.sqrt(z.square().sum(0) / n).clamp_min(1.0e-4)).clamp(-5.0, 5.0)
    return z


def shared_stats(x, y, pop):
    """Stability between note subsets after centering within each cohort."""
    norm = torch.zeros(x.shape[-1], device=x.device)
    cross = torch.zeros_like(norm)
    for k in np.unique(pop):
        ix = torch.as_tensor(np.flatnonzero(pop == k), device=x.device)
        left = x[ix]
        right = y[ix]
        left -= left.mean(0)
        right -= right.mean(0)
        norm += left.square().sum(0) + right.square().sum(0)
        cross += (left * right).sum(0)
    return (2.0 * cross / norm.clamp_min(1.0e-8)).clamp(0.0, 1.0)


def select(gram, score, count):
    """Greedily remove near-duplicates without consulting word identities."""
    chosen = []
    overlap = torch.zeros_like(score)
    for j in range(count):
        merit = score * (1.0 - overlap**2).clamp_min(0.0) ** 2
        k = int(merit.argmax())
        if float(merit[k]) < 1.0e-5:
            break
        chosen.append(k)
        overlap = torch.maximum(overlap, abs(gram[k]))
        overlap[k] = 1.0
    return np.asarray(chosen, dtype=int)


def discover(views, pop, mode, count):
    full, left, right = views.unbind(1)
    if mode == "presence":
        full, left, right = [(e > 0).float() for e in (full, left, right)]
    rep = shared_stats(normalize(left), normalize(right), pop)
    z = normalize(full)
    for k in np.unique(pop):
        ix = torch.as_tensor(np.flatnonzero(pop == k), device=z.device)
        z[ix] -= z[ix].mean(0)
    strength = z.square().mean(0)
    z /= z.norm(dim=0).clamp_min(1.0e-8)
    gram = (z.T @ z).clamp(-1.0, 1.0)
    gram.fill_diagonal_(0.0)
    neg, friend = -gram.min(1).values, gram.max(1).values
    if mode == "presence":
        f = full.mean(0)
        common = (f * (1.0 - f)).clamp_min(0.0) ** 0.25
        # Antonyms and synonyms both supply evidence, including for
        # words documented only once for a particular patient.
        score = common * (0.15 + neg) ** 1.35 * (0.3 + friend) * (0.5 + rep)
        score = torch.where((f < 0.006) | (f > 0.994), 0.0, score)
    elif mode == "counts":
        score = (0.05 + rep) ** 1.3 * (0.35 + friend)
    elif mode == "values":
        score = (0.2 + rep) ** 0.6 * (0.5 + friend)
    else:
        raise ValueError(mode)
    score = score * strength.clamp(0, 1.0) ** 0.38
    chosen = select(gram, score, count)
    return chosen, score[chosen].cpu().numpy()


def sample(root, lex, per):
    _, pop, keep, _ = cohorts(root)
    rng = np.random.default_rng(897821)
    rows = np.zeros_like(keep)
    for i in np.unique(pop[keep]):
        members = np.flatnonzero(pop == i)
        ids = rng.choice(members, min(len(members), per), replace=False)
        rows[ids] = True
    if np.any(rows & ~keep):
        raise ValueError("non-training data")
    use = []
    for ids, v in blocks(root, lex, True):
        use.append(v[rows[ids]])
    return np.ascontiguousarray(np.concatenate(use)), pop[rows]


def run(a):
    start = time.monotonic()
    vocab = Vocabulary.load(a.lex / "vocab.npz")
    x, pop = sample(a.root, a.lex, a.per)
    print(x.shape, "training", len(np.unique(pop)), round(time.monotonic() - start, 1), flush=True)
    save = {}
    for mode, ids, count in zip(
        ("presence", "counts", "values"), ranks(vocab), a.size, strict=True
    ):
        data = torch.tensor(
            np.ascontiguousarray(x[:, :, ids]), device=a.device, dtype=torch.float32
        )
        chosen, quality = discover(data, pop, mode, count)
        save[mode] = ids[chosen]
        save[mode + "_quality"] = quality
        print(
            mode,
            len(chosen),
            np.quantile(quality, [0, 0.5, 1]),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        del data
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output, **save)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--lex", type=Path, default=Path("lab/lex"))
    p.add_argument("--per", type=int, default=640)
    p.add_argument("--size", type=int, nargs=3, default=(256, 256, 192))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.17)
    torch.set_num_threads(1)
    run(args)
