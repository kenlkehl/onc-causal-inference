"""Learn to measure a new study by backpropagating through treatment prediction."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.similarity import Similarity, SimilarityConfig
from oci.note_learning.transfer import leave_score, penalties, score

from .fit_similarity import load, save


def episode(group, model, raw, ix, query, *, loo=False):
    w = model(group.profile, group.units, group.active)
    x = group.x.index_select(0, ix)
    z = (x * w).sum(-1)
    y = group.labels.index_select(0, ix)
    return leave_score(z, y, raw) if loo else score(z, y, raw, query)


@torch.no_grad()
def evaluate(groups, model, raw, samples, a):
    model.eval()
    components = []
    for g, ids in zip(groups, samples, strict=True):
        values = torch.stack([episode(g, model, raw, idx, a.query, loo=a.loo) for idx in ids])
        components.append(values.mean(0))
    return torch.stack(components).cpu().numpy()


def run(a):
    if (
        a.batch < 4
        or min(a.steps, a.evaluate, a.repeats, a.patience) < 1
        or not 0 < a.lr < 0.1
        or (not a.loo and not 2 <= a.query <= a.batch - 2)
        or not 0 < a.effect <= 16
    ):
        raise ValueError("invalid transfer design")
    start = time.monotonic()
    cuda = torch.device(a.device).type == "cuda"
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("highest")
    if cuda:
        torch.cuda.set_per_process_memory_fraction(0.36)
    tr, va, spec = load(a)
    a.out.mkdir(parents=True, exist_ok=False)
    model = Similarity(
        SimilarityConfig(spec["vocab"], a.dim, a.identity, a.dropout, a.background is not None)
    ).to(a.device)
    raw = torch.nn.Parameter(torch.tensor([4.0, 12.0], device=a.device))
    opt = torch.optim.AdamW(
        [{"params": model.parameters()}, {"params": [raw], "lr": 5 * a.lr, "weight_decay": 0.0}],
        lr=a.lr,
        weight_decay=0.025,
        fused=cuda,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.12)
    rng = np.random.default_rng(a.seed + 1)
    # The validation groups are disjoint from the training groups. Within
    # an episode both patient samples contribute unlabeled chart statistics.
    samples = [
        [
            torch.as_tensor(rng.permutation(len(g.x))[: a.batch], device=a.device)
            for _ in range(a.repeats)
        ]
        for g in va
    ]
    print("design", spec, flush=True)
    block = []
    best = -np.inf
    last = 0
    for k in range(a.steps + 1):
        if k:
            model.train()
            panel = tr[rng.integers(len(tr))]
            ix = torch.randperm(len(panel.x), device=a.device)[: a.batch]
            opt.zero_grad(set_to_none=True)
            parts = episode(panel, model, raw, ix, a.query, loo=a.loo)
            loss = -(parts[0] + a.effect * parts[1])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.50)
            opt.step()
            schedule.step()
            block.append(parts.detach())
        if k % a.evaluate == 0 or k == a.steps:
            val = evaluate(va, model, raw, samples, a)
            avg = np.mean(val[:, 0] + a.effect * val[:, 1])
            train = torch.stack(block).mean(0).cpu().numpy() if block else np.zeros(2)
            block.clear()
            if not np.isfinite(train).all() or not np.isfinite(avg):
                raise FloatingPointError("nonfinite held response score")
            lam = penalties(raw.detach()).cpu().numpy()
            print(
                "score",
                k,
                "train",
                np.round(train, 6),
                "held",
                np.round(val.mean(0), 6),
                "total",
                round(avg, 6),
                "penalties",
                np.round(lam, 3),
                "peak",
                round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else 0.0,
                "elapsed",
                round(time.monotonic() - start, 1),
                flush=True,
            )
            if avg > best:
                best = avg
                last = k
                save(a, model, dict(**spec, penalties=lam.tolist()), k, val)
            elif k - last >= a.evaluate * a.patience:
                break
    print("selected", last, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/similarity"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--trials", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--fit", nargs="+", type=int, default=list(range(16)))
    p.add_argument("--hold", nargs="+", type=int, default=list(range(16, 21)))
    p.add_argument("--identity", action="store_true")
    p.add_argument("--background", type=Path)
    p.add_argument(
        "--loo",
        action="store_true",
        help="use fixed-scale leave-one-out scores in place of query split",
    )
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--effect", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=0.002)
    for k, v in {
        "seed": 461359,
        "dim": 48,
        "steps": 2200,
        "evaluate": 100,
        "batch": 384,
        "query": 96,
        "repeats": 3,
        "patience": 6,
    }.items():
        p.add_argument("--" + k, type=int, default=v)
    run(p.parse_args())
