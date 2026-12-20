"""Diagnostic only. Use labels to measure recoverability from the full vocabulary.

No learned word index, weights or patient predictions are exported. This must
remain separate from training or inference of the actual treatment models.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from . import clean_panel, context_words
from .history import DEVELOP
from .reader_holdout import CONTEXT


@torch.no_grad()
def reconstruction(v, y, n, device, *, sizes=(1, 4, 16), minimum=12):
    """Greedy linear readout of held measurements, all labels confined to training."""
    if (
        not 1 < n < len(v)
        or y.ndim != 2
        or len(y) != n
        or v.ndim != 2
        or not np.isfinite(v).all()
        or np.min(v) < 0
        or np.isinf(y).any()
        or minimum < 2
        or min(sizes) < 1
    ):
        raise ValueError("invalid fitting panel")

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    b = tensor(v)
    m = tensor(np.isfinite(y))
    t = tensor(np.where(np.isfinite(y), y, 0.0))
    count = m.sum(0).clamp_min(1.0)
    center = t.sum(0) / count
    residual = ((t - center) * m).T.contiguous()
    query = torch.zeros(len(b) - n, y.shape[1], device=device)
    result = {}
    # Standardize each expression separately on the observed rows for
    # each target. Subsequent steps choose the strongest residual correlation.
    x = torch.cat([(b > 0).float(), b], 1)
    u = x[:n]
    ok = (u > 0).sum(0)
    total = m.T @ u
    mean = total / count[:, None]
    norm = (m.T @ u.square() - mean * total).clamp_min(0.0)
    inv = torch.where((norm > 1e-4) & (ok >= minimum), norm.rsqrt(), 0.0)
    order = torch.arange(y.shape[1], device=device)
    for j in range(1, max(sizes) + 1):
        corr = (residual @ u - residual.sum(1, keepdim=True) * mean) * inv
        selected = corr.abs().argmax(1)
        scalar = corr[order, selected] * inv[order, selected]
        change = (x.index_select(1, selected) - mean[order, selected]) * scalar
        residual -= (change[:n] * m).T
        query += change[n:]
        if j in sizes:
            result[j] = (query + center).cpu().double().numpy()
    return result


def check(i, device):
    key, rows, x, _ = context_words.frequencies(i)
    with np.load(Path("lab/clean") / (key + ".npz")) as f:
        np.testing.assert_array_equal(rows, f["rows"])
    raw, names, _ = clean_panel.inputs(i)
    if key != DEVELOP[i]:
        raise ValueError("wrong clinical sample")
    preds = reconstruction(x, raw[:CONTEXT], CONTEXT, device)
    for j, name in enumerate(names):
        u = raw[CONTEXT:, j]
        keep = np.isfinite(u)
        left = raw[:CONTEXT, j]
        if (
            min(keep.sum(), np.isfinite(left).sum()) < 100
            or u[keep].std() < 1e-6
            or np.nanstd(left) < 1e-6
        ):
            continue
        scores = {
            f"step{k}": 1.0 - np.mean((z[keep, j] - u[keep]) ** 2) / np.var(u[keep])
            for k, z in preds.items()
        }
        yield {
            "cohort": key,
            "name": name,
            "generic": int(j < 70),
            "categories": len(np.unique(left[np.isfinite(left)])),
            **scores,
        }


def run(a):
    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.18)
    start = time.monotonic()
    out = []
    for i in range(len(DEVELOP)):
        out.extend(check(i, a.device))
        print(i, len(out), round(time.monotonic() - start, 1), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        w = csv.DictWriter(f, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(p.parse_args())
