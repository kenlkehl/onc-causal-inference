"""Find repeatable measurements from two nonoverlapping panels of trials."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.learned_axes.parallel import corr, paired_targets

from .sequence_trials import digest, population


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    start = time.monotonic()
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.39)
    torch.set_float32_matmul_precision("highest")
    info, data, tr, va, w, assign, site = population(a)
    del data, assign
    print(
        "factual",
        w.shape,
        "training",
        len(tr),
        "held",
        len(va),
        round(time.monotonic() - start, 1),
        flush=True,
    )
    seen = torch.as_tensor(tr, device=a.device)
    hold = torch.as_tensor(va, device=a.device)
    source = torch.as_tensor(w, device=a.device)
    label, one, two, p = paired_targets(
        source, torch.as_tensor(site, device=a.device), seen, count=a.count, penalty=a.penalty
    )
    if not torch.isfinite(label).all():
        raise ValueError("nonfinite labels")
    # Diagnostics for the batches split by patient. No downstream weights
    # are computed using held-out patients.
    diagnostics = (
        torch.stack(
            (p.strength, corr(one[seen], two[seen]), corr(one[hold], two[hold]), label[hold].std(0))
        )
        .cpu()
        .numpy()
    )
    for lo in range(0, a.count, 16):
        print(
            lo,
            "regularized/train/held/sd",
            diagnostics[:, lo : lo + 16].mean(1).round(4).tolist(),
            flush=True,
        )
    print("elapsed", round(time.monotonic() - start, 1), flush=True)
    info.update(rank=a.count, penalty=a.penalty, partitions=digest(np.r_[tr, va, site]))
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("xb") as f:
        np.savez(
            f,
            info=json.dumps(info, allow_nan=False),
            labels=label.cpu().numpy(),
            diagnostics=diagnostics,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--trials", type=Path, default=Path("lab/chart_tasks/parallel.npz"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--count", type=int, default=192)
    p.add_argument("--penalty", type=float, default=0.45)
    p.add_argument("--device", default="cuda")
    p.set_defaults(indices=None)
    run(p.parse_args())
