"""Use co-observed records to teach the text reader.

Only auxiliary participants' histories are used. The additional task asks
the reader to reconstruct within-site variation of the temporal encoder.
Patient, treatment and outcome information from a future site do not enter.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oci.trajectory_learning import encoder

from .confirm_models import digest
from .raw_histories import split
from .sequence_trials import digest as people
from .series_fit import partitions


def recurrent(x, site, training, *, k=64, ridge=0.04):
    """Principal directions of within-study variation, soft whitening."""
    if (
        x.ndim != 2
        or not np.isfinite(x).all()
        or not 1 <= k <= x.shape[1]
        or ridge < 0
        or site.shape != (len(x),)
        or training.ndim != 1
        or len(np.unique(training)) != len(training)
        or training.dtype.kind not in "iu"
        or not len(training)
        or training.min() < 0
        or training.max() >= len(x)
    ):
        raise ValueError("invalid training rows")
    keep = np.zeros(len(x), bool)
    keep[training] = True
    r = x.astype(float)
    for j in np.unique(site):
        group = site == j
        if not np.any(keep & group):
            raise ValueError("no training examples for cohort")
        r[group] -= r[group & keep].mean(0)
    z = r[keep]
    val, vec = np.linalg.eigh(z.T @ z / len(z))
    val, vec = val[-k:][::-1], vec[:, -k:][:, ::-1]
    if not (val[-1] > 0):
        raise ValueError("constant coordinates")
    # Fix signs to aid reproducibility. No clinical reference is used.
    signs = np.sign(vec[np.abs(vec).argmax(0), np.arange(k)])
    target = (r @ vec) * signs / np.sqrt(val + ridge * val.mean())
    return target.astype(np.float32), val


def prepare(a):
    torch.set_num_threads(1)
    ids, site, ref, tr, va = partitions(split(a.root, "auxiliary"))
    version = digest(a.temporal)
    _, _, info = encoder.load(a.temporal)
    with np.load(a.hidden, allow_pickle=False) as rows:
        if str(rows["reader"]) != version or not np.array_equal(rows["rows"], ids):
            raise ValueError("unmatched histories")
        x = rows["features"]
    with np.load(a.outcomes, allow_pickle=False) as base:
        meta = json.loads(str(base["info"]))
        if (
            meta["partitions"] != people(np.r_[tr, va, site])
            or any(
                info[t] != meta[t]
                for t in ("partitions", "trials", "ref_sha", "train_sha", "valid_sha")
            )
            or info["labels"] != digest(a.outcomes)
            or a.targets > meta["rank"]
            or a.targets < 1
        ):
            raise ValueError("unmatched trials or auxiliary cohorts")
        y = base["labels"][:, : a.targets]
    for name, index in [("train", tr), ("valid", va), ("ref", ref)]:
        if people(ids[index]) != meta[name + "_sha"]:
            raise ValueError("unmatched patient split")
    z, var = recurrent(x, site, tr, k=a.rank, ridge=a.ridge)
    labels = np.concatenate([y, z], 1)
    if labels.shape != (len(x), a.rank + a.targets) or not np.isfinite(labels).all():
        raise ValueError("expected complete training labels")
    meta.update(
        rank=labels.shape[1],
        temporal=version,
        trajectories=digest(a.hidden),
        canonical=digest(a.outcomes),
        reconstruction=a.rank,
        auxiliary_ridge=a.ridge,
        directions=a.targets,
    )
    print(labels.shape, len(tr), len(va), var[[0, -1]], z[tr].std(), z[va].std(), flush=True)
    with a.out.open("xb") as f:
        np.savez(f, info=json.dumps(meta), labels=labels)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--outcomes", type=Path, default=Path("lab/chart_tasks/canonical.npz"))
    p.add_argument("--temporal", type=Path, default=Path("lab/series/reader/best.pt"))
    p.add_argument("--hidden", type=Path, default=Path("lab/neural/combinedSeries/auxiliary.npz"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--targets", type=int, default=96)
    p.add_argument("--ridge", type=float, default=0.04)
    prepare(p.parse_args())
