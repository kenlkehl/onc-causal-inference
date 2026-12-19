"""Compress auxiliary clinical studies into randomized response associations."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.note_learning.utility import outcome_moments, pair_moments, structural_profile

from .fit_similarity import load
from .raw_histories import split


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    start = time.monotonic()
    cuda = torch.device(a.device).type == "cuda"
    if cuda:
        torch.cuda.set_per_process_memory_fraction(0.34)
    torch.set_float32_matmul_precision("highest")
    batches = split(a.root, "auxiliary")
    tr, va, info = load(a)
    a.out.mkdir(exist_ok=False, parents=True)
    version = None
    for panel, j in zip(tr + va, a.fit + a.hold, strict=True):
        key, expected = batches[j]
        with np.load(a.shared / "auxiliary" / (key + ".npz")) as f:
            np.testing.assert_array_equal(f["rows"], expected)
            if version is None:
                version = str(f["model"])
            if str(f["model"]) != version or str(f["group"]) != "auxiliary":
                raise ValueError("different shared encoders")
            ix = np.searchsorted(expected, panel.ids)
            np.testing.assert_array_equal(expected[ix], panel.ids)
            h = torch.as_tensor(f["learned_response"][ix], device=a.device, dtype=torch.float32)
        z = panel.x.float()
        profile = structural_profile(z, panel)
        marginal = outcome_moments(z, panel.labels)
        additional = pair_moments(z, panel.labels, h, penalty=a.penalty)
        if not all(torch.isfinite(v).all() for v in (profile, additional, marginal)):
            raise ValueError("invalid training moments")
        keep = panel.active
        with (a.out / (str(j) + ".npz")).open("xb") as f:
            np.savez(
                f,
                profile=profile[keep].cpu().numpy(),
                marginal=marginal[keep].cpu().numpy(),
                additional=additional[keep].cpu().numpy(),
                patients=len(z),
            )
        print(
            j,
            key,
            int(keep.sum()),
            "mean",
            float(marginal[:, 0, 0, 0].mean()),
            float(additional[:, 0, 0, 0].mean()),
            "peak",
            round(torch.cuda.max_memory_allocated() / 1.0e9, 2) if cuda else 0,
            "elapsed",
            round(time.monotonic() - start, 1),
            flush=True,
        )
        del z, profile, marginal, additional, h
    info.update(fit=a.fit, hold=a.hold, shared=version, penalty=a.penalty, paired=True)
    (a.out / "info.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/similarity"))
    p.add_argument("--trials", type=Path, default=Path("lab/chart_tasks/other.npz"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--shared", type=Path, default=Path("lab/neural/all_triallinear/values"))
    p.add_argument("--background", type=Path, default=Path("lab/similarity/other"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--fit", type=int, nargs="+", default=list(range(16)))
    p.add_argument("--hold", type=int, nargs="+", default=list(range(16, 21)))
    p.add_argument("--penalty", type=float, default=0.08)
    p.set_defaults(batch=4)
    run(p.parse_args())
