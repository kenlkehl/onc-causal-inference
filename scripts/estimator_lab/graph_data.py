"""Prepare clinical neighborhoods and training-only randomized response moments."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.learned_axes.context import Neighborhoods
from oci.learned_axes.target import associations, trial_kernel
from oci.note_learning.usage import Usage
from oci.note_learning.utility import structural_profile

from .confirm_models import digest
from .fit_similarity import load
from .raw_histories import split


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    start = time.monotonic()
    cuda = torch.device(a.device).type == "cuda"
    if cuda:
        torch.cuda.set_per_process_memory_fraction(0.30)
    torch.set_float32_matmul_precision("highest")
    usage, meta = Usage.load(a.prior, a.device)
    config = meta["info"]
    if a.fit != config["fit"] or a.hold != config["hold"]:
        raise ValueError("auxiliary populations changed")
    tr, va, info = load(a)
    if info["trials"] == config["trials"] or "within_population_tasks" not in info:
        raise ValueError("requires a new series of population-specific trials")
    if any(info[k] != config[k] for k in ("tokenizer", "background_sha")):
        raise ValueError("unexpected vocabulary")
    pop = split(a.root, "auxiliary")
    a.out.mkdir(exist_ok=False, parents=True)
    base = None
    for group, i in zip(tr + va, a.fit + a.hold, strict=True):
        key, rows = pop[i]
        with np.load(a.shared / "auxiliary" / (key + ".npz")) as f:
            np.testing.assert_array_equal(f["rows"], rows)
            if base is None:
                base = str(f["model"])
            if str(f["model"]) != base or str(f["group"]) != "auxiliary":
                raise ValueError("shared representation changed")
            ix = np.searchsorted(rows, group.ids)
            np.testing.assert_array_equal(rows[ix], group.ids)
            h = torch.as_tensor(f["learned_response"][ix], device=a.device, dtype=torch.float32)
        z = group.x.float()
        profile = structural_profile(z, group)
        graph, x = Neighborhoods.fit(
            z, profile, group.active, usage, rank=a.rank, neighbors=a.neighbors, power=a.power
        )
        kernel = trial_kernel(group.labels, h)
        values = associations(graph, x, kernel)
        if not torch.isfinite(values).all():
            raise ValueError("nonfinite target")
        with (a.out / (str(i) + ".npz")).open("xb") as f:
            np.savez(
                f,
                features=graph.features.cpu().numpy(),
                corr=graph.corr.cpu().numpy(),
                target=values.cpu().numpy(),
            )
        print(
            i,
            key,
            list(values.shape),
            values[:, :, 0, 0].mean(0).tolist(),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        del z, x, h, graph, kernel, values
    info.update(
        fit=a.fit,
        hold=a.hold,
        prior=digest(a.prior),
        shared=base,
        rank=a.rank,
        neighbors=a.neighbors,
        power=a.power,
    )
    (a.out / "info.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("lab/similarity"))
    p.add_argument("--trials", type=Path, default=Path("lab/chart_tasks/local.npz"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--shared", type=Path, default=Path("lab/neural/all_triallinear/values"))
    p.add_argument("--prior", type=Path, default=Path("lab/neural/additive/best.pt"))
    p.add_argument("--background", type=Path, default=Path("lab/similarity/other"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--rank", type=int, default=240)
    p.add_argument("--neighbors", type=int, default=40)
    p.add_argument("--power", type=float, default=2.0)
    p.set_defaults(fit=list(range(16)), hold=list(range(16, 21)), batch=4)
    run(p.parse_args())
