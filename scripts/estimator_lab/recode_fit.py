"""Fit an identical method in each embedding using outside factual trials."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.learned_axes import task_orientation

from .confirm_models import digest
from .event_train import trials


def run(a):
    started = time.monotonic()
    cfg = json.loads((a.data / "manifest.json").read_text())
    token = digest(a.trials)
    if token in (cfg["prior"], cfg["directions"]):
        raise ValueError("use new trials")
    cohorts = a.data / "cohorts.npz"
    if cfg["patients"] != digest(cohorts):
        raise ValueError("unmatched participants")
    with np.load(cohorts) as f:
        if np.intersect1d(f["aux"], f["query"]).size or len(np.unique(f["aux"])) != len(f["aux"]):
            raise ValueError("patient overlap")
        treatment, response = trials(a.trials, f["people"], f["aux"])
        site, reference = f["site"], f["reference"]
    a.out.mkdir(exist_ok=False, parents=True)
    print("historical", treatment.shape, len(np.unique(site)), int(reference.sum()), flush=True)
    report = {
        "input": digest(a.data / "manifest.json"),
        "trials": token,
        "code": digest(Path(__file__)),
        "method": digest(Path(task_orientation.__file__)),
        "fits": {},
    }
    for key in ("original", "expanded", "clutter", "nonlinear"):
        path = a.data / (key + ".npz")
        if digest(path) != cfg["files"][key]:
            raise ValueError("different embedding")
        with np.load(path, allow_pickle=False) as f:
            # Fit before even loading target people. The same choices for every input.
            proj, stats = task_orientation.estimate(
                f["source"], treatment, response, site, reference
            )
            where = a.out / (key + "_map.npz")
            proj.save(where, cfg["files"][key])
            target = proj.transform(f["target"])
        if key == "original":
            control = target
        result = a.out / (key + ".npy")
        np.save(result, target)
        stats.update(mapping=digest(where), projected=digest(result))
        if target.shape == control.shape:
            stats.update(
                difference=float(np.sqrt(np.mean((target - control) ** 2))),
                maximum=float(abs(target - control).max()),
            )
        report["fits"][key] = stats
        print(key, stats, round(time.monotonic() - started, 1), flush=True)
    (a.out / "calibration.json").write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--trials", type=Path, default=Path("lab/chart_tasks/parallel.npz"))
    run(p.parse_args())
