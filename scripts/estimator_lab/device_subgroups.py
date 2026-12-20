"""Run a separate, fingerprinted version of group_studies with device arm fits.

This is an isolated process for the compute comparison. It redirects exactly
the two imported arm-regression call sites. Leave the original estimator and
its source fingerprints untouched. Treat its output as a different run.
"""

import argparse
import json
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from threading import active_count, current_thread, main_thread
from unittest.mock import patch

import numpy as np
import torch

from oci.estimator_lab import adaptive, adjustment, joint
from oci.representation_lab import tensor_arms

from . import group_studies as base
from . import reader_eval
from .extra_panel import checksum


@contextmanager
def isolated_solver(device):
    """Experiment-only swap in a dedicated interpreter. Never used by the API."""
    if current_thread() != main_thread() or active_count() != 1:
        raise RuntimeError("a dedicated single-worker process is required")
    if any(
        m.mean_prediction is not joint.mean_prediction for m in (adaptive, adjustment)
    ):
        raise RuntimeError("the reference implementation was already changed")
    solve = partial(tensor_arms.mean_prediction, device=device)
    with (
        patch.object(adaptive, "mean_prediction", solve),
        patch.object(adjustment, "mean_prediction", solve),
    ):
        yield


def agreement(old, new):
    """Compare all matched times, treatments, inputs and score fields."""
    if (
        old["header"]["labels"] != new["header"]["labels"]
        or old["header"]["case"] != new["header"]["case"]
    ):
        raise ValueError("different simulated study")
    errors = []
    for u, v in zip(old["fits"], new["fits"], strict=True):
        if u["meta"] != v["meta"]:
            raise ValueError("different treatment observations")
        for x, y in zip(u["reports"], v["reports"], strict=True):
            if x["view"] != y["view"] or x["features"] != y["features"]:
                raise ValueError("different representations")
            if x["scores"].keys() != y["scores"].keys():
                raise ValueError("different estimators")
            for method, scores in x["scores"].items():
                other = y["scores"][method]
                if scores.keys() != other.keys():
                    raise ValueError("different quantities")
                errors.append(
                    {
                        "view": x["view"],
                        "method": method,
                        "n": u["meta"]["n"],
                        "maximum": max(abs(scores[k] - other[k]) for k in scores),
                        "cate_mse": abs(scores["dmse"] - other["dmse"]),
                    }
                )
    return errors


def protocol(a):
    parent = argparse.Namespace(**vars(a))
    parent.out = a.reference
    parent.frozen = a.original
    design = base.protocol(parent)
    spec = {
        "version": "device-arms-1",
        "reference": a.original,
        "device": a.device,
        "torch": str(torch.__version__),
        "precision": "float64",
        "code": reader_eval.file_sha([Path(__file__), Path(tensor_arms.__file__)]),
        "panel": a.panel,
    }
    key = checksum(spec)
    file = a.out / "protocol.json"
    if a.out.resolve() == a.reference.resolve() or a.report == a.reference:
        raise ValueError("keep reference and experimental outputs separate")
    if not a.frozen and not file.exists():
        reader_eval.write(file, spec)
    if (a.frozen and key != a.frozen) or json.loads(file.read_text()) != spec:
        raise ValueError("changed accelerator or protocol")
    if not a.frozen:
        print(key, flush=True)
    return design


def check(a):
    """Check all completed standard cells, including fingerprinted empty cells."""
    parent = argparse.Namespace(**vars(a))
    parent.out = a.reference
    parent.frozen = a.original
    paths = list((a.reference / "conditions").rglob("*.json"))
    rows = []
    paired = 0
    for file in paths:
        original = json.loads(file.read_text())
        info = original["header"]["labels"]
        base.inspect(parent, info, original)
        target = base.location(a, info)
        if a.partial and not target.is_file():
            continue
        alternative = json.loads(target.read_text())
        base.inspect(a, info, alternative)
        paired += 1
        rows.extend(agreement(original, alternative))
    if not paired or not rows:
        raise ValueError("no matched reference scores")
    return {
        "conditions": paired,
        "comparisons": len(rows),
        "largest": max(r["maximum"] for r in rows),
        "largest_effect_mse": max(r["cate_mse"] for r in rows),
        "median": float(np.median([r["maximum"] for r in rows])),
    }


def run(a):
    torch.set_num_threads(1)
    info = protocol(a)
    if not a.frozen:
        return
    if sum(map(bool, [a.report, a.indices, a.check])) != 1:
        raise ValueError("specify exactly one operation")
    if a.check:
        print(json.dumps(check(a), allow_nan=False))
        return
    if a.report:
        return base.report(a)
    if any(i not in range(len(base.names(a.panel))) for i in a.indices) or len(
        set(a.indices)
    ) != len(a.indices):
        raise ValueError("invalid population indices")
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.10)
    with isolated_solver(a.device):
        base.run(a, info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("vectors", "clinical"))
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--original", required=True)
    p.add_argument("--frozen")
    p.add_argument("--report", type=Path)
    p.add_argument("--indices", type=int, nargs="+")
    p.add_argument("--check", action="store_true")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.set_defaults(outcomes=base.TARGETS, device="cuda")
    run(p.parse_args())
