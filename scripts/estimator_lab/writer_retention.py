"""Identify where the writer-specific readers lose patient information.

Diagnostics only. The final file contains reconstruction errors. No fitted
measurement functions leave this module. The treatment estimator and reader
trainers never access these probes or named measurement labels.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oci.learned_axes.parallel import paired_targets
from oci.note_learning.directions import Projection
from oci.note_learning.full_text import Architecture, FullReader
from oci.note_learning.response import labels

from . import measurement_probe as mp
from . import writer_populations as people
from . import writer_read
from .confirm_models import digest
from .event_train import trials
from .raw_histories import split
from .sequence_trials import digest as group_digest
from .writer_eval import strata


def reconstruction(x, raw, names, tr, va):
    """Train ridge on the fitting group, assess on observed new patient values."""
    if (
        len(x) != len(raw)
        or raw.ndim != 2
        or raw.shape[1] != len(names)
        or x.ndim != 2
        or not np.isfinite(x).all()
        or np.isinf(raw).any()
        or min(len(tr), len(va)) == 0
        or len(np.unique(np.r_[tr, va])) != len(tr) + len(va)
        or min(min(tr), min(va)) < 0
        or max(max(tr), max(va)) >= len(raw)
    ):
        raise ValueError("inconsistent partitions or measurements")
    indices = np.r_[tr, va]
    table = raw[indices]
    finite = np.isfinite(table)
    _, groups = np.unique(finite, axis=1, return_inverse=True)
    for k in np.unique(groups):
        cols = np.flatnonzero(groups == k)
        use = finite[:, cols[0]]
        n = int(use[: len(tr)].sum())
        q = int(use[len(tr) :].sum())
        if min(n, q) < 100:
            continue
        observed = table[use][:, cols]
        ok = (observed[:n].std(0) > 1e-6) & (observed[n:].std(0) > 1e-6)
        if not ok.any():
            continue
        y = observed[:, ok]
        single, multi = mp.estimates(x[indices[use]].astype(float), y, n)
        one = mp.accuracy(y, single, n)
        many = mp.accuracy(y, multi, n)
        for i, r, t in zip(cols[ok], one, many, strict=True):
            yield {
                "name": names[i],
                "generic": i < 70,
                "one": r,
                "many": t,
                "train": n,
                "test": q,
            }


def population(a, info):
    """Checks the exact rows used for this writer, excluding other sources."""
    _, _, all_ids, rows, site, ref, tr, va = people.spec(a)
    for key, idx in (("train_sha", tr), ("valid_sha", va), ("ref_sha", ref)):
        if info[key] != group_digest(rows[idx]):
            raise ValueError("different historical partition")
    if info["historical"] != group_digest(rows) or info["trials"] != digest(a.trials):
        raise ValueError("different historical labels")
    assigned, response = trials(a.trials, all_ids, rows)
    z = labels(assigned, response, ref)
    device = torch.device(a.device)
    x, _, _, _ = paired_targets(
        torch.as_tensor(z, device=device),
        torch.as_tensor(site, device=device),
        torch.as_tensor(tr, device=device),
        count=info["controls"]["count"],
        penalty=0.45,
    )
    return x.cpu().numpy(), site, rows, tr, va


def task_rows(a, info, raw, names):
    x, site, rows, tr, va = population(a, info)
    y = raw[rows, :70].copy()
    # Remove site offsets only for the diagnosis in the historical population.
    for g in np.unique(site):
        ref = tr[site[tr] == g]
        mean = np.nansum(y[ref], 0) / np.maximum(1, np.isfinite(y[ref]).sum(0))
        y[site == g] -= mean
    for row in reconstruction(x, y, names[:70], tr, va):
        yield {
            "stage": "targets",
            "context": "historical",
            "query": "historical",
            "cohort": "historical",
            **row,
        }


def study_rows(a, path, info, raw, names, writers, *, hidden=True):
    version = json.loads((path / "export/basis.json").read_text())
    schema = version["setup"]
    if (
        schema["training"] != digest(path / "best.json")
        or schema["model"] != digest(path / "best.pt")
        or version["sha"] != digest(path / "export/basis.npz")
    ):
        raise ValueError("other reader or projection")
    if hidden:
        weights = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
        model = FullReader(Architecture(**weights["config"]))
        model.load_state_dict(weights["reader"])
        model = model.to(a.device).eval()
        # Compare hidden and projected scores from the same FP32 pass. Keep
        # the original mixed-precision archive as a separate condition.
        a.bf16 = False
        proj = Projection.load(path / "export/basis.npz", schema["model"])
    for name, rows in split(a.root, "develop"):
        groups = strata(writers[rows])
        with np.load(
            path / "export/values/develop" / (name + ".npz"), allow_pickle=False
        ) as f:
            np.testing.assert_array_equal(f["rows"], rows)
            if (
                str(f["model"]) != digest(path / "export/basis.json")
                or str(f["group"]) != "develop"
            ):
                raise ValueError("unexpected development features")
            data = {"projected": f["learned_text"]}
        if hidden:
            z = writer_read.encode(
                model, a, "develop", name, info["tokenizer"], rows, rows
            )
            data["hidden"] = z
            data["reprojected"] = proj.transform(z)
            error = data["reprojected"] - data["projected"]
            ratio = float(
                np.sqrt(np.mean(error**2) / data["projected"].var(axis=0).mean())
            )
            if not np.isfinite(ratio) or ratio > 0.1:
                raise ValueError(
                    "unexpected discrepancy after reading histories in FP32"
                )
            print("projection", name, "relative RMSE", ratio, flush=True)
        for stage, x in data.items():
            for c, (left, _) in groups.items():
                for q, (_, right) in groups.items():
                    for row in reconstruction(x, raw[rows], names, left, 4096 + right):
                        yield {
                            "stage": stage,
                            "context": c,
                            "query": q,
                            "cohort": name,
                            **row,
                        }


def run(a):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)
    raw = np.load(a.root / "train/documented.fp64.npy", mmap_mode="r")
    names = json.loads((a.root / "manifest.json").read_text())["documented_columns"]
    writers = people.origin(a.root, a.corpus)
    a.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for base in a.bases:
        for a.writer in people.SOURCES:
            path = base / a.writer
            info = json.loads((path / "best.json").read_text())
            control = info["controls"]
            a.partition = control["partition"]
            if control["writer"] != a.writer or info["tokenizer"] != digest(
                a.data / "tokenizer.json"
            ):
                raise ValueError("wrong reader or notes")
            out = a.out / (base.name + "_" + a.writer + ".csv")
            if out.exists():
                raise FileExistsError(out)
            common = {
                "fit": base.name,
                "reader": a.writer,
                "seed": control["seed"],
                "partition": a.partition,
                "model": digest(path / "best.pt"),
            }
            rows = []
            if not a.projected:
                rows += list(task_rows(a, info, raw, names))
            rows += list(
                study_rows(a, path, info, raw, names, writers, hidden=not a.projected)
            )
            pd.DataFrame(rows).assign(**common).to_csv(out, index=False)
            print(
                base.name,
                a.writer,
                len(rows),
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("bases", type=Path, nargs="+")
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--data", type=Path, default=Path("lab/raw_notes"))
    p.add_argument("--trials", type=Path, default=Path("lab/chart_tasks/parallel.npz"))
    p.add_argument("--projected", action="store_true")
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
