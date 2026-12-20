"""Produce observed historical trials with a prespecified block of input fields removed.

This module belongs to the simulator. The model reads only the resulting
randomized treatments and factual responses through its usual input API.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import chart_trials
from .confirm_models import digest
from .history import cohorts

# Hold out lab and body measurements together with close derivatives. A
# separate deletion changes the dimension without excluding these quantities.
EXCLUSIONS = {
    "quantity": [
        "height_cm",
        "weight_kg",
        "creatinine",
        "albumin",
        "hemoglobin",
        "platelets",
        "anc",
        "ldh",
        "bilirubin",
        "alt",
        "weight_loss",
        "frailty_count",
        "crcl",
        "calvert_term",
        "log_ldh_ratio",
        "platelet_band",
        "bilirubin_band",
        "crcl_slope_180",
        "weight_change_180",
        "ldh_jump_60",
        "platelet_nadir_180",
        "anc_cv_180",
    ],
    "other": [
        "medication_count",
        "polypharmacy",
        "diabetes",
        "heart_failure",
        "copd",
        "ckd",
        "prior_mi",
        "hearing_loss",
        "falls",
        "adl_help",
        "cognitive",
        "incontinence",
        "slow_gait",
        "limited_support",
        "insurance_tier",
        "transport_barrier",
        "financial_distress",
        "outside_fragmented_care",
        "ses_barrier_score",
        "ed_visits_90",
        "days_since_discharge",
        "pro_dropoff_60d",
    ],
}
# Exactly the historical task budgets and seeds used with all measurements.
SOURCES = {"parallel": (3072, 8440198), "other": (1536, 9133625)}


def restricted(table, names, kind):
    if table.ndim != 2 or table.shape[1] != len(names) or len(set(names)) != len(names):
        raise ValueError("ambiguous table")
    group = EXCLUSIONS[kind]
    if len(set(group)) != 22 or not set(group) <= set(names):
        raise ValueError("unrecognized clinical fields")
    mask = np.array([n not in group for n in names])
    if mask.sum() < 3:
        raise ValueError("insufficient inputs")
    # Omit before imputation, construction of missingness flags, scaling or task draws.
    return table[:, mask].copy(order="C")


def emit(out, values, ids, tasks, seed):
    """All patient links are discarded except a digest of the complete order."""
    treatment, y = chart_trials.create(values, tasks=tasks, seed=seed)
    tmp = out.with_suffix(".tmp")
    with tmp.open("xb") as f:
        np.savez(f, treatment=treatment, response=y, identity=chart_trials.design(ids))
    tmp.replace(out)
    return digest(out)


def run(a):
    meta, ix, keep, _ = cohorts(a.root)
    ids = np.flatnonzero(keep)
    source = a.root / "train/documented.fp64.npy"
    values = np.load(source, mmap_mode="r", allow_pickle=False)
    if values.shape != (len(ix), 78) or len(ids) != 84945:
        raise ValueError("different patient population")
    x = restricted(values[ids], meta["documented_columns"], a.kind)
    a.out.mkdir(parents=True, exist_ok=True)
    for tag in a.panels:
        n, seed = SOURCES[tag]
        p = a.out / (tag + ".npz")
        audit = a.out / (tag + ".json")
        spec = {
            "version": 1,
            "kind": a.kind,
            "patients": chart_trials.design(ids),
            "size": len(ids),
            "tasks": n,
            "seed": seed,
            "remaining": x.shape[1],
            "removed": EXCLUSIONS[a.kind],
            "table": digest(source),
            "input": digest(a.root / "manifest.json"),
            "code": digest(Path(__file__)),
            "simulator": digest(Path(chart_trials.__file__)),
        }
        if p.exists() or audit.exists():
            if json.loads(audit.read_text()) != {"spec": spec, "trials": digest(p)}:
                raise ValueError("historical sources changed")
        else:
            trial_hash = emit(p, x, ids, n, seed)
            audit.write_text(
                json.dumps(
                    {"spec": spec, "trials": trial_hash}, sort_keys=True, indent=2
                )
                + "\n"
            )
        print(a.kind, tag, len(ids), n, digest(p), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("kind", choices=EXCLUSIONS)
    p.add_argument("--panels", choices=SOURCES, nargs="+", default=list(SOURCES))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    run(p.parse_args())
