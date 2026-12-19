"""Development feature tests after removal of the repeated structured summary."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import expit

from oci.estimator_lab.study import ENDPOINTS, Study

from .clean_inputs import read
from .development import Example
from .history import DEVELOP, cohorts
from .notes_panel import BASIC
from .novelty import normalize, observe
from .validate_representations import observed

VIEWS = (
    "small",
    "standard",
    "large",
    "visits",
    "large+visits",
    "large+pairs",
    "large+pairs+visits",
    "large+pairs+visits+table",
)
N = 4096


def inputs(i, folder=Path("lab/clean"), root=Path("lab/rich_arrays")):
    key = DEVELOP[i]
    meta, _, _, groups = cohorts(root)
    ids, features = read(folder, key)
    if (
        not np.isin(ids, groups[key]).all()
        or len(ids) != N + 512
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("invalid histories")
    names = meta["documented_columns"]
    raw = np.load(root / "train" / "documented.fp64.npy", mmap_mode="r")[ids]
    data = {
        k: features[v + "_words_logcosh"]
        for k, v in zip(
            ("small", "standard", "large"), ("denoise64", "balance96", "scale128"), strict=True
        )
    }
    data.update(
        {
            k: features[k]
            for k in (
                "visits",
                "pairs",
                "fused_logcosh",
                "scale80_words_logcosh",
                "plain96_words_logcosh",
            )
        }
    )
    data["table"] = raw[:, [names.index(c) for c in BASIC]]
    return raw, names, data


def detailed(i):
    raw, names, values = inputs(i)
    fields = list(VIEWS) + [
        "pairs",
        "table",
        "standard+visits",
        "fused_logcosh",
        "scale80_words_logcosh",
        "plain96_words_logcosh",
    ]
    yield from probes(i, raw, names, values, fields)


def probes(i, raw, names, values, fields):
    for view in fields:
        x = np.column_stack([values[k] for k in view.split("+")]).astype(float)
        finite = np.isfinite(raw)
        for mask in np.unique(finite, axis=1).T:
            c = np.flatnonzero(mask[:N])
            q = N + np.flatnonzero(mask[N:])
            if min(len(c), len(q)) < 100:
                continue
            ids = np.flatnonzero((finite == mask[:, None]).all(0))
            cols = ids[(raw[c][:, ids].std(0) > 1.0e-6) & (raw[q][:, ids].std(0) > 1.0e-6)]
            if not len(cols):
                continue
            matrix = raw[:, cols]
            r, cor = observed(x, matrix, c, q)
            for j, k in enumerate(cols):
                yield {
                    "cohort": DEVELOP[i],
                    "generic": int(k < 70),
                    "name": names[k],
                    "view": view,
                    "r2": r[j],
                    "corr": cor[j],
                }


def studies(
    i,
    views=(
        "small+pairs",
        "standard+pairs",
        "large+pairs",
        "large+pairs+visits",
        "large+pairs+visits+table",
    ),
    *,
    reader=inputs,
):
    raw, names, values = reader(i)

    def g(col):
        return normalize(raw[:, names.index(col)])

    state = raw[:, 70:]
    cols = np.flatnonzero(np.isfinite(state[:N]).all(0) & (state[:N].std(0) > 0.06))
    rng = np.random.default_rng([834487, i])
    m, z, other = [normalize(v) for v in state[:, rng.choice(cols, 3, replace=False)].T]
    c, f, w, t, age, kidney, h, disability = [
        g(k)
        for k in [
            "triage_call_count_90",
            "frailty_count",
            "weight_change_180",
            "note_count_180",
            "age",
            "creatinine",
            "hemoglobin",
            "ecog",
        ]
    ]
    # Same observational case mix across representations. No model
    # receives the factors, or their role, as a feature.
    risk = normalize(0.45 * m - 0.55 * w - 0.5 * h + 0.48 * f - 0.35 * z + 0.20 * c)
    select = 0.45 * age + 0.38 * disability + 0.3 * t + 0.55 * c - 0.42 * h + 0.6 * other
    terms = {
        "null": np.zeros(len(risk)),
        "new": z,
        "labs": kidney * disability,
        "timing": c * w,
        "mixed": m * t * h,
    }
    for j, (name, v) in enumerate(terms.items()):
        rng = np.random.default_rng([33475, i, j])
        a = rng.random(N) < expit(select[:N] + rng.uniform(-0.7, 0.7))
        contrast = normalize(np.tanh(0.7 * v)) * rng.uniform(0.24, 0.67)
        if name != "null":
            contrast += rng.uniform(-0.34, 0.34)
        delta = contrast[:, None] * (np.arange(2) - rng.uniform(0.0, 1.0))
        base = risk * rng.uniform(0.75, 1.25) + rng.uniform(-1.0, 1.0)
        for ot in ENDPOINTS:
            target, y, unit, ev, hor = observe(ot, rng, base, delta, a)
            for view in views:
                x = np.column_stack([values[k] for k in view.split("+")])
                info = {
                    "view": view,
                    "law": name,
                    "seed": i,
                    "cohort": DEVELOP[i],
                    "ot": ot,
                    "n": N,
                    "p": x.shape[1],
                }
                s = Study(x[:N], a, y, x[N:], ot, ev, hor)
                yield Example(s, target[N:], unit, info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("--counts", type=int, default=len(DEVELOP))
    a = p.parse_args()
    with a.csv.open("x", newline="") as f:
        writer = None
        for i in range(a.counts):
            for row in detailed(i):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            print(DEVELOP[i], flush=True)
