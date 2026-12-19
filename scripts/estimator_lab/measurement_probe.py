"""Is the problem locating clinical signals, or combining them?

Evaluation only. This measures how much one could recover with a separate,
labeled measurement study. No readouts, intermediate traits, coefficients
or formula indicators are ever available to a study predictor.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve

from .clean_panel import N
from .history import DEVELOP
from .neural_panel import REFERENCE, inputs
from .novelty import normalize


def factors(i, raw, names):
    # Match the four nonconstant generating terms of clean_panel.studies.
    state = raw[:, 70:]
    cols = np.flatnonzero(np.isfinite(state[:N]).all(0) & (state[:N].std(0) > 0.06))
    rng = np.random.default_rng([834487, i])
    m, z, _ = rng.choice(cols, 3, replace=False)
    chosen = {
        "new": [names[70 + z]],
        "labs": ["creatinine", "ecog"],
        "timing": ["triage_call_count_90", "weight_change_180"],
        "mixed": [names[70 + m], "note_count_180", "hemoglobin"],
    }
    return {
        key: np.column_stack([normalize(raw[:, names.index(field)]) for field in fields])
        for key, fields in chosen.items()
    }


def term(z):
    return np.tanh(0.7 * z.prod(1))


def standardized(x, n):
    c = x[:n].mean(0)
    s = np.maximum(x[:n].std(0), 1.0e-6)
    return ((x - c) / s).clip(-7, 7)


def estimates(x, targets, n):
    """Context-only ridge and best context coordinate for each target."""
    z = standardized(np.asarray(x, dtype=float), n)
    mean = targets[:n].mean(0)
    d = targets[:n] - mean
    g = z[:n].T @ z[:n]
    r = z[:n].T @ d
    var = np.maximum(g.diagonal(), 1.0e-10)
    k = (r**2 / var[:, None]).argmax(0)
    a = mean + z[n:, k] * (r[k, np.arange(len(k))] / var[k])
    g.flat[:: len(g) + 1] += 0.002 * n
    b = mean + z[n:] @ solve(g, r, assume_a="pos")
    return a, b


def accuracy(actual, pred, n):
    denom = ((actual[n:] - actual[:n].mean(0)) ** 2).mean(0)
    if (denom < 1.0e-10).any():
        raise ValueError("constant held measurement")
    return 1 - ((actual[n:] - pred) ** 2).mean(0) / denom


def visit(x, terms, n, seed=342):
    if not 2 <= n < len(x) or not np.isfinite(x).all():
        raise ValueError("expected context and query features")
    all_values = np.column_stack([np.column_stack([v, term(v)]) for v in terms.values()])
    if not np.isfinite(all_values).all():
        raise ValueError("missing measurements")
    single, multi = estimates(x, all_values, n)
    rng = np.random.default_rng(seed)
    idx = np.r_[rng.permutation(n), np.arange(n, len(x))]
    _, control = estimates(x[idx], all_values, n)
    offset = 0
    for name, y in terms.items():
        k = y.shape[1]
        a = single[:, offset : offset + k]
        b = multi[:, offset : offset + k]
        c = control[:, offset : offset + k]
        # Oracle knowledge of which measurement functions to combine is
        # deliberately confined to this post-hoc diagnostic.
        target = term(y)
        acc = accuracy(y, b, n)
        output = {
            "linear": accuracy(target, multi[:, offset + k], n),
            "coordinates": accuracy(target, term(a), n),
            "composed": accuracy(target, term(b), n),
            "placebo": accuracy(target, term(c), n),
            "weakest": acc.min(),
            "product": np.prod(acc.clip(0, 1)),
            "order": k,
        }
        for j in range(k):
            output[f"factor_{j + 1}"] = acc[j]
        yield {"law": name, **output}
        offset += k + 1


def run(a):
    rows = []
    for i in a.indices:
        for g in a.groups:
            for tag in ["reference", *a.readers]:
                model, view = (
                    tag.split("/", 1)
                    if tag != "reference"
                    else (a.readers[0].split("/", 1)[0], REFERENCE[g])
                )
                y, names, values = inputs(i, g, a.root / model / "values")
                x = np.column_stack([values[k] for k in view.split("+")])
                data = factors(i, y, names)
                for item in visit(x, data, N, seed=2900 + i):
                    rows.append(dict(cohort=DEVELOP[i], group=g, reader=tag, **item))
            print(i, g, flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    result = pd.DataFrame(rows)
    keys = ["group", "reader", "law"]
    if result.duplicated(keys + ["cohort"]).any():
        raise ValueError("duplicate probe")
    result.to_csv(a.out / "detail.csv", index=False)
    result.groupby(keys).mean(numeric_only=True).to_csv(a.out / "means.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--root", type=Path, default=Path("lab/neural"))
    p.add_argument(
        "--readers", nargs="+", default=["p2additive/learned_fusion", "axesrelative/learned_basis"]
    )
    p.add_argument("--groups", nargs="+", choices=list(REFERENCE), default=list(REFERENCE))
    run(p.parse_args())
