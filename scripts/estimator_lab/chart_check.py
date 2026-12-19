"""Independent patient-level simulation on new cancer families.

These are training-split charts held back from all representation learning
and development. No sealed benchmark data. The response generator can use
the documented table. Estimators receive only their specified observation
view. All text inputs are constructed in a separate module.
"""

from pathlib import Path

import numpy as np
from scipy.special import ndtr

from oci.estimator_lab.study import ENDPOINTS, Study

from .development import Example
from .external import factual, surfaces
from .history import CHECK, DEVELOP, cohorts
from .notes_panel import BASIC

CASES = ("null", "constant", "recognized", "new", "pair", "cross", "joint", "longitudinal")
N = 4096
Q = 512


def records(root, i):
    """Obtain only row membership. Negative indices for dry runs."""
    _, _, _, groups = cohorts(root)
    if not -len(DEVELOP) <= i < len(CHECK):
        raise ValueError("out of bounds")
    key = CHECK[i] if i >= 0 else DEVELOP[-1 - i]
    rows = groups[key]
    if len(rows) < N + Q:
        raise ValueError("need a larger population")
    return key, rng(i, 10).permutation(rows)[: N + Q]


def rng(i, *keys):
    return np.random.default_rng([965383350, int(i < 0), abs(int(i)), *keys])


def column(raw, cols, name, n):
    """Bound an observed input using context ranks, with a neutral missing value."""
    u = raw[:, cols.index(name)]
    v = np.sort(u[:n][np.isfinite(u[:n])])
    if len(v) < 2:
        raise ValueError("no values for evaluation covariate")
    z = (np.searchsorted(v, u, side="left") + np.searchsorted(v, u, side="right")) / len(v) - 1.0
    return np.where(np.isfinite(u), z, 0.0)


def drivers(i, x, cols, n=N):
    # Choose four new disease measurements with both levels represented
    # in context. No selection on response or a model's performance.
    status = x[:, 70:]
    use = np.isfinite(status[:n]).all(0) & (status[:n].std(0) > 0.09)
    choice = rng(i, 20).permutation(np.flatnonzero(use))[:4]
    if len(choice) < 4 or not np.isin(status[:, choice], [0.0, 1.0]).all():
        raise ValueError("need four binary disease observations")
    w, m, u, z = (2.0 * status[:, choice] - 1.0).T
    age, disability, kidney, blood, access, track, time = [
        column(x, cols, name, n)
        for name in (
            "age",
            "ecog",
            "creatinine",
            "hemoglobin",
            "limited_support",
            "note_count_180",
            "days_since_triage_call",
        )
    ]
    seed = rng(i, 30)
    # Each term below has at most three distinct inputs. Case mix,
    # responses and prognosis can be correlated.
    base = np.column_stack((age, disability, u, m * kidney, access)) @ seed.dirichlet(
        [1.0, 1.4, 1.0, 0.9, 0.75]
    )
    select = np.column_stack((disability, u, age, z, kidney * m)) @ seed.dirichlet(
        [1.3, 1.4, 1.0, 0.9, 0.9]
    )
    followup = 0.6 * age + 0.4 * z
    curves = [
        np.zeros(len(x)),
        np.zeros(len(x)),
        np.tanh(2.8 * (blood - 0.2)),
        w,
        w * m,
        w * np.sign(kidney) * np.tanh(2.0 * disability),
        w * z * m,
        np.sin(2.5 * track + 1.8 * time - 1.3 * age),
    ]
    return base, select, followup, curves


def labels(i, x, cols, n=N):
    background, selection, followup, effects = drivers(i, x, cols, n)
    for j, (law, z) in enumerate(zip(CASES, effects, strict=True)):
        risk, base, by_arm = surfaces(background, z, law, rng(i, 40, j))
        intercept = rng(i, 50, j).uniform(-1.15, 1.15)
        coin = rng(i, 60, j).random(n)
        for obs in (False, True):
            value = intercept
            if obs:
                b = rng(i, 70, j).uniform(0.75, 2.3)
                value = intercept + b * selection[:n]
            a = (coin < 0.06 + 0.88 * ndtr(value)).astype(int)
            # Shared disturbance streams across treatment policies.
            for k, ot in enumerate(ENDPOINTS):
                y, ev, h, target, unit = factual(
                    ot, a, rng(i, 80, j, k), risk, base, by_arm, z, law, followup
                )
                yield {"block": i, "law": law, "obs": int(obs), "ot": ot}, a, y, ev, h, target, unit


def studies(i, feature_dir, views, *, root=Path("lab/rich_arrays")):
    key, rows = records(root, i)
    meta, *_ = cohorts(root)
    cols = meta["documented_columns"]
    full = np.load(root / "train" / "documented.fp64.npy", mmap_mode="r")[rows]
    basic = full[:, [cols.index(k) for k in BASIC]]
    data = {"table": basic, "recorded": full}
    for file in sorted((feature_dir / key).glob("*.npz")):
        with np.load(file, allow_pickle=False) as d:
            if not np.array_equal(d["rows"], rows):
                raise ValueError("patient or split mismatch")
            for name in set(d.files) - {"rows"}:
                if name in data:
                    raise ValueError("repeated observation name")
                data[name] = d[name]
    for meta, a, y, ev, h, target, unit in labels(i, full, cols):
        for view in views:
            x = np.column_stack([data[name] for name in view.split("+")])
            labels_seen = dict(meta, n=N, p=x.shape[1], view=view, cohort=key)
            yield Example(
                Study(x[:N], a, y, x[N:], meta["ot"], ev, h), target[N:].copy(), unit, labels_seen
            )
