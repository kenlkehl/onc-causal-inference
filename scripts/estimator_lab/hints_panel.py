"""Causal transfer when no single clue names an attribute.

All concepts, the number of them, the code vocabulary and clue
reliability are withheld. There are no other inputs for prediction.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.study import ENDPOINTS, Study

from .development import Example
from .hints import diagnostic, features, histories

VIEWS = ("pca", "categorical")
LAWS = ("null", "constant", "one", "two", "three")
COUNT = 36


def profiles(i):
    seed = 8832 + abs(i) + 5000 * (i < 0)
    a = np.random.default_rng([seed, 9930])
    j = abs(i)
    n = 20000 if j % 3 == 2 else 4096
    themes = int(a.integers(9, 17))
    clues = int(a.integers(7, 13))
    strength = (0.34, 0.48, 0.64)[j // 3 % 3]
    ragged = j // 9 % 2 == 0
    # The record generator initializes this before any response choice.
    return {
        "seed": seed,
        "n": n,
        "themes": themes,
        "clues": clues,
        "strength": strength,
        "ragged": ragged,
    }


def cohort(i):
    spec = profiles(i)
    records = histories(**spec)
    values = dict(features(records.notes, spec["n"], VIEWS, cutoff=1.2))
    return spec, records, values


def surfaces(z, law, level, amplitude, effect, offset):
    b = level + amplitude * (0.40 * z[:, 3] + 0.40 * z[:, 4] * z[:, 5] + 0.20 * z[:, 0])
    t = np.zeros(len(z))
    if law != "null":
        t += offset
    if law in LAWS[2:]:
        order = LAWS.index(law) - 1
        t += effect * np.prod(z[:, :order].astype(float), axis=1)
    out = b[:, None] + t[:, None] * np.array([-0.5, 0.5])
    if out.min() < 0.0 or out.max() > 1.0:
        raise ValueError("unbounded responses")
    return out


def observation(spec, records, ot, law, obs, *, share=1.0):
    seed, n = spec["seed"], spec["n"]
    rng = np.random.default_rng([88771, seed, ENDPOINTS.index(ot), LAWS.index(law)])
    z = records.truth[:n].astype(float)
    p = rng.uniform(0.32, 0.68)
    deviation = rng.uniform(0.47, 0.94) * min(p, 1 - p)
    selection = 0.40 * z[:, 3] + 0.4 * z[:, 4] * z[:, 5] + 0.2 * z[:, 0]
    if share != 1.0:
        if not 0 <= share <= 1 or not obs:
            raise ValueError("invalid decision source")
        m = records.mean[:n]
        recorded = 0.4 * m[:, 3] + 0.4 * m[:, 4] * m[:, 5] + 0.2 * m[:, 0]
        selection = share * selection + (1.0 - share) * recorded
    a = (rng.random(n) < p + int(obs) * deviation * selection).astype(int)
    level = rng.uniform(0.24, 0.76)
    scale = min(level, 1.0 - level)
    params = (
        law,
        level,
        rng.uniform(0.21, 0.53) * scale,
        rng.choice([-1.0, 1.0]) * rng.uniform(0.07, 0.20),
        rng.choice([-1.0, 1.0]) * rng.uniform(0.01, 0.087),
    )
    # Leave enough room for direct risk differences, of either sign.
    params = (
        *params[:2],
        min(params[2], scale - 0.5 * (abs(params[3]) + abs(params[4])) - 0.005),
        *params[3:],
    )
    q = surfaces(z, *params)[np.arange(n), a]
    # Products use distinct, conditionally independent latent variables.
    # Only the scorer uses these integrals.
    mean = surfaces(records.mean[n:], *params)
    hidden = surfaces(records.truth[n:].astype(float), *params)
    event = horizon = None
    if ot == "binary":
        y = (rng.random(n) < q).astype(float)
        unit = 1.0
    elif ot == "continuous":
        unit = float(np.exp(rng.uniform(-1.0, 2.0)))
        shift = rng.normal() * unit
        y = shift + unit * (4.0 * (q - 0.5) + rng.standard_t(5, size=n) * np.sqrt(0.6))
        mean = shift + 4.0 * unit * (mean - 0.5)
        hidden = shift + 4.0 * unit * (hidden - 0.5)
    else:
        horizon = float(rng.choice([180, 365, 730, 1825]))
        early = rng.uniform(0.32, 0.60)
        late = rng.uniform(0.59, 0.92)
        left = early * 0.5
        right = 1.0 - 0.5 * (1.0 - late) ** 2 / (1.4 - late)
        u = rng.random(n)
        t = np.where(rng.random(n) < q, late + u * (1.4 - late), u * early)
        chance = rng.uniform(0.07, 0.45, size=2)
        cens = np.where(rng.random(n) < chance[a], rng.uniform(0.04, 1.0, size=n), 1.0)
        event = (t <= cens).astype(int)
        y = np.minimum(t, cens) * horizon
        mean = (left + mean * (right - left)) * horizon
        hidden = (left + hidden * (right - left)) * horizon
        unit = horizon
    if not np.isfinite(y).all():
        raise ArithmeticError("invalid observation")
    return a, y, event, horizon, mean, hidden, unit


def blocks(i):
    spec, records, values = cohort(i)
    n = spec["n"]
    info = {view: diagnostic(records, n, x) for view, x in values.items()}
    for ot, law, regime in product(ENDPOINTS, LAWS, (False, True)):
        a, y, e, h, target, latent, unit = observation(spec, records, ot, law, regime)
        for view, x in values.items():
            # A zero input flags a reader returning no factors. Count its
            # predictions in all scores. Never skip a weak population.
            if not x.shape[1]:
                x = np.zeros((len(x), 1))
            study = Study(x[:n], a, y, x[n:], ot, e, h, x.shape[1] if view == "pca" else 0)
            labels = dict(
                **spec, **info[view], view=view, law=law, ot=ot, obs=int(regime), population=i
            )
            yield Example(study, target, unit, labels), latent


def studies(i):
    for ex, _ in blocks(i):
        yield ex


def diagnostics(path, count):
    from .hints import diagnostic_separate

    rows = []
    for i in range(count):
        spec, records, values = cohort(i)
        for method, x in values.items():
            rows.append(dict(**spec, view=method, **diagnostic_separate(records, spec["n"], x)))
        print(i, flush=True)
    pd.DataFrame(rows).to_csv(path, index=False, mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=COUNT)
    opt = p.parse_args()
    diagnostics(opt.out, opt.count)
