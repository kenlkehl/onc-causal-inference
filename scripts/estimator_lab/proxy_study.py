"""Synthetic test of proxy assumptions with two anonymous, noisy report streams.

No clinical corpus is needed. Reports are shuffled word collections in
different randomized vocabularies, with alternatives and unrelated words.
Only the scoring harness uses latent states, error laws and potential means.
"""

import argparse
import time
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from . import two_views
from .metrics import calibration


def documents(rng, report, distractors=8):
    """For each fact, use one randomly chosen synonym. Shuffle word order."""
    n, d = report.shape
    terms = rng.permutation(4 * (d + distractors)).reshape(-1, 2, 2)
    values = np.column_stack((report > 0, rng.integers(2, size=(n, distractors))))
    choices = terms[
        np.arange(values.shape[1]), values.astype(int), rng.integers(2, size=values.shape)
    ]
    names = np.array(["token" + str(t + 100) for t in range(terms.size)], dtype=object)
    words = names[rng.permuted(choices, axis=1)]
    return [" ".join(row) for row in words.tolist()]


def histories(seed, n, d, case, *, q=2048):
    rng = np.random.default_rng([98835, seed, n, d])
    states = np.array(list(product((-1, 1), repeat=d)))
    latent = rng.integers(len(states), size=n + q)
    error = 0.22 if case == "weak" else 0.10
    copy = {"partial": 0.5, "copied": 1.0}.get(case, 0.0)
    first = states[latent] * np.where(rng.random((n + q, d)) < error, -1, 1)
    other = states[latent] * np.where(rng.random((n + q, d)) < error, -1, 1)
    copied = rng.random(n + q) < copy
    second = np.where(copied[:, None], first, other)
    docs1 = documents(rng, first)
    docs2 = documents(rng, second)
    x, xq = two_views.language(docs1[:n], docs1[n:])
    w, wq = two_views.language(docs2[:n], docs2[n:])
    pair, query, k, rank = two_views.clusters(x, w, xq, wq)

    def likelihood(report):
        return np.prod(np.where(report[n:, None] == states[None, :], 1.0 - error, error), axis=2)

    cond = likelihood(first) * (
        (1.0 - copy) * likelihood(second)
        + copy * np.all(first[n:] == second[n:], axis=1, keepdims=True)
    )
    cond /= cond.sum(1, keepdims=True)
    return states, latent, first, cond, pair, query, k, rank


def response(seed, n, d, case, law, endpoint, states, latent, first, cond):
    rng = np.random.default_rng([8332, seed, n, d, ["zero", "constant", "interaction"].index(law)])
    sel = first[:n, 0] if case == "recorded" else states[latent[:n], 0]
    if case == "randomized":
        sel = np.zeros(n)
    high = 0.25 if law == "zero" else rng.uniform(0.14, 0.31)
    base = 0.5 if law == "zero" else rng.uniform(0.43, 0.57)
    slope = 0.15 if law == "zero" else rng.uniform(0.09, 0.18)
    level = 0.5 if law == "zero" else rng.uniform(0.32, 0.67)
    prognosis = level + slope * states[:, 0]
    a = (rng.random(n) < base + high * sel).astype(int)
    if law == "zero":
        effect = np.zeros(len(states))
    elif law == "constant":
        effect = np.full(len(states), rng.choice([1.0, -1.0]) * rng.uniform(0.035, 0.15))
    else:
        effect = rng.uniform(-0.09, 0.09) + rng.choice([-1.0, 1.0]) * rng.uniform(
            0.06, 0.18
        ) * states.prod(1)
    weights = prognosis[:, None] + np.array([-0.5, 0.5])[None, :] * effect[:, None]
    if weights.min() < 0 or weights.max() > 1:
        raise ValueError("invalid endpoint probabilities")
    event, horizon = None, None
    if endpoint == "continuous":
        mu = (weights - 0.5) * 4.0
        y = mu[latent[:n], a] + rng.normal(size=n)
        unit = 1.0
    elif endpoint == "binary":
        mu = weights
        y = (rng.random(n) < mu[latent[:n], a]).astype(float)
        unit = 0.01
    else:
        horizon = 6.0
        levels = np.arange(6)
        rate0 = rng.uniform(0.36, 0.59)
        rate1 = rng.uniform(0.02, 0.09)
        mu = (1.0 - weights) * np.sum((1 - rate0) ** levels) + weights * np.sum(
            (1 - rate1) ** levels
        )
        late = rng.random(n) < weights[latent[:n], a]
        t = rng.geometric(np.where(late, rate1, rate0))
        c = rng.geometric(0.10 + 0.055 * sel + 0.055 * a)
        y = np.minimum(np.minimum(t, c), horizon)
        event = ((t <= c) & (t <= horizon)).astype(int)
        unit = horizon * 0.01
    return a, y, event, horizon, cond @ mu, mu[latent[n:]], unit


def metrics(mu, pred, latent):
    true = mu[:, 1] - mu[:, 0]
    err = pred - mu
    tau = err[:, 1] - err[:, 0]
    spread = np.var(pred[:, 1] - pred[:, 0])
    c, t = (calibration(pred[:, j], mu[:, j]) for j in range(2))
    return {
        "avg": tau.mean(),
        "ccal2": c["calsq"],
        "tcal2": t["calsq"],
        "cbias": c["bias"],
        "tbias": t["bias"],
        "cate2": np.mean(tau * tau),
        "spread2": spread,
        "between": np.var(true),
        "centered2": np.var(tau),
        "m0": np.mean(err[:, 0] ** 2),
        "m1": np.mean(err[:, 1] ** 2),
        "arm2": np.mean(err**2),
        "latent2": np.mean((np.diff(pred - latent, axis=1)) ** 2),
    }


def cases(a, seed):
    cache = {}
    for n, d, case in product(a.patients, a.traits, a.cases):
        key = (n, d, "fresh" if case in {"recorded", "randomized"} else case)
        if key not in cache:
            cache[key] = histories(seed, *key)
        states, z, first, cond, pair, query, k, r = cache[key]
        for law, endpoint in product(a.laws, a.outcomes):
            assign, y, event, horizon, truth, unseen, unit = response(
                seed, n, d, case, law, endpoint, states, z, first, cond
            )
            estimates, steps = two_views.predict(
                pair, k, query, assign, y, outcome=endpoint, event=event, horizon=horizon
            )
            for method, zeta in estimates.items():
                yield dict(
                    seed=seed,
                    n=n,
                    d=d,
                    case=case,
                    law=law,
                    outcome=endpoint,
                    method=method,
                    groups=k,
                    axes=r,
                    steps=steps,
                    **metrics(truth / unit, zeta / unit, unseen / unit),
                )


def summarize(df, group):
    item = df.copy()
    item["ate2"] = item.avg**2
    fields = [
        "arm2",
        "ate2",
        "cate2",
        "centered2",
        "spread2",
        "m0",
        "m1",
        "latent2",
        "ccal2",
        "tcal2",
    ]
    avg = item.groupby(group, as_index=False)[
        ["avg", "groups", "axes", "steps", "between", *fields]
    ].mean()
    avg["gain"] = 100 * (1.0 - avg.centered2 / avg.between.where(avg.between > 1.0e-10))
    for name in fields:
        column = {"m0": "control", "m1": "treated"}.get(name, name[:-1])
        avg[column] = np.sqrt(avg.pop(name))
    return avg


def run(a):
    if not 0 <= a.part < a.parts or a.seeds < 1:
        raise ValueError("invalid partition")
    a.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for seed in range(a.start + a.part, a.start + a.seeds, a.parts):
        path = a.out / f"trial_{seed}.csv"
        if path.exists():
            raise FileExistsError(path)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            frame = pd.DataFrame(list(cases(a, seed)))
        if not np.isfinite(frame.select_dtypes(include="number")).all().all():
            raise ValueError("nonfinite error")
        part = path.with_suffix(".tmp")
        frame.to_csv(part, index=False)
        part.replace(path)
        print(seed, len(frame), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("lab/reports"))
    p.add_argument("--seeds", type=int, default=64)
    p.add_argument("--start", type=int, default=1000)
    p.add_argument("--patients", type=int, nargs="+", default=[4096, 20000])
    p.add_argument("--traits", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument(
        "--cases",
        nargs="+",
        choices=["fresh", "weak", "partial", "copied", "recorded", "randomized"],
        default=["fresh", "weak", "partial", "copied", "recorded", "randomized"],
    )
    p.add_argument("--laws", nargs="+", default=["zero", "constant", "interaction"])
    p.add_argument("--outcomes", nargs="+", default=["binary", "continuous", "rmst"])
    run(p.parse_args())
