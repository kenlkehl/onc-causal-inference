"""When can repeated pretreatment measurements identify distributed factors?

The paired study bank only receives observed measurements and outcomes.
Permutation matching below is a diagnostic, never a prediction input.
"""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from oci.estimator_lab.study import Study
from oci.estimator_lab.temporal import factors

from .development import Example


def simulate(seed, n, d, visits, case, q=512):
    if case not in ("tied", "spread", "short", "irregular", "noisy"):
        raise ValueError("unknown setting")
    rng = np.random.default_rng([293520, seed, n, d, visits])
    mix = np.linalg.qr(rng.normal(size=(d, d)))[0]
    rho = np.linspace(0.04, 0.96, d)
    if case == "tied":
        rho[:] = 0.5
    if case == "short":
        rho = 0.65 + rho * 0.22
    gaps = rng.integers(1, 4, size=(visits - 1, n, 1))
    if case != "irregular":
        gaps[:] = 1
    # Each new patient has only the current pretreatment observation.
    # No query measurements enter the retrospective time-series fit.
    z = rng.normal(size=(visits, n, d))
    for j in range(1, visits):
        keep = rho ** gaps[j - 1]
        z[j] = z[j - 1] * keep + np.sqrt(1 - keep**2) * z[j]
    new = rng.normal(size=(q, d))
    observed = z @ mix
    new_x = new @ mix
    if case == "noisy":
        observed += 0.3 * rng.normal(size=observed.shape)
        new_x += 0.3 * rng.normal(size=new_x.shape)
    return np.vstack([z[-1], new]), observed, new_x, mix


def learn(visits):
    t, n, d = visits.shape
    return factors(visits[:-1].reshape(-1, d), visits[1:].reshape(-1, d), np.ones(n * (t - 1)))


def geometry(seed, n, d, visits, case, q=4096):
    if d < 3:
        raise ValueError("need three measurements")
    z, observed, x, mix = simulate(seed, n, d, visits, case, q)
    center, w, r = learn(observed)
    load = mix @ w
    load /= np.linalg.norm(load, axis=0)
    i, j = linear_sum_assignment(-np.abs(load))
    corr = load[i, j]
    recovered = (x - center) @ w[:, j] * np.sign(corr)
    # Exact mean over all d choose 3 sign parities per observation.
    # Use the third elementary symmetric polynomial of the ±1 agreement signs.
    dot = np.sign(recovered) * np.sign(z[n:])
    a = dot.sum(1)
    parity = (a**3 - (3 * d - 2) * a).mean() / (d * (d - 1) * (d - 2))
    return {
        "seed": seed,
        "n": n,
        "d": d,
        "visits": visits,
        "case": case,
        "cosine": np.mean(abs(corr)),
        "sign": dot.mean(),
        "triple": parity,
        "spectrum": np.median(np.diff(-r)),
    }


def studies(i, *, tiny=False):
    settings = ("spread", "tied", "irregular", "noisy")
    d = (12, 32)[i % 2]
    case = settings[(i // 2) % len(settings)]
    n = 512 if tiny else (2048, 10000)[(i // 8) % 2]
    design = "trial" if i // 16 % 2 == 0 else "confounded"
    z, obs, x, _ = simulate(i, n, d, 8, case)
    center, w, _ = learn(obs)
    flat = np.vstack([obs[-1], x])
    dynamic = (flat - center) @ w
    rng = np.random.default_rng([208985, i])
    idx = rng.choice(d, 6, replace=False)
    a, b, c, f, g, h = z[:, idx].T
    progn = 0.1 * np.tanh(f + g) + 0.045 * np.sign(h * a)
    prop = 0.5 + (0.32 * np.tanh(f + g + 0.5 * b) if design == "confounded" else np.zeros(len(g)))
    treat = (rng.random(n) < prop[:n]).astype(int)
    uniform = rng.random(n)
    shift = rng.uniform(-0.05, 0.05)
    level = rng.uniform(0.3, 0.7)
    for law, tau in [("constant", 0.0), ("moderate", 0.055), ("large", 0.135)]:
        effect = shift + tau * np.sign(a * b * c)
        target = level + progn[:, None] + effect[:, None] * (np.arange(2) - 0.5)
        assert target.min() > 0 and target.max() < 1
        y = uniform < target[np.arange(n), treat]
        for view, features, block in [
            ("last", flat, d),
            ("temporal", dynamic, 0),
            ("separate", z, 0),
        ]:
            # The separate measurements quantify what could be learned
            # with an ideal observation model. The indices are never given.
            s = Study(features[:n], treat, y, features[n:], "binary", embedded=block)
            yield Example(
                s,
                target[n:],
                1.0,
                {
                    "ot": "binary",
                    "seed": i,
                    "case": case,
                    "n": n,
                    "d": d,
                    "observed": design,
                    "law": law,
                    "view": view,
                },
            )


def run(a):
    with a.out.open("x", newline="") as f:
        writer = None
        for n, d, case, seed in itertools.product(a.n, a.d, a.case, range(a.seeds)):
            row = geometry(seed, n, d, a.visits, case)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            if seed + 1 == a.seeds:
                print(n, d, case, flush=True)
                f.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--visits", type=int, default=8)
    p.add_argument("--n", nargs="+", type=int, default=[1024, 4096, 20000])
    p.add_argument("--d", nargs="+", type=int, default=[12, 32])
    p.add_argument("--case", nargs="+", default=["spread", "short", "irregular", "noisy", "tied"])
    run(p.parse_args())
