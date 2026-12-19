"""Isolate censoring distortions from treatment assignment and effect learning."""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.candidates import make_library
from oci.estimator_lab.censor import conditional
from oci.estimator_lab.joint import Options, mean_prediction
from oci.estimator_lab.pseudo import working_response
from oci.estimator_lab.study import Study

from .development import Example, restricted
from .metrics import score


def lifetime(early, late, water, cut=0.5):
    return np.minimum(water / early, cut) + np.maximum(water - early * cut, 0.0) / late


def design(i, n=4096, q=512, *, both_means=False):
    rng = np.random.default_rng([637392, i])
    m = n + q
    x = rng.standard_normal((m, 32))
    v = rng.choice(32, 4, replace=False)
    a = rng.integers(0, 2, n)
    z, w, u, h = x[:, v].T
    shared = np.tanh(z) if i % 2 else np.tanh(z * w)
    effect = 0.75 * np.tanh(u) - 0.15 if i % 3 else np.zeros(m)
    arm = np.arange(2)[None, :] - 0.5
    early = np.exp(0.15 + 1.35 * shared[:, None] - 0.3 * w[:, None] - effect[:, None] * arm)
    late = np.exp(-0.2 + 0.55 * shared[:, None] + 0.3 * h[:, None] + 0.9 * effect[:, None] * arm)
    mu = restricted(early, late, 0.5)
    idx = np.arange(n), a
    T = lifetime(early[idx], late[idx], rng.exponential(size=n))
    stop = rng.exponential(size=n)
    time_unit = 730.0
    for which in ["none", "arm", "shared", "changing", "dependent"]:
        pre = np.where(a == 1, 0.75, 0.35)
        post = pre
        sign = 2.0 * a - 1.0
        if which in ("shared", "changing", "dependent"):
            pre = pre * np.exp(1.3 * sign * shared[:n])
            post = pre if which != "changing" else 0.7 * np.exp(-1.1 * sign * shared[:n])
        c = lifetime(pre, post, stop)
        if which == "dependent":
            # Directly dependent follow-up violates exchangeable censoring.
            c = np.where((a == 1) & (T < 0.55), np.minimum(0.7 * T, c), c)
        c = np.ones(n) if which == "none" else np.minimum(c, 1.0)
        study = Study(x[:n], a, time_unit * np.minimum(c, T), x[n:], "rmst", T <= c, time_unit)
        yield (
            Example(study, mu[n:] * time_unit, time_unit, {"seed": i, "law": which, "ot": "rmst"}),
            mu[:n] if both_means else mu[idx],
            shared[:n],
        )


def run(out, part, count, parts):
    out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    with (out / f"rows_{part}.csv").open("x", newline="") as f:
        table = None
        for i in range(part, count, parts):
            for ex, truth, risk in design(i):
                s = ex.study
                y, support = working_response(s)
                adj = conditional(s)
                if not all(support):
                    raise ValueError("horizon not supported")
                for method, val in [("arm_km", y), ("conditional", adj.signal)]:
                    library = make_library(s, val, order=2)
                    pred = mean_prediction(
                        library, s.a, val, Options(nonlinear=True, sweeps=4, effects=10)
                    )
                    metric = score(pred * s.unit, ex)
                    a = s.a
                    bias = [(val - truth)[a == k].mean() for k in (0, 1)]
                    subgroup = [(val - truth)[(a == k) & (risk > 0)].mean() for k in (0, 1)]
                    row = dict(
                        **ex.labels,
                        method=method,
                        **metric,
                        error=bias[1] - bias[0],
                        high_error=subgroup[1] - subgroup[0],
                        censored=((s.event == 0) & (s.y < s.unit)).mean(),
                        limited=adj.low_followup,
                    )
                    if table is None:
                        table = csv.DictWriter(f, fieldnames=row.keys())
                        table.writeheader()
                    table.writerow(row)
            print(i, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--count", type=int, default=36)
    p.add_argument("--out", type=Path, default=Path("lab/followup"))
    a = p.parse_args()
    run(a.out, a.part, a.count, a.parts)
