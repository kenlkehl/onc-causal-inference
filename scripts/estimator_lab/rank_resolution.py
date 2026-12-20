"""How many patients would expose a useful, miscalibrated ordering?

Hold the ordering and all patients fixed. Observe a single randomly assigned
outcome in each patient. This is a power illustration with a designed score,
with no fitted treatment estimator.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import rank_bounds, rank_trial


def design(n, seed=237554):
    rng = np.random.default_rng([seed, n])
    # Uniform patient score on (-1,1) and a separate baseline prognostic factor.
    x = (2 * np.arange(n) + 1) / n - 1
    m = 0.4 + 0.14 * rng.uniform(-1, 1, n)
    score = np.column_stack([m - 0.5 * (0.02 + 0.06 * x), m + 0.5 * (0.02 + 0.06 * x)])
    measures = rank_bounds.weights(score[:, 1] - score[:, 0])
    return x, m, score, measures


def expected_sd(pred, risk, w):
    shift = risk - pred
    expected = shift[:, 1] - shift[:, 0]
    var = 2.0 * (risk * (1 - risk) + shift**2).sum(1) - expected**2
    return float(np.sqrt(var @ (w**2)) / len(w))


def simulation(n, amp, repeats):
    if n < 10 or n % 10 or not 0 <= amp <= 0.2 or repeats < 2:
        raise ValueError("invalid simulation")
    x, m, score, weights = design(n)
    p = np.full(n, 0.5)
    true_effect = 0.02 + amp * x
    risk = m[:, None] + true_effect[:, None] * np.array([-0.5, 0.5])
    rng = np.random.default_rng([101726, n])
    stats = {k: [] for k in weights}
    all_cover = []
    for _ in range(repeats):
        a = rng.integers(0, 2, n)
        y = (rng.random(n) < risk[np.arange(n), a]).astype(float)
        out = rank_trial.evaluate(score, a, y, p, endpoint="binary", direction="higher")
        ok = True
        for k, v in out["candidate"].items():
            true = weights[k] @ true_effect / n
            l, h = v["simultaneous95"]
            ok = ok and l - 1.0e-10 <= true <= h + 1.0e-10
            stats[k].append(
                (
                    v["estimate"],
                    v["se"],
                    l > 0.0,
                    h < 0.0,
                    0.5 * (h - l),
                    v["predicted"],
                )
            )
        all_cover.append(ok)
    for k, z in stats.items():
        est, se, yes, no, half, pred = np.asarray(z).T
        exact = weights[k] @ true_effect / n
        sd = expected_sd(score, risk, weights[k])
        yield {
            "n": n,
            "amplitude": amp,
            "metric": k,
            "repeats": repeats,
            "true": 100 * exact,
            "prediction": 100 * pred[0],
            "se": 100 * sd,
            "empirical": 100 * est.std(ddof=1),
            "average_se": 100 * se.mean(),
            "average": 100 * est.mean(),
            "width_half": 100 * np.median(half),
            "expected_sign": float(ndtr(exact / sd)),
            "positive": float(np.mean(est > 0)),
            "clear": float(yes.mean()),
            "negative": float(no.mean()),
            "coverage": float(np.mean(all_cover)),
        }


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    values = []
    for n in (500, 4000, 20000):
        for amp in (0.0, 0.03, 0.12):
            values.extend(simulation(n, amp, 256))
            print(n, amp, len(values), flush=True)
    pd.DataFrame(values).to_csv(out / "resolution.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
