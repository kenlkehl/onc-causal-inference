"""Compare regularization grids on paired synthetic null and varying-effect studies.

Run at the repository root with python -m scripts.check_validation_regularization.
Each line is a study-level result. The experiment fits reference methods only.
"""
from __future__ import annotations

import json
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from oci.evaluation import continuous, rmst

HORIZON = 365.0
N_QUERY = 128


def _measure(inputs, method, truth):
    prediction = method.predict(inputs)[0]
    if prediction.cate.shape != truth.shape or not np.isfinite(prediction.cate).all():
        raise ValueError("Invalid treatment effect")
    if inputs.outcome_type == "rmst":
        for arm in (prediction.mu0, prediction.mu1):
            if not np.all((arm >= 0) & (arm <= HORIZON)):
                raise ValueError("Restricted mean outside the horizon")
    return {
        "method": method.name,
        "rmse": float(np.sqrt(np.mean((prediction.cate - truth) ** 2))),
        "zero": float(np.sqrt(np.mean(truth ** 2))),
        "sd": float(np.std(prediction.cate)),
    }


def paired_results(n, p, seed):
    """Use identical patients, assignments, censoring and noise in both worlds."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n + N_QUERY, p))
    t = (rng.random(n) < expit(.45 * x[:n, 0] - .3 * x[:n, 1])).astype(float)
    censor = np.minimum(HORIZON, rng.exponential(540 * np.exp(-.6 * t + .2 * x[:n, 0])))
    prog = .4 * x[:, 0] + .35 * x[:, 1] + .25 * x[:, 2]
    eps = rng.normal(size=n)
    event_draw = rng.exponential(size=n)
    x[:, 5:][rng.random((n + N_QUERY, p - 5)) < .015] = np.nan
    spec = SimpleNamespace(cohort_id="c", query_ids=range(N_QUERY), cluster_key="c",
                           dgp_key="d", horizon_days=HORIZON)
    shared = dict(X_ctx=x[:n], X_q=x[n:], t_ctx=t, spec=spec)
    results = []
    for het in (False, True):
        theta = (.4 + .3 * x[:, 3]) * float(het)
        ctrl = np.exp(prog[n:]) / HORIZON
        treated = ctrl * np.exp(-theta[n:])
        gain = np.expm1(-HORIZON * ctrl) / ctrl - np.expm1(-HORIZON * treated) / treated
        time = HORIZON * event_draw * np.exp(-prog[:n] + t * theta[:n])
        survival = SimpleNamespace(**shared, outcome_type="rmst", y_ctx=np.minimum(time, censor),
                                   event_ctx=(time <= censor).astype(int))
        response = SimpleNamespace(**shared, outcome_type="continuous",
                                   y_ctx=prog[:n] + t * theta[:n] + eps)
        for wide in (True, False):
            base = dict(n=n, p=p, seed=seed, het=het, wide=wide, events=int(survival.event_ctx.sum()))
            with ExitStack() as grid:
                if not wide:
                    for module, name, limit in ((rmst, "_COX_LAM_GRID", 300),
                                                (rmst, "_EXP_LAM_GRID", 100),
                                                (continuous, "_ALPHAS", 1_000)):
                        values = tuple(v for v in getattr(module, name) if v <= limit)
                        grid.enter_context(patch.object(module, name, values))
                for name in ("cox", "exponential"):
                    method = rmst.RMSTReference(name, model=name)
                    results.append({**base, **_measure(survival, method, gain)})
                for name in ("ridge", "ridge_r"):
                    method = continuous.ContinuousReference(name, model=name)
                    results.append({**base, **_measure(response, method, theta[n:])})
    return results


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for replicate in range(6):
            for n_context in (50, 200):
                for n_columns in (500, 3_500):
                    study_seed = 416_000 + 100 * replicate + n_context + n_columns
                    for record in paired_results(n_context, n_columns, study_seed):
                        print(json.dumps(record, allow_nan=False), flush=True)
