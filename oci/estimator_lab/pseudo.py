"""Observed-data targets for the two arm-mean regressions."""

import numpy as np


def km_influence(time, event):
    """Arm-specific first-order Kaplan–Meier pseudo outcome up to time 1.

    Integrate the product-limit curve and add each patient's influence on
    this area. Assumes independent censoring within arm and support through
    the horizon. If there is no support we report it to the caller. Diagnostic
    values extrapolate the last survival probability to the horizon.
    """
    grid, j, dn = np.unique(time, return_inverse=True, return_counts=True)
    n = len(time)
    risk = dn[::-1].cumsum()[::-1]
    deaths = np.bincount(j, weights=event, minlength=len(grid))
    survive = np.cumprod(1 - deaths / risk)
    tail = (survive * np.diff(np.r_[grid, 1.0]))[::-1].cumsum()[::-1]
    mu = grid[0] + tail[0]
    # When everybody at risk dies here, all subsequent areas are zero.
    weight = tail * n / np.maximum(1, risk - deaths)
    aug = np.cumsum(weight * deaths / risk)
    values = mu + aug[j] - event * weight[j]
    support = grid[-1] >= 1.0 or survive[-1] == 0.0
    return values, bool(support)


def working_response(study):
    if study.outcome != "rmst":
        return study.y.copy(), [True, True]
    vals = np.empty(study.n)
    flags = []
    for a in (0, 1):
        rows = study.a == a
        vals[rows], flag = km_influence(study.y[rows] / study.unit, study.event[rows])
        flags.append(flag)
    return vals, flags
