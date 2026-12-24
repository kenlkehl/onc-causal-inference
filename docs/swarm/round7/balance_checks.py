"""Replay the nonlinear-refit component checks. All experiments are public.

By default print the independent synthetic comparison. Pass --development
for the factual development comparison, excluding the rest of V3.5.
Pass --assignment-only for the other three public assignment-only checks.
"""

from __future__ import annotations

import argparse
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit

from oci.swarm_pipeline import phrase_adjustment as pa
from oci.swarm_pipeline.neural_numeric import canonicalize_study_notes_units
from oci.swarm_pipeline.schema import PatientHistory, PatientNote
from oci.swarm_pipeline.unified_v3 import _honest_tmle_ate_and_ci, _swap_symmetric_folds


def generic(seed, kind, n=640, n_test=2048):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n + n_test, 7))
    status = rng.choice([-1.0, 0.0, 1.0], len(x), p=[0.43, 0.14, 0.43])
    words = {-1.0: "east", 0.0: "", 1.0: "west"}
    histories = [
        PatientHistory(notes=(PatientNote(-1.0, "entry", words[s]),))
        if s
        else PatientHistory()
        for s in status
    ]
    base = x[:, 0]
    if kind == "step":
        z = np.sign(base) * status
    elif kind == "concave":
        z = np.arctan(base * 5) * status
    elif kind == "trunc":
        z = np.clip(base, -0.7, 0.7) * status
    elif kind == "raw":
        z = base * status
    elif kind == "skew":
        z = np.square(np.maximum(base, -0.1)) * status / 2
    elif kind == "additive":
        z = base + status * 0.5
    elif kind == "noise":
        z = np.zeros(len(x))
    else:
        raise ValueError(kind)
    eta = 1.7 * z + 0.65 * x[:, 1] - 0.55 * x[:, 2]
    p = expit(eta)
    if kind in ("step", "trunc", "concave"):
        p = 0.8 * p + 0.2 * expit(0.25 * x[:, 3])
    if kind == "noise":
        p = np.full(len(x), 0.45)
    m0 = z * 1.1 + x[:, 1] * 0.7
    if kind == "noise":
        m0 = np.zeros(len(x))
    effect = (
        0.35 + 0.25 * x[:, 4]
        if kind in ("raw", "additive", "trunc", "concave")
        else np.zeros(len(x))
    )
    m1 = m0 + effect
    binary = kind in ("step", "raw", "noise")
    if binary:
        m0, m1 = expit(1.6 * m0), expit(1.6 * m1)
    a = rng.binomial(1, p[:n]).astype(float)
    factual = np.where(a > 0, m1[:n], m0[:n])
    y = (rng.binomial(1, factual) if binary else rng.normal(factual, 0.8)).astype(float)
    data = pa.prepare_phrase_inputs(histories, x)
    return (
        data.take(np.arange(n)),
        data.take(np.arange(n, len(x))),
        a,
        y,
        binary,
        (p[n:], m0[n:], m1[n:]),
    )


def score(fit, truth):
    p, m0, m1 = truth
    e = np.clip(fit.propensity, 0.015, 0.985)
    u0 = fit.mu0
    u1 = fit.mu1
    er = np.mean((e - p) ** 2) ** 0.5
    mr = np.mean(0.5 * ((u0 - m0) ** 2 + (u1 - m1) ** 2)) ** 0.5
    w1 = 1 / e
    w0 = 1 / (1.0 - e)
    tan = (
        np.mean(
            p * (w1 - 1.0)
            - (1 - p) * np.log(w1 - 1.0)
            + (1 - p) * (w0 - 1.0)
            - p * np.log(w0 - 1.0)
        )
        / 2
    )
    drift = (1.0 - p / e) * (u1 - m1) - (1.0 - (1.0 - p) / (1.0 - e)) * (u0 - m0)
    return {
        "er": er,
        "mr": mr,
        "tan": tan,
        "drift": drift.mean(),
        "absolute": abs(drift.mean()),
    }


def independent() -> pd.DataFrame:
    rows = []
    for kind in ("step", "concave", "trunc", "raw", "additive", "skew", "noise"):
        for n in (240, 960):
            for seed in range(12):
                train, query, a, y, binary, reference = generic(seed, kind, n=n)
                for balance in (False, True):
                    fit = pa.fit_phrase_candidates(
                        train, query, a, y, binary=binary, balance=balance
                    )
                    rows.append(
                        dict(kind=kind, n=n, balance=balance, **score(fit, reference))
                    )
    return pd.DataFrame(rows).groupby(["kind", "n", "balance"]).mean().reset_index()


def _metrics(a, y, folds, binary, table):
    def loss(y, p):
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        return -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))

    def ess(w):
        return w.mean() ** 2 / np.mean(w**2)

    e, m0, m1 = table.T
    e = np.clip(e, 0.015, 0.985)
    w0, w1 = 1.0 / (1.0 - e), 1.0 / e
    m = (1.0 - a) * m0 + a * m1
    ratio = a * w1 - (1.0 - a) * w0
    factual = loss(y, m) if binary else np.mean((y - m) ** 2) ** 0.5 / y.std()
    tan = (
        np.mean(
            a * (w1 - 1.0)
            - (1.0 - a) * np.log(w1 - 1.0)
            + (1.0 - a) * (w0 - 1.0)
            - a * np.log(w0 - 1.0)
        )
        / 2.0
    )
    small_ess = min(ess(w0[a == 0]), ess(w1[a == 1]))
    log_odds = np.log(e) - np.log(1 - e)
    ae = np.mean((a - e) * (log_odds - log_odds.mean())) / log_odds.std()
    my = np.mean((y - m) * (m - m.mean())) / (m.std() * y.std())

    def target(clip, *, explicit=False):
        # The explicit-weight route invokes the existing cap of 50. The
        # propensity-only route applies no additional cap to inverse weights.
        prob = np.clip(e, clip, 1.0 - clip)
        result = _honest_tmle_ate_and_ci(
            a,
            y,
            prob,
            m0,
            m1,
            folds,
            outcome_type="binary" if binary else "continuous",
            eta_clip=clip,
            post_clip_residual=True,
            alpha0_oof=1.0 / (1.0 - prob) if explicit else None,
            alpha1_oof=1.0 / prob if explicit else None,
        )
        return result["ate"], result["ate_se_raw"]

    tm, se = target(0.015, explicit=True)
    tm_no_cap, se_no_cap = target(0.015)
    tm3, se3 = target(0.03)
    return {
        "ll_a": loss(a, e),
        "ll_y": factual,
        "tan": tan,
        "ess": small_ess,
        "ae": ae,
        "my": my,
        "co": np.corrcoef(a - e, y - m)[0, 1],
        "cal": abs(ae) + abs(my),
        "tm": tm,
        "se": se,
        "dr": np.mean(m1 - m0 + ratio * (y - m)),
        "plug": np.mean(m1 - m0),
        "ipw": np.mean(ratio * y),
        "tm3": tm3,
        "se3": se3,
        "tm_no_cap": tm_no_cap,
        "se_no_cap": se_no_cap,
    }


def development() -> pd.DataFrame:
    from scripts.swarm.round7_development import get_draw

    def no_curvature(log_odds, n):
        return np.zeros((len(log_odds), 0))

    def no_products(base, pairs, n):
        return np.zeros((len(base), 0))

    out = []
    for key in ("r5_02", "r4_01", "r5_07", "r5_08", "r5_01", "r5_06"):
        for draw in (0, 1):
            s = canonicalize_study_notes_units(get_draw(key, draw)[0])
            data = pa.prepare_phrase_inputs(s.histories_ctx, s.X_manual_ctx)
            a, y = s.A_ctx.astype(float), s.Y_ctx
            folds = _swap_symmetric_folds(a, 5, 17)
            binary = s.outcome_type == "binary"
            for method in ("plain", "full", "curve", "product"):
                table = np.full((len(a), 3), np.nan)
                # Keep development ablations out of the estimator's API.
                with (
                    patch.object(
                        pa,
                        "bounded_products",
                        no_products if method == "curve" else pa.bounded_products,
                    ),
                    patch.object(
                        pa,
                        "assignment_curvature",
                        no_curvature
                        if method == "product"
                        else pa.assignment_curvature,
                    ),
                ):
                    for fold in range(5):
                        i, j = (
                            np.flatnonzero(folds != fold),
                            np.flatnonzero(folds == fold),
                        )
                        fit = pa.fit_phrase_candidates(
                            data.take(i),
                            data.take(j),
                            a[i],
                            y[i],
                            binary=binary,
                            balance=method != "plain",
                        )
                        table[j] = np.column_stack((fit.propensity, fit.mu0, fit.mu1))
                assert np.isfinite(table).all()
                out.append(
                    dict(
                        k=key,
                        draw=draw,
                        n=len(a),
                        method=method,
                        **_metrics(a, y, folds, binary, table),
                    )
                )
    return pd.DataFrame(out)


def assignment_only() -> pd.DataFrame:
    """Inspect assignment alone on the other public studies without using Y."""
    from scripts.swarm.round7_development import get_draw

    out = []
    for key in ("r5_03", "r5_04", "r5_05"):
        for draw in (0, 1):
            s = canonicalize_study_notes_units(get_draw(key, draw)[0])
            a = s.A_ctx.astype(float)
            if s.histories_ctx is None:
                out.append(
                    {
                        "k": key,
                        "draw": draw,
                        "n": len(a),
                        "endpoint": s.outcome_type,
                        "method": "inactive",
                    }
                )
                continue
            data = pa.prepare_phrase_inputs(s.histories_ctx, s.X_manual_ctx)
            if not data.active:
                out.append(
                    {
                        "k": key,
                        "draw": draw,
                        "n": len(a),
                        "endpoint": s.outcome_type,
                        "method": "inactive",
                    }
                )
                continue
            folds = _swap_symmetric_folds(a, 5, 17)
            for enabled in (False, True):
                e = np.full(len(a), np.nan)
                for fold in range(5):
                    i, j = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
                    fit = pa.fit_phrase_candidates(
                        data.take(i),
                        data.take(j),
                        a[i],
                        None,
                        binary=False,
                        balance=enabled,
                    )
                    assert fit.mu0 is None and fit.mu1 is None
                    e[j] = fit.propensity
                assert np.isfinite(e).all()
                e = np.clip(e, 0.015, 0.985)
                w0, w1 = 1.0 / (1.0 - e), 1.0 / e
                tan = (
                    np.mean(
                        a * (w1 - 1.0)
                        - (1.0 - a) * np.log(w1 - 1.0)
                        + (1.0 - a) * (w0 - 1.0)
                        - a * np.log(w0 - 1.0)
                    )
                    / 2.0
                )
                small = min(
                    w.mean() ** 2 / np.mean(w**2) for w in (w0[a == 0], w1[a == 1])
                )
                out.append(
                    {
                        "k": key,
                        "draw": draw,
                        "n": len(a),
                        "endpoint": s.outcome_type,
                        "method": "full" if enabled else "plain",
                        "ll_a": -np.mean(a * np.log(e) + (1 - a) * np.log(1 - e)),
                        "tan": tan,
                        "ess": small,
                    }
                )
    return pd.DataFrame(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--development", action="store_true")
    mode.add_argument("--assignment-only", action="store_true")
    args = parser.parse_args()
    if args.assignment_only:
        result = assignment_only()
    elif args.development:
        result = development()
    else:
        result = independent()
    print(result.to_csv(index=False, float_format="%.8g"), end="")
