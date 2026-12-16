"""Statistical inference for in-context causal foundation models.

An in-context model returns point predictions for query rows. This module adds
inference for fully observed binary and continuous outcomes. For censored
outcomes only the model's conditional log hazard predictions are supported.
The fully observed outcome analysis includes:

* per-arm posterior standard deviations from the outcome head (kept rather than
  discarded);
* cross-fitted nuisances for the context rows themselves, obtained by
  conditioning on K-1 folds of the context and predicting the held-out fold;
* a cross-fitted AIPW ATE with an influence-function confidence interval; and
* the best linear predictor (BLP) heterogeneity test of the AIPW scores on the
  out-of-fold CATE, using Stage 2's HC3 implementation.

The module is model-agnostic: a *predictor* is any callable
``predict(X_ctx, t_ctx, y_ctx, X_q, M_ctx, M_q) -> dict`` returning ``mu0``,
``mu1``, ``prop`` and optionally ``mu0_sd``/``mu1_sd`` for the query rows.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold

from oci.evaluation.cate_metrics import CohortPrediction
from oci.models.causal_forest_head import summarize_doubly_robust_scores
from oci.tabular_pfn.outcomes import normalize_outcome_type

Predictor = Callable[..., dict[str, np.ndarray]]
PROPENSITY_CLIP = (0.02, 0.98)


def tabular_pfn_predictor(
    model: Any,
    device: str | Any = "cpu",
    *,
    outcome_type: str = "binary",
    role_hints: np.ndarray | None = None,
) -> Predictor:
    """Adapt a ``SparseTabularCausalPFN`` to the predictor interface (inference mode)."""

    import torch

    default_otype = normalize_outcome_type(outcome_type)
    default_hints = role_hints

    def predict(
        X_ctx,
        t_ctx,
        y_ctx,
        X_q,
        M_ctx=None,
        M_q=None,
        *,
        event_ctx=None,
        outcome_type: str | None = None,
        role_hints=None,
    ) -> dict[str, np.ndarray]:
        def tensor(value):
            return None if value is None else torch.as_tensor(
                np.asarray(value, dtype=np.float32), device=device
            )

        otype = default_otype if outcome_type is None else normalize_outcome_type(outcome_type)
        hints = default_hints if role_hints is None else role_hints
        cond_kwargs: dict[str, Any] = {"M_ctx": tensor(M_ctx)}
        if otype != "binary" or event_ctx is not None:
            cond_kwargs["outcome_type"] = otype
            cond_kwargs["event_ctx"] = tensor(event_ctx)
        if hints is not None:
            cond_kwargs["role_hints"] = tensor(hints)

        with torch.inference_mode():
            memory, scale = model.condition(
                tensor(X_ctx), tensor(t_ctx), tensor(y_ctx), **cond_kwargs
            )
            logits, prop_logits = model.query(tensor(X_q), memory, scale, M_q=tensor(M_q))
            mean, sd = model.risk_stats(logits, scale)
        mean = mean.float().cpu().numpy()
        sd = sd.float().cpu().numpy()
        return {
            "mu0": mean[:, 0].astype(np.float64),
            "mu1": mean[:, 1].astype(np.float64),
            "mu0_sd": sd[:, 0].astype(np.float64),
            "mu1_sd": sd[:, 1].astype(np.float64),
            "prop": prop_logits.float().sigmoid().cpu().numpy().astype(np.float64),
        }

    return predict


def _rows(value: np.ndarray | None, index: np.ndarray) -> np.ndarray | None:
    return None if value is None else np.asarray(value)[index]


def crossfit_pfn_nuisances(
    predict: Predictor,
    X: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    *,
    M: np.ndarray | None = None,
    event: np.ndarray | None = None,
    outcome_type: str = "binary",
    folds: int = 5,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Out-of-fold mu0, mu1, propensity, and CATE for every context row.

    Folds are stratified on ``(treatment, outcome)`` for binary, ``(treatment, y > median)`` for
    continuous, and ``(treatment, event)`` for survival. No row is ever predicted from a context
    that contains it.
    """

    otype = normalize_outcome_type(outcome_type)
    if otype == "rmst":
        raise ValueError("RMST is prediction-only. Cross-fitted censoring adjustment is unavailable.")
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = t.shape[0]
    if otype == "survival":
        if event is None:
            raise ValueError("crossfit_pfn_nuisances(..., outcome_type='survival') requires event")
        ev = np.asarray(event, dtype=np.float64).reshape(-1)
        strata = 2 * (t > 0.5).astype(int) + (ev > 0.5).astype(int)
    elif otype == "continuous":
        ev = None
        med = float(np.median(y))
        strata = 2 * (t > 0.5).astype(int) + (y > med).astype(int)
    else:
        ev = None
        strata = 2 * t.astype(int) + y.astype(int)
    counts = np.bincount(strata, minlength=4)
    n_splits = int(max(2, min(folds, counts[counts > 0].min())))
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = {name: np.empty(n) for name in ("mu0", "mu1", "prop")}
    fold_id = np.empty(n, dtype=np.int64)
    for k, (train, held) in enumerate(splitter.split(np.zeros(n), strata)):
        if otype == "survival":
            pred = predict(
                np.asarray(X)[train], t[train], y[train], np.asarray(X)[held],
                _rows(M, train), _rows(M, held),
                event_ctx=_rows(ev, train), outcome_type="survival",
            )
        elif otype == "continuous":
            pred = predict(
                np.asarray(X)[train], t[train], y[train], np.asarray(X)[held],
                _rows(M, train), _rows(M, held),
                outcome_type="continuous",
            )
        else:
            pred = predict(
                np.asarray(X)[train], t[train], y[train], np.asarray(X)[held],
                _rows(M, train), _rows(M, held),
            )
        for name in out:
            out[name][held] = np.asarray(pred[name], dtype=np.float64)
        fold_id[held] = k
    out["cate"] = out["mu1"] - out["mu0"]
    out["fold"] = fold_id
    return out


def aipw_scores(
    t: np.ndarray,
    y: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    prop: np.ndarray,
    *,
    clip: tuple[float, float] = PROPENSITY_CLIP,
) -> np.ndarray:
    """Per-row AIPW (doubly robust) scores with a clipped propensity."""

    e = np.clip(np.asarray(prop, dtype=np.float64), *clip)
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return mu1 - mu0 + t * (y - mu1) / e - (1.0 - t) * (y - mu0) / (1.0 - e)


def pfn_aipw_ate(
    t: np.ndarray,
    y: np.ndarray,
    nuisances: dict[str, np.ndarray],
    *,
    alpha: float = 0.05,
    clip: tuple[float, float] = PROPENSITY_CLIP,
) -> dict[str, Any]:
    """Cross-fitted AIPW ATE of the context rows with an influence-function CI."""

    psi = aipw_scores(
        t, y, nuisances["mu0"], nuisances["mu1"], nuisances["prop"], clip=clip
    )
    summary = summarize_doubly_robust_scores(psi, alpha=alpha)
    summary["scores"] = psi
    return summary


def pfn_blp(scores: np.ndarray, cate_oof: np.ndarray) -> dict[str, Any]:
    """BLP heterogeneity test: regress AIPW/orthogonal scores on the centered out-of-fold CATE (HC3)."""

    from oci.inference.stage2_diagnostics import best_linear_predictor

    return best_linear_predictor(scores, cate_oof)


def pfn_cohort_prediction(
    predict: Predictor,
    X_ctx: np.ndarray,
    t_ctx: np.ndarray,
    y_ctx: np.ndarray,
    X_q: np.ndarray,
    *,
    cohort_id: str,
    method: str,
    M_ctx: np.ndarray | None = None,
    M_q: np.ndarray | None = None,
    outcome_type: str = "binary",
    event_ctx: np.ndarray | None = None,
    horizon_days: float | None = None,
    corpus_id: str | None = None,
    dgp_id: str | None = None,
    crossfit_folds: int = 5,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[CohortPrediction, dict[str, Any]]:
    """Query predictions conditioned on the full context, plus the cross-fitted ATE and BLP.

    Supports ``outcome_type`` in ``{"binary", "continuous", "survival", "rmst"}``. For
    ``survival`` and ``rmst``, ``y_ctx`` is follow-up time and ``event_ctx`` is the binary
    absorbing event indicator; ``rmst`` also requires ``horizon_days`` and returns restricted mean
    survival times in days (prediction-only). Survival returns conditional log HR predictions
    only. Dividing an event residual by the individual's observed cumulative hazard does not give
    a mean-zero correction even at the true nuisance functions. No survival or RMST ATE, CI or BLP
    is reported. Set ``crossfit_folds=0`` to skip the cross-fitted inference.
    """

    otype = normalize_outcome_type(outcome_type)
    if otype == "rmst":
        from oci.tabular_pfn.outcomes import normalize_rmst_followup

        time, event = normalize_rmst_followup(y_ctx, event_ctx, horizon_days)
        pred = dict(predict(X_ctx, t_ctx, time, X_q, M_ctx, M_q, event_ctx=event, outcome_type="rmst"))
        for name in ("mu0", "mu1", "mu0_sd", "mu1_sd"):
            if pred.get(name) is not None:
                pred[name] = np.asarray(pred[name]) * horizon_days
    elif otype == "survival":
        pred = predict(X_ctx, t_ctx, y_ctx, X_q, M_ctx, M_q, event_ctx=event_ctx, outcome_type="survival")
    elif otype == "continuous":
        pred = predict(X_ctx, t_ctx, y_ctx, X_q, M_ctx, M_q, outcome_type="continuous")
    else:
        pred = predict(X_ctx, t_ctx, y_ctx, X_q, M_ctx, M_q)
    ate = ate_lo = ate_hi = None
    details: dict[str, Any] = {}
    if otype == "rmst":
        details = {"estimand": "rmst_difference_days", "horizon_days": horizon_days,
                   "inference": "prediction_only"}
    elif otype == "survival":
        details = {"estimand": "conditional_log_hazard_ratio", "inference": "prediction_only"}
    elif crossfit_folds:
        nuisances = crossfit_pfn_nuisances(
            predict,
            X_ctx,
            t_ctx,
            y_ctx,
            M=M_ctx,
            event=event_ctx,
            outcome_type=otype,
            folds=crossfit_folds,
            seed=seed,
        )
        summary = pfn_aipw_ate(t_ctx, y_ctx, nuisances, alpha=alpha)
        ate, ate_lo, ate_hi = summary["ate"], summary["ate_ci_lower"], summary["ate_ci_upper"]
        details = {
            "aipw": {k: v for k, v in summary.items() if k != "scores"},
            "blp": pfn_blp(summary["scores"], nuisances["cate"]),
        }
    mu0 = np.asarray(pred["mu0"], dtype=np.float64)
    mu1 = np.asarray(pred["mu1"], dtype=np.float64)
    prediction = CohortPrediction(
        cohort_id=cohort_id,
        method=method,
        corpus_id=corpus_id,
        dgp_id=dgp_id,
        cate=mu1 - mu0,
        mu0=mu0,
        mu1=mu1,
        mu0_sd=pred.get("mu0_sd"),
        mu1_sd=pred.get("mu1_sd"),
        prop=pred.get("prop"),
        ate=ate,
        ate_lo=ate_lo,
        ate_hi=ate_hi,
    )
    return prediction, details
