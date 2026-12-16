"""Point comparators for right-censored RMST validation in days."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from causal_programs.rmst import horizon_days
from .cate_metrics import CohortPrediction
from .cate_baselines import ContextPreprocessor

_FEATURE_CLIP = 10.0
_EXP_LAM_GRID = (0.1, 1.0, 10.0, 100.0)
_COX_LAM_GRID = (0.3, 3.0, 30.0, 300.0)
_MODELS = ("km", "exponential", "cox")


def km_area(time, event, horizon):
    """Integrate the arm Kaplan–Meier step curve, carrying its last level to h."""
    h = horizon_days(horizon)
    times, inv, counts = np.unique(time, return_inverse=True, return_counts=True)
    failures = np.bincount(inv, weights=event)
    at_risk = len(time) - np.cumsum(counts) + counts
    s = np.cumprod(1. - failures / at_risk)
    return float(np.diff(np.r_[0., np.minimum(times, h), h]) @ np.r_[1., s])


def _stratified_folds(event: np.ndarray, k: int = 3) -> np.ndarray:
    """Deterministic stratified fold IDs preserving event balance."""
    n = len(event)
    folds = np.empty(n, dtype=np.int64)
    offset = 0
    for val in (0, 1):
        idx = np.flatnonzero((event > 0.5) == bool(val))
        folds[idx] = (offset + np.arange(len(idx))) % k
        offset += len(idx)
    return folds


def _fit_exponential_arm(
    x: np.ndarray, u: np.ndarray, d: np.ndarray, h: float, alpha: float | None
):
    """Exposure-scaled L2-penalized exponential regression with K-fold CV tuning."""
    from sklearn.linear_model import PoissonRegressor

    exposure = np.maximum(u / h, 1e-12)
    rate_obs = d / exposure

    def _fit_one(lam: float, x_tr: np.ndarray, r_tr: np.ndarray, w_tr: np.ndarray):
        # sklearn minimizes (1 / (2 sum w)) sum w D + (alpha / 2) ||beta||^2;
        # dividing lam by total exposure makes the penalty O(1/N) and consistent.
        sk_alpha = float(lam) / float(w_tr.sum())
        reg = PoissonRegressor(alpha=sk_alpha, max_iter=300, tol=1e-5)
        reg.fit(x_tr, r_tr, sample_weight=w_tr)
        return reg

    if alpha is not None:
        lam = float(alpha)
    elif len(u) >= 24 and int(d.sum()) >= 6:
        folds = _stratified_folds(d, k=3)
        best_lam, best_loss = _EXP_LAM_GRID[1], np.inf
        for lam_c in _EXP_LAM_GRID:
            loss = 0.0
            valid = True
            for f in range(3):
                tr, va = folds != f, folds == f
                if not d[tr].sum() or not va.any():
                    valid = False
                    break
                reg = _fit_one(lam_c, x[tr], rate_obs[tr], exposure[tr])
                pred_r = np.clip(reg.predict(x[va]), 1e-12, 1e6)
                loss += float(np.sum(exposure[va] * pred_r - d[va] * np.log(pred_r)))
            if valid and np.isfinite(loss) and loss < best_loss:
                best_loss, best_lam = loss, lam_c
        lam = best_lam
    else:
        lam = 5.0
    return _fit_one(lam, x, rate_obs, exposure)


def _cox_risk_sets(u: np.ndarray, d: np.ndarray):
    """Prepare tied risk sets once. Evaluate at log scale even for separated arms."""
    order = np.argsort(u, kind="stable")
    times, starts, inv = np.unique(u[order], return_index=True, return_inverse=True)
    deaths = np.bincount(inv, weights=d[order])
    log_deaths = np.full(len(times), -np.inf)
    np.log(deaths, out=log_deaths, where=deaths > 0)

    def evaluate(eta):
        log_risk = np.logaddexp.accumulate(eta[::-1])[::-1][starts]
        # Cumulative baseline hazards in log space. No hazard before the first failure.
        log_h0 = np.logaddexp.accumulate(log_deaths - log_risk)
        nll = (log_risk[inv] - eta) @ d[order]
        return nll, log_h0

    return order, times, inv, evaluate


def _cox_breslow_negloglik(x: np.ndarray, u: np.ndarray, d: np.ndarray, beta: np.ndarray) -> float:
    """Exact Breslow negative partial log-likelihood (unpenalized)."""
    order, _, _, evaluate = _cox_risk_sets(u, d)
    return float(evaluate(x[order] @ beta)[0])


def _fit_cox_l2(
    x: np.ndarray,
    u: np.ndarray,
    d: np.ndarray,
    lam: float,
    init: np.ndarray | None = None,
) -> np.ndarray:
    """Minimize exact Breslow Cox negative partial log-likelihood + 0.5 * lam * ||beta||^2."""
    order, _, inv, evaluate = _cox_risk_sets(u, d)
    x_s, d_s = x[order], d[order]
    # Optimize per failure to keep gradient tolerances comparable from tens to
    # thousands of events. Scale the penalty too, preserving the minimizer.
    scale = max(float(d_s.sum()), 1.)
    p = x_s.shape[1]
    b0 = np.zeros(p, dtype=np.float64) if init is None else np.asarray(init, dtype=np.float64).copy()

    def obj_and_grad(beta: np.ndarray):
        eta = x_s @ beta
        partial, log_h0 = evaluate(eta)
        nll = partial + 0.5 * lam * float(beta @ beta)
        resid = np.exp(eta + log_h0[inv]) - d_s
        grad = x_s.T @ resid + lam * beta
        return nll / scale, grad / scale

    def solve(start):
        return minimize(
            obj_and_grad, start, method="L-BFGS-B", jac=True,
            options={"maxiter": 500, "maxls": 60, "ftol": 1e-10, "gtol": 1e-7},
        )

    res = solve(b0)
    if not res.success and init is not None:
        # Nearby penalties can leave the warm start too close for a further
        # representable decrease in the objective on a large risk set.
        res = solve(np.zeros_like(b0))
    if not res.success or not np.isfinite(res.x).all() or not np.isfinite(res.fun):
        raise RuntimeError(f"Cox regression did not converge (lambda={lam}): {res.message}")
    return np.asarray(res.x, dtype=np.float64)


def _predict_cox_rmst_arm(
    x: np.ndarray,
    u: np.ndarray,
    d: np.ndarray,
    q: np.ndarray,
    h: float,
    alpha: float | None,
) -> np.ndarray:
    """CV-tuned L2-penalized arm-stratified Cox/Breslow conditional RMST on [0, h]."""
    if alpha is not None:
        beta = _fit_cox_l2(x, u, d, float(alpha))
    elif len(u) >= 24 and int(d.sum()) >= 6:
        folds = _stratified_folds(d, k=3)
        best_lam, best_cv = _COX_LAM_GRID[1], np.inf
        prev_betas: list[np.ndarray | None] = [None, None, None]
        for lam_c in reversed(_COX_LAM_GRID):
            cv_nll = 0.0
            valid = True
            for f in range(3):
                tr = folds != f
                if not d[tr].sum():
                    valid = False
                    break
                bf = _fit_cox_l2(x[tr], u[tr], d[tr], lam_c, init=prev_betas[f])
                prev_betas[f] = bf
                # Verweij & van Houwelingen (1993) cross-validated partial likelihood deviance.
                cv_nll += (
                    _cox_breslow_negloglik(x, u, d, bf)
                    - _cox_breslow_negloglik(x[tr], u[tr], d[tr], bf)
                )
            if valid and np.isfinite(cv_nll) and cv_nll < best_cv:
                best_cv, best_lam = cv_nll, lam_c
        beta = _fit_cox_l2(x, u, d, best_lam)
    else:
        beta = _fit_cox_l2(x, u, d, 10.0)

    order, times, inv, evaluate = _cox_risk_sets(u, d)
    _, log_h0 = evaluate(x[order] @ beta)
    # Only event times change the survival step. At h the remaining area is zero.
    changes = (np.bincount(inv, weights=d[order]) > 0) & (times < h)
    dt = np.diff(np.r_[0., times[changes], h])
    log_levels = np.r_[-np.inf, log_h0[changes]]
    eta_q = q @ beta
    out = np.empty(len(eta_q), dtype=np.float64)
    chunk = 256
    for start in range(0, len(eta_q), chunk):
        stop = min(start + chunk, len(eta_q))
        surv = np.exp(-np.exp(np.minimum(eta_q[start:stop, None] + log_levels, 40.)))
        out[start:stop] = surv @ dt
    return np.clip(out, 0.0, h)


class RMSTReference:
    """Unadjusted arm KM, exposure-scaled exponential T-learner, or Cox/Breslow RMST T-learner."""

    def __init__(self, name, *, adjusted: bool = False, model: str | None = None, alpha: float | None = None):
        self.name = name
        if model is None:
            model = "exponential" if adjusted else "km"
        if model not in _MODELS:
            raise ValueError(f"Unknown RMSTReference model {model!r}; expected one of {_MODELS}")
        self.model = model
        self.adjusted = self.model != "km"
        self.alpha = None if alpha is None else float(alpha)

    def identity(self):
        return {
            "kind": "rmst_reference",
            "version": 2,
            "model": self.model,
            "adjusted": self.adjusted,
            "alpha": "cv" if self.alpha is None else self.alpha,
            "features": "raw_tabular_or_text_stream" if self.adjusted else "treatment_only",
        }

    def predict(self, inputs):
        if inputs.outcome_type != "rmst":
            raise ValueError("RMST comparator requires an RMST cohort")
        spec = inputs.spec
        h = horizon_days(spec.horizon_days)
        t = np.asarray(inputs.t_ctx, dtype=np.float64)
        u = np.asarray(inputs.y_ctx, dtype=np.float64)
        d = np.asarray(inputs.event_ctx, dtype=np.float64)
        if not (
            u.shape == d.shape == t.shape
            and np.isin(d, [0, 1]).all()
            and np.isin(t, [0, 1]).all()
            and ((u > 0) & (u <= h)).all()
        ):
            raise ValueError("Expected horizon-truncated follow-up with treatment and event flags")
        if self.adjusted:
            if hasattr(inputs, "X_ctx"):
                x, q = inputs.X_ctx, inputs.X_q
            else:
                from .sealed_featurizers import TextStreamFeaturizer

                x, q, _, _ = TextStreamFeaturizer().featurize(inputs)
            pre = ContextPreprocessor().fit(x)
            x = np.clip(np.asarray(pre.transform(x), dtype=np.float64), -_FEATURE_CLIP, _FEATURE_CLIP)
            q = np.clip(np.asarray(pre.transform(q), dtype=np.float64), -_FEATURE_CLIP, _FEATURE_CLIP)
        arms = []
        for arm in (0, 1):
            keep = t == arm
            if not np.any(keep):
                raise ValueError("RMST requires both treatment arms")
            if self.adjusted and x.shape[1] > 0 and d[keep].sum():
                if self.model == "cox":
                    arms.append(_predict_cox_rmst_arm(x[keep], u[keep], d[keep], q, h, self.alpha))
                else:
                    reg = _fit_exponential_arm(x[keep], u[keep], d[keep], h, self.alpha)
                    rate = np.clip(reg.predict(q), 1e-12, 1e6)
                    arms.append(np.clip(h * (-np.expm1(-rate) / rate), 0.0, h))
            else:
                arms.append(np.full(len(spec.query_ids), km_area(u[keep], d[keep], h), dtype=np.float64))
        return [
            CohortPrediction(
                cohort_id=spec.cohort_id,
                method=self.name,
                corpus_id=spec.cluster_key,
                dgp_id=spec.dgp_key,
                cate=arms[1] - arms[0],
                mu0=arms[0],
                mu1=arms[1],
            )
        ]
