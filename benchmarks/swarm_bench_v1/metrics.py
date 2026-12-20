"""Joint 3-target evaluation metrics (ATE, ITE/CATE, arm calibration) & release gates.

Scores frozen ``CausalPrediction`` objects against ``OracleTruth`` without
modifying ``oci/evaluation/cate_metrics.py``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.special import expit, logit
from scipy.stats import beta as beta_dist, rankdata, t as t_dist

from .oracles import (
    binary_arm_oracles,
    continuous_arm_oracles,
    exact_counterfactual_auroc,
    exact_qini_and_autoc,
)
from .schema import CausalPrediction, OracleTruth

COLLAPSE_TOL = 1e-6
NULL_TOL = 1e-4
_Z_975 = 1.959963984540054


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson two-sided (1 - alpha) binomial confidence interval."""
    n_int = int(n)
    if n_int <= 0:
        return float("nan"), float("nan")
    k_int = int(k)
    if k_int < 0 or k_int > n_int:
        raise ValueError(f"Clopper-Pearson count k={k_int} out of bounds for n={n_int}")
    lo = 0.0 if k_int == 0 else float(beta_dist.ppf(alpha / 2.0, k_int, n_int - k_int + 1))
    hi = 1.0 if k_int == n_int else float(beta_dist.ppf(1.0 - alpha / 2.0, k_int + 1, n_int - k_int))
    return lo, hi


def _resolve_ate_raw_se_and_t_crit(
    pred: CausalPrediction,
    ate_ci_width: float,
) -> tuple[float, float, str]:
    """Resolve uninflated raw ATE SE and critical factor without mislabeling t-inflated SEs.

    Returns ``(ate_se_raw, ate_t_crit, source)`` where ``ate_se_raw`` is ``nan``
    whenever an uninflated SE cannot be verified or reconstructed (for example,
    on abstained partial-ID bounds or non-Wald CIs without ``ate_se_raw`` / ``nu_eff``).
    """
    extra = pred.extra if isinstance(pred.extra, Mapping) else {}
    half_width = 0.5 * ate_ci_width
    abstained = bool(extra.get("abstained", False))

    # 1. Explicit ate_se_raw provided by estimator (V3, V3.1, V3.2, V3.3, SmallB).
    if "ate_se_raw" in extra and extra["ate_se_raw"] is not None:
        raw_val = float(extra["ate_se_raw"])
        if np.isfinite(raw_val) and raw_val >= 0.0:
            t_crit = float("nan")
            for k in ("ate_t_crit", "t_crit"):
                if k in extra and extra[k] is not None:
                    cand = float(extra[k])
                    if np.isfinite(cand) and cand > 0.0:
                        t_crit = cand
                        break
            if not np.isfinite(t_crit) and "nu_eff" in extra and extra["nu_eff"] is not None:
                nu = float(extra["nu_eff"])
                if np.isfinite(nu) and nu > 0.0:
                    t_crit = float(t_dist.ppf(0.975, df=nu))
            if not np.isfinite(t_crit):
                t_crit = (half_width / raw_val) if raw_val > 1e-12 else _Z_975
            return raw_val, t_crit, "explicit"

    if abstained:
        return float("nan"), float("nan"), "abstained_unavailable"

    # 2. Legacy t-inflated estimators exposing nu_eff or t_crit (e.g., V2 / V2.1 / V2.2).
    t_crit_rec = float("nan")
    for k in ("ate_t_crit", "t_crit"):
        if k in extra and extra[k] is not None:
            cand = float(extra[k])
            if np.isfinite(cand) and cand > 0.0:
                t_crit_rec = cand
                break
    if not np.isfinite(t_crit_rec) and "nu_eff" in extra and extra["nu_eff"] is not None:
        nu = float(extra["nu_eff"])
        if np.isfinite(nu) and nu > 0.0:
            t_crit_rec = float(t_dist.ppf(0.975, df=nu))

    if np.isfinite(t_crit_rec) and t_crit_rec > 0.0:
        tol = 1e-4 * max(1.0, abs(ate_ci_width), abs(pred.ate_se) * t_crit_rec)
        # V2.2 convention: ate_se = (t_crit / Z_975) * se_raw and half_width = t_crit * se_raw = Z_975 * ate_se
        if abs(half_width - _Z_975 * pred.ate_se) <= tol:
            se_raw = float(pred.ate_se * (_Z_975 / t_crit_rec))
            return se_raw, t_crit_rec, "reconstructed_from_nu_eff"
        # Alternative convention: ate_se is already raw and half_width = t_crit * ate_se
        if abs(half_width - t_crit_rec * pred.ate_se) <= tol:
            return float(pred.ate_se), t_crit_rec, "reported_matches_t_crit"
        return float("nan"), t_crit_rec, "unavailable_non_wald"

    # 3. Standard normal Wald CI (e.g., baselines returning ate +/- Z_975 * ate_se).
    if pred.ate_se >= 0.0 and np.isfinite(pred.ate_se):
        tol_w = 1e-3 * max(1e-6, abs(ate_ci_width), abs(pred.ate_se) * _Z_975)
        if abs(half_width - _Z_975 * pred.ate_se) <= tol_w:
            return float(pred.ate_se), _Z_975, "wald_reported"

    return float("nan"), float("nan"), "unavailable"


def _safe_corr(x: np.ndarray, y: np.ndarray, *, rank: bool = False) -> float:
    if rank:
        x = rankdata(x)
        y = rankdata(y)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _weighted_ece_adaptive(
    pred: np.ndarray,
    truth: np.ndarray,
    weights: np.ndarray | None = None,
    n_bins: int = 10,
) -> float:
    """Equal-mass (adaptive quantile) L1 Expected Calibration Error."""
    p = np.asarray(pred, dtype=np.float64).reshape(-1)
    t = np.asarray(truth, dtype=np.float64).reshape(-1)
    n = len(p)
    w = np.full(n, 1.0 / n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum <= 1e-15:
        return float("nan")
    w = w / w_sum

    if float(np.std(p)) < 1e-12:
        return float(abs(np.sum(w * (p - t))))
    # Group distinct predicted values directly when unique count <= n_bins (prevents
    # quantile-collapse cancellation when e.g. only 2 distinct values exist).
    uniq = np.unique(p)
    if len(uniq) <= max(2, n_bins):
        ece = 0.0
        for val in uniq:
            mask = p == val
            wb = float(w[mask].sum())
            if wb <= 1e-15:
                continue
            ece += wb * abs(float(np.sum(w[mask] * (p[mask] - t[mask]))) / wb)
        return float(ece)
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, max(2, n_bins) + 1)))
    if len(edges) <= 2:
        # Degenerate quantiles (e.g., >90% point mass at boundary): split at the mass value.
        if len(uniq) <= 64:
            ece = 0.0
            for val in uniq:
                mask = p == val
                wb = float(w[mask].sum())
                if wb <= 1e-15:
                    continue
                ece += wb * abs(float(np.sum(w[mask] * (p[mask] - t[mask]))) / wb)
            return float(ece)
        split_v = float(np.median(p))
        masks = (p <= split_v, p > split_v)
        if not masks[1].any():
            masks = (p < split_v, p >= split_v)
        ece = 0.0
        for mask in masks:
            wb = float(w[mask].sum())
            if wb <= 1e-15:
                continue
            ece += wb * abs(float(np.sum(w[mask] * (p[mask] - t[mask]))) / wb)
        return float(ece)
    bins = np.searchsorted(edges[1:-1], p, side="right")
    ece = 0.0
    for b in range(len(edges) - 1):
        mask = bins == b
        wb = float(w[mask].sum())
        if wb <= 1e-15:
            continue
        ece += wb * abs(float(np.sum(w[mask] * (p[mask] - t[mask]))) / wb)
    return float(ece)


def _ece_fixed_bins(pred: np.ndarray, truth: np.ndarray, n_bins: int = 10) -> float:
    """Fixed [0, 1] uniform-bin L1 ECE for binary probabilities."""
    p = np.clip(np.asarray(pred, dtype=np.float64).reshape(-1), 0.0, 1.0)
    t = np.asarray(truth, dtype=np.float64).reshape(-1)
    edges = np.linspace(0.0, 1.0, max(2, n_bins) + 1)
    bins = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    n = float(len(p))
    for b in range(n_bins):
        mask = bins == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(p[mask].mean() - t[mask].mean()))
    return float(ece)


def _linear_calibration(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """OLS fit of truth ~ intercept + slope * pred."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    var_p = float(np.var(p))
    if var_p < 1e-12:
        return float(t.mean() - p.mean()), float("nan")
    cov = float(np.mean((p - p.mean()) * (t - t.mean())))
    slope = cov / var_p
    intercept = float(t.mean() - slope * p.mean())
    return intercept, slope


def _logistic_calibration(pred_prob: np.ndarray, true_prob: np.ndarray) -> tuple[float, float]:
    """Exact soft-target logistic calibration: E[Y^a|X] ~ expit(intercept + slope * logit(p_hat)).

    Returns (intercept, slope). Perfect calibration yields (0.0, 1.0).
    """
    p_hat = np.clip(np.asarray(pred_prob, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    p_true = np.clip(np.asarray(true_prob, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    z = logit(p_hat)
    if float(np.std(z)) < 1e-6:
        # Calibration-in-the-large intercept with fixed slope=1 when predictions are constant.
        alpha = float(logit(np.clip(p_true.mean(), 1e-6, 1.0 - 1e-6)) - z.mean())
        return alpha, float("nan")

    X = np.column_stack((np.ones(len(z)), z))
    beta = np.array([0.0, 1.0], dtype=np.float64)
    n = float(len(z))
    ridge = np.diag([1e-9, 1e-9])

    def nll(b: np.ndarray) -> float:
        eta = np.clip(X @ b, -30.0, 30.0)
        return float(np.mean(np.logaddexp(0.0, eta) - p_true * eta))

    cur = nll(beta)
    for _ in range(60):
        eta = np.clip(X @ beta, -30.0, 30.0)
        mu = expit(eta)
        grad = (X.T @ (mu - p_true)) / n
        w = np.maximum(mu * (1.0 - mu), 1e-10)
        hess = ((X * w[:, None]).T @ X) / n + ridge
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        if float(np.max(np.abs(grad))) < 1e-9:
            break
        scale = 1.0
        dec = float(grad @ step)
        while scale >= 1e-8:
            cand = beta - scale * step
            val = nll(cand)
            if np.isfinite(val) and val <= cur - 1e-4 * scale * dec:
                beta, cur = cand, val
                break
            scale *= 0.5
        else:
            break
    return float(beta[0]), float(beta[1])


def _score_arm(
    pred: np.ndarray,
    truth: np.ndarray,
    sigma_sq: np.ndarray,
    arm_weights: np.ndarray,
    outcome_type: str,
) -> dict[str, float]:
    """Counterfactual (marginal P(X)) and factual (P(X|A=a)) arm-specific metrics."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    mse = float(np.mean((p - t) ** 2))
    bias = float(np.mean(p - t))
    lin_int, lin_slope = _linear_calibration(p, t)
    ece_adapt = _weighted_ece_adaptive(p, t, weights=None, n_bins=10)

    # Exact Rao-Blackwellized factual-arm calibration under treatment covariate shift.
    w = np.asarray(arm_weights, dtype=np.float64)
    w = w / max(float(w.sum()), 1e-15)
    factual_bias = float(np.sum(w * (p - t)))
    factual_ece = _weighted_ece_adaptive(p, t, weights=w, n_bins=10)

    out: dict[str, float] = {
        "rmse": float(np.sqrt(mse)),
        "excess_mse": mse,
        "cal_bias": bias,
        "cal_abs_bias": abs(bias),
        "cal_intercept_linear": lin_int,
        "cal_slope_linear": lin_slope,
        "ece_adaptive": ece_adapt,
        "factual_cal_bias": factual_bias,
        "factual_ece_adaptive": factual_ece,
        "pred_sd": float(np.std(p)),
        "true_sd": float(np.std(t)),
    }

    if outcome_type == "binary":
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        orac = binary_arm_oracles(t)
        brier = orac["bayes_brier"] + mse
        nll = float(np.mean(-(t * np.log(p_clip) + (1.0 - t) * np.log1p(-p_clip))))
        excess_kl = max(0.0, nll - orac["bayes_log_loss"])
        auroc = exact_counterfactual_auroc(p, t)
        bayes_auroc = orac["bayes_auroc"]
        auroc_ratio = (
            float((auroc - 0.5) / (bayes_auroc - 0.5))
            if np.isfinite(bayes_auroc) and (bayes_auroc - 0.5) > 1e-6
            else float("nan")
        )
        bss_ratio = (
            float(1.0 - mse / orac["var_mu"]) if orac["var_mu"] > 1e-10 else float("nan")
        )
        log_int, log_slope = _logistic_calibration(p, t)
        out.update(
            {
                "brier": brier,
                "bayes_brier": orac["bayes_brier"],
                "excess_brier": mse,
                "bss_ratio": bss_ratio,
                "log_loss": nll,
                "bayes_log_loss": orac["bayes_log_loss"],
                "excess_log_loss_kl": excess_kl,
                "auroc": auroc,
                "bayes_auroc": bayes_auroc,
                "auroc_ratio": auroc_ratio,
                "ece_fixed": _ece_fixed_bins(p, t, n_bins=10),
                "cal_intercept_logit": log_int,
                "cal_slope_logit": log_slope,
            }
        )
    else:
        orac = continuous_arm_oracles(t, sigma_sq)
        total_mse = orac["bayes_mse"] + mse
        total_var = orac["var_mu"] + orac["bayes_mse"]
        r2_total = float(1.0 - total_mse / total_var) if total_var > 1e-15 else float("nan")
        r2_ratio = (
            float(1.0 - mse / orac["var_mu"]) if orac["var_mu"] > 1e-10 else float("nan")
        )
        out.update(
            {
                "mse": total_mse,
                "bayes_mse": orac["bayes_mse"],
                "r2_total": r2_total,
                "oracle_r2_max": orac["oracle_r2_max"],
                "r2_ratio": r2_ratio,
            }
        )
    return out


def score_prediction(
    pred: CausalPrediction,
    truth: OracleTruth,
    *,
    method_name: str,
    prediction_digest: str | None = None,
) -> dict[str, Any]:
    """Score one frozen ``CausalPrediction`` against ``OracleTruth`` across all 3 targets."""
    pred.validate(truth.n_q, truth.outcome_type, horizon=truth.horizon)
    scale = float(truth.outcome_scale) if truth.outcome_scale > 0 else 1.0
    abstained = bool(pred.extra.get("abstained", False)) if isinstance(pred.extra, Mapping) else False
    withheld = bool(
        abstained
        and isinstance(pred.extra, Mapping)
        and pred.extra.get("point_estimate_withheld", False)
        and not np.isfinite(pred.ate)
    )
    if withheld:
        return {
            "method": method_name,
            "study_id": truth.study_id,
            "tier": truth.tier,
            "regime": truth.regime,
            "outcome_type": truth.outcome_type,
            "modality": truth.modality,
            "n_ctx": truth.n_ctx,
            "n_q": truth.n_q,
            "outcome_scale": scale,
            "prediction_digest": prediction_digest or pred.digest(truth.study_id, method_name),
            "abstained": True,
            "point_estimate_withheld": True,
            "abstention_reason": pred.extra.get("abstention_reason") if isinstance(pred.extra, Mapping) else None,
            "failed": False,
            "status": "abstained",
            "ate_pred": float("nan"),
            "ate_true_pop": truth.ate_pop,
            "ate_true_query": truth.ate_query,
            "ate_se_reported": float("nan"),
            "ate_se_raw": float("nan"),
            "ate_ci_covered_pop": float("nan"),
            "cov95_pop_ate": float("nan"),
            "pehe": float("nan"),
            "pehe_norm": float("nan"),
            "kappa_ess": truth.kappa_ess,
            "ess_n": truth.ess_n,
        }

    # --- Target 1: ATE (separate raw SE vs t_crit & population vs descriptive query hit) ---
    ate_bias_pop = float(pred.ate - truth.ate_pop)
    ate_bias_query = float(pred.ate - truth.ate_query)
    ate_covered_pop = float(pred.ate_ci_low <= truth.ate_pop <= pred.ate_ci_high)
    ate_covered_query = float(pred.ate_ci_low <= truth.ate_query <= pred.ate_ci_high)
    ate_ci_width = float(pred.ate_ci_high - pred.ate_ci_low)
    ate_se_raw, ate_t_crit, ate_se_raw_source = _resolve_ate_raw_se_and_t_crit(pred, ate_ci_width)
    ate_z_raw_pop = (
        float(ate_bias_pop / ate_se_raw)
        if np.isfinite(ate_se_raw) and ate_se_raw > 1e-12
        else float("nan")
    )
    ate_raw_se_to_eif = (
        float(ate_se_raw / truth.eif_se_n)
        if np.isfinite(ate_se_raw) and truth.eif_se_n > 1e-12
        else float("nan")
    )
    abstained = bool(pred.extra.get("abstained", False)) if isinstance(pred.extra, Mapping) else False
    selected_alpha = (
        float(pred.extra["selected_alpha"])
        if isinstance(pred.extra, Mapping)
        and "selected_alpha" in pred.extra
        and pred.extra["selected_alpha"] is not None
        else float("nan")
    )

    # --- Target 2: ITE / CATE ---
    p_tau = pred.cate
    t_tau = truth.cate_q
    err = p_tau - t_tau
    c_err = (p_tau - p_tau.mean()) - (t_tau - t_tau.mean())
    pehe = float(np.sqrt(np.mean(err**2)))
    centered_pehe = float(np.sqrt(np.mean(c_err**2)))
    flat_est_ate_pehe = float(np.sqrt(np.mean((pred.ate - t_tau) ** 2)))
    cate_skill_vs_flat_est_ate = (
        float(1.0 - (pehe**2) / (flat_est_ate_pehe**2))
        if flat_est_ate_pehe > 1e-12
        else 0.0
    )
    pehe_gain_vs_flat_est_ate = float(flat_est_ate_pehe - pehe)
    pred_sd = float(np.std(p_tau))
    true_sd = float(np.std(t_tau))
    eff_null_tol = NULL_TOL * scale
    eff_collapse_tol = COLLAPSE_TOL * scale
    null_cate = bool(truth.is_null_cate or true_sd <= eff_null_tol)
    collapsed = bool(pred_sd < eff_collapse_tol and not null_cate)

    het_sse = float(np.sum(c_err**2))
    het_sst = float(np.sum((t_tau - t_tau.mean()) ** 2))
    cate_r2 = float("nan")
    het_skill = float("nan")
    spearman = float("nan")
    pearson = float("nan")
    qini_oracle = float("nan")
    qini_pred = float("nan")
    qini_ratio = float("nan")
    autoc_oracle = float("nan")
    autoc_pred = float("nan")
    autoc_ratio = float("nan")
    cate_cal_int = float("nan")
    cate_cal_slope = float("nan")
    q5_q1_pred = float("nan")
    q5_q1_true = float("nan")
    q5_q1_err = float("nan")
    null_false_het_sd = pred_sd if null_cate else float("nan")

    if not null_cate:
        var_tau = true_sd**2
        cate_r2 = float(1.0 - (pehe**2) / var_tau)
        het_skill = float(1.0 - het_sse / het_sst)
        if collapsed:
            spearman = 0.0
            pearson = 0.0
            qini_oracle, autoc_oracle = exact_qini_and_autoc(t_tau, t_tau)
            qini_pred, autoc_pred = 0.0, 0.0
            qini_ratio, autoc_ratio = 0.0, 0.0
            q5_q1_pred, q5_q1_true, q5_q1_err = 0.0, 0.0, 0.0
        else:
            spearman = _safe_corr(p_tau, t_tau, rank=True)
            pearson = _safe_corr(p_tau, t_tau, rank=False)
            qini_oracle, autoc_oracle = exact_qini_and_autoc(t_tau, t_tau)
            qini_pred, autoc_pred = exact_qini_and_autoc(p_tau, t_tau)
            qini_ratio = (
                float(qini_pred / qini_oracle) if abs(qini_oracle) > 1e-12 else float("nan")
            )
            autoc_ratio = (
                float(autoc_pred / autoc_oracle) if abs(autoc_oracle) > 1e-12 else float("nan")
            )
            cate_cal_int, cate_cal_slope = _linear_calibration(p_tau, t_tau)
            # Top vs bottom quintile gap
            q_lo, q_hi = np.quantile(p_tau, [0.2, 0.8])
            lo_m = p_tau <= q_lo
            hi_m = p_tau >= q_hi
            if lo_m.any() and hi_m.any():
                q5_q1_pred = float(p_tau[hi_m].mean() - p_tau[lo_m].mean())
                q5_q1_true = float(t_tau[hi_m].mean() - t_tau[lo_m].mean())
                q5_q1_err = float(q5_q1_pred - q5_q1_true)

    # Secondary full-state oracle (when partial observation / MNAR is active)
    pehe_full = float("nan")
    irreducible_info_loss_pehe = float("nan")
    if truth.cate_full_q is not None:
        pehe_full = float(np.sqrt(np.mean((p_tau - truth.cate_full_q) ** 2)))
        irreducible_info_loss_pehe = float(np.sqrt(np.mean((truth.cate_full_q - t_tau) ** 2)))

    # --- Target 3: Calibrated Arm-Specific Outcome Predictions ---
    arm0 = _score_arm(
        pred.mu0, truth.mu0_q, truth.sigma0_sq_q, 1.0 - truth.prop_q, truth.outcome_type
    )
    arm1 = _score_arm(
        pred.mu1, truth.mu1_q, truth.sigma1_sq_q, truth.prop_q, truth.outcome_type
    )
    # Pooled marginal arm calibration (stacking both arms on marginal P(X))
    marg_pred = np.concatenate([pred.mu0, pred.mu1])
    marg_true = np.concatenate([truth.mu0_q, truth.mu1_q])
    marg_ece = _weighted_ece_adaptive(marg_pred, marg_true, weights=None, n_bins=10)
    marg_arm_rmse = float(np.sqrt(0.5 * (arm0["excess_mse"] + arm1["excess_mse"])))

    # --- Joint Coherence ---
    coherence_arm_cate_max = float(np.max(np.abs((pred.mu1 - pred.mu0) - pred.cate)))
    coherence_ate_cate_abs = float(abs(float(np.mean(pred.cate)) - pred.ate))

    # Centered covariance/variance pieces for exact pooled calibration slope
    c_pred = p_tau - p_tau.mean()
    c_true = t_tau - t_tau.mean()

    row: dict[str, Any] = {
        "method": method_name,
        "study_id": truth.study_id,
        "tier": truth.tier,
        "regime": truth.regime,
        "outcome_type": truth.outcome_type,
        "modality": truth.modality,
        "n_ctx": truth.n_ctx,
        "n_q": truth.n_q,
        "outcome_scale": scale,
        "prediction_digest": prediction_digest or pred.digest(truth.study_id, method_name),
        "abstained": abstained,
        "failed": False,
        "status": "abstained" if abstained else "scored",
        # Target 1: ATE
        "ate_pred": pred.ate,
        "ate_true_pop": truth.ate_pop,
        "ate_true_query": truth.ate_query,
        "ate_bias_pop": ate_bias_pop,
        "ate_abs_err_pop": abs(ate_bias_pop),
        "ate_sq_err_pop": ate_bias_pop**2,
        "ate_bias_query": ate_bias_query,
        "ate_abs_err_query": abs(ate_bias_query),
        "ate_sq_err_query": ate_bias_query**2,
        "ate_se_reported": pred.ate_se,
        "ate_se_raw": ate_se_raw,
        "ate_se_raw_source": ate_se_raw_source,
        "ate_t_crit": ate_t_crit,
        "ate_z_raw_pop": ate_z_raw_pop,
        "ate_raw_se_to_eif": ate_raw_se_to_eif,
        "ate_eif_se": truth.eif_se_n,
        "ate_abs_err_over_eif_se": (
            abs(ate_bias_pop) / truth.eif_se_n if truth.eif_se_n > 1e-12 else float("nan")
        ),
        "ate_eif_ratio_study": (
            abs(ate_bias_pop) / truth.eif_se_n if truth.eif_se_n > 1e-12 else float("nan")
        ),
        "ate_ci_covered_pop": ate_covered_pop,
        "cov95_pop_ate": ate_covered_pop,
        "ate_ci_covered_query": ate_covered_query,
        "descriptive_query_ate_hit": ate_covered_query,
        "ate_ci_width": ate_ci_width,
        "kappa_ess": truth.kappa_ess,
        "ess_n": truth.ess_n,
        # Target 2: CATE
        "pehe": pehe,
        "pehe_norm": pehe / scale,
        "flat_est_ate_pehe": flat_est_ate_pehe,
        "flat_est_ate_pehe_norm": flat_est_ate_pehe / scale,
        "pehe_gain_vs_flat_est_ate": pehe_gain_vs_flat_est_ate,
        "pehe_gain_vs_flat_est_ate_norm": pehe_gain_vs_flat_est_ate / scale,
        "cate_skill_vs_flat_est_ate": cate_skill_vs_flat_est_ate,
        "centered_pehe": centered_pehe,
        "centered_pehe_norm": centered_pehe / scale,
        "cramer_rao_pehe": truth.cramer_rao_pehe if truth.cramer_rao_pehe is not None else float("nan"),
        "cate_r2": cate_r2,
        "het_skill": het_skill,
        "het_sse_norm": het_sse / (scale**2),
        "het_sst_norm": het_sst / (scale**2),
        "cate_cov_norm": float(np.sum(c_pred * c_true)) / (scale**2),
        "cate_pvar_norm": float(np.sum(c_pred**2)) / (scale**2),
        "spearman": spearman,
        "pearson": pearson,
        "qini_oracle": qini_oracle,
        "qini_pred": qini_pred,
        "qini_ratio": qini_ratio,
        "autoc_oracle": autoc_oracle,
        "autoc_pred": autoc_pred,
        "autoc_ratio": autoc_ratio,
        "cate_cal_intercept": cate_cal_int,
        "cate_cal_slope": cate_cal_slope,
        "quintile_gap_pred": q5_q1_pred,
        "quintile_gap_true": q5_q1_true,
        "quintile_gap_err": q5_q1_err,
        "null_cate": null_cate,
        "is_exact_zero_effect": truth.is_exact_zero_effect,
        "collapsed": collapsed,
        "null_false_het_sd": null_false_het_sd,
        "null_false_het_sd_norm": null_false_het_sd / scale if np.isfinite(null_false_het_sd) else float("nan"),
        "pred_cate_sd": pred_sd,
        "true_cate_sd": true_sd,
        "pehe_full": pehe_full,
        "irreducible_info_loss_pehe": irreducible_info_loss_pehe,
        # Target 3: Marginal & Arm-Specific Calibration / Discrimination
        "arm_rmse": marg_arm_rmse,
        "arm_rmse_norm": marg_arm_rmse / scale,
        "arm_ece_marginal": marg_ece,
        "arm_ece_marginal_norm": marg_ece / scale,
        "arm_ece_mean": 0.5 * (arm0["ece_adaptive"] + arm1["ece_adaptive"]),
        "arm_ece_mean_norm": 0.5 * (arm0["ece_adaptive"] + arm1["ece_adaptive"]) / scale,
        "arm0_ece_norm": arm0["ece_adaptive"] / scale,
        "arm1_ece_norm": arm1["ece_adaptive"] / scale,
        "arm_factual_ece_mean": 0.5 * (arm0["factual_ece_adaptive"] + arm1["factual_ece_adaptive"]),
        "arm_abs_bias_mean": 0.5 * (arm0["cal_abs_bias"] + arm1["cal_abs_bias"]),
        "arm_abs_bias_mean_norm": 0.5 * (arm0["cal_abs_bias"] + arm1["cal_abs_bias"]) / scale,
        "arm_slope_linear_mean": _nanmean([arm0["cal_slope_linear"], arm1["cal_slope_linear"]]),
        # Coherence
        "coherence_arm_cate_max_err": coherence_arm_cate_max,
        "coherence_ate_cate_abs_err": coherence_ate_cate_abs,
    }
    if np.isfinite(selected_alpha):
        row["selected_alpha"] = selected_alpha
    for prefix, arm_dict in (("arm0", arm0), ("arm1", arm1)):
        for k, v in arm_dict.items():
            row[f"{prefix}_{k}"] = v
    if truth.outcome_type == "binary":
        row["arm_excess_brier_mean"] = 0.5 * (arm0["excess_brier"] + arm1["excess_brier"])
        row["arm_excess_kl_mean"] = 0.5 * (arm0["excess_log_loss_kl"] + arm1["excess_log_loss_kl"])
        row["arm_auroc_mean"] = _nanmean([arm0["auroc"], arm1["auroc"]])
        row["arm_auroc_ratio_mean"] = _nanmean([arm0["auroc_ratio"], arm1["auroc_ratio"]])
        row["arm_bss_ratio_mean"] = _nanmean([arm0["bss_ratio"], arm1["bss_ratio"]])
        row["arm_slope_logit_mean"] = _nanmean([arm0["cal_slope_logit"], arm1["cal_slope_logit"]])
    else:
        row["arm_r2_ratio_mean"] = _nanmean([arm0["r2_ratio"], arm1["r2_ratio"]])
    return row


def _nanmean(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def aggregate_results(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Aggregate scored study rows per method & outcome type with study-level bootstrap CIs."""
    by_method: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        by_method.setdefault(str(r["method"]), []).append(r)

    summary: dict[str, Any] = {}
    for method, mrows in sorted(by_method.items()):
        summary[method] = {
            "overall": _aggregate_subset(mrows, n_boot=n_boot, seed=seed),
            "by_outcome_type": {
                ot: _aggregate_subset([r for r in mrows if r["outcome_type"] == ot], n_boot=n_boot, seed=seed)
                for ot in sorted({str(r["outcome_type"]) for r in mrows})
            },
            "by_modality": {
                mod: _aggregate_subset([r for r in mrows if r["modality"] == mod], n_boot=n_boot, seed=seed)
                for mod in sorted({str(r["modality"]) for r in mrows})
            },
            "by_regime": {
                reg: _aggregate_subset([r for r in mrows if r["regime"] == reg], n_boot=0, seed=seed)
                for reg in sorted({str(r["regime"]) for r in mrows})
            },
        }
    return summary


def _aggregate_subset(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    if not rows:
        return {}
    n_total = len(rows)
    failed_rows = [r for r in rows if bool(r.get("failed", False))]
    abstained_rows = [
        r for r in rows if (not bool(r.get("failed", False))) and bool(r.get("abstained", False))
    ]
    valid_rows = [
        r for r in rows if (not bool(r.get("failed", False))) and (not bool(r.get("abstained", False)))
    ]
    n_failed = len(failed_rows)
    n_abstained = len(abstained_rows)
    n_studies = len(valid_rows)
    abstention_rate = float(n_abstained / n_total)
    failure_rate = float(n_failed / n_total)
    if n_studies == 0:
        return {
            "n_total": n_total,
            "n_studies": 0,
            "n_scored": 0,
            "n_abstained": n_abstained,
            "n_failed": n_failed,
            "abstention_rate": abstention_rate,
            "failure_rate": failure_rate,
            "ate_ci_coverage_pop": float("nan"),
            "cov95_pop_ate": float("nan"),
            "cov95_ci_low": float("nan"),
            "cov95_ci_high": float("nan"),
            "ate_ci_coverage_query": float("nan"),
            "descriptive_query_ate_hit": float("nan"),
        }

    rows = valid_rows
    ate_errs_norm = np.array([r["ate_bias_pop"] / r["outcome_scale"] for r in rows], dtype=np.float64)
    ate_errs_q_norm = np.array([r["ate_bias_query"] / r["outcome_scale"] for r in rows], dtype=np.float64)
    eif_ses_norm = np.array([r["ate_eif_se"] / r["outcome_scale"] for r in rows], dtype=np.float64)
    rep_ses_norm = np.array([r["ate_se_reported"] / r["outcome_scale"] for r in rows], dtype=np.float64)
    ate_rmse_norm = float(np.sqrt(np.mean(ate_errs_norm**2)))
    ate_rmse_query_norm = float(np.sqrt(np.mean(ate_errs_q_norm**2)))
    eif_rms_norm = float(np.sqrt(np.mean(eif_ses_norm**2)))
    eif_eff_ratio = float(eif_rms_norm / ate_rmse_norm) if ate_rmse_norm > 1e-12 else float("nan")
    ate_rmse_over_eif_se = float(ate_rmse_norm / eif_rms_norm) if eif_rms_norm > 1e-12 else float("nan")
    emp_sd = float(np.std(ate_errs_norm, ddof=1)) if n_studies >= 2 else float("nan")
    se_cal_ratio = (
        float(np.mean(rep_ses_norm) / emp_sd)
        if np.isfinite(emp_sd) and emp_sd > 1e-12
        else float("nan")
    )
    # Scale-invariant standardized ATE z-RMS and reported-to-EIF SE ratios (separates bias vs SE truncation)
    z_ratios = np.array(
        [
            r["ate_bias_pop"] / r["ate_se_reported"]
            for r in rows
            if np.isfinite(r["ate_se_reported"]) and r["ate_se_reported"] > 1e-12
        ],
        dtype=np.float64,
    )
    ate_z_rms = float(np.sqrt(np.mean(z_ratios**2))) if z_ratios.size else float("nan")
    has_raw_key = any("ate_z_raw_pop" in r for r in rows)
    z_raw_ratios = np.array(
        [
            r["ate_z_raw_pop"]
            for r in rows
            if "ate_z_raw_pop" in r and np.isfinite(r["ate_z_raw_pop"])
        ],
        dtype=np.float64,
    )
    ate_z_raw_rms = (
        float(np.sqrt(np.mean(z_raw_ratios**2)))
        if z_raw_ratios.size
        else (float("nan") if has_raw_key else ate_z_rms)
    )
    se_to_eif = np.array(
        [
            r["ate_se_reported"] / r["ate_eif_se"]
            for r in rows
            if np.isfinite(r["ate_eif_se"]) and r["ate_eif_se"] > 1e-12
        ],
        dtype=np.float64,
    )
    ate_rep_to_eif_se_median = float(np.median(se_to_eif)) if se_to_eif.size else float("nan")
    ate_rep_to_eif_se_p10 = float(np.quantile(se_to_eif, 0.10)) if se_to_eif.size else float("nan")
    has_raw_se_key = any("ate_raw_se_to_eif" in r for r in rows)
    raw_se_to_eif = np.array(
        [
            r["ate_raw_se_to_eif"]
            for r in rows
            if "ate_raw_se_to_eif" in r and np.isfinite(r["ate_raw_se_to_eif"])
        ],
        dtype=np.float64,
    )
    ate_raw_se_to_eif_median = (
        float(np.median(raw_se_to_eif))
        if raw_se_to_eif.size
        else (float("nan") if has_raw_se_key else ate_rep_to_eif_se_median)
    )
    ate_raw_se_to_eif_p10 = (
        float(np.quantile(raw_se_to_eif, 0.10))
        if raw_se_to_eif.size
        else (float("nan") if has_raw_se_key else ate_rep_to_eif_se_p10)
    )

    k_cov_pop = int(round(sum(float(r["ate_ci_covered_pop"]) for r in rows)))
    cov_pop_rate = float(k_cov_pop / n_studies)
    cov95_ci_low, cov95_ci_high = clopper_pearson_ci(k_cov_pop, n_studies)
    desc_query_hit = _nanmean([r["ate_ci_covered_query"] for r in rows])

    non_null = [r for r in rows if not r["null_cate"]]
    null_rows = [r for r in rows if r["null_cate"]]
    sse_sum = float(sum(r["het_sse_norm"] for r in non_null))
    sst_sum = float(sum(r["het_sst_norm"] for r in non_null))
    pooled_het_skill = float(1.0 - sse_sum / sst_sum) if sst_sum > 1e-12 else float("nan")
    macro_het_skill = _nanmean([r["het_skill"] for r in non_null])
    cov_sum = float(sum(r["cate_cov_norm"] for r in non_null))
    pvar_sum = float(sum(r["cate_pvar_norm"] for r in non_null))
    pooled_cate_slope = float(cov_sum / pvar_sum) if pvar_sum > 1e-12 else float("nan")

    flat_tol = 1e-10
    gains_flat = [r.get("pehe_gain_vs_flat_est_ate_norm", float("nan")) for r in rows]
    n_beats_flat = sum(1 for g in gains_flat if np.isfinite(g) and g > flat_tol)
    n_worse_flat = sum(1 for g in gains_flat if np.isfinite(g) and g < -flat_tol)
    n_ties_flat = sum(1 for g in gains_flat if np.isfinite(g) and abs(g) <= flat_tol)

    bin_rows = [r for r in rows if r["outcome_type"] == "binary"]
    cont_rows = [r for r in rows if r["outcome_type"] == "continuous"]
    rmst_rows = [r for r in rows if r["outcome_type"] == "rmst"]

    out: dict[str, Any] = {
        "n_total": n_total,
        "n_studies": n_studies,
        "n_scored": n_studies,
        "n_abstained": n_abstained,
        "n_failed": n_failed,
        "abstention_rate": abstention_rate,
        "failure_rate": failure_rate,
        "n_non_null": len(non_null),
        "n_null": len(null_rows),
        # ATE (population vs descriptive query hit separated; raw SE vs t_crit separated)
        "ate_mean_bias_norm": float(np.mean(ate_errs_norm)),
        "ate_rmse_norm": ate_rmse_norm,
        "ate_mean_bias_query_norm": float(np.mean(ate_errs_q_norm)),
        "ate_rmse_query_norm": ate_rmse_query_norm,
        "ate_eif_rms_norm": eif_rms_norm,
        "ate_eif_efficiency_ratio": eif_eff_ratio,
        "ate_rmse_over_eif_se": ate_rmse_over_eif_se,
        "ate_se_calibration_ratio": se_cal_ratio,
        "ate_z_rms": ate_z_rms,
        "ate_z_raw_rms": ate_z_raw_rms,
        "ate_rep_to_eif_se_median": ate_rep_to_eif_se_median,
        "ate_rep_to_eif_se_p10": ate_rep_to_eif_se_p10,
        "ate_raw_se_to_eif_median": ate_raw_se_to_eif_median,
        "ate_raw_se_to_eif_p10": ate_raw_se_to_eif_p10,
        "ate_t_crit_mean": _nanmean([r.get("ate_t_crit", float("nan")) for r in rows]),
        "ate_ci_coverage_pop": cov_pop_rate,
        "cov95_pop_ate": cov_pop_rate,
        "cov95_ci_low": cov95_ci_low,
        "cov95_ci_high": cov95_ci_high,
        "ate_ci_coverage_query": desc_query_hit,
        "descriptive_query_ate_hit": desc_query_hit,
        # CATE (pooled + macro + uncentered vs flat-estimated-ATE)
        "pehe_norm_rms": float(np.sqrt(np.mean([r["pehe_norm"] ** 2 for r in rows]))),
        "flat_est_ate_pehe_norm_rms": float(
            np.sqrt(np.mean([r.get("flat_est_ate_pehe_norm", r["pehe_norm"]) ** 2 for r in rows]))
        ),
        "mean_cate_skill_vs_flat_est_ate": _nanmean(
            [r.get("cate_skill_vs_flat_est_ate", float("nan")) for r in non_null]
        ),
        "n_beats_flat_est_ate": n_beats_flat,
        "n_ties_flat_est_ate": n_ties_flat,
        "n_worse_flat_est_ate": n_worse_flat,
        "centered_pehe_norm_rms": float(
            np.sqrt(np.mean([r["centered_pehe_norm"] ** 2 for r in rows]))
        ),
        "pooled_het_skill": pooled_het_skill,
        "macro_het_skill": macro_het_skill,
        "mean_cate_r2": _nanmean([r["cate_r2"] for r in non_null]),
        "mean_spearman": _nanmean([r["spearman"] for r in non_null]),
        "mean_qini_ratio": _nanmean([r["qini_ratio"] for r in non_null]),
        "mean_autoc_ratio": _nanmean([r["autoc_ratio"] for r in non_null]),
        "pooled_cate_cal_slope": pooled_cate_slope,
        "null_false_het_sd_norm_rms": (
            float(np.sqrt(np.mean([r["null_false_het_sd_norm"] ** 2 for r in null_rows])))
            if null_rows
            else float("nan")
        ),
        "collapsed_frac": float(np.mean([r["collapsed"] for r in non_null])) if non_null else 0.0,
        # Arm Calibration & Discrimination (per-arm ECE separated from pooled marginal ECE)
        "arm_rmse_norm_rms": float(np.sqrt(np.mean([r["arm_rmse_norm"] ** 2 for r in rows]))),
        "arm_ece_mean_norm": _nanmean([r["arm_ece_mean_norm"] for r in rows]),
        "arm0_ece_mean_norm": _nanmean([r.get("arm0_ece_norm", r["arm0_ece_adaptive"] / r["outcome_scale"]) for r in rows]),
        "arm1_ece_mean_norm": _nanmean([r.get("arm1_ece_norm", r["arm1_ece_adaptive"] / r["outcome_scale"]) for r in rows]),
        "arm_ece_marginal_norm": _nanmean([r["arm_ece_marginal_norm"] for r in rows]),
        "arm_abs_bias_mean_norm": _nanmean([r["arm_abs_bias_mean_norm"] for r in rows]),
        "arm_slope_linear_mean": _nanmean([r["arm_slope_linear_mean"] for r in rows]),
        # Coherence
        "coherence_arm_cate_max": float(max(r["coherence_arm_cate_max_err"] for r in rows)),
        "coherence_ate_cate_mean": _nanmean([r["coherence_ate_cate_abs_err"] for r in rows]),
    }
    if bin_rows:
        out["binary_excess_brier_mean"] = _nanmean([r["arm_excess_brier_mean"] for r in bin_rows])
        out["binary_excess_kl_mean"] = _nanmean([r["arm_excess_kl_mean"] for r in bin_rows])
        out["binary_auroc_ratio_mean"] = _nanmean([r["arm_auroc_ratio_mean"] for r in bin_rows])
        out["binary_bss_ratio_mean"] = _nanmean([r["arm_bss_ratio_mean"] for r in bin_rows])
        out["binary_slope_logit_mean"] = _nanmean([r["arm_slope_logit_mean"] for r in bin_rows])
    if cont_rows:
        out["continuous_r2_ratio_mean"] = _nanmean([r["arm_r2_ratio_mean"] for r in cont_rows])
    if rmst_rows:
        out["rmst_r2_ratio_mean"] = _nanmean([r["arm_r2_ratio_mean"] for r in rmst_rows])
        out["rmst_rmse_norm_rms"] = float(np.sqrt(np.mean([r["arm_rmse_norm"] ** 2 for r in rmst_rows])))
        out["rmst_ece_mean_norm"] = _nanmean([r["arm_ece_mean_norm"] for r in rmst_rows])
        out["rmst_ece_marginal_norm"] = _nanmean([r["arm_ece_marginal_norm"] for r in rmst_rows])
        out["rmst_slope_linear_mean"] = _nanmean([r["arm_slope_linear_mean"] for r in rmst_rows])

    # Study-level bootstrap CI for pooled_het_skill when >= 4 non-null studies
    if n_boot > 0 and len(non_null) >= 4:
        rng = np.random.default_rng(seed)
        sse_arr = np.array([r["het_sse_norm"] for r in non_null], dtype=np.float64)
        sst_arr = np.array([r["het_sst_norm"] for r in non_null], dtype=np.float64)
        idx = rng.integers(0, len(non_null), size=(n_boot, len(non_null)))
        b_skill = 1.0 - sse_arr[idx].sum(axis=1) / np.maximum(sst_arr[idx].sum(axis=1), 1e-12)
        out["pooled_het_skill_ci95"] = [
            float(np.quantile(b_skill, 0.025)),
            float(np.quantile(b_skill, 0.975)),
        ]
    return out
