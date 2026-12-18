"""Multi-outcome utilities (binary, continuous, RMST, Cox survival) and role-hint specs for PFNs.

Supports four outcome regimes with a unified API:
- ``"binary"``: binary outcome ``y in {0, 1}`` -> counterfactual risks ``(mu0, mu1)`` and RD.
- ``"continuous"``: real-valued outcome ``y in R`` -> counterfactual means ``(mu0, mu1)`` and CATE.
- ``"rmst"``: single absorbing right-censored time-to-event ``(time > 0, event in {0, 1})``
  truncated at a prespecified horizon ``h`` -> counterfactual restricted mean survival times
  ``(m0, m1)`` and expected time gained ``m1 - m0``.
- ``"survival"``: single absorbing right-censored time-to-event ``(time > 0, event in {0, 1})``
  under a Cox proportional-hazards model ``h(t | x, a) = h0(t) * exp(eta(x, a))`` -> context-centered
  counterfactual log-hazards ``(eta0, eta1)`` and conditional log-hazard ratio ``log_hr = eta1 - eta0``.

Also provides context-only parsing and mapping of user-designated confounder and effect-modifier
candidate lists (or JSON feature specs) onto preprocessed tabular and multimodal feature matrices.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

OUTCOME_TYPES: tuple[str, ...] = ("binary", "continuous", "survival", "rmst")
OUTCOME_TYPE_TO_ID: dict[str, int] = {"binary": 0, "continuous": 1, "survival": 2, "rmst": 3}
_OUTCOME_ALIASES: dict[str, str] = {
    "binary": "binary",
    "continuous": "continuous",
    "survival": "survival",
    "time_to_event": "survival",
    "time-to-event": "survival",
    "tte": "survival",
    "cox": "survival",
    "rmst": "rmst",
}
ORACLE_COLUMN_PREFIXES: tuple[str, ...] = ("true_", "oracle_", "ground_truth")


def reserved_feature_columns(
    id_col: str, treatment_col: str, outcome_col: str, time_col: str | None, event_col: str | None
) -> set[str]:
    """Exclude all configured labels and standard endpoints, including inactive endpoints."""
    names = {"patient_id", "treatment_indicator", "outcome_indicator", "event_time", "event_indicator"}
    names.update(c for c in (id_col, treatment_col, outcome_col, time_col, event_col) if c)
    return names


def normalize_outcome_type(outcome_type: str | None) -> str:
    """Canonicalize outcome type strings into ``'binary'``, ``'continuous'``, ``'survival'``, or ``'rmst'``."""
    raw = "binary" if outcome_type is None else str(outcome_type).strip().lower()
    if raw not in _OUTCOME_ALIASES:
        raise ValueError(
            f"Unsupported outcome_type {outcome_type!r}; expected one of {OUTCOME_TYPES} "
            f"(aliases: time_to_event, tte, cox)"
        )
    return _OUTCOME_ALIASES[raw]


def outcome_type_id(outcome_type: str | None) -> int:
    return OUTCOME_TYPE_TO_ID[normalize_outcome_type(outcome_type)]


def evaluation_scale(outcome_type: str, y_ctx: np.ndarray) -> float:
    """Express continuous errors in context SDs. Keep risk differences, RMST fractions and log HRs.

    Do not use the histogram Jacobian or other training weights to score a checkpoint.
    """
    if normalize_outcome_type(outcome_type) == "continuous":
        return max(float(np.std(y_ctx, dtype=np.float64)), 1e-4)
    return 1.0


SELECTION_METRIC = "macro_relative_cate_rmse_v1"


def monitor_study_score(record: Mapping[str, Any]) -> dict:
    """Apply the same outcome-scaled ranking rules as the evaluation harness."""
    from oci.evaluation.cate_metrics import CohortPrediction, CohortTruth, cohort_metrics

    return cohort_metrics(
        CohortPrediction("monitor", "pfn", record["pred_ite"]),
        CohortTruth("monitor", record["true_ite"], outcome_type=record.get("outcome_type", "binary"),
                    outcome_scale=record.get("outcome_scale", 1.)),
    )


def pooled_monitor_correlations(records) -> tuple[float | None, float | None]:
    """Pool patients in context-scale units using the cohort scoring rules.

    This diagnostic includes between-study variation. A completely constant
    target gives no ranking information. A flat prediction against varying
    truth receives zero. The evaluation harness also handles rank ties.
    """
    if not records:
        return None, None
    scaled = {}
    for key in ("pred_ite", "true_ite"):
        pieces = []
        for record in records:
            scale = float(record.get("outcome_scale", 1.))
            if not np.isfinite(scale) or scale <= 0.:
                raise ValueError("Monitor outcome scale must be finite and positive")
            pieces.append(np.asarray(record[key], dtype=np.float64) / scale)
        scaled[key] = np.concatenate(pieces)
    metrics = monitor_study_score(scaled)
    return metrics["pearson"], metrics["spearman"]


def mean_monitor_correlation(records) -> float | None:
    values = [s["pearson"] for r in records if not (s := monitor_study_score(r))["null_cohort"]]
    return float(np.mean(values)) if values else None


def format_monitor_correlation(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.3f}"


def checkpoint_score(metrics: Mapping[str, Any], version: str | None) -> float:
    """Keep a resumed run on its original monitor scale."""
    if version is None:
        return float(metrics.get("norm_cate_rmse", metrics["cate_rmse"]))
    if version != SELECTION_METRIC:
        raise ValueError(f"Unknown checkpoint metric {version}")
    return float(metrics["macro_relative_cate_rmse"])


def gain_vs_constant(predicted, truth) -> float:
    """MSE saved by using individual predictions instead of their own mean.

    The mean bias cancels. Computing the difference of variances avoids
    subtracting two large MSEs when only the within-study signal matters.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if predicted.shape != truth.shape:
        raise ValueError("predictions and truth must have matching shapes")
    return float(truth.var() - (predicted - truth).var())


def training_monitor_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Comparable errors for the PFN, a zero effect and an unadjusted arm contrast.

    The training generators supply RMST as fractions of each study's horizon.
    Convert each query error to days before pooling. Validation exports already
    use days and are scored separately. Retain pooled errors as diagnostics.
    For checkpoint selection, first weight studies equally within each endpoint,
    then average the endpoint RMSEs relative to a constant zero prediction.
    """
    groups: dict[str, list] = {}
    by_horizon: dict[float, list] = {}
    for record in records:
        groups.setdefault(record["outcome_type"], []).append(record)
        if record["outcome_type"] == "rmst":
            h = record.get("horizon_days")
            if h is None or not np.isfinite(h) or h <= 0:
                raise ValueError("RMST monitor requires horizon_days for every study")
            by_horizon.setdefault(float(h), []).append(record)
    if not groups:
        return {}

    def rms(errors):
        return float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))

    def relative(rows):
        from oci.evaluation.cate_metrics import NULL_TOL

        def study_rms(errors):
            return float(np.sqrt(np.mean([np.mean(np.square(e, dtype=np.float64)) for e in errors])))

        model = study_rms([(r["pred_ite"] - r["true_ite"]) / r["outcome_scale"] for r in rows])
        zero = study_rms([r["true_ite"] / r["outcome_scale"] for r in rows])
        # No relative skill is identifiable against a perfect zero prediction.
        # Retain an absolute normalized penalty for a wholly negligible panel.
        return {
            "study_norm_cate_rmse": model,
            "study_norm_zero_cate_rmse": zero,
            "relative_cate_rmse": model / zero if zero > NULL_TOL else None,
        }

    def normalized(rows):
        errors = [(r["pred_ite"] - r["true_ite"]) / r["outcome_scale"] for r in rows]
        constant = [
            (np.mean(r["pred_ite"], dtype=np.float64) - np.asarray(r["true_ite"], dtype=np.float64))
            / r["outcome_scale"] for r in rows
        ]
        return {
            "norm_cate_rmse": rms(errors),
            "norm_constant_cate_rmse": rms(constant),
            "norm_gain_vs_constant": float(np.mean([
                gain_vs_constant(r["pred_ite"], r["true_ite"]) / r["outcome_scale"]**2 for r in rows
            ])),
            "norm_zero_cate_rmse": rms([r["true_ite"] / r["outcome_scale"] for r in rows]),
            "norm_arm_mean_cate_rmse": rms([r["arm_mean_err"] / r["outcome_scale"] for r in rows]),
            "norm_ate_rmse": float(np.sqrt(np.mean([np.mean(e) ** 2 for e in errors]))),
        }

    def heterogeneity(rows):
        # Use the measured contrast and the same scale-aware null/collapse
        # thresholds as validation. A null truth has no rank to recover, but
        # a flat prediction for a varying truth must still score zero.
        from oci.evaluation.cate_metrics import aggregate_pooled_skill

        scores = [monitor_study_score(r) for r in rows]
        corrs = [s["pearson"] for s in scores if not s["null_cohort"]]
        stats = {
            "varying_effect_studies": len(corrs),
            "constant_effect_studies": len(scores) - len(corrs),
            "collapsed_studies": sum(int(s["collapsed"]) for s in scores),
            "within_study_cate_pearson": float(np.mean(corrs)) if corrs else None,
            "pooled_het_skill": aggregate_pooled_skill(scores, n_boot=0)["mean"],
        }
        false_sd = [s["false_het_sd"] for s in scores if s["null_cohort"]]
        varying = [s for s in scores if not s["null_cohort"]]
        stats["norm_varying_centered_rmse"] = (
            float(np.sqrt(np.mean([s["centered_nrmse"]**2 for s in varying]))) if varying else None
        )
        if all("baseline_mse" in r and "propensity_mse" in r for r in rows):
            stats["norm_baseline_rmse"] = float(np.sqrt(np.mean([
                r["baseline_mse"] / r["outcome_scale"]**2 for r in rows
            ])))
            stats["propensity_rmse"] = float(np.sqrt(np.mean([r["propensity_mse"] for r in rows])))
        if all("baseline_gain" in r and "propensity_gain" in r for r in rows):
            stats["norm_baseline_gain_vs_constant"] = float(np.mean([
                r["baseline_gain"] / r["outcome_scale"]**2 for r in rows
            ]))
            stats["propensity_gain_vs_constant"] = float(np.mean([r["propensity_gain"] for r in rows]))
        stats["false_het_sd"] = float(np.mean(false_sd)) if false_sd else None
        normalized_sd = [s["false_het_sd"] / s["outcome_scale"] for s in scores if s["null_cohort"]]
        stats["norm_false_het_sd"] = float(np.mean(normalized_sd)) if normalized_sd else None
        if rows[0]["outcome_type"] == "rmst":
            false_sd = [
                s["false_het_sd"] * r["horizon_days"]
                for s, r in zip(scores, rows, strict=True) if s["null_cohort"]
            ]
            stats["false_het_sd_days"] = float(np.mean(false_sd)) if false_sd else None
        return stats

    def days(rows):
        return {
            "studies": len(rows),
            "cate_rmse_days": rms([(r["pred_ite"] - r["true_ite"]) * r["horizon_days"] for r in rows]),
            "zero_cate_rmse_days": rms([r["true_ite"] * r["horizon_days"] for r in rows]),
            "arm_mean_cate_rmse_days": rms([r["arm_mean_err"] * r["horizon_days"] for r in rows]),
            "mean_true_ite_sd_days": float(np.mean([np.std(r["true_ite"]) * r["horizon_days"] for r in rows])),
            "mean_pred_ite_sd_days": float(np.mean([np.std(r["pred_ite"]) * r["horizon_days"] for r in rows])),
        }

    by_type = {
        kind: {
            "studies": len(rows),
            "cate_rmse": rms([r["pred_ite"] - r["true_ite"] for r in rows]),
            **normalized(rows),
            **relative(rows),
            **heterogeneity(rows),
        }
        for kind, rows in sorted(groups.items())
    }
    macro = np.mean([m["relative_cate_rmse"] if m["relative_cate_rmse"] is not None
                     else m["study_norm_cate_rmse"] for m in by_type.values()])
    result = {
        **normalized(records),
        "macro_relative_cate_rmse": float(macro),
        "measured_within_r": mean_monitor_correlation(records),
        "by_outcome_type": by_type,
    }
    if "rmst" in groups:
        by_type["rmst"].update(days(groups["rmst"]))
        result["by_rmst_horizon_days"] = {
            f"{h:g}": {**days(v), **heterogeneity(v)} for h, v in sorted(by_horizon.items())
        }
    return result


def format_monitor_cate(metrics: Mapping[str, Any] | None, label: str) -> str:
    """Display normalized CATE errors, endpoint-balanced score and RMST days."""
    if not metrics or metrics.get("cate_rmse") is None:
        return f"{label.rstrip('_')}=off"
    if "norm_cate_rmse" not in metrics:
        return f"{label}cate={metrics['cate_rmse']:.4f}"
    text = f"{label}norm_cate={metrics['norm_cate_rmse']:.4f}"
    if "norm_zero_cate_rmse" in metrics:
        text += (f" (zero={metrics['norm_zero_cate_rmse']:.4f} "
                 f"arm={metrics['norm_arm_mean_cate_rmse']:.4f})")
    if "macro_relative_cate_rmse" in metrics:
        text += f" {label}macro_rel={metrics['macro_relative_cate_rmse']:.4f}"
    rmst = metrics.get("by_outcome_type", {}).get("rmst", {})
    if "cate_rmse_days" in rmst:
        text += f" rmst_rmse_days={rmst['cate_rmse_days']:.2f}"
    return text


def validate_context_outcome(
    t: torch.Tensor | np.ndarray,
    y: torch.Tensor | np.ndarray,
    *,
    outcome_type: str = "binary",
    event: torch.Tensor | np.ndarray | None = None,
) -> tuple[str, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Validate context treatment and outcome tensors across binary, continuous, and survival."""
    otype = normalize_outcome_type(outcome_type)
    t_f = t.float() if isinstance(t, torch.Tensor) else torch.as_tensor(np.asarray(t, dtype=np.float32))
    y_f = y.float() if isinstance(y, torch.Tensor) else torch.as_tensor(np.asarray(y, dtype=np.float32))
    if t_f.ndim != 1 or y_f.ndim != 1 or t_f.shape != y_f.shape or len(t_f) == 0:
        raise ValueError("Expected aligned nonempty 1-D context treatment and outcome tensors")
    if not torch.isfinite(t_f).all() or not torch.isfinite(y_f).all():
        raise ValueError("Context treatment and outcome tensors must be finite")
    if not ((t_f == 0.0) | (t_f == 1.0)).all():
        raise ValueError("Context treatment must be binary in {0, 1}")

    ev_f: torch.Tensor | None = None
    if otype == "binary":
        if not ((y_f == 0.0) | (y_f == 1.0)).all():
            raise ValueError(
                "Binary outcome_type requires context y in {0, 1}; "
                "pass outcome_type='continuous' or outcome_type='survival' for non-binary outcomes"
            )
    elif otype in ("survival", "rmst"):
        if event is None:
            raise ValueError(
                f"outcome_type={otype!r} requires event_ctx (1 = absorbing event, 0 = right-censored)"
            )
        ev_f = (
            event.to(device=y_f.device, dtype=torch.float32)
            if isinstance(event, torch.Tensor)
            else torch.as_tensor(np.asarray(event, dtype=np.float32), device=y_f.device)
        )
        if ev_f.ndim != 1 or ev_f.shape != y_f.shape:
            raise ValueError("event_ctx must be 1-D with the same length as y_ctx (time)")
        if not torch.isfinite(ev_f).all() or not ((ev_f == 0.0) | (ev_f == 1.0)).all():
            raise ValueError("event_ctx must be binary in {0, 1} for a single absorbing event")
        if not (y_f > 0.0).all():
            raise ValueError("Survival follow-up times (y_ctx) must be strictly positive")
        if otype == "rmst" and (y_f > 1).any():
            raise ValueError("Internal RMST follow-up must be normalized to the horizon")
        if otype == "survival" and float(ev_f.sum().item()) < 1.0:
            raise ValueError("Survival context must contain at least one observed event (event == 1)")
    return otype, t_f, y_f, ev_f


def breslow_cumulative_hazard(
    time: torch.Tensor,
    event: torch.Tensor,
    eta: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact Breslow cumulative baseline hazard ``H0(T_i; eta)`` evaluated at each patient's time.

    When ``eta is None``, returns the exact tie-safe Nelson-Aalen cumulative hazard ``H_NA(T_i)``.
    Internal accumulation uses ``float64`` with max-shift stabilization so large cohorts
    (``N <= 20,000``) and wide log-hazards remain finite and preserve the exact martingale identity
    ``sum_i (event_i - H0(T_i; eta) * exp(eta_i)) == 0``.
    """
    t64 = time.to(dtype=torch.float64)
    ev64 = event.to(device=t64.device, dtype=torch.float64)
    if eta is None:
        eta64 = torch.zeros_like(t64)
    else:
        eta64 = eta.to(device=t64.device, dtype=torch.float64).clamp(-20.0, 20.0)

    order = torch.argsort(t64, stable=True)
    t_s = t64[order]
    ev_s = ev64[order]
    eta_s = eta64[order]

    eta_shift = eta_s.max()
    exp_s = torch.exp((eta_s - eta_shift).clamp(-50.0, 50.0))

    uniq_t, inv = torch.unique_consecutive(t_s, return_inverse=True)
    n_uniq = int(uniq_t.shape[0])
    d_g = torch.zeros(n_uniq, dtype=torch.float64, device=t64.device)
    d_g.scatter_add_(0, inv, ev_s)
    w_g = torch.zeros(n_uniq, dtype=torch.float64, device=t64.device)
    w_g.scatter_add_(0, inv, exp_s)
    # Clipped log hazards imply every nonempty risk set has weight >= exp(-40).
    # An absolute floor here biases late events after a high-risk subject exits.
    risk_g = torch.flip(torch.cumsum(torch.flip(w_g, [0]), dim=0), [0])
    inc_g = (d_g / risk_g) * torch.exp(-eta_shift)
    H_g = torch.cumsum(inc_g, dim=0)

    H_sorted = H_g[inv]
    H_out = torch.empty_like(H_sorted)
    H_out[order] = H_sorted
    return H_out.to(dtype=time.dtype if time.is_floating_point() else torch.float64)


def nelson_aalen_cumulative_hazard(time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Exact tie-safe Nelson-Aalen cumulative hazard evaluated at each observation's follow-up time."""
    return breslow_cumulative_hazard(time, event, eta=None)


def breslow_baseline_curve(
    time: np.ndarray | Sequence[float],
    event: np.ndarray | Sequence[float],
    eta: np.ndarray | Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(event_times, cumulative_baseline_hazard)`` step function for survival prediction.

    Given predicted patient log-hazards ``eta_a`` under arm ``a``, counterfactual survival at
    horizon ``t`` is ``S_a(t | x) = exp(-H0(t) * exp(eta_a(x)))`` using right-continuous step
    lookup on ``event_times``.
    """
    t = np.asarray(time, dtype=np.float64).reshape(-1)
    ev = np.asarray(event, dtype=np.float64).reshape(-1)
    if t.shape != ev.shape or len(t) == 0:
        raise ValueError("Expected aligned nonempty time and event arrays")
    if not np.all(np.isfinite(t)) or not np.all(t > 0.0):
        raise ValueError("Survival times must be finite and strictly positive")
    if not np.all(np.isin(ev, [0.0, 1.0])):
        raise ValueError("Event indicator must be binary in {0, 1}")
    eta_arr = np.zeros_like(t) if eta is None else np.asarray(eta, dtype=np.float64).reshape(-1)
    if eta_arr.shape != t.shape or not np.isfinite(eta_arr).all():
        raise ValueError("eta must be finite and match time/event length")
    eta_arr = np.clip(eta_arr, -20.0, 20.0)

    order = np.argsort(t, kind="mergesort")
    t_s = t[order]
    ev_s = ev[order]
    eta_s = eta_arr[order]
    shift = float(np.max(eta_s))
    exp_s = np.exp(np.clip(eta_s - shift, -50.0, 50.0))

    uniq_t, idx_first, inv = np.unique(t_s, return_index=True, return_inverse=True)
    d_g = np.bincount(inv, weights=ev_s, minlength=len(uniq_t))
    w_g = np.bincount(inv, weights=exp_s, minlength=len(uniq_t))
    risk_g = np.cumsum(w_g[::-1])[::-1]
    inc_g = (d_g / risk_g) * np.exp(-shift)
    H_g = np.cumsum(inc_g)
    has_ev = d_g > 0.0
    return uniq_t[has_ev], H_g[has_ev]


def predict_survival_at_horizons(
    event_times: np.ndarray,
    cum_baseline_hazard: np.ndarray,
    eta: np.ndarray,
    horizons: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute counterfactual survival probabilities ``S(t | x) = exp(-H0(t) * exp(eta(x)))``."""
    h_arr = np.asarray(horizons, dtype=np.float64).reshape(-1)
    eta_arr = np.clip(np.asarray(eta, dtype=np.float64).reshape(-1), -20.0, 20.0)
    if len(event_times) == 0:
        return np.ones((len(eta_arr), len(h_arr)), dtype=np.float64)
    idx = np.searchsorted(event_times, h_arr, side="right") - 1
    H_at_h = np.where(idx >= 0, cum_baseline_hazard[np.clip(idx, 0, len(cum_baseline_hazard) - 1)], 0.0)
    return np.exp(-np.exp(eta_arr)[:, None] * H_at_h[None, :])


def cox_arm_log_hazard_centers(
    time: torch.Tensor,
    event: torch.Tensor,
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute context-centered empirical arm log-hazard offsets ``[c0, c1]`` and ``H_na``.

    Returns ``(arm_centers (2,), H_na (N,), martingale_sd (2,))`` where
    ``(counts[0]*c0 + counts[1]*c1) / N == 0`` and ``c1 - c0`` estimates the unadjusted arm log-HR.
    """
    H_na = nelson_aalen_cumulative_hazard(time, event)
    arms = torch.arange(2, device=t.device)
    mask = (t[:, None] == arms).to(dtype=torch.float32)
    counts = mask.sum(0)
    ev_arm = (mask * event[:, None]).sum(0)
    exp_arm = (mask * H_na[:, None]).sum(0)
    rel = (ev_arm + 0.5) / (exp_arm + 0.5)
    beta_arm = torch.log((rel[1] / rel[0]).clamp(1e-3, 1e3)).clamp(-3.0, 3.0)
    p1 = counts[1] / counts.sum().clamp_min(1.0)
    c0 = -p1 * beta_arm
    c1 = (1.0 - p1) * beta_arm
    centers = torch.stack([c0, c1])

    mart = event - H_na
    mart_sd = []
    global_sd = mart.std(unbiased=False).clamp_min(0.1)
    for a in range(2):
        sel = mask[:, a] > 0.5
        if int(sel.sum().item()) >= 2:
            sd_a = mart[sel].std(unbiased=False).clamp_min(0.1 * global_sd)
        else:
            sd_a = global_sd
        mart_sd.append(sd_a)
    return centers, H_na, torch.stack(mart_sd)


def cox_working_weights(
    event: torch.Tensor,
    expected_events: torch.Tensor,
    *,
    min_weight: float = 0.02,
    max_weight: float = 15.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(sqrt_w, weighted_residual, raw_residual)`` for 1-step Cox IRLS / R-learner Ridge.

    Under ``E[event_i | X_i, T_i] = expected_i * exp(delta_i) ≈ expected_i * (1 + delta_i)``,
    weighted least squares ``sum_i w_i * ((event_i - expected_i) / w_i - delta_i)^2`` is algebraically
    equivalent to unweighted least squares of ``weighted_residual = (event_i - expected_i) / sqrt(w_i)``
    on ``sqrt(w_i) * design_i``.
    """
    raw_res = event.float() - expected_events.float()
    w = expected_events.float().clamp(min=min_weight, max=max_weight)
    sqrt_w = w.sqrt()
    weighted_res = raw_res / sqrt_w
    return sqrt_w, weighted_res, raw_res


# ---------------------------------------------------------------------------
# User-designated confounder and effect-modifier candidate hints
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoleHintSpec:
    """User-designated candidate confounder and effect-modifier column names."""

    confounder_cols: tuple[str, ...] = ()
    modifier_cols: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.confounder_cols and not self.modifier_cols

    @property
    def all_cols(self) -> tuple[str, ...]:
        seen: dict[str, None] = {}
        for c in (*self.confounder_cols, *self.modifier_cols):
            seen[c] = None
        return tuple(seen.keys())


def _is_oracle_column(name: str) -> bool:
    low = str(name).strip().lower()
    return any(low.startswith(pref) for pref in ORACLE_COLUMN_PREFIXES)


def _dedup_names(names: Sequence[str] | None) -> tuple[str, ...]:
    if not names:
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for raw in (names,) if isinstance(names, str) else names:
        for part in str(raw).split(","):
            name = part.strip()
            if not name or name in seen:
                continue
            if _is_oracle_column(name):
                raise ValueError(f"Oracle-prefixed column {name!r} cannot be designated as a feature")
            seen.add(name)
            out.append(name)
    return tuple(out)


def parse_role_hints_json(source: str | Path | Mapping[str, Any] | Sequence[Any]) -> RoleHintSpec:
    """Parse user-designated confounders/modifiers from a JSON file or OCI feature-spec payload.

    Accepts the existing OCI conventions:
    - ``{"confounders": [...], "effect_modifiers": [...] | "modifiers": [...]}``
    - ``{"features": [{"column" | "name": "...", "roles": ["confounder", "effect_modifier"|"modifier"|"both"]}]}``
    - ``[{"column" | "name": "...", "roles": [...]}]``
    """
    if isinstance(source, (str, Path)):
        payload = json.loads(Path(source).read_text())
    else:
        payload = source

    confounders: list[str] = []
    modifiers: list[str] = []

    def _consume_item(item: Any) -> None:
        if not isinstance(item, Mapping):
            raise ValueError(f"Feature spec entry must be a mapping, got {type(item).__name__}")
        col = item.get("column") or item.get("name")
        if not col or not str(col).strip():
            raise ValueError("Feature spec entry is missing 'column' / 'name'")
        col_name = str(col).strip()
        if _is_oracle_column(col_name):
            raise ValueError(f"Oracle-prefixed column {col_name!r} cannot be designated as a feature")
        raw_roles = item.get("roles", item.get("role"))
        if raw_roles is None:
            roles = ["confounder", "effect_modifier"]
        elif isinstance(raw_roles, str):
            roles = [raw_roles]
        else:
            roles = [str(r) for r in raw_roles]
        for r in roles:
            rk = r.strip().lower()
            if rk in {"confounder", "confounders", "nuisance"}:
                confounders.append(col_name)
            elif rk in {"effect_modifier", "effect_modifiers", "modifier", "modifiers", "hte"}:
                modifiers.append(col_name)
            elif rk in {"both", "dual", "dual_role"}:
                confounders.append(col_name)
                modifiers.append(col_name)
            else:
                raise ValueError(
                    f"Unsupported role {r!r} for feature {col_name!r}; expected "
                    "'confounder', 'effect_modifier'/'modifier', or 'both'"
                )

    if isinstance(payload, Mapping):
        if "features" in payload:
            feats = payload["features"]
            if not isinstance(feats, Sequence) or isinstance(feats, (str, bytes)):
                raise ValueError("'features' in role-hint JSON must be a list")
            for entry in feats:
                _consume_item(entry)
        for key in ("confounders", "confounder_cols"):
            if key in payload and payload[key] is not None:
                vals = payload[key]
                if isinstance(vals, (str, bytes)) or not isinstance(vals, Sequence):
                    raise ValueError(f"{key!r} must be a list of column names")
                confounders.extend(str(v).strip() for v in vals if str(v).strip())
        for key in ("effect_modifiers", "modifiers", "modifier_cols"):
            if key in payload and payload[key] is not None:
                vals = payload[key]
                if isinstance(vals, (str, bytes)) or not isinstance(vals, Sequence):
                    raise ValueError(f"{key!r} must be a list of column names")
                modifiers.extend(str(v).strip() for v in vals if str(v).strip())
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        for entry in payload:
            _consume_item(entry)
    else:
        raise ValueError(f"Unsupported role-hint JSON root type {type(payload).__name__}")

    return RoleHintSpec(
        confounder_cols=_dedup_names(confounders),
        modifier_cols=_dedup_names(modifiers),
    )


def merge_role_hint_specs(
    *,
    confounder_cols: Sequence[str] | None = None,
    modifier_cols: Sequence[str] | None = None,
    features_json: str | Path | Mapping[str, Any] | Sequence[Any] | None = None,
) -> RoleHintSpec:
    """Combine explicit CLI/API column lists and an optional features JSON specification."""
    json_spec = parse_role_hints_json(features_json) if features_json is not None else RoleHintSpec()
    return RoleHintSpec(
        confounder_cols=_dedup_names((*json_spec.confounder_cols, *_dedup_names(confounder_cols))),
        modifier_cols=_dedup_names((*json_spec.modifier_cols, *_dedup_names(modifier_cols))),
    )


def build_role_hints_array(
    feature_names: Sequence[str],
    spec: RoleHintSpec,
    *,
    source_columns: Sequence[str] | None = None,
    strict: bool = False,
) -> np.ndarray | None:
    """Map a ``RoleHintSpec`` onto a ``(P, 2)`` float32 mask ``[is_confounder, is_modifier]``.

    When ``source_columns`` (same length as ``feature_names``) is provided—for instance from
    :class:`TabularPreprocessor`—designating a parent column such as ``"histology"`` automatically
    marks every expanded child column (``"histology==adeno"``, ``"histology__documented_unknown"``,
    ``"histology__present"``).
    """
    if spec.is_empty:
        return None
    p = len(feature_names)
    if source_columns is not None and len(source_columns) != p:
        raise ValueError("source_columns must have the same length as feature_names")

    conf_set = set(spec.confounder_cols)
    mod_set = set(spec.modifier_cols)
    hints = np.zeros((p, 2), dtype=np.float32)
    matched_conf: set[str] = set()
    matched_mod: set[str] = set()

    for j, fname in enumerate(feature_names):
        src = source_columns[j] if source_columns is not None else fname
        if fname in conf_set or src in conf_set:
            hints[j, 0] = 1.0
            if fname in conf_set:
                matched_conf.add(fname)
            if src in conf_set:
                matched_conf.add(src)
        if fname in mod_set or src in mod_set:
            hints[j, 1] = 1.0
            if fname in mod_set:
                matched_mod.add(fname)
            if src in mod_set:
                matched_mod.add(src)

    if strict:
        missing = sorted((conf_set - matched_conf) | (mod_set - matched_mod))
        if missing:
            raise ValueError(
                f"Designated confounder/modifier column(s) were not found among surviving features: "
                f"{', '.join(missing)}"
            )
    return hints if float(hints.sum()) > 0.0 else None


def normalize_role_hints_tensor(
    role_hints: torch.Tensor | np.ndarray | None,
    p: int,
    *,
    device: torch.device,
) -> torch.Tensor | None:
    """Validate and convert ``role_hints`` into a ``(P, 2)`` float32 tensor in ``[0, 1]``."""
    if role_hints is None:
        return None
    t = (
        role_hints.to(device=device, dtype=torch.float32)
        if isinstance(role_hints, torch.Tensor)
        else torch.as_tensor(role_hints, device=device, dtype=torch.float32)
    )
    if t.ndim != 2 or t.shape != (p, 2):
        raise ValueError(f"Expected role_hints of shape ({p}, 2), got {tuple(t.shape)}")
    if not torch.isfinite(t).all():
        raise ValueError("role_hints must be finite")
    t = t.clamp(0.0, 1.0)
    if float(t.max().item()) <= 0.0:
        return None
    return t


def sample_training_role_hints(
    roles: np.ndarray,
    rng: np.random.Generator,
    *,
    prob: float = 0.50,
    noisy_fraction: float = 0.40,
    context: np.ndarray | None = None,
) -> np.ndarray | None:
    """Sample realistic partial and optionally noisy ``(P, 2)`` user role hints from true roles.

    Role codes follow ``oci.tabular_pfn.prior.ROLE_NAMES``:
    ``0=noise, 1=instrument, 2=prognostic, 3=confounder, 4=modifier, 5=dual_role``.
    """
    if context is not None:
        x = np.asarray(context)
        if x.ndim != 2 or x.shape[1] != len(roles):
            raise ValueError("Expected one role per context column")
        finite = np.isfinite(x)
        keep = np.where(finite, x, -np.inf).max(0) > np.where(finite, x, np.inf).min(0)
        keep &= np.asarray(roles) >= 0
        partial = sample_training_role_hints(np.asarray(roles)[keep], rng, prob=prob, noisy_fraction=noisy_fraction)
        if partial is None:
            return None
        full = np.zeros((len(roles), 2), dtype=np.float32)
        full[keep] = partial
        return full
    if prob <= 0.0 or len(roles) == 0 or float(rng.random()) >= prob:
        return None
    p = len(roles)
    hints = np.zeros((p, 2), dtype=np.float32)

    true_conf = np.flatnonzero((roles == 3) | (roles == 5))
    true_mod = np.flatnonzero((roles == 4) | (roles == 5))
    keep_rate = float(rng.uniform(0.25, 0.85))

    if len(true_conf) > 0:
        k_c = max(1, int(round(keep_rate * len(true_conf))))
        chosen = rng.choice(true_conf, size=min(k_c, len(true_conf)), replace=False)
        hints[chosen, 0] = 1.0
    if len(true_mod) > 0:
        k_m = max(1, int(round(keep_rate * len(true_mod))))
        chosen = rng.choice(true_mod, size=min(k_m, len(true_mod)), replace=False)
        hints[chosen, 1] = 1.0

    # Inject misspecified clinical hints (noise, pure instruments, or role-swapped columns)
    # so the model learns to exploit helpful hints without blindly trusting bad ones.
    if float(rng.random()) < noisy_fraction:
        distractor_conf = np.flatnonzero(~np.isin(roles, [3, 5]))
        if len(distractor_conf) > 0:
            n_fp = int(rng.integers(1, min(4, len(distractor_conf)) + 1))
            hints[rng.choice(distractor_conf, size=n_fp, replace=False), 0] = 1.0
        distractor_mod = np.flatnonzero((roles == 0) | (roles == 1) | (roles == 2) | (roles == 3))
        if len(distractor_mod) > 0:
            n_fp = int(rng.integers(1, min(3, len(distractor_mod)) + 1))
            hints[rng.choice(distractor_mod, size=n_fp, replace=False), 1] = 1.0

    return hints if float(hints.sum()) > 0.0 else None


def format_prediction_columns(
    outcome_type: str,
    mu0: np.ndarray,
    mu1: np.ndarray,
    mu0_sd: np.ndarray,
    mu1_sd: np.ndarray,
    prop: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return outcome-appropriate float32 prediction columns for Parquet export."""
    otype = normalize_outcome_type(outcome_type)
    m0 = np.asarray(mu0, dtype=np.float32)
    m1 = np.asarray(mu1, dtype=np.float32)
    diff = (m1 - m0).astype(np.float32)
    s0 = np.asarray(mu0_sd, dtype=np.float32)
    s1 = np.asarray(mu1_sd, dtype=np.float32)
    pr = np.asarray(prop, dtype=np.float32)

    if otype == "binary":
        return {
            "risk_control": m0,
            "risk_treated": m1,
            "risk_difference": diff,
            "risk_control_sd": s0,
            "risk_treated_sd": s1,
            "propensity_score": pr,
        }
    if otype == "rmst":
        return {
            "rmst_control_days": m0,
            "rmst_treated_days": m1,
            "rmst_difference_days": diff,
            "rmst_control_sd_days": s0,
            "rmst_treated_sd_days": s1,
            "propensity_score": pr,
        }
    if otype == "continuous":
        return {
            "outcome_control": m0,
            "outcome_treated": m1,
            "treatment_effect": diff,
            "outcome_control_sd": s0,
            "outcome_treated_sd": s1,
            "propensity_score": pr,
        }
    return {
        "log_hazard_control": m0,
        "log_hazard_treated": m1,
        "log_hazard_ratio": diff,
        "hazard_ratio": np.exp(np.clip(diff.astype(np.float64), -20.0, 20.0)).astype(np.float32),
        "log_hazard_control_sd": s0,
        "log_hazard_treated_sd": s1,
        "propensity_score": pr,
    }


def rmst_working_time(treatment, time, event, *, pooled: bool = False):
    """Context feature on [0,1] for initial screening and arm baseline centering.

    Uses Kaplan–Meier conditional remaining area for early censors. With ``pooled=True``,
    the first univariate screen uses a common curve without passing in the treatment.
    Pooled imputation can still be biased under differential follow-up.
    Tied failures precede censoring. Carry the last survival step through 1.
    """
    if event is None:
        raise ValueError("RMST requires event indicators")
    work = time.clone()
    masks = [torch.ones_like(treatment, dtype=torch.bool)] if pooled else [treatment == 0, treatment == 1]
    for mask in masks:
        u = time[mask].double()
        if not len(u):
            continue
        d = event[mask].double()
        times, inv, count = torch.unique(u, sorted=True, return_inverse=True, return_counts=True)
        deaths = torch.zeros_like(times).scatter_add_(0, inv, d)
        risk = len(u) - count.cumsum(0) + count
        s = (1. - deaths / risk).cumprod(0)
        area = s * torch.diff(times, append=times.new_ones(1))
        tail = area.flip(0).cumsum(0).flip(0)
        imputed = u + (tail / s.clamp_min(1e-15))[inv]
        work[mask] = torch.where(d.bool(), u, imputed.clamp(max=1.)).to(work.dtype)
    return work


def rmst_conditional_working_time(
    treatment: torch.Tensor,
    time: torch.Tensor,
    event: torch.Tensor,
    eta: torch.Tensor,
    *,
    n_grid: int = 64,
) -> torch.Tensor:
    """Covariate-adjusted, arm-stratified Cox/Breslow conditional remaining RMST on ``[0, 1]``.

    For uncensored or horizon-reaching patients (``event == 1`` or ``time >= 1``), the restricted
    survival time ``min(T, 1)`` is observed exactly as ``time``. For early-censored patients
    (``event == 0`` and ``time < 1``) in arm ``a``, computes the conditional remaining RMST

        U_i + int_{U_i}^1 exp(-H_{0,a}(s) * exp(eta_i)) ds / exp(-H_{0,a}(U_i) * exp(eta_i))

    using estimated arm-specific Breslow baselines and working prognostic scores.
    This is a feature, not an unbiased censoring adjustment. A misspecified risk model
    or a lack of follow-up support can distort conditional residual life. Use the exact
    step integral through max(256, n_grid) rows per arm and midpoint quadrature
    for larger ones. Ties cannot change the integration rule at fixed arm size.
    """
    if int(n_grid) < 1:
        raise ValueError("n_grid must be positive")
    if event is None:
        raise ValueError("RMST requires event indicators")
    dev = time.device
    t64 = time.to(dtype=torch.float64).clamp(min=1e-12, max=1.0)
    ev64 = event.to(device=dev, dtype=torch.float64)
    eta64 = eta.to(device=dev, dtype=torch.float64).clamp(-6.0, 6.0)
    work = t64.clone()

    mid = (torch.arange(n_grid, device=dev, dtype=torch.float64) + 0.5) / n_grid

    for arm in (0, 1):
        mask = treatment == arm
        if not bool(mask.any().item()):
            continue
        u_a = t64[mask]
        d_a = ev64[mask]
        eta_a = eta64[mask]
        early_cens = (d_a < 0.5) & (u_a < 1.0)
        if not bool(early_cens.any().item()):
            continue
        if float(d_a.sum().item()) <= 0.0:
            work[mask] = torch.where(early_cens, torch.ones_like(u_a), u_a)
            continue

        order = torch.argsort(u_a, stable=True)
        u_s = u_a[order]
        d_s = d_a[order]
        eta_s = eta_a[order]
        shift = eta_s.max()
        exp_s = torch.exp((eta_s - shift).clamp(-50.0, 50.0))

        uniq_t, inv = torch.unique_consecutive(u_s, return_inverse=True)
        n_uniq = int(uniq_t.shape[0])
        d_g = torch.zeros(n_uniq, dtype=torch.float64, device=dev).scatter_add_(0, inv, d_s)
        w_g = torch.zeros(n_uniq, dtype=torch.float64, device=dev).scatter_add_(0, inv, exp_s)
        risk_g = torch.flip(torch.cumsum(torch.flip(w_g, [0]), dim=0), [0])
        H_g = torch.cumsum((d_g / risk_g) * torch.exp(-shift), dim=0)

        # Evaluate S(s | T > u) directly. Taking a ratio of marginal survival
        # probabilities can turn late censors into failures when S(u) underflows.
        u = u_a[early_cens, None]
        w = torch.exp(eta_a[early_cens, None])
        H_u = H_g[torch.searchsorted(uniq_t, u[:, 0].contiguous())][:, None]
        # Use the original arm size (fixed across stratified bootstrap
        # samples). Resampling changes the number of distinct event times.
        if len(u_a) <= max(n_grid, 256):
            right = torch.cat((uniq_t, uniq_t.new_ones(1)))
            left = torch.cat((uniq_t.new_zeros(1), uniq_t))
            width = (right - torch.maximum(u, left)).clamp_min(0.)
            H = torch.cat((H_g.new_zeros(1), H_g))
        else:
            # Each midpoint falls strictly after u and before the horizon.
            grid = u + (1. - u) * mid
            idx = torch.searchsorted(uniq_t, grid, right=True) - 1
            H = H_g[idx.clamp_min(0)]
            width = (1. - u) / n_grid
        rem = (width * torch.exp(-w * (H - H_u).clamp_min(0.))).sum(dim=1)
        u_a[early_cens] = (u[:, 0] + rem).clamp(max=1.)
        work[mask] = u_a

    return work.to(dtype=time.dtype)


def rmst_support_summary(
    treatment: torch.Tensor,
    time: torch.Tensor,
    event: torch.Tensor,
) -> torch.Tensor:
    """Return 4-d study-level censoring/support summary ``[cens0, cens1, at_risk0, at_risk1]``."""
    t_f = time.float()
    ev_f = event.float()
    vals = []
    for arm in (0, 1):
        mask = treatment == arm
        if bool(mask.any().item()):
            u_a = t_f[mask]
            d_a = ev_f[mask]
            cens_a = ((d_a < 0.5) & (u_a < 1.0)).float().mean()
            risk_a = (u_a >= 1.0).float().mean()
        else:
            cens_a = t_f.new_zeros(())
            risk_a = t_f.new_zeros(())
        vals.append((cens_a, risk_a))
    return torch.stack([vals[0][0], vals[1][0], vals[0][1], vals[1][1]])


def normalize_rmst_followup(time, event, horizon):
    """Convert days to model fractions, administratively censoring at the specified horizon."""
    from causal_programs.rmst import horizon_days

    h = horizon_days(horizon)
    u = np.asarray(time, dtype=np.float64)
    d = np.asarray(event, dtype=np.float64)
    if u.shape != d.shape or not np.isfinite(u).all() or not (u > 0).all() or not np.isin(d, [0, 1]).all():
        raise ValueError("RMST requires aligned positive follow-up days and binary event indicators")
    from causal_programs.rmst import followup_fraction
    frac = followup_fraction(u, d, h)
    return frac, (d * (u <= h)).astype(np.float32)
