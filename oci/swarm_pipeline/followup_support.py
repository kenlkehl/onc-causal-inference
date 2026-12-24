"""Conditional withdrawal-timing screen for RMST follow-up.

The subgroup learner sees only coarse status at each fixed landmark. Conditional
on those statuses, test the still-unseen times of the withdrawals in one selected
subgroup per arm and landmark. A rejection is evidence against a smooth reference
hazard. It cannot establish a structural zero in follow-up probability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import ksone

from .observed_variation import observed_variation
from .phrase_factors import fit_sentence_factors, sentence_set
from .round3_components import effective_supported_horizon, km_censor_survival_at
from .schema import FactualStudy

# Cover the interior of [0, H] at the existing 32-bin RMST resolution.
_LANDMARKS = tuple(i / 32 for i in range(1, 32))
_MULTIPLICITY = 2 * len(_LANDMARKS)
_ALPHA = 0.05
# Retain the existing V3.5 absolute support, near-exhaustion and impact scales.
_MIN_COUNT = 12
_G_FLOOR = 0.08
_MIN_IMPACT = 0.015


@dataclass
class FollowupScreen:
    diagnostics: dict[str, Any]
    warning: np.ndarray
    hits: list[tuple[dict[str, Any], np.ndarray]] = field(default_factory=list)


@dataclass
class _Fold:
    train: np.ndarray
    valid: np.ndarray
    x_train: np.ndarray
    x_valid: np.ndarray
    x_query: np.ndarray
    n_factors: int
    missing_groups: tuple[tuple[np.ndarray, np.ndarray], ...]


def _missing_groups(missing: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Group queries with identical missing axes once for all landmarks."""
    patterns, inverse = np.unique(missing, axis=0, return_inverse=True)
    return tuple(
        (mask, np.flatnonzero(inverse == j))
        for j, mask in enumerate(patterns)
        if mask.any()
    )


def _structured(x: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Training location and scale. Preserve missingness distinct from zero."""
    obs = np.isfinite(x)
    present = obs[train]
    count = present.sum(axis=0)
    mean = np.where(present, x[train], 0.0).sum(axis=0) / np.maximum(count, 1)
    centered = np.where(obs, x - mean, 0.0)
    centered = centered[:, observed_variation(x[train])]
    missing = (count > 0) & (count < len(train))
    if np.any(missing):
        centered = np.column_stack(
            (centered, obs[:, missing] - count[missing] / len(train))
        )
    scale = np.sqrt(np.mean(np.square(centered[train]), axis=0))
    varying = np.isfinite(scale) & (scale > 0)
    result: np.ndarray = np.clip(centered[:, varying] / scale[varying], -5.0, 5.0)
    return result


def _make_folds(study: FactualStudy, folds: np.ndarray) -> list[_Fold]:
    n, m = study.n_ctx, study.n_q
    x = (
        np.concatenate((study.X_manual_ctx, study.X_manual_q), dtype=np.float64)
        if study.X_manual_ctx is not None
        else np.zeros((n + m, 0))
    )
    ctx = [sentence_set(h) for h in (study.histories_ctx or ())]
    query = [sentence_set(h) for h in (study.histories_q or ())]
    result = []
    for k in np.unique(folds):
        train = np.flatnonzero(folds != k)
        valid = np.flatnonzero(folds == k)
        z = _structured(x, train)
        zt, zv, zq = z[train], z[valid], z[n:]
        missing_groups: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
        p = 0
        if ctx:
            ft, fe, _, known = fit_sentence_factors(
                [ctx[i] for i in train],
                [ctx[i] for i in valid] + query,
                return_known=True,
                axis_known=True,
            )
            p = ft.shape[1]
            if p:
                zt = np.column_stack((zt, ft))
                zv = np.column_stack((zv, fe[: len(valid)]))
                # Presence of a different topic cannot establish a value on
                # this axis. Exclude centered placeholders only for queries.
                missing = ~known[len(valid) :]
                zq = np.column_stack((zq, np.where(missing, 0.0, fe[len(valid) :])))
                missing_groups = _missing_groups(missing)
        result.append(_Fold(train, valid, zt, zv, zq, p, missing_groups))
    return result


class _Nonconvergence(RuntimeError):
    """A failed candidate must not contribute a partial out-of-fold score."""


def _ridge(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unit L2 penalty on standardized predictors. Unpenalized intercept."""
    b0: np.ndarray = np.zeros(x.shape[1] + 1)
    total = int(y.sum())
    b0[0] = np.log((total + 0.5) / (len(y) - total + 0.5))
    if total == 0 or total == len(y) or not x.shape[1]:
        return b0

    def loss(b):
        v = x @ b[1:] + b[0]
        value = (np.logaddexp(0.0, v) - y * v).sum() + 0.5 * (b[1:] @ b[1:])
        residual = expit(v) - y
        return value, np.r_[residual.sum(), x.T @ residual + b[1:]]

    fit = minimize(loss, b0, method="L-BFGS-B", jac=True, options={"ftol": 1e-11})
    if not fit.success or not np.isfinite(fit.x).all():
        raise _Nonconvergence("Follow-up subgroup regression failed to converge")
    beta: np.ndarray = fit.x
    return beta


def _scores(
    data: list[_Fold],
    withdrawn: np.ndarray,
    observed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Learn from coarse status only. Deaths are neither class.

    Keep the observed query contributions fixed. Bracket the sum over missing
    text axes by its empirical range on that fold's training rows, including
    zero. The resulting scores measure sensitivity to the missing topics.
    """
    p = np.zeros(len(withdrawn))
    lower = np.zeros(len(data[0].x_query))
    upper = np.zeros_like(lower)
    eligible = withdrawn | observed
    for f in data:
        tr = eligible[f.train]
        b = _ridge(f.x_train[tr], withdrawn[f.train[tr]])
        p[f.valid] = expit(f.x_valid @ b[1:] + b[0])
        # Fixed summation order makes the singleton and batched query equal.
        q = np.einsum("ij,j->i", f.x_query, b[1:], optimize=False) + b[0]
        lo, hi = q.copy(), q.copy()
        for missing, rows in f.missing_groups:
            contributions = f.x_train[:, -f.n_factors :] @ (b[-f.n_factors :] * missing)
            lo[rows] += min(0.0, float(contributions.min()))
            hi[rows] += max(0.0, float(contributions.max()))
        lower += expit(lo) / len(data)
        upper += expit(hi) / len(data)
    # Avoid splitting ties on round-off in the fitted linear predictors.
    return p.round(10), lower.round(10), upper.round(10)


def _core(
    p: np.ndarray,
    withdrawn: np.ndarray,
    observed: np.ndarray,
) -> float | None:
    """Largest majority-withdrawal score prefix with near-exhaustion.

    Use only coarse status and context scores. Include tied scores together.
    The risk fraction here selects a candidate. Reverse KM is checked separately.
    """
    idx = np.flatnonzero((withdrawn | observed) & (p >= 0.5))
    if len(idx) < _MIN_COUNT:
        return None
    idx = idx[np.argsort(-p[idx])]
    n = np.arange(1, len(idx) + 1)
    remaining = np.cumsum(observed[idx])
    end = np.r_[np.diff(p[idx]) != 0, True]
    ok = (
        end
        & ((n - remaining) >= _MIN_COUNT)
        & (remaining <= np.maximum(1, 0.05 * n))
        & (remaining <= _G_FLOOR * n)
    )
    return float(p[idx[ok][-1]]) if ok.any() else None


def _timing_p(times: np.ndarray, landmark: float) -> float:
    """One-sided KS reference for excess *late* withdrawals.

    Given the baseline and arm, suppose the observed withdrawal intensity
    lambda(t)/t^3 is nonincreasing. Then its subdensity divided by t^3 is too,
    since it includes the probability of still being at risk. Conditional on
    withdrawal by v, (T/v)^4 is stochastically no larger than Uniform(0, 1).
    With independent patients and exact continuous recording, uniform draws
    upper-bound the KS tail even for different patient-specific hazards.
    """
    if not len(times):
        return 1.0
    z = np.sort(times / landmark) ** 4
    d = float(np.max(z - np.arange(len(z)) / len(z)))
    return float(ksone.sf(d, len(z)))


def screen_followup_support(
    study: FactualStudy,
    a: np.ndarray,
    t_norm: np.ndarray,
    event: np.ndarray,
    *,
    folds: np.ndarray,
) -> FollowupScreen:
    """Supplement the standard V3.5 checks. Use only validated RMST inputs."""
    h = float(study.rmst_horizon)
    t = np.clip(t_norm, 0.0, 1.0)
    t[t >= 1.0 - 1e-12] = 1.0
    censored = (event == 0) & (t < 1.0)
    warning = np.zeros(study.n_q, dtype=bool)
    definite = np.zeros_like(warning)
    diag: dict[str, Any] = {
        "active": False,
        "fallback_reason": None,
        "n_landmarks": len(_LANDMARKS),
        "n_arm_landmarks_fitted": 0,
        "n_solver_failures": 0,
        "n_timing_tests": 0,
        "family_size": _MULTIPLICITY,
        "alpha": _ALPHA,
        "calibration": "continuous_independent_timing_smooth_shape_4_reference",
        "withdrawal_ties": len(np.unique(t[censored])) < int(censored.sum()),
        "query_ambiguous": warning.tolist(),
        "n_warning_queries": 0,
        "n_warning_landmarks": 0,
        "n_hits": 0,
        "best_by_arm": {"arm0": None, "arm1": None},
        "strongest_warning_by_arm": {"arm0": None, "arm1": None},
    }
    result = FollowupScreen(diag, warning)
    if censored.sum() < _MIN_COUNT:
        diag["fallback_reason"] = "too_few_withdrawals"
        return result
    data = _make_folds(study, folds)
    diag["phrase_axes_per_fold"] = [f.n_factors for f in data]
    if not any(f.x_train.shape[1] for f in data):
        diag["fallback_reason"] = "no_varying_manual_or_phrase_features"
        return result
    unfamiliar = np.zeros_like(warning)
    partial = np.zeros_like(warning)
    for f in data:
        for missing, rows in f.missing_groups:
            if missing.all():
                unfamiliar[rows] = True
            else:
                partial[rows] = True
    diag["n_queries_unfamiliar_any_fold"] = int(unfamiliar.sum())
    diag["n_queries_partial_axes_any_fold"] = int(partial.sum())

    for arm in (0, 1):
        ma = a == arm
        n_arm = int(ma.sum())
        strongest = None
        for fraction in _LANDMARKS:
            # Treat numerical ties at the boundary consistently. No grouping by
            # *other* subjects' precise times before the conditional timing test.
            v = fraction + 1e-12
            withdrawn = ma & (t <= v) & censored
            observed = ma & (t > v)
            if min(withdrawn.sum(), observed.sum()) < _MIN_COUNT:
                continue
            try:
                p, lower, upper = _scores(data, withdrawn, observed)
            except _Nonconvergence:
                diag["n_solver_failures"] += 1
                continue
            diag["n_arm_landmarks_fitted"] += 1
            cut = _core(p, withdrawn, observed)
            if cut is None:
                continue
            group = p >= cut
            cell = group & ma
            p_adj = min(1.0, _MULTIPLICITY * _timing_p(t[group & withdrawn], v))
            diag["n_timing_tests"] += 1
            g = km_censor_survival_at(t[cell], event[cell], fraction)
            width = float(np.mean(censored[cell] * (1.0 - t[cell])))
            mass = float(group.mean())
            summary = {
                "arm": arm,
                "landmark_fraction": fraction,
                "score_cut": cut,
                "adjusted_timing_p": p_adj,
                "n_withdrawn_by_landmark": int(np.sum(withdrawn & group)),
                "n_at_risk_after_landmark": int(np.sum(observed & group)),
                "censor_survival_at_landmark": g,
                "target_impact_fraction": mass * width,
            }
            best = diag["best_by_arm"][f"arm{arm}"]
            if best is None or p_adj < best["adjusted_timing_p"]:
                diag["best_by_arm"][f"arm{arm}"] = summary
            if p_adj >= _ALPHA or g >= _G_FLOOR or mass * width < _MIN_IMPACT:
                continue
            diag["n_warning_landmarks"] += 1
            warning |= upper >= cut
            definite |= lower >= cut

            # Do not keep searching other overlapping landmarks for a smaller
            # set of survivors. Choose the strongest timing evidence per arm,
            # with the first (earliest) landmark breaking an exact tie.
            if strongest is None or p_adj < strongest[0]["adjusted_timing_p"]:
                strongest = summary, group, p, withdrawn, observed

        if strongest is None:
            continue
        summary, group, p, withdrawn, observed = strongest
        cell = group & ma
        # Corroborate the loss in the higher-risk half, away from the score
        # boundary. One person cannot supply an empirical tail variance. A
        # single observed post-landmark restricted outcome vetoes withholding.
        # This is an empirical precaution, not a second calibrated test.
        interior_cut = float(np.median(p[group & (withdrawn | observed)]))
        interior = cell & (p >= interior_cut)
        remaining = interior & observed
        resolved = remaining & ((event == 1) | (t == 1.0))
        g_end = km_censor_survival_at(t[interior], event[interior], 1.0)
        withhold = bool(remaining.sum() <= 1 and not resolved.any() and g_end == 0.0)
        corroboration = {
            **summary,
            "interior_score_cut": interior_cut,
            "interior_n_withdrawn_by_landmark": int((interior & withdrawn).sum()),
            "interior_n_at_risk_after_landmark": int(remaining.sum()),
            "interior_n_resolved_after_landmark": int(resolved.sum()),
            "interior_censor_survival_h_minus": g_end,
            "withhold": withhold,
        }
        diag["strongest_warning_by_arm"][f"arm{arm}"] = corroboration
        if not withhold:
            continue

        # The raw bounded-outcome width is a materiality diagnostic. Never
        # substitute these score-defined groups into identification bounds.
        rest = ma & ~group
        effective = effective_supported_horizon(
            t[cell],
            event[cell],
            horizon=h,
            g_thr=_G_FLOOR,
        )
        arm_share = float(cell.sum() / n_arm)
        mass = float(group.mean())
        width = float(np.mean(censored[cell] * (1.0 - t[cell])))
        hit = {
            **corroboration,
            "source": "oof_followup_support",
            "trigger": "withdrawal_timing_and_near_exhaustion",
            "n_leaf_oof": int(cell.sum()),
            "n_pop_stratum": int(group.sum()),
            "n_event_free_oof": int((cell & (censored | (t == 1.0))).sum()),
            "n_cens_oof": int((cell & censored).sum()),
            "n_at_risk_h_oof": int((cell & (t == 1.0)).sum()),
            "g_km_h_minus_oof": km_censor_survival_at(t[cell], event[cell], 1.0),
            "g_km_h_minus_rest": km_censor_survival_at(t[rest], event[rest], 1.0),
            "t_max_supported": h * float(t[cell].max()),
            "t_cens_max_supported": effective,
            "t_supported_eff": effective,
            "unidentified_rmst_width": h * width,
            "unidentified_pop_rmst_impact": h * mass * width,
            "unidentified_arm_rmst_impact": h * arm_share * width,
            "pop_weight": mass,
            "arm_share": arm_share,
            "arm_joint_mass": float(cell.mean()),
        }
        result.hits.append((hit, group))

    diag["active"] = diag["n_arm_landmarks_fitted"] > 0
    if diag["n_solver_failures"]:
        diag["fallback_reason"] = "skipped_nonconverged_arm_landmarks"
    elif not diag["active"]:
        diag["fallback_reason"] = "no_eligible_arm_landmarks"
    diag["query_ambiguous"] = (warning & ~definite).tolist()
    diag["n_warning_queries"] = int(warning.sum())
    diag["n_hits"] = len(result.hits)
    return result
