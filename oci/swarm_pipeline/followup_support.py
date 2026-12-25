"""Conditional withdrawal-timing screen for RMST follow-up.

The subgroup learner sees only coarse status at each fixed landmark. For
continuous times, test the timing conditional on that status. For tied
withdrawals, test for excess losses during a fixed visit interval in held-out
patients. Neither test establishes a structural zero in follow-up probability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import hypergeom, ksone

from .encounter_features import ENCOUNTER_MODES, EncounterMode, fit_encounter_features
from .observed_variation import observed_variation
from .phrase_factors import fit_sentence_factors, sentence_set
from .round3_components import effective_supported_horizon, km_censor_survival_at
from .schema import FactualStudy, PatientHistory

# Cover the interior of [0, H] at the existing 32-bin RMST resolution.
_LANDMARKS = tuple(i / 32 for i in range(1, 32))
_MULTIPLICITY = 2 * len(_LANDMARKS)
# Two grid steps cover one full bin before a visit falling between landmarks.
_VISIT_WINDOW = 2 / 32
_MAX_LEVELS = 8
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
    oof_masks: dict[int, np.ndarray] = field(default_factory=dict)
    fold_partitions: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = field(default_factory=dict)


@dataclass
class _Fold:
    train: np.ndarray
    valid: np.ndarray
    x_train: np.ndarray
    x_valid: np.ndarray
    x_query: np.ndarray
    n_factors: int
    missing_groups: tuple[tuple[np.ndarray, np.ndarray], ...]
    unknown_manual: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
    enc_start: int = 0
    n_encounters: int = 0
    unknown_encounters: tuple[tuple[np.ndarray, np.ndarray], ...] = ()


def _missing_groups(missing: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Group queries with identical missing axes once for all landmarks."""
    if not missing.any():
        return ()
    patterns, inverse = np.unique(missing, axis=0, return_inverse=True)
    return tuple(
        (mask, np.flatnonzero(inverse == j))
        for j, mask in enumerate(patterns)
        if mask.any()
    )


def _feed_state(history: PatientHistory) -> str:
    if history.encounters is None:
        return "missing"
    return "populated" if history.encounters else "empty"


def _match_levels(col: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Match finite categorical levels with exact-first isolated float tolerance."""
    codes = np.full(len(col), -1, dtype=np.int8)
    for i, val in enumerate(levels):
        codes[col == val] = i
    if col.dtype.kind != "f":
        return codes
    eps = np.finfo(col.dtype).eps
    tol = 4.0 * eps
    near_codes = np.full(len(col), -1, dtype=np.int8)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        nz = np.abs(levels[levels != 0])
        zero_sep = nz.min() if nz.size else col.dtype.type(0.0)
        zero_tol = (
            min(col.dtype.type(tol) * zero_sep, col.dtype.type(1e-12))
            if zero_sep > 0
            else col.dtype.type(0.0)
        )
        for i, val in enumerate(levels):
            delta = np.abs(col - val)
            if val != 0:
                near = (delta <= tol * np.abs(val)) & (delta < 0.5)
            elif zero_tol > 0:
                near = (delta <= zero_tol) & (delta < col.dtype.type(0.5) * zero_sep)
            else:
                near = None
            if near is not None:
                near_codes[near] = np.where(near_codes[near] == -1, i, -2)
    fill = (codes < 0) & (near_codes >= 0)
    codes[fill] = near_codes[fill]
    return codes


def _structured(x: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Return the training-fitted manual predictors."""
    return _manual_design(x, train)[0]


def _manual_design(x: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit numeric scales, discrete levels and missing indicators on training rows.

    Use a symmetric ridge penalty on all indicators of a repeated, low-cardinality
    column. A single contrast suffices for two levels. A new level has no fitted
    effect, so return a mask for query sensitivity as well as the neutral code.
    """
    obs = np.isfinite(x)
    present = obs[train]
    count = present.sum(axis=0)
    blocks = []
    unknown = []
    for j in np.flatnonzero(observed_variation(x[train])):
        col = x[:, j]
        fitted = col[train[present[:, j]]]
        levels, first = np.unique(fitted, return_index=True)
        if len(levels) <= _MAX_LEVELS and len(levels) < len(fitted):
            levels = levels[np.argsort(first)]
            codes = _match_levels(col, levels)
            seen = codes >= 0
            start = 1 if len(levels) == 2 else 0
            values = codes[:, None] == np.arange(start, len(levels), dtype=np.int8)
            mean = values[train].sum(axis=0) / len(fitted)
            block = np.where(seen[:, None], values - mean, 0.0)
        else:
            seen = obs[:, j]
            block = np.where(seen, col - fitted.mean(), 0.0)[:, None]
        # Missingness observed during training has its own fitted indicator.
        unseen = ~seen & (obs[:, j] | (count[j] == len(train)))
        blocks.append(block)
        unknown.append(np.broadcast_to(unseen[:, None], block.shape))
    missing = (count > 0) & (count < len(train))
    if np.any(missing):
        blocks.append(obs[:, missing] - count[missing] / len(train))
        unknown.append(np.zeros_like(blocks[-1], dtype=bool))
    if not blocks:
        return np.zeros((len(x), 0)), np.zeros((len(x), 0), dtype=bool)
    centered = np.column_stack(blocks)
    scale = np.sqrt(np.mean(np.square(centered[train]), axis=0))
    varying = np.isfinite(scale) & (scale > 0)
    # Stable summation order for the optimizer, even under column permutations.
    order = sorted(np.flatnonzero(varying), key=lambda j: centered[train, j].tobytes())
    result: np.ndarray = np.clip(centered[:, order] / scale[order], -5.0, 5.0)
    return result, np.column_stack(unknown)[:, order]


def _make_folds(
    study: FactualStudy,
    folds: np.ndarray,
    *,
    encounter_mode: EncounterMode = "off",
    encounter_rich: bool = False,
) -> list[_Fold]:
    if not isinstance(encounter_mode, str) or encounter_mode not in ENCOUNTER_MODES:
        raise ValueError(f"Unknown encounter_mode {encounter_mode!r}")
    if not isinstance(encounter_rich, bool):
        raise ValueError(f"encounter_rich must be a bool, got {encounter_rich!r}")
    n, m = study.n_ctx, study.n_q
    x = (
        np.concatenate((study.X_manual_ctx, study.X_manual_q), dtype=np.float64)
        if study.X_manual_ctx is not None
        else np.zeros((n + m, 0))
    )
    ctx = [sentence_set(h) for h in (study.histories_ctx or ())]
    query = [sentence_set(h) for h in (study.histories_q or ())]
    use_enc = encounter_mode != "off" and bool(study.histories_ctx)
    raw_ctx = tuple(study.histories_ctx) if use_enc and study.histories_ctx is not None else ()
    raw_q = (
        tuple(study.histories_q)
        if use_enc and study.histories_q is not None
        else ((PatientHistory(),) * m if use_enc else ())
    )
    result = []
    for k in np.unique(folds):
        train = np.flatnonzero(folds != k)
        valid = np.flatnonzero(folds == k)
        z, unknown = _manual_design(x, train)
        zt, zv, zq = z[train], z[valid], z[n:]
        enc_start = zt.shape[1]
        n_enc = 0
        unknown_encounters: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
        if use_enc:
            train_h = [raw_ctx[i] for i in train]
            enc_map = (
                fit_encounter_features(train_h, mode=encounter_mode, rich=True)
                if encounter_rich
                else fit_encounter_features(train_h, mode=encounter_mode)
            )
            n_enc = len(enc_map.names)
            if n_enc:
                et = enc_map.transform(train_h)
                ev_feat = enc_map.transform([raw_ctx[i] for i in valid])
                eq = enc_map.transform(raw_q)
                train_raw = enc_map.support_values(train_h)
                train_states_arr = [_feed_state(h) for h in train_h]
                state_has_nan: dict[str, np.ndarray] = {}
                for st in ("missing", "empty", "populated"):
                    idx_st = [idx for idx, s_val in enumerate(train_states_arr) if s_val == st]
                    if idx_st:
                        state_has_nan[st] = np.isnan(train_raw[idx_st]).any(axis=0)
                q_raw = enc_map.support_values(raw_q)
                enc_unknown = np.zeros(q_raw.shape, dtype=bool)
                for qi, hq in enumerate(raw_q):
                    st = _feed_state(hq)
                    if st not in state_has_nan:
                        enc_unknown[qi, :] = True
                    else:
                        enc_unknown[qi, :] = np.isnan(q_raw[qi]) & (~state_has_nan[st])
                eq = np.where(enc_unknown, 0.0, eq)
                zt = np.column_stack((zt, et))
                zv = np.column_stack((zv, ev_feat))
                zq = np.column_stack((zq, eq))
                unknown_encounters = _missing_groups(enc_unknown)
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
        result.append(
            _Fold(
                train,
                valid,
                zt,
                zv,
                zq,
                p,
                missing_groups,
                _missing_groups(unknown[n:]),
                enc_start,
                n_enc,
                unknown_encounters,
            )
        )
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

    Keep observed query contributions fixed. Bracket the sum over unknown
    manual axes and the sum over missing text axes separately by their training
    ranges, including zero. These are sensitivity calculations.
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
        for missing, rows in f.unknown_manual:
            d = len(missing)
            contributions = f.x_train[:, :d] @ (b[1 : d + 1] * missing)
            lo[rows] += min(0.0, float(contributions.min()))
            hi[rows] += max(0.0, float(contributions.max()))
        for missing, rows in f.unknown_encounters:
            s = f.enc_start
            e = s + f.n_encounters
            contributions = f.x_train[:, s:e] @ (b[1 + s : 1 + e] * missing)
            lo[rows] += min(0.0, float(contributions.min()))
            hi[rows] += max(0.0, float(contributions.max()))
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


def _oof_group_for_hit(
    data: list[_Fold],
    folds: np.ndarray,
    p: np.ndarray,
    withdrawn: np.ndarray,
    observed: np.ndarray,
) -> tuple[np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Strictly fold-local partition U_a^{(k)} for P0-09 (ZERO validation contamination!).

    For each outer fold k, fits ONE linear score model b_k and score cut cut_k strictly
    inside f.train (using an inner 3-fold OOF score inside f.train), then applies that
    EXACT SAME rule (b_k, cut_k) to BOTH f.train and f.valid.
    """
    n_tot = len(withdrawn)
    group_oof = np.zeros(n_tot, dtype=bool)
    fold_parts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    eligible = withdrawn | observed
    for f in data:
        k_id = int(folds[f.valid[0]])
        n_tr = len(f.train)
        w_tr = withdrawn[f.train]
        o_tr = observed[f.train]
        elig_tr = eligible[f.train]
        p_in = np.full(n_tr, 0.5, dtype=np.float64)
        in_fold = np.zeros(n_tr, dtype=np.int64)
        for lbl_mask in (w_tr, o_tr, ~elig_tr):
            idx_l = np.flatnonzero(lbl_mask)
            if idx_l.size > 0:
                ord_l = sorted(
                    idx_l.tolist(),
                    key=lambda r: f.x_train[r].round(8).tobytes() if f.x_train.shape[1] else b"",
                )
                for pos, r in enumerate(ord_l):
                    in_fold[r] = pos % 3
        inner_ok = True
        for k_in in range(3):
            tr_i = (in_fold != k_in) & elig_tr
            va_i = in_fold == k_in
            if not np.any(va_i):
                continue
            if int(np.sum(tr_i)) < 4:
                inner_ok = False
                break
            try:
                b_in = _ridge(f.x_train[tr_i], w_tr[tr_i])
                p_in[va_i] = expit(f.x_train[va_i] @ b_in[1:] + b_in[0]).round(10)
            except _Nonconvergence:
                inner_ok = False
                break
        cut_k = _core(p_in, w_tr, o_tr) if inner_ok else None
        if cut_k is None:
            # P0-09 conservative fallback: undetected on training fold -> empty so bounds demote S_a -> empty
            u_tr_k = np.zeros(n_tr, dtype=bool)
            u_va_k = np.zeros(len(f.valid), dtype=bool)
        else:
            try:
                b_full = _ridge(f.x_train[elig_tr], w_tr[elig_tr])
                p_tr_rule = expit(f.x_train @ b_full[1:] + b_full[0]).round(10)
                u_tr_k = p_tr_rule >= float(cut_k)
                u_va_k = p[f.valid] >= float(cut_k)
            except _Nonconvergence:
                u_tr_k = np.zeros(n_tr, dtype=bool)
                u_va_k = np.zeros(len(f.valid), dtype=bool)
        group_oof[f.valid] = u_va_k
        fold_parts[k_id] = (u_tr_k, u_va_k)
    return group_oof, fold_parts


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
    ratios = np.sort(times / landmark)
    if np.any(np.diff(ratios) <= 1e-12):
        raise ValueError("The continuous timing reference requires untied times")
    z = ratios**4
    d = float(np.max(z - np.arange(len(z)) / len(z)))
    return float(ksone.sf(d, len(z)))


def _visit_p(
    data: list[_Fold],
    scores: np.ndarray,
    cut: float,
    new_losses: np.ndarray,
    observed: np.ndarray,
) -> tuple[float, list[float]]:
    """Test enrichment of withdrawals in a fixed interval, allowing visit ties.

    In a held-out fold, condition on training data, covariates and the set of
    patients either withdrawing in the interval or observed past its end.
    Under exchangeability of the two labels given their totals, the upper
    hypergeometric tail is exact for a fixed score prefix. The global cut can
    use validation labels, so pay for *every* eligible prefix in that fold.

    Require evidence in a strict majority of folds. For the r-th smallest
    adjusted p among K folds, P(p_(r) <= t) <= K t / r by Markov's inequality.
    This permits overlap of the training sets. Uninformative folds count as 1.
    """
    eligible = new_losses | observed
    tails = []
    for fold in data:
        rows = fold.valid[eligible[fold.valid]]
        s = scores[rows]
        n_cuts = len(np.unique(s[s >= 0.5]))
        inside = s >= cut
        losses = new_losses[rows]
        if not inside.any() or inside.all() or not losses.any() or losses.all():
            tails.append(1.0)
            continue
        p = hypergeom.sf(
            int((inside & losses).sum()) - 1,
            len(rows),
            int(losses.sum()),
            int(inside.sum()),
        )
        tails.append(min(1.0, n_cuts * float(p)))
    required = len(data) // 2 + 1
    return min(1.0, len(data) * sorted(tails)[required - 1] / required), tails


def screen_followup_support(
    study: FactualStudy,
    a: np.ndarray,
    t_norm: np.ndarray,
    event: np.ndarray,
    *,
    folds: np.ndarray,
    encounter_mode: EncounterMode = "off",
    encounter_rich: bool = False,
) -> FollowupScreen:
    """Supplement the standard V3.5 checks. Use only validated RMST inputs."""
    if not isinstance(encounter_mode, str) or encounter_mode not in ENCOUNTER_MODES:
        raise ValueError(f"Unknown encounter_mode {encounter_mode!r}")
    if not isinstance(encounter_rich, bool):
        raise ValueError(f"encounter_rich must be a bool, got {encounter_rich!r}")
    h = float(study.rmst_horizon)
    t = np.clip(t_norm, 0.0, 1.0)
    t[t >= 1.0 - 1e-12] = 1.0
    censored = (event == 0) & (t < 1.0)
    tied = bool(np.any(np.diff(np.sort(t[censored])) <= 1e-12))
    warning = np.zeros(study.n_q, dtype=bool)
    definite = np.zeros_like(warning)
    advisory = np.zeros_like(warning)
    diag: dict[str, Any] = {
        "active": False,
        "fallback_reason": None,
        "n_landmarks": len(_LANDMARKS),
        "n_arm_landmarks_fitted": 0,
        "n_solver_failures": 0,
        "n_timing_tests": 0,
        "family_size": _MULTIPLICITY,
        "alpha": _ALPHA,
        "calibration": (
            "held_out_visit_enrichment_exchangeable_labels"
            if tied
            else "continuous_independent_timing_smooth_shape_4_reference"
        ),
        "withdrawal_ties": tied,
        "query_ambiguous": warning.tolist(),
        "query_localized": warning.tolist(),
        "query_advisory": warning.tolist(),
        "n_advisory_queries": 0,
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
    data = _make_folds(
        study, folds, encounter_mode=encounter_mode, encounter_rich=encounter_rich
    )
    diag["phrase_axes_per_fold"] = [f.n_factors for f in data]
    if encounter_mode != "off":
        diag["encounter_mode"] = encounter_mode
        diag["encounter_features_per_fold"] = [f.n_encounters for f in data]
    if not any(f.x_train.shape[1] for f in data):
        diag["fallback_reason"] = "no_varying_manual_or_phrase_features"
        return result
    unfamiliar = np.zeros_like(warning)
    partial = np.zeros_like(warning)
    unfamiliar_manual = np.zeros_like(warning)
    unfamiliar_enc = np.zeros_like(warning)
    for f in data:
        for _, rows in f.unknown_manual:
            unfamiliar_manual[rows] = True
        for _, rows in f.unknown_encounters:
            unfamiliar_enc[rows] = True
        for missing, rows in f.missing_groups:
            if missing.all():
                unfamiliar[rows] = True
            else:
                partial[rows] = True
    diag["n_queries_unfamiliar_any_fold"] = int(unfamiliar.sum())
    diag["n_queries_partial_axes_any_fold"] = int(partial.sum())
    diag["n_queries_unknown_manual_any_fold"] = int(unfamiliar_manual.sum())
    if encounter_mode != "off":
        diag["n_queries_unknown_encounter_any_fold"] = int(unfamiliar_enc.sum())

    for arm in (0, 1):
        ma = a == arm
        n_arm = int(ma.sum())
        strongest = None
        for fraction in _LANDMARKS:
            # Keep precise withdrawal times out of the subgroup learner.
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
            mass = float(group.mean())
            evidence: dict[str, Any] = {}
            if tied:
                # With scheduled visits, a jump in the empirical CDF alone is
                # uninformative. Look for a local excess over same-arm peers.
                start = fraction - _VISIT_WINDOW
                recent = withdrawn if start <= 0 else withdrawn & (t > start + 1e-12)
                n_recent = int((recent & group).sum())
                impact = mass * float(np.mean(recent[cell] * (1.0 - t[cell])))
                raw, tails = _visit_p(data, p, cut, recent, observed)
                evidence = {
                    "timing_test": "held_out_visit_enrichment",
                    "visit_start_fraction": max(0.0, start),
                    "n_visit_withdrawals": n_recent,
                    "visit_impact_fraction": impact,
                    "visit_fold_p_after_cut_search": tails,
                    "visit_folds_required": len(data) // 2 + 1,
                }
                sufficient = n_recent >= _MIN_COUNT and impact >= _MIN_IMPACT
            else:
                raw = _timing_p(t[group & withdrawn], v)
                evidence = {"timing_test": "continuous_shape_4_ks"}
                sufficient = True
            p_adj = min(1.0, _MULTIPLICITY * raw)
            diag["n_timing_tests"] += 1
            g = km_censor_survival_at(t[cell], event[cell], fraction)
            width = float(np.mean(censored[cell] * (1.0 - t[cell])))
            summary = {
                **evidence,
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
            if (
                not sufficient
                or p_adj >= _ALPHA
                or g >= _G_FLOOR
                or mass * width < _MIN_IMPACT
            ):
                continue
            diag["n_warning_landmarks"] += 1

            # Do not keep searching other overlapping landmarks for a smaller
            # set of survivors. Choose the strongest timing evidence per arm,
            # with the first (earliest) landmark breaking an exact tie.
            if strongest is None or p_adj < strongest[0]["adjusted_timing_p"]:
                strongest = summary, group, p, withdrawn, observed, lower, upper

        if strongest is None:
            continue
        summary, group, p, withdrawn, observed, lower, upper = strongest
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
        # Only the retained subgroup can localize warnings. A rejected
        # proposal remains auditable without changing the V3.5 support mask.
        possible = upper >= summary["score_cut"]
        if not withhold:
            advisory |= possible
            continue
        warning |= possible
        definite |= lower >= summary["score_cut"]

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
        g_oof, f_parts = _oof_group_for_hit(data, folds, p, withdrawn, observed)
        result.oof_masks[arm] = g_oof
        result.fold_partitions[arm] = f_parts

    diag["active"] = diag["n_arm_landmarks_fitted"] > 0
    if diag["n_solver_failures"]:
        diag["fallback_reason"] = "skipped_nonconverged_arm_landmarks"
    elif not diag["active"]:
        diag["fallback_reason"] = "no_eligible_arm_landmarks"
    advisory &= ~warning
    diag["query_advisory"] = advisory.tolist()
    diag["n_advisory_queries"] = int(advisory.sum())
    diag["query_localized"] = definite.tolist()
    diag["query_ambiguous"] = (warning & ~definite).tolist()
    diag["n_warning_queries"] = int(warning.sum())
    diag["n_hits"] = len(result.hits)
    return result
