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
_INTERACTION_MULTIPLICITY = 4 * len(_LANDMARKS)
_CONTINUOUS_GBDT_LANDMARKS = frozenset(i / 32 for i in (4, 8, 12, 16, 20, 24, 28))
# Two grid steps cover one full bin before a visit falling between landmarks.
_VISIT_WINDOW = 2 / 32
_MAX_LEVELS = 8
_ALPHA = 0.05
# Retain the existing V3.5 absolute support, near-exhaustion and impact scales.
_MIN_COUNT = 12
_G_FLOOR = 0.08
_MIN_IMPACT = 0.015
_BLOCK_INDEX_MAX_COLS = 18
_BLOCK_RAW_MAX_COLS = 8
_GBDT_BAG_SEEDS = (11, 29, 47)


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
    ts_start: int = 0
    n_ts: int = 0
    unknown_ts: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
    mod_start: int = 0
    n_mod: int = 0
    unknown_mod: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
    blocks: tuple[tuple[str, int, int, tuple[tuple[np.ndarray, np.ndarray], ...]], ...] = ()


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


def _latest_finite_value(series: Any) -> float:
    if not series:
        return float("nan")
    best_day: float | None = None
    vals_at_best: list[float] = []
    for item in series:
        if len(item) < 2:
            continue
        day_f = float(item[0])
        val_f = float(item[1])
        if not (np.isfinite(day_f) and np.isfinite(val_f)):
            continue
        if best_day is None or day_f > best_day + 1e-12:
            best_day = day_f
            vals_at_best = [val_f]
        elif abs(day_f - best_day) <= 1e-12:
            vals_at_best.append(val_f)
    if not vals_at_best:
        return float("nan")
    return float(np.mean(vals_at_best))


def _ts_design(
    raw_ctx: tuple[PatientHistory, ...],
    raw_q: tuple[PatientHistory, ...],
    train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Training-only extraction of latest finite lab/vital/PRO values + missingness."""
    n_tot = len(raw_ctx) + len(raw_q)
    keys_set: set[tuple[str, str]] = set()
    for i in train:
        h = raw_ctx[int(i)]
        for stream, mapping in (("labs", h.labs), ("vitals", h.vitals), ("pros", h.pros)):
            if mapping:
                for name, seq in mapping.items():
                    if seq:
                        keys_set.add((stream, str(name)))
    if not keys_set:
        return np.zeros((n_tot, 0), dtype=np.float64), np.zeros((n_tot, 0), dtype=bool)
    keys = sorted(keys_set)
    all_h = raw_ctx + raw_q
    mat = np.full((n_tot, len(keys)), np.nan, dtype=np.float64)
    for row_idx, h in enumerate(all_h):
        stream_maps = {"labs": h.labs, "vitals": h.vitals, "pros": h.pros}
        for col_idx, (stream, name) in enumerate(keys):
            mapping = stream_maps[stream]
            if mapping and name in mapping:
                mat[row_idx, col_idx] = _latest_finite_value(mapping[name])
    return _manual_design(mat, train)


def _modality_presence_design(
    raw_ctx: tuple[PatientHistory, ...],
    raw_q: tuple[PatientHistory, ...],
    train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Training-only stream-presence indicators across clinical history modalities."""
    all_h = raw_ctx + raw_q
    n_tot = len(all_h)
    if not n_tot:
        return np.zeros((0, 0), dtype=np.float64), np.zeros((0, 0), dtype=bool)
    mat = np.zeros((n_tot, 6), dtype=np.float64)
    for row_idx, h in enumerate(all_h):
        mat[row_idx, 0] = 1.0 if h.notes else 0.0
        mat[row_idx, 1] = 1.0 if h.labs else 0.0
        mat[row_idx, 2] = 1.0 if h.vitals else 0.0
        mat[row_idx, 3] = 1.0 if h.pros else 0.0
        mat[row_idx, 4] = 1.0 if h.encounters else 0.0
        mat[row_idx, 5] = 1.0 if h.encounters is None else 0.0
    return _manual_design(mat, train)


def _make_folds(
    study: FactualStudy,
    folds: np.ndarray,
    *,
    encounter_mode: EncounterMode = "off",
    encounter_rich: bool = False,
    include_multimodal: bool = False,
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
    use_hist = bool(study.histories_ctx) and (use_enc or include_multimodal)
    raw_ctx = tuple(study.histories_ctx) if use_hist and study.histories_ctx is not None else ()
    raw_q = (
        tuple(study.histories_q)
        if use_hist and study.histories_q is not None
        else ((PatientHistory(),) * m if use_hist else ())
    )
    result = []
    for k in np.unique(folds):
        train = np.flatnonzero(folds != k)
        valid = np.flatnonzero(folds == k)
        z, unknown = _manual_design(x, train)
        zt, zv, zq = z[train], z[valid], z[n:]
        unknown_manual = _missing_groups(unknown[n:])
        fold_blocks: list[tuple[str, int, int, tuple[tuple[np.ndarray, np.ndarray], ...]]] = []
        if zt.shape[1] > 0:
            fold_blocks.append(("manual", 0, zt.shape[1], unknown_manual))
        ts_start = zt.shape[1]
        n_ts = 0
        unknown_ts: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
        mod_start = zt.shape[1]
        n_mod = 0
        unknown_mod: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
        if include_multimodal and use_hist:
            z_ts, u_ts = _ts_design(raw_ctx, raw_q, train)
            n_ts = z_ts.shape[1]
            if n_ts:
                ts_start = zt.shape[1]
                zt = np.column_stack((zt, z_ts[train]))
                zv = np.column_stack((zv, z_ts[valid]))
                zq = np.column_stack((zq, z_ts[n:]))
                unknown_ts = _missing_groups(u_ts[n:])
                fold_blocks.append(("ts", ts_start, ts_start + n_ts, unknown_ts))
            z_mod, u_mod = _modality_presence_design(raw_ctx, raw_q, train)
            n_mod = z_mod.shape[1]
            if n_mod:
                mod_start = zt.shape[1]
                zt = np.column_stack((zt, z_mod[train]))
                zv = np.column_stack((zv, z_mod[valid]))
                zq = np.column_stack((zq, z_mod[n:]))
                unknown_mod = _missing_groups(u_mod[n:])
                fold_blocks.append(("mod", mod_start, mod_start + n_mod, unknown_mod))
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
                fold_blocks.append(("enc", enc_start, enc_start + n_enc, unknown_encounters))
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
                txt_start = zt.shape[1]
                zt = np.column_stack((zt, ft))
                zv = np.column_stack((zv, fe[: len(valid)]))
                # Presence of a different topic cannot establish a value on
                # this axis. Exclude centered placeholders only for queries.
                missing = ~known[len(valid) :]
                zq = np.column_stack((zq, np.where(missing, 0.0, fe[len(valid) :])))
                missing_groups = _missing_groups(missing)
                fold_blocks.append(("text", txt_start, txt_start + p, missing_groups))
        result.append(
            _Fold(
                train,
                valid,
                zt,
                zv,
                zq,
                p,
                missing_groups,
                unknown_manual,
                enc_start,
                n_enc,
                unknown_encounters,
                ts_start,
                n_ts,
                unknown_ts,
                mod_start,
                n_mod,
                unknown_mod,
                tuple(fold_blocks),
            )
        )
    return result


class _Nonconvergence(RuntimeError):
    """A failed candidate must not contribute a partial out-of-fold score."""


def _ridge_penalized(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """L2-penalized logistic regression on standardized predictors with unpenalized intercept."""
    b0: np.ndarray = np.zeros(x.shape[1] + 1)
    total = int(y.sum())
    b0[0] = np.log((total + 0.5) / (len(y) - total + 0.5))
    if total == 0 or total == len(y) or not x.shape[1]:
        return b0
    lam_f = float(max(lam, 1e-6))

    def loss(b):
        v = x @ b[1:] + b[0]
        value = (np.logaddexp(0.0, v) - y * v).sum() + 0.5 * lam_f * (b[1:] @ b[1:])
        residual = expit(v) - y
        return value, np.r_[residual.sum(), x.T @ residual + lam_f * b[1:]]

    fit = minimize(loss, b0, method="L-BFGS-B", jac=True, options={"ftol": 1e-11})
    if not fit.success or not np.isfinite(fit.x).all():
        raise _Nonconvergence("Follow-up subgroup regression failed to converge")
    beta: np.ndarray = fit.x
    return beta


def _ridge(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Unit L2 penalty on standardized predictors. Unpenalized intercept."""
    return _ridge_penalized(x, y, 1.0)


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
    *,
    frac_cap: float = 0.05,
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
        & (remaining <= np.maximum(1, float(frac_cap) * n))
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
            # P0-09 / M2B-2 conservative fallback: undetected on training fold -> U_a = all (S_a -> empty)
            u_tr_k = np.ones(n_tr, dtype=bool)
            u_va_k = np.ones(len(f.valid), dtype=bool)
        else:
            try:
                b_full = _ridge(f.x_train[elig_tr], w_tr[elig_tr])
                p_tr_rule = expit(f.x_train @ b_full[1:] + b_full[0]).round(10)
                u_tr_k = p_tr_rule >= float(cut_k)
                u_va_k = p[f.valid] >= float(cut_k)
            except _Nonconvergence:
                u_tr_k = np.ones(n_tr, dtype=bool)
                u_va_k = np.ones(len(f.valid), dtype=bool)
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


def _visit_p_fold_local(
    data: list[_Fold],
    inside_by_fold: list[np.ndarray],
    new_losses: np.ndarray,
    observed: np.ndarray,
) -> tuple[float, list[float]]:
    """Exact held-out visit enrichment with strictly training-fitted fold cuts (n_cuts = 1).

    Because fold k's binary subgroup indicator inside_by_fold[k] is determined strictly
    from f.train (model, screening, and cut_k have zero contact with f.valid), there is
    no validation cut-search multiplicity on f.valid.
    """
    eligible = new_losses | observed
    tails: list[float] = []
    for fold, inside_va in zip(data, inside_by_fold):
        elig_va = eligible[fold.valid]
        rows = fold.valid[elig_va]
        inside = np.asarray(inside_va[elig_va], dtype=bool)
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
        tails.append(min(1.0, float(p)))
    required = len(data) // 2 + 1
    return min(1.0, len(data) * sorted(tails)[required - 1] / required), tails


def _canonical_inner_folds(
    x_tr: np.ndarray,
    w_tr: np.ndarray,
    o_tr: np.ndarray,
    elig_tr: np.ndarray,
    n_inner: int = 5,
) -> np.ndarray:
    """Deterministic stratified inner folds strictly from training rows and features."""
    n_tr = len(w_tr)
    in_fold = np.zeros(n_tr, dtype=np.int64)
    has_cols = x_tr.shape[1] > 0
    for lbl_mask in (w_tr, o_tr, ~elig_tr):
        idx_l = np.flatnonzero(lbl_mask)
        if idx_l.size > 0:
            ord_l = sorted(
                idx_l.tolist(),
                key=lambda r: x_tr[r].round(8).tobytes() if has_cols else b"",
            )
            for pos, r in enumerate(ord_l):
                in_fold[r] = pos % n_inner
    return in_fold


def _screen_block_cols(
    x_blk_tr: np.ndarray,
    elig_tr: np.ndarray,
    w_tr: np.ndarray,
    max_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Training-only marginal |corr| screening with canonical content tie-breaks."""
    d_b = x_blk_tr.shape[1]
    if d_b == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    xe = x_blk_tr[elig_tr]
    ye = w_tr[elig_tr].astype(np.float64)
    yc = ye - float(np.mean(ye))
    yn = float(np.sqrt(np.sum(yc * yc)))
    if yn <= 1e-12:
        corrs = np.zeros(d_b, dtype=np.float64)
    else:
        xc = xe - np.mean(xe, axis=0, keepdims=True)
        xn = np.sqrt(np.sum(xc * xc, axis=0))
        valid = xn > 1e-12
        corrs = np.zeros(d_b, dtype=np.float64)
        if np.any(valid):
            corrs[valid] = np.abs(xc[:, valid].T @ yc) / (xn[valid] * yn)
    order = sorted(
        range(d_b),
        key=lambda j: (-round(float(corrs[j]), 10), x_blk_tr[:, j].round(8).tobytes()),
    )
    chosen = order[: min(d_b, max_k)]
    # Canonical content order makes downstream designs invariant to input column permutations.
    chosen_canon = sorted(chosen, key=lambda j: x_blk_tr[:, j].round(8).tobytes())
    sel = np.asarray(chosen_canon, dtype=np.int64)
    return sel, corrs[sel]


def _fit_eval_fold_linear_candidate(
    f: _Fold,
    w_tr: np.ndarray,
    o_tr: np.ndarray,
    elig_tr: np.ndarray,
    *,
    frac_cap: float = 0.04,
) -> tuple[float | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly training-fitted screened ridge + inner-5-fold cut_k for fold f."""
    n_tr = len(f.train)
    n_va = len(f.valid)
    n_q = len(f.x_query)
    d_tot = f.x_train.shape[1]
    if d_tot == 0 or int(np.sum(elig_tr)) < 12 or int(np.sum(w_tr[elig_tr])) < 4 or int(np.sum(o_tr[elig_tr])) < 4:
        return (
            None,
            np.zeros(n_tr, dtype=np.float64),
            np.zeros(n_va, dtype=np.float64),
            np.zeros(n_q, dtype=np.float64),
            np.zeros(n_q, dtype=np.float64),
        )
    in5 = _canonical_inner_folds(f.x_train, w_tr, o_tr, elig_tr, n_inner=5)
    p_in = np.full(n_tr, 0.5, dtype=np.float64)
    inner_ok = True
    for ki in range(5):
        tr_i = (in5 != ki) & elig_tr
        va_i = in5 == ki
        if not np.any(va_i):
            continue
        if int(np.sum(tr_i)) < 4:
            inner_ok = False
            break
        if d_tot > 128:
            sel_i, _ = _screen_block_cols(f.x_train, tr_i, w_tr, 128)
        else:
            sel_i = np.arange(d_tot, dtype=np.int64)
        lam_i = max(1.0, float(len(sel_i)) / 20.0)
        b_in = _ridge_penalized(f.x_train[tr_i][:, sel_i], w_tr[tr_i], lam_i)
        p_in[va_i] = expit(
            np.einsum("ij,j->i", f.x_train[va_i][:, sel_i], b_in[1:], optimize=False) + b_in[0]
        ).round(10)
    cut_k = _core(p_in, w_tr, o_tr, frac_cap=frac_cap) if inner_ok else None
    if cut_k is None:
        return (
            None,
            np.zeros(n_tr, dtype=np.float64),
            np.zeros(n_va, dtype=np.float64),
            np.zeros(n_q, dtype=np.float64),
            np.zeros(n_q, dtype=np.float64),
        )
    if d_tot > 128:
        sel, _ = _screen_block_cols(f.x_train, elig_tr, w_tr, 128)
    else:
        sel = np.arange(d_tot, dtype=np.int64)
    x_tr_s = f.x_train[:, sel]
    x_va_s = f.x_valid[:, sel]
    x_q_s = f.x_query[:, sel]
    lam = max(1.0, float(len(sel)) / 20.0)
    b_full = _ridge_penalized(x_tr_s[elig_tr], w_tr[elig_tr], lam)
    p_tr_k = expit(np.einsum("ij,j->i", x_tr_s, b_full[1:], optimize=False) + b_full[0]).round(10)
    p_va_k = expit(np.einsum("ij,j->i", x_va_s, b_full[1:], optimize=False) + b_full[0]).round(10)
    if n_q == 0:
        return cut_k, p_tr_k, p_va_k, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    q_lin = np.einsum("ij,j->i", x_q_s, b_full[1:], optimize=False) + b_full[0]
    lo, hi = q_lin.copy(), q_lin.copy()
    sel_pos = {int(col): pos for pos, col in enumerate(sel.tolist())}
    for _, s, e, u_groups in f.blocks:
        if not u_groups:
            continue
        blk_pairs = [(sel_pos[c], c - s) for c in range(s, e) if c in sel_pos]
        if not blk_pairs:
            continue
        blk_cols = [s + lj for _, lj in blk_pairs]
        blk_x_tr = f.x_train[:, blk_cols]
        for missing, rows in u_groups:
            w_miss = np.asarray(
                [b_full[1 + pos] if bool(missing[lj]) else 0.0 for pos, lj in blk_pairs],
                dtype=np.float64,
            )
            if np.any(w_miss != 0.0):
                contrib = blk_x_tr @ w_miss
                lo[rows] += min(0.0, float(contrib.min()))
                hi[rows] += max(0.0, float(contrib.max()))
    return cut_k, p_tr_k, p_va_k, expit(lo).round(10), expit(hi).round(10)


def _fit_bagged_depth2_gbdt(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    *,
    seeds: tuple[int, ...] = _GBDT_BAG_SEEDS,
    n_estimators: int = 55,
) -> list[Any]:
    """Deterministic depth-2 LightGBM ensemble for general 2-way cross-modality conjunctions."""
    from lightgbm import LGBMClassifier

    n_fit = len(y_fit)
    min_child = max(6, min(12, n_fit // 12))
    models: list[Any] = []
    for sd in seeds:
        clf = LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=0.08,
            max_depth=2,
            num_leaves=4,
            min_child_samples=min_child,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=2.0,
            random_state=sd,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            verbose=-1,
        )
        clf.fit(X_fit, y_fit)
        models.append(clf)
    return models


def _predict_bagged_gbdt(models: list[Any], X_eval: np.ndarray) -> np.ndarray:
    if len(X_eval) == 0:
        return np.zeros(0, dtype=np.float64)
    out = np.zeros(len(X_eval), dtype=np.float64)
    for clf in models:
        out += np.asarray(clf.predict_proba(X_eval)[:, 1], dtype=np.float64)
    return (out / float(len(models))).round(10)


def _tree_node_interval(
    node: dict[str, Any],
    lo_row: np.ndarray,
    hi_row: np.ndarray,
) -> tuple[float, float]:
    """Exact conservative [min, max] margin reachable in a LightGBM tree over box [lo_row, hi_row]."""
    if "leaf_value" in node:
        v = float(node["leaf_value"])
        return v, v
    feat = int(node["split_feature"])
    thr = float(node["threshold"])
    v_lo = float(lo_row[feat])
    v_hi = float(hi_row[feat])
    dec = str(node.get("decision_type", "<="))
    if dec == "<=":
        go_left = v_lo <= thr
        go_right = v_hi > thr
    elif dec == "<":
        go_left = v_lo < thr
        go_right = v_hi >= thr
    else:
        go_left = True
        go_right = True
    if go_left and go_right:
        ll, lh = _tree_node_interval(node["left_child"], lo_row, hi_row)
        rl, rh = _tree_node_interval(node["right_child"], lo_row, hi_row)
        return min(ll, rl), max(lh, rh)
    if go_left:
        return _tree_node_interval(node["left_child"], lo_row, hi_row)
    return _tree_node_interval(node["right_child"], lo_row, hi_row)


def _bracket_gbdt_queries(
    models: list[Any],
    F_q: np.ndarray,
    F_q_lo: np.ndarray,
    F_q_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact reachable tree-leaf interval bracketing over [F_q_lo, F_q_hi] (Audit #2a P0-01).

    Guarantees a mathematically valid conservative enclosure of EVERY point in the box
    (including interior nonmonotone peaks such as 1{0.2 < x < 0.8} on [-1, 1]) with exact
    0.0 query-batch independence.
    """
    n_q = len(F_q)
    if n_q == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    base = _predict_bagged_gbdt(models, F_q)
    p_lo = base.copy()
    p_hi = base.copy()
    spread = F_q_hi - F_q_lo
    unc_rows = np.flatnonzero(np.any(spread > 1e-12, axis=1))
    if unc_rows.size == 0:
        return p_lo.round(10), p_hi.round(10)
    model_trees = [
        [t_info["tree_structure"] for t_info in clf.booster_.dump_model()["tree_info"]]
        for clf in models
    ]
    n_models = float(len(models))
    for qi in unc_rows.tolist():
        lo_r = np.minimum(F_q_lo[qi], F_q[qi])
        hi_r = np.maximum(F_q_hi[qi], F_q[qi])
        sum_p_lo = 0.0
        sum_p_hi = 0.0
        for trees in model_trees:
            m_lo = 0.0
            m_hi = 0.0
            for root in trees:
                t_lo, t_hi = _tree_node_interval(root, lo_r, hi_r)
                m_lo += t_lo
                m_hi += t_hi
            sum_p_lo += float(expit(m_lo))
            sum_p_hi += float(expit(m_hi))
        p_lo[qi] = min(float(base[qi]), sum_p_lo / n_models)
        p_hi[qi] = max(float(base[qi]), sum_p_hi / n_models)
    return p_lo.round(10), p_hi.round(10)


def _build_block_index_matrices(
    f: _Fold,
    fit_mask: np.ndarray,
    w_tr: np.ndarray,
    eval_mats: list[np.ndarray],
    *,
    eval_query_brackets: bool = False,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
    """Build strictly fit_mask-only symmetric block ridge indices + top raw predictors.

    Every active block receives the same screening cap (_BLOCK_INDEX_MAX_COLS) and the
    same raw-feature cap (_BLOCK_RAW_MAX_COLS), ordered canonically by block name and
    training content bytes for exact column-permutation invariance.
    """
    idx_fit = np.flatnonzero(fit_mask)
    n_fit = len(idx_fit)
    y_fit = w_tr[idx_fit]
    x_fit_all = f.x_train[idx_fit]

    # Canonical inner-3-fold split strictly on idx_fit for OOF block ridge indices
    in3 = np.zeros(n_fit, dtype=np.int64)
    has_cols = x_fit_all.shape[1] > 0
    for lbl in (False, True):
        sub_l = np.flatnonzero(y_fit == lbl)
        if sub_l.size > 0:
            ord_l = sorted(
                sub_l.tolist(),
                key=lambda r: x_fit_all[r].round(8).tobytes() if has_cols else b"",
            )
            for pos, r in enumerate(ord_l):
                in3[r] = pos % 3

    fit_cols: list[np.ndarray] = []
    ev_cols: list[list[np.ndarray]] = [[] for _ in eval_mats]
    q_lo_cols: list[np.ndarray] = []
    q_hi_cols: list[np.ndarray] = []
    n_q = len(eval_mats[-1]) if (eval_query_brackets and eval_mats) else 0

    raw_fit_cols: list[np.ndarray] = []
    raw_ev_cols: list[list[np.ndarray]] = [[] for _ in eval_mats]
    raw_q_lo_cols: list[np.ndarray] = []
    raw_q_hi_cols: list[np.ndarray] = []

    for _, s, e, u_groups in sorted(f.blocks, key=lambda b: b[0]):
        d_b = e - s
        if d_b <= 0:
            continue
        xb_tr = f.x_train[:, s:e]
        sel_b, corrs_b = _screen_block_cols(xb_tr, fit_mask, w_tr, _BLOCK_INDEX_MAX_COLS)
        if len(sel_b) == 0:
            continue
        xb_fit = x_fit_all[:, s:e][:, sel_b]
        # Cap oversized feature scales (rms > 1) strictly on fit_mask without amplifying
        # rare low-variance indicators, preserving zero for missing query axes.
        scale_b = np.sqrt(np.mean(np.square(xb_fit), axis=0))
        scale_b = np.where(np.isfinite(scale_b) & (scale_b > 1.0), scale_b, 1.0)
        xb_fit_u = np.clip(xb_fit / scale_b, -5.0, 5.0)
        lam_b = max(1.0, float(len(sel_b)) / 8.0)

        z_fit_b = np.zeros(n_fit, dtype=np.float64)
        for ki in range(3):
            tr_i = in3 != ki
            va_i = in3 == ki
            if not np.any(va_i):
                continue
            n_pos_i = int(np.sum(y_fit[tr_i]))
            if n_pos_i < 2 or (int(np.sum(tr_i)) - n_pos_i) < 2:
                continue
            b_in = _ridge_penalized(xb_fit_u[tr_i], y_fit[tr_i], lam_b)
            z_fit_b[va_i] = np.einsum("ij,j->i", xb_fit_u[va_i], b_in[1:], optimize=False) + b_in[0]

        b_full = _ridge_penalized(xb_fit_u, y_fit, lam_b)
        fit_cols.append(z_fit_b.round(8))
        for ei, mat in enumerate(eval_mats):
            if len(mat) == 0:
                ev_cols[ei].append(np.zeros(0, dtype=np.float64))
            else:
                mat_u = np.clip(mat[:, s:e][:, sel_b] / scale_b, -5.0, 5.0)
                z_ev = np.einsum("ij,j->i", mat_u, b_full[1:], optimize=False) + b_full[0]
                ev_cols[ei].append(z_ev.round(8))
        if eval_query_brackets:
            if n_q > 0:
                z_q_b = ev_cols[-1][-1]
                z_q_lo = z_q_b.copy()
                z_q_hi = z_q_b.copy()
                xb_tr_u = np.clip(xb_tr[:, sel_b] / scale_b, -5.0, 5.0)
                for missing, rows in u_groups:
                    sel_miss = np.asarray(missing[sel_b], dtype=bool)
                    if np.any(sel_miss):
                        contrib = xb_tr_u @ (b_full[1:] * sel_miss)
                        z_q_lo[rows] += min(0.0, float(contrib.min()))
                        z_q_hi[rows] += max(0.0, float(contrib.max()))
                q_lo_cols.append(z_q_lo.round(8))
                q_hi_cols.append(z_q_hi.round(8))
            else:
                q_lo_cols.append(np.zeros(0, dtype=np.float64))
                q_hi_cols.append(np.zeros(0, dtype=np.float64))

        # Symmetric per-block top raw features in canonical content order
        raw_ord = sorted(
            range(len(sel_b)),
            key=lambda pos: (-round(float(corrs_b[pos]), 10), xb_fit[:, pos].round(8).tobytes()),
        )[: min(len(sel_b), _BLOCK_RAW_MAX_COLS)]
        raw_ord_canon = sorted(raw_ord, key=lambda pos: xb_fit[:, pos].round(8).tobytes())
        for pos in raw_ord_canon:
            lj = int(sel_b[pos])
            raw_fit_cols.append(xb_fit[:, pos])
            for ei, mat in enumerate(eval_mats):
                raw_ev_cols[ei].append(mat[:, s + lj] if len(mat) > 0 else np.zeros(0, dtype=np.float64))
            if eval_query_brackets:
                if n_q > 0:
                    col_q = eval_mats[-1][:, s + lj]
                    col_lo = col_q.copy()
                    col_hi = col_q.copy()
                    col_tr = xb_tr[:, lj]
                    tr_min = min(0.0, float(col_tr.min()))
                    tr_max = max(0.0, float(col_tr.max()))
                    for missing, rows in u_groups:
                        if bool(missing[lj]):
                            col_lo[rows] = tr_min
                            col_hi[rows] = tr_max
                    raw_q_lo_cols.append(col_lo)
                    raw_q_hi_cols.append(col_hi)
                else:
                    raw_q_lo_cols.append(np.zeros(0, dtype=np.float64))
                    raw_q_hi_cols.append(np.zeros(0, dtype=np.float64))

    all_fit_cols = fit_cols + raw_fit_cols
    d_out = len(all_fit_cols)
    if d_out == 0:
        empty_ev = [np.zeros((len(m), 0), dtype=np.float64) for m in eval_mats]
        return (
            np.zeros((n_fit, 0), dtype=np.float64),
            empty_ev,
            np.zeros((n_q, 0), dtype=np.float64),
            np.zeros((n_q, 0), dtype=np.float64),
        )
    Z_fit = np.column_stack(all_fit_cols).astype(np.float64, copy=False)
    Z_evs = [
        (
            np.column_stack(ev_cols[ei] + raw_ev_cols[ei]).astype(np.float64, copy=False)
            if len(eval_mats[ei]) > 0
            else np.zeros((0, d_out), dtype=np.float64)
        )
        for ei in range(len(eval_mats))
    ]
    if eval_query_brackets and n_q > 0:
        F_q_lo = np.column_stack(q_lo_cols + raw_q_lo_cols).astype(np.float64, copy=False)
        F_q_hi = np.column_stack(q_hi_cols + raw_q_hi_cols).astype(np.float64, copy=False)
    else:
        F_q_lo = np.zeros((n_q, d_out), dtype=np.float64)
        F_q_hi = np.zeros((n_q, d_out), dtype=np.float64)
    return Z_fit, Z_evs, F_q_lo, F_q_hi


def _fit_eval_fold_block_index_gbdt_candidate(
    f: _Fold,
    w_tr: np.ndarray,
    o_tr: np.ndarray,
    elig_tr: np.ndarray,
    *,
    frac_cap: float = 0.06,
) -> tuple[float | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly training-fitted symmetric block-index stacked depth-2 GBDT + leak-free cut_k."""
    n_tr = len(f.train)
    n_va = len(f.valid)
    n_q = len(f.x_query)
    n_elig = int(np.sum(elig_tr))
    n_w = int(np.sum(w_tr[elig_tr]))
    n_o = int(np.sum(o_tr[elig_tr]))
    if not f.blocks or n_elig < 16 or n_w < 4 or n_o < 4:
        return (
            None,
            np.zeros(n_tr, dtype=np.float64),
            np.zeros(n_va, dtype=np.float64),
            np.zeros(n_q, dtype=np.float64),
            np.zeros(n_q, dtype=np.float64),
        )

    in5 = _canonical_inner_folds(f.x_train, w_tr, o_tr, elig_tr, n_inner=5)
    p_in = np.full(n_tr, 0.5, dtype=np.float64)
    inner_ok = True
    for ki in range(5):
        tr_i = (in5 != ki) & elig_tr
        va_i = in5 == ki
        if not np.any(va_i):
            continue
        y_i = w_tr[tr_i].astype(np.int32)
        if len(y_i) < 12:
            inner_ok = False
            break
        n_pos_i = int(np.sum(y_i))
        if n_pos_i < 2 or (len(y_i) - n_pos_i) < 2:
            p_in[va_i] = float(n_pos_i) / float(len(y_i))
            continue
        Z_tr_i, [Z_va_i], _, _ = _build_block_index_matrices(
            f, tr_i, w_tr, [f.x_train[va_i]], eval_query_brackets=False
        )
        if Z_tr_i.shape[1] == 0:
            inner_ok = False
            break
        models_i = _fit_bagged_depth2_gbdt(
            Z_tr_i, y_i, seeds=(_GBDT_BAG_SEEDS[0],), n_estimators=55
        )
        p_in[va_i] = _predict_bagged_gbdt(models_i, Z_va_i)

    cut_k = _core(p_in, w_tr, o_tr, frac_cap=frac_cap) if inner_ok else None
    if cut_k is None:
        return (
            None,
            np.zeros(n_tr, dtype=np.float64),
            np.zeros(n_va, dtype=np.float64),
            np.zeros(n_q, dtype=np.float64),
            np.zeros(n_q, dtype=np.float64),
        )

    Z_fit, [Z_tr_all, Z_va, Z_q], F_q_lo, F_q_hi = _build_block_index_matrices(
        f, elig_tr, w_tr, [f.x_train, f.x_valid, f.x_query], eval_query_brackets=True
    )
    if Z_fit.shape[1] == 0:
        return (
            None,
            np.zeros(n_tr, dtype=np.float64),
            np.zeros(n_va, dtype=np.float64),
            np.zeros(n_q, dtype=np.float64),
            np.zeros(n_q, dtype=np.float64),
        )
    models_full = _fit_bagged_depth2_gbdt(Z_fit, w_tr[elig_tr].astype(np.int32), n_estimators=55)
    p_tr_k = _predict_bagged_gbdt(models_full, Z_tr_all)
    p_va_k = _predict_bagged_gbdt(models_full, Z_va)
    p_q_lo_k, p_q_hi_k = _bracket_gbdt_queries(models_full, Z_q, F_q_lo, F_q_hi)
    return cut_k, p_tr_k, p_va_k, p_q_lo_k, p_q_hi_k


def _evaluate_fold_local_family(
    *,
    family_name: str,
    data: list[_Fold],
    folds: np.ndarray,
    arm: int,
    ma: np.ndarray,
    t: np.ndarray,
    event: np.ndarray,
    censored: np.ndarray,
    fraction: float,
    v: float,
    withdrawn: np.ndarray,
    observed: np.ndarray,
    tied: bool,
    recent: np.ndarray | None,
    start: float,
    family_size: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]], np.ndarray] | None:
    """Fit one fold-local candidate family strictly inside each f.train and score held-out folds."""
    eligible = withdrawn | observed
    n_tot = len(withdrawn)
    n_q = len(data[0].x_query)
    n_folds = len(data)
    required = n_folds // 2 + 1

    inside_by_fold: list[np.ndarray] = []
    group = np.zeros(n_tot, dtype=bool)
    oof_score = np.zeros(n_tot, dtype=np.float64)
    q_lo_votes = np.zeros(n_q, dtype=np.int64)
    q_hi_votes = np.zeros(n_q, dtype=np.int64)
    active_cuts: list[float] = []
    fold_parts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    group_oof = np.zeros(n_tot, dtype=bool)

    n_missed = 0
    max_missed = n_folds - required
    for f in data:
        k_id = int(folds[f.valid[0]])
        w_tr = withdrawn[f.train]
        o_tr = observed[f.train]
        elig_tr = eligible[f.train]
        if family_name == "linear":
            cut_k, p_tr_k, p_va_k, p_q_lo_k, p_q_hi_k = _fit_eval_fold_linear_candidate(
                f, w_tr, o_tr, elig_tr, frac_cap=0.05
            )
        else:
            cut_k, p_tr_k, p_va_k, p_q_lo_k, p_q_hi_k = _fit_eval_fold_block_index_gbdt_candidate(
                f, w_tr, o_tr, elig_tr, frac_cap=0.06
            )
        if cut_k is None:
            n_missed += 1
            if n_missed > max_missed:
                # Exact short-circuit: fewer than required folds can possibly detect cut_k.
                return None
            inside_va = np.zeros(len(f.valid), dtype=bool)
            # M2B-2 conservative partition fallback if fold fails to detect cut_k
            fold_parts[k_id] = (
                np.ones(len(f.train), dtype=bool),
                np.ones(len(f.valid), dtype=bool),
            )
            group_oof[f.valid] = True
        else:
            active_cuts.append(float(cut_k))
            u_tr_k = p_tr_k >= float(cut_k)
            inside_va = p_va_k >= float(cut_k)
            group[f.valid] = inside_va
            oof_score[f.valid] = p_va_k
            if n_q > 0:
                q_lo_votes += (p_q_lo_k >= float(cut_k)).astype(np.int64)
                q_hi_votes += (p_q_hi_k >= float(cut_k)).astype(np.int64)
            fold_parts[k_id] = (u_tr_k, inside_va)
            group_oof[f.valid] = inside_va
        inside_by_fold.append(inside_va)

    if len(active_cuts) < required:
        return None
    cell = group & ma
    if int(np.sum(withdrawn & group)) < _MIN_COUNT or not np.any(cell):
        return None
    mass = float(group.mean())
    evidence: dict[str, Any] = {}
    if tied:
        assert recent is not None
        n_recent = int((recent & group).sum())
        impact = mass * float(np.mean(recent[cell] * (1.0 - t[cell])))
        raw, tails = _visit_p_fold_local(data, inside_by_fold, recent, observed)
        evidence = {
            "timing_test": "held_out_visit_enrichment_fold_local",
            "visit_start_fraction": max(0.0, start),
            "n_visit_withdrawals": n_recent,
            "visit_impact_fraction": impact,
            "visit_fold_p_after_cut_search": tails,
            "visit_folds_required": required,
        }
        sufficient = n_recent >= _MIN_COUNT and impact >= _MIN_IMPACT
    else:
        raw = _timing_p(t[group & withdrawn], v)
        evidence = {"timing_test": "continuous_shape_4_ks"}
        sufficient = True

    p_adj = min(1.0, float(family_size) * float(raw))
    g = km_censor_survival_at(t[cell], event[cell], fraction)
    width = float(np.mean(censored[cell] * (1.0 - t[cell])))
    summary = {
        **evidence,
        "model_family": family_name,
        "arm": arm,
        "landmark_fraction": fraction,
        "score_cut": float(np.median(active_cuts)),
        "adjusted_timing_p": p_adj,
        "n_withdrawn_by_landmark": int(np.sum(withdrawn & group)),
        "n_at_risk_after_landmark": int(np.sum(observed & group)),
        "censor_survival_at_landmark": g,
        "target_impact_fraction": mass * width,
        "_sufficient": bool(sufficient),
    }
    q_possible = q_hi_votes >= required
    q_definite = q_lo_votes >= required
    return summary, group, oof_score, q_possible, q_definite, fold_parts, group_oof


def _inner_visit_p_from_oof(
    in_folds: np.ndarray,
    p_in: np.ndarray,
    cut_in: float,
    recent_tr: np.ndarray,
    observed_tr: np.ndarray,
    n_inner: int = 5,
) -> float:
    """Strictly training-internal visit-enrichment p-value across inner folds (ZERO D_k contact)."""
    elig = recent_tr | observed_tr
    tails: list[float] = []
    for ki in range(n_inner):
        va_i = (in_folds == ki) & elig
        if not np.any(va_i):
            tails.append(1.0)
            continue
        s = p_in[va_i]
        inside = s >= float(cut_in)
        losses = recent_tr[va_i]
        if not inside.any() or inside.all() or not losses.any() or losses.all():
            tails.append(1.0)
            continue
        p = hypergeom.sf(
            int((inside & losses).sum()) - 1,
            int(va_i.sum()),
            int(losses.sum()),
            int(inside.sum()),
        )
        tails.append(min(1.0, float(p)))
    req = n_inner // 2 + 1
    return min(1.0, float(n_inner) * sorted(tails)[req - 1] / float(req))


def _fit_fold_local_arm_partition(
    f: _Fold,
    a_tr: np.ndarray,
    t_tr: np.ndarray,
    ev_tr: np.ndarray,
    arm: int,
    *,
    interaction_screen: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Select winning (family, landmark, cutoff) & partition STRICTLY inside D_{-k} (Audit #2a P0-01).

    Receives ONLY training rows f.train (a_tr, t_tr, ev_tr, f.x_train, f.blocks) and
    transforms f.x_valid strictly using the D_{-k}-fitted model and cutoff. Arbitrary
    changes to validation treatment, censoring, or event outcomes leave every selected
    family, landmark, cutoff, fitted model, and training partition bit-identical.
    """
    n_tr = len(f.train)
    n_va = len(f.valid)
    z_tr = np.zeros(n_tr, dtype=bool)
    z_va = np.zeros(n_va, dtype=bool)
    meta_none: dict[str, Any] = {"selected_family": None, "selected_landmark": None, "cut": None, "withhold": False}
    if n_tr < 20 or f.x_train.shape[1] == 0:
        return z_tr, z_va, meta_none

    t_c = np.clip(np.asarray(t_tr, dtype=np.float64), 0.0, 1.0)
    t_c[t_c >= 1.0 - 1e-12] = 1.0
    ev_c = np.asarray(ev_tr, dtype=np.int8)
    ma_tr = np.asarray(a_tr, dtype=np.int64) == int(arm)
    cens_tr = (ev_c == 0) & (t_c < 1.0)
    min_cnt_tr = max(8, int(round(_MIN_COUNT * 0.8)))
    if int(np.sum(cens_tr & ma_tr)) < min_cnt_tr or not np.any(ma_tr):
        return z_tr, z_va, meta_none

    tied_tr = bool(np.any(np.diff(np.sort(t_c[cens_tr])) <= 1e-12))
    fam_size = _INTERACTION_MULTIPLICITY if interaction_screen else _MULTIPLICITY
    fams = ("linear", "block_index_gbdt2") if interaction_screen else ("linear",)
    d_tot = f.x_train.shape[1]

    best_corrob: tuple[float, float, int, str, float, float, np.ndarray, np.ndarray] | None = None
    best_uncorrob: tuple[float, float, int, str, float, float, np.ndarray, np.ndarray] | None = None

    for fraction in _LANDMARKS:
        v = fraction + 1e-12
        w_tr = ma_tr & (t_c <= v) & cens_tr
        o_tr = ma_tr & (t_c > v)
        if min(int(w_tr.sum()), int(o_tr.sum())) < min_cnt_tr:
            continue
        elig_tr = w_tr | o_tr
        start = fraction - _VISIT_WINDOW
        recent_tr: np.ndarray | None = None
        if tied_tr:
            recent_tr = w_tr if start <= 0 else (w_tr & (t_c > start + 1e-12))
            if int(recent_tr.sum()) < min_cnt_tr:
                continue

        in5 = _canonical_inner_folds(f.x_train, w_tr, o_tr, elig_tr, n_inner=5)
        lin_had_cand = False
        for fam_idx, fam_name in enumerate(fams):
            if (
                fam_name == "block_index_gbdt2"
                and (not tied_tr)
                and (fraction not in _CONTINUOUS_GBDT_LANDMARKS)
                and (not lin_had_cand)
            ):
                continue
            p_in = np.full(n_tr, 0.5, dtype=np.float64)
            inner_ok = True
            if fam_name == "linear":
                for ki in range(5):
                    tr_i = (in5 != ki) & elig_tr
                    va_i = in5 == ki
                    if not np.any(va_i):
                        continue
                    if int(np.sum(tr_i)) < 4:
                        inner_ok = False
                        break
                    if d_tot > 128:
                        sel_i, _ = _screen_block_cols(f.x_train, tr_i, w_tr, 128)
                    else:
                        sel_i = np.arange(d_tot, dtype=np.int64)
                    lam_i = max(1.0, float(len(sel_i)) / 20.0)
                    try:
                        b_in = _ridge_penalized(f.x_train[tr_i][:, sel_i], w_tr[tr_i], lam_i)
                    except _Nonconvergence:
                        inner_ok = False
                        break
                    p_in[va_i] = expit(
                        np.einsum("ij,j->i", f.x_train[va_i][:, sel_i], b_in[1:], optimize=False) + b_in[0]
                    ).round(10)
                frac_cap = 0.05
            else:
                if not f.blocks or int(np.sum(elig_tr)) < 16:
                    continue
                for ki in range(5):
                    tr_i = (in5 != ki) & elig_tr
                    va_i = in5 == ki
                    if not np.any(va_i):
                        continue
                    y_i = w_tr[tr_i].astype(np.int32)
                    if len(y_i) < 12:
                        inner_ok = False
                        break
                    n_pos_i = int(np.sum(y_i))
                    if n_pos_i < 2 or (len(y_i) - n_pos_i) < 2:
                        p_in[va_i] = float(n_pos_i) / float(len(y_i))
                        continue
                    Z_tr_i, [Z_va_i], _, _ = _build_block_index_matrices(
                        f, tr_i, w_tr, [f.x_train[va_i]], eval_query_brackets=False
                    )
                    if Z_tr_i.shape[1] == 0:
                        inner_ok = False
                        break
                    models_i = _fit_bagged_depth2_gbdt(
                        Z_tr_i, y_i, seeds=(_GBDT_BAG_SEEDS[0],), n_estimators=55
                    )
                    p_in[va_i] = _predict_bagged_gbdt(models_i, Z_va_i)
                frac_cap = 0.06

            if not inner_ok:
                continue
            cut_in = _core(p_in, w_tr, o_tr, frac_cap=frac_cap)
            if cut_in is None:
                continue
            if fam_name == "linear":
                lin_had_cand = True
            grp_in = p_in >= float(cut_in)
            cell_in = grp_in & ma_tr
            if int(np.sum(w_tr & grp_in)) < min_cnt_tr or not np.any(cell_in):
                continue
            mass_in = float(grp_in.mean())
            if tied_tr:
                assert recent_tr is not None
                n_rec_in = int((recent_tr & grp_in).sum())
                imp_rec = mass_in * float(np.mean(recent_tr[cell_in] * (1.0 - t_c[cell_in])))
                if n_rec_in < min_cnt_tr or imp_rec < _MIN_IMPACT:
                    continue
                raw_in = _inner_visit_p_from_oof(in5, p_in, float(cut_in), recent_tr, o_tr, n_inner=5)
            else:
                raw_in = _timing_p(t_c[grp_in & w_tr], v)
            p_adj_in = min(1.0, float(fam_size) * float(raw_in))
            g_in = km_censor_survival_at(t_c[cell_in], ev_c[cell_in], fraction)
            width_in = float(np.mean(cens_tr[cell_in] * (1.0 - t_c[cell_in])))
            if p_adj_in >= _ALPHA or g_in >= _G_FLOOR or (mass_in * width_in) < _MIN_IMPACT:
                continue

            int_cut = float(np.median(p_in[grp_in & elig_tr]))
            interior_in = cell_in & (p_in >= int_cut)
            rem_in = interior_in & o_tr
            res_in = rem_in & ((ev_c == 1) | (t_c >= 1.0 - 1e-12))
            g_end_in = km_censor_survival_at(t_c[interior_in], ev_c[interior_in], 1.0)
            withhold_in = bool(rem_in.sum() <= 1 and not res_in.any() and g_end_in == 0.0)
            cand_key = (p_adj_in, fraction, fam_idx, fam_name, float(cut_in), g_in, w_tr.copy(), elig_tr.copy())
            if withhold_in:
                if best_corrob is None or cand_key[:3] < best_corrob[:3]:
                    best_corrob = cand_key
            else:
                if best_uncorrob is None or cand_key[:3] < best_uncorrob[:3]:
                    best_uncorrob = cand_key

    chosen = best_corrob if best_corrob is not None else best_uncorrob
    if chosen is None:
        return z_tr, z_va, meta_none

    _, win_frac, _, win_fam, win_cut, _, win_w_tr, win_elig_tr = chosen
    if win_fam == "linear":
        if d_tot > 128:
            sel, _ = _screen_block_cols(f.x_train, win_elig_tr, win_w_tr, 128)
        else:
            sel = np.arange(d_tot, dtype=np.int64)
        lam = max(1.0, float(len(sel)) / 20.0)
        try:
            b_full = _ridge_penalized(f.x_train[win_elig_tr][:, sel], win_w_tr[win_elig_tr], lam)
        except _Nonconvergence:
            return z_tr, z_va, meta_none
        p_tr_w = expit(np.einsum("ij,j->i", f.x_train[:, sel], b_full[1:], optimize=False) + b_full[0]).round(10)
        p_va_w = expit(np.einsum("ij,j->i", f.x_valid[:, sel], b_full[1:], optimize=False) + b_full[0]).round(10)
    else:
        Z_fit, [Z_tr_all, Z_va], _, _ = _build_block_index_matrices(
            f, win_elig_tr, win_w_tr, [f.x_train, f.x_valid], eval_query_brackets=False
        )
        if Z_fit.shape[1] == 0:
            return z_tr, z_va, meta_none
        models_full = _fit_bagged_depth2_gbdt(Z_fit, win_w_tr[win_elig_tr].astype(np.int32), n_estimators=55)
        p_tr_w = _predict_bagged_gbdt(models_full, Z_tr_all)
        p_va_w = _predict_bagged_gbdt(models_full, Z_va)

    u_tr_out = (p_tr_w >= float(win_cut)).astype(bool)
    u_va_out = (p_va_w >= float(win_cut)).astype(bool)
    return u_tr_out, u_va_out, {
        "selected_family": win_fam,
        "selected_landmark": float(win_frac),
        "cut": float(win_cut),
        "withhold": bool(best_corrob is not None),
    }


def fit_fold_local_followup_partitions(
    study: FactualStudy,
    a: np.ndarray,
    t_norm: np.ndarray,
    event: np.ndarray,
    *,
    folds: np.ndarray,
    encounter_mode: EncounterMode = "off",
    encounter_rich: bool = False,
    interaction_screen: bool = True,
    prespecified_strata: np.ndarray | None = None,
    g_min_threshold: float = 0.03,
    min_at_risk_h: int = 5,
) -> tuple[
    dict[int, tuple[np.ndarray, np.ndarray]],
    dict[int, tuple[np.ndarray, np.ndarray]],
    dict[int, list[tuple[np.ndarray, np.ndarray]]],
    dict[int, list[tuple[np.ndarray, np.ndarray]]],
]:
    """Build strictly D_{-k}-only RMST support partitions & withdrawal leaves for BOTH arms (P0-01).

    For each outer fold k independently, determines marginal support, prespecified-stratum
    support, and learned follow-up wall partitions (family, landmark, cutoff, model) using
    STRICTLY rows in D_{-k} = (folds != k). Zero validation-fold treatment, outcome, or
    censoring contact!
    """
    a_all = np.asarray(a, dtype=np.int64).reshape(-1)
    t_all = np.clip(np.asarray(t_norm, dtype=np.float64).reshape(-1), 0.0, 1.0)
    t_all[t_all >= 1.0 - 1e-12] = 1.0
    ev_all = np.asarray(event, dtype=np.int8).reshape(-1)
    data = _make_folds(
        study,
        folds,
        encounter_mode=encounter_mode,
        encounter_rich=encounter_rich,
        include_multimodal=interaction_screen,
    )
    fp_by_arm: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = {0: {}, 1: {}}
    wl_by_arm: dict[int, dict[int, list[tuple[np.ndarray, np.ndarray]]]] = {0: {}, 1: {}}
    ps_arr = None if prespecified_strata is None else np.asarray([str(v) for v in prespecified_strata], dtype=object)

    for f in data:
        k_id = int(folds[f.valid[0]])
        a_tr = a_all[f.train]
        t_tr = t_all[f.train]
        ev_tr = ev_all[f.train]
        n_tr = len(f.train)
        n_va = len(f.valid)
        for arm in (0, 1):
            ma_tr = a_tr == arm
            # 1. Strictly D_{-k}-only marginal RMST support check
            if int(np.sum(ma_tr)) < min_at_risk_h:
                fp_by_arm[arm][k_id] = (np.ones(n_tr, dtype=bool), np.ones(n_va, dtype=bool))
                wl_by_arm[arm][k_id] = []
                continue
            t_a = t_tr[ma_tr]
            ev_a = ev_tr[ma_tr]
            has_c = bool(np.any((ev_a == 0) & (t_a < 1.0 - 1e-12)))
            g_m = float(km_censor_survival_at(t_a, ev_a, 1.0))
            n_rk = int(np.sum(t_a >= 1.0 - 1e-12))
            if has_c and (g_m < g_min_threshold or n_rk < min_at_risk_h):
                fp_by_arm[arm][k_id] = (np.ones(n_tr, dtype=bool), np.ones(n_va, dtype=bool))
                wl_by_arm[arm][k_id] = []
                continue

            leaves_k: list[tuple[np.ndarray, np.ndarray]] = []
            u_tr_tot = np.zeros(n_tr, dtype=bool)
            u_va_tot = np.zeros(n_va, dtype=bool)

            # 2. Strictly D_{-k}-only prespecified-stratum RMST support check
            if ps_arr is not None:
                ps_tr = ps_arr[f.train]
                ps_va = ps_arr[f.valid]
                for sv in sorted(set(ps_tr.tolist())):
                    m_tr_s = ps_tr == sv
                    m_tr_sa = m_tr_s & ma_tr
                    if int(np.sum(m_tr_sa)) < min_at_risk_h:
                        continue
                    ts_a = t_tr[m_tr_sa]
                    es_a = ev_tr[m_tr_sa]
                    hc_s = bool(np.any((es_a == 0) & (ts_a < 1.0 - 1e-12)))
                    gs_a = float(km_censor_survival_at(ts_a, es_a, 1.0))
                    nrs_a = int(np.sum(ts_a >= 1.0 - 1e-12))
                    if hc_s and (gs_a < g_min_threshold or nrs_a < min_at_risk_h):
                        m_va_s = ps_va == sv
                        leaves_k.append((m_tr_s, m_va_s))
                        u_tr_tot |= m_tr_s
                        u_va_tot |= m_va_s

            # 3. Strictly D_{-k}-only learned follow-up support partition
            fu_tr, fu_va, _ = _fit_fold_local_arm_partition(
                f, a_tr, t_tr, ev_tr, arm, interaction_screen=interaction_screen
            )
            if bool(np.any(fu_tr)):
                leaves_k.append((fu_tr, fu_va))
                u_tr_tot |= fu_tr
                u_va_tot |= fu_va

            fp_by_arm[arm][k_id] = (u_tr_tot, u_va_tot)
            wl_by_arm[arm][k_id] = leaves_k

    return fp_by_arm[0], fp_by_arm[1], wl_by_arm[0], wl_by_arm[1]


def screen_followup_support(
    study: FactualStudy,
    a: np.ndarray,
    t_norm: np.ndarray,
    event: np.ndarray,
    *,
    folds: np.ndarray,
    encounter_mode: EncounterMode = "off",
    encounter_rich: bool = False,
    interaction_screen: bool = False,
    compute_fold_partitions: bool = True,
) -> FollowupScreen:
    """Supplement the standard V3.5 checks. Use only validated RMST inputs."""
    if not isinstance(encounter_mode, str) or encounter_mode not in ENCOUNTER_MODES:
        raise ValueError(f"Unknown encounter_mode {encounter_mode!r}")
    if not isinstance(encounter_rich, bool):
        raise ValueError(f"encounter_rich must be a bool, got {encounter_rich!r}")
    if not isinstance(interaction_screen, bool):
        raise ValueError(f"interaction_screen must be a bool, got {interaction_screen!r}")
    h = float(study.rmst_horizon)
    t = np.clip(t_norm, 0.0, 1.0)
    t[t >= 1.0 - 1e-12] = 1.0
    censored = (event == 0) & (t < 1.0)
    tied = bool(np.any(np.diff(np.sort(t[censored])) <= 1e-12))
    family_size = _INTERACTION_MULTIPLICITY if interaction_screen else _MULTIPLICITY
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
        "family_size": family_size,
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
        study,
        folds,
        encounter_mode=encounter_mode,
        encounter_rich=encounter_rich,
        include_multimodal=interaction_screen,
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
        if not interaction_screen:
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
                p_adj = min(1.0, family_size * raw)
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
                    strongest = (
                        summary,
                        group,
                        p,
                        withdrawn,
                        observed,
                        upper >= cut,
                        lower >= cut,
                        None,
                        None,
                    )
        else:
            for fraction in _LANDMARKS:
                v = fraction + 1e-12
                withdrawn = ma & (t <= v) & censored
                observed = ma & (t > v)
                if min(withdrawn.sum(), observed.sum()) < _MIN_COUNT:
                    continue
                start = fraction - _VISIT_WINDOW
                recent: np.ndarray | None = None
                if tied:
                    recent = withdrawn if start <= 0 else withdrawn & (t > start + 1e-12)
                    # Exact mathematical skip: recent & group is a subset of recent.
                    if int(recent.sum()) < _MIN_COUNT:
                        continue
                lin_had_cand = False
                for fam_name in ("linear", "block_index_gbdt2"):
                    if (
                        fam_name == "block_index_gbdt2"
                        and (not tied)
                        and (fraction not in _CONTINUOUS_GBDT_LANDMARKS)
                        and (not lin_had_cand)
                    ):
                        continue
                    try:
                        cand = _evaluate_fold_local_family(
                            family_name=fam_name,
                            data=data,
                            folds=folds,
                            arm=arm,
                            ma=ma,
                            t=t,
                            event=event,
                            censored=censored,
                            fraction=fraction,
                            v=v,
                            withdrawn=withdrawn,
                            observed=observed,
                            tied=tied,
                            recent=recent,
                            start=start,
                            family_size=family_size,
                        )
                    except _Nonconvergence:
                        diag["n_solver_failures"] += 1
                        continue
                    diag["n_arm_landmarks_fitted"] += 1
                    if cand is None:
                        continue
                    if fam_name == "linear":
                        lin_had_cand = True
                    summary, group, margin, q_possible, q_definite, f_parts, g_oof = cand
                    sufficient = bool(summary.pop("_sufficient"))
                    p_adj = float(summary["adjusted_timing_p"])
                    g = float(summary["censor_survival_at_landmark"])
                    impact_tot = float(summary["target_impact_fraction"])
                    diag["n_timing_tests"] += 1
                    best = diag["best_by_arm"][f"arm{arm}"]
                    if best is None or p_adj < best["adjusted_timing_p"]:
                        diag["best_by_arm"][f"arm{arm}"] = summary
                    if (
                        not sufficient
                        or p_adj >= _ALPHA
                        or g >= _G_FLOOR
                        or impact_tot < _MIN_IMPACT
                    ):
                        continue
                    diag["n_warning_landmarks"] += 1
                    if strongest is None or p_adj < strongest[0]["adjusted_timing_p"]:
                        strongest = (
                            summary,
                            group,
                            margin,
                            withdrawn,
                            observed,
                            q_possible,
                            q_definite,
                            f_parts,
                            g_oof,
                        )

        if strongest is None:
            continue
        (
            summary,
            group,
            score_for_interior,
            withdrawn,
            observed,
            possible,
            definite_hit,
            direct_f_parts,
            direct_g_oof,
        ) = strongest
        cell = group & ma
        # Corroborate the loss in the higher-risk half, away from the score
        # boundary. One person cannot supply an empirical tail variance. A
        # single observed post-landmark restricted outcome vetoes withholding.
        # This is an empirical precaution, not a second calibrated test.
        interior_cut = float(np.median(score_for_interior[group & (withdrawn | observed)]))
        interior = cell & (score_for_interior >= interior_cut)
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
        if not withhold:
            advisory |= possible
            continue
        warning |= possible
        definite |= definite_hit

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
        if not compute_fold_partitions:
            continue
        if interaction_screen:
            # Audit #2a P0-01: export strictly D_{-k}-local fold partitions (winning family,
            # landmark, cutoff, and corroboration selected independently inside each f.train,
            # with ZERO contact with f.valid treatment, censoring, or event outcomes!).
            f_parts_loc: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            g_oof_loc = np.zeros(len(t), dtype=bool)
            for f_k in data:
                k_id = int(folds[f_k.valid[0]])
                ut_k, uv_k, _ = _fit_fold_local_arm_partition(
                    f_k,
                    a[f_k.train],
                    t[f_k.train],
                    event[f_k.train],
                    arm,
                    interaction_screen=True,
                )
                f_parts_loc[k_id] = (ut_k, uv_k)
                g_oof_loc[f_k.valid] = uv_k
            result.oof_masks[arm] = g_oof_loc
            result.fold_partitions[arm] = f_parts_loc
        else:
            g_oof, f_parts = _oof_group_for_hit(data, folds, score_for_interior, withdrawn, observed)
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
