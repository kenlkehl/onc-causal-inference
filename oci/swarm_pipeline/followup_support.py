"""Conditional withdrawal-timing screen for RMST follow-up.

The subgroup learner sees only coarse status at each fixed landmark. For
continuous times, test the timing conditional on that status. For tied
withdrawals, test for excess losses during a fixed visit interval in held-out
patients. Neither test establishes a structural zero in follow-up probability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binom, hypergeom, ksone, norm

from .encounter_features import ENCOUNTER_MODES, EncounterMode, fit_encounter_features
from .observed_variation import observed_variation
from .phrase_factors import fit_sentence_factors, sentence_set
from .round3_components import effective_supported_horizon, group_km_times, km_censor_survival_at
from .schema import FactualStudy, PatientHistory

# Cover the interior of [0, H] at the existing 32-bin RMST resolution.
_LANDMARKS = tuple(i / 32 for i in range(1, 32))
_MULTIPLICITY = 2 * len(_LANDMARKS)
_INTERACTION_MULTIPLICITY = 4 * len(_LANDMARKS)
_CONTINUOUS_GBDT_LANDMARKS = frozenset(i / 32 for i in (4, 8, 12, 16, 20, 24, 28))
# Two grid steps cover one full bin before a visit falling between landmarks.
_VISIT_WINDOW = 2 / 32
# Round 10 Track B2 compact 8-landmark grid (covers early, mid, and late walls up to 30/32)
_R10_LANDMARKS = tuple(i / 32 for i in (4, 8, 12, 16, 20, 24, 28, 30))
_R10_MULTIPLICITY = 4 * len(_R10_LANDMARKS)
_R10_VISIT_WINDOW = 4 / 32
_R10_MIN_COUNT = 10
_R10_MIN_IMPACT = 0.008
# Round 11 Track B (R11-06): 4 structural anchors + 4 censoring-quantile landmarks (exact cardinality 8)
_R11_ANCHOR_LANDMARKS = (0.25, 0.50, 0.75, 0.9375)
_R11_QUANTILE_PROBS = (0.35, 0.55, 0.75, 0.90)
_R11_QUANTILE_FALLBACK_SLOTS = (0.125, 0.375, 0.625, 0.875)
_R11_PAD_LANDMARKS = (0.125, 0.375, 0.625, 0.875, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125)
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
    query_spec: dict[str, Any] | None = None
    query_tnum_specs: list[Any] = field(default_factory=list)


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
    transform_spec: dict[str, Any] | None = None
    tnum_spec: Any = None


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


def _manual_design(
    x: np.ndarray,
    train: np.ndarray,
    *,
    return_spec: bool = False,
) -> tuple[Any, ...]:
    """Fit numeric scales, discrete levels and missing indicators on training rows.

    Use a symmetric ridge penalty on all indicators of a repeated, low-cardinality
    column. A single contrast suffices for two levels. A new level has no fitted
    effect, so return a mask for query sensitivity as well as the neutral code.
    """
    obs = np.isfinite(x)
    present = obs[train]
    count = present.sum(axis=0)
    n_tr = int(len(train))
    blocks = []
    unknown = []
    col_specs: list[dict[str, Any]] = []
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
            if return_spec:
                col_specs.append(
                    {
                        "col_idx": int(j),
                        "kind": "cat",
                        "levels": [float(v) for v in levels.tolist()],
                        "start": int(start),
                        "mean": [float(v) for v in mean.tolist()],
                        "count_eq_n": bool(int(count[j]) == n_tr),
                    }
                )
        else:
            seen = obs[:, j]
            mu_j = float(fitted.mean())
            block = np.where(seen, col - mu_j, 0.0)[:, None]
            if return_spec:
                col_specs.append(
                    {
                        "col_idx": int(j),
                        "kind": "cont",
                        "mean": mu_j,
                        "count_eq_n": bool(int(count[j]) == n_tr),
                    }
                )
        # Missingness observed during training has its own fitted indicator.
        unseen = ~seen & (obs[:, j] | (count[j] == len(train)))
        blocks.append(block)
        unknown.append(np.broadcast_to(unseen[:, None], block.shape))
    missing = (count > 0) & (count < len(train))
    miss_cols = [int(j) for j in np.flatnonzero(missing).tolist()]
    miss_rates = [float(count[j] / len(train)) for j in miss_cols]
    if np.any(missing):
        blocks.append(obs[:, missing] - count[missing] / len(train))
        unknown.append(np.zeros_like(blocks[-1], dtype=bool))
    if not blocks:
        empty_z = np.zeros((len(x), 0), dtype=np.float64)
        empty_u = np.zeros((len(x), 0), dtype=bool)
        if return_spec:
            return empty_z, empty_u, {"empty": True, "n_in": int(x.shape[1])}
        return empty_z, empty_u
    centered = np.column_stack(blocks)
    scale = np.sqrt(np.mean(np.square(centered[train]), axis=0))
    varying = np.isfinite(scale) & (scale > 0)
    # Stable summation order for the optimizer, even under column permutations.
    order = sorted(np.flatnonzero(varying), key=lambda j: centered[train, j].tobytes())
    result: np.ndarray = np.clip(centered[:, order] / scale[order], -5.0, 5.0)
    u_out = np.column_stack(unknown)[:, order]
    if return_spec:
        spec = {
            "empty": len(order) == 0,
            "n_in": int(x.shape[1]),
            "cols": col_specs,
            "missing_cols": miss_cols,
            "missing_rates": miss_rates,
            "order": [int(idx) for idx in order],
            "scale": [float(scale[idx]) for idx in order],
        }
        return result, u_out, spec
    return result, u_out


def _transform_manual_design_spec(
    spec: Mapping[str, Any] | None,
    x_new: np.ndarray | None,
    n_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Row-independent zero-n_ctx transform matching _manual_design bit-identically."""
    if spec is None or bool(spec.get("empty", True)) or n_rows == 0:
        d_out = 0 if (spec is None or bool(spec.get("empty", True))) else len(spec.get("order", ()))
        return np.zeros((n_rows, d_out), dtype=np.float64), np.zeros((n_rows, d_out), dtype=bool)
    if x_new is None or x_new.ndim != 2 or x_new.shape[0] != n_rows:
        d_out = len(spec["order"])
        return np.zeros((n_rows, d_out), dtype=np.float64), np.ones((n_rows, d_out), dtype=bool)
    obs = np.isfinite(x_new)
    blocks: list[np.ndarray] = []
    unknown: list[np.ndarray] = []
    for cs in spec["cols"]:
        j = int(cs["col_idx"])
        col = np.asarray(x_new[:, j], dtype=np.float64)
        obs_j = obs[:, j]
        if cs["kind"] == "cat":
            levels = np.asarray(cs["levels"], dtype=np.float64)
            codes = _match_levels(col, levels)
            seen = codes >= 0
            start = int(cs["start"])
            values = codes[:, None] == np.arange(start, len(levels), dtype=np.int8)
            mean = np.asarray(cs["mean"], dtype=np.float64)
            block = np.where(seen[:, None], values - mean[None, :], 0.0)
        else:
            seen = obs_j
            block = np.where(seen, col - float(cs["mean"]), 0.0)[:, None]
        unseen = (~seen) & (obs_j | bool(cs["count_eq_n"]))
        blocks.append(block)
        unknown.append(np.broadcast_to(unseen[:, None], block.shape))
    miss_cols = spec.get("missing_cols", ())
    if miss_cols:
        miss_rates = np.asarray(spec["missing_rates"], dtype=np.float64)
        m_idx = np.asarray(miss_cols, dtype=np.int64)
        m_blk = obs[:, m_idx].astype(np.float64) - miss_rates[None, :]
        blocks.append(m_blk)
        unknown.append(np.zeros_like(m_blk, dtype=bool))
    centered = np.column_stack(blocks)
    order = np.asarray(spec["order"], dtype=np.int64)
    scale = np.asarray(spec["scale"], dtype=np.float64)
    z_out = np.clip(centered[:, order] / scale[None, :], -5.0, 5.0)
    u_out = np.column_stack(unknown)[:, order]
    return z_out, u_out


def _fit_sentence_factor_spec(train_sets: Sequence[frozenset[str]]) -> dict[str, Any] | None:
    """Capture strictly O(vocab)-sized sentence factor projection (ZERO n_ctx rows)."""
    from collections import Counter
    from .phrase_factors import _incidence, _pca_directions

    n_obs = sum(bool(row) for row in train_sets)
    freq = Counter(s for row in train_sets for s in row)
    minimum = max(3, int(np.ceil(n_obs * 0.005)))
    candidates = [s for s, count in freq.items() if minimum <= count <= n_obs - minimum]
    if n_obs < 16 or len(candidates) < 2:
        return None
    candidates.sort(key=lambda s: (-freq[s], s))
    vocab_list = candidates[:512]
    vocab = {s: j for j, s in enumerate(vocab_list)}
    tr = _incidence(train_sets, vocab)
    present = tr.any(axis=1)
    n_obs = int(present.sum())
    mean = tr[present].mean(axis=0)
    varying = (mean > 0.0) & (mean < 1.0)
    if n_obs < 16 or varying.sum() < 2:
        return None
    kept_idx = np.flatnonzero(varying)
    vocab_kept = [vocab_list[int(j)] for j in kept_idx.tolist()]
    mean_k = mean[varying]
    sd_k = np.sqrt(mean_k * (1.0 - mean_k))
    raw = tr[:, varying]
    counts = raw.sum(axis=0)
    denom = np.sqrt(counts * (n_obs - counts))
    cross = n_obs * (raw.T @ raw) - np.outer(counts, counts)
    weights = _pca_directions(cross / np.outer(denom, denom), n_obs)
    if weights.shape[1] == 0:
        return None
    tol = (
        np.finfo(weights.dtype).eps
        * max(n_obs, len(weights))
        * np.max(np.abs(weights), axis=0)
    )
    weights[np.abs(weights) <= tol] = 0.0
    return {
        "vocab": vocab_kept,
        "mean": [float(v) for v in mean_k.tolist()],
        "sd": [float(v) for v in sd_k.tolist()],
        "weights": [[float(x) for x in row] for row in weights.tolist()],
    }


def _transform_sentence_factor_spec(
    spec: Mapping[str, Any] | None,
    eval_sets: Sequence[frozenset[str]],
) -> tuple[np.ndarray, np.ndarray]:
    """Row-independent sentence-factor transform matching fit_sentence_factors bit-identically."""
    n_rows = len(eval_sets)
    if spec is None:
        return np.zeros((n_rows, 0), dtype=np.float64), np.zeros((n_rows, 0), dtype=bool)
    from .phrase_factors import _incidence

    vocab_list = list(spec["vocab"])
    weights = np.asarray(spec["weights"], dtype=np.float64)
    p = int(weights.shape[1]) if weights.ndim == 2 else 0
    if n_rows == 0 or p == 0:
        return np.zeros((n_rows, p), dtype=np.float64), np.zeros((n_rows, p), dtype=bool)
    vocab = {str(s): j for j, s in enumerate(vocab_list)}
    ev = _incidence(eval_sets, vocab)
    mean = np.asarray(spec["mean"], dtype=np.float64)
    sd = np.asarray(spec["sd"], dtype=np.float64)
    ze = (ev - mean[None, :]) / sd[None, :]
    used = weights != 0.0
    eval_known = (ev > 0.0) @ used
    scores = np.clip(
        np.einsum("ij,jk->ik", np.ascontiguousarray(ze), weights, optimize=False),
        -5.0,
        5.0,
    )
    z_out = np.where(eval_known, scores, 0.0)
    return z_out, ~eval_known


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
    *,
    return_spec: bool = False,
) -> tuple[Any, ...]:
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
        z0 = np.zeros((n_tot, 0), dtype=np.float64)
        u0 = np.zeros((n_tot, 0), dtype=bool)
        if return_spec:
            return z0, u0, None
        return z0, u0
    keys = sorted(keys_set)
    all_h = raw_ctx + raw_q
    mat = np.full((n_tot, len(keys)), np.nan, dtype=np.float64)
    for row_idx, h in enumerate(all_h):
        stream_maps = {"labs": h.labs, "vitals": h.vitals, "pros": h.pros}
        for col_idx, (stream, name) in enumerate(keys):
            mapping = stream_maps[stream]
            if mapping and name in mapping:
                mat[row_idx, col_idx] = _latest_finite_value(mapping[name])
    if return_spec:
        z_ts, u_ts, d_spec = _manual_design(mat, train, return_spec=True)
        return z_ts, u_ts, {"keys": [[str(s), str(nm)] for s, nm in keys], "design": d_spec}
    return _manual_design(mat, train)


def _modality_presence_design(
    raw_ctx: tuple[PatientHistory, ...],
    raw_q: tuple[PatientHistory, ...],
    train: np.ndarray,
    *,
    return_spec: bool = False,
) -> tuple[Any, ...]:
    """Training-only stream-presence indicators across clinical history modalities."""
    all_h = raw_ctx + raw_q
    n_tot = len(all_h)
    if not n_tot:
        z0 = np.zeros((0, 0), dtype=np.float64)
        u0 = np.zeros((0, 0), dtype=bool)
        if return_spec:
            return z0, u0, None
        return z0, u0
    mat = np.zeros((n_tot, 6), dtype=np.float64)
    for row_idx, h in enumerate(all_h):
        mat[row_idx, 0] = 1.0 if h.notes else 0.0
        mat[row_idx, 1] = 1.0 if h.labs else 0.0
        mat[row_idx, 2] = 1.0 if h.vitals else 0.0
        mat[row_idx, 3] = 1.0 if h.pros else 0.0
        mat[row_idx, 4] = 1.0 if h.encounters else 0.0
        mat[row_idx, 5] = 1.0 if h.encounters is None else 0.0
    if return_spec:
        return _manual_design(mat, train, return_spec=True)
    return _manual_design(mat, train)


def _make_folds(
    study: FactualStudy,
    folds: np.ndarray,
    *,
    encounter_mode: EncounterMode = "off",
    encounter_rich: bool = False,
    include_multimodal: bool = False,
    num_cache: Any | None = None,
    num_km_kwargs: Mapping[str, Any] | None = None,
    capture_transform_specs: bool = False,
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
        t_spec: dict[str, Any] | None = {"blocks_order": []} if capture_transform_specs else None
        tnum_model_k: Any = None
        if capture_transform_specs:
            z, unknown, man_spec = _manual_design(x, train, return_spec=True)
        else:
            z, unknown = _manual_design(x, train)
            man_spec = None
        zt, zv, zq = z[train], z[valid], z[n:]
        unknown_manual = _missing_groups(unknown[n:])
        fold_blocks: list[tuple[str, int, int, tuple[tuple[np.ndarray, np.ndarray], ...]]] = []
        if zt.shape[1] > 0:
            fold_blocks.append(("manual", 0, zt.shape[1], unknown_manual))
            if t_spec is not None:
                t_spec["manual"] = man_spec
                t_spec["blocks_order"].append("manual")
        ts_start = zt.shape[1]
        n_ts = 0
        unknown_ts: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
        mod_start = zt.shape[1]
        n_mod = 0
        unknown_mod: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
        if include_multimodal and use_hist:
            if capture_transform_specs:
                z_ts, u_ts, ts_spec = _ts_design(raw_ctx, raw_q, train, return_spec=True)
            else:
                z_ts, u_ts = _ts_design(raw_ctx, raw_q, train)
                ts_spec = None
            n_ts = z_ts.shape[1]
            if n_ts:
                ts_start = zt.shape[1]
                zt = np.column_stack((zt, z_ts[train]))
                zv = np.column_stack((zv, z_ts[valid]))
                zq = np.column_stack((zq, z_ts[n:]))
                unknown_ts = _missing_groups(u_ts[n:])
                fold_blocks.append(("ts", ts_start, ts_start + n_ts, unknown_ts))
                if t_spec is not None:
                    t_spec["ts"] = ts_spec
                    t_spec["blocks_order"].append("ts")
            if capture_transform_specs:
                z_mod, u_mod, mod_spec = _modality_presence_design(raw_ctx, raw_q, train, return_spec=True)
            else:
                z_mod, u_mod = _modality_presence_design(raw_ctx, raw_q, train)
                mod_spec = None
            n_mod = z_mod.shape[1]
            if n_mod:
                mod_start = zt.shape[1]
                zt = np.column_stack((zt, z_mod[train]))
                zv = np.column_stack((zv, z_mod[valid]))
                zq = np.column_stack((zq, z_mod[n:]))
                unknown_mod = _missing_groups(u_mod[n:])
                fold_blocks.append(("mod", mod_start, mod_start + n_mod, unknown_mod))
                if t_spec is not None:
                    t_spec["mod"] = mod_spec
                    t_spec["blocks_order"].append("mod")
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
                if t_spec is not None:
                    t_spec["enc"] = {
                        "names": list(enc_map.names),
                        "groups": list(enc_map.groups),
                        "mode": str(enc_map._mode),
                        "terms": [[int(src), str(val)] for src, val in enc_map._terms],
                        "keep": [int(j) for j in enc_map._keep],
                        "means": [float(v) for v in enc_map._means],
                        "scales": [float(v) for v in enc_map._scales],
                        "rich": bool(enc_map._rich),
                        "pairs": [[str(a_p), str(b_p)] for a_p, b_p in enc_map._pairs],
                        "rate_priors": [float(v) for v in enc_map._rate_priors],
                        "state_has_nan": {
                            str(st_k): [bool(b) for b in arr_v.tolist()]
                            for st_k, arr_v in state_has_nan.items()
                        },
                    }
                    t_spec["blocks_order"].append("enc")
        missing_groups: tuple[tuple[np.ndarray, np.ndarray], ...] = ()
        p = 0
        if ctx:
            tr_sets = [ctx[i] for i in train]
            ft, fe, _, known = fit_sentence_factors(
                tr_sets,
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
                if t_spec is not None:
                    t_spec["text"] = _fit_sentence_factor_spec(tr_sets)
                    t_spec["blocks_order"].append("text")
        if (
            include_multimodal
            and num_cache is not None
            and bool(getattr(num_cache, "active", False))
        ):
            from .neural_numeric import fit_transform_fold_num_km

            km_kw = dict(num_km_kwargs or {})
            if capture_transform_specs:
                km_kw["return_model"] = True
            fn_res = fit_transform_fold_num_km(
                num_cache.ctx,
                num_cache.query,
                train,
                valid,
                **km_kw,
            )
            if fn_res.Z_tr.shape[1] > 0:
                z_num_all = np.vstack([fn_res.Z_tr, fn_res.Z_va, fn_res.Z_q])
                if capture_transform_specs:
                    z_num_std, u_num, tnum_des = _manual_design(
                        z_num_all, np.arange(len(train), dtype=np.int64), return_spec=True
                    )
                else:
                    z_num_std, u_num = _manual_design(z_num_all, np.arange(len(train), dtype=np.int64))
                    tnum_des = None
                n_tnum = z_num_std.shape[1]
                if n_tnum > 0:
                    tnum_start = zt.shape[1]
                    n_tr_f = len(train)
                    n_va_f = len(valid)
                    zt = np.column_stack((zt, z_num_std[:n_tr_f]))
                    zv = np.column_stack((zv, z_num_std[n_tr_f : n_tr_f + n_va_f]))
                    zq = np.column_stack((zq, z_num_std[n_tr_f + n_va_f :]))
                    unknown_tnum = _missing_groups(u_num[n_tr_f + n_va_f :])
                    fold_blocks.append(("tnum", tnum_start, tnum_start + n_tnum, unknown_tnum))
                    if t_spec is not None:
                        t_spec["tnum"] = tnum_des
                        t_spec["blocks_order"].append("tnum")
                        tnum_model_k = getattr(fn_res, "fitted_model", None)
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
                transform_spec=t_spec,
                tnum_spec=tnum_model_k,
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
    min_count: int = _MIN_COUNT,
    prevalence_calibrated: bool = False,
) -> float | None:
    """Largest majority-withdrawal score prefix with near-exhaustion.

    Use only coarse status and context scores. Include tied scores together.
    The risk fraction here selects a candidate. Reverse KM is checked separately.
    """
    elig = withdrawn | observed
    if prevalence_calibrated:
        n_elig = int(elig.sum())
        if n_elig < int(min_count):
            return None
        p_bar = float(withdrawn[elig].sum()) / float(n_elig)
        p_min = min(0.85, p_bar + 0.05)
    else:
        p_min = 0.5
    idx = np.flatnonzero(elig & (p >= p_min))
    if len(idx) < int(min_count):
        return None
    idx = idx[np.argsort(-p[idx])]
    n = np.arange(1, len(idx) + 1)
    remaining = np.cumsum(observed[idx])
    end = np.r_[np.diff(p[idx]) != 0, True]
    if prevalence_calibrated:
        # Prefer the largest pure zero-residual prefix for the detection core so Signature 2
        # exhaustion and interior corroboration remain survivor-free on narrow walls; fall back
        # to cap_use=0.10 when boundary noise prevents an exact remaining==0 prefix.
        ok_pure = end & ((n - remaining) >= int(min_count)) & (remaining == 0)
        if ok_pure.any():
            return float(p[idx[ok_pure][-1]])
        cap_use = max(float(frac_cap), 0.10)
        g_cap = max(_G_FLOOR, cap_use)
        ok = (
            end
            & ((n - remaining) >= int(min_count))
            & (remaining <= np.maximum(1, cap_use * n))
            & (remaining <= g_cap * n)
        )
        return float(p[idx[ok][-1]]) if ok.any() else None
    ok = (
        end
        & ((n - remaining) >= int(min_count))
        & (remaining <= np.maximum(1, float(frac_cap) * n))
        & (remaining <= _G_FLOOR * n)
    )
    return float(p[idx[ok][-1]]) if ok.any() else None


def _bayes_wall_boundary_cut(
    p_in: np.ndarray,
    w_tr: np.ndarray,
    o_tr: np.ndarray,
    core_cut: float,
    *,
    beta: float = 0.50,
) -> float:
    """Strictly training-local Bayes posterior wall boundary cut below a detected core cut.

    Given an inner-OOF withdrawal probability vector ``p_in`` on training rows ``D_{-k}``
    and a high-purity core cut ``core_cut``, estimates the complement withdrawal rate
    ``q_comp`` on ``p_in < 0.5`` and scans downward along sorted eligible rows down to
    the Bayes posterior midpoint ``tau_min = max(0.55, q_comp + beta * (1 - q_comp))``,
    stopping at the natural phase transition where a local 14-row window's observed rate
    exceeds ``0.45 * (1 - q_comp)`` or cumulative observed rate exceeds
    ``min(0.18, 0.28 * (1 - q_comp))``. Never raises the cut above ``core_cut``.
    """
    elig = w_tr | o_tr
    if not np.any(elig):
        return float(core_cut)
    below = elig & (p_in < 0.5)
    q_comp = float(w_tr[below].mean()) if int(below.sum()) >= 10 else float(w_tr[elig].mean())
    tau_min = max(0.55, q_comp + float(beta) * (1.0 - q_comp))
    if float(core_cut) <= tau_min:
        return float(core_cut)
    idx = np.flatnonzero(elig & (p_in >= tau_min))
    if len(idx) == 0:
        return float(core_cut)
    idx = idx[np.argsort(-p_in[idx])]
    obs_seq = o_tr[idx].astype(np.float64)
    max_loc_obs = 0.45 * (1.0 - q_comp)
    w_len = 14
    stop_pos = len(idx)
    if len(idx) >= w_len:
        win_obs = np.convolve(obs_seq, np.ones(w_len, dtype=np.float64), mode="valid") / float(w_len)
        bad = np.flatnonzero(win_obs > max_loc_obs)
        if len(bad):
            stop_pos = int(bad[0]) + w_len // 2
    n_seq = np.arange(1, len(idx) + 1, dtype=np.float64)
    cum_obs = np.cumsum(obs_seq) / n_seq
    max_cum = min(0.18, 0.28 * (1.0 - q_comp))
    end = np.r_[np.diff(p_in[idx]) != 0, True]
    ok = end & (np.arange(len(idx)) < stop_pos) & (cum_obs <= max_cum)
    if not ok.any():
        return float(core_cut)
    return float(min(float(core_cut), float(p_in[idx[ok][-1]])))


def _r11_adaptive_landmarks(t_arm_cens: np.ndarray) -> tuple[float, ...]:
    """Build exact-cardinality-8 censoring-quantile adaptive landmarks in (0, 1) (R11-06).

    Combines 4 fixed structural anchors {0.25, 0.50, 0.75, 0.9375} with 4 empirical
    censoring-time quantiles {0.35, 0.55, 0.75, 0.90} clipped to [0.125, 0.96875] and
    snapped to the 1/64 grid. Depends strictly on marginal arm censoring times (zero
    covariate contact), preserving exact multiplicity 4 * 8 = 32, exact treatment-swap
    equivariance, and exact RMST horizon-scale invariance.
    """
    vals: list[float] = list(_R11_ANCHOR_LANDMARKS)
    tc = np.asarray(t_arm_cens, dtype=np.float64)
    tc = tc[np.isfinite(tc) & (tc > 0.0) & (tc < 1.0)]
    if tc.size >= 8:
        for q in _R11_QUANTILE_PROBS:
            vq = float(np.clip(float(np.quantile(tc, q)), 0.125, 0.96875))
            snapped = round(vq * 64.0) / 64.0
            if not any(abs(snapped - ex) <= 1e-9 for ex in vals):
                vals.append(snapped)
    for pad in _R11_PAD_LANDMARKS:
        if len(vals) >= 8:
            break
        if not any(abs(pad - ex) <= 1e-9 for ex in vals):
            vals.append(pad)
    return tuple(sorted(vals[:8]))


def _r11_adaptive_landmark_slots(t_arm_cens: np.ndarray) -> tuple[float, ...]:
    """Build explicit-slot 8-landmark tuple strictly from one training fold's arm censoring times (R11-06).

    Slots 0..3 are fixed structural anchors ``(0.25, 0.50, 0.75, 0.9375)`` identical across folds;
    slots 4..7 are marginal arm censoring quantiles ``(0.35, 0.55, 0.75, 0.90)`` clipped to
    ``[0.125, 0.96875]`` and snapped to the ``1/64`` grid (or fixed fallback slots
    ``(0.125, 0.375, 0.625, 0.875)`` when fewer than 8 finite interior censoring times exist).
    Preserves an explicit 1-to-1 candidate correspondence across folds with zero held-out contact.
    """
    tc = np.asarray(t_arm_cens, dtype=np.float64)
    tc = tc[np.isfinite(tc) & (tc > 0.0) & (tc < 1.0)]
    if tc.size >= 8:
        q_slots = tuple(
            round(float(np.clip(float(np.quantile(tc, q)), 0.125, 0.96875)) * 64.0) / 64.0
            for q in _R11_QUANTILE_PROBS
        )
    else:
        q_slots = _R11_QUANTILE_FALLBACK_SLOTS
    return _R11_ANCHOR_LANDMARKS + q_slots


def _cusum_wall_boundary_cut(
    p_in: np.ndarray,
    w_tr: np.ndarray,
    o_tr: np.ndarray,
    core_cut: float,
) -> float:
    """Exact Bernoulli CUSUM profile-likelihood boundary cut below a detected core cut (R11-06).

    Replaces the fixed 14-row moving-average boxcar with the exact two-state Neyman-Pearson
    log-likelihood-ratio peak along descending inner-OOF scores (monotone rank-invariant,
    zero window-lag bias across all wall sizes). Never raises the cut above ``core_cut``.
    """
    elig = w_tr | o_tr
    if not np.any(elig):
        return float(core_cut)
    below = elig & (p_in < min(0.5, float(core_cut)))
    q_comp = float(w_tr[below].mean()) if int(below.sum()) >= 10 else float(w_tr[elig].mean())
    q_comp = float(np.clip(q_comp, 0.0, 0.90))
    tau_min = max(0.50, q_comp + 0.45 * (1.0 - q_comp))
    if float(core_cut) <= tau_min:
        return float(core_cut)
    idx = np.flatnonzero(elig & (p_in >= tau_min))
    if len(idx) == 0:
        return float(core_cut)
    idx = idx[np.argsort(-p_in[idx], kind="mergesort")]
    in_core = p_in[idx] >= float(core_cut)
    if not np.any(in_core):
        return float(core_cut)
    j_core = int(np.flatnonzero(in_core)[-1])

    theta_in = min(0.995, max(0.94, 1.0 - 0.08 * (1.0 - q_comp)))
    theta_out = min(theta_in - 0.05, max(q_comp, 0.02))
    llr_w = math.log(theta_in / theta_out)
    llr_o = math.log((1.0 - theta_in) / (1.0 - theta_out))

    w_seq = w_tr[idx]
    o_seq = o_tr[idx].astype(np.float64)
    lam = np.cumsum(np.where(w_seq, llr_w, llr_o))
    n_seq = np.arange(1, len(idx) + 1, dtype=np.float64)
    cum_obs = np.cumsum(o_seq) / n_seq
    max_cum = min(0.08, 0.16 * (1.0 - q_comp))
    end = np.r_[np.diff(p_in[idx]) != 0, True]
    ok = end & (np.arange(len(idx)) >= j_core) & (cum_obs <= max_cum)
    if not np.any(ok):
        return float(core_cut)
    ok_idx = np.flatnonzero(ok)
    best_pos = int(ok_idx[int(np.argmax(np.round(lam[ok_idx], 10)))])
    return float(min(float(core_cut), float(p_in[idx[best_pos]])))


def _corroborate_wall_withhold(
    *,
    t_int: np.ndarray,
    ev_int: np.ndarray,
    n_elig_int: int,
    n_rem_int: int,
    n_res_int: int,
    t_det: np.ndarray,
    ev_det: np.ndarray,
    n_elig_det: int,
    n_res_det: int,
    t_comp: np.ndarray,
    ev_comp: np.ndarray,
    n_elig_comp: int,
    k_obs_comp: int,
    fraction: float,
    p_strong_adj: float,
    r10_active: bool,
    r11_active: bool,
) -> tuple[bool, float]:
    """Two-clause interior corroboration for structural RMST follow-up wall withholding.

    Clause 1 (legacy pure core, unchanged for R9/R10): zero resolved post-landmark
    outcomes in interior + empirical horizon exhaustion.
    Clause 2 (R11-06 statistical contamination-tolerant exhaustion): allows <= max(1, 5%)
    boundary outliers in interior ONLY when strong held-out enrichment (p_adj < 0.01),
    zero patients reaching H in interior, G_KM(H^-|int) < 0.06, n_cens_int >= 8,
    healthy complement G_KM(H^-|comp) >= 0.25, q_null >= 0.08, and exact competing-risks
    binomial depletion p <= 0.005 ALL hold simultaneously.
    """
    g_end_int = km_censor_survival_at(t_int, ev_int, 1.0) if len(t_int) > 0 else 1.0
    clause1 = bool(
        (n_rem_int <= 1 and n_res_int == 0 and g_end_int == 0.0)
        or (
            r10_active
            and n_rem_int == 0
            and n_res_int == 0
            and _is_horizon_exhausted_sub(t_int, ev_int, min_cens=5)
        )
    )
    if clause1 or (not r11_active):
        return clause1, float(g_end_int)
    if len(t_int) < 8 or float(p_strong_adj) >= 0.01:
        return False, float(g_end_int)
    n_h_int = int(np.sum(t_int >= 1.0 - 1e-12))
    n_cens_int = int(np.sum((ev_int == 0) & (t_int < 1.0 - 1e-12)))
    if n_h_int > 0 or g_end_int >= 0.06 or n_cens_int < 8:
        return False, float(g_end_int)
    max_res_int = max(1, int(0.05 * max(int(n_elig_int), 0)))
    if int(n_res_int) > max_res_int:
        return False, float(g_end_int)
    g_h_comp = km_censor_survival_at(t_comp, ev_comp, 1.0) if len(t_comp) > 0 else 0.0
    if g_h_comp < 0.25 or int(n_elig_comp) <= 0:
        return False, float(g_end_int)
    g_comp_v = km_censor_survival_at(t_comp, ev_comp, fraction) if len(t_comp) > 0 else 0.0
    q_comp = float(k_obs_comp) / float(n_elig_comp)
    s_hat = max(0.05, _km_event_survival_at(t_det, ev_det, fraction)) if len(t_det) > 0 else 0.05
    g0 = min(0.25, 0.50 * float(g_comp_v))
    q_null = min((s_hat * g0) / max(s_hat * g0 + (1.0 - g0), 1e-12), 0.50 * q_comp)
    if q_null < 0.08:
        return False, float(g_end_int)
    p_b_det = (
        float(binom.cdf(int(n_res_det), int(n_elig_det), float(q_null)))
        if int(n_elig_det) > 0
        else 1.0
    )
    p_b_int = (
        float(binom.cdf(int(n_res_int), int(n_elig_int), float(q_null)))
        if int(n_elig_int) > 0
        else 1.0
    )
    return bool(p_b_det <= 0.005 or p_b_int <= 0.005), float(g_end_int)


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


def _km_event_survival_at(t_norm: np.ndarray, ev: np.ndarray, t_eval: float) -> float:
    """Kaplan-Meier event survival S(t_eval) under event-before-censoring tie order."""
    if len(t_norm) == 0:
        return 1.0
    t_g = group_km_times(t_norm)
    is_ev = (ev == 1) & (t_g < 1.0)
    if not np.any(is_ev):
        return 1.0
    times, counts = np.unique(t_g[is_ev], return_counts=True)
    # Failures precede withdrawals at a tie -> all rows with t_g >= ut are at risk.
    at_risk = len(t_g) - np.searchsorted(np.sort(t_g), times, side="left")
    s_curve = np.cumprod(1.0 - counts / np.maximum(at_risk, 1))
    end = int(np.searchsorted(times, float(t_eval) + 1e-12, side="right"))
    return float(s_curve[end - 1]) if end else 1.0


def _rev_logrank_stats_single_slice(
    t_arm: np.ndarray,
    ev_arm: np.ndarray,
    inside_arm: np.ndarray,
    v: float,
) -> tuple[float, float, float]:
    """Return ``(obs_minus_exp, var_sum, p_one_sided)`` for reverse log-rank up to v.

    Uses the event-before-censoring risk set matching ``_km_censor_curve``:
    at each unique censoring time ``ut <= v`` (with ``ut < 1.0``), patients at risk
    for censoring are those with ``t > ut`` OR ``(t == ut and ev == 0)``.
    Exact mean zero under ``C _|_ X`` for arbitrary differential event mortality ``S(t | X)``.
    """
    n_arm = len(t_arm)
    if n_arm < 4:
        return 0.0, 0.0, 1.0
    g_sub = np.asarray(inside_arm, dtype=bool)
    if not g_sub.any() or g_sub.all():
        return 0.0, 0.0, 1.0
    t_g = group_km_times(t_arm)
    ev_g = np.asarray(ev_arm, dtype=np.int8)
    is_c = (ev_g == 0) & (t_g < 1.0) & (t_g <= float(v))
    if not is_c.any():
        return 0.0, 0.0, 1.0
    obs_minus_exp = 0.0
    var_sum = 0.0
    for ut in np.unique(t_g[is_c]):
        at_risk = (t_g > ut) | ((t_g == ut) & (ev_g == 0))
        n_j = int(at_risk.sum())
        if n_j <= 1:
            continue
        n1_j = int((at_risk & g_sub).sum())
        if n1_j <= 0 or n1_j >= n_j:
            continue
        cens_j = is_c & (t_g == ut)
        d_j = int(cens_j.sum())
        if d_j <= 0 or d_j >= n_j:
            continue
        d1_j = int((cens_j & g_sub).sum())
        obs_minus_exp += float(d1_j) - float(d_j) * (float(n1_j) / float(n_j))
        var_sum += (
            float(n1_j)
            * float(n_j - n1_j)
            * float(d_j)
            * float(n_j - d_j)
            / (float(n_j) * float(n_j) * float(n_j - 1))
        )
    if var_sum <= 1e-12 or obs_minus_exp <= 0.0:
        return obs_minus_exp, var_sum, 1.0
    z_stat = obs_minus_exp / math.sqrt(var_sum)
    return obs_minus_exp, var_sum, float(min(1.0, max(0.0, norm.sf(z_stat))))


def _combine_stratified_rev_logrank(
    ome_list: Sequence[float],
    var_list: Sequence[float],
    tails: Sequence[float],
    *,
    se_inflation: float = 1.20,
) -> float:
    """Combine held-out fold reverse log-rank statistics via conservative stratified Mantel-Haenszel.

    Requires BOTH:
      1. Strict majority of folds (r = K // 2 + 1) independently show positive enrichment
         ``p_k < 0.05`` (prevents single-fold fluke triggers).
      2. Pooled stratified-by-fold Mantel-Haenszel z-statistic ``sum(O_k - E_k) / (c * sqrt(sum V_k))``
         with conservative overlapping-fold SE inflation ``c = 1.20`` (exceeding Nadeau-Bengio
         ``sqrt(1 + 1/(K-1)) = 1.118`` for K=5).
    Falls back to exact Markov majority-fold bound if majority corroboration fails.
    """
    k_n = len(tails)
    if k_n == 0:
        return 1.0
    st = sorted(float(min(1.0, max(0.0, p))) for p in tails)
    req = k_n // 2 + 1
    p_ruger = min(1.0, float(k_n) * st[req - 1] / float(req))
    n_pos_sig = sum(1 for ome, p in zip(ome_list, tails) if ome > 0.0 and p < 0.05)
    if n_pos_sig < req:
        return p_ruger
    tot_ome = float(sum(ome_list))
    tot_var = float(sum(max(v_k, 0.0) for v_k in var_list))
    if tot_var <= 1e-12 or tot_ome <= 0.0:
        return 1.0
    z_mh = tot_ome / (float(se_inflation) * math.sqrt(tot_var))
    p_mh = float(min(1.0, max(0.0, norm.sf(z_mh))))
    return min(p_ruger, p_mh)


def _rev_logrank_p_fold_local(
    data: list[_Fold],
    inside_by_fold: list[np.ndarray],
    ma: np.ndarray,
    t: np.ndarray,
    event: np.ndarray,
    v: float,
    *,
    v_by_fold: Sequence[float] | None = None,
) -> tuple[float, list[float]]:
    """Held-out stratified Mantel-Haenszel reverse log-rank test (zero validation cut search)."""
    omes: list[float] = []
    vs: list[float] = []
    tails: list[float] = []
    for fi, (fold, inside_va) in enumerate(zip(data, inside_by_fold)):
        arm_va = ma[fold.valid]
        rows = fold.valid[arm_va]
        inside_arm = np.asarray(inside_va[arm_va], dtype=bool)
        v_k = float(v_by_fold[fi]) if v_by_fold is not None else float(v)
        ome_k, var_k, p_k = _rev_logrank_stats_single_slice(t[rows], event[rows], inside_arm, v_k)
        omes.append(ome_k)
        vs.append(var_k)
        tails.append(p_k)
    return _combine_stratified_rev_logrank(omes, vs, tails), tails


def _inner_rev_logrank_p_from_oof(
    in_folds: np.ndarray,
    p_in: np.ndarray,
    cut_in: float,
    ma_tr: np.ndarray,
    t_tr: np.ndarray,
    ev_tr: np.ndarray,
    v: float,
    n_inner: int = 5,
) -> float:
    """Strictly training-internal reverse log-rank enrichment p-value across inner folds."""
    omes: list[float] = []
    vs: list[float] = []
    tails: list[float] = []
    for ki in range(n_inner):
        va_arm = (in_folds == ki) & ma_tr
        if int(va_arm.sum()) < 4:
            omes.append(0.0)
            vs.append(0.0)
            tails.append(1.0)
            continue
        inside_arm = p_in[va_arm] >= float(cut_in)
        ome_k, var_k, p_k = _rev_logrank_stats_single_slice(t_tr[va_arm], ev_tr[va_arm], inside_arm, v)
        omes.append(ome_k)
        vs.append(var_k)
        tails.append(p_k)
    return _combine_stratified_rev_logrank(omes, vs, tails)


def _is_horizon_exhausted_sub(
    t_sub: np.ndarray,
    ev_sub: np.ndarray,
    *,
    min_cens: int = 5,
) -> bool:
    """True iff subgroup has zero patients at risk at H and empirically exhausted censoring."""
    if len(t_sub) < 3:
        return False
    if int(np.sum(t_sub >= 1.0 - 1e-12)) > 0:
        return False
    g_h = km_censor_survival_at(t_sub, ev_sub, 1.0)
    if g_h == 0.0:
        return True
    # Event-before-censoring KM stays slightly > 0 when the single largest time is an event
    # (ev == 1, t < H) after >= min_cens earlier withdrawals with zero patients reaching H.
    n_cens = int(np.sum((ev_sub == 0) & (t_sub < 1.0 - 1e-12)))
    return bool(n_cens >= int(min_cens) and float(np.max(t_sub)) < 1.0 - 1e-12 and g_h < 0.12)


def _eval_signature2_exhaustion(
    *,
    p_rev_lr: float,
    family_size: int,
    t_arm_cell: np.ndarray,
    ev_arm_cell: np.ndarray,
    t_arm_core: np.ndarray,
    ev_arm_core: np.ndarray,
    t_arm_comp: np.ndarray,
    ev_arm_comp: np.ndarray,
    n_elig_cell: int,
    k_obs_cell: int,
    n_elig_comp: int,
    k_obs_comp: int,
    fraction: float,
    n_elig_core: int = 0,
    k_obs_core: int = 0,
    alpha_sig2: float = 0.025,
    alpha_binom: float = 0.05,
) -> tuple[bool, float, dict[str, Any]]:
    """Mortality-invariant Signature 2 conditional horizon-exhaustion check.

    Requires simultaneously:
      1. Reverse log-rank enrichment ``family_size * p_rev_lr < alpha_sig2``.
      2. Empirical horizon exhaustion in subgroup and D_{-k}-core:
         ``G_KM(H^- | cell) < _G_FLOOR`` AND ``_is_horizon_exhausted_sub(core)`` (zero at risk at H).
      3. Survival-adjusted boundary-depletion rejection against practical floor
         ``g0 = min(0.25, 0.50 * G_comp) >= 0.08`` with exact competing-risks floor
         ``q_null = min(S_hat * g0 / (S_hat * g0 + 1 - g0), 0.50 * q_comp) >= 0.05``
         on cell OR (when core is strictly survivor-free with >= 8 eligible rows) on core.
    """
    p_rev_adj = min(1.0, float(family_size) * float(p_rev_lr))
    g_h_cell = km_censor_survival_at(t_arm_cell, ev_arm_cell, 1.0)
    g_h_core = km_censor_survival_at(t_arm_core, ev_arm_core, 1.0) if len(t_arm_core) >= 3 else 1.0
    n_risk_h_core = int(np.sum(t_arm_core >= 1.0 - 1e-12)) if len(t_arm_core) >= 3 else 1
    core_exhausted = _is_horizon_exhausted_sub(t_arm_core, ev_arm_core, min_cens=5)
    g_comp = km_censor_survival_at(t_arm_comp, ev_arm_comp, fraction) if len(t_arm_comp) > 0 else 0.0
    q_comp = float(k_obs_comp) / float(n_elig_comp) if n_elig_comp > 0 else 0.0
    s_hat = max(0.05, _km_event_survival_at(t_arm_cell, ev_arm_cell, fraction))
    g0 = min(0.25, 0.50 * float(g_comp))
    q_null = min((s_hat * g0) / max(s_hat * g0 + (1.0 - g0), 1e-12), 0.50 * q_comp)
    p_binom = float(binom.cdf(int(k_obs_cell), int(n_elig_cell), float(q_null))) if (n_elig_cell > 0 and q_null > 0.0) else 1.0
    p_binom_core = (
        float(binom.cdf(int(k_obs_core), int(n_elig_core), float(q_null)))
        if (n_elig_core >= 8 and q_null > 0.0)
        else 1.0
    )
    binom_ok = bool(
        p_binom <= float(alpha_binom)
        or (int(k_obs_core) == 0 and int(n_elig_core) >= 8 and p_binom_core <= float(alpha_binom) and p_binom <= 0.20)
    )
    passed = bool(
        p_rev_adj < float(alpha_sig2)
        and g_h_cell < _G_FLOOR
        and core_exhausted
        and g0 >= 0.08
        and q_null >= 0.05
        and binom_ok
    )
    info = {
        "rev_logrank_p_raw": float(p_rev_lr),
        "rev_logrank_p_adj": float(p_rev_adj),
        "sig2_g_h_cell": float(g_h_cell),
        "sig2_g_h_core": float(g_h_core),
        "sig2_n_risk_h_core": int(n_risk_h_core),
        "sig2_g_comp": float(g_comp),
        "sig2_s_hat": float(s_hat),
        "sig2_g0": float(g0),
        "sig2_q_null": float(q_null),
        "sig2_binom_p": float(p_binom),
        "sig2_binom_p_core": float(p_binom_core),
        "sig2_passed": passed,
    }
    return passed, p_rev_adj, info


def _fit_eval_fold_linear_candidate(
    f: _Fold,
    w_tr: np.ndarray,
    o_tr: np.ndarray,
    elig_tr: np.ndarray,
    *,
    frac_cap: float = 0.04,
    min_count: int = _MIN_COUNT,
    prevalence_calibrated: bool = False,
    use_r11_followup_wall_sharp: bool = False,
) -> tuple[float | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float | None, float | None]:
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
            None,
            None,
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
    cut_k = (
        _core(
            p_in,
            w_tr,
            o_tr,
            frac_cap=frac_cap,
            min_count=min_count,
            prevalence_calibrated=prevalence_calibrated,
        )
        if inner_ok
        else None
    )
    if cut_k is None:
        return (
            None,
            np.zeros(n_tr, dtype=np.float64),
            np.zeros(n_va, dtype=np.float64),
            np.zeros(n_q, dtype=np.float64),
            np.zeros(n_q, dtype=np.float64),
            None,
            None,
        )
    in_core_mask = (p_in >= float(cut_k)) & elig_tr
    if np.any(in_core_mask):
        p_in_sel = p_in[in_core_mask]
        core_cut_k = float(np.quantile(p_in_sel, 0.25 if prevalence_calibrated else 0.50))
    else:
        core_cut_k = float(cut_k)
    bound_cut_k = (
        _cusum_wall_boundary_cut(p_in, w_tr, o_tr, float(cut_k))
        if use_r11_followup_wall_sharp
        else (
            _bayes_wall_boundary_cut(p_in, w_tr, o_tr, float(cut_k), beta=0.50)
            if prevalence_calibrated
            else float(cut_k)
        )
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
    if prevalence_calibrated and (not use_r11_followup_wall_sharp):
        tr_core_m = (p_tr_k >= float(cut_k)) & elig_tr
        if int(np.sum(tr_core_m)) >= 6:
            core_cut_k = max(core_cut_k, float(np.quantile(p_tr_k[tr_core_m], 0.25)))
    p_va_k = expit(np.einsum("ij,j->i", x_va_s, b_full[1:], optimize=False) + b_full[0]).round(10)
    if n_q == 0:
        return bound_cut_k, p_tr_k, p_va_k, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), core_cut_k, float(cut_k)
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
    return bound_cut_k, p_tr_k, p_va_k, expit(lo).round(10), expit(hi).round(10), core_cut_k, float(cut_k)


def _fit_bagged_depth2_gbdt(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    *,
    seeds: tuple[int, ...] = _GBDT_BAG_SEEDS,
    n_estimators: int = 55,
    max_depth: int = 2,
    num_leaves: int = 4,
    r10_leaf_floor: bool = False,
) -> list[Any]:
    """Deterministic depth-2/3 LightGBM ensemble for general cross-modality conjunctions."""
    from lightgbm import LGBMClassifier

    n_fit = len(y_fit)
    min_child = (
        max(6, min(10, n_fit // 15))
        if r10_leaf_floor
        else max(6, min(12, n_fit // 12))
    )
    sub_frac = 0.90 if r10_leaf_floor else 0.85
    col_frac = 1.0 if r10_leaf_floor else 0.85
    models: list[Any] = []
    for sd in seeds:
        clf = LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=0.08,
            max_depth=int(max_depth),
            num_leaves=int(num_leaves),
            min_child_samples=min_child,
            subsample=sub_frac,
            subsample_freq=1,
            colsample_bytree=col_frac,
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
    min_count: int = _MIN_COUNT,
    prevalence_calibrated: bool = False,
    use_r10_followup_wall: bool = False,
    use_r11_followup_wall_sharp: bool = False,
) -> tuple[float | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float | None, float | None]:
    """Strictly training-fitted symmetric block-index stacked depth-2/3 GBDT + leak-free cut_k."""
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
            None,
            None,
        )

    gbdt_depth = 3 if use_r10_followup_wall else 2
    gbdt_leaves = 6 if use_r10_followup_wall else 4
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
            Z_tr_i,
            y_i,
            seeds=(_GBDT_BAG_SEEDS[:2] if use_r10_followup_wall else (_GBDT_BAG_SEEDS[0],)),
            n_estimators=(45 if use_r10_followup_wall else 55),
            max_depth=gbdt_depth,
            num_leaves=gbdt_leaves,
            r10_leaf_floor=use_r10_followup_wall,
        )
        p_in[va_i] = _predict_bagged_gbdt(models_i, Z_va_i)

    cut_k = (
        _core(
            p_in,
            w_tr,
            o_tr,
            frac_cap=frac_cap,
            min_count=min_count,
            prevalence_calibrated=prevalence_calibrated,
        )
        if inner_ok
        else None
    )
    if cut_k is None:
        return (
            None,
            np.zeros(n_tr, dtype=np.float64),
            np.zeros(n_va, dtype=np.float64),
            np.zeros(n_q, dtype=np.float64),
            np.zeros(n_q, dtype=np.float64),
            None,
            None,
        )
    in_core_mask = (p_in >= float(cut_k)) & elig_tr
    if np.any(in_core_mask):
        p_in_sel = p_in[in_core_mask]
        core_cut_k = float(np.quantile(p_in_sel, 0.25 if use_r10_followup_wall else 0.50))
    else:
        core_cut_k = float(cut_k)
    bound_cut_k = (
        _cusum_wall_boundary_cut(p_in, w_tr, o_tr, float(cut_k))
        if use_r11_followup_wall_sharp
        else (
            _bayes_wall_boundary_cut(p_in, w_tr, o_tr, float(cut_k), beta=0.50)
            if use_r10_followup_wall
            else float(cut_k)
        )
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
            None,
            None,
        )
    models_full = _fit_bagged_depth2_gbdt(
        Z_fit,
        w_tr[elig_tr].astype(np.int32),
        n_estimators=(45 if use_r10_followup_wall else 55),
        max_depth=gbdt_depth,
        num_leaves=gbdt_leaves,
        r10_leaf_floor=use_r10_followup_wall,
    )
    p_tr_k = _predict_bagged_gbdt(models_full, Z_tr_all)
    if use_r10_followup_wall and (not use_r11_followup_wall_sharp):
        tr_core_m = (p_tr_k >= float(cut_k)) & elig_tr
        if int(np.sum(tr_core_m)) >= 6:
            core_cut_k = max(core_cut_k, float(np.quantile(p_tr_k[tr_core_m], 0.25)))
    p_va_k = _predict_bagged_gbdt(models_full, Z_va)
    p_q_lo_k, p_q_hi_k = _bracket_gbdt_queries(models_full, Z_q, F_q_lo, F_q_hi)
    return bound_cut_k, p_tr_k, p_va_k, p_q_lo_k, p_q_hi_k, core_cut_k, float(cut_k)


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
    use_r10_followup_wall: bool = False,
    use_r11_followup_wall_sharp: bool = False,
    fold_fractions: Sequence[float] | None = None,
    visit_window: float = _VISIT_WINDOW,
    slot_idx: int | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, tuple[np.ndarray, np.ndarray]], np.ndarray] | None:
    """Fit one fold-local candidate family strictly inside each f.train and score held-out folds."""
    n_tot = len(t)
    n_q = len(data[0].x_query)
    n_folds = len(data)
    required = n_folds // 2 + 1
    min_cnt_full = _R10_MIN_COUNT if use_r10_followup_wall else _MIN_COUNT
    min_cnt_tr = max(6, int(round(min_cnt_full * 0.65))) if use_r10_followup_wall else _MIN_COUNT
    min_imp = _R10_MIN_IMPACT if use_r10_followup_wall else _MIN_IMPACT
    per_fold_lm = fold_fractions is not None
    eligible_global = withdrawn | observed

    inside_by_fold: list[np.ndarray] = []
    group = np.zeros(n_tot, dtype=bool)
    detect_group = np.zeros(n_tot, dtype=bool)
    core_group = np.zeros(n_tot, dtype=bool)
    oof_score = np.zeros(n_tot, dtype=np.float64)
    q_lo_votes = np.zeros(n_q, dtype=np.int64)
    q_hi_votes = np.zeros(n_q, dtype=np.int64)
    active_cuts: list[float] = []
    active_fracs: list[float] = []
    fold_parts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    group_oof = np.zeros(n_tot, dtype=bool)

    withdrawn_oof = np.zeros(n_tot, dtype=bool) if per_fold_lm else withdrawn
    observed_oof = np.zeros(n_tot, dtype=bool) if per_fold_lm else observed
    recent_oof: np.ndarray | None = (np.zeros(n_tot, dtype=bool) if tied else None) if per_fold_lm else recent
    v_oof_row = np.ones(n_tot, dtype=np.float64) if per_fold_lm else None

    n_missed = 0
    max_missed = n_folds - required
    for fi, f in enumerate(data):
        k_id = int(folds[f.valid[0]])
        if per_fold_lm:
            assert fold_fractions is not None
            frac_k = float(fold_fractions[fi])
            v_k = frac_k + 1e-12
            # Strictly D_{-k}-local training masks & eligibility (ASTRA11-M2-P0-03: ZERO f.valid contact!)
            w_tr = ma[f.train] & (t[f.train] <= v_k) & censored[f.train]
            o_tr = ma[f.train] & (t[f.train] > v_k)
            elig_tr = w_tr | o_tr
            fold_elig_ok = min(int(w_tr.sum()), int(o_tr.sum())) >= min_cnt_tr
        else:
            frac_k = float(fraction)
            v_k = float(v)
            w_tr = withdrawn[f.train]
            o_tr = observed[f.train]
            elig_tr = eligible_global[f.train]
            fold_elig_ok = True

        if not fold_elig_ok:
            cut_k = None
            p_tr_k = np.zeros(len(f.train), dtype=np.float64)
            p_va_k = np.zeros(len(f.valid), dtype=np.float64)
            p_q_lo_k = np.zeros(n_q, dtype=np.float64)
            p_q_hi_k = np.zeros(n_q, dtype=np.float64)
            core_cut_k = None
            det_cut_k = None
        elif family_name == "linear":
            cut_k, p_tr_k, p_va_k, p_q_lo_k, p_q_hi_k, core_cut_k, det_cut_k = _fit_eval_fold_linear_candidate(
                f,
                w_tr,
                o_tr,
                elig_tr,
                frac_cap=0.05,
                min_count=min_cnt_tr,
                prevalence_calibrated=use_r10_followup_wall,
                use_r11_followup_wall_sharp=use_r11_followup_wall_sharp,
            )
        else:
            cut_k, p_tr_k, p_va_k, p_q_lo_k, p_q_hi_k, core_cut_k, det_cut_k = _fit_eval_fold_block_index_gbdt_candidate(
                f,
                w_tr,
                o_tr,
                elig_tr,
                frac_cap=0.06,
                min_count=min_cnt_tr,
                prevalence_calibrated=use_r10_followup_wall,
                use_r10_followup_wall=use_r10_followup_wall,
                use_r11_followup_wall_sharp=use_r11_followup_wall_sharp,
            )

        if per_fold_lm:
            assert v_oof_row is not None
            w_va_k = ma[f.valid] & (t[f.valid] <= v_k) & censored[f.valid]
            o_va_k = ma[f.valid] & (t[f.valid] > v_k)
            withdrawn_oof[f.valid] = w_va_k
            observed_oof[f.valid] = o_va_k
            v_oof_row[f.valid] = v_k
            if tied and recent_oof is not None:
                start_k = frac_k - float(visit_window)
                recent_oof[f.valid] = (
                    w_va_k if start_k <= 0 else (w_va_k & (t[f.valid] > start_k + 1e-12))
                )

        if cut_k is None:
            n_missed += 1
            if (not per_fold_lm) and n_missed > max_missed:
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
            active_fracs.append(float(frac_k))
            u_tr_k = p_tr_k >= float(cut_k)
            inside_va = p_va_k >= float(cut_k)
            group[f.valid] = inside_va
            if det_cut_k is not None:
                detect_group[f.valid] = p_va_k >= float(det_cut_k)
            if core_cut_k is not None:
                core_group[f.valid] = p_va_k >= float(core_cut_k)
            oof_score[f.valid] = p_va_k
            if n_q > 0:
                q_lo_votes += (p_q_lo_k >= float(cut_k)).astype(np.int64)
                q_hi_votes += (p_q_hi_k >= float(cut_k)).astype(np.int64)
            fold_parts[k_id] = (u_tr_k, inside_va)
            group_oof[f.valid] = inside_va
        inside_by_fold.append(inside_va)

    if len(active_cuts) < required:
        return None
    withdrawn_eval = withdrawn_oof
    observed_eval = observed_oof
    eligible_eval = withdrawn_eval | observed_eval
    if per_fold_lm and min(int(withdrawn_eval.sum()), int(observed_eval.sum())) < min_cnt_full:
        return None
    cell = group & ma
    if int(np.sum(withdrawn_eval & group)) < min_cnt_full or not np.any(cell):
        return None
    fraction_eval = float(np.median(active_fracs)) if per_fold_lm else float(fraction)
    v_eval = fraction_eval + 1e-12 if per_fold_lm else float(v)
    start_eval = fraction_eval - float(visit_window) if per_fold_lm else float(start)
    mass = float(group.mean())
    evidence: dict[str, Any] = {}
    if tied:
        assert recent_oof is not None
        n_recent = int((recent_oof & group).sum())
        impact = mass * float(np.mean(recent_oof[cell] * (1.0 - t[cell])))
        raw_sig1, tails = _visit_p_fold_local(data, inside_by_fold, recent_oof, observed_eval)
        evidence = {
            "timing_test": "held_out_visit_enrichment_fold_local",
            "visit_start_fraction": max(0.0, start_eval),
            "n_visit_withdrawals": n_recent,
            "visit_impact_fraction": impact,
            "visit_fold_p_after_cut_search": tails,
            "visit_folds_required": required,
        }
        sig1_sufficient = n_recent >= min_cnt_full and impact >= min_imp
    else:
        if per_fold_lm and fold_fractions is not None and len(set(fold_fractions)) > 1:
            assert v_oof_row is not None
            try:
                raw_sig1 = _timing_p((t / v_oof_row)[group & withdrawn_eval], 1.0)
            except ValueError:
                raw_sig1 = 1.0
        else:
            raw_sig1 = _timing_p(t[group & withdrawn_eval], v_eval)
        evidence = {"timing_test": "continuous_shape_4_ks"}
        sig1_sufficient = True

    p_adj_sig1 = min(1.0, float(family_size) * float(raw_sig1))
    if not use_r10_followup_wall:
        p_adj = p_adj_sig1
        sufficient = sig1_sufficient
    else:
        # Round 10 Dual-Signature Bonferroni-halved (alpha/2 = 0.025 each -> total FWER <= 0.05):
        # Signature 1 (timing/visit spike) OR Signature 2 (mortality-invariant reverse log-rank +
        # horizon exhaustion + survival-adjusted boundary-depletion test).
        sig1_hit = bool(sig1_sufficient and p_adj_sig1 < 0.5 * _ALPHA)
        v_fold_arg = [float(fk) + 1e-12 for fk in fold_fractions] if (per_fold_lm and fold_fractions is not None) else None
        p_rev_raw, rev_tails = _rev_logrank_p_fold_local(
            data, inside_by_fold, ma, t, event, v_eval, v_by_fold=v_fold_arg
        )
        comp = ma & ~group
        det_cell = (detect_group & ma) if np.any(detect_group & ma) else cell
        core_cell = core_group & ma
        sig2_hit, p_adj_sig2, sig2_info = _eval_signature2_exhaustion(
            p_rev_lr=p_rev_raw,
            family_size=family_size,
            t_arm_cell=t[det_cell],
            ev_arm_cell=event[det_cell],
            t_arm_core=t[core_cell],
            ev_arm_core=event[core_cell],
            t_arm_comp=t[comp],
            ev_arm_comp=event[comp],
            n_elig_cell=int((eligible_eval & det_cell).sum()),
            k_obs_cell=int((observed_eval & det_cell).sum()),
            n_elig_comp=int((eligible_eval & comp).sum()),
            k_obs_comp=int((observed_eval & comp).sum()),
            fraction=fraction_eval,
            n_elig_core=int((eligible_eval & core_cell).sum()),
            k_obs_core=int((observed_eval & core_cell).sum()),
            alpha_sig2=0.5 * _ALPHA,
            alpha_binom=0.05,
        )
        evidence.update(sig2_info)
        evidence["rev_logrank_fold_p"] = rev_tails
        evidence["sig1_adjusted_p"] = float(p_adj_sig1)
        if sig1_hit and sig2_hit:
            p_adj = min(1.0, 2.0 * min(p_adj_sig1, p_adj_sig2))
            evidence["trigger_signature"] = "dual_sig1_and_sig2"
            sufficient = True
        elif sig1_hit:
            p_adj = min(1.0, 2.0 * p_adj_sig1)
            evidence["trigger_signature"] = "sig1_timing_or_visit"
            sufficient = True
        elif sig2_hit:
            p_adj = min(1.0, 2.0 * p_adj_sig2)
            evidence["timing_test"] = "held_out_reverse_logrank_horizon_exhaustion"
            evidence["trigger_signature"] = "sig2_rev_logrank_exhaustion"
            sufficient = True
        else:
            p_adj = min(1.0, 2.0 * min(p_adj_sig1 if sig1_sufficient else 1.0, p_adj_sig2))
            evidence["trigger_signature"] = "none"
            sufficient = False

    g_cell = km_censor_survival_at(t[cell], event[cell], fraction_eval)
    g = (
        km_censor_survival_at(t[core_group & ma], event[core_group & ma], fraction_eval)
        if (use_r10_followup_wall and np.any(core_group & ma))
        else g_cell
    )
    width = float(np.mean(censored[cell] * (1.0 - t[cell])))
    summary = {
        **evidence,
        "model_family": family_name,
        "arm": arm,
        "landmark_fraction": fraction_eval,
        "score_cut": float(np.median(active_cuts)),
        "adjusted_timing_p": p_adj,
        "n_withdrawn_by_landmark": int(np.sum(withdrawn_eval & group)),
        "n_at_risk_after_landmark": int(np.sum(observed_eval & group)),
        "censor_survival_at_landmark": g,
        "censor_survival_at_landmark_wall": g_cell,
        "target_impact_fraction": mass * width,
        "_sufficient": bool(sufficient),
        "_core_group": (core_group.copy() if use_r10_followup_wall else None),
        "_detect_group": (detect_group.copy() if use_r11_followup_wall_sharp else None),
    }
    if per_fold_lm and fold_fractions is not None:
        summary["landmark_slot"] = int(slot_idx) if slot_idx is not None else None
        summary["fold_landmark_fractions"] = [float(fk) for fk in fold_fractions]
        summary["_withdrawn_oof"] = withdrawn_eval.copy()
        summary["_observed_oof"] = observed_eval.copy()
        summary["_fold_fractions"] = tuple(float(fk) for fk in fold_fractions)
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
    use_r10_followup_wall: bool = False,
    use_r11_followup_wall_sharp: bool = False,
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
    base_min_cnt = _R10_MIN_COUNT if use_r10_followup_wall else _MIN_COUNT
    min_cnt_tr = max(6, int(round(base_min_cnt * 0.65))) if use_r10_followup_wall else max(8, int(round(base_min_cnt * 0.8)))
    min_imp_tr = _R10_MIN_IMPACT if use_r10_followup_wall else _MIN_IMPACT
    visit_win_tr = _R10_VISIT_WINDOW if use_r10_followup_wall else _VISIT_WINDOW
    r11_active = bool(use_r11_followup_wall_sharp and use_r10_followup_wall and interaction_screen)
    landmarks_tr = (
        _r11_adaptive_landmarks(t_c[cens_tr & ma_tr])
        if r11_active
        else (_R10_LANDMARKS if (use_r10_followup_wall and interaction_screen) else _LANDMARKS)
    )
    if int(np.sum(cens_tr & ma_tr)) < min_cnt_tr or not np.any(ma_tr):
        return z_tr, z_va, meta_none

    tied_tr = bool(np.any(np.diff(np.sort(t_c[cens_tr])) <= 1e-12))
    fam_size = (
        _R10_MULTIPLICITY
        if (use_r10_followup_wall and interaction_screen)
        else (_INTERACTION_MULTIPLICITY if interaction_screen else _MULTIPLICITY)
    )
    fams = ("linear", "block_index_gbdt2") if interaction_screen else ("linear",)
    gbdt_depth = 3 if use_r10_followup_wall else 2
    gbdt_leaves = 6 if use_r10_followup_wall else 4
    d_tot = f.x_train.shape[1]

    best_corrob: tuple[Any, ...] | None = None
    best_uncorrob: tuple[Any, ...] | None = None
    corrob_pool_cands: list[tuple[Any, ...]] = []

    for fraction in landmarks_tr:
        v = fraction + 1e-12
        w_tr = ma_tr & (t_c <= v) & cens_tr
        o_tr = ma_tr & (t_c > v)
        if min(int(w_tr.sum()), int(o_tr.sum())) < min_cnt_tr:
            continue
        elig_tr = w_tr | o_tr
        start = fraction - visit_win_tr
        recent_tr: np.ndarray | None = None
        if tied_tr:
            recent_tr = w_tr if start <= 0 else (w_tr & (t_c > start + 1e-12))
            if (not use_r10_followup_wall) and int(recent_tr.sum()) < min_cnt_tr:
                continue

        in5 = _canonical_inner_folds(f.x_train, w_tr, o_tr, elig_tr, n_inner=5)
        lin_had_cand = False
        for fam_idx, fam_name in enumerate(fams):
            if (
                (not use_r10_followup_wall)
                and fam_name == "block_index_gbdt2"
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
                        Z_tr_i,
                        y_i,
                        seeds=(_GBDT_BAG_SEEDS[:2] if use_r10_followup_wall else (_GBDT_BAG_SEEDS[0],)),
                        n_estimators=(45 if use_r10_followup_wall else 55),
                        max_depth=gbdt_depth,
                        num_leaves=gbdt_leaves,
                        r10_leaf_floor=use_r10_followup_wall,
                    )
                    p_in[va_i] = _predict_bagged_gbdt(models_i, Z_va_i)
                frac_cap = 0.06

            if not inner_ok:
                continue
            cut_core_in = _core(
                p_in,
                w_tr,
                o_tr,
                frac_cap=frac_cap,
                min_count=(min_cnt_tr if use_r10_followup_wall else _MIN_COUNT),
                prevalence_calibrated=use_r10_followup_wall,
            )
            if cut_core_in is None:
                continue
            if fam_name == "linear":
                lin_had_cand = True
            cut_in = (
                _cusum_wall_boundary_cut(p_in, w_tr, o_tr, float(cut_core_in))
                if r11_active
                else (
                    _bayes_wall_boundary_cut(p_in, w_tr, o_tr, float(cut_core_in), beta=0.50)
                    if use_r10_followup_wall
                    else float(cut_core_in)
                )
            )
            grp_in = p_in >= float(cut_in)
            cell_in = grp_in & ma_tr
            if int(np.sum(w_tr & grp_in)) < min_cnt_tr or not np.any(cell_in):
                continue
            mass_in = float(grp_in.mean())
            if use_r10_followup_wall:
                core_elig_in = (p_in >= float(cut_core_in)) & elig_tr
                core_cut_in = (
                    float(np.quantile(p_in[core_elig_in], 0.25))
                    if int(core_elig_in.sum()) >= 6
                    else float(cut_core_in)
                )
                core_in = cell_in & (p_in >= core_cut_in)
                int_cut = (
                    float(np.median(p_in[core_in]))
                    if int(core_in.sum()) >= 20
                    else float(core_cut_in)
                )
                interior_in = core_in & (p_in >= int_cut)
            else:
                int_cut = float(np.median(p_in[grp_in & elig_tr]))
                interior_in = cell_in & (p_in >= int_cut)
                core_in = interior_in
            if not use_r10_followup_wall:
                if tied_tr:
                    assert recent_tr is not None
                    n_rec_in = int((recent_tr & grp_in).sum())
                    imp_rec = mass_in * float(np.mean(recent_tr[cell_in] * (1.0 - t_c[cell_in])))
                    if n_rec_in < min_cnt_tr or imp_rec < min_imp_tr:
                        continue
                    raw_in = _inner_visit_p_from_oof(in5, p_in, float(cut_in), recent_tr, o_tr, n_inner=5)
                else:
                    raw_in = _timing_p(t_c[grp_in & w_tr], v)
                p_adj_in = min(1.0, float(fam_size) * float(raw_in))
            else:
                sig1_ok_in = False
                p_adj_s1_in = 1.0
                if tied_tr:
                    assert recent_tr is not None
                    n_rec_in = int((recent_tr & grp_in).sum())
                    imp_rec = mass_in * float(np.mean(recent_tr[cell_in] * (1.0 - t_c[cell_in])))
                    if n_rec_in >= min_cnt_tr and imp_rec >= min_imp_tr:
                        raw_s1 = _inner_visit_p_from_oof(in5, p_in, float(cut_in), recent_tr, o_tr, n_inner=5)
                        p_adj_s1_in = min(1.0, float(fam_size) * float(raw_s1))
                        sig1_ok_in = p_adj_s1_in < 0.5 * _ALPHA
                else:
                    raw_s1 = _timing_p(t_c[grp_in & w_tr], v)
                    p_adj_s1_in = min(1.0, float(fam_size) * float(raw_s1))
                    sig1_ok_in = p_adj_s1_in < 0.5 * _ALPHA
                p_rev_in = _inner_rev_logrank_p_from_oof(in5, p_in, float(cut_in), ma_tr, t_c, ev_c, v, n_inner=5)
                comp_in = ma_tr & ~grp_in
                det_in = cell_in & (p_in >= float(cut_core_in))
                det_use = det_in if np.any(det_in) else cell_in
                sig2_ok_in, p_adj_s2_in, _ = _eval_signature2_exhaustion(
                    p_rev_lr=p_rev_in,
                    family_size=fam_size,
                    t_arm_cell=t_c[det_use],
                    ev_arm_cell=ev_c[det_use],
                    t_arm_core=t_c[core_in],
                    ev_arm_core=ev_c[core_in],
                    t_arm_comp=t_c[comp_in],
                    ev_arm_comp=ev_c[comp_in],
                    n_elig_cell=int((elig_tr & det_use).sum()),
                    k_obs_cell=int((o_tr & det_use).sum()),
                    n_elig_comp=int((elig_tr & comp_in).sum()),
                    k_obs_comp=int((o_tr & comp_in).sum()),
                    fraction=fraction,
                    n_elig_core=int((elig_tr & core_in).sum()),
                    k_obs_core=int((o_tr & core_in).sum()),
                    alpha_sig2=0.5 * _ALPHA,
                    alpha_binom=0.06,
                )
                if not (sig1_ok_in or sig2_ok_in):
                    continue
                p_adj_in = min(
                    1.0,
                    2.0 * min(p_adj_s1_in if sig1_ok_in else 1.0, p_adj_s2_in if sig2_ok_in else 1.0),
                )

            g_in = (
                km_censor_survival_at(t_c[core_in], ev_c[core_in], fraction)
                if (use_r10_followup_wall and np.any(core_in))
                else km_censor_survival_at(t_c[cell_in], ev_c[cell_in], fraction)
            )
            width_in = float(np.mean(cens_tr[cell_in] * (1.0 - t_c[cell_in])))
            if p_adj_in >= _ALPHA or g_in >= _G_FLOOR or (mass_in * width_in) < min_imp_tr:
                continue

            rem_in = interior_in & o_tr
            res_in = rem_in & ((ev_c == 1) | (t_c >= 1.0 - 1e-12))
            if r11_active:
                det_in_r11 = cell_in & (p_in >= float(cut_core_in))
                det_r11_use = det_in_r11 if np.any(det_in_r11) else cell_in
                res_det_in = det_r11_use & o_tr & ((ev_c == 1) | (t_c >= 1.0 - 1e-12))
                comp_in_r11 = ma_tr & ~grp_in
                p_str_in = min(p_adj_s1_in if sig1_ok_in else 1.0, p_adj_s2_in)
                withhold_in, _ = _corroborate_wall_withhold(
                    t_int=t_c[interior_in],
                    ev_int=ev_c[interior_in],
                    n_elig_int=int((elig_tr & interior_in).sum()),
                    n_rem_int=int(rem_in.sum()),
                    n_res_int=int(res_in.sum()),
                    t_det=t_c[det_r11_use],
                    ev_det=ev_c[det_r11_use],
                    n_elig_det=int((elig_tr & det_r11_use).sum()),
                    n_res_det=int(res_det_in.sum()),
                    t_comp=t_c[comp_in_r11],
                    ev_comp=ev_c[comp_in_r11],
                    n_elig_comp=int((elig_tr & comp_in_r11).sum()),
                    k_obs_comp=int((o_tr & comp_in_r11).sum()),
                    fraction=fraction,
                    p_strong_adj=p_str_in,
                    r10_active=True,
                    r11_active=True,
                )
            else:
                g_end_in = km_censor_survival_at(t_c[interior_in], ev_c[interior_in], 1.0)
                withhold_in = bool(
                    (rem_in.sum() <= 1 and not res_in.any() and g_end_in == 0.0)
                    or (
                        use_r10_followup_wall
                        and rem_in.sum() == 0
                        and not res_in.any()
                        and _is_horizon_exhausted_sub(t_c[interior_in], ev_c[interior_in], min_cens=5)
                    )
                )
            imp_in = float(mass_in * width_in)
            rank_p_in = 0.0 if (use_r10_followup_wall and p_adj_in < 1e-4) else float(p_adj_in)
            tie_in = -round(imp_in, 6) if use_r10_followup_wall else float(fam_idx)
            cand_key = (
                rank_p_in,
                float(fraction),
                tie_in,
                fam_idx,
                fam_name,
                float(cut_in),
                g_in,
                w_tr.copy(),
                elig_tr.copy(),
                p_in.copy(),
                o_tr.copy(),
            )
            if withhold_in:
                if r11_active:
                    corrob_pool_cands.append(cand_key)
                if best_corrob is None or cand_key[:4] < best_corrob[:4]:
                    best_corrob = cand_key
            else:
                if best_uncorrob is None or cand_key[:4] < best_uncorrob[:4]:
                    best_uncorrob = cand_key

    chosen = best_corrob if best_corrob is not None else best_uncorrob
    if chosen is None:
        return z_tr, z_va, meta_none

    def _refit_cand_scores(c_tup: tuple[Any, ...]) -> tuple[np.ndarray, np.ndarray] | None:
        _, _, _, _, c_fam, _, _, c_w_tr, c_elig_tr, _, _ = c_tup
        if c_fam == "linear":
            if d_tot > 128:
                sel_c, _ = _screen_block_cols(f.x_train, c_elig_tr, c_w_tr, 128)
            else:
                sel_c = np.arange(d_tot, dtype=np.int64)
            lam_c = max(1.0, float(len(sel_c)) / 20.0)
            try:
                b_c = _ridge_penalized(f.x_train[c_elig_tr][:, sel_c], c_w_tr[c_elig_tr], lam_c)
            except _Nonconvergence:
                return None
            p_tr_c = expit(np.einsum("ij,j->i", f.x_train[:, sel_c], b_c[1:], optimize=False) + b_c[0]).round(10)
            p_va_c = expit(np.einsum("ij,j->i", f.x_valid[:, sel_c], b_c[1:], optimize=False) + b_c[0]).round(10)
            return p_tr_c, p_va_c
        Z_fit_c, [Z_tr_c, Z_va_c], _, _ = _build_block_index_matrices(
            f, c_elig_tr, c_w_tr, [f.x_train, f.x_valid], eval_query_brackets=False
        )
        if Z_fit_c.shape[1] == 0:
            return None
        m_c = _fit_bagged_depth2_gbdt(
            Z_fit_c,
            c_w_tr[c_elig_tr].astype(np.int32),
            n_estimators=(45 if use_r10_followup_wall else 55),
            max_depth=gbdt_depth,
            num_leaves=gbdt_leaves,
            r10_leaf_floor=use_r10_followup_wall,
        )
        return _predict_bagged_gbdt(m_c, Z_tr_c), _predict_bagged_gbdt(m_c, Z_va_c)

    _, win_frac, _, _, win_fam, win_cut, _, win_w_tr, win_elig_tr, win_p_in, win_o_tr = chosen
    refit_win = _refit_cand_scores(chosen)
    if refit_win is None:
        return z_tr, z_va, meta_none
    p_tr_w, p_va_w = refit_win

    if r11_active:
        # R11-06 (B)+(E): Cutpoint is calibrated strictly on inner-OOF scores via CUSUM,
        # while both u_tr_out and u_va_out use the matched full-D_{-k} (or stability-pooled)
        # classifier so training-fold wall purity preserves exact t_pool_tr (zero non-wall
        # full-horizon contamination into U_a^{(k)}!).
        p_tr_final = p_tr_w
        p_va_final = p_va_w
        cut_final = float(win_cut)
        if best_corrob is not None and len(corrob_pool_cands) >= 2:
            g0_in = win_p_in >= float(win_cut)
            cands_sorted = sorted(corrob_pool_cands, key=lambda c: c[:4])
            partner: tuple[Any, ...] | None = None
            for cand_p in cands_sorted:
                if cand_p[4] == win_fam and abs(float(cand_p[1]) - float(win_frac)) <= 1e-9:
                    continue
                gp_in = cand_p[9] >= float(cand_p[5])
                inter_p = int(np.sum(g0_in & gp_in))
                union_p = int(np.sum(g0_in | gp_in))
                if union_p > 0 and (float(inter_p) / float(union_p)) >= 0.40:
                    # Prefer complementary model family (linear + GBDT) first
                    if partner is None or (cand_p[4] != win_fam and partner[4] == win_fam):
                        partner = cand_p
                        if cand_p[4] != win_fam:
                            break
            if partner is not None:
                refit_p = _refit_cand_scores(partner)
                if refit_p is not None:
                    p_tr_p, p_va_p = refit_p
                    p_in_p = partner[9]
                    e0_m = win_elig_tr
                    y0_m = win_w_tr[e0_m].astype(np.float64)
                    p0_c = np.clip(win_p_in[e0_m], 1e-4, 1.0 - 1e-4)
                    p1_c = np.clip(p_in_p[e0_m], 1e-4, 1.0 - 1e-4)
                    nll0 = -float(np.mean(y0_m * np.log(p0_c) + (1.0 - y0_m) * np.log(1.0 - p0_c)))
                    nll1 = -float(np.mean(y0_m * np.log(p1_c) + (1.0 - y0_m) * np.log(1.0 - p1_c)))
                    # Softmax inverse-NLL weight clipped to [0.25, 0.75] for stability pooling
                    w0_raw = float(expit(np.clip(8.0 * (nll1 - nll0), -8.0, 8.0)))
                    w0_pool = float(np.clip(w0_raw, 0.25, 0.75))
                    w1_pool = 1.0 - w0_pool
                    lo_in_0 = np.log(np.clip(win_p_in, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - win_p_in, 1e-5, 1.0 - 1e-5))
                    lo_in_1 = np.log(np.clip(p_in_p, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - p_in_p, 1e-5, 1.0 - 1e-5))
                    lo_tr_0 = np.log(np.clip(p_tr_w, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - p_tr_w, 1e-5, 1.0 - 1e-5))
                    lo_tr_1 = np.log(np.clip(p_tr_p, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - p_tr_p, 1e-5, 1.0 - 1e-5))
                    lo_va_0 = np.log(np.clip(p_va_w, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - p_va_w, 1e-5, 1.0 - 1e-5))
                    lo_va_1 = np.log(np.clip(p_va_p, 1e-5, 1.0 - 1e-5) / np.clip(1.0 - p_va_p, 1e-5, 1.0 - 1e-5))
                    p_in_pl = expit(w0_pool * lo_in_0 + w1_pool * lo_in_1).round(10)
                    p_tr_pl = expit(w0_pool * lo_tr_0 + w1_pool * lo_tr_1).round(10)
                    p_va_pl = expit(w0_pool * lo_va_0 + w1_pool * lo_va_1).round(10)
                    cc_pl = _core(
                        p_in_pl,
                        win_w_tr,
                        win_o_tr,
                        frac_cap=0.06,
                        min_count=min_cnt_tr,
                        prevalence_calibrated=True,
                    )
                    if cc_pl is not None:
                        cut_pl = _cusum_wall_boundary_cut(p_in_pl, win_w_tr, win_o_tr, float(cc_pl))
                        if int(np.sum(win_w_tr & (p_in_pl >= float(cut_pl)))) >= min_cnt_tr:
                            p_tr_final = p_tr_pl
                            p_va_final = p_va_pl
                            cut_final = float(cut_pl)
        u_tr_out = (p_tr_final >= cut_final).astype(bool)
        u_va_out = (p_va_final >= cut_final).astype(bool)
        return u_tr_out, u_va_out, {
            "selected_family": win_fam,
            "selected_landmark": (None if win_frac is None else float(win_frac)),
            "cut": float(cut_final),
            "withhold": bool(best_corrob is not None),
        }

    u_tr_out = (p_tr_w >= float(win_cut)).astype(bool)
    u_va_out = (p_va_w >= float(win_cut)).astype(bool)
    return u_tr_out, u_va_out, {
        "selected_family": win_fam,
        "selected_landmark": (None if win_frac is None else float(win_frac)),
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
    use_r10_followup_wall: bool = False,
    use_r11_followup_wall_sharp: bool = False,
    num_cache: Any | None = None,
    num_km_kwargs: Mapping[str, Any] | None = None,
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
        num_cache=(num_cache if use_r10_followup_wall else None),
        num_km_kwargs=(num_km_kwargs if use_r10_followup_wall else None),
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
                f,
                a_tr,
                t_tr,
                ev_tr,
                arm,
                interaction_screen=interaction_screen,
                use_r10_followup_wall=use_r10_followup_wall,
                use_r11_followup_wall_sharp=use_r11_followup_wall_sharp,
            )
            if bool(np.any(fu_tr)):
                leaves_k.append((fu_tr, fu_va))
                u_tr_tot |= fu_tr
                u_va_tot |= fu_va

            fp_by_arm[arm][k_id] = (u_tr_tot, u_va_tot)
            wl_by_arm[arm][k_id] = leaves_k

    return fp_by_arm[0], fp_by_arm[1], wl_by_arm[0], wl_by_arm[1]


def _compact_lgb_tree(node: Mapping[str, Any]) -> dict[str, Any]:
    """Strip LightGBM tree_structure to pure finite decision rules (zero count metadata)."""
    if "leaf_value" in node:
        return {"leaf_value": float(node["leaf_value"])}
    return {
        "split_feature": int(node["split_feature"]),
        "threshold": float(node["threshold"]),
        "decision_type": str(node.get("decision_type", "<=")),
        "left_child": _compact_lgb_tree(node["left_child"]),
        "right_child": _compact_lgb_tree(node["right_child"]),
    }


def _export_arm_query_model(
    *,
    arm: int,
    family_name: str,
    data: list[_Fold],
    withdrawn: np.ndarray,
    observed: np.ndarray,
    use_r10_followup_wall: bool,
    use_r11_followup_wall_sharp: bool = False,
    cut_legacy: float | None = None,
    fold_fractions: Sequence[float] | None = None,
    ma: np.ndarray | None = None,
    t: np.ndarray | None = None,
    censored: np.ndarray | None = None,
) -> dict[str, Any]:
    """Export strictly O(d) zero-n_ctx fold-local wall classifiers for one withheld arm."""
    eligible = withdrawn | observed
    n_folds = len(data)
    required = n_folds // 2 + 1
    min_cnt_full = _R10_MIN_COUNT if use_r10_followup_wall else _MIN_COUNT
    min_cnt_tr = max(6, int(round(min_cnt_full * 0.65))) if use_r10_followup_wall else _MIN_COUNT
    fold_models: list[dict[str, Any]] = []
    per_fold_lm = fold_fractions is not None and ma is not None and t is not None and censored is not None

    def _fold_tr_masks(fi: int, f: _Fold) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        if per_fold_lm:
            assert fold_fractions is not None and ma is not None and t is not None and censored is not None
            v_k = float(fold_fractions[fi]) + 1e-12
            w_tr_k = ma[f.train] & (t[f.train] <= v_k) & censored[f.train]
            o_tr_k = ma[f.train] & (t[f.train] > v_k)
            elig_tr_k = w_tr_k | o_tr_k
            return w_tr_k, o_tr_k, elig_tr_k, min(int(w_tr_k.sum()), int(o_tr_k.sum())) >= min_cnt_tr
        return withdrawn[f.train], observed[f.train], eligible[f.train], True

    if family_name == "legacy_linear":
        for fi, f in enumerate(data):
            tr = eligible[f.train]
            b = _ridge(f.x_train[tr], withdrawn[f.train[tr]])
            col_min = [float(v) for v in np.min(f.x_train, axis=0).tolist()] if f.x_train.shape[1] else []
            col_max = [float(v) for v in np.max(f.x_train, axis=0).tolist()] if f.x_train.shape[1] else []
            blk_all: dict[str, list[float]] = {}
            for bname, s, e, _ in f.blocks:
                if e > s:
                    c_all = f.x_train[:, s:e] @ b[1 + s : 1 + e]
                    blk_all[str(bname)] = [min(0.0, float(c_all.min())), max(0.0, float(c_all.max()))]
            fold_models.append(
                {
                    "fold_idx": int(fi),
                    "beta": [float(v) for v in b.tolist()],
                    "col_min": col_min,
                    "col_max": col_max,
                    "blk_all": blk_all,
                }
            )
        return {
            "arm": int(arm),
            "family": "legacy_linear",
            "cut_legacy": float(cut_legacy) if cut_legacy is not None else 1.0,
            "n_folds": int(n_folds),
            "fold_models": fold_models,
        }

    if family_name == "linear":
        for fi, f in enumerate(data):
            w_tr, o_tr, elig_tr, fold_ok = _fold_tr_masks(fi, f)
            if not fold_ok:
                continue
            cut_k, _, _, _, _, _, _ = _fit_eval_fold_linear_candidate(
                f,
                w_tr,
                o_tr,
                elig_tr,
                frac_cap=0.05,
                min_count=min_cnt_tr,
                prevalence_calibrated=use_r10_followup_wall,
                use_r11_followup_wall_sharp=use_r11_followup_wall_sharp,
            )
            if cut_k is None:
                continue
            d_tot = int(f.x_train.shape[1])
            if d_tot > 128:
                sel, _ = _screen_block_cols(f.x_train, elig_tr, w_tr, 128)
            else:
                sel = np.arange(d_tot, dtype=np.int64)
            x_tr_s = f.x_train[:, sel]
            lam = max(1.0, float(len(sel)) / 20.0)
            b_full = _ridge_penalized(x_tr_s[elig_tr], w_tr[elig_tr], lam)
            col_min = [float(v) for v in np.min(x_tr_s, axis=0).tolist()] if x_tr_s.shape[1] else []
            col_max = [float(v) for v in np.max(x_tr_s, axis=0).tolist()] if x_tr_s.shape[1] else []
            sel_pos = {int(col): pos for pos, col in enumerate(sel.tolist())}
            blk_all = {}
            for bname, s, e, _ in f.blocks:
                pairs = [(sel_pos[c], c) for c in range(s, e) if c in sel_pos]
                if pairs:
                    w_b = np.asarray([b_full[1 + pos] for pos, _ in pairs], dtype=np.float64)
                    c_all = f.x_train[:, [c for _, c in pairs]] @ w_b
                    blk_all[str(bname)] = [min(0.0, float(c_all.min())), max(0.0, float(c_all.max()))]
            fold_models.append(
                {
                    "fold_idx": int(fi),
                    "cut_k": float(cut_k),
                    "sel": [int(v) for v in sel.tolist()],
                    "beta": [float(v) for v in b_full.tolist()],
                    "col_min": col_min,
                    "col_max": col_max,
                    "blk_all": blk_all,
                }
            )
        return {
            "arm": int(arm),
            "family": "linear",
            "required_votes": int(required),
            "fold_models": fold_models,
        }

    # family_name == "block_index_gbdt2"
    gbdt_depth = 3 if use_r10_followup_wall else 2
    gbdt_leaves = 6 if use_r10_followup_wall else 4
    for fi, f in enumerate(data):
        w_tr, o_tr, elig_tr, fold_ok = _fold_tr_masks(fi, f)
        if not fold_ok:
            continue
        cut_k, _, _, _, _, _, _ = _fit_eval_fold_block_index_gbdt_candidate(
            f,
            w_tr,
            o_tr,
            elig_tr,
            frac_cap=0.06,
            min_count=min_cnt_tr,
            prevalence_calibrated=use_r10_followup_wall,
            use_r10_followup_wall=use_r10_followup_wall,
            use_r11_followup_wall_sharp=use_r11_followup_wall_sharp,
        )
        if cut_k is None:
            continue
        Z_fit, _, _, _ = _build_block_index_matrices(f, elig_tr, w_tr, [], eval_query_brackets=False)
        if Z_fit.shape[1] == 0:
            continue
        models_full = _fit_bagged_depth2_gbdt(
            Z_fit,
            w_tr[elig_tr].astype(np.int32),
            n_estimators=(45 if use_r10_followup_wall else 55),
            max_depth=gbdt_depth,
            num_leaves=gbdt_leaves,
            r10_leaf_floor=use_r10_followup_wall,
        )
        gbdt_trees = [
            [_compact_lgb_tree(t_info["tree_structure"]) for t_info in clf.booster_.dump_model()["tree_info"]]
            for clf in models_full
        ]
        # Capture exact O(d) block ridge projections + top raw columns (matching _build_block_index_matrices)
        idx_fit = np.flatnonzero(elig_tr)
        y_fit = w_tr[idx_fit]
        x_fit_all = f.x_train[idx_fit]
        block_specs: list[dict[str, Any]] = []
        for bname, s, e, _ in sorted(f.blocks, key=lambda b: b[0]):
            if e <= s:
                continue
            xb_tr = f.x_train[:, s:e]
            sel_b, corrs_b = _screen_block_cols(xb_tr, elig_tr, w_tr, _BLOCK_INDEX_MAX_COLS)
            if len(sel_b) == 0:
                continue
            xb_fit = x_fit_all[:, s:e][:, sel_b]
            scale_b = np.sqrt(np.mean(np.square(xb_fit), axis=0))
            scale_b = np.where(np.isfinite(scale_b) & (scale_b > 1.0), scale_b, 1.0)
            xb_fit_u = np.clip(xb_fit / scale_b, -5.0, 5.0)
            lam_b = max(1.0, float(len(sel_b)) / 8.0)
            b_full = _ridge_penalized(xb_fit_u, y_fit, lam_b)
            xb_tr_u = np.clip(xb_tr[:, sel_b] / scale_b, -5.0, 5.0)
            c_all_b = xb_tr_u @ b_full[1:]
            raw_ord = sorted(
                range(len(sel_b)),
                key=lambda pos: (-round(float(corrs_b[pos]), 10), xb_fit[:, pos].round(8).tobytes()),
            )[: min(len(sel_b), _BLOCK_RAW_MAX_COLS)]
            raw_ord_canon = sorted(raw_ord, key=lambda pos: xb_fit[:, pos].round(8).tobytes())
            raw_ljs = [int(sel_b[pos]) for pos in raw_ord_canon]
            raw_mins = [min(0.0, float(xb_tr[:, lj].min())) for lj in raw_ljs]
            raw_maxs = [max(0.0, float(xb_tr[:, lj].max())) for lj in raw_ljs]
            block_specs.append(
                {
                    "name": str(bname),
                    "sel_b": [int(v) for v in sel_b.tolist()],
                    "scale_b": [float(v) for v in scale_b.tolist()],
                    "beta": [float(v) for v in b_full.tolist()],
                    "col_min_u": [float(v) for v in np.min(xb_tr_u, axis=0).tolist()],
                    "col_max_u": [float(v) for v in np.max(xb_tr_u, axis=0).tolist()],
                    "all_miss": [min(0.0, float(c_all_b.min())), max(0.0, float(c_all_b.max()))],
                    "raw_ljs": raw_ljs,
                    "raw_min": raw_mins,
                    "raw_max": raw_maxs,
                }
            )
        fold_models.append(
            {
                "fold_idx": int(fi),
                "cut_k": float(cut_k),
                "block_specs": block_specs,
                "gbdt_trees": gbdt_trees,
            }
        )
    return {
        "arm": int(arm),
        "family": "block_index_gbdt2",
        "required_votes": int(required),
        "fold_models": fold_models,
    }


def _transform_fold_query_spec(
    ft_spec: Mapping[str, Any],
    X_manual_eval: np.ndarray | None,
    histories_eval: Sequence[PatientHistory] | None,
    n_rows: int,
    *,
    tnum_spec: Any | None = None,
    q_mentions: Any | None = None,
) -> tuple[np.ndarray, dict[str, tuple[int, int, np.ndarray]]]:
    """Row-independent zero-n_ctx feature reconstruction matching _make_folds query design."""
    from .encounter_features import EncounterFeatureMap

    parts: list[np.ndarray] = []
    block_map: dict[str, tuple[int, int, np.ndarray]] = {}
    col_off = 0
    hists_use: tuple[PatientHistory, ...] = (
        tuple(histories_eval)
        if histories_eval is not None
        else ((PatientHistory(),) * n_rows)
    )
    for bname in ft_spec.get("blocks_order", ()):
        if bname == "manual":
            z_m, u_m = _transform_manual_design_spec(ft_spec.get("manual"), X_manual_eval, n_rows)
            if z_m.shape[1] > 0:
                parts.append(z_m)
                block_map["manual"] = (col_off, col_off + z_m.shape[1], u_m)
                col_off += z_m.shape[1]
        elif bname == "ts":
            ts_d = ft_spec.get("ts")
            if isinstance(ts_d, Mapping):
                keys = list(ts_d.get("keys", ()))
                mat_ts = np.full((n_rows, len(keys)), np.nan, dtype=np.float64)
                for row_idx, h in enumerate(hists_use):
                    stream_maps = {"labs": h.labs, "vitals": h.vitals, "pros": h.pros}
                    for c_i, (stream, name) in enumerate(keys):
                        mp = stream_maps.get(str(stream))
                        if mp and str(name) in mp:
                            mat_ts[row_idx, c_i] = _latest_finite_value(mp[str(name)])
                z_ts, u_ts = _transform_manual_design_spec(ts_d.get("design"), mat_ts, n_rows)
                if z_ts.shape[1] > 0:
                    parts.append(z_ts)
                    block_map["ts"] = (col_off, col_off + z_ts.shape[1], u_ts)
                    col_off += z_ts.shape[1]
        elif bname == "mod":
            mat_mod = np.zeros((n_rows, 6), dtype=np.float64)
            for row_idx, h in enumerate(hists_use):
                mat_mod[row_idx, 0] = 1.0 if h.notes else 0.0
                mat_mod[row_idx, 1] = 1.0 if h.labs else 0.0
                mat_mod[row_idx, 2] = 1.0 if h.vitals else 0.0
                mat_mod[row_idx, 3] = 1.0 if h.pros else 0.0
                mat_mod[row_idx, 4] = 1.0 if h.encounters else 0.0
                mat_mod[row_idx, 5] = 1.0 if h.encounters is None else 0.0
            z_mod, u_mod = _transform_manual_design_spec(ft_spec.get("mod"), mat_mod, n_rows)
            if z_mod.shape[1] > 0:
                parts.append(z_mod)
                block_map["mod"] = (col_off, col_off + z_mod.shape[1], u_mod)
                col_off += z_mod.shape[1]
        elif bname == "enc":
            ed = ft_spec.get("enc")
            if isinstance(ed, Mapping):
                enc_map = EncounterFeatureMap(
                    names=tuple(str(s) for s in ed["names"]),
                    groups=tuple(str(s) for s in ed["groups"]),
                    _mode=ed["mode"],
                    _terms=tuple((int(src), str(val)) for src, val in ed["terms"]),
                    _keep=tuple(int(j) for j in ed["keep"]),
                    _means=tuple(float(v) for v in ed["means"]),
                    _scales=tuple(float(v) for v in ed["scales"]),
                    _rich=bool(ed["rich"]),
                    _pairs=tuple((str(a_p), str(b_p)) for a_p, b_p in ed["pairs"]),
                    _rate_priors=tuple(float(v) for v in ed["rate_priors"]),
                )
                eq = enc_map.transform(hists_use)
                q_raw = enc_map.support_values(hists_use)
                shn = {
                    str(st_k): np.asarray(arr_v, dtype=bool)
                    for st_k, arr_v in ed.get("state_has_nan", {}).items()
                }
                u_enc = np.zeros(q_raw.shape, dtype=bool)
                for qi, hq in enumerate(hists_use):
                    st = _feed_state(hq)
                    if st not in shn:
                        u_enc[qi, :] = True
                    else:
                        u_enc[qi, :] = np.isnan(q_raw[qi]) & (~shn[st])
                eq = np.where(u_enc, 0.0, eq)
                if eq.shape[1] > 0:
                    parts.append(eq)
                    block_map["enc"] = (col_off, col_off + eq.shape[1], u_enc)
                    col_off += eq.shape[1]
        elif bname == "text":
            eval_sets = [sentence_set(h) for h in hists_use]
            z_txt, u_txt = _transform_sentence_factor_spec(ft_spec.get("text"), eval_sets)
            if z_txt.shape[1] > 0:
                parts.append(z_txt)
                block_map["text"] = (col_off, col_off + z_txt.shape[1], u_txt)
                col_off += z_txt.shape[1]
        elif bname == "tnum":
            tnum_des = ft_spec.get("tnum")
            if tnum_spec is not None and bool(getattr(tnum_spec, "active", False)) and q_mentions is not None:
                z_val_q, _, _, _ = tnum_spec.transform(q_mentions, n_rows)
                z_tn, u_tn = _transform_manual_design_spec(tnum_des, z_val_q, n_rows)
            else:
                z_tn, u_tn = _transform_manual_design_spec(tnum_des, None, n_rows)
            if z_tn.shape[1] > 0:
                parts.append(z_tn)
                block_map["tnum"] = (col_off, col_off + z_tn.shape[1], u_tn)
                col_off += z_tn.shape[1]

    if not parts:
        return np.zeros((n_rows, 0), dtype=np.float64), block_map
    return np.column_stack(parts), block_map


def _eval_compact_gbdt_bounds(
    gbdt_trees: Sequence[Sequence[Mapping[str, Any]]],
    F_q: np.ndarray,
    F_q_lo: np.ndarray,
    F_q_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Row-independent exact interval evaluation of compact bagged LightGBM trees."""
    n_q = int(F_q.shape[0])
    if n_q == 0 or not gbdt_trees:
        return np.zeros(n_q, dtype=np.float64), np.zeros(n_q, dtype=np.float64)
    n_models = float(len(gbdt_trees))
    p_lo = np.zeros(n_q, dtype=np.float64)
    p_hi = np.zeros(n_q, dtype=np.float64)
    for qi in range(n_q):
        lo_r = np.minimum(F_q_lo[qi], F_q[qi])
        hi_r = np.maximum(F_q_hi[qi], F_q[qi])
        sum_lo = 0.0
        sum_hi = 0.0
        for trees in gbdt_trees:
            m_lo = 0.0
            m_hi = 0.0
            for root in trees:
                t_lo, t_hi = _tree_node_interval(root, lo_r, hi_r)
                m_lo += t_lo
                m_hi += t_hi
            sum_lo += float(expit(m_lo))
            sum_hi += float(expit(m_hi))
        p_lo[qi] = sum_lo / n_models
        p_hi[qi] = sum_hi / n_models
    return p_lo.round(10), p_hi.round(10)


def _bracket_linear_delta(
    w_sub: np.ndarray,
    miss_sub: np.ndarray,
    cmin_sub: np.ndarray,
    cmax_sub: np.ndarray,
    all_bounds: Sequence[float] | None,
) -> tuple[float, float]:
    """Exact single-axis / all-missing and valid conservative multi-axis bracket (zero n_ctx)."""
    if not np.any(miss_sub):
        return 0.0, 0.0
    if np.all(miss_sub) and all_bounds is not None and len(all_bounds) == 2:
        return float(all_bounds[0]), float(all_bounds[1])
    w_m = w_sub[miss_sub]
    mn_m = cmin_sub[miss_sub]
    mx_m = cmax_sub[miss_sub]
    p1 = w_m * mn_m
    p2 = w_m * mx_m
    lo_d = min(0.0, float(np.sum(np.minimum(p1, p2))))
    hi_d = max(0.0, float(np.sum(np.maximum(p1, p2))))
    return lo_d, hi_d


def evaluate_followup_query_spec(
    spec: Mapping[str, Any] | None,
    X_manual_eval: np.ndarray | None,
    histories_eval: Sequence[PatientHistory] | None,
    n_rows: int,
    *,
    tnum_specs: Sequence[Any] | None = None,
    q_mentions: Any | None = None,
) -> np.ndarray:
    """Row-independent zero-n_ctx evaluation matching screen_followup_support().warning."""
    out = np.zeros(n_rows, dtype=bool)
    if spec is None or n_rows == 0:
        return out
    arms = spec.get("arms") or ()
    folds_spec = spec.get("folds") or ()
    if not arms or not folds_spec:
        return out

    # Reconstruct each needed fold's query design matrix once
    fold_cache: dict[int, tuple[np.ndarray, dict[str, tuple[int, int, np.ndarray]]]] = {}

    def _get_fold(fi: int) -> tuple[np.ndarray, dict[str, tuple[int, int, np.ndarray]]]:
        if fi not in fold_cache:
            tn_sp = tnum_specs[fi] if (tnum_specs is not None and fi < len(tnum_specs)) else None
            fold_cache[fi] = _transform_fold_query_spec(
                folds_spec[fi],
                X_manual_eval,
                histories_eval,
                n_rows,
                tnum_spec=tn_sp,
                q_mentions=q_mentions,
            )
        return fold_cache[fi]

    for arm_d in arms:
        fam = str(arm_d.get("family", ""))
        fms = arm_d.get("fold_models") or ()
        if not fms:
            continue
        if fam == "legacy_linear":
            n_f = max(int(arm_d.get("n_folds", len(fms))), 1)
            upper = np.zeros(n_rows, dtype=np.float64)
            for fm in fms:
                fi = int(fm["fold_idx"])
                xq, bmap = _get_fold(fi)
                beta = np.asarray(fm["beta"], dtype=np.float64)
                cmin = np.asarray(fm["col_min"], dtype=np.float64)
                cmax = np.asarray(fm["col_max"], dtype=np.float64)
                blk_all = fm.get("blk_all", {})
                q_lin = np.einsum("ij,j->i", xq, beta[1:], optimize=False) + beta[0]
                hi = q_lin.copy()
                for bname, (s, e, u_blk) in bmap.items():
                    if not np.any(u_blk):
                        continue
                    w_b = beta[1 + s : 1 + e]
                    for qi in np.flatnonzero(np.any(u_blk, axis=1)).tolist():
                        _, d_hi = _bracket_linear_delta(w_b, u_blk[qi], cmin[s:e], cmax[s:e], blk_all.get(bname))
                        hi[qi] += d_hi
                upper += expit(hi) / float(n_f)
            out |= upper.round(10) >= float(arm_d["cut_legacy"])
        elif fam == "linear":
            req = int(arm_d["required_votes"])
            hi_votes = np.zeros(n_rows, dtype=np.int64)
            for fm in fms:
                fi = int(fm["fold_idx"])
                cut_k = float(fm["cut_k"])
                sel = np.asarray(fm["sel"], dtype=np.int64)
                beta = np.asarray(fm["beta"], dtype=np.float64)
                cmin = np.asarray(fm["col_min"], dtype=np.float64)
                cmax = np.asarray(fm["col_max"], dtype=np.float64)
                blk_all = fm.get("blk_all", {})
                xq, bmap = _get_fold(fi)
                xq_s = xq[:, sel]
                q_lin = np.einsum("ij,j->i", xq_s, beta[1:], optimize=False) + beta[0]
                hi = q_lin.copy()
                sel_pos = {int(col): pos for pos, col in enumerate(sel.tolist())}
                for bname, (s, e, u_blk) in bmap.items():
                    if not np.any(u_blk):
                        continue
                    pairs = [(sel_pos[c], c - s) for c in range(s, e) if c in sel_pos]
                    if not pairs:
                        continue
                    pos_arr = np.asarray([p_i for p_i, _ in pairs], dtype=np.int64)
                    lj_arr = np.asarray([lj for _, lj in pairs], dtype=np.int64)
                    w_b = beta[1 + pos_arr]
                    mn_b = cmin[pos_arr]
                    mx_b = cmax[pos_arr]
                    for qi in np.flatnonzero(np.any(u_blk[:, lj_arr], axis=1)).tolist():
                        _, d_hi = _bracket_linear_delta(w_b, u_blk[qi, lj_arr], mn_b, mx_b, blk_all.get(bname))
                        hi[qi] += d_hi
                hi_votes += (expit(hi).round(10) >= cut_k).astype(np.int64)
            out |= hi_votes >= req
        elif fam == "block_index_gbdt2":
            req = int(arm_d["required_votes"])
            hi_votes = np.zeros(n_rows, dtype=np.int64)
            for fm in fms:
                fi = int(fm["fold_idx"])
                cut_k = float(fm["cut_k"])
                xq, bmap = _get_fold(fi)
                idx_cols: list[np.ndarray] = []
                idx_lo_cols: list[np.ndarray] = []
                idx_hi_cols: list[np.ndarray] = []
                raw_cols: list[np.ndarray] = []
                raw_lo_cols: list[np.ndarray] = []
                raw_hi_cols: list[np.ndarray] = []
                for bs in fm["block_specs"]:
                    bname = str(bs["name"])
                    if bname not in bmap:
                        continue
                    s, e, u_blk = bmap[bname]
                    xb_q = xq[:, s:e]
                    sel_b = np.asarray(bs["sel_b"], dtype=np.int64)
                    scale_b = np.asarray(bs["scale_b"], dtype=np.float64)
                    beta_b = np.asarray(bs["beta"], dtype=np.float64)
                    cmin_u = np.asarray(bs["col_min_u"], dtype=np.float64)
                    cmax_u = np.asarray(bs["col_max_u"], dtype=np.float64)
                    all_m = bs.get("all_miss")
                    mat_u = np.clip(xb_q[:, sel_b] / scale_b[None, :], -5.0, 5.0)
                    z_q_b = (np.einsum("ij,j->i", mat_u, beta_b[1:], optimize=False) + beta_b[0]).round(8)
                    z_lo = z_q_b.copy()
                    z_hi = z_q_b.copy()
                    u_sel = u_blk[:, sel_b]
                    for qi in np.flatnonzero(np.any(u_sel, axis=1)).tolist():
                        d_lo, d_hi = _bracket_linear_delta(beta_b[1:], u_sel[qi], cmin_u, cmax_u, all_m)
                        z_lo[qi] += d_lo
                        z_hi[qi] += d_hi
                    idx_cols.append(z_q_b)
                    idx_lo_cols.append(z_lo.round(8))
                    idx_hi_cols.append(z_hi.round(8))
                    for lj, r_min, r_max in zip(bs["raw_ljs"], bs["raw_min"], bs["raw_max"], strict=True):
                        col_q = xb_q[:, int(lj)]
                        c_lo = np.where(u_blk[:, int(lj)], float(r_min), col_q)
                        c_hi = np.where(u_blk[:, int(lj)], float(r_max), col_q)
                        raw_cols.append(col_q)
                        raw_lo_cols.append(c_lo)
                        raw_hi_cols.append(c_hi)
                all_c = idx_cols + raw_cols
                if not all_c:
                    continue
                F_q = np.column_stack(all_c).astype(np.float64, copy=False)
                F_lo = np.column_stack(idx_lo_cols + raw_lo_cols).astype(np.float64, copy=False)
                F_hi = np.column_stack(idx_hi_cols + raw_hi_cols).astype(np.float64, copy=False)
                _, p_hi_k = _eval_compact_gbdt_bounds(fm["gbdt_trees"], F_q, F_lo, F_hi)
                hi_votes += (p_hi_k >= cut_k).astype(np.int64)
            out |= hi_votes >= req
    return out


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
    use_r10_followup_wall: bool = False,
    use_r11_followup_wall_sharp: bool = False,
    num_cache: Any | None = None,
    num_km_kwargs: Mapping[str, Any] | None = None,
    capture_query_spec: bool = False,
) -> FollowupScreen:
    """Supplement the standard V3.5 checks. Use only validated RMST inputs."""
    if not isinstance(encounter_mode, str) or encounter_mode not in ENCOUNTER_MODES:
        raise ValueError(f"Unknown encounter_mode {encounter_mode!r}")
    if not isinstance(encounter_rich, bool):
        raise ValueError(f"encounter_rich must be a bool, got {encounter_rich!r}")
    if not isinstance(interaction_screen, bool):
        raise ValueError(f"interaction_screen must be a bool, got {interaction_screen!r}")
    if not isinstance(use_r10_followup_wall, bool):
        raise ValueError(f"use_r10_followup_wall must be a bool, got {use_r10_followup_wall!r}")
    if not isinstance(use_r11_followup_wall_sharp, bool):
        raise ValueError(
            f"use_r11_followup_wall_sharp must be a bool, got {use_r11_followup_wall_sharp!r}"
        )
    r10_active = bool(use_r10_followup_wall and interaction_screen)
    r11_active = bool(use_r11_followup_wall_sharp and r10_active)
    landmarks_use = _R10_LANDMARKS if r10_active else _LANDMARKS
    visit_win_use = _R10_VISIT_WINDOW if r10_active else _VISIT_WINDOW
    min_cnt_use = _R10_MIN_COUNT if r10_active else _MIN_COUNT
    min_imp_use = _R10_MIN_IMPACT if r10_active else _MIN_IMPACT
    h = float(study.rmst_horizon)
    t = np.clip(t_norm, 0.0, 1.0)
    t[t >= 1.0 - 1e-12] = 1.0
    censored = (event == 0) & (t < 1.0)
    tied = bool(np.any(np.diff(np.sort(t[censored])) <= 1e-12))
    family_size = (
        _R10_MULTIPLICITY
        if r10_active
        else (_INTERACTION_MULTIPLICITY if interaction_screen else _MULTIPLICITY)
    )
    warning = np.zeros(study.n_q, dtype=bool)
    definite = np.zeros_like(warning)
    advisory = np.zeros_like(warning)
    diag: dict[str, Any] = {
        "active": False,
        "fallback_reason": None,
        "n_landmarks": len(landmarks_use),
        "n_arm_landmarks_fitted": 0,
        "n_solver_failures": 0,
        "n_timing_tests": 0,
        "family_size": family_size,
        "alpha": _ALPHA,
        "calibration": (
            "dual_signature_held_out_timing_and_reverse_logrank"
            if r10_active
            else (
                "held_out_visit_enrichment_exchangeable_labels"
                if tied
                else "continuous_independent_timing_smooth_shape_4_reference"
            )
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
    if censored.sum() < min_cnt_use:
        diag["fallback_reason"] = "too_few_withdrawals"
        return result
    data = _make_folds(
        study,
        folds,
        encounter_mode=encounter_mode,
        encounter_rich=encounter_rich,
        include_multimodal=interaction_screen,
        num_cache=(num_cache if r10_active else None),
        num_km_kwargs=(num_km_kwargs if r10_active else None),
        capture_transform_specs=bool(capture_query_spec),
    )
    arm_query_specs: list[dict[str, Any]] = []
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
        strongest_wh = False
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
            if r11_active:
                # Strictly D_{-k}-local per-fold explicit-slot adaptive landmarks (ASTRA11-M2-P0-03):
                # zero full-arm censoring contact before fold splitting; explicit 1-to-1 slot correspondence!
                fold_slots: list[tuple[float, ...]] = [
                    _r11_adaptive_landmark_slots(t[f.train][censored[f.train] & ma[f.train]])
                    for f in data
                ]
                cand_specs: list[tuple[int | None, float, tuple[float, ...] | None]] = [
                    (
                        s_i,
                        0.0,
                        tuple(float(fold_slots[fi][s_i]) for fi in range(len(data))),
                    )
                    for s_i in range(len(_R11_ANCHOR_LANDMARKS) + len(_R11_QUANTILE_PROBS))
                ]
                min_cnt_tr_r11 = max(6, int(round(min_cnt_use * 0.65)))
            else:
                cand_specs = [(None, float(frac_u), None) for frac_u in landmarks_use]
                min_cnt_tr_r11 = min_cnt_use
            for slot_idx_c, fraction, fold_fracs_c in cand_specs:
                v = fraction + 1e-12
                start = fraction - visit_win_use
                recent: np.ndarray | None = None
                if fold_fracs_c is None:
                    withdrawn = ma & (t <= v) & censored
                    observed = ma & (t > v)
                    if min(withdrawn.sum(), observed.sum()) < min_cnt_use:
                        continue
                    if tied:
                        recent = withdrawn if start <= 0 else withdrawn & (t > start + 1e-12)
                        # Exact mathematical skip when Signature 2 is inactive: recent & group <= recent.
                        if (not r10_active) and int(recent.sum()) < min_cnt_use:
                            continue
                else:
                    # Strictly D_{-k}-local fold eligibility check (zero f.valid contact for any eligible fold)
                    any_elig_c = any(
                        min(
                            int((ma[f.train] & (t[f.train] <= float(fk) + 1e-12) & censored[f.train]).sum()),
                            int((ma[f.train] & (t[f.train] > float(fk) + 1e-12)).sum()),
                        )
                        >= min_cnt_tr_r11
                        for f, fk in zip(data, fold_fracs_c)
                    )
                    if not any_elig_c:
                        continue
                    # Placeholders only; _evaluate_fold_local_family computes strictly D_{-k}-local
                    # training masks, fold eligibility, and OOF validation indicators per fold!
                    withdrawn = np.zeros(len(t), dtype=bool)
                    observed = np.zeros(len(t), dtype=bool)
                lin_had_cand = False
                for fam_name in ("linear", "block_index_gbdt2"):
                    if (
                        (not r10_active)
                        and fam_name == "block_index_gbdt2"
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
                            use_r10_followup_wall=r10_active,
                            use_r11_followup_wall_sharp=r11_active,
                            fold_fractions=fold_fracs_c,
                            visit_window=visit_win_use,
                            slot_idx=slot_idx_c,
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
                    c_core_grp = summary.pop("_core_group", None)
                    c_det_grp = summary.pop("_detect_group", None)
                    c_withdrawn = summary.pop("_withdrawn_oof", withdrawn)
                    c_observed = summary.pop("_observed_oof", observed)
                    c_fold_fracs = summary.pop("_fold_fractions", None)
                    c_frac_eff = float(summary["landmark_fraction"])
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
                        or impact_tot < min_imp_use
                    ):
                        continue
                    diag["n_warning_landmarks"] += 1
                    cand_tuple = (
                        summary,
                        group,
                        margin,
                        c_withdrawn,
                        c_observed,
                        q_possible,
                        q_definite,
                        f_parts,
                        g_oof,
                        c_core_grp,
                        c_det_grp,
                        c_fold_fracs,
                    )
                    if r10_active:
                        # Prefer corroborated landmarks over uncorroborated earlier landmarks
                        # (matching _fit_fold_local_arm_partition) so an early partial cutoff
                        # never masks a later horizon-exhausted landmark.
                        c_cell = group & ma
                        if c_core_grp is not None and np.any(c_core_grp & ma):
                            c_int = c_cell & c_core_grp
                            if int(c_int.sum()) >= (40 if r11_active else 20):
                                c_int = c_int & (margin >= float(np.median(margin[c_int])))
                        else:
                            c_int_cut = float(np.median(margin[group & (c_withdrawn | c_observed)]))
                            c_int = c_cell & (margin >= c_int_cut)
                        c_rem = c_int & c_observed
                        c_res = c_rem & ((event == 1) | (t == 1.0))
                        if r11_active:
                            c_elig = c_withdrawn | c_observed
                            c_det_m = (c_det_grp & ma) if (c_det_grp is not None and np.any(c_det_grp & ma)) else c_cell
                            c_res_det = c_det_m & c_observed & ((event == 1) | (t == 1.0))
                            c_comp_m = ma & ~group
                            c_p_str = min(
                                float(summary.get("rev_logrank_p_adj", 1.0)),
                                float(summary.get("sig1_adjusted_p", 1.0)),
                            )
                            c_wh, _ = _corroborate_wall_withhold(
                                t_int=t[c_int],
                                ev_int=event[c_int],
                                n_elig_int=int((c_elig & c_int).sum()),
                                n_rem_int=int(c_rem.sum()),
                                n_res_int=int(c_res.sum()),
                                t_det=t[c_det_m],
                                ev_det=event[c_det_m],
                                n_elig_det=int((c_elig & c_det_m).sum()),
                                n_res_det=int(c_res_det.sum()),
                                t_comp=t[c_comp_m],
                                ev_comp=event[c_comp_m],
                                n_elig_comp=int((c_elig & c_comp_m).sum()),
                                k_obs_comp=int((c_observed & c_comp_m).sum()),
                                fraction=c_frac_eff,
                                p_strong_adj=c_p_str,
                                r10_active=True,
                                r11_active=True,
                            )
                        else:
                            c_gend = km_censor_survival_at(t[c_int], event[c_int], 1.0)
                            c_wh = bool(
                                (c_rem.sum() <= 1 and not c_res.any() and c_gend == 0.0)
                                or (
                                    c_rem.sum() == 0
                                    and not c_res.any()
                                    and _is_horizon_exhausted_sub(t[c_int], event[c_int], min_cens=5)
                                )
                            )
                        c_rank = (
                            0.0 if p_adj < 1e-4 else p_adj,
                            -round(impact_tot, 6),
                        )
                        if strongest is None:
                            strongest = cand_tuple
                            strongest_wh = c_wh
                        elif c_wh and not strongest_wh:
                            strongest = cand_tuple
                            strongest_wh = True
                        elif c_wh == strongest_wh:
                            s_p = float(strongest[0]["adjusted_timing_p"])
                            s_imp = float(strongest[0]["target_impact_fraction"])
                            s_rank = (0.0 if s_p < 1e-4 else s_p, -round(s_imp, 6))
                            if c_rank < s_rank:
                                strongest = cand_tuple
                    elif strongest is None or p_adj < strongest[0]["adjusted_timing_p"]:
                        strongest = cand_tuple

        if strongest is None:
            continue
        fold_fracs_win: tuple[float, ...] | None = None
        if len(strongest) == 12:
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
                core_grp_win,
                det_grp_win,
                fold_fracs_win,
            ) = strongest
        elif len(strongest) == 11:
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
                core_grp_win,
                det_grp_win,
            ) = strongest
        elif len(strongest) == 10:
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
                core_grp_win,
            ) = strongest
            det_grp_win = None
        else:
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
            core_grp_win = None
            det_grp_win = None
        cell = group & ma
        # Corroborate the loss in the higher-risk half, away from the score
        # boundary. One person cannot supply an empirical tail variance. A
        # single observed post-landmark restricted outcome vetoes withholding
        # in R9/R10; R11-06 adds a statistical competing-risks exhaustion clause.
        if r10_active and core_grp_win is not None and np.any(core_grp_win & ma):
            interior = cell & core_grp_win
            if int(interior.sum()) >= (40 if r11_active else 20):
                interior_cut = float(np.median(score_for_interior[interior]))
                interior = interior & (score_for_interior >= interior_cut)
            else:
                core_elig_w = core_grp_win & (withdrawn | observed)
                interior_cut = (
                    float(np.min(score_for_interior[core_elig_w]))
                    if np.any(core_elig_w)
                    else float(np.median(score_for_interior[group & (withdrawn | observed)]))
                )
        else:
            interior_cut = float(np.median(score_for_interior[group & (withdrawn | observed)]))
            interior = cell & (score_for_interior >= interior_cut)
        remaining = interior & observed
        resolved = remaining & ((event == 1) | (t == 1.0))
        if r11_active:
            elig_win = withdrawn | observed
            det_m_win = (det_grp_win & ma) if (det_grp_win is not None and np.any(det_grp_win & ma)) else cell
            res_det_win = det_m_win & observed & ((event == 1) | (t == 1.0))
            comp_m_win = ma & ~group
            p_str_win = min(
                float(summary.get("rev_logrank_p_adj", 1.0)),
                float(summary.get("sig1_adjusted_p", 1.0)),
            )
            withhold, g_end = _corroborate_wall_withhold(
                t_int=t[interior],
                ev_int=event[interior],
                n_elig_int=int((elig_win & interior).sum()),
                n_rem_int=int(remaining.sum()),
                n_res_int=int(resolved.sum()),
                t_det=t[det_m_win],
                ev_det=event[det_m_win],
                n_elig_det=int((elig_win & det_m_win).sum()),
                n_res_det=int(res_det_win.sum()),
                t_comp=t[comp_m_win],
                ev_comp=event[comp_m_win],
                n_elig_comp=int((elig_win & comp_m_win).sum()),
                k_obs_comp=int((observed & comp_m_win).sum()),
                fraction=float(summary["landmark_fraction"]),
                p_strong_adj=p_str_win,
                r10_active=True,
                r11_active=True,
            )
        else:
            g_end = km_censor_survival_at(t[interior], event[interior], 1.0)
            withhold = bool(
                (remaining.sum() <= 1 and not resolved.any() and g_end == 0.0)
                or (
                    r10_active
                    and remaining.sum() == 0
                    and not resolved.any()
                    and _is_horizon_exhausted_sub(t[interior], event[interior], min_cens=5)
                )
            )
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
        if capture_query_spec:
            fam_win = str(summary.get("model_family", "legacy_linear")) if interaction_screen else "legacy_linear"
            arm_query_specs.append(
                _export_arm_query_model(
                    arm=arm,
                    family_name=fam_win,
                    data=data,
                    withdrawn=withdrawn,
                    observed=observed,
                    use_r10_followup_wall=r10_active,
                    use_r11_followup_wall_sharp=r11_active,
                    cut_legacy=(None if interaction_screen else float(summary["score_cut"])),
                    fold_fractions=fold_fracs_win,
                    ma=ma,
                    t=t,
                    censored=censored,
                )
            )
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
                    use_r10_followup_wall=r10_active,
                    use_r11_followup_wall_sharp=r11_active,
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
    if capture_query_spec and arm_query_specs:
        result.query_spec = {
            "folds": [f.transform_spec for f in data],
            "arms": arm_query_specs,
        }
        result.query_tnum_specs = [f.tnum_spec for f in data]
    return result
