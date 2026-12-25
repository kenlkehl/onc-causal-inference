"""Fold-local 6-stream modality-presence features and capture-state shift diagnostics.

Implements Round 9 Section 3.1-3.2:
1. Dedicated compact ``"modality_presence"`` block (``fit_modality_presence_map``):
   - Whole-modality presence indicators across all 6 streams (manual, notes,
     encounters, labs, vitals, PROs), plus observed stream count.
   - Per-stream observed-channel fractions and top varying partial-channel
     ever-observed indicators (capped at 32 by training variance).
   - Numeric-text mention presence and top varying concept-presence indicators
     (capped at 16 by training variance).
   - Strictly fold-local: columns with zero training variance are dropped so
     complete-modality cohorts incur zero extra columns. Never inspects
     ``manual_feature_names`` for ranking or filtering.
2. Generalized 6-stream context-to-query capture-state shift detector
   (``compute_capture_state_shift``):
   - Strictly row-independent ``unseen_modality_capture_query_mask`` and
     ``unseen_joint_pattern_query_mask`` (exact 0.0 query-batch independence).
   - Read-only cohort shift summary (``cohort_shift_warning``) strictly
     firewalled from predictions and per-row masks.

Strictly zero ``np.empty``, zero hardcoded clinical vocabularies, zero leakage.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.special import erfc

from .featurizer_v2 import extract_note_numeric_mentions
from .schema import FactualStudy, PatientHistory

MODALITY_STREAMS: tuple[str, ...] = (
    "manual",
    "notes",
    "encounters",
    "labs",
    "vitals",
    "pros",
)
_TS_STREAMS: tuple[str, ...] = ("labs", "vitals", "pros")


@dataclass(frozen=True)
class _RowModalitySummary:
    """Strictly row-local summary of 6-stream availability and observed channel keys."""

    has_manual: bool
    manual_frac_obs: float
    has_notes: bool
    enc_state: str  # "missing", "empty", "populated"
    ts_channels: tuple[frozenset[str], frozenset[str], frozenset[str]]  # (labs, vitals, pros)
    text_num_keys: frozenset[str]

    @property
    def has_labs(self) -> bool:
        return bool(self.ts_channels[0])

    @property
    def has_vitals(self) -> bool:
        return bool(self.ts_channels[1])

    @property
    def has_pros(self) -> bool:
        return bool(self.ts_channels[2])

    @property
    def has_enc_feed(self) -> bool:
        return self.enc_state != "missing"

    @property
    def has_enc_visits(self) -> bool:
        return self.enc_state == "populated"

    def stream_states(self) -> tuple[str, str, str, str, str, str]:
        return (
            "present" if self.has_manual else "missing",
            "present" if self.has_notes else "missing",
            self.enc_state,
            "present" if self.has_labs else "missing",
            "present" if self.has_vitals else "missing",
            "present" if self.has_pros else "missing",
        )


def _valid_ts_channels(history: PatientHistory | None, stream: str) -> frozenset[str]:
    if history is None:
        return frozenset()
    mp = getattr(history, stream, None)
    if not mp:
        return frozenset()
    present: set[str] = set()
    for ch_key, obs_list in mp.items():
        if not obs_list:
            continue
        for d, v in obs_list:
            df, vf = float(d), float(v)
            if math.isfinite(df) and df <= 0.0 and math.isfinite(vf):
                present.add(str(ch_key))
                break
    return frozenset(present)


def _summarize_split(
    X_manual: np.ndarray | None,
    histories: Sequence[PatientHistory] | None,
    n_rows: int,
) -> tuple[_RowModalitySummary, ...]:
    has_manual_block = X_manual is not None and X_manual.ndim == 2 and X_manual.shape[1] > 0
    if has_manual_block:
        assert X_manual is not None
        xm = np.asarray(X_manual, dtype=np.float64)
        fin_m = np.isfinite(xm)
        d_m = float(xm.shape[1])
        man_fracs = np.sum(fin_m, axis=1) / max(d_m, 1.0)
        man_any = np.any(fin_m, axis=1)
    else:
        man_fracs = np.zeros(n_rows, dtype=np.float64)
        man_any = np.zeros(n_rows, dtype=bool)

    hs = histories if histories is not None else ()
    out: list[_RowModalitySummary] = []
    for i in range(n_rows):
        h = hs[i] if i < len(hs) else None
        if h is None:
            out.append(
                _RowModalitySummary(
                    has_manual=bool(man_any[i]),
                    manual_frac_obs=float(man_fracs[i]),
                    has_notes=False,
                    enc_state="missing",
                    ts_channels=(frozenset(), frozenset(), frozenset()),
                    text_num_keys=frozenset(),
                )
            )
            continue

        valid_notes = [
            nt for nt in (h.notes or ()) if math.isfinite(float(nt.day)) and float(nt.day) <= 0.0
        ]
        has_notes = len(valid_notes) > 0
        tnum_keys: set[str] = set()
        for nt in valid_notes:
            txt = str(nt.text or "")
            if any(ch.isdigit() for ch in txt):
                for k, _ in extract_note_numeric_mentions(txt):
                    tnum_keys.add(k)

        if h.encounters is None:
            enc_state = "missing"
        elif len(h.encounters) == 0:
            enc_state = "empty"
        else:
            enc_state = "populated"

        ts_chs = (
            _valid_ts_channels(h, "labs"),
            _valid_ts_channels(h, "vitals"),
            _valid_ts_channels(h, "pros"),
        )
        out.append(
            _RowModalitySummary(
                has_manual=bool(man_any[i]),
                manual_frac_obs=float(man_fracs[i]),
                has_notes=has_notes,
                enc_state=enc_state,
                ts_channels=ts_chs,
                text_num_keys=frozenset(tnum_keys),
            )
        )
    return tuple(out)


@dataclass(frozen=True)
class ModalityPresenceCache:
    """Strictly row-local parsed modality availability cache (zero cross-row sharing)."""

    ctx: tuple[_RowModalitySummary, ...]
    query: tuple[_RowModalitySummary, ...]


def prepare_modality_presence_cache(study: FactualStudy) -> ModalityPresenceCache:
    """Parse row-local modality availability separately for context and query splits."""
    return ModalityPresenceCache(
        ctx=_summarize_split(study.X_manual_ctx, study.histories_ctx, study.n_ctx),
        query=_summarize_split(study.X_manual_q, study.histories_q, study.n_q),
    )


@dataclass(frozen=True)
class ModalityPresenceMap:
    """Immutable fold-local modality-presence transformer."""

    names: tuple[str, ...]
    _ts_universe: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]
    _selected_ts_channels: tuple[tuple[int, str], ...]
    _selected_tnum_keys: tuple[str, ...]
    _keep: tuple[int, ...]
    _means: np.ndarray
    _scales: np.ndarray
    _clip: float = 6.0

    def _raw(self, rows: Sequence[_RowModalitySummary]) -> np.ndarray:
        n = len(rows)
        n_base = 12  # 9 stream-level + 3 per-stream observed-channel fractions
        n_ts = len(self._selected_ts_channels)
        n_tn = len(self._selected_tnum_keys)
        total = n_base + 1 + n_ts + n_tn  # +1 for mod__has_text_num
        mat = np.zeros((n, total), dtype=np.float64)
        u_lens = [max(len(u), 1) for u in self._ts_universe]
        u_sets = [frozenset(u) for u in self._ts_universe]

        for i, r in enumerate(rows):
            n_streams = (
                int(r.has_manual)
                + int(r.has_notes)
                + int(r.has_enc_visits)
                + int(r.has_labs)
                + int(r.has_vitals)
                + int(r.has_pros)
            )
            mat[i, 0] = 1.0 if r.has_manual else 0.0
            mat[i, 1] = r.manual_frac_obs
            mat[i, 2] = 1.0 if r.has_notes else 0.0
            mat[i, 3] = 1.0 if r.has_enc_feed else 0.0
            mat[i, 4] = 1.0 if r.has_enc_visits else 0.0
            mat[i, 5] = 1.0 if r.has_labs else 0.0
            mat[i, 6] = 1.0 if r.has_vitals else 0.0
            mat[i, 7] = 1.0 if r.has_pros else 0.0
            mat[i, 8] = float(n_streams)
            for s_idx in range(3):
                if self._ts_universe[s_idx]:
                    mat[i, 9 + s_idx] = float(len(r.ts_channels[s_idx] & u_sets[s_idx])) / float(u_lens[s_idx])
            mat[i, 12] = 1.0 if bool(r.text_num_keys) else 0.0

            col = 13
            for s_idx, ch_nm in self._selected_ts_channels:
                if ch_nm in r.ts_channels[s_idx]:
                    mat[i, col] = 1.0
                col += 1
            for k in self._selected_tnum_keys:
                if k in r.text_num_keys:
                    mat[i, col] = 1.0
                col += 1
        return mat

    def transform(self, rows: Sequence[_RowModalitySummary]) -> np.ndarray:
        n = len(rows)
        if not self.names:
            return np.zeros((n, 0), dtype=np.float64)
        raw = self._raw(rows)[:, list(self._keep)]
        z = (raw - self._means[None, :]) / self._scales[None, :]
        return np.ascontiguousarray(np.clip(z, -self._clip, self._clip), dtype=np.float64)


def fit_modality_presence_map(
    train_rows: Sequence[_RowModalitySummary],
    *,
    max_ts_channels: int = 32,
    max_tnum_keys: int = 16,
    clip_value: float = 6.0,
) -> ModalityPresenceMap:
    """Fit a strictly training-fold-local modality-presence feature map."""
    n = len(train_rows)
    if n < 2:
        return ModalityPresenceMap(
            names=(),
            _ts_universe=((), (), ()),
            _selected_ts_channels=(),
            _selected_tnum_keys=(),
            _keep=(),
            _means=np.zeros(0, dtype=np.float64),
            _scales=np.ones(0, dtype=np.float64),
            _clip=clip_value,
        )

    # 1. Discover longitudinal channels present on training rows and pick top varying ones
    ts_counts: list[Counter[str]] = [Counter(), Counter(), Counter()]
    for r in train_rows:
        for s_idx in range(3):
            for ch in r.ts_channels[s_idx]:
                ts_counts[s_idx][ch] += 1

    ts_universe = tuple(tuple(sorted(c.keys())) for c in ts_counts)
    ts_cands: list[tuple[float, int, str]] = []
    for s_idx in range(3):
        for ch, cnt in ts_counts[s_idx].items():
            if 0 < cnt < n:
                p_obs = float(cnt) / float(n)
                var_p = p_obs * (1.0 - p_obs)
                ts_cands.append((-round(var_p, 10), s_idx, ch))
    ts_cands.sort()
    selected_ts = tuple((s_idx, ch) for _, s_idx, ch in ts_cands[: max(0, int(max_ts_channels))])

    # 2. Discover varying numeric-text concept presence indicators
    tn_counts: Counter[str] = Counter()
    for r in train_rows:
        for k in r.text_num_keys:
            tn_counts[k] += 1
    min_tn = 2 if n < 40 else max(3, int(math.ceil(0.02 * n)))
    tn_cands: list[tuple[float, str]] = []
    for k, cnt in tn_counts.items():
        if min_tn <= cnt < n:
            p_obs = float(cnt) / float(n)
            tn_cands.append((-round(p_obs * (1.0 - p_obs), 10), k))
    tn_cands.sort()
    selected_tn = tuple(k for _, k in tn_cands[: max(0, int(max_tnum_keys))])

    raw_names = [
        "mod__has_manual",
        "mod__manual_frac_obs",
        "mod__has_notes",
        "mod__has_enc_feed",
        "mod__has_enc_visits",
        "mod__has_labs",
        "mod__has_vitals",
        "mod__has_pros",
        "mod__n_streams_present",
        "mod__frac_labs",
        "mod__frac_vitals",
        "mod__frac_pros",
        "mod__has_text_num",
        *(f"mod__obs__{_TS_STREAMS[s_idx]}__{ch}" for s_idx, ch in selected_ts),
        *(f"mod__obs__text_num__{k}" for k in selected_tn),
    ]

    probe = ModalityPresenceMap(
        names=tuple(raw_names),
        _ts_universe=ts_universe,  # type: ignore[arg-type]
        _selected_ts_channels=selected_ts,
        _selected_tnum_keys=selected_tn,
        _keep=tuple(range(len(raw_names))),
        _means=np.zeros(len(raw_names), dtype=np.float64),
        _scales=np.ones(len(raw_names), dtype=np.float64),
        _clip=clip_value,
    )
    raw = probe._raw(train_rows)
    means = np.mean(raw, axis=0)
    sds = np.std(raw, axis=0)
    keep = tuple(int(j) for j in np.flatnonzero(np.isfinite(sds) & (sds > 1e-10)))
    if not keep:
        return ModalityPresenceMap(
            names=(),
            _ts_universe=ts_universe,  # type: ignore[arg-type]
            _selected_ts_channels=selected_ts,
            _selected_tnum_keys=selected_tn,
            _keep=(),
            _means=np.zeros(0, dtype=np.float64),
            _scales=np.ones(0, dtype=np.float64),
            _clip=clip_value,
        )
    keep_idx = list(keep)
    return ModalityPresenceMap(
        names=tuple(raw_names[j] for j in keep_idx),
        _ts_universe=ts_universe,  # type: ignore[arg-type]
        _selected_ts_channels=selected_ts,
        _selected_tnum_keys=selected_tn,
        _keep=keep,
        _means=np.ascontiguousarray(means[keep_idx], dtype=np.float64),
        _scales=np.ascontiguousarray(np.maximum(sds[keep_idx], 1e-8), dtype=np.float64),
        _clip=clip_value,
    )


def _two_proportion_pvalue(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided pooled-variance normal-approximation p-value for two proportions."""
    if n1 <= 0 or n2 <= 0:
        return 1.0
    p1 = float(k1) / float(n1)
    p2 = float(k2) / float(n2)
    p_pool = float(k1 + k2) / float(n1 + n2)
    var = p_pool * (1.0 - p_pool) * (1.0 / float(n1) + 1.0 / float(n2))
    if var <= 1e-15:
        return 1.0 if abs(p1 - p2) <= 1e-12 else 0.0
    z = abs(p1 - p2) / math.sqrt(var)
    return float(erfc(z / math.sqrt(2.0)))


def compute_capture_state_shift(cache: ModalityPresenceCache) -> dict[str, Any]:
    """Compute 6-stream capture-state shift report with strictly row-independent query masks.

    ``unseen_modality_capture_query_mask[i]`` and ``unseen_joint_pattern_query_mask[i]``
    depend ONLY on context state counts and query row ``i`` (exact 0.0 batch independence).
    ``cohort_shift_warning`` is strictly read-only summary metadata and must never alter
    model predictions or per-row masks.
    """
    n_ctx = len(cache.ctx)
    n_q = len(cache.query)
    ctx_sigs = [r.stream_states() for r in cache.ctx]
    q_sigs = [r.stream_states() for r in cache.query]

    ctx_joint_set = frozenset(ctx_sigs)
    ctx_stream_counts: list[Counter[str]] = [Counter() for _ in range(len(MODALITY_STREAMS))]
    for sig in ctx_sigs:
        for s_idx, st_val in enumerate(sig):
            ctx_stream_counts[s_idx][st_val] += 1

    unseen_marginal = [False] * n_q
    unseen_joint = [False] * n_q
    unseen_by_stream = [0] * len(MODALITY_STREAMS)
    for qi, q_sig in enumerate(q_sigs):
        if q_sig not in ctx_joint_set:
            unseen_joint[qi] = True
        row_unseen = False
        for s_idx, st_val in enumerate(q_sig):
            if ctx_stream_counts[s_idx][st_val] == 0:
                row_unseen = True
                unseen_by_stream[s_idx] += 1
        unseen_marginal[qi] = row_unseen

    per_stream: dict[str, dict[str, Any]] = {}
    rate_shift_flag = False
    for s_idx, s_name in enumerate(MODALITY_STREAMS):
        if s_name == "encounters":
            k_ctx = sum(1 for sig in ctx_sigs if sig[s_idx] != "missing")
            k_q = sum(1 for sig in q_sigs if sig[s_idx] != "missing")
        else:
            k_ctx = sum(1 for sig in ctx_sigs if sig[s_idx] == "present")
            k_q = sum(1 for sig in q_sigs if sig[s_idx] == "present")
        ctx_rate = float(k_ctx) / float(max(n_ctx, 1))
        q_rate = float(k_q) / float(max(n_q, 1))
        abs_shift = abs(q_rate - ctx_rate)
        if n_q >= 20 and abs_shift >= 0.15 and _two_proportion_pvalue(k_ctx, n_ctx, k_q, n_q) < 0.01:
            rate_shift_flag = True
        per_stream[s_name] = {
            "ctx_rate": ctx_rate,
            "q_rate": q_rate,
            "abs_shift": abs_shift,
            "unseen_q_count": int(unseen_by_stream[s_idx]),
        }

    any_unseen = any(unseen_marginal)
    return {
        "per_stream": per_stream,
        "unseen_modality_capture_query_mask": unseen_marginal,
        "unseen_joint_pattern_query_mask": unseen_joint,
        "any_unseen_query_capture_state": bool(any_unseen),
        "cohort_shift_warning": bool(any_unseen or rate_shift_flag),
    }


@dataclass(frozen=True)
class ModalityPresenceView:
    """Immutable transformed modality-presence matrix with column names."""

    names: tuple[str, ...]
    values: np.ndarray

    @classmethod
    def transform(
        cls, model: ModalityPresenceMap, rows: Sequence[_RowModalitySummary]
    ) -> ModalityPresenceView:
        return cls(model.names, model.transform(rows))


class NestedModalityPresence:
    """Memoize fold-local modality-presence maps strictly per ordered training subset."""

    def __init__(self, rows: tuple[_RowModalitySummary, ...]) -> None:
        self.rows = rows
        self._cache: dict[tuple[int, ...], tuple[ModalityPresenceMap, ModalityPresenceView]] = {}
        self._evaluation: dict[tuple[tuple[int, ...], tuple[int, ...]], ModalityPresenceView] = {}

    def pair(
        self, train_idx: np.ndarray, hold_idx: np.ndarray
    ) -> tuple[ModalityPresenceView, ModalityPresenceView]:
        key = tuple(map(int, train_idx))
        ev = tuple(map(int, hold_idx))
        if (key, ev) not in self._evaluation:
            if len(set(key)) != len(key) or set(key).intersection(ev):
                raise ValueError("Overlapping or repeated modality-presence training rows")
            if min((*key, *ev), default=0) < 0 or max((*key, *ev), default=-1) >= len(self.rows):
                raise ValueError("Modality-presence subset outside outer training fold")
            if key not in self._cache:
                tr_rows = tuple(self.rows[i] for i in key)
                model = fit_modality_presence_map(tr_rows)
                self._cache[key] = model, ModalityPresenceView.transform(model, tr_rows)
            model = self._cache[key][0]
            self._evaluation[key, ev] = ModalityPresenceView.transform(
                model, tuple(self.rows[i] for i in ev)
            )
        return self._cache[key][1], self._evaluation[key, ev]


__all__ = [
    "MODALITY_STREAMS",
    "ModalityPresenceCache",
    "ModalityPresenceMap",
    "ModalityPresenceView",
    "NestedModalityPresence",
    "compute_capture_state_shift",
    "fit_modality_presence_map",
    "prepare_modality_presence_cache",
]
