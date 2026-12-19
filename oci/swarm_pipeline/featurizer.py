"""Strictly general-purpose, block-separated, fold-local multimodal longitudinal featurizer.

Designed for pre-index longitudinal clinical histories (notes, labs, vitals, PROs)
combined with optional manually specified structured covariates.

Core guarantees:
1. Strictly fold-local fitting (context-only / train-fold-only): ZERO query-batch
   leakage, ZERO validation-fold leakage, ZERO treatment/outcome leakage.
2. Row-independent deterministic per-patient parsing (cacheable across CV folds)
   strictly separated from cross-row fold-local statistics (imputation, scaling,
   channel/key discovery, TF-IDF vocabulary/IDF, and deterministic SVD).
3. Block-separated output (``BlockFeatures``) enabling downstream FWL differential
   shrinkage and modality-gated learners without high-dimensional propensity collapse
   or manual-confounder dilution.
4. Exact column-permutation and affine/binary-flip equivariance on ``manual``,
   exact bit-for-bit query-batch independence, zero NaN/Inf outputs, single-threaded
   CPU efficiency, and ZERO hardcoded dataset-specific lexicons or templates.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import linalg as sp_linalg
from scipy import sparse

CANONICAL_BLOCK_ORDER: tuple[str, ...] = (
    "manual",
    "longitudinal_ts",
    "text_numeric",
    "text_svd",
    "text_temporal",
    "text_lexical",
)

COMPACT_BLOCKS: tuple[str, ...] = (
    "manual",
    "longitudinal_ts",
    "text_numeric",
    "text_svd",
)

HIGHDIM_BLOCKS: tuple[str, ...] = (
    "text_temporal",
    "text_lexical",
)

# Universal English grammar & negation-scope regexes (zero task/domain vocabulary).
_CLAUSE_SPLIT_RE = re.compile(r"[.;!?\n]+|,\s*")
_WORD_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+(?:\.\d+)?")
# Fast non-backtracking number finder: anchors directly on numeric literals,
# then inspects a short bounded lookback slice for preceding label words.
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?)(?:/(\d+(?:\.\d+)?))?(?!\d|\.\d)"
)
_LOOKBACK_WORD_RE = re.compile(r"[A-Za-z][A-Za-z/_-]{0,24}")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

_PRE_NEG_WORDS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "neither",
        "nor",
        "without",
        "absent",
        "negative",
        "denies",
        "denied",
        "deny",
        "lacks",
        "lacking",
        "unlikely",
        "non",
        "cannot",
        "cant",
        "dont",
        "doesnt",
        "didnt",
        "isnt",
        "arent",
        "wasnt",
        "werent",
        "hasnt",
        "havent",
        "wont",
    }
)

_PRE_NEG_BIGRAMS: frozenset[tuple[str, str]] = frozenset(
    {
        ("ruled", "out"),
        ("rule", "out"),
        ("rules", "out"),
        ("free", "of"),
        ("negative", "for"),
        ("absent", "for"),
        ("no", "evidence"),
        ("no", "sign"),
        ("no", "signs"),
        ("without", "evidence"),
        ("not", "present"),
        ("not", "detected"),
        ("not", "seen"),
        ("not", "observed"),
    }
)

_POST_NEG_WORDS: frozenset[str] = frozenset(
    {
        "negative",
        "absent",
        "none",
        "denied",
        "unlikely",
        "free",
    }
)

_NEG_TERMINATORS: frozenset[str] = frozenset(
    {
        "but",
        "however",
        "although",
        "though",
        "except",
        "yet",
        "whereas",
        "while",
        "with",
        "positive",
        "present",
        "demonstrates",
        "shows",
        "reveals",
        "noted",
        "reports",
        "has",
        "had",
    }
)

_GLUE_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "for",
        "to",
        "in",
        "on",
        "at",
        "by",
        "or",
        "and",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "from",
        "as",
        "with",
        "any",
        "this",
        "that",
        "these",
        "those",
        "its",
        "it",
        "per",
        "into",
        "than",
        "then",
        "there",
        "their",
        "have",
        "has",
        "had",
        "evidence",
        "sign",
        "signs",
        "definite",
        "clear",
        "obvious",
    }
)

_TS_STAT_NAMES: tuple[str, ...] = (
    "last",
    "first",
    "mean",
    "min",
    "max",
    "std",
    "rec30",
    "slope30",
    "delta",
    "late_minus_early",
    "accel30",
    "recent_shift",
    "count",
    "time_since_last",
    "present",
)

_TEXT_NUM_STAT_NAMES: tuple[str, ...] = (
    "last",
    "mean",
    "min",
    "max",
    "std",
    "rec30",
    "slope30",
    "delta",
    "late_minus_early",
    "count",
    "time_since_last",
    "present",
)

_TS_CADENCE_NAMES: tuple[str, ...] = (
    "ts_cad__total_obs",
    "ts_cad__n_distinct_days",
    "ts_cad__n_channels_obs",
    "ts_cad__span_days",
    "ts_cad__time_since_last",
    "ts_cad__obs_30d",
    "ts_cad__obs_90d",
    "ts_cad__obs_early",
    "ts_cad__burst_30_ratio",
    "ts_cad__burst_90_vs_early",
    "ts_cad__labs_obs",
    "ts_cad__vitals_obs",
    "ts_cad__pros_obs",
)

_NOTE_CADENCE_NAMES: tuple[str, ...] = (
    "note_cad__count",
    "note_cad__span_days",
    "note_cad__time_since_last",
    "note_cad__time_since_first",
    "note_cad__len_mean",
    "note_cad__len_max",
    "note_cad__len_last",
    "note_cad__len_delta",
    "note_cad__count_14d",
    "note_cad__count_30d",
    "note_cad__count_90d",
    "note_cad__count_early",
    "note_cad__burst_30_ratio",
    "note_cad__burst_90_vs_early",
    "note_cad__neg_rate_mean",
    "note_cad__neg_rate_last",
    "note_cad__neg_rate_delta",
)

_IQR_TO_SD = 1.3489795003921634


@dataclass(frozen=True)
class BlockFeatures:
    """Block-separated float64 feature representation with zero NaN/Inf guarantee."""

    blocks: dict[str, np.ndarray]
    feature_names: dict[str, list[str]]
    block_order: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n_expected: int | None = None
        for bname in self.block_order:
            if bname not in self.blocks:
                raise ValueError(f"Block {bname!r} in block_order missing from blocks dict")
            arr = self.blocks[bname]
            if arr.ndim != 2 or arr.dtype != np.float64:
                raise ValueError(
                    f"Block {bname!r} must be 2D float64, got shape={arr.shape}, dtype={arr.dtype}"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Block {bname!r} contains NaN or Inf values")
            if n_expected is None:
                n_expected = int(arr.shape[0])
            elif arr.shape[0] != n_expected:
                raise ValueError(
                    f"Block {bname!r} row count {arr.shape[0]} != expected {n_expected}"
                )
            names = self.feature_names.get(bname)
            if names is None or len(names) != arr.shape[1]:
                raise ValueError(
                    f"feature_names[{bname!r}] length does not match block width {arr.shape[1]}"
                )

    @property
    def n_samples(self) -> int:
        if not self.block_order:
            return 0
        return int(self.blocks[self.block_order[0]].shape[0])

    @property
    def block_dims(self) -> dict[str, int]:
        return {b: int(self.blocks[b].shape[1]) for b in self.block_order}

    @property
    def total_dim(self) -> int:
        return sum(self.block_dims.values())

    @property
    def nonempty_blocks(self) -> tuple[str, ...]:
        return tuple(b for b in self.block_order if self.blocks[b].shape[1] > 0)

    def get(self, name: str) -> np.ndarray:
        if name in self.blocks:
            return self.blocks[name]
        return np.zeros((self.n_samples, 0), dtype=np.float64)

    def concat(self, names: Sequence[str] | None = None) -> np.ndarray:
        selected = self.block_order if names is None else tuple(names)
        parts = [self.blocks[b] for b in selected if b in self.blocks and self.blocks[b].shape[1] > 0]
        if not parts:
            return np.zeros((self.n_samples, 0), dtype=np.float64)
        if len(parts) == 1:
            return parts[0].copy()
        return np.ascontiguousarray(np.hstack(parts), dtype=np.float64)

    def concat_with_names(
        self, names: Sequence[str] | None = None
    ) -> tuple[np.ndarray, list[str], dict[str, slice]]:
        selected = self.block_order if names is None else tuple(names)
        parts: list[np.ndarray] = []
        out_names: list[str] = []
        slices: dict[str, slice] = {}
        offset = 0
        for b in selected:
            if b not in self.blocks:
                continue
            arr = self.blocks[b]
            w = int(arr.shape[1])
            slices[b] = slice(offset, offset + w)
            if w > 0:
                parts.append(arr)
                out_names.extend(self.feature_names[b])
                offset += w
        if not parts:
            return np.zeros((self.n_samples, 0), dtype=np.float64), [], slices
        mat = parts[0].copy() if len(parts) == 1 else np.ascontiguousarray(np.hstack(parts), dtype=np.float64)
        return mat, out_names, slices

    def compact_matrix(self) -> np.ndarray:
        return self.concat(COMPACT_BLOCKS)

    def highdim_matrix(self) -> np.ndarray:
        return self.concat(HIGHDIM_BLOCKS)

    def slice_rows(self, idx: np.ndarray | slice) -> BlockFeatures:
        new_blocks = {
            b: np.ascontiguousarray(self.blocks[b][idx], dtype=np.float64) for b in self.block_order
        }
        new_names = {b: list(self.feature_names[b]) for b in self.block_order}
        return BlockFeatures(
            blocks=new_blocks,
            feature_names=new_names,
            block_order=self.block_order,
            metadata=dict(self.metadata),
        )


@dataclass(frozen=True)
class _ParsedPatient:
    """Strictly row-independent deterministic per-patient parsed representation."""

    ts_stats: dict[tuple[str, str], tuple[float, ...]]
    ts_cadence: tuple[float, ...]
    has_ts_obs: bool
    n_notes: int
    note_cadence: tuple[float, ...]
    note_type_stats: dict[str, tuple[float, float, float]]
    text_num_stats: dict[str, tuple[float, ...]]
    text_num_multi: dict[str, bool]
    note_token_counts: tuple[dict[str, int], ...]
    note_rec_weights: tuple[float, ...]
    note_is_late: tuple[bool, ...]
    has_temporal_span: bool


@dataclass(frozen=True)
class _SplitRawCSR:
    """Pre-indexed sparse CSR count matrices for a split (pure bijection on tokens, zero stats)."""

    n_patients: int
    n_symbols: int
    # Exact log1p(raw_count) sparse CSR matrices indexed by symbol_id
    all_log_tf: sparse.csr_matrix
    rec_log_tf: sparse.csr_matrix
    early_log_tf: sparse.csr_matrix
    late_log_tf: sparse.csr_matrix
    # Per-note log1p(raw_count) CSR across all notes, with patient -> [start, end) pointer
    note_log_tf: sparse.csr_matrix
    note_indptr: np.ndarray  # shape (n_patients + 1,)


@dataclass(frozen=True)
class StudyParseCache:
    """Row-independent parsed cache + symbol-indexed sparse CSRs for one FactualStudy.

    Contains ZERO cross-row statistics (no DF, no IDF, no scaling, no imputation, no SVD).
    """

    study_id: str
    n_ctx: int
    n_q: int
    recency_tau_days: float
    include_prefix_tokens: bool
    ctx_parsed: tuple[_ParsedPatient, ...] | None
    q_parsed: tuple[_ParsedPatient, ...] | None
    # Symbol table built strictly from ctx tokens (bijection string <-> int)
    ctx_symbols: tuple[str, ...]
    ctx_sym_to_id: Mapping[str, int]
    ctx_csr: _SplitRawCSR | None
    q_csr: _SplitRawCSR | None
    _histories_ctx_ref: Any
    _histories_q_ref: Any

    def matches(self, study: Any, *, recency_tau_days: float, include_prefix_tokens: bool) -> bool:
        return (
            self.study_id == study.study_id
            and self.n_ctx == study.n_ctx
            and self.n_q == study.n_q
            and self.recency_tau_days == recency_tau_days
            and self.include_prefix_tokens == include_prefix_tokens
            and self._histories_ctx_ref is study.histories_ctx
            and self._histories_q_ref is study.histories_q
        )


def _ols_slope30(points: Sequence[tuple[float, float]]) -> float:
    m = len(points)
    if m < 2:
        return 0.0
    inv_m = 1.0 / float(m)
    mean_d = sum(d for d, _ in points) * inv_m
    mean_v = sum(v for _, v in points) * inv_m
    var_d = 0.0
    cov_dv = 0.0
    for d, v in points:
        dd = d - mean_d
        var_d += dd * dd
        cov_dv += dd * (v - mean_v)
    return (cov_dv / var_d) * 30.0 if var_d > 1e-10 else 0.0


def _summarize_series(
    days_vals: Sequence[tuple[float, float]], *, include_ts_extras: bool
) -> tuple[tuple[float, ...], int]:
    """Pure-Python fast longitudinal trajectory summary for pre-index (day <= 0, val)."""
    valid: list[tuple[float, float]] = []
    for d, v in days_vals:
        df = float(d)
        vf = float(v)
        if math.isfinite(df) and df <= 0.0 and math.isfinite(vf):
            valid.append((df, vf))

    m = len(valid)
    if m == 0:
        if include_ts_extras:
            return (math.nan,) * 5 + (0.0, math.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, math.nan, 0.0), 0
        return (math.nan,) * 4 + (0.0, math.nan, 0.0, 0.0, 0.0, 0.0, math.nan, 0.0), 0

    if m == 1:
        d0, v0 = valid[0]
        tsl = math.log1p(-d0 if d0 < 0.0 else 0.0)
        cnt_log = math.log1p(1.0)
        if include_ts_extras:
            return (v0, v0, v0, v0, v0, 0.0, v0, 0.0, 0.0, 0.0, 0.0, 0.0, cnt_log, tsl, 1.0), 1
        return (v0, v0, v0, v0, 0.0, v0, 0.0, 0.0, 0.0, cnt_log, tsl, 1.0), 1

    valid.sort(key=lambda item: item[0])
    d_last, last_v = valid[-1]
    first_v = valid[0][1]
    inv_m = 1.0 / float(m)

    sum_d = 0.0
    sum_v = 0.0
    min_v = first_v
    max_v = first_v
    w_sum = 0.0
    wv_sum = 0.0
    inv_30 = 1.0 / 30.0

    for d, v in valid:
        sum_d += d
        sum_v += v
        if v < min_v:
            min_v = v
        if v > max_v:
            max_v = v
        arg = (d - d_last) * inv_30
        w = math.exp(arg if arg > -50.0 else -50.0)
        w_sum += w
        wv_sum += w * v

    mean_d = sum_d * inv_m
    mean_v = sum_v * inv_m
    rec30_v = wv_sum / (w_sum if w_sum > 1e-12 else 1e-12)

    var_v = 0.0
    var_d = 0.0
    cov_dv = 0.0
    for d, v in valid:
        dd = d - mean_d
        dv = v - mean_v
        var_v += dv * dv
        var_d += dd * dd
        cov_dv += dd * dv

    std_v = math.sqrt(var_v * inv_m)
    slope30_v = (cov_dv / var_d) * 30.0 if var_d > 1e-10 else 0.0
    delta_v = last_v - first_v

    half = m // 2
    early_half = valid[:half]
    late_half = valid[half:]
    early_mean = sum(v for _, v in early_half) / float(len(early_half))
    late_mean = sum(v for _, v in late_half) / float(len(late_half))
    late_minus_early = late_mean - early_mean

    tsl = math.log1p(-d_last if d_last < 0.0 else 0.0)
    cnt_log = math.log1p(float(m))

    if include_ts_extras:
        accel30_v = (_ols_slope30(late_half) - _ols_slope30(early_half)) if m >= 4 else 0.0
        return (
            last_v,
            first_v,
            mean_v,
            min_v,
            max_v,
            std_v,
            rec30_v,
            slope30_v,
            delta_v,
            late_minus_early,
            accel30_v,
            rec30_v - mean_v,
            cnt_log,
            tsl,
            1.0,
        ), m
    return (
        last_v,
        mean_v,
        min_v,
        max_v,
        std_v,
        rec30_v,
        slope30_v,
        delta_v,
        late_minus_early,
        cnt_log,
        tsl,
        1.0,
    ), m


def _tokenize_note_negation_aware(
    text: str, *, include_prefix_tokens: bool = True
) -> tuple[dict[str, int], int, int]:
    """Universal English negation-scope tokenizer producing unigrams, bigrams, and 5-char prefixes."""
    if not text:
        return {}, 0, 0

    counts: dict[str, int] = {}
    total_content = 0
    total_neg = 0
    pre_neg = _PRE_NEG_WORDS
    pre_bi = _PRE_NEG_BIGRAMS
    post_neg = _POST_NEG_WORDS
    terms = _NEG_TERMINATORS
    glue = _GLUE_WORDS

    for clause in _CLAUSE_SPLIT_RE.split(text):
        raw_words = _WORD_RE.findall(clause)
        if not raw_words:
            continue

        norm_words: list[str] = []
        for rw in raw_words:
            ch0 = rw[0]
            if "0" <= ch0 <= "9":
                if "." not in rw and len(rw) <= 2:
                    norm_words.append(rw)
            else:
                norm_words.append(rw.lower().replace("'", ""))

        n_w = len(norm_words)
        if n_w == 0:
            continue

        neg_flags = [False] * n_w
        is_cue = [False] * n_w

        i = 0
        neg_remaining = 0
        while i < n_w:
            w = norm_words[i]
            if i + 1 < n_w and (w, norm_words[i + 1]) in pre_bi:
                is_cue[i] = True
                is_cue[i + 1] = True
                neg_remaining = 3
                i += 2
                continue
            if (
                w in post_neg
                and i > 0
                and not is_cue[i - 1]
                and (i == n_w - 1 or norm_words[i + 1] in terms or w == "free")
            ):
                tagged = 0
                j = i - 1
                while j >= 0 and tagged < 2:
                    if is_cue[j] or norm_words[j] in terms:
                        break
                    if norm_words[j] not in glue:
                        neg_flags[j] = True
                        tagged += 1
                    j -= 1
                is_cue[i] = True
                neg_remaining = 0
                i += 1
                continue
            if w in pre_neg:
                is_cue[i] = True
                neg_remaining = 3
                i += 1
                continue
            if w in terms:
                neg_remaining = 0
                i += 1
                continue
            if neg_remaining > 0 and w not in glue:
                neg_flags[i] = True
                neg_remaining -= 1
            i += 1

        emitted: list[str] = []
        for idx in range(n_w):
            if is_cue[idx]:
                continue
            w = norm_words[idx]
            if w in glue or (len(w) == 1 and not ("0" <= w[0] <= "9")):
                continue
            total_content += 1
            if neg_flags[idx]:
                total_neg += 1
                tok = "NEG_" + w
                emitted.append(tok)
                counts[tok] = counts.get(tok, 0) + 1
                if include_prefix_tokens and len(w) >= 6 and w.isalpha():
                    ptok = "NEG_PFX_" + w[:5]
                    counts[ptok] = counts.get(ptok, 0) + 1
            else:
                emitted.append(w)
                counts[w] = counts.get(w, 0) + 1
                if include_prefix_tokens and len(w) >= 6 and w.isalpha():
                    ptok = "PFX_" + w[:5]
                    counts[ptok] = counts.get(ptok, 0) + 1

        for idx in range(len(emitted) - 1):
            btok = emitted[idx] + "__" + emitted[idx + 1]
            counts[btok] = counts.get(btok, 0) + 1

    return counts, total_content, total_neg


def _extract_note_numeric_mentions(text: str) -> list[tuple[str, float]]:
    """Fast non-backtracking dynamic (<normalized_key>, float_value) extraction from free text."""
    if not text:
        return []
    mentions: list[tuple[str, float]] = []
    glue = _GLUE_WORDS

    for match in _NUMBER_TOKEN_RE.finditer(text):
        num1_s = match.group(1)
        num2_s = match.group(2)
        try:
            v1 = float(num1_s)
        except ValueError:
            continue
        if not math.isfinite(v1) or abs(v1) > 1e12:
            continue

        # Bounded lookback up to 48 chars before number, stopping at sentence/clause boundaries
        start = match.start()
        lb_start = start - 48 if start > 48 else 0
        prefix = text[lb_start:start]
        # Truncate at last clause delimiter or digit so we only bind immediately preceding label words
        cut = -1
        for delim in (".", ";", ",", "!", "?", "\n", "(", ")"):
            pos = prefix.rfind(delim)
            if pos > cut:
                cut = pos
        if cut >= 0:
            prefix = prefix[cut + 1 :]
        # Strip trailing ':' or '=' and whitespace
        prefix_s = prefix.rstrip(" \t:=")
        if not prefix_s:
            continue

        raw_toks = _LOOKBACK_WORD_RE.findall(prefix_s)
        if not raw_toks:
            continue
        # Only inspect the last 3 label words before the number
        words: list[str] = []
        for tok in raw_toks[-3:]:
            cleaned = _NON_ALNUM_RE.sub("", tok.lower())
            if cleaned and any("a" <= ch <= "z" for ch in cleaned):
                words.append(cleaned)
        while words and words[0] in glue:
            words.pop(0)
        while words and words[-1] in glue:
            words.pop()
        if not words:
            continue

        tail = words[-1]
        if len(tail) < 2:
            continue

        keys: list[str] = []
        if len(words) >= 2:
            keys.append(words[-2] + "_" + tail)
        if tail not in keys:
            keys.append(tail)

        for k in keys:
            mentions.append((k, v1))

        if num2_s is not None:
            try:
                v2 = float(num2_s)
            except ValueError:
                v2 = math.nan
            if math.isfinite(v2) and abs(v2) <= 1e12:
                for k in keys:
                    mentions.append((k + "__slash2", v2))
    return mentions


def _parse_single_patient(
    h: Any,
    *,
    recency_tau_days: float = 45.0,
    include_prefix_tokens: bool = True,
) -> _ParsedPatient:
    """Pure, deterministic, row-independent parsing of one PatientHistory."""
    # --- 1. Structured time-series (labs, vitals, pros) ---
    ts_stats: dict[tuple[str, str], tuple[float, ...]] = {}
    all_ts_days: list[float] = []
    stream_counts = [0, 0, 0]
    for s_idx, s_name in enumerate(("labs", "vitals", "pros")):
        mp = getattr(h, s_name, None) or {}
        for ch_key, obs_list in mp.items():
            if not obs_list:
                continue
            stats, cnt = _summarize_series(obs_list, include_ts_extras=True)
            if cnt > 0:
                ts_stats[(s_name, str(ch_key))] = stats
                stream_counts[s_idx] += cnt
                for d, v in obs_list:
                    df = float(d)
                    vf = float(v)
                    if math.isfinite(df) and df <= 0.0 and math.isfinite(vf):
                        all_ts_days.append(df)

    total_obs = len(all_ts_days)
    has_ts_obs = total_obs > 0
    if has_ts_obs:
        max_d = max(all_ts_days)
        min_d = min(all_ts_days)
        distinct_days = len({round(d, 3) for d in all_ts_days})
        obs_30 = 0
        obs_90 = 0
        obs_early = 0
        for d in all_ts_days:
            if d >= -30.0:
                obs_30 += 1
            if d >= -90.0:
                obs_90 += 1
            else:
                obs_early += 1
        ts_cadence = (
            math.log1p(float(total_obs)),
            math.log1p(float(distinct_days)),
            float(len(ts_stats)),
            math.log1p(max(0.0, max_d - min_d)),
            math.log1p(max(0.0, -max_d)),
            math.log1p(float(obs_30)),
            math.log1p(float(obs_90)),
            math.log1p(float(obs_early)),
            (float(obs_30) + 0.5) / (float(total_obs) + 1.0),
            (float(obs_90) + 0.5) / (float(obs_early) + 1.0),
            math.log1p(float(stream_counts[0])),
            math.log1p(float(stream_counts[1])),
            math.log1p(float(stream_counts[2])),
        )
    else:
        ts_cadence = (
            0.0,
            0.0,
            0.0,
            0.0,
            math.nan,
            0.0,
            0.0,
            0.0,
            0.0,
            0.5,
            0.0,
            0.0,
            0.0,
        )

    # --- 2. Longitudinal pre-index clinical notes ---
    raw_notes = getattr(h, "notes", ()) or ()
    valid_notes = [
        nt
        for nt in raw_notes
        if math.isfinite(float(nt.day)) and float(nt.day) <= 0.0
    ]
    valid_notes.sort(key=lambda nt: (float(nt.day), str(nt.note_type), str(nt.text)))
    n_notes = len(valid_notes)

    if n_notes == 0:
        return _ParsedPatient(
            ts_stats=ts_stats,
            ts_cadence=ts_cadence,
            has_ts_obs=has_ts_obs,
            n_notes=0,
            note_cadence=(
                0.0,
                0.0,
                math.nan,
                math.nan,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.5,
                0.0,
                0.0,
                0.0,
            ),
            note_type_stats={},
            text_num_stats={},
            text_num_multi={},
            note_token_counts=(),
            note_rec_weights=(),
            note_is_late=(),
            has_temporal_span=False,
        )

    note_days: list[float] = []
    note_lens: list[float] = []
    note_neg_rates: list[float] = []
    note_tok_list: list[dict[str, int]] = []
    type_days: dict[str, list[float]] = defaultdict(list)
    num_series: dict[str, list[tuple[float, float]]] = defaultdict(list)

    for nt in valid_notes:
        d = float(nt.day)
        note_days.append(d)
        ntype = str(nt.note_type).strip().lower() or "unknown"
        type_days[ntype].append(d)

        txt = str(nt.text)
        t_counts, n_tok, n_neg = _tokenize_note_negation_aware(
            txt, include_prefix_tokens=include_prefix_tokens
        )
        note_tok_list.append(t_counts)
        note_lens.append(float(n_tok))
        note_neg_rates.append(float(n_neg) / float(n_tok) if n_tok > 0 else 0.0)

        for k, v in _extract_note_numeric_mentions(txt):
            num_series[k].append((d, v))

    max_nd = note_days[-1]
    min_nd = note_days[0]
    span_nd = max(0.0, max_nd - min_nd)
    c14 = 0
    c30 = 0
    c90 = 0
    c_early = 0
    for d in note_days:
        if d >= -14.0:
            c14 += 1
        if d >= -30.0:
            c30 += 1
        if d >= -90.0:
            c90 += 1
        else:
            c_early += 1
    inv_nn = 1.0 / float(n_notes)
    len_mean = math.log1p(sum(note_lens) * inv_nn)
    len_max = math.log1p(max(note_lens))
    len_last = math.log1p(note_lens[-1])
    len_first = math.log1p(note_lens[0])
    neg_mean = sum(note_neg_rates) * inv_nn
    neg_last = note_neg_rates[-1]
    neg_first = note_neg_rates[0]

    note_cadence = (
        math.log1p(float(n_notes)),
        math.log1p(span_nd),
        math.log1p(max(0.0, -max_nd)),
        math.log1p(max(0.0, -min_nd)),
        len_mean,
        len_max,
        len_last,
        len_last - len_first,
        math.log1p(float(c14)),
        math.log1p(float(c30)),
        math.log1p(float(c90)),
        math.log1p(float(c_early)),
        (float(c30) + 0.5) / (float(n_notes) + 1.0),
        (float(c90) + 0.5) / (float(c_early) + 1.0),
        neg_mean,
        neg_last,
        neg_last - neg_first,
    )

    note_type_stats: dict[str, tuple[float, float, float]] = {}
    for ntype, dlist in type_days.items():
        cnt_t = len(dlist)
        r30_t = sum(1 for d in dlist if d >= -30.0)
        max_dt = max(dlist)
        rec_t = math.exp(max(max_dt / 60.0, -50.0))
        note_type_stats[ntype] = (math.log1p(float(cnt_t)), math.log1p(float(r30_t)), rec_t)

    text_num_stats: dict[str, tuple[float, ...]] = {}
    text_num_multi: dict[str, bool] = {}
    for k, dv_list in num_series.items():
        stats, cnt = _summarize_series(dv_list, include_ts_extras=False)
        if cnt > 0:
            text_num_stats[k] = stats
            text_num_multi[k] = cnt >= 2

    inv_tau = 1.0 / max(float(recency_tau_days), 1.0)
    raw_w = [math.exp(max((d - max_nd) * inv_tau, -50.0)) for d in note_days]
    w_sum = sum(raw_w)
    inv_wsum = 1.0 / (w_sum if w_sum > 1e-12 else 1e-12)
    note_rec_weights = tuple(w * inv_wsum for w in raw_w)

    has_temporal_span = span_nd > 1e-9
    if has_temporal_span:
        t_mid = 0.5 * (min_nd + max_nd)
        note_is_late = tuple(d > t_mid for d in note_days)
    else:
        note_is_late = ()

    return _ParsedPatient(
        ts_stats=ts_stats,
        ts_cadence=ts_cadence,
        has_ts_obs=has_ts_obs,
        n_notes=n_notes,
        note_cadence=note_cadence,
        note_type_stats=note_type_stats,
        text_num_stats=text_num_stats,
        text_num_multi=text_num_multi,
        note_token_counts=tuple(note_tok_list),
        note_rec_weights=note_rec_weights,
        note_is_late=note_is_late,
        has_temporal_span=has_temporal_span,
    )


def _build_split_raw_csr(
    parsed: Sequence[_ParsedPatient],
    sym_to_id: Mapping[str, int],
    n_symbols: int,
) -> _SplitRawCSR:
    """Build per-note raw count CSR ONCE and derive all/rec/early/late via C-speed sparse ops."""
    n = len(parsed)
    note_indptr = np.zeros(n + 1, dtype=np.int64)
    total_notes = 0
    for i, p in enumerate(parsed):
        total_notes += p.n_notes
        note_indptr[i + 1] = total_notes

    if n == 0 or n_symbols == 0 or total_notes == 0:
        empty_p = sparse.csr_matrix((n, n_symbols), dtype=np.float64)
        empty_n = sparse.csr_matrix((total_notes, n_symbols), dtype=np.float64)
        return _SplitRawCSR(
            n_patients=n,
            n_symbols=n_symbols,
            all_log_tf=empty_p,
            rec_log_tf=empty_p,
            early_log_tf=empty_p,
            late_log_tf=empty_p,
            note_log_tf=empty_n,
            note_indptr=note_indptr,
        )

    # Single pass over note_token_counts -> unsorted CSR, then sort once in C
    n_indptr = np.zeros(total_notes + 1, dtype=np.int64)
    indices_list: list[int] = []
    data_list: list[float] = []
    get_id = sym_to_id.get

    p_rec_data = np.empty(total_notes, dtype=np.float64)
    p_early_data = np.zeros(total_notes, dtype=np.float64)
    p_late_data = np.zeros(total_notes, dtype=np.float64)

    note_row = 0
    for p in parsed:
        if p.n_notes == 0:
            continue
        rec_w = p.note_rec_weights
        is_late_t = p.note_is_late
        has_span = p.has_temporal_span
        for m_idx, d in enumerate(p.note_token_counts):
            p_rec_data[note_row] = rec_w[m_idx]
            if has_span:
                if is_late_t[m_idx]:
                    p_late_data[note_row] = 1.0
                else:
                    p_early_data[note_row] = 1.0
            for tok, cnt in d.items():
                j = get_id(tok)
                if j is not None and cnt > 0:
                    indices_list.append(j)
                    data_list.append(float(cnt))
            note_row += 1
            n_indptr[note_row] = len(indices_list)

    if not data_list:
        empty_p = sparse.csr_matrix((n, n_symbols), dtype=np.float64)
        empty_n = sparse.csr_matrix((total_notes, n_symbols), dtype=np.float64)
        return _SplitRawCSR(
            n_patients=n,
            n_symbols=n_symbols,
            all_log_tf=empty_p,
            rec_log_tf=empty_p,
            early_log_tf=empty_p,
            late_log_tf=empty_p,
            note_log_tf=empty_n,
            note_indptr=note_indptr,
        )

    note_counts = sparse.csr_matrix(
        (
            np.asarray(data_list, dtype=np.float64),
            np.asarray(indices_list, dtype=np.int64),
            n_indptr,
        ),
        shape=(total_notes, n_symbols),
        dtype=np.float64,
    )
    note_counts.sort_indices()

    note_cols = np.arange(total_notes, dtype=np.int64)
    P_all = sparse.csr_matrix(
        (np.ones(total_notes, dtype=np.float64), note_cols, note_indptr),
        shape=(n, total_notes),
        dtype=np.float64,
    )
    P_rec = sparse.csr_matrix(
        (p_rec_data, note_cols, note_indptr),
        shape=(n, total_notes),
        dtype=np.float64,
    )
    P_early = sparse.csr_matrix(
        (p_early_data, note_cols, note_indptr),
        shape=(n, total_notes),
        dtype=np.float64,
    )
    P_early.eliminate_zeros()
    P_late = sparse.csr_matrix(
        (p_late_data, note_cols, note_indptr),
        shape=(n, total_notes),
        dtype=np.float64,
    )
    P_late.eliminate_zeros()

    all_csr = (P_all @ note_counts).tocsr()
    all_csr.sort_indices()
    np.log1p(all_csr.data, out=all_csr.data)

    rec_csr = (P_rec @ note_counts).tocsr()
    rec_csr.sort_indices()
    np.log1p(rec_csr.data, out=rec_csr.data)

    early_csr = (P_early @ note_counts).tocsr()
    early_csr.sort_indices()
    np.log1p(early_csr.data, out=early_csr.data)

    late_csr = (P_late @ note_counts).tocsr()
    late_csr.sort_indices()
    np.log1p(late_csr.data, out=late_csr.data)

    # Convert note_counts in place to log1p(count)
    np.log1p(note_counts.data, out=note_counts.data)

    return _SplitRawCSR(
        n_patients=n,
        n_symbols=n_symbols,
        all_log_tf=all_csr,
        rec_log_tf=rec_csr,
        early_log_tf=early_csr,
        late_log_tf=late_csr,
        note_log_tf=note_counts,
        note_indptr=note_indptr,
    )


def _slice_split_notes(
    raw_csr: _SplitRawCSR,
    patient_idx: np.ndarray | None,
    col_ids: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Extract per-note log-TF CSR and local note_indptr for selected patients & columns."""
    if patient_idx is None:
        return raw_csr.note_log_tf[:, col_ids].tocsr(), raw_csr.note_indptr

    starts = raw_csr.note_indptr[patient_idx]
    ends = raw_csr.note_indptr[patient_idx + 1]
    counts = ends - starts
    local_indptr = np.zeros(len(patient_idx) + 1, dtype=np.int64)
    np.cumsum(counts, out=local_indptr[1:])
    total_notes = int(local_indptr[-1])
    if total_notes == 0:
        return sparse.csr_matrix((0, len(col_ids)), dtype=np.float64), local_indptr

    note_rows = np.empty(total_notes, dtype=np.int64)
    pos = 0
    for s, e in zip(starts.tolist(), ends.tolist()):
        c = e - s
        if c > 0:
            note_rows[pos : pos + c] = np.arange(s, e, dtype=np.int64)
            pos += c
    return raw_csr.note_log_tf[note_rows][:, col_ids].tocsr(), local_indptr


def _csr_apply_idf_and_l2(M_log_tf: sparse.csr_matrix, idf: np.ndarray) -> sparse.csr_matrix:
    """Multiply CSR log-TF entries by idf[col] and L2-normalize every non-empty row in C."""
    M = M_log_tf.copy()
    M.sort_indices()
    if M.nnz == 0:
        return M
    M.data *= idf[M.indices]
    row_nnz = np.diff(M.indptr)
    nonempty = np.where(row_nnz > 0)[0]
    if nonempty.size > 0:
        starts = M.indptr[nonempty]
        row_sq = np.add.reduceat(M.data * M.data, starts)
        inv_norms = np.zeros(M.shape[0], dtype=np.float64)
        inv_norms[nonempty] = 1.0 / np.maximum(np.sqrt(row_sq), 1e-300)
        M.data *= np.repeat(inv_norms, row_nnz)
    return M


def _csr_note_norms_after_idf(note_log_tf: sparse.csr_matrix, idf: np.ndarray) -> np.ndarray:
    """Compute exact full-vocab per-note L2 norms after IDF scaling."""
    n_notes = note_log_tf.shape[0]
    if n_notes == 0 or note_log_tf.nnz == 0:
        return np.zeros(n_notes, dtype=np.float64)
    scaled = note_log_tf.data * idf[note_log_tf.indices]
    row_nnz = np.diff(note_log_tf.indptr)
    nonempty = np.where(row_nnz > 0)[0]
    out = np.zeros(n_notes, dtype=np.float64)
    if nonempty.size > 0:
        row_sq = np.add.reduceat(scaled * scaled, note_log_tf.indptr[nonempty])
        out[nonempty] = np.sqrt(row_sq)
    return out


def _compute_peak_stats_and_matrix(
    note_tfidf: sparse.csr_matrix,
    note_indptr: np.ndarray,
    M_all: sparse.csr_matrix,
    *,
    col_subset: list[int] | None = None,
    chunk_patients: int = 256,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute per-column variance of (M_max - M_all) or directly extract dense subset.

    Uses chunked C-level ``np.maximum.reduceat`` for low RAM and exact row independence.
    """
    n = M_all.shape[0]
    if col_subset is not None:
        k = len(col_subset)
        if k == 0 or n == 0:
            return np.zeros(k, dtype=np.float64), np.zeros((n, k), dtype=np.float64)
        sub_notes = note_tfidf[:, col_subset]
        sub_all = M_all[:, col_subset]
        out = np.zeros((n, k), dtype=np.float64)
        for p0 in range(0, n, chunk_patients):
            p1 = min(n, p0 + chunk_patients)
            ns = int(note_indptr[p0])
            ne = int(note_indptr[p1])
            if ne > ns:
                local_ptr = note_indptr[p0 : p1 + 1] - ns
                counts = np.diff(local_ptr)
                nonempty = np.where(counts > 0)[0]
                if nonempty.size > 0:
                    dense_n = sub_notes[ns:ne].toarray()
                    starts = local_ptr[nonempty]
                    max_chunk = np.maximum.reduceat(dense_n, starts, axis=0)
                    out[p0 + nonempty] = max_chunk
            out[p0:p1] -= sub_all[p0:p1].toarray()
        return np.var(out, axis=0), np.ascontiguousarray(out, dtype=np.float64)

    # Full-vocab column variance of M_peak = M_max - M_all without holding dense (n, V)
    v = M_all.shape[1]
    if n == 0 or v == 0:
        return np.zeros(v, dtype=np.float64), None
    col_sum = np.zeros(v, dtype=np.float64)
    col_sq = np.zeros(v, dtype=np.float64)
    for p0 in range(0, n, chunk_patients):
        p1 = min(n, p0 + chunk_patients)
        ns = int(note_indptr[p0])
        ne = int(note_indptr[p1])
        chunk_max = np.zeros((p1 - p0, v), dtype=np.float64)
        if ne > ns:
            local_ptr = note_indptr[p0 : p1 + 1] - ns
            counts = np.diff(local_ptr)
            nonempty = np.where(counts > 0)[0]
            if nonempty.size > 0:
                dense_n = note_tfidf[ns:ne].toarray()
                starts = local_ptr[nonempty]
                chunk_max[nonempty] = np.maximum.reduceat(dense_n, starts, axis=0)
        chunk_diff = chunk_max - M_all[p0:p1].toarray()
        col_sum += np.sum(chunk_diff, axis=0)
        col_sq += np.sum(chunk_diff * chunk_diff, axis=0)
    mean = col_sum / float(n)
    var = np.maximum(col_sq / float(n) - mean * mean, 0.0)
    return var, None


class _AffineRobustScaler:
    """Fold-local median-impute + affine-equivariant robust scaler.

    For binary columns (<=2 unique finite train values): mean/std scaling so
    x -> 1 - x produces exact sign negation z -> -z with mean 0 and std 1.
    For continuous columns (>=3 unique finite train values): median/IQR (fallback
    to std) with symmetric clipping followed by zero-mean/unit-std normalization,
    preserving exact affine equivariance x -> a*x + b => z -> sign(a)*z while
    preventing single extreme outliers from distorting scale.
    """

    def __init__(self, clip_value: float = 10.0) -> None:
        self.clip_value = float(clip_value)
        self.n_features: int = 0
        self.medians: np.ndarray = np.empty(0, dtype=np.float64)
        self.is_binary: np.ndarray = np.empty(0, dtype=bool)
        self.loc1: np.ndarray = np.empty(0, dtype=np.float64)
        self.scale1: np.ndarray = np.empty(0, dtype=np.float64)
        self.loc2: np.ndarray = np.empty(0, dtype=np.float64)
        self.scale2: np.ndarray = np.empty(0, dtype=np.float64)
        self.non_const: np.ndarray = np.empty(0, dtype=bool)
        self.keep_mask: np.ndarray = np.empty(0, dtype=bool)
        self._miss_cols: np.ndarray = np.empty(0, dtype=np.int64)
        self._miss_mean: np.ndarray = np.empty(0, dtype=np.float64)
        self._miss_std: np.ndarray = np.empty(0, dtype=np.float64)

    def fit_transform(
        self,
        X: np.ndarray,
        *,
        drop_constant: bool = False,
        add_missing_indicators: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        n, p = X.shape
        self.n_features = p
        if p == 0:
            self.non_const = np.zeros(0, dtype=bool)
            self.keep_mask = np.zeros(0, dtype=bool)
            self._miss_cols = np.zeros(0, dtype=np.int64)
            self._miss_mean = np.zeros(0, dtype=np.float64)
            self._miss_std = np.ones(0, dtype=np.float64)
            return np.zeros((n, 0), dtype=np.float64), np.zeros(0, dtype=np.int64)

        is_bad = ~np.isfinite(X)
        medians = np.zeros(p, dtype=np.float64)
        is_binary = np.zeros(p, dtype=bool)
        for j in range(p):
            col_j = X[:, j]
            bad_j = is_bad[:, j]
            valid = col_j[~bad_j] if np.any(bad_j) else col_j
            if valid.size == 0:
                medians[j] = 0.0
                is_binary[j] = True
            else:
                medians[j] = float(np.median(valid))
                # Fast binary check: sample first 3 distinct values early
                v_min = float(np.min(valid))
                v_max = float(np.max(valid))
                if v_min == v_max:
                    is_binary[j] = True
                else:
                    is_binary[j] = bool(np.all((valid == v_min) | (valid == v_max)))

        X_imp = np.where(is_bad, medians[None, :], X)
        loc1 = np.zeros(p, dtype=np.float64)
        scale1 = np.ones(p, dtype=np.float64)
        loc2 = np.zeros(p, dtype=np.float64)
        scale2 = np.ones(p, dtype=np.float64)
        non_const = np.zeros(p, dtype=bool)

        Z = np.empty((n, p), dtype=np.float64)
        c = self.clip_value

        for j in range(p):
            col = X_imp[:, j]
            sd = float(np.std(col))
            if sd <= 1e-12:
                loc1[j] = float(np.mean(col))
                scale1[j] = 1.0
                loc2[j] = 0.0
                scale2[j] = 1.0
                Z[:, j] = 0.0
                non_const[j] = False
                continue

            non_const[j] = True
            if is_binary[j]:
                mu = float(np.mean(col))
                loc1[j] = mu
                scale1[j] = sd
                u = np.clip((col - mu) / sd, -c, c)
                loc2[j] = 0.0
                scale2[j] = 1.0
                Z[:, j] = u
            else:
                med = float(np.median(col))
                q25, q75 = np.percentile(col, [25.0, 75.0])
                iqr_sd = float(q75 - q25) / _IQR_TO_SD
                sc = iqr_sd if iqr_sd > 1e-8 else sd
                loc1[j] = med
                scale1[j] = sc
                u = np.clip((col - med) / sc, -c, c)
                u_mean = float(np.mean(u))
                u_sd = float(np.std(u))
                if u_sd <= 1e-12:
                    u_sd = 1.0
                    non_const[j] = False
                loc2[j] = u_mean
                scale2[j] = u_sd
                Z[:, j] = np.clip((u - u_mean) / u_sd, -c, c)

        self.medians = medians
        self.is_binary = is_binary
        self.loc1 = loc1
        self.scale1 = scale1
        self.loc2 = loc2
        self.scale2 = scale2
        self.non_const = non_const
        self.keep_mask = non_const if drop_constant else np.ones(p, dtype=bool)

        Z_out = Z[:, self.keep_mask]

        if add_missing_indicators:
            miss_rate = np.mean(is_bad, axis=0)
            miss_cols = np.where((miss_rate > 0.0) & (miss_rate < 1.0))[0].astype(np.int64)
            self._miss_cols = miss_cols
            if miss_cols.size > 0:
                M = is_bad[:, miss_cols].astype(np.float64)
                m_mean = np.mean(M, axis=0)
                m_std = np.std(M, axis=0)
                m_std = np.where(m_std > 1e-12, m_std, 1.0)
                self._miss_mean = m_mean
                self._miss_std = m_std
                M_z = np.clip((M - m_mean[None, :]) / m_std[None, :], -c, c)
                Z_out = np.hstack([Z_out, M_z])
            else:
                self._miss_mean = np.zeros(0, dtype=np.float64)
                self._miss_std = np.ones(0, dtype=np.float64)
        else:
            self._miss_cols = np.zeros(0, dtype=np.int64)
            self._miss_mean = np.zeros(0, dtype=np.float64)
            self._miss_std = np.ones(0, dtype=np.float64)

        return np.ascontiguousarray(Z_out, dtype=np.float64), self._miss_cols.copy()

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n, p = X.shape
        if p != self.n_features:
            raise ValueError(f"Expected {self.n_features} columns, got {p}")
        if p == 0:
            return np.zeros((n, 0), dtype=np.float64)

        is_bad = ~np.isfinite(X)
        X_imp = np.where(is_bad, self.medians[None, :], X)
        c = self.clip_value

        u = np.clip((X_imp - self.loc1[None, :]) / self.scale1[None, :], -c, c)
        Z = np.clip((u - self.loc2[None, :]) / self.scale2[None, :], -c, c)
        if not np.all(self.non_const):
            Z[:, ~self.non_const] = 0.0
        Z_out = Z[:, self.keep_mask]

        if self._miss_cols.size > 0:
            M = is_bad[:, self._miss_cols].astype(np.float64)
            M_z = np.clip((M - self._miss_mean[None, :]) / self._miss_std[None, :], -c, c)
            Z_out = np.hstack([Z_out, M_z])
        return np.ascontiguousarray(Z_out, dtype=np.float64)


def _fit_deterministic_centered_svd(
    M: sparse.csr_matrix, n_components: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic centered SVD of sparse CSR matrix M -> (col_mean, proj, scores).

    Uses BLAS DGEMM Gram + partial ``scipy.linalg.eigh(subset_by_index=...)`` for fast
    exact eigendecomposition, then sparse CSR projection so transform is bit-for-bit
    invariant to query batch size.
    """
    n, v = M.shape
    k_max = min(int(n_components), n - 1, v)
    if k_max <= 0 or M.nnz == 0:
        return (
            np.zeros(v, dtype=np.float64),
            np.zeros((v, 0), dtype=np.float64),
            np.zeros((n, 0), dtype=np.float64),
        )

    use_dense = (n * v) <= 4_000_000 and (M.nnz / max(n * v, 1)) > 0.015

    if use_dense:
        Mc = M.toarray()
        mu = np.mean(Mc, axis=0)
        Mc -= mu[None, :]
        if v <= n:
            G = Mc.T @ Mc
            evals, evecs = sp_linalg.eigh(
                G,
                subset_by_index=(v - k_max, v - 1),
                driver="evr",
                check_finite=False,
            )
            order = np.argsort(evals)[::-1]
            order = order[evals[order] > 1e-10]
            if order.size == 0:
                return mu, np.zeros((v, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)
            proj = np.ascontiguousarray(evecs[:, order], dtype=np.float64)
        else:
            K = Mc @ Mc.T
            evals, U = sp_linalg.eigh(
                K,
                subset_by_index=(n - k_max, n - 1),
                driver="evr",
                check_finite=False,
            )
            order = np.argsort(evals)[::-1]
            order = order[evals[order] > 1e-10]
            if order.size == 0:
                return mu, np.zeros((v, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)
            svals = np.sqrt(evals[order])
            U_k = U[:, order]
            proj = (Mc.T @ U_k) / svals[None, :]
            p_norms = np.linalg.norm(proj, axis=0)
            proj = np.divide(proj, np.maximum(p_norms[None, :], 1e-12))
            proj = np.ascontiguousarray(proj, dtype=np.float64)
    else:
        mu = np.asarray(M.mean(axis=0), dtype=np.float64).ravel()
        if v <= n:
            G = (M.T @ M).toarray()
            G -= float(n) * np.outer(mu, mu)
            G = 0.5 * (G + G.T)
            evals, evecs = sp_linalg.eigh(
                G,
                subset_by_index=(v - k_max, v - 1),
                driver="evr",
                check_finite=False,
            )
            order = np.argsort(evals)[::-1]
            order = order[evals[order] > 1e-10]
            if order.size == 0:
                return mu, np.zeros((v, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)
            proj = np.ascontiguousarray(evecs[:, order], dtype=np.float64)
        else:
            K = (M @ M.T).toarray()
            m_mu = np.asarray(M @ mu, dtype=np.float64).ravel()
            mu_sq = float(np.dot(mu, mu))
            K -= m_mu[:, None]
            K -= m_mu[None, :]
            K += mu_sq
            K = 0.5 * (K + K.T)
            evals, U = sp_linalg.eigh(
                K,
                subset_by_index=(n - k_max, n - 1),
                driver="evr",
                check_finite=False,
            )
            order = np.argsort(evals)[::-1]
            order = order[evals[order] > 1e-10]
            if order.size == 0:
                return mu, np.zeros((v, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)
            svals = np.sqrt(evals[order])
            U_k = U[:, order]
            mtu = np.asarray(M.T @ U_k, dtype=np.float64)
            u_sum = np.sum(U_k, axis=0)
            proj = (mtu - np.outer(mu, u_sum)) / svals[None, :]
            p_norms = np.linalg.norm(proj, axis=0)
            proj = np.divide(proj, np.maximum(p_norms[None, :], 1e-12))
            proj = np.ascontiguousarray(proj, dtype=np.float64)

    for j in range(proj.shape[1]):
        idx = int(np.argmax(np.abs(proj[:, j])))
        if proj[idx, j] < 0.0:
            proj[:, j] *= -1.0

    offset = mu @ proj
    scores = np.asarray(M @ proj, dtype=np.float64) - offset[None, :]
    return mu, proj, np.ascontiguousarray(scores, dtype=np.float64)


def _transform_centered_svd(
    M: sparse.csr_matrix, mu: np.ndarray, proj: np.ndarray
) -> np.ndarray:
    if proj.shape[1] == 0:
        return np.zeros((M.shape[0], 0), dtype=np.float64)
    offset = mu @ proj
    return np.ascontiguousarray(np.asarray(M @ proj, dtype=np.float64) - offset[None, :], dtype=np.float64)


def _sparse_col_variance(M: sparse.csr_matrix) -> np.ndarray:
    n = M.shape[0]
    if n == 0 or M.shape[1] == 0:
        return np.zeros(M.shape[1], dtype=np.float64)
    mean = np.asarray(M.mean(axis=0), dtype=np.float64).ravel()
    sq_mean = np.asarray(M.multiply(M).mean(axis=0), dtype=np.float64).ravel()
    return np.maximum(sq_mean - mean * mean, 0.0)


def _soft_standardize_fit(
    X: np.ndarray, *, clip_value: float = 10.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, p = X.shape
    if p == 0:
        return np.zeros((n, 0), dtype=np.float64), np.zeros(0, dtype=np.float64), np.ones(0, dtype=np.float64)
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    pos_std = std[std > 1e-12]
    if pos_std.size == 0:
        return np.zeros((n, p), dtype=np.float64), mean, np.ones(p, dtype=np.float64)
    med_std = float(np.median(pos_std))
    scale = np.maximum(std, 0.5 * med_std)
    Z = np.clip((X - mean[None, :]) / scale[None, :], -clip_value, clip_value)
    return np.ascontiguousarray(Z, dtype=np.float64), mean, scale


def _soft_standardize_transform(
    X: np.ndarray, mean: np.ndarray, scale: np.ndarray, *, clip_value: float = 10.0
) -> np.ndarray:
    if X.shape[1] == 0:
        return np.zeros((X.shape[0], 0), dtype=np.float64)
    return np.ascontiguousarray(
        np.clip((X - mean[None, :]) / scale[None, :], -clip_value, clip_value),
        dtype=np.float64,
    )


def _rms_standardize_fit(
    X: np.ndarray, *, clip_value: float = 10.0
) -> tuple[np.ndarray, np.ndarray, float]:
    """Center each column and divide the block by its single RMS component std.

    Preserves exact orthogonal PCA/SVD singular-value geometry while placing the
    block on the same O(1) scale as standardized structured covariates.
    """
    n, p = X.shape
    if p == 0:
        return np.zeros((n, 0), dtype=np.float64), np.zeros(0, dtype=np.float64), 1.0
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    rms = float(np.sqrt(np.mean(std * std)))
    if rms <= 1e-12:
        return np.zeros((n, p), dtype=np.float64), mean, 1.0
    Z = np.clip((X - mean[None, :]) / rms, -clip_value, clip_value)
    return np.ascontiguousarray(Z, dtype=np.float64), mean, rms


def _rms_standardize_transform(
    X: np.ndarray, mean: np.ndarray, rms: float, *, clip_value: float = 10.0
) -> np.ndarray:
    if X.shape[1] == 0:
        return np.zeros((X.shape[0], 0), dtype=np.float64)
    return np.ascontiguousarray(
        np.clip((X - mean[None, :]) / rms, -clip_value, clip_value),
        dtype=np.float64,
    )


def _deduplicate_prefix_cols(
    X: np.ndarray, col_indices: list[int], col_names: list[str], *, corr_thresh: float = 0.999
) -> tuple[list[int], list[str]]:
    """Drop redundant PFX_ / NEG_PFX_ columns nearly collinear with exact word columns on train fold.

    Vectorized single-GEMM check; never drops distinct exact lexical word/bigram columns.
    """
    m = len(col_indices)
    if m <= 1:
        return col_indices, col_names

    sub = X[:, col_indices]
    centered = sub - np.mean(sub, axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0)
    valid_norm = norms > 1e-12
    unit = np.zeros_like(centered)
    unit[:, valid_norm] = centered[:, valid_norm] / norms[None, valid_norm]

    exact_pos = [p for p in range(m) if valid_norm[p] and "PFX_" not in col_names[p]]
    pfx_pos = [p for p in range(m) if valid_norm[p] and "PFX_" in col_names[p]]

    if not pfx_pos:
        return [col_indices[p] for p in exact_pos], [col_names[p] for p in exact_pos]

    kept_pos = list(exact_pos)
    # Single GEMM: compare all PFX_ candidates against all exact tokens at once
    if exact_pos:
        dots = np.abs(unit[:, exact_pos].T @ unit[:, pfx_pos])
        max_exact_dot = np.max(dots, axis=0)
        rem_pfx = [p for p, d in zip(pfx_pos, max_exact_dot.tolist()) if d < corr_thresh]
    else:
        rem_pfx = list(pfx_pos)

    # Deduplicate remaining PFX_ against each other via a single Gram matrix
    if len(rem_pfx) > 1:
        G_pfx = np.abs(unit[:, rem_pfx].T @ unit[:, rem_pfx])
        kept_pfx_local: list[int] = []
        for idx in range(len(rem_pfx)):
            if not any(G_pfx[prev, idx] >= corr_thresh for prev in kept_pfx_local):
                kept_pfx_local.append(idx)
        rem_pfx = [rem_pfx[idx] for idx in kept_pfx_local]

    kept_pos.extend(rem_pfx)
    kept_pos.sort()
    return [col_indices[p] for p in kept_pos], [col_names[p] for p in kept_pos]


class MultimodalLongitudinalFeaturizer:
    """Strictly fold-local, block-separated multimodal longitudinal clinical featurizer.

    Produces six cleanly separated float64 blocks in canonical FWL priority order:
    ``("manual", "longitudinal_ts", "text_numeric", "text_svd", "text_temporal", "text_lexical")``.
    """

    def __init__(
        self,
        *,
        max_svd_vocab: int = 1024,
        svd_lexical_dim: int = 28,
        svd_recency_dim: int = 14,
        svd_delta_dim: int = 6,
        svd_temporal_dim: int | None = None,
        max_lexical_features: int = 256,
        max_temporal_rec_features: int = 160,
        max_temporal_delta_features: int = 48,
        max_temporal_peak_features: int = 0,
        max_numeric_keys: int = 32,
        min_numeric_key_fraction: float = 0.03,
        max_note_types: int = 20,
        min_df_fraction: float = 0.01,
        max_df_fraction: float = 1.0,
        recency_tau_days: float = 45.0,
        clip_value: float = 10.0,
        include_prefix_tokens: bool = True,
    ) -> None:
        self.max_svd_vocab = int(max_svd_vocab)
        self.svd_lexical_dim = int(svd_lexical_dim)
        if svd_temporal_dim is not None:
            t_dim = max(0, int(svd_temporal_dim))
            self.svd_recency_dim = (2 * t_dim) // 3
            self.svd_delta_dim = t_dim - self.svd_recency_dim
        else:
            self.svd_recency_dim = max(0, int(svd_recency_dim))
            self.svd_delta_dim = max(0, int(svd_delta_dim))
        self.svd_temporal_dim = self.svd_recency_dim + self.svd_delta_dim
        self.max_lexical_features = int(max_lexical_features)
        self.max_temporal_rec_features = int(max_temporal_rec_features)
        self.max_temporal_delta_features = int(max_temporal_delta_features)
        self.max_temporal_peak_features = int(max_temporal_peak_features)
        self.max_numeric_keys = int(max_numeric_keys)
        self.min_numeric_key_fraction = float(min_numeric_key_fraction)
        self.max_note_types = int(max_note_types)
        self.min_df_fraction = float(min_df_fraction)
        self.max_df_fraction = float(max_df_fraction)
        self.recency_tau_days = float(recency_tau_days)
        self.clip_value = float(clip_value)
        self.include_prefix_tokens = bool(include_prefix_tokens)

        self._fitted: bool = False
        self._reset_state()

    def _reset_state(self) -> None:
        self._fitted = False
        self._has_manual: bool = False
        self._has_histories: bool = False

        self._manual_scaler = _AffineRobustScaler(clip_value=self.clip_value)
        self._manual_raw_names: list[str] = []
        self._manual_feat_names: list[str] = []
        self._manual_metadata: dict[str, Any] = {}

        self._ts_active: bool = False
        self._ts_channels: list[tuple[str, str]] = []
        self._ts_scaler = _AffineRobustScaler(clip_value=self.clip_value)
        self._ts_feat_names: list[str] = []

        self._tn_active: bool = False
        self._note_types: list[str] = []
        self._text_num_keys: list[tuple[str, bool]] = []
        self._tn_scaler = _AffineRobustScaler(clip_value=self.clip_value)
        self._tn_feat_names: list[str] = []

        self._text_active: bool = False
        self._text_has_temporal: bool = False
        self._vocab: dict[str, int] = {}
        self._vocab_terms: list[str] = []
        self._idf: np.ndarray = np.empty(0, dtype=np.float64)

        self._svd_lex_mu: np.ndarray = np.empty(0, dtype=np.float64)
        self._svd_lex_proj: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._svd_lex_mean: np.ndarray = np.empty(0, dtype=np.float64)
        self._svd_lex_rms: float = 1.0
        self._svd_rec_mu: np.ndarray = np.empty(0, dtype=np.float64)
        self._svd_rec_proj: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._svd_rec_mean: np.ndarray = np.empty(0, dtype=np.float64)
        self._svd_rec_rms: float = 1.0
        self._svd_delta_mu: np.ndarray = np.empty(0, dtype=np.float64)
        self._svd_delta_proj: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._svd_delta_mean: np.ndarray = np.empty(0, dtype=np.float64)
        self._svd_delta_rms: float = 1.0
        self._svd_feat_names: list[str] = []

        self._lex_col_idx: list[int] = []
        self._lex_mean: np.ndarray = np.empty(0, dtype=np.float64)
        self._lex_scale: np.ndarray = np.empty(0, dtype=np.float64)
        self._lex_feat_names: list[str] = []

        self._temp_rec_idx: list[int] = []
        self._temp_delta_idx: list[int] = []
        self._temp_peak_idx: list[int] = []
        self._temp_mean: np.ndarray = np.empty(0, dtype=np.float64)
        self._temp_scale: np.ndarray = np.empty(0, dtype=np.float64)
        self._temp_feat_names: list[str] = []

    def clone(self) -> MultimodalLongitudinalFeaturizer:
        return MultimodalLongitudinalFeaturizer(
            max_svd_vocab=self.max_svd_vocab,
            svd_lexical_dim=self.svd_lexical_dim,
            svd_recency_dim=self.svd_recency_dim,
            svd_delta_dim=self.svd_delta_dim,
            max_lexical_features=self.max_lexical_features,
            max_temporal_rec_features=self.max_temporal_rec_features,
            max_temporal_delta_features=self.max_temporal_delta_features,
            max_temporal_peak_features=self.max_temporal_peak_features,
            max_numeric_keys=self.max_numeric_keys,
            min_numeric_key_fraction=self.min_numeric_key_fraction,
            max_note_types=self.max_note_types,
            min_df_fraction=self.min_df_fraction,
            max_df_fraction=self.max_df_fraction,
            recency_tau_days=self.recency_tau_days,
            clip_value=self.clip_value,
            include_prefix_tokens=self.include_prefix_tokens,
        )

    def _parse_histories(self, histories: Sequence[Any]) -> tuple[_ParsedPatient, ...]:
        return tuple(
            _parse_single_patient(
                h,
                recency_tau_days=self.recency_tau_days,
                include_prefix_tokens=self.include_prefix_tokens,
            )
            for h in histories
        )

    def prepare_cache(self, study: Any) -> StudyParseCache:
        """Pre-parse row-independent per-patient structures & raw log-TF CSRs once per study."""
        ctx_parsed = (
            None if study.histories_ctx is None else self._parse_histories(study.histories_ctx)
        )
        q_parsed = (
            None if study.histories_q is None else self._parse_histories(study.histories_q)
        )

        # Build symbol table strictly from ctx tokens (bijection string <-> int, zero statistics)
        if ctx_parsed is not None and any(p.n_notes > 0 for p in ctx_parsed):
            sym_set: set[str] = set()
            for p in ctx_parsed:
                for d in p.note_token_counts:
                    sym_set.update(d.keys())
            ctx_symbols = tuple(sorted(sym_set))
            ctx_sym_to_id = {tok: j for j, tok in enumerate(ctx_symbols)}
            n_sym = len(ctx_symbols)
            ctx_csr = _build_split_raw_csr(ctx_parsed, ctx_sym_to_id, n_sym)
            q_csr = (
                None
                if q_parsed is None
                else _build_split_raw_csr(q_parsed, ctx_sym_to_id, n_sym)
            )
        else:
            ctx_symbols = ()
            ctx_sym_to_id = {}
            ctx_csr = None
            q_csr = None

        return StudyParseCache(
            study_id=study.study_id,
            n_ctx=study.n_ctx,
            n_q=study.n_q,
            recency_tau_days=self.recency_tau_days,
            include_prefix_tokens=self.include_prefix_tokens,
            ctx_parsed=ctx_parsed,
            q_parsed=q_parsed,
            ctx_symbols=ctx_symbols,
            ctx_sym_to_id=ctx_sym_to_id,
            ctx_csr=ctx_csr,
            q_csr=q_csr,
            _histories_ctx_ref=study.histories_ctx,
            _histories_q_ref=study.histories_q,
        )

    def _build_raw_ts_matrix(self, parsed: Sequence[_ParsedPatient]) -> np.ndarray:
        n = len(parsed)
        if not self._ts_active:
            return np.zeros((n, 0), dtype=np.float64)
        n_ch = len(self._ts_channels)
        n_stat = len(_TS_STAT_NAMES)
        n_cad = len(_TS_CADENCE_NAMES)
        out = np.empty((n, n_ch * n_stat + n_cad), dtype=np.float64)
        missing_row = (math.nan,) * 5 + (0.0, math.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, math.nan, 0.0)
        for i, p in enumerate(parsed):
            col = 0
            ts_map = p.ts_stats
            for ch in self._ts_channels:
                out[i, col : col + n_stat] = ts_map.get(ch, missing_row)
                col += n_stat
            out[i, col : col + n_cad] = p.ts_cadence
        return out

    def _build_raw_text_numeric_matrix(self, parsed: Sequence[_ParsedPatient]) -> np.ndarray:
        n = len(parsed)
        if not self._tn_active:
            return np.zeros((n, 0), dtype=np.float64)

        n_cad = len(_NOTE_CADENCE_NAMES)
        n_nt = len(self._note_types) * 3
        n_num_cols = sum(len(_TEXT_NUM_STAT_NAMES) if is_m else 3 for _, is_m in self._text_num_keys)
        out = np.empty((n, n_cad + n_nt + n_num_cols), dtype=np.float64)
        missing_multi = (math.nan,) * 4 + (0.0, math.nan, 0.0, 0.0, 0.0, 0.0, math.nan, 0.0)
        missing_single = (math.nan, math.nan, 0.0)

        for i, p in enumerate(parsed):
            col = 0
            out[i, col : col + n_cad] = p.note_cadence
            col += n_cad
            nt_map = p.note_type_stats
            for ntype in self._note_types:
                out[i, col : col + 3] = nt_map.get(ntype, (0.0, 0.0, 0.0))
                col += 3
            num_map = p.text_num_stats
            for key, is_multi in self._text_num_keys:
                st = num_map.get(key)
                if is_multi:
                    out[i, col : col + 12] = missing_multi if st is None else st
                    col += 12
                else:
                    if st is None:
                        out[i, col : col + 3] = missing_single
                    else:
                        out[i, col] = st[0]
                        out[i, col + 1] = st[10]
                        out[i, col + 2] = st[11]
                    col += 3
        return out

    def _fit_and_transform_internal(
        self,
        X_manual: np.ndarray | None,
        histories: Sequence[Any] | None,
        feature_names: tuple[str, ...] | None = None,
        *,
        _parsed: Sequence[_ParsedPatient] | None = None,
        _raw_csr: _SplitRawCSR | None = None,
        _row_idx: np.ndarray | None = None,
        _symbols: tuple[str, ...] | None = None,
        _sym_to_id: Mapping[str, int] | None = None,
    ) -> BlockFeatures:
        self._reset_state()

        if X_manual is None and histories is None and _parsed is None:
            raise ValueError("At least one of X_manual or histories must be provided")

        if X_manual is not None:
            Xm = np.asarray(X_manual, dtype=np.float64)
            if Xm.ndim != 2:
                raise ValueError(f"X_manual must be 2D, got shape {Xm.shape}")
            n = int(Xm.shape[0])
        else:
            Xm = None
            n = len(_parsed) if _parsed is not None else len(histories)  # type: ignore[arg-type]

        if histories is not None and len(histories) != n:
            raise ValueError(f"histories length {len(histories)} != n {n}")
        if _parsed is not None and len(_parsed) != n:
            raise ValueError(f"_parsed length {len(_parsed)} != n {n}")

        # --- Block 1: manual ---
        if Xm is not None and Xm.shape[1] > 0:
            self._has_manual = True
            d_raw = int(Xm.shape[1])
            if feature_names is not None and len(feature_names) == d_raw:
                self._manual_raw_names = [str(nm) for nm in feature_names]
            else:
                self._manual_raw_names = [f"x_{j:03d}" for j in range(d_raw)]

            Z_manual, miss_cols = self._manual_scaler.fit_transform(
                Xm, drop_constant=False, add_missing_indicators=True
            )
            self._manual_feat_names = [f"manual__{nm}" for nm in self._manual_raw_names] + [
                f"manual_miss__{self._manual_raw_names[int(j)]}" for j in miss_cols
            ]
            is_bin_tuple = tuple(bool(v) for v in self._manual_scaler.is_binary)
            self._manual_metadata = {
                "manual_n_raw": d_raw,
                "manual_is_binary": is_bin_tuple,
                "manual_binary_indices": tuple(j for j, b in enumerate(is_bin_tuple) if b),
                "manual_continuous_indices": tuple(j for j, b in enumerate(is_bin_tuple) if not b),
                "manual_missing_indicator_indices": tuple(range(d_raw, Z_manual.shape[1])),
                "manual_missing_source_cols": tuple(int(j) for j in miss_cols),
            }
        else:
            self._has_manual = False
            Z_manual = np.zeros((n, 0), dtype=np.float64)
            self._manual_feat_names = []
            self._manual_metadata = {
                "manual_n_raw": 0,
                "manual_is_binary": (),
                "manual_binary_indices": (),
                "manual_continuous_indices": (),
                "manual_missing_indicator_indices": (),
                "manual_missing_source_cols": (),
            }

        # --- History-based blocks ---
        if histories is not None or _parsed is not None:
            self._has_histories = True
            parsed = _parsed if _parsed is not None else self._parse_histories(histories)  # type: ignore[arg-type]
        else:
            self._has_histories = False
            parsed = ()

        # --- Block 2: longitudinal_ts ---
        if self._has_histories and any(p.has_ts_obs for p in parsed):
            ch_counts: Counter[tuple[str, str]] = Counter()
            for p in parsed:
                for ch in p.ts_stats.keys():
                    ch_counts[ch] += 1
            min_ch = 1 if n < 50 else max(2, int(0.01 * n))
            channels = sorted(ch for ch, cnt in ch_counts.items() if cnt >= min_ch)
            if not channels:
                channels = sorted(ch_counts.keys())
            self._ts_channels = channels
            self._ts_active = True
            raw_ts = self._build_raw_ts_matrix(parsed)
            raw_ts_names = [
                f"ts__{s}__{ch}__{st}" for s, ch in channels for st in _TS_STAT_NAMES
            ] + list(_TS_CADENCE_NAMES)
            Z_ts, _ = self._ts_scaler.fit_transform(
                raw_ts, drop_constant=True, add_missing_indicators=False
            )
            self._ts_feat_names = [
                nm for nm, keep in zip(raw_ts_names, self._ts_scaler.keep_mask, strict=True) if keep
            ]
        else:
            self._ts_active = False
            Z_ts = np.zeros((n, 0), dtype=np.float64)
            self._ts_feat_names = []

        # --- Block 3: text_numeric ---
        has_any_notes = self._has_histories and any(p.n_notes > 0 for p in parsed)
        if has_any_notes:
            self._tn_active = True
            nt_counts: Counter[str] = Counter()
            for p in parsed:
                for ntype in p.note_type_stats.keys():
                    nt_counts[ntype] += 1
            min_nt = 1 if n < 50 else max(2, int(0.01 * n))
            nt_elig = [(cnt, ntype) for ntype, cnt in nt_counts.items() if cnt >= min_nt]
            nt_elig.sort(key=lambda item: (-item[0], item[1]))
            self._note_types = [ntype for _, ntype in nt_elig[: self.max_note_types]]

            key_counts: Counter[str] = Counter()
            key_multi_counts: Counter[str] = Counter()
            for p in parsed:
                for k in p.text_num_stats.keys():
                    key_counts[k] += 1
                    if p.text_num_multi.get(k, False):
                        key_multi_counts[k] += 1
            min_nk = 2 if n < 40 else max(3, int(self.min_numeric_key_fraction * n))
            nk_elig = [(cnt, k) for k, cnt in key_counts.items() if cnt >= min_nk]
            nk_elig.sort(key=lambda item: (-key_multi_counts[item[1]], -item[0], len(item[1]), item[1]))
            chosen_keys = [k for _, k in nk_elig[: self.max_numeric_keys * 2]]

            final_keys: list[tuple[str, bool]] = []
            kept_sigs: list[tuple[bool, np.ndarray]] = []
            for k in chosen_keys:
                if len(final_keys) >= self.max_numeric_keys:
                    break
                is_multi = key_multi_counts[k] >= max(2, int(0.01 * n))
                # Stat indices: (last=0, mean=1, slope30=6, late_minus_early=8)
                stat_cols = (0, 1, 6, 8) if is_multi else (0,)
                valid = np.array([k in p.text_num_stats for p in parsed], dtype=bool)
                if int(np.sum(valid)) < min_nk:
                    continue
                any_varies = float(np.std(valid.astype(np.float64))) > 1e-12
                sig_parts: list[np.ndarray] = []
                for si in stat_cols:
                    vals = np.array(
                        [p.text_num_stats[k][si] if k in p.text_num_stats else math.nan for p in parsed],
                        dtype=np.float64,
                    )
                    fin = np.isfinite(vals)
                    med = float(np.median(vals[fin])) if np.any(fin) else 0.0
                    imp = np.where(fin, vals, med)
                    sd = float(np.std(imp))
                    if sd > 1e-12:
                        any_varies = True
                        sig_parts.append((imp - float(np.mean(imp))) / sd)
                    else:
                        sig_parts.append(np.zeros(n, dtype=np.float64))
                if not any_varies:
                    continue
                sig_vec = np.concatenate(sig_parts)
                sig_norm = float(np.linalg.norm(sig_vec))
                dup = False
                if sig_norm > 1e-12:
                    u_sig = sig_vec / sig_norm
                    for prev_multi, prev_u in kept_sigs:
                        if prev_multi == is_multi and prev_u.shape == u_sig.shape:
                            if abs(float(np.dot(u_sig, prev_u))) > 0.9995:
                                dup = True
                                break
                if dup:
                    continue
                final_keys.append((k, is_multi))
                if sig_norm > 1e-12:
                    kept_sigs.append((is_multi, sig_vec / sig_norm))

            self._text_num_keys = final_keys
            raw_tn = self._build_raw_text_numeric_matrix(parsed)
            raw_tn_names: list[str] = list(_NOTE_CADENCE_NAMES)
            for ntype in self._note_types:
                raw_tn_names.extend(
                    (
                        f"note_type__{ntype}__count",
                        f"note_type__{ntype}__recent30",
                        f"note_type__{ntype}__recency",
                    )
                )
            for k, is_multi in self._text_num_keys:
                if is_multi:
                    raw_tn_names.extend(f"note_num__{k}__{st}" for st in _TEXT_NUM_STAT_NAMES)
                else:
                    raw_tn_names.extend(
                        (
                            f"note_num__{k}__last",
                            f"note_num__{k}__time_since_last",
                            f"note_num__{k}__present",
                        )
                    )
            Z_tn, _ = self._tn_scaler.fit_transform(
                raw_tn, drop_constant=True, add_missing_indicators=False
            )
            self._tn_feat_names = [
                nm for nm, keep in zip(raw_tn_names, self._tn_scaler.keep_mask, strict=True) if keep
            ]
        else:
            self._tn_active = False
            Z_tn = np.zeros((n, 0), dtype=np.float64)
            self._tn_feat_names = []

        # --- Blocks 4, 5, 6: text_svd, text_temporal, text_lexical ---
        chosen_terms: list[str] = []
        chosen_df: list[int] = []
        chosen_sym_ids = np.zeros(0, dtype=np.int64)
        local_raw_csr: _SplitRawCSR | None = None
        local_row_idx: np.ndarray | None = None

        if has_any_notes:
            if _raw_csr is not None and _symbols is not None and _sym_to_id is not None:
                local_raw_csr = _raw_csr
                local_row_idx = _row_idx
                local_symbols = _symbols
            else:
                sym_set_local: set[str] = set()
                for p in parsed:
                    for d in p.note_token_counts:
                        sym_set_local.update(d.keys())
                local_symbols = tuple(sorted(sym_set_local))
                local_s2i = {tok: j for j, tok in enumerate(local_symbols)}
                local_raw_csr = _build_split_raw_csr(parsed, local_s2i, len(local_symbols))
                local_row_idx = None

            n_sym = local_raw_csr.n_symbols
            all_sub = (
                local_raw_csr.all_log_tf
                if local_row_idx is None
                else local_raw_csr.all_log_tf[local_row_idx]
            )
            early_sub = (
                local_raw_csr.early_log_tf
                if local_row_idx is None
                else local_raw_csr.early_log_tf[local_row_idx]
            )
            late_sub = (
                local_raw_csr.late_log_tf
                if local_row_idx is None
                else local_raw_csr.late_log_tf[local_row_idx]
            )

            df_arr = np.bincount(all_sub.indices, minlength=n_sym)
            e_bin = early_sub.copy()
            e_bin.data = np.ones_like(e_bin.data)
            l_bin = late_sub.copy()
            l_bin.data = np.ones_like(l_bin.data)
            xor_mat = l_bin - e_bin
            xor_mat.eliminate_zeros()
            df_chg_arr = np.bincount(xor_mat.indices, minlength=n_sym)

            min_df = 1 if n < 15 else max(2, int(self.min_df_fraction * n))
            max_df = max(min_df, int(math.ceil(self.max_df_fraction * n)))
            elig_ids = np.where((df_arr >= min_df) & (df_arr <= max_df))[0]
            if elig_ids.size > 0:
                cnts = df_arr[elig_ids].astype(np.float64)
                p_doc = cnts / max(float(n), 1.0)
                p_chg = df_chg_arr[elig_ids].astype(np.float64) / max(float(n), 1.0)
                idf_cand = np.log((float(n) + 1.0) / (cnts + 1.0)) + 1.0
                energies = (p_doc * (1.0 - p_doc) + 0.5 * p_chg) * (idf_cand * idf_cand)
                ranked = sorted(
                    range(int(elig_ids.size)),
                    key=lambda idx: (-float(energies[idx]), local_symbols[int(elig_ids[idx])]),
                )[: self.max_svd_vocab]
                chosen_sym_ids = np.array([int(elig_ids[idx]) for idx in ranked], dtype=np.int64)
                chosen_terms = [local_symbols[int(sid)] for sid in chosen_sym_ids]
                chosen_df = [int(df_arr[int(sid)]) for sid in chosen_sym_ids]

        if chosen_terms and local_raw_csr is not None:
            self._text_active = True
            self._vocab_terms = chosen_terms
            self._vocab = {tok: j for j, tok in enumerate(chosen_terms)}
            self._idf = np.array(
                [math.log((n + 1.0) / (cnt + 1.0)) + 1.0 for cnt in chosen_df],
                dtype=np.float64,
            )
            self._text_has_temporal = sum(1 for p in parsed if p.has_temporal_span) >= max(
                2, int(0.02 * n)
            )

            all_tf = (
                local_raw_csr.all_log_tf[:, chosen_sym_ids]
                if local_row_idx is None
                else local_raw_csr.all_log_tf[local_row_idx][:, chosen_sym_ids]
            ).tocsr()
            M_all = _csr_apply_idf_and_l2(all_tf, self._idf)
            if self._text_has_temporal:
                rec_tf = (
                    local_raw_csr.rec_log_tf[:, chosen_sym_ids]
                    if local_row_idx is None
                    else local_raw_csr.rec_log_tf[local_row_idx][:, chosen_sym_ids]
                ).tocsr()
                early_tf = (
                    local_raw_csr.early_log_tf[:, chosen_sym_ids]
                    if local_row_idx is None
                    else local_raw_csr.early_log_tf[local_row_idx][:, chosen_sym_ids]
                ).tocsr()
                late_tf = (
                    local_raw_csr.late_log_tf[:, chosen_sym_ids]
                    if local_row_idx is None
                    else local_raw_csr.late_log_tf[local_row_idx][:, chosen_sym_ids]
                ).tocsr()
                M_rec = _csr_apply_idf_and_l2(rec_tf, self._idf)
                M_early = _csr_apply_idf_and_l2(early_tf, self._idf)
                M_late = _csr_apply_idf_and_l2(late_tf, self._idf)
                M_delta = (M_late - M_early).tocsr()
                if self.max_temporal_peak_features > 0:
                    note_tf, local_note_ptr = _slice_split_notes(local_raw_csr, local_row_idx, chosen_sym_ids)
                    M_note_tfidf = _csr_apply_idf_and_l2(note_tf, self._idf)
                else:
                    M_note_tfidf = None
                    local_note_ptr = np.zeros(n + 1, dtype=np.int64)
            else:
                M_rec = M_delta = M_note_tfidf = None
                local_note_ptr = np.zeros(n + 1, dtype=np.int64)

            # --- Block 4: text_svd (spectrum-preserving block-RMS scaling) ---
            svd_parts: list[np.ndarray] = []
            svd_names: list[str] = []

            self._svd_lex_mu, self._svd_lex_proj, S_lex = _fit_deterministic_centered_svd(
                M_all, self.svd_lexical_dim
            )
            if S_lex.shape[1] > 0:
                Z_s_lex, self._svd_lex_mean, self._svd_lex_rms = _rms_standardize_fit(
                    S_lex, clip_value=self.clip_value
                )
                svd_parts.append(Z_s_lex)
                svd_names.extend(f"text_svd__lex_{j:02d}" for j in range(Z_s_lex.shape[1]))
            else:
                self._svd_lex_mean = np.zeros(0, dtype=np.float64)
                self._svd_lex_rms = 1.0

            if self._text_has_temporal and M_rec is not None and self.svd_recency_dim > 0:
                self._svd_rec_mu, self._svd_rec_proj, S_rec = _fit_deterministic_centered_svd(
                    M_rec, self.svd_recency_dim
                )
                if S_rec.shape[1] > 0:
                    Z_s_rec, self._svd_rec_mean, self._svd_rec_rms = _rms_standardize_fit(
                        S_rec, clip_value=self.clip_value
                    )
                    svd_parts.append(Z_s_rec)
                    svd_names.extend(f"text_svd__rec_{j:02d}" for j in range(Z_s_rec.shape[1]))
                else:
                    self._svd_rec_mean = np.zeros(0, dtype=np.float64)
                    self._svd_rec_rms = 1.0
            else:
                self._svd_rec_mu = np.zeros(len(chosen_terms), dtype=np.float64)
                self._svd_rec_proj = np.zeros((len(chosen_terms), 0), dtype=np.float64)
                self._svd_rec_mean = np.zeros(0, dtype=np.float64)
                self._svd_rec_rms = 1.0

            if self._text_has_temporal and M_delta is not None and self.svd_delta_dim > 0:
                self._svd_delta_mu, self._svd_delta_proj, S_delta = _fit_deterministic_centered_svd(
                    M_delta, self.svd_delta_dim
                )
                if S_delta.shape[1] > 0:
                    Z_s_delta, self._svd_delta_mean, self._svd_delta_rms = _rms_standardize_fit(
                        S_delta, clip_value=self.clip_value
                    )
                    svd_parts.append(Z_s_delta)
                    svd_names.extend(f"text_svd__delta_{j:02d}" for j in range(Z_s_delta.shape[1]))
                else:
                    self._svd_delta_mean = np.zeros(0, dtype=np.float64)
                    self._svd_delta_rms = 1.0
            else:
                self._svd_delta_mu = np.zeros(len(chosen_terms), dtype=np.float64)
                self._svd_delta_proj = np.zeros((len(chosen_terms), 0), dtype=np.float64)
                self._svd_delta_mean = np.zeros(0, dtype=np.float64)
                self._svd_delta_rms = 1.0

            if svd_parts:
                Z_svd = np.hstack(svd_parts)
                self._svd_feat_names = svd_names
            else:
                Z_svd = np.zeros((n, 0), dtype=np.float64)
                self._svd_feat_names = []

            # --- Block 6: text_lexical ---
            lex_vars = _sparse_col_variance(M_all)
            lex_order = sorted(
                (j for j in range(len(chosen_terms)) if lex_vars[j] > 1e-10),
                key=lambda j: (-float(lex_vars[j]), chosen_terms[j]),
            )[: self.max_lexical_features]
            if lex_order:
                X_lex_cand = M_all[:, lex_order].toarray()
                cand_names = [f"tlex__{chosen_terms[j]}" for j in lex_order]
                kept_local, kept_names = _deduplicate_prefix_cols(
                    X_lex_cand, list(range(len(lex_order))), cand_names
                )
                self._lex_col_idx = [lex_order[p] for p in kept_local]
                self._lex_feat_names = kept_names
                X_lex_raw = X_lex_cand[:, kept_local]
                Z_lex, self._lex_mean, self._lex_scale = _soft_standardize_fit(
                    X_lex_raw, clip_value=self.clip_value
                )
            else:
                self._lex_col_idx = []
                self._lex_feat_names = []
                Z_lex = np.zeros((n, 0), dtype=np.float64)

            # --- Block 5: text_temporal ---
            if self._text_has_temporal and M_rec is not None and M_delta is not None:
                rec_vars = _sparse_col_variance(M_rec)
                delta_vars = _sparse_col_variance(M_delta)
                if self.max_temporal_peak_features > 0 and M_note_tfidf is not None:
                    peak_vars, _ = _compute_peak_stats_and_matrix(M_note_tfidf, local_note_ptr, M_all)
                    peak_idx = sorted(
                        (j for j in range(len(chosen_terms)) if peak_vars[j] > 1e-10),
                        key=lambda j: (-float(peak_vars[j]), chosen_terms[j]),
                    )[: self.max_temporal_peak_features]
                else:
                    peak_idx = []

                rec_idx = sorted(
                    (j for j in range(len(chosen_terms)) if rec_vars[j] > 1e-10),
                    key=lambda j: (-float(rec_vars[j]), chosen_terms[j]),
                )[: self.max_temporal_rec_features]
                delta_idx = sorted(
                    (j for j in range(len(chosen_terms)) if delta_vars[j] > 1e-10),
                    key=lambda j: (-float(delta_vars[j]), chosen_terms[j]),
                )[: self.max_temporal_delta_features]

                temp_parts: list[np.ndarray] = []
                temp_names: list[str] = []
                if rec_idx:
                    X_r = M_rec[:, rec_idx].toarray()
                    rn = [f"trec__{chosen_terms[j]}" for j in rec_idx]
                    kr, rn = _deduplicate_prefix_cols(X_r, list(range(len(rec_idx))), rn)
                    self._temp_rec_idx = [rec_idx[p] for p in kr]
                    temp_parts.append(X_r[:, kr])
                    temp_names.extend(rn)
                else:
                    self._temp_rec_idx = []

                if delta_idx:
                    X_d = M_delta[:, delta_idx].toarray()
                    dn = [f"tdelta__{chosen_terms[j]}" for j in delta_idx]
                    kd, dn = _deduplicate_prefix_cols(X_d, list(range(len(delta_idx))), dn)
                    self._temp_delta_idx = [delta_idx[p] for p in kd]
                    temp_parts.append(X_d[:, kd])
                    temp_names.extend(dn)
                else:
                    self._temp_delta_idx = []

                if peak_idx:
                    _, X_p = _compute_peak_stats_and_matrix(
                        M_note_tfidf, local_note_ptr, M_all, col_subset=peak_idx
                    )
                    assert X_p is not None
                    pn = [f"tpeak__{chosen_terms[j]}" for j in peak_idx]
                    kp, pn = _deduplicate_prefix_cols(X_p, list(range(len(peak_idx))), pn)
                    self._temp_peak_idx = [peak_idx[p] for p in kp]
                    temp_parts.append(X_p[:, kp])
                    temp_names.extend(pn)
                else:
                    self._temp_peak_idx = []

                if temp_parts:
                    X_temp_raw = np.hstack(temp_parts)
                    Z_temp, self._temp_mean, self._temp_scale = _soft_standardize_fit(
                        X_temp_raw, clip_value=self.clip_value
                    )
                    self._temp_feat_names = temp_names
                else:
                    Z_temp = np.zeros((n, 0), dtype=np.float64)
                    self._temp_feat_names = []
            else:
                self._temp_rec_idx = []
                self._temp_delta_idx = []
                self._temp_peak_idx = []
                self._temp_feat_names = []
                Z_temp = np.zeros((n, 0), dtype=np.float64)
        else:
            self._text_active = False
            Z_svd = np.zeros((n, 0), dtype=np.float64)
            Z_temp = np.zeros((n, 0), dtype=np.float64)
            Z_lex = np.zeros((n, 0), dtype=np.float64)
            self._svd_feat_names = []
            self._temp_feat_names = []
            self._lex_feat_names = []

        self._fitted = True
        return self._pack_blocks(Z_manual, Z_ts, Z_tn, Z_svd, Z_temp, Z_lex)

    def _pack_blocks(
        self,
        Z_manual: np.ndarray,
        Z_ts: np.ndarray,
        Z_tn: np.ndarray,
        Z_svd: np.ndarray,
        Z_temp: np.ndarray,
        Z_lex: np.ndarray,
    ) -> BlockFeatures:
        blocks = {
            "manual": np.ascontiguousarray(Z_manual, dtype=np.float64),
            "longitudinal_ts": np.ascontiguousarray(Z_ts, dtype=np.float64),
            "text_numeric": np.ascontiguousarray(Z_tn, dtype=np.float64),
            "text_svd": np.ascontiguousarray(Z_svd, dtype=np.float64),
            "text_temporal": np.ascontiguousarray(Z_temp, dtype=np.float64),
            "text_lexical": np.ascontiguousarray(Z_lex, dtype=np.float64),
        }
        fnames = {
            "manual": list(self._manual_feat_names),
            "longitudinal_ts": list(self._ts_feat_names),
            "text_numeric": list(self._tn_feat_names),
            "text_svd": list(self._svd_feat_names),
            "text_temporal": list(self._temp_feat_names),
            "text_lexical": list(self._lex_feat_names),
        }
        meta = dict(self._manual_metadata)
        meta["ts_channels"] = tuple(self._ts_channels)
        meta["text_numeric_keys"] = tuple(k for k, _ in self._text_num_keys)
        meta["note_types"] = tuple(self._note_types)
        meta["compact_blocks"] = COMPACT_BLOCKS
        meta["highdim_blocks"] = HIGHDIM_BLOCKS
        return BlockFeatures(
            blocks=blocks,
            feature_names=fnames,
            block_order=CANONICAL_BLOCK_ORDER,
            metadata=meta,
        )

    def fit(
        self,
        X_manual: np.ndarray | None,
        histories: Sequence[Any] | None,
        feature_names: tuple[str, ...] | None = None,
        *,
        _parsed: Sequence[_ParsedPatient] | None = None,
    ) -> MultimodalLongitudinalFeaturizer:
        self._fit_and_transform_internal(
            X_manual, histories, feature_names=feature_names, _parsed=_parsed
        )
        return self

    def fit_transform(
        self,
        X_manual: np.ndarray | None,
        histories: Sequence[Any] | None,
        feature_names: tuple[str, ...] | None = None,
        *,
        _parsed: Sequence[_ParsedPatient] | None = None,
    ) -> BlockFeatures:
        return self._fit_and_transform_internal(
            X_manual, histories, feature_names=feature_names, _parsed=_parsed
        )

    def _transform_internal(
        self,
        X_manual: np.ndarray | None,
        histories: Sequence[Any] | None,
        *,
        _parsed: Sequence[_ParsedPatient] | None = None,
        _raw_csr: _SplitRawCSR | None = None,
        _row_idx: np.ndarray | None = None,
        _sym_to_id: Mapping[str, int] | None = None,
    ) -> BlockFeatures:
        if not self._fitted:
            raise RuntimeError("MultimodalLongitudinalFeaturizer must be fitted before transform()")

        if X_manual is not None:
            Xm = np.asarray(X_manual, dtype=np.float64)
            if Xm.ndim != 2:
                raise ValueError(f"X_manual must be 2D, got shape {Xm.shape}")
            n = int(Xm.shape[0])
        elif _parsed is not None:
            Xm = None
            n = len(_parsed)
        elif histories is not None:
            Xm = None
            n = len(histories)
        else:
            raise ValueError("At least one of X_manual or histories must be provided")

        if self._has_manual:
            if Xm is None:
                raise ValueError("Featurizer was fitted with X_manual, but X_manual=None in transform()")
            Z_manual = self._manual_scaler.transform(Xm)
        else:
            Z_manual = np.zeros((n, 0), dtype=np.float64)

        need_parsed = self._ts_active or self._tn_active or self._text_active
        if need_parsed:
            if _parsed is not None:
                parsed = _parsed
            elif histories is not None:
                parsed = self._parse_histories(histories)
            else:
                raise ValueError("Featurizer was fitted with histories, but histories=None in transform()")
            if len(parsed) != n:
                raise ValueError(f"histories length {len(parsed)} != n {n}")
        else:
            parsed = ()

        if self._ts_active:
            raw_ts = self._build_raw_ts_matrix(parsed)
            Z_ts = self._ts_scaler.transform(raw_ts)
        else:
            Z_ts = np.zeros((n, 0), dtype=np.float64)

        if self._tn_active:
            raw_tn = self._build_raw_text_numeric_matrix(parsed)
            Z_tn = self._tn_scaler.transform(raw_tn)
        else:
            Z_tn = np.zeros((n, 0), dtype=np.float64)

        if self._text_active:
            v_len = len(self._vocab_terms)
            use_cached_csr = _raw_csr is not None and _sym_to_id is not None
            if use_cached_csr:
                assert _raw_csr is not None and _sym_to_id is not None
                col_ids = np.array([_sym_to_id[tok] for tok in self._vocab_terms], dtype=np.int64)
                local_tr_csr = _raw_csr
                local_tr_rows = _row_idx
            else:
                local_tr_csr = _build_split_raw_csr(parsed, self._vocab, v_len)
                col_ids = np.arange(v_len, dtype=np.int64)
                local_tr_rows = None

            all_tf = (
                local_tr_csr.all_log_tf[:, col_ids]
                if local_tr_rows is None
                else local_tr_csr.all_log_tf[local_tr_rows][:, col_ids]
            ).tocsr()
            M_all = _csr_apply_idf_and_l2(all_tf, self._idf)
            if self._text_has_temporal:
                rec_tf = (
                    local_tr_csr.rec_log_tf[:, col_ids]
                    if local_tr_rows is None
                    else local_tr_csr.rec_log_tf[local_tr_rows][:, col_ids]
                ).tocsr()
                early_tf = (
                    local_tr_csr.early_log_tf[:, col_ids]
                    if local_tr_rows is None
                    else local_tr_csr.early_log_tf[local_tr_rows][:, col_ids]
                ).tocsr()
                late_tf = (
                    local_tr_csr.late_log_tf[:, col_ids]
                    if local_tr_rows is None
                    else local_tr_csr.late_log_tf[local_tr_rows][:, col_ids]
                ).tocsr()
                M_rec = _csr_apply_idf_and_l2(rec_tf, self._idf)
                M_early = _csr_apply_idf_and_l2(early_tf, self._idf)
                M_late = _csr_apply_idf_and_l2(late_tf, self._idf)
                M_delta = (M_late - M_early).tocsr()
                if self._temp_peak_idx:
                    note_tf, local_note_ptr = _slice_split_notes(local_tr_csr, local_tr_rows, col_ids)
                    M_note_tfidf = _csr_apply_idf_and_l2(note_tf, self._idf)
                else:
                    M_note_tfidf = None
                    local_note_ptr = np.zeros(n + 1, dtype=np.int64)
            else:
                M_rec = M_delta = M_note_tfidf = None
                local_note_ptr = np.zeros(n + 1, dtype=np.int64)

            svd_parts: list[np.ndarray] = []
            if self._svd_lex_proj.shape[1] > 0:
                S_lex = _transform_centered_svd(M_all, self._svd_lex_mu, self._svd_lex_proj)
                svd_parts.append(
                    _rms_standardize_transform(S_lex, self._svd_lex_mean, self._svd_lex_rms, clip_value=self.clip_value)
                )
            if self._text_has_temporal and M_rec is not None and self._svd_rec_proj.shape[1] > 0:
                S_rec = _transform_centered_svd(M_rec, self._svd_rec_mu, self._svd_rec_proj)
                svd_parts.append(
                    _rms_standardize_transform(S_rec, self._svd_rec_mean, self._svd_rec_rms, clip_value=self.clip_value)
                )
            if self._text_has_temporal and M_delta is not None and self._svd_delta_proj.shape[1] > 0:
                S_delta = _transform_centered_svd(M_delta, self._svd_delta_mu, self._svd_delta_proj)
                svd_parts.append(
                    _rms_standardize_transform(S_delta, self._svd_delta_mean, self._svd_delta_rms, clip_value=self.clip_value)
                )
            if svd_parts:
                Z_svd = np.hstack(svd_parts)
            else:
                Z_svd = np.zeros((n, 0), dtype=np.float64)

            if self._lex_col_idx:
                X_lex_raw = M_all[:, self._lex_col_idx].toarray()
                Z_lex = _soft_standardize_transform(
                    X_lex_raw, self._lex_mean, self._lex_scale, clip_value=self.clip_value
                )
            else:
                Z_lex = np.zeros((n, 0), dtype=np.float64)

            if self._text_has_temporal and self._temp_feat_names and M_rec is not None and M_delta is not None:
                t_parts: list[np.ndarray] = []
                if self._temp_rec_idx:
                    t_parts.append(M_rec[:, self._temp_rec_idx].toarray())
                if self._temp_delta_idx:
                    t_parts.append(M_delta[:, self._temp_delta_idx].toarray())
                if self._temp_peak_idx and M_note_tfidf is not None:
                    _, X_p = _compute_peak_stats_and_matrix(
                        M_note_tfidf, local_note_ptr, M_all, col_subset=self._temp_peak_idx
                    )
                    assert X_p is not None
                    t_parts.append(X_p)
                Z_temp = _soft_standardize_transform(
                    np.hstack(t_parts), self._temp_mean, self._temp_scale, clip_value=self.clip_value
                )
            else:
                Z_temp = np.zeros((n, 0), dtype=np.float64)
        else:
            Z_svd = np.zeros((n, 0), dtype=np.float64)
            Z_temp = np.zeros((n, 0), dtype=np.float64)
            Z_lex = np.zeros((n, 0), dtype=np.float64)

        return self._pack_blocks(Z_manual, Z_ts, Z_tn, Z_svd, Z_temp, Z_lex)

    def transform(
        self,
        X_manual: np.ndarray | None,
        histories: Sequence[Any] | None,
        *,
        _parsed: Sequence[_ParsedPatient] | None = None,
    ) -> BlockFeatures:
        return self._transform_internal(X_manual, histories, _parsed=_parsed)

    def _valid_cache(self, study: Any, cache: StudyParseCache | None) -> StudyParseCache | None:
        if cache is not None and cache.matches(
            study,
            recency_tau_days=self.recency_tau_days,
            include_prefix_tokens=self.include_prefix_tokens,
        ):
            return cache
        return None

    def fit_transform_study(
        self,
        study: Any,
        *,
        cache: StudyParseCache | None = None,
    ) -> tuple[BlockFeatures, BlockFeatures]:
        """Fit strictly on study context split and transform (ctx, q) with zero query leakage."""
        c = self._valid_cache(study, cache)
        fnames = study.manual_feature_names if study.manual_feature_names else None
        if c is not None:
            ctx_blocks = self._fit_and_transform_internal(
                study.X_manual_ctx,
                None,
                feature_names=fnames,
                _parsed=c.ctx_parsed,
                _raw_csr=c.ctx_csr,
                _row_idx=None,
                _symbols=c.ctx_symbols,
                _sym_to_id=c.ctx_sym_to_id,
            )
            q_blocks = self._transform_internal(
                study.X_manual_q,
                None,
                _parsed=c.q_parsed,
                _raw_csr=c.q_csr,
                _row_idx=None,
                _sym_to_id=c.ctx_sym_to_id,
            )
            return ctx_blocks, q_blocks

        ctx_blocks = self.fit_transform(
            study.X_manual_ctx,
            study.histories_ctx,
            feature_names=fnames,
        )
        q_blocks = self.transform(
            study.X_manual_q,
            study.histories_q,
        )
        return ctx_blocks, q_blocks

    def fit_transform_fold(
        self,
        study: Any,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        *,
        cache: StudyParseCache | None = None,
    ) -> tuple[BlockFeatures, BlockFeatures]:
        """Fit strictly on train_idx of study context and transform (train_idx, val_idx)."""
        tr_idx = np.asarray(train_idx, dtype=np.int64)
        va_idx = np.asarray(val_idx, dtype=np.int64)
        c = self._valid_cache(study, cache)

        X_tr = None if study.X_manual_ctx is None else study.X_manual_ctx[tr_idx]
        X_va = None if study.X_manual_ctx is None else study.X_manual_ctx[va_idx]
        fnames = study.manual_feature_names if study.manual_feature_names else None

        if c is not None and c.ctx_parsed is not None:
            p_tr = tuple(c.ctx_parsed[int(i)] for i in tr_idx)
            p_va = tuple(c.ctx_parsed[int(i)] for i in va_idx)
            tr_blocks = self._fit_and_transform_internal(
                X_tr,
                None,
                feature_names=fnames,
                _parsed=p_tr,
                _raw_csr=c.ctx_csr,
                _row_idx=tr_idx,
                _symbols=c.ctx_symbols,
                _sym_to_id=c.ctx_sym_to_id,
            )
            va_blocks = self._transform_internal(
                X_va,
                None,
                _parsed=p_va,
                _raw_csr=c.ctx_csr,
                _row_idx=va_idx,
                _sym_to_id=c.ctx_sym_to_id,
            )
            return tr_blocks, va_blocks

        h_tr = (
            None
            if study.histories_ctx is None
            else tuple(study.histories_ctx[int(i)] for i in tr_idx)
        )
        h_va = (
            None
            if study.histories_ctx is None
            else tuple(study.histories_ctx[int(i)] for i in va_idx)
        )
        tr_blocks = self.fit_transform(X_tr, h_tr, feature_names=fnames)
        va_blocks = self.transform(X_va, h_va)
        return tr_blocks, va_blocks

    def fit_transform_fold_with_query(
        self,
        study: Any,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        *,
        cache: StudyParseCache | None = None,
    ) -> tuple[BlockFeatures, BlockFeatures, BlockFeatures]:
        """Fit strictly on train_idx and transform (train_idx, val_idx, query)."""
        tr_blocks, va_blocks = self.fit_transform_fold(
            study, train_idx, val_idx, cache=cache
        )
        c = self._valid_cache(study, cache)
        if c is not None and c.q_parsed is not None:
            q_blocks = self._transform_internal(
                study.X_manual_q,
                None,
                _parsed=c.q_parsed,
                _raw_csr=c.q_csr,
                _row_idx=None,
                _sym_to_id=c.ctx_sym_to_id,
            )
        else:
            q_blocks = self.transform(study.X_manual_q, study.histories_q)
        return tr_blocks, va_blocks, q_blocks
