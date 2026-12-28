"""Iteration 2 strictly general-purpose, block-separated, fold-local multimodal featurizer.

Builds ``MultimodalLongitudinalFeaturizerV2`` with nine cleanly separated float64 blocks
in canonical FWL regularization priority order:
``("manual", "longitudinal_ts", "text_numeric", "text_embed_sem", "text_embed_drift",
"text_svd", "text_temporal", "text_lexical", "cadence")``.

Key architectural upgrades over Iteration 1 (``featurizer.py``):
1. **Explicit ``cadence`` block separation**: All visit/note/lab/vital/PRO utilization,
   observation counts, time spans, ``days_since_last``, burst ratios, per-channel
   ordering/presence, note lengths, and note-type counts are isolated into ``"cadence"``
   (placed last in FWL order) so downstream causal models can differentially shrink or
   gate informed-presence surveillance / M-bias colliders separately from clinical state.
2. **True clinical assertion scope (pre- AND post-negation, clause-bounded, plus
   uncertainty/hedging)**: Handles post-negation phrases (``ruled out``, ``absent``,
   ``negative``, ``unlikely``, ``not seen``, ``excluded``, ``denied``) as well as
   clause-bounded forward scope (stopping at punctuation or contrast terminators up to
   8 content tokens), and distinguishes hedged/uncertain syntax (``UNC_<tok>`` for
   ``possible/probable/suspected/cannot exclude/equivocal/questionable``) from hard
   negation (``NEG_<tok>``).
3. **True index-date (``day = 0.0``) recency & richer trajectory dynamics**: Anchors
   exponential decay to index date ``day = 0.0`` across multiple clinical time constants
   (default ``tau in (30.0, 180.0)`` days) without losing decay amplitude on single-note
   or ancient histories, while preserving nadir, peak, volatility/CV, slope, early-vs-late
   delta, fixed 30-day-vs-prior window shift, acceleration, and richer general English
   narrative numeric extraction (``<tok> of/at/was/rose to/dropped from X to Y/measured``).
4. **Fold-local multivariate MAR ridge imputation for ``manual``**: Order-invariant
   simultaneous (Jacobi) standardized ridge imputation with exact closed-form LOO-CV
   regularization selection and graceful univariate fallback for low-sample or
   uncorrelated columns, plus standardized missingness indicators — preserving exact
   column-permutation, affine, binary-flip, and bit-for-bit query-batch invariance.
5. **Pluggable optional frozen clinical neural embedding blocks**: Accepts either a
   ``FrozenClinicalNoteEmbedder`` or any duck-typed text encoder (emitting clean ``(n, 0)``
   blocks when ``note_embedder=None``), with strictly fold-local spectrum-preserving SVD
   and exact ``0.0`` query/val leakage.

Strictly zero hardcoded dataset/domain keywords, zero oracle accesses, zero leakage.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import linalg as sp_linalg
from scipy import sparse

from .featurizer import BlockFeatures

CANONICAL_BLOCK_ORDER_V2: tuple[str, ...] = (
    "manual",
    "longitudinal_ts",
    "text_numeric",
    "text_embed_sem",
    "text_embed_drift",
    "text_svd",
    "text_temporal",
    "text_lexical",
    "cadence",
)

COMPACT_BLOCKS_V2: tuple[str, ...] = (
    "manual",
    "longitudinal_ts",
    "text_numeric",
    "text_embed_sem",
    "text_embed_drift",
    "text_svd",
)

HIGHDIM_BLOCKS_V2: tuple[str, ...] = (
    "text_temporal",
    "text_lexical",
)

CADENCE_BLOCKS_V2: tuple[str, ...] = ("cadence",)

# ---------------------------------------------------------------------------
# Universal English clinical assertion scope grammar (zero domain vocabulary)
# ---------------------------------------------------------------------------
_CLAUSE_SPLIT_RE = re.compile(r"[;!?\n]+|\.(?!\d)|,\s*")
_NUM_CLAUSE_SPLIT_RE = re.compile(r"[;!?\n]+|\.(?!\d)|,(?!\d)")
_WORD_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+(?:\.\d+)?")
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9.])(-?\d+(?:\.\d+)?)(?:/(\d+(?:\.\d+)?))?(?!\d|\.\d)"
)
_LOOKBACK_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9/_-]{0,24}")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

# Multi-word pseudo-negation phrases (do NOT trigger negation/uncertainty)
_PSEUDO_NEG_PHRASES: frozenset[tuple[str, ...]] = frozenset(
    {
        ("not", "only"),
        ("no", "change"),
        ("no", "significant", "change"),
        ("no", "interval", "change"),
        ("without", "change"),
        ("without", "difficulty"),
    }
)

# Multi-word UNCERTAINTY / HEDGING phrases (checked BEFORE hard negation so
# "cannot exclude" / "not ruled out" tag as UNC_, never NEG_!)
_PRE_UNC_PHRASES: frozenset[tuple[str, ...]] = frozenset(
    {
        ("can", "not", "rule", "out"),
        ("unable", "to", "rule", "out"),
        ("cannot", "rule", "out"),
        ("cant", "rule", "out"),
        ("could", "not", "rule", "out"),
        ("can", "not", "exclude"),
        ("unable", "to", "exclude"),
        ("difficult", "to", "exclude"),
        ("hard", "to", "exclude"),
        ("could", "not", "exclude"),
        ("suspicious", "for", "possible"),
        ("concerning", "for", "possible"),
        ("cannot", "exclude"),
        ("cant", "exclude"),
        ("suspicious", "for"),
        ("concerning", "for"),
        ("suggestive", "of"),
        ("suspicion", "of"),
        ("suspicion", "for"),
        ("worrisome", "for"),
        ("possibility", "of"),
        ("possible", "for"),
        ("equivocal", "for"),
        ("questionable", "for"),
        ("indeterminate", "for"),
        ("uncertain", "for"),
        ("may", "represent"),
        ("might", "represent"),
        ("could", "represent"),
        ("may", "indicate"),
        ("might", "indicate"),
        ("could", "indicate"),
        ("may", "be"),
        ("might", "be"),
        ("could", "be"),
        ("to", "rule", "out"),
        ("rule", "out"),
    }
)

# Post-capable multi-word UNCERTAINTY phrases (e.g. "lesion cannot be excluded")
_POST_UNC_PHRASES: frozenset[tuple[str, ...]] = frozenset(
    {
        ("can", "not", "be", "ruled", "out"),
        ("cannot", "be", "ruled", "out"),
        ("cant", "be", "ruled", "out"),
        ("could", "not", "be", "ruled", "out"),
        ("can", "not", "be", "excluded"),
        ("cannot", "be", "excluded"),
        ("cant", "be", "excluded"),
        ("could", "not", "be", "excluded"),
        ("not", "ruled", "out"),
        ("not", "excluded"),
        ("remains", "possible"),
        ("remains", "uncertain"),
        ("remains", "equivocal"),
        ("remains", "indeterminate"),
    }
)

_UNC_DUAL_WORDS: frozenset[str] = frozenset(
    {
        "possible",
        "possibly",
        "probable",
        "probably",
        "suspected",
        "suspect",
        "suspicious",
        "equivocal",
        "questionable",
        "indeterminate",
        "uncertain",
        "unclear",
        "presumed",
        "potential",
        "potentially",
        "borderline",
        "maybe",
        "perhaps",
    }
)

# Strictly forward-scoping multi-word NEGATION phrases
_PRE_NEG_PHRASES: frozenset[tuple[str, ...]] = frozenset(
    {
        ("no", "definite", "evidence", "of"),
        ("no", "clear", "evidence", "of"),
        ("no", "evidence", "of"),
        ("no", "sign", "of"),
        ("no", "signs", "of"),
        ("no", "indication", "of"),
        ("no", "suspicion", "of"),
        ("no", "history", "of"),
        ("without", "evidence", "of"),
        ("fails", "to", "show"),
        ("failed", "to", "show"),
        ("did", "not", "show"),
        ("does", "not", "show"),
        ("did", "not", "reveal"),
        ("does", "not", "reveal"),
        ("did", "not", "demonstrate"),
        ("does", "not", "demonstrate"),
        ("did", "not", "identify"),
        ("does", "not", "identify"),
        ("did", "not", "detect"),
        ("does", "not", "detect"),
        ("absence", "of"),
        ("lack", "of"),
        ("free", "of"),
        ("negative", "for"),
        ("absent", "for"),
        ("negative", "to"),
        ("denies", "any"),
        ("denied", "any"),
        ("no", "evidence"),
        ("no", "sign"),
        ("no", "signs"),
        ("without", "evidence"),
        ("never", "had"),
    }
)

# Passive/predicative multi-word NEGATION phrases: POST when preceded by content
# tokens (e.g. "adenopathy not seen", "mutation not detected"), PRE otherwise.
_PASSIVE_POST_NEG_PHRASES: frozenset[tuple[str, ...]] = frozenset(
    {
        ("no", "longer", "present"),
        ("not", "seen"),
        ("not", "detected"),
        ("not", "present"),
        ("not", "observed"),
        ("not", "identified"),
        ("not", "found"),
        ("not", "evident"),
        ("not", "noted"),
        ("not", "demonstrated"),
        ("not", "confirmed"),
        ("not", "apparent"),
        ("not", "appreciated"),
        ("not", "visualized"),
        ("not", "shown"),
    }
)

# Dual multi-word NEGATION phrases that can act as POST ("metastasis ruled out")
# OR active PRE ("MRI ruled out metastasis").
_DUAL_NEG_PHRASES: frozenset[tuple[str, ...]] = frozenset(
    {
        ("ruled", "out"),
        ("rules", "out"),
    }
)

# Strictly PRE single-word NEGATION cues
_PRE_NEG_WORDS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "never",
        "neither",
        "nor",
        "without",
        "denies",
        "deny",
        "lacks",
        "lacking",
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

# Dual single-word NEGATION cues: POST in predicative/clause-final/copula positions
# ("effusion absent", "mutation negative", "progression unlikely", "adenopathy excluded/denied")
# or PRE when leading a noun phrase ("patient denied adenopathy", "unlikely progression").
_DUAL_NEG_WORDS: frozenset[str] = frozenset(
    {
        "negative",
        "absent",
        "none",
        "denied",
        "unlikely",
        "excluded",
        "free",
    }
)

_COPULA_WORDS: frozenset[str] = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "remains",
        "remained",
        "appears",
        "appeared",
        "seems",
        "seemed",
        "deemed",
        "considered",
        "felt",
        "thought",
        "proven",
        "proved",
        "found",
        "tested",
        "effectively",
        "completely",
        "essentially",
        "entirely",
        "definitively",
    }
)

_POST_FOLLOW_PREPS: frozenset[str] = frozenset(
    {
        "on",
        "by",
        "in",
        "at",
        "via",
        "per",
        "during",
        "after",
        "before",
        "from",
        "since",
        "today",
        "currently",
        "here",
        "there",
    }
)

_SCOPE_TERMINATORS: frozenset[str] = frozenset(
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
        "demonstrated",
        "shows",
        "showed",
        "reveals",
        "revealed",
        "confirmed",
        "confirms",
        "noted",
        "reports",
        "reported",
        "presents",
        "presented",
        "complains",
        "complained",
        "has",
        "had",
        "have",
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

# Colon-RHS cue heads that stay attached to the LHS concept (e.g. "neuropathy: none",
# "progression: ruled out", "effusion: not seen", "lesion: possible").
_COLON_ATTACH_RHS_HEADS: frozenset[str] = (
    _DUAL_NEG_WORDS
    | _UNC_DUAL_WORDS
    | frozenset({"ruled", "rule", "not", "cannot", "cant", "no"})
)

# ---------------------------------------------------------------------------
# Universal English narrative numeric grammar (zero lab/domain names)
# ---------------------------------------------------------------------------
_NUMERIC_CONNECTOR_WORDS: frozenset[str] = (
    _GLUE_WORDS
    | frozenset(
        {
            "around",
            "about",
            "approximately",
            "approx",
            "near",
            "nearly",
            "roughly",
            "over",
            "under",
            "above",
            "below",
            "less",
            "more",
            "up",
            "down",
            "back",
            "now",
            "currently",
            "today",
            "measured",
            "measuring",
            "measures",
            "recorded",
            "noted",
            "reported",
            "found",
            "documented",
            "checked",
            "tested",
            "returned",
            "resulted",
            "remained",
            "remains",
            "staying",
            "stayed",
            "held",
            "holds",
            "averaged",
            "peaked",
            "reached",
            "reaching",
            "hit",
            "rose",
            "risen",
            "rising",
            "increased",
            "increasing",
            "elevated",
            "climbed",
            "climbing",
            "jumped",
            "spiked",
            "surged",
            "doubled",
            "tripled",
            "dropped",
            "dropping",
            "fell",
            "fallen",
            "falling",
            "decreased",
            "decreasing",
            "declined",
            "declining",
            "slid",
            "sliding",
            "dipped",
            "dipping",
            "improved",
            "worsened",
            "changed",
            "shifted",
            "trending",
            "trended",
            "went",
            "going",
            "moved",
            "moving",
            "downward",
            "upward",
            "further",
            "significantly",
            "markedly",
            "mildly",
            "moderately",
            "slightly",
            "steadily",
            "rapidly",
            "gradually",
            "newly",
            "persistently",
            "consistently",
            "still",
            "also",
            "only",
            "just",
            "very",
            "quite",
            "level",
            "levels",
            "value",
            "values",
            "reading",
            "result",
            "results",
            "count",
            "counts",
        }
    )
)

_RANGE_BRIDGE_WORDS: frozenset[str] = frozenset(
    {
        "to",
        "down",
        "up",
        "from",
        "into",
        "now",
        "currently",
        "then",
        "and",
        "or",
        "vs",
        "versus",
        "near",
        "around",
        "about",
        "approximately",
        "approx",
        "at",
        "of",
        "by",
        "in",
        "on",
        "was",
        "is",
        "are",
        "were",
        "dropped",
        "fell",
        "declined",
        "decreased",
        "slid",
        "dipped",
        "rose",
        "increased",
        "climbed",
        "jumped",
        "reached",
        "hit",
        "peaked",
        "measured",
        "noted",
        "further",
        "slightly",
        "markedly",
        "steadily",
        "rapidly",
        "gradually",
        "back",
    }
)

_UNIT_TOKENS: frozenset[str] = frozenset(
    {
        "mg",
        "dl",
        "mgdl",
        "g",
        "gdl",
        "u",
        "ul",
        "iu",
        "iul",
        "mm",
        "cm",
        "ml",
        "l",
        "kg",
        "lb",
        "lbs",
        "bpm",
        "mmhg",
        "meq",
        "meql",
        "mmol",
        "mmoll",
        "ng",
        "ngml",
        "pg",
        "pgml",
        "mcg",
        "ug",
        "fl",
        "k",
        "kul",
        "percent",
        "pct",
        "sec",
        "secs",
    }
)

_DURATION_UNITS: frozenset[str] = frozenset(
    {
        "day",
        "days",
        "d",
        "week",
        "weeks",
        "wk",
        "wks",
        "month",
        "months",
        "mo",
        "mos",
        "year",
        "years",
        "yr",
        "yrs",
        "hour",
        "hours",
        "hr",
        "hrs",
        "minute",
        "minutes",
        "min",
        "mins",
        "second",
        "seconds",
        "sec",
        "secs",
        "ago",
        "prior",
        "later",
    }
)

_DURATION_PREPS: frozenset[str] = frozenset(
    {
        "over",
        "for",
        "in",
        "past",
        "last",
        "next",
        "within",
        "after",
        "before",
        "every",
        "x",
        "about",
        "approximately",
        "approx",
        "nearly",
        "almost",
        "around",
    }
)

_NON_MEASUREMENT_PREFIX_WORDS: frozenset[str] = frozenset(
    {
        "day",
        "days",
        "week",
        "weeks",
        "wk",
        "wks",
        "month",
        "months",
        "mo",
        "mos",
        "year",
        "years",
        "yr",
        "yrs",
        "hour",
        "hours",
        "minute",
        "minutes",
        "second",
        "seconds",
        "cycle",
        "cycles",
        "visit",
        "visits",
        "page",
        "step",
        "part",
        "section",
        "item",
        "room",
        "floor",
        "id",
        "no",
        "number",
    }
)

# ---------------------------------------------------------------------------
# Feature names for pure clinical values vs separated cadence block
# ---------------------------------------------------------------------------
# Pure clinical state & trajectory stats (ZERO counts / spans / burst / days_since_last)
_TS_VAL_STAT_NAMES_V2: tuple[str, ...] = (
    "last",
    "first",
    "mean",
    "min",
    "max",
    "std",
    "cv",
    "slog_last",
    "rec30_avg",
    "rec180_avg",
    "slope30",
    "delta",
    "late_minus_early",
    "win30_minus_prior",
    "accel30",
    "recent_shift",
    "median",
    "mad",
    "recent_median",
    "robust_late_minus_early",
)
# Indices of rec30_avg, rec180_avg, median, and recent_median inside _TS_VAL_STAT_NAMES_V2
_TS_IDX_REC30_AVG = 8
_TS_IDX_REC180_AVG = 9
_TS_IDX_MEDIAN = 16
_TS_IDX_RECENT_MEDIAN = 18

# Per-channel TS cadence stats (isolated into the "cadence" block)
_TS_CH_CAD_NAMES_V2: tuple[str, ...] = (
    "count",
    "days_since_last",
    "recency_last_30",
    "recency_last_180",
    "obs_30d",
    "present",
)

# Pure narrative clinical numeric stats (ZERO counts / spans / days_since_last)
_TEXT_NUM_VAL_STAT_NAMES_V2: tuple[str, ...] = (
    "last",
    "mean",
    "min",
    "max",
    "std",
    "slog_last",
    "rec30_avg",
    "rec180_avg",
    "slope30",
    "delta",
    "late_minus_early",
    "win30_minus_prior",
    "median",
    "recent_median",
    "robust_late_minus_early",
)
_TN_IDX_REC30_AVG = 6
_TN_IDX_REC180_AVG = 7

_TEXT_NUM_CH_CAD_NAMES_V2: tuple[str, ...] = (
    "count",
    "days_since_last",
    "recency_last_30",
    "present",
)

_TS_GLOBAL_CADENCE_NAMES_V2: tuple[str, ...] = (
    "ts_cad__has_obs",
    "ts_cad__total_obs",
    "ts_cad__n_distinct_days",
    "ts_cad__n_channels_obs",
    "ts_cad__span_days",
    "ts_cad__days_since_last",
    "ts_cad__recency_last_30",
    "ts_cad__recency_last_180",
    "ts_cad__obs_14d",
    "ts_cad__obs_30d",
    "ts_cad__obs_90d",
    "ts_cad__obs_early",
    "ts_cad__burst_14_ratio",
    "ts_cad__burst_30_ratio",
    "ts_cad__burst_90_vs_early",
    "ts_cad__labs_obs",
    "ts_cad__vitals_obs",
    "ts_cad__pros_obs",
)

_NOTE_GLOBAL_CADENCE_NAMES_V2: tuple[str, ...] = (
    "note_cad__has_notes",
    "note_cad__count",
    "note_cad__span_days",
    "note_cad__days_since_last",
    "note_cad__days_since_first",
    "note_cad__recency_last_30",
    "note_cad__recency_last_180",
    "note_cad__len_mean",
    "note_cad__len_max",
    "note_cad__len_last",
    "note_cad__len_delta",
    "note_cad__count_14d",
    "note_cad__count_30d",
    "note_cad__count_90d",
    "note_cad__count_early",
    "note_cad__burst_14_ratio",
    "note_cad__burst_30_ratio",
    "note_cad__burst_90_vs_early",
    "note_cad__neg_rate_mean",
    "note_cad__neg_rate_last",
    "note_cad__neg_rate_delta",
    "note_cad__unc_rate_mean",
    "note_cad__unc_rate_last",
    "note_cad__unc_rate_delta",
)

_EMBED_TRAJ_SCALAR_NAMES: tuple[str, ...] = (
    "embed_traj__mean_consec_cos_shift",
    "embed_traj__max_consec_cos_shift",
    "embed_traj__last_consec_cos_shift",
    "embed_traj__norm_volatility",
    "embed_traj__dispersion_from_mean",
    "embed_traj__max_dist_from_baseline",
    "embed_traj__last_dist_from_baseline",
    "embed_traj__late_vs_early_cos_dist",
    "embed_traj__rec30_vs_mean_cos_dist",
)

_IQR_TO_SD = 1.3489795003921634
_DEFAULT_RECENCY_TAUS: tuple[float, float] = (30.0, 180.0)


@dataclass(frozen=True)
class BlockFeaturesV2(BlockFeatures):
    """V2 block-separated float64 feature representation (subclass of ``BlockFeatures``)."""

    def compact_matrix(self) -> np.ndarray:
        return self.concat(COMPACT_BLOCKS_V2)

    def highdim_matrix(self) -> np.ndarray:
        return self.concat(HIGHDIM_BLOCKS_V2)

    def cadence_matrix(self) -> np.ndarray:
        return self.concat(CADENCE_BLOCKS_V2)

    def slice_rows(self, idx: np.ndarray | slice) -> BlockFeaturesV2:
        new_blocks = {
            b: np.ascontiguousarray(self.blocks[b][idx], dtype=np.float64)
            for b in self.block_order
        }
        new_names = {b: list(self.feature_names[b]) for b in self.block_order}
        return BlockFeaturesV2(
            blocks=new_blocks,
            feature_names=new_names,
            block_order=self.block_order,
            metadata=dict(self.metadata),
        )


@dataclass(frozen=True)
class _ParsedPatientV2:
    """Strictly row-independent deterministic per-patient parsed representation."""

    # Pure clinical value stats & decay weights per (stream, channel)
    ts_val_stats: dict[tuple[str, str], tuple[float, ...]]
    ts_decay_weights: dict[tuple[str, str], tuple[float, float]]  # (w30_last, w180_last)
    ts_ch_cadence: dict[tuple[str, str], tuple[float, ...]]
    ts_global_cadence: tuple[float, ...]
    has_ts_obs: bool

    n_notes: int
    last_note_day: float  # NaN if no notes
    note_global_cadence: tuple[float, ...]
    note_type_stats: dict[str, tuple[float, float, float, float]]  # cnt, r30, rec30, rec180

    text_num_val_stats: dict[str, tuple[float, ...]]
    text_num_decay_weights: dict[str, tuple[float, float]]  # (w30_last, w180_last)
    text_num_ch_cadence: dict[str, tuple[float, ...]]
    text_num_multi: dict[str, bool]

    note_token_counts: tuple[dict[str, int], ...]
    note_rec_weights_short: tuple[float, ...]  # index-anchored exp(d_last/tau_s) * softmax
    note_rec_weights_long: tuple[float, ...]   # index-anchored exp(d_last/tau_l) * softmax
    note_is_late: tuple[bool, ...]
    has_temporal_span: bool
    novel_late_token_counts: dict[str, float] = field(default_factory=dict)
    intra_early_token_counts: dict[str, int] = field(default_factory=dict)
    intra_late_token_counts: dict[str, int] = field(default_factory=dict)
    has_long_intra_span: bool = False


@dataclass(frozen=True)
class _SplitRawCSRV2:
    """Pre-indexed sparse CSR raw count matrices for one split (zero cross-row stats)."""

    n_patients: int
    n_symbols: int
    all_log_tf: sparse.csr_matrix
    early_log_tf: sparse.csr_matrix
    late_log_tf: sparse.csr_matrix
    note_log_tf: sparse.csr_matrix
    note_indptr: np.ndarray  # shape (n_patients + 1,)
    novel_late_log_tf: sparse.csr_matrix | None = None


@dataclass(frozen=True)
class _LightweightEmbedBatch:
    """Row-independent per-patient longitudinal embeddings for duck-typed custom embedders."""

    mean_embeds: np.ndarray
    rec30_embeds: np.ndarray
    rec180_embeds: np.ndarray
    drift_embeds: np.ndarray
    traj_scalars: np.ndarray
    has_notes: np.ndarray
    has_multi_notes: np.ndarray
    has_temporal_span: np.ndarray

    @property
    def n_samples(self) -> int:
        return int(self.has_notes.shape[0])

    @property
    def embed_dim(self) -> int:
        return int(self.mean_embeds.shape[1])

    def slice_rows(self, idx: np.ndarray | slice) -> _LightweightEmbedBatch:
        return _LightweightEmbedBatch(
            mean_embeds=np.ascontiguousarray(self.mean_embeds[idx], dtype=np.float64),
            rec30_embeds=np.ascontiguousarray(self.rec30_embeds[idx], dtype=np.float64),
            rec180_embeds=np.ascontiguousarray(self.rec180_embeds[idx], dtype=np.float64),
            drift_embeds=np.ascontiguousarray(self.drift_embeds[idx], dtype=np.float64),
            traj_scalars=np.ascontiguousarray(self.traj_scalars[idx], dtype=np.float64),
            has_notes=np.ascontiguousarray(self.has_notes[idx], dtype=bool),
            has_multi_notes=np.ascontiguousarray(self.has_multi_notes[idx], dtype=bool),
            has_temporal_span=np.ascontiguousarray(self.has_temporal_span[idx], dtype=bool),
        )


@dataclass(frozen=True)
class _LightweightEmbedCache:
    ctx_embeds: _LightweightEmbedBatch | None
    q_embeds: _LightweightEmbedBatch | None


@dataclass(frozen=True)
class StudyParseCacheV2:
    """Row-independent parsed cache + symbol-indexed CSRs + optional neural cache.

    Contains ZERO cross-row statistics (no DF, no IDF, no scaling, no imputation, no SVD).
    """

    study_id: str
    n_ctx: int
    n_q: int
    recency_taus: tuple[float, float]
    include_prefix_tokens: bool
    max_pre_scope: int
    max_post_scope: int
    embedder_token: str
    ctx_parsed: tuple[_ParsedPatientV2, ...] | None
    q_parsed: tuple[_ParsedPatientV2, ...] | None
    ctx_symbols: tuple[str, ...]
    ctx_sym_to_id: Mapping[str, int]
    ctx_csr: _SplitRawCSRV2 | None
    q_csr: _SplitRawCSRV2 | None
    neural_cache: Any
    _histories_ctx_ref: Any
    _histories_q_ref: Any
    use_copy_forward_dedup: bool = False

    def matches(
        self,
        study: Any,
        *,
        recency_taus: tuple[float, float],
        include_prefix_tokens: bool,
        max_pre_scope: int,
        max_post_scope: int,
        embedder_token: str,
        use_copy_forward_dedup: bool = False,
    ) -> bool:
        return (
            self.study_id == study.study_id
            and self.n_ctx == study.n_ctx
            and self.n_q == study.n_q
            and self.recency_taus == recency_taus
            and self.include_prefix_tokens == include_prefix_tokens
            and self.max_pre_scope == max_pre_scope
            and self.max_post_scope == max_post_scope
            and self.embedder_token == embedder_token
            and self.use_copy_forward_dedup == bool(use_copy_forward_dedup)
            and self._histories_ctx_ref is study.histories_ctx
            and self._histories_q_ref is study.histories_q
        )


# ---------------------------------------------------------------------------
# Pure per-patient parsing helpers (strictly row-independent)
# ---------------------------------------------------------------------------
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


def _signed_log1p(v: float) -> float:
    return math.copysign(math.log1p(abs(v)), v)


def _median_sorted(vals: Sequence[float]) -> float:
    m = len(vals)
    if m == 0:
        return math.nan
    mid = m // 2
    if m % 2 == 1:
        return float(vals[mid])
    return 0.5 * (float(vals[mid - 1]) + float(vals[mid]))


def _summarize_series_v2(
    days_vals: Sequence[tuple[float, float]],
    *,
    include_ts_extras: bool,
    recency_taus: tuple[float, float] = _DEFAULT_RECENCY_TAUS,
) -> tuple[tuple[float, ...], tuple[float, float], tuple[float, ...], int]:
    """Pure-Python pre-index longitudinal series summary split into values vs cadence.

    Returns ``(val_stats, (w_short_last, w_long_last), ch_cadence, count)``.
    """
    tau_s, tau_l = float(recency_taus[0]), float(recency_taus[1])
    inv_s = 1.0 / max(tau_s, 1.0)
    inv_l = 1.0 / max(tau_l, 1.0)

    valid: list[tuple[float, float]] = []
    for d, v in days_vals:
        df = float(d)
        vf = float(v)
        if math.isfinite(df) and df <= 0.0 and math.isfinite(vf):
            valid.append((df, vf))

    m = len(valid)
    if m == 0:
        if include_ts_extras:
            val_empty = (
                (math.nan,) * 5
                + (0.0, 0.0, math.nan, math.nan, math.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                + (math.nan, 0.0, math.nan, 0.0)
            )
            cad_empty = (0.0, math.nan, 0.0, 0.0, 0.0, 0.0)
        else:
            val_empty = (
                (math.nan,) * 4
                + (0.0, math.nan, math.nan, math.nan, 0.0, 0.0, 0.0, 0.0)
                + (math.nan, math.nan, 0.0)
            )
            cad_empty = (0.0, math.nan, 0.0, 0.0)
        return val_empty, (0.0, 0.0), cad_empty, 0

    if m == 1:
        d0, v0 = valid[0]
        dsl = math.log1p(-d0 if d0 < 0.0 else 0.0)
        w_s = math.exp(max(d0 * inv_s, -50.0))
        w_l = math.exp(max(d0 * inv_l, -50.0))
        slog0 = _signed_log1p(v0)
        cnt_log = math.log1p(1.0)
        obs30 = math.log1p(1.0) if d0 >= -30.0 else 0.0
        if include_ts_extras:
            val_one = (
                v0, v0, v0, v0, v0, 0.0, 0.0, slog0, v0, v0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                v0, 0.0, v0, 0.0,
            )
            cad_one = (cnt_log, dsl, w_s, w_l, obs30, 1.0)
        else:
            val_one = (
                v0, v0, v0, v0, 0.0, slog0, v0, v0, 0.0, 0.0, 0.0, 0.0,
                v0, v0, 0.0,
            )
            cad_one = (cnt_log, dsl, w_s, 1.0)
        return val_one, (w_s, w_l), cad_one, 1

    # Stable sort preserves narrative ordering when multiple mentions share the same day
    valid.sort(key=lambda item: item[0])
    d_last, last_v = valid[-1]
    first_v = valid[0][1]
    inv_m = 1.0 / float(m)

    sum_d = 0.0
    sum_v = 0.0
    min_v = first_v
    max_v = first_v
    ws_sum = 0.0
    wsv_sum = 0.0
    wl_sum = 0.0
    wlv_sum = 0.0
    win30_sum = 0.0
    win30_n = 0
    prior_sum = 0.0
    prior_n = 0

    for d, v in valid:
        sum_d += d
        sum_v += v
        if v < min_v:
            min_v = v
        if v > max_v:
            max_v = v
        # Relative weights inside average (numerically identical to exp(d/tau)/sum exp(d/tau))
        ws = math.exp(max((d - d_last) * inv_s, -50.0))
        ws_sum += ws
        wsv_sum += ws * v
        wl = math.exp(max((d - d_last) * inv_l, -50.0))
        wl_sum += wl
        wlv_sum += wl * v
        if d >= -30.0:
            win30_sum += v
            win30_n += 1
        else:
            prior_sum += v
            prior_n += 1

    mean_d = sum_d * inv_m
    mean_v = sum_v * inv_m
    rec_s_avg = wsv_sum / (ws_sum if ws_sum > 1e-12 else 1e-12)
    rec_l_avg = wlv_sum / (wl_sum if wl_sum > 1e-12 else 1e-12)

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
    cv_v = min(std_v / (abs(mean_v) + 1e-3), 10.0)
    slog_last = _signed_log1p(last_v)
    slope30_v = (cov_dv / var_d) * 30.0 if var_d > 1e-10 else 0.0
    delta_v = last_v - first_v

    half = m // 2
    early_half = valid[:half]
    late_half = valid[half:]
    early_mean = sum(v for _, v in early_half) / float(len(early_half))
    late_mean = sum(v for _, v in late_half) / float(len(late_half))
    late_minus_early = late_mean - early_mean

    sorted_all = sorted(v for _, v in valid)
    median_v = _median_sorted(sorted_all)
    mad_v = _median_sorted(sorted(abs(v - median_v) for v in sorted_all))
    recent_med_v = _median_sorted(sorted(v for _, v in valid[-3:]))
    rob_late_minus_early = (
        _median_sorted(sorted(v for _, v in late_half))
        - _median_sorted(sorted(v for _, v in early_half))
    )

    win30_minus_prior = (
        (win30_sum / float(win30_n)) - (prior_sum / float(prior_n))
        if (win30_n > 0 and prior_n > 0)
        else 0.0
    )

    # Index-anchored decay weights relative to day = 0.0
    w_s_last = math.exp(max(d_last * inv_s, -50.0))
    w_l_last = math.exp(max(d_last * inv_l, -50.0))
    dsl = math.log1p(-d_last if d_last < 0.0 else 0.0)
    cnt_log = math.log1p(float(m))

    if include_ts_extras:
        accel30_v = (_ols_slope30(late_half) - _ols_slope30(early_half)) if m >= 4 else 0.0
        val_stats = (
            last_v,
            first_v,
            mean_v,
            min_v,
            max_v,
            std_v,
            cv_v,
            slog_last,
            rec_s_avg,
            rec_l_avg,
            slope30_v,
            delta_v,
            late_minus_early,
            win30_minus_prior,
            accel30_v,
            rec_s_avg - mean_v,
            median_v,
            mad_v,
            recent_med_v,
            rob_late_minus_early,
        )
        cad_stats = (cnt_log, dsl, w_s_last, w_l_last, math.log1p(float(win30_n)), 1.0)
        return val_stats, (w_s_last, w_l_last), cad_stats, m

    val_stats_tn = (
        last_v,
        mean_v,
        min_v,
        max_v,
        std_v,
        slog_last,
        rec_s_avg,
        rec_l_avg,
        slope30_v,
        delta_v,
        late_minus_early,
        win30_minus_prior,
        median_v,
        recent_med_v,
        rob_late_minus_early,
    )
    cad_stats_tn = (cnt_log, dsl, w_s_last, 1.0)
    return val_stats_tn, (w_s_last, w_l_last), cad_stats_tn, m


def _split_clauses_smart_colon(text: str) -> list[str]:
    """Split text on clause punctuation, preserving '<concept>: <post-cue>' clauses."""
    out: list[str] = []
    for raw_clause in _CLAUSE_SPLIT_RE.split(text):
        if not raw_clause:
            continue
        if ":" not in raw_clause:
            out.append(raw_clause)
            continue
        parts = raw_clause.split(":")
        buf = parts[0]
        for nxt in parts[1:]:
            nxt_words = _WORD_RE.findall(nxt)
            first_w = nxt_words[0].lower().replace("'", "") if nxt_words else ""
            if first_w in _COLON_ATTACH_RHS_HEADS and len(nxt_words) <= 5:
                buf = buf + " " + nxt
            else:
                if buf.strip():
                    out.append(buf)
                buf = nxt
        if buf.strip():
            out.append(buf)
    return out


def _match_phrase(
    words: Sequence[str], idx: int, phrases: frozenset[tuple[str, ...]], max_len: int = 5
) -> int:
    """Return longest phrase length >= 2 matching words[idx:idx+L], or 0."""
    n_w = len(words)
    upper = min(max_len, n_w - idx)
    for L in range(upper, 1, -1):
        if tuple(words[idx : idx + L]) in phrases:
            return L
    return 0


def _has_preceding_content(
    words: Sequence[str],
    idx: int,
    is_cue: Sequence[bool],
) -> bool:
    """Return True if there is a non-glue, non-copula content token before idx in the sub-clause."""
    j = idx - 1
    while j >= 0:
        if is_cue[j]:
            return False
        wj = words[j]
        if wj in _SCOPE_TERMINATORS:
            return False
        if wj not in _GLUE_WORDS and wj not in _COPULA_WORDS:
            return True
        j -= 1
    return False


def _apply_post_scope(
    words: Sequence[str],
    idx: int,
    states: list[int],
    is_cue: Sequence[bool],
    *,
    tag_state: int,
    max_post_scope: int,
) -> None:
    """Tag preceding clause content tokens (stopping at cue or terminator)."""
    tagged = 0
    j = idx - 1
    while j >= 0 and tagged < max_post_scope:
        if is_cue[j]:
            break
        wj = words[j]
        if wj in _SCOPE_TERMINATORS:
            break
        if wj not in _GLUE_WORDS and wj not in _COPULA_WORDS:
            states[j] = tag_state
            tagged += 1
        j -= 1


def tokenize_clinical_scope(
    text: str,
    *,
    include_prefix_tokens: bool = True,
    max_pre_scope: int = 8,
    max_post_scope: int = 6,
) -> tuple[dict[str, int], int, int, int]:
    """Universal English clause-bounded pre+post negation & uncertainty scope tokenizer.

    Returns ``(token_counts, total_content_tokens, total_neg_tokens, total_unc_tokens)``.
    State encoding: ``0 = affirmed``, ``1 = NEG_`` (hard negation), ``2 = UNC_`` (hedged/uncertain).
    """
    if not text:
        return {}, 0, 0, 0

    counts: dict[str, int] = {}
    total_content = 0
    total_neg = 0
    total_unc = 0

    glue = _GLUE_WORDS
    terms = _SCOPE_TERMINATORS
    copulas = _COPULA_WORDS
    post_preps = _POST_FOLLOW_PREPS
    pre_neg_w = _PRE_NEG_WORDS
    dual_neg_w = _DUAL_NEG_WORDS
    unc_dual_w = _UNC_DUAL_WORDS

    for clause in _split_clauses_smart_colon(text):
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

        states = [0] * n_w  # 0=AFF, 1=NEG, 2=UNC
        is_cue = [False] * n_w

        i = 0
        active_state = 0
        scope_rem = 0

        while i < n_w:
            w = norm_words[i]

            # 0. Pseudo-negation phrases (skip without opening negation scope)
            p_pseudo = _match_phrase(norm_words, i, _PSEUDO_NEG_PHRASES, max_len=3)
            if p_pseudo > 0:
                for k in range(i, i + p_pseudo):
                    is_cue[k] = True
                active_state = 0
                scope_rem = 0
                i += p_pseudo
                continue

            # 1. Post-capable multi-word UNCERTAINTY ("cannot be excluded", "not ruled out")
            p_post_unc = _match_phrase(norm_words, i, _POST_UNC_PHRASES, max_len=5)
            if p_post_unc > 0:
                for k in range(i, i + p_post_unc):
                    is_cue[k] = True
                if _has_preceding_content(norm_words, i, is_cue):
                    _apply_post_scope(
                        norm_words, i, states, is_cue, tag_state=2, max_post_scope=max_post_scope
                    )
                    active_state = 0
                    scope_rem = 0
                else:
                    active_state = 2
                    scope_rem = max_pre_scope
                i += p_post_unc
                continue

            # 2. Pre multi-word UNCERTAINTY ("cannot exclude", "suspicious for", etc.)
            p_pre_unc = _match_phrase(norm_words, i, _PRE_UNC_PHRASES, max_len=4)
            if p_pre_unc > 0:
                for k in range(i, i + p_pre_unc):
                    is_cue[k] = True
                active_state = 2
                scope_rem = max_pre_scope
                i += p_pre_unc
                continue

            # 3. Strictly pre multi-word NEGATION ("no evidence of", "negative for", "free of")
            p_pre_neg = _match_phrase(norm_words, i, _PRE_NEG_PHRASES, max_len=4)
            if p_pre_neg > 0:
                for k in range(i, i + p_pre_neg):
                    is_cue[k] = True
                active_state = 1
                scope_rem = max_pre_scope
                i += p_pre_neg
                continue

            # 4. Passive/predicative multi-word NEGATION ("not seen", "not detected", "not present")
            p_pass_neg = _match_phrase(norm_words, i, _PASSIVE_POST_NEG_PHRASES, max_len=3)
            if p_pass_neg > 0:
                for k in range(i, i + p_pass_neg):
                    is_cue[k] = True
                if _has_preceding_content(norm_words, i, is_cue):
                    _apply_post_scope(
                        norm_words, i, states, is_cue, tag_state=1, max_post_scope=max_post_scope
                    )
                    active_state = 0
                    scope_rem = 0
                else:
                    active_state = 1
                    scope_rem = max_pre_scope
                i += p_pass_neg
                continue

            # 5. Dual multi-word NEGATION ("ruled out", "rule out", "rules out")
            p_dual_neg = _match_phrase(norm_words, i, _DUAL_NEG_PHRASES, max_len=2)
            if p_dual_neg > 0:
                for k in range(i, i + p_dual_neg):
                    is_cue[k] = True
                has_prev = _has_preceding_content(norm_words, i, is_cue)
                prev_w = norm_words[i - 1] if i > 0 else ""
                nxt_w = norm_words[i + p_dual_neg] if (i + p_dual_neg) < n_w else ""
                is_post = has_prev and (
                    (i + p_dual_neg == n_w)
                    or (nxt_w in terms)
                    or (nxt_w in post_preps)
                    or (prev_w in copulas)
                )
                if is_post:
                    _apply_post_scope(
                        norm_words, i, states, is_cue, tag_state=1, max_post_scope=max_post_scope
                    )
                    active_state = 0
                    scope_rem = 0
                else:
                    active_state = 1
                    scope_rem = max_pre_scope
                i += p_dual_neg
                continue

            # 6. Dual single-word NEGATION ("absent", "negative", "unlikely", "excluded", "denied", "none", "free")
            if w in dual_neg_w:
                is_cue[i] = True
                has_prev = _has_preceding_content(norm_words, i, is_cue)
                prev_w = norm_words[i - 1] if i > 0 else ""
                nxt_w = norm_words[i + 1] if (i + 1) < n_w else ""
                is_post = has_prev and (
                    w in ("none", "free")
                    or (i + 1 == n_w)
                    or (nxt_w in terms)
                    or (nxt_w in post_preps)
                    or (nxt_w in pre_neg_w)
                    or (nxt_w in dual_neg_w)
                    or (nxt_w in unc_dual_w)
                    or (prev_w in copulas)
                )
                if is_post:
                    _apply_post_scope(
                        norm_words, i, states, is_cue, tag_state=1, max_post_scope=max_post_scope
                    )
                    active_state = 0
                    scope_rem = 0
                else:
                    active_state = 1
                    scope_rem = max_pre_scope
                i += 1
                continue

            # 7. Dual single-word UNCERTAINTY ("possible", "probable", "suspected", "equivocal", "questionable", ...)
            if w in unc_dual_w:
                is_cue[i] = True
                has_prev = _has_preceding_content(norm_words, i, is_cue)
                prev_w = norm_words[i - 1] if i > 0 else ""
                nxt_w = norm_words[i + 1] if (i + 1) < n_w else ""
                is_post = has_prev and (
                    (i + 1 == n_w)
                    or (nxt_w in terms)
                    or (nxt_w in post_preps)
                    or (nxt_w in pre_neg_w)
                    or (nxt_w in dual_neg_w)
                    or (nxt_w in unc_dual_w)
                    or (prev_w in copulas)
                )
                if is_post:
                    _apply_post_scope(
                        norm_words, i, states, is_cue, tag_state=2, max_post_scope=max_post_scope
                    )
                    active_state = 0
                    scope_rem = 0
                else:
                    active_state = 2
                    scope_rem = max_pre_scope
                i += 1
                continue

            # 8. Strictly pre single-word NEGATION ("no", "not", "without", "denies", ...)
            if w in pre_neg_w:
                is_cue[i] = True
                active_state = 1
                scope_rem = max_pre_scope
                i += 1
                continue

            # 9. Scope terminators ("but", "however", "although", "except", "with", "shows", ...)
            if w in terms:
                active_state = 0
                scope_rem = 0
                i += 1
                continue

            # 10. Propagate active forward scope across content tokens (skip glue)
            if scope_rem > 0 and w not in glue:
                states[i] = active_state
                scope_rem -= 1
            i += 1

        emitted: list[str] = []
        for idx in range(n_w):
            if is_cue[idx]:
                continue
            w = norm_words[idx]
            if w in glue or (len(w) == 1 and not ("0" <= w[0] <= "9")):
                continue
            total_content += 1
            st = states[idx]
            if st == 1:
                total_neg += 1
                tok = "NEG_" + w
                emitted.append(tok)
                counts[tok] = counts.get(tok, 0) + 1
                if include_prefix_tokens and len(w) >= 6 and w.isalpha():
                    ptok = "NEG_PFX_" + w[:5]
                    counts[ptok] = counts.get(ptok, 0) + 1
            elif st == 2:
                total_unc += 1
                tok = "UNC_" + w
                emitted.append(tok)
                counts[tok] = counts.get(tok, 0) + 1
                if include_prefix_tokens and len(w) >= 6 and w.isalpha():
                    ptok = "UNC_PFX_" + w[:5]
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

    return counts, total_content, total_neg, total_unc


def _is_unit_token(raw_tok: str, cleaned: str) -> bool:
    if cleaned in _UNIT_TOKENS:
        return True
    if "/" in raw_tok:
        parts = [_NON_ALNUM_RE.sub("", p.lower()) for p in raw_tok.split("/")]
        if parts and all((p in _UNIT_TOKENS or len(p) <= 1) for p in parts if p):
            return True
    return False


def extract_note_numeric_mentions(text: str) -> list[tuple[str, float]]:
    """General English narrative & structured numeric (<normalized_key>, float_value) extractor.

    Handles both structured patterns (``<tok>: <num>``, ``<tok> = <num>``, ``<tok> 120/78``)
    and natural narrative patterns (``<tok> of/at/was/rose to/dropped from X down to Y/measured <num>``,
    and post-value labels like ``8.4 g/dL <tok>``) with zero hardcoded clinical names.
    """
    if not text:
        return []

    mentions: list[tuple[str, float]] = []
    conn = _NUMERIC_CONNECTOR_WORDS
    bridge = _RANGE_BRIDGE_WORDS
    dur_units = _DURATION_UNITS
    dur_preps = _DURATION_PREPS
    non_meas = _NON_MEASUREMENT_PREFIX_WORDS

    for clause in _NUM_CLAUSE_SPLIT_RE.split(text):
        if not clause:
            continue
        matches = list(_NUMBER_TOKEN_RE.finditer(clause))
        if not matches:
            continue

        last_label_keys: list[str] = []
        prev_end = 0

        for match in matches:
            num1_s = match.group(1)
            num2_s = match.group(2)
            start = match.start()
            end = match.end()

            between = clause[prev_end:start]
            after = clause[end : min(len(clause), end + 40)]

            try:
                v1 = float(num1_s)
            except ValueError:
                prev_end = end
                continue
            if not math.isfinite(v1) or abs(v1) > 1e12:
                prev_end = end
                continue

            # Parse tokens between previous number and this number (truncated at parens)
            seg = between
            for delim in ("(", ")"):
                pos = seg.rfind(delim)
                if pos >= 0:
                    seg = seg[pos + 1 :]
            has_kv_delim = (":" in seg) or ("=" in seg)

            raw_before = _LOOKBACK_WORD_RE.findall(seg)
            before_pairs: list[tuple[str, str]] = []
            for rt in raw_before:
                cl = _NON_ALNUM_RE.sub("", rt.lower())
                if cl and any("a" <= ch <= "z" for ch in cl):
                    before_pairs.append((rt, cl))

            raw_after = _LOOKBACK_WORD_RE.findall(after)
            after_pairs: list[tuple[str, str]] = []
            for rt in raw_after[:4]:
                cl = _NON_ALNUM_RE.sub("", rt.lower())
                if cl and any("a" <= ch <= "z" for ch in cl):
                    after_pairs.append((rt, cl))

            prev_cl = before_pairs[-1][1] if before_pairs else ""
            next_cl = after_pairs[0][1] if after_pairs else ""

            # Filter time durations ("over 6 weeks", "3 days ago") and structural ordinals ("cycle 4")
            if next_cl in dur_units and (
                prev_cl in dur_preps or next_cl in ("ago", "prior", "later")
            ):
                last_label_keys = []
                prev_end = end
                continue
            if prev_cl in non_meas:
                last_label_keys = []
                prev_end = end
                continue

            # Strip leading unit tokens left over from the previous number
            trimmed = list(before_pairs)
            if prev_end > 0:
                while trimmed and _is_unit_token(trimmed[0][0], trimmed[0][1]):
                    trimmed.pop(0)

            keys: list[str] = []

            # Case 1: Comparative / range continuation ("<tok> dropped from X down to Y")
            if (
                last_label_keys
                and not has_kv_delim
                and trimmed
                and all(cl in bridge for _, cl in trimmed)
            ):
                keys = list(last_label_keys)
            else:
                # Case 2: Walk backward skipping narrative connectors/prepositions/change-verbs
                idx = len(trimmed) - 1
                while idx >= 0 and (
                    trimmed[idx][1] in conn or _is_unit_token(trimmed[idx][0], trimmed[idx][1])
                ):
                    idx -= 1

                label_words: list[str] = []
                while idx >= 0 and len(label_words) < 2:
                    rt, cl = trimmed[idx]
                    if (
                        cl in conn
                        or cl in non_meas
                        or _is_unit_token(rt, cl)
                        or len(cl) < 2
                    ):
                        break
                    label_words.append(cl)
                    idx -= 1
                label_words.reverse()

                # Case 3: Post-value label fallback ("8.4 g/dL <tok>") only if no preceding label
                if not label_words and not trimmed and after_pairs:
                    for rt, cl in after_pairs[:3]:
                        if _is_unit_token(rt, cl):
                            continue
                        if (
                            cl not in conn
                            and cl not in dur_units
                            and cl not in non_meas
                            and len(cl) >= 2
                        ):
                            label_words = [cl]
                        break

                if label_words:
                    tail = label_words[-1]
                    if len(tail) >= 2:
                        if len(label_words) >= 2:
                            keys.append(label_words[-2] + "_" + tail)
                        if tail not in keys:
                            keys.append(tail)

            if keys:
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
                last_label_keys = keys
            else:
                last_label_keys = []

            prev_end = end

    return mentions


def _parse_single_patient_v2(
    h: Any,
    *,
    recency_taus: tuple[float, float] = _DEFAULT_RECENCY_TAUS,
    include_prefix_tokens: bool = True,
    max_pre_scope: int = 8,
    max_post_scope: int = 6,
    use_copy_forward_dedup: bool = False,
) -> _ParsedPatientV2:
    """Pure, deterministic, row-independent parsing of one PatientHistory."""
    tau_s, tau_l = float(recency_taus[0]), float(recency_taus[1])
    inv_s = 1.0 / max(tau_s, 1.0)
    inv_l = 1.0 / max(tau_l, 1.0)

    # --- 1. Structured time-series (labs, vitals, pros) ---
    ts_val_stats: dict[tuple[str, str], tuple[float, ...]] = {}
    ts_decay_weights: dict[tuple[str, str], tuple[float, float]] = {}
    ts_ch_cadence: dict[tuple[str, str], tuple[float, ...]] = {}
    all_ts_days: list[float] = []
    stream_counts = [0, 0, 0]

    for s_idx, s_name in enumerate(("labs", "vitals", "pros")):
        mp = getattr(h, s_name, None) or {}
        for ch_key, obs_list in mp.items():
            if not obs_list:
                continue
            v_st, dec_w, c_st, cnt = _summarize_series_v2(
                obs_list, include_ts_extras=True, recency_taus=recency_taus
            )
            if cnt > 0:
                ck = (s_name, str(ch_key))
                ts_val_stats[ck] = v_st
                ts_decay_weights[ck] = dec_w
                ts_ch_cadence[ck] = c_st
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
        obs_14 = 0
        obs_30 = 0
        obs_90 = 0
        obs_early = 0
        for d in all_ts_days:
            if d >= -14.0:
                obs_14 += 1
            if d >= -30.0:
                obs_30 += 1
            if d >= -90.0:
                obs_90 += 1
            else:
                obs_early += 1
        ts_global_cadence = (
            1.0,
            math.log1p(float(total_obs)),
            math.log1p(float(distinct_days)),
            float(len(ts_val_stats)),
            math.log1p(max(0.0, max_d - min_d)),
            math.log1p(max(0.0, -max_d)),
            math.exp(max(max_d * inv_s, -50.0)),
            math.exp(max(max_d * inv_l, -50.0)),
            math.log1p(float(obs_14)),
            math.log1p(float(obs_30)),
            math.log1p(float(obs_90)),
            math.log1p(float(obs_early)),
            (float(obs_14) + 0.5) / (float(total_obs) + 1.0),
            (float(obs_30) + 0.5) / (float(total_obs) + 1.0),
            (float(obs_90) + 0.5) / (float(obs_early) + 1.0),
            math.log1p(float(stream_counts[0])),
            math.log1p(float(stream_counts[1])),
            math.log1p(float(stream_counts[2])),
        )
    else:
        ts_global_cadence = (
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            math.nan,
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
        return _ParsedPatientV2(
            ts_val_stats=ts_val_stats,
            ts_decay_weights=ts_decay_weights,
            ts_ch_cadence=ts_ch_cadence,
            ts_global_cadence=ts_global_cadence,
            has_ts_obs=has_ts_obs,
            n_notes=0,
            last_note_day=math.nan,
            note_global_cadence=(
                0.0,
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
                0.0,
                0.0,
                0.0,
                0.5,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ),
            note_type_stats={},
            text_num_val_stats={},
            text_num_decay_weights={},
            text_num_ch_cadence={},
            text_num_multi={},
            note_token_counts=(),
            note_rec_weights_short=(),
            note_rec_weights_long=(),
            note_is_late=(),
            has_temporal_span=False,
        )

    note_days: list[float] = []
    note_lens: list[float] = []
    note_neg_rates: list[float] = []
    note_unc_rates: list[float] = []
    note_tok_list: list[dict[str, int]] = []
    type_days: dict[str, list[float]] = defaultdict(list)
    num_series: dict[str, list[tuple[float, float]]] = defaultdict(list)

    if use_copy_forward_dedup:
        # Strip contiguous verbatim cross-visit carried-forward blocks before numeric extraction on later visits
        from .neural_text import _clean_markdown_text as _clean_md_cf
        from .neural_text import strip_copy_forward_blocks_for_numeric

        dedup_num_notes = strip_copy_forward_blocks_for_numeric(
            [(float(nt.day), str(nt.text)) for nt in valid_notes],
            strip_markdown=True,
        )
        for d_num, txt_num in dedup_num_notes:
            for k, v in extract_note_numeric_mentions(txt_num):
                num_series[k].append((d_num, v))
    else:
        _clean_md_cf = None  # type: ignore[assignment]

    for nt in valid_notes:
        d = float(nt.day)
        note_days.append(d)
        ntype = str(nt.note_type).strip().lower() or "unknown"
        type_days[ntype].append(d)

        txt = str(nt.text)
        t_counts, n_tok, n_neg, n_unc = tokenize_clinical_scope(
            txt,
            include_prefix_tokens=include_prefix_tokens,
            max_pre_scope=max_pre_scope,
            max_post_scope=max_post_scope,
        )
        note_tok_list.append(t_counts)
        note_lens.append(float(n_tok))
        denom = float(n_tok) if n_tok > 0 else 1.0
        note_neg_rates.append(float(n_neg) / denom if n_tok > 0 else 0.0)
        note_unc_rates.append(float(n_unc) / denom if n_tok > 0 else 0.0)
        if not use_copy_forward_dedup:
            for k, v in extract_note_numeric_mentions(txt):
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
    unc_mean = sum(note_unc_rates) * inv_nn
    unc_last = note_unc_rates[-1]
    unc_first = note_unc_rates[0]

    env_s = math.exp(max(max_nd * inv_s, -50.0))
    env_l = math.exp(max(max_nd * inv_l, -50.0))

    note_global_cadence = (
        1.0,
        math.log1p(float(n_notes)),
        math.log1p(span_nd),
        math.log1p(max(0.0, -max_nd)),
        math.log1p(max(0.0, -min_nd)),
        env_s,
        env_l,
        len_mean,
        len_max,
        len_last,
        len_last - len_first,
        math.log1p(float(c14)),
        math.log1p(float(c30)),
        math.log1p(float(c90)),
        math.log1p(float(c_early)),
        (float(c14) + 0.5) / (float(n_notes) + 1.0),
        (float(c30) + 0.5) / (float(n_notes) + 1.0),
        (float(c90) + 0.5) / (float(c_early) + 1.0),
        neg_mean,
        neg_last,
        neg_last - neg_first,
        unc_mean,
        unc_last,
        unc_last - unc_first,
    )

    note_type_stats: dict[str, tuple[float, float, float, float]] = {}
    for ntype, dlist in type_days.items():
        cnt_t = len(dlist)
        r30_t = sum(1 for d in dlist if d >= -30.0)
        max_dt = max(dlist)
        note_type_stats[ntype] = (
            math.log1p(float(cnt_t)),
            math.log1p(float(r30_t)),
            math.exp(max(max_dt * inv_s, -50.0)),
            math.exp(max(max_dt * inv_l, -50.0)),
        )

    text_num_val_stats: dict[str, tuple[float, ...]] = {}
    text_num_decay_weights: dict[str, tuple[float, float]] = {}
    text_num_ch_cadence: dict[str, tuple[float, ...]] = {}
    text_num_multi: dict[str, bool] = {}
    for k, dv_list in num_series.items():
        v_st, dec_w, c_st, cnt = _summarize_series_v2(
            dv_list, include_ts_extras=False, recency_taus=recency_taus
        )
        if cnt > 0:
            text_num_val_stats[k] = v_st
            text_num_decay_weights[k] = dec_w
            text_num_ch_cadence[k] = c_st
            text_num_multi[k] = cnt >= 2

    # Index-anchored (day = 0.0) cadence-invariant note recency weights:
    # p^(tau)_m = exp(max_nd / tau) * exp((d_m - max_nd) / tau) / sum_k exp((d_k - max_nd) / tau)
    raw_ws = [math.exp(max((d - max_nd) * inv_s, -50.0)) for d in note_days]
    inv_ws_sum = env_s / max(sum(raw_ws), 1e-12)
    note_rec_weights_short = tuple(w * inv_ws_sum for w in raw_ws)

    raw_wl = [math.exp(max((d - max_nd) * inv_l, -50.0)) for d in note_days]
    inv_wl_sum = env_l / max(sum(raw_wl), 1e-12)
    note_rec_weights_long = tuple(w * inv_wl_sum for w in raw_wl)

    has_temporal_span = span_nd > 1e-9
    novel_late_token_counts: dict[str, float] = {}
    intra_early_token_counts: dict[str, int] = {}
    intra_late_token_counts: dict[str, int] = {}
    has_long_intra_span = False
    if has_temporal_span:
        t_mid = 0.5 * (min_nd + max_nd)
        note_is_late = tuple(d > t_mid for d in note_days)
        if use_copy_forward_dedup and _clean_md_cf is not None:
            # Recency-weighted sequential cross-day copy-forward deduplication (tau = 30.0d, #812/#823):
            # group strictly by distinct ascending days d_1 < ... < d_L <= 0, isolate novel clauses
            # on d_l > d_1 absent from all d_r < d_l, and weight each novel day by exp((d_l - d_max_nov)/30)
            # (bit-identical to unweighted on 2-visit cohorts where w_d == 1.0!).
            by_day_cf: dict[float, set[str]] = {}
            for nt in valid_notes:
                by_day_cf.setdefault(float(nt.day), set()).add(_clean_md_cf(str(nt.text)))
            seen_prev_cl: set[str] = set()
            nov_by_day: list[tuple[float, list[str]]] = []
            for d_pos_cf, d_cf in enumerate(sorted(by_day_cf.keys())):
                day_cl: set[str] = set()
                for clean_t in sorted(by_day_cf[d_cf]):
                    for raw_cl in _split_clauses_smart_colon(clean_t):
                        norm_cl = " ".join(raw_cl.lower().split())
                        if norm_cl:
                            day_cl.add(norm_cl)
                if d_pos_cf > 0:
                    day_nov = sorted(day_cl - seen_prev_cl)
                    if day_nov:
                        nov_by_day.append((d_cf, day_nov))
                seen_prev_cl.update(day_cl)
            if nov_by_day:
                max_nov_d = nov_by_day[-1][0]
                for d_cf, day_nov in nov_by_day:
                    w_d = math.exp(max((d_cf - max_nov_d) / 30.0, -50.0))
                    day_toks, _, _, _ = tokenize_clinical_scope(
                        "; ".join(day_nov),
                        include_prefix_tokens=include_prefix_tokens,
                        max_pre_scope=max_pre_scope,
                        max_post_scope=max_post_scope,
                    )
                    for tok, cnt in day_toks.items():
                        if cnt > 0:
                            novel_late_token_counts[tok] = novel_late_token_counts.get(tok, 0.0) + w_d * float(cnt)
        else:
            # Legacy V3.5 base (c8370880): early vs late midpoint clause deduplication
            early_clauses: set[str] = set()
            late_clauses: set[str] = set()
            for nt, is_late_f in zip(valid_notes, note_is_late, strict=True):
                for raw_cl in _split_clauses_smart_colon(str(nt.text)):
                    norm_cl = " ".join(raw_cl.lower().split())
                    if not norm_cl:
                        continue
                    if is_late_f:
                        late_clauses.add(norm_cl)
                    else:
                        early_clauses.add(norm_cl)
            novel_clauses = sorted(late_clauses - early_clauses)
            if novel_clauses:
                nov_toks_leg, _, _, _ = tokenize_clinical_scope(
                    "; ".join(novel_clauses),
                    include_prefix_tokens=include_prefix_tokens,
                    max_pre_scope=max_pre_scope,
                    max_post_scope=max_post_scope,
                )
                novel_late_token_counts = {tok: float(cnt) for tok, cnt in nov_toks_leg.items() if cnt > 0}
    else:
        note_is_late = ()
        if use_copy_forward_dedup and _clean_md_cf is not None:
            # Within-note midpoint split for single-visit long copy-forward notes (>= 12 clauses;
            # zero trigger on short single-visit notes!). Exact same-day note-order & burst invariant.
            uniq_clean_single = sorted({_clean_md_cf(str(nt.text)) for nt in valid_notes})
            early_cl_single: set[str] = set()
            late_cl_single: set[str] = set()
            for clean_t in uniq_clean_single:
                cl_list = [
                    " ".join(raw_cl.lower().split())
                    for raw_cl in _split_clauses_smart_colon(clean_t)
                    if raw_cl.strip()
                ]
                if len(cl_list) >= 12:
                    has_long_intra_span = True
                    m_cl = len(cl_list) // 2
                    early_cl_single.update(cl_list[:m_cl])
                    late_cl_single.update(cl_list[m_cl:])
            if has_long_intra_span:
                if early_cl_single:
                    intra_early_token_counts, _, _, _ = tokenize_clinical_scope(
                        "; ".join(sorted(early_cl_single)),
                        include_prefix_tokens=include_prefix_tokens,
                        max_pre_scope=max_pre_scope,
                        max_post_scope=max_post_scope,
                    )
                if late_cl_single:
                    intra_late_token_counts, _, _, _ = tokenize_clinical_scope(
                        "; ".join(sorted(late_cl_single)),
                        include_prefix_tokens=include_prefix_tokens,
                        max_pre_scope=max_pre_scope,
                        max_post_scope=max_post_scope,
                    )
                nov_single = sorted(late_cl_single - early_cl_single)
                if nov_single:
                    nov_s_toks, _, _, _ = tokenize_clinical_scope(
                        "; ".join(nov_single),
                        include_prefix_tokens=include_prefix_tokens,
                        max_pre_scope=max_pre_scope,
                        max_post_scope=max_post_scope,
                    )
                    novel_late_token_counts = {tok: float(cnt) for tok, cnt in nov_s_toks.items() if cnt > 0}

    return _ParsedPatientV2(
        ts_val_stats=ts_val_stats,
        ts_decay_weights=ts_decay_weights,
        ts_ch_cadence=ts_ch_cadence,
        ts_global_cadence=ts_global_cadence,
        has_ts_obs=has_ts_obs,
        n_notes=n_notes,
        last_note_day=max_nd,
        note_global_cadence=note_global_cadence,
        note_type_stats=note_type_stats,
        text_num_val_stats=text_num_val_stats,
        text_num_decay_weights=text_num_decay_weights,
        text_num_ch_cadence=text_num_ch_cadence,
        text_num_multi=text_num_multi,
        note_token_counts=tuple(note_tok_list),
        note_rec_weights_short=note_rec_weights_short,
        note_rec_weights_long=note_rec_weights_long,
        note_is_late=note_is_late,
        has_temporal_span=has_temporal_span,
        novel_late_token_counts=novel_late_token_counts,
        intra_early_token_counts=intra_early_token_counts,
        intra_late_token_counts=intra_late_token_counts,
        has_long_intra_span=has_long_intra_span,
    )


# ---------------------------------------------------------------------------
# Sparse CSR helpers (exact bit-for-bit row independence & cache equivalence)
# ---------------------------------------------------------------------------
def _build_split_raw_csr_v2(
    parsed: Sequence[_ParsedPatientV2],
    sym_to_id: Mapping[str, int],
    n_symbols: int,
) -> _SplitRawCSRV2:
    """Build per-note log-TF CSR and patient all/early/late log-TF CSRs once."""
    n = len(parsed)
    note_indptr = np.zeros(n + 1, dtype=np.int64)
    total_notes = 0
    for i, p in enumerate(parsed):
        total_notes += p.n_notes
        note_indptr[i + 1] = total_notes

    if n == 0 or n_symbols == 0 or total_notes == 0:
        empty_p = sparse.csr_matrix((n, n_symbols), dtype=np.float64)
        empty_n = sparse.csr_matrix((total_notes, n_symbols), dtype=np.float64)
        return _SplitRawCSRV2(
            n_patients=n,
            n_symbols=n_symbols,
            all_log_tf=empty_p,
            early_log_tf=empty_p,
            late_log_tf=empty_p,
            note_log_tf=empty_n,
            note_indptr=note_indptr,
            novel_late_log_tf=empty_p,
        )

    n_indptr = np.zeros(total_notes + 1, dtype=np.int64)
    indices_list: list[int] = []
    data_list: list[float] = []
    get_id = sym_to_id.get

    p_early_data = np.zeros(total_notes, dtype=np.float64)
    p_late_data = np.zeros(total_notes, dtype=np.float64)

    note_row = 0
    for p in parsed:
        if p.n_notes == 0:
            continue
        is_late_t = p.note_is_late
        has_span = p.has_temporal_span
        for m_idx, d in enumerate(p.note_token_counts):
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
        return _SplitRawCSRV2(
            n_patients=n,
            n_symbols=n_symbols,
            all_log_tf=empty_p,
            early_log_tf=empty_p,
            late_log_tf=empty_p,
            note_log_tf=empty_n,
            note_indptr=note_indptr,
            novel_late_log_tf=empty_p,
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

    early_csr = (P_early @ note_counts).tocsr()
    late_csr = (P_late @ note_counts).tocsr()

    # Merge single-visit long-note positional early/late halves when present
    ie_indptr = np.zeros(n + 1, dtype=np.int64)
    ie_indices: list[int] = []
    ie_data: list[float] = []
    il_indptr = np.zeros(n + 1, dtype=np.int64)
    il_indices: list[int] = []
    il_data: list[float] = []
    for i, p in enumerate(parsed):
        if (not p.has_temporal_span) and p.has_long_intra_span:
            for tok, cnt in p.intra_early_token_counts.items():
                j = get_id(tok)
                if j is not None and cnt > 0:
                    ie_indices.append(j)
                    ie_data.append(float(cnt))
            for tok, cnt in p.intra_late_token_counts.items():
                j = get_id(tok)
                if j is not None and cnt > 0:
                    il_indices.append(j)
                    il_data.append(float(cnt))
        ie_indptr[i + 1] = len(ie_indices)
        il_indptr[i + 1] = len(il_indices)
    if ie_data:
        ie_csr = sparse.csr_matrix(
            (np.asarray(ie_data, dtype=np.float64), np.asarray(ie_indices, dtype=np.int64), ie_indptr),
            shape=(n, n_symbols),
            dtype=np.float64,
        )
        early_csr = (early_csr + ie_csr).tocsr()
    if il_data:
        il_csr = sparse.csr_matrix(
            (np.asarray(il_data, dtype=np.float64), np.asarray(il_indices, dtype=np.int64), il_indptr),
            shape=(n, n_symbols),
            dtype=np.float64,
        )
        late_csr = (late_csr + il_csr).tocsr()

    early_csr.sort_indices()
    np.log1p(early_csr.data, out=early_csr.data)

    late_csr.sort_indices()
    np.log1p(late_csr.data, out=late_csr.data)

    # Novel late clauses (copy-forward deduplicated per patient)
    nov_indptr = np.zeros(n + 1, dtype=np.int64)
    nov_indices: list[int] = []
    nov_data: list[float] = []
    for i, p in enumerate(parsed):
        if p.novel_late_token_counts:
            for tok, cnt in p.novel_late_token_counts.items():
                j = get_id(tok)
                if j is not None and cnt > 0:
                    nov_indices.append(j)
                    nov_data.append(float(cnt))
        nov_indptr[i + 1] = len(nov_indices)
    if nov_data:
        novel_csr = sparse.csr_matrix(
            (
                np.asarray(nov_data, dtype=np.float64),
                np.asarray(nov_indices, dtype=np.int64),
                nov_indptr,
            ),
            shape=(n, n_symbols),
            dtype=np.float64,
        )
        novel_csr.sort_indices()
        np.log1p(novel_csr.data, out=novel_csr.data)
    else:
        novel_csr = sparse.csr_matrix((n, n_symbols), dtype=np.float64)

    np.log1p(note_counts.data, out=note_counts.data)

    return _SplitRawCSRV2(
        n_patients=n,
        n_symbols=n_symbols,
        all_log_tf=all_csr,
        early_log_tf=early_csr,
        late_log_tf=late_csr,
        note_log_tf=note_counts,
        note_indptr=note_indptr,
        novel_late_log_tf=novel_csr,
    )


def _slice_split_notes_v2(
    raw_csr: _SplitRawCSRV2,
    patient_idx: np.ndarray | None,
    col_ids: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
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

    note_rows = np.zeros(total_notes, dtype=np.int64)
    pos = 0
    for s, e in zip(starts.tolist(), ends.tolist()):
        c = e - s
        if c > 0:
            note_rows[pos : pos + c] = np.arange(s, e, dtype=np.int64)
            pos += c
    return raw_csr.note_log_tf[note_rows][:, col_ids].tocsr(), local_indptr


def _csr_apply_idf_and_l2(M_log_tf: sparse.csr_matrix, idf: np.ndarray) -> sparse.csr_matrix:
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


def _build_note_recency_pools(
    parsed: Sequence[_ParsedPatientV2],
    note_indptr: np.ndarray,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Build sparse pooling matrices mapping per-note unit TF-IDF -> index-anchored recency."""
    n = len(parsed)
    total_notes = int(note_indptr[-1])
    if n == 0 or total_notes == 0:
        empty = sparse.csr_matrix((n, total_notes), dtype=np.float64)
        return empty, empty

    ws_data = np.zeros(total_notes, dtype=np.float64)
    wl_data = np.zeros(total_notes, dtype=np.float64)
    pos = 0
    for p in parsed:
        m = p.n_notes
        if m > 0:
            ws_data[pos : pos + m] = p.note_rec_weights_short
            wl_data[pos : pos + m] = p.note_rec_weights_long
            pos += m

    cols = np.arange(total_notes, dtype=np.int64)
    P_short = sparse.csr_matrix((ws_data, cols, note_indptr), shape=(n, total_notes), dtype=np.float64)
    P_long = sparse.csr_matrix((wl_data, cols, note_indptr), shape=(n, total_notes), dtype=np.float64)
    return P_short, P_long


def _compute_peak_stats_and_matrix(
    note_tfidf: sparse.csr_matrix,
    note_indptr: np.ndarray,
    M_all: sparse.csr_matrix,
    *,
    col_subset: list[int] | None = None,
    chunk_patients: int = 256,
) -> tuple[np.ndarray, np.ndarray | None]:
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
                    out[p0 + nonempty] = np.maximum.reduceat(dense_n, starts, axis=0)
            out[p0:p1] -= sub_all[p0:p1].toarray()
        return np.var(out, axis=0), np.ascontiguousarray(out, dtype=np.float64)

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


def _rowwise_matmul(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Bit-for-bit row-independent dense projection (zero DGEMM-vs-DGEMV batch drift)."""
    n = int(X.shape[0])
    k = int(W.shape[1])
    if n == 0 or k == 0:
        return np.zeros((n, k), dtype=np.float64)
    out = np.full((n, k), np.nan, dtype=np.float64)
    for i in range(n):
        out[i] = X[i] @ W
    return out


# ---------------------------------------------------------------------------
# Fold-local scalers & order-invariant Jacobi MAR Ridge Imputer for manual
# ---------------------------------------------------------------------------
def _fit_ridge_loo_standardized(
    X_obs: np.ndarray,
    y_obs: np.ndarray,
    *,
    min_loo_r2: float = 0.02,
    min_obs: int = 12,
) -> tuple[float, np.ndarray, float] | None:
    """Exact closed-form LOO-CV ridge regression (100% permutation & sign-flip invariant)."""
    n_j, q = X_obs.shape
    if n_j < min_obs or q == 0:
        return None

    x_mean = np.mean(X_obs, axis=0, dtype=np.float64)
    y_mean = float(np.mean(y_obs, dtype=np.float64))
    Xc = X_obs - x_mean[None, :]
    yc = y_obs - y_mean
    tss = float(np.dot(yc, yc))
    if tss <= 1e-12:
        return None

    inv_n = 1.0 / float(n_j)
    e_null = yc / max(1.0 - inv_n, 1e-6)
    loo_sse_null = float(np.dot(e_null, e_null))
    if loo_sse_null <= 1e-12:
        return None

    if q <= n_j:
        G = Xc.T @ Xc
        G = 0.5 * (G + G.T)
        evals, V = sp_linalg.eigh(G, driver="evr", check_finite=False)
        pos = evals > 1e-12
        if not np.any(pos):
            return None
        s2 = evals[pos]
        s = np.sqrt(s2)
        V_p = V[:, pos]
        U_p = (Xc @ V_p) / s[None, :]
    else:
        K = Xc @ Xc.T
        K = 0.5 * (K + K.T)
        evals, U = sp_linalg.eigh(K, driver="evr", check_finite=False)
        pos = evals > 1e-12
        if not np.any(pos):
            return None
        s2 = evals[pos]
        s = np.sqrt(s2)
        U_p = U[:, pos]
        V_p = (Xc.T @ U_p) / s[None, :]

    u_sq = U_p * U_p
    uty = U_p.T @ yc

    lam_grid = float(n_j) * np.array(
        [1e-4, 1e-3, 1e-2, 5e-2, 0.2, 1.0, 5.0, 25.0, 100.0, 500.0], dtype=np.float64
    )
    best_r2 = -math.inf
    best_lam = float(lam_grid[-1])
    for lam in lam_grid:
        shrink = s2 / (s2 + lam)
        y_hat_c = U_p @ (shrink * uty)
        h_diag = inv_n + (u_sq @ shrink)
        denom = np.maximum(1.0 - h_diag, 1e-6)
        loo_err = (yc - y_hat_c) / denom
        loo_sse = float(np.dot(loo_err, loo_err))
        loo_r2 = 1.0 - loo_sse / loo_sse_null
        if loo_r2 > best_r2:
            best_r2 = loo_r2
            best_lam = float(lam)

    if not math.isfinite(best_r2) or best_r2 <= min_loo_r2:
        return None

    w_factor = (s / (s2 + best_lam)) * uty
    beta = V_p @ w_factor
    b0 = y_mean - float(np.dot(x_mean, beta))
    if not (math.isfinite(b0) and np.all(np.isfinite(beta))):
        return None
    return b0, np.ascontiguousarray(beta, dtype=np.float64), float(best_r2)


class _MultivariateMARManualScaler:
    """Fold-local multivariate MAR ridge imputer + affine-equivariant robust scaler.

    Guarantees:
    1. Exact column-permutation invariance (Jacobi simultaneous updates across columns).
    2. Exact affine equivariance (x -> a*x + b => z -> sign(a)*z) and binary-flip
       equivariance (x -> 1 - x => z -> -z) even WITH correlated MAR missingness!
    3. Exact 0.0 bit-for-bit query-batch independence (row-wise dot products in transform).
    4. Graceful fallback to univariate median/mean for low-sample or uncorrelated columns.
    """

    def __init__(
        self,
        *,
        clip_value: float = 10.0,
        mar_impute: bool = True,
        mar_min_loo_r2: float = 0.02,
        mar_min_obs: int = 12,
        mar_max_iter: int = 3,
        mar_max_predictors: int = 64,
    ) -> None:
        self.clip_value = float(clip_value)
        self.mar_impute = bool(mar_impute)
        self.mar_min_loo_r2 = float(mar_min_loo_r2)
        self.mar_min_obs = int(mar_min_obs)
        self.mar_max_iter = max(1, int(mar_max_iter))
        self.mar_max_predictors = max(2, int(mar_max_predictors))

        self.n_features: int = 0
        self.is_binary: np.ndarray = np.zeros(0, dtype=bool)
        self.is_low_card_ord: np.ndarray = np.zeros(0, dtype=bool)
        self.non_const_obs: np.ndarray = np.zeros(0, dtype=bool)
        self.non_const: np.ndarray = np.zeros(0, dtype=bool)

        # Stage 1 observed-only pre-standardization params
        self._loc1: np.ndarray = np.zeros(0, dtype=np.float64)
        self._scale1: np.ndarray = np.zeros(0, dtype=np.float64)
        self._loc1b: np.ndarray = np.zeros(0, dtype=np.float64)
        self._scale1b: np.ndarray = np.zeros(0, dtype=np.float64)

        # Stage 2 Jacobi MAR ridge models: list over iterations of (W_p_x_p, b0_p, active_p)
        self._jacobi_steps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.mar_imputed_cols: tuple[int, ...] = ()
        self.mar_loo_r2: dict[int, float] = {}

        # Stage 3 post-imputation zero-mean / unit-std standardization params
        self._post_mean: np.ndarray = np.zeros(0, dtype=np.float64)
        self._post_std: np.ndarray = np.zeros(0, dtype=np.float64)

        # Missingness indicators
        self._miss_cols: np.ndarray = np.zeros(0, dtype=np.int64)
        self._miss_mean: np.ndarray = np.zeros(0, dtype=np.float64)
        self._miss_std: np.ndarray = np.zeros(0, dtype=np.float64)

    def _prestandardize_apply(self, X: np.ndarray, is_bad: np.ndarray) -> np.ndarray:
        n, p = X.shape
        Z0 = np.zeros((n, p), dtype=np.float64)
        c = self.clip_value
        for j in range(p):
            if not self.non_const_obs[j]:
                continue
            obs = ~is_bad[:, j]
            if not np.any(obs):
                continue
            u = np.clip((X[obs, j] - self._loc1[j]) / self._scale1[j], -c, c)
            Z0[obs, j] = np.clip((u - self._loc1b[j]) / self._scale1b[j], -c, c)
        return Z0

    def _apply_jacobi_steps(self, Z0: np.ndarray, is_bad: np.ndarray) -> np.ndarray:
        if not self._jacobi_steps or not np.any(is_bad):
            return Z0
        c = self.clip_value
        Z_cur = Z0.copy()
        for W_t, b0_t, active_t in self._jacobi_steps:
            # Row-wise product guarantees exact 0.0 bit-for-bit query-batch independence
            pred = _rowwise_matmul(Z_cur, W_t) + b0_t[None, :]
            pred = np.clip(pred, -c, c)
            mask = is_bad & active_t[None, :]
            Z_cur = np.where(mask, pred, Z0)
        return Z_cur

    def fit_transform(
        self,
        X: np.ndarray,
        *,
        add_missing_indicators: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        n, p = X.shape
        self.n_features = p
        self._jacobi_steps = []
        self.mar_imputed_cols = ()
        self.mar_loo_r2 = {}

        if p == 0:
            self.is_binary = np.zeros(0, dtype=bool)
            self.is_low_card_ord = np.zeros(0, dtype=bool)
            self.non_const_obs = np.zeros(0, dtype=bool)
            self.non_const = np.zeros(0, dtype=bool)
            self._miss_cols = np.zeros(0, dtype=np.int64)
            return np.zeros((n, 0), dtype=np.float64), np.zeros(0, dtype=np.int64)

        is_bad = ~np.isfinite(X)
        is_binary = np.zeros(p, dtype=bool)
        is_low_card = np.zeros(p, dtype=bool)
        non_const_obs = np.zeros(p, dtype=bool)
        loc1 = np.zeros(p, dtype=np.float64)
        scale1 = np.ones(p, dtype=np.float64)
        loc1b = np.zeros(p, dtype=np.float64)
        scale1b = np.ones(p, dtype=np.float64)
        c = self.clip_value

        # Stage 1: observed-only affine-equivariant pre-standardization
        for j in range(p):
            bad_j = is_bad[:, j]
            valid = X[~bad_j, j] if np.any(bad_j) else X[:, j]
            if valid.size == 0:
                is_binary[j] = True
                continue
            v_min = float(np.min(valid))
            v_max = float(np.max(valid))
            if v_min == v_max:
                is_binary[j] = True
                loc1[j] = v_min
                continue

            is_bin = bool(np.all((valid == v_min) | (valid == v_max)))
            is_binary[j] = is_bin
            if not is_bin:
                # Detect low-cardinality integer/ordinal columns (metadata hint only)
                if np.all(np.abs(valid - np.round(valid)) < 1e-9):
                    n_uniq = int(np.unique(np.round(valid)).size)
                    if 3 <= n_uniq <= 8:
                        is_low_card[j] = True

            sd = float(np.std(valid))
            if sd <= 1e-12:
                loc1[j] = float(np.mean(valid))
                continue

            non_const_obs[j] = True
            if is_bin:
                loc1[j] = float(np.mean(valid))
                scale1[j] = sd
                loc1b[j] = 0.0
                scale1b[j] = 1.0
            else:
                med = float(np.median(valid))
                q25, q75 = np.percentile(valid, [25.0, 75.0])
                iqr_sd = float(q75 - q25) / _IQR_TO_SD
                sc = iqr_sd if iqr_sd > 1e-8 else sd
                loc1[j] = med
                scale1[j] = sc
                u = np.clip((valid - med) / sc, -c, c)
                u_mean = float(np.mean(u))
                u_sd = float(np.std(u))
                if u_sd <= 1e-12:
                    non_const_obs[j] = False
                else:
                    loc1b[j] = u_mean
                    scale1b[j] = u_sd

        self.is_binary = is_binary
        self.is_low_card_ord = is_low_card
        self.non_const_obs = non_const_obs
        self._loc1 = loc1
        self._scale1 = scale1
        self._loc1b = loc1b
        self._scale1b = scale1b

        Z0 = self._prestandardize_apply(X, is_bad)

        # Stage 2: order-invariant Jacobi multivariate MAR ridge imputation
        nonconst_cols = np.where(non_const_obs)[0]
        n_miss_per_col = np.sum(is_bad, axis=0)
        cols_with_miss = [
            int(j)
            for j in nonconst_cols.tolist()
            if 0 < int(n_miss_per_col[j]) < n
        ]

        Z_imp = Z0.copy()
        if (
            self.mar_impute
            and nonconst_cols.size >= 2
            and len(cols_with_miss) > 0
            and n >= self.mar_min_obs
        ):
            # If only 1 column has missingness, all predictors are fully observed -> 1 iter is exact!
            n_iter = 1 if len(cols_with_miss) == 1 else (
                self.mar_max_iter if len(cols_with_miss) <= 32 else min(2, self.mar_max_iter)
            )
            last_r2: dict[int, float] = {}
            for _ in range(n_iter):
                W_t = np.zeros((p, p), dtype=np.float64)
                b0_t = np.zeros(p, dtype=np.float64)
                active_t = np.zeros(p, dtype=bool)
                iter_r2: dict[int, float] = {}

                for j in cols_with_miss:
                    obs_rows = ~is_bad[:, j]
                    n_j = int(np.sum(obs_rows))
                    if n_j < self.mar_min_obs:
                        continue
                    pred_cols = nonconst_cols[nonconst_cols != j]
                    if pred_cols.size == 0:
                        continue

                    X_oj = Z_imp[obs_rows][:, pred_cols]
                    y_oj = Z0[obs_rows, j]

                    # Symmetric tie-preserving predictor cap only when p is very wide
                    if pred_cols.size > self.mar_max_predictors:
                        yc_s = y_oj - float(np.mean(y_oj))
                        Xc_s = X_oj - np.mean(X_oj, axis=0, keepdims=True)
                        yn = float(np.linalg.norm(yc_s))
                        xn = np.linalg.norm(Xc_s, axis=0)
                        if yn > 1e-12:
                            abs_r = np.abs(Xc_s.T @ yc_s) / np.maximum(xn * yn, 1e-12)
                            k_cap = min(self.mar_max_predictors, int(pred_cols.size))
                            thresh = float(np.partition(abs_r, -k_cap)[-k_cap])
                            sel = abs_r >= (thresh - 1e-12)
                            pred_cols = pred_cols[sel]
                            X_oj = X_oj[:, sel]

                    res = _fit_ridge_loo_standardized(
                        X_oj,
                        y_oj,
                        min_loo_r2=self.mar_min_loo_r2,
                        min_obs=self.mar_min_obs,
                    )
                    if res is not None:
                        b0_j, beta_j, r2_j = res
                        W_t[pred_cols, j] = beta_j
                        b0_t[j] = b0_j
                        active_t[j] = True
                        iter_r2[j] = r2_j

                if not np.any(active_t):
                    break

                self._jacobi_steps.append((W_t, b0_t, active_t))
                pred_all = np.clip(_rowwise_matmul(Z_imp, W_t) + b0_t[None, :], -c, c)
                Z_imp = np.where(is_bad & active_t[None, :], pred_all, Z0)
                last_r2 = iter_r2

            self.mar_loo_r2 = last_r2
            self.mar_imputed_cols = tuple(sorted(last_r2.keys()))

        # Stage 3: post-imputation exact zero-mean / unit-std standardization
        post_mean = np.zeros(p, dtype=np.float64)
        post_std = np.ones(p, dtype=np.float64)
        non_const = np.zeros(p, dtype=bool)
        Z_final = np.zeros((n, p), dtype=np.float64)

        for j in range(p):
            if not non_const_obs[j]:
                continue
            col = Z_imp[:, j]
            sd = float(np.std(col))
            if sd <= 1e-12:
                continue
            mu = float(np.mean(col))
            post_mean[j] = mu
            post_std[j] = sd
            non_const[j] = True
            Z_final[:, j] = np.clip((col - mu) / sd, -c, c)

        self._post_mean = post_mean
        self._post_std = post_std
        self.non_const = non_const

        Z_out = Z_final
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
        Z0 = self._prestandardize_apply(X, is_bad)
        Z_imp = self._apply_jacobi_steps(Z0, is_bad)

        c = self.clip_value
        Z_final = np.clip((Z_imp - self._post_mean[None, :]) / self._post_std[None, :], -c, c)
        if not np.all(self.non_const):
            Z_final[:, ~self.non_const] = 0.0

        Z_out = Z_final
        if self._miss_cols.size > 0:
            M = is_bad[:, self._miss_cols].astype(np.float64)
            M_z = np.clip((M - self._miss_mean[None, :]) / self._miss_std[None, :], -c, c)
            Z_out = np.hstack([Z_out, M_z])
        return np.ascontiguousarray(Z_out, dtype=np.float64)

    def export_fitted_state(self) -> dict[str, Any]:
        return {
            "clip_value": float(self.clip_value),
            "mar_impute": bool(self.mar_impute),
            "mar_min_loo_r2": float(self.mar_min_loo_r2),
            "mar_min_obs": int(self.mar_min_obs),
            "mar_max_iter": int(self.mar_max_iter),
            "mar_max_predictors": int(self.mar_max_predictors),
            "n_features": int(self.n_features),
            "is_binary": self.is_binary.copy(),
            "is_low_card_ord": self.is_low_card_ord.copy(),
            "non_const_obs": self.non_const_obs.copy(),
            "non_const": self.non_const.copy(),
            "loc1": self._loc1.copy(),
            "scale1": self._scale1.copy(),
            "loc1b": self._loc1b.copy(),
            "scale1b": self._scale1b.copy(),
            "jacobi_steps": [
                (W_t.copy(), b0_t.copy(), active_t.copy()) for W_t, b0_t, active_t in self._jacobi_steps
            ],
            "mar_imputed_cols": list(self.mar_imputed_cols),
            "mar_loo_r2": {str(k): float(v) for k, v in self.mar_loo_r2.items()},
            "post_mean": self._post_mean.copy(),
            "post_std": self._post_std.copy(),
            "miss_cols": self._miss_cols.copy(),
            "miss_mean": self._miss_mean.copy(),
            "miss_std": self._miss_std.copy(),
        }

    @classmethod
    def from_fitted_state(cls, state: Mapping[str, Any]) -> _MultivariateMARManualScaler:
        obj = cls(
            clip_value=float(state["clip_value"]),
            mar_impute=bool(state["mar_impute"]),
            mar_min_loo_r2=float(state["mar_min_loo_r2"]),
            mar_min_obs=int(state["mar_min_obs"]),
            mar_max_iter=int(state["mar_max_iter"]),
            mar_max_predictors=int(state["mar_max_predictors"]),
        )
        obj.n_features = int(state["n_features"])
        obj.is_binary = np.ascontiguousarray(state["is_binary"], dtype=bool)
        obj.is_low_card_ord = np.ascontiguousarray(state["is_low_card_ord"], dtype=bool)
        obj.non_const_obs = np.ascontiguousarray(state["non_const_obs"], dtype=bool)
        obj.non_const = np.ascontiguousarray(state["non_const"], dtype=bool)
        obj._loc1 = np.ascontiguousarray(state["loc1"], dtype=np.float64)
        obj._scale1 = np.ascontiguousarray(state["scale1"], dtype=np.float64)
        obj._loc1b = np.ascontiguousarray(state["loc1b"], dtype=np.float64)
        obj._scale1b = np.ascontiguousarray(state["scale1b"], dtype=np.float64)
        obj._jacobi_steps = [
            (
                np.ascontiguousarray(W_t, dtype=np.float64),
                np.ascontiguousarray(b0_t, dtype=np.float64),
                np.ascontiguousarray(active_t, dtype=bool),
            )
            for W_t, b0_t, active_t in state["jacobi_steps"]
        ]
        obj.mar_imputed_cols = tuple(int(c) for c in state["mar_imputed_cols"])
        obj.mar_loo_r2 = {int(k): float(v) for k, v in state["mar_loo_r2"].items()}
        obj._post_mean = np.ascontiguousarray(state["post_mean"], dtype=np.float64)
        obj._post_std = np.ascontiguousarray(state["post_std"], dtype=np.float64)
        obj._miss_cols = np.ascontiguousarray(state["miss_cols"], dtype=np.int64)
        obj._miss_mean = np.ascontiguousarray(state["miss_mean"], dtype=np.float64)
        obj._miss_std = np.ascontiguousarray(state["miss_std"], dtype=np.float64)
        return obj


class _AffineRobustScalerV2:
    """Fold-local robust scaler supporting upper-bound imputation for ``days_since_last`` cols."""

    def __init__(self, clip_value: float = 10.0) -> None:
        self.clip_value = float(clip_value)
        self.n_features: int = 0
        self.fill_values: np.ndarray = np.zeros(0, dtype=np.float64)
        self.is_binary: np.ndarray = np.zeros(0, dtype=bool)
        self.loc1: np.ndarray = np.zeros(0, dtype=np.float64)
        self.scale1: np.ndarray = np.zeros(0, dtype=np.float64)
        self.loc2: np.ndarray = np.zeros(0, dtype=np.float64)
        self.scale2: np.ndarray = np.zeros(0, dtype=np.float64)
        self.non_const: np.ndarray = np.zeros(0, dtype=bool)
        self.keep_mask: np.ndarray = np.zeros(0, dtype=bool)

    def fit_transform(
        self,
        X: np.ndarray,
        *,
        drop_constant: bool = True,
        upper_impute_cols: set[int] | None = None,
    ) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n, p = X.shape
        self.n_features = p
        if p == 0:
            self.non_const = np.zeros(0, dtype=bool)
            self.keep_mask = np.zeros(0, dtype=bool)
            return np.zeros((n, 0), dtype=np.float64)

        upper_set = upper_impute_cols or set()
        is_bad = ~np.isfinite(X)
        fills = np.zeros(p, dtype=np.float64)
        is_binary = np.zeros(p, dtype=bool)

        for j in range(p):
            col_j = X[:, j]
            bad_j = is_bad[:, j]
            valid = col_j[~bad_j] if np.any(bad_j) else col_j
            if valid.size == 0:
                fills[j] = 0.0
                is_binary[j] = True
            else:
                if j in upper_set:
                    # Unmeasured lag sits strictly beyond the longest observed lag
                    fills[j] = float(np.max(valid)) + math.log(2.0)
                else:
                    fills[j] = float(np.median(valid))
                v_min = float(np.min(valid))
                v_max = float(np.max(valid))
                if v_min == v_max:
                    is_binary[j] = True
                else:
                    is_binary[j] = bool(np.all((valid == v_min) | (valid == v_max)))

        X_imp = np.where(is_bad, fills[None, :], X)
        loc1 = np.zeros(p, dtype=np.float64)
        scale1 = np.ones(p, dtype=np.float64)
        loc2 = np.zeros(p, dtype=np.float64)
        scale2 = np.ones(p, dtype=np.float64)
        non_const = np.zeros(p, dtype=bool)
        Z = np.zeros((n, p), dtype=np.float64)
        c = self.clip_value

        for j in range(p):
            col = X_imp[:, j]
            sd = float(np.std(col))
            if sd <= 1e-12:
                loc1[j] = float(np.mean(col))
                Z[:, j] = 0.0
                continue
            non_const[j] = True
            if is_binary[j] and j not in upper_set:
                mu = float(np.mean(col))
                loc1[j] = mu
                scale1[j] = sd
                Z[:, j] = np.clip((col - mu) / sd, -c, c)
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
                    non_const[j] = False
                    Z[:, j] = 0.0
                    continue
                loc2[j] = u_mean
                scale2[j] = u_sd
                Z[:, j] = np.clip((u - u_mean) / u_sd, -c, c)

        self.fill_values = fills
        self.is_binary = is_binary
        self.loc1 = loc1
        self.scale1 = scale1
        self.loc2 = loc2
        self.scale2 = scale2
        self.non_const = non_const
        self.keep_mask = non_const if drop_constant else np.ones(p, dtype=bool)
        return np.ascontiguousarray(Z[:, self.keep_mask], dtype=np.float64)

    def transform_full(self, X: np.ndarray) -> np.ndarray:
        """Transform all raw columns (keeping column indices aligned before keep_mask)."""
        X = np.asarray(X, dtype=np.float64)
        n, p = X.shape
        if p != self.n_features:
            raise ValueError(f"Expected {self.n_features} columns, got {p}")
        if p == 0:
            return np.zeros((n, 0), dtype=np.float64)
        is_bad = ~np.isfinite(X)
        X_imp = np.where(is_bad, self.fill_values[None, :], X)
        c = self.clip_value
        u = np.clip((X_imp - self.loc1[None, :]) / self.scale1[None, :], -c, c)
        Z = np.clip((u - self.loc2[None, :]) / self.scale2[None, :], -c, c)
        if not np.all(self.non_const):
            Z[:, ~self.non_const] = 0.0
        return np.ascontiguousarray(Z, dtype=np.float64)

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = self.transform_full(X)
        if Z.shape[1] == 0:
            return Z
        return np.ascontiguousarray(Z[:, self.keep_mask], dtype=np.float64)

    def export_fitted_state(self) -> dict[str, Any]:
        return {
            "clip_value": float(self.clip_value),
            "n_features": int(self.n_features),
            "fill_values": self.fill_values.copy(),
            "is_binary": self.is_binary.copy(),
            "loc1": self.loc1.copy(),
            "scale1": self.scale1.copy(),
            "loc2": self.loc2.copy(),
            "scale2": self.scale2.copy(),
            "non_const": self.non_const.copy(),
            "keep_mask": self.keep_mask.copy(),
        }

    @classmethod
    def from_fitted_state(cls, state: Mapping[str, Any]) -> _AffineRobustScalerV2:
        obj = cls(clip_value=float(state["clip_value"]))
        obj.n_features = int(state["n_features"])
        obj.fill_values = np.ascontiguousarray(state["fill_values"], dtype=np.float64)
        obj.is_binary = np.ascontiguousarray(state["is_binary"], dtype=bool)
        obj.loc1 = np.ascontiguousarray(state["loc1"], dtype=np.float64)
        obj.scale1 = np.ascontiguousarray(state["scale1"], dtype=np.float64)
        obj.loc2 = np.ascontiguousarray(state["loc2"], dtype=np.float64)
        obj.scale2 = np.ascontiguousarray(state["scale2"], dtype=np.float64)
        obj.non_const = np.ascontiguousarray(state["non_const"], dtype=bool)
        obj.keep_mask = np.ascontiguousarray(state["keep_mask"], dtype=bool)
        return obj


# ---------------------------------------------------------------------------
# Deterministic SVD & standardization helpers
# ---------------------------------------------------------------------------
def _fit_deterministic_centered_svd_sparse(
    M: sparse.csr_matrix, n_components: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
            G = 0.5 * (G + G.T)
            evals, evecs = sp_linalg.eigh(
                G, subset_by_index=(v - k_max, v - 1), driver="evr", check_finite=False
            )
            order = np.argsort(evals)[::-1]
            order = order[evals[order] > 1e-10]
            if order.size == 0:
                return mu, np.zeros((v, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)
            proj = np.ascontiguousarray(evecs[:, order], dtype=np.float64)
        else:
            K = Mc @ Mc.T
            K = 0.5 * (K + K.T)
            evals, U = sp_linalg.eigh(
                K, subset_by_index=(n - k_max, n - 1), driver="evr", check_finite=False
            )
            order = np.argsort(evals)[::-1]
            order = order[evals[order] > 1e-10]
            if order.size == 0:
                return mu, np.zeros((v, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)
            svals = np.sqrt(evals[order])
            proj = (Mc.T @ U[:, order]) / svals[None, :]
            proj = np.divide(proj, np.maximum(np.linalg.norm(proj, axis=0)[None, :], 1e-12))
            proj = np.ascontiguousarray(proj, dtype=np.float64)
    else:
        mu = np.asarray(M.mean(axis=0), dtype=np.float64).ravel()
        if v <= n:
            G = (M.T @ M).toarray()
            G -= float(n) * np.outer(mu, mu)
            G = 0.5 * (G + G.T)
            evals, evecs = sp_linalg.eigh(
                G, subset_by_index=(v - k_max, v - 1), driver="evr", check_finite=False
            )
            order = np.argsort(evals)[::-1]
            order = order[evals[order] > 1e-10]
            if order.size == 0:
                return mu, np.zeros((v, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)
            proj = np.ascontiguousarray(evecs[:, order], dtype=np.float64)
        else:
            K = (M @ M.T).toarray()
            m_mu = np.asarray(M @ mu, dtype=np.float64).ravel()
            K -= m_mu[:, None]
            K -= m_mu[None, :]
            K += float(np.dot(mu, mu))
            K = 0.5 * (K + K.T)
            evals, U = sp_linalg.eigh(
                K, subset_by_index=(n - k_max, n - 1), driver="evr", check_finite=False
            )
            order = np.argsort(evals)[::-1]
            order = order[evals[order] > 1e-10]
            if order.size == 0:
                return mu, np.zeros((v, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)
            svals = np.sqrt(evals[order])
            U_k = U[:, order]
            mtu = np.asarray(M.T @ U_k, dtype=np.float64)
            proj = (mtu - np.outer(mu, np.sum(U_k, axis=0))) / svals[None, :]
            proj = np.divide(proj, np.maximum(np.linalg.norm(proj, axis=0)[None, :], 1e-12))
            proj = np.ascontiguousarray(proj, dtype=np.float64)

    for j in range(proj.shape[1]):
        idx = int(np.argmax(np.abs(proj[:, j])))
        if proj[idx, j] < 0.0:
            proj[:, j] *= -1.0

    offset = mu @ proj
    scores = np.asarray(M @ proj, dtype=np.float64) - offset[None, :]
    return mu, proj, np.ascontiguousarray(scores, dtype=np.float64)


def _transform_centered_svd_sparse(
    M: sparse.csr_matrix, mu: np.ndarray, proj: np.ndarray
) -> np.ndarray:
    if proj.shape[1] == 0:
        return np.zeros((M.shape[0], 0), dtype=np.float64)
    offset = mu @ proj
    return np.ascontiguousarray(
        np.asarray(M @ proj, dtype=np.float64) - offset[None, :], dtype=np.float64
    )


def _fit_deterministic_centered_svd_dense(
    X: np.ndarray,
    valid_mask: np.ndarray,
    n_components: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, d = X.shape
    if n == 0 or d == 0 or n_components <= 0:
        return (
            np.zeros(d, dtype=np.float64),
            np.zeros((d, 0), dtype=np.float64),
            np.zeros((n, 0), dtype=np.float64),
        )
    valid_idx = np.where(valid_mask)[0]
    n_valid = int(valid_idx.size)
    if n_valid < 2:
        return (
            np.zeros(d, dtype=np.float64),
            np.zeros((d, 0), dtype=np.float64),
            np.zeros((n, 0), dtype=np.float64),
        )

    mu = np.mean(X[valid_idx], axis=0, dtype=np.float64)
    Xc = np.zeros((n, d), dtype=np.float64)
    Xc[valid_idx] = X[valid_idx] - mu[None, :]
    k_max = min(int(n_components), n_valid - 1, d)
    if k_max <= 0:
        return mu, np.zeros((d, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)

    Xc_val = Xc[valid_idx]
    if d <= n_valid:
        G = Xc_val.T @ Xc_val
        G = 0.5 * (G + G.T)
        evals, evecs = sp_linalg.eigh(
            G, subset_by_index=(d - k_max, d - 1), driver="evr", check_finite=False
        )
        order = np.argsort(evals)[::-1]
        order = order[evals[order] > 1e-10]
        if order.size == 0:
            return mu, np.zeros((d, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)
        proj = np.ascontiguousarray(evecs[:, order], dtype=np.float64)
    else:
        K = Xc_val @ Xc_val.T
        K = 0.5 * (K + K.T)
        evals, U = sp_linalg.eigh(
            K, subset_by_index=(n_valid - k_max, n_valid - 1), driver="evr", check_finite=False
        )
        order = np.argsort(evals)[::-1]
        order = order[evals[order] > 1e-10]
        if order.size == 0:
            return mu, np.zeros((d, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)
        svals = np.sqrt(evals[order])
        proj = (Xc_val.T @ U[:, order]) / svals[None, :]
        proj = np.divide(proj, np.maximum(np.linalg.norm(proj, axis=0)[None, :], 1e-12))
        proj = np.ascontiguousarray(proj, dtype=np.float64)

    for j in range(proj.shape[1]):
        idx = int(np.argmax(np.abs(proj[:, j])))
        if proj[idx, j] < 0.0:
            proj[:, j] *= -1.0

    scores = _rowwise_matmul(Xc, proj)
    return mu, proj, np.ascontiguousarray(scores, dtype=np.float64)


def _transform_centered_svd_dense(
    X: np.ndarray, valid_mask: np.ndarray, mu: np.ndarray, proj: np.ndarray
) -> np.ndarray:
    n = int(X.shape[0])
    k = int(proj.shape[1])
    if n == 0 or k == 0:
        return np.zeros((n, k), dtype=np.float64)
    Xc = np.zeros_like(X, dtype=np.float64)
    if np.any(valid_mask):
        Xc[valid_mask] = X[valid_mask] - mu[None, :]
    return np.ascontiguousarray(_rowwise_matmul(Xc, proj), dtype=np.float64)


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
        return (
            np.zeros((n, 0), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.ones(0, dtype=np.float64),
        )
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
    n, p = X.shape
    if p == 0 or n == 0:
        return np.zeros((n, p), dtype=np.float64), np.zeros(p, dtype=np.float64), 1.0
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
    if X.shape[1] == 0 or X.shape[0] == 0:
        return np.zeros((X.shape[0], X.shape[1]), dtype=np.float64)
    if rms <= 1e-12:
        return np.zeros((X.shape[0], X.shape[1]), dtype=np.float64)
    return np.ascontiguousarray(
        np.clip((X - mean[None, :]) / rms, -clip_value, clip_value),
        dtype=np.float64,
    )


def _deduplicate_prefix_cols(
    X: np.ndarray, col_indices: list[int], col_names: list[str], *, corr_thresh: float = 0.999
) -> tuple[list[int], list[str]]:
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
    if exact_pos:
        dots = np.abs(unit[:, exact_pos].T @ unit[:, pfx_pos])
        max_exact_dot = np.max(dots, axis=0)
        rem_pfx = [p for p, d in zip(pfx_pos, max_exact_dot.tolist()) if d < corr_thresh]
    else:
        rem_pfx = list(pfx_pos)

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


# ---------------------------------------------------------------------------
# Pluggable frozen neural clinical note embedding support
# ---------------------------------------------------------------------------
def _is_full_embedder_provider(obj: Any) -> bool:
    """Detect FrozenClinicalNoteEmbedder (or any duck-typed full block provider)."""
    return (
        hasattr(obj, "fit_transform")
        and hasattr(obj, "transform")
        and hasattr(obj, "embed_histories")
        and hasattr(obj, "clone")
    )


class _LightweightNoteEmbedAdapter:
    """Fold-local index-anchored SVD compressor for simple duck-typed note encoders.

    Supports any object exposing ``encode_texts(texts)``, ``encode(texts)``, or a plain
    callable ``fn(texts) -> np.ndarray`` (shape ``(m, D)``), guaranteeing exact ``0.0``
    query/val leakage and exact ``0.0`` cache equivalence on CPU.
    """

    def __init__(
        self,
        encoder: Any,
        *,
        recency_taus: tuple[float, float] = _DEFAULT_RECENCY_TAUS,
        sem_mean_dim: int = 24,
        sem_rec_dim: int = 12,
        drift_svd_dim: int = 16,
        clip_value: float = 10.0,
    ) -> None:
        self._encoder = encoder
        self.recency_taus = recency_taus
        self.sem_mean_dim = max(0, int(sem_mean_dim))
        self.sem_rec_dim = max(0, int(sem_rec_dim))
        self.drift_svd_dim = max(0, int(drift_svd_dim))
        self.clip_value = float(clip_value)

        self._fitted: bool = False
        self._active: bool = False
        self._has_recency: bool = False
        self._has_temporal: bool = False
        self._has_multi: bool = False
        self._embed_dim: int = 0

        self._mean_mu = np.zeros(0, dtype=np.float64)
        self._mean_proj = np.zeros((0, 0), dtype=np.float64)
        self._mean_s_mu = np.zeros(0, dtype=np.float64)
        self._mean_s_rms = 1.0

        self._rec30_mu = np.zeros(0, dtype=np.float64)
        self._rec30_proj = np.zeros((0, 0), dtype=np.float64)
        self._rec30_s_mu = np.zeros(0, dtype=np.float64)
        self._rec30_s_rms = 1.0

        self._rec180_mu = np.zeros(0, dtype=np.float64)
        self._rec180_proj = np.zeros((0, 0), dtype=np.float64)
        self._rec180_s_mu = np.zeros(0, dtype=np.float64)
        self._rec180_s_rms = 1.0

        self._drift_mu = np.zeros(0, dtype=np.float64)
        self._drift_proj = np.zeros((0, 0), dtype=np.float64)
        self._drift_s_mu = np.zeros(0, dtype=np.float64)
        self._drift_s_rms = 1.0

        self._traj_scaler = _AffineRobustScalerV2(clip_value=self.clip_value)
        self.sem_feat_names: list[str] = []
        self.drift_feat_names: list[str] = []

    def _call_encoder(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        if hasattr(self._encoder, "encode_texts"):
            res = self._encoder.encode_texts(texts)
        elif hasattr(self._encoder, "encode"):
            res = self._encoder.encode(texts)
        elif callable(self._encoder):
            res = self._encoder(texts)
        else:
            raise TypeError(
                "note_embedder must implement FrozenClinicalNoteEmbedder protocol, "
                "encode_texts(texts), encode(texts), or be callable"
            )
        if isinstance(res, tuple) and len(res) == 2:
            raw_e, raw_n = res
            arr = np.asarray(raw_e, dtype=np.float64)
            norms = np.asarray(raw_n, dtype=np.float64).reshape(-1)
        else:
            arr = np.asarray(res, dtype=np.float64)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            norms = np.linalg.norm(arr, axis=1)
        if arr.ndim != 2 or arr.shape[0] != len(texts):
            raise ValueError(
                f"note_embedder returned shape {arr.shape}, expected ({len(texts)}, D)"
            )
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        e_norms = np.linalg.norm(arr, axis=1, keepdims=True)
        unit = np.divide(arr, np.maximum(e_norms, 1e-12))
        return np.ascontiguousarray(unit, dtype=np.float64), np.ascontiguousarray(norms, dtype=np.float64)

    def embed_histories(self, histories: Sequence[Any] | None, n_fallback: int = 0) -> _LightweightEmbedBatch:
        n_sc = len(_EMBED_TRAJ_SCALAR_NAMES)
        if histories is None:
            return _LightweightEmbedBatch(
                mean_embeds=np.zeros((n_fallback, 0), dtype=np.float64),
                rec30_embeds=np.zeros((n_fallback, 0), dtype=np.float64),
                rec180_embeds=np.zeros((n_fallback, 0), dtype=np.float64),
                drift_embeds=np.zeros((n_fallback, 0), dtype=np.float64),
                traj_scalars=np.zeros((n_fallback, n_sc), dtype=np.float64),
                has_notes=np.zeros(n_fallback, dtype=bool),
                has_multi_notes=np.zeros(n_fallback, dtype=bool),
                has_temporal_span=np.zeros(n_fallback, dtype=bool),
            )

        n = len(histories)
        per_pat: list[list[tuple[float, str, str]]] = []
        unique_set: set[str] = set()
        for h in histories:
            raw_notes = getattr(h, "notes", ()) or ()
            valid: list[tuple[float, str, str]] = []
            for nt in raw_notes:
                day_f = float(getattr(nt, "day", math.nan))
                if math.isfinite(day_f) and day_f <= 0.0:
                    valid.append((day_f, str(getattr(nt, "note_type", "")), str(getattr(nt, "text", ""))))
            valid.sort(key=lambda item: (item[0], item[1], item[2]))
            per_pat.append(valid)
            for _, _, txt in valid:
                unique_set.add(txt)

        if not unique_set:
            return _LightweightEmbedBatch(
                mean_embeds=np.zeros((n, 0), dtype=np.float64),
                rec30_embeds=np.zeros((n, 0), dtype=np.float64),
                rec180_embeds=np.zeros((n, 0), dtype=np.float64),
                drift_embeds=np.zeros((n, 0), dtype=np.float64),
                traj_scalars=np.zeros((n, n_sc), dtype=np.float64),
                has_notes=np.zeros(n, dtype=bool),
                has_multi_notes=np.zeros(n, dtype=bool),
                has_temporal_span=np.zeros(n, dtype=bool),
            )

        # Deterministic sort independent of input patient order
        unique_texts = sorted(unique_set, key=lambda s: (len(s), hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()))
        text_to_uid = {t: i for i, t in enumerate(unique_texts)}
        uniq_embs, uniq_norms = self._call_encoder(unique_texts)
        d = int(uniq_embs.shape[1])

        mean_e = np.zeros((n, d), dtype=np.float64)
        rec30_e = np.zeros((n, d), dtype=np.float64)
        rec180_e = np.zeros((n, d), dtype=np.float64)
        drift_e = np.zeros((n, d), dtype=np.float64)
        traj_sc = np.zeros((n, n_sc), dtype=np.float64)
        has_notes = np.zeros(n, dtype=bool)
        has_multi = np.zeros(n, dtype=bool)
        has_span = np.zeros(n, dtype=bool)

        inv_s = 1.0 / max(float(self.recency_taus[0]), 1.0)
        inv_l = 1.0 / max(float(self.recency_taus[1]), 1.0)

        for i, valid in enumerate(per_pat):
            m = len(valid)
            if m == 0:
                continue
            has_notes[i] = True
            uids = [text_to_uid[item[2]] for item in valid]
            days = np.array([item[0] for item in valid], dtype=np.float64)
            E = uniq_embs[uids]
            N = uniq_norms[uids]

            me = np.mean(E, axis=0, dtype=np.float64)
            me_n = float(np.linalg.norm(me))
            if me_n > 1e-12:
                me = me / me_n
            mean_e[i] = me

            max_d = float(days[-1])
            min_d = float(days[0])

            # Index-anchored exponential decay (day = 0.0)
            ws = np.exp(np.maximum((days - max_d) * inv_s, -50.0))
            ws /= max(float(np.sum(ws)), 1e-12)
            r30_dir = ws @ E
            r30_n = float(np.linalg.norm(r30_dir))
            r30_unit = r30_dir / r30_n if r30_n > 1e-12 else r30_dir
            rec30_e[i] = math.exp(max(max_d * inv_s, -50.0)) * r30_unit

            wl = np.exp(np.maximum((days - max_d) * inv_l, -50.0))
            wl /= max(float(np.sum(wl)), 1e-12)
            r180_dir = wl @ E
            r180_n = float(np.linalg.norm(r180_dir))
            r180_unit = r180_dir / r180_n if r180_n > 1e-12 else r180_dir
            rec180_e[i] = math.exp(max(max_d * inv_l, -50.0)) * r180_unit

            rec_vs_mean = float(max(0.0, min(2.0, 1.0 - float(np.dot(r30_unit, me)))))

            if m >= 2:
                has_multi[i] = True
                consec_dist = np.clip(1.0 - np.sum(E[1:] * E[:-1], axis=1), 0.0, 2.0)
                mean_c = float(np.mean(consec_dist))
                max_c = float(np.max(consec_dist))
                last_c = float(consec_dist[-1])
                norm_v = float(np.std(N))
                disp_m = float(np.mean(np.clip(1.0 - (E @ me), 0.0, 2.0)))
                dist_b = np.clip(1.0 - (E[1:] @ E[0]), 0.0, 2.0)
                max_b = float(np.max(dist_b))
                last_b = float(dist_b[-1])
            else:
                mean_c = max_c = last_c = norm_v = disp_m = max_b = last_b = 0.0

            if (max_d - min_d) > 1e-9:
                has_span[i] = True
                t_mid = 0.5 * (min_d + max_d)
                late_mask = days > t_mid
                e_early = np.mean(E[~late_mask], axis=0, dtype=np.float64)
                e_late = np.mean(E[late_mask], axis=0, dtype=np.float64)
                en = float(np.linalg.norm(e_early))
                ln = float(np.linalg.norm(e_late))
                if en > 1e-12:
                    e_early /= en
                if ln > 1e-12:
                    e_late /= ln
                drift_e[i] = e_late - e_early
                le_dist = float(max(0.0, min(2.0, 1.0 - float(np.dot(e_late, e_early)))))
            else:
                le_dist = 0.0

            traj_sc[i] = (
                mean_c,
                max_c,
                last_c,
                norm_v,
                disp_m,
                max_b,
                last_b,
                le_dist,
                rec_vs_mean,
            )

        return _LightweightEmbedBatch(
            mean_embeds=np.ascontiguousarray(mean_e, dtype=np.float64),
            rec30_embeds=np.ascontiguousarray(rec30_e, dtype=np.float64),
            rec180_embeds=np.ascontiguousarray(rec180_e, dtype=np.float64),
            drift_embeds=np.ascontiguousarray(drift_e, dtype=np.float64),
            traj_scalars=np.ascontiguousarray(traj_sc, dtype=np.float64),
            has_notes=has_notes,
            has_multi_notes=has_multi,
            has_temporal_span=has_span,
        )

    def fit_transform_batch(self, batch: _LightweightEmbedBatch) -> tuple[np.ndarray, np.ndarray]:
        n = batch.n_samples
        d = batch.embed_dim
        self._embed_dim = d
        n_with_notes = int(np.sum(batch.has_notes))
        if d == 0 or n_with_notes < 2:
            self._active = False
            self._fitted = True
            self.sem_feat_names = []
            self.drift_feat_names = []
            return np.zeros((n, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)

        self._active = True
        min_t = max(2, int(0.02 * n_with_notes))
        self._has_temporal = int(np.sum(batch.has_temporal_span)) >= min_t
        self._has_multi = int(np.sum(batch.has_multi_notes)) >= min_t
        # Also enable index-anchored recency SVD if rec30 differs from mean across patients
        rec_diff = float(np.max(np.abs(batch.rec30_embeds - batch.mean_embeds)))
        self._has_recency = self._has_temporal or (rec_diff > 1e-4)

        sem_parts: list[np.ndarray] = []
        sem_names: list[str] = []

        self._mean_mu, self._mean_proj, S_m = _fit_deterministic_centered_svd_dense(
            batch.mean_embeds, batch.has_notes, self.sem_mean_dim
        )
        if S_m.shape[1] > 0:
            Z_m, self._mean_s_mu, self._mean_s_rms = _rms_standardize_fit(S_m, clip_value=self.clip_value)
            sem_parts.append(Z_m)
            sem_names.extend(f"embed_sem__mean_{j:02d}" for j in range(Z_m.shape[1]))

        if self._has_recency and self.sem_rec_dim > 0:
            d30 = max(1, (2 * self.sem_rec_dim) // 3)
            d180 = self.sem_rec_dim - d30
            self._rec30_mu, self._rec30_proj, S_r30 = _fit_deterministic_centered_svd_dense(
                batch.rec30_embeds, batch.has_notes, d30
            )
            if S_r30.shape[1] > 0:
                Z_r30, self._rec30_s_mu, self._rec30_s_rms = _rms_standardize_fit(
                    S_r30, clip_value=self.clip_value
                )
                sem_parts.append(Z_r30)
                sem_names.extend(f"embed_sem__rec30_{j:02d}" for j in range(Z_r30.shape[1]))
            if d180 > 0:
                self._rec180_mu, self._rec180_proj, S_r180 = _fit_deterministic_centered_svd_dense(
                    batch.rec180_embeds, batch.has_notes, d180
                )
                if S_r180.shape[1] > 0:
                    Z_r180, self._rec180_s_mu, self._rec180_s_rms = _rms_standardize_fit(
                        S_r180, clip_value=self.clip_value
                    )
                    sem_parts.append(Z_r180)
                    sem_names.extend(f"embed_sem__rec180_{j:02d}" for j in range(Z_r180.shape[1]))

        Z_sem = np.hstack(sem_parts) if sem_parts else np.zeros((n, 0), dtype=np.float64)
        self.sem_feat_names = sem_names

        drift_parts: list[np.ndarray] = []
        drift_names: list[str] = []
        if self._has_temporal and self.drift_svd_dim > 0:
            self._drift_mu, self._drift_proj, S_d = _fit_deterministic_centered_svd_dense(
                batch.drift_embeds, batch.has_temporal_span, self.drift_svd_dim
            )
            if S_d.shape[1] > 0:
                Z_d, self._drift_s_mu, self._drift_s_rms = _rms_standardize_fit(
                    S_d, clip_value=self.clip_value
                )
                drift_parts.append(Z_d)
                drift_names.extend(f"embed_drift__svd_{j:02d}" for j in range(Z_d.shape[1]))

        if self._has_multi:
            Z_tr = self._traj_scaler.fit_transform(batch.traj_scalars, drop_constant=True)
            if Z_tr.shape[1] > 0:
                drift_parts.append(Z_tr)
                drift_names.extend(
                    nm
                    for nm, keep in zip(_EMBED_TRAJ_SCALAR_NAMES, self._traj_scaler.keep_mask, strict=True)
                    if keep
                )
        else:
            self._traj_scaler.fit_transform(
                np.zeros((n, len(_EMBED_TRAJ_SCALAR_NAMES)), dtype=np.float64), drop_constant=True
            )

        Z_drift = np.hstack(drift_parts) if drift_parts else np.zeros((n, 0), dtype=np.float64)
        self.drift_feat_names = drift_names
        self._fitted = True
        return np.ascontiguousarray(Z_sem, dtype=np.float64), np.ascontiguousarray(Z_drift, dtype=np.float64)

    def export_fitted_state(self) -> dict[str, Any]:
        return {
            "provider_kind": "LightweightNoteEmbedAdapter",
            "recency_taus": [float(self.recency_taus[0]), float(self.recency_taus[1])],
            "sem_mean_dim": int(self.sem_mean_dim),
            "sem_rec_dim": int(self.sem_rec_dim),
            "drift_svd_dim": int(self.drift_svd_dim),
            "clip_value": float(self.clip_value),
            "fitted": bool(self._fitted),
            "active": bool(self._active),
            "has_recency": bool(self._has_recency),
            "has_temporal": bool(self._has_temporal),
            "has_multi": bool(self._has_multi),
            "embed_dim": int(self._embed_dim),
            "mean_mu": self._mean_mu.copy(),
            "mean_proj": self._mean_proj.copy(),
            "mean_s_mu": self._mean_s_mu.copy(),
            "mean_s_rms": float(self._mean_s_rms),
            "rec30_mu": self._rec30_mu.copy(),
            "rec30_proj": self._rec30_proj.copy(),
            "rec30_s_mu": self._rec30_s_mu.copy(),
            "rec30_s_rms": float(self._rec30_s_rms),
            "rec180_mu": self._rec180_mu.copy(),
            "rec180_proj": self._rec180_proj.copy(),
            "rec180_s_mu": self._rec180_s_mu.copy(),
            "rec180_s_rms": float(self._rec180_s_rms),
            "drift_mu": self._drift_mu.copy(),
            "drift_proj": self._drift_proj.copy(),
            "drift_s_mu": self._drift_s_mu.copy(),
            "drift_s_rms": float(self._drift_s_rms),
            "traj_scaler": self._traj_scaler.export_fitted_state(),
            "sem_feat_names": list(self.sem_feat_names),
            "drift_feat_names": list(self.drift_feat_names),
        }

    @classmethod
    def from_fitted_state(cls, state: Mapping[str, Any], *, encoder: Any) -> _LightweightNoteEmbedAdapter:
        rt = state["recency_taus"]
        obj = cls(
            encoder,
            recency_taus=(float(rt[0]), float(rt[1])),
            sem_mean_dim=int(state["sem_mean_dim"]),
            sem_rec_dim=int(state["sem_rec_dim"]),
            drift_svd_dim=int(state["drift_svd_dim"]),
            clip_value=float(state["clip_value"]),
        )
        obj._fitted = bool(state["fitted"])
        obj._active = bool(state["active"])
        obj._has_recency = bool(state["has_recency"])
        obj._has_temporal = bool(state["has_temporal"])
        obj._has_multi = bool(state["has_multi"])
        obj._embed_dim = int(state["embed_dim"])
        obj._mean_mu = np.ascontiguousarray(state["mean_mu"], dtype=np.float64)
        obj._mean_proj = np.ascontiguousarray(state["mean_proj"], dtype=np.float64)
        obj._mean_s_mu = np.ascontiguousarray(state["mean_s_mu"], dtype=np.float64)
        obj._mean_s_rms = float(state["mean_s_rms"])
        obj._rec30_mu = np.ascontiguousarray(state["rec30_mu"], dtype=np.float64)
        obj._rec30_proj = np.ascontiguousarray(state["rec30_proj"], dtype=np.float64)
        obj._rec30_s_mu = np.ascontiguousarray(state["rec30_s_mu"], dtype=np.float64)
        obj._rec30_s_rms = float(state["rec30_s_rms"])
        obj._rec180_mu = np.ascontiguousarray(state["rec180_mu"], dtype=np.float64)
        obj._rec180_proj = np.ascontiguousarray(state["rec180_proj"], dtype=np.float64)
        obj._rec180_s_mu = np.ascontiguousarray(state["rec180_s_mu"], dtype=np.float64)
        obj._rec180_s_rms = float(state["rec180_s_rms"])
        obj._drift_mu = np.ascontiguousarray(state["drift_mu"], dtype=np.float64)
        obj._drift_proj = np.ascontiguousarray(state["drift_proj"], dtype=np.float64)
        obj._drift_s_mu = np.ascontiguousarray(state["drift_s_mu"], dtype=np.float64)
        obj._drift_s_rms = float(state["drift_s_rms"])
        obj._traj_scaler = _AffineRobustScalerV2.from_fitted_state(state["traj_scaler"])
        obj.sem_feat_names = list(state["sem_feat_names"])
        obj.drift_feat_names = list(state["drift_feat_names"])
        return obj

    def transform_batch(self, batch: _LightweightEmbedBatch) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("Lightweight note embed adapter not fitted")
        n = batch.n_samples
        if not self._active:
            return np.zeros((n, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64)

        if batch.embed_dim == 0:
            mean_e = np.zeros((n, self._embed_dim), dtype=np.float64)
            rec30_e = np.zeros((n, self._embed_dim), dtype=np.float64)
            rec180_e = np.zeros((n, self._embed_dim), dtype=np.float64)
            drift_e = np.zeros((n, self._embed_dim), dtype=np.float64)
            has_notes = np.zeros(n, dtype=bool)
            has_span = np.zeros(n, dtype=bool)
            traj_sc = np.zeros((n, len(_EMBED_TRAJ_SCALAR_NAMES)), dtype=np.float64)
        else:
            if batch.embed_dim != self._embed_dim:
                raise ValueError(f"Embedding dim mismatch: fitted {self._embed_dim}, got {batch.embed_dim}")
            mean_e = batch.mean_embeds
            rec30_e = batch.rec30_embeds
            rec180_e = batch.rec180_embeds
            drift_e = batch.drift_embeds
            has_notes = batch.has_notes
            has_span = batch.has_temporal_span
            traj_sc = batch.traj_scalars

        sem_parts: list[np.ndarray] = []
        if self._mean_proj.shape[1] > 0:
            S_m = _transform_centered_svd_dense(mean_e, has_notes, self._mean_mu, self._mean_proj)
            sem_parts.append(_rms_standardize_transform(S_m, self._mean_s_mu, self._mean_s_rms, clip_value=self.clip_value))
        if self._has_recency and self._rec30_proj.shape[1] > 0:
            S_r30 = _transform_centered_svd_dense(rec30_e, has_notes, self._rec30_mu, self._rec30_proj)
            sem_parts.append(_rms_standardize_transform(S_r30, self._rec30_s_mu, self._rec30_s_rms, clip_value=self.clip_value))
        if self._has_recency and self._rec180_proj.shape[1] > 0:
            S_r180 = _transform_centered_svd_dense(rec180_e, has_notes, self._rec180_mu, self._rec180_proj)
            sem_parts.append(_rms_standardize_transform(S_r180, self._rec180_s_mu, self._rec180_s_rms, clip_value=self.clip_value))
        Z_sem = np.hstack(sem_parts) if sem_parts else np.zeros((n, 0), dtype=np.float64)

        drift_parts: list[np.ndarray] = []
        if self._has_temporal and self._drift_proj.shape[1] > 0:
            S_d = _transform_centered_svd_dense(drift_e, has_span, self._drift_mu, self._drift_proj)
            drift_parts.append(_rms_standardize_transform(S_d, self._drift_s_mu, self._drift_s_rms, clip_value=self.clip_value))
        if self._has_multi and np.any(self._traj_scaler.keep_mask):
            drift_parts.append(self._traj_scaler.transform(traj_sc))
        Z_drift = np.hstack(drift_parts) if drift_parts else np.zeros((n, 0), dtype=np.float64)

        return np.ascontiguousarray(Z_sem, dtype=np.float64), np.ascontiguousarray(Z_drift, dtype=np.float64)

    def export_fitted_state(self) -> dict[str, Any]:
        return {
            "provider_kind": "LightweightNoteEmbedAdapter",
            "recency_taus": [float(self.recency_taus[0]), float(self.recency_taus[1])],
            "sem_mean_dim": int(self.sem_mean_dim),
            "sem_rec_dim": int(self.sem_rec_dim),
            "drift_svd_dim": int(self.drift_svd_dim),
            "clip_value": float(self.clip_value),
            "fitted": bool(self._fitted),
            "active": bool(self._active),
            "has_recency": bool(self._has_recency),
            "has_temporal": bool(self._has_temporal),
            "has_multi": bool(self._has_multi),
            "embed_dim": int(self._embed_dim),
            "mean_mu": self._mean_mu.copy(),
            "mean_proj": self._mean_proj.copy(),
            "mean_s_mu": self._mean_s_mu.copy(),
            "mean_s_rms": float(self._mean_s_rms),
            "rec30_mu": self._rec30_mu.copy(),
            "rec30_proj": self._rec30_proj.copy(),
            "rec30_s_mu": self._rec30_s_mu.copy(),
            "rec30_s_rms": float(self._rec30_s_rms),
            "rec180_mu": self._rec180_mu.copy(),
            "rec180_proj": self._rec180_proj.copy(),
            "rec180_s_mu": self._rec180_s_mu.copy(),
            "rec180_s_rms": float(self._rec180_s_rms),
            "drift_mu": self._drift_mu.copy(),
            "drift_proj": self._drift_proj.copy(),
            "drift_s_mu": self._drift_s_mu.copy(),
            "drift_s_rms": float(self._drift_s_rms),
            "traj_scaler": self._traj_scaler.export_fitted_state(),
            "sem_feat_names": list(self.sem_feat_names),
            "drift_feat_names": list(self.drift_feat_names),
        }

    @classmethod
    def from_fitted_state(cls, state: Mapping[str, Any], *, encoder: Any) -> _LightweightNoteEmbedAdapter:
        rt = state["recency_taus"]
        obj = cls(
            encoder,
            recency_taus=(float(rt[0]), float(rt[1])),
            sem_mean_dim=int(state["sem_mean_dim"]),
            sem_rec_dim=int(state["sem_rec_dim"]),
            drift_svd_dim=int(state["drift_svd_dim"]),
            clip_value=float(state["clip_value"]),
        )
        obj._fitted = bool(state["fitted"])
        obj._active = bool(state["active"])
        obj._has_recency = bool(state["has_recency"])
        obj._has_temporal = bool(state["has_temporal"])
        obj._has_multi = bool(state["has_multi"])
        obj._embed_dim = int(state["embed_dim"])
        obj._mean_mu = np.ascontiguousarray(state["mean_mu"], dtype=np.float64)
        obj._mean_proj = np.ascontiguousarray(state["mean_proj"], dtype=np.float64)
        obj._mean_s_mu = np.ascontiguousarray(state["mean_s_mu"], dtype=np.float64)
        obj._mean_s_rms = float(state["mean_s_rms"])
        obj._rec30_mu = np.ascontiguousarray(state["rec30_mu"], dtype=np.float64)
        obj._rec30_proj = np.ascontiguousarray(state["rec30_proj"], dtype=np.float64)
        obj._rec30_s_mu = np.ascontiguousarray(state["rec30_s_mu"], dtype=np.float64)
        obj._rec30_s_rms = float(state["rec30_s_rms"])
        obj._rec180_mu = np.ascontiguousarray(state["rec180_mu"], dtype=np.float64)
        obj._rec180_proj = np.ascontiguousarray(state["rec180_proj"], dtype=np.float64)
        obj._rec180_s_mu = np.ascontiguousarray(state["rec180_s_mu"], dtype=np.float64)
        obj._rec180_s_rms = float(state["rec180_s_rms"])
        obj._drift_mu = np.ascontiguousarray(state["drift_mu"], dtype=np.float64)
        obj._drift_proj = np.ascontiguousarray(state["drift_proj"], dtype=np.float64)
        obj._drift_s_mu = np.ascontiguousarray(state["drift_s_mu"], dtype=np.float64)
        obj._drift_s_rms = float(state["drift_s_rms"])
        obj._traj_scaler = _AffineRobustScalerV2.from_fitted_state(state["traj_scaler"])
        obj.sem_feat_names = list(state["sem_feat_names"])
        obj.drift_feat_names = list(state["drift_feat_names"])
        return obj


# ---------------------------------------------------------------------------
# Main Iteration 2 Featurizer Class
# ---------------------------------------------------------------------------
class MultimodalLongitudinalFeaturizerV2:
    """Strictly fold-local, block-separated multimodal longitudinal clinical featurizer (V2).

    Produces nine cleanly separated float64 blocks in canonical FWL priority order:
    ``("manual", "longitudinal_ts", "text_numeric", "text_embed_sem", "text_embed_drift",
    "text_svd", "text_temporal", "text_lexical", "cadence")``.
    """

    def __init__(
        self,
        *,
        max_svd_vocab: int = 1024,
        svd_lexical_dim: int = 24,
        svd_rec30_dim: int = 10,
        svd_rec180_dim: int = 8,
        svd_delta_dim: int = 6,
        svd_novel_dim: int = 8,
        max_lexical_features: int = 256,
        max_temporal_rec30_features: int = 128,
        max_temporal_rec180_features: int = 64,
        max_temporal_delta_features: int = 48,
        max_temporal_novel_features: int = 48,
        max_temporal_peak_features: int = 0,
        max_numeric_keys: int = 40,
        min_numeric_key_fraction: float = 0.03,
        max_note_types: int = 20,
        min_df_fraction: float = 0.01,
        max_df_fraction: float = 1.0,
        recency_taus: tuple[float, float] = _DEFAULT_RECENCY_TAUS,
        max_pre_scope: int = 8,
        max_post_scope: int = 6,
        mar_impute_manual: bool = True,
        mar_impute_ts: bool = True,
        mar_min_loo_r2: float = 0.02,
        mar_min_obs: int = 12,
        mar_max_iter: int = 3,
        clip_value: float = 10.0,
        include_prefix_tokens: bool = True,
        note_embedder: Any | None = None,
        embed_sem_mean_dim: int = 24,
        embed_sem_rec_dim: int = 12,
        embed_drift_svd_dim: int = 16,
        use_copy_forward_dedup: bool = False,
    ) -> None:
        if len(recency_taus) != 2 or recency_taus[0] <= 0 or recency_taus[1] <= 0:
            raise ValueError(f"recency_taus must be a 2-tuple of positive floats, got {recency_taus}")
        t_lo, t_hi = sorted((float(recency_taus[0]), float(recency_taus[1])))
        self.recency_taus: tuple[float, float] = (t_lo, t_hi)

        self.max_svd_vocab = int(max_svd_vocab)
        self.svd_lexical_dim = max(0, int(svd_lexical_dim))
        self.svd_rec30_dim = max(0, int(svd_rec30_dim))
        self.svd_rec180_dim = max(0, int(svd_rec180_dim))
        self.svd_delta_dim = max(0, int(svd_delta_dim))
        self.svd_novel_dim = max(0, int(svd_novel_dim))
        self.max_lexical_features = max(0, int(max_lexical_features))
        self.max_temporal_rec30_features = max(0, int(max_temporal_rec30_features))
        self.max_temporal_rec180_features = max(0, int(max_temporal_rec180_features))
        self.max_temporal_delta_features = max(0, int(max_temporal_delta_features))
        self.max_temporal_novel_features = max(0, int(max_temporal_novel_features))
        self.max_temporal_peak_features = max(0, int(max_temporal_peak_features))
        self.max_numeric_keys = max(0, int(max_numeric_keys))
        self.min_numeric_key_fraction = float(min_numeric_key_fraction)
        self.max_note_types = max(0, int(max_note_types))
        self.min_df_fraction = float(min_df_fraction)
        self.max_df_fraction = float(max_df_fraction)
        self.max_pre_scope = max(1, int(max_pre_scope))
        self.max_post_scope = max(1, int(max_post_scope))
        self.mar_impute_manual = bool(mar_impute_manual)
        self.mar_impute_ts = bool(mar_impute_ts)
        self.mar_min_loo_r2 = float(mar_min_loo_r2)
        self.mar_min_obs = max(4, int(mar_min_obs))
        self.mar_max_iter = max(1, int(mar_max_iter))
        self.clip_value = float(clip_value)
        self.include_prefix_tokens = bool(include_prefix_tokens)

        self.note_embedder = note_embedder
        self.embed_sem_mean_dim = max(0, int(embed_sem_mean_dim))
        self.embed_sem_rec_dim = max(0, int(embed_sem_rec_dim))
        self.embed_drift_svd_dim = max(0, int(embed_drift_svd_dim))
        self.use_copy_forward_dedup = bool(use_copy_forward_dedup)

        self._fitted: bool = False
        self._reset_state()

    def _embedder_cache_token(self) -> str:
        if self.note_embedder is None:
            return "none"
        fp = getattr(self.note_embedder, "encoder_fingerprint", None)
        if fp is not None:
            return f"full:{fp}"
        return f"custom:{id(self.note_embedder)}"

    def _reset_state(self) -> None:
        self._fitted = False
        self._has_manual: bool = False
        self._has_histories: bool = False

        # Block 1: manual
        self._manual_scaler = _MultivariateMARManualScaler(
            clip_value=self.clip_value,
            mar_impute=self.mar_impute_manual,
            mar_min_loo_r2=self.mar_min_loo_r2,
            mar_min_obs=self.mar_min_obs,
            mar_max_iter=self.mar_max_iter,
        )
        self._manual_raw_names: list[str] = []
        self._manual_feat_names: list[str] = []
        self._manual_metadata: dict[str, Any] = {}

        # Block 2: longitudinal_ts (pure values & trajectories)
        self._ts_active: bool = False
        self._ts_channels: list[tuple[str, str]] = []
        self._ts_val_scaler = _AffineRobustScalerV2(clip_value=self.clip_value)
        self._ts_mar_active: bool = False
        self._ts_mar_cols: tuple[int, ...] = ()
        self._ts_mar_uses_manual: bool = False
        self._ts_mar_scaler = _MultivariateMARManualScaler(
            clip_value=self.clip_value,
            mar_impute=True,
            mar_min_loo_r2=max(0.05, self.mar_min_loo_r2),
            mar_min_obs=max(16, self.mar_min_obs),
            mar_max_iter=min(2, self.mar_max_iter),
            mar_max_predictors=32,
        )
        self._ts_rec_idx_keep: list[tuple[int, int]] = []  # list of (ch_i, 0 for rec30 | 1 for rec180)
        self._ts_feat_names: list[str] = []

        # Block 3: text_numeric (pure narrative numbers & trajectories)
        self._tn_active: bool = False
        self._text_num_keys: list[tuple[str, bool]] = []
        self._tn_val_scaler = _AffineRobustScalerV2(clip_value=self.clip_value)
        self._tn_rec_idx_keep: list[tuple[int, int]] = []  # list of (key_i, 0 for rec30 | 1 for rec180)
        self._tn_key_base_col: list[int] = []
        self._tn_feat_names: list[str] = []

        # Blocks 4-5 (+ optional high-dim sparse neural block): frozen neural clinical embeddings
        self._embed_fitted_provider: Any = None
        self._embed_fitted_lightweight: _LightweightNoteEmbedAdapter | None = None
        self._embed_sem_feat_names: list[str] = []
        self._embed_drift_feat_names: list[str] = []
        self._embed_sparse_block_name: str | None = None
        self._embed_sparse_feat_names: list[str] = []

        # Blocks 6-8: text_svd, text_temporal, text_lexical
        self._text_active: bool = False
        self._text_has_recency: bool = False
        self._text_has_temporal_span: bool = False
        self._vocab: dict[str, int] = {}
        self._vocab_terms: list[str] = []
        self._idf: np.ndarray = np.zeros(0, dtype=np.float64)

        self._svd_lex_mu = np.zeros(0, dtype=np.float64)
        self._svd_lex_proj = np.zeros((0, 0), dtype=np.float64)
        self._svd_lex_mean = np.zeros(0, dtype=np.float64)
        self._svd_lex_rms = 1.0

        self._svd_rec30_mu = np.zeros(0, dtype=np.float64)
        self._svd_rec30_proj = np.zeros((0, 0), dtype=np.float64)
        self._svd_rec30_mean = np.zeros(0, dtype=np.float64)
        self._svd_rec30_rms = 1.0

        self._svd_rec180_mu = np.zeros(0, dtype=np.float64)
        self._svd_rec180_proj = np.zeros((0, 0), dtype=np.float64)
        self._svd_rec180_mean = np.zeros(0, dtype=np.float64)
        self._svd_rec180_rms = 1.0

        self._svd_delta_mu = np.zeros(0, dtype=np.float64)
        self._svd_delta_proj = np.zeros((0, 0), dtype=np.float64)
        self._svd_delta_mean = np.zeros(0, dtype=np.float64)
        self._svd_delta_rms = 1.0

        self._svd_novel_mu = np.zeros(0, dtype=np.float64)
        self._svd_novel_proj = np.zeros((0, 0), dtype=np.float64)
        self._svd_novel_mean = np.zeros(0, dtype=np.float64)
        self._svd_novel_rms = 1.0
        self._svd_feat_names: list[str] = []

        self._lex_col_idx: list[int] = []
        self._lex_mean = np.zeros(0, dtype=np.float64)
        self._lex_scale = np.zeros(0, dtype=np.float64)
        self._lex_feat_names: list[str] = []

        self._temp_rec30_idx: list[int] = []
        self._temp_rec180_idx: list[int] = []
        self._temp_delta_idx: list[int] = []
        self._temp_novel_idx: list[int] = []
        self._temp_peak_idx: list[int] = []
        self._temp_mean = np.zeros(0, dtype=np.float64)
        self._temp_scale = np.zeros(0, dtype=np.float64)
        self._temp_feat_names: list[str] = []

        # Block 9: separated cadence block
        self._cad_active: bool = False
        self._cad_has_ts: bool = False
        self._cad_has_notes: bool = False
        self._note_types: list[str] = []
        self._cad_scaler = _AffineRobustScalerV2(clip_value=self.clip_value)
        self._cad_feat_names: list[str] = []

    def clone(self) -> MultimodalLongitudinalFeaturizerV2:
        return MultimodalLongitudinalFeaturizerV2(
            max_svd_vocab=self.max_svd_vocab,
            svd_lexical_dim=self.svd_lexical_dim,
            svd_rec30_dim=self.svd_rec30_dim,
            svd_rec180_dim=self.svd_rec180_dim,
            svd_delta_dim=self.svd_delta_dim,
            svd_novel_dim=self.svd_novel_dim,
            max_lexical_features=self.max_lexical_features,
            max_temporal_rec30_features=self.max_temporal_rec30_features,
            max_temporal_rec180_features=self.max_temporal_rec180_features,
            max_temporal_delta_features=self.max_temporal_delta_features,
            max_temporal_novel_features=self.max_temporal_novel_features,
            max_temporal_peak_features=self.max_temporal_peak_features,
            max_numeric_keys=self.max_numeric_keys,
            min_numeric_key_fraction=self.min_numeric_key_fraction,
            max_note_types=self.max_note_types,
            min_df_fraction=self.min_df_fraction,
            max_df_fraction=self.max_df_fraction,
            recency_taus=self.recency_taus,
            max_pre_scope=self.max_pre_scope,
            max_post_scope=self.max_post_scope,
            mar_impute_manual=self.mar_impute_manual,
            mar_impute_ts=self.mar_impute_ts,
            mar_min_loo_r2=self.mar_min_loo_r2,
            mar_min_obs=self.mar_min_obs,
            mar_max_iter=self.mar_max_iter,
            clip_value=self.clip_value,
            include_prefix_tokens=self.include_prefix_tokens,
            note_embedder=self.note_embedder,
            embed_sem_mean_dim=self.embed_sem_mean_dim,
            embed_sem_rec_dim=self.embed_sem_rec_dim,
            embed_drift_svd_dim=self.embed_drift_svd_dim,
            use_copy_forward_dedup=self.use_copy_forward_dedup,
        )

    def _parse_histories(self, histories: Sequence[Any]) -> tuple[_ParsedPatientV2, ...]:
        return tuple(
            _parse_single_patient_v2(
                h,
                recency_taus=self.recency_taus,
                include_prefix_tokens=self.include_prefix_tokens,
                max_pre_scope=self.max_pre_scope,
                max_post_scope=self.max_post_scope,
                use_copy_forward_dedup=self.use_copy_forward_dedup,
            )
            for h in histories
        )

    def prepare_cache(self, study: Any) -> StudyParseCacheV2:
        """Pre-parse row-independent per-patient structures, CSRs, & optional neural cache."""
        ctx_parsed = (
            None if study.histories_ctx is None else self._parse_histories(study.histories_ctx)
        )
        q_parsed = (
            None if study.histories_q is None else self._parse_histories(study.histories_q)
        )

        if ctx_parsed is not None and any(p.n_notes > 0 for p in ctx_parsed):
            sym_set: set[str] = set()
            for p in ctx_parsed:
                for d in p.note_token_counts:
                    sym_set.update(d.keys())
                if p.novel_late_token_counts:
                    sym_set.update(p.novel_late_token_counts.keys())
                if p.intra_early_token_counts:
                    sym_set.update(p.intra_early_token_counts.keys())
                if p.intra_late_token_counts:
                    sym_set.update(p.intra_late_token_counts.keys())
            ctx_symbols = tuple(sorted(sym_set))
            ctx_sym_to_id = {tok: j for j, tok in enumerate(ctx_symbols)}
            n_sym = len(ctx_symbols)
            ctx_csr = _build_split_raw_csr_v2(ctx_parsed, ctx_sym_to_id, n_sym)
            q_csr = (
                None
                if q_parsed is None
                else _build_split_raw_csr_v2(q_parsed, ctx_sym_to_id, n_sym)
            )
        else:
            ctx_symbols = ()
            ctx_sym_to_id = {}
            ctx_csr = None
            q_csr = None

        neural_cache: Any = None
        if self.note_embedder is not None and study.histories_ctx is not None:
            if _is_full_embedder_provider(self.note_embedder) and hasattr(
                self.note_embedder, "prepare_cache"
            ):
                neural_cache = self.note_embedder.prepare_cache(study)
            else:
                adapter = _LightweightNoteEmbedAdapter(
                    self.note_embedder,
                    recency_taus=self.recency_taus,
                    sem_mean_dim=self.embed_sem_mean_dim,
                    sem_rec_dim=self.embed_sem_rec_dim,
                    drift_svd_dim=self.embed_drift_svd_dim,
                    clip_value=self.clip_value,
                )
                ctx_emb = adapter.embed_histories(study.histories_ctx, n_fallback=int(study.n_ctx))
                q_emb = (
                    adapter.embed_histories(study.histories_q, n_fallback=int(study.n_q))
                    if study.histories_q is not None
                    else None
                )
                neural_cache = _LightweightEmbedCache(ctx_embeds=ctx_emb, q_embeds=q_emb)

        return StudyParseCacheV2(
            study_id=study.study_id,
            n_ctx=study.n_ctx,
            n_q=study.n_q,
            recency_taus=self.recency_taus,
            include_prefix_tokens=self.include_prefix_tokens,
            max_pre_scope=self.max_pre_scope,
            max_post_scope=self.max_post_scope,
            embedder_token=self._embedder_cache_token(),
            ctx_parsed=ctx_parsed,
            q_parsed=q_parsed,
            ctx_symbols=ctx_symbols,
            ctx_sym_to_id=ctx_sym_to_id,
            ctx_csr=ctx_csr,
            q_csr=q_csr,
            neural_cache=neural_cache,
            _histories_ctx_ref=study.histories_ctx,
            _histories_q_ref=study.histories_q,
            use_copy_forward_dedup=self.use_copy_forward_dedup,
        )

    # ------------------------------------------------------------------
    # Raw matrix builders (strictly separated clinical values vs cadence)
    # ------------------------------------------------------------------
    def _build_raw_ts_values_and_weights(
        self, parsed: Sequence[_ParsedPatientV2]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(parsed)
        n_ch = len(self._ts_channels)
        if not self._ts_active or n_ch == 0:
            return (
                np.zeros((n, 0), dtype=np.float64),
                np.zeros((n, 0), dtype=np.float64),
                np.zeros((n, 0), dtype=np.float64),
            )
        n_stat = len(_TS_VAL_STAT_NAMES_V2)
        out = np.full((n, n_ch * n_stat), np.nan, dtype=np.float64)
        w30 = np.zeros((n, n_ch), dtype=np.float64)
        w180 = np.zeros((n, n_ch), dtype=np.float64)
        missing_row = (
            (math.nan,) * 5
            + (0.0, 0.0, math.nan, math.nan, math.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            + (math.nan, 0.0, math.nan, 0.0)
        )
        for i, p in enumerate(parsed):
            col = 0
            vmap = p.ts_val_stats
            wmap = p.ts_decay_weights
            for ch_i, ch in enumerate(self._ts_channels):
                out[i, col : col + n_stat] = vmap.get(ch, missing_row)
                dw = wmap.get(ch)
                if dw is not None:
                    w30[i, ch_i] = dw[0]
                    w180[i, ch_i] = dw[1]
                col += n_stat
        return out, w30, w180

    def _build_raw_tn_values_and_weights(
        self, parsed: Sequence[_ParsedPatientV2]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(parsed)
        n_k = len(self._text_num_keys)
        if not self._tn_active or n_k == 0:
            return (
                np.zeros((n, 0), dtype=np.float64),
                np.zeros((n, 0), dtype=np.float64),
                np.zeros((n, 0), dtype=np.float64),
            )
        n_multi_st = len(_TEXT_NUM_VAL_STAT_NAMES_V2)
        n_cols = sum(n_multi_st if is_m else 2 for _, is_m in self._text_num_keys)
        out = np.full((n, n_cols), np.nan, dtype=np.float64)
        w30 = np.zeros((n, n_k), dtype=np.float64)
        w180 = np.zeros((n, n_k), dtype=np.float64)
        missing_multi = (
            (math.nan,) * 4
            + (0.0, math.nan, math.nan, math.nan, 0.0, 0.0, 0.0, 0.0)
            + (math.nan, math.nan, 0.0)
        )
        missing_single = (math.nan, math.nan)

        for i, p in enumerate(parsed):
            col = 0
            vmap = p.text_num_val_stats
            wmap = p.text_num_decay_weights
            for ki, (key, is_multi) in enumerate(self._text_num_keys):
                st = vmap.get(key)
                dw = wmap.get(key)
                if dw is not None:
                    w30[i, ki] = dw[0]
                    w180[i, ki] = dw[1]
                if is_multi:
                    out[i, col : col + n_multi_st] = missing_multi if st is None else st
                    col += n_multi_st
                else:
                    if st is None:
                        out[i, col : col + 2] = missing_single
                    else:
                        out[i, col] = st[0]      # last
                        out[i, col + 1] = st[5]  # slog_last
                    col += 2
        return out, w30, w180

    def _build_raw_cadence_matrix(
        self, parsed: Sequence[_ParsedPatientV2]
    ) -> tuple[np.ndarray, list[str], set[int]]:
        n = len(parsed)
        if not self._cad_active:
            return np.zeros((n, 0), dtype=np.float64), [], set()

        names: list[str] = []
        upper_cols: set[int] = set()
        col_offset = 0

        if self._cad_has_ts:
            for j, nm in enumerate(_TS_GLOBAL_CADENCE_NAMES_V2):
                names.append(nm)
                if nm.endswith("days_since_last"):
                    upper_cols.add(col_offset + j)
            col_offset += len(_TS_GLOBAL_CADENCE_NAMES_V2)

            for s, ch in self._ts_channels:
                for j, st in enumerate(_TS_CH_CAD_NAMES_V2):
                    names.append(f"ts_cad_ch__{s}__{ch}__{st}")
                    if st == "days_since_last":
                        upper_cols.add(col_offset + j)
                col_offset += len(_TS_CH_CAD_NAMES_V2)

        if self._cad_has_notes:
            for j, nm in enumerate(_NOTE_GLOBAL_CADENCE_NAMES_V2):
                names.append(nm)
                if nm.endswith("days_since_last") or nm.endswith("days_since_first"):
                    upper_cols.add(col_offset + j)
            col_offset += len(_NOTE_GLOBAL_CADENCE_NAMES_V2)

            for ntype in self._note_types:
                names.extend(
                    (
                        f"note_type__{ntype}__count",
                        f"note_type__{ntype}__recent30",
                        f"note_type__{ntype}__recency30",
                        f"note_type__{ntype}__recency180",
                    )
                )
                col_offset += 4

            for key, _ in self._text_num_keys:
                for j, st in enumerate(_TEXT_NUM_CH_CAD_NAMES_V2):
                    names.append(f"note_num_cad__{key}__{st}")
                    if st == "days_since_last":
                        upper_cols.add(col_offset + j)
                col_offset += len(_TEXT_NUM_CH_CAD_NAMES_V2)

        out = np.full((n, col_offset), np.nan, dtype=np.float64)
        ts_ch_miss = (0.0, math.nan, 0.0, 0.0, 0.0, 0.0)
        tn_ch_miss = (0.0, math.nan, 0.0, 0.0)

        for i, p in enumerate(parsed):
            c = 0
            if self._cad_has_ts:
                g = len(_TS_GLOBAL_CADENCE_NAMES_V2)
                out[i, c : c + g] = p.ts_global_cadence
                c += g
                cmap = p.ts_ch_cadence
                for ch in self._ts_channels:
                    out[i, c : c + 6] = cmap.get(ch, ts_ch_miss)
                    c += 6
            if self._cad_has_notes:
                gn = len(_NOTE_GLOBAL_CADENCE_NAMES_V2)
                out[i, c : c + gn] = p.note_global_cadence
                c += gn
                ntmap = p.note_type_stats
                for ntype in self._note_types:
                    out[i, c : c + 4] = ntmap.get(ntype, (0.0, 0.0, 0.0, 0.0))
                    c += 4
                tncmap = p.text_num_ch_cadence
                for key, _ in self._text_num_keys:
                    out[i, c : c + 4] = tncmap.get(key, tn_ch_miss)
                    c += 4
        return out, names, upper_cols

    # ------------------------------------------------------------------
    # Fit & transform internals
    # ------------------------------------------------------------------
    def _fit_neural_blocks(
        self,
        histories: Sequence[Any] | None,
        n: int,
        *,
        neural_batch: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.note_embedder is None or (histories is None and neural_batch is None):
            self._embed_sem_feat_names = []
            self._embed_drift_feat_names = []
            self._embed_sparse_block_name = None
            self._embed_sparse_feat_names = []
            return (
                np.zeros((n, 0), dtype=np.float64),
                np.zeros((n, 0), dtype=np.float64),
                None,
            )

        if _is_full_embedder_provider(self.note_embedder):
            prov = self.note_embedder.clone()
            inp = neural_batch if neural_batch is not None else histories
            bf_e = prov.fit_transform(inp, n_rows_fallback=n)
            b_sem, b_drift = prov.block_order[0], prov.block_order[1]
            self._embed_fitted_provider = prov
            self._embed_sem_feat_names = list(bf_e.feature_names[b_sem])
            self._embed_drift_feat_names = list(bf_e.feature_names[b_drift])
            Z_sp: np.ndarray | None = None
            if len(prov.block_order) >= 3:
                b_sp = prov.block_order[2]
                self._embed_sparse_block_name = str(b_sp)
                self._embed_sparse_feat_names = list(bf_e.feature_names[b_sp])
                Z_sp = np.ascontiguousarray(bf_e.blocks[b_sp], dtype=np.float64)
            else:
                self._embed_sparse_block_name = None
                self._embed_sparse_feat_names = []
            return (
                np.ascontiguousarray(bf_e.blocks[b_sem], dtype=np.float64),
                np.ascontiguousarray(bf_e.blocks[b_drift], dtype=np.float64),
                Z_sp,
            )

        adapter = _LightweightNoteEmbedAdapter(
            self.note_embedder,
            recency_taus=self.recency_taus,
            sem_mean_dim=self.embed_sem_mean_dim,
            sem_rec_dim=self.embed_sem_rec_dim,
            drift_svd_dim=self.embed_drift_svd_dim,
            clip_value=self.clip_value,
        )
        batch = (
            neural_batch
            if isinstance(neural_batch, _LightweightEmbedBatch)
            else adapter.embed_histories(histories, n_fallback=n)
        )
        Z_sem, Z_drift = adapter.fit_transform_batch(batch)
        self._embed_fitted_lightweight = adapter
        self._embed_sem_feat_names = list(adapter.sem_feat_names)
        self._embed_drift_feat_names = list(adapter.drift_feat_names)
        self._embed_sparse_block_name = None
        self._embed_sparse_feat_names = []
        return Z_sem, Z_drift, None

    def _transform_neural_blocks(
        self,
        histories: Sequence[Any] | None,
        n: int,
        *,
        neural_batch: Any = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if self._embed_fitted_provider is not None:
            inp = neural_batch if neural_batch is not None else histories
            bf_e = self._embed_fitted_provider.transform(inp, n_rows_fallback=n)
            b_sem, b_drift = (
                self._embed_fitted_provider.block_order[0],
                self._embed_fitted_provider.block_order[1],
            )
            Z_sp: np.ndarray | None = None
            if self._embed_sparse_block_name is not None and self._embed_sparse_block_name in bf_e.blocks:
                Z_sp = np.ascontiguousarray(bf_e.blocks[self._embed_sparse_block_name], dtype=np.float64)
            return (
                np.ascontiguousarray(bf_e.blocks[b_sem], dtype=np.float64),
                np.ascontiguousarray(bf_e.blocks[b_drift], dtype=np.float64),
                Z_sp,
            )
        if self._embed_fitted_lightweight is not None:
            batch = (
                neural_batch
                if isinstance(neural_batch, _LightweightEmbedBatch)
                else self._embed_fitted_lightweight.embed_histories(histories, n_fallback=n)
            )
            Z_sem, Z_drift = self._embed_fitted_lightweight.transform_batch(batch)
            return Z_sem, Z_drift, None
        return np.zeros((n, 0), dtype=np.float64), np.zeros((n, 0), dtype=np.float64), None

    def _fit_and_transform_internal(
        self,
        X_manual: np.ndarray | None,
        histories: Sequence[Any] | None,
        feature_names: tuple[str, ...] | None = None,
        *,
        _parsed: Sequence[_ParsedPatientV2] | None = None,
        _raw_csr: _SplitRawCSRV2 | None = None,
        _row_idx: np.ndarray | None = None,
        _symbols: tuple[str, ...] | None = None,
        _sym_to_id: Mapping[str, int] | None = None,
        _neural_batch: Any = None,
    ) -> BlockFeaturesV2:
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

        # --- Block 1: manual (fold-local MAR multivariate ridge imputation + indicators) ---
        if Xm is not None and Xm.shape[1] > 0:
            self._has_manual = True
            d_raw = int(Xm.shape[1])
            if feature_names is not None and len(feature_names) == d_raw:
                self._manual_raw_names = [str(nm) for nm in feature_names]
            else:
                self._manual_raw_names = [f"x_{j:03d}" for j in range(d_raw)]

            Z_manual, miss_cols = self._manual_scaler.fit_transform(
                Xm, add_missing_indicators=True
            )
            self._manual_feat_names = [f"manual__{nm}" for nm in self._manual_raw_names] + [
                f"manual_miss__{self._manual_raw_names[int(j)]}" for j in miss_cols
            ]
            is_bin_tuple = tuple(bool(v) for v in self._manual_scaler.is_binary)
            low_card_tuple = tuple(
                j for j, v in enumerate(self._manual_scaler.is_low_card_ord) if bool(v)
            )
            self._manual_metadata = {
                "manual_n_raw": d_raw,
                "manual_raw_slice": slice(0, d_raw),
                "manual_missing_indicator_slice": slice(d_raw, int(Z_manual.shape[1])),
                "manual_is_binary": is_bin_tuple,
                "manual_binary_indices": tuple(j for j, b in enumerate(is_bin_tuple) if b),
                "manual_continuous_indices": tuple(j for j, b in enumerate(is_bin_tuple) if not b),
                "manual_low_cardinality_indices": low_card_tuple,
                "manual_missing_indicator_indices": tuple(range(d_raw, int(Z_manual.shape[1]))),
                "manual_missing_source_cols": tuple(int(j) for j in miss_cols),
                "manual_mar_imputed_cols": self._manual_scaler.mar_imputed_cols,
                "manual_mar_loo_r2": dict(self._manual_scaler.mar_loo_r2),
            }
        else:
            self._has_manual = False
            Z_manual = np.zeros((n, 0), dtype=np.float64)
            self._manual_feat_names = []
            self._manual_metadata = {
                "manual_n_raw": 0,
                "manual_raw_slice": slice(0, 0),
                "manual_missing_indicator_slice": slice(0, 0),
                "manual_is_binary": (),
                "manual_binary_indices": (),
                "manual_continuous_indices": (),
                "manual_low_cardinality_indices": (),
                "manual_missing_indicator_indices": (),
                "manual_missing_source_cols": (),
                "manual_mar_imputed_cols": (),
                "manual_mar_loo_r2": {},
            }

        # --- History-based blocks ---
        if histories is not None or _parsed is not None:
            self._has_histories = True
            parsed = _parsed if _parsed is not None else self._parse_histories(histories)  # type: ignore[arg-type]
        else:
            self._has_histories = False
            parsed = ()

        # --- Block 2: longitudinal_ts (pure clinical values & index-anchored dynamics) ---
        has_any_ts = self._has_histories and any(p.has_ts_obs for p in parsed)
        if has_any_ts:
            ch_counts: Counter[tuple[str, str]] = Counter()
            for p in parsed:
                for ch in p.ts_val_stats.keys():
                    ch_counts[ch] += 1
            min_ch = 1 if n < 50 else max(2, int(0.01 * n))
            channels = sorted(ch for ch, cnt in ch_counts.items() if cnt >= min_ch)
            if not channels:
                channels = sorted(ch_counts.keys())
            self._ts_channels = channels
            self._ts_active = True

            raw_ts, ts_w30, ts_w180 = self._build_raw_ts_values_and_weights(parsed)
            raw_ts_names = [
                f"ts__{s}__{ch}__{st}" for s, ch in channels for st in _TS_VAL_STAT_NAMES_V2
            ]
            self._ts_val_scaler.fit_transform(raw_ts, drop_constant=True)
            Z_ts_full = self._ts_val_scaler.transform_full(raw_ts)

            # Fold-local cross-channel MAR clinical value imputation for longitudinal_ts
            # (strictly clinical values -> clinical values; ZERO missingness indicators added here,
            # preserving M-bias collider isolation in the separate "cadence" block).
            n_stat = len(_TS_VAL_STAT_NAMES_V2)
            n_ch = len(channels)
            self._ts_mar_active = False
            self._ts_mar_cols = ()
            self._ts_mar_uses_manual = False
            if self.mar_impute_ts and n_ch >= 1:
                rec_med_idx = [ch_i * n_stat + _TS_IDX_RECENT_MEDIAN for ch_i in range(n_ch)]
                M_rec_raw = raw_ts[:, rec_med_idx]
                miss_cnts = np.sum(~np.isfinite(M_rec_raw), axis=0)
                has_partial_miss = bool(np.any((miss_cnts > 0) & (miss_cnts < n)))
                d_man_clin = int(self._manual_metadata.get("manual_n_raw", 0))
                if has_partial_miss and (n_ch + d_man_clin >= 2):
                    if d_man_clin > 0 and Z_manual.shape[1] >= d_man_clin:
                        X_mar_in = np.hstack([M_rec_raw, Z_manual[:, :d_man_clin]])
                        self._ts_mar_uses_manual = True
                    else:
                        X_mar_in = M_rec_raw
                        self._ts_mar_uses_manual = False
                    Z_mar_tr, _ = self._ts_mar_scaler.fit_transform(
                        X_mar_in, add_missing_indicators=False
                    )
                    mar_ch_cols = tuple(
                        int(c_j) for c_j in self._ts_mar_scaler.mar_imputed_cols if int(c_j) < n_ch
                    )
                    if mar_ch_cols:
                        self._ts_mar_active = True
                        self._ts_mar_cols = mar_ch_cols
                        for ch_i in mar_ch_cols:
                            Z_ts_full[:, ch_i * n_stat + _TS_IDX_RECENT_MEDIAN] = Z_mar_tr[:, ch_i]

            Z_ts_base = np.ascontiguousarray(
                Z_ts_full[:, self._ts_val_scaler.keep_mask], dtype=np.float64
            )
            ts_names = [
                nm for nm, keep in zip(raw_ts_names, self._ts_val_scaler.keep_mask, strict=True) if keep
            ]

            # Append index-anchored decayed deviations (exp(d_last / tau) * z_rec_avg)
            rec_idx_cols: list[np.ndarray] = []
            rec_idx_keep: list[tuple[int, int]] = []
            rec_idx_names: list[str] = []
            for ch_i, (s_nm, ch_nm) in enumerate(channels):
                base = ch_i * n_stat
                r30_col = np.clip(ts_w30[:, ch_i] * Z_ts_full[:, base + _TS_IDX_REC30_AVG], -self.clip_value, self.clip_value)
                if float(np.std(r30_col)) > 1e-8:
                    rec_idx_cols.append(r30_col[:, None])
                    rec_idx_keep.append((ch_i, 0))
                    rec_idx_names.append(f"ts__{s_nm}__{ch_nm}__rec30_idx")
                r180_col = np.clip(ts_w180[:, ch_i] * Z_ts_full[:, base + _TS_IDX_REC180_AVG], -self.clip_value, self.clip_value)
                if float(np.std(r180_col)) > 1e-8:
                    rec_idx_cols.append(r180_col[:, None])
                    rec_idx_keep.append((ch_i, 1))
                    rec_idx_names.append(f"ts__{s_nm}__{ch_nm}__rec180_idx")

            self._ts_rec_idx_keep = rec_idx_keep
            if rec_idx_cols:
                Z_ts = np.hstack([Z_ts_base] + rec_idx_cols) if Z_ts_base.shape[1] > 0 else np.hstack(rec_idx_cols)
                self._ts_feat_names = ts_names + rec_idx_names
            else:
                Z_ts = Z_ts_base
                self._ts_feat_names = ts_names
        else:
            self._ts_active = False
            self._ts_channels = []
            self._ts_rec_idx_keep = []
            Z_ts = np.zeros((n, 0), dtype=np.float64)
            self._ts_feat_names = []

        # --- Block 3: text_numeric (pure dynamically discovered narrative numbers) ---
        has_any_notes = self._has_histories and any(p.n_notes > 0 for p in parsed)
        if has_any_notes:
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
                for k in p.text_num_val_stats.keys():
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
                # Indices in _TEXT_NUM_VAL_STAT_NAMES_V2: last=0, mean=1, slope30=8, late_minus_early=10
                stat_cols = (0, 1, 8, 10) if is_multi else (0,)
                valid = np.array([k in p.text_num_val_stats for p in parsed], dtype=bool)
                if int(np.sum(valid)) < min_nk:
                    continue
                any_varies = float(np.std(valid.astype(np.float64))) > 1e-12
                sig_parts: list[np.ndarray] = []
                for si in stat_cols:
                    vals = np.array(
                        [p.text_num_val_stats[k][si] if k in p.text_num_val_stats else math.nan for p in parsed],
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
            if final_keys:
                self._tn_active = True
                raw_tn, tn_w30, tn_w180 = self._build_raw_tn_values_and_weights(parsed)
                raw_tn_names: list[str] = []
                key_bases: list[int] = []
                offset = 0
                for k, is_multi in self._text_num_keys:
                    key_bases.append(offset)
                    if is_multi:
                        raw_tn_names.extend(f"note_num__{k}__{st}" for st in _TEXT_NUM_VAL_STAT_NAMES_V2)
                        offset += len(_TEXT_NUM_VAL_STAT_NAMES_V2)
                    else:
                        raw_tn_names.extend((f"note_num__{k}__last", f"note_num__{k}__slog_last"))
                        offset += 2
                self._tn_key_base_col = key_bases

                Z_tn_base = self._tn_val_scaler.fit_transform(raw_tn, drop_constant=True)
                Z_tn_full = self._tn_val_scaler.transform_full(raw_tn)
                tn_names = [
                    nm for nm, keep in zip(raw_tn_names, self._tn_val_scaler.keep_mask, strict=True) if keep
                ]

                tn_rec_cols: list[np.ndarray] = []
                tn_rec_keep: list[tuple[int, int]] = []
                tn_rec_names: list[str] = []
                for ki, (k, is_multi) in enumerate(self._text_num_keys):
                    base = key_bases[ki]
                    c30 = base + (_TN_IDX_REC30_AVG if is_multi else 0)
                    c180 = base + (_TN_IDX_REC180_AVG if is_multi else 0)
                    r30_c = np.clip(tn_w30[:, ki] * Z_tn_full[:, c30], -self.clip_value, self.clip_value)
                    if float(np.std(r30_c)) > 1e-8:
                        tn_rec_cols.append(r30_c[:, None])
                        tn_rec_keep.append((ki, 0))
                        tn_rec_names.append(f"note_num__{k}__rec30_idx")
                    r180_c = np.clip(tn_w180[:, ki] * Z_tn_full[:, c180], -self.clip_value, self.clip_value)
                    if float(np.std(r180_c)) > 1e-8:
                        tn_rec_cols.append(r180_c[:, None])
                        tn_rec_keep.append((ki, 1))
                        tn_rec_names.append(f"note_num__{k}__rec180_idx")

                self._tn_rec_idx_keep = tn_rec_keep
                if tn_rec_cols:
                    Z_tn = np.hstack([Z_tn_base] + tn_rec_cols) if Z_tn_base.shape[1] > 0 else np.hstack(tn_rec_cols)
                    self._tn_feat_names = tn_names + tn_rec_names
                else:
                    Z_tn = Z_tn_base
                    self._tn_feat_names = tn_names
            else:
                self._tn_active = False
                self._tn_rec_idx_keep = []
                self._tn_key_base_col = []
                Z_tn = np.zeros((n, 0), dtype=np.float64)
                self._tn_feat_names = []
        else:
            self._tn_active = False
            self._note_types = []
            self._text_num_keys = []
            self._tn_rec_idx_keep = []
            self._tn_key_base_col = []
            Z_tn = np.zeros((n, 0), dtype=np.float64)
            self._tn_feat_names = []

        # --- Blocks 4 & 5 (+ optional high-dim sparse): text_embed_sem, text_embed_drift ---
        Z_emb_sem, Z_emb_drift, Z_emb_sparse = self._fit_neural_blocks(
            histories if self._has_histories else None,
            n,
            neural_batch=_neural_batch,
        )

        # --- Blocks 6, 7, 8: text_svd, text_temporal, text_lexical ---
        chosen_terms: list[str] = []
        chosen_df: list[int] = []
        chosen_sym_ids = np.zeros(0, dtype=np.int64)
        local_raw_csr: _SplitRawCSRV2 | None = None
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
                    if p.novel_late_token_counts:
                        sym_set_local.update(p.novel_late_token_counts.keys())
                    if p.intra_early_token_counts:
                        sym_set_local.update(p.intra_early_token_counts.keys())
                    if p.intra_late_token_counts:
                        sym_set_local.update(p.intra_late_token_counts.keys())
                local_symbols = tuple(sorted(sym_set_local))
                local_s2i = {tok: j for j, tok in enumerate(local_symbols)}
                local_raw_csr = _build_split_raw_csr_v2(parsed, local_s2i, len(local_symbols))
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

            self._text_has_temporal_span = sum(
                1 for p in parsed if (p.has_temporal_span or p.has_long_intra_span)
            ) >= max(2, int(0.02 * n))
            last_days = np.array([p.last_note_day for p in parsed if p.n_notes > 0], dtype=np.float64)
            has_day_variation = bool(last_days.size >= 2 and float(np.std(last_days)) > 1e-6)
            self._text_has_recency = self._text_has_temporal_span or has_day_variation

            all_tf = (
                local_raw_csr.all_log_tf[:, chosen_sym_ids]
                if local_row_idx is None
                else local_raw_csr.all_log_tf[local_row_idx][:, chosen_sym_ids]
            ).tocsr()
            M_all = _csr_apply_idf_and_l2(all_tf, self._idf)

            if self._text_has_recency:
                note_tf, local_note_ptr = _slice_split_notes_v2(
                    local_raw_csr, local_row_idx, chosen_sym_ids
                )
                M_note_tfidf = _csr_apply_idf_and_l2(note_tf, self._idf)
                P_short, P_long = _build_note_recency_pools(parsed, local_note_ptr)
                M_rec30 = (P_short @ M_note_tfidf).tocsr()
                M_rec180 = (P_long @ M_note_tfidf).tocsr()
            else:
                M_note_tfidf = None
                local_note_ptr = np.zeros(n + 1, dtype=np.int64)
                M_rec30 = M_rec180 = None

            if self._text_has_temporal_span:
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
                M_early = _csr_apply_idf_and_l2(early_tf, self._idf)
                M_late = _csr_apply_idf_and_l2(late_tf, self._idf)
                M_delta = (M_late - M_early).tocsr()
                if local_raw_csr.novel_late_log_tf is not None:
                    novel_tf = (
                        local_raw_csr.novel_late_log_tf[:, chosen_sym_ids]
                        if local_row_idx is None
                        else local_raw_csr.novel_late_log_tf[local_row_idx][:, chosen_sym_ids]
                    ).tocsr()
                    M_novel = _csr_apply_idf_and_l2(novel_tf, self._idf)
                else:
                    M_novel = None
            else:
                M_delta = None
                M_novel = None

            # --- Block 6: text_svd ---
            svd_parts: list[np.ndarray] = []
            svd_names: list[str] = []

            self._svd_lex_mu, self._svd_lex_proj, S_lex = _fit_deterministic_centered_svd_sparse(
                M_all, self.svd_lexical_dim
            )
            if S_lex.shape[1] > 0:
                Z_s_lex, self._svd_lex_mean, self._svd_lex_rms = _rms_standardize_fit(
                    S_lex, clip_value=self.clip_value
                )
                svd_parts.append(Z_s_lex)
                svd_names.extend(f"text_svd__lex_{j:02d}" for j in range(Z_s_lex.shape[1]))

            if self._text_has_recency and M_rec30 is not None and self.svd_rec30_dim > 0:
                self._svd_rec30_mu, self._svd_rec30_proj, S_r30 = _fit_deterministic_centered_svd_sparse(
                    M_rec30, self.svd_rec30_dim
                )
                if S_r30.shape[1] > 0:
                    Z_s_r30, self._svd_rec30_mean, self._svd_rec30_rms = _rms_standardize_fit(
                        S_r30, clip_value=self.clip_value
                    )
                    svd_parts.append(Z_s_r30)
                    svd_names.extend(f"text_svd__rec30_{j:02d}" for j in range(Z_s_r30.shape[1]))

            if self._text_has_recency and M_rec180 is not None and self.svd_rec180_dim > 0:
                self._svd_rec180_mu, self._svd_rec180_proj, S_r180 = _fit_deterministic_centered_svd_sparse(
                    M_rec180, self.svd_rec180_dim
                )
                if S_r180.shape[1] > 0:
                    Z_s_r180, self._svd_rec180_mean, self._svd_rec180_rms = _rms_standardize_fit(
                        S_r180, clip_value=self.clip_value
                    )
                    svd_parts.append(Z_s_r180)
                    svd_names.extend(f"text_svd__rec180_{j:02d}" for j in range(Z_s_r180.shape[1]))

            if self._text_has_temporal_span and M_delta is not None and self.svd_delta_dim > 0:
                self._svd_delta_mu, self._svd_delta_proj, S_del = _fit_deterministic_centered_svd_sparse(
                    M_delta, self.svd_delta_dim
                )
                if S_del.shape[1] > 0:
                    Z_s_del, self._svd_delta_mean, self._svd_delta_rms = _rms_standardize_fit(
                        S_del, clip_value=self.clip_value
                    )
                    svd_parts.append(Z_s_del)
                    svd_names.extend(f"text_svd__delta_{j:02d}" for j in range(Z_s_del.shape[1]))

            if self._text_has_temporal_span and M_novel is not None and self.svd_novel_dim > 0 and M_novel.nnz > 0:
                self._svd_novel_mu, self._svd_novel_proj, S_nov = _fit_deterministic_centered_svd_sparse(
                    M_novel, self.svd_novel_dim
                )
                if S_nov.shape[1] > 0:
                    Z_s_nov, self._svd_novel_mean, self._svd_novel_rms = _rms_standardize_fit(
                        S_nov, clip_value=self.clip_value
                    )
                    svd_parts.append(Z_s_nov)
                    svd_names.extend(f"text_svd__novel_{j:02d}" for j in range(Z_s_nov.shape[1]))

            Z_svd = np.hstack(svd_parts) if svd_parts else np.zeros((n, 0), dtype=np.float64)
            self._svd_feat_names = svd_names

            # --- Block 8: text_lexical ---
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
                Z_lex, self._lex_mean, self._lex_scale = _soft_standardize_fit(
                    X_lex_cand[:, kept_local], clip_value=self.clip_value
                )
            else:
                self._lex_col_idx = []
                self._lex_feat_names = []
                Z_lex = np.zeros((n, 0), dtype=np.float64)

            # --- Block 7: text_temporal ---
            temp_parts: list[np.ndarray] = []
            temp_names: list[str] = []
            if self._text_has_recency and M_rec30 is not None and M_rec180 is not None:
                r30_vars = _sparse_col_variance(M_rec30)
                r30_idx = sorted(
                    (j for j in range(len(chosen_terms)) if r30_vars[j] > 1e-10),
                    key=lambda j: (-float(r30_vars[j]), chosen_terms[j]),
                )[: self.max_temporal_rec30_features]
                if r30_idx:
                    X_r30 = M_rec30[:, r30_idx].toarray()
                    rn30 = [f"trec30__{chosen_terms[j]}" for j in r30_idx]
                    kr30, rn30 = _deduplicate_prefix_cols(X_r30, list(range(len(r30_idx))), rn30)
                    self._temp_rec30_idx = [r30_idx[p] for p in kr30]
                    temp_parts.append(X_r30[:, kr30])
                    temp_names.extend(rn30)

                r180_vars = _sparse_col_variance(M_rec180)
                r180_idx = sorted(
                    (j for j in range(len(chosen_terms)) if r180_vars[j] > 1e-10),
                    key=lambda j: (-float(r180_vars[j]), chosen_terms[j]),
                )[: self.max_temporal_rec180_features]
                if r180_idx:
                    X_r180 = M_rec180[:, r180_idx].toarray()
                    rn180 = [f"trec180__{chosen_terms[j]}" for j in r180_idx]
                    kr180, rn180 = _deduplicate_prefix_cols(X_r180, list(range(len(r180_idx))), rn180)
                    # Filter out rec180 cols nearly collinear with their rec30 twin
                    r30_map = {col: pos for pos, col in enumerate(self._temp_rec30_idx)}
                    X_r30_kept = temp_parts[0] if self._temp_rec30_idx else None
                    final_kr180: list[int] = []
                    final_rn180: list[str] = []
                    for pos_loc, nm in zip(kr180, rn180, strict=True):
                        orig_j = r180_idx[pos_loc]
                        keep_col = True
                        if X_r30_kept is not None and orig_j in r30_map:
                            v1 = X_r30_kept[:, r30_map[orig_j]]
                            v2 = X_r180[:, pos_loc]
                            v1c = v1 - float(np.mean(v1))
                            v2c = v2 - float(np.mean(v2))
                            denom = float(np.linalg.norm(v1c) * np.linalg.norm(v2c))
                            if denom > 1e-12 and abs(float(np.dot(v1c, v2c))) / denom >= 0.995:
                                keep_col = False
                        if keep_col:
                            final_kr180.append(pos_loc)
                            final_rn180.append(nm)
                    self._temp_rec180_idx = [r180_idx[p] for p in final_kr180]
                    if final_kr180:
                        temp_parts.append(X_r180[:, final_kr180])
                        temp_names.extend(final_rn180)

            if self._text_has_temporal_span and M_delta is not None:
                delta_vars = _sparse_col_variance(M_delta)
                delta_idx = sorted(
                    (j for j in range(len(chosen_terms)) if delta_vars[j] > 1e-10),
                    key=lambda j: (-float(delta_vars[j]), chosen_terms[j]),
                )[: self.max_temporal_delta_features]
                if delta_idx:
                    X_d = M_delta[:, delta_idx].toarray()
                    dn = [f"tdelta__{chosen_terms[j]}" for j in delta_idx]
                    kd, dn = _deduplicate_prefix_cols(X_d, list(range(len(delta_idx))), dn)
                    self._temp_delta_idx = [delta_idx[p] for p in kd]
                    temp_parts.append(X_d[:, kd])
                    temp_names.extend(dn)

                if M_novel is not None and self.max_temporal_novel_features > 0 and M_novel.nnz > 0:
                    nov_vars = _sparse_col_variance(M_novel)
                    nov_idx = sorted(
                        (j for j in range(len(chosen_terms)) if nov_vars[j] > 1e-10),
                        key=lambda j: (-float(nov_vars[j]), chosen_terms[j]),
                    )[: self.max_temporal_novel_features]
                    if nov_idx:
                        X_nv = M_novel[:, nov_idx].toarray()
                        nn_v = [f"tnovel__{chosen_terms[j]}" for j in nov_idx]
                        knv, nn_v = _deduplicate_prefix_cols(X_nv, list(range(len(nov_idx))), nn_v)
                        self._temp_novel_idx = [nov_idx[p] for p in knv]
                        temp_parts.append(X_nv[:, knv])
                        temp_names.extend(nn_v)

                if self.max_temporal_peak_features > 0 and M_note_tfidf is not None:
                    peak_vars, _ = _compute_peak_stats_and_matrix(M_note_tfidf, local_note_ptr, M_all)
                    peak_idx = sorted(
                        (j for j in range(len(chosen_terms)) if peak_vars[j] > 1e-10),
                        key=lambda j: (-float(peak_vars[j]), chosen_terms[j]),
                    )[: self.max_temporal_peak_features]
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

            if temp_parts:
                Z_temp, self._temp_mean, self._temp_scale = _soft_standardize_fit(
                    np.hstack(temp_parts), clip_value=self.clip_value
                )
                self._temp_feat_names = temp_names
            else:
                Z_temp = np.zeros((n, 0), dtype=np.float64)
                self._temp_feat_names = []
        else:
            self._text_active = False
            Z_svd = np.zeros((n, 0), dtype=np.float64)
            Z_temp = np.zeros((n, 0), dtype=np.float64)
            Z_lex = np.zeros((n, 0), dtype=np.float64)
            self._svd_feat_names = []
            self._temp_feat_names = []
            self._lex_feat_names = []

        # --- Block 9: cadence (ALL visit/note/lab/vital/PRO utilization, counts, spans, bursts) ---
        if has_any_ts or has_any_notes:
            self._cad_active = True
            self._cad_has_ts = has_any_ts
            self._cad_has_notes = has_any_notes
            raw_cad, raw_cad_names, upper_cols = self._build_raw_cadence_matrix(parsed)
            Z_cad = self._cad_scaler.fit_transform(
                raw_cad, drop_constant=True, upper_impute_cols=upper_cols
            )
            self._cad_feat_names = [
                nm for nm, keep in zip(raw_cad_names, self._cad_scaler.keep_mask, strict=True) if keep
            ]
        else:
            self._cad_active = False
            self._cad_has_ts = False
            self._cad_has_notes = False
            Z_cad = np.zeros((n, 0), dtype=np.float64)
            self._cad_feat_names = []

        self._fitted = True
        return self._pack_blocks(
            Z_manual, Z_ts, Z_tn, Z_emb_sem, Z_emb_drift, Z_svd, Z_temp, Z_lex, Z_cad,
            Z_emb_sparse=Z_emb_sparse,
        )

    def _pack_blocks(
        self,
        Z_manual: np.ndarray,
        Z_ts: np.ndarray,
        Z_tn: np.ndarray,
        Z_emb_sem: np.ndarray,
        Z_emb_drift: np.ndarray,
        Z_svd: np.ndarray,
        Z_temp: np.ndarray,
        Z_lex: np.ndarray,
        Z_cad: np.ndarray,
        *,
        Z_emb_sparse: np.ndarray | None = None,
    ) -> BlockFeaturesV2:
        blocks = {
            "manual": np.ascontiguousarray(Z_manual, dtype=np.float64),
            "longitudinal_ts": np.ascontiguousarray(Z_ts, dtype=np.float64),
            "text_numeric": np.ascontiguousarray(Z_tn, dtype=np.float64),
            "text_embed_sem": np.ascontiguousarray(Z_emb_sem, dtype=np.float64),
            "text_embed_drift": np.ascontiguousarray(Z_emb_drift, dtype=np.float64),
            "text_svd": np.ascontiguousarray(Z_svd, dtype=np.float64),
            "text_temporal": np.ascontiguousarray(Z_temp, dtype=np.float64),
            "text_lexical": np.ascontiguousarray(Z_lex, dtype=np.float64),
            "cadence": np.ascontiguousarray(Z_cad, dtype=np.float64),
        }
        fnames = {
            "manual": list(self._manual_feat_names),
            "longitudinal_ts": list(self._ts_feat_names),
            "text_numeric": list(self._tn_feat_names),
            "text_embed_sem": list(self._embed_sem_feat_names),
            "text_embed_drift": list(self._embed_drift_feat_names),
            "text_svd": list(self._svd_feat_names),
            "text_temporal": list(self._temp_feat_names),
            "text_lexical": list(self._lex_feat_names),
            "cadence": list(self._cad_feat_names),
        }
        block_order = CANONICAL_BLOCK_ORDER_V2
        highdim_blocks = HIGHDIM_BLOCKS_V2
        if self._embed_sparse_block_name is not None and Z_emb_sparse is not None:
            sp_nm = self._embed_sparse_block_name
            blocks[sp_nm] = np.ascontiguousarray(Z_emb_sparse, dtype=np.float64)
            fnames[sp_nm] = list(self._embed_sparse_feat_names)
            block_order = (
                "manual",
                "longitudinal_ts",
                "text_numeric",
                "text_embed_sem",
                "text_embed_drift",
                "text_svd",
                sp_nm,
                "text_temporal",
                "text_lexical",
                "cadence",
            )
            highdim_blocks = (sp_nm,) + HIGHDIM_BLOCKS_V2
        meta = dict(self._manual_metadata)
        meta["ts_channels"] = tuple(self._ts_channels)
        meta["text_numeric_keys"] = tuple(k for k, _ in self._text_num_keys)
        meta["note_types"] = tuple(self._note_types)
        meta["recency_taus"] = self.recency_taus
        meta["compact_blocks"] = COMPACT_BLOCKS_V2
        meta["highdim_blocks"] = highdim_blocks
        meta["cadence_blocks"] = CADENCE_BLOCKS_V2
        meta["has_note_embedder"] = self.note_embedder is not None
        return BlockFeaturesV2(
            blocks=blocks,
            feature_names=fnames,
            block_order=block_order,
            metadata=meta,
        )

    def fit(
        self,
        X_manual: np.ndarray | None,
        histories: Sequence[Any] | None,
        feature_names: tuple[str, ...] | None = None,
        *,
        _parsed: Sequence[_ParsedPatientV2] | None = None,
    ) -> MultimodalLongitudinalFeaturizerV2:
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
        _parsed: Sequence[_ParsedPatientV2] | None = None,
    ) -> BlockFeaturesV2:
        return self._fit_and_transform_internal(
            X_manual, histories, feature_names=feature_names, _parsed=_parsed
        )

    def _transform_internal(
        self,
        X_manual: np.ndarray | None,
        histories: Sequence[Any] | None,
        *,
        _parsed: Sequence[_ParsedPatientV2] | None = None,
        _raw_csr: _SplitRawCSRV2 | None = None,
        _row_idx: np.ndarray | None = None,
        _sym_to_id: Mapping[str, int] | None = None,
        _neural_batch: Any = None,
    ) -> BlockFeaturesV2:
        if not self._fitted:
            raise RuntimeError("MultimodalLongitudinalFeaturizerV2 must be fitted before transform()")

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

        if n == 0:
            if self._has_manual and Xm is None:
                raise ValueError("Featurizer was fitted with X_manual, but X_manual=None in transform()")
            if (self._ts_active or self._tn_active or self._text_active or self._cad_active) and (
                _parsed is None and histories is None
            ):
                raise ValueError("Featurizer was fitted with histories, but histories=None in transform()")
            z_sp = (
                np.zeros((0, len(self._embed_sparse_feat_names)), dtype=np.float64)
                if self._embed_sparse_block_name is not None
                else None
            )
            return self._pack_blocks(
                np.zeros((0, len(self._manual_feat_names)), dtype=np.float64),
                np.zeros((0, len(self._ts_feat_names)), dtype=np.float64),
                np.zeros((0, len(self._tn_feat_names)), dtype=np.float64),
                np.zeros((0, len(self._embed_sem_feat_names)), dtype=np.float64),
                np.zeros((0, len(self._embed_drift_feat_names)), dtype=np.float64),
                np.zeros((0, len(self._svd_feat_names)), dtype=np.float64),
                np.zeros((0, len(self._temp_feat_names)), dtype=np.float64),
                np.zeros((0, len(self._lex_feat_names)), dtype=np.float64),
                np.zeros((0, len(self._cad_feat_names)), dtype=np.float64),
                Z_emb_sparse=z_sp,
            )

        if self._has_manual:
            if Xm is None:
                raise ValueError("Featurizer was fitted with X_manual, but X_manual=None in transform()")
            Z_manual = self._manual_scaler.transform(Xm)
        else:
            Z_manual = np.zeros((n, 0), dtype=np.float64)

        need_parsed = self._ts_active or self._tn_active or self._text_active or self._cad_active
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

        # Block 2: longitudinal_ts
        if self._ts_active:
            raw_ts, ts_w30, ts_w180 = self._build_raw_ts_values_and_weights(parsed)
            Z_ts_full = self._ts_val_scaler.transform_full(raw_ts)
            if self._ts_mar_active and self._ts_mar_cols:
                n_stat = len(_TS_VAL_STAT_NAMES_V2)
                n_ch = len(self._ts_channels)
                rec_med_idx = [ch_i * n_stat + _TS_IDX_RECENT_MEDIAN for ch_i in range(n_ch)]
                M_rec_raw = raw_ts[:, rec_med_idx]
                if self._ts_mar_uses_manual:
                    d_man_clin = int(self._manual_metadata.get("manual_n_raw", 0))
                    X_mar_in = np.hstack([M_rec_raw, Z_manual[:, :d_man_clin]])
                else:
                    X_mar_in = M_rec_raw
                Z_mar_tr = self._ts_mar_scaler.transform(X_mar_in)
                for ch_i in self._ts_mar_cols:
                    Z_ts_full[:, ch_i * n_stat + _TS_IDX_RECENT_MEDIAN] = Z_mar_tr[:, ch_i]
            Z_ts_base = np.ascontiguousarray(Z_ts_full[:, self._ts_val_scaler.keep_mask], dtype=np.float64)
            if self._ts_rec_idx_keep:
                n_stat = len(_TS_VAL_STAT_NAMES_V2)
                rec_cols: list[np.ndarray] = []
                for ch_i, which in self._ts_rec_idx_keep:
                    base = ch_i * n_stat
                    if which == 0:
                        col = np.clip(ts_w30[:, ch_i] * Z_ts_full[:, base + _TS_IDX_REC30_AVG], -self.clip_value, self.clip_value)
                    else:
                        col = np.clip(ts_w180[:, ch_i] * Z_ts_full[:, base + _TS_IDX_REC180_AVG], -self.clip_value, self.clip_value)
                    rec_cols.append(col[:, None])
                Z_ts = np.hstack([Z_ts_base] + rec_cols) if Z_ts_base.shape[1] > 0 else np.hstack(rec_cols)
            else:
                Z_ts = Z_ts_base
        else:
            Z_ts = np.zeros((n, 0), dtype=np.float64)

        # Block 3: text_numeric
        if self._tn_active:
            raw_tn, tn_w30, tn_w180 = self._build_raw_tn_values_and_weights(parsed)
            Z_tn_full = self._tn_val_scaler.transform_full(raw_tn)
            Z_tn_base = np.ascontiguousarray(Z_tn_full[:, self._tn_val_scaler.keep_mask], dtype=np.float64)
            if self._tn_rec_idx_keep:
                rec_cols_tn: list[np.ndarray] = []
                for ki, which in self._tn_rec_idx_keep:
                    is_multi = self._text_num_keys[ki][1]
                    base = self._tn_key_base_col[ki]
                    if which == 0:
                        cidx = base + (_TN_IDX_REC30_AVG if is_multi else 0)
                        col = np.clip(tn_w30[:, ki] * Z_tn_full[:, cidx], -self.clip_value, self.clip_value)
                    else:
                        cidx = base + (_TN_IDX_REC180_AVG if is_multi else 0)
                        col = np.clip(tn_w180[:, ki] * Z_tn_full[:, cidx], -self.clip_value, self.clip_value)
                    rec_cols_tn.append(col[:, None])
                Z_tn = np.hstack([Z_tn_base] + rec_cols_tn) if Z_tn_base.shape[1] > 0 else np.hstack(rec_cols_tn)
            else:
                Z_tn = Z_tn_base
        else:
            Z_tn = np.zeros((n, 0), dtype=np.float64)

        # Blocks 4 & 5 (+ optional high-dim sparse): neural clinical embeddings
        Z_emb_sem, Z_emb_drift, Z_emb_sparse = self._transform_neural_blocks(
            histories, n, neural_batch=_neural_batch
        )

        # Blocks 6, 7, 8: text_svd, text_temporal, text_lexical
        if self._text_active:
            v_len = len(self._vocab_terms)
            use_cached_csr = _raw_csr is not None and _sym_to_id is not None
            if use_cached_csr:
                assert _raw_csr is not None and _sym_to_id is not None
                col_ids = np.array([_sym_to_id[tok] for tok in self._vocab_terms], dtype=np.int64)
                local_tr_csr = _raw_csr
                local_tr_rows = _row_idx
            else:
                local_tr_csr = _build_split_raw_csr_v2(parsed, self._vocab, v_len)
                col_ids = np.arange(v_len, dtype=np.int64)
                local_tr_rows = None

            all_tf = (
                local_tr_csr.all_log_tf[:, col_ids]
                if local_tr_rows is None
                else local_tr_csr.all_log_tf[local_tr_rows][:, col_ids]
            ).tocsr()
            M_all = _csr_apply_idf_and_l2(all_tf, self._idf)

            if self._text_has_recency:
                note_tf, local_note_ptr = _slice_split_notes_v2(local_tr_csr, local_tr_rows, col_ids)
                M_note_tfidf = _csr_apply_idf_and_l2(note_tf, self._idf)
                P_short, P_long = _build_note_recency_pools(parsed, local_note_ptr)
                M_rec30 = (P_short @ M_note_tfidf).tocsr()
                M_rec180 = (P_long @ M_note_tfidf).tocsr()
            else:
                M_note_tfidf = None
                local_note_ptr = np.zeros(n + 1, dtype=np.int64)
                M_rec30 = M_rec180 = None

            if self._text_has_temporal_span:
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
                M_early = _csr_apply_idf_and_l2(early_tf, self._idf)
                M_late = _csr_apply_idf_and_l2(late_tf, self._idf)
                M_delta = (M_late - M_early).tocsr()
                if local_tr_csr.novel_late_log_tf is not None:
                    novel_tf = (
                        local_tr_csr.novel_late_log_tf[:, col_ids]
                        if local_tr_rows is None
                        else local_tr_csr.novel_late_log_tf[local_tr_rows][:, col_ids]
                    ).tocsr()
                    M_novel = _csr_apply_idf_and_l2(novel_tf, self._idf)
                else:
                    M_novel = None
            else:
                M_delta = None
                M_novel = None

            svd_parts: list[np.ndarray] = []
            if self._svd_lex_proj.shape[1] > 0:
                S_lex = _transform_centered_svd_sparse(M_all, self._svd_lex_mu, self._svd_lex_proj)
                svd_parts.append(
                    _rms_standardize_transform(S_lex, self._svd_lex_mean, self._svd_lex_rms, clip_value=self.clip_value)
                )
            if self._text_has_recency and M_rec30 is not None and self._svd_rec30_proj.shape[1] > 0:
                S_r30 = _transform_centered_svd_sparse(M_rec30, self._svd_rec30_mu, self._svd_rec30_proj)
                svd_parts.append(
                    _rms_standardize_transform(S_r30, self._svd_rec30_mean, self._svd_rec30_rms, clip_value=self.clip_value)
                )
            if self._text_has_recency and M_rec180 is not None and self._svd_rec180_proj.shape[1] > 0:
                S_r180 = _transform_centered_svd_sparse(M_rec180, self._svd_rec180_mu, self._svd_rec180_proj)
                svd_parts.append(
                    _rms_standardize_transform(S_r180, self._svd_rec180_mean, self._svd_rec180_rms, clip_value=self.clip_value)
                )
            if self._text_has_temporal_span and M_delta is not None and self._svd_delta_proj.shape[1] > 0:
                S_del = _transform_centered_svd_sparse(M_delta, self._svd_delta_mu, self._svd_delta_proj)
                svd_parts.append(
                    _rms_standardize_transform(S_del, self._svd_delta_mean, self._svd_delta_rms, clip_value=self.clip_value)
                )
            if self._text_has_temporal_span and M_novel is not None and self._svd_novel_proj.shape[1] > 0:
                S_nov = _transform_centered_svd_sparse(M_novel, self._svd_novel_mu, self._svd_novel_proj)
                svd_parts.append(
                    _rms_standardize_transform(S_nov, self._svd_novel_mean, self._svd_novel_rms, clip_value=self.clip_value)
                )
            Z_svd = np.hstack(svd_parts) if svd_parts else np.zeros((n, 0), dtype=np.float64)

            if self._lex_col_idx:
                X_lex_raw = M_all[:, self._lex_col_idx].toarray()
                Z_lex = _soft_standardize_transform(
                    X_lex_raw, self._lex_mean, self._lex_scale, clip_value=self.clip_value
                )
            else:
                Z_lex = np.zeros((n, 0), dtype=np.float64)

            if self._temp_feat_names:
                t_parts: list[np.ndarray] = []
                if self._temp_rec30_idx and M_rec30 is not None:
                    t_parts.append(M_rec30[:, self._temp_rec30_idx].toarray())
                if self._temp_rec180_idx and M_rec180 is not None:
                    t_parts.append(M_rec180[:, self._temp_rec180_idx].toarray())
                if self._temp_delta_idx and M_delta is not None:
                    t_parts.append(M_delta[:, self._temp_delta_idx].toarray())
                if self._temp_novel_idx and M_novel is not None:
                    t_parts.append(M_novel[:, self._temp_novel_idx].toarray())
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

        # Block 9: cadence
        if self._cad_active:
            raw_cad, _, _ = self._build_raw_cadence_matrix(parsed)
            Z_cad = self._cad_scaler.transform(raw_cad)
        else:
            Z_cad = np.zeros((n, 0), dtype=np.float64)

        return self._pack_blocks(
            Z_manual, Z_ts, Z_tn, Z_emb_sem, Z_emb_drift, Z_svd, Z_temp, Z_lex, Z_cad,
            Z_emb_sparse=Z_emb_sparse,
        )

    def transform(
        self,
        X_manual: np.ndarray | None,
        histories: Sequence[Any] | None,
        *,
        _parsed: Sequence[_ParsedPatientV2] | None = None,
    ) -> BlockFeaturesV2:
        return self._transform_internal(X_manual, histories, _parsed=_parsed)

    def _valid_cache(self, study: Any, cache: StudyParseCacheV2 | None) -> StudyParseCacheV2 | None:
        if cache is not None and cache.matches(
            study,
            recency_taus=self.recency_taus,
            include_prefix_tokens=self.include_prefix_tokens,
            max_pre_scope=self.max_pre_scope,
            max_post_scope=self.max_post_scope,
            embedder_token=self._embedder_cache_token(),
            use_copy_forward_dedup=self.use_copy_forward_dedup,
        ):
            return cache
        return None

    def _slice_neural_cache(
        self, neural_cache: Any, *, split: str, idx: np.ndarray | None = None
    ) -> Any:
        if neural_cache is None:
            return None
        batch = neural_cache.ctx_embeds if split == "ctx" else neural_cache.q_embeds
        if batch is None:
            return None
        return batch if idx is None else batch.slice_rows(idx)

    def fit_transform_study(
        self,
        study: Any,
        *,
        cache: StudyParseCacheV2 | None = None,
    ) -> tuple[BlockFeaturesV2, BlockFeaturesV2]:
        """Fit strictly on study context split and transform (ctx, q) with exact 0.0 query leakage."""
        c = self._valid_cache(study, cache)
        fnames = study.manual_feature_names if study.manual_feature_names else None
        if c is not None:
            ctx_blocks = self._fit_and_transform_internal(
                study.X_manual_ctx,
                study.histories_ctx if c.neural_cache is None else None,
                feature_names=fnames,
                _parsed=c.ctx_parsed,
                _raw_csr=c.ctx_csr,
                _row_idx=None,
                _symbols=c.ctx_symbols,
                _sym_to_id=c.ctx_sym_to_id,
                _neural_batch=self._slice_neural_cache(c.neural_cache, split="ctx"),
            )
            q_blocks = self._transform_internal(
                study.X_manual_q,
                study.histories_q if c.neural_cache is None else None,
                _parsed=c.q_parsed,
                _raw_csr=c.q_csr,
                _row_idx=None,
                _sym_to_id=c.ctx_sym_to_id,
                _neural_batch=self._slice_neural_cache(c.neural_cache, split="q"),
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
        cache: StudyParseCacheV2 | None = None,
    ) -> tuple[BlockFeaturesV2, BlockFeaturesV2]:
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
                _neural_batch=self._slice_neural_cache(c.neural_cache, split="ctx", idx=tr_idx),
            )
            va_blocks = self._transform_internal(
                X_va,
                None,
                _parsed=p_va,
                _raw_csr=c.ctx_csr,
                _row_idx=va_idx,
                _sym_to_id=c.ctx_sym_to_id,
                _neural_batch=self._slice_neural_cache(c.neural_cache, split="ctx", idx=va_idx),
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
        cache: StudyParseCacheV2 | None = None,
    ) -> tuple[BlockFeaturesV2, BlockFeaturesV2, BlockFeaturesV2]:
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
                _neural_batch=self._slice_neural_cache(c.neural_cache, split="q"),
            )
        else:
            q_blocks = self.transform(study.X_manual_q, study.histories_q)
        return tr_blocks, va_blocks, q_blocks

    def export_fitted_state(self) -> dict[str, Any]:
        """Export pure-data fitted featurizer state (zero patient lists, zero pickle)."""
        if not self._fitted:
            raise RuntimeError("MultimodalLongitudinalFeaturizerV2 must be fitted before export_fitted_state()")
        embed_provider_state: dict[str, Any] | None = None
        if self._embed_fitted_provider is not None:
            if not hasattr(self._embed_fitted_provider, "export_fitted_state"):
                raise TypeError(
                    f"Fitted note embedder provider {type(self._embed_fitted_provider).__name__} does not implement export_fitted_state()"
                )
            embed_provider_state = self._embed_fitted_provider.export_fitted_state()
        elif self._embed_fitted_lightweight is not None:
            embed_provider_state = self._embed_fitted_lightweight.export_fitted_state()

        raw_slice = self._manual_metadata.get("manual_raw_slice", slice(0, 0))
        miss_slice = self._manual_metadata.get("manual_missing_indicator_slice", slice(0, 0))
        manual_meta_ser = {
            "manual_n_raw": int(self._manual_metadata.get("manual_n_raw", 0)),
            "manual_raw_slice": [int(raw_slice.start or 0), int(raw_slice.stop or 0)],
            "manual_missing_indicator_slice": [int(miss_slice.start or 0), int(miss_slice.stop or 0)],
            "manual_is_binary": [bool(v) for v in self._manual_metadata.get("manual_is_binary", ())],
            "manual_binary_indices": [int(v) for v in self._manual_metadata.get("manual_binary_indices", ())],
            "manual_continuous_indices": [int(v) for v in self._manual_metadata.get("manual_continuous_indices", ())],
            "manual_low_cardinality_indices": [int(v) for v in self._manual_metadata.get("manual_low_cardinality_indices", ())],
            "manual_missing_indicator_indices": [int(v) for v in self._manual_metadata.get("manual_missing_indicator_indices", ())],
            "manual_missing_source_cols": [int(v) for v in self._manual_metadata.get("manual_missing_source_cols", ())],
            "manual_mar_imputed_cols": [int(v) for v in self._manual_metadata.get("manual_mar_imputed_cols", ())],
            "manual_mar_loo_r2": {str(k): float(v) for k, v in self._manual_metadata.get("manual_mar_loo_r2", {}).items()},
        }
        return {
            "config": {
                "max_svd_vocab": int(self.max_svd_vocab),
                "svd_lexical_dim": int(self.svd_lexical_dim),
                "svd_rec30_dim": int(self.svd_rec30_dim),
                "svd_rec180_dim": int(self.svd_rec180_dim),
                "svd_delta_dim": int(self.svd_delta_dim),
                "svd_novel_dim": int(self.svd_novel_dim),
                "max_lexical_features": int(self.max_lexical_features),
                "max_temporal_rec30_features": int(self.max_temporal_rec30_features),
                "max_temporal_rec180_features": int(self.max_temporal_rec180_features),
                "max_temporal_delta_features": int(self.max_temporal_delta_features),
                "max_temporal_novel_features": int(self.max_temporal_novel_features),
                "max_temporal_peak_features": int(self.max_temporal_peak_features),
                "max_numeric_keys": int(self.max_numeric_keys),
                "min_numeric_key_fraction": float(self.min_numeric_key_fraction),
                "max_note_types": int(self.max_note_types),
                "min_df_fraction": float(self.min_df_fraction),
                "max_df_fraction": float(self.max_df_fraction),
                "recency_taus": [float(self.recency_taus[0]), float(self.recency_taus[1])],
                "max_pre_scope": int(self.max_pre_scope),
                "max_post_scope": int(self.max_post_scope),
                "mar_impute_manual": bool(self.mar_impute_manual),
                "mar_impute_ts": bool(self.mar_impute_ts),
                "mar_min_loo_r2": float(self.mar_min_loo_r2),
                "mar_min_obs": int(self.mar_min_obs),
                "mar_max_iter": int(self.mar_max_iter),
                "clip_value": float(self.clip_value),
                "include_prefix_tokens": bool(self.include_prefix_tokens),
                "embed_sem_mean_dim": int(self.embed_sem_mean_dim),
                "embed_sem_rec_dim": int(self.embed_sem_rec_dim),
                "embed_drift_svd_dim": int(self.embed_drift_svd_dim),
                "use_copy_forward_dedup": bool(self.use_copy_forward_dedup),
            },
            "has_manual": bool(self._has_manual),
            "has_histories": bool(self._has_histories),
            "manual_scaler": self._manual_scaler.export_fitted_state(),
            "manual_raw_names": list(self._manual_raw_names),
            "manual_feat_names": list(self._manual_feat_names),
            "manual_metadata": manual_meta_ser,
            "ts_active": bool(self._ts_active),
            "ts_channels": [[str(s), str(ch)] for s, ch in self._ts_channels],
            "ts_val_scaler": self._ts_val_scaler.export_fitted_state(),
            "ts_mar_active": bool(self._ts_mar_active),
            "ts_mar_cols": [int(c) for c in self._ts_mar_cols],
            "ts_mar_uses_manual": bool(self._ts_mar_uses_manual),
            "ts_mar_scaler": self._ts_mar_scaler.export_fitted_state(),
            "ts_rec_idx_keep": [[int(a), int(b)] for a, b in self._ts_rec_idx_keep],
            "ts_feat_names": list(self._ts_feat_names),
            "tn_active": bool(self._tn_active),
            "text_num_keys": [[str(k), bool(m)] for k, m in self._text_num_keys],
            "tn_val_scaler": self._tn_val_scaler.export_fitted_state(),
            "tn_rec_idx_keep": [[int(a), int(b)] for a, b in self._tn_rec_idx_keep],
            "tn_key_base_col": [int(x) for x in self._tn_key_base_col],
            "tn_feat_names": list(self._tn_feat_names),
            "embed_provider_state": embed_provider_state,
            "embed_sem_feat_names": list(self._embed_sem_feat_names),
            "embed_drift_feat_names": list(self._embed_drift_feat_names),
            "embed_sparse_block_name": self._embed_sparse_block_name,
            "embed_sparse_feat_names": list(self._embed_sparse_feat_names),
            "text_active": bool(self._text_active),
            "text_has_recency": bool(self._text_has_recency),
            "text_has_temporal_span": bool(self._text_has_temporal_span),
            "vocab_terms": list(self._vocab_terms),
            "idf": self._idf.copy(),
            "svd_lex_mu": self._svd_lex_mu.copy(),
            "svd_lex_proj": self._svd_lex_proj.copy(),
            "svd_lex_mean": self._svd_lex_mean.copy(),
            "svd_lex_rms": float(self._svd_lex_rms),
            "svd_rec30_mu": self._svd_rec30_mu.copy(),
            "svd_rec30_proj": self._svd_rec30_proj.copy(),
            "svd_rec30_mean": self._svd_rec30_mean.copy(),
            "svd_rec30_rms": float(self._svd_rec30_rms),
            "svd_rec180_mu": self._svd_rec180_mu.copy(),
            "svd_rec180_proj": self._svd_rec180_proj.copy(),
            "svd_rec180_mean": self._svd_rec180_mean.copy(),
            "svd_rec180_rms": float(self._svd_rec180_rms),
            "svd_delta_mu": self._svd_delta_mu.copy(),
            "svd_delta_proj": self._svd_delta_proj.copy(),
            "svd_delta_mean": self._svd_delta_mean.copy(),
            "svd_delta_rms": float(self._svd_delta_rms),
            "svd_novel_mu": self._svd_novel_mu.copy(),
            "svd_novel_proj": self._svd_novel_proj.copy(),
            "svd_novel_mean": self._svd_novel_mean.copy(),
            "svd_novel_rms": float(self._svd_novel_rms),
            "svd_feat_names": list(self._svd_feat_names),
            "lex_col_idx": [int(x) for x in self._lex_col_idx],
            "lex_mean": self._lex_mean.copy(),
            "lex_scale": self._lex_scale.copy(),
            "lex_feat_names": list(self._lex_feat_names),
            "temp_rec30_idx": [int(x) for x in self._temp_rec30_idx],
            "temp_rec180_idx": [int(x) for x in self._temp_rec180_idx],
            "temp_delta_idx": [int(x) for x in self._temp_delta_idx],
            "temp_novel_idx": [int(x) for x in self._temp_novel_idx],
            "temp_peak_idx": [int(x) for x in self._temp_peak_idx],
            "temp_mean": self._temp_mean.copy(),
            "temp_scale": self._temp_scale.copy(),
            "temp_feat_names": list(self._temp_feat_names),
            "cad_active": bool(self._cad_active),
            "cad_has_ts": bool(self._cad_has_ts),
            "cad_has_notes": bool(self._cad_has_notes),
            "note_types": list(self._note_types),
            "cad_scaler": self._cad_scaler.export_fitted_state(),
            "cad_feat_names": list(self._cad_feat_names),
        }

    @classmethod
    def from_fitted_state(
        cls,
        state: Mapping[str, Any],
        *,
        note_embedder: Any | None = None,
    ) -> MultimodalLongitudinalFeaturizerV2:
        """Reconstruct a fitted featurizer strictly from pure-data state."""
        cfg = dict(state["config"])
        rt = cfg["recency_taus"]
        obj = cls(
            max_svd_vocab=int(cfg["max_svd_vocab"]),
            svd_lexical_dim=int(cfg["svd_lexical_dim"]),
            svd_rec30_dim=int(cfg["svd_rec30_dim"]),
            svd_rec180_dim=int(cfg["svd_rec180_dim"]),
            svd_delta_dim=int(cfg["svd_delta_dim"]),
            svd_novel_dim=int(cfg["svd_novel_dim"]),
            max_lexical_features=int(cfg["max_lexical_features"]),
            max_temporal_rec30_features=int(cfg["max_temporal_rec30_features"]),
            max_temporal_rec180_features=int(cfg["max_temporal_rec180_features"]),
            max_temporal_delta_features=int(cfg["max_temporal_delta_features"]),
            max_temporal_novel_features=int(cfg["max_temporal_novel_features"]),
            max_temporal_peak_features=int(cfg["max_temporal_peak_features"]),
            max_numeric_keys=int(cfg["max_numeric_keys"]),
            min_numeric_key_fraction=float(cfg["min_numeric_key_fraction"]),
            max_note_types=int(cfg["max_note_types"]),
            min_df_fraction=float(cfg["min_df_fraction"]),
            max_df_fraction=float(cfg["max_df_fraction"]),
            recency_taus=(float(rt[0]), float(rt[1])),
            max_pre_scope=int(cfg["max_pre_scope"]),
            max_post_scope=int(cfg["max_post_scope"]),
            mar_impute_manual=bool(cfg["mar_impute_manual"]),
            mar_impute_ts=bool(cfg["mar_impute_ts"]),
            mar_min_loo_r2=float(cfg["mar_min_loo_r2"]),
            mar_min_obs=int(cfg["mar_min_obs"]),
            mar_max_iter=int(cfg["mar_max_iter"]),
            clip_value=float(cfg["clip_value"]),
            include_prefix_tokens=bool(cfg["include_prefix_tokens"]),
            note_embedder=note_embedder,
            embed_sem_mean_dim=int(cfg["embed_sem_mean_dim"]),
            embed_sem_rec_dim=int(cfg["embed_sem_rec_dim"]),
            embed_drift_svd_dim=int(cfg["embed_drift_svd_dim"]),
            use_copy_forward_dedup=bool(cfg["use_copy_forward_dedup"]),
        )
        obj._fitted = True
        obj._has_manual = bool(state["has_manual"])
        obj._has_histories = bool(state["has_histories"])
        obj._manual_scaler = _MultivariateMARManualScaler.from_fitted_state(state["manual_scaler"])
        obj._manual_raw_names = list(state["manual_raw_names"])
        obj._manual_feat_names = list(state["manual_feat_names"])
        mm = state["manual_metadata"]
        rs = mm["manual_raw_slice"]
        ms = mm["manual_missing_indicator_slice"]
        obj._manual_metadata = {
            "manual_n_raw": int(mm["manual_n_raw"]),
            "manual_raw_slice": slice(int(rs[0]), int(rs[1])),
            "manual_missing_indicator_slice": slice(int(ms[0]), int(ms[1])),
            "manual_is_binary": tuple(bool(v) for v in mm["manual_is_binary"]),
            "manual_binary_indices": tuple(int(v) for v in mm["manual_binary_indices"]),
            "manual_continuous_indices": tuple(int(v) for v in mm["manual_continuous_indices"]),
            "manual_low_cardinality_indices": tuple(int(v) for v in mm["manual_low_cardinality_indices"]),
            "manual_missing_indicator_indices": tuple(int(v) for v in mm["manual_missing_indicator_indices"]),
            "manual_missing_source_cols": tuple(int(v) for v in mm["manual_missing_source_cols"]),
            "manual_mar_imputed_cols": tuple(int(v) for v in mm["manual_mar_imputed_cols"]),
            "manual_mar_loo_r2": {int(k): float(v) for k, v in mm["manual_mar_loo_r2"].items()},
        }
        obj._ts_active = bool(state["ts_active"])
        obj._ts_channels = [(str(s), str(ch)) for s, ch in state["ts_channels"]]
        obj._ts_val_scaler = _AffineRobustScalerV2.from_fitted_state(state["ts_val_scaler"])
        obj._ts_mar_active = bool(state["ts_mar_active"])
        obj._ts_mar_cols = tuple(int(c) for c in state["ts_mar_cols"])
        obj._ts_mar_uses_manual = bool(state["ts_mar_uses_manual"])
        obj._ts_mar_scaler = _MultivariateMARManualScaler.from_fitted_state(state["ts_mar_scaler"])
        obj._ts_rec_idx_keep = [(int(a), int(b)) for a, b in state["ts_rec_idx_keep"]]
        obj._ts_feat_names = list(state["ts_feat_names"])
        obj._tn_active = bool(state["tn_active"])
        obj._text_num_keys = [(str(k), bool(m)) for k, m in state["text_num_keys"]]
        obj._tn_val_scaler = _AffineRobustScalerV2.from_fitted_state(state["tn_val_scaler"])
        obj._tn_rec_idx_keep = [(int(a), int(b)) for a, b in state["tn_rec_idx_keep"]]
        obj._tn_key_base_col = [int(x) for x in state["tn_key_base_col"]]
        obj._tn_feat_names = list(state["tn_feat_names"])

        eps = state.get("embed_provider_state")
        if eps is not None:
            pk = eps.get("provider_kind")
            if pk == "FrozenClinicalNoteEmbedder":
                from .neural_text import FrozenClinicalNoteEmbedder

                base_emb = note_embedder if isinstance(note_embedder, FrozenClinicalNoteEmbedder) else None
                obj._embed_fitted_provider = FrozenClinicalNoteEmbedder.from_fitted_state(
                    eps, base_embedder=base_emb
                )
            elif pk == "LightweightNoteEmbedAdapter":
                if note_embedder is None:
                    raise ValueError(
                        "Saved model requires custom note_embedder for LightweightNoteEmbedAdapter; pass note_embedder= to load()"
                    )
                obj._embed_fitted_lightweight = _LightweightNoteEmbedAdapter.from_fitted_state(
                    eps, encoder=note_embedder
                )
            else:
                raise ValueError(f"Unsupported saved note embedder provider_kind={pk!r}")
        obj._embed_sem_feat_names = list(state["embed_sem_feat_names"])
        obj._embed_drift_feat_names = list(state["embed_drift_feat_names"])
        obj._embed_sparse_block_name = state.get("embed_sparse_block_name")
        obj._embed_sparse_feat_names = list(state["embed_sparse_feat_names"])

        obj._text_active = bool(state["text_active"])
        obj._text_has_recency = bool(state["text_has_recency"])
        obj._text_has_temporal_span = bool(state["text_has_temporal_span"])
        obj._vocab_terms = list(state["vocab_terms"])
        obj._vocab = {t: j for j, t in enumerate(obj._vocab_terms)}
        obj._idf = np.ascontiguousarray(state["idf"], dtype=np.float64)
        obj._svd_lex_mu = np.ascontiguousarray(state["svd_lex_mu"], dtype=np.float64)
        obj._svd_lex_proj = np.ascontiguousarray(state["svd_lex_proj"], dtype=np.float64)
        obj._svd_lex_mean = np.ascontiguousarray(state["svd_lex_mean"], dtype=np.float64)
        obj._svd_lex_rms = float(state["svd_lex_rms"])
        obj._svd_rec30_mu = np.ascontiguousarray(state["svd_rec30_mu"], dtype=np.float64)
        obj._svd_rec30_proj = np.ascontiguousarray(state["svd_rec30_proj"], dtype=np.float64)
        obj._svd_rec30_mean = np.ascontiguousarray(state["svd_rec30_mean"], dtype=np.float64)
        obj._svd_rec30_rms = float(state["svd_rec30_rms"])
        obj._svd_rec180_mu = np.ascontiguousarray(state["svd_rec180_mu"], dtype=np.float64)
        obj._svd_rec180_proj = np.ascontiguousarray(state["svd_rec180_proj"], dtype=np.float64)
        obj._svd_rec180_mean = np.ascontiguousarray(state["svd_rec180_mean"], dtype=np.float64)
        obj._svd_rec180_rms = float(state["svd_rec180_rms"])
        obj._svd_delta_mu = np.ascontiguousarray(state["svd_delta_mu"], dtype=np.float64)
        obj._svd_delta_proj = np.ascontiguousarray(state["svd_delta_proj"], dtype=np.float64)
        obj._svd_delta_mean = np.ascontiguousarray(state["svd_delta_mean"], dtype=np.float64)
        obj._svd_delta_rms = float(state["svd_delta_rms"])
        obj._svd_novel_mu = np.ascontiguousarray(state["svd_novel_mu"], dtype=np.float64)
        obj._svd_novel_proj = np.ascontiguousarray(state["svd_novel_proj"], dtype=np.float64)
        obj._svd_novel_mean = np.ascontiguousarray(state["svd_novel_mean"], dtype=np.float64)
        obj._svd_novel_rms = float(state["svd_novel_rms"])
        obj._svd_feat_names = list(state["svd_feat_names"])
        obj._lex_col_idx = [int(x) for x in state["lex_col_idx"]]
        obj._lex_mean = np.ascontiguousarray(state["lex_mean"], dtype=np.float64)
        obj._lex_scale = np.ascontiguousarray(state["lex_scale"], dtype=np.float64)
        obj._lex_feat_names = list(state["lex_feat_names"])
        obj._temp_rec30_idx = [int(x) for x in state["temp_rec30_idx"]]
        obj._temp_rec180_idx = [int(x) for x in state["temp_rec180_idx"]]
        obj._temp_delta_idx = [int(x) for x in state["temp_delta_idx"]]
        obj._temp_novel_idx = [int(x) for x in state["temp_novel_idx"]]
        obj._temp_peak_idx = [int(x) for x in state["temp_peak_idx"]]
        obj._temp_mean = np.ascontiguousarray(state["temp_mean"], dtype=np.float64)
        obj._temp_scale = np.ascontiguousarray(state["temp_scale"], dtype=np.float64)
        obj._temp_feat_names = list(state["temp_feat_names"])
        obj._cad_active = bool(state["cad_active"])
        obj._cad_has_ts = bool(state["cad_has_ts"])
        obj._cad_has_notes = bool(state["cad_has_notes"])
        obj._note_types = list(state["note_types"])
        obj._cad_scaler = _AffineRobustScalerV2.from_fitted_state(state["cad_scaler"])
        obj._cad_feat_names = list(state["cad_feat_names"])
        return obj
