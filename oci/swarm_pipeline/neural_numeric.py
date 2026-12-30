"""Label-free [MASK]-anchored contextual numeric-text extraction & fold-local NumKM.

Extracts numeric clinical measurements from unstructured pre-index notes (``day <= 0``)
without ANY domain-specific lab regexes, causal supervision, or query/validation leakage:

1. **Stage 1 — Strictly Row-Independent Mention Parsing, SI Unit Normalization & [MASK]-Anchor Encoding:**
   - Parses numeric spans using the general identifier-safe pattern (ignoring clinical
     alphanumeric codes such as ``R05.9``, ``T2N0M0``, ``BRCA1``; excluding ISO/US/month
     calendar dates, standalone years ``1900..2099`` unless followed by a physical unit,
     hyphenated multi-digit IDs, phone numbers, ``[Day N]`` headers, clause-leading list
     bullets, inline parenthetical/labeled reference ranges ``(150,000-400,000)``, and
     7+ digit uncomma'd MRNs ``>= 1_000_000`` without units).
   - Supports leading ASCII ``-`` and Unicode ``\\u2212`` minus without misparsing ranges
     (``12.0-16.0``) or hyphenated labels (``grade-3``), leading decimals (``.7``),
     scientific notation (``1.2e-3``), thousands commas (``150,000``), and scientific
     multiplier + SI physical unit suffixes (``135 x10^3/uL``, ``135 K/uL``,
     ``135,000 cells/uL``, ``42mm``, ``4.2cm``, ``2000 U/L``).
   - Normalizes recognized physical SI units into canonical base units with a domain-agnostic
     ``unit_family`` tag and replaces ``<number><unit>`` with ``[MASK]`` so equivalent units
     produce identical semantic templates and identical canonical scalar values.
   - Encodes unique masked templates with fixed padding (``max_length=96``), ``eval()``,
     ``torch.no_grad()``, immutable cache keying by ``(weights_sha256, tokenizer_sha256,
     resolved_dtype, preprocessing_version, masked_template)``, and separate context vs
     query template encoding.

2. **Stage 2 — Strictly Fold-Local NumKM Concept Discovery & Longitudinal Aggregation:**
   - Fits deterministic ``log1p(count)``-weighted spherical k-means STRICTLY on outer-fold
     training rows ``tr = (folds != k)`` with incompatible ``unit_family`` AND signed-log
     scale vetoes enforced at **all three stages** (seeding, Lloyd assignment, and final
     routing) plus post-Lloyd merging, so cross-scale concepts (e.g. ``12`` vs ``240,000``)
     never merge even under high textual similarity.
   - Routes ``tr``, ``va``, and ``q`` mentions independently (``cos_sim >= tau`` + unit/scale
     compatibility), emits value-only features (``last``, plus ``mean``, ``delta = last - first``,
     ``min``, ``max`` for multi-visit clusters) with fold-local winsorization, heavy-tail
     ``log1p``, ``tr``-median imputation, robust scaling, and ``|r| > 0.98`` dedup strictly
     on ``tr``.
   - Routes ALL cluster missingness indicators and per-cluster mention counts STRICTLY into
     the isolated ``"cadence"`` block to preserve M-bias collider separation.

Strictly ZERO ``benchmarks`` imports, ZERO ``np.empty``, ZERO hardcoded clinical vocabulary,
ZERO causally trained PFN weights.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import gc
import hashlib
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Literal, Sequence

import numpy as np
from scipy import sparse as sp_sparse

from .neural_text import (
    DEFAULT_CLINICAL_ENCODER_PATH,
    _clean_markdown_text,
)
from .schema import FactualStudy, PatientHistory, PatientNote

TEXT_NUM_NEURAL_BLOCK_NAME = "text_num_neural"
PREPROCESSING_VERSION = "num_v6_md_date_safe_2026_12_21"

# General identifier-safe numeric pattern:
# - Ignores alphanumeric codes (R05.9, T2N0M0, BRCA1) via negative lookbehind (?<![\w.])
# - Supports comma-grouped thousands (150,000), integers/decimals, leading decimals (.7),
#   and scientific notation (1.2e-3, 1.5E+4).
HTR_NUMBER_PATTERN = re.compile(
    r"(?<![\w.])(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)
HTR_NUMBER_MAX_VALUE = 1e12
_MAX_UNCOMMA_INT = 1_000_000.0  # 7+ contiguous digits without commas/units -> MRN/ID
_UNARY_MINUS_PREV_CHARS = frozenset(" \t(:=<>[,;")

# General clause splitters (preserves decimal points and comma-grouped thousands).
# Legacy V3.5 base (c8370880) guards periods after digits; R9 opt-in splits sentence-ending
# periods even after dates/numbers like "... on 2024-04-17. Next".
_CLAUSE_SPLIT_RE_BASE = re.compile(r"(?:\n+|;\s+|(?<!\d)\.(?:\s+|$)|(?:\s+-\s+))")
_CLAUSE_SPLIT_RE_R9 = re.compile(r"(?:\n+|;\s+|\.(?:\s+|$)|(?:\s+-\s+))")
_CLAUSE_SPLIT_RE = _CLAUSE_SPLIT_RE_BASE
# NOTE: Do NOT strip leading ASCII '-' when immediately preceding a digit/dot ("-3.5 kg").
_CLAUSE_STRIP_CHARS_NO_MINUS = " \t\r\n*\u2022:|#`"
_WS_RE = re.compile(r"\s+")

# General non-measurement exclusions (calendar dates, IDs, headers, list bullets, phones, ranges).
_DAY_MARKER_RE = re.compile(
    r"(?i)\[\s*day\s+[-+]?\d+\s*\]|\b(?:pre-?index\s+)?day\s+[-+]?\d+\b(?:\s*:)?"
)
_ISO_TIMESTAMP_RE = re.compile(
    r"\b(?:19|20)\d{2}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_ISO_DATE_RE = re.compile(r"\b(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}\b")
_US_DATE_RE = re.compile(r"\b\d{1,2}[-/]\d{1,2}[-/](?:19|20)?\d{2}\b")
_SHORT_MD_DATE_RE = re.compile(
    r"(?<![A-Za-z0-9_./])(0?[1-9]|1[0-2])/(0?[1-9]|[12]\d|3[01])(?![A-Za-z0-9_./])"
)
_MONTH_MAX_DAYS: tuple[int, ...] = (0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
_EXACT_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_MONTH_DATE_RE = re.compile(
    rf"(?i)\b{_EXACT_MONTH}\.?\s+(?:3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?(?:,?\s*(?:19|20)\d{{2}})?\b"
)
_MONTH_YEAR_RE = re.compile(rf"(?i)\b{_EXACT_MONTH}\.?\s+(?:19|20)\d{{2}}\b")
_YEAR_CONTEXT_RE = re.compile(
    r"(?i)\b(?:in|since|from|until|circa|year|dated|on)\s+(?:19|20)\d{2}\b"
)
_HYPHEN_ID_RE = re.compile(r"\b[A-Za-z]{2,6}-(?:\d{2,}|\d+-\d+)(?:-\d+)*\b")
_LIST_BULLET_RE = re.compile(r"^\s*\d{1,2}[.)]\s+")
_PHONE_RE = re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b")

# Inline reference / normal range exclusions (strictly general, zero clinical lab names)
_NUM_SIMPLE = r"(?:[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
_PAREN_REF_RANGE_RE = re.compile(
    rf"(?i)\(\s*(?:(?:ref(?:erence)?|normal|norm|nl|range)\s*[:=]?\s*)?"
    rf"{_NUM_SIMPLE}\s*(?:[-\u2013\u2014]|\bto\b)\s*{_NUM_SIMPLE}"
    rf"(?:\s*[A-Za-z0-9/%^\u00b5\u03bc\u00d7*.]+(?:\s*/\s*[A-Za-z0-9^]+)?)?\s*\)"
)
_LABELED_REF_RANGE_RE = re.compile(
    rf"(?i)\b(?:ref(?:erence)?(?:\s+range)?|normal(?:\s+range)?|nl\s+range)\s*[:=]?\s*"
    rf"{_NUM_SIMPLE}\s*(?:[-\u2013\u2014]|\bto\b)\s*{_NUM_SIMPLE}"
)

# ---------------------------------------------------------------------------
# 100% Domain-Agnostic Physical / SI Unit Parser (ZERO lab/disease names)
# ---------------------------------------------------------------------------
# Ordered longest/most-specific match first; each entry maps to:
#   (regex_anchored_at_start, unit_family, multiplier_to_canonical, canonical_unit_str)
_SUPERSCRIPT_MAP = str.maketrans(
    "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207a\u207b",
    "0123456789+-",
)
_SUP_EXP_RE = r"(?:(?:\^|\*\*|\*)\s*([+-]?\d+)|([\u207a\u207b]?[\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079]+))"
_COMPOUND_DENOM_RE = (
    r"(?:hr|hrs|hour|hours|h|min|mins|sec|secs|s|day|days|d|wk|wks|week|weeks|"
    r"mo|mos|month|months|yr|yrs|year|years|kg|g|gm|mg|ug|mcg|\u00b5g|\u03bcg|ng|pg|"
    r"l|dl|ml|ul|mcl|\u00b5l|\u03bcl|mm|cm|m|m2|m\^2|mm2|mm3|cm2|cm3|dose|cycle)"
)
_SCI_COUNT_VOL_RE = re.compile(
    rf"^\s*(?:[xX\u00d7*]\s*)?10\s*{_SUP_EXP_RE}\s*(?:cells\s*)?(?:/\s*|per\s+)"
    rf"(uL|ul|mcL|mcl|\u00b5L|\u03bcL|\u00b5l|\u03bcl|mm3|mm\^3|mm\u00b3|L|l)\b(?!(?:/[A-Za-z]|\s+/\s*{_COMPOUND_DENOM_RE}\b|\s+per\b))"
)
_NO_TRAIL_DIV = rf"(?!(?:/[A-Za-z]|\s+/\s*{_COMPOUND_DENOM_RE}\b|\s+per\b|\^|\u00b2|\u00b3))"
_NO_TRAIL_LEN = rf"(?!(?:/[A-Za-z]|\s+/\s*{_COMPOUND_DENOM_RE}\b|\s+per\b|\^|\u00b2|\u00b3|[23]\b))"
_VOL_UL_PAT = r"(?:uL|mcL|\u00b5L|\u03bcL|mm3|mm\^3|mm\u00b3)"
_UNIT_SPECS: tuple[tuple[re.Pattern[str], str, float, str], ...] = (
    # Count density -> canonical "/uL"
    (re.compile(rf"^\s*(?:thousand|thous)\s*(?:cells\s*)?(?:/\s*|per\s+){_VOL_UL_PAT}\b{_NO_TRAIL_DIV}", re.I), "count_per_vol", 1e3, "/uL"),
    (re.compile(rf"^\s*[kK]\s*/\s*{_VOL_UL_PAT}\b{_NO_TRAIL_DIV}", re.I), "count_per_vol", 1e3, "/uL"),
    (re.compile(rf"^\s*(?:million|mil)\s*(?:cells\s*)?(?:/\s*|per\s+){_VOL_UL_PAT}\b{_NO_TRAIL_DIV}", re.I), "count_per_vol", 1e6, "/uL"),
    (re.compile(rf"^\s*M\s*/\s*(?:uL|ul|mcL|mcl|\u00b5L|\u03bcL|\u00b5l|\u03bcl|mm3|mm\^3|mm\u00b3)\b{_NO_TRAIL_DIV}"), "count_per_vol", 1e6, "/uL"),
    (re.compile(rf"^\s*(?:cells\s*)?/\s*{_VOL_UL_PAT}\b{_NO_TRAIL_DIV}", re.I), "count_per_vol", 1.0, "/uL"),
    (re.compile(rf"^\s*per\s+{_VOL_UL_PAT}\b{_NO_TRAIL_DIV}", re.I), "count_per_vol", 1.0, "/uL"),
    # Mass concentration -> canonical "g/dL" (whole-unit guard blocks compound rates like ng/mL/hr)
    (re.compile(rf"^\s*(?:gm|g)\s*/\s*dL\b{_NO_TRAIL_DIV}", re.I), "mass_conc", 1.0, "g/dL"),
    (re.compile(rf"^\s*(?:gm|g)\s*/\s*L\b{_NO_TRAIL_DIV}", re.I), "mass_conc", 0.1, "g/dL"),
    (re.compile(rf"^\s*mg\s*/\s*mL\b{_NO_TRAIL_DIV}", re.I), "mass_conc", 0.1, "g/dL"),
    (re.compile(rf"^\s*mg\s*/\s*dL\b{_NO_TRAIL_DIV}", re.I), "mass_conc", 1e-3, "g/dL"),
    (re.compile(rf"^\s*(?:mg\s*/\s*L|(?:ug|mcg|\u00b5g|\u03bcg)\s*/\s*mL)\b{_NO_TRAIL_DIV}", re.I), "mass_conc", 1e-4, "g/dL"),
    (re.compile(rf"^\s*(?:ng\s*/\s*mL|(?:ug|mcg|\u00b5g|\u03bcg)\s*/\s*L)\b{_NO_TRAIL_DIV}", re.I), "mass_conc", 1e-7, "g/dL"),
    (re.compile(rf"^\s*(?:pg\s*/\s*mL|ng\s*/\s*L)\b{_NO_TRAIL_DIV}", re.I), "mass_conc", 1e-10, "g/dL"),
    # Activity concentration -> canonical "U/L" (SI katal: 1 kat = 6e7 U, 1 ukat/L = 60 U/L)
    (re.compile(rf"^\s*(?:IU|U|units?)\s*/\s*mL\b{_NO_TRAIL_DIV}", re.I), "activity_per_vol", 1e3, "U/L"),
    (re.compile(rf"^\s*(?:IU|U|units?)\s*/\s*L\b{_NO_TRAIL_DIV}", re.I), "activity_per_vol", 1.0, "U/L"),
    (re.compile(rf"^\s*(?:ukat|\u00b5kat|\u03bckat)\s*/\s*L\b{_NO_TRAIL_DIV}", re.I), "activity_per_vol", 60.0, "U/L"),
    (re.compile(rf"^\s*nkat\s*/\s*L\b{_NO_TRAIL_DIV}", re.I), "activity_per_vol", 0.06, "U/L"),
    (re.compile(rf"^\s*mkat\s*/\s*L\b{_NO_TRAIL_DIV}", re.I), "activity_per_vol", 6e4, "U/L"),
    (re.compile(rf"^\s*kat\s*/\s*L\b{_NO_TRAIL_DIV}", re.I), "activity_per_vol", 6e7, "U/L"),
    # Equivalent concentration -> canonical "mEq/L"
    (re.compile(rf"^\s*mEq\s*/\s*L\b{_NO_TRAIL_DIV}", re.I), "equiv_conc", 1.0, "mEq/L"),
    # Molar concentration -> canonical "mmol/L"
    (re.compile(rf"^\s*mmol\s*/\s*L\b{_NO_TRAIL_DIV}", re.I), "molar_conc", 1.0, "mmol/L"),
    (re.compile(rf"^\s*(?:umol|\u00b5mol|\u03bcmol)\s*/\s*L\b{_NO_TRAIL_DIV}", re.I), "molar_conc", 1e-3, "mmol/L"),
    (re.compile(rf"^\s*mol\s*/\s*L\b{_NO_TRAIL_DIV}", re.I), "molar_conc", 1e3, "mmol/L"),
    # Pressure -> canonical "mmHg"
    (re.compile(rf"^\s*mm\s*Hg\b{_NO_TRAIL_DIV}", re.I), "pressure", 1.0, "mmHg"),
    # Rate -> canonical "/min"
    (re.compile(rf"^\s*(?:bpm|beats\s*/\s*min|breaths\s*/\s*min|/\s*min)\b{_NO_TRAIL_DIV}", re.I), "rate_min", 1.0, "/min"),
    # Percent -> canonical "%"
    (re.compile(rf"^\s*(?:%|percent\b|pct\b){_NO_TRAIL_DIV}", re.I), "percent", 1.0, "%"),
    # Length -> canonical "cm" (whole-unit guard blocks cm2, mm^2, mm/hr, etc.)
    (re.compile(rf"^\s*mm\b{_NO_TRAIL_LEN}", re.I), "length", 0.1, "cm"),
    (re.compile(rf"^\s*cm\b{_NO_TRAIL_LEN}", re.I), "length", 1.0, "cm"),
    (re.compile(rf"^\s*m\b{_NO_TRAIL_LEN}"), "length", 100.0, "cm"),
    # Mass -> canonical "g" (checked AFTER g/dL, mg/mL, mg/dL, etc.; whole-unit guard blocks mg/kg/day)
    (re.compile(rf"^\s*kg\b{_NO_TRAIL_DIV}", re.I), "mass", 1e3, "g"),
    (re.compile(rf"^\s*lbs?\b{_NO_TRAIL_DIV}", re.I), "mass", 453.59237, "g"),
    (re.compile(rf"^\s*(?:[gG][mM]|g)\b{_NO_TRAIL_DIV}"), "mass", 1.0, "g"),
    (re.compile(rf"^\s*mg\b{_NO_TRAIL_DIV}", re.I), "mass", 1e-3, "g"),
    (re.compile(rf"^\s*(?:ug|mcg|\u00b5g|\u03bcg)\b{_NO_TRAIL_DIV}", re.I), "mass", 1e-6, "g"),
    (re.compile(rf"^\s*ng\b{_NO_TRAIL_DIV}", re.I), "mass", 1e-9, "g"),
    (re.compile(rf"^\s*pg\b{_NO_TRAIL_DIV}", re.I), "mass", 1e-12, "g"),
    # Volume -> canonical "mL"
    (re.compile(rf"^\s*(?:uL|mcL|\u00b5L|\u03bcL)\b{_NO_TRAIL_DIV}", re.I), "volume", 1e-3, "mL"),
    (re.compile(rf"^\s*(?:mL|ml|cc)\b{_NO_TRAIL_DIV}", re.I), "volume", 1.0, "mL"),
    (re.compile(rf"^\s*dL\b{_NO_TRAIL_DIV}", re.I), "volume", 100.0, "mL"),
    (re.compile(rf"^\s*(?:L|liters?)\b{_NO_TRAIL_DIV}"), "volume", 1000.0, "mL"),
)

# Round 9 opt-in extended SI units (archival 5a8fd576 exact [:19] slice + compound flow/rate/area/dose
# + spelled-out SI units + Gy).
_UNIT_SPECS_R9: tuple[tuple[re.Pattern[str], str, float, str], ...] = (
    *_UNIT_SPECS[:19],
    # Compound physical flow/rate/area/dose units (checked BEFORE simple volume/mass units)
    (re.compile(rf"^\s*mL\s*/\s*min\s*/\s*1\.73\s*m(?:\^?2|\u00b2)\b{_NO_TRAIL_DIV}", re.I), "vol_rate_bsa", 1.0, "mL/min/1.73m2"),
    (re.compile(rf"^\s*mL\s*/\s*min\b{_NO_TRAIL_DIV}", re.I), "vol_rate", 1.0, "mL/min"),
    (re.compile(rf"^\s*L\s*/\s*min\b{_NO_TRAIL_DIV}", re.I), "vol_rate", 1e3, "mL/min"),
    (re.compile(rf"^\s*mL\s*/\s*(?:hr|hrs|hour|hours|h)\b{_NO_TRAIL_DIV}", re.I), "vol_rate", 1.0 / 60.0, "mL/min"),
    (re.compile(rf"^\s*kg\s*/\s*m(?:\^?2|\u00b2)\b{_NO_TRAIL_DIV}", re.I), "mass_per_area", 1.0, "kg/m2"),
    (re.compile(rf"^\s*mg\s*/\s*m(?:\^?2|\u00b2)\b{_NO_TRAIL_DIV}", re.I), "mass_per_area", 1e-6, "kg/m2"),
    (re.compile(rf"^\s*mg\s*/\s*kg\b{_NO_TRAIL_DIV}", re.I), "mass_per_mass", 1e-3, "g/kg"),
    # Rate -> canonical "/min"
    (re.compile(rf"^\s*(?:bpm|beats\s*(?:/|per)\s*min(?:ute)?|breaths\s*(?:/|per)\s*min(?:ute)?|/\s*min)\b{_NO_TRAIL_DIV}", re.I), "rate_min", 1.0, "/min"),
    # Percent -> canonical "%"
    (re.compile(rf"^\s*(?:%|percent\b|pct\b){_NO_TRAIL_DIV}", re.I), "percent", 1.0, "%"),
    # Length -> canonical "cm"
    (re.compile(rf"^\s*(?:millimet(?:er|re)s?|mm)\b{_NO_TRAIL_LEN}", re.I), "length", 0.1, "cm"),
    (re.compile(rf"^\s*(?:centimet(?:er|re)s?|cm)\b{_NO_TRAIL_LEN}", re.I), "length", 1.0, "cm"),
    (re.compile(rf"^\s*met(?:er|re)s?\b{_NO_TRAIL_LEN}", re.I), "length", 100.0, "cm"),
    (re.compile(rf"^\s*m\b{_NO_TRAIL_LEN}"), "length", 100.0, "cm"),
    # Mass -> canonical "g"
    (re.compile(rf"^\s*(?:kilograms?|kg)\b{_NO_TRAIL_DIV}", re.I), "mass", 1e3, "g"),
    (re.compile(rf"^\s*(?:pounds?|lbs?)\b{_NO_TRAIL_DIV}", re.I), "mass", 453.59237, "g"),
    (re.compile(rf"^\s*grams?\b{_NO_TRAIL_DIV}", re.I), "mass", 1.0, "g"),
    (re.compile(rf"^\s*(?:[gG][mM]|g)\b{_NO_TRAIL_DIV}"), "mass", 1.0, "g"),
    (re.compile(rf"^\s*(?:milligrams?|mg)\b{_NO_TRAIL_DIV}", re.I), "mass", 1e-3, "g"),
    (re.compile(rf"^\s*(?:micrograms?|ug|mcg|\u00b5g|\u03bcg)\b{_NO_TRAIL_DIV}", re.I), "mass", 1e-6, "g"),
    (re.compile(rf"^\s*(?:nanograms?|ng)\b{_NO_TRAIL_DIV}", re.I), "mass", 1e-9, "g"),
    (re.compile(rf"^\s*(?:picograms?|pg)\b{_NO_TRAIL_DIV}", re.I), "mass", 1e-12, "g"),
    # Absorbed radiation dose (SI Gray) -> canonical "Gy"
    (re.compile(rf"^\s*(?:centigrays?|cGy)\b{_NO_TRAIL_DIV}", re.I), "absorbed_dose", 1e-2, "Gy"),
    (re.compile(rf"^\s*(?:milligrays?|mGy)\b{_NO_TRAIL_DIV}", re.I), "absorbed_dose", 1e-3, "Gy"),
    (re.compile(rf"^\s*(?:grays?|Gy)\b{_NO_TRAIL_DIV}", re.I), "absorbed_dose", 1.0, "Gy"),
    # Volume -> canonical "mL"
    (re.compile(rf"^\s*(?:microlit(?:er|re)s?|uL|mcL|\u00b5L|\u03bcL)\b{_NO_TRAIL_DIV}", re.I), "volume", 1e-3, "mL"),
    (re.compile(rf"^\s*(?:millilit(?:er|re)s?|mL|ml|cc)\b{_NO_TRAIL_DIV}", re.I), "volume", 1.0, "mL"),
    (re.compile(rf"^\s*(?:decilit(?:er|re)s?|dL)\b{_NO_TRAIL_DIV}", re.I), "volume", 100.0, "mL"),
    (re.compile(rf"^\s*(?:[Ll]it(?:er|re)s?|L)\b{_NO_TRAIL_DIV}"), "volume", 1000.0, "mL"),
)

# Round 10 opt-in extended SI units (restores [:24] slice to retain mEq/L, mmol/L, umol/L, mol/L, mmHg
# alongside the Round 9 compound/spelled-out specs; strictly gated behind compositional_units=True).
_UNIT_SPECS_R10: tuple[tuple[re.Pattern[str], str, float, str], ...] = (
    *_UNIT_SPECS[:24],
    *_UNIT_SPECS_R9[19:],
)

_IQR_TO_SD = 1.3489795003921634
_MAX_GLOBAL_TEMPLATE_CACHE = 250_000
_MAX_SAFE_CUDA_BATCH = 64
_DEFAULT_MAX_LENGTH = 96

# Process-wide pure content-hash cache:
# key = sha256(weights_sha | tokenizer_sha | dtype | preproc_ver | max_len | mask \x00 template)
_TEMPLATE_CACHE_LOCK = threading.Lock()
_GLOBAL_TEMPLATE_CACHE: OrderedDict[str, np.ndarray] = OrderedDict()
_GLOBAL_TEMPLATE_HITS = 0
_GLOBAL_TEMPLATE_MISSES = 0

_MODEL_SHA_CACHE: dict[tuple[str, tuple[tuple[str, int, int], ...]], str] = {}
_TOKENIZER_SHA_CACHE: dict[tuple[str, tuple[tuple[str, int, int], ...]], str] = {}


def clear_global_numeric_cache() -> None:
    """Clear the process-wide [MASK]-template embedding cache and counters."""
    global _GLOBAL_TEMPLATE_HITS, _GLOBAL_TEMPLATE_MISSES
    with _TEMPLATE_CACHE_LOCK:
        _GLOBAL_TEMPLATE_CACHE.clear()
        _GLOBAL_TEMPLATE_HITS = 0
        _GLOBAL_TEMPLATE_MISSES = 0


def global_numeric_cache_stats() -> dict[str, int]:
    """Return process-wide [MASK]-template cache size, hits, and misses."""
    with _TEMPLATE_CACHE_LOCK:
        return {
            "entries": len(_GLOBAL_TEMPLATE_CACHE),
            "hits": _GLOBAL_TEMPLATE_HITS,
            "misses": _GLOBAL_TEMPLATE_MISSES,
        }


def _hash_dir_files(
    model_path: str | Path,
    *,
    predicate: Callable[[Path], bool],
    cache_dict: dict[tuple[str, tuple[tuple[str, int, int], ...]], str],
) -> str | None:
    p = Path(model_path)
    if not p.exists():
        return None
    if p.is_file():
        files = [p]
    else:
        files = [f for f in sorted(p.iterdir()) if f.is_file() and predicate(f)]
        if not files:
            return None
    sig = tuple((f.name, int(f.stat().st_size), int(f.stat().st_mtime_ns)) for f in files)
    ck = (str(p.resolve()), sig)
    if ck in cache_dict:
        return cache_dict[ck]
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode("utf-8"))
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    dig = h.hexdigest()
    cache_dict[ck] = dig
    return dig


def compute_encoder_weights_sha256(model_path: str | Path) -> str | None:
    """Compute a deterministic SHA-256 digest over local encoder weight & config files."""
    return _hash_dir_files(
        model_path,
        predicate=lambda f: f.suffix in (".safetensors", ".bin", ".json"),
        cache_dict=_MODEL_SHA_CACHE,
    )


def compute_tokenizer_sha256(model_path: str | Path) -> str | None:
    """Compute a deterministic SHA-256 digest over local tokenizer definition files."""
    return _hash_dir_files(
        model_path,
        predicate=lambda f: ("tokenizer" in f.name.lower() or "vocab" in f.name.lower())
        and f.suffix in (".json", ".txt", ".model"),
        cache_dict=_TOKENIZER_SHA_CACHE,
    )


# ---------------------------------------------------------------------------
# 1. Pure Label-Free Mention Parser & SI Unit Canonicalizer (Row-Independent)
# ---------------------------------------------------------------------------


# Pure textbook SI compositional prefix x physical base-unit parser (ZERO clinical/analyte names).
_SI_PREFIX_VALS: Mapping[str, float] = {
    "f": 1e-15, "femto": 1e-15,
    "p": 1e-12, "pico": 1e-12,
    "n": 1e-9, "nano": 1e-9,
    "u": 1e-6, "\u00b5": 1e-6, "\u03bc": 1e-6, "mc": 1e-6, "micro": 1e-6,
    "m": 1e-3, "milli": 1e-3,
    "c": 1e-2, "centi": 1e-2,
    "d": 1e-1, "deci": 1e-1,
    "": 1.0,
    "k": 1e3, "K": 1e3, "kilo": 1e3,
    "M": 1e6, "mega": 1e6,
    "G": 1e9, "giga": 1e9,
}
_SI_PFX_PAT = r"(?:femto|pico|nano|micro|milli|centi|deci|kilo|mega|giga|mc|[fpnu\u00b5\u03bcmcdkKMG])?"
_SI_VOL_DEN_RE = rf"({_SI_PFX_PAT})(lit(?:er|re)s?|[Ll])"
_SI_MASS_BASE_RE = r"(grams?|gm|g)"
_SI_MOL_BASE_RE = r"(moles?|mol)"
_SI_EQ_BASE_RE = r"(equiv(?:alents?)?|Eq|eq)"
_SI_ACT_BASE_RE = r"(katals?|kat|IU|U|units?)"
_SI_LEN_BASE_RE = r"(met(?:er|re)s?|m)"
_SI_PRES_BASE_RE = r"(pascals?|Pa|torr|Torr)"
_SI_DOSE_BASE_RE = r"(grays?|Gy)"
_SI_EQDOSE_BASE_RE = r"(sieverts?|Sv)"

_SI_COMP_RATIO_SPECS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(rf"^\s*({_SI_PFX_PAT}){_SI_MASS_BASE_RE}\s*(?:/\s*|per\s+){_SI_VOL_DEN_RE}\b{_NO_TRAIL_DIV}"), "mass_conc"),
    (re.compile(rf"^\s*({_SI_PFX_PAT}){_SI_MOL_BASE_RE}\s*(?:/\s*|per\s+){_SI_VOL_DEN_RE}\b{_NO_TRAIL_DIV}"), "molar_conc"),
    (re.compile(rf"^\s*({_SI_PFX_PAT}){_SI_EQ_BASE_RE}\s*(?:/\s*|per\s+){_SI_VOL_DEN_RE}\b{_NO_TRAIL_DIV}"), "equiv_conc"),
    (re.compile(rf"^\s*({_SI_PFX_PAT}){_SI_ACT_BASE_RE}\s*(?:/\s*|per\s+){_SI_VOL_DEN_RE}\b{_NO_TRAIL_DIV}"), "activity_per_vol"),
    (re.compile(rf"^\s*({_SI_PFX_PAT}){_SI_MASS_BASE_RE}\s*(?:/\s*|per\s+)({_SI_PFX_PAT}){_SI_MASS_BASE_RE}\b{_NO_TRAIL_DIV}"), "mass_per_mass"),
    (re.compile(rf"^\s*({_SI_PFX_PAT}){_SI_MOL_BASE_RE}\s*(?:/\s*|per\s+)({_SI_PFX_PAT}){_SI_MASS_BASE_RE}\b{_NO_TRAIL_DIV}"), "molar_per_mass"),
    (re.compile(rf"^\s*(?:(cells?)\s*)?(?:/\s*|per\s+){_SI_VOL_DEN_RE}\b{_NO_TRAIL_DIV}"), "count_per_vol"),
)
_SI_COMP_SIMPLE_SPECS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(rf"^\s*({_SI_PFX_PAT}){_SI_MASS_BASE_RE}\b{_NO_TRAIL_DIV}"), "mass"),
    (re.compile(rf"^\s*({_SI_PFX_PAT})(lit(?:er|re)s?|[Ll])\b{_NO_TRAIL_DIV}"), "volume"),
    (re.compile(rf"^\s*({_SI_PFX_PAT}){_SI_MOL_BASE_RE}\b{_NO_TRAIL_DIV}"), "molar"),
    (re.compile(rf"^\s*({_SI_PFX_PAT}){_SI_EQ_BASE_RE}\b{_NO_TRAIL_DIV}"), "equiv"),
    (re.compile(rf"^\s*({_SI_PFX_PAT}){_SI_LEN_BASE_RE}\b{_NO_TRAIL_LEN}"), "length"),
    (re.compile(rf"^\s*({_SI_PFX_PAT}){_SI_PRES_BASE_RE}\b{_NO_TRAIL_DIV}"), "pressure"),
    (re.compile(rf"^\s*({_SI_PFX_PAT}){_SI_DOSE_BASE_RE}\b{_NO_TRAIL_DIV}"), "absorbed_dose"),
    (re.compile(rf"^\s*({_SI_PFX_PAT}){_SI_EQDOSE_BASE_RE}\b{_NO_TRAIL_DIV}"), "equiv_dose"),
)


def _parse_trailing_unit_si_compositional(tail: str) -> tuple[int, str, float, str] | None:
    """Compositional SI prefix x base-unit parser covering arbitrary unseen SI unit scales."""
    for pat, fam in _SI_COMP_RATIO_SPECS:
        m = pat.match(tail)
        if m is None:
            continue
        if fam == "count_per_vol":
            p_den = _SI_PREFIX_VALS.get(m.group(2) or "")
            if p_den is None:
                continue
            return m.end(), "count_per_vol", float(1e-6 / p_den), "/uL"
        p_num = _SI_PREFIX_VALS.get(m.group(1) or "")
        base_num = m.group(2)
        p_den = _SI_PREFIX_VALS.get(m.group(3) or "")
        if p_num is None or p_den is None:
            continue
        if fam == "mass_conc":
            # 1 g / 1 L = 0.1 g/dL
            return m.end(), "mass_conc", float((p_num / p_den) * 0.1), "g/dL"
        if fam == "molar_conc":
            # 1 mol / 1 L = 1e3 mmol/L
            return m.end(), "molar_conc", float((p_num / p_den) * 1e3), "mmol/L"
        if fam == "equiv_conc":
            return m.end(), "equiv_conc", float((p_num / p_den) * 1e3), "mEq/L"
        if fam == "activity_per_vol":
            act_to_u = 6e7 if base_num.lower().startswith("kat") else 1.0
            return m.end(), "activity_per_vol", float((p_num * act_to_u) / p_den), "U/L"
        if fam == "mass_per_mass":
            # 1 g / 1 g = 1e3 g/kg
            return m.end(), "mass_per_mass", float((p_num / p_den) * 1e3), "g/kg"
        if fam == "molar_per_mass":
            # 1 mol / 1 g = 1e6 mmol/kg
            return m.end(), "molar_per_mass", float((p_num / p_den) * 1e6), "mmol/kg"

    for pat, fam in _SI_COMP_SIMPLE_SPECS:
        m = pat.match(tail)
        if m is None:
            continue
        pfx = m.group(1) or ""
        base = m.group(2)
        p_num = _SI_PREFIX_VALS.get(pfx)
        if p_num is None:
            continue
        # Guard bare single-letter lowercase tokens ('l', 'm', 'g') unless unambiguously prefixed/cased
        if pfx == "" and base == "l":
            continue
        if fam == "mass":
            return m.end(), "mass", float(p_num), "g"
        if fam == "volume":
            return m.end(), "volume", float(p_num * 1000.0), "mL"
        if fam == "molar":
            return m.end(), "molar", float(p_num * 1e3), "mmol"
        if fam == "equiv":
            return m.end(), "equiv", float(p_num * 1e3), "mEq"
        if fam == "length":
            # Exclude bare clock-time shorthands ("am"/"pm", e.g. "at 3 pm" != 3 picometers)
            if pfx in ("a", "p") and base == "m":
                continue
            if pfx == "" and base == "m":
                return m.end(), "length", 100.0, "cm"
            return m.end(), "length", float(p_num * 100.0), "cm"
        if fam == "pressure":
            if base.lower() == "torr":
                return m.end(), "pressure", float(p_num), "mmHg"
            return m.end(), "pressure", float(p_num / 133.32236842105263), "mmHg"
        if fam == "absorbed_dose":
            return m.end(), "absorbed_dose", float(p_num), "Gy"
        if fam == "equiv_dose":
            return m.end(), "equiv_dose", float(p_num * 1e3), "mSv"
    return None


def _parse_trailing_unit(
    raw: str,
    pos: int,
    *,
    extended_units: bool = False,
    compositional_units: bool = False,
) -> tuple[int, str, float, str]:
    """Parse optional immediately following scientific multiplier + physical SI unit.

    Returns ``(end_pos, unit_family, multiplier_to_canonical, canonical_unit_str)``.
    Returns ``(pos, "unknown", 1.0, "")`` when no recognized physical unit follows.
    """
    tail = raw[pos:]
    if not tail:
        return pos, "unknown", 1.0, ""

    m_sci = _SCI_COUNT_VOL_RE.match(tail)
    if m_sci is not None:
        exp_raw = m_sci.group(1) if m_sci.group(1) is not None else m_sci.group(2).translate(_SUPERSCRIPT_MAP)
        try:
            exp = int(exp_raw)
        except ValueError:
            return pos, "unknown", 1.0, ""
        # Guard against malformed extreme exponents (e.g. "3 x10^400/L") overflowing float64
        if abs(exp) > 30:
            return pos + m_sci.end(), "overflow", float("nan"), ""
        vol = m_sci.group(3).lower()
        # Canonical count_per_vol is /uL; 1 L = 1e6 uL
        vol_scale = 1e-6 if vol == "l" else 1.0
        try:
            mult = (10.0 ** exp) * vol_scale
        except OverflowError:
            return pos + m_sci.end(), "overflow", float("nan"), ""
        if not math.isfinite(mult):
            return pos + m_sci.end(), "overflow", float("nan"), ""
        return pos + m_sci.end(), "count_per_vol", float(mult), "/uL"

    specs = (
        _UNIT_SPECS_R10
        if compositional_units
        else (_UNIT_SPECS_R9 if extended_units else _UNIT_SPECS)
    )
    for pat, fam, mult, canon in specs:
        m_u = pat.match(tail)
        if m_u is not None:
            return pos + m_u.end(), fam, float(mult), canon

    if compositional_units:
        comp = _parse_trailing_unit_si_compositional(tail)
        if comp is not None:
            end_rel, fam_c, mult_c, canon_c = comp
            if math.isfinite(mult_c) and mult_c > 0.0:
                return pos + end_rel, fam_c, float(mult_c), canon_c

    return pos, "unknown", 1.0, ""


def _fmt_canonical_number(val: float) -> str:
    """Format canonical float preserving full precision for both ordinary and trace scales."""
    if not math.isfinite(val):
        return "0"
    if val == 0.0:
        return "0"
    av = abs(val)
    if av < 1e-4 or av >= 1e9:
        return f"{val:.8g}"
    s = f"{val:.8f}".rstrip("0").rstrip(".")
    if s in ("", "-0"):
        return "0"
    return s


def _strip_clause_preserving_leading_minus(piece: str) -> str:
    """Strip clause decoration without stripping a leading minus before a numeric value."""
    s = piece.strip(_CLAUSE_STRIP_CHARS_NO_MINUS)
    # Strip trailing hyphens/dashes
    s = s.rstrip("-")
    # Strip leading ASCII hyphen ONLY if it is a bullet (not immediately followed by digit/dot)
    while s.startswith("-"):
        rest = s[1:]
        if rest and (rest[0].isdigit() or (rest[0] == "." and len(rest) > 1 and rest[1].isdigit())):
            break
        s = rest.lstrip(_CLAUSE_STRIP_CHARS_NO_MINUS)
    return s


_DATE_KV_KEYS: frozenset[str] = frozenset(
    {"date", "dated", "dob", "on", "since", "from", "until", "visit", "seen", "fu", "followup"}
)


def _excluded_spans(
    text: str,
    *,
    extended_units: bool = False,
    allow_kv_ratios: bool = False,
    compositional_units: bool = False,
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for pat in (
        _DAY_MARKER_RE,
        _ISO_TIMESTAMP_RE,
        _ISO_DATE_RE,
        _US_DATE_RE,
        _MONTH_DATE_RE,
        _MONTH_YEAR_RE,
        _YEAR_CONTEXT_RE,
        _HYPHEN_ID_RE,
        _PHONE_RE,
        _PAREN_REF_RANGE_RE,
        _LABELED_REF_RANGE_RE,
    ):
        for m in pat.finditer(text):
            spans.append((m.start(), m.end()))
    for m in _SHORT_MD_DATE_RE.finditer(text):
        mo, dy = int(m.group(1)), int(m.group(2))
        if dy <= _MONTH_MAX_DAYS[mo]:
            _, u_fam, _, _ = _parse_trailing_unit(
                text,
                m.end(),
                extended_units=extended_units,
                compositional_units=compositional_units,
            )
            if u_fam == "unknown":
                is_kv_ratio = False
                if allow_kv_ratios:
                    # Purely syntactic key-value ratio guard (zero clinical keywords):
                    # explicit ": " or "= " immediately preceding a non-zero-padded ratio
                    # (e.g. "rating: 7/10", "score = 4/5") without a date-metadata key is
                    # a numeric ratio rather than a short calendar date ("f/u 3/20", "n/v 3/10").
                    prefix = text[: m.start()].rstrip()
                    if prefix and prefix[-1] in (":", "=") and not m.group(1).startswith("0"):
                        head_m = re.search(r"([A-Za-z][A-Za-z0-9_-]*)\s*$", prefix[:-1])
                        head_tok = head_m.group(1).lower() if head_m is not None else ""
                        if head_tok and head_tok not in _DATE_KV_KEYS:
                            is_kv_ratio = True
                if not is_kv_ratio:
                    spans.append((m.start(), m.end()))
    m_bul = _LIST_BULLET_RE.match(text)
    if m_bul is not None:
        spans.append((m_bul.start(), m_bul.end()))
    return spans


def _overlaps_any(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    for s0, s1 in spans:
        if start < s1 and end > s0:
            return True
    return False


@dataclass(frozen=True)
class _ParsedSpanMention:
    span_start: int
    span_end: int
    canonical_value: float
    unit_family: str
    canonical_unit: str
    comparator: str = "="


_UNIT_LIKE_SLASH_DENOMS: frozenset[str] = frozenset(
    {
        "l", "dl", "ml", "ul", "µl", "μl", "mm3", "mm2", "m2", "kg", "g", "mg", "ug", "ng", "pg",
        "hr", "h", "min", "sec", "s", "day", "d", "wk", "yr", "mo",
    }
)

_PARALLEL_SLASH_PAIR_RE = re.compile(
    r"(?<![A-Za-z0-9_/])"
    r"([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z][A-Za-z0-9_-]*)?(?:/[A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z][A-Za-z0-9_-]*)?){1,3})"
    r"\s*(?:[:=]\s*|\s+)"
    r"((?:\d+(?:,\d{3})*(?:\.\d+)?)(?:/(?:\d+(?:,\d{3})*(?:\.\d+)?)){1,3})"
    r"(?![A-Za-z0-9_/])"
)


def _looks_like_date_tuple(raw_vals: Sequence[str]) -> bool:
    """Detect slash-separated integer sequences that match calendar date patterns (M/D or M/D/Y)."""
    if not all(v.isdigit() for v in raw_vals):
        return False
    nums = [int(v) for v in raw_vals]
    if len(nums) == 2:
        m, d = nums
        return (1 <= m <= 12 and 1 <= d <= 31) or (1 <= d <= 12 and 1 <= m <= 31)
    if len(nums) == 3:
        a, b, c = nums
        if (1 <= a <= 12 and 1 <= b <= 31 and (0 <= c <= 99 or 1900 <= c <= 2099)):
            return True
        if (1900 <= a <= 2099 and 1 <= b <= 12 and 1 <= c <= 31):
            return True
    return False


def _expand_parallel_slash_pairs(
    text: str,
    *,
    extended_units: bool = False,
    allow_kv_ratios: bool = False,
    compositional_units: bool = False,
) -> str:
    """Expand unambiguous parallel slash lists ('L1/L2 v1/v2 <unit>' -> 'L1 v1 <unit>, L2 v2 <unit>').

    Strictly syntactic (ZERO hardcoded clinical/lab names):
    - Protects date, ID, phone, and reference-range spans on the original text BEFORE matching.
    - Requires distinct alphabetic labels, non-unit slash terms, exact k-to-k count match (k in 2..4),
      and affirmative measurement evidence: either a recognized trailing physical SI unit OR an
      explicit key-value delimiter (':' / '=') with multi-character labels and non-date values.
    """
    if not text or "/" not in text:
        return text
    blocked = _excluded_spans(
        text,
        extended_units=extended_units,
        allow_kv_ratios=allow_kv_ratios,
        compositional_units=compositional_units,
    )
    out_parts: list[str] = []
    cursor = 0
    changed = False
    for m in _PARALLEL_SLASH_PAIR_RE.finditer(text):
        if m.start() < cursor:
            continue
        # Never rewrite across dates, IDs, timestamps, or reference ranges on the original text
        if _overlaps_any(m.start(2), m.end(2), blocked) or _overlaps_any(m.start(1), m.end(1), blocked):
            continue
        raw_labels = [s.strip() for s in m.group(1).split("/")]
        raw_vals = [s.strip() for s in m.group(2).split("/")]
        k = len(raw_labels)
        if k < 2 or k != len(raw_vals):
            continue
        low_labels = [s.lower() for s in raw_labels]
        if len(set(low_labels)) != k:
            continue
        # Reject single-character abbreviation slashes (e.g., "f/u", "n/v", "s/p", "c/o")
        if all(len(lb) <= 1 for lb in low_labels):
            continue
        # Reject physical compound units mistaken for labels (e.g., "mg/dL 5/10" or "cells/uL")
        if any(lb in _UNIT_LIKE_SLASH_DENOMS for lb in low_labels[1:]):
            continue
        # Check optional shared trailing physical unit right after the last value
        unit_end, unit_fam, _, _ = _parse_trailing_unit(
            text,
            m.end(),
            extended_units=extended_units,
            compositional_units=compositional_units,
        )
        has_unit = unit_fam not in ("unknown", "overflow")
        raw_unit_str = text[m.end() : unit_end].strip() if has_unit else ""
        # Require affirmative measurement evidence: physical unit OR explicit ':'/'=' with non-date values
        sep_text = text[m.end(1) : m.start(2)]
        has_explicit_kv_sep = (":" in sep_text) or ("=" in sep_text)
        if not has_unit:
            if (not has_explicit_kv_sep) or _looks_like_date_tuple(raw_vals):
                continue
        span_end = unit_end if has_unit else m.end()

        expanded_items = [
            f"{lb} {vl} {raw_unit_str}".strip() if raw_unit_str else f"{lb} {vl}"
            for lb, vl in zip(raw_labels, raw_vals)
        ]
        out_parts.append(text[cursor : m.start()])
        out_parts.append(", ".join(expanded_items))
        cursor = span_end
        changed = True
    if not changed:
        return text
    out_parts.append(text[cursor:])
    return "".join(out_parts)


_SHARED_HEAD_UNIT_LIST_RE = re.compile(
    r"(?<![A-Za-z0-9_/])"
    r"([A-Za-z][A-Za-z0-9_-]*\s+([A-Za-z]{3,}))"
    r"\s*(?:[:=]\s*|\s+)"
    r"(\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(\s*(?:,|and)\s+)"
    r"([A-Za-z][A-Za-z0-9_-]*\s+\2)"
    r"\s*(?:[:=]\s*|\s+)"
    r"(\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(?![A-Za-z0-9_/])",
    re.IGNORECASE,
)


_SLASH_NUMERIC_PAIR_RE = re.compile(
    r"(?<![A-Za-z0-9_/])"
    r"(\d+(?:,\d{3})*(?:\.\d+)?)"
    r"/"
    r"(\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(?![A-Za-z0-9_/])"
)


def _propagate_slash_numeric_trailing_unit(
    text: str,
    *,
    extended_units: bool = False,
    allow_kv_ratios: bool = False,
    compositional_units: bool = False,
) -> str:
    """Propagate a recognized trailing SI unit across a paired numeric slash ('120/80 mmHg').

    Strictly syntactic (ZERO clinical lexicon): protects excluded date/ID/range spans on the
    original text and fires ONLY when an explicit recognized physical SI unit immediately
    follows ``<num1>/<num2>`` (so dates like ``3/20`` or ``03/20/2025`` are never touched).
    """
    if not text or "/" not in text:
        return text
    blocked = _excluded_spans(
        text,
        extended_units=extended_units,
        allow_kv_ratios=allow_kv_ratios,
        compositional_units=compositional_units,
    )
    out_parts: list[str] = []
    cursor = 0
    changed = False
    for m in _SLASH_NUMERIC_PAIR_RE.finditer(text):
        if m.start() < cursor:
            continue
        if _overlaps_any(m.start(), m.end(), blocked):
            continue
        unit_end, unit_fam, _, _ = _parse_trailing_unit(
            text,
            m.end(),
            extended_units=extended_units,
            compositional_units=compositional_units,
        )
        if unit_fam in ("unknown", "overflow"):
            continue
        raw_unit = text[m.end() : unit_end].strip()
        if not raw_unit:
            continue
        out_parts.append(text[cursor : m.start()])
        out_parts.append(f"{m.group(1)} {raw_unit}/{m.group(2)} {raw_unit}")
        cursor = unit_end
        changed = True
    if not changed:
        return text
    out_parts.append(text[cursor:])
    return "".join(out_parts)


def _propagate_shared_head_trailing_unit(
    text: str, *, extended_units: bool = False, compositional_units: bool = False
) -> str:
    """Propagate a trailing physical unit across parallel phrases sharing the same head noun.

    Example: ``'left lesion 20, right lesion 25 mm'`` -> ``'left lesion 20 mm, right lesion 25 mm'``.
    Strictly syntactic (ZERO clinical lexicon): requires identical trailing alphabetic head noun
    (len >= 3) on both labels and no unit already present on the first value; never touches
    heterogeneous pairs like ``'ECOG 1, Hgb 12.1 g/dL'`` or ``'Grade 2, lesion 15 mm'``.
    """
    if not text:
        return text
    out_parts: list[str] = []
    cursor = 0
    changed = False
    for m in _SHARED_HEAD_UNIT_LIST_RE.finditer(text):
        if m.start() < cursor:
            continue
        unit_end, unit_fam, _, _ = _parse_trailing_unit(
            text,
            m.end(),
            extended_units=extended_units,
            compositional_units=compositional_units,
        )
        if unit_fam in ("unknown", "overflow"):
            continue
        raw_unit = text[m.end() : unit_end].strip()
        if not raw_unit:
            continue
        lbl1, val1, sep, lbl2, val2 = m.group(1), m.group(3), m.group(4), m.group(5), m.group(6)
        out_parts.append(text[cursor : m.start()])
        out_parts.append(f"{lbl1} {val1} {raw_unit}{sep}{lbl2} {val2} {raw_unit}")
        cursor = unit_end
        changed = True
    if not changed:
        return text
    out_parts.append(text[cursor:])
    return "".join(out_parts)


def _detect_preceding_comparator(raw: str, pos: int) -> tuple[str, int]:
    """Return normalized comparator ('=', '<', '<=', '>', '>=') and start index immediately before pos."""
    j = pos
    while j > 0 and raw[j - 1] == " ":
        j -= 1
    if j >= 2 and raw[j - 2 : j] in ("<=", ">="):
        return raw[j - 2 : j], j - 2
    if j >= 1 and raw[j - 1] in ("<", ">", "\u2264", "\u2265"):
        ch = raw[j - 1]
        norm = "<=" if ch == "\u2264" else (">=" if ch == "\u2265" else ch)
        return norm, j - 1
    return "=", pos


def _find_clause_span_mentions(
    raw: str,
    *,
    extended_units: bool = False,
    allow_kv_ratios: bool = False,
    compositional_units: bool = False,
) -> list[_ParsedSpanMention]:
    """Find all valid numeric measurement spans in ``raw`` (after Unicode-minus normalization)."""
    if not raw or HTR_NUMBER_PATTERN.search(raw) is None:
        return []
    blocked = _excluded_spans(
        raw,
        extended_units=extended_units,
        allow_kv_ratios=allow_kv_ratios,
        compositional_units=compositional_units,
    )
    kept: list[_ParsedSpanMention] = []
    consumed_until = 0

    for m in HTR_NUMBER_PATTERN.finditer(raw):
        ms, me = m.start(), m.end()
        if ms < consumed_until:
            # Skip exponent/denominator digits already consumed by a preceding multiplier/unit
            continue
        if _overlaps_any(ms, me, blocked):
            continue
        tok = m.group(0)
        unit_end, unit_fam, unit_mult, canon_unit = _parse_trailing_unit(
            raw,
            me,
            extended_units=extended_units,
            compositional_units=compositional_units,
        )
        if unit_fam == "overflow":
            consumed_until = unit_end
            continue
        has_unit = unit_fam != "unknown"

        # Exclude standalone 4-digit calendar years 1900..2099 ONLY when NOT followed by a unit
        if (not has_unit) and len(tok) == 4 and tok.isdigit():
            yr = int(tok)
            if 1900 <= yr <= 2099:
                continue
        # Exclude 7+ digit uncomma'd integers (>= 1_000_000) without units (MRNs / accession IDs)
        if (
            (not has_unit)
            and ("," not in tok)
            and ("." not in tok)
            and ("e" not in tok.lower())
            and len(tok) >= 7
        ):
            if float(tok) >= _MAX_UNCOMMA_INT:
                continue

        try:
            val = float(tok.replace(",", ""))
        except ValueError:
            continue
        if not math.isfinite(val):
            continue

        # Genuine unary negative sign only (never range separator "12.0-16.0" or "grade-3")
        span_start = ms
        if ms > 0 and raw[ms - 1] == "-":
            if ms == 1 or raw[ms - 2] in _UNARY_MINUS_PREV_CHARS:
                val = -val
                span_start = ms - 1

        # Detect explicit typed censoring comparator (<, <=, >, >=) immediately before the number
        cmp_op, _cmp_start = _detect_preceding_comparator(raw, span_start)

        c_val = val * unit_mult
        if not math.isfinite(c_val):
            continue
        c_val = max(-HTR_NUMBER_MAX_VALUE, min(HTR_NUMBER_MAX_VALUE, float(c_val)))
        span_end = unit_end if has_unit else me
        consumed_until = span_end
        kept.append(
            _ParsedSpanMention(
                span_start=span_start,
                span_end=span_end,
                canonical_value=c_val,
                unit_family=unit_fam,
                canonical_unit=canon_unit,
                comparator=cmp_op,
            )
        )
    return kept


def extract_masked_clause_mentions_with_units(
    clause: str,
    *,
    mask_token: str = "[MASK]",
) -> tuple[str, tuple[float, ...], tuple[str, ...]]:
    """Extract canonicalized numeric measurements + unit families, replacing ``<num><unit>`` with ``[MASK]``."""
    masked, vals, fams, _ = _extract_masked_clause_mentions_full(clause, mask_token=mask_token)
    return masked, vals, fams


def _extract_masked_clause_mentions_full(
    clause: str,
    *,
    mask_token: str = "[MASK]",
    extended_units: bool = False,
    allow_kv_ratios: bool = False,
    compositional_units: bool = False,
) -> tuple[str, tuple[float, ...], tuple[str, ...], tuple[str, ...]]:
    """Extract canonicalized numeric measurements, unit families, and typed comparators."""
    raw = _propagate_slash_numeric_trailing_unit(
        _propagate_shared_head_trailing_unit(
            _expand_parallel_slash_pairs(
                str(clause or "").replace("\u2212", "-"),
                extended_units=extended_units,
                allow_kv_ratios=allow_kv_ratios,
                compositional_units=compositional_units,
            ),
            extended_units=extended_units,
            compositional_units=compositional_units,
        ),
        extended_units=extended_units,
        allow_kv_ratios=allow_kv_ratios,
        compositional_units=compositional_units,
    )
    if not raw:
        return "", (), (), ()
    if mask_token and mask_token in raw:
        raw = raw.replace(mask_token, " ")
    kept = _find_clause_span_mentions(
        raw,
        extended_units=extended_units,
        allow_kv_ratios=allow_kv_ratios,
        compositional_units=compositional_units,
    )
    if not kept:
        return raw, (), (), ()

    parts: list[str] = []
    cursor = 0
    for sp in kept:
        parts.append(raw[cursor : sp.span_start])
        parts.append(f" {mask_token} ")
        cursor = sp.span_end
    parts.append(raw[cursor:])
    masked = _WS_RE.sub(" ", "".join(parts)).strip()
    return (
        masked,
        tuple(sp.canonical_value for sp in kept),
        tuple(sp.unit_family for sp in kept),
        tuple(sp.comparator for sp in kept),
    )


def extract_masked_clause_mentions(
    clause: str,
    *,
    mask_token: str = "[MASK]",
) -> tuple[str, tuple[float, ...]]:
    """Extract canonicalized numeric measurements in a clause and replace each span with ``mask_token``."""
    masked, vals, _ = extract_masked_clause_mentions_with_units(clause, mask_token=mask_token)
    return masked, vals


def canonicalize_note_units_text(
    text: str,
    *,
    extended_units: bool = False,
    allow_kv_ratios: bool = False,
    compositional_units: bool = False,
) -> str:
    """Row-independent SI physical unit canonicalization of raw clinical text (ZERO lab names).

    Replaces recognized ``<number><SI unit>`` spans (e.g. ``135 K/uL``, ``135 x10^3/uL``,
    ``135,000 cells/uL``, ``42mm``, ``4.2 cm``) with canonical plain-decimal value + canonical
    unit (``135000 /uL``, ``4.2 cm``), ensuring all downstream lexical and neural blocks are
    strictly invariant to equivalent physical unit expressions.
    """
    if not text:
        return ""
    raw = _propagate_slash_numeric_trailing_unit(
        _propagate_shared_head_trailing_unit(
            _expand_parallel_slash_pairs(
                str(text).replace("\u2212", "-"),
                extended_units=extended_units,
                allow_kv_ratios=allow_kv_ratios,
                compositional_units=compositional_units,
            ),
            extended_units=extended_units,
            compositional_units=compositional_units,
        ),
        extended_units=extended_units,
        allow_kv_ratios=allow_kv_ratios,
        compositional_units=compositional_units,
    )
    if HTR_NUMBER_PATTERN.search(raw) is None:
        return raw
    kept = _find_clause_span_mentions(
        raw,
        extended_units=extended_units,
        allow_kv_ratios=allow_kv_ratios,
        compositional_units=compositional_units,
    )
    if not kept:
        return raw
    parts: list[str] = []
    cursor = 0
    changed = False
    for sp in kept:
        if sp.unit_family == "unknown":
            continue
        parts.append(raw[cursor : sp.span_start])
        num_str = _fmt_canonical_number(sp.canonical_value)
        rep = f"{num_str} {sp.canonical_unit}" if sp.canonical_unit else num_str
        parts.append(rep)
        cursor = sp.span_end
        changed = True
    if not changed:
        return raw
    parts.append(raw[cursor:])
    return "".join(parts)


def canonicalize_study_notes_units(
    study: FactualStudy,
    *,
    extended_units: bool = False,
    allow_kv_ratios: bool = False,
    compositional_units: bool = False,
) -> FactualStudy:
    """Return a shallow FactualStudy copy with SI physical units canonicalized per note independently."""
    if study.histories_ctx is None and study.histories_q is None:
        return study

    def _canon_hists(hists: Sequence[PatientHistory] | None) -> tuple[PatientHistory, ...] | None:
        if hists is None:
            return None
        out: list[PatientHistory] = []
        for h in hists:
            if not h.notes:
                out.append(h)
                continue
            new_notes = tuple(
                PatientNote(
                    day=nt.day,
                    note_type=nt.note_type,
                    text=canonicalize_note_units_text(
                        nt.text,
                        extended_units=extended_units,
                        allow_kv_ratios=allow_kv_ratios,
                        compositional_units=compositional_units,
                    ),
                )
                for nt in h.notes
            )
            out.append(
                PatientHistory(
                    notes=new_notes,
                    labs=h.labs,
                    vitals=h.vitals,
                    pros=h.pros,
                    encounters=h.encounters,
                )
            )
        return tuple(out)

    return FactualStudy(
        study_id=study.study_id,
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx,
        Y_ctx=study.Y_ctx,
        n_q=study.n_q,
        X_manual_ctx=study.X_manual_ctx,
        X_manual_q=study.X_manual_q,
        manual_feature_names=study.manual_feature_names,
        histories_ctx=_canon_hists(study.histories_ctx),
        histories_q=_canon_hists(study.histories_q),
        event_time_ctx=study.event_time_ctx,
        event_indicator_ctx=study.event_indicator_ctx,
        rmst_horizon=study.rmst_horizon,
    )


def _trim_local_window(
    masked_clause: str,
    slot_idx: int,
    *,
    mask_token: str = "[MASK]",
    max_words: int = 44,
) -> tuple[str, int]:
    """If a masked clause is very long, slice a deterministic word window centered on slot_idx."""
    words = masked_clause.split()
    if len(words) <= max_words:
        return masked_clause, slot_idx
    mask_positions = [i for i, w in enumerate(words) if w == mask_token]
    if slot_idx >= len(mask_positions):
        return masked_clause, slot_idx
    center = mask_positions[slot_idx]
    half = max_words // 2
    lo = max(0, center - half)
    hi = min(len(words), lo + max_words)
    lo = max(0, hi - max_words)
    sub = words[lo:hi]
    new_slot = sum(1 for i in range(lo, center) if words[i] == mask_token)
    return " ".join(sub), new_slot


@dataclass(frozen=True)
class RawPatientMention:
    """One parsed numeric mention from a single pre-index clinical note."""

    template: str
    slot_idx: int
    value: float
    note_day: float
    note_pos: float
    unit_family: str = "unknown"
    comparator: str = "="


def parse_patient_numeric_mentions(
    history: Any,
    *,
    mask_token: str = "[MASK]",
    strip_markdown: bool = True,
    max_mentions_per_patient: int | None = None,
    max_window_words: int = 44,
    use_copy_forward_dedup: bool = False,
    use_paraphrase_numkm: bool = False,
    use_r10_scale_aware_numkm: bool = False,
) -> list[RawPatientMention]:
    """Strictly row-independent & note-order-invariant parsing of one PatientHistory.

    Filters strictly to pre-index notes (``day <= 0``). When ``use_copy_forward_dedup`` or
    ``use_paraphrase_numkm`` are False (legacy V3.5 base), matches ``c8370880`` bit-for-bit.
    When enabled, deduplicates exact same-day copies, strips contiguous verbatim cross-visit
    carried-forward blocks from later visits, tracks within-note relative clause position on
    long notes (>= 12 clauses), and enables extended SI unit/date-boundary parsing.
    """
    if history is None:
        return []
    r9_cf = bool(use_copy_forward_dedup)
    r10_comp_units = bool(use_r10_scale_aware_numkm)
    r9_syntax = bool(use_copy_forward_dedup or use_paraphrase_numkm or r10_comp_units)
    cap_m = (
        int(max_mentions_per_patient)
        if max_mentions_per_patient is not None
        else (2048 if r9_syntax else 512)
    )
    raw_notes = getattr(history, "notes", None) or ()
    seen_dt: set[tuple[float, str]] = set()
    norm_notes: list[tuple[float, str]] = []
    for nt in raw_notes:
        if isinstance(nt, dict):
            day_raw = nt.get("day", nt.get("day_from_index", 0.0))
            txt_raw = str(nt.get("text", "") or "")
        else:
            day_raw = getattr(nt, "day", getattr(nt, "day_from_index", 0.0))
            txt_raw = str(getattr(nt, "text", "") or "")
        try:
            day = float(day_raw)
        except Exception:
            day = 0.0
        if not math.isfinite(day) or day > 0.0:
            continue
        txt = _clean_markdown_text(txt_raw) if strip_markdown else txt_raw.strip()
        if not txt:
            continue
        if r9_cf:
            if (day, txt) not in seen_dt:
                seen_dt.add((day, txt))
                norm_notes.append((day, txt))
        else:
            norm_notes.append((day, txt))

    if not norm_notes:
        return []

    if r9_cf:
        from .neural_text import strip_copy_forward_blocks_for_numeric

        norm_notes = strip_copy_forward_blocks_for_numeric(
            norm_notes, strip_markdown=strip_markdown
        )
        if not norm_notes:
            return []
    else:
        norm_notes.sort(key=lambda item: (item[0], item[1]))

    days = [d for d, _ in norm_notes]
    min_d, max_d = min(days), max(days)
    day_span = max_d - min_d
    clause_re = _CLAUSE_SPLIT_RE_R9 if r9_syntax else _CLAUSE_SPLIT_RE_BASE

    out: list[RawPatientMention] = []
    for n_idx, (day, txt) in enumerate(norm_notes):
        if day_span > 1e-9:
            base_note_pos = float((day - min_d) / day_span)
        elif (not r9_cf) and len(norm_notes) > 1:
            base_note_pos = float(n_idx) / float(len(norm_notes) - 1)
        else:
            base_note_pos = 1.0
        cleaned_txt = _DAY_MARKER_RE.sub(" ", txt)
        pieces = clause_re.split(cleaned_txt)
        n_pieces = len(pieces)
        is_long_note = r9_cf and (n_pieces >= 12)
        for p_idx, piece in enumerate(pieces):
            clause = _strip_clause_preserving_leading_minus(piece)
            if len(clause) < 3 or not any(ch.isalpha() for ch in clause) or not any(ch.isdigit() for ch in clause):
                continue
            masked, vals, fams, cmps = _extract_masked_clause_mentions_full(
                clause,
                mask_token=mask_token,
                extended_units=r9_syntax,
                allow_kv_ratios=r9_syntax,
                compositional_units=r10_comp_units,
            )
            if not vals:
                continue
            clause_pos = (
                float(p_idx) / float(max(n_pieces - 1, 1)) if is_long_note else base_note_pos
            )
            for s_i, (val, ufam, cmp_op) in enumerate(zip(vals, fams, cmps)):
                win_tpl, win_slot = _trim_local_window(
                    masked, s_i, mask_token=mask_token, max_words=max_window_words
                )
                out.append(
                    RawPatientMention(
                        template=win_tpl,
                        slot_idx=win_slot,
                        value=float(val),
                        note_day=day,
                        note_pos=clause_pos,
                        unit_family=ufam,
                        comparator=cmp_op,
                    )
                )
                if (not r9_syntax) and len(out) >= cap_m:
                    return out
    if r9_syntax and len(out) > cap_m:
        # Retain newest mentions rather than truncating the tail of long records
        out = out[-cap_m:]
    return out


# ---------------------------------------------------------------------------
# 2. Stage 1 Container & Frozen [MASK]-Anchor Encoder (Zero Cross-Row Stats)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EncodedMentionSet:
    """Row-independent encoded [MASK]-anchored numeric mentions for a patient split."""

    unique_anchors: tuple[tuple[str, int, str], ...]  # canonical sorted (template, slot_idx, unit_family)
    unique_embs: np.ndarray | sp_sparse.csr_matrix    # (U, D) float64 dense ndarray OR scipy CSR matrix
    patient_ids: np.ndarray                           # (M,) int64 in [0, n_patients)
    anchor_ids: np.ndarray                            # (M,) int64 in [0, U)
    values: np.ndarray                                # (M,) float64 canonical SI values
    note_days: np.ndarray                             # (M,) float64 (<= 0)
    note_pos: np.ndarray                              # (M,) float64 in [0, 1]
    n_patients: int
    embed_dim: int
    n_unique_templates: int
    vocab_terms: tuple[str, ...] = ()

    def subset_patients(self, idx: np.ndarray) -> EncodedMentionSet:
        """Restrict to patient indices ``idx`` (re-indexing patients to 0..len(idx)-1)."""
        idx_arr = np.asarray(idx, dtype=np.int64)
        n_sub = int(idx_arr.size)
        is_sp = sp_sparse.issparse(self.unique_embs)
        empty_embs = (
            sp_sparse.csr_matrix((0, self.embed_dim), dtype=np.float64)
            if is_sp
            else np.zeros((0, self.embed_dim), dtype=np.float64)
        )
        if n_sub == 0 or self.anchor_ids.size == 0:
            return EncodedMentionSet(
                unique_anchors=(),
                unique_embs=empty_embs,
                patient_ids=np.zeros(0, dtype=np.int64),
                anchor_ids=np.zeros(0, dtype=np.int64),
                values=np.zeros(0, dtype=np.float64),
                note_days=np.zeros(0, dtype=np.float64),
                note_pos=np.zeros(0, dtype=np.float64),
                n_patients=n_sub,
                embed_dim=self.embed_dim,
                n_unique_templates=0,
                vocab_terms=self.vocab_terms,
            )
        old_to_new = np.full(self.n_patients, -1, dtype=np.int64)
        old_to_new[idx_arr] = np.arange(n_sub, dtype=np.int64)
        mapped_p = old_to_new[self.patient_ids]
        keep = mapped_p >= 0
        if not np.any(keep):
            return EncodedMentionSet(
                unique_anchors=(),
                unique_embs=empty_embs,
                patient_ids=np.zeros(0, dtype=np.int64),
                anchor_ids=np.zeros(0, dtype=np.int64),
                values=np.zeros(0, dtype=np.float64),
                note_days=np.zeros(0, dtype=np.float64),
                note_pos=np.zeros(0, dtype=np.float64),
                n_patients=n_sub,
                embed_dim=self.embed_dim,
                n_unique_templates=0,
                vocab_terms=self.vocab_terms,
            )
        sub_p = mapped_p[keep]
        sub_a_old = self.anchor_ids[keep]
        sub_v = self.values[keep]
        sub_d = self.note_days[keep]
        sub_pos = self.note_pos[keep]
        used_a, inv_a = np.unique(sub_a_old, return_inverse=True)
        sub_anchors = tuple(self.unique_anchors[int(i)] for i in used_a)
        sub_embs = (
            self.unique_embs[used_a].tocsr().astype(np.float64)
            if is_sp
            else np.ascontiguousarray(self.unique_embs[used_a], dtype=np.float64)
        )
        n_uniq_tpl = len({tpl for tpl, _, _ in sub_anchors})
        return EncodedMentionSet(
            unique_anchors=sub_anchors,
            unique_embs=sub_embs,
            patient_ids=np.ascontiguousarray(sub_p, dtype=np.int64),
            anchor_ids=np.ascontiguousarray(inv_a, dtype=np.int64),
            values=np.ascontiguousarray(sub_v, dtype=np.float64),
            note_days=np.ascontiguousarray(sub_d, dtype=np.float64),
            note_pos=np.ascontiguousarray(sub_pos, dtype=np.float64),
            n_patients=n_sub,
            embed_dim=self.embed_dim,
            n_unique_templates=n_uniq_tpl,
            vocab_terms=self.vocab_terms,
        )


@dataclass(frozen=True)
class NumericStudyCache:
    """Stage 1 cache holding separately encoded context and query [MASK]-anchor mentions."""

    ctx: EncodedMentionSet
    query: EncodedMentionSet
    active: bool
    model_path: str | None
    weights_sha256: str | None
    device_used: str | None
    fallback_reason: str | None
    encode_stats: dict[str, float] = field(default_factory=dict)


class NeuralNumericMentionEncoder:
    """Frozen [MASK]-anchor encoder for clinical numeric mentions (Stage 1).

    Encodes unique masked templates with fixed padding ``max_length=96`` so batch
    composition never perturbs any template's embedding, caches by immutable
    ``(weights_sha256, tokenizer_sha256, resolved_dtype, preprocessing_version,
    masked_template)``, and encodes context templates completely separately from
    query templates.
    """

    def __init__(
        self,
        *,
        model_name_or_path: str | Path | None = None,
        device: str = "auto",
        precision: Literal["auto", "fp16", "bf16", "fp32"] = "auto",
        batch_size: int = 32,
        max_length: int = _DEFAULT_MAX_LENGTH,
        strip_markdown: bool = True,
        mask_token: str = "[MASK]",
        cpu_auto_template_budget: int = 256,
        use_global_cache: bool = True,
        slot_mode: Literal["auto", "hidden", "splade_local"] = "auto",
        encode_fn: Callable[[Sequence[str]], Sequence[np.ndarray]] | None = None,
        encode_fn_id: str | None = None,
        use_copy_forward_dedup: bool = False,
        use_paraphrase_numkm: bool = False,
        use_r10_scale_aware_numkm: bool = False,
    ) -> None:
        self.model_name_or_path = (
            DEFAULT_CLINICAL_ENCODER_PATH
            if model_name_or_path is None
            else str(model_name_or_path)
        )
        self.device = str(device)
        if precision not in ("auto", "fp16", "bf16", "fp32"):
            raise ValueError(f"Unsupported precision={precision!r}")
        if slot_mode not in ("auto", "hidden", "splade_local"):
            raise ValueError(f"Unsupported slot_mode={slot_mode!r}")
        self.precision = str(precision)
        self.slot_mode = str(slot_mode)
        self.batch_size = max(1, min(int(batch_size), _MAX_SAFE_CUDA_BATCH))
        self.max_length = max(16, min(int(max_length), 256))
        self.strip_markdown = bool(strip_markdown)
        self.mask_token = str(mask_token)
        self.cpu_auto_template_budget = max(0, int(cpu_auto_template_budget))
        self.use_global_cache = bool(use_global_cache)
        self.use_copy_forward_dedup = bool(use_copy_forward_dedup)
        self.use_paraphrase_numkm = bool(use_paraphrase_numkm)
        self.use_r10_scale_aware_numkm = bool(use_r10_scale_aware_numkm)
        self._encode_fn = encode_fn
        self._encode_fn_id = encode_fn_id or (
            f"custom:{id(encode_fn)}" if encode_fn is not None else None
        )
        self._local_cache: dict[str, Any] = {}
        self._last_peak_vram_gib: float = 0.0
        self._last_encode_stats: dict[str, float] = {}
        self._cached_vocab_terms: tuple[str, ...] | None = None

    def _resolved_slot_mode(self) -> str:
        if self._encode_fn is not None:
            return "hidden"
        if self.slot_mode != "auto":
            return self.slot_mode
        from oci.longitudinal.clinical_splade import is_clinical_splade_checkpoint

        if is_clinical_splade_checkpoint(self.model_name_or_path):
            return "splade_local"
        return "hidden"

    def _load_splade_vocab_terms(self) -> tuple[str, ...]:
        if self._cached_vocab_terms is not None:
            return self._cached_vocab_terms
        if self._resolved_slot_mode() != "splade_local":
            self._cached_vocab_terms = ()
            return ()
        import json

        vp = Path(self.model_name_or_path) / "pruned_vocab.json"
        if vp.exists():
            meta = json.loads(vp.read_text(encoding="utf-8"))
            words = [str(t) for t in meta.get("vocab_terms", ())]
            self._cached_vocab_terms = tuple(f"aff:{w}" for w in words) + tuple(f"neg:{w}" for w in words)
        else:
            self._cached_vocab_terms = ()
        return self._cached_vocab_terms

    @property
    def last_peak_vram_gib(self) -> float:
        return self._last_peak_vram_gib

    @property
    def last_encode_stats(self) -> dict[str, float]:
        return dict(self._last_encode_stats)

    def _resolved_dtype_tag(self) -> str:
        if self._encode_fn is not None:
            return "custom:fp32"
        try:
            import torch

            dev, dt, _ = self._resolve_device_and_dtype(torch)
            return f"{dev.type}:{str(dt).replace('torch.', '')}"
        except Exception:
            return f"{self.device}:{self.precision}"

    @property
    def encoder_fingerprint(self) -> str:
        if self._encode_fn is not None:
            return f"num_fn={self._encode_fn_id}|pre={PREPROCESSING_VERSION}|md={int(self.strip_markdown)}"
        w_sha = compute_encoder_weights_sha256(self.model_name_or_path) or "missing_weights"
        t_sha = compute_tokenizer_sha256(self.model_name_or_path) or "missing_tok"
        dt_tag = self._resolved_dtype_tag()
        base_fp = (
            f"w={w_sha}|tok={t_sha}|dt={dt_tag}|pre={PREPROCESSING_VERSION}"
            f"|len={self.max_length}|md={int(self.strip_markdown)}|mask={self.mask_token}"
        )
        smode = self._resolved_slot_mode()
        return base_fp if smode == "hidden" else f"{base_fp}|slot={smode}_nomask_v2"

    def _cache_key(self, template: str) -> str:
        payload = f"{self.encoder_fingerprint}\x00{template}".encode("utf-8", errors="replace")
        return hashlib.sha256(payload).hexdigest()

    def _cache_get(self, key: str) -> np.ndarray | None:
        global _GLOBAL_TEMPLATE_HITS
        if self.use_global_cache:
            with _TEMPLATE_CACHE_LOCK:
                val = _GLOBAL_TEMPLATE_CACHE.get(key)
                if val is not None:
                    _GLOBAL_TEMPLATE_CACHE.move_to_end(key)
                    _GLOBAL_TEMPLATE_HITS += 1
                    return val
            return None
        return self._local_cache.get(key)

    def _cache_put_many(self, items: Sequence[tuple[str, np.ndarray]]) -> None:
        global _GLOBAL_TEMPLATE_MISSES
        if not items:
            return
        if self.use_global_cache:
            with _TEMPLATE_CACHE_LOCK:
                for key, arr_f32 in items:
                    _GLOBAL_TEMPLATE_CACHE[key] = arr_f32
                    _GLOBAL_TEMPLATE_CACHE.move_to_end(key)
                    _GLOBAL_TEMPLATE_MISSES += 1
                while len(_GLOBAL_TEMPLATE_CACHE) > _MAX_GLOBAL_TEMPLATE_CACHE:
                    _GLOBAL_TEMPLATE_CACHE.popitem(last=False)
        else:
            for key, arr_f32 in items:
                self._local_cache[key] = arr_f32

    def _resolve_device_and_dtype(self, torch_mod: Any) -> tuple[Any, Any, bool]:
        has_cuda = bool(torch_mod.cuda.is_available())
        req = self.device.strip().lower()
        if req == "cpu":
            use_cuda = False
            dev = torch_mod.device("cpu")
        elif req == "auto":
            use_cuda = has_cuda
            dev = torch_mod.device("cuda:0" if has_cuda else "cpu")
        elif req.startswith("cuda"):
            use_cuda = has_cuda
            dev = torch_mod.device(req if has_cuda else "cpu")
        else:
            raise ValueError(f"Unsupported device={self.device!r}")

        if not use_cuda:
            return dev, torch_mod.float32, False
        if self.precision == "fp32":
            return dev, torch_mod.float32, True
        if self.precision == "bf16":
            dt = torch_mod.bfloat16 if torch_mod.cuda.is_bf16_supported() else torch_mod.float16
            return dev, dt, True
        return dev, torch_mod.float16, True

    def _encode_missing_custom(
        self, missing_templates: list[str]
    ) -> tuple[list[np.ndarray], dict[str, float]]:
        assert self._encode_fn is not None
        t0 = time.perf_counter()
        raw = self._encode_fn(missing_templates)
        if len(raw) != len(missing_templates):
            raise ValueError(
                f"Custom encode_fn returned {len(raw)} items for {len(missing_templates)} templates"
            )
        out: list[np.ndarray] = []
        for item in raw:
            arr = np.asarray(item, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.ndim != 2:
                raise ValueError(f"Expected 1D or 2D anchor array per template, got shape {arr.shape}")
            arr = np.where(np.isfinite(arr), arr, 0.0)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            unit = np.divide(arr, np.maximum(norms, 1e-12))
            out.append(np.ascontiguousarray(unit, dtype=np.float32))
        dt = time.perf_counter() - t0
        return out, {
            "n_templates_encoded": float(len(missing_templates)),
            "t_encode_s": float(dt),
            "peak_alloc_gib": 0.0,
            "peak_reserved_gib": 0.0,
            "used_cuda": 0.0,
        }

    def _encode_missing_transformer(
        self, missing_templates: list[str]
    ) -> tuple[list[np.ndarray], dict[str, float], str]:
        """Encode unique masked templates with fixed max_length padding & immediate VRAM cleanup."""
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(1)
        dev, amp_dtype, use_cuda = self._resolve_device_and_dtype(torch)
        dev_str = str(dev)

        t_load0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(self.model_name_or_path, local_files_only=True)
        load_kwargs: dict[str, Any] = {"local_files_only": True}
        if use_cuda and amp_dtype != torch.float32:
            load_kwargs["dtype"] = amp_dtype
        try:
            model = AutoModel.from_pretrained(self.model_name_or_path, **load_kwargs)
        except TypeError:
            if "dtype" in load_kwargs:
                load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            model = AutoModel.from_pretrained(self.model_name_or_path, **load_kwargs)
        model.eval()

        if use_cuda:
            torch.cuda.init()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

        model.to(dev)
        t_load = time.perf_counter() - t_load0

        mask_id = getattr(tok, "mask_token_id", None)
        if mask_id is None:
            mask_id = getattr(tok, "unk_token_id", None)
        if mask_id is None:
            raise RuntimeError("Tokenizer lacks mask_token_id/unk_token_id for [MASK] anchor encoding")
        mask_id = int(mask_id)
        max_pos = int(getattr(model.config, "max_position_embeddings", 512) or 512)
        eff_len = min(self.max_length, max_pos)
        hidden_dim = int(getattr(model.config, "hidden_size", 0))
        if hidden_dim <= 0:
            raise RuntimeError(f"Could not read hidden_size from {self.model_name_or_path!r}")

        t_enc0 = time.perf_counter()
        results: list[np.ndarray] = [
            np.zeros((0, hidden_dim), dtype=np.float32) for _ in range(len(missing_templates))
        ]
        try:
            with torch.no_grad():
                for start in range(0, len(missing_templates), self.batch_size):
                    batch_txt = missing_templates[start : start + self.batch_size]
                    enc = tok(
                        batch_txt,
                        padding="max_length",
                        truncation=True,
                        max_length=eff_len,
                        return_tensors="pt",
                        return_attention_mask=True,
                    )
                    inp_t = enc["input_ids"].to(dev, non_blocking=False)
                    mask_t = enc["attention_mask"].to(dev, non_blocking=False)
                    if use_cuda and amp_dtype != torch.float32:
                        with torch.autocast(device_type="cuda", dtype=amp_dtype):
                            hidden = model(input_ids=inp_t, attention_mask=mask_t).last_hidden_state
                    else:
                        hidden = model(input_ids=inp_t, attention_mask=mask_t).last_hidden_state
                    hidden_f = hidden.float()
                    is_mask = inp_t == mask_id
                    for r in range(len(batch_txt)):
                        cols = torch.nonzero(is_mask[r], as_tuple=False).squeeze(-1)
                        if cols.numel() == 0:
                            results[start + r] = np.zeros((0, hidden_dim), dtype=np.float32)
                            continue
                        mpos = cols.tolist()
                        am_r = mask_t[r]
                        seq_len = int(am_r.sum().item())
                        if len(mpos) == 1:
                            mp = int(mpos[0])
                            vm = hidden_f[r, mp]
                            vm = vm / torch.linalg.vector_norm(vm).clamp_min(1e-12)
                            am_f = am_r.unsqueeze(-1).float()
                            vc = (hidden_f[r] * am_f).sum(dim=0) / am_f.sum().clamp_min(1.0)
                            vc = vc / torch.linalg.vector_norm(vc).clamp_min(1e-12)
                            v = 0.25 * vm + 0.75 * vc
                            v = v / torch.linalg.vector_norm(v).clamp_min(1e-12)
                            results[start + r] = np.ascontiguousarray(
                                v.unsqueeze(0).cpu().numpy(), dtype=np.float32
                            )
                        else:
                            inp_r = inp_t[r]
                            slot_vecs: list[np.ndarray] = []
                            for s_i, mp in enumerate(mpos):
                                vm = hidden_f[r, mp]
                                vm = vm / torch.linalg.vector_norm(vm).clamp_min(1e-12)
                                prev_m = mpos[s_i - 1] if s_i > 0 else 0
                                next_m = mpos[s_i + 1] if s_i + 1 < len(mpos) else max(seq_len - 1, 1)
                                lo = max(1, prev_m + 1, mp - 6)
                                hi = min(max(seq_len - 1, 2), next_m, mp + 4)
                                w_idx = [
                                    j for j in range(lo, hi) if int(inp_r[j].item()) != mask_id
                                ]
                                if w_idx:
                                    vl = hidden_f[r, w_idx].mean(dim=0)
                                    vl = vl / torch.linalg.vector_norm(vl).clamp_min(1e-12)
                                else:
                                    vl = vm
                                v = 0.35 * vm + 0.65 * vl
                                v = v / torch.linalg.vector_norm(v).clamp_min(1e-12)
                                slot_vecs.append(v.cpu().numpy())
                            results[start + r] = np.ascontiguousarray(
                                np.stack(slot_vecs, axis=0), dtype=np.float32
                            )
                    del enc, inp_t, mask_t, hidden, hidden_f, is_mask

            if use_cuda:
                torch.cuda.synchronize(dev)
            t_enc = time.perf_counter() - t_enc0
            peak_alloc = (
                float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3) if use_cuda else 0.0
            )
            peak_res = (
                float(torch.cuda.max_memory_reserved(dev)) / (1024.0**3) if use_cuda else 0.0
            )
        finally:
            del model, tok
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

        self._last_peak_vram_gib = peak_res
        stats = {
            "n_templates_encoded": float(len(missing_templates)),
            "t_load_s": float(t_load),
            "t_encode_s": float(t_enc),
            "peak_alloc_gib": float(peak_alloc),
            "peak_reserved_gib": float(peak_res),
            "used_cuda": 1.0 if use_cuda else 0.0,
        }
        return results, stats, dev_str

    def _encode_missing_splade_local(
        self, missing_templates: list[str]
    ) -> tuple[list[sp_sparse.csr_matrix], dict[str, float], str]:
        """Encode unique masked templates via NO-[MASK] dual-channel Clinical SPLADE slots.

        Strips literal ``[MASK]`` tokens from the token stream fed to ``BiomedClinicalSpladeModel``
        (preventing the MLM training branch from inflating ``nnz``) while preserving exact
        boundary indices for multi-slot local windows and keeping dual-channel polarity gating
        (``aff:<word>`` vs ``neg:<word>``) so negated/resolved distractors stay orthogonal.
        """
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from oci.longitudinal.clinical_splade import load_clinical_splade_checkpoint

        torch.set_num_threads(1)
        dev, amp_dtype, use_cuda = self._resolve_device_and_dtype(torch)
        dev_str = str(dev)

        t_load0 = time.perf_counter()
        if use_cuda:
            torch.cuda.init()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

        model, tok, vocab_meta, splade_cfg = load_clinical_splade_checkpoint(
            self.model_name_or_path,
            device=dev,
            dtype=amp_dtype if (use_cuda and amp_dtype != torch.float32) else None,
            local_files_only=True,
        )
        words = [str(t) for t in vocab_meta.get("vocab_terms", ())]
        ch_names = [str(c) for c in splade_cfg.get("channels", ["aff", "neg"])]
        self._cached_vocab_terms = tuple(f"{ch}:{w}" for ch in ch_names for w in words)
        t_load = time.perf_counter() - t_load0

        cls_id = int(tok.cls_token_id)
        sep_id = int(tok.sep_token_id)
        pad_id = int(tok.pad_token_id)
        # Separator token IDs used to prevent cross-slot leakage in comma/list clauses ("AST [MASK], ALT [MASK]")
        sep_tok_ids: set[int] = set()
        for sym in (",", ";", "|", "/", "and", "or"):
            tid = tok.convert_tokens_to_ids(sym)
            if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
                sep_tok_ids.add(tid)
        max_pos = int(getattr(model.bert.config, "max_position_embeddings", 512) or 512)
        eff_len = min(self.max_length, max_pos)
        inner_cap = max(8, eff_len - 2)
        full_dim = int(splade_cfg["total_sparse_dim"])

        # Split list-style multi-slot clauses ("AST [MASK] , ALT [MASK]" or "WBC [MASK], Hgb [MASK]")
        # into isolated sub-clauses whenever each segment has its own [MASK] and alphabetic label,
        # eliminating cross-slot BERT attention leakage and aligning list slots with singletons.
        sub_seqs_all: list[list[int]] = []
        sub_bounds_all: list[list[int]] = []
        tpl_sub_spans: list[tuple[int, int]] = []  # (start_sub_idx, end_sub_idx) per original tpl

        def _encode_seq_with_slots(text_seg: str) -> tuple[list[int], list[int]]:
            parts_s = text_seg.split(self.mask_token)
            if len(parts_s) < 2:
                return [cls_id, sep_id], []
            toks_acc: list[int] = [cls_id]
            s_pos: list[int] = []
            for p_i, seg in enumerate(parts_s):
                seg_clean = seg.strip()
                if seg_clean:
                    seg_ids = tok.encode(seg_clean, add_special_tokens=False, truncation=False)
                    rem = inner_cap - (len(toks_acc) - 1)
                    if rem > 0:
                        toks_acc.extend(seg_ids[:rem])
                if p_i < len(parts_s) - 1:
                    s_pos.append(len(toks_acc))
            toks_acc.append(sep_id)
            return toks_acc, s_pos

        for tpl in missing_templates:
            n_slots_tpl = tpl.count(self.mask_token)
            st_sub = len(sub_seqs_all)
            split_ok = False
            if n_slots_tpl >= 2:
                # 1. Split on punctuation, slash, or coordinating conjunction ("and", "vs", "while")
                raw_segs = [
                    s.strip()
                    for s in re.split(r"(?:[,;|/]+|\s+(?:and|vs\.?|versus|while)\s+)", tpl, flags=re.IGNORECASE)
                ]
                mask_segs = [s for s in raw_segs if self.mask_token in s]
                if (
                    len(mask_segs) >= 2
                    and sum(s.count(self.mask_token) for s in mask_segs) == n_slots_tpl
                    and all(re.search(r"[A-Za-z]", s.replace(self.mask_token, "")) for s in mask_segs)
                ):
                    split_ok = True
                    for ms in mask_segs:
                        sq, sb = _encode_seq_with_slots(ms)
                        sub_seqs_all.append(sq)
                        sub_bounds_all.append(sb)
                else:
                    # 2. Space-separated left-labeled adjacent measurements ("ALT [MASK] AST [MASK]")
                    parts_adj = tpl.split(self.mask_token)
                    if (
                        len(parts_adj) == n_slots_tpl + 1
                        and all(re.search(r"[A-Za-z]", parts_adj[i]) for i in range(n_slots_tpl))
                        and not re.search(r"[A-Za-z]", parts_adj[-1])
                    ):
                        split_ok = True
                        for i_p in range(n_slots_tpl):
                            seg_adj = f"{parts_adj[i_p].strip()} {self.mask_token}"
                            sq, sb = _encode_seq_with_slots(seg_adj)
                            sub_seqs_all.append(sq)
                            sub_bounds_all.append(sb)
            if not split_ok:
                sq, sb = _encode_seq_with_slots(tpl)
                sub_seqs_all.append(sq)
                sub_bounds_all.append(sb)
            tpl_sub_spans.append((st_sub, len(sub_seqs_all)))

        t_enc0 = time.perf_counter()
        sub_slot_rows: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(len(sub_seqs_all))]
        try:
            with torch.inference_mode():
                for start in range(0, len(sub_seqs_all), self.batch_size):
                    hi_b = min(len(sub_seqs_all), start + self.batch_size)
                    b_n = hi_b - start
                    # Dynamic batch padding (strictly identical attention output; avoids wasted FLOPs on short templates)
                    b_len = min(eff_len, max(2, max(len(sub_seqs_all[start + r]) for r in range(b_n))))
                    inp_t = torch.full((b_n, b_len), pad_id, dtype=torch.long, device=dev)
                    mask_t = torch.zeros((b_n, b_len), dtype=torch.long, device=dev)
                    for r in range(b_n):
                        seq = sub_seqs_all[start + r]
                        l_s = min(len(seq), b_len)
                        inp_t[r, :l_s] = torch.tensor(seq[:l_s], dtype=torch.long, device=dev)
                        mask_t[r, :l_s] = 1

                    if use_cuda and amp_dtype != torch.float32:
                        with torch.autocast(device_type="cuda", dtype=amp_dtype):
                            out_s = model.encode_splade_tokens(inp_t, mask_t)
                    else:
                        out_s = model.encode_splade_tokens(inp_t, mask_t)

                    act_tok = out_s["act_tok"].float()          # (B, L, V_p)
                    g_aff = out_s["g_aff"].float()              # (B, L, 1)
                    g_neg = out_s["g_neg"].float() if "g_neg" in out_s else (1.0 - g_aff)
                    g_unc = out_s["g_unc"].float() if "g_unc" in out_s else None
                    z_full_clause = out_s["z_full"].float()     # (B, C*V_p)

                    for r in range(b_n):
                        mpos = sub_bounds_all[start + r]
                        if not mpos:
                            continue
                        seq_len = int(mask_t[r].sum().item())
                        seq_list = sub_seqs_all[start + r][:seq_len]
                        slot_rows: list[tuple[np.ndarray, np.ndarray]] = []
                        if len(mpos) == 1:
                            v = z_full_clause[r]
                            v = torch.where(v >= 0.05, v, torch.zeros_like(v))
                            nrm = torch.linalg.vector_norm(v).clamp_min(1e-12)
                            v_np = (v / nrm).cpu().numpy()
                            nz = np.where(v_np > 1e-4)[0]
                            slot_rows.append((nz.astype(np.int32), v_np[nz].astype(np.float32)))
                        else:
                            for s_i, mp in enumerate(mpos):
                                prev_m = mpos[s_i - 1] if s_i > 0 else 1
                                next_m = mpos[s_i + 1] if s_i + 1 < len(mpos) else max(seq_len - 1, 1)
                                lo = max(1, prev_m, mp - 6)
                                for pos_j in range(mp - 1, lo - 1, -1):
                                    if pos_j < len(seq_list) and seq_list[pos_j] in sep_tok_ids:
                                        lo = pos_j + 1
                                        break
                                hi_lim = min(max(seq_len - 1, 2), next_m, mp + 4)
                                # If a preceding label exists to the left of mp and another slot follows,
                                # do NOT bleed rightward into the next slot's label!
                                if lo < mp and s_i + 1 < len(mpos):
                                    hi = mp
                                else:
                                    hi = mp
                                    for pos_j in range(mp, hi_lim):
                                        if pos_j < len(seq_list) and seq_list[pos_j] in sep_tok_ids:
                                            break
                                        hi = pos_j + 1
                                if mp > lo:
                                    w_lo, w_hi = lo, min(hi, mp + 2)
                                    if mp < len(seq_list) and seq_list[mp] in sep_tok_ids:
                                        w_hi = mp
                                else:
                                    w_lo, w_hi = lo, hi
                                if w_hi > w_lo:
                                    sub_act = act_tok[r, w_lo:w_hi]
                                    sub_ga = g_aff[r, w_lo:w_hi]
                                    sub_gn = g_neg[r, w_lo:w_hi]
                                    za = (sub_ga * sub_act).max(dim=0).values
                                    zn = (sub_gn * sub_act).max(dim=0).values
                                    if g_unc is not None:
                                        sub_gu = g_unc[r, w_lo:w_hi]
                                        zu = (sub_gu * sub_act).max(dim=0).values
                                        v = torch.cat([za, zn, zu], dim=-1)
                                    else:
                                        v = torch.cat([za, zn], dim=-1)
                                    if float(torch.linalg.vector_norm(v).item()) < 0.05:
                                        v = z_full_clause[r]
                                else:
                                    v = z_full_clause[r]
                                v = torch.where(v >= 0.05, v, torch.zeros_like(v))
                                nrm = torch.linalg.vector_norm(v).clamp_min(1e-12)
                                v_np = (v / nrm).cpu().numpy()
                                nz = np.where(v_np > 1e-4)[0]
                                slot_rows.append((nz.astype(np.int32), v_np[nz].astype(np.float32)))
                        sub_slot_rows[start + r] = slot_rows

            results: list[sp_sparse.csr_matrix] = [
                sp_sparse.csr_matrix((0, full_dim), dtype=np.float32) for _ in range(len(missing_templates))
            ]
            for t_idx, (s0, s1) in enumerate(tpl_sub_spans):
                slot_rows_t: list[tuple[np.ndarray, np.ndarray]] = []
                for si in range(s0, s1):
                    slot_rows_t.extend(sub_slot_rows[si])
                if not slot_rows_t:
                    continue
                indptr = np.zeros(len(slot_rows_t) + 1, dtype=np.int32)
                tot = 0
                for k_i, (ix, _) in enumerate(slot_rows_t):
                    tot += int(ix.size)
                    indptr[k_i + 1] = tot
                if tot > 0:
                    indices = np.concatenate([ix for ix, _ in slot_rows_t]).astype(np.int32)
                    data = np.concatenate([vl for _, vl in slot_rows_t]).astype(np.float32)
                    results[t_idx] = sp_sparse.csr_matrix(
                        (data, indices, indptr), shape=(len(slot_rows_t), full_dim), dtype=np.float32
                    )
                else:
                    results[t_idx] = sp_sparse.csr_matrix(
                        (len(slot_rows_t), full_dim), dtype=np.float32
                    )
                    del inp_t, mask_t, out_s, act_tok, g_aff, g_neg, z_full_clause

            if use_cuda:
                torch.cuda.synchronize(dev)
            t_enc = time.perf_counter() - t_enc0
            peak_alloc = (
                float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3) if use_cuda else 0.0
            )
            peak_res = (
                float(torch.cuda.max_memory_reserved(dev)) / (1024.0**3) if use_cuda else 0.0
            )
        finally:
            del model, tok
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

        self._last_peak_vram_gib = peak_res
        stats = {
            "n_templates_encoded": float(len(missing_templates)),
            "t_load_s": float(t_load),
            "t_encode_s": float(t_enc),
            "peak_alloc_gib": float(peak_alloc),
            "peak_reserved_gib": float(peak_res),
            "used_cuda": 1.0 if use_cuda else 0.0,
        }
        return results, stats, dev_str

    def encode_templates(
        self, templates: Sequence[str]
    ) -> tuple[dict[str, Any], dict[str, float], str]:
        """Encode unique masked templates deterministically with immutable content-hash caching."""
        uniq = sorted(set(templates))
        if not uniq:
            return {}, {"n_templates_encoded": 0.0, "n_cache_hits": 0.0}, "none"

        out_map: dict[str, Any] = {}
        missing_tpls: list[str] = []
        missing_keys: list[str] = []
        n_hits = 0
        for tpl in uniq:
            ck = self._cache_key(tpl)
            hit = self._cache_get(ck)
            if hit is not None:
                out_map[tpl] = hit
                n_hits += 1
            else:
                missing_tpls.append(tpl)
                missing_keys.append(ck)

        stats: dict[str, float] = {
            "n_templates_total": float(len(uniq)),
            "n_cache_hits": float(n_hits),
            "n_templates_encoded": 0.0,
            "peak_alloc_gib": 0.0,
            "peak_reserved_gib": 0.0,
        }
        dev_str = "custom_callable" if self._encode_fn is not None else self.device
        if missing_tpls:
            if self._encode_fn is not None:
                encoded: Sequence[Any]
                encoded, st = self._encode_missing_custom(missing_tpls)
                dev_str = "custom_callable"
            elif self._resolved_slot_mode() == "splade_local":
                encoded, st, dev_str = self._encode_missing_splade_local(missing_tpls)
            else:
                encoded, st, dev_str = self._encode_missing_transformer(missing_tpls)
            stats.update(st)
            to_store: list[tuple[str, Any]] = []
            for tpl, ck, arr in zip(missing_tpls, missing_keys, encoded):
                out_map[tpl] = arr
                to_store.append((ck, arr))
            self._cache_put_many(to_store)
        elif self._encode_fn is None:
            try:
                import torch

                dev_str = str(self._resolve_device_and_dtype(torch)[0])
            except Exception:
                dev_str = self.device

        self._last_encode_stats = dict(stats)
        return out_map, stats, dev_str

    def _build_encoded_set(
        self,
        per_pat_mentions: list[list[RawPatientMention]],
        tpl_to_slots: dict[str, Any],
    ) -> EncodedMentionSet:
        n_pats = len(per_pat_mentions)
        embed_dim = 0
        is_sparse_slots = False
        for arr in tpl_to_slots.values():
            if len(arr.shape) == 2 and arr.shape[1] > 0:
                embed_dim = int(arr.shape[1])
                is_sparse_slots = sp_sparse.issparse(arr)
                break
        vocab_terms = self._load_splade_vocab_terms() if is_sparse_slots else ()
        if embed_dim == 0:
            return EncodedMentionSet(
                unique_anchors=(),
                unique_embs=(
                    sp_sparse.csr_matrix((0, 0), dtype=np.float64)
                    if is_sparse_slots
                    else np.zeros((0, 0), dtype=np.float64)
                ),
                patient_ids=np.zeros(0, dtype=np.int64),
                anchor_ids=np.zeros(0, dtype=np.int64),
                values=np.zeros(0, dtype=np.float64),
                note_days=np.zeros(0, dtype=np.float64),
                note_pos=np.zeros(0, dtype=np.float64),
                n_patients=n_pats,
                embed_dim=0,
                n_unique_templates=0,
                vocab_terms=vocab_terms,
            )

        valid_triples: set[tuple[str, int, str]] = set()
        kept_rows: list[tuple[int, str, int, str, float, float, float]] = []
        for p_i, mentions in enumerate(per_pat_mentions):
            for m in mentions:
                slots = tpl_to_slots.get(m.template)
                if slots is None or m.slot_idx >= slots.shape[0]:
                    continue
                ufam_key = (
                    f"{m.unit_family}:cens_{'lt' if '<' in m.comparator else 'gt'}"
                    if m.comparator != "="
                    else m.unit_family
                )
                valid_triples.add((m.template, m.slot_idx, ufam_key))
                kept_rows.append(
                    (p_i, m.template, m.slot_idx, ufam_key, m.value, m.note_day, m.note_pos)
                )

        if not kept_rows:
            return EncodedMentionSet(
                unique_anchors=(),
                unique_embs=(
                    sp_sparse.csr_matrix((0, embed_dim), dtype=np.float64)
                    if is_sparse_slots
                    else np.zeros((0, embed_dim), dtype=np.float64)
                ),
                patient_ids=np.zeros(0, dtype=np.int64),
                anchor_ids=np.zeros(0, dtype=np.int64),
                values=np.zeros(0, dtype=np.float64),
                note_days=np.zeros(0, dtype=np.float64),
                note_pos=np.zeros(0, dtype=np.float64),
                n_patients=n_pats,
                embed_dim=embed_dim,
                n_unique_templates=0,
                vocab_terms=vocab_terms,
            )

        uniq_anchors = tuple(sorted(valid_triples))
        anchor_to_id = {tri: idx for idx, tri in enumerate(uniq_anchors)}
        if is_sparse_slots:
            sp_rows: list[sp_sparse.csr_matrix] = []
            for tpl, s_i, _ in uniq_anchors:
                r_mat = tpl_to_slots[tpl].getrow(s_i).astype(np.float64)
                nrm = float(np.sqrt(r_mat.multiply(r_mat).sum()))
                if nrm > 1e-12:
                    r_mat = r_mat * (1.0 / nrm)
                sp_rows.append(r_mat)
            unique_embs: Any = sp_sparse.vstack(sp_rows, format="csr", dtype=np.float64)
        else:
            unique_embs = np.zeros((len(uniq_anchors), embed_dim), dtype=np.float64)
            for idx, (tpl, s_i, _) in enumerate(uniq_anchors):
                v = tpl_to_slots[tpl][s_i].astype(np.float64)
                nrm = float(np.linalg.norm(v))
                unique_embs[idx] = v / max(nrm, 1e-12)

        m_tot = len(kept_rows)
        patient_ids = np.zeros(m_tot, dtype=np.int64)
        anchor_ids = np.zeros(m_tot, dtype=np.int64)
        values = np.zeros(m_tot, dtype=np.float64)
        note_days = np.zeros(m_tot, dtype=np.float64)
        note_pos = np.zeros(m_tot, dtype=np.float64)
        for idx, (p_i, tpl, s_i, ufam, val, nd, np_v) in enumerate(kept_rows):
            patient_ids[idx] = p_i
            anchor_ids[idx] = anchor_to_id[(tpl, s_i, ufam)]
            values[idx] = val
            note_days[idx] = nd
            note_pos[idx] = np_v

        n_uniq_tpl = len({tpl for tpl, _, _ in uniq_anchors})
        return EncodedMentionSet(
            unique_anchors=uniq_anchors,
            unique_embs=unique_embs,
            patient_ids=patient_ids,
            anchor_ids=anchor_ids,
            values=values,
            note_days=note_days,
            note_pos=note_pos,
            n_patients=n_pats,
            embed_dim=embed_dim,
            n_unique_templates=n_uniq_tpl,
            vocab_terms=vocab_terms,
        )

    def prepare_study_cache(self, study: Any) -> NumericStudyCache:
        """Parse and encode context and query mentions SEPARATELY (zero cross-split leakage)."""
        n_ctx = int(study.n_ctx)
        n_q = int(study.n_q)
        empty_ctx = EncodedMentionSet(
            unique_anchors=(),
            unique_embs=np.zeros((0, 0), dtype=np.float64),
            patient_ids=np.zeros(0, dtype=np.int64),
            anchor_ids=np.zeros(0, dtype=np.int64),
            values=np.zeros(0, dtype=np.float64),
            note_days=np.zeros(0, dtype=np.float64),
            note_pos=np.zeros(0, dtype=np.float64),
            n_patients=n_ctx,
            embed_dim=0,
            n_unique_templates=0,
        )
        empty_q = EncodedMentionSet(
            unique_anchors=(),
            unique_embs=np.zeros((0, 0), dtype=np.float64),
            patient_ids=np.zeros(0, dtype=np.int64),
            anchor_ids=np.zeros(0, dtype=np.int64),
            values=np.zeros(0, dtype=np.float64),
            note_days=np.zeros(0, dtype=np.float64),
            note_pos=np.zeros(0, dtype=np.float64),
            n_patients=n_q,
            embed_dim=0,
            n_unique_templates=0,
        )

        hist_ctx = getattr(study, "histories_ctx", None)
        hist_q = getattr(study, "histories_q", None)
        has_notes = hist_ctx is not None and any(len(getattr(h, "notes", ())) > 0 for h in hist_ctx)
        if not has_notes:
            return NumericStudyCache(
                ctx=empty_ctx,
                query=empty_q,
                active=False,
                model_path=None,
                weights_sha256=None,
                device_used=None,
                fallback_reason="no_notes_in_study",
            )

        ctx_parsed = [
            parse_patient_numeric_mentions(
                h,
                mask_token=self.mask_token,
                strip_markdown=self.strip_markdown,
                use_copy_forward_dedup=self.use_copy_forward_dedup,
                use_paraphrase_numkm=self.use_paraphrase_numkm,
                use_r10_scale_aware_numkm=self.use_r10_scale_aware_numkm,
            )
            for h in hist_ctx
        ]
        ctx_tpls = sorted({m.template for ms in ctx_parsed for m in ms})
        if not ctx_tpls:
            return NumericStudyCache(
                ctx=empty_ctx,
                query=empty_q,
                active=False,
                model_path=None,
                weights_sha256=None,
                device_used=None,
                fallback_reason="no_numeric_mentions_in_notes",
            )

        q_parsed = (
            [
                parse_patient_numeric_mentions(
                    h,
                    mask_token=self.mask_token,
                    strip_markdown=self.strip_markdown,
                    use_copy_forward_dedup=self.use_copy_forward_dedup,
                    use_paraphrase_numkm=self.use_paraphrase_numkm,
                    use_r10_scale_aware_numkm=self.use_r10_scale_aware_numkm,
                )
                for h in hist_q
            ]
            if hist_q is not None
            else [[] for _ in range(n_q)]
        )
        q_tpls = sorted({m.template for ms in q_parsed for m in ms})

        model_path: str | None = (
            "custom_callable" if self._encode_fn is not None else self.model_name_or_path
        )
        weights_sha: str | None = None
        if self._encode_fn is None:
            if not Path(self.model_name_or_path).exists():
                return NumericStudyCache(
                    ctx=empty_ctx,
                    query=empty_q,
                    active=False,
                    model_path=model_path,
                    weights_sha256=None,
                    device_used=None,
                    fallback_reason=f"model_path_missing:{self.model_name_or_path}",
                )
            weights_sha = compute_encoder_weights_sha256(self.model_name_or_path)
            try:
                import torch

                if self.device.strip().lower() == "auto" and not torch.cuda.is_available():
                    if self.cpu_auto_template_budget > 0 and len(ctx_tpls) > self.cpu_auto_template_budget:
                        return NumericStudyCache(
                            ctx=empty_ctx,
                            query=empty_q,
                            active=False,
                            model_path=model_path,
                            weights_sha256=weights_sha,
                            device_used=None,
                            fallback_reason=f"cpu_template_budget_exceeded:{len(ctx_tpls)}",
                        )
            except Exception as exc:
                return NumericStudyCache(
                    ctx=empty_ctx,
                    query=empty_q,
                    active=False,
                    model_path=model_path,
                    weights_sha256=weights_sha,
                    device_used=None,
                    fallback_reason=f"load_error:{type(exc).__name__}:{exc}",
                )

        # Encode context unique templates COMPLETELY SEPARATELY from query unique templates
        try:
            ctx_map, ctx_stats, dev_str = self.encode_templates(ctx_tpls)
        except Exception as exc:
            return NumericStudyCache(
                ctx=empty_ctx,
                query=empty_q,
                active=False,
                model_path=model_path,
                weights_sha256=weights_sha,
                device_used=None,
                fallback_reason=f"encode_error:{type(exc).__name__}:{exc}",
            )

        # Failure on new patients must not silently remove a working
        # context encoder and change the fitted model for every patient.
        q_map, q_stats, _ = self.encode_templates(q_tpls) if q_tpls else ({}, {}, dev_str)
        ctx_set = self._build_encoded_set(ctx_parsed, ctx_map)
        q_set = self._build_encoded_set(q_parsed, q_map)
        if ctx_set.anchor_ids.size == 0 or ctx_set.embed_dim == 0:
            return NumericStudyCache(
                ctx=empty_ctx,
                query=empty_q,
                active=False,
                model_path=model_path,
                weights_sha256=weights_sha,
                device_used=dev_str,
                fallback_reason="no_valid_mask_anchors",
            )

        merged_stats = dict(ctx_stats)
        merged_stats["n_query_templates_total"] = float(len(q_tpls))
        merged_stats["peak_reserved_gib"] = max(
            float(ctx_stats.get("peak_reserved_gib", 0.0)),
            float(q_stats.get("peak_reserved_gib", 0.0)),
        )
        return NumericStudyCache(
            ctx=ctx_set,
            query=q_set,
            active=True,
            model_path=model_path,
            weights_sha256=weights_sha,
            device_used=dev_str,
            fallback_reason=None,
            encode_stats=merged_stats,
        )

    def encode_histories_split(self, histories: Sequence[Any] | None, *, n_fallback: int = 0) -> EncodedMentionSet:
        """Parse and encode a single split of patient histories for standalone ``.predict()``."""
        if histories is None or len(histories) == 0:
            n_p = int(n_fallback) if histories is None else 0
            return EncodedMentionSet(
                unique_anchors=(),
                unique_embs=np.zeros((0, 0), dtype=np.float64),
                patient_ids=np.zeros(0, dtype=np.int64),
                anchor_ids=np.zeros(0, dtype=np.int64),
                values=np.zeros(0, dtype=np.float64),
                note_days=np.zeros(0, dtype=np.float64),
                note_pos=np.zeros(0, dtype=np.float64),
                n_patients=n_p,
                embed_dim=0,
                n_unique_templates=0,
            )
        parsed = [
            parse_patient_numeric_mentions(
                h,
                mask_token=self.mask_token,
                strip_markdown=self.strip_markdown,
                use_copy_forward_dedup=self.use_copy_forward_dedup,
                use_paraphrase_numkm=self.use_paraphrase_numkm,
                use_r10_scale_aware_numkm=self.use_r10_scale_aware_numkm,
            )
            for h in histories
        ]
        tpls = sorted({m.template for ms in parsed for m in ms})
        if not tpls:
            return self._build_encoded_set(parsed, {})
        tpl_map, _, _ = self.encode_templates(tpls)
        return self._build_encoded_set(parsed, tpl_map)


# ---------------------------------------------------------------------------
# 3. Stage 2 — Strictly Fold-Local NumKM with 3-Stage Unit & Scale Vetoes
# ---------------------------------------------------------------------------


def _slog1p(v: float) -> float:
    return math.copysign(math.log1p(abs(v)), v)


def _r10_pos_log(v: float) -> float:
    return math.log(max(float(v), 1e-300))


def _units_compatible(fam_a: str, fam_b: str) -> bool:
    """Two known unit families must match; censored comparators never merge with exact or opposite direction."""
    if ":cens_" in fam_a or ":cens_" in fam_b:
        return fam_a == fam_b
    if fam_a == "unknown" or fam_b == "unknown":
        return True
    return fam_a == fam_b


def _scales_compatible(
    med_a: float,
    iqr_a: float,
    med_b: float,
    iqr_b: float,
    *,
    min_tol: float = 2.5,
    iqr_mult: float = 2.5,
) -> bool:
    tol = max(float(min_tol), float(iqr_mult) * max(float(iqr_a), float(iqr_b)))
    return abs(float(med_a) - float(med_b)) <= tol


@dataclass
class _TypedCentroidSet:
    """Converged tr centroids carrying unit_family and signed-log/natural-log scale bounds for safe routing."""

    embs: np.ndarray            # (K, D) float64 L2-normalized
    unit_families: list[str]    # len K ("unknown" or canonical family)
    slog_meds: np.ndarray       # (K,) float64
    slog_iqrs: np.ndarray       # (K,) float64
    is_tight: list[bool] | None = None
    priors: np.ndarray | None = None
    is_pos_scale: list[bool] | None = None
    is_const_sink: list[bool] | None = None
    proto_embs: np.ndarray | None = None         # (P, D) multi-prototype member embeddings
    proto_cluster_ids: np.ndarray | None = None  # (P,) int64 mapping each prototype -> cluster id


def _row_to_dense(mat: Any, row_idx: int) -> np.ndarray:
    if sp_sparse.issparse(mat):
        return np.asarray(mat.getrow(int(row_idx)).toarray(), dtype=np.float64).ravel()
    return np.asarray(mat[int(row_idx)], dtype=np.float64).copy()


def _weighted_row_sum(mat: Any, weights: np.ndarray) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if sp_sparse.issparse(mat):
        return np.asarray(mat.T @ w, dtype=np.float64).ravel()
    return np.asarray(w @ mat, dtype=np.float64).ravel()


def _fit_typed_spherical_kmeans_np(
    pool_embs: Any,
    pool_fams: Sequence[str],
    anchor_slog_meds: np.ndarray,
    anchor_slog_iqrs: np.ndarray,
    k: int,
    *,
    weights: np.ndarray,
    n_iter: int = 12,
    seed_stop_sim: float = 0.80,
    merge_sim: float = 0.72,
    cannot_merge_pairs: set[tuple[int, int]] | None = None,
) -> _TypedCentroidSet:
    """Deterministic, row-order-invariant spherical k-means with unit, scale & same-clause slot vetoes.

    Supports both dense float64 arrays and ``scipy.sparse.csr_matrix`` (Clinical SPLADE slots).
    """
    n_pool, dim = pool_embs.shape
    k_max = min(int(k), n_pool)
    if k_max <= 0 or dim <= 0:
        return _TypedCentroidSet(
            embs=np.zeros((0, dim), dtype=np.float64),
            unit_families=[],
            slog_meds=np.zeros(0, dtype=np.float64),
            slog_iqrs=np.zeros(0, dtype=np.float64),
        )

    cm_pairs = cannot_merge_pairs if cannot_merge_pairs else set()
    cm_adj: dict[int, set[int]] = {}
    for a_i, b_i in cm_pairs:
        cm_adj.setdefault(a_i, set()).add(b_i)
        cm_adj.setdefault(b_i, set()).add(a_i)

    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-6)
    w_sqrt = np.sqrt(w)
    mean_v = _weighted_row_sum(pool_embs, w)
    mean_v /= max(float(np.linalg.norm(mean_v)), 1e-12)

    # First seed: extreme anchor farthest from weighted mean
    s0 = np.maximum(1.0 - np.asarray(pool_embs @ mean_v, dtype=np.float64).ravel(), 0.0) * w_sqrt
    first_idx = int(np.argmax(np.round(s0, 12)))

    seed_embs: list[np.ndarray] = [_row_to_dense(pool_embs, first_idx)]
    seed_fams: list[str] = [str(pool_fams[first_idx])]
    seed_meds: list[float] = [float(anchor_slog_meds[first_idx])]
    seed_iqrs: list[float] = [float(anchor_slog_iqrs[first_idx])]
    seed_pool_idxs: list[int] = [first_idx]

    def _compat_sim_to_seed(si: int) -> np.ndarray:
        raw_s = np.asarray(pool_embs @ seed_embs[si], dtype=np.float64).ravel()
        c_fam, c_med, c_iqr = seed_fams[si], seed_meds[si], seed_iqrs[si]
        s_pi = seed_pool_idxs[si]
        blocked = cm_adj.get(s_pi)
        out = np.full(n_pool, -2.0, dtype=np.float64)
        for i in range(n_pool):
            if blocked and i in blocked:
                continue
            if _units_compatible(pool_fams[i], c_fam) and _scales_compatible(
                anchor_slog_meds[i], anchor_slog_iqrs[i], c_med, c_iqr, min_tol=2.5, iqr_mult=2.5
            ):
                out[i] = raw_s[i]
        return out

    max_compat_sim = _compat_sim_to_seed(0)
    for _ in range(1, k_max):
        uncovered = max_compat_sim < float(seed_stop_sim)
        if not np.any(uncovered):
            break
        # Completely incompatible / cannot-merge anchors get maximum distance priority!
        eff_dist = np.where(max_compat_sim < -1.5, 2.0, np.maximum(1.0 - max_compat_sim, 0.0))
        score = np.where(uncovered, eff_dist * w_sqrt, -1.0)
        if float(np.max(score)) <= 0.0:
            break
        nxt = int(np.argmax(np.round(score, 12)))
        seed_embs.append(_row_to_dense(pool_embs, nxt))
        seed_fams.append(str(pool_fams[nxt]))
        seed_meds.append(float(anchor_slog_meds[nxt]))
        seed_iqrs.append(float(anchor_slog_iqrs[nxt]))
        seed_pool_idxs.append(nxt)
        max_compat_sim = np.maximum(max_compat_sim, _compat_sim_to_seed(len(seed_embs) - 1))

    centroids = np.ascontiguousarray(np.stack(seed_embs, axis=0), dtype=np.float64)
    c_fams = list(seed_fams)
    c_meds = np.asarray(seed_meds, dtype=np.float64)
    c_iqrs = np.asarray(seed_iqrs, dtype=np.float64)
    k_eff = centroids.shape[0]

    def _compute_compat_sims() -> np.ndarray:
        raw_sims = np.asarray(pool_embs @ centroids.T, dtype=np.float64)  # (n_pool, k_eff)
        compat = np.full((n_pool, k_eff), -2.0, dtype=np.float64)
        for i in range(n_pool):
            fi, mi, qi = pool_fams[i], float(anchor_slog_meds[i]), float(anchor_slog_iqrs[i])
            for ci in range(k_eff):
                if _units_compatible(fi, c_fams[ci]) and _scales_compatible(
                    mi, qi, float(c_meds[ci]), float(c_iqrs[ci]), min_tol=2.5, iqr_mult=2.5
                ):
                    compat[i, ci] = raw_sims[i, ci]
        return compat

    def _assign_with_cannot_merge(compat_sims: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        best_c = np.argmax(np.round(compat_sims, 12), axis=1)
        best_s = compat_sims[np.arange(n_pool), best_c]
        labels = np.where(best_s > -1.5, best_c, -1)
        if cm_pairs and k_eff > 1:
            # Deterministic conflict resolution: keep higher-affinity anchor in contested cluster,
            # route the other distinct same-clause slot to its best non-conflicting compatible cluster.
            for a_i, b_i in sorted(cm_pairs):
                la, lb = int(labels[a_i]), int(labels[b_i])
                if la >= 0 and la == lb:
                    sa, sb = float(compat_sims[a_i, la]), float(compat_sims[b_i, lb])
                    # Prefer keeping the anchor with stronger margin over its runner-up
                    ord_a = np.argsort(-np.round(compat_sims[a_i], 12), kind="mergesort")
                    ord_b = np.argsort(-np.round(compat_sims[b_i], 12), kind="mergesort")
                    alt_a = int(ord_a[1]) if len(ord_a) > 1 else -1
                    alt_b = int(ord_b[1]) if len(ord_b) > 1 else -1
                    marg_a = sa - (float(compat_sims[a_i, alt_a]) if alt_a >= 0 else -2.0)
                    marg_b = sb - (float(compat_sims[b_i, alt_b]) if alt_b >= 0 else -2.0)
                    if round(marg_a, 12) >= round(marg_b, 12):
                        labels[b_i] = alt_b if (alt_b >= 0 and float(compat_sims[b_i, alt_b]) > -1.5) else -1
                    else:
                        labels[a_i] = alt_a if (alt_a >= 0 and float(compat_sims[a_i, alt_a]) > -1.5) else -1
        return labels, best_s

    # Stage 2: Constrained Lloyd iterations (unit, scale & same-clause slot vetoes enforced every step!)
    for _ in range(n_iter):
        compat_sims = _compute_compat_sims()
        labels, best_s = _assign_with_cannot_merge(compat_sims)

        new_c = np.zeros_like(centroids)
        new_fams: list[str] = list(c_fams)
        new_meds = c_meds.copy()
        new_iqrs = c_iqrs.copy()
        for ci in range(k_eff):
            m = labels == ci
            if np.any(m):
                wm = w[m]
                new_c[ci] = _weighted_row_sum(pool_embs[m], wm)
                wsum = float(np.sum(wm))
                new_meds[ci] = float(np.sum(wm * anchor_slog_meds[m]) / wsum)
                new_iqrs[ci] = float(np.max(anchor_slog_iqrs[m]))
                # Majority known unit family among assigned members
                fam_w: dict[str, float] = {}
                for idx_m in np.where(m)[0]:
                    fm = pool_fams[int(idx_m)]
                    if fm != "unknown":
                        fam_w[fm] = fam_w.get(fm, 0.0) + float(w[int(idx_m)])
                if fam_w:
                    new_fams[ci] = max(sorted(fam_w), key=lambda f: fam_w[f])
        norms = np.linalg.norm(new_c, axis=1)
        empty_idx = np.where(norms < 1e-8)[0]
        if empty_idx.size > 0:
            worst_order = np.argsort(np.round(best_s, 12), kind="mergesort")
            for pos_e, ci in enumerate(empty_idx):
                pick = int(worst_order[pos_e % n_pool])
                new_c[ci] = _row_to_dense(pool_embs, pick)
                new_fams[ci] = str(pool_fams[pick])
                new_meds[ci] = float(anchor_slog_meds[pick])
                new_iqrs[ci] = float(anchor_slog_iqrs[pick])
            norms = np.linalg.norm(new_c, axis=1)
        centroids = new_c / np.maximum(norms[:, None], 1e-12)
        c_fams, c_meds, c_iqrs = new_fams, new_meds, new_iqrs

    # Stage 3: Deterministic post-Lloyd merge of close, unit-, scale- & slot-compatible centroids
    if centroids.shape[0] > 1:
        compat_sims = _compute_compat_sims()
        labels, _ = _assign_with_cannot_merge(compat_sims)

        c_list = [centroids[ci].copy() for ci in range(k_eff)]
        w_list = [max(float(np.sum(w[labels == ci])), 1e-6) for ci in range(k_eff)]
        f_list = list(c_fams)
        m_list = [float(x) for x in c_meds]
        q_list = [float(x) for x in c_iqrs]
        mem_list = [set(np.where(labels == ci)[0].tolist()) for ci in range(k_eff)]

        while len(c_list) > 1:
            C_mat = np.stack(c_list, axis=0)
            S_cc = C_mat @ C_mat.T
            np.fill_diagonal(S_cc, -2.0)
            for i in range(len(c_list)):
                for j in range(i + 1, len(c_list)):
                    ok_u = _units_compatible(f_list[i], f_list[j])
                    ok_s = _scales_compatible(
                        m_list[i], q_list[i], m_list[j], q_list[j], min_tol=1.5, iqr_mult=1.5
                    )
                    ok_cm = True
                    if cm_pairs:
                        for mi in mem_list[i]:
                            adj_mi = cm_adj.get(mi)
                            if adj_mi and (adj_mi & mem_list[j]):
                                ok_cm = False
                                break
                    if not (ok_u and ok_s and ok_cm):
                        S_cc[i, j] = -2.0
                        S_cc[j, i] = -2.0
            flat_best = int(np.argmax(np.round(S_cc, 12)))
            bi, bj = divmod(flat_best, len(c_list))
            if float(S_cc[bi, bj]) < float(merge_sim):
                break
            a, b = (bi, bj) if bi < bj else (bj, bi)
            wa, wb = w_list[a], w_list[b]
            merged = wa * c_list[a] + wb * c_list[b]
            merged /= max(float(np.linalg.norm(merged)), 1e-12)
            c_list[a] = merged
            w_list[a] = wa + wb
            mem_list[a] = mem_list[a] | mem_list[b]
            if f_list[a] == "unknown" and f_list[b] != "unknown":
                f_list[a] = f_list[b]
            m_list[a] = (wa * m_list[a] + wb * m_list[b]) / (wa + wb)
            q_list[a] = max(q_list[a], q_list[b])
            del c_list[b], w_list[b], f_list[b], m_list[b], q_list[b], mem_list[b]

        centroids = np.ascontiguousarray(np.stack(c_list, axis=0), dtype=np.float64)
        c_fams = f_list
        c_meds = np.asarray(m_list, dtype=np.float64)
        c_iqrs = np.asarray(q_list, dtype=np.float64)

    return _TypedCentroidSet(
        embs=centroids,
        unit_families=c_fams,
        slog_meds=c_meds,
        slog_iqrs=c_iqrs,
    )


@dataclass
class _ClusterRawAggregation:
    """Raw per-(patient, cluster) mention series routed against fixed typed tr centroids."""

    last_raw: np.ndarray        # (n, K) float64 with NaN where absent
    counts: np.ndarray          # (n, K) float64 mention counts
    distinct_days: np.ndarray   # (n, K) int64 count of distinct pre-index days
    series: dict[tuple[int, int], list[tuple[float, float, float, float]]]


def _route_and_collect_mentions(
    mset: EncodedMentionSet,
    tcent: _TypedCentroidSet,
    *,
    sim_threshold: float,
    use_vmf_bipartite: bool = False,
    use_copy_forward_dedup: bool = False,
    use_wide_unit_scale: bool = False,
    use_r10_tight_scale: bool = False,
    safe_pos_fallback: bool = False,
) -> _ClusterRawAggregation:
    """Independently route each mention to its best COMPATIBLE fixed tr centroid (unit + scale veto).

    Strictly row-independent across patients (exact 0.0 query-batch independence). When
    ``use_vmf_bipartite=True`` and centroid dispersion/prior metadata are available, applies
    dispersion-aware vMF thresholds (tight single-template clusters require high match so
    boilerplate never steals novel clinical paraphrases) and greedy 1-to-1 per-note matching
    among distinct anchor templates on the same patient note.
    """
    n_pats = mset.n_patients
    k = int(tcent.embs.shape[0])
    last_raw = np.full((n_pats, k), np.nan, dtype=np.float64)
    counts = np.zeros((n_pats, k), dtype=np.float64)
    distinct_days = np.zeros((n_pats, k), dtype=np.int64)
    series: dict[tuple[int, int], list[tuple[float, float, float, float]]] = {}

    if n_pats == 0 or k == 0 or mset.anchor_ids.size == 0:
        return _ClusterRawAggregation(last_raw, counts, distinct_days, series)

    # Raw similarities on unique anchors once, masked by unit_family compatibility!
    # When multi-prototype member embeddings are present (R10 scale-aware paraphrase clusters),
    # compute max-member cosine per cluster so diverse cross-visit paraphrases don't cancel out.
    n_u = mset.unique_embs.shape[0]
    if (
        tcent.proto_embs is not None
        and tcent.proto_cluster_ids is not None
        and tcent.proto_embs.shape[0] > 0
        and tcent.proto_cluster_ids.size == tcent.proto_embs.shape[0]
    ):
        p_sims = np.asarray(mset.unique_embs @ tcent.proto_embs.T, dtype=np.float64)  # (U, P)
        sims_u = np.full((n_u, k), -2.0, dtype=np.float64)
        for ci in range(k):
            pmask = tcent.proto_cluster_ids == ci
            if np.any(pmask):
                sims_u[:, ci] = np.max(p_sims[:, pmask], axis=1)
            else:
                sims_u[:, ci] = np.asarray(mset.unique_embs @ tcent.embs[ci], dtype=np.float64).ravel()
    else:
        sims_u = np.asarray(mset.unique_embs @ tcent.embs.T, dtype=np.float64)  # (U, K)
    unit_ok = np.zeros((n_u, k), dtype=bool)
    for aid in range(n_u):
        uf = mset.unique_anchors[aid][2]
        for ci in range(k):
            if _units_compatible(uf, tcent.unit_families[ci]):
                unit_ok[aid, ci] = True
    sims_u_masked = np.where(unit_ok, sims_u, -2.0)

    # Precompute per-cluster routing scale tolerance: keep tight 2.8/3*IQR for unitless
    # "unknown" clusters (and unknown incoming mentions), while relaxing known physical SI
    # unit-matched pairs whenever Round 9 wide-unit routing or vMF bipartite routing is active.
    wide_unit_enabled = bool(use_wide_unit_scale or use_vmf_bipartite)
    has_r10_pos = bool(tcent.is_pos_scale is not None and len(tcent.is_pos_scale) == k)
    has_r10_sink = bool(tcent.is_const_sink is not None and len(tcent.is_const_sink) == k)
    tight_scale_tols = np.maximum(2.8, 3.0 * tcent.slog_iqrs)
    if bool(use_r10_tight_scale):
        wide_scale_tols = np.asarray(
            [
                max(8.5, 4.5 * float(tcent.slog_iqrs[ci]))
                if tcent.unit_families[ci] != "unknown"
                else float(tight_scale_tols[ci])
                for ci in range(k)
            ],
            dtype=np.float64,
        )
    else:
        wide_scale_tols = np.asarray(
            [
                max(7.5, 4.0 * float(tcent.slog_iqrs[ci]))
                if tcent.unit_families[ci] != "unknown"
                else float(tight_scale_tols[ci])
                for ci in range(k)
            ],
            dtype=np.float64,
        )
    anchor_fams = [str(mset.unique_anchors[aid][2]) for aid in range(n_u)]

    cell_day_hits: dict[tuple[int, int], dict[float, list[tuple[float, float, float]]]] = {}
    if use_vmf_bipartite and tcent.is_tight is not None and tcent.priors is not None and len(tcent.is_tight) == k:
        c_tight = tcent.is_tight
        c_sink = tcent.is_const_sink if has_r10_sink else None
        c_pos = tcent.is_pos_scale if has_r10_pos else None
        c_log_prior = np.log(np.maximum(np.asarray(tcent.priors, dtype=np.float64), 1e-4))
        per_note_items: dict[tuple[int, float], list[tuple[int, float, float]]] = {}
        for idx in range(mset.anchor_ids.size):
            val = float(mset.values[idx])
            if not math.isfinite(val):
                continue
            p = int(mset.patient_ids[idx])
            nd = float(mset.note_days[idx])
            aid = int(mset.anchor_ids[idx])
            npos = float(mset.note_pos[idx])
            per_note_items.setdefault((p, nd), []).append((aid, npos, val))

        for (p, nd), items in per_note_items.items():
            cands: list[tuple[float, float, int, int, int, float, float]] = []
            for ii, (aid, npos, val) in enumerate(items):
                sv_slog = _slog1p(val)
                sv_pos = _r10_pos_log(val) if val > 0.0 else None
                row_s = sims_u_masked[aid]
                uf_in = anchor_fams[aid]
                for ci in range(k):
                    sim = float(row_s[ci])
                    if sim <= -1.5:
                        continue
                    exact_known_unit = bool(uf_in != "unknown" and uf_in == tcent.unit_families[ci])
                    is_sink_ci = bool(c_sink is not None and c_sink[ci])
                    use_pos_ci = bool(c_pos is not None and c_pos[ci])
                    if use_pos_ci:
                        if sv_pos is None:
                            if safe_pos_fallback:
                                sv = sv_slog
                            else:
                                continue
                        else:
                            sv = sv_pos
                    else:
                        sv = sv_slog
                    # For exact-unit constant calibration sinks under R10, allow wide scale margin
                    # so unseen query calibration constants with different nominal setpoints still
                    # route cleanly into the discarded sink instead of leaking into clinical clusters.
                    if is_sink_ci and exact_known_unit:
                        tol_ci = max(12.0, float(wide_scale_tols[ci]))
                    else:
                        tol_ci = float(wide_scale_tols[ci]) if (wide_unit_enabled and exact_known_unit) else float(tight_scale_tols[ci])
                    if abs(sv - float(tcent.slog_meds[ci])) > tol_ci:
                        continue
                    if is_sink_ci:
                        thr_c = 0.0 if exact_known_unit else max(0.80, float(sim_threshold))
                    elif c_tight[ci]:
                        thr_c = max(0.80, float(sim_threshold))
                    elif exact_known_unit:
                        thr_c = 0.0 if bool(use_r10_tight_scale) else min(0.20, float(sim_threshold))
                    else:
                        thr_c = float(sim_threshold)
                    if sim < thr_c:
                        continue
                    score = sim + 0.10 * float(c_log_prior[ci])
                    cands.append((round(score, 12), round(sim, 12), ii, ci, aid, npos, val))
            cands.sort(key=lambda item: (-item[0], -item[1], item[3], item[2]))
            used_items: set[int] = set()
            claimed_anchor_by_cluster: dict[int, int] = {}
            for _, sim_r, ii, ci, aid, npos, val in cands:
                if ii in used_items:
                    continue
                prev_aid = claimed_anchor_by_cluster.get(ci)
                # Distinct templates on the same note route 1-to-1; repeated identical templates still accumulate
                if prev_aid is not None and prev_aid != aid:
                    continue
                used_items.add(ii)
                claimed_anchor_by_cluster[ci] = aid
                counts[p, ci] += 1.0
                key = (p, ci)
                dmap = cell_day_hits.get(key)
                if dmap is None:
                    dmap = {}
                    cell_day_hits[key] = dmap
                lst = dmap.get(nd)
                if lst is None:
                    dmap[nd] = [(sim_r, npos, val)]
                else:
                    lst.append((sim_r, npos, val))
    else:
        for idx in range(mset.anchor_ids.size):
            aid = int(mset.anchor_ids[idx])
            val = float(mset.values[idx])
            if not math.isfinite(val):
                continue
            sv_slog = _slog1p(val)
            sv_pos = math.log(val) if val > 0.0 else None
            row_s = sims_u_masked[aid]
            uf_in = anchor_fams[aid]
            # Apply per-mention signed-log scale veto across all clusters; exact known-unit
            # matches use wide_scale_tols when wide_unit_enabled even under sparse anchors.
            if wide_unit_enabled and uf_in != "unknown":
                eff_tols = np.asarray(
                    [
                        float(wide_scale_tols[ci]) if tcent.unit_families[ci] == uf_in else float(tight_scale_tols[ci])
                        for ci in range(k)
                    ],
                    dtype=np.float64,
                )
            else:
                eff_tols = tight_scale_tols
            if bool(safe_pos_fallback) and has_r10_pos:
                sv_vec = np.asarray(
                    [
                        sv_pos if (bool(tcent.is_pos_scale[ci]) and sv_pos is not None) else sv_slog
                        for ci in range(k)
                    ],
                    dtype=np.float64,
                )
                scale_ok = np.abs(sv_vec - tcent.slog_meds) <= eff_tols
            else:
                scale_ok = np.abs(sv_slog - tcent.slog_meds) <= eff_tols
            cand_s = np.where(scale_ok, row_s, -2.0)
            best_c = int(np.argmax(np.round(cand_s, 12)))
            best_sim = float(cand_s[best_c])
            if best_sim < sim_threshold:
                continue

            p = int(mset.patient_ids[idx])
            nd = float(mset.note_days[idx])
            npos = float(mset.note_pos[idx])
            counts[p, best_c] += 1.0
            key = (p, best_c)
            dmap = cell_day_hits.get(key)
            if dmap is None:
                dmap = {}
                cell_day_hits[key] = dmap
            lst = dmap.get(nd)
            if lst is None:
                dmap[nd] = [(best_sim, npos, val)]
            else:
                lst.append((best_sim, npos, val))

    for (p, c), dmap in cell_day_hits.items():
        day_entries: list[tuple[float, float, float, float]] = []
        for nd in sorted(dmap.keys()):
            hits = dmap[nd]
            if (use_copy_forward_dedup or use_vmf_bipartite) and len(hits) >= 2:
                pos_vals = [npos for _, npos, _ in hits]
                max_p, min_p = max(pos_vals), min(pos_vals)
                # On long notes with separated early vs late same-cluster readings (gap >= 0.20),
                # prefer the later within-note update over an earlier carried-forward reading.
                if max_p - min_p >= 0.20:
                    hits = [h for h in hits if h[1] >= max_p - 0.15]
            scores = [s + 0.15 * npos for s, npos, _ in hits]
            best_sc = max(scores)
            win_vals = [v for (s, npos, v), sc in zip(hits, scores) if sc >= best_sc - 1e-6]
            win_sims = [s for (s, npos, _), sc in zip(hits, scores) if sc >= best_sc - 1e-6]
            win_pos = [npos for (_, npos, _), sc in zip(hits, scores) if sc >= best_sc - 1e-6]
            day_entries.append(
                (
                    nd,
                    float(np.mean(win_vals)),
                    float(np.max(win_sims)),
                    float(np.max(win_pos)),
                )
            )
        distinct_days[p, c] = len(day_entries)
        series[(p, c)] = day_entries
        last_raw[p, c] = day_entries[-1][1]

    return _ClusterRawAggregation(last_raw, counts, distinct_days, series)


class _FoldNumericScaler:
    """Strictly tr-fitted median imputation + IQR/SD clip + z-score (ZERO np.empty)."""

    def __init__(self, clip_value: float = 10.0, *, scale_relative: bool = False) -> None:
        self.clip_value = float(clip_value)
        self.scale_relative = bool(scale_relative)
        self.n_in: int = 0
        self.medians: np.ndarray = np.zeros(0, dtype=np.float64)
        self.loc1: np.ndarray = np.zeros(0, dtype=np.float64)
        self.scale1: np.ndarray = np.ones(0, dtype=np.float64)
        self.loc2: np.ndarray = np.zeros(0, dtype=np.float64)
        self.scale2: np.ndarray = np.ones(0, dtype=np.float64)
        self.keep_mask: np.ndarray = np.zeros(0, dtype=bool)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n, p = X.shape
        self.n_in = p
        if p == 0 or n == 0:
            self.keep_mask = np.zeros(p, dtype=bool)
            return np.zeros((n, 0), dtype=np.float64)

        bad = ~np.isfinite(X)
        meds = np.zeros(p, dtype=np.float64)
        for j in range(p):
            col = X[:, j]
            fin = col[~bad[:, j]]
            meds[j] = float(np.median(np.sort(fin))) if fin.size > 0 else 0.0
        X_imp = np.where(bad, meds[None, :], X)

        loc1 = np.zeros(p, dtype=np.float64)
        scale1 = np.ones(p, dtype=np.float64)
        loc2 = np.zeros(p, dtype=np.float64)
        scale2 = np.ones(p, dtype=np.float64)
        keep = np.zeros(p, dtype=bool)
        Z = np.zeros((n, p), dtype=np.float64)
        c = self.clip_value

        for j in range(p):
            col = X_imp[:, j]
            s_col = np.sort(col)
            sd = float(np.std(s_col))
            if self.scale_relative:
                s_ref = max(float(np.max(np.abs(s_col))), 1e-300)
                if sd <= 1e-12 * s_ref:
                    continue
            else:
                if sd <= 1e-12:
                    continue
            med = float(np.median(s_col))
            q25, q75 = np.percentile(s_col, [25.0, 75.0])
            iqr_sd = float(q75 - q25) / _IQR_TO_SD
            if self.scale_relative:
                sc = iqr_sd if iqr_sd > 1e-8 * s_ref else sd
            else:
                sc = iqr_sd if iqr_sd > 1e-8 else sd
            u = np.clip((col - med) / sc, -c, c)
            s_u = np.sort(u)
            u_mu = float(np.mean(s_u))
            u_sd = float(np.std(s_u))
            if u_sd <= 1e-12:
                continue
            loc1[j], scale1[j] = med, sc
            loc2[j], scale2[j] = u_mu, u_sd
            keep[j] = True
            Z[:, j] = np.clip((u - u_mu) / u_sd, -c, c)

        self.medians = meds
        self.loc1, self.scale1 = loc1, scale1
        self.loc2, self.scale2 = loc2, scale2
        self.keep_mask = keep
        return np.ascontiguousarray(Z[:, keep], dtype=np.float64)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n, p = X.shape
        if p != self.n_in:
            raise ValueError(f"Expected {self.n_in} columns, got {p}")
        if p == 0 or not np.any(self.keep_mask):
            return np.zeros((n, 0), dtype=np.float64)
        bad = ~np.isfinite(X)
        X_imp = np.where(bad, self.medians[None, :], X)
        c = self.clip_value
        u = np.clip((X_imp - self.loc1[None, :]) / self.scale1[None, :], -c, c)
        Z = np.clip((u - self.loc2[None, :]) / self.scale2[None, :], -c, c)
        return np.ascontiguousarray(Z[:, self.keep_mask], dtype=np.float64)


@dataclass(frozen=True)
class FoldNumKMResult:
    """Strictly fold-local NumKM value block, cadence additions, and diagnostics."""

    Z_tr: np.ndarray            # (n_tr, p_val) float64 -> "text_num_neural"
    Z_va: np.ndarray            # (n_va, p_val) float64
    Z_q: np.ndarray             # (n_q, p_val) float64
    val_names: list[str]
    cad_tr: np.ndarray          # (n_tr, p_cad) float64 -> append to "cadence"
    cad_va: np.ndarray          # (n_va, p_cad) float64
    cad_q: np.ndarray           # (n_q, p_cad) float64
    cad_names: list[str]
    n_clusters_kept: int
    mean_coverage: float
    cluster_labels: list[str]
    cluster_unit_families: list[str] = field(default_factory=list)
    anisotropy_centering_enabled: bool = True
    anisotropy_centering_applied: bool = False
    nominal_sim_threshold: float = 0.70
    eff_sim_threshold: float = 0.70
    eff_seed_stop_sim: float = 0.80
    eff_merge_sim: float = 0.72
    fitted_model: Any = None


def _transform_cluster_value(v: float, lo: float, hi: float, use_log1p: bool) -> float:
    vc = min(max(v, lo), hi) if hi > lo else v
    if use_log1p:
        return math.log1p(max(vc, 0.0))
    return vc


def _extract_split_matrices(
    agg: _ClusterRawAggregation,
    kept_clusters: list[int],
    multi_flags: list[bool],
    bounds: list[tuple[float, float, bool]],
    *,
    pos_log_bounds: list[tuple[float, float] | None] | None = None,
    use_r10_log_stats: bool = False,
    r11_hier_dual_stats: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build raw value matrix (with NaNs) and raw cadence matrix (missingness + log1p counts)."""
    n = agg.last_raw.shape[0]
    val_cols: list[np.ndarray] = []
    cad_cols: list[np.ndarray] = []
    pos_list = pos_log_bounds if pos_log_bounds is not None else [None] * len(kept_clusters)
    pos_floor = 1e-300 if use_r10_log_stats else 1e-12
    for c_orig, is_multi, (lo, hi, use_log), pos_b in zip(kept_clusters, multi_flags, bounds, pos_list):
        col_last = np.full(n, np.nan, dtype=np.float64)
        col_miss = np.ones(n, dtype=np.float64)
        col_cnt = np.log1p(agg.counts[:, c_orig])
        col_mean = np.full(n, np.nan, dtype=np.float64) if is_multi else None
        col_delta = np.full(n, np.nan, dtype=np.float64) if is_multi else None
        col_min = np.full(n, np.nan, dtype=np.float64) if is_multi else None
        col_max = np.full(n, np.nan, dtype=np.float64) if is_multi else None
        emit_pos = bool(is_multi and pos_b is not None)
        emit_pos_single = bool((not is_multi) and use_r10_log_stats and pos_b is not None)
        col_first = np.full(n, np.nan, dtype=np.float64) if emit_pos else None
        col_log_last = np.full(n, np.nan, dtype=np.float64) if (emit_pos or emit_pos_single) else None
        col_log_first = np.full(n, np.nan, dtype=np.float64) if (emit_pos and use_r10_log_stats) else None
        col_log_ratio = np.full(n, np.nan, dtype=np.float64) if emit_pos else None
        col_abs_log_ratio = np.full(n, np.nan, dtype=np.float64) if (emit_pos and use_r10_log_stats) else None
        col_log_mean = np.full(n, np.nan, dtype=np.float64) if (emit_pos and use_r10_log_stats) else None
        col_log_min = np.full(n, np.nan, dtype=np.float64) if (emit_pos and use_r10_log_stats) else None
        col_log_max = np.full(n, np.nan, dtype=np.float64) if (emit_pos and use_r10_log_stats) else None

        for p in range(n):
            entries = agg.series.get((p, c_orig))
            if not entries:
                continue
            col_miss[p] = 0.0
            tvals = [_transform_cluster_value(v, lo, hi, use_log) for _, v, _, _ in entries]
            col_last[p] = tvals[-1]
            if emit_pos_single and pos_b is not None and col_log_last is not None:
                p_lo, p_hi = pos_b
                v_last_c = min(max(float(entries[-1][1]), p_lo), p_hi)
                col_log_last[p] = math.log(max(v_last_c, pos_floor))
            if is_multi and col_mean is not None and col_delta is not None and col_min is not None and col_max is not None:
                col_mean[p] = float(np.mean(tvals))
                col_min[p] = float(np.min(tvals))
                col_max[p] = float(np.max(tvals))
                if len(tvals) >= 2:
                    col_delta[p] = float(tvals[-1] - tvals[0])
                if emit_pos and pos_b is not None and col_first is not None and col_log_last is not None and col_log_ratio is not None:
                    p_lo, p_hi = pos_b
                    v_first_c = min(max(float(entries[0][1]), p_lo), p_hi)
                    v_last_c = min(max(float(entries[-1][1]), p_lo), p_hi)
                    col_first[p] = tvals[0]
                    ll_last = math.log(max(v_last_c, pos_floor))
                    ll_first = math.log(max(v_first_c, pos_floor))
                    col_log_last[p] = ll_last
                    if use_r10_log_stats and col_log_first is not None and col_log_mean is not None and col_log_min is not None and col_log_max is not None:
                        lvals = [math.log(max(min(max(float(v), p_lo), p_hi), pos_floor)) for _, v, _, _ in entries]
                        col_log_first[p] = ll_first
                        col_log_mean[p] = float(np.mean(lvals))
                        col_log_min[p] = float(np.min(lvals))
                        col_log_max[p] = float(np.max(lvals))
                    if len(entries) >= 2:
                        lr_val = ll_last - ll_first
                        col_log_ratio[p] = lr_val
                        if use_r10_log_stats and col_abs_log_ratio is not None:
                            col_abs_log_ratio[p] = abs(lr_val)

        val_cols.append(col_last)
        if emit_pos_single and col_log_last is not None:
            val_cols.append(col_log_last)
        if is_multi and col_mean is not None and col_delta is not None and col_min is not None and col_max is not None:
            if emit_pos and col_first is not None and col_log_last is not None and col_log_ratio is not None:
                if use_r10_log_stats and col_abs_log_ratio is not None and col_log_first is not None and col_log_mean is not None and col_log_min is not None and col_log_max is not None:
                    if r11_hier_dual_stats:
                        # R11 hierarchical dual-scale longitudinal summary: restores linear (mean, delta)
                        # alongside dimensionless log-fold-change stats at the same 8-column budget.
                        val_cols.extend(
                            (
                                col_log_ratio,
                                col_abs_log_ratio,
                                col_log_last,
                                col_log_mean,
                                col_log_min,
                                col_log_max,
                                col_mean,
                                col_delta,
                            )
                        )
                    else:
                        # Strictly log-space longitudinal summary (avoids redundant linear-scale duplicates)
                        val_cols.extend(
                            (
                                col_log_ratio,
                                col_abs_log_ratio,
                                col_log_last,
                                col_log_first,
                                col_log_mean,
                                col_log_min,
                                col_log_max,
                            )
                        )
                else:
                    val_cols.extend((col_log_ratio, col_log_last, col_first, col_mean, col_delta, col_min, col_max))
            else:
                val_cols.extend((col_mean, col_delta, col_min, col_max))
        cad_cols.extend((col_miss, col_cnt))

    V = np.column_stack(val_cols) if val_cols else np.zeros((n, 0), dtype=np.float64)
    C = np.column_stack(cad_cols) if cad_cols else np.zeros((n, 0), dtype=np.float64)
    return V, C


def _center_normalize_dense_embs(embs: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Apply a strictly tr-fitted centering mean and L2-normalize row-independently."""
    if embs.shape[0] == 0:
        return np.ascontiguousarray(embs, dtype=np.float64)
    centered = np.asarray(embs, dtype=np.float64) - mu[None, :]
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    out = np.zeros_like(centered, dtype=np.float64)
    np.divide(centered, np.maximum(norms, 1e-12), out=out, where=(norms > 1e-12))
    return np.ascontiguousarray(out, dtype=np.float64)


def _center_encoded_mention_set(
    mset: EncodedMentionSet, center_mu: np.ndarray | None
) -> EncodedMentionSet:
    """Return a copy of ``mset`` centered with fold-local ``center_mu`` (no-op if None/sparse)."""
    if center_mu is None or mset.unique_embs.shape[0] == 0 or sp_sparse.issparse(mset.unique_embs):
        return mset
    return EncodedMentionSet(
        unique_anchors=mset.unique_anchors,
        unique_embs=_center_normalize_dense_embs(np.asarray(mset.unique_embs, dtype=np.float64), center_mu),
        patient_ids=mset.patient_ids,
        anchor_ids=mset.anchor_ids,
        values=mset.values,
        note_days=mset.note_days,
        note_pos=mset.note_pos,
        n_patients=mset.n_patients,
        embed_dim=mset.embed_dim,
        n_unique_templates=mset.n_unique_templates,
        vocab_terms=mset.vocab_terms,
    )


def _r10_distributions_compatible(s_a: np.ndarray, s_b: np.ndarray) -> tuple[bool, float]:
    """Round 10 T1b: fold-local distributional overlap + 2-sample KS guard; returns (ok, ks_stat)."""
    if s_a.size == 0 or s_b.size == 0:
        return True, 0.0
    q15_a, q25_a, med_a, q75_a, q85_a = np.percentile(s_a, [15.0, 25.0, 50.0, 75.0, 85.0])
    q15_b, q25_b, med_b, q75_b, q85_b = np.percentile(s_b, [15.0, 25.0, 50.0, 75.0, 85.0])
    iqr_a = max(float(q75_a - q25_a), 0.25)
    iqr_b = max(float(q75_b - q25_b), 0.25)
    if abs(float(med_a) - float(med_b)) > max(0.85, 1.25 * max(iqr_a, iqr_b)):
        return False, 1.0
    ov = min(float(q85_a), float(q85_b)) - max(float(q15_a), float(q15_b))
    if ov < 0.25 * max(min(iqr_a, iqr_b), 0.10):
        return False, 1.0
    ks_stat = 0.0
    if min(int(s_a.size), int(s_b.size)) >= 10:
        comb = np.concatenate([s_a, s_b])
        cdf_a = np.searchsorted(s_a, comb, side="right").astype(np.float64) / float(s_a.size)
        cdf_b = np.searchsorted(s_b, comb, side="right").astype(np.float64) / float(s_b.size)
        ks_stat = float(np.max(np.abs(cdf_a - cdf_b)))
        if ks_stat > 0.45:
            return False, ks_stat
    return True, ks_stat


def _r11_parent_distributions_compatible(s_a: np.ndarray, s_b: np.ndarray) -> tuple[bool, float]:
    """Round 11 R11-07: sample-size-adaptive distributional overlap + KS guard for parent pooling.

    Separates distinct SI scales (e.g. 10x cm/mm, g/dL vs g/L, 18x mg/dL vs mmol/L) and distinct
    high-separation biomarkers while avoiding finite-sample fragmentation of single-unit paraphrases.
    """
    if s_a.size == 0 or s_b.size == 0:
        return True, 0.0
    q10_a, q25_a, med_a, q75_a, q90_a = np.percentile(s_a, [10.0, 25.0, 50.0, 75.0, 90.0])
    q10_b, q25_b, med_b, q75_b, q90_b = np.percentile(s_b, [10.0, 25.0, 50.0, 75.0, 90.0])
    iqr_a = max(float(q75_a - q25_a), 0.25)
    iqr_b = max(float(q75_b - q25_b), 0.25)
    if abs(float(med_a) - float(med_b)) > max(1.05, 1.50 * max(iqr_a, iqr_b)):
        return False, 1.0
    ov = min(float(q90_a), float(q90_b)) - max(float(q10_a), float(q10_b))
    if ov < 0.10 * max(min(iqr_a, iqr_b), 0.10):
        return False, 1.0
    ks_stat = 0.0
    na, nb = int(s_a.size), int(s_b.size)
    if min(na, nb) >= 6:
        comb = np.concatenate([s_a, s_b])
        cdf_a = np.searchsorted(s_a, comb, side="right").astype(np.float64) / float(na)
        cdf_b = np.searchsorted(s_b, comb, side="right").astype(np.float64) / float(nb)
        ks_stat = float(np.max(np.abs(cdf_a - cdf_b)))
        ks_thr = min(0.65, 0.35 + 1.48 * math.sqrt(float(na + nb) / float(max(na * nb, 1))))
        if ks_stat > ks_thr:
            return False, ks_stat
    return True, ks_stat


def _r10_build_1d_rbf_columns(
    V_tr: np.ndarray,
    V_va: np.ndarray,
    V_q: np.ndarray,
    col_names: Sequence[str],
    *,
    max_clusters_rbf: int = 8,
    min_coverage_frac: float = 0.0,
    compact_r11: bool = False,
    specs_out: list[tuple[int, np.ndarray, np.ndarray, list[float], list[float]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Round 10 T1b: strictly tr-fitted 1D multi-scale ECDF-quantile RBF basis (exact 0.0 query-batch independence).

    Operates in scale-free tr-ECDF quantile space u = F_tr(x) in [0, 1] so non-monotone multi-lobe
    longitudinal fold-change waves (abs_log_ratio / log_ratio) and sharp single-visit thresholds
    immediately gain full nonparametric 1D RKHS expressivity across ridge, logistic, Cox-RMST,
    tree, and DINA learners without any keyword/domain assumptions.
    """
    if specs_out is not None:
        specs_out.clear()
    n_tr, n_va, n_q = int(V_tr.shape[0]), int(V_va.shape[0]), int(V_q.shape[0])
    tr_cols: list[np.ndarray] = []
    va_cols: list[np.ndarray] = []
    q_cols: list[np.ndarray] = []
    out_names: list[str] = []

    has_multi_prefix = {
        nm.rsplit("__", 1)[0]
        for nm in col_names
        if nm.endswith("__abs_log_ratio") or nm.endswith("__log_ratio")
    }
    seen_clusters: set[str] = set()
    for j, nm in enumerate(col_names):
        pfx = nm.rsplit("__", 1)[0] if "__" in nm else nm
        if nm.endswith("__abs_log_ratio"):
            if compact_r11:
                band_specs: list[tuple[list[float], float]] = [
                    ([float(x) for x in np.linspace(0.10, 0.90, 5)], 0.14),
                ]
            else:
                band_specs = [
                    ([float(x) for x in np.linspace(0.06, 0.94, 7)], 0.10),
                    ([float(x) for x in np.linspace(0.12, 0.88, 4)], 0.25),
                ]
        elif nm.endswith("__log_ratio"):
            band_specs = [
                ([float(x) for x in np.linspace(0.12, 0.88, 4)], 0.18)
                if compact_r11
                else ([float(x) for x in np.linspace(0.08, 0.92, 5)], 0.14)
            ]
        elif nm.endswith("__last") and (pfx not in has_multi_prefix):
            band_specs = [
                ([float(x) for x in np.linspace(0.10, 0.90, 5)], 0.16)
            ]
        else:
            continue
        col_t = V_tr[:, j]
        fin_t = col_t[np.isfinite(col_t)]
        if fin_t.size < 12:
            continue
        if min_coverage_frac > 0.0 and float(fin_t.size) / float(max(n_tr, 1)) < float(min_coverage_frac):
            continue
        if pfx not in seen_clusters:
            if len(seen_clusters) >= int(max_clusters_rbf):
                continue
            seen_clusters.add(pfx)
        u_vals, u_cnts = np.unique(np.sort(fin_t), return_counts=True)
        if u_vals.size < 6:
            continue
        cdf_vals = (np.cumsum(u_cnts).astype(np.float64) - 0.5 * u_cnts.astype(np.float64)) / float(fin_t.size)
        u_arr = np.ascontiguousarray(u_vals, dtype=np.float64)
        c_arr = np.ascontiguousarray(cdf_vals, dtype=np.float64)

        def _eval_band(vec: np.ndarray, knots_b: list[float], bw_b: float) -> list[np.ndarray]:
            if vec.size == 0:
                return [np.zeros(0, dtype=np.float64) for _ in knots_b]
            fin_m = np.isfinite(vec)
            u_f = np.interp(np.where(fin_m, vec, 0.0), u_arr, c_arr, left=0.0, right=1.0)
            inv_2s2 = 0.5 / (bw_b * bw_b)
            res: list[np.ndarray] = []
            for kt in knots_b:
                diff = u_f - kt
                res.append(np.ascontiguousarray(np.where(fin_m, np.exp(-(diff * diff) * inv_2s2), np.nan), dtype=np.float64))
            return res

        for bi, (knots_b, bw_b) in enumerate(band_specs):
            if specs_out is not None:
                specs_out.append((int(j), u_arr, c_arr, list(knots_b), [float(bw_b)]))
            tr_cols.extend(_eval_band(col_t, knots_b, bw_b))
            va_cols.extend(_eval_band(V_va[:, j], knots_b, bw_b))
            q_cols.extend(_eval_band(V_q[:, j], knots_b, bw_b))
            for ki in range(len(knots_b)):
                out_names.append(f"{nm}__rbf_b{bi}_k{ki:02d}")

    if not tr_cols:
        return (
            np.zeros((n_tr, 0), dtype=np.float64),
            np.zeros((n_va, 0), dtype=np.float64),
            np.zeros((n_q, 0), dtype=np.float64),
            [],
        )
    return (
        np.ascontiguousarray(np.column_stack(tr_cols), dtype=np.float64),
        np.ascontiguousarray(np.column_stack(va_cols), dtype=np.float64),
        np.ascontiguousarray(np.column_stack(q_cols), dtype=np.float64),
        out_names,
    )


def _r10_build_ecdf_hinge_columns(
    V_tr: np.ndarray,
    V_va: np.ndarray,
    V_q: np.ndarray,
    col_names: Sequence[str],
    *,
    eligible_suffixes: tuple[str, ...] = ("__last", "__delta", "__log_ratio"),
    min_coverage_frac: float = 0.0,
    specs_out: list[tuple[int, np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Round 10 T1b: strictly tr-fitted empirical-CDF rank u_c = 2*F_hat - 1 and 3 quantile hinges."""
    if specs_out is not None:
        specs_out.clear()
    n_tr, n_va, n_q = int(V_tr.shape[0]), int(V_va.shape[0]), int(V_q.shape[0])
    tr_cols: list[np.ndarray] = []
    va_cols: list[np.ndarray] = []
    q_cols: list[np.ndarray] = []
    out_names: list[str] = []
    hinge_knots = ((-0.5, "q25"), (0.0, "q50"), (0.5, "q75"))
    for j, nm in enumerate(col_names):
        if not any(nm.endswith(sfx) for sfx in eligible_suffixes):
            continue
        col_t = V_tr[:, j]
        fin_t = col_t[np.isfinite(col_t)]
        if fin_t.size < 8:
            continue
        if min_coverage_frac > 0.0 and float(fin_t.size) / float(max(n_tr, 1)) < float(min_coverage_frac):
            continue
        u_vals, u_cnts = np.unique(np.sort(fin_t), return_counts=True)
        if u_vals.size < 4:
            continue
        cdf_vals = (np.cumsum(u_cnts).astype(np.float64) - 0.5 * u_cnts.astype(np.float64)) / float(fin_t.size)
        if specs_out is not None:
            specs_out.append((int(j), np.ascontiguousarray(u_vals, dtype=np.float64), np.ascontiguousarray(cdf_vals, dtype=np.float64)))

        def _eval_u(vec: np.ndarray) -> np.ndarray:
            if vec.size == 0:
                return np.zeros(0, dtype=np.float64)
            f_hat = np.where(
                np.isfinite(vec),
                np.interp(np.where(np.isfinite(vec), vec, 0.0), u_vals, cdf_vals, left=0.0, right=1.0),
                0.5,
            )
            return np.ascontiguousarray(2.0 * f_hat - 1.0, dtype=np.float64)

        ut = _eval_u(col_t)
        uv = _eval_u(V_va[:, j])
        uq = _eval_u(V_q[:, j])
        tr_cols.append(ut)
        va_cols.append(uv)
        q_cols.append(uq)
        out_names.append(f"{nm}__ecdf")
        for qk, qtag in hinge_knots:
            tr_cols.append(np.maximum(ut - qk, 0.0))
            va_cols.append(np.maximum(uv - qk, 0.0))
            q_cols.append(np.maximum(uq - qk, 0.0))
            out_names.append(f"{nm}__hinge_{qtag}")

    if not tr_cols:
        return (
            np.zeros((n_tr, 0), dtype=np.float64),
            np.zeros((n_va, 0), dtype=np.float64),
            np.zeros((n_q, 0), dtype=np.float64),
            [],
        )
    return (
        np.ascontiguousarray(np.column_stack(tr_cols), dtype=np.float64),
        np.ascontiguousarray(np.column_stack(va_cols), dtype=np.float64),
        np.ascontiguousarray(np.column_stack(q_cols), dtype=np.float64),
        out_names,
    )


def fit_transform_fold_num_km(
    ctx_mentions: EncodedMentionSet,
    q_mentions: EncodedMentionSet,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    *,
    max_clusters: int = 32,
    sim_threshold: float = 0.70,
    max_pool: int = 4096,
    n_iter: int = 12,
    lexical_num_tr: np.ndarray | None = None,
    lexical_dedup_corr: float = 0.98,
    internal_dedup_corr: float = 0.995,
    enable_anisotropy_centering: bool = True,
    preserve_nominal_thresholds: bool = False,
    seed_stop_sim: float | None = None,
    merge_sim: float | None = None,
    use_paraphrase_numkm: bool = False,
    use_copy_forward_dedup: bool = False,
    use_r10_scale_aware_numkm: bool = False,
    use_r11_hier_numkm: bool = False,
    return_model: bool = False,
) -> FoldNumKMResult:
    """Fit typed NumKM STRICTLY on ``tr_idx`` and project ``tr``, ``va``, and ``q`` independently.

    ZERO validation/query/label leakage: ``va_idx`` and ``q_mentions`` never touch centroid
    fitting, unit/scale bounds, coverage filtering, winsorization, log1p decisions, median
    imputation, robust scaling, or collinearity deduplication.
    """
    tr_set = ctx_mentions.subset_patients(tr_idx)
    va_set = ctx_mentions.subset_patients(va_idx)
    n_tr, n_va, n_q = tr_set.n_patients, va_set.n_patients, q_mentions.n_patients

    nom_sim = float(sim_threshold)
    base_seed_stop = float(seed_stop_sim) if seed_stop_sim is not None else max(nom_sim, 0.80)
    base_merge_sim = float(merge_sim) if merge_sim is not None else max(nom_sim, 0.72)

    empty = FoldNumKMResult(
        Z_tr=np.zeros((n_tr, 0), dtype=np.float64),
        Z_va=np.zeros((n_va, 0), dtype=np.float64),
        Z_q=np.zeros((n_q, 0), dtype=np.float64),
        val_names=[],
        cad_tr=np.zeros((n_tr, 0), dtype=np.float64),
        cad_va=np.zeros((n_va, 0), dtype=np.float64),
        cad_q=np.zeros((n_q, 0), dtype=np.float64),
        cad_names=[],
        n_clusters_kept=0,
        mean_coverage=0.0,
        cluster_labels=[],
        cluster_unit_families=[],
        anisotropy_centering_enabled=bool(enable_anisotropy_centering),
        anisotropy_centering_applied=False,
        nominal_sim_threshold=nom_sim,
        eff_sim_threshold=nom_sim,
        eff_seed_stop_sim=base_seed_stop,
        eff_merge_sim=base_merge_sim,
    )

    if max_clusters <= 0 or n_tr < 4 or tr_set.anchor_ids.size == 0 or tr_set.unique_embs.shape[0] == 0:
        return empty

    n_u = tr_set.unique_embs.shape[0]
    counts_u = np.bincount(tr_set.anchor_ids, minlength=n_u).astype(np.float64)
    nz = np.where(counts_u > 0)[0]
    if nz.size == 0:
        return empty

    pool_embs = tr_set.unique_embs[nz]
    pool_w = np.log1p(counts_u[nz])
    pool_anchors = [tr_set.unique_anchors[int(i)] for i in nz]
    pool_orig_ids = nz.tolist()

    # Per-anchor scale median & IQR strictly on tr (label-free scale guard).
    # Under R10 scale-aware mode (or R11 hierarchical pooling), strictly positive anchors use natural
    # log ln(v) so tiny SI values (e.g. pg/mL = 1e-10 g/dL, ng = 1e-9 g) retain full logarithmic resolution!
    r11_hier = bool(use_r11_hier_numkm)
    r10_scale_aware = bool(use_r10_scale_aware_numkm or r11_hier)
    anchor_vals: dict[int, list[float]] = {}
    anchor_raw_vals: dict[int, list[float]] = {}
    for aid_v, val_v in zip(tr_set.anchor_ids.tolist(), tr_set.values.tolist()):
        if math.isfinite(val_v):
            anchor_vals.setdefault(aid_v, []).append(_slog1p(val_v))
            if r10_scale_aware:
                anchor_raw_vals.setdefault(aid_v, []).append(float(val_v))

    if pool_w.size > max_pool:
        n_top = min(max_pool // 2, pool_w.size)
        order_sup = sorted(
            range(pool_w.size),
            key=lambda i: (-round(float(pool_w[i]), 9), pool_anchors[i]),
        )
        top_set = set(order_sup[:n_top])
        rem = [i for i in range(pool_w.size) if i not in top_set]
        n_rem = max_pool - n_top
        if len(rem) > n_rem:
            take_r = np.linspace(0, len(rem) - 1, num=n_rem, dtype=np.int64)
            rem = [rem[int(j)] for j in take_r]
        sel = sorted(list(top_set) + rem)
        pool_embs = pool_embs[sel]
        pool_w = pool_w[sel]
        pool_anchors = [pool_anchors[i] for i in sel]
        pool_orig_ids = [pool_orig_ids[i] for i in sel]

    pool_fams = [a[2] for a in pool_anchors]
    anchor_slog_meds = np.zeros(len(pool_orig_ids), dtype=np.float64)
    anchor_slog_iqrs = np.full(len(pool_orig_ids), 0.25, dtype=np.float64)
    anchor_slog_sorted: list[np.ndarray] = []
    anchor_is_pos: list[bool] = [False] * len(pool_orig_ids)
    anchor_is_const_sink: list[bool] = [False] * len(pool_orig_ids)
    for pi, oid in enumerate(pool_orig_ids):
        if r10_scale_aware:
            rv = anchor_raw_vals.get(oid)
            if rv:
                rarr = np.sort(np.asarray(rv, dtype=np.float64))
                v_ref = max(float(np.max(np.abs(rarr))), 1e-300)
                if rarr.size >= 6:
                    q10_r, q90_r = np.percentile(rarr, [10.0, 90.0])
                    if float(np.std(rarr)) <= 1e-6 * v_ref or float(q90_r - q10_r) <= 1e-6 * v_ref:
                        anchor_is_const_sink[pi] = True
                if float(rarr[0]) > 0.0:
                    anchor_is_pos[pi] = True
                    sv = np.log(np.maximum(rarr, 1e-300))
                else:
                    sv = np.sort(np.asarray(anchor_vals.get(oid, []), dtype=np.float64))
                anchor_slog_meds[pi] = float(np.median(sv))
                q25, q75 = np.percentile(sv, [25.0, 75.0])
                anchor_slog_iqrs[pi] = max(float(q75 - q25), 0.25)
                anchor_slog_sorted.append(sv)
            else:
                anchor_slog_sorted.append(np.zeros(0, dtype=np.float64))
        else:
            vs = anchor_vals.get(oid)
            if vs:
                sv = np.sort(np.asarray(vs, dtype=np.float64))
                anchor_slog_meds[pi] = float(np.median(sv))
                q25, q75 = np.percentile(sv, [25.0, 75.0])
                anchor_slog_iqrs[pi] = max(float(q75 - q25), 0.25)
                anchor_slog_sorted.append(sv)
            else:
                anchor_slog_sorted.append(np.zeros(0, dtype=np.float64))

    # Identify distinct co-occurring same-clause slots on tr (Astra §5.2), and under
    # use_paraphrase_numkm=True also generalize to distinct same-note co-occurring concepts
    # (excluding near-duplicate copies of the same numeric reading) plus cross-visit patient
    # co-occurrence for domain-general paraphrase clustering.
    tpl_to_pool: dict[str, list[int]] = {}
    for pi, (tpl_s, _slot_s, _fam_s) in enumerate(pool_anchors):
        tpl_to_pool.setdefault(tpl_s, []).append(pi)
    cannot_merge_pairs: set[tuple[int, int]] = set()
    multi_tpls = [pis for pis in tpl_to_pool.values() if len(pis) >= 2]
    oid_to_pi = {oid: pi for pi, oid in enumerate(pool_orig_ids)}
    pd_vals: dict[int, dict[tuple[int, float], float]] = {}
    all_tr_vals_by_pi: dict[int, list[float]] = {}
    pat_co_pairs: dict[tuple[int, int], int] = {}
    pat_visits_by_pi: dict[int, dict[int, list[tuple[float, float]]]] = {}
    pool_raw_counts = np.asarray([float(counts_u[oid]) for oid in pool_orig_ids], dtype=np.float64)
    if multi_tpls or bool(use_paraphrase_numkm) or r10_scale_aware:
        note_pis: dict[tuple[int, float], set[int]] = {}
        pat_pis: dict[int, set[int]] = {}
        for p_v, aid_v, d_v, val_v in zip(
            tr_set.patient_ids.tolist(),
            tr_set.anchor_ids.tolist(),
            tr_set.note_days.tolist(),
            tr_set.values.tolist(),
        ):
            pi_m = oid_to_pi.get(aid_v)
            if pi_m is not None and math.isfinite(val_v):
                fv = float(val_v)
                pd_vals.setdefault(pi_m, {})[(p_v, d_v)] = fv
                all_tr_vals_by_pi.setdefault(pi_m, []).append(fv)
                if bool(use_paraphrase_numkm) or r10_scale_aware:
                    note_pis.setdefault((p_v, d_v), set()).add(pi_m)
                    pat_pis.setdefault(p_v, set()).add(pi_m)
                if r10_scale_aware:
                    sv_pv = _r10_pos_log(fv) if anchor_is_pos[pi_m] else _slog1p(fv)
                    pat_visits_by_pi.setdefault(pi_m, {}).setdefault(p_v, []).append((float(d_v), sv_pv))

        def _is_near_dup_pair(pa_i: int, pb_i: int, shared_keys: list[tuple[int, float]]) -> bool:
            if len(shared_keys) < 4:
                return False
            va_arr = np.asarray([pd_vals[pa_i][k] for k in shared_keys], dtype=np.float64)
            vb_arr = np.asarray([pd_vals[pb_i][k] for k in shared_keys], dtype=np.float64)
            sd_a, sd_b = float(np.std(va_arr)), float(np.std(vb_arr))
            if sd_a > 1e-12 and sd_b > 1e-12:
                corr_ab = abs(float(np.corrcoef(va_arr, vb_arr)[0, 1]))
                med_diff = float(np.median(np.abs(va_arr - vb_arr)))
                return bool(corr_ab >= 0.98 and med_diff <= 0.05 * max(sd_a, sd_b))
            return bool(float(np.max(np.abs(va_arr - vb_arr))) <= 1e-9)

        for pis in multi_tpls:
            for idx_a in range(len(pis)):
                for idx_b in range(idx_a + 1, len(pis)):
                    pa, pb = pis[idx_a], pis[idx_b]
                    if pool_anchors[pa][1] == pool_anchors[pb][1]:
                        continue
                    ma, mb = pd_vals.get(pa, {}), pd_vals.get(pb, {})
                    shared_keys = [k for k in ma if k in mb]
                    if not _is_near_dup_pair(pa, pb, shared_keys):
                        cannot_merge_pairs.add((min(pa, pb), max(pa, pb)))

        if bool(use_paraphrase_numkm) or r10_scale_aware:
            same_note_co: dict[tuple[int, int], int] = {}
            for pset in note_pis.values():
                if len(pset) < 2:
                    continue
                sp = sorted(pset)
                for ia in range(len(sp)):
                    for ib in range(ia + 1, len(sp)):
                        key_ab = (sp[ia], sp[ib])
                        same_note_co[key_ab] = same_note_co.get(key_ab, 0) + 1
            for (pa, pb), c_ab in same_note_co.items():
                if not _units_compatible(pool_fams[pa], pool_fams[pb]):
                    continue
                min_c = min(int(pool_raw_counts[pa]), int(pool_raw_counts[pb]))
                min_co_thr = max(2, int(0.03 * min_c)) if r10_scale_aware else max(3, int(0.05 * min_c))
                if c_ab >= min_co_thr:
                    ma, mb = pd_vals.get(pa, {}), pd_vals.get(pb, {})
                    shared_keys = [k for k in ma if k in mb]
                    if not _is_near_dup_pair(pa, pb, shared_keys):
                        cannot_merge_pairs.add((pa, pb))
            for pset in pat_pis.values():
                if len(pset) < 2:
                    continue
                sp = sorted(pset)
                for ia in range(len(sp)):
                    for ib in range(ia + 1, len(sp)):
                        if _units_compatible(pool_fams[sp[ia]], pool_fams[sp[ib]]):
                            key_ab = (sp[ia], sp[ib])
                            pat_co_pairs[key_ab] = pat_co_pairs.get(key_ab, 0) + 1

    # Fold-local anisotropy centering for dense Transformer [MASK] embeddings (strictly tr-only!).
    # Pretrained BERT-family token representations occupy a narrow cone (||mean|| ~ 0.85), inflating
    # raw cosines between unrelated same-unit clauses above 0.70. Subtracting the tr-only weighted
    # mean restores isotropic cosine geometry while preserving exact 0.0 va/q/row-order isolation.
    pool_embs_raw = None if sp_sparse.issparse(pool_embs) else np.asarray(pool_embs, dtype=np.float64)
    center_mu: np.ndarray | None = None
    centering_applied = False
    eff_sim_threshold = nom_sim
    eff_seed_stop_sim = base_seed_stop
    eff_merge_sim = base_merge_sim
    if (
        bool(enable_anisotropy_centering)
        and (not sp_sparse.issparse(pool_embs))
        and pool_embs.shape[0] >= 6
        and pool_embs.shape[1] >= 32
    ):
        pool_dense = np.asarray(pool_embs, dtype=np.float64)
        w_norm = pool_w / max(float(np.sum(pool_w)), 1e-12)
        mu_raw = np.asarray(w_norm @ pool_dense, dtype=np.float64).ravel()
        r_mu = float(np.linalg.norm(mu_raw))
        if r_mu >= 0.55:
            mu_hat = mu_raw / max(r_mu, 1e-12)
            cos_to_mu = np.asarray(pool_dense @ mu_hat, dtype=np.float64).ravel()
            if float(np.percentile(cos_to_mu, 10.0)) < 0.96:
                center_mu = mu_raw
                centering_applied = True
                pool_embs = _center_normalize_dense_embs(pool_dense, center_mu)
                tr_set = _center_encoded_mention_set(tr_set, center_mu)
                va_set = _center_encoded_mention_set(va_set, center_mu)
                q_mentions_routed = _center_encoded_mention_set(q_mentions, center_mu)
                if not bool(preserve_nominal_thresholds):
                    eff_sim_threshold = min(nom_sim, 0.35)
                    eff_seed_stop_sim = float(seed_stop_sim) if seed_stop_sim is not None else 0.75
                    eff_merge_sim = float(merge_sim) if merge_sim is not None else 0.55
            else:
                q_mentions_routed = q_mentions
        else:
            q_mentions_routed = q_mentions
    else:
        q_mentions_routed = q_mentions

    use_para_routing = False
    r10_fine_tcent: _TypedCentroidSet | None = None
    if (
        ((bool(use_paraphrase_numkm) or r10_scale_aware) and centering_applied and pool_embs_raw is not None)
        or (r11_hier and pool_embs_raw is not None)
    ):
        # Domain-general co-occurrence + paraphrase clustering on centered dense embeddings (strictly tr-only):
        # For compact template pools (<= 64), start each anchor as its own singleton; for larger pools,
        # initialize via typed spherical k-means (<= max_clusters) before paraphrase consolidation.
        pool_dense_c = np.asarray(pool_embs, dtype=np.float64)
        n_p_emb = int(pool_dense_c.shape[0])
        if n_p_emb <= 64:
            mem_groups: list[list[int]] = [[i] for i in range(n_p_emb)]
            fam_groups: list[str] = [str(pool_fams[i]) for i in range(n_p_emb)]
            med_groups: list[float] = [float(anchor_slog_meds[i]) for i in range(n_p_emb)]
            iqr_groups: list[float] = [float(anchor_slog_iqrs[i]) for i in range(n_p_emb)]
        else:
            k_init = min(int(max_clusters), n_p_emb)
            tc_init = _fit_typed_spherical_kmeans_np(
                pool_dense_c,
                pool_fams,
                anchor_slog_meds,
                anchor_slog_iqrs,
                k_init,
                weights=pool_w,
                n_iter=n_iter,
                seed_stop_sim=eff_seed_stop_sim,
                merge_sim=eff_merge_sim,
                cannot_merge_pairs=cannot_merge_pairs,
            )
            sims_init = pool_dense_c @ tc_init.embs.T
            assign_init: dict[int, list[int]] = {}
            for pi in range(n_p_emb):
                best_k_i = -1
                best_s_i = -2.0
                for ci in range(int(tc_init.embs.shape[0])):
                    if _units_compatible(pool_fams[pi], tc_init.unit_families[ci]) and _scales_compatible(
                        anchor_slog_meds[pi], anchor_slog_iqrs[pi], float(tc_init.slog_meds[ci]), float(tc_init.slog_iqrs[ci]),
                        min_tol=(1.5 if r10_scale_aware else 2.5), iqr_mult=(1.8 if r10_scale_aware else 2.5),
                    ):
                        s_val = float(sims_init[pi, ci])
                        if s_val > best_s_i:
                            best_s_i = s_val
                            best_k_i = ci
                if best_k_i >= 0:
                    assign_init.setdefault(best_k_i, []).append(pi)
            mem_groups = []
            fam_groups = []
            med_groups = []
            iqr_groups = []
            for ci in sorted(assign_init):
                m_i = assign_init[ci]
                mem_groups.append(m_i)
                fam_groups.append(str(tc_init.unit_families[ci]))
                wm_i = pool_w[m_i]
                med_groups.append(float(np.sum(wm_i * anchor_slog_meds[m_i]) / max(float(np.sum(wm_i)), 1e-12)))
                iqr_groups.append(float(np.max(anchor_slog_iqrs[m_i])))

        # Build sorted scale arrays per anchor group for distributional compatibility guards

        def _group_sorted_slogs(m_idx: Sequence[int]) -> np.ndarray:
            arrs = [anchor_slog_sorted[a] for a in m_idx if anchor_slog_sorted[a].size > 0]
            if not arrs:
                return np.zeros(0, dtype=np.float64)
            return arrs[0] if len(arrs) == 1 else np.sort(np.concatenate(arrs))

        def _r10_cross_visit_continuous(mi: Sequence[int], mj: Sequence[int], s_union: np.ndarray) -> bool:
            """Check patient-level cross-visit (d1 != d2) value continuity between two anchor groups."""
            p_i: dict[int, list[tuple[float, float]]] = {}
            for a in mi:
                for pv, lst in pat_visits_by_pi.get(a, {}).items():
                    p_i.setdefault(pv, []).extend(lst)
            if not p_i:
                return False
            s1_list: list[float] = []
            s2_list: list[float] = []
            for pv in sorted(p_i):
                lst_j: list[tuple[float, float]] = []
                for b in mj:
                    lv = pat_visits_by_pi.get(b, {}).get(pv)
                    if lv:
                        lst_j.extend(lv)
                if not lst_j:
                    continue
                lst_i = p_i[pv]
                best_gap = float("inf")
                best_pair: tuple[float, float] | None = None
                for d1, v1 in lst_i:
                    for d2, v2 in lst_j:
                        if abs(d1 - d2) > 1e-6:
                            g = abs(d1 - d2)
                            if g < best_gap:
                                best_gap = g
                                best_pair = (v1, v2)
                if best_pair is not None:
                    s1_list.append(best_pair[0])
                    s2_list.append(best_pair[1])
            if len(s1_list) < 4:
                return False
            a1 = np.asarray(s1_list, dtype=np.float64)
            a2 = np.asarray(s2_list, dtype=np.float64)
            iqr_u = max(
                float(np.percentile(s_union, 75.0) - np.percentile(s_union, 25.0)) if s_union.size >= 4 else 0.35,
                0.35,
            )
            delta_cv = float(np.median(np.abs(a1 - a2))) / iqr_u
            if delta_cv <= 1.25:
                return True
            sd1, sd2 = float(np.std(a1)), float(np.std(a2))
            if sd1 > 1e-8 and sd2 > 1e-8:
                r_cv = float(np.corrcoef(a1, a2)[0, 1])
                return bool(math.isfinite(r_cv) and r_cv >= 0.25)
            return False

        # Deterministic agglomerative paraphrase consolidation respecting unit, scale, constant-sink isolation,
        # and same-note cannot_merge (no fine-cluster bloat under R10; multi-prototype routing replaces fine_tcent).
        slog_groups: list[np.ndarray] = [_group_sorted_slogs(m) for m in mem_groups] if r10_scale_aware else []
        const_groups: list[bool] = [all(anchor_is_const_sink[a] for a in m) for m in mem_groups] if r10_scale_aware else []
        pos_groups: list[bool] = [all(anchor_is_pos[a] for a in m) for m in mem_groups] if r10_scale_aware else []
        while len(mem_groups) > 1:
            best_m: tuple[float, tuple[str, int, str], tuple[str, int, str], int, int] | None = None
            n_g = len(mem_groups)
            for gi in range(n_g):
                mi = mem_groups[gi]
                fi = fam_groups[gi]
                vi_c = pool_w[mi] @ pool_dense_c[mi]
                vi_c /= max(float(np.linalg.norm(vi_c)), 1e-12)
                vi_r = pool_w[mi] @ pool_embs_raw[mi]
                vi_r /= max(float(np.linalg.norm(vi_r)), 1e-12)
                cnt_i = int(round(float(np.sum(pool_raw_counts[mi]))))
                for gj in range(gi + 1, n_g):
                    mj = mem_groups[gj]
                    fj = fam_groups[gj]
                    if not _units_compatible(fi, fj):
                        continue
                    known_both = (fi != "unknown") and (fj != "unknown")
                    ks_pair = 0.0
                    if r10_scale_aware:
                        # Isolate tr-constant boilerplate/calibration sinks strictly from varying clinical anchors
                        if const_groups[gi] or const_groups[gj]:
                            continue
                        if pos_groups[gi] != pos_groups[gj]:
                            continue
                        ok_dist, ks_pair = _r10_distributions_compatible(slog_groups[gi], slog_groups[gj])
                        if not ok_dist:
                            continue
                    else:
                        s_min_tol = 4.5 if known_both else 1.5
                        s_iqr_mult = 2.5 if known_both else 1.5
                        if not _scales_compatible(
                            med_groups[gi], iqr_groups[gi], med_groups[gj], iqr_groups[gj],
                            min_tol=s_min_tol, iqr_mult=s_iqr_mult,
                        ):
                            continue
                    if any((min(a, b), max(a, b)) in cannot_merge_pairs for a in mi for b in mj):
                        continue
                    vj_c = pool_w[mj] @ pool_dense_c[mj]
                    vj_c /= max(float(np.linalg.norm(vj_c)), 1e-12)
                    vj_r = pool_w[mj] @ pool_embs_raw[mj]
                    vj_r /= max(float(np.linalg.norm(vj_r)), 1e-12)
                    sim_c = float(vi_c @ vj_c)
                    sim_r = float(vi_r @ vj_r)
                    if known_both:
                        pco = sum(pat_co_pairs.get((min(a, b), max(a, b)), 0) for a in mi for b in mj)
                        if r10_scale_aware:
                            ok_merge = sim_c >= 0.42
                            if (not ok_merge) and pco >= 4 and (sim_c >= 0.25 or (ks_pair <= 0.25 and sim_r >= 0.50)):
                                s_u = np.sort(np.concatenate([slog_groups[gi], slog_groups[gj]])) if (
                                    slog_groups[gi].size > 0 or slog_groups[gj].size > 0
                                ) else np.zeros(0, dtype=np.float64)
                                ok_merge = _r10_cross_visit_continuous(mi, mj, s_u)
                            sc_m = sim_c + 0.50 * sim_r - 0.50 * ks_pair
                        else:
                            max_mem_c = max(float(pool_dense_c[a] @ pool_dense_c[b]) for a in mi for b in mj)
                            min_cnt = min(cnt_i, int(round(float(np.sum(pool_raw_counts[mj])))))
                            ok_merge = (
                                (sim_c >= 0.05 and sim_r >= 0.50)
                                or (max_mem_c >= 0.05 and sim_r >= 0.60 and pco >= max(3, int(0.05 * min_cnt)))
                            )
                            sc_m = sim_c + 0.5 * sim_r + 0.25 * max_mem_c
                    else:
                        ok_merge = sim_c >= float(eff_merge_sim)
                        sc_m = sim_c
                    if ok_merge:
                        key_i = min(pool_anchors[a] for a in mi)
                        key_j = min(pool_anchors[b] for b in mj)
                        cand_m = (-round(sc_m, 12), key_i, key_j, gi, gj)
                        if best_m is None or cand_m < best_m:
                            best_m = cand_m
            if best_m is None:
                break
            _, _, _, gi, gj = best_m
            merged_m = mem_groups[gi] + mem_groups[gj]
            wm = pool_w[merged_m]
            wsum = max(float(np.sum(wm)), 1e-12)
            mem_groups[gi] = merged_m
            if fam_groups[gi] == "unknown" and fam_groups[gj] != "unknown":
                fam_groups[gi] = fam_groups[gj]
            med_groups[gi] = float(np.sum(wm * anchor_slog_meds[merged_m]) / wsum)
            iqr_groups[gi] = float(np.max(anchor_slog_iqrs[merged_m]))
            if r10_scale_aware:
                slog_groups[gi] = _group_sorted_slogs(merged_m)
                const_groups[gi] = bool(const_groups[gi] and const_groups[gj])
                pos_groups[gi] = bool(pos_groups[gi] and pos_groups[gj])
                del slog_groups[gj], const_groups[gj], pos_groups[gj]
            del mem_groups[gj], fam_groups[gj], med_groups[gj], iqr_groups[gj]

        # Round 11 R11-07: Label-free 2-level hierarchical parent paraphrase consolidation +
        # unsupervised Empirical-Bayes heterogeneity gate for selective fine-child retention.
        parent_fine_children: list[list[int]] = []
        fine_mem_snap: list[list[int]] = []
        fine_fam_snap: list[str] = []
        fine_slog_snap: list[np.ndarray] = []
        fine_const_snap: list[bool] = []
        if r11_hier and len(mem_groups) > 1:
            fine_mem_snap = [list(m) for m in mem_groups]
            fine_fam_snap = list(fam_groups)
            fine_slog_snap = [s.copy() for s in slog_groups]
            fine_const_snap = list(const_groups)
            parent_fine_children = [[ci_f] for ci_f in range(len(mem_groups))]

            def _group_pat_set(m_idx: Sequence[int]) -> set[int]:
                ps: set[int] = set()
                for a_m in m_idx:
                    pv_d = pat_visits_by_pi.get(a_m)
                    if pv_d:
                        ps.update(pv_d.keys())
                return ps

            pat_sets_g: list[set[int]] = [_group_pat_set(m) for m in mem_groups]
            while len(mem_groups) > 1:
                best_p: tuple[float, tuple[str, int, str], tuple[str, int, str], int, int] | None = None
                n_gp = len(mem_groups)
                for gi in range(n_gp):
                    if const_groups[gi]:
                        continue
                    mi = mem_groups[gi]
                    fi = fam_groups[gi]
                    vi_c = pool_w[mi] @ pool_dense_c[mi]
                    vi_c /= max(float(np.linalg.norm(vi_c)), 1e-12)
                    vi_r = pool_w[mi] @ pool_embs_raw[mi]
                    vi_r /= max(float(np.linalg.norm(vi_r)), 1e-12)
                    psi = pat_sets_g[gi]
                    for gj in range(gi + 1, n_gp):
                        if const_groups[gj]:
                            continue
                        mj = mem_groups[gj]
                        fj = fam_groups[gj]
                        if not _units_compatible(fi, fj):
                            continue
                        if pos_groups[gi] != pos_groups[gj]:
                            continue
                        if any((min(a, b), max(a, b)) in cannot_merge_pairs for a in mi for b in mj):
                            continue
                        ok_pdist, ks_p = _r11_parent_distributions_compatible(slog_groups[gi], slog_groups[gj])
                        if not ok_pdist:
                            continue
                        vj_c = pool_w[mj] @ pool_dense_c[mj]
                        vj_c /= max(float(np.linalg.norm(vj_c)), 1e-12)
                        vj_r = pool_w[mj] @ pool_embs_raw[mj]
                        vj_r /= max(float(np.linalg.norm(vj_r)), 1e-12)
                        sim_c = float(vi_c @ vj_c)
                        sim_r = float(vi_r @ vj_r)
                        psj = pat_sets_g[gj]
                        min_pat = min(len(psi), len(psj))
                        rho_pat = float(len(psi & psj)) / float(max(min_pat, 1)) if min_pat > 0 else 1.0
                        known_both = (fi != "unknown") and (fj != "unknown")
                        ok_pmerge = False
                        if known_both:
                            pco = sum(pat_co_pairs.get((min(a, b), max(a, b)), 0) for a in mi for b in mj)
                            if sim_c >= 0.36:
                                ok_pmerge = True
                            elif rho_pat <= 0.15 and ((sim_c >= 0.15) or (sim_c >= 0.05 and sim_r >= 0.50)):
                                ok_pmerge = True
                            elif pco >= 3 and (sim_c >= 0.15 or sim_r >= 0.55):
                                s_u = (
                                    np.sort(np.concatenate([slog_groups[gi], slog_groups[gj]]))
                                    if (slog_groups[gi].size > 0 or slog_groups[gj].size > 0)
                                    else np.zeros(0, dtype=np.float64)
                                )
                                ok_pmerge = _r10_cross_visit_continuous(mi, mj, s_u)
                            sc_p = sim_c + 0.50 * sim_r - 0.50 * ks_p
                        else:
                            ok_pmerge = bool(rho_pat <= 0.15 and sim_c >= min(float(eff_merge_sim), 0.35))
                            sc_p = sim_c - 0.50 * ks_p
                        if ok_pmerge:
                            key_i = min(pool_anchors[a] for a in mi)
                            key_j = min(pool_anchors[b] for b in mj)
                            cand_p = (-round(sc_p, 12), key_i, key_j, gi, gj)
                            if best_p is None or cand_p < best_p:
                                best_p = cand_p
                if best_p is None:
                    break
                _, _, _, gi, gj = best_p
                merged_m = mem_groups[gi] + mem_groups[gj]
                wm = pool_w[merged_m]
                wsum = max(float(np.sum(wm)), 1e-12)
                mem_groups[gi] = merged_m
                if fam_groups[gi] == "unknown" and fam_groups[gj] != "unknown":
                    fam_groups[gi] = fam_groups[gj]
                med_groups[gi] = float(np.sum(wm * anchor_slog_meds[merged_m]) / wsum)
                iqr_groups[gi] = float(np.max(anchor_slog_iqrs[merged_m]))
                slog_groups[gi] = _group_sorted_slogs(merged_m)
                const_groups[gi] = bool(const_groups[gi] and const_groups[gj])
                pos_groups[gi] = bool(pos_groups[gi] and pos_groups[gj])
                pat_sets_g[gi] = pat_sets_g[gi] | pat_sets_g[gj]
                parent_fine_children[gi] = parent_fine_children[gi] + parent_fine_children[gj]
                del slog_groups[gj], const_groups[gj], pos_groups[gj], pat_sets_g[gj], parent_fine_children[gj]
                del mem_groups[gj], fam_groups[gj], med_groups[gj], iqr_groups[gj]

        # Cap at max_clusters keeping highest-support clusters deterministically
        if len(mem_groups) > int(max_clusters):
            ord_g = sorted(
                range(len(mem_groups)),
                key=lambda g: (-round(float(np.sum(pool_raw_counts[mem_groups[g]])), 6), min(pool_anchors[a] for a in mem_groups[g])),
            )[: int(max_clusters)]
            mem_groups = [mem_groups[g] for g in ord_g]
            fam_groups = [fam_groups[g] for g in ord_g]
            med_groups = [med_groups[g] for g in ord_g]
            iqr_groups = [iqr_groups[g] for g in ord_g]
            if r10_scale_aware:
                const_groups = [const_groups[g] for g in ord_g]
                pos_groups = [pos_groups[g] for g in ord_g]
            if parent_fine_children:
                parent_fine_children = [parent_fine_children[g] for g in ord_g]

        if mem_groups:
            tot_cnt = max(float(np.sum(pool_raw_counts)), 1.0)
            c_embs_list: list[np.ndarray] = []
            c_tight_list: list[bool] = []
            c_prior_list: list[float] = []
            c_pos_list: list[bool] = []
            c_sink_list: list[bool] = []
            proto_e_list: list[np.ndarray] = []
            proto_cid_list: list[int] = []
            for ci_g, mi in enumerate(mem_groups):
                vc = pool_w[mi] @ pool_dense_c[mi]
                vc /= max(float(np.linalg.norm(vc)), 1e-12)
                c_embs_list.append(vc)
                cnt_k = float(np.sum(pool_raw_counts[mi]))
                msim_k = float(np.sum(pool_raw_counts[mi] * (pool_dense_c[mi] @ vc)) / max(cnt_k, 1.0))
                # Gate tight boilerplate shield on near-zero scale-relative spread across ALL
                # eligible tr mentions (never overwriting repeated same-day observations, P1-07).
                is_const_tr = False
                if len(mi) == 1 and msim_k > 0.98:
                    raw_v_mi = all_tr_vals_by_pi.get(mi[0], [])
                    if len(raw_v_mi) >= 2:
                        arr_v_mi = np.asarray(raw_v_mi, dtype=np.float64)
                        scale_v_mi = max(float(np.max(np.abs(arr_v_mi))), 1e-300 if r10_scale_aware else 1e-12)
                        is_const_tr = bool(float(np.std(arr_v_mi)) <= 1e-6 * scale_v_mi)
                is_sink_ci = bool(r10_scale_aware and (const_groups[ci_g] or is_const_tr))
                c_tight_list.append(bool((not is_sink_ci) and len(mi) == 1 and msim_k > 0.98 and is_const_tr))
                c_prior_list.append(cnt_k / tot_cnt)
                if r10_scale_aware:
                    c_pos_list.append(bool(pos_groups[ci_g]))
                    c_sink_list.append(is_sink_ci)
                    ord_m = sorted(mi, key=lambda a: (-round(float(pool_raw_counts[a]), 6), pool_anchors[a]))[:8]
                    for a_m in ord_m:
                        proto_e_list.append(pool_dense_c[a_m])
                        proto_cid_list.append(ci_g)
            tcent = _TypedCentroidSet(
                embs=np.ascontiguousarray(np.stack(c_embs_list, axis=0), dtype=np.float64),
                unit_families=fam_groups,
                slog_meds=np.asarray(med_groups, dtype=np.float64),
                slog_iqrs=np.asarray(iqr_groups, dtype=np.float64),
                is_tight=c_tight_list,
                priors=np.asarray(c_prior_list, dtype=np.float64),
                is_pos_scale=(c_pos_list if r10_scale_aware else None),
                is_const_sink=(c_sink_list if r10_scale_aware else None),
                proto_embs=(
                    np.ascontiguousarray(np.stack(proto_e_list, axis=0), dtype=np.float64)
                    if (r10_scale_aware and proto_e_list)
                    else None
                ),
                proto_cluster_ids=(
                    np.asarray(proto_cid_list, dtype=np.int64)
                    if (r10_scale_aware and proto_cid_list)
                    else None
                ),
            )
            use_para_routing = True
            # Round 11 R11-07: Build selective fine centroid set ONLY for multi-child parents with
            # genuine unsupervised between-child value heterogeneity (adjusted ANOVA R^2 >= 0.12).
            if r11_hier and parent_fine_children and fine_mem_snap:
                sel_fine_ids: list[int] = []
                for ci_g, ch_ids in enumerate(parent_fine_children):
                    if len(ch_ids) < 2 or (ci_g < len(c_sink_list) and c_sink_list[ci_g]):
                        continue
                    ch_arrs = [fine_slog_snap[ch] for ch in ch_ids if (not fine_const_snap[ch]) and fine_slog_snap[ch].size >= 4]
                    if len(ch_arrs) < 2:
                        continue
                    all_s = np.concatenate(ch_arrs)
                    n_tot_p = int(all_s.size)
                    k_ch = len(ch_arrs)
                    if n_tot_p < k_ch + 4:
                        continue
                    mu_tot_p = float(np.mean(all_s))
                    ss_tot_p = float(np.sum((all_s - mu_tot_p) ** 2))
                    if ss_tot_p <= 1e-12:
                        continue
                    ss_bet_p = sum(float(a.size) * ((float(np.mean(a)) - mu_tot_p) ** 2) for a in ch_arrs)
                    r2_raw_p = ss_bet_p / ss_tot_p
                    r_null_p = float(k_ch - 1) / float(max(n_tot_p - 1, 1))
                    r2_adj_p = max(0.0, (r2_raw_p - r_null_p) / max(1.0 - r_null_p, 1e-6))
                    if r2_adj_p >= 0.12:
                        for ch in ch_ids:
                            if not fine_const_snap[ch]:
                                sel_fine_ids.append(ch)
                if sel_fine_ids:
                    # Deduplicate preserving canonical order, using _slog1p stats to match FittedNumKMSpec.transform
                    f_embs_l: list[np.ndarray] = []
                    f_fams_l: list[str] = []
                    f_meds_l: list[float] = []
                    f_iqrs_l: list[float] = []
                    f_tight_l: list[bool] = []
                    f_pri_l: list[float] = []
                    for ch in sel_fine_ids:
                        mf = fine_mem_snap[ch]
                        vf = pool_w[mf] @ pool_dense_c[mf]
                        vf /= max(float(np.linalg.norm(vf)), 1e-12)
                        f_embs_l.append(vf)
                        f_fams_l.append(fine_fam_snap[ch])
                        raw_s_f = [
                            _slog1p(float(v))
                            for a_m in mf
                            for v in all_tr_vals_by_pi.get(a_m, [])
                            if math.isfinite(float(v))
                        ]
                        if raw_s_f:
                            arr_sf = np.asarray(raw_s_f, dtype=np.float64)
                            f_meds_l.append(float(np.median(arr_sf)))
                            q75_f, q25_f = np.percentile(arr_sf, [75.0, 25.0])
                            f_iqrs_l.append(max(float(q75_f - q25_f), 0.35))
                        else:
                            f_meds_l.append(0.0)
                            f_iqrs_l.append(1.0)
                        f_tight_l.append(False)
                        f_pri_l.append(float(np.sum(pool_raw_counts[mf])) / tot_cnt)
                    r10_fine_tcent = _TypedCentroidSet(
                        embs=np.ascontiguousarray(np.stack(f_embs_l, axis=0), dtype=np.float64),
                        unit_families=f_fams_l,
                        slog_meds=np.asarray(f_meds_l, dtype=np.float64),
                        slog_iqrs=np.asarray(f_iqrs_l, dtype=np.float64),
                        is_tight=f_tight_l,
                        priors=np.asarray(f_pri_l, dtype=np.float64),
                    )
        else:
            tcent = _TypedCentroidSet(
                embs=np.zeros((0, pool_dense_c.shape[1]), dtype=np.float64),
                unit_families=[],
                slog_meds=np.zeros(0, dtype=np.float64),
                slog_iqrs=np.zeros(0, dtype=np.float64),
            )
    else:
        k_num = min(int(max_clusters), pool_embs.shape[0])
        tcent = _fit_typed_spherical_kmeans_np(
            pool_embs,
            pool_fams,
            anchor_slog_meds,
            anchor_slog_iqrs,
            k_num,
            weights=pool_w,
            n_iter=n_iter,
            seed_stop_sim=eff_seed_stop_sim,
            merge_sim=eff_merge_sim,
            cannot_merge_pairs=cannot_merge_pairs,
        )
    if tcent.embs.shape[0] == 0:
        return empty

    # Route tr mentions strictly to typed tr centroids; filter sparse & constant clusters on tr ONLY
    use_cf_route = bool(use_copy_forward_dedup or use_paraphrase_numkm or r10_scale_aware)
    use_wide_unit = bool(use_paraphrase_numkm or r10_scale_aware)
    agg_tr = _route_and_collect_mentions(
        tr_set,
        tcent,
        sim_threshold=eff_sim_threshold,
        use_vmf_bipartite=use_para_routing,
        use_copy_forward_dedup=use_cf_route,
        use_wide_unit_scale=use_wide_unit,
        use_r10_tight_scale=r10_scale_aware,
        safe_pos_fallback=r11_hier,
    )
    min_patients = min(8, max(3, int(0.03 * n_tr)))
    min_multi_patients = max(8, int(0.05 * n_tr))

    obs_counts_tr = np.sum(np.isfinite(agg_tr.last_raw), axis=0)
    multi_counts_tr = np.sum(agg_tr.distinct_days >= 2, axis=0)

    sims_pool = np.asarray(pool_embs @ tcent.embs.T, dtype=np.float64)
    raw_labels: list[str] = []
    vterms = tr_set.vocab_terms
    has_splade_terms = bool(vterms) and len(vterms) == int(tcent.embs.shape[1])
    for ci in range(tcent.embs.shape[0]):
        sc = sims_pool[:, ci] * pool_w
        best_p = int(np.argmax(np.round(sc, 12)))
        tpl, s_i, ufam = pool_anchors[best_p]
        if has_splade_terms:
            cvec = tcent.embs[ci]
            top_ids = np.argsort(-cvec)[:3]
            top_words = [vterms[int(tid)] for tid in top_ids if cvec[int(tid)] > 0.05]
            tag = "/".join(top_words) + " | " if top_words else ""
            raw_labels.append(f"{tag}{tpl[:50]}[#{s_i}:{ufam}]")
        else:
            raw_labels.append(f"{tpl[:60]}[#{s_i}:{ufam}]")

    cand_clusters: list[int] = []
    for ci in range(tcent.embs.shape[0]):
        if tcent.is_const_sink is not None and ci < len(tcent.is_const_sink) and tcent.is_const_sink[ci]:
            continue
        if int(obs_counts_tr[ci]) < min_patients:
            continue
        vals_fin = agg_tr.last_raw[np.isfinite(agg_tr.last_raw[:, ci]), ci]
        if vals_fin.size < 2:
            continue
        if r10_scale_aware:
            v_ref_c = max(float(np.max(np.abs(vals_fin))), 1e-300)
            if float(np.std(vals_fin)) <= 1e-10 * v_ref_c:
                continue
        elif float(np.std(vals_fin)) <= 1e-12:
            continue
        cand_clusters.append(ci)

    if not cand_clusters:
        return empty

    cand_clusters.sort(key=lambda ci: (-int(obs_counts_tr[ci]), raw_labels[ci], ci))

    kept_bounds: list[tuple[float, float, bool]] = []
    kept_pos_log_bounds: list[tuple[float, float] | None] = []
    kept_multi: list[bool] = []
    kept_labels: list[str] = []
    kept_fams: list[str] = []
    cov_rates: list[float] = []
    for ci in cand_clusters:
        vals_fin = np.sort(agg_tr.last_raw[np.isfinite(agg_tr.last_raw[:, ci]), ci])
        q01, q50, q99 = np.percentile(vals_fin, [1.0, 50.0, 99.0])
        span = float(q99 - q01)
        span_thr = (1e-8 * max(float(np.max(np.abs(vals_fin))), 1e-300)) if r10_scale_aware else 1e-8
        if span > span_thr:
            pad = 0.5 * span
            lo, hi = float(q01) - pad, float(q99) + pad
        else:
            lo, hi = float(vals_fin[0]), float(vals_fin[-1])
        use_log1p = bool(
            float(q01) >= 0.0
            and float(q99) > 50.0
            and (float(q99) - float(q50)) > 10.0 * max(float(q50) - float(q01), 1e-3)
        )
        kept_bounds.append((lo, hi, use_log1p))
        if bool(use_paraphrase_numkm or r10_scale_aware) and float(vals_fin[0]) > 0.0:
            # All tr values strictly positive -> domain-general dimensionless log-ratio bounds
            all_tr_vals = [float(v) for (p_k, c_k), ents in agg_tr.series.items() if c_k == ci for _, v, _, _ in ents if math.isfinite(v)]
            vmin_tr = min(all_tr_vals) if all_tr_vals else float(vals_fin[0])
            vmax_tr = max(all_tr_vals) if all_tr_vals else float(vals_fin[-1])
            if vmin_tr > 0.0:
                p_floor = 1e-300 if r10_scale_aware else 1e-12
                kept_pos_log_bounds.append((max(vmin_tr * 0.25, p_floor), max(vmax_tr * 2.0, hi)))
            else:
                kept_pos_log_bounds.append(None)
        else:
            kept_pos_log_bounds.append(None)
        kept_multi.append(bool(int(multi_counts_tr[ci]) >= min_multi_patients))
        kept_labels.append(raw_labels[ci])
        kept_fams.append(tcent.unit_families[ci])
        cov_rates.append(float(obs_counts_tr[ci]) / float(max(n_tr, 1)))

    # Route va & q mentions independently against frozen typed tr centroids
    agg_va = _route_and_collect_mentions(
        va_set,
        tcent,
        sim_threshold=eff_sim_threshold,
        use_vmf_bipartite=use_para_routing,
        use_copy_forward_dedup=use_cf_route,
        use_wide_unit_scale=use_wide_unit,
        use_r10_tight_scale=r10_scale_aware,
        safe_pos_fallback=r11_hier,
    )
    agg_q = _route_and_collect_mentions(
        q_mentions_routed,
        tcent,
        sim_threshold=eff_sim_threshold,
        use_vmf_bipartite=use_para_routing,
        use_copy_forward_dedup=use_cf_route,
        use_wide_unit_scale=use_wide_unit,
        use_r10_tight_scale=r10_scale_aware,
        safe_pos_fallback=r11_hier,
    )

    V_tr, C_tr = _extract_split_matrices(
        agg_tr, cand_clusters, kept_multi, kept_bounds,
        pos_log_bounds=kept_pos_log_bounds, use_r10_log_stats=r10_scale_aware,
        r11_hier_dual_stats=r11_hier,
    )
    V_va, C_va = _extract_split_matrices(
        agg_va, cand_clusters, kept_multi, kept_bounds,
        pos_log_bounds=kept_pos_log_bounds, use_r10_log_stats=r10_scale_aware,
        r11_hier_dual_stats=r11_hier,
    )
    V_q, C_q = _extract_split_matrices(
        agg_q, cand_clusters, kept_multi, kept_bounds,
        pos_log_bounds=kept_pos_log_bounds, use_r10_log_stats=r10_scale_aware,
        r11_hier_dual_stats=r11_hier,
    )

    raw_val_names: list[str] = []
    raw_cad_names: list[str] = []
    for j, (is_m, pos_b) in enumerate(zip(kept_multi, kept_pos_log_bounds)):
        raw_val_names.append(f"num_km__c{j:02d}__last")
        if (not is_m) and r10_scale_aware and pos_b is not None:
            raw_val_names.append(f"num_km__c{j:02d}__log_last")
        if is_m:
            if pos_b is not None:
                if r10_scale_aware:
                    if r11_hier:
                        raw_val_names.extend(
                            (
                                f"num_km__c{j:02d}__log_ratio",
                                f"num_km__c{j:02d}__abs_log_ratio",
                                f"num_km__c{j:02d}__log_last",
                                f"num_km__c{j:02d}__log_mean",
                                f"num_km__c{j:02d}__log_min",
                                f"num_km__c{j:02d}__log_max",
                                f"num_km__c{j:02d}__mean",
                                f"num_km__c{j:02d}__delta",
                            )
                        )
                    else:
                        raw_val_names.extend(
                            (
                                f"num_km__c{j:02d}__log_ratio",
                                f"num_km__c{j:02d}__abs_log_ratio",
                                f"num_km__c{j:02d}__log_last",
                                f"num_km__c{j:02d}__log_first",
                                f"num_km__c{j:02d}__log_mean",
                                f"num_km__c{j:02d}__log_min",
                                f"num_km__c{j:02d}__log_max",
                            )
                        )
                else:
                    raw_val_names.extend(
                        (
                            f"num_km__c{j:02d}__log_ratio",
                            f"num_km__c{j:02d}__log_last",
                            f"num_km__c{j:02d}__first",
                            f"num_km__c{j:02d}__mean",
                            f"num_km__c{j:02d}__delta",
                            f"num_km__c{j:02d}__min",
                            f"num_km__c{j:02d}__max",
                        )
                    )
            else:
                raw_val_names.extend(
                    (
                        f"num_km__c{j:02d}__mean",
                        f"num_km__c{j:02d}__delta",
                        f"num_km__c{j:02d}__min",
                        f"num_km__c{j:02d}__max",
                    )
                )
        raw_cad_names.extend((f"num_km_cad__c{j:02d}__missing", f"num_km_cad__c{j:02d}__count"))

    val_scaler = _FoldNumericScaler(clip_value=10.0, scale_relative=r10_scale_aware)
    Z_tr = val_scaler.fit_transform(V_tr)
    Z_va = val_scaler.transform(V_va)
    Z_q = val_scaler.transform(V_q)
    val_names = [nm for nm, k_flag in zip(raw_val_names, val_scaler.keep_mask) if k_flag]

    coarse_ecdf_specs_m: list[tuple[int, np.ndarray, np.ndarray]] = []
    coarse_ec_scaler_m: _FoldNumericScaler | None = None
    coarse_rbf_specs_m: list[tuple[int, np.ndarray, np.ndarray, list[float], list[float]]] = []
    coarse_rbf_scaler_m: _FoldNumericScaler | None = None
    fine_cand_m: list[int] = []
    fine_bounds_m: list[tuple[float, float, bool]] = []
    fine_val_scaler_m: _FoldNumericScaler | None = None
    fine_ecdf_specs_m: list[tuple[int, np.ndarray, np.ndarray]] = []
    fine_ec_scaler_m: _FoldNumericScaler | None = None
    if r10_scale_aware:
        extra_tr_parts: list[np.ndarray] = []
        extra_va_parts: list[np.ndarray] = []
        extra_q_parts: list[np.ndarray] = []
        extra_names: list[str] = []

        # 1. Scale-aware fold-local ECDF rank + 3 quantile hinges for coarse clusters
        E_tr, E_va, E_q, e_names = _r10_build_ecdf_hinge_columns(
            V_tr, V_va, V_q, raw_val_names,
            eligible_suffixes=("__last", "__log_ratio", "__abs_log_ratio"),
            min_coverage_frac=(0.20 if r11_hier else 0.0),
            specs_out=(coarse_ecdf_specs_m if return_model else None),
        )
        if E_tr.shape[1] > 0:
            ec_scaler = _FoldNumericScaler(clip_value=10.0, scale_relative=True)
            Ze_tr = ec_scaler.fit_transform(E_tr)
            Ze_va = ec_scaler.transform(E_va)
            Ze_q = ec_scaler.transform(E_q)
            if Ze_tr.shape[1] > 0:
                coarse_ec_scaler_m = ec_scaler
                extra_tr_parts.append(Ze_tr)
                extra_va_parts.append(Ze_va)
                extra_q_parts.append(Ze_q)
                extra_names.extend(nm for nm, k_f in zip(e_names, ec_scaler.keep_mask) if k_f)

        # 2. Compact 1D multi-scale ECDF-quantile RBF basis (non-monotone fold-change waves & sharp thresholds)
        R_tr, R_va, R_q, r_names = _r10_build_1d_rbf_columns(
            V_tr, V_va, V_q, raw_val_names,
            max_clusters_rbf=(6 if r11_hier else 8),
            min_coverage_frac=(0.20 if r11_hier else 0.0),
            compact_r11=r11_hier,
            specs_out=(coarse_rbf_specs_m if return_model else None),
        )
        if R_tr.shape[1] > 0:
            rbf_scaler = _FoldNumericScaler(clip_value=10.0, scale_relative=True)
            Zr_tr = rbf_scaler.fit_transform(R_tr)
            Zr_va = rbf_scaler.transform(R_va)
            Zr_q = rbf_scaler.transform(R_q)
            if Zr_tr.shape[1] > 0:
                coarse_rbf_scaler_m = rbf_scaler
                extra_tr_parts.append(Zr_tr)
                extra_va_parts.append(Zr_va)
                extra_q_parts.append(Zr_q)
                extra_names.extend(nm for nm, k_f in zip(r_names, rbf_scaler.keep_mask) if k_f)

        # 3. Round 11 R11-07: Selective fine-cluster last-value emission ONLY for heterogeneous multi-child parents
        if r11_hier and r10_fine_tcent is not None and r10_fine_tcent.embs.shape[0] > 0:
            agg_ftr = _route_and_collect_mentions(
                tr_set,
                r10_fine_tcent,
                sim_threshold=eff_sim_threshold,
                use_vmf_bipartite=use_para_routing,
                use_copy_forward_dedup=use_cf_route,
                use_wide_unit_scale=use_wide_unit,
                use_r10_tight_scale=True,
            )
            obs_f_tr = np.sum(np.isfinite(agg_ftr.last_raw), axis=0)
            f_cands: list[int] = []
            f_bounds: list[tuple[float, float, bool]] = []
            for fci in range(r10_fine_tcent.embs.shape[0]):
                if int(obs_f_tr[fci]) < min_patients:
                    continue
                vf_fin = np.sort(agg_ftr.last_raw[np.isfinite(agg_ftr.last_raw[:, fci]), fci])
                if vf_fin.size < 2:
                    continue
                vref_f = max(float(np.max(np.abs(vf_fin))), 1e-300)
                if float(np.std(vf_fin)) <= 1e-10 * vref_f:
                    continue
                fq01, fq50, fq99 = np.percentile(vf_fin, [1.0, 50.0, 99.0])
                fspan = float(fq99 - fq01)
                if fspan > 1e-8 * vref_f:
                    fpad = 0.5 * fspan
                    flo, fhi = float(fq01) - fpad, float(fq99) + fpad
                else:
                    flo, fhi = float(vf_fin[0]), float(vf_fin[-1])
                flog1p = bool(
                    float(fq01) >= 0.0
                    and float(fq99) > 50.0
                    and (float(fq99) - float(fq50)) > 10.0 * max(float(fq50) - float(fq01), 1e-3)
                )
                f_cands.append(fci)
                f_bounds.append((flo, fhi, flog1p))
            if f_cands:
                agg_fva = _route_and_collect_mentions(
                    va_set,
                    r10_fine_tcent,
                    sim_threshold=eff_sim_threshold,
                    use_vmf_bipartite=use_para_routing,
                    use_copy_forward_dedup=use_cf_route,
                    use_wide_unit_scale=use_wide_unit,
                    use_r10_tight_scale=True,
                )
                agg_fq = _route_and_collect_mentions(
                    q_mentions_routed,
                    r10_fine_tcent,
                    sim_threshold=eff_sim_threshold,
                    use_vmf_bipartite=use_para_routing,
                    use_copy_forward_dedup=use_cf_route,
                    use_wide_unit_scale=use_wide_unit,
                    use_r10_tight_scale=True,
                )
                Vf_tr, _ = _extract_split_matrices(agg_ftr, f_cands, [False] * len(f_cands), f_bounds)
                Vf_va, _ = _extract_split_matrices(agg_fva, f_cands, [False] * len(f_cands), f_bounds)
                Vf_q, _ = _extract_split_matrices(agg_fq, f_cands, [False] * len(f_cands), f_bounds)
                f_sc = _FoldNumericScaler(clip_value=10.0, scale_relative=True)
                Zf_tr = f_sc.fit_transform(Vf_tr)
                Zf_va = f_sc.transform(Vf_va)
                Zf_q = f_sc.transform(Vf_q)
                if Zf_tr.shape[1] > 0:
                    fine_cand_m = list(f_cands)
                    fine_bounds_m = list(f_bounds)
                    fine_val_scaler_m = f_sc
                    extra_tr_parts.append(Zf_tr)
                    extra_va_parts.append(Zf_va)
                    extra_q_parts.append(Zf_q)
                    f_raw_nms = [f"num_km_fine__c{fj:02d}__last" for fj in range(len(f_cands))]
                    extra_names.extend(nm for nm, k_f in zip(f_raw_nms, f_sc.keep_mask) if k_f)
            else:
                r10_fine_tcent = None

        if extra_tr_parts:
            Z_tr = np.ascontiguousarray(np.hstack([Z_tr, *extra_tr_parts]), dtype=np.float64)
            Z_va = np.ascontiguousarray(np.hstack([Z_va, *extra_va_parts]), dtype=np.float64)
            Z_q = np.ascontiguousarray(np.hstack([Z_q, *extra_q_parts]), dtype=np.float64)
            val_names.extend(extra_names)

    cad_scaler = _FoldNumericScaler(clip_value=10.0)
    cad_tr = cad_scaler.fit_transform(C_tr)
    cad_va = cad_scaler.transform(C_va)
    cad_q = cad_scaler.transform(C_q)
    cad_names = [nm for nm, k_flag in zip(raw_cad_names, cad_scaler.keep_mask) if k_flag]

    # Strictly tr-only collinearity deduplication (internal + vs lexical text_numeric)
    keep_cols: list[int] = []
    if Z_tr.shape[1] > 0:
        Z_norm = Z_tr - np.mean(Z_tr, axis=0, keepdims=True)
        norms = np.linalg.norm(Z_norm, axis=0)
        U_tr = np.divide(Z_norm, np.maximum(norms[None, :], 1e-12))

        U_lex: np.ndarray | None = None
        if lexical_num_tr is not None and lexical_num_tr.shape[0] == n_tr and lexical_num_tr.shape[1] > 0:
            L_f = np.asarray(lexical_num_tr, dtype=np.float64)
            L_f = np.where(np.isfinite(L_f), L_f, 0.0)
            L_c = L_f - np.mean(L_f, axis=0, keepdims=True)
            L_n = np.linalg.norm(L_c, axis=0)
            valid_l = L_n > 1e-8
            if np.any(valid_l):
                U_lex = L_c[:, valid_l] / L_n[None, valid_l]

        eff_int_dedup = max(float(internal_dedup_corr), 0.999) if bool(use_paraphrase_numkm) else float(internal_dedup_corr)
        for j in range(Z_tr.shape[1]):
            if norms[j] <= 1e-8:
                continue
            uj = U_tr[:, j]
            nm_j = val_names[j]
            is_r10_extra = r10_scale_aware and (
                ("__ecdf" in nm_j) or ("__hinge_" in nm_j) or ("__rbf_" in nm_j) or nm_j.startswith("num_km_fine__")
            )
            if U_lex is not None and not is_r10_extra:
                max_lex_r = float(np.max(np.abs(U_lex.T @ uj)))
                if max_lex_r > lexical_dedup_corr:
                    continue
            if keep_cols:
                max_int_r = float(np.max(np.abs(U_tr[:, keep_cols].T @ uj)))
                thr_j = 0.985 if is_r10_extra else eff_int_dedup
                if max_int_r > thr_j:
                    continue
            keep_cols.append(j)

        if keep_cols:
            Z_tr = np.ascontiguousarray(Z_tr[:, keep_cols], dtype=np.float64)
            Z_va = np.ascontiguousarray(Z_va[:, keep_cols], dtype=np.float64)
            Z_q = np.ascontiguousarray(Z_q[:, keep_cols], dtype=np.float64)
            val_names = [val_names[j] for j in keep_cols]
        else:
            Z_tr = np.zeros((n_tr, 0), dtype=np.float64)
            Z_va = np.zeros((n_va, 0), dtype=np.float64)
            Z_q = np.zeros((n_q, 0), dtype=np.float64)
            val_names = []

    fitted_model_out: Any = None
    if return_model:
        from .fitted_predict import FittedNumKMSpec, FoldScalerSpec

        def _pack_sc(sc: _FoldNumericScaler) -> FoldScalerSpec:
            return FoldScalerSpec(
                n_in=int(sc.n_in),
                clip_value=float(sc.clip_value),
                medians=sc.medians.copy(),
                loc1=sc.loc1.copy(),
                scale1=sc.scale1.copy(),
                loc2=sc.loc2.copy(),
                scale2=sc.scale2.copy(),
                keep_mask=sc.keep_mask.copy(),
            )

        fitted_model_out = FittedNumKMSpec(
            active=True,
            center_mu=None if center_mu is None else center_mu.copy(),
            embs=np.ascontiguousarray(tcent.embs, dtype=np.float64),
            unit_families=list(tcent.unit_families),
            slog_meds=np.ascontiguousarray(tcent.slog_meds, dtype=np.float64),
            slog_iqrs=np.ascontiguousarray(tcent.slog_iqrs, dtype=np.float64),
            is_tight=list(tcent.is_tight) if tcent.is_tight is not None else [],
            priors=None if tcent.priors is None else np.ascontiguousarray(tcent.priors, dtype=np.float64),
            is_pos_scale=list(tcent.is_pos_scale) if tcent.is_pos_scale is not None else [],
            is_const_sink=list(tcent.is_const_sink) if tcent.is_const_sink is not None else [],
            proto_embs=None if tcent.proto_embs is None else np.ascontiguousarray(tcent.proto_embs, dtype=np.float64),
            proto_cluster_ids=None if tcent.proto_cluster_ids is None else np.ascontiguousarray(tcent.proto_cluster_ids, dtype=np.int64),
            eff_sim_threshold=float(eff_sim_threshold),
            use_vmf_bipartite=bool(use_para_routing),
            use_copy_forward_dedup=bool(use_cf_route),
            use_wide_unit_scale=bool(use_wide_unit),
            use_r10_tight_scale=bool(r10_scale_aware),
            cand_clusters=list(cand_clusters),
            kept_multi=list(kept_multi),
            kept_bounds=list(kept_bounds),
            kept_pos_log_bounds=list(kept_pos_log_bounds),
            val_scaler=_pack_sc(val_scaler),
            cad_scaler=_pack_sc(cad_scaler),
            r10_scale_aware=bool(r10_scale_aware),
            r11_hier_dual_stats=bool(r11_hier),
            coarse_ecdf_specs=list(coarse_ecdf_specs_m),
            coarse_ec_scaler=None if coarse_ec_scaler_m is None else _pack_sc(coarse_ec_scaler_m),
            coarse_rbf_specs=list(coarse_rbf_specs_m),
            coarse_rbf_scaler=None if coarse_rbf_scaler_m is None else _pack_sc(coarse_rbf_scaler_m),
            fine_embs=None if r10_fine_tcent is None else np.ascontiguousarray(r10_fine_tcent.embs, dtype=np.float64),
            fine_unit_families=[] if r10_fine_tcent is None else list(r10_fine_tcent.unit_families),
            fine_slog_meds=None if r10_fine_tcent is None else np.ascontiguousarray(r10_fine_tcent.slog_meds, dtype=np.float64),
            fine_slog_iqrs=None if r10_fine_tcent is None else np.ascontiguousarray(r10_fine_tcent.slog_iqrs, dtype=np.float64),
            fine_is_tight=[] if (r10_fine_tcent is None or r10_fine_tcent.is_tight is None) else list(r10_fine_tcent.is_tight),
            fine_priors=None if (r10_fine_tcent is None or r10_fine_tcent.priors is None) else np.ascontiguousarray(r10_fine_tcent.priors, dtype=np.float64),
            fine_cand=list(fine_cand_m),
            fine_bounds=list(fine_bounds_m),
            fine_val_scaler=None if fine_val_scaler_m is None else _pack_sc(fine_val_scaler_m),
            fine_ecdf_specs=list(fine_ecdf_specs_m),
            fine_ec_scaler=None if fine_ec_scaler_m is None else _pack_sc(fine_ec_scaler_m),
            keep_cols=list(keep_cols),
            val_names=list(val_names),
            cad_names=list(cad_names),
        )

    return FoldNumKMResult(
        Z_tr=Z_tr,
        Z_va=Z_va,
        Z_q=Z_q,
        val_names=val_names,
        cad_tr=cad_tr,
        cad_va=cad_va,
        cad_q=cad_q,
        cad_names=cad_names,
        n_clusters_kept=len(cand_clusters),
        mean_coverage=float(np.mean(cov_rates)) if cov_rates else 0.0,
        cluster_labels=kept_labels,
        cluster_unit_families=kept_fams,
        anisotropy_centering_enabled=bool(enable_anisotropy_centering),
        anisotropy_centering_applied=bool(centering_applied),
        nominal_sim_threshold=nom_sim,
        eff_sim_threshold=float(eff_sim_threshold),
        eff_seed_stop_sim=float(eff_seed_stop_sim),
        eff_merge_sim=float(eff_merge_sim),
        fitted_model=fitted_model_out,
    )


__all__ = [
    "DEFAULT_CLINICAL_ENCODER_PATH",
    "EncodedMentionSet",
    "FoldNumKMResult",
    "HTR_NUMBER_MAX_VALUE",
    "HTR_NUMBER_PATTERN",
    "NeuralNumericMentionEncoder",
    "NumericStudyCache",
    "PREPROCESSING_VERSION",
    "RawPatientMention",
    "TEXT_NUM_NEURAL_BLOCK_NAME",
    "canonicalize_note_units_text",
    "canonicalize_study_notes_units",
    "clear_global_numeric_cache",
    "compute_encoder_weights_sha256",
    "compute_tokenizer_sha256",
    "extract_masked_clause_mentions",
    "extract_masked_clause_mentions_with_units",
    "fit_transform_fold_num_km",
    "global_numeric_cache_stats",
    "parse_patient_numeric_mentions",
]
