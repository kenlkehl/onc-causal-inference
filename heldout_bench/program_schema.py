"""Documented record columns that ``program`` draws may read (``python -m heldout_bench.cli schema``).

A ``program`` draw evaluates a ``kind: "record"`` causal program
(``causal_programs``) over a rendered corpus's patients. Its primary-cell
mechanism may read only columns that the corpus's records document for every
patient: the clinical facts every note set states, the documented social and
access items, deterministic functions of them, and the modality, presence, and
PRO summaries a generator's records carry. Latent factors, partially documented
history (pack-years, alcohol, percent weight loss), and documentation flags are
never exposed.

:func:`documented_columns` lists the columns of one generator (and, for every
generator but ``pros_only``, one context's disease features, named
``{context}.{feature}``); :func:`documented_records` encodes a corpus's patient
world (``world.parquet``) into those numeric columns (booleans 0/1, insurance tier 0/1/2, ordered disease
categories as level codes, other categories as level codes read with
``{"op": "col", "name": ..., "level": j}``); :func:`schema_json` and
:func:`schema_markdown` describe them for a mechanism author who sees nothing
else about the benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from heldout_bench import registry
from heldout_bench.contexts import CONTEXTS, ContextSpec, FeatureSpec
from heldout_bench.world import (
    COMORBIDITIES,
    DEFICITS,
    INSURANCE_LEVELS,
    LABS,
    SES_BINARY,
)

SCHEMA_VERSION = "heldout_bench_program_columns_v3"
COLUMN_TYPES = ("continuous", "binary", "ordinal", "count", "categorical")

N, L, LN, P = "notes_only", "longitudinal", "longitudinal_no_pros", "pros_only"
NOTES_GENERATORS = (N, L, LN)
MODALITY_GENERATORS = (L, LN)
PRO_GENERATORS = (L, P)

GENERATOR_DESCRIPTIONS = {
    N: "Dated clinical notes only, with varying history, note availability and style. They may include "
       "primary care notes before the oncology consultation, the consultation and "
       "oncology progress notes, nursing and social work notes, telephone encounters and patient portal "
       "messages, emergency notes, admission histories and physicals, daily inpatient progress notes, discharge "
       "summaries, and pathology and imaging reports. Narrative, copied sections and imported tables can "
       "appear together in one note. These are the same patients and notes as the matching longitudinal "
       "corpus, without the structured modalities.",
    L: "Dated clinical notes with a variable history, note feed and writing style. Structured records "
       "cover up to a year before treatment and include laboratory panels (CBC with differential, BMP, "
       "CMP, LDH), encounters with ICD-10-CM and CPT codes, vital signs and PRO-CTCAE symptom forms. "
       "Older primary care notes can extend beyond the window of linked structured data.",
    LN: "The same patients and records as the matching longitudinal corpus with the PRO-CTCAE modality removed.",
    P: "The same patients as the matching longitudinal corpus with only the PRO-CTCAE modality kept (no notes, "
       "labs, encounters, or vitals). Patients who completed no forms have an empty record.",
}

_NOTE_TYPES = {"hp": "consultation note", "pathology": "pathology report", "imaging": "imaging report"}


@dataclass(frozen=True)
class ColumnDoc:
    """One documented column: its numeric type, scale hint, description, and generators."""

    name: str
    type: str
    heavy_tailed: bool
    description: str
    group: str
    generators: tuple[str, ...]
    #: ``world.parquet`` column it is encoded from.
    source: str = ""
    #: ``float`` (numeric or boolean), ``insurance``, ``level`` (level index), or ``equals`` (``== levels[0]``).
    encode: str = "float"
    levels: tuple[str, ...] = ()
    context: str | None = None

    def requires_entry(self) -> str | dict[str, Any]:
        """The suggested ``requires`` entry of a record program."""

        return {"name": self.name, "heavy_tailed": True} if self.heavy_tailed else self.name

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "type": self.type, "heavy_tailed": self.heavy_tailed,
                               "description": self.description, "group": self.group,
                               "generators": list(self.generators), "requires_entry": self.requires_entry()}
        if self.levels:
            out["levels"] = list(self.levels)
        if self.context is not None:
            out["context"] = self.context
        return out


def _c(name: str, type_: str, heavy: bool, description: str, group: str, generators: tuple[str, ...],
       **kwargs: Any) -> ColumnDoc:
    if group in ("note cadence", "longitudinal summaries", "observation presence", "PRO-CTCAE"):
        description += (" Windows use available history, which can be as short as 60 days."
                        " Omitted feeds contribute no events to counts.")
    return ColumnDoc(name, type_, heavy, description, group, generators, source=kwargs.pop("source", name),
                     **kwargs)


def _binary_item(item: Any, group: str) -> ColumnDoc:
    return _c(item.name, "binary", False,
              f"1 = {item.present_text}; 0 = documented as absent ({item.absent_text}).", group,
              NOTES_GENERATORS)


_LAB_TEXT = {
    "creatinine": ("serum creatinine", True, ""),
    "albumin": ("serum albumin", False, ""),
    "hemoglobin": ("hemoglobin", False, ""),
    "platelets": ("platelet count", True, ""),
    "anc": ("absolute neutrophil count", True, ""),
    "ldh": ("lactate dehydrogenase", True, "; upper limit of normal 250"),
    "bilirubin": ("total bilirubin", True, "; upper limit of normal 1.2"),
    "alt": ("alanine aminotransferase", True, ""),
}


def _lab(name: str) -> ColumnDoc:
    spec = LABS[name]
    text, heavy, extra = _LAB_TEXT[name]
    places = "whole numbers" if spec.decimals == 0 else f"{spec.decimals} decimal{'s' if spec.decimals > 1 else ''}"
    return _c(name, "continuous", heavy, f"Most recent {text}, {spec.unit} ({places}{extra}).", "labs",
              NOTES_GENERATORS)


COMMON_COLUMNS: tuple[ColumnDoc, ...] = (
    # Demographics and history
    _c("age", "continuous", False, "Age at index in whole years (consultation note).", "demographics",
       NOTES_GENERATORS),
    _c("male", "binary", False, "1 = man, 0 = woman (consultation note).", "demographics", NOTES_GENERATORS),
    _c("height_cm", "continuous", False, "Height in whole centimeters (consultation note).", "demographics",
       NOTES_GENERATORS),
    _c("weight_kg", "continuous", False,
       "Most recent body weight in kg, one decimal (the final oncology clinic note, the only note that states a "
       "weight; longitudinal records: the latest vital-signs weight).", "demographics", NOTES_GENERATORS),
    _c("ecog", "ordinal", False,
       "ECOG performance status 0-4 stated in the final oncology clinic note (earlier oncology notes state "
       "superseded values).", "performance and history", NOTES_GENERATORS),
    _c("neuropathy_grade", "ordinal", False,
       "Peripheral neuropathy grade 0-3; 0 = documented as absent (consultation note).",
       "performance and history", NOTES_GENERATORS),
    _c("medication_count", "count", True, "Number of current prescription medications (consultation note).",
       "performance and history", NOTES_GENERATORS),
    _c("polypharmacy", "binary", False, "1 when medication_count >= 5.", "performance and history",
       NOTES_GENERATORS),
    # Labs
    *(_lab(name) for name in LABS),
    # Comorbidities and frailty deficits
    *(_binary_item(item, "comorbidities") for item in COMORBIDITIES),
    *(_binary_item(item, "frailty deficits") for item in DEFICITS),
    _c("frailty_count", "count", False,
       "Number of frailty deficits present, 0-8: falls, weight_loss, adl_help, cognitive, incontinence, "
       "slow_gait, limited_support, and polypharmacy.", "frailty deficits", NOTES_GENERATORS),
    # Deterministic functions of documented values
    _c("crcl", "continuous", False,
       "Cockcroft-Gault creatinine clearance in mL/min, (140 - age) x weight_kg / (72 x creatinine), x 0.85 "
       "for women (computed from documented values; never written in notes).", "derived clinical",
       NOTES_GENERATORS),
    _c("calvert_term", "continuous", False, "min(crcl, 125) + 25 in mL/min (the Calvert-formula renal term).",
       "derived clinical", NOTES_GENERATORS),
    _c("log_ldh_ratio", "continuous", False, "Natural log of ldh / 250 (LDH relative to its upper limit of normal).",
       "derived clinical", NOTES_GENERATORS),
    _c("ecog_band", "ordinal", False, "0 = ECOG 0-1, 1 = ECOG 2, 2 = ECOG 3-4.", "derived clinical",
       NOTES_GENERATORS),
    _c("platelet_band", "ordinal", False, "0 = platelets >= 100, 1 = 50-99, 2 = < 50 k/uL.", "derived clinical",
       NOTES_GENERATORS),
    _c("bilirubin_band", "ordinal", False,
       "0 = bilirubin <= 1.8 mg/dL (1.5 x ULN), 1 = above 1.8 up to 3.6, 2 = above 3.6 (3 x ULN).",
       "derived clinical", NOTES_GENERATORS),
    # Social and access items
    _c("insurance_tier", "ordinal", False,
       "Insurance: 0 = commercial, 1 = Medicare, 2 = Medicaid or uninsured (Social Work Screening or Nursing intake).",
       "social and access", NOTES_GENERATORS, encode="insurance", levels=INSURANCE_LEVELS),
    *(_binary_item(item, "social and access") for item in SES_BINARY),
    _c("ses_barrier_score", "count", False,
       "Number of documented access barriers, 0-4: insurance_tier == 2, transport_barrier, financial_distress, "
       "and outside_fragmented_care.", "social and access", NOTES_GENERATORS),
    # Note cadence
    _c("note_count_180", "count", True,
       "Number of dated notes of every type (clinic, emergency, inpatient, nursing, social work, telephone, "
       "portal, pathology, and imaging) on days -180 to -1.", "note cadence", NOTES_GENERATORS),
    _c("note_burst_14d", "count", True,
       "Largest number of dated notes falling within any 15-day window [d, d + 14] before index.",
       "note cadence", NOTES_GENERATORS),
    _c("phone_contact_count_180", "count", True,
       "Telephone encounters and patient portal messages on days -180 to -1.", "note cadence",
       NOTES_GENERATORS),
    _c("triage_call_count_90", "count", True,
       "Symptom-triage telephone calls (the patient calling about a symptom) on days -90 to -1.",
       "note cadence", NOTES_GENERATORS),
    _c("portal_message_count_180", "count", True, "Patient portal messages on days -180 to -1.",
       "note cadence", NOTES_GENERATORS),
    _c("nursing_contact_count_180", "count", True,
       "Oncology nursing notes (intake, distress screening, nurse visits) on days -180 to -1.", "note cadence",
       NOTES_GENERATORS),
    _c("social_work_note_count_180", "count", True,
       "Social work notes (psychosocial assessment, barrier follow-up, resource referral) on days -180 to -1.",
       "note cadence", NOTES_GENERATORS),
    _c("days_since_triage_call", "count", True,
       "Days from the most recent symptom-triage telephone call on days -180 to -1 to index; 180 when there is "
       "none.", "note cadence", NOTES_GENERATORS),
    # Longitudinal modality summaries
    _c("crcl_slope_180", "continuous", False,
       "Least-squares slope of Cockcroft-Gault creatinine clearance (each creatinine result on days -180 to -1 "
       "with that day's vital-signs weight) in mL/min per 30 days; 0 with fewer than two such days.",
       "longitudinal summaries", MODALITY_GENERATORS),
    _c("ed_visits_90", "count", True, "Emergency-department encounters on days -90 to -1 (encounter modality).",
       "longitudinal summaries", MODALITY_GENERATORS),
    _c("weight_change_180", "continuous", False,
       "Percent change from the first to the last vital-signs weight on days -180 to -1; 0 with fewer than "
       "two weights.", "longitudinal summaries", MODALITY_GENERATORS),
    _c("ldh_jump_60", "continuous", False,
       "log(mean LDH on days -60 to -1) - log(mean LDH on days -180 to -61); 0 when either window has no LDH "
       "result.", "longitudinal summaries", MODALITY_GENERATORS),
    _c("platelet_nadir_180", "continuous", True,
       "Lowest platelet count (k/uL) on days -180 to -1 (the latest value when there is none).",
       "longitudinal summaries", MODALITY_GENERATORS),
    _c("anc_cv_180", "continuous", True,
       "Coefficient of variation (SD / mean) of absolute neutrophil counts on days -180 to -1; 0 with fewer "
       "than two results.", "longitudinal summaries", MODALITY_GENERATORS),
    _c("days_since_discharge", "count", True,
       "Days from the most recent inpatient discharge to index (encounter modality); missing (NaN) when the "
       "record has no inpatient stay.", "longitudinal summaries", MODALITY_GENERATORS),
    # Observation presence and cadence
    _c("lab_burst_14d", "count", True,
       "Largest number of distinct lab-draw days within any 15-day window (daily inpatient panels form "
       "bursts).", "observation presence", MODALITY_GENERATORS),
    _c("lab_cadence_ratio", "continuous", True,
       "(lab days on days -30 to -1 + 0.5) / (lab days on days -180 to -31 / 5 + 0.5): recent lab cadence "
       "relative to the five months before.", "observation presence", MODALITY_GENERATORS),
    _c("cross_modal_burst_7d", "count", True,
       "Largest number of events within any 8-day window [d, d + 7], counting each modality's distinct days of "
       "labs, vital signs, encounters, and notes (PRO forms excluded).", "observation presence",
       MODALITY_GENERATORS),
    # PRO-CTCAE
    _c("pro_fatigue", "ordinal", False,
       "Fatigue severity 0-4 on the most recent PRO-CTCAE form; missing (NaN) when the patient completed no "
       "form.", "PRO-CTCAE", PRO_GENERATORS),
    _c("pro_pain_mean", "continuous", False,
       "Mean general-pain severity (0-4) over all PRO-CTCAE forms; missing (NaN) without forms.", "PRO-CTCAE",
       PRO_GENERATORS),
    _c("pro_dyspnea_mean", "continuous", False,
       "Mean shortness-of-breath severity (0-4) over all forms; missing (NaN) without forms.", "PRO-CTCAE",
       PRO_GENERATORS),
    _c("pro_appetite_mean", "continuous", False,
       "Mean decreased-appetite severity (0-4) over all forms; missing (NaN) without forms.", "PRO-CTCAE",
       PRO_GENERATORS),
    _c("pro_fatigue_slope", "continuous", False,
       "Least-squares slope of fatigue severity over form days, in points per 30 days; 0 with fewer than two "
       "forms on different days.", "PRO-CTCAE", PRO_GENERATORS),
    _c("pro_dropoff_60d", "continuous", False,
       "PRO forms on days -60 to -1 minus half the forms on days -180 to -61 (negative = recent drop-off).",
       "PRO-CTCAE", PRO_GENERATORS),
    _c("pro_burst_14d", "count", True, "Largest number of PRO form days within any 15-day window.", "PRO-CTCAE",
       PRO_GENERATORS),
    _c("pro_completion_rate", "continuous", False,
       "Distinct PRO form days / (distinct outpatient-encounter days + 4), capped at 2 (needs the encounter "
       "modality).",
       "PRO-CTCAE", (L,)),
    _c("has_pro_modality", "binary", False, "1 when the patient completed any PRO-CTCAE form.", "PRO-CTCAE",
       PRO_GENERATORS),
    _c("pro_count_180", "count", True, "Distinct PRO form days on days -180 to -1.", "PRO-CTCAE", PRO_GENERATORS),
    _c("pro_recency_days", "count", True,
       "Days from the most recent PRO form on days -180 to -1 to index; 180 when there is none.", "PRO-CTCAE",
       PRO_GENERATORS),
)
_COMMON_BY_NAME = {c.name: c for c in COMMON_COLUMNS}
assert len(_COMMON_BY_NAME) == len(COMMON_COLUMNS)


def _cap(label: str) -> str:
    """Capitalize a lowercase word label (``p16 status`` and ``Ki-67 index`` stay as written)."""

    return label[0].upper() + label[1:] if label[:2].isalpha() and label[:2].islower() else label


def _context_column(context: ContextSpec, spec: FeatureSpec) -> ColumnDoc:
    name = f"{context.key}.{spec.name}"
    where = _NOTE_TYPES.get(spec.note_type, spec.note_type)
    group = f"disease features: {context.key}"
    if spec.kind == "binary":
        return ColumnDoc(name, "binary", False, f"1 = {spec.present_text}; 0 = {spec.absent_text} ({where}).",
                         group, NOTES_GENERATORS, source=spec.name, context=context.key)
    if spec.kind == "numeric":
        unit = f" in {spec.unit}" if spec.unit else ""
        bounds = f"{spec.lo:g}-{spec.hi:g}"
        if spec.decimals == 0 and not spec.unit:
            return ColumnDoc(name, "count", False, f"Number of {spec.label}, {bounds} ({where}).", group,
                             NOTES_GENERATORS, source=spec.name, context=context.key)
        return ColumnDoc(name, "continuous", spec.log_normal,
                         f"{_cap(spec.label)}{unit}, {bounds} ({where}; right-skewed)."
                         if spec.log_normal else f"{_cap(spec.label)}{unit} ({where}).",
                         group, NOTES_GENERATORS, source=spec.name, context=context.key)
    levels = tuple(spec.levels)
    if len(levels) == 2 and not spec.burden_shift:
        return ColumnDoc(name, "binary", False, f"{_cap(spec.label)}: 1 = {levels[0]}, 0 = {levels[1]} ({where}).",
                         group, NOTES_GENERATORS, source=spec.name, encode="equals", levels=levels,
                         context=context.key)
    codes = ", ".join(f"{i} = {level}" for i, level in enumerate(levels))
    if spec.burden_shift:
        return ColumnDoc(name, "ordinal", False, f"{_cap(spec.label)}: {codes} ({where}).",
                         group, NOTES_GENERATORS, source=spec.name, encode="level", levels=levels,
                         context=context.key)
    return ColumnDoc(name, "categorical", False,
                     f"{_cap(spec.label)} (unordered): {codes} ({where}); read one level with "
                     f'{{"op": "col", "name": "{name}", "level": j}}.',
                     group, NOTES_GENERATORS, source=spec.name, encode="level", levels=levels,
                     context=context.key)


def context_columns(context_key: str) -> tuple[ColumnDoc, ...]:
    """The disease-feature columns of one context (``{context}.{feature}``)."""

    context = CONTEXTS[context_key]
    return tuple(_context_column(context, spec) for spec in context.features)


def generator_columns(generator: str) -> tuple[ColumnDoc, ...]:
    """Columns documented for every patient of every corpus of ``generator``."""

    if generator not in registry.GENERATORS:
        raise ValueError(f"unknown generator {generator!r}")
    return tuple(c for c in COMMON_COLUMNS if generator in c.generators)


def documented_columns(generator: str, context_key: str | None = None) -> tuple[ColumnDoc, ...]:
    """The generator's columns plus, for note-bearing generators, the context's disease features."""

    out = generator_columns(generator)
    if context_key is not None and generator in NOTES_GENERATORS:
        out = out + context_columns(context_key)
    return out


def all_documented_names() -> frozenset[str]:
    """Every column some generator and context documents (the union a valid spec may name)."""

    names = {c.name for c in COMMON_COLUMNS}
    for key in CONTEXTS:
        names.update(c.name for c in context_columns(key))
    return frozenset(names)


def _encode(column: ColumnDoc, world: pd.DataFrame) -> np.ndarray:
    if column.source not in world.columns:
        raise KeyError(f"world.parquet has no column {column.source!r} (documented as {column.name!r})")
    values = world[column.source]
    if column.encode == "insurance":
        lookup = {level: float(i) for i, level in enumerate(INSURANCE_LEVELS)}
        out = values.map(lookup).to_numpy(dtype=float)
    elif column.encode == "level":
        lookup = {level: float(i) for i, level in enumerate(column.levels)}
        out = values.map(lookup).to_numpy(dtype=float)
    elif column.encode == "equals":
        out = (values == column.levels[0]).to_numpy(dtype=float)
    else:
        out = values.to_numpy(dtype=float)
    if column.encode in ("insurance", "level") and np.isnan(out).any():
        raise ValueError(f"{column.name}: unknown category in world.parquet")
    return out


def documented_records(world: pd.DataFrame, generator: str, context_key: str) -> pd.DataFrame:
    """Numeric documented record columns of a corpus's patients (``world.parquet`` row order kept)."""

    columns = documented_columns(generator, context_key)
    return pd.DataFrame({c.name: _encode(c, world) for c in columns}, index=world.index)


# --------------------------------------------------------------------------
# Descriptions
# --------------------------------------------------------------------------


def _arms_json() -> dict[str, Any]:
    out = {}
    for arm, cfg in registry.ARMS.items():
        pools = cfg.pool_sizes()
        out[arm] = {"contexts": list(cfg.contexts), "corpora_per_context": cfg.corpora_per_context,
                    "query_size": cfg.query_size, "pool_sizes": pools,
                    "pool_range": [min(pools.values()), max(pools.values())],
                    "context_sizes": list(cfg.context_sizes), "sealed": cfg.sealed}
    return out


def _contexts_json() -> dict[str, Any]:
    arms_of = {key: [arm for arm, cfg in registry.ARMS.items() if key in cfg.contexts] for key in CONTEXTS}
    out = {}
    for key, context in CONTEXTS.items():
        out[key] = {**context.question(), "arms": arms_of[key],
                    "columns": [c.name for c in context_columns(key)]}
    return out


def schema_json(generator: str | None = None) -> dict[str, Any]:
    """Machine-readable column schema (all generators, or one)."""

    generators = registry.GENERATORS if generator is None else (generator,)
    gens = {}
    for g in generators:
        gens[g] = {"description": GENERATOR_DESCRIPTIONS[g],
                   "columns": [c.to_json() for c in generator_columns(g)],
                   "context_columns": g in NOTES_GENERATORS}
    contexts = _contexts_json()
    with_context = any(g in NOTES_GENERATORS for g in generators)
    return {
        "schema": SCHEMA_VERSION,
        "generators": gens,
        "context_columns": ({key: [c.to_json() for c in context_columns(key)] for key in CONTEXTS}
                            if with_context else {}),
        "contexts": contexts,
        "arms": _arms_json(),
        "outcome": "Y = 1 is an adverse event; benefit means a negative treatment effect on risk.",
    }


def _md_table(columns: tuple[ColumnDoc, ...], *, show_generators: bool) -> list[str]:
    head = "| column | type | heavy_tailed | description |"
    rule = "|---|---|---|---|"
    if show_generators:
        head = "| column | type | heavy_tailed | generators | description |"
        rule = "|---|---|---|---|---|"
    lines = [head, rule]
    for c in columns:
        heavy = "yes" if c.heavy_tailed else "no"
        cells = [f"`{c.name}`", c.type, heavy]
        if show_generators:
            cells.append(", ".join(c.generators))
        cells.append(c.description.replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def schema_markdown(generator: str | None = None) -> str:
    """The column reference for a mechanism author who sees nothing else about the benchmark."""

    generators = registry.GENERATORS if generator is None else (generator,)
    arms = registry.ARMS
    lines = [
        "# Documented columns for record programs",
        "",
        "Each benchmark corpus is a set of synthetic oncology patients whose records (clinical notes and, for",
        "some record types, structured modalities) were generated once. A *draw* adds a treatment `T` and a",
        "binary adverse outcome `Y` to a corpus. A `kind: \"record\"` causal program (see",
        "`python -m causal_programs catalog`) defines a draw: its treatment, outcome, and effect",
        "expressions read the named columns below, which every patient's record documents. Models see the",
        "records, the clinical question, and `T` and `Y` of context patients, and predict each query",
        "patient's treatment effect on risk.",
        "",
        "Rules:",
        "",
        "* `cell` must be `\"primary\"`: `requires` names only columns listed here for the record type.",
        "* A program applies to every corpus whose record type (and, for disease-feature columns, cancer",
        "  context) documents all of its `requires`; it is skipped elsewhere.",
        "* `Y = 1` is an adverse event, so a benefit regime lowers risk (negative effect).",
        "* `heavy_tailed: yes` marks counts, ratios, day counts, and right-skewed labs; list them in",
        "  `requires` as `{\"name\": ..., \"heavy_tailed\": true}` to read them on the log1p scale.",
        "* Missing values (NaN, only where a description says so) are read as the observed median by",
        "  `col`; `{\"op\": \"missing\", \"name\": ...}` reads the 0/1 missingness indicator.",
        "* Intercepts are calibrated on each corpus, so `treat_rate` and `control_risk` hold per corpus.",
        "",
        "## Record types (generators)",
        "",
    ]
    for g in generators:
        lines += [f"* `{g}`: {GENERATOR_DESCRIPTIONS[g]}"]
    lines += [
        "",
        "Days are relative to the index date (day 0, the treatment decision); every record ends by day -1.",
        "The `notes_only`, `longitudinal_no_pros`, and `pros_only` corpora reuse the patients of the",
        "`longitudinal` corpus of the same name.",
        "",
        "## Contexts",
        "",
        "Each corpus belongs to one cancer context. The treatment comparison and the outcome are stated in",
        "the clinical question given to models; notes never name either treatment.",
        "",
        "| context | cancer | setting | treatment vs comparator | outcome (Y = 1) | arms |",
        "|---|---|---|---|---|---|",
    ]
    for key, info in _contexts_json().items():
        lines.append(f"| `{key}` | {info['cancer']} | {info['setting']} | {info['treatment']} vs "
                     f"{info['comparator']} | {info['outcome']} | {', '.join(info['arms'])} |")
    lines += [
        "",
        "## Arms and sizes",
        "",
        "| arm | contexts | corpora per context | query patients | context pools | grid sizes N_ctx |",
        "|---|---|---|---|---|---|",
    ]
    for arm, cfg in arms.items():
        pools = sorted(set(cfg.pool_sizes().values()))
        pool_text = f"{pools[0]:,}" if len(pools) == 1 else f"{pools[0]:,} to {pools[-1]:,} (one size per corpus)"
        lines.append(f"| `{arm}` | {', '.join(cfg.contexts)} | {cfg.corpora_per_context} | {cfg.query_size} | "
                     f"{pool_text} | {', '.join(f'{n:,}' for n in cfg.context_sizes)} |")
    lines += [
        "",
        "Every corpus has fixed query patients and a context pool, and pools differ between corpora (up to",
        (f"{max(max(c.pool_sizes().values()) for c in arms.values()):,} patients). A draw evaluates the program "
         "on all of the corpus's patients"),
        "(query and pool), samples `T` and `Y`, and forms one context cohort for each grid size N_ctx below",
        "the corpus's pool and one of the whole pool, from a random permutation of the pool (disjoint blocks",
        "while they fit), each with both treatment arms. Models get `T` and `Y` of the context cohort only",
        "and predict the query patients. Each program adds a few independent draws per corpus.",
        "",
        "## Columns",
        "",
    ]
    show = generator is None
    groups: dict[str, list[ColumnDoc]] = {}
    for g in generators:
        for c in generator_columns(g):
            if c not in groups.setdefault(c.group, []):
                groups[c.group].append(c)
    for group, columns in groups.items():
        lines += [f"### {group[0].upper()}{group[1:]}", "", *_md_table(tuple(columns), show_generators=show), ""]
    if any(g in NOTES_GENERATORS for g in generators):
        lines += [
            "## Disease-feature columns (per context)",
            "",
            "Documented for every patient of the context in the record types with notes",
            f"({', '.join(NOTES_GENERATORS)}); named `context.feature`.",
            "",
        ]
        for key in CONTEXTS:
            lines += [f"### `{key}` ({CONTEXTS[key].cancer})", "",
                      *_md_table(context_columns(key), show_generators=False), ""]
    return "\n".join(lines).rstrip() + "\n"
