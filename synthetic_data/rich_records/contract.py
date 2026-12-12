"""Targets and schema constants of the record realism contract (``record_realism_v1``).

The note-type targets and the documented-column names, types, and heavy-tailed flags are this
package's own copy of `docs/design_notes/record_realism_targets_2026-12-11.md`; the modality
constants are copies of the canonical row schema read by the longitudinal featurizer. Tests check
both copies against their sources.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..pro_ctcae import PRO_ATTRIBUTES, PRO_INSTRUMENT, PRO_ITEMS, RECALL_DAYS

CONTRACT_VERSION = "record_realism_v1"
SCHEMA_VERSION = "rich_records_v1"

WINDOW_START = -365
WINDOW_END = -1
#: QC may drop at most this fraction of a cohort's rendered patients; a corpus breaking it fails closed.
MAX_DROP_FRACTION = 0.10
DAYS_PER_YEAR = 365.25
MODALITIES = ("notes", "labs", "encounters", "vitals", "pros")
ROW_COLUMNS = ("patient_id", "clinical_text", "notes", "labs", "encounters", "vitals", "pros")
NOTE_SEPARATOR = "\n\n<new_note>\n\n"
CANONICAL_PANELS = ("CBC_DIFF", "BMP", "CMP")
LDH_PANEL = "LDH"
PANELS = (*CANONICAL_PANELS, LDH_PANEL)

# (unit, low, high) for the canonical components this generator draws; LDH is outside the
# canonical vector and uses an upper limit of normal of 250 U/L.
LAB_RANGES = {
    "wbc": ("k/uL", 4.0, 11.0),
    "hemoglobin": ("g/dL", 12.0, 17.5),
    "hematocrit": ("%", 36.0, 50.0),
    "platelets": ("k/uL", 150.0, 400.0),
    "sodium": ("mEq/L", 136.0, 145.0),
    "potassium": ("mEq/L", 3.5, 5.1),
    "chloride": ("mEq/L", 98.0, 107.0),
    "co2": ("mEq/L", 22.0, 29.0),
    "bun": ("mg/dL", 7.0, 20.0),
    "creatinine": ("mg/dL", 0.6, 1.3),
    "glucose": ("mg/dL", 70.0, 100.0),
    "calcium": ("mg/dL", 8.5, 10.5),
    "albumin": ("g/dL", 3.5, 5.0),
    "bilirubin": ("mg/dL", 0.1, 1.2),
    "ast": ("U/L", 10.0, 40.0),
    "alt": ("U/L", 7.0, 56.0),
    "alp": ("U/L", 44.0, 147.0),
    "neutrophils_abs": ("k/uL", 1.8, 7.7),
    "lymphocytes_abs": ("k/uL", 1.0, 4.8),
    "ldh": ("U/L", 140.0, 250.0),
}
LAB_UNITS = {name: unit for name, (unit, _low, _high) in LAB_RANGES.items()}
LAB_DECIMALS = {
    "wbc": 1, "hemoglobin": 1, "hematocrit": 1, "platelets": 0, "neutrophils_abs": 1,
    "lymphocytes_abs": 1, "sodium": 0, "potassium": 1, "chloride": 0, "co2": 0, "bun": 0,
    "creatinine": 2, "glucose": 0, "calcium": 1, "albumin": 1, "bilirubin": 1, "ast": 0,
    "alt": 0, "alp": 0, "ldh": 0,
}
PANEL_COMPONENTS = {
    "CBC_DIFF": ("wbc", "hemoglobin", "hematocrit", "platelets", "neutrophils_abs", "lymphocytes_abs"),
    "BMP": ("sodium", "potassium", "chloride", "co2", "bun", "creatinine", "glucose", "calcium"),
    "CMP": (
        "sodium", "potassium", "chloride", "co2", "bun", "creatinine", "glucose", "calcium",
        "albumin", "bilirubin", "ast", "alt", "alp",
    ),
    "LDH": ("ldh",),
}
VITAL_FIELDS = (
    "weight_kg", "temperature_c", "systolic_mmhg", "diastolic_mmhg", "pulse_bpm",
    "respirations_per_min", "spo2_pct",
)
ENCOUNTER_SETTINGS = ("outpatient", "emergency", "inpatient")

__all__ = [
    "PRO_ATTRIBUTES", "PRO_INSTRUMENT", "PRO_ITEMS", "RECALL_DAYS",
]


@dataclass(frozen=True)
class NoteTypeTarget:
    """Contract target for one note type: whole-note words and the writer's share of them."""

    name: str
    label: str
    family: str
    median_words: int
    min_words: int
    max_words: int
    llm_share: float


NOTE_TYPES = {
    t.name: t
    for t in (
        NoteTypeTarget("primary_care", "Primary care", "primary_care", 550, 300, 900, 0.40),
        NoteTypeTarget("oncology_consult", "Oncology consultation", "oncology", 1000, 700, 1500, 0.45),
        NoteTypeTarget("oncology_progress", "Oncology progress", "oncology", 650, 400, 1000, 0.35),
        NoteTypeTarget("nursing", "Nursing", "nursing", 300, 150, 500, 0.60),
        NoteTypeTarget("social_work", "Social work", "social_work", 450, 250, 700, 0.70),
        NoteTypeTarget("phone_portal", "Telephone and portal", "phone", 90, 30, 250, 0.90),
        NoteTypeTarget("emergency", "Emergency department", "emergency", 900, 600, 1300, 0.40),
        NoteTypeTarget("admission_hp", "Admission history and physical", "inpatient", 1200, 900, 1600, 0.40),
        NoteTypeTarget("inpatient_progress", "Inpatient progress", "inpatient", 800, 500, 1100, 0.30),
        NoteTypeTarget("discharge_summary", "Discharge summary", "inpatient", 900, 600, 1300, 0.45),
        NoteTypeTarget("diagnostic_report", "Pathology and imaging", "diagnostic", 350, 200, 500, 0.60),
    )
}

# Per-patient shape: median notes and words inside these ranges.
PATIENT_NOTES_MEDIAN = (30, 40)
PATIENT_NOTES_P90 = 80
PATIENT_WORDS_MEDIAN = (11_000, 18_000)
PILOT_MIN_KEPT_PER_CONTEXT = 200
MEDIAN_TOLERANCE = 0.15
LLM_SHARE_TOLERANCE = 0.10

PHONE_REASONS = (
    "symptom_triage", "refill", "result_notification", "scheduling", "financial", "portal_message",
)


@dataclass(frozen=True)
class DocumentedColumn:
    """One generic documented column: name, type, heavy-tailed flag, and contract group."""

    name: str
    type: str
    heavy_tailed: bool
    group: str


def _cols(group: str, *rows: tuple[str, str, bool]) -> tuple[DocumentedColumn, ...]:
    return tuple(DocumentedColumn(name, type_, heavy, group) for name, type_, heavy in rows)


DOCUMENTED_COLUMNS = (
    *_cols(
        "demographics",
        ("age", "continuous", False), ("male", "binary", False), ("height_cm", "continuous", False),
        ("weight_kg", "continuous", False),
    ),
    *_cols(
        "performance_history",
        ("ecog", "ordinal", False), ("neuropathy_grade", "ordinal", False),
        ("medication_count", "count", True), ("polypharmacy", "binary", False),
    ),
    *_cols(
        "labs",
        ("creatinine", "continuous", True), ("albumin", "continuous", False),
        ("hemoglobin", "continuous", False), ("platelets", "continuous", True),
        ("anc", "continuous", True), ("ldh", "continuous", True), ("bilirubin", "continuous", True),
        ("alt", "continuous", True),
    ),
    *_cols(
        "comorbidities",
        ("diabetes", "binary", False), ("heart_failure", "binary", False), ("copd", "binary", False),
        ("ckd", "binary", False), ("prior_mi", "binary", False), ("hearing_loss", "binary", False),
    ),
    *_cols(
        "frailty",
        ("falls", "binary", False), ("weight_loss", "binary", False), ("adl_help", "binary", False),
        ("cognitive", "binary", False), ("incontinence", "binary", False), ("slow_gait", "binary", False),
        ("limited_support", "binary", False), ("frailty_count", "count", False),
    ),
    *_cols(
        "derived",
        ("crcl", "continuous", False), ("calvert_term", "continuous", False),
        ("log_ldh_ratio", "continuous", False), ("ecog_band", "ordinal", False),
        ("platelet_band", "ordinal", False), ("bilirubin_band", "ordinal", False),
    ),
    *_cols(
        "social_access",
        ("insurance_tier", "ordinal", False), ("transport_barrier", "binary", False),
        ("financial_distress", "binary", False), ("outside_fragmented_care", "binary", False),
        ("ses_barrier_score", "count", False),
    ),
    *_cols(
        "note_cadence",
        ("note_count_180", "count", True), ("note_burst_14d", "count", True),
        ("phone_contact_count_180", "count", True), ("triage_call_count_90", "count", True),
        ("portal_message_count_180", "count", True), ("nursing_contact_count_180", "count", True),
        ("social_work_note_count_180", "count", True), ("days_since_triage_call", "count", True),
    ),
    *_cols(
        "longitudinal",
        ("crcl_slope_180", "continuous", False), ("ed_visits_90", "count", True),
        ("weight_change_180", "continuous", False), ("ldh_jump_60", "continuous", False),
        ("platelet_nadir_180", "continuous", True), ("anc_cv_180", "continuous", True),
        ("days_since_discharge", "count", True),
    ),
    *_cols(
        "presence",
        ("lab_burst_14d", "count", True), ("lab_cadence_ratio", "continuous", True),
        ("cross_modal_burst_7d", "count", True),
    ),
    *_cols(
        "pro_ctcae",
        ("pro_fatigue", "ordinal", False), ("pro_pain_mean", "continuous", False),
        ("pro_dyspnea_mean", "continuous", False), ("pro_appetite_mean", "continuous", False),
        ("pro_fatigue_slope", "continuous", False), ("pro_dropoff_60d", "continuous", False),
        ("pro_burst_14d", "count", True), ("pro_completion_rate", "continuous", False),
        ("has_pro_modality", "binary", False), ("pro_count_180", "count", True),
        ("pro_recency_days", "count", True),
    ),
)
DOCUMENTED_NAMES = tuple(c.name for c in DOCUMENTED_COLUMNS)
# Columns whose definitions allow a missing value.
NULLABLE_COLUMNS = frozenset(
    {"days_since_discharge", "pro_fatigue", "pro_pain_mean", "pro_dyspnea_mean", "pro_appetite_mean"}
)
