"""Row and export schema constants.

The modality constants are copied from ``oci/longitudinal/events.py`` (this
package never imports ``oci``); ``tests/test_heldout_bench_boundaries.py``
checks that the copies still match.
"""

from __future__ import annotations

MODALITIES = ("notes", "labs", "encounters", "vitals", "pros")
NOTE_SEPARATOR = "\n\n<new_note>\n\n"
PANELS = ("CBC_DIFF", "BMP", "CMP")
#: Canonical lab components and units emitted by the longitudinal generator.
LAB_UNITS = {
    "wbc": "k/uL",
    "hemoglobin": "g/dL",
    "hematocrit": "%",
    "platelets": "k/uL",
    "sodium": "mEq/L",
    "potassium": "mEq/L",
    "chloride": "mEq/L",
    "co2": "mEq/L",
    "bun": "mg/dL",
    "creatinine": "mg/dL",
    "glucose": "mg/dL",
    "calcium": "mg/dL",
    "albumin": "g/dL",
    "bilirubin": "mg/dL",
    "ast": "U/L",
    "alt": "U/L",
    "alp": "U/L",
    "neutrophils_abs": "k/uL",
    "lymphocytes_abs": "k/uL",
}
VITAL_FIELDS = (
    "weight_kg",
    "temperature_c",
    "systolic_mmhg",
    "diastolic_mmhg",
    "pulse_bpm",
    "respirations_per_min",
    "spo2_pct",
)
PRO_INSTRUMENT = "PRO-CTCAE"
RECALL_DAYS = 7
PRO_ATTRIBUTES = {
    "fatigue": ("severity", "interference"),
    "shortness_of_breath": ("severity", "interference"),
    "nausea": ("frequency", "severity"),
    "general_pain": ("frequency", "severity", "interference"),
    "decreased_appetite": ("severity", "interference"),
}
PRO_ITEMS = tuple((s, a) for s, attributes in PRO_ATTRIBUTES.items() for a in attributes)

#: Must equal ``oci.evaluation.heldout_data.EXPORT_SCHEMA``.
EXPORT_SCHEMA = "heldout_bench_export_v1"
#: Extended export schema supporting multi-outcome draws (binary, continuous, Cox survival),
#: optional pre-structured patient-level ``tabular.parquet``, and optional blinded ``hints/*.json``.
EXPORT_SCHEMA_V2 = "heldout_bench_export_v2"
EXPORT_SCHEMAS = (EXPORT_SCHEMA, EXPORT_SCHEMA_V2)
INPUT_COLUMNS = ("patient_id", "clinical_text", "notes", "labs", "encounters", "vitals", "pros")
FORBIDDEN_INPUT_PREFIXES = ("true_", "oracle_", "doc_", "ground_truth", "latent_")
LABEL_COLUMNS = ("patient_id", "treatment", "outcome")
SURVIVAL_LABEL_COLUMNS = ("patient_id", "treatment", "outcome", "event")
TABULAR_SIDECAR_FILE = "tabular.parquet"
HINTS_DIR = "hints"
SEALED_MARKER = "SEALED"
