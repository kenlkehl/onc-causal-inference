"""Rich multi-note synthetic oncology records for training causal foundation models.

``python -m synthetic_data.cli rich-records {plan,generate,report}`` simulates one cohort per
training question of the bundled design bank, composes long notes of eleven types from
narrative, copied-forward, and imported sections, renders the narrative sections with an
OpenAI-compatible writer under deterministic QC, and writes the canonical row schema with a
documented-column table per cohort (contract ``record_realism_v1``, output ``rich_records_v1``).
"""

from .contract import CONTRACT_VERSION, SCHEMA_VERSION

__all__ = ["CONTRACT_VERSION", "SCHEMA_VERSION"]
