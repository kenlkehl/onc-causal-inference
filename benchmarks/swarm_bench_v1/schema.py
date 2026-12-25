"""Strict factual-only data contracts & evaluator-only OracleTruth for swarm_bench_v1.

Shared factual types (``FactualStudy``, ``CausalPrediction``, ``PatientHistory``,
``PatientNote``, ``CausalEstimator``) live in ``oci.swarm_pipeline.schema`` so
installed ``oci`` packages have zero runtime dependency on ``benchmarks``, and
are re-exported verbatim here.

``OracleTruth`` lives strictly on the evaluator side and is loaded ONLY after
predictions are frozen and SHA-256 digested.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from oci.swarm_pipeline.schema import (
    ENCOUNTER_HASH_VERSION,
    STUDY_HASH_VERSION,
    CausalEstimator,
    CausalPrediction,
    FactualStudy,
    ModalityType,
    NoteRecord,
    NumericPoint,
    OutcomeType,
    PatientEncounter,
    PatientHistory,
    PatientNote,
)


@dataclass(frozen=True)
class OracleTruth:
    """Evaluator-only oracle ground truth and theoretical bounds for one study.

    NEVER passed to any estimator. Loaded strictly after prediction freezing.
    """

    study_id: str
    tier: str
    regime: str
    outcome_type: OutcomeType
    modality: ModalityType
    n_ctx: int
    n_q: int
    mu0_q: np.ndarray
    mu1_q: np.ndarray
    cate_q: np.ndarray
    prop_q: np.ndarray
    sigma0_sq_q: np.ndarray
    sigma1_sq_q: np.ndarray
    ate_pop: float
    ate_query: float
    eif_var_pop: float
    eif_se_n: float
    kappa_ess: float
    ess_n: float
    outcome_scale: float = 1.0
    horizon: float | None = None
    censor_rate_ctx: float | None = None
    is_null_cate: bool = False
    is_exact_zero_effect: bool = False
    cramer_rao_pehe: float | None = None
    mu0_full_q: np.ndarray | None = None
    mu1_full_q: np.ndarray | None = None
    cate_full_q: np.ndarray | None = None
    active_manual_cols: tuple[int, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


__all__ = [
    "CausalEstimator",
    "CausalPrediction",
    "FactualStudy",
    "ModalityType",
    "NoteRecord",
    "NumericPoint",
    "OracleTruth",
    "OutcomeType",
    "PatientEncounter",
    "PatientHistory",
    "PatientNote",
    "ENCOUNTER_HASH_VERSION",
    "STUDY_HASH_VERSION",
]
