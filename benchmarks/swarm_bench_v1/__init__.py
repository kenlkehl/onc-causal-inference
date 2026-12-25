"""swarm_bench_v1: Leakage-free, multi-regime causal inference benchmark suite.

Public entry points intentionally expose ONLY factual data contracts, Tier 1
development builders, scoring/oracle utilities, anti-cheating verification,
reference baselines, and the evaluation runner (Tier 2 locked internals are
NOT re-exported at top level).
"""
from __future__ import annotations

from typing import Any

from .anti_cheating import (
    ProbeResult,
    ProbeSuiteReport,
    StaticAuditReport,
    audit_estimator_source,
    run_invariance_probes,
)
from .baselines import (
    AIPWConstantBaseline,
    ArmMeanBaseline,
    BASELINE_REGISTRY,
    CrossFitDRRidgeBaseline,
    get_baseline,
)
from .metrics import aggregate_results, score_prediction
from .schema import (
    CausalEstimator,
    CausalPrediction,
    FactualStudy,
    ModalityType,
    OutcomeType,
    PatientEncounter,
    PatientHistory,
    PatientNote,
)
from .tier1_dev import build_tier1_study, get_tier1_specs

_LAZY_RUNNER_ATTRS = frozenset(
    {
        "evaluate_estimator",
        "format_markdown_report",
        "verify_tier2_manifest",
        "verify_tier2b_manifest",
        "verify_tier2c_manifest",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_RUNNER_ATTRS:
        from . import runner

        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AIPWConstantBaseline",
    "ArmMeanBaseline",
    "BASELINE_REGISTRY",
    "CausalEstimator",
    "CausalPrediction",
    "CrossFitDRRidgeBaseline",
    "FactualStudy",
    "ModalityType",
    "OutcomeType",
    "PatientEncounter",
    "PatientHistory",
    "PatientNote",
    "ProbeResult",
    "ProbeSuiteReport",
    "StaticAuditReport",
    "aggregate_results",
    "audit_estimator_source",
    "build_tier1_study",
    "evaluate_estimator",
    "format_markdown_report",
    "get_baseline",
    "get_tier1_specs",
    "run_invariance_probes",
    "score_prediction",
    "verify_tier2_manifest",
    "verify_tier2b_manifest",
    "verify_tier2c_manifest",
]
