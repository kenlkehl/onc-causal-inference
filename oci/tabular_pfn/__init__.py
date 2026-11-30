"""High-dimensional sparse tabular causal foundation model (SparseTabularCausalPFN).

Designed for Stage-2 / all-evidence extracted candidate tables with up to P = 3,500+
candidate features where most columns are noise, collinear duplicates, or pure
instruments, and only a sparse (or dense) subset are confounders, prognostics, or
effect modifiers.
"""

from .model import (
    CHECKPOINT_FORMAT_VERSION,
    ROLE_NAMES,
    SparseTabularCausalPFN,
    TabularModelConfig,
    calibrate_role_probabilities,
    format_role_summary,
)
from .preprocessing import TabularPreprocessor
from .prior import DGP_FAMILIES, ROLE_TO_ID, PriorConfig, sample_tabular_study

__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "DGP_FAMILIES",
    "ROLE_NAMES",
    "ROLE_TO_ID",
    "PriorConfig",
    "SparseTabularCausalPFN",
    "TabularModelConfig",
    "TabularPreprocessor",
    "calibrate_role_probabilities",
    "format_role_summary",
    "sample_tabular_study",
]
