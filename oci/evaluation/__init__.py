"""Post-hoc evaluation tools that are firewalled from model fitting.

Submodules load lazily, so light helpers such as :mod:`oci.evaluation.tiers`
can be imported by training code without loading the Stage 1 evaluator.
"""

from __future__ import annotations

from typing import Any

__all__ = ["evaluate_stage1_architectures"]


def __getattr__(name: str) -> Any:
    if name == "evaluate_stage1_architectures":
        from .stage1 import evaluate_stage1_architectures

        return evaluate_stage1_architectures
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
