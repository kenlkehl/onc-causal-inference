"""Method adapters for the sealed evaluator.

Each entry of a methods file (schema ``oci_sealed_methods_v1``) becomes one
:class:`oci.evaluation.sealed.Method`:

``{"name": ..., "kind": "baselines", "spec": "benchmarks/baseline_hparams.json", "featurizer": {...}}``
    Every classical baseline of the settings file, run on the featurizer's
    context and query matrices (one prediction per baseline, labelled with the
    baseline's name).

``{"name": ..., "kind": "python", "factory": "package.module:function", "kwargs": {...}}``
    ``function(name=..., **kwargs)`` returns a method object.

Featurizers turn a cohort's inputs into ``(X_ctx, X_q, M_ctx, M_q)``; they are
fitted on the context rows of that cohort only. Featurizer entries use
``{"kind": "python", "factory": ..., "kwargs": ...}``: the label-free text and
stream featurizer (``oci.evaluation.sealed_featurizers:text_stream``) or the
explicit multimodal featurizer (``oci.evaluation.sealed_fm_methods:explicit_multimodal``).
With ``--jobs`` above 1, a suite's cohorts are featurized in the main process
(in cohort order, so a GPU featurizer encodes each corpus once) and fitted in
worker processes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import importlib
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from oci.evaluation.cate_baselines import (
    PREPROCESSING_VERSION,
    build_baselines,
    load_baseline_spec,
    predict_cohort,
)
from oci.evaluation.cate_metrics import CohortPrediction
from oci.evaluation.heldout_data import CohortInputs


class Featurizer(Protocol):
    def identity(self) -> dict[str, Any]: ...

    def featurize(
        self, inputs: CohortInputs
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]: ...


def _load_factory(path: str):
    module, _, attr = str(path).partition(":")
    if not module or not attr:
        raise ValueError(f"factory must look like 'package.module:function', got {path!r}")
    return getattr(importlib.import_module(module), attr)


def build_featurizer(entry: Mapping[str, Any]) -> Featurizer:
    kind = entry.get("kind")
    if kind == "python":
        return _load_factory(entry["factory"])(**dict(entry.get("kwargs", {})))
    raise ValueError(f"unknown featurizer kind {kind!r}")


@dataclass
class BaselineSuite:
    """All classical baselines of one settings file on one featurizer's matrices."""

    name: str
    featurizer: Featurizer
    spec_path: str
    spec: Mapping[str, Any]
    spec_sha256: str

    def __post_init__(self) -> None:
        self.baselines = build_baselines(self.spec)

    def identity(self) -> dict[str, Any]:
        # format_version 2: ContextPreprocessor ``context_preprocessor_v2`` (missingness indicators
        # independent of value variation; intercept-only fallback). Predictions stored under
        # version 1 come from the earlier preprocessing and never resume under this identity.
        return {
            "kind": "baselines",
            "format_version": 2,
            "preprocessing": PREPROCESSING_VERSION,
            "spec_sha256": self.spec_sha256,
            "baselines": [b.name for b in self.baselines],
            "featurizer": self.featurizer.identity(),
        }

    def predict(self, inputs: CohortInputs) -> list[CohortPrediction]:
        X_ctx, X_q, _, _ = self.featurizer.featurize(inputs)
        return predict_matrices(
            self.baselines,
            X_ctx,
            inputs.t_ctx,
            inputs.y_ctx,
            X_q,
            inputs.spec,
            outcome_type=inputs.outcome_type,
            event_ctx=inputs.event_ctx,
        )


def predict_matrices(
    baselines,
    X_ctx,
    t_ctx,
    y_ctx,
    X_q,
    spec,
    *,
    outcome_type: str = "binary",
    event_ctx: np.ndarray | None = None,
) -> list[CohortPrediction]:
    """Every baseline fitted on one cohort's featurized context rows and evaluated on its query rows."""

    return [
        predict_cohort(
            baseline,
            X_ctx,
            t_ctx,
            y_ctx,
            X_q,
            cohort_id=spec.cohort_id,
            corpus_id=spec.cluster_key,
            dgp_id=spec.dgp_key,
            seed=spec.seed(),
            outcome_type=outcome_type,
            event_ctx=event_ctx,
        )
        for baseline in baselines
    ]


def build_method(entry: Mapping[str, Any], *, repo_root: Path):
    kind = entry.get("kind")
    name = str(entry["name"])
    if kind == "python":
        return _load_factory(entry["factory"])(name=name, **dict(entry.get("kwargs", {})))
    if kind == "baselines":
        raw = entry.get("spec") or "benchmarks/baseline_hparams.json"
        path = Path(raw) if Path(raw).is_absolute() else Path(repo_root) / raw
        spec, digest = load_baseline_spec(path)
        return BaselineSuite(
            name=name,
            featurizer=build_featurizer(entry["featurizer"]),
            spec_path=str(raw),
            spec=spec,
            spec_sha256=digest,
        )
    raise ValueError(f"unknown method kind {kind!r} for {name}")
