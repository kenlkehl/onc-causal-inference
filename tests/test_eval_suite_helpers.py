"""Tests for the leak guards and harness helpers of scripts/eval_multimodal_suite.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_multimodal_suite.py"


@pytest.fixture(scope="module")
def suite():
    pytest.importorskip("transformers")
    spec = importlib.util.spec_from_file_location("eval_multimodal_suite", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_suite4_features_exclude_unmeasured_and_post_treatment_columns(suite):
    metadata = {
        "features": ["age", "ecog", "creatinine_clearance", "pdl1"],
        "unmeasured_confounders": [{"name": "u_1", "oracle_column": "true_u_1"}],
        "post_treatment": [{"column": "true_pdl1"}],
    }
    columns = ["true_age", "true_ecog", "true_creatinine_clearance", "true_pdl1", "true_u_1",
               "true_ite", "true_y0", "true_treatment_prob", "outcome_indicator"]
    assert suite.suite4_feature_columns(metadata, columns) == [
        "true_age", "true_ecog", "true_creatinine_clearance"
    ]


def test_strip_model_rows_removes_oracle_columns_and_query_labels(suite):
    rows = [{"patient_id": "a", "notes": [], "true_ite": 0.1, "oracle_x": 1,
             "treatment_indicator": 1, "outcome_indicator": 0}]
    assert suite.strip_model_rows(rows, labels=False) == [
        {"patient_id": "a", "notes": [], "treatment_indicator": 1, "outcome_indicator": 0}
    ]
    assert suite.strip_model_rows(rows, labels=True) == [{"patient_id": "a", "notes": []}]


def test_harness_summary_adds_references_and_baselines(suite):
    rng = np.random.default_rng(0)
    recs = []
    for _ in range(4):
        t0 = rng.uniform(0.2, 0.4, size=50)
        t1 = t0 + rng.normal(0.1, 0.05, size=50)
        recs.append({"p0": t0, "p1": t1 + 0.01, "e": np.full(50, 0.5), "t0": t0, "t1": t1,
                     "te": np.full(50, 0.5)})
    X = rng.normal(size=(120, 3))
    t = rng.binomial(1, 0.5, size=120).astype(float)
    y = rng.binomial(1, 0.3, size=120).astype(float)
    baselines = suite.build_suite_baselines(["arm_mean"])
    pairs = suite.baseline_pairs(baselines, X[:70], t[:70], y[:70], X[70:],
                                 cohort_id="cohort_0000", truth_rec=recs[0])
    summary = suite.harness_summary({"model": recs}, pairs)
    assert summary["model"]["cohorts"] == 4
    assert summary["model"]["het_skill"]["mean"] > 0.9
    assert summary["arm_mean"]["cohorts"] == 1
    assert "reference:zero" in summary and "reference:oracle_constant_ate" in summary
