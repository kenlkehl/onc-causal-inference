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


# ---------------------------------------------------------------------------
# Suite 1 role summaries average over the model's own outer folds


def _role_row(feature: str, p_conf: float) -> dict:
    from oci.tabular_pfn.prior import ROLE_NAMES

    row = {"feature": feature, "predicted_role": "confounder", "p_signal": p_conf, "gate_propensity": 0.5,
           "gate_outcome": 0.5, "gate_cate": 0.0, "raw_signal_score": p_conf}
    row.update({f"p_{r}": 0.0 for r in ROLE_NAMES})
    row.update(p_noise=1.0 - p_conf, p_confounder=p_conf, p_any_confounder=p_conf, p_any_modifier=0.0)
    return row


def test_fold_role_average_divides_by_the_model_fold_count(suite):
    reports = [[_role_row("a", 0.8)] + ([_role_row("b", 0.8)] if f < 3 else []) for f in range(5)]
    avg = {r["feature"]: r for r in suite.average_fold_role_reports(reports, 5)}
    assert set(avg) == {"a (5/5)", "b (3/5)"}
    assert avg["a (5/5)"]["p_signal"] == pytest.approx(0.8)
    assert avg["a (5/5)"]["p_any_confounder"] == pytest.approx(0.8)
    assert avg["a (5/5)"]["predicted_role"] == "confounder"
    # a feature absent from some folds counts as zero there (the existing convention)
    assert avg["b (3/5)"]["p_signal"] == pytest.approx(0.48)
    assert avg["b (3/5)"]["predicted_role"] == "noise"
    for row in avg.values():
        for key, value in row.items():
            if key.startswith("p_"):
                assert 0.0 <= value <= 1.0 + 1e-12, (key, value)
    with pytest.raises(ValueError, match="one role report per fold"):
        suite.average_fold_role_reports(reports, 2)
    with pytest.raises(ValueError, match="appears twice"):
        suite.average_fold_role_reports([[_role_row("a", 0.8), _role_row("a", 0.8)]], 1)


class _FakeRoleModel:
    """A stand-in tabular PFN with a constant role report of 0.8 for every column."""

    def __init__(self, small_p: bool):
        import types

        self.cfg = types.SimpleNamespace(small_p_fixes=small_p)

    def condition(self, X, t, y, M_ctx=None):
        return {"p": X.shape[1]}, None

    def query(self, X, mem, scale, M_q=None):
        import torch

        n = X.shape[0]
        return torch.zeros(n, 2), torch.zeros(n)

    def risk_stats(self, outcome_logits, scale):
        import torch

        return torch.full((outcome_logits.shape[0], 2), 0.5), None

    def column_role_report(self, mem, feature_names, calibrated=True):
        return [_role_row(name, 0.8) for name in feature_names]


def _stage2_fixture(root, n: int = 60, n_folds: int = 5):
    import json

    import pandas as pd

    rng = np.random.default_rng(3)
    seed_dir = root / "seed101"
    stage2 = seed_dir / "runs" / "default" / "output" / "stage2"
    stage2.mkdir(parents=True)
    (seed_dir / "data").mkdir()
    folds = np.arange(n) % n_folds
    pd.DataFrame({"_oci_row_id": np.arange(n), "true_ite": rng.normal(size=n), "outer_fold": folds,
                  "treatment": np.arange(n) % 2, "outcome": rng.integers(0, 2, n),
                  "estimated_cate": rng.normal(size=n), "propensity": np.full(n, 0.5)}).to_csv(
        stage2 / "posthoc_predictions_with_oracle_ite.csv", index=False)
    (seed_dir / "data" / "metadata.json").write_text(json.dumps({"confounders": [{"name": "age"}],
                                                                 "effect_modifiers": []}))
    pd.DataFrame({"true_treatment_prob": np.full(n, 0.5)}).to_parquet(seed_dir / "data" / "dataset.parquet")
    for f in range(n_folds):
        out = stage2 / f"outer_{f:03d}" / "extraction"
        out.mkdir(parents=True)
        pd.DataFrame({"_oci_row_id": np.arange(n), "age": rng.normal(60, 8, n),
                      "ecog": rng.integers(0, 3, n).astype(float)}).to_csv(out / "extracted_features.csv",
                                                                           index=False)
    return seed_dir


@pytest.mark.parametrize("modes", [(False,), (True,), (False, True)])
def test_stage2_suite_role_summaries_report_fold_fractions(suite, tmp_path, modes):
    seed_dir = _stage2_fixture(tmp_path)
    models = [(f"model_{int(flag)}", _FakeRoleModel(flag)) for flag in modes]
    out = suite.run_stage2_suite(models, [seed_dir], "cpu")
    summaries = out["seed101"]["role_summaries"]
    assert set(summaries) == {label for label, _ in models}
    for text in summaries.values():
        feature_lines = [line for line in text.splitlines() if line.strip().startswith(("age", "ecog"))]
        assert feature_lines
        for line in feature_lines:
            assert "(5/5)" in line
            assert "0.800" in line
            assert "1.600" not in line and "4.000" not in line
        assert "/1)" not in text and "/2)" not in text
