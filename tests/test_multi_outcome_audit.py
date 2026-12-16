"""Regression cases for mixed endpoints, clinical covariates and censoring."""

from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from causal_programs.program import record_role_names
from oci.longitudinal import training
from oci.longitudinal.multimodal_predict import _read_inputs
from oci.tabular_pfn.cli import predict_tabular
from oci.tabular_pfn.outcomes import (
    breslow_baseline_curve,
    breslow_cumulative_hazard,
    evaluation_scale,
    merge_role_hint_specs,
)
from oci.tabular_pfn.prior import convert_study_outcome


def test_record_roles_preserve_namespace_missingness_and_null():
    ecog = {"op": "col", "name": "clin.ecog"}
    albumin = {"op": "missing", "name": "clin.albumin"}
    prog = {
        "treatment": ecog,
        "outcome": {"op": "add", "args": [ecog, albumin]},
        "effect": albumin,
    }
    assert record_role_names(prog, is_null_hte=False) == {
        "t": {"clin.ecog"}, "y": {"clin.ecog", "clin.albumin"}, "tau": {"clin.albumin"}
    }
    assert record_role_names(prog, is_null_hte=True)["tau"] == set()
    spec = merge_role_hint_specs(confounder_cols="age,ecog", modifier_cols="albumin")
    assert spec.all_cols == ("age", "ecog", "albumin")


def test_all_censored_study_does_not_acquire_events():
    class EarlyCensor:
        uniform = np.random.default_rng(35).uniform
        draws = iter((0.01, 1.0 - 1e-10))

        def random(self, size=None):
            return 0.9 if size is None else np.full(size, next(self.draws))

    study = dict(t=np.arange(32) % 2, true_y0=np.full(32, 0.4),
                 true_y1=np.full(32, 0.6), true_propensity=np.full(32, 0.5))
    converted = convert_study_outcome(study, "survival", EarlyCensor())
    assert not converted["event"].any()
    assert converted["meta"]["event_rate_realized"] == 0


def test_breslow_late_event_preserved_with_integer_days_and_wide_risk_scores():
    days = torch.tensor([1, 2])
    events = torch.ones(2)
    eta = torch.tensor([20., -20.], dtype=torch.float64)
    h = breslow_cumulative_hazard(days, events, eta)
    assert h.is_floating_point()
    np.testing.assert_allclose(h * eta.exp(), [1., 1.], rtol=1e-9)
    _, curve = breslow_baseline_curve(days, events, eta)
    np.testing.assert_allclose(h, curve)
    with pytest.raises(ValueError, match="finite"):
        breslow_baseline_curve(days, events, [0., np.nan])


@pytest.mark.parametrize("kwargs", [
    {"feature_cols": ["event_indicator"]},
    {"modifier_cols": ["event_time"]},
    {"confounder_cols": ["outcome_indicator"], "outcome_type": "survival"},
    {"confounder_cols": ["patient_id"]},
    {"feature_cols": ["days_to_event"], "time_col": "days_to_event", "outcome_type": "survival"},
])
def test_label_leakage_blocked_even_with_explicit_names(tmp_path, kwargs):
    path = tmp_path / "context.parquet"
    pq.write_table(pa.table({"event_time": [2], "days_to_event": [2], "event_indicator": [1],
                             "outcome_indicator": [0]}), path)
    model = SimpleNamespace(centers=torch.zeros(1), eval=lambda: None, check_outcome_type=lambda kind: None)
    with pytest.raises(ValueError, match="ID/label"):
        predict_tabular(model, path, path, tmp_path / "out.parquet", **kwargs)
    if "feature_cols" in kwargs:
        kwargs["tabular_cols"] = kwargs.pop("feature_cols")
    with pytest.raises(ValueError, match="ID/label"):
        _read_inputs(path, path, False, **kwargs)


def test_missing_hinted_feature_is_reported(tmp_path):
    path = tmp_path / "context.parquet"
    pq.write_table(pa.table({"age": [62]}), path)
    with pytest.raises(ValueError, match="missing tabular column.*ecog"):
        _read_inputs(path, path, False, confounder_cols="ecog")


def test_continuous_monitor_uses_real_values_and_no_clipping(monkeypatch):
    monkeypatch.setattr(training, "patient_summary_vector", lambda r: [r["x"]])
    rows = [dict(x=x, treatment_indicator=t, outcome_indicator=0) for t in range(2) for x in range(8)]
    y = np.array([5. + (1 + r["treatment_indicator"]) * r["x"] for r in rows])
    effect = training._ridge_t_learner_cate(rows, rows[:8], continuous_y=y)
    assert effect[-1] > effect[0] + 2.
    assert evaluation_scale("continuous", y * 100 + 1) == pytest.approx(100 * evaluation_scale("continuous", y))
    assert evaluation_scale("survival", y) == 1.


def test_survival_monitor_does_not_invent_ridge_or_brier():
    z = np.zeros(3)
    rec = dict(outcome_type="survival", pred_ite=z, true_ite=z, arm_err=z,
               arm_mean_err=z, ridge_err=None, prop_err=None)
    out = training._aggregate_eval([rec])
    assert "linear_t_learner_cate_rmse" not in out
    assert "risk_brier" not in out


def test_library_stream_b_retains_active_clinical_confounders():
    from functools import partial

    from oci.tabular_pfn.presets import ROUND01_LIBRARY
    from oci.tabular_pfn.program_prior import load_library, sample_library_program
    from oci.tabular_pfn.prior import ROLE_TO_ID
    from synthetic_data.longitudinal import sample_informative_presence_episode
    from synthetic_data.study_designs import DEFAULT_BANK, load_bank

    design = load_bank(DEFAULT_BANK)["designs"][0]
    _, info = sample_informative_presence_episode(
        design, 21, 2, 40, library=partial(sample_library_program, load_library(ROUND01_LIBRARY)),
        library_prob=1.0, include_extra_tabular=True, role_hint_prob=1.0,
    )
    assert info["mechanism_source"] == "library"
    assert ROLE_TO_ID["confounder"] in info["extra_tabular_roles"]
