"""Artificial context tables for the optional V3.5 RMST sensitivity range."""

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as v3


def _withhold(cls, x, *, reverse=False, horizon=10.0):
    a = np.repeat([0, 1, 0, 1], 20)
    study = v3.FactualStudy(
        "toy",
        "rmst",
        "tabular_only",
        1 - a if reverse else a,
        np.where(a, 0.5 * horizon, horizon),
        n_q=2,
        X_manual_ctx=np.repeat([0.0, x, 1.0, 1.0], 20)[:, None],
        X_manual_q=np.array([[0.0], [1.0]]),
        event_indicator_ctx=np.zeros_like(a),
        rmst_horizon=horizon,
    )
    estimator = cls(use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1)
    p = estimator.fit_predict(study)
    p.validate(study.n_q, "rmst", horizon=horizon)
    assert p.extra["abstention_reason"] == "insufficient_followup_support"
    assert p.extra["point_estimate_withheld"]
    return p.extra["identification_bounds"]


@pytest.mark.parametrize("x", [1e-7, np.nan, 1e-4])
@pytest.mark.parametrize("reverse", [False, True])
def test_v35_distinguishes_missing_and_close_levels(x, reverse):
    horizon = 100.0 if reverse else 10.0
    b = _withhold(v3.UnifiedCausalPipelineV35, x, reverse=reverse, horizon=horizon)
    assert b["method"] == "exact_cell_standardized_rmst_sensitivity"
    assert b["n_strata"] == 3
    assert not b["certified_assumption_free"]
    # One half has both arms. Each remaining quarter lacks one arm.
    expected = np.array([-0.625, 0.25])
    empirical = np.array([-0.75, 0.5])
    if reverse:
        expected, empirical = -expected[::-1], -empirical[::-1]
    np.testing.assert_allclose(b["exact_cell_standardized_sensitivity_bound"], horizon * expected)
    np.testing.assert_allclose(b["manski_ate_bound"], horizon * empirical)


@pytest.mark.parametrize("x", [1e-7, np.nan])
def test_v34_retains_legacy_sensitivity_cells(x):
    b = _withhold(v3.UnifiedCausalPipelineV34, x)
    assert b["n_strata"] == 2
    assert b["exact_cell_standardized_sensitivity_bound"] == [-5.0, 0.0]
    assert b["manski_ate_bound"] == [-7.5, 5.0]


def _screen(x, *, withdrawn=True, exact=True):
    a = np.arange(len(x)) % 2
    return v3._check_conditional_rmst_support_and_bounds(
        x, a, np.where((a == 1) & withdrawn, 0.5, 1.0), np.zeros_like(a),
        horizon=10.0, Z_q=x[:2], v35_enhanced=exact,
    )


@pytest.mark.parametrize("last", [1e-7, np.nan])
def test_v35_fifth_level_disables_sensitivity_only(last):
    x = np.repeat([0.0, 1.0, 2.0, 3.0, last], 16)[:, None]
    old, new = _screen(x, exact=False), _screen(x)
    old_bounds, new_bounds = old.pop("identification_bounds"), new.pop("identification_bounds")
    assert old == new
    assert new_bounds["manski_ate_bound"] == old_bounds["manski_ate_bound"] == [-7.5, 5.0]
    assert old_bounds["n_strata"] == 4
    assert new_bounds["standardized_bounds_withheld_reason"] == "no_exact_discrete_design_cells"
    assert new_bounds["exact_cell_standardized_sensitivity_bound"] is None
    assert _screen(x, withdrawn=False) == _screen(x, withdrawn=False, exact=False)


def test_v35_treats_missingness_as_variation_even_with_one_observed_value():
    x = np.tile([0.0, np.nan], 40)[:, None]
    b = _screen(x)["identification_bounds"]
    assert b["n_strata"] == 2
    assert b["exact_cell_standardized_sensitivity_bound"] == [-7.5, 5.0]
    x[:] = np.nan
    assert _screen(x)["identification_bounds"]["method"] == "marginal_rmst_sensitivity"


def test_exact_cells_keep_existing_limits_and_distinguish_large_integer_levels():
    z = (np.arange(65)[:, None] >> np.arange(7)) % 2
    assert v3._rmst_sensitivity_cells(z, 65) is None
    ids = v3._rmst_sensitivity_cells(z[:64], 64)
    np.testing.assert_array_equal(ids, np.arange(64))
    wide = np.tile(z[:, :1], (1, 13))
    assert v3._rmst_sensitivity_cells(wide, 65) is None
    ok = np.column_stack([wide[:, :12], np.ones((65, 8))])
    np.testing.assert_array_equal(v3._rmst_sensitivity_cells(ok, 65), z[:, 0])
    x = np.array([2**53, 2**53 + 1, 2**53], dtype=np.int64)[:, None]
    np.testing.assert_array_equal(v3._rmst_sensitivity_cells(x, 3), [0, 1, 0])
