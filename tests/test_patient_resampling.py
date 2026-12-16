"""Regression checks for the December patient-interval review."""

from dataclasses import asdict
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from oci.longitudinal.note_numbers import apply_context_robust_scaling
from oci.tabular_pfn import intervals as iv
from oci.tabular_pfn.cli import predict_tabular
from oci.tabular_pfn.model import (
    SparseTabularCausalPFN,
    TabularModelConfig,
    _fit_ard_loo_cv_ridge,
    _PatientGroups,
)
from oci.tabular_pfn.preprocessing import TabularPreprocessor
from tests.test_multi_outcome_and_hints import _small_multi_cfg


@pytest.mark.parametrize("d", [3, 12])
def test_whole_patient_deletion_matches_brute_force(d):
    gen = torch.Generator().manual_seed(92017)
    design = torch.randn(8, d, dtype=torch.float64, generator=gen)
    design[:, 0] = 1.0
    # Two different patients can legitimately have the same covariates.
    design[2] = design[1]
    response = torch.randn(8, generator=gen, dtype=torch.float64)
    ids = np.array([7, 1, 4, 1, 3, 1, 3, 4, 0, 6, 2])
    a, y = design[ids], response[ids]
    groups = _PatientGroups.from_rows(ids, len(ids), a.device)
    grid = torch.tensor([0.5, 4.0, 25.0, 500.0], dtype=a.dtype)
    fit, pred = _fit_ard_loo_cv_ridge(
        a, y, grid, 3.0, loo_mode="exact", patient_groups=groups
    )
    per_penalty, full = [], []
    for lam in grid:
        eye = torch.eye(d, dtype=a.dtype) * lam
        eye[0, 0] = 1e-4

        def refit(mask):
            return torch.linalg.solve(a[mask].T @ a[mask] + eye, a[mask].T @ y[mask])

        per_penalty.append(
            torch.stack([a[i] @ refit(ids != j) for i, j in enumerate(ids)])
        )
        full.append(refit(np.ones(len(ids), bool)))
    per_penalty = torch.stack(per_penalty)
    mse = ((y[None, :] - per_penalty) ** 2).mean(1)
    alpha = (-3 * (mse - mse.min()) / mse.std(unbiased=False)).softmax(0)
    torch.testing.assert_close(fit.alpha, alpha)
    torch.testing.assert_close(fit.weights, alpha @ torch.stack(full))
    torch.testing.assert_close(pred, alpha @ per_penalty)
    assert _PatientGroups.from_rows(np.arange(8), 8, a.device) is None


def test_grouped_penalty_does_not_reward_predicting_duplicate_white_noise():
    # Compare the direction over matched independent draws. The expected
    # optimal regularization can differ when effective sample size changes.
    grid = torch.tensor([1.0, 10.0, 100.0, 400.0, 2000.0, 10000.0, 100000.0])
    estimates = []
    for k in range(5):
        gen = torch.Generator().manual_seed(6481 + k)
        a = torch.randn(400, 300, generator=gen)
        a[:, 0] = 1
        y = torch.randn(400, generator=gen)
        idx = torch.randint(len(a), (len(a),), generator=gen)
        groups = _PatientGroups.from_rows(idx.numpy(), len(a), "cpu")
        penalties = []
        for x, z, patients in (
            (a, y, None),
            (a[idx], y[idx], None),
            (a[idx], y[idx], groups),
        ):
            fit, _ = _fit_ard_loo_cv_ridge(
                x,
                z,
                grid,
                3.0,
                loo_mode="exact",
                max_leverage=0.98,
                patient_groups=patients,
            )
            penalties.append(float(fit.alpha @ grid))
        estimates.append(penalties)
    base, duplicated, corrected = np.median(estimates, axis=0)
    assert min(base, corrected) > 10 * duplicated
    assert 0.5 < corrected / base < 2.0


def test_skewed_draws_single_and_multiple_landmark_nesting():
    cfg = iv.BootstrapCI(400, simultaneous=True)
    skew = np.tile(np.r_[np.linspace(0, 0.1, 95), [-1.0] * 5], 4)
    for cols in (1, 3):
        draws = np.stack([np.roll(skew, j * 13) for j in range(cols)], axis=1)[
            :, None, :
        ]
        out = iv._limits(
            draws, np.zeros((1, cols)), np.ones(cols, bool), -1.0, 1.0, cfg
        )
        assert (out["band_lower"] <= out["ci_lower"]).all()
        assert (out["band_upper"] >= out["ci_upper"]).all()
        if cols == 1:
            for side in ("lower", "upper"):
                np.testing.assert_allclose(out["band_" + side], out["ci_" + side])


def test_unsupported_horizon_skips_draws_and_validates_metadata():
    cfg = iv.BootstrapCI(400)
    k = dict(
        treatment=np.array([0, 1, 1, 0]),
        point=np.array([[10.0, 20.0]]),
        predict=lambda x: pytest.fail("should not call model"),
        ci=cfg,
        outcome="rmst",
        days=[90.0],
        at_risk=np.zeros((2, 1)),
    )
    result = iv.paired_intervals(**k)
    assert np.isnan(result["rmst_difference_days_ci_upper"]).all()
    assert not result["ci_degenerate"].any()
    for fail in ({"at_risk": [[1.5], [0]]}, {"fold": -1}, {"fold": 1.5}):
        with pytest.raises(ValueError):
            iv.paired_intervals(**{**k, **fail})


def test_disabled_checkpoint_endpoints_and_legacy_aliases():
    m = SparseTabularCausalPFN(_small_multi_cfg(enable_rmst=True))
    saved = dict(model=asdict(m.cfg), weights=m.state_dict())
    for p, disabled in (
        (
            {"continuous_outcome_prob": 0, "survival_outcome_prob": 0},
            ["continuous", "survival", "tte", "cox", "rmst"],
        ),
        (
            {"continuous_outcome_prob": 1.0, "survival_outcome_prob": 0},
            ["binary", "rmst"],
        ),
        ({"survival_outcome_prob": 0.5}, ["rmst"]),
        (
            {"survival_outcome_prob": 0.5, "survival_estimand": "rmst"},
            ["cox", "time-to-event"],
        ),
    ):
        head = SparseTabularCausalPFN.from_checkpoint(dict(saved, prior=p), "cpu")
        for key in disabled:
            with pytest.raises(ValueError):
                head.check_outcome_type(key)
    with pytest.raises(ValueError, match="rmst_full_support"):
        TabularModelConfig(rmst_full_support=True)


def test_preflight_ids_support_no_fold_leakage_and_constant_small_draws(tmp_path):
    m = SparseTabularCausalPFN(_small_multi_cfg(enable_rmst=True)).eval()
    with pytest.warns(UserWarning, match="tail"):
        cfg = iv.BootstrapCI(8, seed=78)
    c, q = tmp_path / "c.parquet", tmp_path / "q.parquet"
    ctx = pa.table(
        dict(
            patient_id=[101, 102, 103, 104, 105],
            treatment_indicator=[0, 1, 0, 1, 0],
            outcome_indicator=[1, 1, 0, 0, 1],
            event_time=[364.99999, 365.0, 50.0, 10.0, 100.0],
            event_indicator=[0, 0, 1, 1, 1],
            x=[1.0, 0.0, 0.0, 0.0, 0.0],
        )
    )
    pq.write_table(ctx, c)
    with patch.object(m, "condition", side_effect=AssertionError("premature scoring")):
        with pytest.raises(ValueError, match="two context"):
            predict_tabular(m, c, None, tmp_path / "folds", cv_folds=5, ci=cfg)
        for query in (
            pa.table({"x": [0]}),
            pa.table({"patient_id": [101.0], "x": [0]}),
        ):
            pq.write_table(query, q)
            with pytest.raises(ValueError, match="patient ID|disjoint"):
                predict_tabular(m, c, q, tmp_path / "fail", ci=cfg)
        with pytest.raises(ValueError, match="interval column"):
            predict_tabular(m, c, q, tmp_path / "fail", id_col="risk_control")
        with pytest.raises(ValueError, match="--time-col"):
            predict_tabular(m, c, q, tmp_path / "fail", event_col="anything")
    pq.write_table(pa.table({"patient_id": [106], "x": [0.0]}), q)
    predict_tabular(
        m, c, q, tmp_path / "ok", outcome_type="rmst", horizon_days=365.0, ci=cfg
    )
    out = pq.read_table(tmp_path / "ok")
    assert out["ci_at_risk_control"].to_pylist() == [0]
    assert out["ci_at_risk_treated"].to_pylist() == [1]
    assert out["rmst_difference_days_ci_lower"].null_count == 1


def test_resampled_distinct_support_and_stable_coding():
    original = pa.table({"grade": ["A"] * 6 + ["B"] * 5})
    base = TabularPreprocessor(drop_reference_level=True)
    base.fit(original, ["grade"])
    assert base.feature_names == ["grade==B"]
    for rows, expected in (
        ([0, 1, 2, 6, 7, 8, 9, 10, 7, 8, 8], ["grade==B"]),
        ([0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6], []),
    ):
        pp = TabularPreprocessor(
            drop_reference_level=True,
            reference_levels=base.reference_levels,
            bootstrap_rows=np.array(rows),
        )
        pp.fit(original.take(rows), ["grade"], allow_empty=True)
        assert pp.feature_names == expected
    x, q = apply_context_robust_scaling(
        torch.tensor([[4.0], [4.0], [float("nan")]]),
        torch.tensor([[2.0]]),
        bootstrap_rows=np.array([0, 0, 1]),
    )
    assert x.isnan().all() and q.isnan().all()
