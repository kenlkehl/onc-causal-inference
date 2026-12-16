"""Paired experiments, comparators and endpoint summaries for the curve pilot."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from oci.tabular_pfn.survival_curve import ENDS, LANDMARKS, N_INPUTS, CurveHead
from scripts.evaluate_survival_curves import comparators, score_panel
from scripts.summarize_survival_curves import _coherence, compare_effects, paired_rmse
from scripts.survival_curve_challenges import cases


def test_same_prefix_opposite_tails():
    benefit, full_benefit, harm, full_harm, *examples = list(cases("timing", 0))
    for key in ("x", "query", "days", "event", "treatment"):
        np.testing.assert_array_equal(getattr(benefit.data, key), getattr(harm.data, key))
    assert not np.array_equal(full_benefit.data.days, full_harm.data.days)
    j = ENDS.index(730)
    assert np.allclose(benefit.means[:, :, : j + 1], harm.means[:, :, : j + 1])
    assert benefit.means[1, 1, -1] - benefit.means[1, 0, -1] > 98
    assert harm.means[1, 1, -1] - harm.means[1, 0, -1] < -105
    for e in examples[:4]:
        t = e.means[1, 1] - e.means[1, 0]
        assert t[ENDS.index(180)] == pytest.approx(-10.184, abs=0.001)
        assert abs(t[ENDS.index(365)]) < 1.0e-7
        assert t[j] == pytest.approx(64.330, abs=0.001)
        assert e.survival[1, 1, ENDS.index(365)] - e.survival[1, 0, ENDS.index(365)] > 0.10


def test_structural_controls_and_dropout():
    selected = [c for c in cases("risk_groups", 4) if c.meta["pattern"] == "delayed_interaction"]
    assert len(selected) == 4
    complete = selected[0]
    h = ENDS.index(365)
    tau = complete.means[:, 1, h] - complete.means[:, 0, h]
    np.testing.assert_allclose(tau, [0.0, 39.90193459])
    for case in selected[1:]:
        np.testing.assert_array_equal(case.data.x, complete.data.x)
        np.testing.assert_array_equal(case.data.treatment, complete.data.treatment)
        np.testing.assert_array_equal(case.means, complete.means)
        assert (case.data.days <= complete.data.days).all()
    with pytest.raises(ValueError):
        list(cases("final", 0))


def test_adjusted_comparison_matches_mean_when_complete():
    c = next(cases("risk_groups", 1)).data
    overall, subgroups = comparators(c, 365, library=False)
    for a in (0, 1):
        arm = c.treatment == a
        np.testing.assert_allclose(overall[:, a], c.days[arm].mean())
        for i in (0, 1):
            assert subgroups[i, a] == pytest.approx(c.days[arm & (c.x[:, 0] == i)].mean())
    # When follow-up is completely censored, the KM benchmark carries
    # survival forward at one in each group.
    flat = replace(c, event=np.zeros_like(c.event))
    for val in comparators(flat, 365, library=True):
        np.testing.assert_allclose(val, 365.0)


def test_score_excludes_all_query_labels():
    features = np.random.default_rng(109).normal(size=(2, 4, 2, len(ENDS), N_INPUTS)).astype("f")
    heads = {"curve": CurveHead(width=8).eval(), "risk_sets": CurveHead(width=8).eval()}
    a = score_panel(heads, {"features": features})
    altered = features.copy()
    altered[..., -3:] = 0
    b = score_panel(heads, {"features": altered})
    np.testing.assert_array_equal(a["m_risk_sets"], b["m_risk_sets"])
    assert not np.array_equal(a["m_curve"], b["m_curve"])
    factual = np.tile(np.array([1, 47.0, 1.0]), (2, 4, 1))
    c = score_panel(
        heads, {"features": features, "factual": factual, "m_truth": np.zeros_like(a["m_curve"])}
    )
    np.testing.assert_array_equal(a["m_curve"], c["m_curve"])
    assert np.isfinite(c["nll_curve"]).all()
    assert "nll_curve" not in a


def test_metrics_keep_the_study_and_centered_errors_separate():
    truth = np.array([[[0.0, 1.0], [0.0, 3.0]], [[1.0, 2.0], [0.0, 1.0]]])
    scaled = truth.copy()
    scaled[0, :, 1] = [1.5, 2.5]
    out = compare_effects(scaled, truth, 365)
    assert out["within_r"] == pytest.approx(1.0)
    assert out["within_slope"] == pytest.approx(2.0)
    assert out["ate_rmse_days"] == 0.0
    assert out["centered_skill"] == pytest.approx(0.75)
    assert out["n_varying"] == 1 and out["n_flat"] == 0
    flat = scaled.copy()
    flat[0, :, 1] = 2.0
    out = compare_effects(flat, truth, 365)
    assert out["n_flat"] == 1 and out["within_r"] == 0.0
    assert out["centered_skill"] == 0.0 and out["within_slope"] is None
    # Paired resampling of a homogeneous error shift must have zero width.
    assert paired_rmse(np.full((4, 2), 2.0), np.full((4, 2), 3.0)) == [-1.0, -1.0, -1.0]


def test_null_studies_report_spurious_variation_but_do_not_control_slope():
    truth = np.zeros((2, 8, 2))
    truth[0, :, 1] = np.arange(8)
    truth[1, :, 1] = 1.e-7 * np.arange(8)
    pred = truth * .5
    pred[1, :, 1] = 50 * np.arange(8)
    metrics = compare_effects(pred, truth, 1.)
    assert metrics["n_varying"] == 1
    assert metrics["centered_skill"] == pytest.approx(.75)
    assert metrics["within_slope"] == pytest.approx(2.)
    assert metrics["constant_truth_false_sd"] > 100
    assert compare_effects(pred[1:], truth[1:], 1.)["centered_skill"] is None
    assert paired_rmse(pred[:1], truth[:1]) is None


def test_violation_checks_cover_decreased_rmst_and_increasing_slope():
    m = np.broadcast_to(np.asarray(ENDS, dtype=float) * 0.5, (1, 2, 2, len(ENDS))).copy()
    assert _coherence(m) == 0.0
    m[0, 0, 1, ENDS.index(LANDMARKS[-1])] = 0.0
    assert _coherence(m) == 0.5
    m[0, 1, 0, ENDS.index(LANDMARKS[1])] += 5.0
    assert _coherence(m) == 1.0
