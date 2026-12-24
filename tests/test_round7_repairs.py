"""Factual toy regressions for the shared V3.5 repairs."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote


def _estimator(cls=u.UnifiedCausalPipelineV35):
    return cls(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False)


@pytest.mark.parametrize("bounded", [False, True])
def test_flat_reference_contrast_is_independent_of_query_batch(bounded):
    r0, r1 = np.array([0.1, 0.7]), np.array([0.3, 0.9])
    q0, q1 = np.array([0.2, 0.8, 0.1]), np.array([0.8, 0.2, 0.3])

    def predict(i):
        return u.project_midpoint_preserving_arms(
            r0, r1, q0[i], q1[i], 0.4, 0.6, is_bounded=bounded
        )

    batch = predict([0, 1, 2])
    for j in range(3):
        for values, single in zip(batch, predict([j]), strict=True):
            assert values[j] == single[0]
    np.testing.assert_array_equal(batch[2], np.full(3, 0.6 - 0.4))
    np.testing.assert_allclose(batch[1] - batch[0], batch[2], atol=1e-15)


@pytest.mark.parametrize("contrast", [[2.0, -2.0], [4.0, -1.0], [4.0, -0.5]])
def test_saturated_reference_dual_is_symmetric(contrast):
    # Every reference point saturates. An interval of dual shifts calibrates
    # the means, but choosing its left endpoint under both codings changes q.
    d = np.array(contrast)
    r0, r1 = 0.5 - 0.5 * d, 0.5 + 0.5 * d
    q = np.array([0.5, 0.8])
    project = u.project_midpoint_preserving_arms
    f0, f1, tau = project(r0, r1, q, q, 0.5, 0.5, is_bounded=True)
    s0, s1, stau = project(r1, r0, q, q, 0.5, 0.5, is_bounded=True)
    np.testing.assert_allclose([f0, f1, tau], [s1, s0, -stau], atol=1e-12)
    assert tau[0] == pytest.approx(min(0, -1 - d[1]), abs=1e-12)
    p0, p1, _ = project(r0, r1, r0, r1, 0.5, 0.5, is_bounded=True)
    np.testing.assert_allclose([p0.mean(), p1.mean()], 0.5, atol=1e-12)


@pytest.mark.parametrize("project", [u.project_constant_contrast_box_and_moments, u.project_midpoint_preserving_arms])
def test_flat_midpoint_dual_reverses_with_unequal_targets(project):
    # The arm means are compatible with both reference midpoints saturated.
    r, q = np.array([-2.0, 2.0]), np.array([0.0])
    a0, a1, tau = project(r, r, q, q, 0.2, 0.8, is_bounded=True)
    b0, b1, rev = project(r, r, q, q, 0.8, 0.2, is_bounded=True)
    np.testing.assert_array_equal([a0, a1, tau], [b1, b0, -rev])


def _history(text):
    return PatientHistory(notes=(PatientNote(-1.0, "text", text),)) if text else PatientHistory()


def _stub_propensities(monkeypatch, folds, prop, n_q, etas):
    def fold_predictions(**kwargs):
        k = kwargs["fold_k"]
        ev = prop[folds == k]
        eq = np.full(n_q, 0.5)
        v, q = np.zeros_like(ev), np.zeros_like(eq)
        return u._OuterFoldResult(
            e_va=ev, e_q=eq, mu0_va=v, mu1_va=v, mu0_q=q, mu1_q=q,
            cate_experts_va={}, cate_experts_q={}, delta_va=v, delta_q=q,
            deployed_va={alpha: (v, v) for alpha in kwargs["alpha_grid"]},
            deployed_q={alpha: (q, q) for alpha in kwargs["alpha_grid"]},
            cate_weights={}, gamma_eb_in=0.0, t_het_in=0.0, eta_clip_k=float(etas[k]),
        )

    monkeypatch.setattr(u, "_fit_outer_fold_universe", fold_predictions)


@pytest.mark.parametrize("prior_trigger", [False, True])
def test_lexical_warnings_include_both_missing_arms_after_any_trigger(monkeypatch, prior_trigger):
    # Supply fixed nuisance predictions so no propensity-based warning can
    # mask failure of the token-to-query transfer. Parsing and gates are real.
    context = ["amber"] * 72 + ["cobalt"] * 72 + ["routine"] * 144
    queries = ["amber", "cobalt routine", "routine", "no amber", "cobalt amber", "", "unseen"]
    a = np.r_[np.ones(72), np.zeros(72), np.arange(144) % 2].astype(np.int8)
    e = np.repeat([0.91, 0.09, 0.50], [72, 72, 144])
    base = FactualStudy(
        "terms", "continuous", "longitudinal_text_only", a, np.cos(np.arange(len(a))), len(queries),
        histories_ctx=tuple(map(_history, context)), histories_q=tuple(map(_history, queries)),
    )

    def run(study, reverse=False):
        folds = u._swap_symmetric_folds(study.A_ctx, 3, seed=17)
        prop = 1 - e if reverse else e

        _stub_propensities(monkeypatch, folds, prop, study.n_q, [0.01] * 3)
        pred = _estimator().fit_predict(
            study,
            prespecified_strata_ctx=(np.arange(len(a)) < 12) if prior_trigger else None,
        )
        pred.validate(study.n_q, study.outcome_type)
        assert pred.extra["point_estimate_withheld"]
        assert pred.extra["abstention_reason"] == "treatment_positivity_violation"
        return pred.extra

    actual = run(base)
    expected = [False, False, True, True, False, True, True]
    assert actual["query_positivity_supported"] == expected
    assert actual["n_unsupported_queries"] == 3
    cells = actual["observed_support"]["discrete_zero_cells"]
    lexical = [cell for cell in cells if "lexical_idx" in cell]
    assert sorted(cell["missing_arm"] for cell in lexical) == [0, 1]
    assert len(cells) == 2 + int(prior_trigger)

    swapped = run(replace(base, A_ctx=1 - a), reverse=True)
    assert swapped["query_positivity_supported"] == expected
    single = run(replace(base, n_q=1, histories_q=(base.histories_q[1],)))
    assert single["observed_support"] == actual["observed_support"]
    assert single["query_positivity_supported"] == [False]


@pytest.mark.parametrize("m", [1, 2, 3])
@pytest.mark.parametrize("outcome", ["continuous", "binary", "rmst"])
def test_sparse_v35_genuinely_withholds_points_and_intervals(outcome, m):
    a = (np.arange(12) < m).astype(np.int8)
    y = (np.arange(12) % 2).astype(float)
    kw = {}
    if outcome == "rmst":
        # All treated have unknown residual lifetime and all controls reach H.
        y = np.where(a, 20.0, 120.0)
        kw = {"horizon": 100.0, "event_ctx": np.zeros_like(a)}
    study = FactualStudy(
        "sparse", outcome, "tabular_only", a, y, 2, np.zeros((12, 1)), np.zeros((2, 1)), **kw
    )
    pred = _estimator().fit_predict(study)
    pred.validate(2, outcome, horizon=study.rmst_horizon)
    extra = pred.extra
    assert extra["abstained"] and extra.get("point_estimate_withheld")
    assert extra["abstention_reason"] == ("min_arm_lt_2" if m == 1 else "insufficient_arm_support_for_cv")
    assert np.isnan([pred.ate, pred.ate_se, pred.ate_ci_low, pred.ate_ci_high]).all()
    assert np.isnan([pred.mu0, pred.mu1, pred.cate]).all()
    assert extra.get("tmle_score_residual") is None and extra.get("t_crit") is None
    assert extra["cate_gate_evaluated"] is False and not extra["alpha_open"]
    assert extra["propensity_source"] == "marginal_treatment_fraction"
    np.testing.assert_array_equal(pred.propensity_q, np.full(2, m / 12))
    bound = extra["identification_bounds"]["manski_ate_bound"]
    assert extra["manski_ate_bound"] == bound
    if outcome == "continuous":
        assert bound is None
    else:
        rev = _estimator().fit_predict(replace(study, A_ctx=1 - a))
        np.testing.assert_allclose(rev.extra["manski_ate_bound"], -np.asarray(bound)[::-1])
        if outcome == "rmst":
            np.testing.assert_allclose(bound, [20 * m / 12 - 100, 100 * m / 12])
            later = replace(
                study, event_time_ctx=np.where(a, 20.0, 500.0), event_indicator_ctx=1 - a,
                Y_ctx=np.full(len(a), 0.0),
            )
            assert _estimator().fit_predict(later).extra["manski_ate_bound"] == bound

    # The older class retains its documented advisory fallback.
    legacy = _estimator(u.UnifiedCausalPipelineV34).fit_predict(study)
    legacy.validate(2, outcome, horizon=study.rmst_horizon)
    assert legacy.extra["abstained"] and np.isfinite(legacy.ate)


@pytest.mark.parametrize("n_clip", [0, 60, 100])
@pytest.mark.parametrize("reverse", [False, True])
def test_clipped_tail_uses_the_threshold_that_generated_each_prediction(monkeypatch, n_clip, reverse):
    n = 400
    a = (np.arange(n) < 40).astype(np.int8)
    folds = u._swap_symmetric_folds(a, 3, seed=17)
    # These correspond to the pipeline's 10% of training minority prevalence.
    etas = np.array([0.1 * a[folds != k].mean() for k in range(3)])
    e = np.full(n, 0.5)
    rows = np.flatnonzero(a == 0)[:n_clip]
    e[rows] = etas[folds[rows]]
    if not n_clip:
        # Above the actual fold floor but below the mean floor. The old
        # comparison treats all 120 such rows as clipped and withholds.
        rows = (a == 0) & (folds == np.argmin(etas))
        e[rows] = (etas.min() + etas.mean()) / 2
    if reverse:
        a, e = 1 - a, 1 - e
    _stub_propensities(monkeypatch, folds, e, 1, etas)
    study = FactualStudy(
        "clipping", "continuous", "tabular_only", a, np.sin(np.arange(n)), 1,
        np.zeros((n, 1)), np.zeros((1, 1)),
    )
    pred = _estimator().fit_predict(study)
    pred.validate(1, "continuous")
    d = pred.extra
    assert d["n_clipped_low_ctx"] == (0 if reverse else n_clip)
    assert d["n_clipped_high_ctx"] == (n_clip if reverse else 0)
    assert d["unsupported_mass_ctx"] == d["propensity_clip_rate"] == n_clip / n
    np.testing.assert_array_equal(d["eta_clip_by_fold"], etas)
    assert d["abstained"] == d["point_estimate_withheld"] == (n_clip == 100)
    assert d["observed_support"]["positivity_abstention_policy_triggered"] == (n_clip == 100)
