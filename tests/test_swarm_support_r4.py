"""Focused support diagnostics and fold-isolation regressions."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import poisson

from oci.swarm_pipeline import round3_components as r3
from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import FactualStudy


def test_censor_curve_agrees_with_bounds_at_ties_and_time_zero():
    # Failures happen before withdrawals at the same time. At zero, two of
    # the four patients who survive withdraw. At .55 the last survivor leaves.
    t = np.array([0.0, 0.0, 0.0, 0.55, 0.55])
    ev = np.array([1, 0, 0, 1, 0])
    lo, hi, g_end, _ = u._compute_sharp_rmst_bounds(t, ev, horizon=100.0)
    assert (lo, hi) == pytest.approx((44.0, 62.0))
    assert r3.km_censor_survival_at(t, ev, 0.0) == pytest.approx(0.5)
    assert r3.km_censor_survival_at(t, ev, 0.55) == g_end == 0.0
    assert r3.effective_supported_horizon(
        t, ev, horizon=100.0, g_thr=0.4
    ) == pytest.approx(55.0)


def test_wall_with_tied_deaths_and_censoring_is_detected():
    # All event-free patients lose follow-up at the beginning of a wall window.
    t = np.full(48, 0.55)
    ev = np.repeat([0, 1], 24)
    wall = r3.eval_g3_weibull4_wall_gate(
        t,
        ev,
        np.ones(96),
        np.zeros(96),
        pop_weight=0.3,
        horizon=100.0,
        m_tot=288,
        m_b1=240,
        m_b2_lrt=528,
        m_b2_comp=288,
        compute_sharp_fn=lambda t, ev, h: u._compute_sharp_rmst_bounds(
            t, ev, horizon=h
        ),
        compute_manski_fn=lambda t, ev, h: u._compute_manski_rmst_bounds_stratum(
            t, ev, horizon=h
        ),
    )
    assert wall["hit"]
    assert wall["g_tc"] == wall["g_h"] == 0.0
    assert wall["t_supported_eff"] == pytest.approx(55.0)


@pytest.mark.parametrize("n_reach", [0, 1, 4])
def test_marginal_followup_exhaustion_limits_reported_horizon(n_reach):
    a = np.repeat([0, 1], 20)
    t = np.ones(len(a))
    t[20 + n_reach :] = 0.55
    for arm in (0, 1):
        d = u._check_conditional_rmst_support_and_bounds(
            None,
            a if arm else 1 - a,
            t,
            np.zeros_like(a),
            horizon=100.0,
        )
        assert d["marginal_failed"] and not d["conditional_failed"]
        assert d["max_supported_horizon_by_arm"][f"arm{arm}"] == pytest.approx(55.0)
        assert d["max_supported_horizon_by_arm"][f"arm{1 - arm}"] == 100.0


def test_unseen_query_strata_are_flagged_without_changing_context_estimates():
    a = np.tile([0, 1], 36).astype(np.int8)
    x = np.zeros((len(a), 1))
    ps = np.full(len(a), "seen")
    ps[0] = "one"
    q = np.array(["seen", "new", "one", "new"])
    support = u._check_conditional_rmst_support_and_bounds(
        None,
        a,
        np.ones(len(a)),
        np.zeros_like(a),
        horizon=100.0,
        prespecified_strata=ps,
        prespecified_strata_q=q,
    )
    assert not support["support_failed"]
    assert support["followup_unsupported_query_mask"] == [False, True, True, True]
    study = FactualStudy(
        "query_labels",
        "continuous",
        "tabular_only",
        a,
        np.arange(len(a)) % 7,
        len(q),
        x,
        x[: len(q)],
    )
    estimator = u.UnifiedCausalPipelineV35(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_text=False,
        use_neural_numeric=False,
    )
    kwargs = {
        "prespecified_strata_ctx": ps,
        "prespecified_empty_arm_policy": "warn_only",
    }
    pred = estimator.fit_predict(study, prespecified_strata_q=q, **kwargs)
    ref = estimator.fit_predict(
        study, prespecified_strata_q=np.full(len(q), "seen"), **kwargs
    )
    assert pred.extra["query_positivity_supported"] == [True, False, False, False]
    assert ref.extra["query_positivity_supported"] == [True] * len(q)
    assert pred.ate == ref.ate and not pred.extra["abstained"]
    np.testing.assert_array_equal(pred.cate, ref.cate)


@pytest.mark.parametrize(("count", "mean"), [(1, 1e-13), (2, 2.0), (1, 2.0)])
def test_poisson_tail_reports_actual_probability(count, mean):
    assert r3._poisson_upper_tail_p(count, mean) == pytest.approx(
        poisson.sf(count - 1, mean), rel=1e-14, abs=0.0
    )


def test_inner_riesz_clipping_excludes_validation_treatment(monkeypatch):
    # Fold 0 changes the full-training clipping threshold, but its training
    # complement stays at 12 treated and 48 control subjects throughout.
    idx = np.arange(90)
    folds = idx % 3
    marker = (idx < 18).astype(float)
    b = u._BlockBundle({"manual": marker[:, None]}, {"manual": ["marker"]}, ("manual",))
    base_fit = u.fit_calibrated_riesz_sl_arm
    captured = []

    class StopAfterCalibration(Exception):
        pass

    def capture(*args, **kwargs):
        _, alpha, _, _ = base_fit(*args, **kwargs)
        captured.append((args[2][folds == 0], alpha[folds == 0], kwargs["eta_clip"]))
        raise StopAfterCalibration

    monkeypatch.setattr(u, "fit_calibrated_riesz_sl_arm", capture)
    for treatment in (0, 1):
        a = marker.astype(np.int8)
        a[folds == 0] = treatment
        with pytest.raises(StopAfterCalibration):
            u._fit_outer_fold_universe(
                fold_k=0,
                bf_tr=b,
                bf_va=b.slice_rows(idx[:2]),
                bf_q=b.slice_rows(idx[:2]),
                A_tr_int=a,
                Y_tr_raw=idx % 7.0,
                t_tr_norm=None,
                ev_tr=None,
                outcome_type="continuous",
                mode="full",
                alpha_grid=(0.0, 1.0),
                rmst_n_bins=10,
                cf_trees=1,
                seed=1,
                v33_deep=True,
                v34_hardened=True,
                v35_enhanced=True,
                in_folds_override=folds,
            )
    (e0, alpha0, eta0), (e1, alpha1, eta1) = captured
    assert eta0 != eta1
    np.testing.assert_array_equal(e0, e1)
    np.testing.assert_array_equal(alpha0, alpha1)
