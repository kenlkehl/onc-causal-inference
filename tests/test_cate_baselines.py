"""Tests for the classical CATE baselines (oci/evaluation/cate_baselines.py)."""

from __future__ import annotations

import numpy as np
import pytest

from oci.evaluation.cate_baselines import (
    AIPWConstant,
    ArmMean,
    CausalForest,
    ContextPreprocessor,
    DRLearner,
    RLearner,
    TLearner,
    build_baselines,
    load_baseline_spec,
    predict_cohort,
)
from oci.evaluation.cate_metrics import CohortTruth, cohort_metrics


def _expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def _cohort(n=900, p=6, seed=0, rct=False):
    """Binary-outcome cohort with confounding via x0 and effect modification via x1."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    e = np.full(n, 0.5) if rct else _expit(0.8 * X[:, 0])
    t = rng.binomial(1, e).astype(float)
    base = -0.3 + 0.7 * X[:, 0]
    y0p = _expit(base)
    y1p = _expit(base + 1.2 * X[:, 1])
    y = rng.binomial(1, np.where(t == 1, y1p, y0p)).astype(float)
    return X, t, y, y1p - y0p, e


def _small_learner_params():
    enet = {"cv_folds": 3, "regularization_grid_size": 6, "max_iter": 1000, "tolerance": 1e-3}
    final = {"l1_ratio": [0.5, 1.0], "n_alphas": 10, "cv": 3}
    hgb = {"max_iter": 60, "learning_rate": 0.1, "max_leaf_nodes": 8, "min_samples_leaf": 20}
    return enet, final, hgb


def test_context_preprocessor_uses_context_statistics_only():
    rng = np.random.default_rng(0)
    X_ctx = rng.normal(loc=3.0, scale=2.0, size=(200, 3))
    X_ctx[:20, 1] = np.nan
    pre = ContextPreprocessor().fit(X_ctx)
    Z_ctx = pre.transform(X_ctx)
    assert Z_ctx.shape == (200, 4)  # three columns plus one missingness indicator
    assert np.allclose(Z_ctx[:, [0, 2]].mean(axis=0), 0.0, atol=1e-9)
    shifted = X_ctx + 5.0
    Z_q = pre.transform(shifted)
    # The query is standardized with the context mean, not re-centered on itself.
    assert np.allclose(Z_q[:, 0].mean(), 5.0 / X_ctx[:, 0].std(), atol=1e-9)


def test_context_preprocessor_drops_constant_and_empty_columns():
    X = np.column_stack([np.ones(10), np.full(10, np.nan), np.arange(10.0)])
    pre = ContextPreprocessor().fit(X)
    assert pre.transform(X).shape == (10, 1)


def test_ridge_r_baseline_is_translation_invariant():
    from oci.tabular_pfn.training import _baseline_r_learner

    X, t, y, _, _ = _cohort(n=300, p=5, seed=1)
    Xc, Xq = X[:240], X[240:]
    base = _baseline_r_learner(Xc, t[:240], y[:240], Xq)
    moved = _baseline_r_learner(Xc + 7.0, t[:240], y[:240], Xq + 7.0)
    np.testing.assert_allclose(base, moved, atol=1e-8)


def test_arm_mean_matches_arm_scale_rule():
    t = np.array([0, 0, 0, 1, 1], dtype=float)
    y = np.array([0, 1, 1, 1, 1], dtype=float)
    out = ArmMean().fit(np.zeros((5, 1)), t, y).predict(np.zeros((2, 1)))
    assert out["mu0"][0] == pytest.approx((2 + 0.5) / (3 + 1))
    assert out["mu1"][0] == pytest.approx((2 + 0.5) / (2 + 1))
    assert out["cate"][0] == pytest.approx(out["mu1"][0] - out["mu0"][0])


def test_aipw_constant_recovers_rct_ate():
    X, t, y, tau, _ = _cohort(n=2000, seed=2, rct=True)
    enet, _, _ = _small_learner_params()
    out = AIPWConstant(nuisance_params=enet).fit(X, t, y, seed=0).predict(X[:3])
    assert out["ate_lo"] <= tau.mean() <= out["ate_hi"]
    assert np.allclose(out["cate"], out["ate"])


@pytest.mark.parametrize(
    "factory",
    [
        lambda e, f, h: TLearner(nuisance="enet", nuisance_params=e),
        lambda e, f, h: TLearner(nuisance="hgb", nuisance_params=h),
        lambda e, f, h: RLearner(nuisance_params=e, final_params=f),
        lambda e, f, h: RLearner(nuisance="hgb", final="hgb", nuisance_params=h,
                                 final_params=h),
        lambda e, f, h: DRLearner(nuisance_params=e, final_params=f),
        lambda e, f, h: DRLearner(nuisance="hgb", final="hgb", nuisance_params=h,
                                  final_params=h),
    ],
)
def test_learners_recover_effect_modification(factory):
    X, t, y, tau, e = _cohort(n=1500, seed=3)
    baseline = factory(*_small_learner_params())
    pred = predict_cohort(baseline, X[:1200], t[:1200], y[:1200], X[1200:], cohort_id="c")
    assert pred.cate.shape == (300,)
    assert np.all(np.isfinite(pred.cate))
    metrics = cohort_metrics(pred, CohortTruth(cohort_id="c", true_ite=tau[1200:]))
    assert metrics["spearman"] > 0.3
    if pred.prop is not None:
        assert np.all((pred.prop > 0) & (pred.prop < 1))


def test_causal_forest_baseline_returns_intervals():
    pytest.importorskip("econml")
    X, t, y, tau, _ = _cohort(n=800, seed=4)
    baseline = CausalForest(forest_params={"n_estimators": 100, "min_samples_leaf": 10,
                                           "n_jobs": 1})
    pred = predict_cohort(baseline, X[:600], t[:600], y[:600], X[600:], cohort_id="c")
    assert pred.cate_lo is not None and np.all(pred.cate_lo <= pred.cate_hi)
    assert pred.ate_lo <= pred.ate <= pred.ate_hi


def test_context_validation():
    with pytest.raises(ValueError, match="both treatment arms"):
        ArmMean().fit(np.zeros((3, 1)), np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError, match="binary"):
        ArmMean().fit(np.zeros((3, 1)), np.array([0, 1, 2.0]), np.zeros(3))


def test_bundled_spec_builds_every_baseline():
    spec, digest = load_baseline_spec()
    assert len(digest) == 64
    baselines = build_baselines(spec)
    names = [b.name for b in baselines]
    assert len(names) == len(set(names))
    assert {"arm_mean", "causal_forest", "r_learner_hgb", "dr_learner_enet"} <= set(names)
