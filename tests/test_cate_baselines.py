"""Tests for the classical CATE baselines (oci/evaluation/cate_baselines.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from oci.evaluation.cate_baselines import (
    FOREST_MAX_SAMPLES,
    PREPROCESSING_VERSION,
    AIPWConstant,
    ArmMean,
    CausalForest,
    ContextPreprocessor,
    DRLearner,
    RLearner,
    TLearner,
    _classifier_factory,
    build_baselines,
    infeasible_splits,
    is_scaled,
    load_baseline_spec,
    predict_cohort,
    predict_forest_family,
    resolve_params,
    split_feasibility,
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
    baseline = CausalForest(forest_params={"n_estimators": 100, "min_samples_leaf": 10})
    pred = predict_cohort(baseline, X[:600], t[:600], y[:600], X[600:], cohort_id="c")
    assert pred.cate_lo is not None and np.all(pred.cate_lo <= pred.cate_hi)
    assert pred.ate_lo <= pred.ate <= pred.ate_hi


def test_causal_forest_baseline_is_bit_reproducible():
    pytest.importorskip("econml")
    X, t, y, _, _ = _cohort(n=700, seed=5)
    params = {"n_estimators": 100, "min_samples_leaf": 10}
    first, second = (predict_cohort(CausalForest(forest_params=params), X[:500], t[:500], y[:500], X[500:],
                                    cohort_id="c") for _ in range(2))
    for key in ("cate", "cate_lo", "cate_hi"):
        assert np.array_equal(getattr(first, key), getattr(second, key))
    assert (first.ate, first.ate_lo, first.ate_hi) == (second.ate, second.ate_lo, second.ate_hi)
    with pytest.raises(ValueError, match="n_jobs is fixed"):
        CausalForest(forest_params={**params, "n_jobs": 4}).fit(X[:500], t[:500], y[:500])


def test_forest_family_equals_separate_fits():
    pytest.importorskip("econml")
    X, t, y, _, _ = _cohort(n=700, seed=6)
    leaves = [{"n_estimators": 100, "min_samples_leaf": 25},
              {"n_estimators": 100, "min_samples_leaf": {"coef": 0.5, "power": 0.5, "min": 3}},
              {"n_estimators": 100, "min_samples_leaf": 10, "max_depth": 6}]
    forests = [CausalForest(forest_params=p, name=f"f{i}") for i, p in enumerate(leaves)]
    family = predict_forest_family(forests, X[:500], t[:500], y[:500], X[500:], cohort_id="c", seed=3)
    for forest, params, got in zip(forests, leaves, family):
        alone = predict_cohort(CausalForest(forest_params=params, name=forest.name), X[:500], t[:500], y[:500],
                               X[500:], cohort_id="c", seed=3)
        assert got.method == alone.method
        for key in ("cate", "cate_lo", "cate_hi", "prop"):
            assert np.array_equal(getattr(got, key), getattr(alone, key)), (forest.name, key)
        assert (got.ate, got.ate_lo, got.ate_hi) == (alone.ate, alone.ate_lo, alone.ate_hi)
    assert not np.array_equal(family[0].cate, family[2].cate)
    with pytest.raises(ValueError, match="may differ only"):
        predict_forest_family([CausalForest(forest_params={"n_estimators": 100}),
                               CausalForest(forest_params={"n_estimators": 200})],
                              X[:500], t[:500], y[:500], X[500:], cohort_id="c")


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


def test_row_scaled_settings_resolve_with_the_rows_of_each_fit():
    leaf = {"coef": 0.5, "power": 0.5, "min": 4, "max": 30}
    assert is_scaled(leaf) and not is_scaled({"coef": 1.0}) and not is_scaled(25)
    assert resolve_params({"min_samples_leaf": leaf, "max_iter": 50}, 100) == {"min_samples_leaf": 5, "max_iter": 50}
    assert resolve_params({"min_samples_leaf": leaf}, 16)["min_samples_leaf"] == 4
    assert resolve_params({"min_samples_leaf": leaf}, 10_000)["min_samples_leaf"] == 30
    assert resolve_params({"min_samples_leaf": {"coef": 0.01, "power": 1.0, "min": 3}}, 5000)["min_samples_leaf"] == 50
    assert _classifier_factory("hgb", {"min_samples_leaf": leaf}, 0)(400).min_samples_leaf == 10
    with pytest.raises(ValueError, match="row-scaled"):
        resolve_params({"min_samples_leaf": {"fraction": 0.1}}, 100)
    with pytest.raises(ValueError, match="row-scaled"):
        build_baselines({"learners": {}, "baselines": [
            {"type": "causal_forest", "name": "cf", "forest_params": {"min_samples_leaf": {"per_row": 0.1}}}]})


def test_fixed_settings_are_unchanged_by_resolution():
    X, t, y, _, _ = _cohort(n=300)
    _, _, hgb = _small_learner_params()
    fixed = TLearner(nuisance="hgb", nuisance_params=hgb).fit(X, t, y, seed=1).predict(X[:40])["cate"]
    same = dict(hgb, min_samples_leaf={"coef": 20.0, "power": 0.0, "min": 1})
    scaled = TLearner(nuisance="hgb", nuisance_params=same).fit(X, t, y, seed=1).predict(X[:40])["cate"]
    assert np.array_equal(fixed, scaled)


# ---------------------------------------------------------------------------
# Missingness indicators independent of value variation; intercept-only fallback


RAW_X = Path(__file__).resolve().parents[1] / "benchmarks" / "prior_rounds" / "baseline_hparams_raw_x.json"


def test_constant_observed_column_keeps_its_missingness_indicator():
    pre = ContextPreprocessor().fit(np.array([[1.0], [np.nan], [1.0], [np.nan]]))
    Z = pre.transform(np.array([[1.0], [np.nan], [1.0], [np.nan]]))
    assert Z.shape == (4, 1) and not pre.intercept_only_
    assert pre.keep_.size == 0 and list(pre.indicator_cols_) == [0]
    np.testing.assert_allclose(Z[:, 0], [-1.0, 1.0, -1.0, 1.0])


def test_indicator_columns_are_original_indices_with_context_statistics():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=8), np.where(np.arange(8) % 2, np.nan, 3.0),
                         np.full(8, np.nan), rng.normal(size=8)])
    X[:3, 3] = np.nan
    pre = ContextPreprocessor().fit(X)
    assert list(pre.keep_) == [0, 3] and list(pre.indicator_cols_) == [1, 3]
    np.testing.assert_allclose(pre.indicator_mean_, [0.5, 3 / 8])
    query = np.array([[0.0, np.nan, 5.0, 1.0], [np.nan, 3.0, np.nan, np.nan]])
    Z = pre.transform(query)
    assert Z.shape == (2, 4)  # two values, then the indicators of columns 1 and 3
    np.testing.assert_allclose(Z[:, 2], (np.array([1.0, 0.0]) - 0.5) / 0.5)
    np.testing.assert_allclose(Z[:, 3], (np.array([0.0, 1.0]) - 3 / 8) / np.sqrt(3 / 8 * 5 / 8))
    assert Z[1, 0] == 0.0  # a missing kept value is imputed with the context mean
    with pytest.raises(ValueError, match="4 columns"):
        pre.transform(query[:, :3])
    assert PREPROCESSING_VERSION == "context_preprocessor_v2"


def test_no_usable_column_gives_one_zero_column():
    for X in (np.ones((6, 3)), np.full((6, 2), np.nan)):
        pre = ContextPreprocessor().fit(X)
        assert pre.intercept_only_
        np.testing.assert_array_equal(pre.transform(X[:4]), np.zeros((4, 1)))


def _missingness_context(n=400, seed=0):
    """One column observed as a constant; its missingness carries the effect (0.0 vs +0.4)."""

    rng = np.random.default_rng(seed)
    x = np.where(rng.random(n) < 0.5, 1.0, np.nan)
    t = (np.arange(n) % 2).astype(float)
    y = rng.binomial(1, 0.3 + 0.4 * np.isnan(x) * t).astype(float)
    return x[:, None], t, y


def test_raw_x_baselines_fit_a_missingness_only_column_and_use_it():
    pytest.importorskip("econml")
    X, t, y = _missingness_context()
    spec, _ = load_baseline_spec(RAW_X)
    query = np.array([[1.0], [np.nan]])
    for baseline in build_baselines(spec):
        cate = baseline.fit(X, t, y, seed=1).predict(query)["cate"]
        assert np.all(np.isfinite(cate)), baseline.name
        if baseline.name != "arm_mean_raw_x":
            assert cate[1] > cate[0], baseline.name  # the indicator reaches every learner
    forests = [b for b in build_baselines(spec) if isinstance(b, CausalForest)]
    family = predict_forest_family(forests, X, t, y, query, cohort_id="c", seed=1)
    alone = predict_cohort(CausalForest(forest_params=dict(spec["learners"]["forest_leaf25"]),
                                        name="causal_forest_raw_x"), X, t, y, query, cohort_id="c", seed=1)
    np.testing.assert_array_equal(family[0].cate, alone.cate)
    assert family[0].cate[1] > family[0].cate[0]


@pytest.mark.parametrize("kind", ["constant", "missing"])
def test_constant_and_empty_contexts_give_finite_constant_predictions(kind):
    pytest.importorskip("econml")
    rng = np.random.default_rng(1)
    n = 200
    X = np.ones((n, 3)) if kind == "constant" else np.full((n, 3), np.nan)
    t = (np.arange(n) % 2).astype(float)
    y = rng.binomial(1, 0.3, n).astype(float)
    spec, _ = load_baseline_spec(RAW_X)
    for baseline in build_baselines(spec):
        out = baseline.fit(X, t, y, seed=0).predict(X[:5])
        assert np.all(np.isfinite(out["cate"])) and np.ptp(out["cate"]) == 0.0, baseline.name
    forests = [b for b in build_baselines(spec) if isinstance(b, CausalForest)]
    (prediction,) = predict_forest_family(forests, X, t, y, X[:5], cohort_id="c")
    assert np.all(np.isfinite(prediction.cate)) and np.ptp(prediction.cate) == 0.0
    assert np.isfinite(prediction.ate)


def test_baseline_suite_identity_records_the_preprocessing_version(tmp_path):
    from oci.evaluation.sealed_methods import BaselineSuite

    spec = {"baselines": [{"type": "arm_mean", "name": "arm_mean"}]}
    featurizer = type("F", (), {"identity": lambda self: {"kind": "test"}})()
    identity = BaselineSuite("suite", featurizer, "s.json", spec, "0" * 64).identity()
    assert identity["format_version"] == 2 and identity["preprocessing"] == PREPROCESSING_VERSION


# ---------------------------------------------------------------------------
# Split feasibility of tree-based stages over context sizes


def test_forest_subsample_share_is_econml_default():
    econml = pytest.importorskip("econml.dml")
    import inspect

    assert inspect.signature(econml.CausalForestDML).parameters["max_samples"].default == FOREST_MAX_SAMPLES


def test_split_feasibility_flags_fixed_leaves_on_small_contexts():
    spec, _ = load_baseline_spec(RAW_X)
    grid = [50, 100, 200, 400, 800, 2000]
    cells = {(c["baseline"], c["stage"], c["n_ctx"]): c for c in split_feasibility(spec, grid)}
    forest = [cells[("causal_forest_raw_x", "forest", n)] for n in grid]
    assert [c["feasible"] for c in forest] == [False, False, False, True, True, True]
    assert forest[2]["rows"] == 45 and forest[2]["required"] == 50  # floor(0.45 * 200) // 2
    for name in ("r_learner_hgb_raw_x", "dr_learner_hgb_raw_x"):
        assert [cells[(name, "final", n)]["feasible"] for n in grid] == [False, False, False, True, True, True]
    assert "causal_forest_raw_x:forest:n200" in infeasible_splits(spec, grid)
    # Row-scaled leaves resolve per context size and can be feasible on the whole grid.
    spec["learners"]["forest_leaf25"]["min_samples_leaf"] = {"coef": 0.1, "power": 1.0, "min": 2, "max": 25}
    spec["learners"]["hgb_final_stumps"]["min_samples_leaf"] = {"coef": 0.2, "power": 1.0, "min": 2, "max": 100}
    spec["learners"]["hgb_classifier"]["min_samples_leaf"] = {"coef": 0.1, "power": 1.0, "min": 2, "max": 20}
    spec["learners"]["hgb_classifier_depth2"]["min_samples_leaf"] = {"coef": 0.1, "power": 1.0, "min": 2, "max": 40}
    assert infeasible_splits(spec, grid) == []


def test_crossover_fixture_splits_only_with_a_feasible_leaf_size():
    """Group effects +0.6 (x = 0) and -0.6 (x = 1): the configured leaf cannot split at 200 rows."""

    pytest.importorskip("econml")
    x = np.repeat([0, 1], 100)
    t = np.arange(200) % 2
    y = x ^ t
    y[::5] ^= 1
    X, query = x[:, None].astype(float), np.array([[0.0], [1.0]])
    spec, _ = load_baseline_spec(RAW_X)
    forest_only = {"learners": spec["learners"],
                   "baselines": [b for b in spec["baselines"] if b["type"] == "causal_forest"]}
    (forest,) = build_baselines(forest_only)
    assert infeasible_splits(forest_only, [200]) == ["causal_forest_raw_x:forest:n200"]
    flat = forest.fit(X, t.astype(float), y.astype(float), seed=1).predict(query)["cate"]
    assert flat[0] == flat[1]  # every tree is a single leaf
    spec["learners"]["forest_leaf25"]["min_samples_leaf"] = {"coef": 0.1, "power": 1.0, "min": 2, "max": 25}
    assert infeasible_splits(forest_only, [50, 100, 200]) == []
    (forest,) = build_baselines(forest_only)
    cate = forest.fit(X, t.astype(float), y.astype(float), seed=1).predict(query)["cate"]
    assert cate[0] > 0.1 > -0.1 > cate[1]
