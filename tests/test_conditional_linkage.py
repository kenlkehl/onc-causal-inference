"""Verify covariance signs, learned moment bounds and held-out feature isolation."""

from itertools import product

import numpy as np
import pytest
from scipy.optimize import minimize

from oci.representation_lab import conditional_linkage as learner
from oci.representation_lab import linked_calibration as base


def test_correction_matches_enumerated_factual_risks():
    rng = np.random.default_rng(47)
    n = 21
    prob = rng.dirichlet([1.8, 0.3, 1.4], size=(n, 4))
    u = prob[:, :, 2] - prob[:, :, 0]
    v = 1.0 - prob[:, :, 1]
    terms = ((0, 1, 3), (1, 3), (0,), (3,), (2,), (1, 2, 3))
    reg = base.Regression(
        terms,
        rng.uniform(-0.3, 0.3, 6),
        np.r_[0.49, rng.uniform(-0.042, 0.042, 6)],
        np.vstack([[0.36, 0.54], rng.uniform(-0.04, 0.04, (6, 2))]),
    )
    states = np.array(list(product((-1.0, 0.0, 1.0), repeat=4)))
    e, m = reg.predict(states)
    mean, selection = learner.conditional(reg, u, v)
    for i in range(n):
        w = np.array([prob[i, np.arange(4), s.astype(int) + 1].prod() for s in states])
        true = w @ m
        actual = np.array(
            [
                np.average(m[:, 0], weights=w * (1.0 - e)),
                np.average(m[:, 1], weights=w * e),
            ]
        )
        np.testing.assert_allclose(mean[i], true, atol=1.0e-12)
        np.testing.assert_allclose(selection[i], actual - true, atol=1.0e-12)
    # A deterministically assigned measurement contributes no omitted variance.
    _, certain = learner.conditional(reg, states, states**2)
    np.testing.assert_equal(certain, np.zeros_like(certain))


def test_realizable_and_independent_moments():
    r = np.random.default_rng(234)
    x = r.uniform(-1, 1, (535, 8))
    w = r.integers(-1, 2, size=x.shape).astype(float)
    new = r.uniform(-1, 1, (210, 8))
    new[:4] = 0
    m, q = learner.moments(x, w, new)
    assert ((np.abs(m) <= q) & (q <= 1)).all()
    for u, v in zip((m, q), learner.moments(x, w, new[:9]), strict=True):
        np.testing.assert_array_equal(u[:9], v)
    with pytest.raises(ValueError):
        learner.moments(x, w[:, :-1], new)


@pytest.mark.parametrize("repeat", [True, False])
def test_weights_minimize_over_simplex(repeat):
    r = np.random.default_rng(702)
    for _ in range(20):
        z = r.normal(size=(200, 3))
        if repeat:
            z[:, 2] = z[:, 0]
        y = z @ r.uniform(-0.5, 1.5, 3) + r.normal(size=200)
        b = learner.simplex(z, y)
        assert b.min() >= 0 and b.sum() <= 1.0 + 1.0e-10

        def objective(v, z=z, y=y):
            return np.var(y - z @ v)

        best = minimize(
            objective,
            np.full(3, 0.1),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 3,
            constraints={"type": "ineq", "fun": lambda v: 1.0 - v.sum()},
            tol=1.0e-11,
        )
        assert objective(b) <= best.fun + 1.0e-8


def test_signal_tracks_linkage():
    r = np.random.default_rng(332)
    proxy = r.normal(size=(128, 2))
    truth = r.normal(size=(128, 2))
    rows = r.permutation(128)
    given = []
    for group in rows.reshape(4, 32):
        values = learner.signal(proxy, truth[group], group)
        np.testing.assert_allclose(
            values.mean(0), base.correction(proxy, truth[group], group)
        )
        given.append(values)
    np.testing.assert_allclose(np.mean(given, 0), truth, atol=1.0e-14)


def test_unchanged_earlier_methods_and_isolated_forecasts():
    r = np.random.default_rng(456)
    n = 3072
    w = r.choice([-1.0, 1.0], size=(n, 6))
    x = w * r.uniform(0.05, 0.95, size=w.shape)
    a = r.binomial(1, 0.45 + 0.30 * w[:, 1] * w[:, 3]).astype(float)
    y = r.binomial(
        1, 0.46 + 0.23 * w[:, 1] * w[:, 3] + (a - 0.5) * 0.25 * w[:, 2]
    ).astype(float)
    q = r.uniform(-1.0, 1.0, (23, 6))
    split = base.folds(n, 26)
    sample = base.draw(w, split, 4)
    note = base.fit(x, a, y, q, split)
    rich = base.fit(x, a, y, q, split, sample=sample)
    old = base.compare(note, rich, sample)
    output, weights = learner.estimate(x, a, y, q, split, sample)
    small, w2 = learner.estimate(x, a, y, q[:2], split, sample)
    np.testing.assert_allclose(weights, w2)
    assert list(output) == list(learner.METHODS)
    for k, v in output.items():
        assert (
            v.predictions.shape == (23, 2)
            and ((v.predictions >= 0.0) & (v.predictions <= 1.0)).all()
        )
        np.testing.assert_allclose(v.predictions[:2], small[k].predictions)
        if k in old:
            np.testing.assert_allclose(v.predictions, old[k].predictions, atol=1.0e-12)
        if k != "notes":
            np.testing.assert_array_equal(v.target, old["augmented"].target)


def test_masking_preserves_features_in_blocks_and_never_changes_measurements():
    from scripts.estimator_lab import linkage_heterogeneity as study

    x = np.ones((640, 12))
    q = np.ones((500, 12))
    order = np.random.default_rng(413).permutation(12)
    held, new, flag = study.masked(x, q, order, 3, 92)
    assert np.sum(flag) == 250
    np.testing.assert_array_equal(new[~flag], q[~flag])
    assert 0.20 < new[flag].mean() < 0.30
    for u in held, new:
        b = u[:, order.argsort()].reshape(len(u), -1, 3)
        np.testing.assert_array_equal(b[:, :, 0], b[:, :, 2])
    assert x.min() == 1 and q.min() == 1
    with pytest.raises(ValueError):
        study.masked(x, q, np.zeros_like(order), 3, 92)


def test_study_references_and_method_membership():
    from scripts.estimator_lab import linkage_heterogeneity as study
    from scripts.estimator_lab import linked_conditions as sim
    from scripts.estimator_lab import product_population as pop

    rng = np.random.default_rng(22)
    x = rng.uniform(size=(180, 20, 8))
    world = pop.World(x, x, rng.permutation(160), 120)
    trials = {k: sim.draw(world, 505, "pair", k) for k in sim.POLICIES}
    checks = {k: study.describe(v) for k, v in trials.items()}
    flag = np.arange(60) % 2 == 1
    row = {"labels": ["v", 505, "pair"], "study": {}}
    for k, d in trials.items():
        pred = {
            m: base.Forecast(np.full((60, 2), 0.5), np.array([0.5, 0.5]))
            for m in learner.METHODS
        }
        row["study"][k] = {
            "data": checks[k],
            "variants": {
                mask: study.assess(pred, np.zeros((2, 3)), d, flag)
                for mask in study.MASKS
            },
        }
    study.validate(row, "v", 505, "pair", checks)
    del row["study"]["observed"]["variants"]["standard"]["scores"]["adjusted"]
    with pytest.raises(ValueError):
        study.validate(row, "v", 505, "pair", checks)


def test_paired_analysis_of_repeated_effects():
    import pandas as pd

    from scripts.estimator_lab import linkage_summary as report

    records = []
    for i in range(report.study.DRAWS):
        for method in learner.METHODS:
            unit = 0.01 if method == "augmented" else 0.0025
            records.append(
                {
                    "kind": "sign",
                    "mask": "partial",
                    "policy": "observed",
                    "trial": i,
                    "effect": report.sim.EFFECTS[i % 5],
                    "method": method,
                    **dict.fromkeys(
                        [
                            "dave",
                            "dcmse",
                            "dmse",
                            "cmse",
                            "tmse",
                            "ccalsq",
                            "tcalsq",
                            "gap",
                        ],
                        unit,
                    ),
                }
            )
    result = report.paired(pd.DataFrame(records), n=10)
    a = result[result.baseline == "augmented"]
    assert len(a) == 30
    np.testing.assert_allclose(a[["change", "lo", "hi"]], -5.0)
