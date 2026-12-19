from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from oci.estimator_lab import information, network
from oci.estimator_lab.experts import Predictions
from oci.estimator_lab.study import Study
from oci.representation_lab import spread
from scripts.estimator_lab import factual, held_studies


def panel(n=72):
    rng = np.random.default_rng(18273)
    x = rng.random((n, 120))
    x[:, :3] = np.eye(3)[np.arange(n) % 3]
    x[:, 3] = np.log(600)
    x[:, 4] = np.log(23)
    x[:, 6] = 0.4
    x[:, 7] = np.log(240)
    w = rng.random((n, 4, 14))
    w /= w.sum(-1, keepdims=True)
    return x, w


def test_folds_define_statistically_separate_studies():
    tags = np.zeros(825, dtype=int)
    for tr, va, held in held_studies.parts(len(tags)):
        np.testing.assert_array_equal(
            np.sort(np.r_[tr, va, held]), np.arange(len(tags))
        )
        tags[held] += 1
    np.testing.assert_array_equal(tags, np.ones(len(tags), int))


def test_post_fit_multiplier_matches_reference():
    x, w = panel()
    base = {
        "shrinkage": "free",
        "evidence_scale": np.array([1.0, 0.0, 0.0]),
        "residual_check": True,
        "overlap_adjustment": True,
    }
    got = spread.damp(x, w, base)
    for i in range(len(x)):
        m = information.attenuation(
            x[i], base["evidence_scale"], residual=True, overlap=True
        )
        np.testing.assert_allclose(got[i], information.apply(w[i], m))


def test_centered_training_criterion_matches_exhaustive_factual_experiment():
    # Known means appear only in this small software test.
    rng = np.random.default_rng(120)
    sample = rng.normal(size=(5, 3))
    study = Study(
        rng.normal(size=(30, 3)),
        np.arange(30) % 2,
        rng.normal(size=30),
        sample,
        "continuous",
    )
    x, w = panel(1)
    bank = Predictions(
        x[0],
        rng.normal(size=(5, 2, 14)),
        rng.normal(size=(30, 2, 14)),
        (True, True),
        (14, 0, 0),
    )
    truth = rng.normal(size=(5, 2))
    estimates = network.combine(study, bank, w[0])
    est = np.column_stack((estimates.mean(1), np.diff(estimates, axis=1)))
    dst = np.column_stack((truth.mean(1), np.diff(truth, axis=1)))
    expected = (
        np.mean(((est - est.mean(0)) * (dst - dst.mean(0))), axis=0) / study.y.var()
    )
    cov = []
    for assignment in product([0, 1], repeat=5):
        a = np.asarray(assignment)
        g, c = factual.moments(bank, study, a, truth[np.arange(5), a])
        vv = []
        for t, j in enumerate((1, 3)):
            gram = g[t, 0, 14:, 14:] - g[t, 1, 14:, 14:]
            b = c[t, 0, 14:] - c[t, 1, 14:]
            v, k = spread.statistics(gram[None], b[None], w[:, j])
            np.testing.assert_allclose(v[0], est[:, t].var() / study.y.var())
            vv.append(k[0])
        cov.append(vv)
    np.testing.assert_allclose(np.mean(cov, 0), expected, atol=1e-12)


def test_estimate_does_not_depend_on_other_query_patients():
    x, w = panel()
    rng = np.random.default_rng(8927)
    g = np.tile(np.eye(14)[None, None], (len(x), 2, 1, 1))
    target = w[:, [1, 3]] * np.array([0.7, 1.3])[None, :, None]
    m = spread.Scale.fit(x, w, g, target)
    predicted = m.predict(x, w)
    assert (predicted[:, 0].mean() < 1) and (predicted[:, 1].mean() > 1)
    i = 0
    np.testing.assert_allclose(m.predict(x[[i]], w[[i]])[0], predicted[i])
    perfect = spread.Scale.fit(x, w, g, w[:, [1, 3]])
    np.testing.assert_allclose(perfect.predict(x, w), 1.0)
    bank = Predictions(
        x[0], rng.random((12, 2, 14)), rng.random((20, 2, 14)), (True, True), (14, 0, 0)
    )
    study = Study(
        rng.normal(size=(20, 3)),
        np.arange(20) % 2,
        np.arange(20) % 2,
        rng.normal(size=(12, 3)),
        "binary",
    )
    z = spread.rescale(study, bank, w[0], predicted[i])
    assert z.min() >= 0 and z.max() <= 1
    row = spread.rescale(
        replace(study, query=study.query[[1]]),
        replace(bank, output=bank.output[[1]]),
        w[0],
        predicted[i],
    )
    np.testing.assert_allclose(z[1], row[0])
    np.testing.assert_array_equal(
        spread.rescale(study, bank, w[0], np.ones(2)),
        network.combine(study, bank, w[0]),
    )
    with pytest.raises(ValueError):
        spread.rescale(study, bank, w[0], [-1, 0.5])


def test_penalized_slope():
    v = np.arange(1.0, 7.0)
    c = v * 0.25
    s = np.sqrt(v)
    got = spread.regression(np.ones((len(c), 1)), v, c, s)
    e = np.mean(v / (s * s + spread.FLOOR**2))
    np.testing.assert_allclose(got, [(-0.75 * e) / (e + 0.1)])
