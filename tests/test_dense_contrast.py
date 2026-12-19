"""Direct small-system checks of the exhaustive score mixture."""

from itertools import combinations
from math import comb

import numpy as np
import pytest
from scipy.special import logsumexp

from oci.estimator_lab.study import Study
from oci.representation_lab.contrast import fit, mixture, scan


def explicit(x, u, w, d):
    n = len(u)
    s = u - u.sum() * w / w.sum()
    g = np.square([1.5, 4.0, 10.0]) * n / 4096.0
    shrink = g / (1.0 + g)
    logbf = []
    outputs = []
    for choice in combinations(range(x.shape[1]), d):
        z = x[:, choice].prod(1)
        z = z - (z[:n] @ w) / w.sum()
        v = z[:n]
        j = w @ np.square(v)
        if j <= 0.025 * w.sum():
            logbf.extend([0.0, 0.0, 0.0])
            outputs.extend([np.zeros(len(z) - n)] * 3)
            continue
        t = v @ s
        robust = max(np.square(v * s).sum(), 0.65 * j * (s @ s) / w.sum())
        logbf.extend(0.5 * (t * t / robust * shrink - np.log1p(g)))
        outputs.extend(shrink[:, None] * t / j * z[n:])
    l = logsumexp(logbf)
    return l - np.log(len(logbf)), np.exp(logbf - l) @ np.stack(outputs)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_full_tensor_matches_each_candidate_and_its_weight(degree):
    rng = np.random.default_rng(104)
    x = rng.normal(size=(134, 9))
    x[:, 2] = 1.0
    x[:, 5] = 0.0
    w = rng.uniform(0.001, 0.98, 115)
    s = rng.normal(size=115) + np.prod(x[:115, [3, 4, 7]], axis=1)
    evidence, pred = explicit(x, s, w, degree)
    update = scan(x, s, w, degree, block=4, fp64=True)
    assert update.terms == comb(x.shape[1], degree)
    assert update.informative < update.terms
    assert update.log_evidence == pytest.approx(evidence, abs=1.0e-9)
    np.testing.assert_allclose(update.value, pred, atol=1.0e-9)
    u = scan(x[:, ::-1].copy(), s, w, degree, block=15)
    np.testing.assert_allclose(u.value, pred, atol=2.0e-5)
    v = mixture([u], [1.0], null=0.5)
    np.testing.assert_allclose(v.value, pred / (1.0 + np.exp(-evidence)), atol=2.0e-5)
    # A different new patient must have no influence on another one.
    x[-1] = 1000 * rng.normal(size=x.shape[1])
    second = scan(x, s, w, degree, block=1, fp64=True)
    np.testing.assert_allclose(second.value[:-1], pred[:-1], atol=1.0e-9)
    assert second.log_evidence == pytest.approx(evidence)


def test_nonmarginal_triplet_and_observational_scale():
    rng = np.random.default_rng(42)
    x = rng.choice([-1.0, 1.0], (1340, 41))
    n = 1024
    truth = np.prod(x[:, [4, 7, 33]], axis=1)
    w = np.full(n, 0.25)
    s = (truth[:n] + rng.normal(size=n)) * 0.25
    update = scan(x, s, w, 3)
    assert np.corrcoef(truth[n:], update.value)[0, 1] > 0.99
    assert update.log_evidence > 50.0
    assert np.linalg.norm(scan(x, s, w, 1).value) < 2.0
    assert scan(x[:, :2], s, w, 3).terms == 0
    assert not scan(x, np.zeros(n), w, 3).value.any()


def test_full_regression_has_correct_direction_and_treatment_swap():
    rng = np.random.default_rng(491)
    x = rng.choice([-1.0, 1.0], (950, 11))
    n = 768
    tau = np.prod(x[:, [0, 6, 9]], axis=1)
    t = rng.integers(2, size=n)
    y = (t - 0.5) * tau[:n] + 0.4 * x[:n, 2] + rng.normal(size=n) * 0.5
    pred, _ = fit(Study(x[:n], t, y, x[n:], "continuous"))
    alt, _ = fit(Study(x[:n], 1 - t, y, x[n:], "continuous"))
    assert np.corrcoef(tau[n:], np.diff(pred["triple"], axis=1)[:, 0])[0, 1] > 0.90
    np.testing.assert_allclose(pred["triple"], alt["triple"][:, ::-1], atol=1.0e-5)
