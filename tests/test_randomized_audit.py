from itertools import product

import numpy as np
import pytest

from oci.representation_lab import randomized_audit as audit


def actual(u, v, p, q=10):
    def square(err):
        return np.mean(err**2)

    def losses(f):
        c, t = (f - p).T
        d = t - c
        return np.r_[
            square(c),
            square(t),
            square(d),
            d.mean() ** 2,
            d.var(),
            [
                square(audit.pool(y, audit.groups(ref, q)))
                for y, ref in [(c, v[:, 0]), (t, v[:, 1]), (d, v[:, 1] - v[:, 0])]
            ],
        ]

    return losses(v) - losses(u)


@pytest.mark.parametrize("anchor", ["default", "other"])
def test_exact_randomization_and_response_expectation(anchor):
    n = 4
    rng = np.random.default_rng(901)
    u = rng.uniform(0.15, 0.65, size=(n, 2))
    v = rng.uniform(0.2, 0.77, size=(n, 2))
    p = rng.uniform(0.23, 0.88, size=(n, 2))
    e = np.array([0.1, 0.72, 0.2, 0.65])
    work = None if anchor == "default" else np.ones_like(p) * 0.3
    design = audit.fixed(u, v, e, count=2, anchor=work)
    oracle = actual(u, v, p, q=2)
    results = []
    for trial in product([0, 1], repeat=2 * n):
        a = np.array(trial[:n])
        y = np.array(trial[n:])
        risk = p[np.arange(n), a]
        weight = np.prod(np.where(a, e, 1 - e) * np.where(y, risk, 1 - risk))
        scores = design.evaluate(a, y)
        assert scores["within"][0] == pytest.approx(
            scores["cate"][0] - scores["average"][0]
        )
        estimates, noises = np.array(list(scores.values())).T
        results.append(weight * np.stack([estimates, estimates**2, noises**2]))
    expected, second, proxy = np.sum(results, axis=0)
    np.testing.assert_allclose(expected, oracle, atol=1e-10)
    assert np.all(proxy >= second - expected**2 - 1e-10)


def test_flat_model_and_ties():
    rng = np.random.default_rng(508)
    n = 100
    f = np.round(rng.normal(size=(n, 2)))
    idx = audit.groups(f[:, 0], 10)
    assert np.unique(idx).size <= np.unique(f[:, 0]).size
    flat = np.tile(f.mean(0), (n, 1))
    contrast = audit.fixed(flat, f, 0.5)
    scores = contrast.evaluate(rng.integers(0, 2, n), rng.normal(size=n))
    assert np.allclose(scores["average"], 0.0)
    same = audit.fixed(f, f, 0.5)
    assert np.allclose(list(same.evaluate(np.zeros(n), np.zeros(n)).values()), 0.0)
    with pytest.raises(ValueError):
        audit.fixed(flat, f, 1.0)
    with pytest.raises(ValueError):
        contrast.evaluate(np.zeros(n), np.full(n, np.nan))
    with pytest.raises(ValueError):
        contrast.evaluate(np.ones(n), np.ones(n - 1))
