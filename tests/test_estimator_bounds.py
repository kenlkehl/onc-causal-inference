import itertools

import numpy as np
import pytest
from scipy.special import roots_jacobi

from scripts.estimator_lab.limits import (
    angular_moments,
    harmonics,
    identifiable,
    information_bound,
    leading,
    linear_bound,
    misread,
)


def test_moment_upper_bound():
    for d in (4, 10, 11, 32):
        pt, wt = roots_jacobi(600, (d - 3.0) / 2.0, (d - 3.0) / 2.0)
        x = 2.0 / np.pi * np.arcsin(pt)
        exact = np.array([np.average(x ** (2 * i), weights=wt) for i in range(1, 15)])
        lower = angular_moments(d, 14, 4096)
        fine = angular_moments(d, 14, 8192)
        assert np.all(fine >= exact - 1e-10)
        assert np.all(lower >= fine - 1e-12)
        assert np.max(fine - exact) < 5.0e-5


def test_harmonic_example():
    assert harmonics(32, 3) == 5952 and harmonics(32, 5) == 371008
    w, _, b = leading(32, 3)
    assert 0.29456 < w < 0.29457
    assert b < angular_moments(10, 1)[0] * angular_moments(11, 1)[0] ** 2
    g, p = information_bound(20000, 500, 32, 0, 3, 0.05)
    assert 0.04435 < g < 0.04436 and 0.11758 < p < 0.11760
    assert 0.00247 < linear_bound(20000, 500, 32, 0, 3, 0.05) < 0.00248
    assert identifiable(20000, 32, 0.05)[1:] == (10338, 5488)
    assert identifiable(20000, 500, 0.05)[1:] == (10441, 20833750)
    assert identifiable(20000, 32, 0.05)[0] > 0.95448
    assert identifiable(20000, 500, 0.05)[0] > 0.76273


def test_exact_bayes_upper_bound():
    # Exhaust the null law for n=3 draws, unknown signed singleton among
    # two coordinates. Compute best gain and NP power for the alternative.
    n, p, delta = 3, 2, 0.45
    design = np.array(list(itertools.product([-1.0, 1.0], repeat=p + 1)))
    gains = []
    lik = []
    for rows in itertools.product(design, repeat=n):
        x = np.vstack(rows)
        contrasts = x[:, :-1] * x[:, [-1]]
        l = np.prod(1.0 + delta * np.column_stack([contrasts, -contrasts]), axis=0)
        gain = np.sum((l[:p] - l[p:]) ** 2) / (2 * p * l.sum())
        gains.append(gain)
        lik.append(l.mean())
    a, b = information_bound(n, p, 32, 1, 0, delta)
    assert np.mean(gains) <= a
    order = np.sort(lik)[::-1]
    k = len(order) * 0.05
    power = (order[: int(k)].sum() + (k % 1.0) * order[int(k)]) / len(order)
    assert power <= b
    assert np.mean(lik) == pytest.approx(1.0)


def test_exact_bias_from_misread_traits():
    for k in [1, 2, 3]:
        alpha = 0.30
        eps = 0.1
        b = 0.135
        delta = 0.12
        calc = misread(k, eps, alpha, b, delta)
        coef = []
        for w in [-1.0, 1.0]:
            mu = []
            for a in [0.0, 1.0]:
                tot = 0.0
                n = 0.0
                for v in itertools.product([-1.0, 1.0], repeat=k):
                    q = w * np.prod(v)
                    freq = np.prod([eps if u < 0 else 1.0 - eps for u in v])
                    weight = freq * (0.5 + alpha * q * (2 * a - 1.0))
                    tot += weight * (0.5 + (b + (a - 0.5) * delta) * q)
                    n += weight
                mu.append(tot / n)
            coef.append(mu[1] - mu[0])
        assert calc["apparent_ate"] == pytest.approx(np.mean(coef))
        assert calc["apparent_magnitude"] == pytest.approx((coef[1] - coef[0]) / 2)
