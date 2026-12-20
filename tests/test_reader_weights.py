"""Algebraic checks for transfer of representation weights from earlier trials."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from oci.representation_lab import curve_mixer
from oci.representation_lab import reader_weights as rw


def diagnostic(q=17):
    g = np.random.default_rng(983520)
    n = 250
    x = g.normal(size=(n, 11))
    a = g.integers(0, 2, size=n)
    z = g.normal(size=(n, 8))
    y = 0.6 * x[:, 1] + a * (0.5 + 0.4 * z[:, 4]) + g.normal(size=n)
    s = Study(x, a, y, g.normal(size=(q, 11)), "continuous")
    return s, curve_mixer.Support.fit(x, z)


def test_comparability_and_no_query_use():
    s, design = diagnostic()
    v = rw.evidence(design, s)
    assert v.pooled == pytest.approx(design.weight(s), abs=1.0e-13)
    changed = replace(s, query=s.x[:10] * 0.001)
    assert v == rw.evidence(design, changed)
    neutral = rw.evidence(curve_mixer.Support.fit(s.x, s.x[:, :2]), s)
    np.testing.assert_array_equal(neutral.coefficients()[2:6], 0.5)
    assert rw.evidence(design, replace(s, a=1 - s.a)).coefficients() == pytest.approx(
        v.coefficients(), abs=1.0e-12
    )


def fake(n=19):
    r = np.random.default_rng(82813)
    x = r.uniform(0.01, 0.99, (n, 2))
    z = r.uniform(0.01, 0.99, (n, 2))
    y = r.uniform(0.01, 0.99, (n, 2))
    f = rw.Evidence(0.28, 0.64, 0.875, 0.72)
    return rw.candidates(x, z, f, limit=1.0), x, z, y, f


def test_patient_and_arm_permutation_invariance_with_bounds():
    cube, x, z, _, f = fake()
    assert cube.shape == (len(x), 2, rw.K)
    assert 0 <= cube.min() <= cube.max() <= 1
    np.testing.assert_allclose(cube[:, :, 0], x)
    np.testing.assert_allclose(cube[:, :, 1], z)
    np.testing.assert_allclose(cube[:, :, 2], curve_mixer.blend(x, z, f.pooled))
    alt = rw.candidates(x[::-1, ::-1], z[::-1, ::-1], f, limit=1.0)
    np.testing.assert_allclose(alt[::-1, ::-1, :], cube)
    np.testing.assert_allclose(rw.combine(cube, rw.reference()), 0.5 * (x + z))
    np.testing.assert_allclose(rw.candidates(x[:4], z[:4], f, limit=1.0), cube[:4])
    full = rw.candidates(x, z, f)
    np.testing.assert_allclose(full[:, :, 6].mean(1), z.mean(1))
    np.testing.assert_allclose(np.diff(full[:, :, 6]), np.diff(x))
    np.testing.assert_allclose(np.diff(full[:, :, 7]), np.diff(z))
    with pytest.raises(ValueError):
        rw.combine(cube, np.ones(rw.K))
    with pytest.raises(ValueError):
        rw.candidates(x, z * 8, f, limit=1.0)


def direct_loss(pred, target, ref):
    e = pred - target
    d = e[:, 1] - e[:, 0]
    out = (e**2).mean() + (d**2).mean() + d.mean() ** 2
    for j in range(2):
        bounds = np.unique(np.quantile(ref[:, j], np.arange(1, 10) / 10.0))
        group = np.searchsorted(bounds, ref[:, j])
        for k in np.unique(group):
            keep = group == k
            out += 0.5 * keep.mean() * e[keep, j].mean() ** 2
    return out


def test_exact_unbiased_objective_averaged_over_assignments():
    cube, _, _, truth, _ = fake(6)
    ref = rw.combine(cube, rw.reference())
    g = np.random.default_rng(654)
    alpha = g.dirichlet(np.ones(rw.K))
    estimate = rw.combine(cube, alpha)
    contrast = direct_loss(estimate, truth, ref) - direct_loss(ref, truth, ref)
    rows = []
    for a in product((0, 1), repeat=len(cube)):
        observed = truth[np.arange(len(a)), np.array(a)]
        loss = rw.pilot_loss(cube, a, observed, 2.0)
        rows.append(loss.value(alpha))
        assert abs(loss.value(rw.reference())) < 1.0e-12
    assert np.mean(rows) == pytest.approx(contrast / 4.0, abs=1.0e-13)
    with pytest.raises(ValueError):
        rw.pilot_loss(cube, a, truth, 1.0)
    with pytest.raises(ValueError):
        rw.pilot_loss(cube, a, observed, 0.0)


def trials(seed):
    rng = np.random.default_rng(seed)
    blocks = []
    for _ in range(5):
        n = 174
        a = rng.integers(0, 2, n)
        x = rng.uniform(0.01, 0.99, (n, 2))
        z = rng.uniform(0.01, 0.99, (n, 2))
        p = 0.15 * x + 0.85 * z
        y = rng.binomial(1, p[np.arange(n), a])
        e = rw.Evidence(*rng.uniform(size=4))
        blocks.append(rw.pilot_loss(rw.candidates(x, z, e, limit=1.0), a, y, 1.0))
    return blocks


@pytest.mark.parametrize("key", range(5))
def test_optimization_certificates(key):
    blocks = trials(key)
    m = rw.average(blocks)
    fixed = rw.fixed(blocks)
    tuned = rw.solve(blocks)
    robust = rw.solve(blocks, robust=True)
    for opt in (fixed, tuned, robust):
        assert opt.gap <= 2.0e-6
        assert opt.worst <= 1.0e-10
        assert opt.weights.min() >= 0.0
        assert opt.weights.sum() == pytest.approx(1.0)
    assert fixed.weights[1] > 0.6
    assert np.allclose(fixed.weights[2:], 0.0)
    grid = np.asarray(
        [
            m.value(np.r_[p, 1.0 - p, np.zeros(rw.K - 2)])
            for p in np.linspace(0.0, 1.0, 101)
        ]
    )
    assert fixed.worst <= grid.min() + 1.0e-12
    assert max(d.value(robust.weights) for d in blocks) <= 1.0e-10


def test_indistinguishable_methods_or_opposing_populations():
    c, x, _, _, f = fake()
    a = np.arange(len(c)) % 2
    y = np.ones(len(a))
    flat = rw.pilot_loss(rw.candidates(x, x, f, limit=1.0), a, y, 1.0)
    np.testing.assert_allclose(rw.solve([flat]).weights, rw.reference())
    u = rw.pilot_loss(c, a, y, 1.0)
    v = rw.Loss(u.gram, -u.linear)
    minimax = rw.solve([u, v], robust=True)
    np.testing.assert_allclose(minimax.weights, rw.reference(), atol=1.0e-5)
    with pytest.raises(ValueError):
        rw.solve([])
