from itertools import combinations

import numpy as np
import pytest

from oci.representation_lab import variance_axes as va


@pytest.mark.parametrize("d", [2, 3, 6, 17, 32])
def test_every_angle_once(d):
    data = []
    for i, j in va.matchings(d):
        assert len(set(np.r_[i, j])) == 2 * len(i)
        data.extend(tuple(sorted(row)) for row in zip(i, j, strict=True))
    assert sorted(data) == list(combinations(range(d), 2))


def test_joint_diagonalization_and_the_population_gap_identity():
    rng = np.random.default_rng(215)
    d = 13
    orth = np.linalg.qr(rng.normal(size=(d, d)))[0]
    var = rng.normal(size=(24, d))
    var -= var.mean(0)
    cov = orth.T @ (var[:, :, None] * orth)
    inputs = np.stack([cov, cov])
    before = va.objective(inputs)
    perfect = float(np.mean(np.sum(var**2, axis=1)))
    gap = sum(
        (orth[i] ** 2 @ orth[j] ** 2) * np.mean((var[:, i] - var[:, j]) ** 2)
        for i, j in combinations(range(d), 2)
    )
    assert before + gap == pytest.approx(perfect)
    q, trace = va.diagonalize(inputs, tol=1.0e-10)
    assert np.min(np.diff(trace)) >= -1.0e-10
    assert trace[-1] == pytest.approx(perfect, rel=1.0e-6)
    assert np.min(np.max(np.abs(orth @ q), 0)) > 0.999
    np.testing.assert_allclose(va.objective(q.T @ inputs @ q), trace[-1])


def test_mixing_with_nonorthogonal_columns():
    rng = np.random.default_rng(83402)
    d = 9
    site = np.repeat(np.arange(12), 700)
    s = np.exp(rng.normal(size=(12, d)) * 0.4)
    x = rng.normal(size=(len(site), d)) * s[site]
    a = np.linalg.qr(rng.normal(size=(d, d)))[0] @ np.diag(np.linspace(0.65, 1.5, d))
    y = x @ a + rng.normal(size=s.shape)[site]
    basis, history = va.fit(y, site)
    q = a @ basis.basis
    q = q / np.linalg.norm(q, axis=0)
    assert np.min(np.max(np.abs(q), 0)) > 0.94
    assert history[-1] > history[0]
    np.testing.assert_allclose(
        va.scale(basis.transform(y), site), np.eye(d), atol=1.0e-10
    )
    np.testing.assert_allclose(
        basis.transform(y[:1]), basis.transform(y)[:1], atol=1.0e-10
    )
    other, _ = va.fit(y, site, width=6, shuffled=True, ridge=0.1)
    assert other.transform(y[:4]).shape == (4, 6)
    assert np.all(np.isfinite(list(other.check(y, site).values())))


def test_bad_inputs_and_equal_sites():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(200, 5))
    site = np.repeat([0, 1], 100)
    with pytest.raises(ValueError, match="rank"):
        va.fit(np.column_stack([x, x]), site)
    with pytest.raises(ValueError, match="insufficient"):
        va.fit(x, np.arange(200))
    matrices = np.tile(np.eye(5), (2, 3, 1, 1))
    r, _ = va.diagonalize(matrices)
    np.testing.assert_allclose(r, np.eye(5), atol=1.0e-10)
    matrices[0, 0, 0, 1] = 1
    with pytest.raises(ValueError, match="symmetric"):
        va.diagonalize(matrices)
