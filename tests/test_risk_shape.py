from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit, logit

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from oci.representation_lab import risk_shape as rs


@pytest.mark.parametrize("family", rs.FAMILIES)
def test_exact_profile(family):
    z = np.linspace(0.22, 0.78, 23)
    grid = np.linspace(-0.24, 0.24, 19)
    d = rs.profiles(z, grid, family)
    p = z[:, None] - 0.5 * d
    q = z[:, None] + 0.5 * d
    assert np.all(p > 0) and np.all(p < 1) and np.all(q < 1) and np.all(q > 0)
    ratio = {
        "additive": q - p,
        "relative": (q - p) / (q + p),
        "complement": (q - p) / (2 - p - q),
        "odds": np.tanh(0.5 * (logit(q) - logit(p))),
    }[family]
    np.testing.assert_allclose(ratio, np.broadcast_to(grid, d.shape), atol=1e-12)


def test_fractional_odds_with_limits():
    z = np.r_[0, 0.2, 0.5, 0.8, 1.0]
    d = rs.profiles(z, np.r_[-1.0, 0.0, 1.0], "odds")
    np.testing.assert_allclose(d[:, 2], 2 * np.minimum(z, 1.0 - z))
    np.testing.assert_array_equal(d[:, 1], 0.0)
    np.testing.assert_array_equal(d[:, 0], -d[:, 2])


@pytest.mark.parametrize(
    "target", [[0.2, 0.65], [0.02, 0.04], [0, 0], [0, 0.98], [0.99, 0.999], [1, 0]]
)
def test_location_constraints(target):
    rng = np.random.default_rng(32857)
    z, d = rng.normal(size=(2, 43))
    both = rs.bind(z, d, 32, target)
    assert both.min() >= 0 and both.max() <= 1
    np.testing.assert_allclose(both[:32].mean(0), target, atol=2e-10)
    single = rs.bind(z[:33], d[:33], 32, target)
    np.testing.assert_allclose(both[:33], single, atol=2e-10)


def test_contrast_preserved_when_feasible():
    z = np.array([0.01, 0.2, 0.8, 0.99, 0.98])
    d = np.full_like(z, 0.18)
    u = rs.bind(z, d, 4, [0.41, 0.59])
    np.testing.assert_allclose(u[:, 1] - u[:, 0], d)
    np.testing.assert_allclose(u[:, 0], [0, 0.11, 0.71, 0.82, 0.82], atol=1e-9)


@pytest.mark.parametrize("family", rs.FAMILIES)
def test_well_measured_risk_shapes(family):
    rng = np.random.default_rng(298)
    z = rng.uniform(0.14, 0.86, 3000)
    r = rng.choice([0.5, -0.5], size=len(z))
    k = 0.24 if family != "odds" else 0.53
    d = rs.profiles(z, [k], family)[:, 0]
    u = r * d + rng.normal(0, 0.05, len(z))
    f = rs.fit(z, r, u)
    assert f.mass.sum() == pytest.approx(1)
    assert f.mass[rs.FAMILIES.index(family)].sum() > 0.998
    assert np.std(f.predict(z) - d) < 0.012
    # Exchange treatment labels or invert the outcome.
    for other, x in [(rs.fit(z, -r, u), z), (rs.fit(1 - z, r, -u), 1 - z)]:
        np.testing.assert_allclose(other.predict(x), -f.predict(z), atol=1e-9)


def test_equal_midpoint_and_query_independence():
    z = np.zeros(30)
    fitted = rs.fit(z, np.linspace(-1, 1, len(z)), z)
    raw = np.random.default_rng(142).normal(0.5, 0.15, (34, 2))
    base = rs.repair(raw, len(z), fitted)
    raw[-1] = [0.97, 0.02]
    other = rs.repair(raw, len(z), fitted)
    for name in base:
        np.testing.assert_allclose(base[name][:-1], other[name][:-1])
        assert np.isfinite(base[name]).all()
    assert np.ptp(base["constant"][:, 1] - base["constant"][:, 0]) < 1e-12
    with pytest.raises(ValueError):
        rs.fit(z, z, z)
    with pytest.raises(ValueError):
        rs.profiles([1.2], [0], "odds")


def test_binary_fit_matches_reference():
    rng = np.random.default_rng(431)
    x = rng.normal(size=(318, 6))
    a = rng.integers(0, 2, 273)
    y = rng.binomial(1, expit(x[:273, 0] + a * 0.9))
    study = Study(x[:273], a, y, x[273:], "binary")
    model = network.load(Path("research_models/learned_history_large/regression.npz"))
    pred, info = rs.predict(study, model)
    base = network.predict(study, model)
    np.testing.assert_allclose(
        pred["reference"], np.column_stack([base["mu0"], base["mu1"]])
    )
    assert sum(info.values()) == pytest.approx(1)
    assert set(pred) == {
        "reference",
        "bounded",
        "constant",
        "profile",
        "separated",
        "half",
    }
