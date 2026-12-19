from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from oci.representation_lab import directional, guided


@pytest.mark.parametrize("seed", [10612, 51107])
def test_projection_and_independence(seed):
    rng = np.random.default_rng(seed)
    t, s = rng.normal(size=(2, 143))
    s += t * 0.3
    n = 100
    alt, projected, incremental = directional.changes(t, s, n)
    a, b = (v[:n] - v[:n].mean() for v in [t, s])
    w = rng.normal(size=n)
    w -= b * (b @ w / (b @ b))
    np.testing.assert_allclose(alt[:n], b - a)
    assert projected[:n] @ w == pytest.approx(0.0, abs=1e-10)
    assert b @ (projected[:n] + a - b) == pytest.approx(0.0, abs=1e-10)
    assert incremental[:n] @ a == pytest.approx(0.0, abs=1e-10)
    short = directional.changes(t[: n + 1], s[: n + 1], n)
    for first, second in zip((alt, projected, incremental), short, strict=True):
        np.testing.assert_allclose(first[: n + 1], second)
    for var in directional.changes(t, np.ones_like(s), n)[1:]:
        np.testing.assert_array_equal(var, np.zeros_like(t))


def test_strength_for_lower_order_signal_and_absence_of_evidence():
    def terms(evidence):
        return [guided.Search(np.arange(3), x, 1.0, 1) for x in evidence]

    _, base, p = directional.evidence(terms([0.0, 0.0, 0.0]))
    assert base == pytest.approx(0.0)
    np.testing.assert_allclose(p, directional.PROBABILITIES)
    _, full, p = directional.evidence(terms([1000.0, 3.0, 7.0]))
    assert full == pytest.approx(1.0)
    np.testing.assert_allclose(p, [1.0, 0.0, 0.0])


def test_full_product_reproduces_reference_and_predictions_are_pointwise():
    root = Path(__file__).resolve().parents[1]
    weights = network.load(
        root / "research_models/learned_history_large/regression.npz"
    )
    rng = np.random.default_rng(831942)
    x = rng.normal(size=(618, 6))
    a = rng.integers(2, size=len(x))
    y = (a - 0.5) * x[:, :3].prod(axis=1) + 0.35 * rng.normal(size=len(x))
    study = Study(x, a, y, rng.normal(size=(25, 6)), "continuous")
    ref, old = guided.predict(study, weights)
    values, info = directional.predict(study, weights)
    assert old["mixture_mass"] == pytest.approx(info["common_mass"], abs=1e-6)
    assert 0.9 <= info["triple_mass"] <= 1.0
    for k in ("locked", "mixture"):
        np.testing.assert_allclose(values[k], ref[k], atol=1e-6)
    first, details = directional.predict(replace(study, query=study.query[:1]), weights)
    assert details["triple_mass"] == pytest.approx(info["triple_mass"], abs=1e-6)
    for k in values:
        np.testing.assert_allclose(first[k], values[k][:1], atol=2e-6)
