from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from oci.representation_lab import directional
from scripts.estimator_lab import study_updates


def make(ot):
    rng = np.random.default_rng(71377)
    n = 528
    x = rng.normal(size=(n, 7))
    a = rng.binomial(1, 0.5, size=n)
    u = x[:, 0] * x[:, 2] * x[:, 5]
    v = np.tanh(0.7 * u)
    y0 = 0.5 + 0.07 * np.tanh(x[:, 3])
    mean = y0 + (a - 0.5) * 0.7 * v
    query = rng.normal(size=(15, 7))
    if ot == "continuous":
        return Study(x, a, mean + 0.15 * rng.normal(size=n), query, ot)
    if ot == "binary":
        return Study(x, a, rng.binomial(1, mean), query, ot)
    time = 730 * np.clip(mean + 0.15 * rng.normal(size=n), 0.05, 1.5)
    time[::30] = 730.0
    return Study(x, a, time, query, ot, (time < 730.0).astype(float), 730.0)


@pytest.mark.parametrize("ot", ["binary", "continuous", "rmst"])
def test_combined_predictions_match_old_directional_comparison(ot):
    weights = network.load(
        Path(__file__).resolve().parents[1]
        / "research_models/learned_history_large/regression.npz"
    )
    study = make(ot)
    base, info = directional.predict(study, weights)
    estimates, details = study_updates.estimate(study, weights)
    for a, b in [
        ("locked", "reference"),
        ("third_direction", "higher"),
        ("all_direction", "direction"),
    ]:
        np.testing.assert_allclose(estimates[b], base[a], atol=1e-6)
    assert info["common_mass"] == pytest.approx(details["mass"], abs=1e-6)
    single, meta = study_updates.estimate(
        replace(study, query=study.query[:1]), weights
    )
    for key, pred in estimates.items():
        np.testing.assert_allclose(single[key], pred[:1], atol=1e-6)
        if ot != "continuous":
            assert pred.min() >= 0 and pred.max() <= study.unit
    np.testing.assert_allclose(meta["joint_level"], details["joint_level"])


def test_level_shift_exact_on_context_and_bounded():
    from oci.representation_lab.guided import Search

    study = make("binary")
    study = replace(study, query=study.x)
    n = study.n
    rng = np.random.default_rng(1)
    x = rng.uniform(size=(n, 2))
    score = rng.normal(size=n)
    orders = [Search(np.tile(score, 2), 5.0, 1.0, 4)] * 3
    target = np.array([0.98, 0.015])
    result, about = study_updates.compose(
        study, np.tile(x, (2, 1)), np.arange(n), orders, x.mean(0), target
    )
    np.testing.assert_allclose(result["joint"].mean(0), target, atol=1e-8)
    np.testing.assert_allclose(
        result["combined"].mean(0), (x.mean(0) + target) * 0.5, atol=1e-8
    )
    np.testing.assert_allclose(
        result["direction"].mean(0), about["ref_level"], atol=1e-8
    )
