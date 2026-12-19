"""Run on software test populations. No confirmation cases are scored."""

import itertools

import numpy as np
import pytest

from scripts.estimator_lab.chart_check import CASES, labels
from scripts.estimator_lab.external import (
    BLOCKS,
    factual,
    setup,
    studies,
    surfaces,
    tensor,
)


def test_full_factorial_not_a_population_split_by_scenario():
    assert len({setup(i) for i in range(BLOCKS)}) == BLOCKS
    with pytest.raises(ValueError):
        next(studies(0, small=True))


def test_functional_interaction_margins():
    rng = np.random.default_rng(542)
    for width in (1, 2, 3):
        rows = np.array(list(itertools.product(range(3), repeat=width)))
        values = tensor(rows, 3, rng).reshape((3,) * width)
        for i in range(width):
            np.testing.assert_allclose(values.mean(axis=i), 0.0, atol=1.0e-12)
        assert np.max(abs(values)) == pytest.approx(1.0)


@pytest.mark.parametrize("i", [-9, -23, -36, -45])
def test_input_variants_are_paired(i):
    examples = list(studies(i, small=True, q=96))
    assert len(examples) == 30
    for a, b in zip(examples[::2], examples[1::2], strict=True):
        assert a.study.embedded == 0 and b.study.embedded == 32
        np.testing.assert_equal(a.target, b.target)
        np.testing.assert_equal(a.study.y, b.study.y)
        np.testing.assert_equal(a.study.a, b.study.a)
        np.testing.assert_equal(a.study.event, b.study.event)
        if a.labels["law"] in ("null", "constant"):
            assert np.std(np.diff(a.target, axis=1)) < 1.0e-10
        if a.labels["law"] == "null":
            np.testing.assert_equal(a.target[:, 0], a.target[:, 1])
        if a.study.outcome != "continuous":
            assert a.target.min() > 0.0 and a.target.max() < a.unit


def test_mixture_integration_with_independent_censoring():
    n = 160000
    rng = np.random.default_rng(7194)
    z = np.zeros(n)
    risk, base, by = surfaces(z, z, "constant", rng)
    a = rng.integers(2, size=n)
    time, event, h, target, unit = factual("rmst", a, rng, risk, base, by, z, "constant", z)
    # Empirical Kaplan-Meier mean up to the horizon, computed here
    # independently of the fitting code.
    for j in (0, 1):
        use = np.flatnonzero(a == j)
        ix = use[np.argsort(time[use])]
        survival = np.cumprod(1.0 - event[ix] / np.arange(len(ix), 0, -1))
        empirical = np.dot(np.r_[1.0, survival], np.diff(np.r_[0.0, time[ix], h]))
        assert abs(empirical - target[0, j]) / unit < 0.009


def test_chart_laws_on_fake_observations():
    rng = np.random.default_rng(12323)
    cols = [
        "age",
        "ecog",
        "creatinine",
        "hemoglobin",
        "limited_support",
        "note_count_180",
        "days_since_triage_call",
    ]
    x = rng.normal(size=(1650, 78))
    x[:, 70:] = rng.integers(2, size=(len(x), 8))
    examples = list(labels(-1, x, cols, n=1400))
    assert len(examples) == len(CASES) * 6
    for k in range(0, len(examples), 6):
        for j in range(3):
            factual = examples[k + j]
            alternative = examples[k + j + 3]
            np.testing.assert_equal(factual[-2], alternative[-2])
            assert factual[0]["obs"] == 0 and alternative[0]["obs"] == 1


@pytest.mark.parametrize("outcome", ["binary", "continuous", "rmst"])
def test_exact_null_on_reworded_development_charts(outcome):
    from scripts.estimator_lab.novelty import observe

    for i in range(12):
        rng = np.random.default_rng(599 + i)
        a = rng.random(100) < 0.5
        x = rng.normal(size=130)
        d = np.zeros((len(x), 2))
        mu, _, _, _, _ = observe(outcome, rng, x, d, a)
        np.testing.assert_array_equal(mu[:, 1], mu[:, 0])
        assert np.ptp(mu[:, 0]) > 1.0e-6
        d[:, 1] = 0.45
        alternative, _, _, _, _ = observe(outcome, rng, x, d, a)
        assert np.ptp(alternative[:, 1] - alternative[:, 0]) > 1.0e-6 or outcome == "continuous"


def test_rotation_condition_preserves_gram_matrix_and_mixes_the_hidden_block():
    from scripts.estimator_lab.external import covariates, representations

    fields = covariates(-15, 64, 48, "ordinal")
    visible, encoded = list(representations(fields, -15, False))
    np.testing.assert_allclose(visible[1] @ visible[1].T, encoded[1] @ encoded[1].T, atol=1.0e-12)
    assert np.unique(encoded[1][:, -32:]).size > 100
