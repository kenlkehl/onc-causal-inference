import numpy as np
import pytest

from scripts.estimator_lab import crossover_audit as survey


@pytest.mark.parametrize(
    "ot,unit", [("binary", 1.0), ("continuous", 3.0), ("rmst", 365.0)]
)
def test_known_means_and_variances(ot, unit):
    g = np.random.default_rng(519)
    truth = unit * g.uniform(0.1, 0.9, (10, 2))
    a, y, var = survey.conditional(truth, ot, unit, g, 20000)
    assert a.shape == y.shape == (20000, 10)
    for arm in (0, 1):
        for j in range(10):
            q = y[a[:, j] == arm, j]
            assert abs(q.mean() - truth[j, arm]) < 0.05 * unit
            assert abs(q.var() - var[j, arm]) < 0.055 * unit**2
    weight = g.normal(size=len(truth))
    b = unit * g.uniform(0.2, 0.8, truth.shape)
    mean, sd = survey.exact(weight, b, truth, var)
    checks = (
        (b[:, 1] - b[:, 0] + (4 * a - 2) * (y - b[np.arange(len(truth)), a]))
        @ weight
        / len(truth)
    )
    assert checks.mean() == pytest.approx(mean, abs=0.03 * sd)
    assert checks.std() == pytest.approx(sd, rel=0.02)


@pytest.mark.parametrize(
    "ot,unit", [("binary", 1.0), ("continuous", 3.0), ("rmst", 365.0)]
)
def test_paired_model_same_ranking(ot, unit):
    rng = np.random.default_rng(545574)
    truth = unit * rng.uniform(0.1, 0.9, (200, 2))
    data = survey.conditional(truth, ot, unit, rng, 150)
    scores = list(survey.simulated(truth, truth, truth, unit, ot, data))
    assert len(scores) == 15
    for r in scores:
        if r["model"] == "paired":
            assert r["truth"] == r["se"] == r["first"] == 0.0
            assert r["same_sign"] is None
        if ot == "continuous":
            assert r["covered"] is None
        elif r["model"] == "paired":
            assert r["covered"] == 1.0
