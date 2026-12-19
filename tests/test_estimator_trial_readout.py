"""Predictions cannot depend on auxiliary site averages or benchmark labels."""

import numpy as np
import pytest
import torch

from oci.estimator_lab.study import Study
from oci.learned_axes.reader import held_risk, loss
from scripts.estimator_lab.chart_transfer import matched
from scripts.estimator_lab.development import Example
from scripts.estimator_lab.metrics import fingerprint, score


def test_gradient_of_pair_comparison():
    torch.manual_seed(91)
    y = torch.randn(11, 7, dtype=torch.float64)
    z = torch.randn_like(y, requires_grad=True)
    i, j = torch.triu_indices(len(z), len(z), offset=1)
    u, v = z[i] - z[j], y[i] - y[j]
    explicit = (u.square() - 2 * u * v).mean(0) * 0.5
    actual = loss(z, y)
    torch.testing.assert_close(explicit, actual)
    (a,) = torch.autograd.grad(explicit.sum(), z)
    (b,) = torch.autograd.grad(actual.sum(), z)
    torch.testing.assert_close(a, b)
    with pytest.raises(ValueError):
        loss(z[:1], y[:1])


def test_per_population_constants_score_zero():
    torch.manual_seed(901)
    cohort = torch.tensor([0, 1, 1, 2, 2, 2, 1, 1, 0])
    y = torch.randn(len(cohort), 4)
    z = torch.randn(3, 4)[cohort]
    torch.testing.assert_close(held_risk(z, y, cohort), torch.zeros(4))
    torch.testing.assert_close(held_risk(z + y, y + 3 * z, cohort), held_risk(y, y, cohort))
    with pytest.raises(ValueError):
        held_risk(z, y, cohort[:6])


def test_pairing_rejects_different_inputs_or_truth():
    x = np.arange(200, dtype=float).reshape(50, 4)
    s = Study(x, np.arange(50) % 2, np.arange(50) % 3 == 1, x[:6], "binary")
    p = np.tile([0.40, 0.65], (6, 1))
    name = {"block": 7, "view": "sample"}
    ex = Example(s, p, 1.0, name)
    row = {
        "labels": name,
        "scored": True,
        "sha": fingerprint(ex),
        "scores": {"selected": score(p, ex)},
        "experiment": "A",
    }
    assert next(iter(matched([row], [ex], "A")))["dmse"] == 0.0
    with pytest.raises(ValueError):
        list(matched([row], [Example(s, p + 0.03, 1.0, name)]))
    with pytest.raises(ValueError):
        list(matched([row], [ex], "B"))
    with pytest.raises(ValueError):
        list(matched([row], [ex, ex]))
    with pytest.raises(ValueError):
        list(matched([dict(row, scored=False)], [ex]))
