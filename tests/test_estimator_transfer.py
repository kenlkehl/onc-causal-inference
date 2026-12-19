import itertools

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.linalg import eigh

from oci.estimator_lab.signs import estimate, screen
from scripts.estimator_lab.pretrain import FactualLoss
from scripts.estimator_lab.repeat import eigen


@pytest.mark.parametrize("n,p", [(7, 1), (63, 5), (64, 5), (65, 4), (561, 8)])
def test_exhaustive(n, p):
    rng = np.random.default_rng(n)
    x = rng.choice([-1, 1], (n, p))
    h = rng.choice([-1, 1], (n, 3))
    for order in [1, 2, 3]:
        terms = [i for d in range(1, order + 1) for i in itertools.combinations(range(p), d)]
        matrix = np.column_stack([x[:, i].prod(1) for i in terms])
        value, ix = screen(x, h, order)
        np.testing.assert_array_equal(np.abs(value), np.abs(matrix.T @ h).max(0))
        for j in range(h.shape[1]):
            var = ix[j, ix[j] >= 0]
            assert len(var) <= order
            assert x[:, var].prod(1) @ h[:, j] == value[j]


def test_threshold_search():
    rng = np.random.default_rng(930)
    x = rng.choice([-1.0, 1.0], (460, 9))
    h = x[:, [0, 7, 8]].prod(1)
    h[:40] *= -1.0
    q = rng.choice([-1.0, 1.0], (302, 9))
    pred = estimate(x, h, q)
    np.testing.assert_allclose(pred[:, 0], (380.0 / 460.0) * q[:, [0, 7, 8]].prod(1))
    with pytest.raises(ValueError):
        estimate(x, h / 2.0, q)


def test_repeated_components():
    m = torch.tensor([[1.0, 0.6], [0.6, 1.0]], dtype=torch.float64)
    cross = torch.tensor([[0.8, 0.3], [0.3, 0.6]], dtype=torch.float64)
    v, e = eigen(m, cross, 2, 0.3, steps=3)
    target = eigh(cross.numpy(), m.numpy() + 0.3 * np.eye(2))
    np.testing.assert_allclose(e.numpy(), target[0][::-1])
    np.testing.assert_allclose(
        v.T @ (m + 0.3 * torch.eye(2, dtype=m.dtype)) @ v, np.eye(2), atol=1.0e-7
    )


def test_observed_heads():
    torch.manual_seed(71)
    net = FactualLoss(5, 3)
    pars = torch.randn((7, 5))
    j = torch.arange(7) % 3
    treatment = torch.arange(7) % 2
    data = torch.column_stack([treatment, 1.0 - treatment])
    loss = net(pars, data, j)
    a, base, change = (net.layer(pars) + net.head(pars)).chunk(3, 1)
    y = base + (treatment[:, None] - 0.5) * change
    expected = F.binary_cross_entropy_with_logits(
        y[torch.arange(7), j], data[:, 1]
    ) + F.binary_cross_entropy_with_logits(a[torch.arange(7), j], data[:, 0])
    torch.testing.assert_close(loss, expected)
