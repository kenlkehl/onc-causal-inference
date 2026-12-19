from dataclasses import replace

import numpy as np
import pytest
import torch

from oci.estimator_lab.study import Study
from oci.learned_study import evidence, search
from oci.learned_study import mixture as m


def matrix(x):
    return torch.stack([x[0], x[2], x[2], x[1]]).reshape(2, 2)


def test_mixture_mean_by_integrating_predictions():
    torch.manual_seed(122)
    x = torch.randn(32, 2, dtype=torch.float64)
    x[:, 1] += 0.7 * x[:, 0]
    x /= x.norm(dim=0)
    y = torch.randn(len(x), dtype=x.dtype)
    k = (x.T @ x)[None]
    r = (x.T @ y)[None]
    prior, _ = m.catalog()
    cov = m.variances(prior.double(), x.new_tensor([[34.0]]))
    weights = x.new_empty(1, 1, len(prior)).normal_()
    reg, p = m.local(m.diagonal(k), r, cov, weights, x.new_ones((1, 1)), x.new_ones(1))
    mean, q, j = m.update(k, r, reg)
    torch.testing.assert_close(q, r)
    torch.testing.assert_close(j, m.diagonal(k))
    means = []
    evidence = []
    for row in cov[0, 0]:
        # Independent Gaussian marginal likelihood in patient space.
        v = matrix(row)
        h = x @ v @ x.T + torch.eye(len(x), dtype=x.dtype)
        u = torch.linalg.solve(h, y)
        means.append(v @ x.T @ u)
        evidence.append(-0.5 * (torch.linalg.slogdet(h)[1] + u @ y))
    prob = torch.softmax(weights[0, 0] + torch.stack(evidence), dim=0)
    torch.testing.assert_close(p[0, 0], prob)
    torch.testing.assert_close(mean[0], prob @ torch.stack(means))


def test_cavity_removal_of_both_slopes():
    torch.manual_seed(26)
    x = torch.randn(65, 16, dtype=torch.float64)
    x[:, 3] = x[:, 5]
    x /= x.norm(dim=0)
    y = torch.randn(len(x), dtype=x.dtype)
    v = torch.randn(8, 2, 2, dtype=x.dtype)
    v = v @ v.transpose(1, 2) + 0.1 * torch.eye(2, dtype=x.dtype)
    packed = torch.stack([v[:, 0, 0], v[:, 1, 1], v[:, 1, 0]], 1)[None]
    prec = m.inverse(packed)[0]
    mean, q, j = m.update((x.T @ x)[None], (x.T @ y)[None], prec)
    flat = m.expand(packed)[0]
    torch.testing.assert_close(
        mean[0], torch.linalg.solve(x.T @ x + torch.linalg.inv(flat), x.T @ y)
    )
    for i in range(8):
        pair = [i, i + 8]
        keep = (torch.arange(16) % 8) != i
        other = x[:, keep]
        h = other @ flat[keep][:, keep] @ other.T + torch.eye(len(x), dtype=x.dtype)
        b = torch.linalg.solve(h, x[:, pair])
        torch.testing.assert_close(b.T @ y, q[0, pair])
        torch.testing.assert_close(b.T @ x[:, pair], matrix(j[0, i]))


@pytest.mark.parametrize("truncate", [False, True])
def test_masking_training_and_arm_exchange(truncate):
    rng = np.random.default_rng(2485)
    x = rng.normal(size=(261, 7))
    x = np.column_stack([x, x[:, 0]])
    a = rng.binomial(1, 0.8, size=235)
    y = rng.normal(size=235) + x[:235, 2] + a * (x[:235, 6] * x[:235, 0] + 0.7)
    data = Study(x[:235], a, y, x[235:], "continuous")
    net = m.Paired(m.Architecture(width=12, truncate=truncate))
    config = search.Budget(10, 18, 28, 56)

    def fit(d):
        return evidence.prepare(d, refine=True, budget=config)

    obs = fit(data)
    b, w = net({k: v[None] for k, v in obs.context.items()})
    loss = obs.apply(b[0], w[0]).square().mean()
    loss.backward()
    for p in net.parameters():
        assert p.grad.isfinite().all() and p.grad.norm() > 0
    z = net.respond(obs)
    swapped = net.respond(fit(replace(data, a=1 - data.a)))
    assert torch.isfinite(z).all()
    torch.testing.assert_close(z, swapped.flip(-1), atol=1.0e-4, rtol=1.0e-4)
    sub = net.respond(fit(replace(data, query=data.query[12:13])))
    torch.testing.assert_close(z[12], sub[0], atol=4.0e-5, rtol=3.0e-5)


def test_extreme_redundancy():
    rng = np.random.default_rng(3233)
    x = np.tile(rng.choice([-1.0, 1.0], (320, 1)), (1, 25))
    a = np.r_[np.ones(5), np.zeros(288)]
    obs = Study(x[:293], a, (x[:293, 0] + 1) / 2, x[293:], "binary")
    pred = m.Paired().predict(obs)
    assert np.isfinite(pred).all() and np.all((pred >= 0) & (pred <= 1))
    assert np.mean(abs(pred[:, 0] - pred[:, 1])) < 0.1
