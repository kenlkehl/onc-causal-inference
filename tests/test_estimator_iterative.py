from dataclasses import replace

import numpy as np
import pytest
import torch

from oci.estimator_lab.study import Study
from oci.learned_study import evidence, network, search
from scripts.estimator_lab import neural_moments


def demo(seed=65):
    rng = np.random.default_rng(seed)
    n, p = 240, 7
    x = rng.normal(size=(n, p))
    a = rng.binomial(1, 0.3, size=n)
    y = 0.3 + x[:, 2] + 0.4 * a + 1.3 * (a - 0.5) * x[:, 3] * x[:, 4] * x[:, 5] + rng.normal(size=n)
    return Study(x, a, y, rng.normal(size=(40, p)), "continuous")


def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(981)
        return network.Learner(network.Architecture(4, 12))


def test_gradient_and_load(tmp_path):
    rng = np.random.default_rng(45)
    m = model()
    fits = [evidence.prepare(demo(s)) for s in [445, 721, 5901]]
    x = neural_moments.stack([t.context for t in fits])
    label = neural_moments.stack(
        [evidence.randomized(t, rng.integers(0, 2, 40), rng.normal(size=40)) for t in fits]
    )
    b, w = m(x)
    loss = evidence.risk(b, w, label)
    loss.sum().backward()
    assert loss.shape == (3, 4)
    for param in m.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.norm() > 0
    m.save(tmp_path / "a.pt", source={"pilot": True})
    new = network.load(tmp_path / "a.pt")
    for j, t in enumerate(fits):
        torch.testing.assert_close(new.respond(t), t.apply(b[j], w[j]), atol=1.0e-6, rtol=1.0e-5)


def test_symmetries():
    base = demo()
    m = model()
    y = m.predict(base)
    assert np.std(y[:, 1] - y[:, 0]) > 0.04
    flipped = m.predict(replace(base, a=1 - base.a))
    np.testing.assert_allclose(y, flipped[:, ::-1], atol=1.0e-4)
    measured = m.predict(replace(base, y=278 + 4.5 * base.y))
    np.testing.assert_allclose(278 + 4.5 * y, measured, atol=1.0e-4)
    cols = [1, 0, 2, 6, 5, 3, 4]
    swap = m.predict(replace(base, x=-base.x[:, cols], query=-base.query[:, cols]))
    np.testing.assert_allclose(y, swap, atol=1.0e-4)
    single = m.predict(replace(base, query=base.query[8:9]))
    np.testing.assert_allclose(y[8], single[0], atol=1.0e-5)


def test_duplicate_terms_and_extreme_imbalance():
    rng = np.random.default_rng(1)
    x = rng.choice([-1.0, 1.0], size=(240, 1))
    x = np.tile(x, (1, 18))
    a = np.repeat([0, 1], [5, 235])
    y = (x[:, 0] + 1) * 0.5
    study = Study(x, a, y, x[:12], "binary")
    fit = evidence.prepare(study, budget=search.Budget(18, 18, 18, 18))
    net = model()
    values = net.respond(fit)
    assert torch.isfinite(values).all()
    assert values.max() <= 1 and values.min() >= 0
    assert (values[:, 0] - values[:, 1]).abs().mean() < 0.25
    zero = replace(study, y=np.zeros(len(x)))
    np.testing.assert_allclose(net.predict(zero), 0, atol=1.0e-5)
    with pytest.raises(ValueError):
        network.Architecture(steps=0)
