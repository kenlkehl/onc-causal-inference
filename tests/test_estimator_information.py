"""The optional shrinkage is shared exactly by training and prediction."""

import numpy as np
import pytest
import torch

from oci.estimator_lab import information
from oci.estimator_lab.adaptive import NAMES, candidates
from oci.estimator_lab.network import channel_weights
from oci.estimator_lab.study import Study
from scripts.estimator_lab.fit import gate


def bank():
    rng = np.random.default_rng(239)
    x = rng.normal(size=(360, 6))
    a = rng.integers(2, size=330)
    y = x[:330, 0] + a * (x[:330, 1] + x[:330, 2]) + rng.normal(size=len(a))
    return candidates(Study(x[:330], a, y, x[330:], "continuous")), y


def test_diagnostic_layout_matches_candidates():
    b, y = bank()
    d = b.features
    assert len(NAMES) == 14 and NAMES[2] == "common"
    assert len(d) == 120
    z, cut = information.diagnostics(d)
    assert np.exp(d[3]) == pytest.approx(len(y))
    assert np.exp(d[4]) == pytest.approx(6)
    s = (b.anchors[:, 1] - b.anchors[:, 0]).std(0) / y.std()
    np.testing.assert_allclose(d[76:90], s, atol=1.0e-12)
    assert cut == pytest.approx(np.sqrt(2.0 * np.log(7)))
    assert z[1] < 1.0e-8
    assert z[4] > 1.0
    with pytest.raises(ValueError):
        information.diagnostics(d[:-1])


def test_less_overlap_gives_more_shrinkage_but_mean_channels_unchanged():
    d = np.zeros((3, 120))
    d[:, 7] = np.log([30, 150, 1500])
    d[:, 4] = np.log(500)
    d[:, 6] = 0.1
    d[:, 76:90] = 0.4
    _, scale = information.transform(d, "soft4")
    assert np.all(scale[:, 2] == 1)
    assert 0.01 < scale[0, 6] < scale[1, 6] < scale[2, 6] < 1.0
    w = np.full((4, 14), 1.0 / 14)
    out = information.apply(w, scale[0])
    np.testing.assert_array_equal(w[:3], out[:3])
    np.testing.assert_allclose(out.sum(1), 1.0)
    assert out[3, 2] > w[3, 2] and out[3, 6] < w[3, 6]
    assert (out >= 0).all()


@pytest.mark.parametrize("rule", information.RULES)
def test_weight_gradients_and_loader_agree(rule):
    torch.manual_seed(6136)
    x = np.random.default_rng(6140).uniform(size=(6, 120))
    x[:, 7] = np.log(35)
    features, mult = information.transform(x, rule)
    net = torch.nn.Linear(features.shape[1], 56)
    z = torch.as_tensor(features, dtype=torch.float32)
    w = gate(z, net, None if mult is None else torch.as_tensor(mult, dtype=torch.float32))
    (w[:, 3, 5] ** 2).sum().backward()
    assert torch.isfinite(net.weight.grad).all() and torch.count_nonzero(net.weight.grad) > 0
    model = {
        "shrinkage": rule,
        "count": 1,
        "center": np.zeros(z.shape[1]),
        "sd": np.ones(z.shape[1]),
        "names": NAMES,
        "W0_0": net.weight.detach().numpy().T,
        "b0_0": net.bias.detach().numpy(),
        "layers0": 1,
    }
    loaded = np.stack([channel_weights(row, model) for row in x])
    np.testing.assert_allclose(w.detach().numpy(), loaded, atol=2.0e-7)
