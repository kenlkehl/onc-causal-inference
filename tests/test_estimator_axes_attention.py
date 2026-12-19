"""Numerical and data separation checks for the learned neighborhood model."""

import pytest
import torch

from oci.learned_axes.attention import Axis, Config, align, value
from oci.learned_axes.context import INPUT, Neighborhoods
from oci.learned_axes.target import associations, trial_kernel
from oci.note_learning.utility import WIDTH, pair_moments


class FrozenUtility:
    def __init__(self):
        self.center = torch.zeros(WIDTH)
        self.scale = torch.ones(WIDTH)

    def predict(self, stats):
        shape = (len(stats), 2, 3, 3)
        g = stats.new_zeros(shape)
        g[:, 0, 0, 0] = torch.sigmoid(stats[:, 0])
        return g


def sample(n=27, p=13, neighbors=5):
    torch.manual_seed(765)
    x = torch.randn(n, p, 3)
    x[:, 2, 0] = x[:, 1, 0]
    profile = torch.randn(p, WIDTH)
    graph, z = Neighborhoods.fit(
        x, profile, torch.ones(p, dtype=torch.bool), FrozenUtility(), rank=8, neighbors=neighbors
    )
    return x, graph, z


def test_targets_match_explicit_three_channel_moments():
    torch.manual_seed(758)
    h = torch.randn(30, 5, dtype=torch.float64)
    w = torch.randn(30, 12, dtype=torch.float64)
    x = torch.randn(30, 7, 3, dtype=torch.float64)
    g = trial_kernel(w, h)
    moments = torch.einsum("npr,bnm,mps->pbrs", x, g, x)
    torch.testing.assert_close(moments, pair_moments(x, w, h), atol=2e-13, rtol=2e-13)
    torch.testing.assert_close(g, trial_kernel(w + torch.randn(12), h))
    with pytest.raises(ValueError):
        trial_kernel(w[:, :5], h)


def test_alignment_has_unit_variance_and_respects_the_requested_angle():
    x, graph, z = sample()
    net = Axis(Config(dropout=0.0))
    w = net(graph.features, graph.corr)
    cols = graph.transform(x, w, chunk=2)
    torch.testing.assert_close(cols.std(0, correction=0), torch.ones(w.size(0)))
    dot = (cols * z[:, graph.indices[:, 0]]).mean(0)
    assert (dot >= 0.799999).all()
    b = align(torch.randn_like(w) * 100, graph.corr, net.config.limit)
    v = graph.transform(x, b)
    assert ((v * z[:, graph.indices[:, 0]]).mean(0) > 0.79999).all()
    torch.testing.assert_close(v[:4], graph.transform(x[:4], b))
    torch.testing.assert_close(v[-3:], graph.transform(x[-3:], b))


def test_factual_loss_shares_gradients_with_direct_patient_calculation():
    x, graph, z = sample()
    net = Axis(Config(dropout=0.0))
    resp = torch.randn(len(x), 16)
    h = torch.randn(len(x), 3)
    k = trial_kernel(resp, h)
    moments = associations(graph, z, k, chunk=2)
    b = net(graph.features, graph.corr)
    y = graph.transform(x, b)
    scores = torch.einsum("ni,bnm,mi->ib", y, k, y)
    est = value(b, moments)
    torch.testing.assert_close(est, scores)
    g1 = torch.autograd.grad(scores.sum(), tuple(net.parameters()), retain_graph=True)
    g2 = torch.autograd.grad(est.sum(), tuple(net.parameters()))
    for v, r in zip(g1, g2, strict=True):
        torch.testing.assert_close(v, r)
        assert torch.isfinite(r).all()
    assert any(v.abs().sum() > 1.0e-6 for v in g1)


def test_neighbor_order_and_reload(tmp_path):
    _, graph, _ = sample()
    net = Axis().eval()
    w = net(graph.features, graph.corr)
    ix = torch.tensor([0, 2, 4, 3, 1])
    torch.testing.assert_close(w[:, ix], net(graph.features[:, ix], graph.corr[:, ix][:, :, ix]))
    p = tmp_path / "weights.pt"
    torch.save(net.record({"id": 4}), p)
    loaded, spec = Axis.load(p)
    assert spec == {"id": 4} and not loaded.training
    torch.testing.assert_close(w, loaded(graph.features, graph.corr))
    with pytest.raises(ValueError):
        loaded(torch.randn(2, 5, INPUT), torch.randn(1, 5, 5))


def test_collinear_measurements_leave_anchor_unchanged():
    f = torch.randn(4, 3, INPUT)
    c = torch.ones(4, 3, 3)
    w = Axis()(f, c)
    torch.testing.assert_close(w.sum(1), torch.ones(4))
    w.sum().backward()
    with pytest.raises(ValueError):
        Axis(Config(limit=0))
