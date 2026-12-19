"""Quantity models are one-patient functions with a matched ablation."""

import numpy as np
import pytest
import torch

from oci.representation_lab import quantity, windows


def sample():
    return windows.Windows(
        np.arange(4, 64, dtype=np.int16).reshape(5, 12),
        np.array([1.0, 420.0, 113.0, 1.9, 6.1]),
        np.array([-17.0, -16.0, -39.0, -22.0, -1.0]),
        np.array([0, 2, 2, 5]),
    )


def build(visible):
    torch.manual_seed(361)
    net = quantity.Quantities(quantity.Shape(80, visible, dim=16, width=32, slots=12))
    return net.eval()


def test_masked_control_and_scalar_response():
    masked = build(False)
    value = build(True)
    for param, other in zip(masked.parameters(), value.parameters(), strict=True):
        torch.testing.assert_close(param, other)
    ix = np.arange(3)

    def evaluate(net):
        before = sample()
        after = sample()
        after.amount[:2] = [11.0, 58.0]
        return [
            quantity.predict(net, quantity.Store(w, 80, "cpu"), ix, 2)
            for w in (before, after)
        ]

    torch.testing.assert_close(*evaluate(masked))
    x, y = evaluate(value)
    assert not torch.allclose(x[0], y[0])
    torch.testing.assert_close(x[1:], y[1:])


def test_patient_independence_empty_records_and_permutation_equivariance():
    net = build(True)
    store = quantity.Store(sample(), 80, "cpu")
    full = quantity.predict(net, store, np.arange(3), 3)
    ix = np.array([2, 0, 1, 2])
    separate = quantity.predict(net, store, ix, 1)
    torch.testing.assert_close(full[ix], separate, atol=2.0e-6, rtol=1.0e-5)
    assert torch.isfinite(full).all()
    with pytest.raises(ValueError):
        quantity.predict(net.train(), store, np.arange(3), 3)


def test_gradients_and_padding():
    s = quantity.Shape(80, True, dim=16, width=32, slots=12)
    net = quantity.Supervised(s)
    e = torch.randn(80, 16)
    net.reader.initialize(e)
    store = quantity.Store(sample(), 80, "cpu")
    y = net(store.batch(np.array([2, 0, 1])))
    assert y.shape == (3, 96)
    y.square().mean().backward()
    for tensor in net.parameters():
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
    assert torch.count_nonzero(net.reader.values[0].weight.grad) > 0
    assert torch.count_nonzero(net.reader.tokens.weight[0]) == 0
    with pytest.raises(ValueError):
        net.reader.initialize(torch.ones((32, 32)))
