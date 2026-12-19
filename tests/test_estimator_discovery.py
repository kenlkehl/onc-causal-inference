"""No target concepts are specified when fitting these transforms."""

import numpy as np
import pytest
import torch

from scripts.estimator_lab.cross_stream import calculate_event_loss, event_targets
from scripts.estimator_lab.dictionary import dictionary, moments


def test_discover_predictable_coordinates():
    # The representation is a full mixture. Other measurements carry
    # evidence for its axes, including redundant measurements and nulls.
    rng = np.random.default_rng(9277)
    n = 6000
    d = 7
    x = rng.normal(size=(n, d))
    mix = np.linalg.qr(rng.normal(size=(d, d)))[0]
    z = x @ mix
    repeated = np.tile(x, (1, 5)) + rng.normal(scale=0.2, size=(n, 5 * d))
    noise = rng.normal(size=(n, 20))
    y = np.column_stack([repeated, noise])
    y[rng.random(y.shape) < 0.07] = np.nan
    y = np.column_stack([y, np.full(n, np.nan), np.ones(n)])
    c, v, ns = moments(y, z)
    assert np.isfinite(c).all()
    np.testing.assert_array_equal(c[-2:], 0)
    assert ns[-2] == 0 and ns[-1] == n
    score = np.linalg.norm(c, axis=1) / np.sqrt(np.maximum(1.0, ns * v))
    directions = dictionary(c, score, k=d)
    aligned = np.abs(mix @ directions)
    assert (aligned.max(0) > 0.99).all() and (aligned.max(1) > 0.99).all()
    with pytest.raises(ValueError, match="no stable"):
        dictionary(np.zeros((2, 3)), np.ones(2))


def test_no_rescaling_on_new_diseases(tmp_path):
    rng = np.random.default_rng(71)
    x = rng.normal(size=(51, 7))
    x[:, 2] = np.nan
    x[:, 3] = np.r_[np.full(29, 1.0), rng.normal(size=22)]
    rows = np.arange(29)
    np.save(tmp_path / "first.npy", x)
    x[29:] *= 1e3
    np.save(tmp_path / "second.npy", x)
    y, w = event_targets(tmp_path / "first.npy", rows)
    b, c = event_targets(tmp_path / "second.npy", rows)
    np.testing.assert_array_equal(y, b)
    np.testing.assert_array_equal(w, c)
    assert y.shape == (29, 5) and (w > 0).all()


def test_no_event_label_at_inference():
    y = torch.tensor([[1.0, float("nan")], [2.0, 0.0]])
    x = torch.ones_like(y, requires_grad=True)
    loss = calculate_event_loss(x, y, torch.tensor([1.0, 2.0]))
    loss.backward()
    assert loss.item() == pytest.approx(0.75)
    assert x.grad[0, 1] == 0 and x.grad[1, 0] != 0
