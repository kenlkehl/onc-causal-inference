"""Checks for experiments that combine narrative and anonymous clues."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.estimator_lab import mixed_panel


@pytest.mark.parametrize("law", mixed_panel.LAWS)
def test_mixed_targets_are_multilinear(law, monkeypatch):
    # For uncertain signs compare analytic posterior mean to an exhaustive
    # average over all 2**6 states required by the rule.
    from itertools import product

    rng = np.random.default_rng(190)
    n = 256
    states = np.array(list(product([-1.0, 1.0], repeat=6)))
    x = rng.integers(0, 2, (2 * n, 74)).astype(float)
    x[n:] = x[:n]
    m = rng.uniform(-0.8, 0.8, (n, 6))
    prob = np.prod(0.5 * (1.0 + states[None, :, :] * m[:, None, :]), axis=-1)
    source = SimpleNamespace(truth=np.empty((2 * n, 6)), mean=np.vstack([m, m]))
    monkeypatch.setattr(mixed_panel, "N", n)
    monkeypatch.setattr(mixed_panel, "inputs", lambda i: (x, [], {}))
    monkeypatch.setattr(mixed_panel, "added", lambda i: source)
    exact = 0.0
    for j, row in enumerate(states):
        source.truth[:] = row
        a, t, u = mixed_panel.population(7, law)
        if j == 0:
            group = a
        np.testing.assert_array_equal(group, a)
        exact = exact + t * prob[:, j, None]
    np.testing.assert_allclose(exact, u, atol=1.0e-12)
    for ot in ("binary", "continuous", "rmst"):
        y, targets, unit, event, h = mixed_panel.observe(ot, rng, a, t, u)
        assert np.isfinite(y).all() and unit > 0
        assert (h is not None) == (event is not None) == (ot == "rmst")
        if law == "null":
            np.testing.assert_array_equal(targets[:, 0], targets[:, 1])
        if law == "constant":
            assert np.std(np.diff(targets, axis=1)) < 1.0e-9
