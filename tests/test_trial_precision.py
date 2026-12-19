from itertools import product

import numpy as np
import pytest

from oci.representation_lab import randomized_audit as audit
from scripts.estimator_lab import transport_trial as trial
from scripts.estimator_lab import trial_precision as panel


def test_moments_match_every_possible_output():
    rng = np.random.default_rng(51205)
    n = 4
    e = np.array([0.73, 0.52, 0.35, 0.9])
    u, v, b, g, r = rng.uniform(0.05, 0.95, size=(5, n, 2))
    fit = audit.fixed(u, v, e, anchor=b, count=2, grouping=g)
    states = np.array(list(product([0, 1], repeat=n * 2)))
    a, y = states[:, :n], states[:, n:]
    p = r[np.arange(n), a]
    w = np.prod(np.where(a, e, 1 - e) * np.where(y, p, 1 - p), axis=1)
    pred = panel.batch(fit, a, y)
    d, sd, proxy = panel.moments(fit, r, r * (1 - r))
    np.testing.assert_allclose(w @ pred, d, atol=1e-12)
    np.testing.assert_allclose(np.sqrt(w @ ((pred - d) ** 2)), sd)
    assert np.all(proxy >= sd - 1e-12)
    panel.check_loss(fit, u, v, r, d)
    reverse = audit.fixed(v, u, e, anchor=b, count=2, grouping=g)
    np.testing.assert_allclose(panel.batch(reverse, a, y), -pred, atol=1e-12)


@pytest.mark.parametrize("ot", ["binary", "continuous", "rmst"])
def test_external_audit_preserves_means_units_and_variances(ot):
    n, offset = 512, 7
    rng = np.random.default_rng(8080)
    source = trial.make(rng.normal(size=(n + offset + 8, 70)), n, 2, "step2")
    outcomes = trial.observe(source, n, 2, ot, True)
    a, y, var = panel.conditional(source, n, offset, 2, ot, outcomes, 20000)
    assert a.shape == y.shape == (20000, 8)
    truth = outcomes.target[offset:]
    for arm in range(2):
        errs = np.where(a == arm, (y - truth[:, arm]) / np.sqrt(var[:, arm]), np.nan)
        np.testing.assert_allclose(np.nanmean(errs, axis=0), 0, atol=0.05)
        if ot == "continuous":
            # The original t noise can have infinite fourth moment. Check
            # each conditional SD analytically and pool only the MC check.
            rate = source.means[n + offset :, arm]
            np.testing.assert_allclose(
                np.sqrt(var[:, arm]), outcomes.unit * (0.6 + 0.8 * rate)
            )
            np.testing.assert_allclose(np.nanmean(errs**2), 1, atol=0.06)
        else:
            np.testing.assert_allclose(np.nanmean(errs**2, axis=0), 1, atol=0.12)
    same = trial.observe(source, n, 2, ot, False)
    a2, y2, v2 = panel.conditional(source, n, offset, 2, ot, same, 20000)
    assert np.array_equal(a, a2) and np.array_equal(y, y2) and np.array_equal(var, v2)


def test_predictions_cannot_see_query_responses():
    rng = np.random.default_rng(19531)
    u, v = rng.random((2, 12, 2))
    fit = audit.fixed(u, v, 0.5)
    before = fit.coefficient.copy()
    a = rng.integers(0, 2, size=(3, 12))
    ret = panel.batch(fit, a, rng.random(a.shape))
    u[:] = 0
    v[:] = 1
    delta = panel.batch(fit, a, rng.random(a.shape))
    assert np.array_equal(before, fit.coefficient) and not np.array_equal(delta, ret)
