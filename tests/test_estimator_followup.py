import numpy as np
import pytest

from oci.estimator_lab.candidates import make_library
from oci.estimator_lab.censor import adjusted, conditional
from oci.estimator_lab.events import describe
from oci.estimator_lab.interaction import coupled
from oci.estimator_lab.packed import triples
from oci.estimator_lab.study import Study
from scripts.estimator_lab.challenge import nuisance


def test_pathwise_no_censoring():
    rng = np.random.default_rng(784)
    n = 300
    t = rng.uniform(size=n)
    t[:4] = [0.0, 1.0, 0.5, 0.25]
    event = (t < 1.0).astype(float)
    rates = rng.uniform(0.0, 15.0, size=(n, 8))
    rates[0] = 0
    signal, _, weights = adjusted(t, event, rates, np.zeros_like(rates))
    np.testing.assert_allclose(signal, t, atol=1.0e-12)
    np.testing.assert_equal(weights, np.ones(n))
    with pytest.raises(ValueError):
        adjusted(t, event, rates, -np.ones_like(rates))


@pytest.mark.parametrize("correct", ["event", "censor", "both"])
def test_censoring_identity(correct):
    # Integrate over true event times, censoring times, and mass surviving
    # both. Errors are numerical quadrature errors, not sampling noise.
    hazard = np.array([0.9, 0.3, 1.8, 1.2])
    censor = np.array([0.2, 0.7, 1.2, 0.8])
    v, w = np.polynomial.legendre.leggauss(20)
    t = ((v[:, None] + 1.0) / 8 + np.arange(4) / 4.0).T
    elapsed = np.clip(t.reshape(-1, 1) - np.arange(4) / 4.0, 0.0, 0.25)
    survive = np.exp(-elapsed @ (hazard + censor))
    at = np.exp(-(hazard + censor).sum() / 4.0)
    evt = np.r_[np.ones(t.size), np.zeros(t.size + 1)]
    time = np.r_[t.ravel(), t.ravel(), 1.0]
    risk = (survive * np.tile(w / 8, 4)).reshape(4, -1)
    weights = np.r_[(risk * hazard[:, None]).ravel(), (risk * censor[:, None]).ravel(), at]
    h = hazard if correct != "censor" else np.array([3.0, 0.1, 1.0, 5.0])
    g = censor if correct != "event" else np.array([0.8, 1.9, 0.5, 0.03])
    val, _, _ = adjusted(time, evt, np.tile(h, (len(evt), 1)), np.tile(g, (len(evt), 1)))
    target = np.sum(np.exp(-elapsed @ hazard) * np.tile(w / 8, 4))
    assert weights.sum() == pytest.approx(1.0, abs=1.0e-12)
    assert weights @ val == pytest.approx(target, abs=1.0e-11)


def test_crossfit_survival():
    rng = np.random.default_rng(78319)
    n = 1800
    x = rng.normal(size=(n + 7, 9))
    a = rng.integers(0, 2, n)
    t = rng.exponential(np.exp(x[:n, 0] + 0.8 * a))
    c = np.minimum(1.0, rng.exponential(np.exp(0.85 * x[:n, 0] - 0.6 * a)))
    s = Study(x[:n], a, 730.0 * np.minimum(t, c), x[n:], "rmst", t <= c, 730.0)
    f = conditional(s)
    assert np.isfinite(f.signal).all() and all(f.support)
    assert f.max_weight <= 20.0001
    assert 0.0 <= f.low_followup <= 1.0
    assert np.all((f.prediction >= 0.0) & (f.prediction <= 1.0))


def test_joint_candidates_rescue_cancelled_term():
    example = list(nuisance(0))[1]
    s = example.study
    base = make_library(s, s.y)
    aug = coupled(base, s.a, s.y)
    assert aug.terms.shape[1] > base.terms.shape[1]
    y0, y1 = example.target.T
    high = abs(aug.terms[s.n :].T @ (y1 - y0)) / len(y1)
    assert high.max() > 0.15


@pytest.mark.parametrize("n", [64, 133])
def test_wide_correlations(n):
    import itertools

    rng = np.random.default_rng(7733 + n)
    negative = rng.random((n, 9)) < 0.4
    score = rng.random((n, 3)) < np.array([0.4, 0.65, 0.23])
    every = list(itertools.combinations(range(9), 3))
    x = np.stack([(negative[:, ids].sum(1) % 2) for ids in every], 1)
    r = np.corrcoef(x.T, score.T)[:-3, -3:]
    chosen = triples(negative, score, 4)
    keep = {tuple(item) for item in chosen}
    for j in range(3):
        # Different products can have exactly the same contingency table.
        got = np.sort(np.abs([r[every.index(key), j] for key in keep]))
        np.testing.assert_allclose(got[-4:], np.sort(np.abs(r[:, j]))[-4:], atol=1.0e-12)


def test_new_event_with_no_known_labels():
    source = {
        "vitals": [{"day_from_index": -12, "opaque": 0.2}, {"day_from_index": -1, "opaque": 0.45}]
    }
    values = describe(source)
    assert values["v", "opaque", "change"] == pytest.approx(0.25)
    source["vitals"][-1]["day_from_index"] = 2
    with pytest.raises(ValueError):
        describe(source)
