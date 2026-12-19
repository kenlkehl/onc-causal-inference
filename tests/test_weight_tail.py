from dataclasses import replace

import numpy as np
import pytest

from oci.estimator_lab import censor
from oci.representation_lab import followup, weight_tail
from scripts.estimator_lab import censoring_cases as bank


def expected_difference(h, g, eps):
    # Independent integration over the first event, first loss and survival to
    # the horizon. The augmented-response formula is evaluated at each observation.
    event = (1.0 - eps) * h
    total = event + g
    n = len(h)
    nodes, w = np.polynomial.legendre.leggauss(30)
    t = (np.arange(n)[:, None] + 0.5 + 0.5 * nodes[None, :]) / n
    mass = np.r_[0.0, np.cumsum(total[:-1]) / n][:, None] + total[:, None] * (
        t - np.arange(n)[:, None] / n
    )
    exposure = w[None, :] * 0.5 / n * np.exp(-mass)
    te = np.r_[t.ravel(), t.ravel(), 1.0]
    step = np.r_[np.ones(t.size), np.zeros(t.size + 1)]
    probability = np.r_[
        (event[:, None] * exposure).ravel(),
        (g[:, None] * exposure).ravel(),
        np.exp(-total.mean()),
    ]
    assert np.isclose(probability.sum(), 1)
    x = np.tile(h, (len(te), 1))
    y = np.tile(g, (len(te), 1))

    def obs(limit):
        return censor.adjusted(te, step, x, y, minimum=1 / limit)[0]

    return probability @ (obs(20) - obs(5))


def test_hazard_derivative():
    h = np.array([0.3, 2.3, 0.4, 1.4])
    g = np.array([4.0, 3.0, 1.0, 2.0])
    assert abs(expected_difference(h, g, 0)) < 1.0e-10
    e = 1.0e-4
    difference = (expected_difference(h, g, e) - expected_difference(h, g, -e)) / (
        2 * e
    )
    deriv = weight_tail.sensitivity(h[None], g[None])
    assert deriv[0] > 0
    np.testing.assert_allclose(deriv, [difference], rtol=2.0e-7)
    assert weight_tail.sensitivity(h[None], g[None] * 0.1)[0] == 0
    assert weight_tail.sensitivity(h[None], g[None], light=4, heavy=4)[0] == 0
    with pytest.raises(ValueError):
        weight_tail.sensitivity(h[None], g[None], light=7, heavy=6)


def test_factual_predictions_and_new_patients():
    s = bank.generate(862, 270, "selected", "weak", nq=15, p=11).query.study
    one = weight_tail.signals(s)
    explicit, _ = followup.signals(s)
    np.testing.assert_allclose(one.full, explicit["calibrated"].signal)
    assert np.any(one.full != one.limited)
    q = s.query.copy()
    q[1:] *= -3
    two = weight_tail.signals(replace(s, query=q))
    for k in ("full", "limited", "direction"):
        np.testing.assert_allclose(getattr(one, k), getattr(two, k))
    np.testing.assert_allclose(one.query[0], two.query[0])

    def predict(study, a):
        return {"arms": np.ones((len(study.query), 2)) * study.unit * 0.6}

    out, _ = weight_tail.fits(s, predict)
    res, _ = weight_tail.fits(replace(s, y=s.y / 4, horizon=s.horizon / 4), predict)
    for k in weight_tail.METHODS:
        np.testing.assert_allclose(out[k]["arms"], res[k]["arms"] * 4)


def test_projection_scale_and_per_arm_weights():
    h = np.array([0.1, 0.3, 0.4, 0.2])
    q = np.array([[0.2, 0.3], [0.1, 0.2]])
    s = weight_tail.Signals(h * 0.8, h * 0.3, h, q)
    a = np.array([0, 0, 1, 1])
    updates, diag = weight_tail.adjustment(s, a)
    np.testing.assert_allclose(updates["scaled"], q * 0.5)
    np.testing.assert_allclose(updates["mean"], np.array([[0.1, 0.15], [0.1, 0.15]]))
    assert np.all((updates["shrunk"] > 0) & (updates["shrunk"] < updates["scaled"]))
    assert 0 < diag["arm0"]["weight"] < 1
    rev, _ = weight_tail.adjustment(replace(s, query=q[:, ::-1]), 1 - a)
    for k in updates:
        np.testing.assert_allclose(updates[k], rev[k][:, ::-1])
    with pytest.raises(ValueError):
        weight_tail.adjustment(s, -a)


def test_complete_follow_up():
    s = bank.generate(861, 150, "randomized", "observed", nq=12, p=11).query.study
    one = weight_tail.signals(s)
    np.testing.assert_allclose(one.full, s.y / s.unit)
    updates, _ = weight_tail.adjustment(one, s.a)
    assert all(np.all(v == 0) for v in updates.values())


def test_trial_boundaries_and_archive(tmp_path):
    from scripts.estimator_lab import support_slope as sim

    key = (1188, 180, "selected", "weak")
    item = bank.generate(*key, nq=41, p=13)
    values = sim.fit(item.query.study)
    assert values is not None
    changed = replace(item, query=replace(item.query, target=item.query.target + 99))

    def evaluate(study):
        assert study is item.query.study
        return values

    rows = sim.evaluate(item, predict=evaluate)
    modified = sim.evaluate(changed, predict=evaluate)
    assert rows[0]["dmse"] == pytest.approx(modified[0]["dmse"])
    assert rows[0]["tmse"] != pytest.approx(modified[0]["tmse"])
    p = tmp_path / "data.json"
    stat = {"key": list(key), "lock": "same", "rows": rows}
    sim.atomic(p, {"payload": stat, "sha": sim.checksum(stat)})
    assert len(sim.fetch(p, key, "same")) == 10
    with pytest.raises(ValueError):
        sim.fetch(p, key, "old")
    stat["rows"] = rows[1:]
    sim.atomic(p, {"payload": stat, "sha": sim.checksum(stat)})
    with pytest.raises(ValueError):
        sim.fetch(p, key, "same")
