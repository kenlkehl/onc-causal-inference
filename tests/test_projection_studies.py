from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab import projection_population as sim
from scripts.estimator_lab import projection_studies as trial


@pytest.mark.parametrize("i", [0, 5, 10, 15, 20, 23])
def test_raw_and_rotated_views_have_same_measurements(i):
    p = sim.generate(i)
    x = p.covariates["table"]
    v = sim.standardized(x, p.n)
    rot = p.covariates["rotation"]
    rows = np.r_[:32, -32:0]
    np.testing.assert_allclose(
        v[rows] @ v[rows].T, rot[rows] @ rot[rows].T, atol=1.0e-10
    )
    assert p.chance.mean() == pytest.approx(p.rate)
    assert 0.025 < p.chance.min() < p.chance.max() < 0.975
    assert len(p.shared) == p.n + sim.TEST


@pytest.mark.parametrize("ot", trial.OUTCOMES)
def test_matched_draws_and_distinct_response_surfaces(ot):
    p = sim.generate(0)
    for law in sim.LAWS:
        a = sim.observe(p, ot, law, "observed")
        b = sim.observe(p, ot, law, "random")
        np.testing.assert_array_equal(a.target, b.target)
        same = a.treatment == b.treatment
        assert 0.25 < same.mean() < 0.99
        np.testing.assert_allclose(a.response[same], b.response[same])
        d = (a.target[:, 1] - a.target[:, 0]) / a.unit
        assert (np.ptp(d) < 1.0e-10) == (law in ("zero", "common"))
        if ot != "continuous":
            assert (0.0 < a.target).all() and (a.target < a.unit).all()
        if ot == "rmst":
            assert set(a.event) == {0.0, 1.0}
            assert trial.reader_eval.supported(a)


def test_beta_time_has_requested_restricted_mean():
    # Deterministic integration over quantiles and exact mixture weights.
    q = (np.arange(10000) + 0.5) / 10000.0
    for mu in (0.13, 0.49, 0.85):
        shape = np.linspace(0.2, 0.8, 5)[:, None]
        event = sim.followup(mu, shape, 8.0, q, np.ones_like(q))
        observed = shape * mu + (1 - shape * mu) * event.mean(1, keepdims=True)
        np.testing.assert_allclose(observed, mu, atol=1.0e-5)


def test_protocol_covers_all_laws_and_paths_are_unique():
    rows = [
        q
        for k, n in trial.COUNTS.items()
        for i in range(n)
        for q in trial.identities(k, i)
    ]
    assert len(rows) == len({trial.path(Path("tmp"), q) for q in rows})
    assert len(rows) == 6 * 2 * 8 * 2 * 3 + 24 * 6 * 3 * 2
    with pytest.raises(ValueError):
        sim.generate(-1)


def test_scoring_does_not_pass_truth_or_assignment_policy_to_estimator(monkeypatch):
    p = sim.generate(0)
    q = next(trial.identities("new", 0))
    args = trial.generate({p.family: p}, q, Path("unused"))
    calls = []

    def estimate(study, model):
        assert isinstance(study, Study) and model is None
        assert study.n == p.n
        assert study.x.shape[1] == 48 and study.query.shape == (sim.TEST, 48)
        calls.append(study)
        return {k: np.zeros((sim.TEST, 2)) for k in trial.learner.METHODS}, {}

    monkeypatch.setattr(trial.learner, "predict", estimate)
    first = trial.analyze(None, q, args, p.covariates)
    altered = replace(args[0], target=args[0].target + np.array([0.0, 30.0]))
    second = trial.analyze(
        None, q, (altered, 1.0 - args[1], ~args[2], None), p.covariates
    )
    assert len(calls) == 4
    for i in (0, 1):
        for k in ("x", "query", "y", "a"):
            np.testing.assert_array_equal(
                getattr(calls[i], k), getattr(calls[i + 2], k)
            )
    item = {"protocol": "test", "labels": q, "result": first}
    trial.validate(item, q, "test")

    def loss(obs):
        return obs["estimates"]["table"]["scores"]["reference"]["dmse"]

    assert loss(second) > loss(first)
    with pytest.raises(ValueError):
        trial.validate(item, q, "stale")
    del first["estimates"]["rotation"]
    with pytest.raises(ValueError):
        trial.validate(item, q, "test")
