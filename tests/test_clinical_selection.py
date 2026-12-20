from dataclasses import replace

import numpy as np
import pytest

from scripts.estimator_lab import clinical_selection as design
from scripts.estimator_lab import reader_trials as sim
from scripts.estimator_lab.reader_eval import oracle_id, study_id


def example():
    rng = np.random.default_rng(521367)
    x = rng.normal(size=(1150, 78))
    x[rng.uniform(size=x.shape) < 0.01] = np.nan
    return sim.ranks(x, 1000)


def test_disjoint_assignment_changes_nothing_else():
    u = example()
    for i in range(design.REPEATS):
        pair = design.mechanism(u, 1000, 2, "pair", i)
        disjoint = design.mechanism(u, 1000, 2, "separate", i)
        assert pair.policy.mean() == pytest.approx(disjoint.policy.mean())
        assert np.mean(np.abs(pair.policy - disjoint.policy)) > 0.04
        for ot in sim.ENDPOINTS:
            x, y = (sim.observe(s, ot, "random") for s in (pair, disjoint))
            assert study_id(x) == study_id(y)
            z = sim.observe(disjoint, ot, "observed")
            assert oracle_id(x) == oracle_id(z)
            assert (z.treatment != y.treatment).any()
            assert not np.any(np.diff(z.target, axis=1))


def test_assignment_and_units():
    u = example()
    for name in design.LAWS:
        case = design.mechanism(u, 1000, 3, name, 0)
        assert case.policy.mean() == pytest.approx(case.rate)
        assert np.min(case.policy) >= 0.045 and np.max(case.policy) <= 0.955
        draws = [sim.observe(case, ot, "observed") for ot in sim.ENDPOINTS]
        for draw in draws:
            np.testing.assert_array_equal(draw.treatment, draws[0].treatment)
        fair = replace(case, policy=np.full(case.n, case.rate))
        for ot in sim.ENDPOINTS:
            assert design.expected_bias(fair, ot) == pytest.approx(0.0, abs=1.0e-10)
            assert np.isfinite(design.expected_bias(case, ot))
        mu = draws[0].target
        if name == "link":
            odds = mu / (1 - mu)
            assert np.log(odds[:, 1] / odds[:, 0]).std() < 1.0e-8
            assert np.diff(mu, axis=1).std() > 1.0e-6
        if name == "one":
            assert np.diff(mu, axis=1).std() < 1.0e-8
            assert abs(np.diff(mu, axis=1).mean()) > 1.0e-4
        if name == "modifier":
            assert np.diff(mu, axis=1).std() > 1.0e-6
    with pytest.raises(ValueError, match="invalid"):
        design.mechanism(u, 1000, 3, "nope", 0)
