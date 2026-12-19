import numpy as np
import pytest

from oci.estimator_lab.study import Study
from oci.representation_lab.balancing import estimate
from scripts.estimator_lab import balance_study, transport_trial


@pytest.mark.parametrize("endpoint", ["binary", "continuous", "rmst"])
def test_score_is_post_hoc_and_decomposes_every_error(endpoint):
    n = 320
    raw = np.random.default_rng(710).normal(size=(n + 22, 24))
    design = transport_trial.make(raw, n, 5, "step3")
    obs = transport_trial.observe(design, n, 5, endpoint, True)
    study = Study(raw[:n], obs.a, obs.y, raw[n:], endpoint, obs.event, obs.horizon)
    fit = estimate(study)
    values = {k: v.copy() for k, v in fit.levels.items()}
    truth = balance_study.context_target(design, n, 5, endpoint, True, obs)
    if endpoint != "continuous":
        np.testing.assert_allclose(truth / study.unit, design.means[:n])
    scores = balance_study.score(fit, obs.a, truth, obs.unit, -1)
    assert len(scores) == len(balance_study.ESTIMATES)
    for row in scores:
        assert row["ate"] == pytest.approx(
            row["covariates"] + row["noise"] + row["cross"], abs=1.0e-9
        )
        if row["method"] != "naive":
            np.testing.assert_equal(fit.levels[row["method"]], values[row["method"]])
    wrong = transport_trial.observe(design, n, 4, endpoint, True)
    with pytest.raises(AssertionError):
        balance_study.context_target(design, n, 5, endpoint, True, wrong)


def test_incomplete_blocks_refused():
    with pytest.raises(ValueError):
        balance_study.validate(
            {"id": "a", "cohort": 3, "repeat": 1, "cases": []}, "a", 3, 1
        )
