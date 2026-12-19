from dataclasses import replace

import numpy as np
import pytest

from scripts.estimator_lab import censoring_cases as bank
from scripts.estimator_lab import censoring_stress as panel


def test_restricted_time_integral_and_random_clock():
    rng = np.random.default_rng(8126)
    widths = np.array([0.2, 0.31, 0.49])
    rates = np.array(
        [[0.9, 0.1, 1.3], [0.32, 1.96, 0.01], [0.0, 1.8, 0.0], [0.0, 0.0, 0.0]]
    )
    reference = bank.restrict(rates, widths)
    a = rng.exponential(size=(180000, len(rates)))
    observations = bank.time_draw(a, rates, widths)
    np.testing.assert_allclose(observations.mean(0), reference, atol=0.003)
    assert observations.min() > 0 and observations.max() == 1 and reference[-1] == 1.0
    scale = np.full_like(rates, 0.54)
    np.testing.assert_allclose(bank.restrict(scale, widths), -np.expm1(-0.54) / 0.54)
    np.testing.assert_allclose(
        bank.time_draw(a, scale, widths), np.minimum(a / 0.54, 1.0)
    )


def test_identical_data_for_different_follow_up_until_loss():
    item = bank.generate(3, 1500, "selected", "observed")
    study = item.query.study
    assert np.allclose(item.complete, study.y / study.unit)
    for mode in bank.SCENARIOS:
        compare = bank.generate(3, 1500, "selected", mode)
        other = compare.query.study
        np.testing.assert_array_equal(study.x, other.x)
        np.testing.assert_array_equal(study.a, other.a)
        np.testing.assert_array_equal(compare.complete, item.complete)
        np.testing.assert_array_equal(compare.factual_mean, item.factual_mean)
        np.testing.assert_array_equal(compare.query.target, item.query.target)
        assert np.all(other.y <= study.y)
        assert np.all(other.event <= study.event)
        assert compare.query.labels["gmin"] > 0.0
    ref = bank.generate(0, 1000, "randomized", "pair")
    np.testing.assert_array_equal(ref.query.target[:, 0], ref.query.target[:, 1])


def test_study_is_the_only_fitting_input_and_no_loss_consistency():
    original = bank.generate(2, 185, "randomized", "observed", nq=64, p=9)
    answer = panel.evaluate(original)
    assert len(answer) == len(panel.FITS) * len(panel.APPROACHES)
    for m in panel.FITS:
        results = [a for a in answer if a["regression"] == m]
        np.testing.assert_allclose(
            [r["dmse"] for r in results], results[0]["dmse"], atol=1.0e-8
        )
    full = panel.fit(original.query.study)
    revised = replace(
        original, query=replace(original.query, target=original.query.target * 0.2)
    )
    seen = []

    def frozen(study):
        seen.append(study is original.query.study)
        assert not hasattr(study, "target")
        return full

    changed = panel.evaluate(revised, predictor=frozen)
    assert seen == [True]
    assert changed[0]["dmse"] != answer[0]["dmse"]
    with pytest.raises(ValueError):
        panel.evaluate(original, predictor=lambda _: {})


def test_marginal_truth_with_unobserved_frailty():
    # Rerandomizing many subjects should give noise with mean near zero,
    # including along the observed risk direction.
    item = bank.generate(3, 45000, "selected", "hidden", nq=7, p=10)
    vals = panel.score_responses(
        item.query.study, item.factual_mean, item.complete, item.complete
    )
    assert vals["arm_bias_sq"] < 1.0e-4 and vals["direction_sq"] < 1.0e-4
    assert vals["direction_shift_sq"] == 0
