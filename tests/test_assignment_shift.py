from itertools import product

import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab import assignment_shift as shift
from scripts.estimator_lab.replicate_draw import two


def test_exact_expectation_with_paired_noise():
    # Within a draw the second policy shares the first one's random sign.
    r = np.array([2.0, -3.0, 5.0])
    d = np.array([1.0, -4.0, -2.0])
    loading = np.array([4.0, -3.0, 1.0])
    other = np.array([-2.0, 3.0, 2.0])
    rows = []
    for z in product((-1.0, 1.0), repeat=2):
        epsilon = np.asarray(z)[:, None]
        rows.append(shift.attribute(r + epsilon * loading, r + d + epsilon * other))
    avg = pd.DataFrame(rows).mean()
    np.testing.assert_allclose(avg.random_systematic, np.mean(r * r))
    np.testing.assert_allclose(avg.shift_systematic, np.mean(d * d))
    np.testing.assert_allclose(avg.reinforcement, 2 * np.mean(r * d))
    np.testing.assert_allclose(avg.random_variance, np.mean(loading**2))
    np.testing.assert_allclose(avg.selected_variance, np.mean(other**2))
    np.testing.assert_allclose(avg.shift_variance, np.mean((other - loading) ** 2))
    np.testing.assert_allclose(
        avg.selected_mse - avg.random_mse,
        np.mean((r + d) ** 2 + other**2 - r**2 - loading**2),
    )
    assert avg.shift_mse > avg.shift_systematic


def test_removing_a_bias_reduces_error_despite_shift():
    random = np.array([[-1.0, 2.0], [-1.0, 2.0]])
    exact = shift.attribute(random, np.zeros_like(random))
    assert exact["shift_systematic"] == exact["random_systematic"] == 2.5
    assert exact["reinforcement"] == -5.0
    assert exact["selected_mse"] == 0.0
    noise = shift.attribute(np.zeros_like(random), np.array([[0.5, -0.5], [-0.5, 0.5]]))
    assert noise["shift_systematic"] == -0.25


def test_means_personalization_and_arms_match_repetition():
    rng = np.random.default_rng(2109)
    target = rng.normal(size=(32, 2))
    r, s = rng.normal(size=(2, 2, 32, 2))
    unit = 8.7
    base = two(*r, target, unit)
    obs = two(*s, target, unit)
    rows = list(shift.decompose((r - target) / unit, (s - target) / unit))
    assert len(rows) == 9
    for row in rows:
        channel = row["channel"]
        key = {"patient": "", "mean": "mean_", "within": "within_"}[row["part"]]
        np.testing.assert_allclose(row["random_mse"], base[channel][key + "mse"])
        np.testing.assert_allclose(
            row["random_systematic"], base[channel][key + "persistent"]
        )
        np.testing.assert_allclose(row["selected_mse"], obs[channel][key + "mse"])
        np.testing.assert_allclose(
            row["selected_variance"], obs[channel][key + "noise"]
        )
        np.testing.assert_allclose(
            row["random_systematic"] + row["shift_systematic"] + row["reinforcement"],
            obs[channel][key + "persistent"],
        )


def block(policy):
    design = dict(
        zip(shift.TAGS, ("abc", "pair", 1, "binary", "small", "none"), strict=True)
    )
    return (
        {**design, "policy": policy, "horizon": None},
        (True, True),
        {"a": np.full((2, 5, 2), 0.02 if policy == "random" else 0.03)},
        np.zeros((5, 2)),
        1.0,
    )


def test_require_all_four_and_matched_truth():
    left = block("random")
    right = block("observed")
    covered, rows = shift.matched(left, right, ["a"])
    assert covered["both"] and len(rows) == 9
    key, _, errs, true, h = right
    missing, empty = shift.matched(left, (key, (False, True), {}, true, h), ["a"])
    assert not missing["both"] and not empty
    with pytest.raises(ValueError):
        shift.matched(right, left, ["a"])
    with pytest.raises(ValueError):
        shift.matched(left, right, ["a", "b"])
    with pytest.raises(ValueError):
        shift.matched(left, (key, (True, True), errs, true + 1.0, h), ["a"])
    with pytest.raises(ValueError):
        shift.matched(left, (key, (True, True), errs, true, h * 2), ["a"])
    df = pd.DataFrame([{**covered, **row} for row in rows])
    summary = shift.summarize(pd.concat([df, df, df.assign(ot="continuous")]), [])
    b = summary.query('part=="mean" and channel=="t" and ot=="binary"').iloc[0]
    v = summary.query('part=="mean" and channel=="t" and ot=="continuous"').iloc[0]
    assert b.cases == 2 and b.selected_rmse == pytest.approx(3.0)
    assert v.cases == 1 and v.shift_systematic == pytest.approx(0.0001)


@pytest.mark.parametrize(
    "other", [np.ones((2, 4)), np.ones((1, 3)), np.full((2, 3), np.nan)]
)
def test_reject_different_people_and_invalid_input(other):
    with pytest.raises(ValueError):
        shift.attribute(np.ones((2, 3)), other)
