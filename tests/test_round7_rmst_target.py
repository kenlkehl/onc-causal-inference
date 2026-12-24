"""RMST targeting on artificial complete data and unclipped pseudo-outcomes."""

import numpy as np
import pytest
from scipy.special import logit

from oci.swarm_pipeline import unified_v3 as v3


def _arm(y, m, *, enhanced=True, kind="rmst"):
    return v3._tmle_arm_exact(
        np.asarray(y), np.ones(len(y)), np.asarray(m), np.full(len(y), 0.5),
        outcome_type=kind, post_clip_residual=True, v35_enhanced=enhanced,
    )


@pytest.mark.parametrize("value", [5e-7, 1 - 5e-7])
def test_near_endpoint_score_has_an_interior_root(value):
    y, m = np.full(2, value), np.array([0.2, 0.8])
    old, _, old_res, old_hit = _arm(y, m, enhanced=False)
    assert old_hit and abs(old - value) > 0.14 and old_res > 0.29
    psi, mu, res, hit = _arm(y, m)
    assert not hit and res < 1e-14
    np.testing.assert_allclose(psi, value, atol=1e-15, rtol=0)
    assert np.ptp(logit(mu) - logit(m)) < 1e-8


@pytest.mark.parametrize("value", [1e-4, 1 - 1e-4, 1e-300, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)])
def test_near_endpoint_shift_can_exceed_old_limit(value):
    m = np.full(6, 1.0 if value < 0.5 else 0.0)
    psi, mu, res, hit = _arm(np.full(6, value), m)
    assert hit and res < 1e-14 and 0.0 < psi < 1.0
    if value > 0.5:
        np.testing.assert_allclose(1 - mu, 1 - value, atol=0.0, rtol=2e-12)
    else:
        np.testing.assert_allclose(mu, value, atol=0.0, rtol=2e-12)


def test_target_only_uses_observed_arm_score_but_updates_every_row():
    y = np.array([-0.25, 0.75, 3.0, -2.0])
    a = np.array([1, 1, 0, 0])
    m = np.array([0.1, 0.5, 0.2, 0.9])
    e = np.array([0.25, 0.5, 0.1, 0.5])
    psi, mu, res, hit = v3._tmle_arm_exact(y, a, m, e, outcome_type="rmst", v35_enhanced=True)
    assert not hit and res < 1e-13
    assert abs(np.sum(a * (mu - y) / e)) < 1e-13
    assert np.ptp(logit(mu) - logit(m)) < 1e-13
    np.testing.assert_allclose(psi, mu.mean())
    assert abs(psi - np.average(y, weights=a / e)) > 0.01


@pytest.mark.parametrize(
    "pair,limit,infeasible",
    [
        ([-0.25, 0.25], 0.0, False),
        ([0.75, 1.25], 1.0, False),
        ([-0.01, -0.01], 0.0, True),
        ([1.01, 1.01], 1.0, True),
        ([-1e-9, -1e-9], 0.0, True),
        ([np.nextafter(1.0, 2.0)] * 2, 1.0, True),
    ],
)
def test_limits_distinguish_infeasible_scores_from_endpoints(pair, limit, infeasible):
    psi, mu, res, hit = _arm(pair, [0.2, 0.8])
    assert psi == limit and hit
    np.testing.assert_array_equal(mu, [limit] * 2)
    np.testing.assert_allclose(res, 2.0 * abs(np.mean(pair) - limit), rtol=1e-13, atol=0.0)

    a = np.tile([0, 1, 0, 1], 10)
    y = np.tile([0.5, pair[0], 0.5, pair[1]], 10)
    q = np.full(len(y), 0.5)
    m = np.tile([0.2, 0.2, 0.8, 0.8], 10)
    folds = np.arange(len(a)) // 8
    for reverse in (False, True):
        r = v3._honest_tmle_ate_and_ci(
            1 - a if reverse else a, y, q, q if not reverse else m, m if not reverse else q,
            folds, outcome_type="rmst", eta_clip=0.01, post_clip_residual=True,
            use_rmst_boundary_floor=True, alpha0_oof=1 / q, alpha1_oof=1 / q, v35_enhanced=True,
        )
        assert r["tmle_boundary_hit"]
        assert r["tmle_boundary_infeasible"] is infeasible
        np.testing.assert_allclose(r["ate"], (limit - 0.5) * (-1 if reverse else 1))
        np.testing.assert_allclose(r["tmle_score_residual"], res / 2.0, rtol=1e-13, atol=0.0)


@pytest.mark.parametrize("kind", ["binary", "continuous"])
def test_non_survival_arm_updates_unchanged(kind):
    y, m = [0.0, 0.0], [0.2, 0.8]
    old, new = _arm(y, m, enhanced=False, kind=kind), _arm(y, m, kind=kind)
    for x, z in zip(old, new, strict=True):
        np.testing.assert_array_equal(x, z)
