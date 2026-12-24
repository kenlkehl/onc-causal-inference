"""Regression checks for marginal RMST support, ties, and Poisson tails."""

import numpy as np
import pytest

from oci.swarm_pipeline import round3_components as r3
from oci.swarm_pipeline import unified_v3 as u


def _support(t, ev, horizon, arm):
    """The other arm always reaches the horizon."""
    n = len(t)
    return u._check_conditional_rmst_support_and_bounds(
        None,
        np.repeat([arm, 1 - arm], n),
        np.r_[t, np.ones(n)],
        np.r_[ev, np.zeros(n, dtype=np.int8)],
        horizon=horizon,
    )


@pytest.mark.parametrize("horizon", [100.0, 365.0])
@pytest.mark.parametrize("arm", [0, 1])
def test_deaths_do_not_shorten_marginal_followup(horizon, arm):
    # One dropout followed by complete observed mortality.
    t = np.r_[0.10, np.full(49, 0.55)]
    ev = np.r_[0, np.ones(49, dtype=np.int8)]
    lo, hi, g, failed = u._compute_sharp_rmst_bounds(t, ev, horizon=horizon)
    assert (lo, hi, g) == pytest.approx((0.55 * horizon, 0.55 * horizon, 0.98))
    assert not failed
    complete = _support(t, ev, horizon, arm)
    assert not complete["support_failed"]
    assert complete["max_supported_horizon_by_arm"][f"arm{arm}"] == horizon

    # The four observed survivors reflect high mortality with little censoring.
    t = np.r_[0.10, np.full(15, 0.70), np.ones(4)]
    ev = np.r_[0, np.ones(15, dtype=np.int8), np.zeros(4, dtype=np.int8)]
    sparse = _support(t, ev, horizon, arm)
    assert sparse["rmst_n_at_risk_h"][f"arm{arm}"] == 4
    assert sparse["rmst_g_km_h_minus"][f"arm{arm}"] == pytest.approx(0.95)
    assert not sparse["support_failed"]
    assert sparse["max_supported_horizon_by_arm"][f"arm{arm}"] == horizon

    # With the same four survivors but no deaths, censoring depleted follow-up.
    lost = _support(t, np.zeros_like(ev), horizon, arm)
    assert lost["marginal_failed"]
    assert lost["max_supported_horizon_by_arm"][f"arm{arm}"] == pytest.approx(0.70 * horizon)


def test_low_censor_survival_is_still_a_separate_safeguard():
    # A single late death cannot repair the loss of 99% of the original risk set.
    t = np.r_[np.full(99, 0.2), 0.8]
    ev = np.r_[np.zeros(99, dtype=np.int8), 1]
    d = _support(t, ev, 100.0, 1)
    assert d["marginal_failed"]
    assert d["max_supported_horizon_by_arm"]["arm1"] == pytest.approx(20.0)


@pytest.mark.parametrize("horizon", [365.0, 2555.0, 121.67])
@pytest.mark.parametrize("direction", [np.inf, -np.inf])
def test_tied_deaths_and_withdrawals_are_stable_to_one_ulp(horizon, direction):
    wall = 0.55 * horizon
    t = np.repeat([wall, np.nextafter(wall, direction)], 24) / horizon
    ev = np.repeat([0, 1], 24)
    lo, hi, g, failed = u._compute_sharp_rmst_bounds(t, ev, horizon=horizon)
    assert (lo / horizon, hi / horizon) == pytest.approx((0.55, 0.775))
    assert failed and g == 0.0
    assert r3.km_censor_survival_at(t, ev, 0.55) == 0.0
    d = _support(t, ev, horizon, 1)
    assert d["marginal_failed"]
    assert d["max_supported_horizon_by_arm"]["arm1"] == pytest.approx(wall)
    gate = r3.eval_g3_weibull4_wall_gate(
        t, ev, np.ones(96), np.zeros(96),
        pop_weight=0.3, horizon=horizon,
        m_tot=288, m_b1=240, m_b2_lrt=528, m_b2_comp=288,
        compute_sharp_fn=lambda t, ev, h: u._compute_sharp_rmst_bounds(t, ev, horizon=h),
        compute_manski_fn=lambda t, ev, h: u._compute_manski_rmst_bounds_stratum(t, ev, horizon=h),
    )
    assert gate["hit"] and gate["g_tc"] == gate["g_h"] == 0.0
    assert gate["t_supported_eff"] == pytest.approx(wall)


def test_grouped_withdrawals_count_once_and_resolve_distinct_events():
    ev = np.array([1, 0, 0, 1, 0])
    t = np.array([0.5, 0.5, 0.5 + 5e-13, 0.5 + 2e-12, 1.0])
    # One event leaves four, two withdraw, then a distinct later event leaves one.
    times, g = r3._km_censor_curve(t, ev)
    np.testing.assert_array_equal(times, [0.5])
    np.testing.assert_array_equal(g, [0.5])
    assert r3.km_censor_survival_at(t[::-1], ev[::-1], 1.0) == 0.5
    lo, hi, g_end, failed = u._compute_sharp_rmst_bounds(t, ev, horizon=1.0)
    assert not failed and g_end == 0.5
    assert lo == hi == pytest.approx(0.7)


def test_poisson_mean_roundoff_is_clamped_only_at_zero():
    assert r3._poisson_upper_tail_p(1, -1e-16) == 0.0
    assert r3._poisson_upper_tail_p(0, -1e-16) == 1.0
    assert r3._poisson_upper_tail_p(1, 1e-16) == pytest.approx(1e-16, abs=1e-28)
