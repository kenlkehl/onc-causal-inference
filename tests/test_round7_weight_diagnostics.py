"""Read-only checks on finite-sample weight and overlap diagnostics."""

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as u


@pytest.mark.parametrize(
    ("n", "minority", "cap"),
    [(1600, 800, 1500), (400, 200, 51), (1000, 1, 99), (130, 7, 98)],
)
def test_mmd_cap_keeps_the_same_patients_after_treatment_reversal(n, minority, cap):
    rows = np.arange(n)
    a = (
        (rows % 2).astype(float)
        if minority * 2 == n
        else (rows < minority).astype(float)
    )
    x = np.sin(1.231 * rows)[:, None]
    e = 0.5 + np.cos(rows) * 0.125

    def diag(treatment, p):
        return u._compute_full_adjustment_balance_diagnostics(
            x, ["x"], treatment, p, max_mmd_n=cap, symmetric_cap=True
        )

    left = diag(a, e)
    right = diag(1 - a, 1 - e)
    assert left["balance_mmd_n_used"] == right["balance_mmd_n_used"] == cap
    for key in ("balance_max_smd_all", "balance_rbf_mmd2", "balance_rbf_mmd2_z"):
        assert np.isfinite(left[key])
        assert left[key] == pytest.approx(right[key], abs=1e-11, rel=1e-11)
    assert left["ess_arm0"] == pytest.approx(right["ess_arm1"])


def _estimate(a, y, base0, base1, w0, w1, ot):
    return u._honest_tmle_ate_and_ci(
        a,
        y,
        np.full(len(y), np.mean(a)),
        base0,
        base1,
        np.arange(len(y)) % 5,
        outcome_type=ot,
        eta_clip=0.01,
        alpha0_oof=w0,
        alpha1_oof=w1,
        report_target_sensitivity=True,
        relative_continuous=True,
    )


def test_intercept_normalization_invariant_to_weight_scale_with_severe_imbalance():
    a = np.arange(400) < 20
    y = a * np.tile([-1.0, 1.0], 200)
    z = np.zeros(400)
    results = [
        _estimate(a.astype(float), y, z, z, z + 1 / 0.95, z + w, "continuous")
        for w in (5.0, 10.0, 20.0, 40.0)
    ]
    for r, w in zip(results, (5.0, 10.0, 20.0, 40.0), strict=True):
        assert r["ate"] == 0.0
        assert r["target_factor1"] == pytest.approx(20 / w)
        assert r["target_factor0"] == pytest.approx(1.0)
        assert r["se_fixed_target"] == pytest.approx(np.sqrt(20 * 20**2 / (400 * 399)))
        # The influence function and decision interval remain separately available.
        assert r["se_eif_raw"] / r["se_fixed_target"] == pytest.approx(w / 20.0)


@pytest.mark.parametrize("outcome", ["binary", "rmst"])
def test_bounded_interior_normalization_uses_the_link_derivative(outcome):
    a = np.tile([0.0, 1.0, 0.0, 1.0], 25)
    w0 = np.full(100, 2.0)
    w1 = np.full(100, 2.0)
    m0 = np.full(100, 0.5)
    m1 = 0.01 + 0.49 * a
    y = np.tile([0.0, 0.0, 1.0, 1.0], 25)
    r = _estimate(a, y, m0, m1, w0, w1, outcome)
    assert r["target_factor1"] == pytest.approx((0.25 + 0.0099) / 0.5)
    assert r["target_factor0"] == pytest.approx(1.0)
    s = _estimate(1 - a, y, m1, m0, w1 * 1.9, w0 * 0.6, outcome)
    assert r["ate"] == pytest.approx(-s["ate"], abs=1e-11)
    assert r["se_fixed_target"] == pytest.approx(s["se_fixed_target"])
    assert r["target_factor0"] == pytest.approx(0.6 * s["target_factor1"])


def test_no_interior_linearization_for_boundary():
    z = np.zeros(100)
    assert all(
        v is None
        for v in u._target_linearization(
            z, z, z + 2, z + 2, z, z, bounded=True, boundary=True
        ).values()
    )
