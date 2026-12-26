"""Unit and end-to-end invariance tests for Round 9 arm-specific calibration (Track A)."""
from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.special import expit, logit

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from oci.swarm_pipeline.arm_calibration import (
    calibrate_arm_predictions,
    calibrate_rmst_midpoint_once,
    project_logit_moment_arms,
)
from oci.swarm_pipeline.schema import FactualStudy
import oci.swarm_pipeline.unified_v3 as uv
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35


def _oracle_ece(mu_true: np.ndarray, mu_hat: np.ndarray, n_bins: int = 10) -> float:
    qs = np.quantile(mu_hat, np.linspace(0.0, 1.0, n_bins + 1))
    ece = 0.0
    for j in range(n_bins):
        m = (mu_hat >= qs[j]) & (mu_hat <= qs[j + 1] if j == n_bins - 1 else mu_hat < qs[j + 1])
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(mu_hat[m] - mu_true[m])))
    return float(ece)


def test_arm_calibration_static_hygiene() -> None:
    repo = Path(__file__).resolve().parents[1]
    arm_file = repo / "oci" / "swarm_pipeline" / "arm_calibration.py"
    src = arm_file.read_text(encoding="utf-8")
    assert "np.empty(" not in src
    report = audit_estimator_source(
        [str(arm_file), str(repo / "oci" / "swarm_pipeline" / "unified_v3.py")]
    )
    assert report.passed and report.violations == [], f"AST hygiene violations: {report}"


def test_stage_a_binary_recalibrates_compressed_skewed_logits() -> None:
    rng = np.random.default_rng(101)
    n_tr, n_q = 400, 300
    eta_true = -1.6 + 1.4 * rng.normal(size=n_tr + n_q)
    p_true = expit(eta_true)
    # Under-confident (compressed) raw model logits + intercept shift
    mu_raw = expit(0.55 * eta_true + 0.45)
    y_tr = (rng.uniform(size=n_tr) < p_true[:n_tr]).astype(np.float64)
    in_folds = np.arange(n_tr, dtype=np.int64) % 3
    w_tr = np.exp(0.25 * rng.normal(size=n_tr))

    res = calibrate_arm_predictions(
        mu_raw[:n_tr],
        y_tr,
        np.ones(n_tr, dtype=bool),
        w_tr,
        in_folds,
        (mu_raw[n_tr:],),
        outcome_type="binary",
    )
    p_cal = res.transformed[0]
    assert res.chosen in ("temperature", "platt", "beta_cal", "regularized_isotonic")
    assert np.all((p_cal > 0.0) & (p_cal < 1.0))

    raw_brier = float(np.mean((mu_raw[n_tr:] - p_true[n_tr:]) ** 2))
    cal_brier = float(np.mean((p_cal - p_true[n_tr:]) ** 2))
    raw_ece = _oracle_ece(p_true[n_tr:], mu_raw[n_tr:])
    cal_ece = _oracle_ece(p_true[n_tr:], p_cal)
    assert cal_brier < 0.5 * raw_brier
    assert cal_ece < 0.5 * raw_ece

    # Small-n guard falls back cleanly to identity
    res_sm = calibrate_arm_predictions(
        mu_raw[:16], y_tr[:16], np.ones(16, dtype=bool), None, None, (mu_raw[n_tr:],), outcome_type="binary"
    )
    assert res_sm.chosen == "identity"


def test_stage_a_continuous_heteroskedastic_and_signed_affine_equivariance() -> None:
    rng = np.random.default_rng(202)
    n_tr, n_q = 400, 300
    x = rng.normal(size=n_tr + n_q)
    mu_true = 2.0 * x + 0.5
    # Attenuated predictions with strong heteroskedasticity + heavy-tailed noise
    mu_raw = 0.60 * mu_true - 0.35
    sd_het = 0.4 + 1.8 * np.abs(x[:n_tr])
    noise = sd_het * rng.standard_t(df=4, size=n_tr) * 0.5
    y_tr = mu_true[:n_tr] + noise
    in_folds = np.arange(n_tr, dtype=np.int64) % 3
    w_tr = np.exp(0.2 * rng.normal(size=n_tr))

    res0 = calibrate_arm_predictions(
        mu_raw[:n_tr], y_tr, np.ones(n_tr, dtype=bool), w_tr, in_folds, (mu_raw[n_tr:],), outcome_type="continuous"
    )
    p0 = res0.transformed[0]
    assert res0.chosen in ("affine_wls", "heteroskedastic_gls_huber", "isotonic_cont")
    raw_rmse = float(np.sqrt(np.mean((mu_raw[n_tr:] - mu_true[n_tr:]) ** 2)))
    cal_rmse = float(np.sqrt(np.mean((p0 - mu_true[n_tr:]) ** 2)))
    assert cal_rmse < 0.4 * raw_rmse

    # Exact affine equivariance for BOTH positive (c > 0) AND negative (c < 0) scales!
    for c, d in ((3.7, -12.5), (-2.9, 8.3), (1e-5, 1e4)):
        res_t = calibrate_arm_predictions(
            c * mu_raw[:n_tr] + d,
            c * y_tr + d,
            np.ones(n_tr, dtype=bool),
            w_tr,
            in_folds,
            (c * mu_raw[n_tr:] + d,),
            outcome_type="continuous",
        )
        assert res_t.chosen == res0.chosen
        expected = c * p0 + d
        scale_ref = max(abs(c) * float(np.std(p0)), 1.0)
        err = float(np.max(np.abs(res_t.transformed[0] - expected))) / scale_ref
        assert err < 1e-10, f"Affine equivariance error for c={c}, d={d}: {err}"


def test_stage_a_rmst_dr_quasi_binomial_convexity_and_unbounded_pseudo_outcomes() -> None:
    rng = np.random.default_rng(303)
    n_tr, n_q = 400, 300
    eta_true = 0.4 + 1.2 * rng.normal(size=n_tr + n_q)
    mu_true = expit(eta_true)
    mu_raw = expit(0.50 * eta_true - 0.30)
    # Simulated DR RMST pseudo-outcomes that legitimately exit [0, 1]!
    y_dr = mu_true[:n_tr] + rng.normal(0.0, 0.22, size=n_tr)
    assert float(np.min(y_dr)) < 0.0 and float(np.max(y_dr)) > 1.0
    in_folds = np.arange(n_tr, dtype=np.int64) % 3
    w_tr = np.exp(0.2 * rng.normal(size=n_tr))

    res = calibrate_arm_predictions(
        mu_raw[:n_tr], y_dr, np.ones(n_tr, dtype=bool), w_tr, in_folds, (mu_raw[n_tr:],), outcome_type="rmst"
    )
    p_cal = res.transformed[0]
    assert res.chosen in ("logit_temp", "logit_platt")
    assert np.all((p_cal > 0.0) & (p_cal < 1.0))
    raw_rmse = float(np.sqrt(np.mean((mu_raw[n_tr:] - mu_true[n_tr:]) ** 2)))
    cal_rmse = float(np.sqrt(np.mean((p_cal - mu_true[n_tr:]) ** 2)))
    assert cal_rmse < 0.5 * raw_rmse


def test_stage_b_project_logit_moment_arms_six_exact_invariants() -> None:
    rng = np.random.default_rng(404)
    u0_ref = rng.uniform(-0.15, 0.45, size=250)  # intentionally crosses 0 boundary!
    u1_ref = rng.uniform(0.55, 1.15, size=250)   # intentionally crosses 1 boundary!
    u0_q = rng.uniform(-0.15, 0.45, size=60)
    u1_q = rng.uniform(0.55, 1.15, size=60)
    psi0, psi1 = 0.08, 0.89

    # 1. Smooth interiority & pointwise coherence & exact reference moments
    m0_r, m1_r, t_r = project_logit_moment_arms(u0_ref, u1_ref, u0_ref, u1_ref, psi0, psi1)
    m0_q, m1_q, t_q = project_logit_moment_arms(u0_ref, u1_ref, u0_q, u1_q, psi0, psi1)
    assert np.all((m0_q > 0.0) & (m0_q < 1.0)) and np.all((m1_q > 0.0) & (m1_q < 1.0))
    assert float(np.max(np.abs((m1_q - m0_q) - t_q))) < 1e-14
    assert abs(float(np.mean(m0_r)) - psi0) < 1e-12
    assert abs(float(np.mean(m1_r)) - psi1) < 1e-12
    assert abs(float(np.mean(t_r)) - (psi1 - psi0)) < 1e-12

    # 2. Exact treatment-swap equivariance
    s0_q, s1_q, st_q = project_logit_moment_arms(u1_ref, u0_ref, u1_q, u0_q, psi1, psi0)
    assert float(np.max(np.abs(s0_q - m1_q))) < 1e-13
    assert float(np.max(np.abs(s1_q - m0_q))) < 1e-13
    assert float(np.max(np.abs(st_q + t_q))) < 1e-13

    # 3. Exact query-batch independence (single-row == batched)
    for idx in (0, 17, 59):
        b0, b1, bt = project_logit_moment_arms(u0_ref, u1_ref, u0_q[idx : idx + 1], u1_q[idx : idx + 1], psi0, psi1)
        assert float(b0[0]) == float(m0_q[idx])
        assert float(b1[0]) == float(m1_q[idx])
        assert float(bt[0]) == float(t_q[idx])

    # 4. Exact endpoint boundary stability (psi0 = 0.0, psi1 = 1.0)
    e0, e1, et = project_logit_moment_arms(u0_ref, u1_ref, u0_q, u1_q, 0.0, 1.0)
    assert np.all(e0 == 0.0) and np.all(e1 == 1.0) and np.all(et == 1.0)


def test_e2e_arm_calibration_binary_continuous_rmst_invariances() -> None:
    rng = np.random.default_rng(505)
    n_ctx, n_q, d = 320, 40, 6
    X = rng.normal(size=(n_ctx + n_q, d))
    e_t = expit(0.5 * X[:, 0] - 0.4 * X[:, 1])
    A = (rng.uniform(size=n_ctx) < e_t[:n_ctx]).astype(np.int8)

    # 1. Binary skewed + HTE: coherence, swap equivariance, 0.0 batch independence
    mu0_b = expit(-1.8 + 1.1 * X[:, 0] + 0.7 * (X[:, 1] ** 2 - 1.0))
    mu1_b = expit(-1.0 + 1.1 * X[:, 0] + 0.7 * (X[:, 1] ** 2 - 1.0) + 0.9 * X[:, 0])
    Y_b = (rng.uniform(size=n_ctx) < np.where(A == 1, mu1_b[:n_ctx], mu0_b[:n_ctx])).astype(np.float64)
    st_b = FactualStudy("r9_cal_bin", "binary", "tabular_only", A, Y_b, n_q, X[:n_ctx], X[n_ctx:])
    est = UnifiedCausalPipelineV35(
        n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False, use_arm_calibration=True
    )
    p_b = est.fit_predict(st_b, seed=0)
    p_b.validate(n_q, "binary")
    assert p_b.extra.get("arm_calibration", {}).get("enabled") is True
    assert float(np.max(np.abs((p_b.mu1 - p_b.mu0) - p_b.cate))) < 1e-12

    # Swap symmetry
    st_b_sw = FactualStudy("r9_cal_bin", "binary", "tabular_only", 1 - A, Y_b, n_q, X[:n_ctx], X[n_ctx:])
    p_b_sw = est.fit_predict(st_b_sw, seed=0)
    assert abs(p_b.ate + p_b_sw.ate) < 1e-8
    assert float(np.max(np.abs(p_b.mu0 - p_b_sw.mu1))) < 1e-6
    assert float(np.max(np.abs(p_b.mu1 - p_b_sw.mu0))) < 1e-6

    # Query-batch independence (exact 0.0!) + M1d P1-C03 Stage-B diagnostics
    ac_b = p_b.extra.get("arm_calibration", {})
    assert ac_b.get("enabled") is True
    assert isinstance(ac_b.get("stage_b_fold_dispersion"), float) and np.isfinite(ac_b["stage_b_fold_dispersion"])
    assert isinstance(ac_b.get("stage_b_final_targeting_shift"), float) and np.isfinite(ac_b["stage_b_final_targeting_shift"])
    st_b1 = FactualStudy("r9_cal_bin", "binary", "tabular_only", A, Y_b, 1, X[:n_ctx], X[n_ctx : n_ctx + 1])
    p_b1 = est.fit_predict(st_b1, seed=0)
    assert float(p_b1.mu0[0]) == float(p_b.mu0[0])
    assert float(p_b1.mu1[0]) == float(p_b.mu1[0])
    assert float(p_b1.cate[0]) == float(p_b.cate[0])
    assert float(p_b1.ate) == float(p_b.ate)

    # 2. Continuous heteroskedastic: positive AND negative affine equivariance (exact!)
    mu0_c = 1.5 * X[:, 0] + 0.8 * X[:, 1]
    mu1_c = mu0_c + 1.0 + 1.1 * X[:, 0]
    Y_c = np.where(A == 1, mu1_c[:n_ctx], mu0_c[:n_ctx]) + rng.normal(0.0, 0.6 + 0.5 * np.abs(X[:n_ctx, 0]))
    st_c = FactualStudy("r9_cal_cont", "continuous", "tabular_only", A, Y_c, n_q, X[:n_ctx], X[n_ctx:])
    p_c = est.fit_predict(st_c, seed=0)
    p_c.validate(n_q, "continuous")
    for c_sc, d_sh in ((2.5, 11.0), (-2.5, 17.3)):
        st_ca = FactualStudy("r9_cal_cont", "continuous", "tabular_only", A, c_sc * Y_c + d_sh, n_q, X[:n_ctx], X[n_ctx:])
        p_ca = est.fit_predict(st_ca, seed=0)
        assert abs(p_ca.ate - c_sc * p_c.ate) < 1e-6
        assert float(np.max(np.abs(p_ca.mu0 - (c_sc * p_c.mu0 + d_sh)))) < 1e-5
        assert float(np.max(np.abs(p_ca.mu1 - (c_sc * p_c.mu1 + d_sh)))) < 1e-5

    # 3. RMST: horizon-scale equivariance + swap symmetry + [0, H] range
    H1, H2 = 365.0, 730.0
    lam_ev = 0.002 * np.exp(0.5 * X[:n_ctx, 0] - 0.3 * A - 0.4 * A * X[:n_ctx, 0])
    t_ev = rng.exponential(1.0 / lam_ev)
    t_ce = rng.exponential(1.0 / (0.0008 * np.exp(0.2 * X[:n_ctx, 1])))
    t_obs = np.minimum(t_ev, t_ce)
    ev_ind = (t_ev <= t_ce).astype(np.int8)
    st_r1 = FactualStudy(
        "r9_cal_rmst", "rmst", "tabular_only", A, np.minimum(t_obs, H1), n_q, X[:n_ctx], X[n_ctx:],
        event_time_ctx=t_obs, event_indicator_ctx=ev_ind, rmst_horizon=H1,
    )
    st_r2 = FactualStudy(
        "r9_cal_rmst", "rmst", "tabular_only", A, np.minimum(2.0 * t_obs, H2), n_q, X[:n_ctx], X[n_ctx:],
        event_time_ctx=2.0 * t_obs, event_indicator_ctx=ev_ind, rmst_horizon=H2,
    )
    p_r1 = est.fit_predict(st_r1, seed=0)
    p_r2 = est.fit_predict(st_r2, seed=0)
    p_r1.validate(n_q, "rmst", horizon=H1)
    p_r2.validate(n_q, "rmst", horizon=H2)
    assert abs(p_r2.ate - 2.0 * p_r1.ate) < 1e-6
    assert float(np.max(np.abs(p_r2.mu0 - 2.0 * p_r1.mu0))) < 1e-6
    assert float(np.max(np.abs(p_r2.mu1 - 2.0 * p_r1.mu1))) < 1e-6


def test_e2e_arm_calibration_preserves_zero_stage6_inner_fold_isolation() -> None:
    """Verify exact 0.0 Stage 3/6 inner-fold I_m isolation with use_arm_calibration=True."""
    rng = np.random.default_rng(606)
    n_ctx, n_q = 120, 12
    X = rng.normal(size=(n_ctx + n_q, 6))
    A = (np.arange(n_ctx) % 2).astype(np.int8)
    Y = (rng.uniform(size=n_ctx) < expit(0.6 * X[:n_ctx, 0] + 0.3 * A)).astype(np.float64)

    tr = np.where(uv._swap_symmetric_folds(A, 3, seed=17) != 0)[0]
    in_f = uv._swap_symmetric_folds(A[tr], 3, seed=101)
    iva0_global = tr[in_f == 0]

    class _Stop(Exception):
        pass

    def _cap_stage3(alter: bool) -> tuple[np.ndarray, np.ndarray]:
        y_use = Y.copy()
        if alter:
            y_use[iva0_global] = 1.0 - y_use[iva0_global]
        st_u = FactualStudy("r9_iso", "binary", "tabular_only", A, y_use, n_q, X[:n_ctx], X[n_ctx:])
        out: list[tuple[np.ndarray, np.ndarray]] = []
        orig_tmle = uv._tmle_arm_exact

        def _hook(*a, **kw):
            d = sys._getframe(1).f_locals
            if "mu0_in" in d and "mu1_in" in d and "in_folds" in d:
                m_iva0 = d["in_folds"] == 0
                out.append((d["mu0_in"][m_iva0].copy(), d["mu1_in"][m_iva0].copy()))
                raise _Stop
            return orig_tmle(*a, **kw)

        def _first(jobs, **kw):
            uv._fit_outer_fold_universe(**jobs[0])

        est = UnifiedCausalPipelineV35(
            n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False, use_arm_calibration=True
        )
        with patch.object(uv, "_tmle_arm_exact", _hook), patch.object(uv, "_execute_outer_fold_universes", _first):
            try:
                est.fit_predict(st_u, seed=0)
            except _Stop:
                pass
        return out[0]

    (m0_a, m1_a), (m0_b, m1_b) = _cap_stage3(False), _cap_stage3(True)
    assert float(np.max(np.abs(m0_a - m0_b))) == 0.0
    assert float(np.max(np.abs(m1_a - m1_b))) == 0.0


def test_p1_01_02_03_weighted_ess_gate_high_survival_rmst_and_boundary_targeting() -> None:
    """Astra M1 P1-01/P1-02/P1-03 regressions:
    1. Weighted ESS gate falls back to identity when nominal n is large but Kish ESS < 25.
    2. High-survival RMST (mean ~0.98) fits cleanly inside widened (-8, 8) intercept box.
    3. Exact boundary targets {0.0, 1.0} and strict ptp == 0.0 constant contrast hold.
    """
    rng = np.random.default_rng(910)
    n = 160
    mu = expit(rng.normal(0.0, 0.8, size=n))
    y = (rng.uniform(size=n) < expit(2.5 * np.log(mu / (1.0 - mu)) + 0.5)).astype(np.float64)
    # Extreme single-row dominance -> nominal n=160, Kish ESS < 5!
    w_collapse = np.ones(n, dtype=np.float64)
    w_collapse[0] = 5000.0
    res_low = calibrate_arm_predictions(
        mu, y, np.ones(n, dtype=bool), w_collapse, np.arange(n) % 3, (mu,), outcome_type="binary"
    )
    assert res_low.chosen == "identity"
    assert res_low.params["stage_a_ess"] < 5.0

    # High-survival RMST (true normalized mean ~0.985, uncalibrated raw ~0.60 -> needs alpha > 3.0!)
    z_rmst = rng.normal(0.0, 0.4, size=300)
    mu_rmst = expit(0.4 + 0.5 * z_rmst)
    y_rmst = np.clip(expit(4.2 + 0.6 * z_rmst) + rng.normal(0.0, 0.02, size=300), -0.05, 1.05)
    res_hi = calibrate_arm_predictions(
        mu_rmst, y_rmst, np.ones(300, dtype=bool), None, np.arange(300) % 3, (mu_rmst,), outcome_type="rmst"
    )
    assert res_hi.chosen == "logit_platt"
    assert float(np.mean(res_hi.transformed[0])) > 0.97, f"High-survival RMST clipped at old |a|<=3: {float(np.mean(res_hi.transformed[0]))}"

    # Boundary targets {0.0, 1.0} in project_logit_moment_arms
    u0 = np.linspace(0.1, 0.9, 50)
    u1 = np.linspace(0.2, 0.8, 50)
    m0_z, m1_o, tau_zo = project_logit_moment_arms(u0, u1, u0, u1, 0.0, 1.0)
    assert np.all(m0_z == 0.0) and np.all(m1_o == 1.0) and float(np.ptp(tau_zo)) == 0.0

    # Astra M1b P1-R03: 100 wt-1 negatives + 1 wt-10 positive -> separate ess_pos == 1.0 < 5 -> identity!
    y_one = np.zeros(101, dtype=np.float64)
    y_one[0] = 1.0
    w_one = np.ones(101, dtype=np.float64)
    w_one[0] = 10.0
    mu_one = np.linspace(0.05, 0.95, 101)
    res_one = calibrate_arm_predictions(
        mu_one, y_one, np.ones(101, dtype=bool), w_one, np.arange(101) % 3, (mu_one,), outcome_type="binary"
    )
    assert res_one.chosen == "identity"
