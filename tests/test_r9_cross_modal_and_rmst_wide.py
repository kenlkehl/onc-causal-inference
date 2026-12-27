"""Unit and end-to-end tests for Round 9 multi-pool cross-modal Riesz & RMST wide_screen (Track A)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.special import expit

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from oci.swarm_pipeline.round3_components import (
    _build_multipool_cross_modal_riesz_blocks,
    _canonical_physical_arm_directions,
    _cross_modal_num_uncertainty_bound,
    _cross_modal_residual_guard_stable,
    fit_calibrated_riesz_sl_arm,
)
from oci.swarm_pipeline.schema import FactualStudy, PatientEncounter, PatientHistory
from oci.swarm_pipeline.unified_v3 import (
    UnifiedCausalPipelineV35,
    _marginal_relevance_scores,
    _solve_simplex_slsqp,
)
from oci.swarm_pipeline.wide_screen import select_columns


def test_cross_modal_and_wide_screen_static_hygiene() -> None:
    repo = Path(__file__).resolve().parents[1]
    r3 = repo / "oci" / "swarm_pipeline" / "round3_components.py"
    ws = repo / "oci" / "swarm_pipeline" / "wide_screen.py"
    for p in (r3, ws):
        assert "np.empty(" not in p.read_text(encoding="utf-8")
    rep = audit_estimator_source([str(r3), str(ws)])
    assert rep.passed and rep.violations == [], f"AST violations: {rep}"


def test_multipool_cross_modal_riesz_balances_non_sentence_pool_interactions() -> None:
    """Multi-pool Riesz eliminates cross-modal interaction bias even when sent_tr is None."""
    rng = np.random.default_rng(77)
    n_tr, n_va = 400, 200
    n = n_tr + n_va
    # Pool 0 ("tab"): 6 features; Pool 1 ("ts"): 6 features; Pool 2 ("enc"): 6 features
    X_tab = rng.normal(size=(n, 6))
    X_ts = rng.normal(size=(n, 6))
    X_enc = rng.normal(size=(n, 6))
    X = np.hstack([X_tab, X_ts, X_enc])
    pools = [("tab", 0, 6), ("ts", 6, 12), ("enc", 12, 18)]

    # Strong pure cross-pool interaction X_ts[:, 0] * X_enc[:, 0] drives treatment!
    eta = 0.6 * X_ts[:, 0] + 0.6 * X_enc[:, 0] + 1.1 * (X_ts[:, 0] * X_enc[:, 0])
    A = (rng.uniform(size=n) < expit(eta)).astype(np.float64)
    # Regularized main-effects-only propensity anchor omits the cross-pool interaction!
    e_anc = expit(0.55 * X_ts[:, 0] + 0.55 * X_enc[:, 0])
    in_folds = np.arange(n_tr, dtype=np.int64) % 3

    a_off, _, w_off, _ = fit_calibrated_riesz_sl_arm(
        X[:n_tr], X[n_tr:], e_anc[:n_tr], e_anc[n_tr:], A[:n_tr], in_folds,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        sent_tr=None, sent_va=None,
        include_cross_modal_interactions=False,
    )
    a_on, a_in_on, w_on, _ = fit_calibrated_riesz_sl_arm(
        X[:n_tr], X[n_tr:], e_anc[:n_tr], e_anc[n_tr:], A[:n_tr], in_folds,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        sent_tr=None, sent_va=None,
        include_cross_modal_interactions=True,
        pool_slices=pools,
    )
    assert "riesz_cal_cross" in w_on and w_on["riesz_cal_cross"] > 0.05
    # Verify actual cross-modal interaction balance improves on held-out validation rows!
    inter_va = X_ts[n_tr:, 0] * X_enc[n_tr:, 0]
    inter_va -= float(np.mean(inter_va))
    bal_off = abs(float(np.mean(A[n_tr:] * a_off * inter_va)))
    bal_on = abs(float(np.mean(A[n_tr:] * a_on * inter_va)))
    assert bal_on < 0.70 * bal_off, f"Expected cross-pool balance gain: {bal_on:.4f} vs {bal_off:.4f}"

    # Verify exact 0.0 inner-fold I_m isolation: perturbing fold 0 A/X does not touch a_in_on[in_folds != 0]
    # and perturbing fold 0 does not leak into a_in_on[in_folds == 0] when e_anc is fold-0-free!
    A_pert = A[:n_tr].copy()
    A_pert[in_folds == 0] = 1.0 - A_pert[in_folds == 0]
    _, a_in_pert, _, _ = fit_calibrated_riesz_sl_arm(
        X[:n_tr], X[n_tr:], e_anc[:n_tr], e_anc[n_tr:], A_pert, in_folds,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        sent_tr=None, sent_va=None,
        include_cross_modal_interactions=True,
        pool_slices=pools,
    )
    assert float(np.max(np.abs(a_in_on[in_folds == 0] - a_in_pert[in_folds == 0]))) == 0.0

    # Verify exact column-permutation & swap symmetry on _build_multipool_cross_modal_riesz_blocks
    z_f1, z_e1, nf1, z_b1, _, nb1 = _build_multipool_cross_modal_riesz_blocks(
        X[:n_tr], X[n_tr:], pools, None, None, A[:n_tr], e_tr=e_anc[:n_tr],
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf1 > 0 and nb1 > 0
    # Mirror swap: t -> 1 - t, e -> 1 - e must yield identical selected column count & norms
    z_f2, _, nf2, _, _, nb2 = _build_multipool_cross_modal_riesz_blocks(
        X[:n_tr], X[n_tr:], pools, None, None, 1.0 - A[:n_tr], e_tr=1.0 - e_anc[:n_tr],
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf1 == nf2 and nb1 == nb2
    assert float(np.max(np.abs(z_f1 - z_f2))) < 1e-12


def test_rmst_wide_screen_retains_survival_and_censoring_signals_and_invariances() -> None:
    rng = np.random.default_rng(88)
    n, d_noise = 500, 180
    # Correlated noise blocks (rho = 0.45) + 4 true signals:
    # col 0: treatment confounder, col 1: event hazard prognosis, col 2: CATE modifier, col 3: censoring driver!
    X_sig = rng.normal(size=(n, 4))
    noise_blocks = []
    for _ in range(d_noise // 15):
        lat = rng.normal(size=(n, 1))
        noise_blocks.append(np.sqrt(0.45) * lat + np.sqrt(0.55) * rng.normal(size=(n, 15)))
    X = np.hstack([X_sig, *noise_blocks])
    A = (rng.uniform(size=n) < expit(0.9 * X[:, 0])).astype(np.int8)
    H = 365.0
    lam_ev = 0.0025 * np.exp(0.9 * X[:, 1] - 0.8 * A * X[:, 2])
    lam_ce = 0.0018 * np.exp(1.1 * X[:, 3])  # col 3 drives informative censoring ONLY!
    t_ev = rng.exponential(1.0 / lam_ev)
    t_ce = rng.exponential(1.0 / lam_ce)
    t_obs = np.minimum(t_ev, t_ce)
    ev = (t_ev <= t_ce).astype(np.int8)

    mask, reason = select_columns(X, A, t_obs, event=ev, horizon=H)
    assert reason == "reduced", f"Expected reduced on correlated RMST wide panel, got {reason!r}"
    assert int(mask.sum()) < 25
    # Must retain treatment (0), prognosis (1), CATE (2), AND informative censoring driver (3)!
    assert bool(mask[0]) and bool(mask[1]) and bool(mask[3]), f"Dropped key RMST cols: {mask[:4]}"

    # 1. Exact horizon-scale equivariance: (T, H) -> 2.5 * (T, H) gives identical mask!
    mask_sc, reason_sc = select_columns(X, A, 2.5 * t_obs, event=ev, horizon=2.5 * H)
    assert reason_sc == reason and np.array_equal(mask, mask_sc)

    # 2. Exact post-horizon invariance: perturbing times > H & event indicators at t >= H gives identical mask!
    t_post = np.where(t_obs >= H, t_obs * 5.0 + 100.0, t_obs)
    ev_post = np.where(t_obs >= H, 1 - ev, ev)
    mask_ph, reason_ph = select_columns(X, A, t_post, event=ev_post, horizon=H)
    assert reason_ph == reason and np.array_equal(mask, mask_ph)

    # 3. Exact treatment-swap invariance: A <-> 1 - A gives identical mask!
    mask_sw, reason_sw = select_columns(X, 1 - A, t_obs, event=ev, horizon=H)
    assert reason_sw == reason and np.array_equal(mask, mask_sw)


def test_e2e_rmst_wide_screen_active_not_bypassed() -> None:
    rng = np.random.default_rng(99)
    n_ctx, n_q, d_noise = 280, 32, 90
    X_sig = rng.normal(size=(n_ctx + n_q, 3))
    X_noise = rng.normal(size=(n_ctx + n_q, d_noise))
    X = np.hstack([X_sig, X_noise])
    A = (rng.uniform(size=n_ctx) < expit(0.8 * X[:n_ctx, 0])).astype(np.int8)
    H = 180.0
    t_ev = rng.exponential(1.0 / (0.004 * np.exp(0.8 * X[:n_ctx, 1] - 0.3 * A)))
    t_ce = rng.exponential(1.0 / (0.002 * np.exp(0.9 * X[:n_ctx, 2])))
    t_obs = np.minimum(t_ev, t_ce)
    ev = (t_ev <= t_ce).astype(np.int8)
    st = FactualStudy(
        "r9_rmst_wide", "rmst", "tabular_only", A, np.minimum(t_obs, H), n_q,
        X[:n_ctx], X[n_ctx:], event_time_ctx=t_obs, event_indicator_ctx=ev, rmst_horizon=H,
    )
    est = UnifiedCausalPipelineV35(
        n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False, use_wide_screen=True
    )
    pred = est.fit_predict(st, seed=0)
    pred.validate(n_q, "rmst", horizon=H)
    ws_rep = pred.extra.get("wide_screen", [])
    assert len(ws_rep) == 3
    assert all(r["reason"] != "survival" for r in ws_rep), f"RMST wide_screen should no longer bypass: {ws_rep}"
    assert any(r["reason"] == "reduced" and r["selected"] < r["input"] for r in ws_rep), f"Expected reduction: {ws_rep}"


def test_p1_08_zero_marginal_cross_modal_interaction_and_p1_09_rmst_edge_cases() -> None:
    """Astra M1 P1-08 (pure zero-marginal cross-pool interaction rescued via unsupervised PCs
    with exact column-permutation invariance) & P1-09 (covariate-dependent censoring, ties,
    and zero-censoring RMST wide_screen)."""
    rng = np.random.default_rng(818)
    n_tr, n_va = 500, 150
    n = n_tr + n_va
    # Wide pools (>10 cols each!): 16 cols in pool A, 16 cols in pool B.
    # Latent factor f_a drives 6 correlated cols in pool A; latent factor f_b drives 6 in pool B.
    # Treatment depends ONLY on the PURE zero-marginal interaction f_a * f_b (plus weak unrelated noise cols)!
    f_a = rng.choice([-1.0, 1.0], size=n)
    f_b = rng.choice([-1.0, 1.0], size=n)
    X_a = np.hstack([f_a[:, None] + 0.25 * rng.normal(size=(n, 6)), rng.normal(size=(n, 10))])
    X_b = np.hstack([f_b[:, None] + 0.25 * rng.normal(size=(n, 6)), rng.normal(size=(n, 10))])
    # Add weak marginal noise on cols 6..11 so top-5 marginal picks noise, while unsupervised PC1 catches f_a, f_b!
    A = (rng.uniform(size=n) < expit(1.4 * (f_a * f_b) + 0.15 * X_a[:, 6] + 0.15 * X_b[:, 6])).astype(np.float64)
    X = np.hstack([X_a, X_b])
    pools = [("tab", 0, 16), ("ts", 16, 32)]
    z_f1, _, nf1, z_b1, _, nb1 = _build_multipool_cross_modal_riesz_blocks(
        X[:n_tr], X[n_tr:], pools, None, None, A[:n_tr],
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf1 > 0 and nb1 > 0, "Unsupervised PC pool axes must rescue pure zero-marginal cross-modal interaction"

    # Exact column-permutation invariance within each pool!
    perm_a = rng.permutation(16)
    perm_b = 16 + rng.permutation(16)
    X_perm = np.hstack([X[:, perm_a], X[:, perm_b]])
    z_f2, _, nf2, _, _, nb2 = _build_multipool_cross_modal_riesz_blocks(
        X_perm[:n_tr], X_perm[n_tr:], pools, None, None, A[:n_tr],
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf1 == nf2 and nb1 == nb2
    assert float(np.max(np.abs(z_f1 - z_f2))) < 1e-10

    # Astra M1b P1-R08: low-variance single-column pure zero-marginal cross-pool interaction
    # (NOT in top-5 PCs AND zero marginal signal!) rescued directly by vectorized cross-pool scan!
    f_hi_a = rng.normal(size=(n, 1))
    f_hi_b = rng.normal(size=(n, 1))
    Xa_lv = np.hstack([f_hi_a + 0.1 * rng.normal(size=(n, 10)), rng.normal(size=(n, 10))])
    Xb_lv = np.hstack([f_hi_b + 0.1 * rng.normal(size=(n, 10)), rng.normal(size=(n, 10))])
    # Pure zero-marginal interaction lives ONLY on independent noise cols 19 (pool A) and 19 (pool B)!
    Xa_lv[:, 19] = rng.choice([-1.0, 1.0], size=n)
    Xb_lv[:, 19] = rng.choice([-1.0, 1.0], size=n)
    A_lv = (rng.uniform(size=n) < expit(1.5 * (Xa_lv[:, 19] * Xb_lv[:, 19]))).astype(np.float64)
    X_lv = np.hstack([Xa_lv, Xb_lv])
    pools_lv = [("tab", 0, 20), ("ts", 20, 40)]
    zf_lv1, _, nf_lv1, _, _, nb_lv1 = _build_multipool_cross_modal_riesz_blocks(
        X_lv[:n_tr], X_lv[n_tr:], pools_lv, None, None, A_lv[:n_tr],
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf_lv1 > 0 and nb_lv1 > 0, "Direct cross-pool rescue must catch low-variance zero-marginal pure interaction"
    pa_lv, pb_lv = rng.permutation(20), 20 + rng.permutation(20)
    zf_lv2, _, nf_lv2, _, _, nb_lv2 = _build_multipool_cross_modal_riesz_blocks(
        np.hstack([X_lv[:, pa_lv], X_lv[:, pb_lv]])[:n_tr],
        np.hstack([X_lv[:, pa_lv], X_lv[:, pb_lv]])[n_tr:],
        pools_lv, None, None, A_lv[:n_tr],
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf_lv1 == nf_lv2 and nb_lv1 == nb_lv2 and float(np.max(np.abs(zf_lv1 - zf_lv2))) < 1e-10

    # P1-09: RMST wide_screen with zero censoring (M^C == 0 channel dropped cleanly) AND tied event/censor times
    n_s = 400
    Xs = np.hstack([rng.normal(size=(n_s, 3)), rng.normal(size=(n_s, 90))])
    As = (rng.uniform(size=n_s) < expit(0.9 * Xs[:, 0])).astype(np.int8)
    Hs = 100.0
    # Zero censoring: everyone either fails on discrete grid or completes at Hs
    t_disc = np.clip(np.round(50.0 - 20.0 * Xs[:, 1] + 10.0 * As + rng.normal(0, 8, size=n_s)), 5.0, Hs)
    ev_all = (t_disc < Hs).astype(np.int8)
    m_zc, r_zc = select_columns(Xs, As, t_disc, event=ev_all, horizon=Hs)
    assert r_zc == "reduced" and bool(m_zc[0]) and bool(m_zc[1]) and int(m_zc.sum()) < 20

    # Astra P1-09 covariate-dependent censoring + shared event/censoring predictor + censoring-only decoy + exact ties!
    g_bin = (Xs[:, 1] > 0.0).astype(float)  # shared prognosis & censoring driver
    t_fail = np.where(g_bin > 0.5, Hs, 0.5 * Hs)
    c_early = rng.uniform(size=n_s) < np.where(g_bin > 0.5, 0.1 + 0.2 * (Xs[:, 2] > 0.5), 0.85)
    t_tied = np.where(c_early, 0.5 * Hs, t_fail)  # exact ties at 0.5 * Hs!
    ev_tied = np.where(c_early, 0, (t_fail < Hs).astype(np.int8)).astype(np.int8)
    m_cd, r_cd = select_columns(Xs, As, t_tied, event=ev_tied, horizon=Hs)
    assert r_cd == "reduced" and bool(m_cd[0]) and bool(m_cd[1]) and int(m_cd.sum()) < 25

    # M2A-1 exact tie-martingale check: failures tied at a censoring time are NOT charged the censoring jump!
    from oci.swarm_pipeline.wide_screen import _rmst_bj_and_censor_martingale
    t_tie = np.array([10.0, 10.0, 20.0, 20.0, 30.0, 40.0], dtype=np.float64)
    ev_tie = np.array([1, 0, 1, 0, 0, 0], dtype=np.int8)
    a_tie = np.zeros(6, dtype=np.int8)
    _, mc_tie = _rmst_bj_and_censor_martingale(t_tie, ev_tie, a_tie, horizon=40.0)
    # Exact censoring jumps: at t=10 c_risk=5 (all except ev=1 at 10) -> dLam=1/5;
    # at t=20 c_risk=3 (ev=0 at 20, 30, 40) -> dLam=1/3; at t=30 c_risk=2 -> dLam=1/2; t=40 is admin horizon.
    # Exact raw martingale M^C:
    # i=0 (ev=1,t=10): 0 - 0 = 0
    # i=1 (ev=0,t=10): 1 - 1/5 = 4/5
    # i=2 (ev=1,t=20): 0 - 1/5 = -1/5
    # i=3 (ev=0,t=20): 1 - (1/5 + 1/3) = 7/15
    # i=4 (ev=0,t=30): 1 - (1/5 + 1/3 + 1/2) = -1/30
    # i=5 (ev=0,t=40): 0 - (1/5 + 1/3 + 1/2) = -31/30
    # Sum = 0 + 24/30 - 6/30 + 14/30 - 1/30 - 31/30 = 0.0 EXACTLY!
    expected_mc = np.array([0.0, 0.8, -0.2, 7.0 / 15.0, -1.0 / 30.0, -31.0 / 30.0], dtype=np.float64)
    assert float(np.max(np.abs(mc_tie - expected_mc))) < 1e-14


def test_p1_c05_pure_3way_cross_modal_riesz_and_tied_eigenspace_invariance() -> None:
    """M1d P1-C05: strictly (X, A)-only degree-3 cross-pool triples rescue pure zero-marginal,
    zero-2-way, 3-way cross-modal interactions with exact inner-fold isolation, swap symmetry,
    column-permutation invariance, zero spurious 3-way noise on additive null, and exact
    tied-eigenspace orthogonal-rotation invariance."""
    rng = np.random.default_rng(905)
    n_tr, n_va = 500, 250
    n = n_tr + n_va
    # 3 pools of 6 features each; pure 3-way interaction u * v * w on Rademacher variables
    # has exact 0 marginal correlation AND exact 0 pairwise 2-way correlation with A!
    X_tab = rng.normal(size=(n, 6))
    X_ts = rng.normal(size=(n, 6))
    X_enc = rng.normal(size=(n, 6))
    X_tab[:, 0] = rng.choice([-1.0, 1.0], size=n)
    X_ts[:, 0] = rng.choice([-1.0, 1.0], size=n)
    X_enc[:, 0] = rng.choice([-1.0, 1.0], size=n)
    X = np.hstack([X_tab, X_ts, X_enc])
    pools = [("tab", 0, 6), ("ts", 6, 12), ("enc", 12, 18)]

    tri = X_tab[:, 0] * X_ts[:, 0] * X_enc[:, 0]
    A = (rng.uniform(size=n) < expit(1.5 * tri)).astype(np.float64)
    # Main-effects-only propensity anchor misses the pure 3-way interaction completely
    e_anc = np.full(n, float(np.mean(A[:n_tr])), dtype=np.float64)
    in_folds = np.arange(n_tr, dtype=np.int64) % 3

    a_off, _, _, _ = fit_calibrated_riesz_sl_arm(
        X[:n_tr], X[n_tr:], e_anc[:n_tr], e_anc[n_tr:], A[:n_tr], in_folds,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=False,
    )
    a_on, a_in_on, w_on, _ = fit_calibrated_riesz_sl_arm(
        X[:n_tr], X[n_tr:], e_anc[:n_tr], e_anc[n_tr:], A[:n_tr], in_folds,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=True,
        pool_slices=pools,
    )
    assert "riesz_cal_cross" in w_on and w_on["riesz_cal_cross"] > 0.25, f"Expected 3-way Riesz weight: {w_on}"
    tri_va = tri[n_tr:] - float(np.mean(tri[n_tr:]))
    bal_off = abs(float(np.mean(A[n_tr:] * a_off * tri_va)))
    bal_on = abs(float(np.mean(A[n_tr:] * a_on * tri_va)))
    assert bal_on < 0.45 * bal_off, f"Expected strong 3-way balance improvement: {bal_on:.4f} vs {bal_off:.4f}"

    # Exact 0.0 inner-fold I_m isolation
    A_pert = A[:n_tr].copy()
    A_pert[in_folds == 0] = 1.0 - A_pert[in_folds == 0]
    _, a_in_pert, _, _ = fit_calibrated_riesz_sl_arm(
        X[:n_tr], X[n_tr:], e_anc[:n_tr], e_anc[n_tr:], A_pert, in_folds,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=True,
        pool_slices=pools,
    )
    assert float(np.max(np.abs(a_in_on[in_folds == 0] - a_in_pert[in_folds == 0]))) == 0.0

    # Exact swap symmetry & within-pool column-permutation invariance on 3-way block
    z_f1, z_e1, nf1, _, _, nb1 = _build_multipool_cross_modal_riesz_blocks(
        X[:n_tr], X[n_tr:], pools, None, None, A[:n_tr], e_tr=e_anc[:n_tr],
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf1 >= 1 and nb1 >= 1
    z_f_sw, _, nf_sw, _, _, nb_sw = _build_multipool_cross_modal_riesz_blocks(
        X[:n_tr], X[n_tr:], pools, None, None, 1.0 - A[:n_tr], e_tr=1.0 - e_anc[:n_tr],
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf1 == nf_sw and nb1 == nb_sw and float(np.max(np.abs(z_f1 - z_f_sw))) < 1e-12

    p0, p1, p2 = rng.permutation(6), 6 + rng.permutation(6), 12 + rng.permutation(6)
    X_perm = np.hstack([X[:, p0], X[:, p1], X[:, p2]])
    z_f_pm, z_e_pm, nf_pm, _, _, nb_pm = _build_multipool_cross_modal_riesz_blocks(
        X_perm[:n_tr], X_perm[n_tr:], pools, None, None, A[:n_tr], e_tr=e_anc[:n_tr],
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf1 == nf_pm and nb1 == nb_pm
    assert float(np.max(np.abs(z_f1 - z_f_pm))) < 1e-10
    assert float(np.max(np.abs(z_e1 - z_e_pm))) < 1e-10

    # Exact 0.0 query-batch independence on evaluation rows
    _, z_e_one, _, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        X[:n_tr], X[n_tr : n_tr + 1], pools, None, None, A[:n_tr], e_tr=e_anc[:n_tr],
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert float(np.max(np.abs(z_e1[:1] - z_e_one))) == 0.0

    # Additive control: zero spurious focused 3-way triples fire when true A is purely additive
    A_add = (rng.uniform(size=n) < expit(0.8 * X_tab[:, 0] - 0.7 * X_ts[:, 0] + 0.6 * X_enc[:, 0])).astype(np.float64)
    _, _, nf_add, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        X[:n_tr], X[n_tr:], pools, None, None, A_add[:n_tr],
        e_tr=expit(0.8 * X_tab[:n_tr, 0] - 0.7 * X_ts[:n_tr, 0] + 0.6 * X_enc[:n_tr, 0]),
        marg_scores_fn=_marginal_relevance_scores,
        max_cross=0,
    )
    assert nf_add == 0, f"Spurious 3-way triples fired on additive control: {nf_add}"

    # Tied-eigenspace orthogonal-rotation invariance in wide pool (> 10 cols):
    # Construct an exact 2D tied top eigenspace AFTER per-column standardization:
    # 2 orthonormal latent factors (f1, f2) each copied across 3 identical columns (so the
    # standardized correlation matrix has an exact 2D tied top eigenspace with singular value
    # sqrt(3 * n_tr)), plus 8 orthogonal noise columns with smaller singular values.
    Q_tr, _ = np.linalg.qr(rng.normal(size=(n_tr, 10)))
    Q_tr = Q_tr - np.mean(Q_tr, axis=0, keepdims=True)
    Q_tr, _ = np.linalg.qr(Q_tr)  # exactly zero-mean orthonormal columns!
    Q_ev = rng.normal(size=(n_va, 10))
    f12_t = Q_tr[:, :2] * np.sqrt(n_tr)
    f12_e = Q_ev[:, :2]
    # Rotate the 2D latent subspace by 37 degrees inside the standardized 2D tied eigenspace!
    th = 0.65
    R2 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    f12_t_rot = f12_t @ R2
    f12_e_rot = f12_e @ R2
    # Wait: normalize f12_t_rot to unit std per column too (already unit std since Q_tr is orthonormal!)
    Xa_t = np.hstack([np.repeat(f12_t[:, 0:1], 3, axis=1), np.repeat(f12_t[:, 1:2], 3, axis=1), Q_tr[:, 2:] * np.sqrt(n_tr)])
    Xa_e = np.hstack([np.repeat(f12_e[:, 0:1], 3, axis=1), np.repeat(f12_e[:, 1:2], 3, axis=1), Q_ev[:, 2:]])
    # Exact within-pool column permutation preserves the exact 2D tied eigenspace & isotropic norm!
    Xa_t_rot = np.hstack([np.repeat(f12_t_rot[:, 0:1], 3, axis=1), np.repeat(f12_t_rot[:, 1:2], 3, axis=1), Q_tr[:, 2:] * np.sqrt(n_tr)])
    Xa_e_rot = np.hstack([np.repeat(f12_e_rot[:, 0:1], 3, axis=1), np.repeat(f12_e_rot[:, 1:2], 3, axis=1), Q_ev[:, 2:]])
    # Radial squared norm of the 2D tied subspace interacts with pool B!
    rad_t = f12_t[:, 0] ** 2 + f12_t[:, 1] ** 2
    rad_t = (rad_t - np.mean(rad_t)) / np.std(rad_t)
    Xb_t = rng.normal(size=(n_tr, 4))
    Xb_e = rng.normal(size=(n_va, 4))
    A_tie = (rng.uniform(size=n_tr) < expit(1.4 * rad_t * Xb_t[:, 0])).astype(np.float64)
    pools_t = [("tab", 0, 14), ("ts", 14, 18)]
    zt_1, ze_1, nf_t1, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        np.hstack([Xa_t, Xb_t]), np.hstack([Xa_e, Xb_e]), pools_t, None, None, A_tie,
        marg_scores_fn=_marginal_relevance_scores,
    )
    zt_2, ze_2, nf_t2, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        np.hstack([Xa_t_rot, Xb_t]), np.hstack([Xa_e_rot, Xb_e]), pools_t, None, None, A_tie,
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf_t1 >= 1 and nf_t1 == nf_t2, f"Isotropic tied-eigenspace norm should capture radial cross-modal interaction: {nf_t1} vs {nf_t2}"
    # Check that the standardized isotropic tied-eigenspace interaction column matches across 37-deg rotation!
    assert float(np.max(np.abs(zt_1[:, -nf_t1:] - zt_2[:, -nf_t2:]))) < 1e-10
    assert float(np.max(np.abs(ze_1[:, -nf_t1:] - ze_2[:, -nf_t2:]))) < 1e-10


def test_p1_d08_repeated_pool_cubic_and_directional_tied_eigenspaces() -> None:
    """M1e P1-D08: (a) Type-2 repeated-pool cross-modal cubic triples (u1*u2 in P_a x w in P_b),
    (b) directional signed tied-eigenspace interactions (1 < dim <= 20 indivisible orthogonal
    group AND dim > 20 signed bilinear projector) with exact orthogonal-rotation invariance
    without sign/direction loss, and (c) exact Bonferroni FWER 0.01 cutoff."""
    rng = np.random.default_rng(908)
    n_tr, n_va = 520, 260
    n = n_tr + n_va

    # (a) Type-2 repeated-pool cubic on a 2-POOL study: u1, u2 in pool "ts" x w in pool "tab"!
    # Pure zero-marginal, zero-2-way, 3-way interaction on Rademacher vars.
    X_tab = rng.normal(size=(n, 5))
    X_ts = rng.normal(size=(n, 5))
    X_tab[:, 0] = rng.choice([-1.0, 1.0], size=n)
    X_ts[:, 0] = rng.choice([-1.0, 1.0], size=n)
    X_ts[:, 1] = rng.choice([-1.0, 1.0], size=n)
    X2 = np.hstack([X_tab, X_ts])
    pools2 = [("tab", 0, 5), ("ts", 5, 10)]
    tri2 = X_ts[:, 0] * X_ts[:, 1] * X_tab[:, 0]
    A2 = (rng.uniform(size=n) < expit(1.5 * tri2)).astype(np.float64)
    e2 = np.full(n, float(np.mean(A2[:n_tr])), dtype=np.float64)
    in_f = np.arange(n_tr, dtype=np.int64) % 3

    a2_off, _, _, _ = fit_calibrated_riesz_sl_arm(
        X2[:n_tr], X2[n_tr:], e2[:n_tr], e2[n_tr:], A2[:n_tr], in_f,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=False,
    )
    a2_on, a2_in, w2_on, _ = fit_calibrated_riesz_sl_arm(
        X2[:n_tr], X2[n_tr:], e2[:n_tr], e2[n_tr:], A2[:n_tr], in_f,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=True,
        pool_slices=pools2,
    )
    assert "riesz_cal_cross" in w2_on and w2_on["riesz_cal_cross"] > 0.25, f"Expected Type-2 3-way weight: {w2_on}"
    t2_va = tri2[n_tr:] - float(np.mean(tri2[n_tr:]))
    assert abs(float(np.mean(A2[n_tr:] * a2_on * t2_va))) < 0.45 * abs(float(np.mean(A2[n_tr:] * a2_off * t2_va)))

    # Within-pool column-permutation + swap + exact 0.0 query-batch invariance on Type-2 cubic
    zf_a, ze_a, nf_a, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        X2[:n_tr], X2[n_tr:], pools2, None, None, A2[:n_tr], e_tr=e2[:n_tr],
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf_a >= 1
    pa_p, pb_p = rng.permutation(5), 5 + rng.permutation(5)
    X2p = np.hstack([X2[:, pa_p], X2[:, pb_p]])
    zf_p, ze_p, nf_p, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        X2p[:n_tr], X2p[n_tr:], pools2, None, None, A2[:n_tr], e_tr=e2[:n_tr],
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf_a == nf_p and float(np.max(np.abs(zf_a - zf_p))) < 1e-10 and float(np.max(np.abs(ze_a - ze_p))) < 1e-10
    _, ze_1, _, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        X2[:n_tr], X2[n_tr : n_tr + 1], pools2, None, None, A2[:n_tr], e_tr=e2[:n_tr],
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert float(np.max(np.abs(ze_a[:1] - ze_1))) == 0.0

    # (b1) Directional (SIGN-PRESERVING!) cross-modal interaction inside a 2D tied eigenspace
    # (1 < dim <= 20): A ~ expit(1.0 * f1 * X_b[:, 0]) where ||P_tied x||^2 = f1^2 + f2^2 is
    # orthogonal to f1! Test BOTH random within-pool column permutation AND injecting an arbitrary
    # 37-degree orthogonal rotation Q directly into the SVD tied eigenbasis (U[:, :2], Vt[:2, :]).
    Q_tr, _ = np.linalg.qr(rng.normal(size=(n_tr, 52)))
    Q_tr = Q_tr - np.mean(Q_tr, axis=0, keepdims=True)
    Q_tr, _ = np.linalg.qr(Q_tr)
    Q_ev = rng.normal(size=(n_va, 52))
    f12_t = Q_tr[:, :2] * np.sqrt(n_tr)
    f12_e = Q_ev[:, :2]
    noise_t = Q_tr[:, 2:] * np.sqrt(n_tr)
    noise_e = Q_ev[:, 2:]
    Xa_t = np.hstack([np.repeat(f12_t[:, 0:1], 3, axis=1), np.repeat(f12_t[:, 1:2], 3, axis=1), noise_t])
    Xa_e = np.hstack([np.repeat(f12_e[:, 0:1], 3, axis=1), np.repeat(f12_e[:, 1:2], 3, axis=1), noise_e])
    Xb_t = rng.normal(size=(n_tr, 4))
    Xb_e = rng.normal(size=(n_va, 4))
    Xb_t[:, 0] = rng.choice([-1.0, 1.0], size=n_tr)
    Xb_e[:, 0] = rng.choice([-1.0, 1.0], size=n_va)
    dir_t = f12_t[:, 0] * Xb_t[:, 0]
    dir_e = f12_e[:, 0] * Xb_e[:, 0]
    A_dir = (rng.uniform(size=n_tr) < expit(1.1 * dir_t)).astype(np.float64)
    A_dir_va = (rng.uniform(size=n_va) < expit(1.1 * dir_e)).astype(np.float64)
    e_dir_t = np.full(n_tr, float(np.mean(A_dir)), dtype=np.float64)
    e_dir_e = np.full(n_va, float(np.mean(A_dir)), dtype=np.float64)
    pools_d = [("tab", 0, 56), ("ts", 56, 60)]
    a_d_off, _, _, _ = fit_calibrated_riesz_sl_arm(
        np.hstack([Xa_t, Xb_t]), np.hstack([Xa_e, Xb_e]), e_dir_t, e_dir_e, A_dir, in_f,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=False,
    )
    a_d1, _, wd1, _ = fit_calibrated_riesz_sl_arm(
        np.hstack([Xa_t, Xb_t]), np.hstack([Xa_e, Xb_e]), e_dir_t, e_dir_e, A_dir, in_f,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=True,
        pool_slices=pools_d,
    )
    perm_d = rng.permutation(56)
    a_dp, _, _, _ = fit_calibrated_riesz_sl_arm(
        np.hstack([Xa_t[:, perm_d], Xb_t]), np.hstack([Xa_e[:, perm_d], Xb_e]), e_dir_t, e_dir_e, A_dir, in_f,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=True,
        pool_slices=pools_d,
    )
    th = 0.65
    R2 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    orig_svd = np.linalg.svd

    def _rot_svd_2d(a: np.ndarray, full_matrices: bool = False):
        U, s, Vt = orig_svd(a, full_matrices=full_matrices)
        if a.ndim == 2 and a.shape[1] == 56 and len(s) >= 2 and abs(float(s[0]) - float(s[1])) <= 1e-4 * float(s[0]):
            U = U.copy()
            Vt = Vt.copy()
            U[:, :2] = U[:, :2] @ R2
            Vt[:2, :] = R2.T @ Vt[:2, :]
        return U, s, Vt

    np.linalg.svd = _rot_svd_2d
    try:
        a_dr, _, _, _ = fit_calibrated_riesz_sl_arm(
            np.hstack([Xa_t, Xb_t]), np.hstack([Xa_e, Xb_e]), e_dir_t, e_dir_e, A_dir, in_f,
            eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp,
            marg_scores_fn=_marginal_relevance_scores,
            include_cross_modal_interactions=True,
            pool_slices=pools_d,
        )
    finally:
        np.linalg.svd = orig_svd

    assert wd1.get("riesz_cal_cross", 0.0) > 0.25, f"Directional tied-eigenspace group should activate: {wd1}"
    dir_ec = dir_e - float(np.mean(dir_e))
    bal_d_off = abs(float(np.mean(A_dir_va * a_d_off * dir_ec)))
    bal_d_on = abs(float(np.mean(A_dir_va * a_d1 * dir_ec)))
    assert bal_d_on < 0.65 * bal_d_off, f"Expected directional tied-eigenspace balance gain: {bal_d_on:.4f} vs {bal_d_off:.4f}"
    # Machine-precision invariance to BOTH within-pool column permutation AND arbitrary 37-deg SVD tied-basis rotation!
    assert float(np.max(np.abs(a_d1 - a_dp))) < 1e-10
    assert float(np.max(np.abs(a_d1 - a_dr))) < 1e-10
    # Verify sign preservation: negating Xa_e changes alpha_va strongly (does NOT collapse x and -x!)
    a_d_neg, _, _, _ = fit_calibrated_riesz_sl_arm(
        np.hstack([Xa_t, Xb_t]), np.hstack([-Xa_e, Xb_e]), e_dir_t, e_dir_e, A_dir, in_f,
        eta_clip=0.02, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=True,
        pool_slices=pools_d,
    )
    assert float(np.max(np.abs(a_d1 - a_d_neg))) > 1.0, "Directional tied eigenspace must preserve sign (x vs -x)"

    # (b2) Large tied eigenspace (dim = 22 > 20): signed bilinear projector preserves direction & rotation invariance!
    Q22_t, _ = np.linalg.qr(rng.normal(size=(n_tr, 22)))
    Q22_t = Q22_t - np.mean(Q22_t, axis=0, keepdims=True)
    Q22_t, _ = np.linalg.qr(Q22_t)
    X22_t = Q22_t * np.sqrt(n_tr)  # ALL 22 cols have exact identical singular value sqrt(n_tr) -> 1 tied block of dim 22!
    X22_e = rng.normal(size=(n_va, 22))
    R22, _ = np.linalg.qr(rng.normal(size=(22, 22)))
    X22_t_rot = X22_t @ R22
    X22_e_rot = X22_e @ R22
    u_lat_t = (X22_t[:, 0] + X22_t[:, 1]) / np.sqrt(2.0)
    A_lg = (rng.uniform(size=n_tr) < expit(1.6 * u_lat_t * Xb_t[:, 0])).astype(np.float64)
    pools_lg = [("tab", 0, 22), ("ts", 22, 26)]
    zlg1, zelg1, nflg1, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        np.hstack([X22_t, Xb_t]), np.hstack([X22_e, Xb_e]), pools_lg, None, None, A_lg,
        marg_scores_fn=_marginal_relevance_scores,
        max_pool_axes=6,
    )
    zlg2, zelg2, nflg2, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        np.hstack([X22_t_rot, Xb_t]), np.hstack([X22_e_rot, Xb_e]), pools_lg, None, None, A_lg,
        marg_scores_fn=_marginal_relevance_scores,
        max_pool_axes=6,
    )
    assert nflg1 >= 1 and nflg2 >= 1
    # Exact rotation invariance of the large-tied signed bilinear projector column (< 1e-12)!
    assert float(np.max(np.abs(zlg1[:, -1] - zlg2[:, -1]))) < 1e-12
    assert float(np.max(np.abs(zelg1[:, -1] - zelg2[:, -1]))) < 1e-12
    # Exact 0.0 query-batch independence on the large-tied signed bilinear column
    _, zelg_one, _, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        np.hstack([X22_t, Xb_t]), np.hstack([X22_e[:1], Xb_e[:1]]), pools_lg, None, None, A_lg,
        marg_scores_fn=_marginal_relevance_scores,
        max_pool_axes=6,
    )
    assert float(np.max(np.abs(zelg1[:1, -1] - zelg_one[:, -1]))) == 0.0
    # Verify sign preservation on dim > 20 bilinear column (negating X22_e strongly changes prediction!)
    _, zelg_neg, _, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        np.hstack([X22_t, Xb_t]), np.hstack([-X22_e, Xb_e]), pools_lg, None, None, A_lg,
        marg_scores_fn=_marginal_relevance_scores,
        max_pool_axes=6,
    )
    assert float(np.max(np.abs(zelg1[:, -1] - zelg_neg[:, -1]))) > 1.0


def test_p1_d08_astra_32row_45deg_rotation_and_frozen_budget() -> None:
    """M1f P1-D08 mandatory regression fixture (Astra #1e):
    1. Exact 32-row balanced factorial [X, Y] x [Z] counterexample under 0-deg, 45-deg
       (where U*V*Z === 0 identically while (U^2 - V^2)/2 * Z == X*Y*Z!), and 29-deg rotations:
       Frobenius-isometric Sym^2(B_a) * w recovers exact df_eff = 1 with machine-precision
       rotation invariance on both features and Tan L2 balancing weights, plus 0.0 batch indep.
    2. Large tied block (dim = 8 > 6) Degree-3 quadratic-form fallback O(8) rotation invariance.
    3. Straddling 5-pool dim(G_1) = 5 tied blocks terminate cleanly under N_comp <= 1,200.
    """
    from scipy import stats as sp_stats

    # Verify exact Bonferroni reference values (19.727954 -> 19.73, NOT 19.77!)
    assert abs(float(sp_stats.chi2.isf(0.01 / 640.0, df=1)) - 18.659704) < 1e-5
    assert abs(float(sp_stats.chi2.isf(0.01 / 1120.0, df=1)) - 19.727954) < 1e-5

    # 1. Exact Astra #1e 32-row balanced factorial design: {-1, +1}^3 repeated 4 times
    grid = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)], dtype=np.float64)
    XYZ_tr = np.vstack([grid] * 4)  # (32, 3)
    rng = np.random.default_rng(1908)
    XYZ_ev = rng.normal(size=(16, 3))
    XYZ_ev[:8] = grid  # include exact factorial vertices plus generic continuous query rows

    # Verify exact 45-deg counterexample property: U * V * Z == 0 identically!
    R45 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64) / np.sqrt(2.0)
    UV_tr = XYZ_tr[:, :2] @ R45
    assert float(np.max(np.abs(UV_tr[:, 0] * UV_tr[:, 1] * XYZ_tr[:, 2]))) < 1e-14

    th29 = np.deg2rad(29.0)
    R29 = np.array([[np.cos(th29), -np.sin(th29)], [np.sin(th29), np.cos(th29)]], dtype=np.float64)

    g_tr = XYZ_tr[:, 0] * XYZ_tr[:, 1] * XYZ_tr[:, 2]
    A_det = (g_tr > 0.0).astype(np.float64)  # exact Q = 32.0!
    e_det_tr = np.full(32, 0.5, dtype=np.float64)
    e_det_ev = np.full(16, 0.5, dtype=np.float64)
    pools_ab = [("tab", 0, 2), ("ts", 2, 3)]

    def _run_rot(R: np.ndarray):
        Xt = np.hstack([XYZ_tr[:, :2] @ R, XYZ_tr[:, 2:3]])
        Xe = np.hstack([XYZ_ev[:, :2] @ R, XYZ_ev[:, 2:3]])
        zf, ze, nf, zb, zeb, nb = _build_multipool_cross_modal_riesz_blocks(
            Xt, Xe, pools_ab, None, None, A_det, e_tr=e_det_tr,
            marg_scores_fn=_marginal_relevance_scores,
        )
        return zf, ze, nf, zb, zeb, nb, Xt, Xe

    I2 = np.eye(2, dtype=np.float64)
    zf0, ze0, nf0, zb0, zeb0, nb0, Xt0, Xe0 = _run_rot(I2)
    zf45, ze45, nf45, zb45, zeb45, nb45, Xt45, Xe45 = _run_rot(R45)
    zf29, ze29, nf29, zb29, zeb29, nb29, Xt29, Xe29 = _run_rot(R29)

    assert nf0 == 1 and nf45 == 1 and nf29 == 1, f"Expected exact df_eff=1 across all rotations: {nf0}, {nf45}, {nf29}"
    assert nb0 == 1 and nb45 == 1 and nb29 == 1
    # Exact Sym^2 cubic interaction feature matches to machine precision across 0, 45, and 29 deg!
    assert float(np.max(np.abs(zb0 - zb45))) < 1e-13
    assert float(np.max(np.abs(zeb0 - zeb45))) < 1e-13
    assert float(np.max(np.abs(zb0 - zb29))) < 1e-13
    assert float(np.max(np.abs(zeb0 - zeb29))) < 1e-13
    # Confirm recovered feature is collinear with exact X*Y*Z (|r| == 1.0!)
    r_xyz = abs(float(np.corrcoef(zb45[:, 0], g_tr)[0, 1]))
    assert r_xyz > 1.0 - 1e-12, f"Expected exact XYZ recovery under 45-deg rotation, got r={r_xyz}"

    # Exact 0.0 query-batch independence on 45-deg rotated evaluation rows
    _, ze45_one, _, _, zeb45_one, _ = _build_multipool_cross_modal_riesz_blocks(
        Xt45, Xe45[:1], pools_ab, None, None, A_det, e_tr=e_det_tr,
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert float(np.max(np.abs(ze45[:1] - ze45_one))) == 0.0
    assert float(np.max(np.abs(zeb45[:1] - zeb45_one))) == 0.0

    # Exact A <-> 1 - A mirror symmetry under 45-deg rotation
    _, _, nf45_sw, zb45_sw, zeb45_sw, _ = _build_multipool_cross_modal_riesz_blocks(
        Xt45, Xe45, pools_ab, None, None, 1.0 - A_det, e_tr=1.0 - e_det_tr,
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf45_sw == 1 and float(np.max(np.abs(zb45 - zb45_sw))) < 1e-13 and float(np.max(np.abs(zeb45 - zeb45_sw))) < 1e-13

    # End-to-end Tan (2020) L2-penalized balancing invariance across 0, 45, and 29 deg rotations
    # (use 128-row balanced factorial replica with stochastic logistic A so n_tr >= 40 Riesz SL is active!)
    XYZ_tr128 = np.vstack([grid] * 16)
    g128 = XYZ_tr128[:, 0] * XYZ_tr128[:, 1] * XYZ_tr128[:, 2]
    A128 = (rng.uniform(size=128) < expit(1.6 * g128)).astype(np.float64)
    e128_tr = np.full(128, float(np.mean(A128)), dtype=np.float64)
    e128_ev = np.full(16, float(np.mean(A128)), dtype=np.float64)
    in_f128 = (np.arange(128, dtype=np.int64) // 8) % 2
    Xt0_128 = np.hstack([XYZ_tr128[:, :2] @ I2, XYZ_tr128[:, 2:3]])
    Xt45_128 = np.hstack([XYZ_tr128[:, :2] @ R45, XYZ_tr128[:, 2:3]])
    Xt29_128 = np.hstack([XYZ_tr128[:, :2] @ R29, XYZ_tr128[:, 2:3]])
    a0, _, w0, _ = fit_calibrated_riesz_sl_arm(
        Xt0_128, Xe0, e128_tr, e128_ev, A128, in_f128,
        eta_clip=0.05, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=True, pool_slices=pools_ab,
    )
    a45, _, w45, _ = fit_calibrated_riesz_sl_arm(
        Xt45_128, Xe45, e128_tr, e128_ev, A128, in_f128,
        eta_clip=0.05, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=True, pool_slices=pools_ab,
    )
    a29, _, w29, _ = fit_calibrated_riesz_sl_arm(
        Xt29_128, Xe29, e128_tr, e128_ev, A128, in_f128,
        eta_clip=0.05, solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        include_cross_modal_interactions=True, pool_slices=pools_ab,
    )
    assert w45.get("riesz_cal_cross", 0.0) > 0.25, f"Expected Sym^2 Riesz activation under 45-deg rotation: {w45}"
    assert float(np.max(np.abs(a0 - a45))) < 1e-10, f"0 vs 45 deg diff: {np.max(np.abs(a0 - a45))}"
    assert float(np.max(np.abs(a0 - a29))) < 1e-10, f"0 vs 29 deg diff: {np.max(np.abs(a0 - a29))}"

    # 2. Large tied block (dim = 8 > 6) Degree-3 Sym^2 1D quadratic-form fallback: O(8) invariance
    n_t8, n_e8 = 400, 80
    Q8, _ = np.linalg.qr(rng.normal(size=(n_t8, 8)))
    Q8 = Q8 - np.mean(Q8, axis=0, keepdims=True)
    Q8, _ = np.linalg.qr(Q8)
    X8_t = Q8 * np.sqrt(n_t8)
    X8_e = rng.normal(size=(n_e8, 8))
    R8, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    z_t8 = rng.choice([-1.0, 1.0], size=(n_t8, 1))
    z_e8 = rng.choice([-1.0, 1.0], size=(n_e8, 1))
    A8 = (rng.uniform(size=n_t8) < expit(2.2 * X8_t[:, 0] * X8_t[:, 1] * z_t8[:, 0])).astype(np.float64)
    pools8 = [("tab", 0, 8), ("ts", 8, 9)]
    _, _, nf8_1, zb8_1, zeb8_1, _ = _build_multipool_cross_modal_riesz_blocks(
        np.hstack([X8_t, z_t8]), np.hstack([X8_e, z_e8]), pools8, None, None, A8,
        marg_scores_fn=_marginal_relevance_scores,
    )
    _, _, nf8_2, zb8_2, zeb8_2, _ = _build_multipool_cross_modal_riesz_blocks(
        np.hstack([X8_t @ R8, z_t8]), np.hstack([X8_e @ R8, z_e8]), pools8, None, None, A8,
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf8_1 == nf8_2 and nf8_1 >= 1, f"Expected O(8) quadratic-form fallback to fire: {nf8_1} vs {nf8_2}"
    assert float(np.max(np.abs(zb8_1 - zb8_2))) < 1e-11
    assert float(np.max(np.abs(zeb8_1 - zeb8_2))) < 1e-11
    _, _, _, _, zeb8_one, _ = _build_multipool_cross_modal_riesz_blocks(
        np.hstack([X8_t, z_t8]), np.hstack([X8_e[:1], z_e8[:1]]), pools8, None, None, A8,
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert float(np.max(np.abs(zeb8_1[:1] - zeb8_one))) == 0.0

    # 3. Straddling 5-pool dim(G_1) = 5 tied blocks terminate cleanly under N_comp <= 1,200
    n_t5, n_e5 = 200, 40
    Q5_all, _ = np.linalg.qr(rng.normal(size=(n_t5, 25)))
    Q5_all = Q5_all - np.mean(Q5_all, axis=0, keepdims=True)
    Q5_all, _ = np.linalg.qr(Q5_all)
    X5_t = Q5_all * np.sqrt(n_t5)
    X5_e = rng.normal(size=(n_e5, 25))
    pools5 = [(f"p{i}", 5 * i, 5 * (i + 1)) for i in range(5)]
    A5 = (rng.uniform(size=n_t5) < expit(1.5 * X5_t[:, 0] * X5_t[:, 5])).astype(np.float64)
    zf5, ze5, nf5, zb5, zeb5, nb5 = _build_multipool_cross_modal_riesz_blocks(
        X5_t, X5_e, pools5, None, None, A5, marg_scores_fn=_marginal_relevance_scores,
    )
    assert np.all(np.isfinite(zf5)) and np.all(np.isfinite(ze5)) and np.all(np.isfinite(zb5)) and np.all(np.isfinite(zeb5))


def test_p1_f01_crossfit_null_calibration_and_p1_d08_reversal_symmetry() -> None:
    """M1g P1-D08 & P1-F01 mandatory regression fixtures (Astra #1f):
    1. Astra #1f 128-row treatment-reversal fixture (A=(X+1)/2, g=XYZ, e_hat=0.4+0.12*g):
       exact swap invariance (0.0 selection/feature discrepancy under A->1-A, e->1-e) +
       exact zero-residual-norm guard when e_hat == A.
    2. Astra #1f P1-F01 randomized null (n=256, d=25 & d=8): end-to-end
       _build_multipool_cross_modal_riesz_blocks passes at <= 3% under the null
       (down from 100% / 2,000/2,000 adaptive self-screening inflation!).
    """
    # 1. Exact Astra #1f 128-row treatment-reversal fixture (with 2-dir Bonferroni P1-08:
    # e_rev = 0.4 + 0.14*g yields Q ~ 9.48 > chi2.isf(0.005, 1) = 7.879 so both directions pass)
    grid = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)], dtype=np.float64)
    XYZ_128 = np.vstack([grid] * 16)
    g128 = XYZ_128[:, 0] * XYZ_128[:, 1] * XYZ_128[:, 2]
    A_rev = (XYZ_128[:, 0] + 1.0) / 2.0
    e_rev = 0.4 + 0.14 * g128
    pools_rev = [("tab", 0, 2), ("ts", 2, 3)]
    zf_1, ze_1, nf_1, zb_1, zeb_1, nb_1 = _build_multipool_cross_modal_riesz_blocks(
        XYZ_128, grid, pools_rev, None, None, A_rev, e_tr=e_rev,
        marg_scores_fn=_marginal_relevance_scores,
    )
    zf_2, ze_2, nf_2, zb_2, zeb_2, nb_2 = _build_multipool_cross_modal_riesz_blocks(
        XYZ_128, grid, pools_rev, None, None, 1.0 - A_rev, e_tr=1.0 - e_rev,
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf_1 == nf_2 and nf_1 >= 1 and nb_1 == nb_2
    assert float(np.max(np.abs(zb_1 - zb_2))) < 1e-13
    assert float(np.max(np.abs(zeb_1 - zeb_2))) < 1e-13

    # Verify exact 2-dir Bonferroni rejection on borderline Q = 6.97125567322 (p_raw=0.00828, 2*p_raw=0.01657 > 0.01)
    e_rev_border = 0.4 + 0.12 * g128
    _, _, nf_b1, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        XYZ_128, grid, pools_rev, None, None, A_rev, e_tr=e_rev_border,
        marg_scores_fn=_marginal_relevance_scores,
    )
    _, _, nf_b2, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        XYZ_128, grid, pools_rev, None, None, 1.0 - A_rev, e_tr=1.0 - e_rev_border,
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf_b1 == nf_b2 == 0

    # Zero-residual-norm guard (e_tr == A_rev -> residual cleanly omitted, finite output, exact swap symmetry)
    zf_z1, _, nf_z1, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        XYZ_128, grid, pools_rev, None, None, A_rev, e_tr=A_rev,
        marg_scores_fn=_marginal_relevance_scores,
    )
    zf_z2, _, nf_z2, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
        XYZ_128, grid, pools_rev, None, None, 1.0 - A_rev, e_tr=1.0 - A_rev,
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf_z1 == nf_z2 and np.all(np.isfinite(zf_z1))

    # 2. Astra #1f P1-F01 randomized null on actual _build_multipool_cross_modal_riesz_blocks
    # Test BOTH d=8 (tied_fb quadratic-form) and d=25 (large_fb Deg-2 linear/bilinear + Deg-3 quadratic-form)
    rng = np.random.default_rng(1901)
    n_null = 256
    z_alt = np.where(np.arange(n_null) % 2 == 0, 1.0, -1.0)[:, None]
    z_ev = np.array([[1.0], [-1.0]], dtype=np.float64)
    for d_tied, mp_ax, mc_cap in ((8, 10, 16), (25, 6, 0)):
        G = rng.normal(size=(n_null, d_tied))
        G = G - np.mean(G, axis=0, keepdims=True)
        Qb, _ = np.linalg.qr(G)
        X_tied = Qb * np.sqrt(n_null)
        X_ev = np.zeros((2, d_tied), dtype=np.float64)
        X_all = np.hstack([X_tied, z_alt])
        Xe_all = np.hstack([X_ev, z_ev])
        pools_n = [("tab", 0, d_tied), ("ts", d_tied, d_tied + 1)]
        n_trials = 150
        n_fired = 0
        for _ in range(n_trials):
            A_null = np.zeros(n_null, dtype=np.float64)
            A_null[rng.choice(n_null, size=n_null // 2, replace=False)] = 1.0
            _, _, nf_n, _, _, _ = _build_multipool_cross_modal_riesz_blocks(
                X_all, Xe_all, pools_n, None, None, A_null,
                marg_scores_fn=_marginal_relevance_scores,
                max_pool_axes=mp_ax,
                max_cross=mc_cap,
            )
            if nf_n > 0:
                n_fired += 1
        assert n_fired <= 8, (
            f"P1-F01 null inflation on d={d_tied}: fired {n_fired}/{n_trials} (expected ~1-2%, <= 8)"
        )


def test_p1_d08_m1i_canonical_physical_arm_and_32768row_fixture() -> None:
    """M1i P1-D08 mandatory regression fixtures (Astra #1h):
    1. Canonical physical-arm orientation A_phys[i] = 1{A_tr[i] != A_tr[0]} with propensity
       fitted directly on A_phys yields EXACT 0.0 ULP swap invariance on both the 128-row
       fixture (Q = 6.97125567322) AND Astra #1h's extreme-conditioning 32,768-row fixture
       (sigma_r = 1.203e-4 right at chi2.isf(0.01, 1) = 6.634896601021217).
    2. Conditioning-aware uncertainty bound Delta_num(Q_B) strictly covers the externally
       complemented fl(1 - e_hat) straddle on the 32,768-row fixture (~8.61e-8 vs ~2.14e-10).
    3. End-to-end UnifiedCausalPipelineV35(use_cross_modal_riesz=True) is swap-symmetric
       when A[0] == 0 vs A_sw[0] == 1.
    """
    from scipy import stats as sp_stats

    grid = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)], dtype=np.float64)
    pools_ab = [("tab", 0, 2), ("ts", 2, 3)]
    q_crit_1 = float(sp_stats.chi2.isf(0.01, df=1))

    # 1. Exact 128-row fixture: verify exact Q = 6.97125567322 (rejected under 2-dir Bonferroni
    # 2*p_raw = 0.01657 > 0.01) and exact 0.0 ULP selection under canonical orientation at 0.14*g (Q ~ 9.48)
    XYZ_128 = np.vstack([grid] * 16)
    g128 = XYZ_128[:, 0] * XYZ_128[:, 1] * XYZ_128[:, 2]
    A_128 = (XYZ_128[:, 0] + 1.0) / 2.0
    e_128 = 0.4 + 0.12 * g128
    dirs_128 = _canonical_physical_arm_directions(A_128, e_128)
    assert dirs_128 is not None and dirs_128[3] is not None
    q_128 = float(len(g128)) * float(np.dot(g128 / np.linalg.norm(g128), dirs_128[3]) ** 2)
    assert abs(q_128 - 6.97125567322) < 1e-9, f"Expected Q=6.97125567322, got {q_128}"
    A_phys_128_a = (A_128 != A_128[0]).astype(np.float64)
    A_phys_128_b = ((1.0 - A_128) != (1.0 - A_128)[0]).astype(np.float64)
    assert np.array_equal(A_phys_128_a, A_phys_128_b)
    e_128_bonf = 0.4 + 0.14 * g128
    _, _, nf_128a, zb_128a, zeb_128a, nb_128a = _build_multipool_cross_modal_riesz_blocks(
        XYZ_128, grid, pools_ab, None, None, A_128, e_tr=e_128_bonf,
        t_phys_tr=A_phys_128_a, e_phys_tr=e_128_bonf,
        marg_scores_fn=_marginal_relevance_scores,
    )
    _, _, nf_128b, zb_128b, zeb_128b, nb_128b = _build_multipool_cross_modal_riesz_blocks(
        XYZ_128, grid, pools_ab, None, None, 1.0 - A_128, e_tr=1.0 - e_128_bonf,
        t_phys_tr=A_phys_128_b, e_phys_tr=e_128_bonf,
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf_128a == nf_128b == 1 and nb_128a == nb_128b == 1
    assert np.array_equal(zb_128a, zb_128b) and np.array_equal(zeb_128a, zeb_128b)

    # 2. Exact Astra #1h 32,768-row extreme-conditioning reversal fixture
    XYZ_32k = np.vstack([grid] * 4096)  # (32768, 3)
    x, y, z = XYZ_32k[:, 0], XYZ_32k[:, 1], XYZ_32k[:, 2]
    g_32k = x * y * z
    g_unit = g_32k / float(np.linalg.norm(g_32k))
    A_32k = (x + 1.0) / 2.0
    e_32k = A_32k - 0.00012031 * x * (1.0 + 0.014231021826119149 * y * z)

    # (2a) End-to-end canonical physical-arm orientation: fit e_phys directly on A_phys (zero 1-e complement!)
    def _fit_e_phys_direct(A_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a_p = (A_in != A_in[0]).astype(np.float64)
        # Physical x-sign is uniquely determined by a_p (identical for A and 1-A!)
        x_p = 2.0 * a_p - 1.0
        e_p = a_p - 0.00012031 * x_p * (1.0 + 0.014231021826119149 * y * z)
        return a_p, e_p

    ap_orig, ep_orig = _fit_e_phys_direct(A_32k)
    ap_rev, ep_rev = _fit_e_phys_direct(1.0 - A_32k)
    assert np.array_equal(ap_orig, ap_rev) and np.array_equal(ep_orig, ep_rev)

    d_orig = _canonical_physical_arm_directions(A_32k, e_32k, t_phys_tr=ap_orig, e_phys_tr=ep_orig)
    d_rev = _canonical_physical_arm_directions(1.0 - A_32k, 1.0 - e_32k, t_phys_tr=ap_rev, e_phys_tr=ep_rev)
    assert d_orig is not None and d_rev is not None and d_orig[3] is not None and d_rev[3] is not None
    assert np.array_equal(d_orig[1], d_rev[1]) and np.array_equal(d_orig[3], d_rev[3])
    q_phys_orig = float(len(g_32k)) * float(np.dot(g_unit, d_orig[3]) ** 2)
    q_phys_rev = float(len(g_32k)) * float(np.dot(g_unit, d_rev[3]) ** 2)
    assert q_phys_orig == q_phys_rev  # exact 0.0 ULP!

    _, _, nf_32a, zb_32a, zeb_32a, nb_32a = _build_multipool_cross_modal_riesz_blocks(
        XYZ_32k, grid, pools_ab, None, None, A_32k, e_tr=e_32k,
        t_phys_tr=ap_orig, e_phys_tr=ep_orig,
        marg_scores_fn=_marginal_relevance_scores,
    )
    _, _, nf_32b, zb_32b, zeb_32b, nb_32b = _build_multipool_cross_modal_riesz_blocks(
        XYZ_32k, grid, pools_ab, None, None, 1.0 - A_32k, e_tr=1.0 - e_32k,
        t_phys_tr=ap_rev, e_phys_tr=ep_rev,
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf_32a == nf_32b and nb_32a == nb_32b
    assert np.array_equal(zb_32a, zb_32b) and np.array_equal(zeb_32a, zeb_32b)

    # (2b) Standalone externally complemented fl(1.0 - e_32k) falls strictly inside Delta_num(Q_B)
    d_ext_o = _canonical_physical_arm_directions(A_32k, e_32k)
    d_ext_r = _canonical_physical_arm_directions(1.0 - A_32k, 1.0 - e_32k)
    assert d_ext_o is not None and d_ext_r is not None
    assert d_ext_o[2] is not None and d_ext_o[3] is not None and d_ext_r[3] is not None
    q_ext_o = float(len(g_32k)) * float(np.dot(g_unit, d_ext_o[3]) ** 2)
    q_ext_r = float(len(g_32k)) * float(np.dot(g_unit, d_ext_r[3]) ** 2)
    sigma_r = float(np.std(d_ext_o[2]))
    assert abs(sigma_r - 0.0001203221821) < 1e-11
    delta_num = _cross_modal_num_uncertainty_bound(q_ext_o, len(g_32k), sigma_r, kappa_perp=1.0)
    assert 8.0e-8 <= delta_num <= 9.2e-8, f"Expected Delta_num ~8.61e-8, got {delta_num}"
    assert abs(q_ext_o - q_crit_1) < delta_num and abs(q_ext_r - q_crit_1) < delta_num
    assert abs(q_ext_o - q_ext_r) < delta_num

    # 3. End-to-end UnifiedCausalPipelineV35(use_cross_modal_riesz=True) swap symmetry
    rng = np.random.default_rng(20260908)
    n_c, n_q = 120, 24
    X_c = rng.normal(size=(n_c, 6))
    X_q = rng.normal(size=(n_q, 6))
    A_c = (rng.uniform(size=n_c) < expit(0.7 * X_c[:, 0] * X_c[:, 3])).astype(np.int64)
    A_c[0] = 0  # guarantee A[0] == 0 vs A_sw[0] == 1 so flip_prop_phys differs!
    Y_c = 1.0 + 0.6 * X_c[:, 0] + (0.8 + 0.5 * X_c[:, 1]) * A_c + rng.normal(scale=0.4, size=n_c)
    st_a = FactualStudy(
        study_id="p1_d08_swap_a",
        modality="tabular_only",
        outcome_type="continuous",
        X_manual_ctx=X_c,
        X_manual_q=X_q,
        A_ctx=A_c.astype(np.int8),
        Y_ctx=Y_c,
        n_q=n_q,
    )
    st_b = FactualStudy(
        study_id="p1_d08_swap_b",
        modality="tabular_only",
        outcome_type="continuous",
        X_manual_ctx=X_c,
        X_manual_q=X_q,
        A_ctx=(1 - A_c).astype(np.int8),
        Y_ctx=Y_c,
        n_q=n_q,
    )
    est_kw = dict(
        use_cross_modal_riesz=True,
        use_neural_text=False,
        use_neural_mil=False,
        n_folds=2,
        n_fold_jobs=1,
        neural_device="cpu",
    )
    p_a = UnifiedCausalPipelineV35(**est_kw).fit_predict(st_a, seed=42)
    p_b = UnifiedCausalPipelineV35(**est_kw).fit_predict(st_b, seed=42)
    assert abs(float(p_a.ate) + float(p_b.ate)) < 1e-9, f"Swap ATE mismatch: {p_a.ate} vs {p_b.ate}"
    assert float(np.max(np.abs(np.asarray(p_a.cate) + np.asarray(p_b.cate)))) < 1e-9
    assert float(np.max(np.abs(np.asarray(p_a.mu0) - np.asarray(p_b.mu1)))) < 1e-9
    assert float(np.max(np.abs(np.asarray(p_a.mu1) - np.asarray(p_b.mu0)))) < 1e-9


def test_p1_d08_m1j_guard_crossing_and_hadamard_adaptive_fixtures() -> None:
    """M1j P1-D08 mandatory regression fixtures (Astra #1i):
    1. 128-row residual-guard discontinuity fixture (sigma_r ~ 1e-12):
       - External complement fl(1 - e) crosses 1e-12 guard (r_active True vs False);
         _cross_modal_residual_guard_stable flags BOTH as unresolved BEFORE Delta_num^fixed,
         and Delta_num^fixed(..., r_active=False, sigma_r=0.0) is finite & well-defined.
       - End-to-end canonical physical-arm orientation (t_phys_tr, e_phys_tr) yields exact
         0.0 ULP invariance under A <-> 1 - A AND survives 45-degree rotation of the tied pool!
    2. 256-row 25-D Hadamard nearly-degenerate adaptive projector fixture:
       - End-to-end canonical physical-arm orientation yields exact 0.0 ULP swap invariance
         and O(25) rotation invariance even when one half's fitted adaptive projector norm is tiny.
    """
    # 1. Exact Astra #1i 128-row residual-guard discontinuity fixture
    grid = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)], dtype=np.float64)
    XYZ_128 = np.vstack([grid] * 16)
    x, y, z = XYZ_128[:, 0], XYZ_128[:, 1], XYZ_128[:, 2]
    A_128 = (1.0 + x) / 2.0
    e_guard = A_128 - 1e-12 * x * (1.0 + 0.28 * y * z) / np.sqrt(1.0 + 0.28 ** 2)
    e_guard[A_128 == 0.0] += 3e-18
    e_guard[A_128 == 0.0] += 3e-18
    pools_ab = [("tab", 0, 2), ("ts", 2, 3)]

    # (1a) Standalone external complement triggers guard crossing, caught by _cross_modal_residual_guard_stable
    d_o = _canonical_physical_arm_directions(A_128, e_guard)
    d_r = _canonical_physical_arm_directions(1.0 - A_128, 1.0 - e_guard)
    assert d_o is not None and d_r is not None
    assert d_o[3] is not None and d_r[3] is None  # crosses 1e-12 guard under external 1 - e!
    se_o = float(np.std(e_guard))
    sr_o = float(np.std((A_128 - 0.5) - (e_guard - 0.5)))
    e_rt = 1.0 - (1.0 - e_guard)
    se_r = float(np.std(e_rt))
    sr_r = float(np.std((A_128 - 0.5) - (e_rt - 0.5)))
    assert sr_o > 1e-12 and sr_r <= 1e-12
    assert not _cross_modal_residual_guard_stable(se_o, sr_o)
    assert not _cross_modal_residual_guard_stable(se_r, sr_r)
    # Omitted-residual bound is well-defined even at sigma_r == 0.0
    dn_omitted = _cross_modal_num_uncertainty_bound(0.0, len(A_128), 0.0, kappa_perp=1.0, r_active=False)
    assert np.isfinite(dn_omitted) and dn_omitted > 0.0

    # (1b) End-to-end canonical physical-arm orientation eliminates discontinuity to exact 0.0 ULP
    def _direct_guard_e(A_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a_p = (A_in != A_in[0]).astype(np.float64)
        x_p = 2.0 * a_p - 1.0
        e_p = a_p - 1e-12 * x_p * (1.0 + 0.28 * y * z) / np.sqrt(1.0 + 0.28 ** 2)
        e_p[a_p == 0.0] += 3e-18
        e_p[a_p == 0.0] += 3e-18
        return a_p, e_p

    ap_o, ep_o = _direct_guard_e(A_128)
    ap_r, ep_r = _direct_guard_e(1.0 - A_128)
    _, _, nf_ga, zb_ga, zeb_ga, nb_ga = _build_multipool_cross_modal_riesz_blocks(
        XYZ_128, grid, pools_ab, None, None, A_128, e_tr=e_guard,
        t_phys_tr=ap_o, e_phys_tr=ep_o,
        marg_scores_fn=_marginal_relevance_scores,
    )
    _, _, nf_gb, zb_gb, zeb_gb, nb_gb = _build_multipool_cross_modal_riesz_blocks(
        XYZ_128, grid, pools_ab, None, None, 1.0 - A_128, e_tr=1.0 - e_guard,
        t_phys_tr=ap_r, e_phys_tr=ep_r,
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf_ga == nf_gb == 1 and nb_ga == nb_gb == 1
    assert np.array_equal(zb_ga, zb_gb) and np.array_equal(zeb_ga, zeb_gb)

    # Also verify 45-degree rotation of the tied pool under canonical orientation
    R45 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64) / np.sqrt(2.0)
    XYZ_128_45 = np.hstack([XYZ_128[:, :2] @ R45, XYZ_128[:, 2:3]])
    grid_45 = np.hstack([grid[:, :2] @ R45, grid[:, 2:3]])
    _, _, nf_g45, zb_g45, zeb_g45, _ = _build_multipool_cross_modal_riesz_blocks(
        XYZ_128_45, grid_45, pools_ab, None, None, 1.0 - A_128, e_tr=1.0 - e_guard,
        t_phys_tr=ap_r, e_phys_tr=ep_r,
        marg_scores_fn=_marginal_relevance_scores,
    )
    assert nf_g45 == 1
    assert float(np.max(np.abs(zb_ga - zb_g45))) < 1e-13
    assert float(np.max(np.abs(zeb_ga - zeb_g45))) < 1e-13

    # 2. Exact 256-row 25-D Hadamard nearly-degenerate adaptive projector fixture
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(8):  # 2^8 = 256
        H = np.block([[H, H], [H, -H]])
    B_had = H[:, 1:26].copy()  # (256, 25), all 25 singular values == 16.0 -> 1 large tied block!
    z_had = H[:, 26:27].copy()  # orthogonal +/-1 companion
    n_h = 256
    perm_h = np.random.default_rng(np.random.SeedSequence([20260908, n_h, 25, 1])).permutation(n_h)
    I0 = np.sort(perm_h[::2])
    I1 = np.sort(perm_h[1::2])
    # Construct A_h and e_h with strong signal on I1 and near-zero (tiny ~1e-7) projector on I0
    sig_col = B_had[:, 0] * z_had[:, 0]
    A_h = (H[:, 27] > 0.0).astype(np.float64)
    A_h[0] = 0.0
    r_des = np.zeros(n_h, dtype=np.float64)
    r_des[I0] = 1e-7 * sig_col[I0]
    r_des[I1] = 0.25 * sig_col[I1]
    e_h = np.clip(A_h - 0.15 * (A_h - 0.5) - r_des, 1e-4, 1.0 - 1e-4)

    X_had = np.hstack([B_had, z_had])
    Xe_had = np.hstack([B_had[:8], z_had[:8]])
    pools_h = [("tab", 0, 25), ("ts", 25, 26)]
    ap_h1 = (A_h != A_h[0]).astype(np.float64)
    ap_h2 = ((1.0 - A_h) != (1.0 - A_h)[0]).astype(np.float64)
    assert np.array_equal(ap_h1, ap_h2)

    # End-to-end canonical orientation: exact 0.0 ULP swap invariance
    zf_h1, ze_h1, nf_h1, zb_h1, zeb_h1, nb_h1 = _build_multipool_cross_modal_riesz_blocks(
        X_had, Xe_had, pools_h, None, None, A_h, e_tr=e_h,
        t_phys_tr=ap_h1, e_phys_tr=e_h,
        marg_scores_fn=_marginal_relevance_scores,
        max_pool_axes=6,
    )
    zf_h2, ze_h2, nf_h2, zb_h2, zeb_h2, nb_h2 = _build_multipool_cross_modal_riesz_blocks(
        X_had, Xe_had, pools_h, None, None, 1.0 - A_h, e_tr=1.0 - e_h,
        t_phys_tr=ap_h2, e_phys_tr=e_h,
        marg_scores_fn=_marginal_relevance_scores,
        max_pool_axes=6,
    )
    assert nf_h1 == nf_h2 and nb_h1 == nb_h2
    assert np.array_equal(zf_h1, zf_h2) and np.array_equal(ze_h1, ze_h2)
    assert np.array_equal(zb_h1, zb_h2) and np.array_equal(zeb_h1, zeb_h2)

    # Also verify O(25) rotation invariance on the pure adaptive large-tied bilinear projector
    R25, _ = np.linalg.qr(np.random.default_rng(2026).standard_normal((25, 25)))
    X_had_rot = np.hstack([B_had @ R25, z_had])
    Xe_had_rot = np.hstack([B_had[:8] @ R25, z_had[:8]])
    _, _, nf_h0, zb_h0, zeb_h0, nb_h0 = _build_multipool_cross_modal_riesz_blocks(
        X_had, Xe_had, pools_h, None, None, A_h, e_tr=e_h,
        t_phys_tr=ap_h1, e_phys_tr=e_h,
        marg_scores_fn=_marginal_relevance_scores,
        max_pool_axes=6,
        max_cross=0,
        max_cross_3way=0,
    )
    _, _, nf_hr, zb_hr, zeb_hr, nb_hr = _build_multipool_cross_modal_riesz_blocks(
        X_had_rot, Xe_had_rot, pools_h, None, None, 1.0 - A_h, e_tr=1.0 - e_h,
        t_phys_tr=ap_h2, e_phys_tr=e_h,
        marg_scores_fn=_marginal_relevance_scores,
        max_pool_axes=6,
        max_cross=0,
        max_cross_3way=0,
    )
    assert nf_h0 == 1 and nf_hr == 1 and nb_h0 == 1 and nb_hr == 1
    assert float(np.max(np.abs(zb_h0 - zb_hr))) < 1e-12
    assert float(np.max(np.abs(zeb_h0 - zeb_hr))) < 1e-12
