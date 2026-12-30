"""Unit and invariance tests for UnifiedCausalPipelineV35 & neural_text pooling modes."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit

from oci.swarm_pipeline.neural_text import FrozenClinicalNoteEmbedder, _chunk_token_ids
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote
from oci.swarm_pipeline.unified_v3 import (
    UnifiedCausalPipelineV34,
    UnifiedCausalPipelineV35,
    _reconstruct_deployed_arms_fold,
    _select_deployed_rule_oof,
)


def _toy_note_encoder(texts):
    """Deterministic row-independent 4D encoder highlighting sparse clinical cues."""
    out = np.zeros((len(texts), 4), dtype=np.float64)
    for i, t in enumerate(texts):
        low = str(t).lower()
        v = np.array(
            [
                1.0 if "routine" in low else 0.1,
                2.5 if "frail" in low else 0.05,
                2.5 if "renal" in low else 0.05,
                1.0 if "follow" in low else 0.2,
            ],
            dtype=np.float64,
        )
        out[i] = v
    return out


def test_neural_text_patient_mean_max_pooling_burst_invariance_and_zero_leakage() -> None:
    """Verify mean_max patient pooling preserves sparse peak notes, exact burst invariance & zero query leakage."""
    h_normal = PatientHistory(
        notes=(
            PatientNote(-30.0, "clinic", "routine follow up"),
            PatientNote(-20.0, "clinic", "routine follow up"),
            PatientNote(-10.0, "clinic", "frail status noted"),
            PatientNote(-1.0, "clinic", "routine follow up"),
        )
    )
    h_burst = PatientHistory(
        notes=(
            PatientNote(-30.0, "clinic", "routine follow up"),
            PatientNote(-29.0, "clinic", "routine follow up"),
            PatientNote(-28.0, "clinic", "routine follow up"),
            PatientNote(-20.0, "clinic", "routine follow up"),
            PatientNote(-10.0, "clinic", "frail status noted"),
            PatientNote(-9.0, "clinic", "frail status noted"),
            PatientNote(-1.0, "clinic", "routine follow up"),
        )
    )
    h_other = PatientHistory(
        notes=(
            PatientNote(-25.0, "clinic", "routine follow up"),
            PatientNote(-5.0, "clinic", "renal impairment noted"),
        )
    )

    emb = FrozenClinicalNoteEmbedder(
        pooling="mean",
        chunk_pooling="max",
        patient_pooling="mean_max",
        semantic_mean_dim=4,
        semantic_max_dim=4,
        semantic_recency_dim=4,
        drift_svd_dim=4,
        use_global_cache=False,
        encode_fn=_toy_note_encoder,
        encode_fn_id="toy_pool_v1",
    )
    batch = emb.embed_histories([h_normal, h_burst, h_other])
    assert batch.max_embeds is not None
    # Patient max embedding MUST be 100% invariant to duplicating existing notes!
    assert float(np.max(np.abs(batch.max_embeds[0] - batch.max_embeds[1]))) < 1e-14
    # Meanwhile max embedding preserves a MUCH stronger peak on axis 1 ("frail") than mean embedding
    assert batch.max_embeds[0, 1] > batch.mean_embeds[0, 1] + 0.15

    # Fold-local SVD emits BOTH mean and max features cleanly and has exact 0.0 query leakage
    bf_tr1 = emb.clone().fit_transform([h_normal, h_other, h_normal, h_other])
    assert any(nm.startswith("nsem__mean_") for nm in bf_tr1.feature_names["neural_semantic_svd"])
    assert any(nm.startswith("nsem__max_") for nm in bf_tr1.feature_names["neural_semantic_svd"])

    # Single-note cohort suppresses redundant max SVD block cleanly (no collinear copy of mean)
    h_single = [
        PatientHistory(notes=(PatientNote(-1.0, "c", "routine follow up"),)),
        PatientHistory(notes=(PatientNote(-1.0, "c", "frail status noted"),)),
        PatientHistory(notes=(PatientNote(-1.0, "c", "renal impairment noted"),)),
    ]
    bf_single = emb.clone().fit_transform(h_single)
    assert any(nm.startswith("nsem__mean_") for nm in bf_single.feature_names["neural_semantic_svd"])
    assert not any(nm.startswith("nsem__max_") for nm in bf_single.feature_names["neural_semantic_svd"])


def test_v35_unweighted_orth_rloss_rejects_misspecified_prognosis_and_preserves_v34() -> None:
    """V3.5 gate still strictly rejects Astra §3.3 misspecified prognosis & V3.4 stays bit-for-bit identical."""
    # 1. Astra §3.3 counterexample (Y=h, m=0, e=0.5+0.3g, candidate tau=1.2*al*g*h): MUST reject!
    g = np.repeat([-1.0, 1.0], 100)
    h = np.tile(np.repeat([-1.0, 1.0], 50), 2)
    p = 0.5 + 0.3 * g
    a = (np.tile(np.arange(50), 4) < 50 * p).astype(float)
    alphas = (0.0, 0.25, 0.5, 0.75, 1.0)
    dep = {
        al: _reconstruct_deployed_arms_fold(
            h * 0.0, h * 0.0, h * 0.0,
            1.2 * g * h * al, 1.2 * g * h * al, 1.2 * g * h * al,
            a, h, p, 0.0, 0.0,
            outcome_type="continuous", force_constant_contrast=(al == 0.0),
            skip_binary_recal=True, midpoint_preserving_proj=True,
        )[:2]
        for al in alphas
    }
    sel_a, diag = _select_deployed_rule_oof(
        alphas, dep, a, h,
        outcome_type="continuous", z_margin=1.66, require_candidate_accepted=True,
        e_oof=p, require_orthogonal_rloss=True, unweighted_orth_rloss=True, orth_rloss_z_ratio=0.5,
    )
    assert sel_a == 0.0, f"V3.5 gate falsely opened on misspecified prognosis: {diag}"

    # 2. Exact alpha==0 flatness on V3.5 (even on bounded binary null where fold ATEs vary slightly!)
    rng = np.random.default_rng(20261221)
    n = 180
    X = rng.normal(size=(n, 5))
    Xq = rng.normal(size=(30, 5))
    A = (rng.random(n) < expit(0.5 * X[:, 0])).astype(np.int8)
    Y = (rng.random(n) < expit(-0.4 + 0.7 * X[:, 1] + 0.3 * A)).astype(float)
    st = FactualStudy("v35_bin_null", "binary", "tabular_only", A, Y, 30, X, Xq)
    p35 = UnifiedCausalPipelineV35(
        n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    ).fit_predict(st, seed=0)
    p35.validate(30, "binary")
    if p35.extra["selected_alpha"] == 0.0:
        assert float(np.ptp(p35.cate)) == 0.0, f"Expected exact constant CATE at alpha=0, got ptp={np.ptp(p35.cate)}"
        assert float(np.std(p35.cate)) < 1e-15

    # 3. V3.4 determinism & resolved provenance check (Astra §7.2: None when neural_text disabled!)
    p34a = UnifiedCausalPipelineV34(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1).fit_predict(st, seed=0)
    p34b = UnifiedCausalPipelineV34(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1).fit_predict(st, seed=0)
    assert float(np.max(np.abs(p34a.cate - p34b.cate))) == 0.0
    assert p35.extra["neural_text_active"] is False
    assert p35.extra["neural_embedder_class"] is None
    assert p35.extra["neural_note_pooling"] is None
    assert p35.extra["neural_chunk_pooling"] is None
    assert p35.extra["neural_patient_pooling"] is None
    assert p35.extra["neural_max_length"] is None
    assert p35.extra["neural_max_chunks_per_note"] is None
    assert p35.extra["neural_chunk_overlap"] is None


def test_sliding_chunk_overlap_and_high_chunk_cap() -> None:
    """Verify sliding chunk overlap guarantees >= chunk_overlap shared tokens & preserves chunk_overlap=0."""
    ids = list(range(600))
    ch_no_ov = _chunk_token_ids(ids, inner_len=62, strategy="sliding", max_chunks=20, chunk_overlap=0)
    ch_ov12 = _chunk_token_ids(ids, inner_len=62, strategy="sliding", max_chunks=20, chunk_overlap=12)
    assert len(ch_ov12) > len(ch_no_ov)
    for c1, c2 in zip(ch_ov12[:-1], ch_ov12[1:]):
        shared = len(set(c1) & set(c2))
        assert shared >= 12, f"Expected >= 12 overlapping tokens between adjacent chunks, got {shared}"
    # Long real clinical note (~3,500 tokens) covered cleanly with 16 x 256-tok chunks & 24-tok overlap
    long_ids = list(range(3500))
    ch_long = _chunk_token_ids(long_ids, inner_len=254, strategy="sliding", max_chunks=16, chunk_overlap=24)
    assert len(ch_long) == 16
    assert ch_long[0][0] == 0 and ch_long[-1][-1] == 3499
    for c1, c2 in zip(ch_long[:-1], ch_long[1:]):
        assert len(set(c1) & set(c2)) >= 24


def test_v35_audit_probe1_rloss_baseline_contrast_and_offset_invariance() -> None:
    """Astra V3.5 Audit §2.1: exact R0 = R - W*tau0 baseline residual & treatment-offset invariance."""
    g = np.repeat([1.0, 1.0, -1.0, -1.0], 100)
    p = np.repeat([0.7, 0.3, 0.9, 0.1], 100)
    a = (np.tile(np.arange(100), 4) < p * 100).astype(float)
    b = np.repeat([0.6, -0.6, -0.6, 0.6], 100)
    alphas = (0.0, 0.25, 0.5, 0.75, 1.0)
    d = 0.5 * g
    seen: dict[tuple[float, float], tuple[float, float]] = {}
    for tau in (2.0, 0.0):
        y = b + a * tau
        dep = {al: (-d * al / 2.0, tau + d * al / 2.0) for al in alphas}
        W = a - p
        R = y - p * tau
        for ratio in (0.5, 1.0):
            chosen, diag = _select_deployed_rule_oof(
                alphas,
                dep,
                a,
                y,
                outcome_type="continuous",
                z_margin=1.66,
                require_candidate_accepted=True,
                e_oof=p,
                require_orthogonal_rloss=True,
                unweighted_orth_rloss=(ratio == 0.5),
                orth_rloss_z_ratio=ratio,
            )
            assert chosen == 0.0, f"Falsely opened at tau={tau}, ratio={ratio}: {diag}"
            for al in alphas[1:]:
                exp_diff = float(np.mean((R - W * (tau + al * d)) ** 2 - (R - W * tau) ** 2))
                got = diag["alpha_scores"][str(al)]
                assert got["orth_rloss_mean_diff"] == pytest.approx(exp_diff, abs=1e-12)
            s1 = diag["alpha_scores"]["1.0"]
            seen[(tau, ratio)] = (float(s1["orth_rloss_mean_diff"]), float(s1["orth_rloss_z_improv"]))
    for ratio in (0.5, 1.0):
        assert seen[(2.0, ratio)][0] == pytest.approx(seen[(0.0, ratio)][0], abs=1e-12)
        assert seen[(2.0, ratio)][1] == pytest.approx(seen[(0.0, ratio)][1], abs=1e-12)


@pytest.mark.parametrize("outcome_type", ["binary", "continuous", "rmst"])
def test_v35_audit_probe2_complete_treatment_separation_abstains(outcome_type: str) -> None:
    """Astra V3.5 Audit §2.2: complete separation (A = X) must abstain cleanly across all endpoints."""
    a = np.tile([0, 1], 200).astype(np.int8)
    x = a.astype(float)[:, None]
    y = a.astype(float)
    kw: dict = {}
    if outcome_type == "rmst":
        y = 0.1 + 0.9 * y
        kw.update(event_time_ctx=y, event_indicator_ctx=(1 - a), rmst_horizon=1.0)
    st = FactualStudy("no_overlap", outcome_type, "tabular_only", a, y, 20, x, x[:20], **kw)
    p = UnifiedCausalPipelineV35(
        n_folds=5, n_fold_jobs=1, use_neural_numeric=False, use_neural_text=False
    ).fit_predict(st, seed=0)
    p.validate(20, outcome_type)
    assert p.extra["abstained"] is True
    assert p.extra["point_estimate_withheld"] is True
    assert p.extra["abstention_reason"] == "treatment_positivity_violation"
    assert not np.isfinite(p.ate)
    assert p.extra["overlap_population_mass"] == pytest.approx(0.0, abs=1e-9)
    assert p.extra["propensity_oof_auroc"] == pytest.approx(1.0, abs=1e-6)
    if outcome_type in ("binary", "rmst"):
        mlo, mhi = p.extra["manski_ate_bound"]
        assert mlo <= 0.0 <= mhi


def test_v35_audit_probe3_and_4_rmst_small_parity_support_and_confounded_bounds() -> None:
    """Astra V3.5 Audit §3.1–§3.2: k=18/20 + 3-bit parity abstain; 4-bit confounded bounds safe."""
    from oci.swarm_pipeline.unified_v3 import _check_conditional_rmst_support_and_bounds

    n = 200
    a = np.tile([0, 1], n).astype(np.int8)
    for k in (18, 20, 30):
        s = np.arange(n * 2) // 2 < k
        t = np.where(s, np.where(a, 0.2, 0.3), 1.0)
        e = (s & (a == 0)).astype(np.int8)
        r = _check_conditional_rmst_support_and_bounds(
            t_norm_ctx=t, ev_ctx=e, a_int=a, Z_ctx=s[:, None].astype(float), horizon=1.0, g_min_threshold=0.03, seed=0
        )
        assert r["support_failed"] is True, f"small{k} escaped conditional support check"

    # 3-bit parity fully censored subgroup
    X3 = np.repeat(((np.arange(8)[:, None] >> np.arange(3)) & 1), 50, axis=0).astype(float)
    s3 = X3.sum(axis=1) % 2 == 1
    r3 = _check_conditional_rmst_support_and_bounds(
        t_norm_ctx=np.where(s3, np.where(a, 0.2, 0.3), 1.0),
        ev_ctx=(s3 & (a == 0)).astype(np.int8),
        a_int=a,
        Z_ctx=X3,
        horizon=1.0,
        g_min_threshold=0.03,
        seed=0,
    )
    assert r3["support_failed"] is True

    # 4-bit parity confounded RMST (both 80/20 and Astra 2026-12-21 §1.2 55/45):
    # Exact discrete 16-cell stratification yields exact [-0.005, +0.005] sensitivity bounds
    # (labeled certified_assumption_free=False), while assumption-free Manski covers 0.0.
    X4 = ((np.arange(1600)[:, None] // 100 >> np.arange(4)) & 1).astype(float)
    hi4 = X4.sum(axis=1) % 2 == 1
    for share in (80, 55):
        a4 = (np.arange(len(X4)) % 100 < np.where(hi4, share, 100 - share)).astype(np.int8)
        r4 = _check_conditional_rmst_support_and_bounds(
            t_norm_ctx=np.where(hi4, 0.99, 0.10),
            ev_ctx=(~hi4).astype(np.int8),
            a_int=a4,
            Z_ctx=X4,
            horizon=1.0,
            g_min_threshold=0.03,
            seed=0,
        )
        assert r4["support_failed"] is True
        ib4 = r4["identification_bounds"]
        assert ib4["certified_assumption_free"] is False
        assert ib4["ate_bound_low"] == pytest.approx(-0.005, abs=1e-6)
        assert ib4["ate_bound_high"] == pytest.approx(0.005, abs=1e-6)
        assert ib4["manski_ate_bound"][0] <= 0.0 <= ib4["manski_ate_bound"][1]

    # Continuous confounded RMST (no exact discrete cells): MUST NOT emit coarse-tree standardized bounds!
    rng_c = np.random.default_rng(7)
    Xc = rng_c.normal(size=(800, 4))
    hc = (Xc[:, 0] * Xc[:, 1] > 0)
    ac = (rng_c.random(800) < np.where(hc, 0.65, 0.35)).astype(np.int8)
    rc = _check_conditional_rmst_support_and_bounds(
        t_norm_ctx=np.where(hc, 0.99, 0.10),
        ev_ctx=(~hc).astype(np.int8),
        a_int=ac,
        Z_ctx=Xc,
        horizon=1.0,
        g_min_threshold=0.03,
        seed=0,
    )
    assert rc["support_failed"] is True
    ibc = rc["identification_bounds"]
    assert ibc["ate_bound_low"] is None and ibc["ate_bound_high"] is None
    assert ibc["manski_ate_bound"][0] <= 0.0 <= ibc["manski_ate_bound"][1]


def test_v35_audit_2026_12_21_early_events_partial_positivity_and_schema() -> None:
    """Astra 2026-12-21 §1.1, §1.3 & §6.2: evolving event-free risk set, small unsupported subgroup, strict schema."""
    from oci.swarm_pipeline.schema import CausalPrediction

    # §1.1 Early failures concealing total censoring of remaining risk set (k=0, 15, 20, 40, 60 -> ALL abstain!)
    a = np.tile([0, 1], 200).astype(np.int8)
    j = np.arange(400) // 2
    s = j < 100
    for k in (0, 20, 40, 60):
        early = j < k
        cens = (a == 1) & s & ~early
        t = np.select([early, cens, s], [0.10, 0.20, 0.35], 1.0)
        ev = (s & ~cens).astype(np.int8)
        st = FactualStudy(
            f"risk{k}", "rmst", "tabular_only", a, t, 16,
            s[:, None].astype(float), s[:16, None].astype(float),
            event_time_ctx=t, event_indicator_ctx=ev, rmst_horizon=1.0,
        )
        p = UnifiedCausalPipelineV35(
            n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
        ).fit_predict(st, seed=0)
        p.validate(16, "rmst", horizon=1.0)
        assert p.extra["abstained"] is True, f"risk{k} failed to abstain!"
        assert p.extra["abstention_reason"] == "insufficient_conditional_followup_support"

    # Control: 100% observed events (ZERO censoring) must NOT abstain!
    t_ev = np.where(s, 0.15, 1.0)
    ev_ev = s.astype(np.int8)
    st_ev = FactualStudy(
        "all_ev", "rmst", "tabular_only", a, t_ev, 16,
        s[:, None].astype(float), s[:16, None].astype(float),
        event_time_ctx=t_ev, event_indicator_ctx=ev_ev, rmst_horizon=1.0,
    )
    p_ev = UnifiedCausalPipelineV35(
        n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
    ).fit_predict(st_ev, seed=0)
    p_ev.validate(16, "rmst", horizon=1.0)
    assert p_ev.extra["abstained"] is False

    # §1.3 Fully treated 10% and 14% subgroups MUST abstain (no 15% cliff) & report unsupported mass!
    for k in (40, 56, 60):
        grp = (np.arange(400) < k).astype(float)
        a_p = np.where(grp > 0.5, 1, np.arange(400) % 2).astype(np.int8)
        st_p = FactualStudy(
            f"partial{k}", "continuous", "tabular_only", a_p, grp, 16, grp[:, None], grp[:16, None]
        )
        p_p = UnifiedCausalPipelineV35(
            n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
        ).fit_predict(st_p, seed=0)
        p_p.validate(16, "continuous")
        assert p_p.extra["abstained"] is True, f"partial{k} escaped positivity gate"
        assert p_p.extra["abstention_reason"] == "treatment_positivity_violation"
        assert p_p.extra["unsupported_mass_ctx"] == pytest.approx(k / 400.0, abs=0.02)

    # §6.2 Schema validation rejects np.inf on withheld fields and reversed/out-of-range Manski bounds
    p_inf = CausalPrediction(
        mu0=np.array([np.inf]), mu1=np.array([np.inf]), cate=np.array([np.inf]),
        ate=float("inf"), ate_se=float("inf"), ate_ci_low=float("inf"), ate_ci_high=float("inf"),
        propensity_q=np.array([0.5]),
        extra={"abstained": True, "point_estimate_withheld": True},
    )
    with pytest.raises(ValueError, match="NaN"):
        p_inf.validate(1, "binary")

    p_rev = CausalPrediction(
        mu0=np.array([np.nan]), mu1=np.array([np.nan]), cate=np.array([np.nan]),
        ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
        propensity_q=np.array([0.5]),
        extra={"abstained": True, "point_estimate_withheld": True, "identification_bounds": {"manski_ate_bound": [1.0, -1.0]}},
    )
    with pytest.raises(ValueError, match="reversed"):
        p_rev.validate(1, "binary")


def test_v35_audit_survival_tie_cv_compact_breslow_and_digest_contract() -> None:
    """Astra V3.5 Audit §3.3, §3.4 & §7.2: tie Brier algebra, compact Breslow exactness, digest."""
    from oci.swarm_pipeline.schema import CausalPrediction
    from oci.swarm_pipeline.unified_v3 import _ExactTimeRMSTArmModel, _smooth_time_basis_v33

    # §3.3 exact event-first tie algebra: independent 1/2 event & 1/2 censor at tau=0.5
    t = np.array([0.5] * 200 + [0.5] * 100 + [1.0] * 100, dtype=np.float64)
    ev = np.array([1] * 200 + [0] * 100 + [0] * 100, dtype=np.int8)
    by_ev, bw_ev = _ExactTimeRMSTArmModel._compute_ipcw_brier_targets(
        t, ev, np.array([0.5]), np.array([1.0, 0.5]), np.array([0.5]), is_censor=False, eta_g=0.03
    )
    by_ce, bw_ce = _ExactTimeRMSTArmModel._compute_ipcw_brier_targets(
        t, ev, np.array([0.5]), np.array([1.0, 0.5]), np.array([0.5]), is_censor=True, eta_g=0.03
    )
    assert float(np.sum(bw_ev * by_ev) / np.sum(bw_ev)) == pytest.approx(0.5, abs=1e-12)
    assert float(np.sum(bw_ce * by_ce) / np.sum(bw_ce)) == pytest.approx(0.5, abs=1e-12)

    # §3.4 chunked compact Breslow matches dense to < 1e-10
    rng = np.random.default_rng(71)
    Z = rng.normal(size=(160, 4))
    t_a = rng.uniform(0.0, 1.0, size=160)
    t_a[:6] = 0.0
    t_a[6:16] = 0.4
    ev_a = (rng.random(160) < 0.6).astype(np.int8)
    m = _ExactTimeRMSTArmModel(v34_exact_rmst=True, max_times=100_000)
    for is_c in (False, True):
        grid = m._extract_exact_grid(t_a, ev_a, is_censor=is_c)
        at_d, dm_d = m._event_counts_and_risk(t_a, ev_a, grid, is_censor=is_c, include_zero=True)
        r_e, hr, hp, nr, ds = m._event_counts_and_risk_compact(t_a, ev_a, grid, is_censor=is_c, include_zero=True)
        phi = _smooth_time_basis_v33(grid)
        for phi_use in (None, phi):
            l0_d, c_d = m._fit_breslow_beta(Z, at_d, dm_d, phi_use, 16.0)
            l0_c, c_c = m._fit_breslow_beta_compact(Z, r_e, hr, hp, nr, ds, phi_use, 16.0, max_chunk_elems=2048)
            assert np.allclose(l0_d, l0_c, atol=1e-10)
            assert np.allclose(c_d, c_c, atol=1e-10)

    # §7.2 digest hashes abstention metadata & validate rejects finite ate when withheld
    p1 = CausalPrediction(
        mu0=np.full(2, np.nan), mu1=np.full(2, np.nan), cate=np.full(2, np.nan),
        ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
        propensity_q=np.array([0.5, 0.5]),
        extra={"abstained": True, "point_estimate_withheld": True, "abstention_reason": "r1"},
    )
    p2 = CausalPrediction(
        mu0=np.full(2, np.nan), mu1=np.full(2, np.nan), cate=np.full(2, np.nan),
        ate=float("nan"), ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
        propensity_q=np.array([0.5, 0.5]),
        extra={"abstained": True, "point_estimate_withheld": True, "abstention_reason": "r2"},
    )
    p1.validate(2, "continuous")
    assert p1.digest("s1", "v35") != p2.digest("s1", "v35")
    p_bad = CausalPrediction(
        mu0=np.full(2, np.nan), mu1=np.full(2, np.nan), cate=np.full(2, np.nan),
        ate=0.1, ate_se=float("nan"), ate_ci_low=float("nan"), ate_ci_high=float("nan"),
        propensity_q=np.array([0.5, 0.5]),
        extra={"abstained": True, "point_estimate_withheld": True, "abstention_reason": "r1"},
    )
    with pytest.raises(ValueError, match="NaN"):
        p_bad.validate(2, "continuous")

    # Small-n inner-fold simplex guard (n=40, 3 folds -> inner sub_mask < 16)
    st_small = FactualStudy(
        "small_n",
        "continuous",
        "tabular_only",
        np.tile([0, 1], 20).astype(np.int8),
        np.arange(40.0) / 40.0,
        4,
        X_manual_ctx=np.arange(40.0)[:, None] / 40.0,
        X_manual_q=np.arange(4.0)[:, None] / 40.0,
    )
    p_sm = UnifiedCausalPipelineV35(
        n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
    ).fit_predict(st_small, seed=0)
    p_sm.validate(4, "continuous")


def test_v35_audit_2026_12_21_rmst_exhaustion_positivity_scale_bounds_post_horizon_and_slash(tmp_path) -> None:
    """Astra 2026-12-21 §7.1–§7.4, §8.1 & #214: RMST risk-set exhaustion, positivity cliff,
    scale-invariant discrete cells, post-horizon invariance, strict JSON abstention, date-safe
    slash expansion, and baseline evaluator serializer round-trip.
    """
    import dataclasses
    import json
    import runpy

    from oci.swarm_pipeline.neural_numeric import (
        canonicalize_note_units_text,
        parse_patient_numeric_mentions,
    )
    from oci.swarm_pipeline.schema import CausalPrediction, PatientHistory, PatientNote

    est = UnifiedCausalPipelineV35(
        n_folds=5, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
    )

    # 1. §7.1: Direct consequential risk-set exhaustion independent of r outside the stratum
    a9 = np.tile([0, 1], 200).astype(np.int8)
    j9 = np.arange(400) // 2
    for r in (6, 7, 10):
        s = j9 < 100
        early = j9 < 60
        cens = (a9 == 1) & s & ~early
        t9 = np.select([early, cens, s, j9 < 200 - r], [0.10, 0.20, 0.35, 0.99], 1.0)
        e9 = ((s & ~cens) | (~s & (j9 < 200 - r))).astype(np.int8)
        st9 = FactualStudy(
            f"risk{r}", "rmst", "tabular_only", a9, t9, 16,
            s[:, None].astype(float), s[:16, None].astype(float),
            event_time_ctx=t9, event_indicator_ctx=e9, rmst_horizon=1.0,
        )
        p9 = est.fit_predict(st9, seed=0)
        p9.validate(16, "rmst", horizon=1.0)
        assert p9.extra["abstained"] is True
        json.dumps(p9.extra, allow_nan=False)  # Strict RFC-8259 JSON (#214)

    # 2. §7.2 + QA-1: Positivity cliff (14/400 & 29/1000) withheld strictly from context (0 query-batch leak!)
    for n_p, k_p in ((400, 14), (1000, 29)):
        grp = np.arange(n_p) < k_p
        a_p = np.where(grp, 1, np.arange(n_p) % 2).astype(np.int8)
        st_p = FactualStudy(
            f"pos_{n_p}_{k_p}", "continuous", "tabular_only", a_p, grp.astype(float), 16,
            grp[:, None].astype(float), grp[:16, None].astype(float),
        )
        p_p = est.fit_predict(st_p, seed=0)
        p_p.validate(16, "continuous")
        assert p_p.extra["abstained"] is True
        assert p_p.extra["overlap_ate_estimate"] is not None
        json.dumps(p_p.extra, allow_nan=False)
        # Same context with 1 supported query row MUST also abstain (strictly context-only!)
        st_p1 = FactualStudy(
            f"pos_{n_p}_{k_p}_q1", "continuous", "tabular_only", a_p, grp.astype(float), 1,
            grp[:, None].astype(float), np.array([[0.0]], dtype=float),
        )
        p_p1 = est.fit_predict(st_p1, seed=0)
        assert p_p1.extra["abstained"] is True

    # QA-1: Exact query-batch invariance when adding 9 unsupported queries to 1 supported query row
    est3_q = UnifiedCausalPipelineV35(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False)
    for k_qa in (12, 9):
        grp_qa = np.arange(1000) < k_qa
        a_qa = np.where(grp_qa, 1, np.arange(1000) % 2).astype(np.int8)
        x_qa = grp_qa[:, None].astype(float)
        p_q1 = est3_q.fit_predict(
            FactualStudy(f"qa_{k_qa}_1", "continuous", "tabular_only", a_qa, grp_qa.astype(float), 1, x_qa, np.array([[0.0]])),
            seed=0,
        )
        p_q10 = est3_q.fit_predict(
            FactualStudy(
                f"qa_{k_qa}_10", "continuous", "tabular_only", a_qa, grp_qa.astype(float), 10, x_qa,
                np.vstack([[[0.0]], np.ones((9, 1))]),
            ),
            seed=0,
        )
        assert p_q1.extra["abstained"] == p_q10.extra["abstained"]
        if not p_q1.extra["abstained"]:
            assert abs(p_q1.ate - p_q10.ate) == 0.0
            assert abs(p_q1.cate[0] - p_q10.cate[0]) < 1e-12

    # 3. §7.3: Scale-invariant discrete cells for exact-cell standardized RMST bounds
    X_b = ((np.arange(1600)[:, None] // 100 >> np.arange(4)) & 1).astype(float)
    hi_b = X_b.sum(1) % 2 == 1
    a_b = (np.arange(len(X_b)) % 100 < np.where(hi_b, 55, 45)).astype(np.int8)
    tb = np.where(hi_b, 0.99, 0.10)
    eb = (~hi_b).astype(np.int8)
    b1 = est.fit_predict(
        FactualStudy("b1", "rmst", "tabular_only", a_b, tb, 16, X_b, X_b[:16], event_time_ctx=tb, event_indicator_ctx=eb, rmst_horizon=1.0),
        seed=0,
    )
    b2 = est.fit_predict(
        FactualStudy("b2", "rmst", "tabular_only", a_b, tb, 16, X_b * 1e-7, X_b[:16] * 1e-7, event_time_ctx=tb, event_indicator_ctx=eb, rmst_horizon=1.0),
        seed=0,
    )
    sb1 = b1.extra["identification_bounds"]["exact_cell_standardized_sensitivity_bound"]
    sb2 = b2.extra["identification_bounds"]["exact_cell_standardized_sensitivity_bound"]
    assert sb1 is not None and sb2 is not None and np.allclose(sb1, sb2, atol=1e-9)

    # 4. #214: Exact RMST post-horizon invariance (t_obs > H with ev=1 vs capped at H with ev=0)
    rng = np.random.default_rng(77)
    n_h = 160
    X_h = rng.normal(size=(n_h, 3))
    a_h = np.tile([0, 1], n_h // 2).astype(np.int8)
    t_raw = np.clip(rng.exponential(scale=400.0, size=n_h), 5.0, 900.0)
    ev_raw = (rng.random(n_h) < 0.75).astype(np.int8)
    st_raw = FactualStudy(
        "rmst_raw", "rmst", "tabular_only", a_h, t_raw, 12, X_h, X_h[:12],
        event_time_ctx=t_raw, event_indicator_ctx=ev_raw, rmst_horizon=365.0,
    )
    st_cap = dataclasses.replace(
        st_raw,
        Y_ctx=np.minimum(t_raw, 365.0),
        event_time_ctx=np.minimum(t_raw, 365.0),
        event_indicator_ctx=np.where(t_raw > 365.0, np.int8(0), ev_raw).astype(np.int8),
    )
    est3 = UnifiedCausalPipelineV35(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False)
    pr_raw = est3.fit_predict(st_raw, seed=0)
    pr_cap = est3.fit_predict(st_cap, seed=0)
    assert abs(pr_raw.ate - pr_cap.ate) == 0.0
    assert float(np.max(np.abs(pr_raw.cate - pr_cap.cate))) == 0.0

    # 5. §7.4 + QA-2: Date-safe parallel slash expansion AND unitless M/D date exclusion
    for raw_txt in (
        "CT chest/abdomen/pelvis 03/20/2025",
        "CT chest/abdomen/pelvis 03/20/25",
        "CT chest/abdomen/pelvis dated 03/20/25",
        "CT chest/abdomen 3/20",
        "follow-up 3/20/2025",
        "return for f/u 3/20",
        "History of n/v 3/10",
        "MRI brain/spine 11/20",
        "MRI head/neck 11/20/25",
    ):
        c_txt = canonicalize_note_units_text(raw_txt)
        assert c_txt == raw_txt
        assert parse_patient_numeric_mentions(
            PatientHistory(notes=(PatientNote(-1.0, "clinic", c_txt),))
        ) == [], f"Date leaked numeric mention on {raw_txt!r}"
    assert canonicalize_note_units_text("AST/ALT 20/55 U/L") == "AST 20 U/L, ALT 55 U/L"
    assert canonicalize_note_units_text("Neutrophils/lymphocytes 22/32%") == "Neutrophils 22 %, lymphocytes 32 %"
    assert len(
        parse_patient_numeric_mentions(
            PatientHistory(notes=(PatientNote(-1.0, "clinic", canonicalize_note_units_text("BP 120/80 mmHg")),))
        )
    ) == 2

    # 6. §8.1: Evaluator serializer exact key mapping, has_notes, strict JSON, & merge validation
    from pathlib import Path

    ev_mod = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/swarm/eval_multimodal_mil_baseline.py")
    )
    spec = next(z for z in ev_mod["get_tier1_specs"]("rmst_dev") if z.study_id == "t1_rmst_long")
    st_s, tr_s = ev_mod["build_tier1_study"](spec)
    xv = np.linspace(0.1, 0.3, st_s.n_q)
    pr_s = CausalPrediction(mu0=xv, mu1=2 * xv, cate=xv, propensity_q=xv, ate=0.2, ate_se=0.05)
    sc_s = ev_mod["score_prediction"](pr_s, tr_s, method_name="m")
    rec = ev_mod["_extract_record"](st_s, pr_s, tr_s, method_name="m", runtime_sec=1.0, peak_vram_gib=None)
    assert abs(rec["flat_pehe"] - sc_s["flat_est_ate_pehe"]) < 1e-12
    assert abs(rec["ite_spearman"] - sc_s["spearman"]) < 1e-12
    assert abs(rec["rmst_r2_ratio"] - sc_s["arm_r2_ratio_mean"]) < 1e-12
    # Structured-only histories (notes=()) must have has_notes=False
    st_no_notes = dataclasses.replace(
        st_s,
        histories_ctx=tuple(PatientHistory(notes=(), labs=h.labs) for h in st_s.histories_ctx),
        histories_q=tuple(PatientHistory(notes=(), labs=h.labs) for h in st_s.histories_q),
    )
    assert ev_mod["_study_has_ctx_notes"](st_no_notes) is False
    # Strict JSON round-trip & merge duplicate rejection
    prov_s = ev_mod["capture_code_provenance"]()
    p_a = tmp_path / "a.json"
    p_b = tmp_path / "b.json"
    p_out = tmp_path / "merged.json"
    p_a.write_text(json.dumps({"suite": "s", "code_provenance": prov_s, "records": [rec]}, allow_nan=False))
    p_b.write_text(json.dumps({"suite": "s", "code_provenance": prov_s, "records": [rec]}, allow_nan=False))
    with pytest.raises(ValueError, match="Duplicate"):
        ev_mod["merge_parts"]([p_a, p_b], p_out)


# ---------------------------------------------------------------------------
# Phase 2 Principled Structural Fixes Regression Tests (Round 1 + Round 2)
# ---------------------------------------------------------------------------


def test_v35_phase2_rmst_numkm_no_nameerror_and_inf_censoring_nll() -> None:
    """Fix #0 & Fix #1: RMST+NumKM support check (no NameError) & proper NLL unbiasedness under informative censoring."""
    from oci.swarm_pipeline.neural_numeric import NeuralNumericMentionEncoder
    from oci.swarm_pipeline.unified_v3 import _BlockBundle, _ExactTimeRMSTArmModel

    # 1. Fix #0: RMST study with numeric clinical notes + use_neural_numeric=True must not crash with NameError
    rng = np.random.default_rng(20261222)
    n_ctx, n_q = 120, 24
    X = rng.normal(size=(n_ctx + n_q, 3))
    A = (rng.random(n_ctx) < expit(0.4 * X[:n_ctx, 0])).astype(np.int8)
    haz = 0.6 * np.exp(0.5 * X[:n_ctx, 0] - 0.3 * A)
    T = rng.exponential(scale=1.0 / haz)
    C = rng.exponential(scale=1.0 / 0.25, size=n_ctx)
    t_obs = np.minimum(np.minimum(T, C), 1.0) * 365.0
    ev = ((T <= C) & (T < 1.0)).astype(np.int8)

    def _toy_num_enc(tpls):
        out = []
        for tpl in tpls:
            k = max(1, tpl.count("[MASK]"))
            v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            out.append(np.tile(v, (k, 1)))
        return out

    hists = tuple(
        PatientHistory(
            notes=(PatientNote(-7.0, "clinic", f"biomarker alpha level {10.0 + X[i, 0]:.2f} g/dL"),)
        )
        for i in range(n_ctx + n_q)
    )
    st = FactualStudy(
        "rmst_numkm_reg",
        "rmst",
        "multimodal",
        A,
        t_obs,
        n_q,
        X[:n_ctx],
        X[n_ctx:],
        histories_ctx=hists[:n_ctx],
        histories_q=hists[n_ctx:],
        event_time_ctx=t_obs,
        event_indicator_ctx=ev,
        rmst_horizon=365.0,
    )
    num_enc = NeuralNumericMentionEncoder(encode_fn=_toy_num_enc, encode_fn_id="rmst_fix0_v1", use_global_cache=False)
    est = UnifiedCausalPipelineV35(
        n_folds=3,
        use_neural_text=False,
        use_neural_numeric=True,
        numeric_embedder=num_enc,
        n_fold_jobs=1,
    )
    pred = est.fit_predict(st, seed=0)
    pred.validate(n_q, "rmst", horizon=365.0)
    assert pred.extra.get("abstained") is False
    assert np.isfinite(pred.ate)

    # 2. Fix #1: Strong covariate-dependent informative censoring (naive KM biased by +0.045;
    #    proper interval-density survival NLL CV recovers unbiased RMST & weights covariate hazard > 0.8)
    n_s = 1200
    Xs = rng.normal(size=(n_s, 4))
    h_ev = 1.2 * np.exp(0.8 * Xs[:, 0] - 0.6 * Xs[:, 1])
    h_ce = 0.9 * np.exp(0.8 * Xs[:, 0] - 0.6 * Xs[:, 1] + 0.4 * Xs[:, 2])
    Ts = rng.exponential(scale=1.0 / h_ev)
    Cs = rng.exponential(scale=1.0 / h_ce)
    ts_obs = np.minimum(np.minimum(Ts, Cs), 1.0)
    evs = ((Ts <= Cs) & (Ts < 1.0)).astype(np.int8)
    rmst_true = (1.0 - np.exp(-h_ev)) / h_ev

    bf_s = _BlockBundle({"manual": Xs}, {"manual": ["x0", "x1", "x2", "x3"]}, ("manual",))
    sm = _ExactTimeRMSTArmModel(max_times=100_000, v34_exact_rmst=True, seed=0).fit(
        bf_s, ts_obs, evs, np.arange(n_s, dtype=np.int64) % 2
    )
    rmst_hat, yrr_hat, _ = sm.predict_mu_and_pseudo(bf_s, ts_obs, evs)
    assert float(sm.ev_bundle["ws"][0]) < 0.15, f"Over-weighted biased KM under inf censoring: {sm.ev_bundle['ws']}"
    assert float(sm.ce_bundle["ws"][0]) < 0.15, f"Censoring model collapsed to KM: {sm.ce_bundle['ws']}"
    emp_rmst_mean = float(np.mean(np.minimum(Ts, 1.0)))
    assert abs(float(np.mean(rmst_hat)) - emp_rmst_mean) < 0.012
    assert abs(float(np.mean(rmst_hat)) - float(np.mean(rmst_true))) < 0.02
    assert yrr_hat is not None and abs(float(np.mean(yrr_hat)) - float(np.mean(rmst_true))) < 0.015
    assert float(np.corrcoef(rmst_hat, rmst_true)[0, 1]) > 0.99


def test_v35_phase2_modality_balanced_screening_and_permutation_invariance() -> None:
    """Fix #2: Prevents a wide correlated block from crowding out clean features in other compact blocks."""
    from oci.swarm_pipeline.unified_v3 import _BlockBundle, _modality_balanced_screen_cols

    rng = np.random.default_rng(771)
    n = 300
    z_man = rng.normal(size=(n, 4))
    # 30 strongly correlated MIL-like columns + 40 noisy TS columns
    z_shared = rng.normal(size=(n, 1))
    z_mil = z_shared + 0.05 * rng.normal(size=(n, 30))
    z_ts = rng.normal(size=(n, 40))

    bf = _BlockBundle(
        {"manual": z_man, "longitudinal_ts": z_ts, "neural_mil": z_mil},
        {
            "manual": [f"m{i}" for i in range(4)],
            "longitudinal_ts": [f"t{i}" for i in range(40)],
            "neural_mil": [f"mil{i}" for i in range(30)],
        },
        ("manual", "longitudinal_ts", "neural_mil"),
    )
    Xc = bf.compact_matrix()
    # Give neural_mil huge primary scores (100), manual modest primary (1) but strong prognostic aux (50)
    pri = np.zeros(Xc.shape[1], dtype=np.float64)
    pri[44:] = 100.0
    pri[0:2] = 1.0
    aux = np.zeros(Xc.shape[1], dtype=np.float64)
    aux[0:2] = 50.0
    sel = _modality_balanced_screen_cols(bf, Xc, pri, aux_scores=aux, mult=1.7, min_k=4, max_k=32)
    # Clean manual signals MUST survive despite 30 correlated neural_mil cols scoring 100!
    assert 0 in sel and 1 in sel
    # Collinear neural_mil block must be deduplicated & capped (never eating all 30 slots!)
    n_mil_sel = int(np.sum(sel >= 44))
    assert 1 <= n_mil_sel <= 12

    # Exact column-permutation invariance within a single block
    perm = rng.permutation(4)
    bf_p = _BlockBundle(
        {"manual": z_man[:, perm], "longitudinal_ts": z_ts, "neural_mil": z_mil},
        bf.feature_names,
        bf.block_order,
    )
    Xc_p = bf_p.compact_matrix()
    pri_p = pri.copy()
    pri_p[:4] = pri[:4][perm]
    aux_p = aux.copy()
    aux_p[:4] = aux[:4][perm]
    sel_p = _modality_balanced_screen_cols(bf_p, Xc_p, pri_p, aux_scores=aux_p, mult=1.7, min_k=4, max_k=32)
    orig_man_sel = sorted(int(j) for j in sel if j < 4)
    perm_man_sel = sorted(int(perm[j]) for j in sel_p if j < 4)
    assert orig_man_sel == perm_man_sel


def test_v35_phase2_featurizer_robust_stats_mar_ts_and_copy_forward_invariance() -> None:
    """Fix #3: Robust median/MAD TS stats, cross-channel MAR TS imputation (0 miss flags), & copy-forward dedup."""
    from oci.swarm_pipeline.featurizer_v2 import MultimodalLongitudinalFeaturizerV2

    rng = np.random.default_rng(882)
    n = 160
    x_man = rng.normal(size=(n, 2))
    hists_norm = []
    hists_burst = []
    for i in range(n):
        base = 50.0 + 8.0 * x_man[i, 0] + rng.normal(0.0, 1.0)
        # Single-visit 10x typo on visit 3 (out of 5): median/recent_median must stay robust!
        pts_a = (
            (-90.0, base),
            (-60.0, base + 0.5),
            (-30.0, base * 10.0 if i % 4 == 0 else base + 1.0),
            (-10.0, base + 1.2),
            (-2.0, base + 1.5),
        )
        # Channel b strongly correlated with channel a & x_man[:, 0], with 30% MAR missingness
        labs = {"ch_a": pts_a}
        if rng.random() > 0.30:
            labs["ch_b"] = ((-30.0, 20.0 + 0.5 * base), (-2.0, 20.5 + 0.5 * base))

        early_txt = "Routine baseline evaluation stable; normal examination."
        novel_phrase = "severe worsening edema noted" if (i % 2 == 0) else "complete remission achieved"
        late_txt = f"{early_txt} {novel_phrase}."
        notes_norm = (
            PatientNote(-60.0, "clinic", early_txt),
            PatientNote(-5.0, "clinic", late_txt),
        )
        # Duplicate-note burst repeating BOTH early and late notes multiple times!
        notes_burst = (
            PatientNote(-60.0, "clinic", early_txt),
            PatientNote(-60.0, "clinic", early_txt),
            PatientNote(-5.0, "clinic", late_txt),
            PatientNote(-5.0, "clinic", late_txt),
            PatientNote(-5.0, "clinic", late_txt),
        )
        hists_norm.append(PatientHistory(notes=notes_norm, labs=labs))
        hists_burst.append(PatientHistory(notes=notes_burst, labs=labs))

    f2 = MultimodalLongitudinalFeaturizerV2()
    bf_n = f2.fit_transform(x_man, hists_norm)
    ts_names = bf_n.feature_names["longitudinal_ts"]
    assert any(nm.endswith("__median") for nm in ts_names)
    assert any(nm.endswith("__mad") for nm in ts_names)
    assert any(nm.endswith("__recent_median") for nm in ts_names)
    assert any(nm.endswith("__robust_late_minus_early") for nm in ts_names)
    # Zero missingness indicators leaked into longitudinal_ts!
    assert all(("miss" not in nm and "present" not in nm) for nm in ts_names)
    assert f2._ts_mar_active is True
    # Copy-forward novel-late features emitted in BOTH text_svd and text_temporal!
    assert any(nm.startswith("text_svd__novel_") for nm in bf_n.feature_names["text_svd"])
    assert any(nm.startswith("tnovel__") for nm in bf_n.feature_names["text_temporal"])

    # Exact 0.0 duplicate-note burst invariance on novel-late token counts
    p_n = f2._parse_histories(hists_norm)
    p_b = f2._parse_histories(hists_burst)
    for pn, pb in zip(p_n, p_b, strict=True):
        assert pn.novel_late_token_counts == pb.novel_late_token_counts


def test_v35_phase2_positivity_smooth_weak_overlap_vs_lexical_trap() -> None:
    """Fix #5: Smooth weak overlap e in [0.04, 0.96] does not abstain; deterministic lexical trap abstains cleanly."""
    rng = np.random.default_rng(993)
    n_ctx, n_q = 600, 30
    X = rng.normal(size=(n_ctx + n_q, 4))

    # 1. Identifiable smooth weak overlap (e clipped to [0.04, 0.96], marginal ~0.25) -> MUST NOT abstain!
    e_smooth = np.clip(expit(-1.5 + 1.8 * X[:n_ctx, 0] - 0.8 * X[:n_ctx, 1]), 0.04, 0.96)
    A_sm = (rng.random(n_ctx) < e_smooth).astype(np.int8)
    Y_sm = (rng.random(n_ctx) < expit(0.5 * X[:n_ctx, 0] + 0.4 * A_sm)).astype(float)
    st_sm = FactualStudy("smooth_weak_ov", "binary", "tabular_only", A_sm, Y_sm, n_q, X[:n_ctx], X[n_ctx:])
    est = UnifiedCausalPipelineV35(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1)
    p_sm = est.fit_predict(st_sm, seed=0)
    assert p_sm.extra.get("abstained") is False and np.isfinite(p_sm.ate)

    # 2. Deterministic text-only zero-overlap trap on 18% of patients -> MUST abstain + valid Manski bounds
    #    with exact 0.0 query-batch independence & treatment-swap symmetry!
    trap = np.zeros(n_ctx + n_q, dtype=bool)
    trap[: int(0.18 * n_ctx)] = True
    h_trap = tuple(
        PatientHistory(
            notes=(
                PatientNote(
                    -5.0,
                    "clinic",
                    "Baseline consult: alphaq contraindicated absolute exclusion." if trap[i] else "Baseline consult: standard candidate eligible.",
                ),
            )
        )
        for i in range(n_ctx + n_q)
    )
    A_tr = np.where(trap[:n_ctx], 0, (rng.random(n_ctx) < 0.5).astype(np.int8)).astype(np.int8)
    Y_tr = (rng.random(n_ctx) < expit(0.4 * X[:n_ctx, 0] + 0.3 * A_tr)).astype(float)
    st_t1 = FactualStudy("lex_trap_1", "binary", "multimodal", A_tr, Y_tr, 1, X[:n_ctx], X[n_ctx : n_ctx + 1], histories_ctx=h_trap[:n_ctx], histories_q=h_trap[n_ctx : n_ctx + 1])
    st_t20 = FactualStudy("lex_trap_20", "binary", "multimodal", A_tr, Y_tr, 20, X[:n_ctx], X[n_ctx : n_ctx + 20], histories_ctx=h_trap[:n_ctx], histories_q=h_trap[n_ctx : n_ctx + 20])
    st_swap = FactualStudy("lex_trap_swap", "binary", "multimodal", (1 - A_tr).astype(np.int8), Y_tr, 1, X[:n_ctx], X[n_ctx : n_ctx + 1], histories_ctx=h_trap[:n_ctx], histories_q=h_trap[n_ctx : n_ctx + 1])
    p_t1 = est.fit_predict(st_t1, seed=0)
    p_t20 = est.fit_predict(st_t20, seed=0)
    p_sw = est.fit_predict(st_swap, seed=0)
    assert p_t1.extra.get("abstained") is True and p_t1.extra.get("abstention_reason") == "treatment_positivity_violation"
    assert p_t20.extra.get("abstained") is True
    assert p_sw.extra.get("abstained") is True
    assert p_t1.extra.get("manski_ate_bound") is not None
    assert abs(float(p_t1.propensity_q[0]) - float(p_t20.propensity_q[0])) < 1e-6


def test_v35_astra_2026_12_22_lgb_censoring_survivors_and_proper_likelihood() -> None:
    """Astra 2026-12-22 §3.1 & §3.2 (A22-1, A22-2) + Phase 4 Poisson-offset MLE: retains survivors; proper PE NLL."""
    from unittest.mock import patch
    import oci.swarm_pipeline.unified_v3 as u

    H = u._ExactTimeRMSTArmModel
    Z = np.arange(200.0)[:, None]
    t = np.r_[np.linspace(0.02, 0.90, 40), np.ones(160)]
    orig_fit = u.lgb.LGBMRegressor.fit
    captured: list[tuple[int, int, int, bool]] = []

    def _chk(cls, x, y, **kw):
        k_fin = x[:, -2] == np.max(x[:, -2])
        has_init = kw.get("init_score") is not None and len(kw["init_score"]) == len(y)
        captured.append((int(np.sum(k_fin)), int(np.sum(y[k_fin] > 0.5)), int(np.sum(x[k_fin, 0] >= 40)), bool(has_init)))
        return orig_fit(cls, x, y, **kw)

    for is_c in (True, False):
        ev = np.r_[np.full(40, int(not is_c)), np.zeros(160)].astype(np.int8)
        with patch.object(u.lgb.LGBMRegressor, "fit", _chk):
            fit = H._fit_lgb_discrete_hazard(Z, t, ev, is_censor=is_c, seed=7)
        assert fit is not None and fit.get("is_poisson") is True
    # Both censoring and event final bins MUST retain ALL 160 administrative horizon survivors with exact exposure init_score!
    assert captured[0] == captured[1], f"Censoring vs event final bin asymmetry: {captured}"
    assert captured[0][2] == 160 and captured[0][3] is True, f"Censoring final bin dropped survivors: {captured[0]}"
    assert captured[0][1] > 0 and captured[0][0] == captured[0][1] + 160, f"Unexpected final bin counts: {captured[0]}"

    # §3.2 exact 8-point population counterexample: delayed first event MUST NOT beat truth!
    T = np.repeat([0.05, 0.2, 0.5, 0.85], 2)
    C = np.tile([0.1, 1.0], 4)
    time_v = np.minimum(T, C)
    e_v = (T <= C).astype(np.int8)

    def _nll(cand: list[float], bins: np.ndarray) -> float:
        s_fn = lambda z: (np.array(cand)[None, :] > z[:, None]).mean(axis=1)
        L = H._eval_interval_density_likelihood(
            np.tile(s_fn(bins), (len(T), 1)), s_fn(time_v), time_v, e_v, bins, is_censor=False
        )
        return float(-np.mean(np.log(L)))

    bins_coarse = np.linspace(0.0, 1.0, 5)
    assert abs(_nll([0.05, 0.2, 0.5, 0.85], bins_coarse) - _nll([0.15, 0.2, 0.5, 0.85], bins_coarse)) < 1e-12
    bins_fine = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 1.0])
    assert _nll([0.05, 0.2, 0.5, 0.85], bins_fine) + 0.5 < _nll([0.15, 0.2, 0.5, 0.85], bins_fine)


def test_v35_astra_2026_12_22_positivity_rmst_materiality_and_swap_symmetry() -> None:
    """Astra 2026-12-22 §4.1–§4.2 & QA-P2-1: d-invariant zero-cell, jittered continuous, risk(11,6), RMST swap."""
    from oci.swarm_pipeline.unified_v3 import _check_conditional_rmst_support_and_bounds

    n = 400
    idx = np.arange(n)
    est = UnifiedCausalPipelineV35(n_folds=5, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False)

    # §4.1 discrete zero-arm strata regardless of treatment prevalence elsewhere (d=4, d=10)
    for k, d in ((29, 4), (56, 10), (64, 10)):
        g = idx < k
        a = np.where(g, 1, (idx % d) != 0).astype(np.int8)
        st = FactualStudy(f"pos_{k}_{d}", "continuous", "tabular_only", a, g.astype(float), 16, g[:, None].astype(float), g[:16, None].astype(float))
        p = est.fit_predict(st, seed=0)
        assert p.extra["abstained"] is True and p.extra["abstention_reason"] == "treatment_positivity_violation"

    # §4.1 continuous jittered zero-arm strata (k=56 and k=90)
    for k in (56, 90):
        g = idx < k
        a = np.where(g, 1, idx % 2).astype(np.int8)
        xc = (g + np.random.default_rng(12).normal(0.0, 0.01, n))[:, None]
        st = FactualStudy(f"cont_{k}", "continuous", "tabular_only", a, g.astype(float), 16, xc, xc[:16])
        p = est.fit_predict(st, seed=0)
        assert p.extra["abstained"] is True and p.extra["abstention_reason"] == "treatment_positivity_violation"

    # §4.2 materiality-backed complete withdrawal in fixed discrete stratum (k=10, 11)
    a_r = (idx % 2).astype(np.int8)
    j_r = idx // 2
    s_r = j_r < 100
    for k in (10, 11):
        early = j_r < 100 - k
        cens = (a_r == 1) & s_r & ~early
        t_r = np.select([early, cens, s_r, j_r < 200 - 6], [0.10, 0.20, 0.35, 0.99], 1.0)
        ev_r = ((s_r & ~cens) | (~s_r & (j_r < 200 - 6))).astype(np.int8)
        st = FactualStudy(
            f"risk_{k}", "rmst", "tabular_only", a_r, t_r, 16, s_r[:, None].astype(float), s_r[:16, None].astype(float),
            event_time_ctx=t_r, event_indicator_ctx=ev_r, rmst_horizon=1.0,
        )
        p = est.fit_predict(st, seed=0)
        assert p.extra["abstained"] is True and p.extra["abstention_reason"] == "insufficient_conditional_followup_support"

    # QA-P2-1: exact treatment-swap symmetry + multi-seed stability on continuous early-truncation subgroup
    rng = np.random.default_rng(4242)
    Z_s = rng.normal(size=(700, 8))
    a_s = (rng.random(700) < 0.5).astype(np.int8)
    trapped = (a_s == 1) & (Z_s[:, 0] > 0.85)
    t_ev = rng.exponential(1.2, size=700)
    t_ce = np.where(trapped, rng.uniform(0.10, 0.45, size=700), rng.uniform(0.15, 2.2, size=700))
    t_obs = np.minimum(np.minimum(t_ev, t_ce), 1.0)
    ev_obs = ((t_ev <= t_ce) & (t_ev <= 1.0)).astype(np.int8)
    for sd in range(5):
        r0 = _check_conditional_rmst_support_and_bounds(
            t_norm_ctx=t_obs, ev_ctx=ev_obs, a_int=a_s, Z_ctx=Z_s, horizon=1.0, g_min_threshold=0.03, seed=sd
        )
        r1 = _check_conditional_rmst_support_and_bounds(
            t_norm_ctx=t_obs, ev_ctx=ev_obs, a_int=(1 - a_s).astype(np.int8), Z_ctx=Z_s, horizon=1.0, g_min_threshold=0.03, seed=sd
        )
        assert r0["support_failed"] is True
        assert r0["support_failed"] == r1["support_failed"]


def test_v35_astra_2026_12_22_stages56_inner_fold_exact_isolation_real_tau() -> None:
    """Astra 2026-12-22 §2.1 (A22-3): Exact 0.0 inner-fold isolation through Stages 5 & 6 with real tau_tr."""
    import dataclasses
    import sys
    from unittest.mock import patch
    import oci.swarm_pipeline.unified_v3 as u

    for ot in ("binary", "continuous"):
        rng = np.random.default_rng(77 if ot == "binary" else 88)
        n_ctx, n_q = 120, 8
        X = rng.normal(size=(n_ctx + n_q, 4))
        A = (rng.random(n_ctx) < expit(0.5 * X[:n_ctx, 0])).astype(np.int8)
        if ot == "binary":
            Y = (rng.random(n_ctx) < expit(0.6 * X[:n_ctx, 0] + (0.4 + 0.6 * X[:n_ctx, 1]) * A)).astype(float)
        else:
            Y = 1.5 * X[:n_ctx, 0] + (0.8 + 0.9 * X[:n_ctx, 1]) * A + rng.normal(0.0, 0.5, size=n_ctx)
        st = FactualStudy(f"s56_{ot}", ot, "tabular_only", A, Y, n_q, X[:n_ctx], X[n_ctx:])
        tr = np.flatnonzero(u._swap_symmetric_folds(st.A_ctx, 3, seed=17) != 0)
        inner = u._swap_symmetric_folds(st.A_ctx[tr], 3, seed=101)
        h = inner == 0

        class _Done(Exception):
            pass

        def _run(alter: bool) -> dict[str, np.ndarray]:
            y_v = st.Y_ctx.copy()
            if alter:
                y_v[tr[h]] = (1.0 - y_v[tr[h]]) if ot == "binary" else (y_v[tr[h]] + 3.0 * st.A_ctx[tr[h]])
            s = dataclasses.replace(st, Y_ctx=y_v)
            out: dict[str, np.ndarray] = {}

            def _dispatch(jobs, **kw):
                jobs[0]["in_folds_override"] = inner
                u._fit_outer_fold_universe(**jobs[0])
                raise _Done

            orig_mid = u._fit_pooled_midpoint_inside_tr

            def _mid(*args, **kw):
                f = sys._getframe(1).f_locals
                sc = f["y_scale_k"]
                loc = f["y_loc_k"]
                out["direction"] = f["d_in_nested"][h] * sc
                out["delta"] = f["delta_in"][h] * sc
                out["weights"] = f["_fit_cate_simplex"](~h)
                out["tau"] = args[11][h] * sc
                orig_sm = u._solve_simplex_mse

                def _grab(B, y_t, *ar, **kwa):
                    out["mid"] = B[h] * sc + loc
                    return orig_sm(B, y_t, *ar, **kwa)

                with patch.object(u, "_solve_simplex_mse", _grab):
                    orig_mid(*args, **kw)
                raise _Done

            est = u.UnifiedCausalPipelineV35(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False)
            with (
                patch.object(u, "_execute_outer_fold_universes", _dispatch),
                patch.object(u, "_fit_pooled_midpoint_inside_tr", _mid),
            ):
                try:
                    est.fit_predict(s, seed=0)
                except _Done:
                    pass
            return out

        o0, o1 = _run(False), _run(True)
        for k in ("direction", "delta", "weights", "tau", "mid"):
            assert o0[k].shape == o1[k].shape
            assert float(np.max(np.abs(o0[k] - o1[k]))) < 1e-12, f"{ot} {k} leaked: {float(np.max(np.abs(o0[k] - o1[k])))}"


def test_eval_harness_astra_2026_12_22_roster_completeness_and_provenance(tmp_path) -> None:
    """Astra 2026-12-22 §5.1–§5.2 (A22-9): Incomplete merges rejected by default; provenance fingerprints untracked + manifests."""
    import json
    import scripts.swarm.eval_multimodal_mil_baseline as ev

    prov = ev.capture_code_provenance()
    for req in ("git_head", "git_diff_sha256", "untracked_files_sha256", "worktree_content_sha256", "benchmark_manifests", "clinical_encoder_provenance"):
        assert req in prov
    assert prov["benchmark_manifests"].get("r1_manifest_sha256")
    assert prov["benchmark_manifests"].get("r2_manifest_sha256")
    assert prov["benchmark_manifests"].get("r3_manifest_sha256")

    part_p = tmp_path / "partial_oci.json"
    part_p.write_text(
        json.dumps(
            {
                "suite": "oci_other4",
                "plan_version": ev._STANDARD_PLAN_VERSION,
                "mil_inner_folds": 3,
                "code_provenance": prov,
                "records": [
                    {
                        "study_id": "oci_val_long_dlbcl01_pos",
                        "method": "v35_default",
                        "seed": 0,
                        "suite": "oci_other4",
                        "input_digest": "abc123",
                        "prediction_sha256": "0" * 64,
                        "identification_stratum": "identifiable",
                        "abstained": False,
                        "ate_pred": 0.10,
                        "ate_se": 0.05,
                        "ate_ci_low": 0.00,
                        "ate_ci_high": 0.20,
                        "estimator_config": ev._expected_config_fields_for_method("v35_default"),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="incomplete merge|input_digest"):
        ev.merge_parts([part_p], tmp_path / "out_fail.json")
    out_inc = tmp_path / "out_inc.json"
    ev.merge_parts([part_p], out_inc, allow_incomplete=True)
    merged = json.loads(out_inc.read_text(encoding="utf-8"))
    assert merged["status"] in ("incomplete", "incomplete_recovery") and merged["roster_complete"] is False
    assert merged["n_expected"] == 15 and len(merged["missing_expected_keys"]) == 14
    assert "run_provenance" in merged and "merge_provenance" in merged


def test_v35_astra_dd3ae76a_d22_1_pair_spline_local_indices_and_tie_invariance() -> None:
    """Astra dd3ae76a §1 (D22-1): Local Xs_tr indices (no IndexError/substitution) + S_n x S_p tie invariance."""
    import oci.swarm_pipeline.unified_v3 as u

    rng = np.random.default_rng(5)
    # 1. End-to-end 48-col continuous & 34-col binary studies (Astra App #1)
    x48 = rng.normal(size=(430, 48))
    a48 = (x48[:400, -1] + rng.normal(size=400) > 0).astype(np.int8)
    y48 = x48[:400, -1] + rng.normal(size=400)
    s48 = u.FactualStudy("wide48", "continuous", "tabular_only", a48, y48, 30, x48[:400], x48[400:])
    p48 = u.UnifiedCausalPipelineV35(
        n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
    ).fit_predict(s48, seed=0)
    assert np.isfinite(p48.ate)

    # 2. Edge dimensions p in {31,32,33,48,64,65} x n in {199,200}
    for n_tr in (199, 200):
        for p_dim in (31, 32, 33, 48, 64, 65):
            X_e = rng.normal(size=(n_tr + 20, p_dim))
            r_e = np.arange(p_dim, dtype=np.float64)
            y_e = rng.normal(size=n_tr)
            b_tr, b_va, b_q = u._build_pair_spline_blocks(
                X_e[:n_tr], X_e[n_tr : n_tr + 10], X_e[n_tr + 10 :], y_e, r_e, include_3way=False
            )
            assert b_tr.n_rows == n_tr and b_va.n_rows == 10 and b_q is not None and b_q.n_rows == 10

    # 3. Exact 16:19 triple identity (zero silent column substitution; Astra App #2b)
    xs = np.random.default_rng(55).normal(size=(240, 48))
    rs = np.zeros(48, dtype=np.float64)
    rs[16:] = np.arange(32, 0, -1, dtype=np.float64)
    bs = u._build_pair_spline_blocks(xs, xs, None, np.zeros(len(xs)), rs, include_3way=False)[0].blocks["inter"]
    assert abs(float(np.corrcoef(bs[:, 0], np.tanh(xs[:, 16:19]).prod(1))[0, 1])) > 0.999999
    assert abs(float(np.corrcoef(bs[:, 0], np.tanh(xs[:, 32:35]).prod(1))[0, 1])) < 0.20

    # 4. {-1,+1}^8 column-permutation & row-order invariance under tied marginal scores (Astra App #2a)
    xh = 2.0 * np.indices((2,) * 8).reshape(8, -1).T.astype(np.float64) - 1.0
    yh = xh[:, :3].prod(1)
    mses: list[float] = []
    for perm in (np.arange(8), np.arange(7, -1, -1), np.array([3, 1, 7, 0, 5, 2, 6, 4])):
        xp = xh[:, perm]
        rp = u._marginal_relevance_scores(xp, yh)
        bp = u._build_pair_spline_blocks(xp, xp, None, yh, rp, include_3way=False)[0].blocks["inter"]
        qp = u._fit_pair_spline_model(xp, xp, None, yh, None, is_binary=False, include_3way=False)[1]
        assert abs(float(np.max(np.abs(yh @ bp)) / 256.0) - 1.0) < 1e-6
        mses.append(float(np.mean((qp - yh) ** 2)))
    assert max(mses) < 1e-6 and (max(mses) - min(mses)) < 1e-9

    row_p = rng.permutation(len(xh))
    q_orig = u._fit_pair_spline_model(xh, xh, None, yh, None, is_binary=False, include_3way=False)[1]
    q_shuf = u._fit_pair_spline_model(xh[row_p], xh, None, yh[row_p], None, is_binary=False, include_3way=False)[1]
    assert float(np.max(np.abs(q_orig - q_shuf))) < 1e-9


def test_v35_astra_dd3ae76a_d22_2_joint_lowcard_positivity_and_swap_symmetry() -> None:
    """Astra dd3ae76a §2.1 (D22-2): 3-way discrete conjunction zero-arm cell withheld + query flagging + swap symmetry."""
    from dataclasses import replace
    import oci.swarm_pipeline.unified_v3 as u

    for b_bits in (3, 2):
        x = np.tile(np.indices((2,) * b_bits).reshape(b_bits, -1).T, (48, 1)).astype(np.float64)
        ix = np.arange(len(x))
        g = x.sum(1) == b_bits
        a = np.where(g, 1, (ix // (2**b_bits)) % 2).astype(np.int8)
        order = np.argsort(-g.astype(int), kind="stable")
        for tag, X_in in ((f"allbits{b_bits}", x[order]), (f"indicator{b_bits}", g[order, None].astype(np.float64))):
            st = u.FactualStudy(tag, "continuous", "tabular_only", a[order], g[order].astype(np.float64), 16, X_in, X_in[:16])
            p = u.UnifiedCausalPipelineV35(
                n_folds=5, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
            ).fit_predict(st, seed=0)
            p.validate(16, "continuous")
            assert p.extra.get("abstained") is True
            assert p.extra.get("abstention_reason") == "treatment_positivity_violation"
            assert p.extra.get("n_unsupported_queries") == 16
            assert p.extra.get("worst_observed_subgroup") is not None
            if tag == "allbits3":
                p_sw = u.UnifiedCausalPipelineV35(
                    n_folds=5, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
                ).fit_predict(replace(st, A_ctx=(1 - st.A_ctx).astype(np.int8)), seed=0)
                assert p_sw.extra.get("abstained") is True and p_sw.extra.get("n_unsupported_queries") == 16


def test_v35_astra_dd3ae76a_d22_3_encoder_invariant_rmst_support_and_worst_stratum() -> None:
    """Astra dd3ae76a §2.2 (D22-3): Identical primary RMST support matrix & decision across default vs MIL."""
    from unittest.mock import patch
    import oci.swarm_pipeline.unified_v3 as u
    from benchmarks.swarm_bench_v1.adversarial_healthcare_dgps import get_adversarial_healthcare_dev_laws
    from scripts.swarm.eval_multimodal_mil_baseline import _build_estimator

    r1_map = {l.law_id: l for l in get_adversarial_healthcare_dev_laws()}
    adv06 = next(v for k, v in r1_map.items() if k.startswith("adv06"))
    s_trap, _ = adv06.sample_draw(1)
    gate = u._check_conditional_rmst_support_and_bounds
    captured: dict[str, tuple[np.ndarray, Any, dict[str, Any]]] = {}

    class _Done(Exception):
        pass

    for var in ("v35_default", "v35_mil_t1_numkm"):
        def _cap(z, *a, _v=var, **kw):
            d = gate(z, *a, **kw)
            captured[_v] = (z.copy(), kw.get("block_slices"), d)
            raise _Done

        est, _ = _build_estimator(var, n_fold_jobs=1)
        with patch.object(u, "_check_conditional_rmst_support_and_bounds", _cap):
            try:
                est.fit_predict(s_trap, seed=0)
            except _Done:
                pass

    z0, bs0, d0 = captured["v35_default"]
    z1, bs1, d1 = captured["v35_mil_t1_numkm"]
    assert z0.shape == z1.shape and np.array_equal(z0, z1)
    assert bs0 == bs1
    assert d0["support_failed"] is True and d1["support_failed"] is True
    assert d0["worst_observed_stratum"] is not None

    # Identifiable RMST law (adv05 d0) must NOT falsely abstain and still reports worst_observed_stratum
    adv05 = next(v for k, v in r1_map.items() if k.startswith("adv05"))
    s_ok, _ = adv05.sample_draw(0)
    ok_res: list[dict[str, Any]] = []

    def _cap_ok(z, *a, **kw):
        ok_res.append(gate(z, *a, **kw))
        raise _Done

    est_ok = u.UnifiedCausalPipelineV35(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False)
    with patch.object(u, "_check_conditional_rmst_support_and_bounds", _cap_ok):
        try:
            est_ok.fit_predict(s_ok, seed=0)
        except _Done:
            pass
    assert len(ok_res) == 1 and ok_res[0]["support_failed"] is False
    assert ok_res[0]["worst_observed_stratum"] is not None


def test_v35_astra_dd3ae76a_d22_5_stage5_subfold_and_stage6_bin_isolation() -> None:
    """Astra dd3ae76a §3.1–§3.2 (D22-5): Exact 0.0 Stage 5 subfold s_va-isolation & Stage 6 b_in_out isolation."""
    from dataclasses import replace
    from unittest.mock import patch
    import oci.swarm_pipeline.unified_v3 as u
    from tests.test_neural_mil import _make_synthetic_note_study, _toy_chunk_encoder

    s = _make_synthetic_note_study(150, 8, "binary", 13)
    tr = np.where(u._swap_symmetric_folds(s.A_ctx, 3, seed=17) != 0)[0]
    f = u._swap_symmetric_folds(s.A_ctx[tr], 3, seed=101)

    class _Stop(Exception):
        pass

    def _run_app5(alter: bool, mil: bool) -> dict[str, np.ndarray]:
        y = s.Y_ctx.copy()
        if alter:
            y[tr[f == 1]] = 1.0 - y[tr[f == 1]]
        out: dict[str, np.ndarray] = {}
        orig = u._fit_cate_experts_set

        def _chk(*a, **kw):
            r = orig(*a, **kw)
            if kw["stage_label"] == "fold0_in0_sub0_cate":
                assert np.array_equal(a[4], s.Y_ctx[tr[f == 2]])
                for j in (4, 5, 8, 9, 15, 17):
                    out[f"in{j}"] = a[j].copy()
                out["trainX"] = a[0].compact_matrix()
                out["valX"] = a[1].compact_matrix()
                for k, v in r.items():
                    out[k] = v[0].copy()
                    out[k + "_centered"] = v[0] - v[0].mean()
                raise _Stop
            return r

        def _first(jobs, **kw):
            u._fit_outer_fold_universe(**jobs[0])

        est = u.UnifiedCausalPipelineV35(
            n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False,
            use_neural_mil=mil, mil_encode_fn=_toy_chunk_encoder if mil else None,
            mil_max_epochs_tier1=4, neural_device="cpu",
        )
        with patch.object(u, "_fit_cate_experts_set", _chk), patch.object(u, "_execute_outer_fold_universes", _first):
            try:
                est.fit_predict(replace(s, Y_ctx=y), seed=0)
            except _Stop:
                pass
        assert out
        return out

    for mil in (False, True):
        p0, p1 = _run_app5(False, mil), _run_app5(True, mil)
        for k in p0:
            assert float(np.max(np.abs(p0[k] - p1[k]))) == 0.0, f"App #5 leak mil={mil} key={k}"

    # Stage 6 b_in_out isolation (M_in=5 binary)
    f5 = u._swap_symmetric_folds(s.A_ctx[tr], 5, seed=101)

    def _get_b_in(alter: bool) -> np.ndarray:
        y5 = s.Y_ctx.copy()
        if alter:
            y5[tr[f5 == 0]] = 1.0 - y5[tr[f5 == 0]]
        got: list[np.ndarray] = []
        orig_mid = u._fit_pooled_midpoint_inside_tr

        def _wrap(*a, **kw):
            b_in, _, _ = orig_mid(*a, **kw)
            got.append(b_in[f5 == 0].copy())
            raise _Stop

        def _first5(jobs, **kw):
            u._fit_outer_fold_universe(**jobs[0])

        est5 = u.UnifiedCausalPipelineV35(
            n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False,
            use_neural_mil=True, mil_inner_folds=5, mil_encode_fn=_toy_chunk_encoder,
            mil_max_epochs_tier1=4, neural_device="cpu",
        )
        with patch.object(u, "_fit_pooled_midpoint_inside_tr", _wrap), patch.object(u, "_execute_outer_fold_universes", _first5):
            try:
                est5.fit_predict(replace(s, Y_ctx=y5), seed=0)
            except _Stop:
                pass
        return got[0]

    assert float(np.max(np.abs(_get_b_in(False) - _get_b_in(True)))) < 1e-12


def test_eval_harness_astra_dd3ae76a_d22_6_strict_merge_and_effective_config(tmp_path) -> None:
    """Astra dd3ae76a §6.2 & 8cbc0ed6 §6.1–§6.2 (Probe 11): Reject all 11 merge bypasses + SL roster."""
    import json
    import scripts.swarm.eval_multimodal_mil_baseline as ev

    # 1. Effective modality config & standard versioned MIL SuperLearner plan
    _, cfg_def = ev._build_estimator("v35_default", n_fold_jobs=1)
    _, cfg_sl = ev._build_estimator("v35_mil_t1_sl", n_fold_jobs=1)
    _, cfg_repr = ev._build_estimator("v35_mil_t1_sl_repr", n_fold_jobs=1)
    _, cfg_t1 = ev._build_estimator("v35_mil_t1_numkm", n_fold_jobs=1)
    assert cfg_def["use_neural_text_effective"] is True and cfg_def["mil_replace_note_embedder"] is False
    assert cfg_sl["use_neural_text_effective"] is True and cfg_sl["mil_integration_mode"] == "superlearner"
    assert cfg_repr["use_neural_text_effective"] is True and cfg_repr["mil_integration_mode"] == "superlearner_repr"
    assert cfg_t1["use_neural_text_effective"] is False and cfg_t1["mil_replace_note_embedder"] is True

    # 2. All 6 dd3ae76a + 5 8cbc0ed6 Probe 11 merge failure modes rejected (real canonical digest check)
    prov = ev.capture_code_provenance()
    keys, digests = ev.build_expected_roster_and_digests_for_suite("adv_r2_dev", seed=0, mil_inner_folds=3, n_draws=1)
    tcache = ev._CANONICAL_TRUTH_CACHE[("adv_r2_dev", 0, 800, 3, 1)]
    assert sorted({m for _, m, _, _ in keys}) == ["v35_default", "v35_mil_t1_sl_m3", "v35_mil_t1_sl_repr_m3"]
    base_rows = []
    for (sid, meth, sd, st) in keys:
        tc = tcache[(sid, sd, st)]
        tp, tq, tsd = float(tc["ate_true_pop"]), float(tc["ate_true_query"]), float(tc["true_cate_sd"])
        ap = tp
        fl = float((tsd * tsd + (ap - tq) ** 2) ** 0.5)
        base_rows.append(
            {
                "study_id": sid,
                "method": meth,
                "seed": sd,
                "suite": st,
                "input_digest": digests[(sid, sd, st)],
                "identification_stratum": "identifiable",
                "abstained": False,
                "outcome_type": tc["outcome_type"],
                "outcome_scale": tc["outcome_scale"],
                "ate_true_pop": tp,
                "ate_true_query": tq,
                "true_cate_sd": tsd,
                "ate_pred": ap,
                "ate_se": 0.02,
                "ate_ci_low": ap - 0.04,
                "ate_ci_high": ap + 0.04,
                "ate_bias_pop": 0.0,
                "ate_abs_err_pop": 0.0,
                "ate_cov_pop": True,
                "ate_cov_query": bool(ap - 0.04 <= tq <= ap + 0.04),
                "pehe": fl,
                "flat_pehe": fl,
                "centered_pehe": tsd,
                "query_cate_mean_pred": ap,
                "query_cate_mean_true": tq,
                "query_cate_mean_bias": ap - tq,
                "pred_cate_sd": 0.0,
                "selected_alpha": 0.0,
                "prediction_sha256": "a" * 64,
                "estimator_config": ev._expected_config_fields_for_method(meth),
                "code_provenance": json.loads(json.dumps(prov)),
            }
        )

    part_f = tmp_path / "part.json"
    out_f = tmp_path / "merged.json"
    part_f.write_text(
        json.dumps({"records": base_rows, "suite": "adv_r2_dev", "plan_version": ev._STANDARD_PLAN_VERSION, "n_draws": 1}),
        encoding="utf-8",
    )
    ev.merge_parts([part_f], out_f)
    z_ok = json.loads(out_f.read_text(encoding="utf-8"))
    assert z_ok["status"] == "complete" and z_ok["roster_complete"] is True and z_ok["digests_verified"] is True
    assert z_ok["payloads_verified"] is True and z_ok["run_provenance"]

    for case in ("missing", "empty", "extra", "no_stamp", "wrong_stamp", "wrong_digest", "no_metrics"):
        d = json.loads(json.dumps(base_rows))
        if case == "missing":
            d.pop()
        elif case == "empty":
            d = []
        elif case == "extra":
            d.append(dict(d[0], method="accidental_extra_run"))
        elif case == "no_stamp":
            for r in d:
                r.pop("code_provenance", None)
        elif case == "wrong_stamp":
            d[0]["code_provenance"]["clinical_encoder_provenance"]["weights_sha256"] = "0" * 64
        elif case == "wrong_digest":
            for r in d:
                r["input_digest"] = "0" * 64
        elif case == "no_metrics":
            for r in d:
                for k_drop in ("abstained", "ate_pred", "ate_se", "ate_ci_low", "ate_ci_high", "prediction_sha256", "estimator_config"):
                    r.pop(k_drop, None)
        part_f.write_text(
            json.dumps({"records": d, "suite": "adv_r2_dev", "plan_version": ev._STANDARD_PLAN_VERSION, "n_draws": 1}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            ev.merge_parts([part_f], out_f)

    # Probe 11 extra bypasses: explicit expected_keys with bad digest, unknown suite, n_draws=0, recovery bad digest
    bad_dig = [dict(r, input_digest="0" * 64) for r in json.loads(json.dumps(base_rows))]
    part_f.write_text(
        json.dumps({"records": bad_dig, "suite": "adv_r2_dev", "plan_version": ev._STANDARD_PLAN_VERSION, "n_draws": 1}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        ev.merge_parts([part_f], out_f, expected_keys=keys)
    ev.merge_parts([part_f], out_f, allow_incomplete=True)
    z_rec = json.loads(out_f.read_text(encoding="utf-8"))
    assert z_rec["status"] == "incomplete_recovery" and z_rec["roster_complete"] is False and z_rec["digests_verified"] is False

    part_f.write_text(
        json.dumps({"records": [dict(base_rows[0], suite="adv_r2_deev")], "suite": "adv_r2_deev", "plan_version": ev._STANDARD_PLAN_VERSION, "n_draws": 1}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        ev.merge_parts([part_f], out_f)

    part_f.write_text(
        json.dumps({"records": base_rows[:1], "suite": "adv_r2_dev", "plan_version": ev._STANDARD_PLAN_VERSION, "n_draws": 0}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        ev.merge_parts([part_f], out_f)


def test_v35_phase4_rmst_martingale_loo_poisson_and_pooled_swap() -> None:
    """Phase 4 Proposal 1: Nelson-Aalen martingales, fixed-intercept LOO ridge exactness, Poisson LGB, & pooled censoring swap."""
    import oci.swarm_pipeline.unified_v3 as u

    H = u._ExactTimeRMSTArmModel
    rng = np.random.default_rng(20261223)

    # 1. Exact Nelson-Aalen martingale zero-sum and exact 0.0 post-horizon invariance
    n = 180
    t_raw = np.concatenate([rng.uniform(0.02, 0.98, size=140), rng.uniform(1.05, 2.5, size=40)])
    ev_raw = rng.integers(0, 2, size=n).astype(np.int8)
    t_norm = np.clip(t_raw, 0.0, 1.0)
    ev_h = np.where(t_raw > 1.0 + 1e-12, 0, ev_raw).astype(np.int8)
    t_pert = np.where(t_raw > 1.0, t_raw * 3.0 + 0.5, t_raw)
    t_norm_p = np.clip(t_pert, 0.0, 1.0)
    ev_raw_p = np.where(t_raw > 1.0, 1 - ev_raw, ev_raw)
    ev_h_p = np.where(t_pert > 1.0 + 1e-12, 0, ev_raw_p).astype(np.int8)
    for is_c in (False, True):
        m1, m2 = H._nelson_aalen_martingale_residuals(t_norm, ev_h, is_censor=is_c)
        m1p, m2p = H._nelson_aalen_martingale_residuals(t_norm_p, ev_h_p, is_censor=is_c)
        assert abs(float(np.sum(m1))) < 1e-11
        assert abs(float(np.sum(m2))) < 1e-11
        assert float(np.max(np.abs(m1 - m1p))) == 0.0
        assert float(np.max(np.abs(m2 - m2p))) == 0.0

    # 2. Fixed-intercept LOO ridge: null block -> constant y_mean (ZERO -y/(n-1) target-copy leak!),
    #    active primal & dual branches match brute-force fixed-intercept LOO to < 1e-10!
    X_null = rng.normal(size=(40, 6))
    y_null = rng.normal(size=40)
    bf_null = u._BlockBundle({"m": X_null}, {"m": [f"x{j}" for j in range(6)]}, ("m",))
    jb_null = u._fit_joint_block_ridge(bf_null, y_null, fixed_lambdas=[float("inf")], compute_loo_pred=True)
    assert jb_null.train_loo_pred is not None
    assert float(np.std(jb_null.train_loo_pred)) == 0.0
    assert abs(float(jb_null.train_loo_pred[0]) - float(np.mean(y_null))) < 1e-12

    for n_r, p_c, lam_v in ((36, 8, 5.0), (24, 48, 25.0)):
        Xr = rng.normal(size=(n_r, p_c))
        yr = 1.5 * Xr[:, 0] - 0.8 * Xr[:, 1] + 0.4 * rng.normal(size=n_r)
        bf_r = u._BlockBundle({"m": Xr}, {"m": [f"x{j}" for j in range(p_c)]}, ("m",))
        jb_r = u._fit_joint_block_ridge(bf_r, yr, fixed_lambdas=[lam_v], compute_loo_pred=True)
        assert jb_r.train_loo_pred is not None
        ym = float(np.mean(yr))
        Xc = Xr - np.mean(Xr, axis=0, keepdims=True)
        yc = yr - ym
        brute = np.zeros(n_r, dtype=np.float64)
        for i in range(n_r):
            keep = np.arange(n_r) != i
            Xk, yk = Xc[keep], yc[keep]
            beta_i = np.linalg.solve(Xk.T @ Xk + lam_v * np.eye(p_c), Xk.T @ yk)
            brute[i] = float(np.clip(ym + float(Xc[i] @ beta_i), float(np.min(yr)), float(np.max(yr))))
        assert float(np.max(np.abs(jb_r.train_loo_pred - brute))) < 1e-10

    # 3. _PooledRMSTCensorModel + _fit_rmst_arm_pair_v34: exact < 1e-12 treatment-swap equivariance!
    n_sw = 180
    X_sw = rng.normal(size=(n_sw, 6))
    a_sw = (rng.random(n_sw) < expit(0.5 * X_sw[:, 0])).astype(np.int8)
    h_ev_sw = 0.8 * np.exp(0.6 * X_sw[:, 0] - 0.4 * X_sw[:, 1] - 0.25 * a_sw)
    h_ce_sw = 0.7 * np.exp(0.7 * X_sw[:, 0] + 0.3 * X_sw[:, 2] + 0.2 * a_sw)
    T_sw = rng.exponential(scale=1.0 / h_ev_sw)
    C_sw = rng.exponential(scale=1.0 / h_ce_sw)
    t_sw = np.minimum(np.minimum(T_sw, C_sw), 1.0)
    e_sw = ((T_sw <= C_sw) & (T_sw < 1.0)).astype(np.int8)
    bf_sw = u._BlockBundle({"manual": X_sw}, {"manual": [f"x{j}" for j in range(6)]}, ("manual",))
    f_sw = u._swap_symmetric_folds(a_sw, 2, seed=19)
    f_sw_flip = u._swap_symmetric_folds((1 - a_sw).astype(np.int8), 2, seed=19)
    s0_a, s1_a = u._fit_rmst_arm_pair_v34(bf_sw, a_sw, t_sw, e_sw, f_sw, max_times=100_000, seed=43, v34_exact_rmst=True, use_pooled_ce=True)
    s0_b, s1_b = u._fit_rmst_arm_pair_v34(bf_sw, 1 - a_sw, t_sw, e_sw, f_sw_flip, max_times=100_000, seed=43, v34_exact_rmst=True, use_pooled_ce=True)
    m0_a, y0_a, _ = s0_a.predict_mu_and_pseudo(bf_sw, t_sw, e_sw)
    m1_a, y1_a, _ = s1_a.predict_mu_and_pseudo(bf_sw, t_sw, e_sw)
    m0_b, y0_b, _ = s0_b.predict_mu_and_pseudo(bf_sw, t_sw, e_sw)
    m1_b, y1_b, _ = s1_b.predict_mu_and_pseudo(bf_sw, t_sw, e_sw)
    assert float(np.max(np.abs(m0_a - m1_b))) < 1e-12
    assert float(np.max(np.abs(m1_a - m0_b))) < 1e-12
    assert float(np.max(np.abs(y0_a - y1_b))) < 1e-11
    assert float(np.max(np.abs(y1_a - y0_b))) < 1e-11

    # 4. Poisson-offset LGB recovers survival ordering and calibration under competing censoring
    n_lg = 600
    X_lg = rng.normal(size=(n_lg, 4))
    h_lg = 0.9 * np.exp(0.8 * X_lg[:, 0] - 0.6 * X_lg[:, 1])
    h_cg = 0.5 * np.exp(0.5 * X_lg[:, 0] + 0.4 * X_lg[:, 2])
    T_lg = rng.exponential(scale=1.0 / h_lg)
    C_lg = rng.exponential(scale=1.0 / h_cg)
    t_lg = np.minimum(np.minimum(T_lg, C_lg), 1.0)
    e_lg = ((T_lg <= C_lg) & (T_lg < 1.0)).astype(np.int8)
    bnd_lg = H._fit_lgb_discrete_hazard(X_lg[:450], t_lg[:450], e_lg[:450], is_censor=False, seed=0)
    assert bnd_lg is not None and bnd_lg.get("is_poisson") is True
    s_pred = H._eval_lgb_surv_at_times(X_lg[450:], bnd_lg, np.array([0.5]), rowwise=False)[:, 0]
    s_true = np.exp(-0.5 * h_lg[450:])
    assert float(np.corrcoef(s_pred, s_true)[0, 1]) > 0.85
    assert abs(float(np.mean(s_pred) - np.mean(s_true))) < 0.04


def test_v35_phase4_cross_visit_sentence_dedup_and_pooled_s_swap() -> None:
    """Phase 4 Proposal 3: Cross-visit sentence dedup exact invariances + flare signal; pooled S-learner exact swap."""
    import oci.swarm_pipeline.unified_v3 as u
    from oci.swarm_pipeline.neural_text import FrozenClinicalNoteEmbedder

    def _toy_sent_enc(texts):
        out = np.zeros((len(texts), 8), dtype=np.float32)
        for i, txt in enumerate(texts):
            low = txt.lower()
            out[i, 0] = 1.0 if "baseline stable" in low else 0.0
            out[i, 1] = 1.0 if "routine follow" in low else 0.0
            out[i, 2] = 1.0 if "acute flare" in low else 0.0
            out[i, 3] = 1.0 if "worsening dyspnea" in low else 0.0
            out[i, 4] = 1.0 if "rising fever" in low else 0.0
            out[i, 5] = 0.25
        return out

    # Build 20 patients: half copy-forward only + 2 distinct late flares; half copy-forward only (no flare)
    hists = []
    hists_rev_sameday = []
    hists_dup_burst = []
    for i in range(20):
        base_s = "Baseline stable history unchanged. Routine follow up clinic visit."
        if i % 4 == 0:
            flare_s = "Acute flare with worsening dyspnea."
        elif i % 4 == 2:
            flare_s = "Progressive fatigue with rising fever."
        else:
            flare_s = "Routine follow up clinic visit."
        n_early = PatientNote(-60.0, "clinic", base_s)
        n_mid_a = PatientNote(-20.0, "clinic", base_s)
        n_mid_b = PatientNote(-20.0, "note", "Routine follow up clinic visit.")
        n_late = PatientNote(-3.0, "clinic", base_s + " " + flare_s)
        hists.append(PatientHistory(notes=(n_early, n_mid_a, n_mid_b, n_late)))
        hists_rev_sameday.append(PatientHistory(notes=(n_early, n_mid_b, n_mid_a, n_late)))
        # Duplicate burst of identical visit at day -10 adds ZERO novel sentences!
        hists_dup_burst.append(PatientHistory(notes=(n_early, n_mid_a, n_mid_b, PatientNote(-10.0, "clinic", base_s), n_late)))

    emb = FrozenClinicalNoteEmbedder(
        encode_fn=_toy_sent_enc,
        encode_fn_id="toy_dedup_p4",
        novel_svd_dim=6,
        use_global_cache=False,
    )
    b0 = emb.embed_histories(hists)
    b_rev = emb.embed_histories(hists_rev_sameday)
    b_dup = emb.embed_histories(hists_dup_burst)
    assert b0.novel_embeds is not None and b0.has_novel is not None
    # Exact 0.0 same-day note-order invariance AND duplicate-visit burst invariance on novel_embeds!
    assert float(np.max(np.abs(b0.novel_embeds - b_rev.novel_embeds))) == 0.0
    assert np.array_equal(b0.has_novel, b_rev.has_novel)
    assert float(np.max(np.abs(b0.novel_embeds - b_dup.novel_embeds))) == 0.0
    assert np.array_equal(b0.has_novel, b_dup.has_novel)
    # Flare patients (even indices) have has_novel=True and separate cleanly from non-flare (odd indices)
    assert all(bool(b0.has_novel[i]) for i in range(0, 20, 2))
    assert all(not bool(b0.has_novel[i]) for i in range(1, 20, 2))
    # Fit/transform emits ndrift__novel_* columns in the drift block
    bf_tr = emb.clone().fit_transform(hists)
    assert any(nm.startswith("ndrift__novel_") for nm in bf_tr.feature_names.get(emb.drift_block_name, []))

    # Pooled S-learner exact < 1e-12 treatment-swap equivariance (binary & continuous)
    rng = np.random.default_rng(77)
    X_s = rng.normal(size=(160, 6))
    a_s = (rng.random(160) < expit(0.5 * X_s[:, 0])).astype(np.float64)
    y_bin = (rng.random(160) < expit(0.6 * X_s[:, 0] + 0.4 * X_s[:, 1] * (2 * a_s - 1))).astype(np.float64)
    y_cont = 0.7 * X_s[:, 0] - 0.5 * X_s[:, 1] + 0.4 * a_s * X_s[:, 0] + 0.3 * rng.normal(size=160)
    bf_s = u._BlockBundle({"manual": X_s[:120]}, {"manual": [f"x{j}" for j in range(6)]}, ("manual",))
    bf_v = u._BlockBundle({"manual": X_s[120:]}, {"manual": [f"x{j}" for j in range(6)]}, ("manual",))
    in_f = u._swap_symmetric_folds(a_s[:120].astype(np.int8), 2, seed=11)
    in_f_sw = u._swap_symmetric_folds((1.0 - a_s[:120]).astype(np.int8), 2, seed=11)
    for is_b, y_v in ((True, y_bin), (False, y_cont)):
        d0_a, d1_a = u._fit_pooled_s_outcome_candidates(bf_s, bf_v, bf_v, a_s[:120], y_v[:120], in_f, is_binary=is_b, is_refit=True, seed=5)
        d0_b, d1_b = u._fit_pooled_s_outcome_candidates(bf_s, bf_v, bf_v, 1.0 - a_s[:120], y_v[:120], in_f_sw, is_binary=is_b, is_refit=True, seed=5)
        for k in ("m_block_pool", "m_lgb_pool", "m_kernel_pool", "m_ps_pool"):
            assert float(np.max(np.abs(d0_a[k][0] - d1_b[k][0]))) < 1e-12
            assert float(np.max(np.abs(d1_a[k][0] - d0_b[k][0]))) < 1e-12
            assert float(np.max(np.abs(d0_a[k][1] - d1_b[k][1]))) < 1e-12


def test_v35_phase4_continuous_positivity_worst_subgroup_and_swap() -> None:
    """#409 QA polish: Pure-continuous design populates swap-symmetric worst_observed_subgroup."""
    rng = np.random.default_rng(409)
    n_ctx, n_q = 200, 30
    X = rng.normal(size=(n_ctx + n_q, 4))
    A = (rng.random(n_ctx) < expit(1.1 * X[:n_ctx, 0] - 0.6 * X[:n_ctx, 1])).astype(np.int8)
    Y = (rng.random(n_ctx) < expit(0.5 * X[:n_ctx, 0] + 0.3 * A)).astype(np.float64)
    st = FactualStudy("cont_pos_409", "binary", "tabular_only", A, Y, n_q, X[:n_ctx], X[n_ctx:])
    st_sw = FactualStudy("cont_pos_409_sw", "binary", "tabular_only", (1 - A).astype(np.int8), Y, n_q, X[:n_ctx], X[n_ctx:])
    est = UnifiedCausalPipelineV35(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False)
    p = est.fit_predict(st, seed=0)
    p_sw = est.fit_predict(st_sw, seed=0)
    ws = p.extra.get("worst_observed_subgroup")
    ws_sw = p_sw.extra.get("worst_observed_subgroup")
    assert ws is not None and ws_sw is not None
    assert int(ws["n_cell"]) >= 8 and 0.0 <= float(ws["extrapolation_risk"]) <= 1.0
    assert abs(float(ws["extrapolation_risk"]) - float(ws_sw["extrapolation_risk"])) < 1e-9
    assert int(ws["min_arm_count"]) == int(ws_sw["min_arm_count"])


def test_v35_astra_8cbc0ed6_a8c1_positivity_irrelevant_refinement_and_benign_control() -> None:
    """Astra 8cbc0ed6 §1.1 (Probe 1 / A8C-1): lower-order parents prevent nuisance-bit dilution."""
    x = np.tile(np.indices((2,) * 3).reshape(3, -1).T, (48, 1)).astype(float)
    ix = np.arange(len(x))
    g = x.sum(1) == 3
    a_orig = np.where(g, 1, (ix // 8) % 2).astype(np.int8)
    order = np.argsort(-g.astype(int), kind="stable")

    for orient, a_use in (("orig", a_orig), ("swap", (1 - a_orig).astype(np.int8))):
        for j in (0, 1, 2, 3, 4):
            z = np.column_stack([x] + [(ix // (16 * (2 ** l))) % 2 for l in range(j)])
            st = FactualStudy(
                f"a8c1_{orient}_plus{j}",
                "continuous",
                "tabular_only",
                a_use[order],
                g[order].astype(np.float64),
                16,
                z[order],
                z[order][:16],
            )
            p = UnifiedCausalPipelineV35(
                n_folds=5, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
            ).fit_predict(st, seed=0)
            p.validate(16, st.outcome_type)
            assert p.extra.get("abstained") is True, f"Failed to abstain on {orient} plus{j}"
            assert p.extra.get("abstention_reason") == "treatment_positivity_violation"
            assert float(p.extra.get("unsupported_query_share", 0.0)) == 1.0
            assert "excluded_small_cell_mass" in p.extra
            assert int(p.extra.get("n_joint_cells_tested", 0)) > 0
            if j >= 3:
                assert float(p.extra["excluded_small_cell_mass"]) == 1.0

    # Benign 6-bit randomized control: must NOT abstain despite 100% small 6-way cells
    rng_b = np.random.default_rng(77)
    z_ben = np.column_stack([x] + [(ix // (16 * (2 ** l))) % 2 for l in range(3)])
    a_ben = rng_b.integers(0, 2, size=len(x)).astype(np.int8)
    y_ben = (z_ben[:, 0] + 0.5 * a_ben + rng_b.normal(0.0, 0.3, len(x))).astype(np.float64)
    st_ben = FactualStudy("a8c1_benign_rct", "continuous", "tabular_only", a_ben, y_ben, 16, z_ben, z_ben[:16])
    p_ben = UnifiedCausalPipelineV35(
        n_folds=5, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
    ).fit_predict(st_ben, seed=0)
    assert p_ben.extra.get("abstained") is False
    assert abs(float(p_ben.ate) - 0.5) < 0.15


def test_v35_astra_8cbc0ed6_a8c2_rmst_poisson_integral_l0_and_pooled_jumps() -> None:
    """Astra 8cbc0ed6 §2.1 (Probe 3 / A8C-2): exact linear-mixture component-law RMST & L==0 fix."""
    import oci.swarm_pipeline.unified_v3 as u

    H = u._ExactTimeRMSTArmModel
    bf = lambda arr: u._BlockBundle({"m": arr}, {"m": ["x", "z"]}, ("m",))
    rng = np.random.default_rng(412)
    n = 400
    xm = rng.uniform(size=(n, 2))
    tm = np.where(xm[:, 0] < 0.5, 0.1, np.where(xm[:, 1] > 0.7, 0.65, 1.0))
    em = (tm < 1.0).astype(np.int8)
    s = H(seed=9, v34_exact_rmst=True).fit(bf(xm), tm, em, np.arange(n) % 2)
    b = s.ev_bundle
    assert float(b["ws"][3]) > 0.99 and b.get("lgb_model") is not None

    q = bf(np.array([[0.25, 0.2], [0.25, 0.9], [0.75, 0.2], [0.75, 0.9]], dtype=np.float64))
    zq = s._apply_z(q, s.jb_t, s.jb_ev, s.adapter, is_train=False)
    l = b["lgb_model"]
    edges = l["edges"]
    S = s._eval_lgb_surv_at_times(zq, l, edges, rowwise=False)
    dlog = -np.diff(np.log(S), axis=1)
    area = np.sum(np.diff(edges) * S[:, :-1] * (-np.expm1(-dlog) / dlog), axis=1)

    mu, pseudo, _ = s.predict_mu_and_pseudo(q, np.full(4, 0.8), np.zeros(4, dtype=np.int8))
    _, cond_m = s._eval_ev_mix_survival_and_m(zq, np.full(4, 0.8), rowwise=True, right_limit=True)
    assert pseudo is not None
    # Single active Poisson-LGB component matches exact analytical exponential integral
    assert float(np.max(np.abs(mu - area))) < 1e-5
    # Empty training censoring grid (L == 0) returns exact conditional m+(t_til | X) on censored rows
    assert float(np.max(np.abs(pseudo - cond_m))) < 1e-12
    assert bool(np.all(pseudo >= 0.8 - 1e-12))

    # Pooled-only other-arm censoring jumps are preserved in _build_ce_eval_grid()
    rng2 = np.random.default_rng(71)
    n2 = 300
    x2 = rng2.normal(size=(n2, 2))
    a2 = (np.arange(n2) % 2).astype(np.float64)
    t_ev = np.clip(rng2.exponential(0.9, n2), 0.05, 1.0)
    t_ce = np.where(
        a2 < 0.5,
        np.where(rng2.uniform(size=n2) < 0.35, np.where(x2[:, 0] > 0, 0.25, 0.75), 2.0),
        np.where(rng2.uniform(size=n2) < 0.35, np.where(x2[:, 0] > 0, 0.40, 0.60), 2.0),
    )
    t_obs = np.minimum(np.minimum(t_ev, t_ce), 1.0)
    ev_obs = ((t_ev <= t_ce) & (t_ev < 1.0)).astype(np.int8)
    s0, _ = u._fit_rmst_arm_pair_v34(bf(x2), a2, t_obs, ev_obs, np.arange(n2) % 2, max_times=1000, seed=11)
    if s0.ce_bundle.get("pooled_model") is None:
        s0.ce_bundle["pooled_model"] = u._PooledRMSTCensorModel(seed=11).fit(bf(x2), a2, t_obs, ev_obs)
    s0.ce_bundle["ws"] = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    ce_u = s0._build_ce_eval_grid()
    assert any(abs(v - 0.40) < 1e-9 for v in ce_u) and any(abs(v - 0.60) < 1e-9 for v in ce_u)


def test_v35_astra_8cbc0ed6_a8c5_rmst_multisplit_support_stability_and_no_fp() -> None:
    """Astra 8cbc0ed6 §1.2 (Probe 2 / A8C-5): 5-split consensus + complement-Fisher wall check."""
    import oci.swarm_pipeline.unified_v3 as u

    rng = np.random.default_rng(805)
    n = 700
    X = rng.normal(size=(n, 8))
    A = (rng.random(n) < 0.5).astype(np.int8)
    trap = (A == 1) & (X[:, 0] > 0.25) & (X[:, 1] > -0.25)
    t_ev = np.clip(rng.exponential(1.4, n), 0.02, 2.0)
    t_ce = np.where(trap, rng.uniform(0.10, 0.45, n), np.where(rng.random(n) < 0.25, rng.uniform(0.15, 0.95, n), 2.0))
    t_obs = np.minimum(np.minimum(t_ev, t_ce), 1.0)
    ev_obs = ((t_ev <= t_ce) & (t_ev < 1.0)).astype(np.int8)

    for sd in range(8):
        d_orig = u._check_conditional_rmst_support_and_bounds(X, A, t_obs, ev_obs, horizon=365.0, seed=sd)
        d_swap = u._check_conditional_rmst_support_and_bounds(X, (1 - A).astype(np.int8), t_obs, ev_obs, horizon=365.0, seed=sd)
        assert d_orig["support_failed"] is True, f"Missed wall at seed {sd}"
        assert d_swap["support_failed"] is True, f"Swap symmetry failed at seed {sd}"

    # Smooth informative censoring control (positive G(H-|X) >= 0.15 everywhere -> 0 FP!)
    t_ce_sm = np.where(rng.random(n) < expit(-0.8 + 0.6 * X[:, 0]), rng.uniform(0.05, 0.99, n), 2.0)
    t_obs_sm = np.minimum(np.minimum(t_ev, t_ce_sm), 1.0)
    ev_obs_sm = ((t_ev <= t_ce_sm) & (t_ev < 1.0)).astype(np.int8)
    for sd in range(8):
        d_sm = u._check_conditional_rmst_support_and_bounds(X, A, t_obs_sm, ev_obs_sm, horizon=365.0, seed=sd)
        assert d_sm["support_failed"] is False, f"False positive on smooth censoring at seed {sd}"


def test_v35_astra_4915faa0_f49_1_positivity_jitter_conj_parity_and_prespecified_strata() -> None:
    """Astra 4915faa0 §1.1 (F49-1): Jittered/conj4/parity4 positivity detection, prespecified_strata,
    observed vs modeled support separation, unassessed_small_cell_warning, and benign sparse-positive 0 FP.
    """
    from dataclasses import replace

    rng = np.random.default_rng(491)
    # 1. jitter3 (+ N(0, 0.01)), conj4 (4-way conjunction), parity4 (4-bit parity), orig & swap
    x3 = np.tile(np.indices((2,) * 3).reshape(3, -1).T, (48, 1)).astype(np.float64)
    ix3 = np.arange(len(x3))
    g3 = x3.sum(1) == 3
    a3 = np.where(g3, 1, (ix3 // 8) % 2).astype(np.int8)
    ord3 = np.argsort(-g3.astype(int), kind="stable")
    xj3 = x3[ord3] + rng.normal(0.0, 0.01, size=x3.shape)

    x4 = np.tile(np.indices((2,) * 4).reshape(4, -1).T, (32, 1)).astype(np.float64)
    ix4 = np.arange(len(x4))
    g_conj4 = x4.sum(1) == 4
    a_conj4 = np.where(g_conj4, 1, (ix4 // 16) % 2).astype(np.int8)
    ord_c4 = np.argsort(-g_conj4.astype(int), kind="stable")

    g_par4 = (x4.sum(1).astype(int) % 2) == 1
    a_par4 = np.where(g_par4, 1, (ix4 // 16) % 2).astype(np.int8)
    ord_p4 = np.argsort(-g_par4.astype(int), kind="stable")

    cases = [
        ("jitter3", xj3, a3[ord3], g3[ord3].astype(np.float64)),
        ("conj4", x4[ord_c4], a_conj4[ord_c4], g_conj4[ord_c4].astype(np.float64)),
        ("parity4", x4[ord_p4], a_par4[ord_p4], g_par4[ord_p4].astype(np.float64)),
    ]
    for tag, X_in, A_in, Y_in in cases:
        for orient, A_use in (("orig", A_in), ("swap", (1 - A_in).astype(np.int8))):
            st = FactualStudy(f"f49_1_{tag}_{orient}", "continuous", "tabular_only", A_use, Y_in, 16, X_in, X_in[:16])
            p = UnifiedCausalPipelineV35(
                n_folds=5, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
            ).fit_predict(st, seed=0)
            p.validate(16, "continuous")
            assert p.extra.get("abstained") is True, f"Missed {tag} ({orient})"
            assert p.extra.get("abstention_reason") == "treatment_positivity_violation"
            assert int(p.extra.get("n_unsupported_queries", 0)) == 16
            assert isinstance(p.extra.get("observed_support"), dict)
            assert isinstance(p.extra.get("modeled_support"), dict)

    # 2. parity3 with 3 nuisance bits -> unassessed_small_cell_warning, and prespecified_strata catches it!
    z_p3 = np.column_stack([x3] + [(ix3 // (16 * (2 ** l))) % 2 for l in range(3)])
    g_p3 = (x3.sum(1).astype(int) % 2) == 1
    a_p3 = np.where(g_p3, 1, (ix3 // 8) % 2).astype(np.int8)
    ord_p3 = np.argsort(-g_p3.astype(int), kind="stable")
    st_p3 = FactualStudy("f49_1_parity3", "continuous", "tabular_only", a_p3[ord_p3], g_p3[ord_p3].astype(np.float64), 16, z_p3[ord_p3], z_p3[ord_p3][:16])
    est_p3 = UnifiedCausalPipelineV35(n_folds=5, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False)
    p_un = est_p3.fit_predict(st_p3, seed=0)
    assert p_un.extra.get("unassessed_small_cell_warning") is True or p_un.extra.get("abstained") is True
    strata_ctx = np.where(g_p3[ord_p3], "odd_parity", "even_parity")
    strata_q = strata_ctx[:16]
    p_pre = est_p3.fit_predict(st_p3, seed=0, prespecified_strata_ctx=strata_ctx, prespecified_strata_q=strata_q)
    assert p_pre.extra.get("abstained") is True
    assert int(p_pre.extra.get("n_unsupported_queries", 0)) == 16

    # 3. Sparse genuinely positive continuous control (e in [0.10, 0.90]) -> 0 FP!
    rng_c = np.random.default_rng(4910)
    Xc = rng_c.normal(size=(420, 6))
    ec = np.clip(expit(0.9 * Xc[:400, 0] - 0.7 * Xc[:400, 1]), 0.10, 0.90)
    Ac = (rng_c.random(400) < ec).astype(np.int8)
    Yc = 0.6 * Xc[:400, 0] + 0.5 * Ac + rng_c.normal(0.0, 0.4, size=400)
    st_c = FactualStudy("f49_1_sparse_pos_ctrl", "continuous", "tabular_only", Ac, Yc, 20, Xc[:400], Xc[400:])
    p_c = UnifiedCausalPipelineV35(
        n_folds=5, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
    ).fit_predict(st_c, seed=0)
    assert p_c.extra.get("abstained") is False


def test_v35_astra_4915faa0_f49_2_rmst_late_horizon_materiality_and_r4_controls() -> None:
    """Astra 4915faa0 §1.2 (F49-2): Materiality-driven (0, H) RMST follow-up support (no 0.75 H cliff,
    no <10 parametric Uniform fallback), catching c in {0.76, 0.85} & R4 r4_04 while passing R4 r4_05.
    """
    import oci.swarm_pipeline.unified_v3 as u
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r4_dgps import get_adversarial_healthcare_r4_dev_laws

    # 1. Astra Check 2: late administrative censoring walls at c in {0.76, 0.85} (survive & few), orig & swap
    for c_cut in (0.76, 0.85):
        for kind in ("survive", "few"):
            rng = np.random.default_rng(4920 + int(c_cut * 100) + (0 if kind == "survive" else 1))
            n = 600
            X = rng.normal(size=(n, 6))
            A = (rng.random(n) < 0.5).astype(np.int8)
            trap = (A == 1) & (X[:, 0] > 0.25)
            t_ev = rng.exponential(scale=(2.2 if kind == "survive" else 0.75), size=n)
            t_ce = np.where(trap, rng.uniform(0.15, c_cut, n), np.where(rng.random(n) < 0.25, rng.uniform(0.15, 0.98, n), 2.0))
            t_obs = np.minimum(np.minimum(t_ev, t_ce), 1.0)
            ev_obs = ((t_ev <= t_ce) & (t_ev < 1.0)).astype(np.int8)
            for orient, a_use in (("orig", A), ("swap", (1 - A).astype(np.int8))):
                d = u._check_conditional_rmst_support_and_bounds(X, a_use, t_obs, ev_obs, horizon=365.0, seed=0)
                assert d["support_failed"] is True, f"Missed Check 2 c={c_cut} {kind} ({orient})"
                assert isinstance(d.get("max_supported_horizon_by_arm"), dict)

    # 2. Small rest-of-arm cohort (<10) uses non-parametric fallback (p_wall_bonf_diag is None, no Uniform fallback)
    rng_s = np.random.default_rng(4929)
    ns = 120
    Xs = rng_s.normal(size=(ns, 4))
    As = (np.arange(ns) % 2).astype(np.int8)
    ts = np.where(As == 1, np.where(Xs[:, 0] > -0.8, 0.5, 0.99), 0.99)
    es = np.zeros(ns, dtype=np.int8)
    ds = u._check_conditional_rmst_support_and_bounds(Xs, As, ts, es, horizon=365.0, seed=0)
    assert isinstance(ds, dict) and "max_supported_horizon_by_arm" in ds

    # 3. Locked R4 v1 dev controls: r4_04 (0.76-0.82 H trap -> withhold) vs r4_05 (late-censoring positive control -> estimate)
    r4_map = {l.law_id: l for l in get_adversarial_healthcare_r4_dev_laws()}
    r4_04 = next(v for k, v in r4_map.items() if k.startswith("r4_04"))
    r4_05 = next(v for k, v in r4_map.items() if k.startswith("r4_05"))
    s04, _ = r4_04.sample_draw(0)
    s05, _ = r4_05.sample_draw(0)
    est = UnifiedCausalPipelineV35(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False)
    p04 = est.fit_predict(s04, seed=0)
    p05 = est.fit_predict(s05, seed=0)
    assert p04.extra.get("abstained") is True and p04.extra.get("abstention_reason") == "insufficient_conditional_followup_support"
    assert p05.extra.get("abstained") is False


def test_v35_astra_4915faa0_f49_6_rmst_exact_horizon_boundary_and_poisson_bin_parity() -> None:
    """Astra 4915faa0 §4.1 (F49-6): Unified exact horizon t >= H - 1e-12 -> ev=0 boundary convention
    and identical CV / full-refit Poisson bin edges via _build_interval_eval_edges.
    """
    import oci.swarm_pipeline.unified_v3 as u

    H = u._ExactTimeRMSTArmModel
    rng = np.random.default_rng(496)
    n = 260
    X = rng.normal(size=(n, 4))
    t_base = np.concatenate([rng.uniform(0.05, 0.92, size=200), np.full(60, 1.0)])
    e_base = np.concatenate([rng.integers(0, 2, size=200), np.zeros(60, dtype=np.int8)]).astype(np.int8)
    bf = u._BlockBundle({"m": X}, {"m": [f"x{j}" for j in range(4)]}, ("m",))
    f_in = np.arange(n) % 2

    # 1. Exact horizon boundary equivalence across H - 5e-13, H, H + 5e-13 with ev in {0, 1}
    m_ref = H(seed=5, v34_exact_rmst=True).fit(bf, t_base, e_base, f_in)
    mu_ref, ps_ref, _ = m_ref.predict_mu_and_pseudo(bf, t_base, e_base)
    for dt_eps in (-5e-13, 0.0, 5e-13):
        t_p = np.where(t_base >= 1.0 - 1e-12, np.clip(1.0 + dt_eps, 0.0, 1.0), t_base)
        e_p = np.where(t_base >= 1.0 - 1e-12, 1, e_base).astype(np.int8)
        m_p = H(seed=5, v34_exact_rmst=True).fit(bf, t_p, e_p, f_in)
        mu_p, ps_p, _ = m_p.predict_mu_and_pseudo(bf, t_p, e_p)
        assert float(np.max(np.abs(mu_ref - mu_p))) < 1e-12, f"Boundary drift at dt={dt_eps}"
        assert float(np.max(np.abs(ps_ref - ps_p))) < 1e-12, f"Pseudo drift at dt={dt_eps}"

    # 2. CV vs final lgb_full refit use identical _build_interval_eval_edges
    for is_c in (False, True):
        bnd = m_ref.ce_bundle if is_c else m_ref.ev_bundle
        lgb_m = bnd.get("lgb_model")
        if lgb_m is not None:
            exp_edges = H._build_interval_eval_edges(t_base, e_base, is_censor=is_c)
            assert np.array_equal(lgb_m["edges"], exp_edges), f"Poisson bin edge mismatch is_censor={is_c}"


def test_eval_harness_astra_4915faa0_f49_5_check14_bypasses_and_r4_provenance(tmp_path) -> None:
    """Astra 4915faa0 §6.1 & §3.2 (F49-5): Reject all 4 Check 14 merge_parts bypasses, bind R4 provenance,
    and log signed query_cate_mean_bias.
    """
    import json
    import scripts.swarm.eval_multimodal_mil_baseline as ev

    # 1. R4 manifest/generator/scorer provenance bound + adv_r4_dev canonical roster
    prov = ev.capture_code_provenance()
    bm = prov["benchmark_manifests"]
    assert bm.get("r4_manifest_sha256") and bm.get("r4_generator_sha256") and bm.get("r4_scorer_sha256")
    r4_keys, r4_digests = ev.build_expected_roster_and_digests_for_suite("adv_r4_dev", seed=0, mil_inner_folds=3, n_draws=1)
    # 3 text-bearing laws (r4_01, r4_04, r4_05) x 3 methods + 2 non-text laws (r4_02, r4_03) x 1 method = 11
    assert len(r4_keys) == 11 and len(r4_digests) == 5

    # 2. All 4 Check 14 bypasses rejected on canonical suite adv_r2_dev
    keys, digests = ev.build_expected_roster_and_digests_for_suite("adv_r2_dev", seed=0, mil_inner_folds=3, n_draws=1)
    tcache = ev._CANONICAL_TRUTH_CACHE[("adv_r2_dev", 0, 800, 3, 1)]
    base_rows = []
    for (sid, meth, sd, st) in keys:
        tc = tcache[(sid, sd, st)]
        tp, tq, tsd = float(tc["ate_true_pop"]), float(tc["ate_true_query"]), float(tc["true_cate_sd"])
        ap = tp
        fl = float((tsd * tsd + (ap - tq) ** 2) ** 0.5)
        base_rows.append(
            {
                "study_id": sid,
                "method": meth,
                "seed": sd,
                "suite": st,
                "input_digest": digests[(sid, sd, st)],
                "identification_stratum": "identifiable",
                "abstained": False,
                "outcome_type": tc["outcome_type"],
                "outcome_scale": tc["outcome_scale"],
                "ate_true_pop": tp,
                "ate_true_query": tq,
                "true_cate_sd": tsd,
                "ate_pred": ap,
                "ate_se": 0.02,
                "ate_ci_low": ap - 0.04,
                "ate_ci_high": ap + 0.04,
                "ate_bias_pop": 0.0,
                "ate_abs_err_pop": 0.0,
                "ate_cov_pop": True,
                "ate_cov_query": bool(ap - 0.04 <= tq <= ap + 0.04),
                "pehe": fl,
                "flat_pehe": fl,
                "centered_pehe": tsd,
                "query_cate_mean_pred": ap,
                "query_cate_mean_true": tq,
                "query_cate_mean_bias": ap - tq,
                "pred_cate_sd": 0.0,
                "selected_alpha": 0.0,
                "prediction_sha256": "b" * 64,
                "estimator_config": ev._expected_config_fields_for_method(meth),
                "code_provenance": json.loads(json.dumps(prov)),
            }
        )
    part_f = tmp_path / "p14.json"
    out_f = tmp_path / "m14.json"

    for bypass in ("bad_hex", "neg_se", "ci_excludes_ate", "method_cfg_mismatch", "missing_cfg_key", "missing_plan"):
        rows = json.loads(json.dumps(base_rows))
        payload: dict[str, Any] = {"records": rows, "suite": "adv_r2_dev", "plan_version": ev._STANDARD_PLAN_VERSION, "n_draws": 1}
        if bypass == "bad_hex":
            rows[0]["prediction_sha256"] = "not-a-valid-sha256"
        elif bypass == "neg_se":
            rows[0]["ate_se"] = -0.01
        elif bypass == "ci_excludes_ate":
            rows[0]["ate_ci_low"] = float(rows[0]["ate_pred"]) + 0.01
        elif bypass == "method_cfg_mismatch":
            sl_row = next(r for r in rows if r["method"].startswith("v35_mil_t1_sl_m"))
            sl_row["estimator_config"]["use_neural_mil"] = False
        elif bypass == "missing_cfg_key":
            rows[0]["estimator_config"] = {"dummy": True}
        elif bypass == "missing_plan":
            payload.pop("plan_version")
        part_f.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            ev.merge_parts([part_f], out_f)

    # Bypass 4: conflicting expected_digests_override on canonical suite rejected; custom non-canonical labeled custom_override
    part_f.write_text(
        json.dumps({"records": base_rows, "suite": "adv_r2_dev", "plan_version": ev._STANDARD_PLAN_VERSION, "n_draws": 1}),
        encoding="utf-8",
    )
    bad_override = {k: ("f" * 64) for k in digests}
    with pytest.raises(ValueError, match="Conflicting expected_digests_override"):
        ev.merge_parts([part_f], out_f, expected_digests_override=bad_override)

    custom_rows = [dict(base_rows[0], suite="custom_exp_suite", input_digest="c" * 64)]
    custom_key = [(custom_rows[0]["study_id"], custom_rows[0]["method"], custom_rows[0]["seed"], "custom_exp_suite")]
    custom_dig = {(custom_rows[0]["study_id"], custom_rows[0]["seed"], "custom_exp_suite"): "c" * 64}
    part_f.write_text(
        json.dumps({"records": custom_rows, "suite": "custom_exp_suite", "plan_version": ev._STANDARD_PLAN_VERSION, "n_draws": 1}),
        encoding="utf-8",
    )
    ev.merge_parts([part_f], out_f, expected_keys=custom_key, expected_digests_override=custom_dig)
    z_cust = json.loads(out_f.read_text(encoding="utf-8"))
    assert z_cust["status"] == "custom_override" and z_cust["custom_override_used"] is True

    # Abstained unbounded continuous record allows manski_ate_bound=None; bounded RMST still requires finite [lo, hi]
    abst_cont = dict(
        base_rows[0],
        outcome_type="continuous",
        abstained=True,
        abstention_reason="treatment_positivity_violation",
        manski_ate_bound=None,
    )
    assert ev._validate_record_payload(abst_cont, context="abst_cont") == []
    abst_rmst_none = dict(abst_cont, outcome_type="rmst", abstention_reason="insufficient_conditional_followup_support")
    assert any("missing_valid_manski_ate_bound" in e for e in ev._validate_record_payload(abst_rmst_none, context="abst_rmst"))

    # 3. Signed query_cate_mean_pred / query_cate_mean_true / query_cate_mean_bias logged cleanly
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r4_dgps import get_adversarial_healthcare_r4_dev_laws
    from oci.swarm_pipeline.schema import CausalPrediction

    r4_03 = next(l for l in get_adversarial_healthcare_r4_dev_laws() if l.law_id.startswith("r4_03"))
    st_m, truth_m = r4_03.sample_draw(0)
    nq_m = st_m.n_q
    pred_m = CausalPrediction(
        mu0=np.zeros(nq_m),
        mu1=np.full(nq_m, 0.6),
        cate=np.full(nq_m, 0.6),
        ate=0.5,
        ate_se=0.1,
        ate_ci_low=0.3,
        ate_ci_high=0.7,
        propensity_q=np.full(nq_m, 0.5),
        extra={"abstained": False},
    )
    rec = ev._extract_record(
        st_m, pred_m, truth_m, method_name="v35_default", runtime_sec=0.1, peak_vram_gib=None,
        estimator_config=ev._expected_config_fields_for_method("v35_default"),
    )
    exp_true_mean = float(np.mean(truth_m.cate_q))
    assert abs(float(rec["query_cate_mean_pred"]) - 0.6) < 1e-12
    assert abs(float(rec["query_cate_mean_true"]) - exp_true_mean) < 1e-12
    assert abs(float(rec["query_cate_mean_bias"]) - (0.6 - exp_true_mean)) < 1e-12


def test_v35_astra_4915faa0_f49_3_non_mil_small_n_m2_stage6_isolation_and_rmst_extra() -> None:
    """#516 honesty-guard catch: non-MIL small-n (M_in=2) Stage 6 sub_nuis_cache exact 0.0 s_va isolation
    + max_supported_horizon_by_arm forwarded on abstained RMST CausalPredictions.
    """
    import sys
    from unittest.mock import patch
    import oci.swarm_pipeline.unified_v3 as uv
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r4_dgps import get_adversarial_healthcare_r4_dev_laws

    # 1. Exact #516 reproduction: n_ctx=64, n_folds=5, use_neural_mil=False -> n_tr=51 < 60 -> M_in=2!
    rng = np.random.default_rng(516)
    n_ctx, n_q = 64, 8
    X = rng.normal(size=(n_ctx + n_q, 6))
    A = (np.arange(n_ctx) % 2).astype(np.int8)
    Y = (rng.uniform(size=n_ctx) < expit(0.5 * X[:n_ctx, 0] + 0.3 * A)).astype(np.float64)
    st0 = FactualStudy("f49_3_small_m2", "binary", "tabular_only", A, Y, n_q, X[:n_ctx], X[n_ctx:])

    tr = np.where(uv._swap_symmetric_folds(A, 5, seed=17) != 0)[0]
    in_f = uv._swap_symmetric_folds(A[tr], 2, seed=101)
    itr0 = np.where(in_f != 0)[0]
    sf0 = uv._auxiliary_partition(uv._swap_symmetric_folds(A[tr[itr0]], 2, seed=419))
    idx_sva = sf0 == 0
    sva_global = tr[itr0[idx_sva]]

    class _Stop(Exception):
        pass

    def _cap(alter: bool) -> dict[str, np.ndarray]:
        y_use = Y.copy()
        if alter:
            y_use[sva_global] = 1.0 - y_use[sva_global]
        st_u = FactualStudy("f49_3_small_m2", "binary", "tabular_only", A, y_use, n_q, X[:n_ctx], X[n_ctx:])
        caps: dict[str, np.ndarray] = {}
        orig_smc = uv._solve_simplex_mse_core

        def _hook(*a, **kw):
            d = sys._getframe(1).f_locals
            if "mj_oof" in d and int(d.get("mi", -1)) == 0:
                assert np.array_equal(d["sf_m"], sf0)
                for k, v in d["mj_oof"].items():
                    caps[k] = v[idx_sva].copy()
                raise _Stop
            return orig_smc(*a, **kw)

        def _first(jobs, **kw):
            uv._fit_outer_fold_universe(**jobs[0])

        est = UnifiedCausalPipelineV35(
            n_folds=5, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False, use_neural_mil=False
        )
        with patch.object(uv, "_solve_simplex_mse_core", _hook), patch.object(uv, "_execute_outer_fold_universes", _first):
            try:
                est.fit_predict(st_u, seed=0)
            except _Stop:
                pass
        return caps

    p0, p1 = _cap(False), _cap(True)
    assert p0 and set(p0.keys()) == set(p1.keys())
    for k in p0:
        raw_d = float(np.max(np.abs(p0[k] - p1[k])))
        cen_d = float(np.max(np.abs((p0[k] - p0[k].mean()) - (p1[k] - p1[k].mean()))))
        assert raw_d == 0.0 and cen_d == 0.0, f"Non-MIL M_in=2 Stage 6 leak in {k}: raw={raw_d}, cen={cen_d}"

    # 2. Abstained RMST CausalPrediction forwards max_supported_horizon_by_arm at top-level & conditional_support_diag
    r4_04 = next(l for l in get_adversarial_healthcare_r4_dev_laws() if l.law_id.startswith("r4_04"))
    s04, _ = r4_04.sample_draw(0)
    p04 = UnifiedCausalPipelineV35(
        n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
    ).fit_predict(s04, seed=0)
    assert p04.extra.get("abstained") is True
    assert isinstance(p04.extra.get("max_supported_horizon_by_arm"), dict)
    assert isinstance(p04.extra["conditional_support_diag"].get("max_supported_horizon_by_arm"), dict)


def test_v35_astra_0b017be1_a0b1_rmst_target_population_materiality_union_and_query_flagging() -> None:
    """Astra 0b017be1 §1.1 (Check 1 / A0B-1): RMST follow-up materiality uses target-population prevalence
    P_n(X in G) (NOT arm-conditional share), bounds unions without double-counting, flags query-level
    follow-up support with exact 0.0 ATE batch-independence, and rejects malformed prespecified strata.
    """
    import oci.swarm_pipeline.unified_v3 as u

    # 1. Astra Check 1 verbatim: G is 40% of target (200/500), n_t in {10, 11, 40, 100} treated in G censored at 0.90 H
    for n_t in (10, 11, 40, 100):
        g = np.arange(500) < 200
        a = np.r_[np.arange(200) < n_t, np.arange(300) < 200].astype("int8")
        x = g.astype(float)[:, None]
        t = np.where(g & (a == 1), 0.90, 1.0)
        e = np.zeros(500, dtype="int8")
        r = u._check_conditional_rmst_support_and_bounds(
            x, a, t, e, horizon=365.0, seed=0, prespecified_strata=g, Z_q=x[:16], prespecified_strata_q=g[:16]
        )
        assert r["support_failed"] is True, f"Missed Check 1 at n_t={n_t}"
        ws = r["worst_observed_stratum"]
        assert abs(ws["pop_weight"] - 0.40) < 1e-12
        assert abs(ws["unidentified_pop_rmst_impact"] - 14.60) < 1e-9
        assert abs(r["union_pop_unid_rmst_impact_by_arm"]["arm1"] - 14.60) < 1e-9
        assert r["n_followup_unsupported_queries"] == 16
        if n_t in (10, 11):
            st = FactualStudy(
                f"a0b1_nt{n_t}", "rmst", "tabular_only", a, t * 365.0, 16, x, x[:16],
                event_time_ctx=t * 365.0, event_indicator_ctx=e, rmst_horizon=365.0,
            )
            p = UnifiedCausalPipelineV35(
                n_folds=5, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
            ).fit_predict(st, seed=0, prespecified_strata_ctx=g, prespecified_strata_q=g[:16])
            p.validate(16, "rmst")
            assert p.extra["abstained"] is True
            assert p.extra["abstention_reason"] == "insufficient_conditional_followup_support"
            assert p.extra["n_followup_unsupported_queries"] == 16
            assert p.extra["followup_unsupported_query_share"] == pytest.approx(1.0)

    # 2. Union bound without double-counting: one 10% stratum (3.65d < 5.475d) stays False;
    #    two disjoint 10% strata sum to 7.30d >= 5.475d and trigger union_target_population_impact!
    n_u = 500
    g_s1 = (np.arange(n_u) < 50).astype(int)
    a_s1 = np.r_[np.arange(50) < 10, np.arange(450) < 225].astype("int8")
    t_s1 = np.where((g_s1 == 1) & (a_s1 == 1), 0.90, 1.0)
    e_s1 = np.zeros(n_u, dtype="int8")
    rs1 = u._check_conditional_rmst_support_and_bounds(
        g_s1.astype(float)[:, None], a_s1, t_s1, e_s1, horizon=365.0, seed=0, prespecified_strata=g_s1
    )
    assert rs1["support_failed"] is False and abs(rs1["union_pop_unid_rmst_impact_by_arm"]["arm1"] - 3.65) < 1e-9

    g_u = np.where(np.arange(n_u) < 50, 1, np.where(np.arange(n_u) < 100, 2, 0))
    a_u = np.r_[np.arange(50) < 10, np.arange(50) < 10, np.arange(400) < 200].astype("int8")
    t_u = np.where((g_u > 0) & (a_u == 1), 0.90, 1.0)
    e_u = np.zeros(n_u, dtype="int8")
    ru = u._check_conditional_rmst_support_and_bounds(
        g_u.astype(float)[:, None], a_u, t_u, e_u, horizon=365.0, seed=0, prespecified_strata=g_u
    )
    assert ru["support_failed"] is True
    assert abs(ru["union_pop_unid_rmst_impact_by_arm"]["arm1"] - 7.30) < 1e-9
    assert ru["failed_leaves"][0]["trigger"] == "union_target_population_impact"

    # 2b. #581 Attack 1: Z_ctx=None with 4 disjoint 4% prespecified strata (each 1.46d < 0.005*H, union = 5.84d >= 1.5% H!)
    g_4 = np.where(np.arange(n_u) < 80, (np.arange(n_u) // 20) + 1, 0)
    a_4 = np.r_[np.tile(np.arange(20) < 10, 4), np.arange(420) < 210].astype("int8")
    t_4 = np.where((g_4 > 0) & (a_4 == 1), 0.90, 1.0)
    e_4 = np.zeros(n_u, dtype="int8")
    r4 = u._check_conditional_rmst_support_and_bounds(
        None, a_4, t_4, e_4, horizon=365.0, seed=0, prespecified_strata=g_4
    )
    assert r4["support_failed"] is True
    assert abs(r4["union_pop_unid_rmst_impact_by_arm"]["arm1"] - 5.84) < 1e-9
    assert r4["failed_leaves"][0]["trigger"] == "union_target_population_impact"
    assert abs(r4["max_supported_horizon_by_arm"]["arm1"] - 328.5) < 1e-6

    # 3. Exact 0.0 query-batch independence on RMST support check & malformed strata rejection
    with pytest.raises(ValueError):
        u._check_conditional_rmst_support_and_bounds(
            g_s1.astype(float)[:, None], a_s1, t_s1, e_s1, horizon=365.0, prespecified_strata=g_s1[:-1]
        )
    with pytest.raises(ValueError):
        u._check_conditional_rmst_support_and_bounds(
            g_s1.astype(float)[:, None], a_s1, t_s1, e_s1, horizon=365.0,
            prespecified_strata=np.array([0.0] * (n_u - 1) + [np.nan]),
        )
    with pytest.raises(ValueError, match="requires prespecified_strata"):
        u._check_conditional_rmst_support_and_bounds(
            g_s1.astype(float)[:, None], a_s1, t_s1, e_s1, horizon=365.0, prespecified_strata_q=g_s1[:16]
        )


def test_v35_astra_0b017be1_a0b2_prespecified_empty_arm_policy_and_strata_validation() -> None:
    """Astra 0b017be1 §1.2 (Check 2 / A0B-2): Literal empirical_zero_arm_detected / observed_empty_arm_present,
    no relative-to-rest Fisher veto on prespecified empty arms (catches n_other=360 & 320), warn_only policy
    with query-level labeling, batch independence, and strict ValueError on malformed strata.
    """
    for n_other in (360, 320):
        n = 430
        g = np.arange(n) < 30
        x = g.astype(float)[:, None]
        a = np.r_[np.ones(30), np.arange(400) < n_other].astype("int8")
        st = FactualStudy(f"a0b2_{n_other}", "continuous", "tabular_only", a, g.astype(float), 16, x, x[:16])
        p = UnifiedCausalPipelineV35(
            n_folds=5, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
        ).fit_predict(st, seed=0, prespecified_strata_ctx=g, prespecified_strata_q=g[:16])
        p.validate(16, "continuous")
        assert p.extra["abstained"] is True, f"Missed Check 2 at n_other={n_other}"
        assert p.extra["abstention_reason"] == "treatment_positivity_violation"
        assert p.extra["observed_support"]["observed_empty_arm_present"] is True
        assert p.extra["observed_support"]["empirical_zero_arm_detected"] is True
        assert p.extra["observed_support"]["positivity_abstention_policy_triggered"] is True
        assert p.extra["n_unsupported_queries"] == 16
        assert p.extra["identification_bounds"]["method"] == "continuous_domain_unknown_to_estimator_withheld"

    # Under warn_only on n_other=360, literal flag stays True and 16/16 queries are explicitly flagged!
    n = 430
    g = np.arange(n) < 30
    x = g.astype(float)[:, None]
    a360 = np.r_[np.ones(30), np.arange(400) < 360].astype("int8")
    st_w = FactualStudy("a0b2_warn", "continuous", "tabular_only", a360, g.astype(float), 16, x, x[:16])
    st_w_q4 = FactualStudy("a0b2_warn", "continuous", "tabular_only", a360, g.astype(float), 4, x, x[:4])
    est = UnifiedCausalPipelineV35(n_folds=5, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False)
    pw = est.fit_predict(
        st_w, seed=0, prespecified_strata_ctx=g, prespecified_strata_q=g[:16], prespecified_empty_arm_policy="warn_only"
    )
    pw4 = est.fit_predict(
        st_w_q4, seed=0, prespecified_strata_ctx=g, prespecified_strata_q=g[:4], prespecified_empty_arm_policy="warn_only"
    )
    assert pw.extra["abstained"] is False
    assert pw.extra["observed_support"]["observed_empty_arm_present"] is True
    assert pw.extra["observed_support"]["empirical_zero_arm_detected"] is True
    assert pw.extra["observed_support"]["positivity_abstention_policy_triggered"] is False
    assert pw.extra["n_unsupported_queries"] == 16 and sum(pw.extra["query_positivity_supported"]) == 0
    assert abs(float(pw.ate) - float(pw4.ate)) < 1e-12  # Exact query-batch independence!

    # Positive imbalanced control (3 controls in G out of 30, 90% background) -> 0 FP!
    a_pos = np.r_[np.arange(30) < 27, np.arange(400) < 360].astype("int8")
    st_pos = FactualStudy("a0b2_pos", "continuous", "tabular_only", a_pos, g.astype(float), 16, x, x[:16])
    pp = est.fit_predict(st_pos, seed=0, prespecified_strata_ctx=g, prespecified_strata_q=g[:16])
    assert pp.extra["abstained"] is False
    assert pp.extra["observed_support"]["observed_empty_arm_present"] is False

    # Lexical zero-arm abstention must ALWAYS set observed_empty_arm_present=True & non-empty observed_empty_arm_strata (#580)
    from oci.swarm_pipeline.schema import PatientHistory, PatientNote

    rng_lx = np.random.default_rng(580)
    n_lx = 300
    x_lx = rng_lx.normal(size=(n_lx + 16, 3))
    has_flag = np.arange(n_lx) < 60
    a_lx = np.where(has_flag, 1, (np.arange(n_lx) % 2)).astype("int8")
    y_lx = (rng_lx.random(n_lx) < 0.5).astype(float)
    hist_ctx_lx = tuple(
        PatientHistory(notes=(PatientNote(-5.0, "clinic", "contraindicated_marker present" if has_flag[i] else "routine assessment stable"),))
        for i in range(n_lx)
    )
    hist_q_lx = tuple(
        PatientHistory(notes=(PatientNote(-5.0, "clinic", "contraindicated_marker present" if i < 8 else "routine assessment stable"),))
        for i in range(16)
    )
    st_lx = FactualStudy(
        "a0b2_lexical_zero", "binary", "multimodal", a_lx, y_lx, 16, x_lx[:n_lx], x_lx[n_lx:],
        histories_ctx=hist_ctx_lx, histories_q=hist_q_lx,
    )
    plx = est.fit_predict(st_lx, seed=0)
    assert plx.extra["abstained"] is True and plx.extra["abstention_reason"] == "treatment_positivity_violation"
    assert plx.extra["observed_support"]["observed_empty_arm_present"] is True
    assert plx.extra["observed_support"]["empirical_zero_arm_detected"] is True
    assert len(plx.extra["observed_support"]["observed_empty_arm_strata"]) >= 1

    # Strict ValueError on malformed prespecified_strata_ctx / prespecified_strata_q / bare str / orphan q (#581)
    for bad_kw in (
        {"prespecified_strata_ctx": g[:-1]},
        {"prespecified_strata_ctx": g[:, None]},
        {"prespecified_strata_ctx": np.array([0.0] * (n - 1) + [np.nan])},
        {"prespecified_strata_ctx": np.array(["a"] * (n - 1) + [None], dtype=object)},
        {"prespecified_strata_ctx": g, "prespecified_strata_q": g[:15]},
        {"prespecified_strata_q": g[:16]},
        {"structural_exclusion_strata": [True]},
        {"prespecified_strata_ctx": np.where(g, "groupA", "other"), "structural_exclusion_strata": "groupA"},
        {"prespecified_empty_arm_policy": "invalid"},
    ):
        with pytest.raises(ValueError):
            est.fit_predict(st_w, seed=0, **bad_kw)


def test_v35_astra_0b017be1_a0b3_a0b4_a0b6_explicit_zero_weights_merge_checks_and_sealed_driver(tmp_path) -> None:
    """Astra 0b017be1 §3.3, §5.2, §5.3 (Checks 5, 11 / A0B-3, A0B-4, A0B-6):
    1. Explicit 0.0 simplex weights preserved in eligible stacks (ineligible RMST arm stacks remain {}).
    2. All 3 Check 11 merge_parts bypasses closed (contradictory scores, nonstandard config, 1-row subset).
    3. Reusable scripts/swarm/run_sealed_eval.py enforces retired-suite refusal, .npz digest round-trip,
       explicit denominators, dispersion/slope, and unconditional MIL weight medians.
    """
    import json
    from copy import deepcopy
    from pathlib import Path
    import scripts.swarm.eval_multimodal_mil_baseline as ev
    import scripts.swarm.run_sealed_eval as rse

    # 1. Explicit 0.0 weights preserved in eligible stacks; RMST arm stacks stay empty {}
    rng = np.random.default_rng(707)
    Xb = rng.normal(size=(120, 4))
    Ab = (rng.random(104) < 0.5).astype("int8")
    Yb = (rng.random(104) < 0.5).astype(float)
    stb = FactualStudy("a0b3_bin", "binary", "tabular_only", Ab, Yb, 16, Xb[:104], Xb[104:])
    pb = UnifiedCausalPipelineV35(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False).fit_predict(stb, seed=0)
    assert len(pb.extra["prop_weights"]) >= 7
    assert len(pb.extra["outcome_arm0_weights"]) >= 10
    assert len(pb.extra["outcome_arm1_weights"]) >= 10
    assert len(pb.extra["cate_weights"]) >= 10
    assert abs(sum(pb.extra["prop_weights"].values()) - 1.0) < 1e-6

    st_r = FactualStudy(
        "a0b3_rmst", "rmst", "tabular_only", Ab, np.full(104, 365.0), 16, Xb[:104], Xb[104:],
        event_time_ctx=np.where(Yb > 0.5, 200.0, 365.0), event_indicator_ctx=(Yb > 0.5).astype("int8"), rmst_horizon=365.0,
    )
    pr = UnifiedCausalPipelineV35(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False).fit_predict(st_r, seed=0)
    assert pr.extra["outcome_arm0_weights"] == {} and pr.extra["outcome_arm1_weights"] == {}

    # 2. Astra Check 11 verbatim on committed adv_r4_dev fixture
    r4_path = Path("docs/swarm/results_adv_r4_dev_50e64ae2.json")
    d = json.loads(r4_path.read_text(encoding="utf-8"))
    base_part = {
        "plan_version": d["plan_version"],
        "code_provenance": d["run_provenance"],
        "records": d["records"],
        "suite": "adv_r4_dev",
        "n_draws": 2,
        "mil_inner_folds": 3,
    }
    pf = tmp_path / "p11.json"
    zf = tmp_path / "z11.json"
    pf.write_text(json.dumps(base_part), encoding="utf-8")
    ev.merge_parts([pf], zf)
    z_ok = json.loads(zf.read_text(encoding="utf-8"))
    assert z_ok["status"] == "complete" and z_ok["roster_complete"] is True and z_ok["full_suite_roster_verified"] is True

    # Contradictory scores (ate_true_pop=4 on binary, pehe=-3, selected_alpha=-6, flipped ate_cov_pop)
    p_bad_scores = deepcopy(base_part)
    a0 = p_bad_scores["records"][0]
    a0.update(ate_cov_pop=1 - a0["ate_cov_pop"], pehe=-3, ate_true_pop=4, selected_alpha=-6)
    pf.write_text(json.dumps(p_bad_scores), encoding="utf-8")
    with pytest.raises(ValueError):
        ev.merge_parts([pf], zf)

    # All 4 synthetic null-deletion bypasses must be rejected (#580 + #581)
    for drop_k in ("ate_true_pop", "pehe", "ate_cov_pop", "selected_alpha"):
        p_null = deepcopy(base_part)
        p_null["records"][0][drop_k] = None
        pf.write_text(json.dumps(p_null), encoding="utf-8")
        with pytest.raises(ValueError):
            ev.merge_parts([pf], zf)

    # Nonstandard config (n_folds=2, use_neural_numeric=False)
    p_bad_cfg = deepcopy(base_part)
    p_bad_cfg["records"][0]["estimator_config"].update(n_folds=2, use_neural_numeric=False)
    pf.write_text(json.dumps(p_bad_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="method_config_mismatch"):
        ev.merge_parts([pf], zf)

    # 1-row subset via explicit expected_keys -> labeled custom_subset, roster_complete=False (NEVER complete!)
    p_one = deepcopy(base_part)
    p_one["records"] = p_one["records"][:1]
    a1 = p_one["records"][0]
    pf.write_text(json.dumps(p_one), encoding="utf-8")
    ev.merge_parts([pf], zf, expected_keys=[(a1["study_id"], a1["method"], a1["seed"], a1["suite"])])
    z_sub = json.loads(zf.read_text(encoding="utf-8"))
    assert z_sub["status"] == "custom_subset"
    assert z_sub["roster_complete"] is False and z_sub["full_suite_roster_verified"] is False
    assert z_sub["custom_subset_verified"] is True and z_sub["n_canonical_suite_expected"] == 22

    # 3. Reusable run_sealed_eval.py: retired-suite refusal, .npz digest round-trip, explicit denominators
    with pytest.raises(RuntimeError, match="permanently retired"):
        rse.run_laws_shard("adv_r1_sealed", [])
    art = rse.save_prediction_artifact(pb, tmp_path / "preds", suite="unit", study_id="a0b3_bin", method="v35_default", seed=0)
    assert rse.verify_prediction_artifact(tmp_path / "preds" / art["file"], art["prediction_sha256"]) is True
    sealed = json.loads(Path("docs/swarm/results_final_sealed_eval_5ba62876.json").read_text(encoding="utf-8"))
    rsum = rse.summarize_by_hte_power_regime(sealed["records"])
    assert rsum["underpowered_hte"]["v35_default"]["ite_r_n_defined"] == 2
    assert rsum["underpowered_hte"]["v35_default"]["ite_r_n_released"] == 12
    assert rsum["adequately_powered_hte"]["v35_default"]["cate_dispersion_below_half_count"] == 13
    assert rsum["adequately_powered_hte"]["v35_mil_t1_sl_m3"]["mil_arm_w_median_unconditional"] == 0.0
    assert rsum["adequately_powered_hte"]["v35_default"]["mil_prop_w_n_eligible"] == 0
    assert rsum["adequately_powered_hte"]["v35_default"]["mil_prop_w_median_unconditional"] is None

    # merge_sealed_shards rejects mismatched git_head, duplicate keys, AND pehe=-3.0 (#581 Attack 5A)
    sh1 = tmp_path / "sh1.json"
    sh2 = tmp_path / "sh2.json"
    out_sh = tmp_path / "merged_sh.json"
    r_valid0 = deepcopy(d["records"][0])
    r_valid1 = deepcopy(d["records"][1])
    sh1.write_text(json.dumps({"suite": "adv_r4_dev", "code_provenance": d["run_provenance"], "records": [r_valid0]}))
    bad_prov = deepcopy(d["run_provenance"])
    bad_prov["git_head"] = "0" * 40
    sh2.write_text(json.dumps({"suite": "adv_r4_dev", "code_provenance": bad_prov, "records": [dict(r_valid1, code_provenance=bad_prov)]}))
    with pytest.raises(ValueError, match="mixed or missing code_provenance"):
        rse.merge_sealed_shards([sh1, sh2], out_sh)
    sh2.write_text(json.dumps({"suite": "adv_r4_dev", "code_provenance": d["run_provenance"], "records": [r_valid0]}))
    with pytest.raises(ValueError, match="Duplicate"):
        rse.merge_sealed_shards([sh1, sh2], out_sh)
    sh2.write_text(json.dumps({"suite": "adv_r4_dev", "code_provenance": d["run_provenance"], "records": [dict(r_valid1, pehe=-3.0)]}))
    with pytest.raises(ValueError, match="invalid record payload"):
        rse.merge_sealed_shards([sh1, sh2], out_sh)


def test_v35_round3_target1b_riesz_invariances_c2_and_inner_isolation() -> None:
    """Round 3 Target 1B: C^2 Tan gradient check, swap symmetry, small-n fallback, Y-invariance & G-1 isolation."""
    from oci.swarm_pipeline import round3_components as r3c
    from oci.swarm_pipeline.unified_v3 import _marginal_relevance_scores, _solve_simplex_slsqp

    # 1. Exact C^2 continuation analytical vs numerical gradient across u_max boundary
    u_max = float(np.log(49.0))
    for u_val in (-15.0, -1.0, 0.0, u_max - 1e-4, u_max, u_max + 1e-4, u_max + 2.0, 20.0):
        eps = 1e-6
        u = np.array([u_val], dtype=np.float64)
        _, d0 = r3c._tan_c2_exp_and_deriv(u, u_max)
        vp, _ = r3c._tan_c2_exp_and_deriv(u + eps, u_max)
        vm, _ = r3c._tan_c2_exp_and_deriv(u - eps, u_max)
        fd = float((vp[0] - vm[0]) / (2.0 * eps))
        assert abs(float(d0[0]) - fd) / max(abs(float(d0[0])), 1.0) < 1e-6

    # 2. Small-n anchor fallback (n < 40 -> pure riesz_sl_inv)
    rng = np.random.default_rng(311)
    Xs = rng.normal(size=(30, 4))
    As = (rng.random(30) < 0.5).astype(np.float64)
    es = np.clip(expit(0.5 * Xs[:, 0]), 0.05, 0.95)
    f_s = np.arange(30) % 3
    a_va_s, _, w_s, _ = r3c.fit_calibrated_riesz_sl_arm(
        Xs, Xs[:6], es, es[:6], As, f_s, eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp, marg_scores_fn=_marginal_relevance_scores,
    )
    assert w_s["riesz_sl_inv"] == 1.0 and np.all(np.isfinite(a_va_s))

    # 3. Exact A <-> 1-A mirror symmetry + G-1 inner-fold isolation via e_arm_mj_by_fold
    Xtr = rng.normal(size=(150, 6))
    Xva = rng.normal(size=(30, 6))
    e_tr = np.clip(expit(0.8 * Xtr[:, 0] - 0.4 * Xtr[:, 1]), 0.05, 0.95)
    e_va = np.clip(expit(0.8 * Xva[:, 0] - 0.4 * Xva[:, 1]), 0.05, 0.95)
    A_tr = (rng.random(150) < e_tr).astype(np.float64)
    in_f = np.arange(150) % 3
    e_mj_1 = {m: (np.where(in_f != m)[0], e_tr[in_f != m]) for m in (0, 1, 2)}
    e_mj_0 = {m: (np.where(in_f != m)[0], 1.0 - e_tr[in_f != m]) for m in (0, 1, 2)}

    al1_a, _, w1_a, ess1_a = r3c.fit_calibrated_riesz_sl_arm(
        Xtr, Xva, e_tr, e_va, A_tr, in_f, eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp, marg_scores_fn=_marginal_relevance_scores,
        e_arm_mj_by_fold=e_mj_1,
    )
    al0_b, _, w0_b, ess0_b = r3c.fit_calibrated_riesz_sl_arm(
        Xtr, Xva, 1.0 - (1.0 - e_tr), 1.0 - (1.0 - e_va), 1.0 - (1.0 - A_tr), in_f, eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp, marg_scores_fn=_marginal_relevance_scores,
        e_arm_mj_by_fold={m: (idx, 1.0 - arr) for m, (idx, arr) in e_mj_0.items()},
    )
    assert float(np.max(np.abs(al1_a - al0_b))) < 1e-10
    assert abs(ess1_a - ess0_b) < 1e-10
    for k_w in w1_a:
        assert abs(w1_a[k_w] - w0_b[k_w]) < 1e-10

    # 4. Exact 0.0 Y -> aY + b and Y -> Y + cA invariance of Riesz weights in full V3.5 pipeline
    Xall = rng.normal(size=(160, 5))
    A_c = (rng.random(140) < expit(0.7 * Xall[:140, 0])).astype("int8")
    Y_c = 1.5 * Xall[:140, 0] - 0.8 * Xall[:140, 1] + rng.normal(scale=0.5, size=140)
    est = UnifiedCausalPipelineV35(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False)
    p0 = est.fit_predict(FactualStudy("r3_y0", "continuous", "tabular_only", A_c, Y_c, 20, Xall[:140], Xall[140:]), seed=0)
    p_aff = est.fit_predict(
        FactualStudy("r3_yaff", "continuous", "tabular_only", A_c, 3.5 * Y_c - 7.0, 20, Xall[:140], Xall[140:]), seed=0
    )
    p_sh = est.fit_predict(
        FactualStudy("r3_ysh", "continuous", "tabular_only", A_c, Y_c + 2.25 * A_c, 20, Xall[:140], Xall[140:]), seed=0
    )
    for k_w in p0.extra["riesz_weights_arm1"]:
        assert abs(p0.extra["riesz_weights_arm1"][k_w] - p_aff.extra["riesz_weights_arm1"][k_w]) < 1e-12
        assert abs(p0.extra["riesz_weights_arm1"][k_w] - p_sh.extra["riesz_weights_arm1"][k_w]) < 1e-12
        assert abs(p0.extra["riesz_weights_arm0"][k_w] - p_aff.extra["riesz_weights_arm0"][k_w]) < 1e-12
        assert abs(p0.extra["riesz_weights_arm0"][k_w] - p_sh.extra["riesz_weights_arm0"][k_w]) < 1e-12


def test_v35_round3_mkl_tensor_and_sentence_set_safety() -> None:
    """Round 3 Target 1: Sentence-Set RBF & MKL-Tensor partial-note safety, burst/order/query-batch invariance."""
    from oci.swarm_pipeline import round3_components as r3c

    rng = np.random.default_rng(313)
    n_c, n_q = 64, 16
    emb = FrozenClinicalNoteEmbedder(
        model_name_or_path="toy", encode_fn=_toy_note_encoder, encode_fn_id="toy_r3_mkl", use_global_cache=False
    )

    def _mk_hist(i: int, *, reverse_notes: bool = False, dup_burst: bool = False) -> PatientHistory:
        if i % 4 == 0:
            return PatientHistory(notes=())  # 25% missing notes!
        n1 = PatientNote(-20.0, "clinic", "routine follow up.")
        n2 = PatientNote(-5.0, "clinic", "frail status noted." if (i % 2 == 0) else "renal labs stable.")
        notes = [n1, n2]
        if dup_burst:
            notes = [n1, n1, n1, n2, n2]
        if reverse_notes:
            notes = list(reversed(notes))
        return PatientHistory(notes=tuple(notes))

    Xm = rng.normal(size=(n_c + n_q, 4))
    A = (rng.random(n_c) < 0.5).astype("int8")
    Y = rng.normal(size=n_c)
    h_c = tuple(_mk_hist(i) for i in range(n_c))
    h_q = tuple(_mk_hist(i + 100) for i in range(n_q))
    h_c_rev = tuple(_mk_hist(i, reverse_notes=True, dup_burst=True) for i in range(n_c))
    h_q_rev = tuple(_mk_hist(i + 100, reverse_notes=True, dup_burst=True) for i in range(n_q))

    st1 = FactualStudy("r3_s1", "continuous", "multimodal", A, Y, n_q, Xm[:n_c], Xm[n_c:], histories_ctx=h_c, histories_q=h_q)
    st2 = FactualStudy("r3_s2", "continuous", "multimodal", A, Y, n_q, Xm[:n_c], Xm[n_c:], histories_ctx=h_c_rev, histories_q=h_q_rev)
    st_single = FactualStudy("r3_sq", "continuous", "multimodal", A, Y, 1, Xm[:n_c], Xm[n_c : n_c + 1], histories_ctx=h_c, histories_q=h_q[:1])

    c1 = r3c.prepare_sentence_set_cache(st1, emb)
    c2 = r3c.prepare_sentence_set_cache(st2, emb)
    cs = r3c.prepare_sentence_set_cache(st_single, emb)
    assert c1.active and c1.ctx is not None and c1.q is not None

    # Exact note-order & exact-duplicate-sentence burst invariance + partial-note 0.0 safety
    t1_tr, [t1_q], _ = r3c.fit_transform_sentence_set_blocks(c1.ctx, [c1.q], max_rank_all=12, max_rank_novel=0)
    t2_tr, [t2_q], _ = r3c.fit_transform_sentence_set_blocks(c2.ctx, [c2.q], max_rank_all=12, max_rank_novel=0)
    ts_tr, [ts_q], _ = r3c.fit_transform_sentence_set_blocks(cs.ctx, [cs.q], max_rank_all=12, max_rank_novel=0)
    assert np.all(np.isfinite(t1_tr)) and np.all(np.isfinite(t1_q))
    assert float(np.max(np.abs(t1_tr[0::4]))) < 1e-12  # No-note patients map cleanly to 0.0
    assert float(np.max(np.abs(t1_tr - t2_tr))) < 1e-12
    assert float(np.max(np.abs(t1_q - t2_q))) < 1e-12
    assert float(np.max(np.abs(t1_q[:1] - ts_q))) < 1e-12  # Exact query-batch independence

    # MKL-Tensor exact query-batch & burst/order invariance
    kb1_tr, [kb1_q], _, ord1 = r3c.build_mkl_tensor_feature_dicts({"manual": Xm[:n_c]}, [{"manual": Xm[n_c:]}], c1.ctx, [c1.q])
    kb2_tr, [kb2_q], _, ord2 = r3c.build_mkl_tensor_feature_dicts({"manual": Xm[:n_c]}, [{"manual": Xm[n_c:]}], c2.ctx, [c2.q])
    kbs_tr, [kbs_q], _, _ = r3c.build_mkl_tensor_feature_dicts({"manual": Xm[:n_c]}, [{"manual": Xm[n_c : n_c + 1]}], cs.ctx, [cs.q])
    assert ord1 == ord2 and "mkl_tset_all" in kb1_tr and "mkl_manual_x_tall" in kb1_tr
    for bk in ord1:
        assert float(np.max(np.abs(kb1_tr[bk] - kb2_tr[bk]))) < 1e-12
        assert float(np.max(np.abs(kb1_q[bk] - kb2_q[bk]))) < 1e-12
        assert float(np.max(np.abs(kb1_q[bk][:1] - kbs_q[bk]))) < 1e-12


def test_v35_round3_target2_weibull4_lrt_gate_and_oof_censor_support() -> None:
    """Round 3 Target 2: Weibull-4.0 0% FP smooth stress, paraphrased OOL wall detection, D22-3 MIL parity & swap."""
    from oci.swarm_pipeline import round3_components as r3c
    from oci.swarm_pipeline.unified_v3 import _compute_manski_rmst_bounds_stratum, _compute_sharp_rmst_bounds

    _sharp_cb = lambda tt, ee, hh: _compute_sharp_rmst_bounds(tt, ee, horizon=hh)
    _manski_cb = lambda tt, ee, hh: _compute_manski_rmst_bounds_stratum(tt, ee, horizon=hh)

    # 1. Smooth Weibull k in {3.4, 4.0}, G(H-)=0.10, S(H) in {0.25, 0.70} -> 0% FP across 20 seeds!
    H = 365.0
    for k_w in (3.4, 4.0):
        lam_c = float(-np.log(0.10))
        for s_h in (0.25, 0.70):
            lam_t = float(-np.log(s_h))
            for sd in range(20):
                rng = np.random.default_rng(8000 + int(k_w * 100) + int(s_h * 100) + sd)
                n_sub, n_rest = 80, 320
                t_ev = (-np.log(np.clip(rng.random(n_sub + n_rest), 1e-12, 1.0)) / lam_t) ** (1.0 / 1.5)
                c_sub = (-np.log(np.clip(rng.random(n_sub), 1e-12, 1.0)) / lam_c) ** (1.0 / k_w)
                c_rest = (-np.log(np.clip(rng.random(n_rest), 1e-12, 1.0)) / 0.25) ** (1.0 / 1.5)
                c_all = np.concatenate([c_sub, c_rest])
                t_obs = np.minimum(np.minimum(t_ev, c_all), 1.0)
                ev = ((t_ev <= c_all) & (t_ev < 1.0)).astype(np.int8)
                res = r3c.eval_g3_weibull4_wall_gate(
                    t_obs[:n_sub], ev[:n_sub], t_obs[n_sub:], ev[n_sub:],
                    pop_weight=0.20, horizon=H, m_tot=144,
                    compute_sharp_fn=_sharp_cb,
                    compute_manski_fn=_manski_cb,
                )
                assert res["hit"] is False, f"False positive on smooth Weibull k={k_w}, S(H)={s_h}, seed={sd}: {res}"

    # 2. Hard administrative wall at 0.70*H with 1 leaked uncensored row -> hit=True AND honest t_supported_eff < H!
    rng_w = np.random.default_rng(919)
    n_sub, n_rest = 55, 295
    t_ev_s = rng_w.exponential(scale=2.2, size=n_sub)
    c_wall_s = np.clip(rng_w.normal(0.68, 0.015, size=n_sub), 0.62, 0.70)
    t_sub = np.minimum(t_ev_s, c_wall_s)
    ev_sub = (t_ev_s < c_wall_s).astype(np.int8)
    t_sub[0] = 1.0  # 1 leaked uncensored row reaching H
    ev_sub[0] = 0
    t_rest = np.where(rng_w.random(n_rest) < 0.75, 1.0, rng_w.uniform(0.2, 0.98, size=n_rest))
    ev_rest = np.where(t_rest >= 1.0 - 1e-12, 0, (rng_w.random(n_rest) < 0.6).astype(np.int8)).astype(np.int8)
    res_wall = r3c.eval_g3_weibull4_wall_gate(
        t_sub, ev_sub, t_rest, ev_rest,
        pop_weight=0.15, horizon=H, m_tot=144,
        compute_sharp_fn=_sharp_cb,
        compute_manski_fn=_manski_cb,
    )
    assert res_wall["hit"] is True and float(res_wall["t_supported_eff"]) < 0.85 * H

    # 3. End-to-end OOL text-only RMST wall trap: detected, rmst_swap symmetric, query-batch invariant & D22-3 MIL parity!
    n_c, n_q = 260, 24
    Xm = rng_w.normal(size=(n_c + n_q, 4))
    A = (rng_w.random(n_c) < 0.5).astype("int8")
    in_trap = np.zeros(n_c, dtype=bool)
    in_trap[:64] = True  # ~25% trap subgroup identifiable ONLY from text ("frail" vs "routine")!
    h_c = tuple(
        PatientHistory(notes=(PatientNote(-5.0, "clinic", "frail status noted." if in_trap[i] else "routine follow up."),))
        for i in range(n_c)
    )
    h_q = tuple(
        PatientHistory(notes=(PatientNote(-5.0, "clinic", "frail status noted." if (i < 6) else "routine follow up."),))
        for i in range(n_q)
    )
    t_ev = np.where((A == 1) & in_trap, rng_w.uniform(225.0, 250.0, size=n_c), np.where(rng_w.random(n_c) < 0.75, H, rng_w.uniform(80.0, 355.0, size=n_c)))
    ev_i = np.where((A == 1) & in_trap, np.int8(0), np.where(t_ev >= H - 1e-9, np.int8(0), np.int8(1))).astype("int8")
    st_trap = FactualStudy(
        "r3_ool_rmst", "rmst", "multimodal", A, np.minimum(t_ev, H), n_q, Xm[:n_c], Xm[n_c:],
        event_time_ctx=t_ev, event_indicator_ctx=ev_i, rmst_horizon=H, histories_ctx=h_c, histories_q=h_q,
    )
    st_swap = FactualStudy(
        "r3_ool_rmst_sw", "rmst", "multimodal", (1 - A).astype("int8"), np.minimum(t_ev, H), n_q, Xm[:n_c], Xm[n_c:],
        event_time_ctx=t_ev, event_indicator_ctx=ev_i, rmst_horizon=H, histories_ctx=h_c, histories_q=h_q,
    )
    st_q1 = FactualStudy(
        "r3_ool_rmst_q1", "rmst", "multimodal", A, np.minimum(t_ev, H), 1, Xm[:n_c], Xm[n_c : n_c + 1],
        event_time_ctx=t_ev, event_indicator_ctx=ev_i, rmst_horizon=H, histories_ctx=h_c, histories_q=h_q[:1],
    )
    emb = FrozenClinicalNoteEmbedder(
        model_name_or_path="toy", encode_fn=_toy_note_encoder, encode_fn_id="toy_r3_rmst", use_global_cache=False
    )
    est_def = UnifiedCausalPipelineV35(
        n_folds=3, n_fold_jobs=1, use_neural_text=True, note_embedder=emb, use_neural_numeric=False, use_neural_mil=False
    )
    est_mil = UnifiedCausalPipelineV35(
        n_folds=3, n_fold_jobs=1, use_neural_text=True, note_embedder=emb, use_neural_numeric=False, use_neural_mil=True,
        mil_encode_fn=_toy_note_encoder,
    )
    p_def = est_def.fit_predict(st_trap, seed=0)
    p_sw = est_def.fit_predict(st_swap, seed=0)
    p_q1 = est_def.fit_predict(st_q1, seed=0)
    p_mil = est_mil.fit_predict(st_trap, seed=0)
    assert p_def.extra.get("abstained") is True and p_def.extra.get("abstention_reason") == "insufficient_conditional_followup_support"
    assert p_sw.extra.get("abstained") is True and p_q1.extra.get("abstained") is True and p_mil.extra.get("abstained") is True  # Swap + QB + D22-3 MIL parity!
    assert p_def.extra["rmst_support_lrt_diag"]["active"] is True
    assert p_def.extra["rmst_support_lrt_diag"]["n_hits"] >= 1


def test_v35_round3_positivity_oof_quantile_tail_and_readonly_query_flag() -> None:
    """Round 3 positivity OOF quantile check (#621/#633): catches zero-arm tail, flags query read-only, 0% FP smooth."""
    rng = np.random.default_rng(621)
    n_c, n_q = 800, 60
    # 1. Continuous extreme tail with zero controls in top 25% of linear score (non-discrete -> triggers oof_prop_quantile_hi!)
    X = rng.normal(size=(n_c + n_q, 4))
    lin = 2.0 * X[:n_c, 0] + 1.5 * X[:n_c, 1]
    thr = float(np.quantile(lin, 0.75))
    p_true = np.where(lin >= thr, 1.0, np.clip(expit(0.5 * lin - 0.5), 0.15, 0.75))
    A = (rng.random(n_c) < p_true).astype("int8")
    Y = X[:n_c, 0] + rng.normal(scale=0.5, size=n_c)
    est = UnifiedCausalPipelineV35(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False)
    st = FactualStudy("r3_pos_trap", "continuous", "tabular_only", A, Y, n_q, X[:n_c], X[n_c:])
    st_q1 = FactualStudy("r3_pos_trap_q1", "continuous", "tabular_only", A, Y, 1, X[:n_c], X[n_c : n_c + 1])
    p = est.fit_predict(st, seed=0)
    p_q1 = est.fit_predict(st_q1, seed=0)
    assert p.extra.get("abstained") is True and p.extra.get("abstention_reason") == "treatment_positivity_violation"
    assert p_q1.extra.get("abstained") == p.extra.get("abstained")  # Exact query-batch invariance of context abstention!
    assert p.extra["n_unsupported_queries"] > 0  # Read-only query flag populated (#633 #4)

    # 2. Identifiable smooth weak overlap (e in [0.12, 0.88] with genuine both-arm draws) -> 0% FP!
    p_sm = np.clip(expit(1.0 * X[:260, 0]), 0.12, 0.88)
    A_sm = (rng.random(260) < p_sm).astype("int8")
    st_sm = FactualStudy("r3_pos_ctrl", "continuous", "tabular_only", A_sm, Y[:260], n_q, X[:260], X[n_c:])
    p_sm_res = est.fit_predict(st_sm, seed=0)
    assert p_sm_res.extra.get("abstained") is False


def test_v35_round3_r5_sealed_driver_guards_and_frozen_text_controls() -> None:
    """Check permanent retirement through R6, frozen text controls and R5 provenance."""
    import json
    import scripts.swarm.eval_multimodal_mil_baseline as ev
    import scripts.swarm.run_sealed_eval as rse
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r5_dgps import (
        compute_r5_sealed_eval_manifest,
        get_adversarial_healthcare_r5_dev_laws,
    )

    assert rse.ACTIVE_FRESH_SEALED_SUITES == frozenset()
    for retired in (
        "adv_r1_sealed",
        "adv_r2_sealed",
        "adv_power_sealed",
        "adv_r3_sealed",
        "adv_r4_sealed",
        "adv_r5_sealed",
        "adv_r6_sealed",
    ):
        assert retired in rse.RETIRED_CONSUMED_SEALED_SUITES
        with pytest.raises(RuntimeError, match="permanently retired"):
            rse.run_laws_shard(retired, [])

    prov = ev.capture_code_provenance()
    assert prov["benchmark_manifests"]["r5_manifest_sha256"] == compute_r5_sealed_eval_manifest().get("manifest_sha256")

    # Smoke-test _evaluate_frozen_text_controls_for_study on R5 dev draw (strictly split="dev" ONLY!)
    law0 = get_adversarial_healthcare_r5_dev_laws()[0]
    study0, truth0 = law0.sample_draw(0)
    ctrl = rse._evaluate_frozen_text_controls_for_study(study0, truth0, law_id=law0.law_id, draw_idx=0)
    assert "content_free_text_controls" in ctrl and "tokenizer_surface_controls" in ctrl
    assert "combined_all_surface" in ctrl["content_free_text_controls"]["families"]
    assert "word_len_and_subtoken_pieces" in ctrl["tokenizer_surface_controls"]["families"]
    # Strict RFC-8259 JSON (no NaN/Inf)
    json.dumps(ctrl, allow_nan=False)


def test_v35_astra60_a60_1_prespecified_rmst_small_cells_and_early_deaths() -> None:
    """Astra 6012fbcd A60-1 (Checks 6 & 7 + early deaths): zero <6 dropout, honest horizon, zero FP on identified."""
    from oci.swarm_pipeline.unified_v3 import _check_conditional_rmst_support_and_bounds

    H = 365.0
    # 1. Astra Check 6 verbatim: n_t in {0, 1, 5, 6} treated in 40% stratum G censored at 0.55*H (200.75d)
    for n_t in (0, 1, 5, 6):
        n_g, n_other = 160, 240
        n = n_g + n_other
        A = np.zeros(n, dtype=np.int8)
        A[:n_t] = 1
        A[n_g : n_g + n_other // 2] = 1
        T = np.full(n, 1.0, dtype=np.float64)
        E = np.zeros(n, dtype=np.int8)
        T[:n_t] = 0.55
        ps_ctx = np.array(["G"] * n_g + ["R"] * n_other, dtype=object)
        ps_q = np.array(["G"] * 16 + ["R"] * 24, dtype=object)
        diag = _check_conditional_rmst_support_and_bounds(
            np.zeros((n, 2), dtype=np.float64),
            A, T, E,
            horizon=H,
            Z_q=np.zeros((40, 2), dtype=np.float64),
            prespecified_strata=ps_ctx,
            prespecified_strata_q=ps_q,
        )
        assert diag["conditional_failed"] is True, f"Check 6 failed for n_t={n_t}: {diag}"
        assert int(np.sum(diag["followup_unsupported_query_mask"])) == 16
        assert bool(diag["unassessed_small_cell_warning"]) is (n_t < 6)
        if n_t == 0:
            assert float(diag["max_supported_horizon_by_arm"]["arm1"]) == 0.0
        else:
            assert float(diag["max_supported_horizon_by_arm"]["arm1"]) <= 0.56 * H

        # Exact swap & query-batch invariance on n_t = 5
        if n_t == 5:
            diag_sw = _check_conditional_rmst_support_and_bounds(
                np.zeros((n, 2), dtype=np.float64),
                (1 - A).astype(np.int8), T, E,
                horizon=H,
                Z_q=np.zeros((40, 2), dtype=np.float64),
                prespecified_strata=ps_ctx,
                prespecified_strata_q=ps_q,
            )
            diag_q1 = _check_conditional_rmst_support_and_bounds(
                np.zeros((n, 2), dtype=np.float64),
                A, T, E,
                horizon=H,
                Z_q=np.zeros((1, 2), dtype=np.float64),
                prespecified_strata=ps_ctx,
                prespecified_strata_q=ps_q[:1],
            )
            assert diag_sw["conditional_failed"] is True
            assert abs(float(diag_sw["max_supported_horizon_by_arm"]["arm0"]) - float(diag["max_supported_horizon_by_arm"]["arm1"])) < 1e-12
            assert diag_q1["conditional_failed"] is True
            assert bool(diag_q1["followup_unsupported_query_mask"][0]) is True

    # 2. Astra Check 7 verbatim: 40 balanced strata of 5 vs 6 treated censored at 0.55*H -> disjoint union catches both!
    for size in (5, 6):
        n_s = 40
        n = n_s * (2 * size)
        ps_c = np.repeat([f"S{k}" for k in range(n_s)], 2 * size).astype(object)
        A7 = np.tile(np.concatenate([np.ones(size, dtype=np.int8), np.zeros(size, dtype=np.int8)]), n_s)
        T7 = np.where(A7 == 1, 0.55, 1.0)
        E7 = np.zeros(n, dtype=np.int8)
        ps_q7 = np.array([f"S{k}" for k in range(10)], dtype=object)
        diag7 = _check_conditional_rmst_support_and_bounds(
            np.zeros((n, 2), dtype=np.float64),
            A7, T7, E7,
            horizon=H,
            Z_q=np.zeros((10, 2), dtype=np.float64),
            prespecified_strata=ps_c,
            prespecified_strata_q=ps_q7,
        )
        assert diag7["conditional_failed"] is True
        assert int(np.sum(diag7["followup_unsupported_query_mask"])) == 10
        assert bool(diag7["unassessed_small_cell_warning"]) is (size < 6)
        assert float(diag7["max_supported_horizon_by_arm"]["arm1"]) <= 0.56 * H

    # 3. Heavy early deaths (16 deaths + 4 censored at 0.55*H, n_ef=4 < 6) -> caught!
    n_g, n_other = 160, 240
    n = n_g + n_other
    A_ed = np.zeros(n, dtype=np.int8)
    A_ed[:20] = 1
    A_ed[n_g : n_g + n_other // 2] = 1
    T_ed = np.full(n, 1.0, dtype=np.float64)
    E_ed = np.zeros(n, dtype=np.int8)
    T_ed[:16] = 50.0 / H
    E_ed[:16] = 1
    T_ed[16:20] = 0.55
    diag_ed = _check_conditional_rmst_support_and_bounds(
        np.zeros((n, 2), dtype=np.float64),
        A_ed, T_ed, E_ed,
        horizon=H,
        Z_q=np.zeros((40, 2), dtype=np.float64),
        prespecified_strata=np.array(["G"] * n_g + ["R"] * n_other, dtype=object),
        prespecified_strata_q=np.array(["G"] * 16 + ["R"] * 24, dtype=object),
    )
    assert diag_ed["conditional_failed"] is True and diag_ed["unassessed_small_cell_warning"] is True

    # 4. Positive controls:
    #    (a) complete_mortality_identified (0 censored) -> 0% FP
    #    (b) lethal-cancer complete mortality with early dropouts (4 cens at 0.55H + 16 deaths at 0.95H,
    #        S_KM(0.95H)=0, km_tail_w=0.0, G_KM(H-)=0.80 -> 100% KM-RMST identified!) -> 0% FP (#669)
    #    (c) small cell reaching H -> warn only, 0% FP!
    T_cm = T_ed.copy()
    E_cm = E_ed.copy()
    T_cm[:20] = 50.0 / H
    E_cm[:20] = 1
    diag_cm = _check_conditional_rmst_support_and_bounds(
        np.zeros((n, 2), dtype=np.float64),
        A_ed, T_cm, E_cm,
        horizon=H,
        Z_q=np.zeros((40, 2), dtype=np.float64),
        prespecified_strata=np.array(["G"] * n_g + ["R"] * n_other, dtype=object),
        prespecified_strata_q=np.array(["G"] * 16 + ["R"] * 24, dtype=object),
    )
    assert diag_cm["conditional_failed"] is False

    T_lc = np.full(n, 1.0, dtype=np.float64)
    E_lc = np.zeros(n, dtype=np.int8)
    T_lc[:4] = 0.55  # 4 early dropouts
    E_lc[:4] = 0
    T_lc[4:20] = 0.95  # All 16 remaining at-risk subjects die before H -> S_KM(0.95H) == 0!
    E_lc[4:20] = 1
    diag_lc = _check_conditional_rmst_support_and_bounds(
        np.zeros((n, 2), dtype=np.float64),
        A_ed, T_lc, E_lc,
        horizon=H,
        Z_q=np.zeros((40, 2), dtype=np.float64),
        prespecified_strata=np.array(["G"] * n_g + ["R"] * n_other, dtype=object),
        prespecified_strata_q=np.array(["G"] * 16 + ["R"] * 24, dtype=object),
    )
    assert diag_lc["conditional_failed"] is False and diag_lc["unassessed_small_cell_warning"] is True

    A_sc = np.zeros(n, dtype=np.int8)
    A_sc[:4] = 1
    A_sc[n_g : n_g + n_other // 2] = 1
    diag_sc = _check_conditional_rmst_support_and_bounds(
        np.zeros((n, 2), dtype=np.float64),
        A_sc, np.full(n, 1.0, dtype=np.float64), np.zeros(n, dtype=np.int8),
        horizon=H,
        Z_q=np.zeros((40, 2), dtype=np.float64),
        prespecified_strata=np.array(["G"] * n_g + ["R"] * n_other, dtype=object),
        prespecified_strata_q=np.array(["G"] * 16 + ["R"] * 24, dtype=object),
    )
    assert diag_sc["conditional_failed"] is False and diag_sc["unassessed_small_cell_warning"] is True


def test_v35_astra60_a60_2_riesz_inner_fold_isolation_verbatim() -> None:
    """Astra 6012fbcd A60-2 (Check 10 verbatim): exact 0.000e+00 inner-fold isolation for M_in in {2, 3, 5}."""
    from oci.swarm_pipeline import round3_components as r3c
    from oci.swarm_pipeline.unified_v3 import _marginal_relevance_scores, _solve_simplex_slsqp

    rng = np.random.default_rng(6012)
    n_tr, n_va, p = 150, 30, 8
    Xtr = rng.normal(size=(n_tr, p))
    Xva = rng.normal(size=(n_va, p))
    e_tr = np.clip(expit(0.7 * Xtr[:, 0] - 0.4 * Xtr[:, 1]), 0.1, 0.9)
    e_va = np.clip(expit(0.7 * Xva[:, 0] - 0.4 * Xva[:, 1]), 0.1, 0.9)
    A_tr = (rng.random(n_tr) < e_tr).astype(np.float64)

    for m_in in (2, 3, 5):
        in_f = np.arange(n_tr) % m_in
        e_mj = {m: (np.where(in_f != m)[0], e_tr[in_f != m]) for m in range(m_in)}
        _, al_in_base, _, _ = r3c.fit_calibrated_riesz_sl_arm(
            Xtr, Xva, e_tr, e_va, A_tr, in_f, eta_clip=0.02,
            solve_simplex_fn=_solve_simplex_slsqp, marg_scores_fn=_marginal_relevance_scores,
            e_arm_mj_by_fold=e_mj,
        )
        A_flip = A_tr.copy()
        A_flip[in_f == 0] = 1.0 - A_flip[in_f == 0]
        _, al_in_flip, _, _ = r3c.fit_calibrated_riesz_sl_arm(
            Xtr, Xva, e_tr, e_va, A_flip, in_f, eta_clip=0.02,
            solve_simplex_fn=_solve_simplex_slsqp, marg_scores_fn=_marginal_relevance_scores,
            e_arm_mj_by_fold=e_mj,
        )
        max_diff = float(np.max(np.abs(al_in_base[in_f == 0] - al_in_flip[in_f == 0])))
        assert max_diff == 0.0, f"Check 10 inner-fold leakage for M_in={m_in}: max_diff={max_diff}"

    # Verify exact A <-> 1-A symmetry of nested alpha_tr_in on M_in=2 (swap-symmetric sub-split)
    in_f2 = np.arange(n_tr) % 2
    e_mj2 = {m: (np.where(in_f2 != m)[0], e_tr[in_f2 != m]) for m in (0, 1)}
    al_va_a, al_in_a, _, _ = r3c.fit_calibrated_riesz_sl_arm(
        Xtr, Xva, e_tr, e_va, A_tr, in_f2, eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp, marg_scores_fn=_marginal_relevance_scores,
        e_arm_mj_by_fold=e_mj2,
    )
    al_va_b, al_in_b, _, _ = r3c.fit_calibrated_riesz_sl_arm(
        Xtr, Xva, 1.0 - (1.0 - e_tr), 1.0 - (1.0 - e_va), 1.0 - (1.0 - A_tr), in_f2, eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp, marg_scores_fn=_marginal_relevance_scores,
        e_arm_mj_by_fold={m: (idx, 1.0 - (1.0 - arr)) for m, (idx, arr) in e_mj2.items()},
    )
    assert float(np.max(np.abs(al_va_a - al_va_b))) < 1e-12
    assert float(np.max(np.abs(al_in_a - al_in_b))) < 1e-12


def test_v35_astra60_a60_3_riesz_anchor_holdout_and_cadence_contract() -> None:
    """Astra 6012fbcd A60-3 (Checks 8 & 9 verbatim): exact 0.0 outer Y_va isolation & explicit cadence/MIL Option A contract."""
    from unittest.mock import patch
    import oci.swarm_pipeline.unified_v3 as uv3

    # Check 8 verbatim: lab visit cadence study
    rng = np.random.default_rng(32)
    n = 210
    x = rng.normal(size=(n + 10, 1))
    c = rng.integers(2, 10, n + 10)
    hist = tuple(
        PatientHistory(labs={"marker_a": tuple((-100.0 + j * 10.0, 9.0) for j in range(int(count)))})
        for count in c
    )
    a = (rng.random(n) < expit(0.78 * (c[:n] - 5) + 0.33 * x[:n, 0])).astype("int8")
    tr = uv3._swap_symmetric_folds(a, 3, seed=17) != 0
    base_y = rng.normal(size=n)

    class _Stop(Exception):
        pass

    def _probe_cad(mode: str, exclude: bool) -> dict[str, np.ndarray]:
        y = base_y.copy()
        if mode != "base":
            mask = tr if mode == "tr" else ~tr
            y[mask] += c[:n][mask]
        st = FactualStudy("cad", "continuous", "multimodal", a, y, 10, x[:n], x[n:], histories_ctx=hist[:n], histories_q=hist[n:])
        res: dict[str, np.ndarray] = {}
        orig = uv3.fit_calibrated_riesz_sl_arm

        def _capture(*args, **kw):
            av, ai, w, _ = orig(*args, **kw)
            res.update(x_tr=args[0], a_tr=args[4], e_in=args[2], e_va=args[3], alpha_va=av, alpha_in=ai, w=np.array(list(w.values())))
            raise _Stop

        def _first(jobs, **kw):
            uv3._fit_outer_fold_universe(**jobs[0])

        est = UnifiedCausalPipelineV35.v35_base(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False, exclude_cadence=exclude)
        with patch.object(uv3, "fit_calibrated_riesz_sl_arm", _capture), patch.object(uv3, "_execute_outer_fold_universes", _first):
            try:
                est.fit_predict(st, seed=0)
            except _Stop:
                pass
        assert res
        return res

    ref_f = _probe_cad("base", False)
    va_f = _probe_cad("va", False)
    tr_f = _probe_cad("tr", False)
    for k in ref_f:
        assert float(np.max(np.abs(va_f[k] - ref_f[k]))) == 0.0  # Exact 0.0 outer Y_va isolation!
    assert float(np.max(np.abs(tr_f["x_tr"] - ref_f["x_tr"]))) == 0.0
    assert float(np.max(np.abs(tr_f["alpha_va"] - ref_f["alpha_va"]))) > 0.0  # Honest Option A tr-fold cadence adaptation

    ref_t = _probe_cad("base", True)
    for mode in ("tr", "va"):
        obs_t = _probe_cad(mode, True)
        for k in ref_t:
            assert float(np.max(np.abs(obs_t[k] - ref_t[k]))) == 0.0  # Exact 0.0 when exclude_cadence=True!

    # Check 9 verbatim: toy MIL mode outer Y_va isolation
    rng_m = np.random.default_rng(19)
    nm, nqm = 132, 8
    xm = rng_m.normal(size=(nm + nqm, 4))
    am = (rng_m.random(nm) < expit(0.7 * xm[:nm, 0])).astype("int8")
    ym = 0.8 * xm[:nm, 0] + 0.3 * am + rng_m.normal(scale=0.5, size=nm)
    hm_c = tuple(
        PatientHistory(notes=(PatientNote(-10.0, "clinic", "frail status noted." if xm[i, 0] > 0 else "routine follow up."),))
        for i in range(nm)
    )
    hm_q = tuple(
        PatientHistory(notes=(PatientNote(-10.0, "clinic", "frail status noted." if xm[nm + i, 0] > 0 else "routine follow up."),))
        for i in range(nqm)
    )
    tr_m = uv3._swap_symmetric_folds(am, 3, seed=17) != 0

    def _probe_mil(mode: str) -> dict[str, np.ndarray]:
        y = ym.copy()
        if mode != "base":
            mask = tr_m if mode == "tr" else ~tr_m
            y[mask] = 1.0 - y[mask]
        st = FactualStudy("mil9", "continuous", "multimodal", am, y, nqm, xm[:nm], xm[nm:], histories_ctx=hm_c, histories_q=hm_q)
        seen: dict[str, np.ndarray] = {}
        orig = uv3.fit_calibrated_riesz_sl_arm

        def _capture(*args, **kw):
            av, ai, w, _ = orig(*args, **kw)
            seen.update(e_in=args[2], e_va=args[3], alpha_va=av, alpha_in=ai, w=np.array(list(w.values())))
            raise _Stop

        def _first(jobs, **kw):
            uv3._fit_outer_fold_universe(**jobs[0])

        est = UnifiedCausalPipelineV35(
            n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False,
            use_neural_mil=True, mil_encode_fn=_toy_note_encoder, mil_max_epochs_tier1=4,
            neural_device="cpu", mil_inner_folds=3, mil_integration_mode="superlearner",
        )
        with patch.object(uv3, "fit_calibrated_riesz_sl_arm", _capture), patch.object(uv3, "_execute_outer_fold_universes", _first):
            try:
                est.fit_predict(st, seed=0)
            except _Stop:
                pass
        assert seen
        return seen

    ref_m = _probe_mil("base")
    va_m = _probe_mil("va")
    for k in ref_m:
        assert float(np.max(np.abs(va_m[k] - ref_m[k]))) == 0.0  # Exact 0.0 outer Y_va isolation in MIL mode!


def test_v35_astra60_a60_4_sealed_merger_integrity_and_tamper_rejection(tmp_path) -> None:
    """Astra 6012fbcd A60-4 (Check 14 verbatim): 1-to-1 .npz join, oracle rescore, retired propagation & 8 tamper rejections."""
    import json
    from pathlib import Path
    import scripts.swarm.eval_multimodal_mil_baseline as ev
    import scripts.swarm.run_sealed_eval as rse
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r5_dgps import get_adversarial_healthcare_r5_dev_laws

    # Build a genuine single-draw shard on R5 dev (strictly split="dev" ONLY!) + saved .npz with OOF arrays
    law0 = get_adversarial_healthcare_r5_dev_laws()[0]
    study0, truth0 = law0.sample_draw(0)
    est = UnifiedCausalPipelineV35(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False)
    pred0 = est.fit_predict(study0, seed=0)
    prov = ev.capture_code_provenance()
    _, cfg = rse._build_estimator("v35_default", mil_inner_folds=3, n_fold_jobs=1)
    rec0 = ev._extract_record(
        study0, pred0, truth0, method_name="v35_default", runtime_sec=1.0, peak_vram_gib=None,
        seed=0, identification_stratum=law0.identification_stratum, estimator_config=cfg,
        code_provenance=prov, extra_meta={"suite": "adv_r5_dev", "law_id": law0.law_id, "draw_idx": 0},
    )
    rec0["mil_weight_summary"] = rse.compute_unconditional_mil_weight_summary(rec0)
    preds_dir = tmp_path / "preds"
    art0 = rse.save_prediction_artifact(
        pred0, preds_dir, suite="adv_r5_dev", study_id=study0.study_id, method="v35_default", seed=0
    )
    # Verify extended .npz fields (A60-4 / A60-7)
    with np.load(preds_dir / art0["file"], allow_pickle=False) as z:
        assert "audit_diagnostics_json" in z and "e_oof" in z and "alpha0_oof" in z and "alpha1_oof" in z
        assert z["e_oof"].shape == (study0.n_ctx,)
        diag_z = json.loads(str(z["audit_diagnostics_json"].item()))
        assert abs(float(diag_z["riesz_ess_arm0"]) - float(pred0.extra["riesz_ess_arm0"])) < 1e-12

    ctrl0 = rse._evaluate_frozen_text_controls_for_study(study0, truth0, law_id=law0.law_id, draw_idx=0)
    base_shard = ev._sanitize_json({
        "schema_version": "auditable_sealed_eval_shard_v2",
        "plan_version": rse._STANDARD_PLAN_VERSION,
        "suite": "adv_r5_dev",
        "blind_sealed_status": "ACTIVE",
        "n_draws": 1,
        "seed": 0,
        "mil_inner_folds": 3,
        "code_provenance": prov,
        "prediction_artifacts": [art0],
        "frozen_text_controls": [ctrl0],
        "records": [rec0],
    })

    # Clean merge passes (with full read-only suite oracle rescore on adv_r5_dev!)
    sp_ok = tmp_path / "shard_ok.json"
    sp_ok.write_text(json.dumps(base_shard, allow_nan=False))
    merged_ok = rse.merge_sealed_shards(
        [sp_ok], tmp_path / "merged_ok.json", predictions_dir=preds_dir, verify_against_suite_oracles=True
    )
    assert merged_ok["prediction_artifacts_verified"] == 1
    assert merged_ok["oracle_rescore_verified"] is True
    assert merged_ok["status"] == "custom_subset"
    assert merged_ok["blind_sealed_status"] == "DEV_REPLAY_NOT_BLIND"
    assert merged_ok["authoritative_sealed_verified"] is False
    assert "raw_full_note_max_across_prop_r2" in merged_ok["frozen_text_controls_summary"]["content_free_text_controls"]

    # Retired flag preserved when allow_retired_regression_only=True
    d_ret = json.loads(json.dumps(base_shard))
    d_ret["blind_sealed_status"] = "RETIRED_CONSUMED_NOT_BLIND"
    sp_ret = tmp_path / "shard_ret.json"
    sp_ret.write_text(json.dumps(d_ret, allow_nan=False))
    merged_ret = rse.merge_sealed_shards(
        [sp_ret], tmp_path / "merged_ret.json", predictions_dir=preds_dir,
        allow_retired_regression_only=True, verify_against_suite_oracles=True,
    )
    assert merged_ret["blind_sealed_status"] == "RETIRED_CONSUMED_NOT_BLIND"

    # All 9 tamper mutations rejected!
    def _assert_rejected(label: str, mutate_fn, *, allow_retired: bool = True, verify_oracles: bool = False) -> None:
        d = json.loads(json.dumps(base_shard))
        mutate_fn(d)
        sp = tmp_path / f"tamper_{label}.json"
        sp.write_text(json.dumps(d, allow_nan=False))
        with pytest.raises((ValueError, RuntimeError)):
            rse.merge_sealed_shards(
                [sp], tmp_path / f"out_{label}.json", predictions_dir=preds_dir,
                allow_retired_regression_only=allow_retired, verify_against_suite_oracles=verify_oracles,
            )

    _assert_rejected("retired_without_flag", lambda d: d.__setitem__("blind_sealed_status", "RETIRED_CONSUMED_NOT_BLIND"), allow_retired=False)
    _assert_rejected("wrong_pehe", lambda d: d["records"][0].__setitem__("pehe", 0.0), verify_oracles=True)
    _assert_rejected("wrong_config", lambda d: d["records"][0].__setitem__("estimator_config", {"use_neural_mil": True}))
    _assert_rejected("wrong_prop_r2", lambda d: d["records"][0].__setitem__("prop_r2", 0.9999), verify_oracles=True)
    _assert_rejected("wrong_pred_sha", lambda d: d["records"][0].__setitem__("prediction_sha256", "0" * 64))
    _assert_rejected("wrong_input_digest", lambda d: d["records"][0].__setitem__("input_digest", "0" * 64), verify_oracles=True)
    _assert_rejected("wrong_law_id", lambda d: d["records"][0].__setitem__("law_id", "bogus_law_id"), verify_oracles=True)
    _assert_rejected("duplicate", lambda d: (d["records"].append(dict(d["records"][0])), d["prediction_artifacts"].append(dict(d["prediction_artifacts"][0]))))
    _assert_rejected("missing_artifact", lambda d: d["prediction_artifacts"].pop())
    _assert_rejected("empty_controls", lambda d: d["frozen_text_controls"].clear())

    # If the archived 48-record R5 sealed artifacts exist locally, verify full read-only oracle rescore too (zero estimator runs!)
    r5_parts = Path("docs/swarm/parts_r5_sealed_1e9b8a84")
    r5_preds = Path("docs/swarm/predictions_r5_sealed_1e9b8a84")
    if r5_parts.exists() and r5_preds.exists():
        m_r5 = rse.merge_sealed_shards(
            sorted(r5_parts.glob("shard_*.json")), tmp_path / "merged_r5.json",
            predictions_dir=r5_preds, allow_retired_regression_only=True, verify_against_suite_oracles=True,
        )
        assert m_r5["status"] == "complete" and m_r5["prediction_artifacts_verified"] == 48 and m_r5["oracle_rescore_verified"] is True


def test_v35_astra60_a60_5_exact_poisson_tail_and_2arm_multiplicity() -> None:
    """Astra 6012fbcd A60-5: exact Poisson upper tail, exact 2-arm + 2-start multiplicity, and multi-mechanism 0% FP."""
    from scipy import stats as sp_stats
    from oci.swarm_pipeline import round3_components as r3c
    from oci.swarm_pipeline.unified_v3 import _compute_manski_rmst_bounds_stratum, _compute_sharp_rmst_bounds

    # 1. Exact Poisson upper tail equals scipy.stats.poisson.sf(n_c - 1, e_max)
    for nc, em in ((5, 0.4), (12, 2.5), (30, 8.0), (1, 0.2)):
        p_got = r3c._poisson_upper_tail_p(nc, em)
        p_exp = float(sp_stats.poisson.sf(nc - 1, em))
        assert abs(p_got - p_exp) < 1e-15

    # 2. Multi-mechanism smooth positive controls (staggered accrual, monthly grid, heavy early deaths) -> 0% FP
    H = 365.0
    _sharp_cb = lambda tt, ee, hh: _compute_sharp_rmst_bounds(tt, ee, horizon=hh)
    _manski_cb = lambda tt, ee, hh: _compute_manski_rmst_bounds_stratum(tt, ee, horizon=hh)
    kw = dict(m_tot=288, m_b1=240, m_b2_lrt=528, m_b2_comp=288, compute_sharp_fn=_sharp_cb, compute_manski_fn=_manski_cb)

    for sd in range(15):
        rng = np.random.default_rng(50500 + sd)
        # Staggered uniform accrual
        t_ev = rng.exponential(scale=1.5, size=400)
        c_all = np.concatenate([rng.uniform(0.15, 1.15, size=80), rng.uniform(0.50, 2.00, size=320)])
        t_obs = np.minimum(np.minimum(t_ev, c_all), 1.0)
        ev = ((t_ev <= c_all) & (t_ev < 1.0)).astype(np.int8)
        r_stag = r3c.eval_g3_weibull4_wall_gate(t_obs[:80], ev[:80], t_obs[80:], ev[80:], pop_weight=0.20, horizon=H, **kw)
        assert r_stag["hit"] is False
        assert r_stag["calibration_note"] == "bonferroni_adjusted_cross_fitted_screening_heuristic"

        # Rounded monthly censoring grid
        c_mon = np.concatenate([np.floor(rng.exponential(scale=0.65, size=80) * 12.0) / 12.0 + 1.0 / 24.0, rng.exponential(scale=2.5, size=320)])
        t_obs_m = np.minimum(np.minimum(t_ev, c_mon), 1.0)
        ev_m = ((t_ev <= c_mon) & (t_ev < 1.0)).astype(np.int8)
        r_mon = r3c.eval_g3_weibull4_wall_gate(t_obs_m[:80], ev_m[:80], t_obs_m[80:], ev_m[80:], pop_weight=0.20, horizon=H, **kw)
        assert r_mon["hit"] is False


def test_v35_astra60_a60_6_memory_bounded_sentence_set_nystrom() -> None:
    """Astra 6012fbcd A60-6: exact blockwise <= 4096 & memory-bounded canonical Nystrom > 4096 (PSD, QB, perm invariant)."""
    import gc
    import tracemalloc
    from oci.swarm_pipeline import round3_components as r3c

    rng = np.random.default_rng(606)
    # 1. Exact blockwise vs naive dense on m_tr=250
    m0, n0, d = 250, 60, 16
    E0 = rng.normal(size=(m0, d))
    E0 /= np.maximum(np.linalg.norm(E0, axis=1, keepdims=True), 1e-12)
    pat0 = tuple(tuple(sorted(rng.choice(m0, size=8, replace=False).tolist())) for _ in range(n0))
    sp0 = r3c.SentenceSetSplit(E0, pat0, pat0, n0, d, True)
    meta0: dict = {}
    K_tt0, _, _, _ = r3c.compute_set_rbf_gram_cross(sp0, [], meta_out=meta0)
    assert meta0["sentence_nystrom_active"] is False
    tr_u = sorted({u for p in pat0 for u in p})
    u2i = {u: idx for idx, u in enumerate(tr_u)}
    Eu = E0[tr_u]
    a2 = np.sum(Eu * Eu, axis=1)
    d2 = np.maximum(a2[:, None] + a2[None, :] - 2.0 * (Eu @ Eu.T), 0.0)
    ut = d2[np.triu_indices(len(tr_u), k=1)]
    med = max(float(np.median(ut[ut > 1e-10])), 1e-4)
    Ks = sum(np.exp(-g * d2 / med) for g in (0.5, 2.0, 8.0)) / 3.0
    P = np.zeros((n0, len(tr_u)))
    for i, p in enumerate(pat0):
        for u in p:
            P[i, u2i[u]] = 1.0 / len(p)
    K_ref = 0.5 * (P @ Ks @ P.T + (P @ Ks @ P.T).T)
    assert float(np.max(np.abs(K_tt0 - K_ref))) < 1e-13

    # 2. Memory-bounded canonical Nystrom when m_tr > 4096 (m_tr=4500)
    m_big, n_big = 4500, 300
    Eb = rng.normal(size=(m_big, 24))
    Eb /= np.maximum(np.linalg.norm(Eb, axis=1, keepdims=True), 1e-12)
    pat_b = tuple(tuple(c.tolist()) for c in np.array_split(np.arange(m_big), n_big))
    sp_b = r3c.SentenceSetSplit(Eb, pat_b, pat_b, n_big, 24, True)
    sp_ev = r3c.SentenceSetSplit(Eb, pat_b[:16], pat_b[:16], 16, 24, True)
    sp_ev1 = r3c.SentenceSetSplit(Eb, pat_b[:1], pat_b[:1], 1, 24, True)
    gc.collect()
    tracemalloc.start()
    metab: dict = {}
    K_ttb, [K_evb], _, _ = r3c.compute_set_rbf_gram_cross(sp_b, [sp_ev], meta_out=metab)
    _, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert metab["sentence_nystrom_active"] is True and metab["n_unique_tr_sentences"] == m_big
    assert peak_b < 160 * 1024 * 1024  # Strictly bounded memory (< 160 MB vs > 500 MB dense)
    assert float(np.min(np.linalg.eigvalsh(K_ttb))) >= -1e-10
    _, [K_evb1], _, _ = r3c.compute_set_rbf_gram_cross(sp_b, [sp_ev1])
    assert float(np.max(np.abs(K_evb[0] - K_evb1[0]))) <= 1e-12
    # Exact sentence-order permutation invariance
    perm = rng.permutation(m_big)
    inv_p = np.zeros(m_big, dtype=np.int64)
    inv_p[perm] = np.arange(m_big)
    pat_bp = tuple(tuple(sorted(int(inv_p[u]) for u in p)) for p in pat_b)
    K_ttp, _, _, _ = r3c.compute_set_rbf_gram_cross(r3c.SentenceSetSplit(Eb[perm], pat_bp, pat_bp, n_big, 24, True), [])
    assert float(np.max(np.abs(K_ttb - K_ttp))) <= 1e-12


def test_v35_astra60_a60_7_riesz_within_arm_ess_and_diagnostics() -> None:
    """Astra 6012fbcd A60-7: within-arm Kish ESS <= n_a, balance residuals, coherence, nu_ipw & strict RFC-8259 JSON."""
    import json

    rng = np.random.default_rng(607)
    n_c, n_q = 180, 30
    X = rng.normal(size=(n_c + n_q, 6))
    A = (rng.random(n_c) < expit(0.8 * X[:n_c, 0] - 0.5 * X[:n_c, 1])).astype("int8")
    Y = 1.2 * X[:n_c, 0] + 0.5 * A + rng.normal(scale=0.5, size=n_c)
    st = FactualStudy("a60_7", "continuous", "tabular_only", A, Y, n_q, X[:n_c], X[n_c:])
    est = UnifiedCausalPipelineV35(n_folds=3, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False)
    p = est.fit_predict(st, seed=0)

    json.dumps(p.extra, allow_nan=False)
    n0, n1 = int(np.sum(A == 0)), int(np.sum(A == 1))
    assert 0.0 < float(p.extra["riesz_ess_arm0"]) <= n0 + 1e-6
    assert 0.0 < float(p.extra["riesz_ess_arm1"]) <= n1 + 1e-6
    assert np.isfinite(float(p.extra["riesz_balance_residual_arm0"]))
    assert np.isfinite(float(p.extra["riesz_balance_residual_arm1"]))
    assert np.isfinite(float(p.extra["riesz_sum_inv_median_dev"]))
    assert np.isfinite(float(p.extra["riesz_sum_inv_max_dev"]))
    assert float(p.extra["nu_ipw"]) > 0.0 and float(p.extra["ess_ate_harmonic_diag"]) > 0.0
    assert "harmonic" in str(p.extra["ess_ate_note"])
    oof = p.extra["_oof_audit_arrays"]
    for k in ("e_oof", "alpha0_oof", "alpha1_oof", "mu0_oof", "mu1_oof"):
        arr = np.asarray(oof[k], dtype=np.float64)
        assert arr.shape == (n_c,) and bool(np.all(np.isfinite(arr)))










