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
    assert abs(float(np.mean(rmst_hat)) - float(np.mean(rmst_true))) < 0.015
    assert yrr_hat is not None and abs(float(np.mean(yrr_hat)) - float(np.mean(rmst_true))) < 0.02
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
    """Astra 2026-12-22 §3.1 & §3.2 (A22-1, A22-2): LGB censoring retains horizon survivors; proper PE NLL."""
    from unittest.mock import patch
    import oci.swarm_pipeline.unified_v3 as u

    H = u._ExactTimeRMSTArmModel
    Z = np.arange(200.0)[:, None]
    t = np.r_[np.linspace(0.02, 0.90, 40), np.ones(160)]
    orig_fit = u.lgb.LGBMClassifier.fit
    captured: list[tuple[int, int, int]] = []

    def _chk(cls, x, y, **kw):
        k_fin = x[:, -2] == np.max(x[:, -2])
        captured.append((int(np.sum(k_fin)), int(np.sum(y[k_fin])), int(np.sum(x[k_fin, 0] >= 40))))
        return orig_fit(cls, x, y, **kw)

    for is_c in (True, False):
        ev = np.r_[np.full(40, int(not is_c)), np.zeros(160)].astype(np.int8)
        with patch.object(u.lgb.LGBMClassifier, "fit", _chk):
            fit = H._fit_lgb_discrete_hazard(Z, t, ev, is_censor=is_c, seed=7)
        assert fit is not None
    # Both censoring and event final bins MUST retain ALL 160 administrative horizon survivors!
    assert captured[0] == (170, 10, 160), f"Censoring final bin dropped survivors: {captured[0]}"
    assert captured[1] == (170, 10, 160), f"Event final bin mismatch: {captured[1]}"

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

    part_p = tmp_path / "partial_oci.json"
    part_p.write_text(
        json.dumps(
            {
                "suite": "oci_other4",
                "mil_inner_folds": 3,
                "code_provenance": prov,
                "records": [
                    {
                        "study_id": "oci_val_long_dlbcl01_pos",
                        "method": "v35_default",
                        "seed": 0,
                        "suite": "oci_other4",
                        "input_digest": "abc123",
                        "identification_stratum": "identifiable",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="incomplete merge"):
        ev.merge_parts([part_p], tmp_path / "out_fail.json")
    out_inc = tmp_path / "out_inc.json"
    ev.merge_parts([part_p], out_inc, allow_incomplete=True)
    merged = json.loads(out_inc.read_text(encoding="utf-8"))
    assert merged["status"] == "incomplete" and merged["roster_complete"] is False
    assert merged["n_expected"] == 20 and len(merged["missing_expected_keys"]) == 19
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
    """Astra dd3ae76a §6.2 & §7.1 (D22-6): Reject all 6 merge failure modes + effective modality config."""
    import json
    import scripts.swarm.eval_multimodal_mil_baseline as ev

    # 1. Effective modality replacement recorded honestly in estimator_config
    _, cfg_def = ev._build_estimator("v35_default", n_fold_jobs=1)
    _, cfg_t1 = ev._build_estimator("v35_mil_t1_numkm", n_fold_jobs=1)
    assert cfg_def["use_neural_text_effective"] is True and cfg_def["mil_replace_note_embedder"] is False
    assert cfg_t1["use_neural_text_effective"] is False and cfg_t1["mil_replace_note_embedder"] is True

    # 2. All 6 Astra Appendix #12 merge failure modes rejected (real unmocked canonical digest check)
    prov = ev.capture_code_provenance()
    keys, digests = ev.build_expected_roster_and_digests_for_suite("adv_r2_dev", seed=0, mil_inner_folds=3, n_draws=1)
    base_rows = [
        {
            "study_id": sid,
            "method": meth,
            "seed": sd,
            "suite": st,
            "input_digest": digests[(sid, sd, st)],
            "identification_stratum": "identifiable",
            "code_provenance": json.loads(json.dumps(prov)),
        }
        for (sid, meth, sd, st) in keys
    ]

    part_f = tmp_path / "part.json"
    out_f = tmp_path / "merged.json"
    part_f.write_text(json.dumps({"records": base_rows, "suite": "adv_r2_dev", "n_draws": 1}), encoding="utf-8")
    ev.merge_parts([part_f], out_f)
    z_ok = json.loads(out_f.read_text(encoding="utf-8"))
    assert z_ok["status"] == "complete" and z_ok["roster_complete"] is True and z_ok["run_provenance"]

    for case in ("missing", "empty", "extra", "no_stamp", "wrong_stamp", "wrong_digest"):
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
        part_f.write_text(json.dumps({"records": d, "suite": "adv_r2_dev", "n_draws": 1}), encoding="utf-8")
        with pytest.raises(ValueError):
            ev.merge_parts([part_f], out_f)




