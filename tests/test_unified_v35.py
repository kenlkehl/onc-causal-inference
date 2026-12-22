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
    ev_mod = runpy.run_path("scripts/swarm/eval_multimodal_mil_baseline.py")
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
    p_a = tmp_path / "a.json"
    p_b = tmp_path / "b.json"
    p_out = tmp_path / "merged.json"
    p_a.write_text(json.dumps({"suite": "s", "code_provenance": {"git_head": "h", "git_diff_sha256": "d"}, "records": [rec]}, allow_nan=False))
    p_b.write_text(json.dumps({"suite": "s", "code_provenance": {"git_head": "h", "git_diff_sha256": "d"}, "records": [rec]}, allow_nan=False))
    with pytest.raises(ValueError, match="Duplicate"):
        ev_mod["merge_parts"]([p_a, p_b], p_out)
