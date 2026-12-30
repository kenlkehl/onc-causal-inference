"""End-to-end integration tests for the merged Track A + Track B UnifiedCausalPipelineV35.round9_unified()."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from oci.swarm_pipeline.schema import (
    FactualStudy,
    PatientEncounter,
    PatientHistory,
    PatientNote,
)
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35


def _make_multimodal_r9_study(
    outcome_type: str,
    seed: int = 901,
    n_ctx: int = 120,
    n_q: int = 8,
    inject_unseen_pro_q: bool = True,
    rmst_wall: bool = False,
    pos_wall: bool = False,
) -> FactualStudy:
    rng = np.random.default_rng(seed)
    n = n_ctx + n_q
    X_sig = rng.normal(size=(n, 4))
    X_noise = rng.normal(size=(n, 48))
    X = np.hstack([X_sig, X_noise])

    has_notes = (rng.uniform(size=n) > 0.35).astype(float)
    has_pros = np.ones(n, dtype=float)
    if inject_unseen_pro_q:
        has_pros[n_ctx : n_ctx + 3] = 0.0

    z_note = rng.normal(size=n)
    z_lab = rng.normal(size=n)
    z_vital = rng.normal(size=n)
    z_pro = rng.normal(size=n)

    e = expit(0.45 * X_sig[:, 0] + 0.35 * z_lab + 0.55 * (has_notes - 0.5))
    A = (rng.uniform(size=n) < e).astype(np.int8)
    if pos_wall:
        # Force a clear positivity wall on X_sig[:, 0] > 0.35 (~36% unsupported arm 0)
        A = np.where(X_sig[:, 0] > 0.35, np.int8(1), A).astype(np.int8)

    hists = []
    for i in range(n):
        notes_i = ()
        if has_notes[i] > 0.5:
            size_cm = float(np.clip(2.5 + 0.7 * z_note[i], 0.5, 9.0))
            txt = f"Lesion {size_cm:.2f} centimeters; rating: 6/10"
            notes_i = (PatientNote(-5.0, "clinic", txt),)
        encs_i = (
            PatientEncounter(day=-20.0, setting="outpatient", icd10cm=("I10",), cpt=("99213",)),
            PatientEncounter(
                day=-8.0,
                setting="outpatient",
                icd10cm=(("C349",) if z_lab[i] > 0 else ("I10",)),
                cpt=None if i % 4 == 0 else ("99214",),
            ),
        )
        pros_i = {"fatigue": ((-4.0, float(z_pro[i])),)} if has_pros[i] > 0.5 else {}
        hists.append(
            PatientHistory(
                notes=notes_i,
                labs={"hgb": ((-6.0, float(12.0 + z_lab[i])),)},
                vitals={"sbp": ((-3.0, float(120.0 + 10.0 * z_vital[i])),)},
                pros=pros_i,
                encounters=encs_i,
            )
        )
    hists_t = tuple(hists)
    manual_names = tuple(f"feat_m{j}" for j in range(4)) + tuple(f"feat_n{j}" for j in range(48))

    lin_base = 0.6 * X_sig[:, 0] + 0.45 * z_lab + 0.65 * (has_notes - 0.5) + 0.35 * z_vital
    tau = 0.50 + 0.45 * X_sig[:, 1]
    if outcome_type == "binary":
        p = expit(-0.2 + lin_base + A * tau)
        Y = (rng.uniform(size=n_ctx) < p[:n_ctx]).astype(np.float64)
        return FactualStudy(
            f"r9_unified_{outcome_type}_{seed}",
            "binary",
            "multimodal",
            A[:n_ctx],
            Y,
            n_q,
            X[:n_ctx],
            X[n_ctx:],
            histories_ctx=hists_t[:n_ctx],
            histories_q=hists_t[n_ctx:],
            manual_feature_names=manual_names,
        )
    if outcome_type == "continuous":
        Y = 1.5 + lin_base[:n_ctx] + A[:n_ctx] * tau[:n_ctx] + rng.normal(0.0, 0.6, size=n_ctx)
        return FactualStudy(
            f"r9_unified_{outcome_type}_{seed}",
            "continuous",
            "multimodal",
            A[:n_ctx],
            Y,
            n_q,
            X[:n_ctx],
            X[n_ctx:],
            histories_ctx=hists_t[:n_ctx],
            histories_q=hists_t[n_ctx:],
            manual_feature_names=manual_names,
        )
    H = 180.0
    lam_ev = 0.004 * np.exp(0.45 * lin_base[:n_ctx] - 0.35 * A[:n_ctx] * (0.5 + 0.3 * X_sig[:n_ctx, 1]))
    lam_ce = 0.0016 * np.exp(0.5 * X_sig[:n_ctx, 2])
    t_ev = rng.exponential(1.0 / lam_ev)
    t_ce = rng.exponential(1.0 / lam_ce)
    if rmst_wall:
        # Hard conditional censoring wall on X_sig[:n_ctx, 0] > 0.35 at day 60
        t_ce = np.where(X_sig[:n_ctx, 0] > 0.35, np.minimum(t_ce, 60.0), t_ce)
    t_obs = np.minimum(t_ev, t_ce)
    ev = (t_ev <= t_ce).astype(np.int8)
    return FactualStudy(
        f"r9_unified_{outcome_type}_{seed}",
        "rmst",
        "multimodal",
        A[:n_ctx],
        np.minimum(t_obs, H),
        n_q,
        X[:n_ctx],
        X[n_ctx:],
        histories_ctx=hists_t[:n_ctx],
        histories_q=hists_t[n_ctx:],
        manual_feature_names=manual_names,
        event_time_ctx=t_obs,
        event_indicator_ctx=ev,
        rmst_horizon=H,
    )


def _ctx_bounds_for_validate(study: FactualStudy) -> tuple[np.ndarray | None, np.ndarray | None]:
    if study.outcome_type == "binary":
        y = np.asarray(study.Y_ctx, dtype=np.float64)
        return y, y
    if study.outcome_type == "rmst":
        assert study.event_time_ctx is not None and study.event_indicator_ctx is not None and study.rmst_horizon is not None
        H = float(study.rmst_horizon)
        t = np.clip(np.asarray(study.event_time_ctx, dtype=np.float64), 0.0, H)
        ev = np.where(t >= H - 1e-12, np.int8(0), np.asarray(study.event_indicator_ctx, dtype=np.int8))
        y_lo = t.copy()
        y_hi = np.where(ev == 1, t, H)
        return y_lo, y_hi
    return None, None


def test_round9_unified_entrypoint_flags_and_legacy_base_untouched() -> None:
    base = UnifiedCausalPipelineV35.v35_base()
    assert base.use_arm_calibration is False
    assert base.use_modality_presence is False
    assert base.encounter_mode == "off"
    assert base.encounter_rich_features is False
    assert base.use_cross_modal_riesz is False
    assert base.use_wide_screen is False
    assert base.use_long_note_pos_pooling is False
    assert base.use_copy_forward_dedup is False
    assert base.use_paraphrase_numkm is False
    assert base.use_feasibility_gates is False
    assert base.use_stratified_bounds is False
    assert base.use_joint_support is False
    assert base.use_followup_support is False

    default_est = UnifiedCausalPipelineV35()
    assert default_est.use_r10_xmodal_bilin is True
    assert default_est.use_arm_calibration is True
    assert default_est.encounter_mode == "sequence"

    r9 = UnifiedCausalPipelineV35.round9_unified()
    assert r9.use_arm_calibration is True
    assert r9.use_modality_presence is True
    assert r9.encounter_mode == "sequence"
    assert r9.encounter_rich_features is True
    assert r9.use_cross_modal_riesz is True
    assert r9.use_wide_screen is True
    assert r9.use_long_note_pos_pooling is True
    assert r9.use_copy_forward_dedup is True
    assert r9.use_paraphrase_numkm is True
    assert r9.note_max_chunks_per_note == 20
    assert r9.use_feasibility_gates is True
    assert r9.use_stratified_bounds is True
    assert r9.use_joint_support is True
    assert r9.use_followup_support is True

    # exclude_cadence override automatically switches encounter_mode='off' cleanly
    r9_nocad = UnifiedCausalPipelineV35.round9_unified(exclude_cadence=True)
    assert r9_nocad.exclude_cadence is True
    assert r9_nocad.encounter_mode == "off"

    repo = Path(__file__).resolve().parents[1]
    rep = audit_estimator_source([str(repo / "oci" / "swarm_pipeline")])
    assert rep.passed and rep.violations == []


def test_round9_unified_released_and_abstained_strict_contract() -> None:
    est = UnifiedCausalPipelineV35.round9_unified(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_text=False,
        use_neural_numeric=False,
        neural_device="cpu",
    )

    # 1. Released multimodal binary, continuous, and RMST studies
    for ot in ("binary", "continuous", "rmst"):
        st = _make_multimodal_r9_study(ot, seed=910 + len(ot), n_ctx=120, n_q=8)
        pred = est.fit_predict(st, seed=0)
        y_lo, y_hi = _ctx_bounds_for_validate(st)
        pred.validate(
            st.n_q,
            ot,
            horizon=st.rmst_horizon,
            n_ctx=st.n_ctx,
            a_ctx=st.A_ctx,
            y_lo_ctx=y_lo,
            y_hi_ctx=y_hi,
        )
        dig = pred.digest(st.study_id, "round9_unified", strict=True)
        assert len(dig) == 64
        json.dumps(pred.extra, allow_nan=False)

        assert pred.extra["abstained"] is False
        assert pred.extra["arm_calibration"]["enabled"] is True
        assert pred.extra["feasibility"]["ate_abstained"] is False
        # Real Track A 6-stream capture_state_shift active (NOT zero-shift stub!)
        cs = pred.extra["capture_state_shift"]
        assert cs["any_unseen_query_capture_state"] is True
        assert cs["unseen_modality_capture_query_mask"] == [True] * 3 + [False] * 5
        assert pred.extra["unseen_modality_capture_query_mask"] == [True] * 3 + [False] * 5

        # Exact A <-> 1-A swap symmetry with Track A + Track B combined
        st_sw = FactualStudy(
            st.study_id,
            st.outcome_type,
            st.modality,
            (1 - st.A_ctx).astype(np.int8),
            st.Y_ctx,
            st.n_q,
            st.X_manual_ctx,
            st.X_manual_q,
            histories_ctx=st.histories_ctx,
            histories_q=st.histories_q,
            manual_feature_names=st.manual_feature_names,
            event_time_ctx=st.event_time_ctx,
            event_indicator_ctx=st.event_indicator_ctx,
            rmst_horizon=st.rmst_horizon,
        )
        pred_sw = est.fit_predict(st_sw, seed=0)
        assert abs(pred.ate + pred_sw.ate) < 1e-6
        assert float(np.max(np.abs(pred.mu0 - pred_sw.mu1))) < 1e-6
        assert float(np.max(np.abs(pred.mu1 - pred_sw.mu0))) < 1e-6
        assert float(np.max(np.abs(pred.cate + pred_sw.cate))) < 1e-6

        # Exact 0.0 query-batch independence (row 0 singleton vs batched)
        st_1 = FactualStudy(
            st.study_id,
            st.outcome_type,
            st.modality,
            st.A_ctx,
            st.Y_ctx,
            1,
            st.X_manual_ctx,
            st.X_manual_q[:1],
            histories_ctx=st.histories_ctx,
            histories_q=(st.histories_q[0],),
            manual_feature_names=st.manual_feature_names,
            event_time_ctx=st.event_time_ctx,
            event_indicator_ctx=st.event_indicator_ctx,
            rmst_horizon=st.rmst_horizon,
        )
        p1 = est.fit_predict(st_1, seed=0)
        assert float(p1.mu0[0]) == float(pred.mu0[0])
        assert float(p1.mu1[0]) == float(pred.mu1[0])
        assert float(p1.cate[0]) == float(pred.cate[0])
        assert p1.extra["capture_state_shift"]["unseen_modality_capture_query_mask"] == [True]

    # 2. Abstained paths: Regime A (tiny_n), Regime B (positivity wall), Regime C (RMST wall)
    st_tiny = _make_multimodal_r9_study("binary", seed=950, n_ctx=14, n_q=6)
    st_pos = _make_multimodal_r9_study("binary", seed=951, n_ctx=220, n_q=6, pos_wall=True)
    st_rmst_w = _make_multimodal_r9_study("rmst", seed=952, n_ctx=200, n_q=6, rmst_wall=True)

    for label, st_ab, exp_regime in (
        ("tiny_n", st_tiny, "A"),
        ("pos_wall", st_pos, "B"),
        ("rmst_wall", st_rmst_w, "C"),
    ):
        pred_ab = est.fit_predict(st_ab, seed=0)
        y_lo, y_hi = _ctx_bounds_for_validate(st_ab)
        pred_ab.validate(
            st_ab.n_q,
            st_ab.outcome_type,
            horizon=st_ab.rmst_horizon,
            n_ctx=st_ab.n_ctx,
            a_ctx=st_ab.A_ctx,
            y_lo_ctx=y_lo,
            y_hi_ctx=y_hi,
        )
        dig_ab = pred_ab.digest(st_ab.study_id, "round9_unified", strict=True)
        assert len(dig_ab) == 64
        json.dumps(pred_ab.extra, allow_nan=False)
        assert pred_ab.extra["abstained"] is True, f"{label} should abstain"
        assert pred_ab.extra["identification_bounds"]["regime"] == exp_regime, f"{label} regime mismatch"
        # Real Track A 6-stream capture_state_shift MUST survive all abstention paths too!
        cs_ab = pred_ab.extra["capture_state_shift"]
        assert cs_ab["any_unseen_query_capture_state"] is True, f"{label} lost real capture_state_shift"
        assert cs_ab["unseen_modality_capture_query_mask"] == [True] * 3 + [False] * 3
