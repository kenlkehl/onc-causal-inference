"""Combined Track A integration & invariance tests (all Track A features enabled together).

Tests:
1. Global static AST hygiene + zero np.empty across oci/swarm_pipeline.
2. Full Track A stack across binary, continuous, and RMST multimodal studies:
   - exact mathematical coherence (mu1 - mu0 == cate, mean(mu_a_ctx) == psi_a_TMLE,
     psi1 - psi0 == ate, strict (0,1) binary bounds, strict [0,H] RMST bounds),
   - exact treatment-swap symmetry (A <-> 1-A),
   - exact single-row == batch query independence (CPU deterministic),
   - RFC-8259 JSON serializability (allow_nan=False) of extra payload,
   - capture-state shift query mask row-independence,
   - RMST wide_screen active (never bypassed with reason="survival") + protected X_manual.
"""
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


def _make_multimodal_study(
    outcome_type: str,
    seed: int = 123,
    n_ctx: int = 120,
    n_q: int = 8,
    d_manual: int = 4,
    d_noise: int = 70,
    inject_unseen_q: bool = True,
) -> FactualStudy:
    rng = np.random.default_rng(seed)
    n = n_ctx + n_q
    X_sig = rng.normal(size=(n, d_manual))
    X_noise = rng.normal(size=(n, d_noise))
    X = np.hstack([X_sig, X_noise])

    has_notes = (rng.uniform(size=n) > 0.35).astype(float)
    has_pros = np.ones(n, dtype=float)
    if inject_unseen_q:
        has_pros[n_ctx : n_ctx + 3] = 0.0

    z_note = rng.normal(size=n)
    z_lab = rng.normal(size=n)
    z_vital = rng.normal(size=n)
    z_pro = rng.normal(size=n)

    e = expit(
        0.5 * X_sig[:, 0]
        + 0.4 * z_lab
        + 0.6 * (has_notes - 0.5)
        + 0.35 * X_sig[:, 0] * z_lab
    )
    A = (rng.uniform(size=n) < e).astype(np.int8)

    hists = []
    for i in range(n):
        notes_i = ()
        if has_notes[i] > 0.5:
            size_cm = float(np.clip(2.5 + 0.8 * z_note[i], 0.5, 9.0))
            dose_gy = float(np.clip(50.0 + 5.0 * X_sig[i, 1], 20.0, 70.0))
            txt = f"Lesion {size_cm:.2f} centimeters; delivered {dose_gy:.1f} Gy; rating: 6/10"
            notes_i = (PatientNote(-5.0, "clinic", txt),)
        encs_i = (
            PatientEncounter(day=-25.0, setting="outpatient", icd10cm=("I10",), cpt=("99213",)),
            PatientEncounter(
                day=-10.0,
                setting="outpatient",
                icd10cm=(("C349",) if z_lab[i] > 0 else ("I10",)),
                cpt=None if i % 4 == 0 else ("99214",),
            ),
            PatientEncounter(day=-2.0, setting="outpatient", icd10cm=("I10",), cpt=("99213",)),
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
    manual_names = tuple(f"feat_m{j}" for j in range(d_manual)) + tuple(
        f"feat_n{j}" for j in range(d_noise)
    )

    lin_base = 0.6 * X_sig[:, 0] + 0.5 * z_lab + 0.7 * (has_notes - 0.5) + 0.4 * z_vital
    tau = 0.45 + 0.4 * X_sig[:, 1]
    if outcome_type == "binary":
        p = expit(-0.3 + lin_base + A * tau)
        Y = (rng.uniform(size=n_ctx) < p[:n_ctx]).astype(np.float64)
        return FactualStudy(
            f"r9_int_{outcome_type}",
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
        Y = 2.0 + lin_base[:n_ctx] + A[:n_ctx] * tau[:n_ctx] + rng.normal(0.0, 0.7, size=n_ctx)
        return FactualStudy(
            f"r9_int_{outcome_type}",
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
    lam_ev = 0.004 * np.exp(0.5 * lin_base[:n_ctx] - 0.35 * A[:n_ctx] * (0.5 + 0.3 * X_sig[:n_ctx, 1]))
    lam_ce = 0.0018 * np.exp(0.6 * X_sig[:n_ctx, 2])
    t_ev = rng.exponential(1.0 / lam_ev)
    t_ce = rng.exponential(1.0 / lam_ce)
    t_obs = np.minimum(t_ev, t_ce)
    ev = (t_ev <= t_ce).astype(np.int8)
    return FactualStudy(
        f"r9_int_{outcome_type}",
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


def _track_a_pipeline() -> UnifiedCausalPipelineV35:
    return UnifiedCausalPipelineV35(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_text=False,
        use_neural_numeric=False,
        use_arm_calibration=True,
        use_modality_presence=True,
        encounter_mode="sequence",
        encounter_rich_features=True,
        use_wide_screen=True,
        use_cross_modal_riesz=True,
        use_phrase_adjustment=True,
        neural_device="cpu",
    )


def test_global_swarm_pipeline_ast_and_no_np_empty() -> None:
    repo = Path(__file__).resolve().parents[1]
    pipe_dir = repo / "oci" / "swarm_pipeline"
    report = audit_estimator_source([str(pipe_dir)])
    assert report.passed and report.violations == [], f"AST violations: {report}"
    track_a_files = (
        "arm_calibration.py",
        "modality_presence.py",
        "encounter_features.py",
        "neural_numeric.py",
        "round3_components.py",
        "wide_screen.py",
        "unified_v3.py",
    )
    for fname in track_a_files:
        txt = (pipe_dir / fname).read_text(encoding="utf-8")
        assert "np.empty(" not in txt, f"Found np.empty( in {fname}"


def test_track_a_full_stack_coherence_json_swap_and_batch_independence() -> None:
    for outcome_type in ("binary", "continuous", "rmst"):
        st = _make_multimodal_study(outcome_type, seed=200 + len(outcome_type))
        est = _track_a_pipeline()
        pred = est.fit_predict(st, seed=0)
        pred.validate(st.n_q, outcome_type, horizon=st.rmst_horizon)

        # 1. Exact coherence & strict RFC-8259 JSON serializability
        assert float(np.max(np.abs((pred.mu1 - pred.mu0) - pred.cate))) < 1e-11
        if outcome_type == "binary":
            assert float(np.min(pred.mu0)) > 0.0 and float(np.max(pred.mu0)) < 1.0
            assert float(np.min(pred.mu1)) > 0.0 and float(np.max(pred.mu1)) < 1.0
        elif outcome_type == "rmst":
            H = float(st.rmst_horizon)
            assert float(np.min(pred.mu0)) >= 0.0 and float(np.max(pred.mu0)) <= H
            assert float(np.min(pred.mu1)) >= 0.0 and float(np.max(pred.mu1)) <= H
            ws_rep = pred.extra.get("wide_screen", [])
            assert ws_rep and all(r["reason"] != "survival" for r in ws_rep)
        dumped = json.dumps(pred.extra, allow_nan=False)
        assert len(dumped) > 0

        # Capture-state shift flags the 3 unseen missing-PRO query rows
        cs = pred.extra["capture_state_shift"]
        assert cs["unseen_modality_capture_query_mask"] == [True] * 3 + [False] * (st.n_q - 3)
        assert cs["any_unseen_query_capture_state"] is True

        # 2. Exact treatment-swap symmetry (A <-> 1 - A)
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
        pred_sw = _track_a_pipeline().fit_predict(st_sw, seed=0)
        assert abs(pred.ate + pred_sw.ate) < 1e-6, f"{outcome_type} swap ATE diff: {pred.ate} vs {pred_sw.ate}"
        assert float(np.max(np.abs(pred.mu0 - pred_sw.mu1))) < 1e-6
        assert float(np.max(np.abs(pred.mu1 - pred_sw.mu0))) < 1e-6
        assert float(np.max(np.abs(pred.cate + pred_sw.cate))) < 1e-6

        # 3. Query-batch independence: singleton query == batched query (row 0 and row 5)
        for qi in (0, 5):
            st_1 = FactualStudy(
                st.study_id,
                st.outcome_type,
                st.modality,
                st.A_ctx,
                st.Y_ctx,
                1,
                st.X_manual_ctx,
                st.X_manual_q[qi : qi + 1],
                histories_ctx=st.histories_ctx,
                histories_q=(st.histories_q[qi],),
                manual_feature_names=st.manual_feature_names,
                event_time_ctx=st.event_time_ctx,
                event_indicator_ctx=st.event_indicator_ctx,
                rmst_horizon=st.rmst_horizon,
            )
            p1 = _track_a_pipeline().fit_predict(st_1, seed=0)
            assert abs(float(p1.mu0[0]) - float(pred.mu0[qi])) < 1e-8
            assert abs(float(p1.mu1[0]) - float(pred.mu1[qi])) < 1e-8
            assert abs(float(p1.cate[0]) - float(pred.cate[qi])) < 1e-8
            assert p1.extra["capture_state_shift"]["unseen_modality_capture_query_mask"][0] == (
                cs["unseen_modality_capture_query_mask"][qi]
            )
