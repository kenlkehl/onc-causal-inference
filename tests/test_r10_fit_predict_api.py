"""Standalone synthetic unit tests for first-class .fit() / .predict() / .save() / .load() API.

Verifies:
1. Exact numerical parity between ``fit().predict(q)`` and ``fit_predict(study)`` across
   ``binary``, ``continuous``, and ``rmst`` outcomes, across ``V35_BASE``, ``round9_unified()``,
   and ``round10_unified()``, across released (S2 flat & S3 het) and abstained (Regimes A/B/C) states.
2. Exact bit-identical ``.save()`` -> ``.load()`` round-trip in both atomic ``.zip`` and directory modes.
3. Multimodal parity with clinical notes, labs/vitals/PROs, encounters, mock neural text + NumKM,
   and ``exclude_cadence=True``.
4. Exact row independence, row-order equivariance, repeat determinism, input immutability, and
   strict zero contact with query fields during ``.fit()``.
5. Exact ``PureCausalForestPredictor`` parity vs live ``econml.grf.CausalForest`` (< 1e-12).
6. Privacy & fail-closed security hardening (zero ``n_ctx`` arrays on disk, member whitelist,
   SHA-256 tamper detection, ZipSlip/duplicate-member rejection, disallowed class rejection,
   dual R9-02 encoder checksum verification, unweakened default ``CausalPrediction.validate()``).
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from oci.swarm_pipeline.fitted_predict import (
    NeuralEncoderProvenance,
    PackedGRFForest,
    PureCausalForestPredictor,
)
from oci.swarm_pipeline.neural_numeric import (
    EncodedMentionSet,
    NumericStudyCache,
    parse_patient_numeric_mentions,
)
from oci.swarm_pipeline.persistence import (
    _canonical_json_sha256,
    _dec_predictor,
    _enc_predictor,
    _ArrayStoreWriter,
    _LGBStoreWriter,
    compute_saved_state_digest,
    compute_single_file_tokenizer_sha256,
    load_fitted_state,
    verify_and_resolve_encoder_dir,
)
from oci.swarm_pipeline.schema import (
    FactualStudy,
    PatientEncounter,
    PatientHistory,
    PatientNote,
    QueryCohort,
    TrainingCohort,
)
from oci.swarm_pipeline.unified_v3 import (
    NestedSmallBaseline,
    UnifiedCausalPipelineV35,
)


# ---------------------------------------------------------------------------
# Deterministic Synthetic Generators & Mock Neural Encoders (ZERO benchmarks!)
# ---------------------------------------------------------------------------


def _make_tabular_studies(seed: int = 42, n: int = 160, nq: int = 16, d: int = 6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    Xq = rng.normal(size=(nq, d))
    e = 1.0 / (1.0 + np.exp(-(0.5 * X[:, 0] - 0.35 * X[:, 1])))
    A = (rng.uniform(size=n) < e).astype(np.int8)

    Y_bin = (
        rng.uniform(size=n)
        < 1.0 / (1.0 + np.exp(-(0.6 * X[:, 0] + A * (0.45 + 1.1 * X[:, 1]))))
    ).astype(np.float64)
    Y_con = (
        1.4 * X[:, 0]
        - 0.7 * X[:, 2]
        + A * (1.1 + 1.6 * X[:, 1])
        + rng.normal(scale=0.45, size=n)
    )
    t_ev = rng.exponential(
        scale=1.0 / np.exp(-0.5 + 0.4 * X[:, 0] - A * (0.4 + 0.65 * X[:, 1])),
        size=n,
    )
    t_ce = rng.uniform(0.65, 2.5, size=n)
    H = 1.0
    t_obs = np.minimum(np.minimum(t_ev, t_ce), H)
    ev_ind = ((t_ev <= t_ce) & (t_ev < H)).astype(np.int8)

    fnames = tuple(f"x_{j}" for j in range(d))
    st_bin = FactualStudy(
        study_id="syn_bin",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=A,
        Y_ctx=Y_bin,
        n_q=nq,
        X_manual_ctx=X,
        X_manual_q=Xq,
        manual_feature_names=fnames,
    )
    st_con = FactualStudy(
        study_id="syn_con",
        outcome_type="continuous",
        modality="tabular_only",
        A_ctx=A,
        Y_ctx=Y_con,
        n_q=nq,
        X_manual_ctx=X,
        X_manual_q=Xq,
        manual_feature_names=fnames,
    )
    st_rmst = FactualStudy(
        study_id="syn_rmst",
        outcome_type="rmst",
        modality="tabular_only",
        A_ctx=A,
        Y_ctx=t_obs,
        n_q=nq,
        X_manual_ctx=X,
        X_manual_q=Xq,
        manual_feature_names=fnames,
        event_time_ctx=t_obs,
        event_indicator_ctx=ev_ind,
        rmst_horizon=H,
    )
    return st_bin, st_con, st_rmst


class _DeterministicMockNoteEmbedder:
    """Fast, deterministic, row-independent mock note embedder (8-dim SHA-256 projection)."""

    model_name_or_path = "mock_note_embedder"
    device = "cpu"
    encoder_fingerprint = "mock_note_v1"

    def __init__(self, dim: int = 8) -> None:
        self.dim = int(dim)

    def _vec(self, text: str) -> np.ndarray:
        dig = hashlib.sha256(str(text).encode("utf-8")).digest()
        raw = np.frombuffer(dig[: self.dim * 2], dtype=np.uint16).astype(np.float64)
        v = (raw / 32767.5) - 1.0
        nrm = float(np.linalg.norm(v))
        return v / max(nrm, 1e-12)

    def __call__(self, texts):
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim), dtype=np.float64)

    def encode_texts(self, texts):
        arr = self.__call__(texts)
        return arr, np.ones(len(texts), dtype=np.float64)


class _DeterministicMockNumericEmbedder:
    """Fast, deterministic, row-independent mock [MASK] template encoder."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = int(dim)

    def _vec(self, tpl: str) -> np.ndarray:
        dig = hashlib.sha256(f"num::{tpl}".encode("utf-8")).digest()
        raw = np.frombuffer(dig[: self.dim * 2], dtype=np.uint16).astype(np.float64)
        v = (raw / 32767.5) - 1.0
        nrm = float(np.linalg.norm(v))
        return v / max(nrm, 1e-12)

    def encode_histories_split(self, histories) -> EncodedMentionSet:
        parsed = [parse_patient_numeric_mentions(h) for h in histories]
        uniq_anchors = sorted({(m.template, m.slot_idx, m.unit_family) for ms in parsed for m in ms})
        a_to_id = {a: i for i, a in enumerate(uniq_anchors)}
        if not uniq_anchors:
            return EncodedMentionSet(
                unique_anchors=(),
                unique_embs=np.zeros((0, self.dim), dtype=np.float64),
                patient_ids=np.zeros(0, dtype=np.int64),
                anchor_ids=np.zeros(0, dtype=np.int64),
                values=np.zeros(0, dtype=np.float64),
                note_days=np.zeros(0, dtype=np.float64),
                note_pos=np.zeros(0, dtype=np.float64),
                n_patients=len(histories),
                embed_dim=self.dim,
                n_unique_templates=0,
            )
        embs = np.vstack([self._vec(a[0]) for a in uniq_anchors])
        pids, aids, vals, days, poss = [], [], [], [], []
        for pi, ms in enumerate(parsed):
            for m in ms:
                pids.append(pi)
                aids.append(a_to_id[(m.template, m.slot_idx, m.unit_family)])
                vals.append(float(m.value))
                days.append(float(m.note_day))
                poss.append(float(m.note_pos))
        return EncodedMentionSet(
            unique_anchors=tuple(uniq_anchors),
            unique_embs=embs,
            patient_ids=np.asarray(pids, dtype=np.int64),
            anchor_ids=np.asarray(aids, dtype=np.int64),
            values=np.asarray(vals, dtype=np.float64),
            note_days=np.asarray(days, dtype=np.float64),
            note_pos=np.asarray(poss, dtype=np.float64),
            n_patients=len(histories),
            embed_dim=self.dim,
            n_unique_templates=len({a[0] for a in uniq_anchors}),
        )

    def prepare_study_cache(self, study: FactualStudy) -> NumericStudyCache:
        ctx_m = self.encode_histories_split(study.histories_ctx or ())
        q_m = self.encode_histories_split(study.histories_q or ())
        return NumericStudyCache(
            ctx=ctx_m,
            query=q_m,
            active=bool(ctx_m.n_unique_templates > 0),
            model_path="mock_numeric_embedder",
            weights_sha256=None,
            device_used="cpu",
            fallback_reason=None if ctx_m.n_unique_templates > 0 else "no_numeric_mentions_in_notes",
        )


def _make_multimodal_study(seed: int = 101, n: int = 150, nq: int = 14) -> FactualStudy:
    rng = np.random.default_rng(seed)
    X_all = rng.normal(size=(n + nq, 4))
    hists = []
    for i in range(n + nq):
        z0 = float(X_all[i, 0])
        z1 = float(X_all[i, 1])
        biom = round(50.0 + 18.0 * z0 + float(rng.normal(scale=2.0)), 1)
        sev = "elevated burden" if z1 > 0.2 else "stable baseline"
        notes = (
            PatientNote(
                day=-40.0,
                note_type="progress",
                text=f"Baseline panel shows {sev}. Index marker {biom:.1f} mg/dL recorded.",
            ),
            PatientNote(
                day=-5.0,
                note_type="consult",
                text=f"Followup visit confirms {sev}. Repeat marker {biom + 1.5:.1f} mg/dL.",
            ),
        )
        labs = {"lab_a": ((-30.0, float(10.0 + 2.0 * z0)), (-3.0, float(10.5 + 2.2 * z0)))}
        vitals = {"hr": ((-10.0, float(72.0 + 5.0 * z1)),)}
        pros = {"fatigue": ((-7.0, float(3.0 + z1)),)}
        encs = (
            PatientEncounter(day=-45.0, setting="OP", icd10cm=("C50.9",), cpt=("99214",)),
            PatientEncounter(day=-7.0, setting="ED" if z0 > 0.5 else "OP", icd10cm=("C50.9",), cpt=("99214",)),
        )
        hists.append(PatientHistory(labs=labs, vitals=vitals, notes=notes, pros=pros, encounters=encs))

    X_ctx, X_q = X_all[:n], X_all[n:]
    h_ctx, h_q = tuple(hists[:n]), tuple(hists[n:])
    e = 1.0 / (1.0 + np.exp(-(0.45 * X_ctx[:, 0] - 0.3 * X_ctx[:, 1])))
    A = (rng.uniform(size=n) < e).astype(np.int8)
    Y = (
        rng.uniform(size=n)
        < 1.0 / (1.0 + np.exp(-(0.5 * X_ctx[:, 0] + 0.4 * X_ctx[:, 1] + A * (0.4 + 0.7 * X_ctx[:, 0]))))
    ).astype(np.float64)
    return FactualStudy(
        study_id="syn_mm_bin",
        outcome_type="binary",
        modality="multimodal",
        A_ctx=A,
        Y_ctx=Y,
        n_q=nq,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
        manual_feature_names=("m0", "m1", "m2", "m3"),
        histories_ctx=h_ctx,
        histories_q=h_q,
    )


def _assert_preds_match(p_ref, p_got, *, tol: float = 1e-7, check_masks: bool = True) -> None:
    assert p_ref.extra.get("abstained") == p_got.extra.get("abstained")
    assert p_ref.extra.get("abstention_reason") == p_got.extra.get("abstention_reason")
    if p_ref.extra.get("abstained") and p_ref.extra.get("point_estimate_withheld"):
        assert np.all(np.isnan(p_got.mu0))
        assert np.all(np.isnan(p_got.mu1))
        assert np.all(np.isnan(p_got.cate))
        assert np.isnan(p_got.ate)
        assert np.isnan(p_got.ate_se)
    else:
        assert float(np.max(np.abs(p_ref.mu0 - p_got.mu0))) <= tol
        assert float(np.max(np.abs(p_ref.mu1 - p_got.mu1))) <= tol
        assert float(np.max(np.abs(p_ref.cate - p_got.cate))) <= tol
        assert abs(p_ref.ate - p_got.ate) <= 1e-11
        assert abs(p_ref.ate_se - p_got.ate_se) <= 1e-11
        assert abs(p_ref.ate_ci_low - p_got.ate_ci_low) <= 1e-11
        assert abs(p_ref.ate_ci_high - p_got.ate_ci_high) <= 1e-11
    assert p_ref.propensity_q is not None and p_got.propensity_q is not None
    assert float(np.max(np.abs(p_ref.propensity_q - p_got.propensity_q))) <= tol
    if check_masks:
        for mk in (
            "query_positivity_supported",
            "query_structural_supported",
            "followup_unsupported_query_mask",
            "unseen_modality_capture_query_mask",
            "unseen_encounter_feed_query_mask",
        ):
            if mk in p_ref.extra and p_ref.extra[mk] is not None:
                assert p_got.extra.get(mk) == p_ref.extra[mk], f"Mask mismatch on {mk}"


# ---------------------------------------------------------------------------
# 1. Exact Parity Across Binary / Continuous / RMST & V35_BASE / R9 / R10
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("outcome_idx", [0, 1, 2], ids=["binary", "continuous", "rmst"])
@pytest.mark.parametrize("variant", ["default", "v35_base", "round9", "round10"])
def test_parity_and_save_load_roundtrip(tmp_path: Path, outcome_idx: int, variant: str) -> None:
    st = _make_tabular_studies(seed=42, n=160, nq=14, d=6)[outcome_idx]
    if variant == "default":
        est = UnifiedCausalPipelineV35(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1)
    elif variant == "v35_base":
        est = UnifiedCausalPipelineV35.v35_base(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1)
    elif variant == "round9":
        est = UnifiedCausalPipelineV35.round9_unified(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1)
    else:
        est = UnifiedCausalPipelineV35.round10_unified(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1)

    p_fp = est.fit_predict(st, seed=7)
    est.fit(st, seed=7)
    q = QueryCohort.from_study(st)
    p_fit = est.predict(q)
    _assert_preds_match(p_fp, p_fit, tol=1e-7)

    # Atomic .zip round-trip
    zp = tmp_path / f"{variant}_{st.outcome_type}.zip"
    saved_p = est.save(zp)
    assert saved_p == zp and zp.is_file()
    est_zip = UnifiedCausalPipelineV35.load(zp)
    p_zip = est_zip.predict(q)
    _assert_preds_match(p_fit, p_zip, tol=0.0)
    p_zip.validate(
        n_q=st.n_q,
        outcome_type=st.outcome_type,
        horizon=st.rmst_horizon,
        allow_saved_model_summary=True,
    )

    # Directory mode round-trip on round10
    if variant == "round10":
        dp = tmp_path / f"{variant}_{st.outcome_type}_dir"
        est.save(dp, as_directory=True)
        assert dp.is_dir()
        est_dir = UnifiedCausalPipelineV35.load(dp)
        p_dir = est_dir.predict(q)
        _assert_preds_match(p_fit, p_dir, tol=0.0)


# ---------------------------------------------------------------------------
# 2. Multimodal Parity (Notes + Labs + Vitals + PROs + Encounters + NumKM)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exclude_cadence", [False, True], ids=["with_cadence", "exclude_cadence"])
def test_multimodal_parity_and_external_embedder_policy(tmp_path: Path, exclude_cadence: bool) -> None:
    st = _make_multimodal_study(seed=101, n=150, nq=12)
    note_emb = _DeterministicMockNoteEmbedder(dim=8)
    num_emb = _DeterministicMockNumericEmbedder(dim=8)
    est = UnifiedCausalPipelineV35.round10_unified(
        n_folds=3,
        use_neural_text=True,
        note_embedder=note_emb,
        use_neural_numeric=True,
        numeric_embedder=num_emb,
        exclude_cadence=exclude_cadence,
        n_fold_jobs=1,
    )

    p_fp = est.fit_predict(st, seed=11)
    est.fit(st, seed=11)
    q = QueryCohort.from_study(st)
    p_fit = est.predict(q)
    _assert_preds_match(p_fp, p_fit, tol=1e-7)

    # Must refuse saving external custom embedder by default
    zp = tmp_path / f"mm_cad{int(exclude_cadence)}.zip"
    with pytest.raises(ValueError, match="external custom"):
        est.save(zp)

    est.save(zp, allow_external_embedders=True)

    # Must refuse loading external custom embedder without opt-in or without embedder instances
    with pytest.raises(ValueError, match="external custom"):
        UnifiedCausalPipelineV35.load(zp)
    with pytest.raises(ValueError, match="note_embedder"):
        UnifiedCausalPipelineV35.load(zp, allow_external_embedders=True)

    est_loaded = UnifiedCausalPipelineV35.load(
        zp,
        allow_external_embedders=True,
        note_embedder=note_emb,
        numeric_embedder=num_emb,
    )
    p_loaded = est_loaded.predict(q)
    _assert_preds_match(p_fit, p_loaded, tol=0.0)
    p_loaded.validate(
        n_q=st.n_q,
        outcome_type="binary",
        allow_saved_model_summary=True,
    )


# ---------------------------------------------------------------------------
# 3. Abstained States (Pre-Fit Regime A, Positivity Regime B/C, RMST Follow-Up)
# ---------------------------------------------------------------------------


def test_abstained_prefit_positivity_and_rmst_followup_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)

    # (a) Pre-fit Regime A: too few treated rows for CV
    n_sp, nq_sp = 30, 8
    X_sp = rng.normal(size=(n_sp, 4))
    Xq_sp = rng.normal(size=(nq_sp, 4))
    A_sp = np.zeros(n_sp, dtype=np.int8)
    A_sp[:3] = 1
    Y_sp = rng.binomial(1, 0.4, size=n_sp).astype(np.float64)
    st_sp = FactualStudy(
        study_id="ab_prefit", outcome_type="binary", modality="tabular_only",
        A_ctx=A_sp, Y_ctx=Y_sp, n_q=nq_sp, X_manual_ctx=X_sp, X_manual_q=Xq_sp,
    )
    est_a = UnifiedCausalPipelineV35.round10_unified(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1)
    p_fp_a = est_a.fit_predict(st_sp, seed=3)
    assert p_fp_a.extra["abstained"] is True
    est_a.fit(st_sp, seed=3)
    p_fit_a = est_a.predict(QueryCohort.from_study(st_sp))
    _assert_preds_match(p_fp_a, p_fit_a, tol=1e-12)
    zp_a = tmp_path / "ab_a.zip"
    est_a.save(zp_a)
    p_ld_a = UnifiedCausalPipelineV35.load(zp_a).predict(QueryCohort.from_study(st_sp))
    _assert_preds_match(p_fit_a, p_ld_a, tol=0.0)
    p_ld_a.validate(n_q=nq_sp, outcome_type="binary", allow_saved_model_summary=True)

    # (b) Post-fit Positivity Abstention (discrete binary zero-arm stratum -> Regime B/C)
    n_pos, nq_pos = 180, 12
    X_pos = rng.normal(size=(n_pos, 4))
    X_pos[:, 0] = (rng.uniform(size=n_pos) < 0.35).astype(np.float64)
    Xq_pos = rng.normal(size=(nq_pos, 4))
    Xq_pos[:, 0] = np.array([1.0, 0.0] * (nq_pos // 2), dtype=np.float64)
    A_pos = np.where(X_pos[:, 0] == 1.0, 1, rng.binomial(1, 0.5, size=n_pos)).astype(np.int8)
    Y_pos = rng.binomial(1, 0.4 + 0.2 * A_pos, size=n_pos).astype(np.float64)
    st_pos = FactualStudy(
        study_id="ab_pos", outcome_type="binary", modality="tabular_only",
        A_ctx=A_pos, Y_ctx=Y_pos, n_q=nq_pos, X_manual_ctx=X_pos, X_manual_q=Xq_pos,
    )
    est_p = UnifiedCausalPipelineV35.round10_unified(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1)
    p_fp_p = est_p.fit_predict(st_pos, seed=5)
    assert p_fp_p.extra["abstained"] is True
    assert p_fp_p.extra["abstention_reason"] == "treatment_positivity_violation"
    est_p.fit(st_pos, seed=5)
    p_fit_p = est_p.predict(QueryCohort.from_study(st_pos))
    _assert_preds_match(p_fp_p, p_fit_p, tol=1e-7)
    # Unsupported query rows (X[:,0]==1) must be accurately flagged as False!
    assert p_fit_p.extra["query_positivity_supported"] == p_fp_p.extra["query_positivity_supported"]
    assert not all(p_fit_p.extra["query_positivity_supported"])
    zp_p = tmp_path / "ab_pos.zip"
    est_p.save(zp_p)
    p_ld_p = UnifiedCausalPipelineV35.load(zp_p).predict(QueryCohort.from_study(st_pos))
    _assert_preds_match(p_fit_p, p_ld_p, tol=0.0)
    p_ld_p.validate(n_q=nq_pos, outcome_type="binary", allow_saved_model_summary=True)

    # (c) RMST Follow-Up Abstention (all arm1 rows censored before 0.5 * H)
    n_rm, nq_rm = 140, 10
    X_rm = rng.normal(size=(n_rm, 4))
    Xq_rm = rng.normal(size=(nq_rm, 4))
    A_rm = rng.binomial(1, 0.5, size=n_rm).astype(np.int8)
    t_rm = np.where(A_rm == 1, rng.uniform(0.1, 0.45, size=n_rm), rng.uniform(0.2, 1.0, size=n_rm))
    ev_rm = np.where(A_rm == 1, 0, rng.binomial(1, 0.5, size=n_rm)).astype(np.int8)
    st_rm = FactualStudy(
        study_id="ab_rmst_fu", outcome_type="rmst", modality="tabular_only",
        A_ctx=A_rm, Y_ctx=t_rm, n_q=nq_rm, X_manual_ctx=X_rm, X_manual_q=Xq_rm,
        event_time_ctx=t_rm, event_indicator_ctx=ev_rm, rmst_horizon=1.0,
    )
    est_r = UnifiedCausalPipelineV35.round10_unified(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1)
    p_fp_r = est_r.fit_predict(st_rm, seed=9)
    assert p_fp_r.extra["abstained"] is True
    est_r.fit(st_rm, seed=9)
    p_fit_r = est_r.predict(QueryCohort.from_study(st_rm))
    _assert_preds_match(p_fp_r, p_fit_r, tol=1e-12)
    zp_r = tmp_path / "ab_rmst.zip"
    est_r.save(zp_r)
    p_ld_r = UnifiedCausalPipelineV35.load(zp_r).predict(QueryCohort.from_study(st_rm))
    _assert_preds_match(p_fit_r, p_ld_r, tol=0.0)
    p_ld_r.validate(n_q=nq_rm, outcome_type="rmst", horizon=1.0, allow_saved_model_summary=True)


def test_regime_c_conditional_rmst_followup_wall_parity_and_save_load(tmp_path: Path) -> None:
    """AUD10-M2-P1-03: Regime C conditional RMST wall (no prespecified strata) matches fit_predict bit-exact."""
    # Build a clean multimodal manual x note conjunction RMST wall (marginal_failed=False, conditional_failed=True)
    rng = np.random.default_rng(105)
    n_ctx, n_q, H = 480, 20, 365.0
    X_ctx = rng.normal(size=(n_ctx, 6))
    X_q = rng.normal(size=(n_q, 6))
    # Ensure mixed wall & complement query rows
    X_q[:6, 0] = rng.uniform(1.5, 2.5, size=6)
    X_q[6:, 0] = rng.uniform(-1.5, 0.2, size=n_q - 6)
    A_ctx = rng.binomial(1, 0.5, size=n_ctx).astype(np.int8)
    in_wall_ctx = X_ctx[:, 0] > 1.15
    in_wall_q = X_q[:, 0] > 1.15

    def _mk_hists(flags: np.ndarray) -> tuple[PatientHistory, ...]:
        out: list[PatientHistory] = []
        for f in flags:
            txt = (
                "Baseline staging complete. Patient transferred to satellite clinic."
                if bool(f)
                else "Baseline staging complete. Patient followed at primary oncology center."
            )
            out.append(PatientHistory(notes=(PatientNote(day=-5.0, note_type="oncology", text=txt),)))
        return tuple(out)

    h_ctx = _mk_hists(in_wall_ctx)
    h_q = _mk_hists(in_wall_q)
    t_ev = rng.exponential(scale=520.0, size=n_ctx)
    c_comp = rng.exponential(scale=900.0, size=n_ctx)
    c_wall = rng.uniform(0.25 * H, 0.62 * H, size=n_ctx)
    c_time = np.where((A_ctx == 1) & in_wall_ctx, c_wall, c_comp)
    obs_t = np.minimum(np.minimum(t_ev, c_time), H)
    ev_ind = ((t_ev <= c_time) & (t_ev < H)).astype(np.int8)
    st = FactualStudy(
        study_id="regime_c_cond_wall_parity",
        outcome_type="rmst",
        modality="multimodal",
        A_ctx=A_ctx,
        Y_ctx=obs_t,
        n_q=n_q,
        X_manual_ctx=X_ctx,
        X_manual_q=X_q,
        histories_ctx=h_ctx,
        histories_q=h_q,
        event_time_ctx=obs_t,
        event_indicator_ctx=ev_ind,
        rmst_horizon=H,
    )
    est = UnifiedCausalPipelineV35.round10_unified(
        n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    )
    p_fp = est.fit_predict(st, seed=17)
    assert p_fp.extra["abstained"] is True
    assert p_fp.extra["abstention_reason"] == "insufficient_conditional_followup_support"
    fu_fp = p_fp.extra["followup_unsupported_query_mask"]
    qs_fp = p_fp.extra["query_structural_supported"]
    assert isinstance(fu_fp, list) and any(fu_fp) and not all(fu_fp)

    est.fit(st, seed=17)
    qc = QueryCohort.from_study(st)
    p_fit = est.predict(qc)
    _assert_preds_match(p_fp, p_fit, tol=1e-12)
    assert p_fit.extra["followup_unsupported_query_mask"] == fu_fp
    assert p_fit.extra["query_structural_supported"] == qs_fp
    assert p_fit.extra["n_followup_unsupported_queries"] == p_fp.extra["n_followup_unsupported_queries"]

    zp = tmp_path / "regime_c_wall.zip"
    est.save(zp)
    with zipfile.ZipFile(zp, "r") as zf:
        raw_m = zf.read("manifest.json").decode("utf-8")
        json.loads(raw_m, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))
        assert "Y_ctx" not in raw_m and "A_ctx" not in raw_m and "internal_count" not in raw_m
    loaded = UnifiedCausalPipelineV35.load(zp)
    p_ld = loaded.predict(qc)
    _assert_preds_match(p_fit, p_ld, tol=0.0)
    assert p_ld.extra["followup_unsupported_query_mask"] == fu_fp
    assert p_ld.extra["query_structural_supported"] == qs_fp
    p_ld.validate(n_q=n_q, outcome_type="rmst", horizon=H, allow_saved_model_summary=True)

    # Exact row-independence (singleton query == batched query)
    for qi in (0, 2, 10, n_q - 1):
        qc1 = QueryCohort(X_manual=X_q[qi : qi + 1], histories=h_q[qi : qi + 1])
        p1 = loaded.predict(qc1)
        assert p1.extra["followup_unsupported_query_mask"] == [fu_fp[qi]]
        assert p1.extra["query_structural_supported"] == [qs_fp[qi]]


# ---------------------------------------------------------------------------
# 4. Row Independence, Order Equivariance, Determinism & Immutability
# ---------------------------------------------------------------------------


def test_row_independence_order_determinism_immutability_and_zero_query_contact() -> None:
    _, st_con, _ = _make_tabular_studies(seed=55, n=160, nq=10, d=6)
    tc = TrainingCohort(
        study_id=st_con.study_id,
        outcome_type="continuous",
        modality="tabular_only",
        A_ctx=st_con.A_ctx.copy(),
        Y_ctx=st_con.Y_ctx.copy(),
        X_manual_ctx=st_con.X_manual_ctx.copy(),
        manual_feature_names=st_con.manual_feature_names,
    )
    est1 = UnifiedCausalPipelineV35.round10_unified(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1)
    est1.fit(tc, seed=13)

    # Mutate caller training arrays AFTER .fit()
    tc.X_manual_ctx[:] = 999.0
    tc.Y_ctx[:] = -999.0

    # Fit second estimator from FactualStudy with WILDLY different query rows -> must be 0.0 identical!
    st_shifted_q = FactualStudy(
        study_id=st_con.study_id,
        outcome_type="continuous",
        modality="tabular_only",
        A_ctx=st_con.A_ctx,
        Y_ctx=st_con.Y_ctx,
        n_q=st_con.n_q,
        X_manual_ctx=st_con.X_manual_ctx,
        X_manual_q=st_con.X_manual_q * 50.0 + 100.0,
        manual_feature_names=st_con.manual_feature_names,
    )
    est2 = UnifiedCausalPipelineV35.round10_unified(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1)
    est2.fit(st_shifted_q, seed=13)

    Xq = st_con.X_manual_q.copy()
    p_batch1 = est1.predict(Xq)
    p_batch2 = est2.predict(Xq)
    _assert_preds_match(p_batch1, p_batch2, tol=0.0)

    # Repeat-call determinism
    p_repeat = est1.predict(Xq)
    _assert_preds_match(p_batch1, p_repeat, tol=0.0)

    # Exact row-independence: single-patient predict == batch[i]
    for i in range(len(Xq)):
        p_single = est1.predict(Xq[i : i + 1])
        assert abs(float(p_single.mu0[0]) - float(p_batch1.mu0[i])) <= 1e-12
        assert abs(float(p_single.mu1[0]) - float(p_batch1.mu1[i])) <= 1e-12
        assert abs(float(p_single.cate[0]) - float(p_batch1.cate[i])) <= 1e-12
        assert abs(float(p_single.propensity_q[0]) - float(p_batch1.propensity_q[i])) <= 1e-12

    # Exact permutation equivariance
    perm = np.array([7, 2, 9, 0, 5, 1, 8, 3, 6, 4], dtype=np.int64)
    p_perm = est1.predict(Xq[perm])
    assert float(np.max(np.abs(p_perm.mu0 - p_batch1.mu0[perm]))) <= 1e-12
    assert float(np.max(np.abs(p_perm.mu1 - p_batch1.mu1[perm]))) <= 1e-12
    assert float(np.max(np.abs(p_perm.cate - p_batch1.cate[perm]))) <= 1e-12


# ---------------------------------------------------------------------------
# 5. Direct PureCausalForestPredictor Parity vs Live econml.grf.CausalForest
# ---------------------------------------------------------------------------


def test_pure_causal_forest_predictor_exact_parity_vs_econml() -> None:
    econml_grf = pytest.importorskip("econml.grf")
    rng = np.random.default_rng(123)
    X_tr = rng.normal(size=(240, 5))
    T_tr = rng.normal(size=(240, 1))
    Y_tr = (0.7 + 1.2 * X_tr[:, 0] - 0.5 * X_tr[:, 1]) * T_tr[:, 0] + rng.normal(scale=0.3, size=240)
    X_q = rng.normal(size=(30, 5))

    cf = econml_grf.CausalForest(
        n_estimators=24,
        min_samples_leaf=8,
        honest=True,
        subforest_size=4,
        n_jobs=1,
        random_state=17,
    )
    cf.fit(X_tr, T_tr, Y_tr)
    cf_neg = econml_grf.CausalForest(
        n_estimators=24,
        min_samples_leaf=8,
        honest=True,
        subforest_size=4,
        n_jobs=1,
        random_state=17,
    )
    cf_neg.fit(X_tr, -T_tr, Y_tr)
    live_preds = 0.5 * (
        np.asarray(cf.predict(X_q), dtype=np.float64).reshape(-1)
        - np.asarray(cf_neg.predict(X_q), dtype=np.float64).reshape(-1)
    )

    pure = PureCausalForestPredictor(
        cf_pos=PackedGRFForest.from_econml_cf(cf),
        cf_neg=PackedGRFForest.from_econml_cf(cf_neg),
    )
    pure_preds = pure.predict_matrix(X_q)
    assert float(np.max(np.abs(live_preds - pure_preds))) < 1e-12

    # Verify zero-pickle encode/decode round-trip
    aw = _ArrayStoreWriter()
    lw = _LGBStoreWriter()
    enc = _enc_predictor(pure, aw, lw)
    dec = _dec_predictor(enc, aw.arrays, lw.models)
    dec_preds = dec.predict_matrix(X_q)
    assert float(np.max(np.abs(pure_preds - dec_preds))) == 0.0


# ---------------------------------------------------------------------------
# 6. Privacy & Fail-Closed Security Hardening
# ---------------------------------------------------------------------------


def test_privacy_zero_n_ctx_arrays_and_security_tamper_rejection(tmp_path: Path) -> None:
    st_bin, _, _ = _make_tabular_studies(seed=88, n=160, nq=10, d=6)
    est = UnifiedCausalPipelineV35.round10_unified(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1)
    est.fit(st_bin, seed=19)
    zp = tmp_path / "secure_model.zip"
    est.save(zp)

    # 1. Inspect archive contents for zero n_ctx leakage & strict RFC-8259 JSON
    with zipfile.ZipFile(zp, "r") as zf:
        assert set(zf.namelist()) == {"manifest.json", "arrays.npz", "lgb_models.json"}
        manifest_raw = zf.read("manifest.json").decode("utf-8")
        lgb_raw = zf.read("lgb_models.json").decode("utf-8")
        npz_raw = zf.read("arrays.npz")

    def _reject_const(tok: str):
        raise ValueError(f"Non-standard JSON token {tok}")

    manifest = json.loads(manifest_raw, parse_constant=_reject_const)
    json.loads(lgb_raw, parse_constant=_reject_const)
    extra_disk = manifest["state"]["base_extra_template"]
    assert "_oof_audit_arrays" not in extra_disk
    assert extra_disk.get("ctx_mu0_proj") is None
    assert extra_disk.get("ctx_mu1_proj") is None
    assert extra_disk.get("ctx_cate_proj") is None
    assert "Y_ctx" not in manifest_raw and "A_ctx" not in manifest_raw
    # Default strict CausalPrediction.validate() (allow_saved_model_summary=False) must still reject loaded R9 summary!
    est_loaded = UnifiedCausalPipelineV35.load(zp)
    p_loaded = est_loaded.predict(QueryCohort.from_study(st_bin))
    p_loaded.validate(n_q=st_bin.n_q, outcome_type="binary", allow_saved_model_summary=True)
    with pytest.raises(ValueError, match="ctx_mu0_proj"):
        p_loaded.validate(n_q=st_bin.n_q, outcome_type="binary", allow_saved_model_summary=False)

    # 2. Tampered arrays.npz -> SHA-256 mismatch
    bad_arr_zip = tmp_path / "tamper_arr.zip"
    with zipfile.ZipFile(bad_arr_zip, "w") as zf:
        zf.writestr("manifest.json", manifest_raw.encode("utf-8"))
        zf.writestr("arrays.npz", npz_raw[:-1] + bytes([npz_raw[-1] ^ 0xFF]))
        zf.writestr("lgb_models.json", lgb_raw.encode("utf-8"))
    with pytest.raises(ValueError, match="arrays.npz SHA-256 mismatch"):
        UnifiedCausalPipelineV35.load(bad_arr_zip)

    # 3. Tampered lgb_models.json -> SHA-256 mismatch
    bad_lgb_zip = tmp_path / "tamper_lgb.zip"
    with zipfile.ZipFile(bad_lgb_zip, "w") as zf:
        zf.writestr("manifest.json", manifest_raw.encode("utf-8"))
        zf.writestr("arrays.npz", npz_raw)
        zf.writestr("lgb_models.json", (lgb_raw + " ").encode("utf-8"))
    with pytest.raises(ValueError, match="lgb_models.json SHA-256 mismatch"):
        UnifiedCausalPipelineV35.load(bad_lgb_zip)

    # 4. Bad format_version -> rejected
    bad_ver_m = dict(manifest)
    bad_ver_m["format_version"] = "oci_causal_v999"
    bad_ver_zip = tmp_path / "bad_ver.zip"
    with zipfile.ZipFile(bad_ver_zip, "w") as zf:
        zf.writestr("manifest.json", json.dumps(bad_ver_m).encode("utf-8"))
        zf.writestr("arrays.npz", npz_raw)
        zf.writestr("lgb_models.json", lgb_raw.encode("utf-8"))
    with pytest.raises(ValueError, match="format_version"):
        UnifiedCausalPipelineV35.load(bad_ver_zip)

    def _write_mutated_zip(target_zp: Path, mut_m: dict, *, rehash_state: bool = True, npz_b: bytes = npz_raw, lgb_b: bytes = lgb_raw.encode("utf-8")) -> Path:
        m_copy = json.loads(json.dumps(mut_m))
        if rehash_state and isinstance(m_copy.get("state"), dict):
            m_copy["state_sha256"] = _canonical_json_sha256(m_copy["state"])
        m_copy["arrays_sha256"] = hashlib.sha256(npz_b).hexdigest() if npz_b is not npz_raw else m_copy["arrays_sha256"]
        m_copy["lgb_models_sha256"] = hashlib.sha256(lgb_b).hexdigest() if lgb_b != lgb_raw.encode("utf-8") else m_copy["lgb_models_sha256"]
        with zipfile.ZipFile(target_zp, "w") as zf:
            zf.writestr("manifest.json", json.dumps(m_copy).encode("utf-8"))
            zf.writestr("arrays.npz", npz_b)
            zf.writestr("lgb_models.json", lgb_b)
        return target_zp

    # 5. Disallowed estimator_class -> rejected (both without & with updated state_sha256!)
    bad_cls_m = json.loads(manifest_raw)
    bad_cls_m["state"]["estimator_class"] = "os.system"
    with pytest.raises(ValueError, match="state_sha256 mismatch"):
        UnifiedCausalPipelineV35.load(_write_mutated_zip(tmp_path / "bad_cls_unhashed.zip", bad_cls_m, rehash_state=False))
    with pytest.raises(ValueError, match="estimator_class"):
        UnifiedCausalPipelineV35.load(_write_mutated_zip(tmp_path / "bad_cls.zip", bad_cls_m, rehash_state=True))

    # 6. ZipSlip member -> rejected
    slip_zip = tmp_path / "zipslip.zip"
    with zipfile.ZipFile(slip_zip, "w") as zf:
        zf.writestr("manifest.json", manifest_raw.encode("utf-8"))
        zf.writestr("arrays.npz", npz_raw)
        zf.writestr("lgb_models.json", lgb_raw.encode("utf-8"))
        zf.writestr("../escape.txt", b"evil")
    with pytest.raises(ValueError, match="Unsafe zip member"):
        UnifiedCausalPipelineV35.load(slip_zip)

    # 7. Duplicate member -> rejected
    dup_zip = tmp_path / "dup.zip"
    with zipfile.ZipFile(dup_zip, "w") as zf:
        zf.writestr("manifest.json", manifest_raw.encode("utf-8"))
        zf.writestr("manifest.json", manifest_raw.encode("utf-8"))
        zf.writestr("arrays.npz", npz_raw)
        zf.writestr("lgb_models.json", lgb_raw.encode("utf-8"))
    with pytest.raises(ValueError, match="duplicate"):
        UnifiedCausalPipelineV35.load(dup_zip)

    # 8. Subclass mismatch check (loading V35 archive via NestedSmallBaseline.load fails closed)
    with pytest.raises(TypeError, match="not a subclass"):
        NestedSmallBaseline.load(zp)

    # 9. Dual R9-02 encoder checksum verification
    enc_dir = tmp_path / "fake_encoder"
    enc_dir.mkdir()
    (enc_dir / "model.safetensors").write_bytes(b"fake_weights_v1")
    (enc_dir / "tokenizer.json").write_text('{"vocab": {"a": 0}}', encoding="utf-8")
    (enc_dir / "tokenizer_config.json").write_text('{"model_max_length": 256}', encoding="utf-8")
    from oci.swarm_pipeline.neural_numeric import compute_encoder_weights_sha256, compute_tokenizer_sha256

    prov = NeuralEncoderProvenance(
        active=True,
        role="note",
        model_path=str(enc_dir),
        weights_sha256=compute_encoder_weights_sha256(enc_dir),
        tokenizer_bundle_sha256=compute_tokenizer_sha256(enc_dir),
        tokenizer_json_sha256=compute_single_file_tokenizer_sha256(enc_dir),
        external_custom=False,
    )
    assert verify_and_resolve_encoder_dir(prov) == str(enc_dir)
    # Nulling out any required checksum while verify_checksums=True -> fail closed!
    for field_null, pat in (
        ("weights_sha256", "weights_sha256"),
        ("tokenizer_bundle_sha256", "tokenizer_bundle_sha256"),
        ("tokenizer_json_sha256", "tokenizer.json SHA-256 mismatch"),
    ):
        prov_null = NeuralEncoderProvenance(
            active=True,
            role="note",
            model_path=str(enc_dir),
            weights_sha256=(None if field_null == "weights_sha256" else prov.weights_sha256),
            tokenizer_bundle_sha256=(
                None if field_null == "tokenizer_bundle_sha256" else prov.tokenizer_bundle_sha256
            ),
            tokenizer_json_sha256=(None if field_null == "tokenizer_json_sha256" else prov.tokenizer_json_sha256),
            external_custom=False,
        )
        with pytest.raises(ValueError, match=pat):
            verify_and_resolve_encoder_dir(prov_null)
    # Tamper tokenizer.json (different size) -> fail closed!
    (enc_dir / "tokenizer.json").write_text('{"vocab": {"a": 1, "tampered": 2}}', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_and_resolve_encoder_dir(prov)

    # 10. Un-allowlisted estimator_config kwarg -> rejected fail-closed!
    bad_cfg_m = json.loads(manifest_raw)
    bad_cfg_m["state"]["estimator_config"]["note_embedder"] = "evil_injected"
    with pytest.raises(ValueError, match="Disallowed estimator_config keys"):
        UnifiedCausalPipelineV35.load(_write_mutated_zip(tmp_path / "bad_cfg_kwarg.zip", bad_cfg_m))

    # 11. Unsupported experimental flag enabled in saved manifest -> rejected fail-closed!
    bad_exp_m = json.loads(manifest_raw)
    bad_exp_m["state"]["estimator_config"]["use_neural_mil"] = True
    with pytest.raises(ValueError, match="unsupported experimental flag"):
        UnifiedCausalPipelineV35.load(_write_mutated_zip(tmp_path / "bad_exp_flag.zip", bad_exp_m))

    # 12. Duplicate JSON key in manifest.json -> rejected fail-closed!
    dup_key_raw = manifest_raw.replace('"format_version":', '"format_version": "dup", "format_version":', 1)
    dup_key_zip = tmp_path / "dup_json_key.zip"
    with zipfile.ZipFile(dup_key_zip, "w") as zf:
        zf.writestr("manifest.json", dup_key_raw.encode("utf-8"))
        zf.writestr("arrays.npz", npz_raw)
        zf.writestr("lgb_models.json", lgb_raw.encode("utf-8"))
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        UnifiedCausalPipelineV35.load(dup_key_zip)

    # 13. Non-abstained saved model with null ate/psi0 -> rejected fail-closed (no silent 0.0)!
    null_ate_m = json.loads(manifest_raw)
    assert null_ate_m["state"]["abstained"] is False
    null_ate_m["state"]["ate"] = None
    with pytest.raises(ValueError, match="Non-abstained saved model requires finite numeric 'ate'"):
        UnifiedCausalPipelineV35.load(_write_mutated_zip(tmp_path / "null_ate.zip", null_ate_m))


def test_aud10_m3_p1_02_strict_state_schema_coupled_inference_npz_and_archive_digest(tmp_path: Path) -> None:
    """AUD10-M3-P1-02: Strict saved-state schema, coupled SE/CI consistency, internal NPZ checks, & archive digest."""
    st_bin, _, _ = _make_tabular_studies(seed=88, n=160, nq=10, d=6)
    est = UnifiedCausalPipelineV35.round10_unified(
        n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    )
    est.fit(st_bin, seed=19)
    zp = tmp_path / "model_p1_02.zip"
    dp = tmp_path / "model_p1_02_dir"
    est.save(zp)
    est.save(dp, as_directory=True)

    # 1. Independently retained archive digest: identical across .zip & directory modes, enforces tamper auth!
    dig_zip = compute_saved_state_digest(zp)
    dig_dir = compute_saved_state_digest(dp)
    assert len(dig_zip) == 64 and dig_zip == dig_dir
    st_ok = load_fitted_state(zp, expected_digest=dig_zip)
    assert st_ok.study_id == st_bin.study_id
    with pytest.raises(ValueError, match="expected_digest"):
        load_fitted_state(zp, expected_digest="not-a-valid-sha256")

    with zipfile.ZipFile(zp, "r") as zf:
        manifest_raw = zf.read("manifest.json").decode("utf-8")
        npz_raw = zf.read("arrays.npz")
        lgb_raw = zf.read("lgb_models.json")
    manifest = json.loads(manifest_raw)

    def _pack(m_obj: dict, *, npz_b: bytes = npz_raw, lgb_b: bytes = lgb_raw, rehash: bool = True, name: str) -> Path:
        mc = json.loads(json.dumps(m_obj))
        mc["arrays_sha256"] = hashlib.sha256(npz_b).hexdigest()
        mc["lgb_models_sha256"] = hashlib.sha256(lgb_b).hexdigest()
        if rehash and isinstance(mc.get("state"), dict):
            mc["state_sha256"] = _canonical_json_sha256(mc["state"])
        out_p = tmp_path / name
        with zipfile.ZipFile(out_p, "w") as zf:
            zf.writestr("manifest.json", json.dumps(mc).encode("utf-8"))
            zf.writestr("arrays.npz", npz_b)
            zf.writestr("lgb_models.json", lgb_b)
        return out_p

    # Schema-valid edit with updated state_sha256 still rejected when expected_digest is pinned!
    m_sid = json.loads(manifest_raw)
    m_sid["state"]["study_id"] = "tampered_study_id"
    zp_sid = _pack(m_sid, name="tamper_sid.zip")
    with pytest.raises(ValueError, match="archive digest mismatch"):
        load_fitted_state(zp_sid, expected_digest=dig_zip)

    # 2. Astra §3.9 Attack A: tampered ate_se = 0.0 (unchanged CI) -> REJECTED!
    m_se0 = json.loads(manifest_raw)
    m_se0["state"]["ate_se"] = 0.0
    with pytest.raises(ValueError, match="ate_se"):
        UnifiedCausalPipelineV35.load(_pack(m_se0, name="tamper_se0.zip"))

    # 3. Astra §3.9 Attack B: tampered collapsed CI = [ate, ate] (unchanged ate_se) -> REJECTED!
    m_ci0 = json.loads(manifest_raw)
    m_ci0["state"]["ate_ci_low"] = m_ci0["state"]["ate"]
    m_ci0["state"]["ate_ci_high"] = m_ci0["state"]["ate"]
    with pytest.raises(ValueError, match="ATE CI"):
        UnifiedCausalPipelineV35.load(_pack(m_ci0, name="tamper_ci0.zip"))

    # 4. Coordinated Attack C: BOTH ate_se = 0.0 AND CI = [ate, ate] -> STILL REJECTED!
    m_both = json.loads(manifest_raw)
    m_both["state"]["ate_se"] = 0.0
    m_both["state"]["ate_ci_low"] = m_both["state"]["ate"]
    m_both["state"]["ate_ci_high"] = m_both["state"]["ate"]
    with pytest.raises(ValueError, match="ate_se"):
        UnifiedCausalPipelineV35.load(_pack(m_both, name="tamper_both.zip"))

    # 5. Coordinated Attack D: inflated ate_se with matching CI -> REJECTED against SE component upper bound!
    m_inf_se = json.loads(manifest_raw)
    se_big = float(m_inf_se["state"]["ate_se"]) * 3.0
    tc_v = float(m_inf_se["state"]["base_extra_template"]["t_crit"])
    ate_v = float(m_inf_se["state"]["ate"])
    m_inf_se["state"]["ate_se"] = se_big
    m_inf_se["state"]["ate_ci_low"] = ate_v - tc_v * se_big
    m_inf_se["state"]["ate_ci_high"] = ate_v + tc_v * se_big
    with pytest.raises(ValueError, match="exceeds recorded SE component upper bound"):
        UnifiedCausalPipelineV35.load(_pack(m_inf_se, name="tamper_se_inflate.zip"))

    # 6. Tampered ATE inconsistent with (psi1 - psi0) * out_scale -> REJECTED!
    m_ate = json.loads(manifest_raw)
    m_ate["state"]["ate"] = float(m_ate["state"]["ate"]) + 0.05
    with pytest.raises(ValueError, match="inconsistent with \\(psi1 - psi0\\)"):
        UnifiedCausalPipelineV35.load(_pack(m_ate, name="tamper_ate.zip"))

    # 7. Tampered t_crit inconsistent with nu_eff -> REJECTED!
    m_tc = json.loads(manifest_raw)
    m_tc["state"]["base_extra_template"]["t_crit"] = 1.0
    with pytest.raises(ValueError, match="t_crit"):
        UnifiedCausalPipelineV35.load(_pack(m_tc, name="tamper_tcrit.zip"))

    # 8. Malformed scalar types (string-to-bool, string-to-number, bool-to-int, wrong config type) -> ALL REJECTED at load()!
    for idx_t, (mut_fn, pat) in enumerate(
        (
            (lambda s: s.__setitem__("abstained", "false"), "abstained must be a boolean"),
            (lambda s: s.__setitem__("d_manual", "6"), "d_manual must be an integer"),
            (lambda s: s.__setitem__("seed", True), "seed must be an integer"),
            (lambda s: s.__setitem__("selected_alpha", "0.5"), "selected_alpha must be a finite number"),
            (lambda s: s.__setitem__("eta_clip_eff", 0.9), "eta_clip_eff must be < 0.5"),
            (lambda s: s.__setitem__("out_scale", -1.0), "out_scale must be > 0"),
            (lambda s: s.__setitem__("outcome_type", "survival"), "Invalid manifest.state.outcome_type"),
            (lambda s: s["estimator_config"].__setitem__("use_r10_iv_gate_i3", "false"), "must be a boolean"),
        )
    ):
        mt = json.loads(manifest_raw)
        mut_fn(mt["state"])
        with pytest.raises(ValueError, match=pat):
            UnifiedCausalPipelineV35.load(_pack(mt, name=f"bad_type_{idx_t}.zip"))

    # 9. Unexpected keys in manifest root, state, positivity_spec, and missing required state key -> ALL REJECTED!
    m_extra_root = json.loads(manifest_raw)
    m_extra_root["unexpected_root_key"] = 123
    with pytest.raises(ValueError, match="Unexpected key"):
        UnifiedCausalPipelineV35.load(_pack(m_extra_root, name="extra_root.zip"))

    m_extra_state = json.loads(manifest_raw)
    m_extra_state["state"]["unexpected_state_key"] = 123
    with pytest.raises(ValueError, match="Unexpected key"):
        UnifiedCausalPipelineV35.load(_pack(m_extra_state, name="extra_state.zip"))

    m_miss = json.loads(manifest_raw)
    del m_miss["state"]["eta_clip_eff"]
    with pytest.raises(ValueError, match="Missing required key"):
        UnifiedCausalPipelineV35.load(_pack(m_miss, name="miss_state.zip"))

    # 10. Duplicate internal NPZ member (EVEN WITH MATCHING arrays_sha256!) -> REJECTED!
    dup_npz_buf = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(npz_raw), "r") as zin, zipfile.ZipFile(dup_npz_buf, "w") as zout:
        infos = zin.infolist()
        assert len(infos) >= 1
        for info in infos:
            zout.writestr(info.filename, zin.read(info.filename))
        # Append duplicate of first internal .npy member
        zout.writestr(infos[0].filename, zin.read(infos[0].filename))
    with pytest.raises(ValueError, match="duplicate internal zip member"):
        UnifiedCausalPipelineV35.load(_pack(manifest, npz_b=dup_npz_buf.getvalue(), name="dup_internal_npz.zip"))

    # 11. Unexpected internal NPZ member (bad filename & unreferenced canonical filename, matching arrays_sha256!) -> REJECTED!
    extra_npy_buf = io.BytesIO()
    np.save(extra_npy_buf, np.array([1.0, 2.0], dtype=np.float64), allow_pickle=False)
    extra_npy_bytes = extra_npy_buf.getvalue()

    bad_name_npz = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(npz_raw), "r") as zin, zipfile.ZipFile(bad_name_npz, "w") as zout:
        for info in zin.infolist():
            zout.writestr(info.filename, zin.read(info.filename))
        zout.writestr("evil_extra.npy", extra_npy_bytes)
    with pytest.raises(ValueError, match="Unexpected internal member"):
        UnifiedCausalPipelineV35.load(_pack(manifest, npz_b=bad_name_npz.getvalue(), name="bad_name_npz.zip"))

    m_extra_cfg = json.loads(manifest_raw)
    m_extra_cfg["state"]["estimator_config"]["unexpected_cfg_key"] = 42
    zp_extra_cfg = _pack(m_extra_cfg, name="extra_cfg.zip")
    with pytest.raises(ValueError, match="Disallowed estimator_config keys"):
        load_fitted_state(zp_extra_cfg)
    with pytest.raises(ValueError, match="Disallowed estimator_config keys"):
        compute_saved_state_digest(zp_extra_cfg)

    unref_npz = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(npz_raw), "r") as zin, zipfile.ZipFile(unref_npz, "w") as zout:
        for info in zin.infolist():
            zout.writestr(info.filename, zin.read(info.filename))
        zout.writestr("a999999.npy", extra_npy_bytes)
    zp_unref_npz = _pack(manifest, npz_b=unref_npz.getvalue(), name="unref_npz.zip")
    with pytest.raises(ValueError, match="Unexpected unreferenced internal arrays.npz"):
        UnifiedCausalPipelineV35.load(zp_unref_npz)
    with pytest.raises(ValueError, match="Unexpected unreferenced internal arrays.npz"):
        compute_saved_state_digest(zp_unref_npz)

    # 12. Unexpected unreferenced lgb_models.json entry (with matching lgb_models_sha256!) -> REJECTED!
    lgb_extra = json.loads(lgb_raw.decode("utf-8"))
    lgb_extra["lgb999999"] = "dummy_tree_payload"
    lgb_extra_b = json.dumps(lgb_extra, sort_keys=True).encode("utf-8")
    zp_unref_lgb = _pack(manifest, lgb_b=lgb_extra_b, name="unref_lgb.zip")
    with pytest.raises(ValueError, match="Unexpected unreferenced lgb_models.json"):
        UnifiedCausalPipelineV35.load(zp_unref_lgb)
    with pytest.raises(ValueError, match="Unexpected unreferenced lgb_models.json"):
        compute_saved_state_digest(zp_unref_lgb)

    # 13. Withheld abstained model with fabricated finite ATE -> REJECTED!
    rng = np.random.default_rng(77)
    n_sp, nq_sp = 30, 6
    st_ab = FactualStudy(
        study_id="ab_p1_02",
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=np.array([1, 1, 1] + [0] * (n_sp - 3), dtype=np.int8),
        Y_ctx=rng.binomial(1, 0.4, size=n_sp).astype(np.float64),
        n_q=nq_sp,
        X_manual_ctx=rng.normal(size=(n_sp, 4)),
        X_manual_q=rng.normal(size=(nq_sp, 4)),
    )
    est_ab = UnifiedCausalPipelineV35.round10_unified(
        n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    ).fit(st_ab, seed=3)
    zp_ab = tmp_path / "ab_valid.zip"
    est_ab.save(zp_ab)
    with zipfile.ZipFile(zp_ab, "r") as zf:
        m_ab = json.loads(zf.read("manifest.json").decode("utf-8"))
        npz_ab = zf.read("arrays.npz")
        lgb_ab = zf.read("lgb_models.json")
    m_ab["state"]["ate"] = 0.25
    with pytest.raises(ValueError, match="Withheld abstained saved model must have ate=None"):
        UnifiedCausalPipelineV35.load(_pack(m_ab, npz_b=npz_ab, lgb_b=lgb_ab, name="ab_tamper_ate.zip"))


def test_aud10_m3_p1_02_astra_cycle2_all_remaining_attacks_rejected(tmp_path: Path) -> None:
    """AUD10-M3-P1-02 (Cycle 2 closure): 100% of Astra Cycle 2 §3.4 malformed-state & inferential attacks rejected.

    Verifies BOTH unpinned ``load()``/``load_fitted_state()`` AND ``compute_saved_state_digest()`` reject
    every Cycle 2 attack across BOTH atomic ``.zip`` and directory saves, while valid non-V35 & V35 models pass.
    """
    from scipy import stats as sp_stats

    st_bin, _, _ = _make_tabular_studies(seed=88, n=160, nq=10, d=6)
    est = UnifiedCausalPipelineV35.round10_unified(
        n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1
    )
    est.fit(st_bin, seed=19)
    zp = tmp_path / "ref_c2.zip"
    dp = tmp_path / "ref_c2_dir"
    est.save(zp)
    est.save(dp, as_directory=True)
    orig_digest = compute_saved_state_digest(zp)
    assert orig_digest == compute_saved_state_digest(dp)

    with zipfile.ZipFile(zp, "r") as zf:
        manifest_raw = zf.read("manifest.json").decode("utf-8")
        npz_raw = zf.read("arrays.npz")
        lgb_raw = zf.read("lgb_models.json")

    def _pack(
        m_obj: dict,
        *,
        npz_b: bytes = npz_raw,
        lgb_b: bytes = lgb_raw,
        name: str,
        as_dir: bool = False,
    ) -> Path:
        mc = json.loads(json.dumps(m_obj))
        mc["arrays_sha256"] = hashlib.sha256(npz_b).hexdigest()
        mc["lgb_models_sha256"] = hashlib.sha256(lgb_b).hexdigest()
        if isinstance(mc.get("state"), dict):
            mc["state_sha256"] = _canonical_json_sha256(mc["state"])
        m_bytes = json.dumps(mc, sort_keys=True).encode("utf-8")
        out_p = tmp_path / name
        if as_dir:
            out_p.mkdir(parents=True, exist_ok=True)
            (out_p / "manifest.json").write_bytes(m_bytes)
            (out_p / "arrays.npz").write_bytes(npz_b)
            (out_p / "lgb_models.json").write_bytes(lgb_b)
        else:
            with zipfile.ZipFile(out_p, "w") as zf_w:
                zf_w.writestr("manifest.json", m_bytes)
                zf_w.writestr("arrays.npz", npz_b)
                zf_w.writestr("lgb_models.json", lgb_b)
        return out_p

    def _replace_npz_array(key: str, new_arr: np.ndarray) -> bytes:
        buf_new = io.BytesIO()
        np.save(buf_new, np.ascontiguousarray(new_arr), allow_pickle=False)
        npy_bytes = buf_new.getvalue()
        out_buf = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(npz_raw), "r") as zin, zipfile.ZipFile(out_buf, "w") as zout:
            for info in zin.infolist():
                if info.filename == f"{key}.npy":
                    zout.writestr(info.filename, npy_bytes)
                else:
                    zout.writestr(info.filename, zin.read(info.filename))
        return out_buf.getvalue()

    def _assert_rejected_everywhere(path_p: Path, match_pat: str) -> None:
        with pytest.raises(ValueError, match=match_pat):
            load_fitted_state(path_p)
        with pytest.raises(ValueError, match=match_pat):
            UnifiedCausalPipelineV35.load(path_p)
        with pytest.raises(ValueError, match=match_pat):
            compute_saved_state_digest(path_p)

    # 1. Missing numeric configuration field -> REJECTED (ZIP & dir)
    m1 = json.loads(manifest_raw)
    del m1["state"]["estimator_config"]["num_km_max_clusters"]
    _assert_rejected_everywhere(_pack(m1, name="c2_01_miss_cfg.zip"), "Missing required estimator_config keys")
    _assert_rejected_everywhere(_pack(m1, name="c2_01_miss_cfg_dir", as_dir=True), "Missing required estimator_config keys")

    # 2. Empty estimator configuration -> REJECTED (ZIP & dir)
    m2 = json.loads(manifest_raw)
    m2["state"]["estimator_config"] = {}
    _assert_rejected_everywhere(_pack(m2, name="c2_02_empty_cfg.zip"), "Missing required estimator_config keys")
    _assert_rejected_everywhere(_pack(m2, name="c2_02_empty_cfg_dir", as_dir=True), "Missing required estimator_config keys")

    # 3. Configured fold count 2 with 3 serialized folds (and n_folds=5 with 3 folds) -> REJECTED
    m3a = json.loads(manifest_raw)
    m3a["state"]["estimator_config"]["n_folds"] = 2
    _assert_rejected_everywhere(_pack(m3a, name="c2_03a_fold_gt.zip"), "exceeds configured estimator_config.n_folds")
    m3b = json.loads(manifest_raw)
    m3b["state"]["estimator_config"]["n_folds"] = 5
    _assert_rejected_everywhere(_pack(m3b, name="c2_03b_fold_lt.zip"), "inconsistent with expected CV folds")

    # 4. Configuration feasibility flag contradicting saved state -> REJECTED
    m4 = json.loads(manifest_raw)
    m4["state"]["estimator_config"]["use_feasibility_gates"] = False
    _assert_rejected_everywhere(_pack(m4, name="c2_04_feas_contradict.zip"), "use_feasibility_gates")
    m4b = json.loads(manifest_raw)
    m4b["state"]["positivity_spec"]["use_feas_gates"] = False
    _assert_rejected_everywhere(_pack(m4b, name="c2_04b_pos_feas.zip"), "positivity_spec.use_feas_gates")

    # 5. Nested propensity flip_prob_output supplied as string "false" -> REJECTED (ZIP & dir)
    m5 = json.loads(manifest_raw)
    m5["state"]["folds"][0]["prop_stack"]["flip_prob_output"] = "false"
    _assert_rejected_everywhere(_pack(m5, name="c2_05_flip_str.zip"), "flip_prob_output must be a boolean")
    _assert_rejected_everywhere(_pack(m5, name="c2_05_flip_str_dir", as_dir=True), "flip_prob_output must be a boolean")
    # Also nested predictor boolean string coercion & unexpected nested predictor key -> BOTH REJECTED!
    m5b = json.loads(manifest_raw)
    first_m_key = next(iter(m5b["state"]["folds"][0]["prop_stack"]["models"]))
    m5b["state"]["folds"][0]["prop_stack"]["models"][first_m_key]["unexpected_nested_key"] = "evil"
    _assert_rejected_everywhere(_pack(m5b, name="c2_05b_pred_extra.zip"), "Unexpected key")

    def _find_bool_is_binary(node: Any) -> dict | None:
        if isinstance(node, dict):
            if "is_binary" in node:
                return node
            for v in node.values():
                found = _find_bool_is_binary(v)
                if found is not None:
                    return found
        elif isinstance(node, list):
            for v in node:
                found = _find_bool_is_binary(v)
                if found is not None:
                    return found
        return None

    m5c = json.loads(manifest_raw)
    bin_pred = _find_bool_is_binary(m5c["state"]["folds"][0]["prop_stack"]["models"])
    assert bin_pred is not None
    bin_pred["is_binary"] = "false"
    _assert_rejected_everywhere(_pack(m5c, name="c2_05c_pred_bool.zip"), "is_binary must be a boolean")

    # 6. All-zero propensity mixture weights -> REJECTED
    m6 = json.loads(manifest_raw)
    w_key_0 = m6["state"]["folds"][0]["prop_stack"]["weights"]
    n_cands_0 = len(m6["state"]["folds"][0]["prop_stack"]["names"])
    npz_zero = _replace_npz_array(w_key_0, np.zeros(n_cands_0, dtype=np.float64))
    _assert_rejected_everywhere(_pack(m6, npz_b=npz_zero, name="c2_06_zero_w.zip"), "simplex-normalized")

    # 7. Wrong-length propensity weights -> REJECTED
    npz_badlen = _replace_npz_array(w_key_0, np.array([1.0], dtype=np.float64) if n_cands_0 > 1 else np.array([0.5, 0.5], dtype=np.float64))
    _assert_rejected_everywhere(_pack(m6, npz_b=npz_badlen, name="c2_07_len_w.zip"), "weights length")

    # 8. NaN propensity weights -> REJECTED
    w_nan = np.full(n_cands_0, 1.0 / float(n_cands_0), dtype=np.float64)
    w_nan[0] = np.nan
    npz_nan = _replace_npz_array(w_key_0, w_nan)
    _assert_rejected_everywhere(_pack(m6, npz_b=npz_nan, name="c2_08_nan_w.zip"), "non-finite")

    # 9. Selected alpha missing from stored stage6_projections -> REJECTED
    m9 = json.loads(manifest_raw)
    m9["state"]["folds"][0]["stage6_projections"] = []
    _assert_rejected_everywhere(_pack(m9, name="c2_09_miss_alpha.zip"), "stage6_projections alphas mismatch")

    # 10. Coordinated ATE, CI, psi, and stage4_projection.psi1 change -> REJECTED across BOTH projection regimes!
    # 10a. Closed-gate constant_contrast_box regime (exact Astra Cycle 2 selected_alpha == 0.0 case):
    est_cc = UnifiedCausalPipelineV35.round10_unified(
        n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1, oof_select_z_margin=10.0
    ).fit(st_bin, seed=19)
    zp_cc = tmp_path / "ref_c2_const_contrast.zip"
    est_cc.save(zp_cc)
    with zipfile.ZipFile(zp_cc, "r") as zf_cc:
        m_cc_raw = zf_cc.read("manifest.json").decode("utf-8")
        npz_cc = zf_cc.read("arrays.npz")
        lgb_cc = zf_cc.read("lgb_models.json")
    m10 = json.loads(m_cc_raw)
    assert m10["state"]["selected_alpha"] == 0.0
    assert m10["state"]["stage4_projection"]["mode"] == "constant_contrast_box"
    delta = 0.05
    m10["state"]["psi1"] = float(m10["state"]["psi1"]) + delta
    m10["state"]["ate"] = float(m10["state"]["ate"]) + delta
    m10["state"]["ate_ci_low"] = float(m10["state"]["ate_ci_low"]) + delta
    m10["state"]["ate_ci_high"] = float(m10["state"]["ate_ci_high"]) + delta
    m10["state"]["stage4_projection"]["psi1"] = float(m10["state"]["stage4_projection"]["psi1"]) + delta
    _assert_rejected_everywhere(
        _pack(m10, npz_b=npz_cc, lgb_b=lgb_cc, name="c2_10a_coord_tau.zip"), "tau_c"
    )
    # Even if attacker also edits tau_c without updating upper_const -> STILL REJECTED!
    m10b = json.loads(json.dumps(m10))
    m10b["state"]["stage4_projection"]["tau_c"] = float(m10b["state"]["psi1"]) - float(m10b["state"]["psi0"])
    _assert_rejected_everywhere(
        _pack(m10b, npz_b=npz_cc, lgb_b=lgb_cc, name="c2_10b_coord_upper.zip"), "upper_const"
    )
    # 10b. Open-gate logit_moment regime (active HTE model): tampering non-default tau_c/c1_override is rejected
    # unpinned, and coordinated psi/ate/CI shift is rejected by externally anchored expected_digest!
    m10_lm = json.loads(manifest_raw)
    if m10_lm["state"]["stage4_projection"]["mode"] == "logit_moment":
        m10_lm_bad = json.loads(manifest_raw)
        m10_lm_bad["state"]["stage4_projection"]["tau_c"] = 0.05
        _assert_rejected_everywhere(_pack(m10_lm_bad, name="c2_10c_lm_tau.zip"), "logit_moment")
        m10_lm_ov = json.loads(manifest_raw)
        m10_lm_ov["state"]["stage4_projection"]["c1_override"] = float(m10_lm_ov["state"]["psi1"]) + 0.05
        _assert_rejected_everywhere(_pack(m10_lm_ov, name="c2_10d_lm_c1ov.zip"), "c1_override")
        m10_lm_shift = json.loads(manifest_raw)
        m10_lm_shift["state"]["psi1"] = float(m10_lm_shift["state"]["psi1"]) + delta
        m10_lm_shift["state"]["ate"] = float(m10_lm_shift["state"]["ate"]) + delta
        m10_lm_shift["state"]["ate_ci_low"] = float(m10_lm_shift["state"]["ate_ci_low"]) + delta
        m10_lm_shift["state"]["ate_ci_high"] = float(m10_lm_shift["state"]["ate_ci_high"]) + delta
        m10_lm_shift["state"]["stage4_projection"]["psi1"] = float(m10_lm_shift["state"]["stage4_projection"]["psi1"]) + delta
        zp_lm_shift = _pack(m10_lm_shift, name="c2_10e_lm_shift.zip")
        with pytest.raises(ValueError, match="archive digest mismatch"):
            UnifiedCausalPipelineV35.load(zp_lm_shift, expected_digest=orig_digest)

    # 11. Contradictory point_estimate_withheld flag -> REJECTED
    m11 = json.loads(manifest_raw)
    m11["state"]["base_extra_template"]["point_estimate_withheld"] = True
    _assert_rejected_everywhere(_pack(m11, name="c2_11_withheld.zip"), "point_estimate_withheld")

    # 12. Material inferential inconsistency #1: nu_eff = 1,000,000 on n=160 model -> REJECTED (ZIP & dir)
    m12 = json.loads(manifest_raw)
    t_big = float(sp_stats.t.ppf(0.975, df=1_000_000.0))
    ate_v = float(m12["state"]["ate"])
    se_v = float(m12["state"]["ate_se"])
    m12["state"]["base_extra_template"]["nu_eff"] = 1_000_000.0
    m12["state"]["base_extra_template"]["t_crit"] = t_big
    m12["state"]["ate_ci_low"] = ate_v - t_big * se_v
    m12["state"]["ate_ci_high"] = ate_v + t_big * se_v
    _assert_rejected_everywhere(_pack(m12, name="c2_12_nu_eff.zip"), "nu_eff must be <=")
    _assert_rejected_everywhere(_pack(m12, name="c2_12_nu_eff_dir", as_dir=True), "nu_eff must be <=")

    # 13. Material inferential inconsistency #2: boundary floor increased with sparse_outcome_warning=False -> REJECTED
    m13 = json.loads(manifest_raw)
    assert m13["state"]["base_extra_template"]["sparse_outcome_warning"] is False
    se_big = float(m13["state"]["ate_se"]) * 2.0
    tc_orig = float(m13["state"]["base_extra_template"]["t_crit"])
    m13["state"]["base_extra_template"]["se_boundary_floor_raw"] = se_big
    m13["state"]["ate_se"] = se_big
    m13["state"]["ate_ci_low"] = ate_v - tc_orig * se_big
    m13["state"]["ate_ci_high"] = ate_v + tc_orig * se_big
    _assert_rejected_everywhere(_pack(m13, name="c2_13_floor_nonsparse.zip"), "sparse_outcome_warning=False")

    # 14. Material inferential inconsistency #3: binary SE components zeroed & ate_se reduced to 1e-8 (and 1e-6!) -> REJECTED (ZIP & dir)
    for tag, bad_se in (("1e8", 1e-8), ("1e6", 1e-6)):
        m14 = json.loads(manifest_raw)
        m14["state"]["base_extra_template"]["se_eif_raw"] = 0.0
        m14["state"]["base_extra_template"]["se_fold_raw"] = 0.0
        m14["state"]["base_extra_template"]["se_boundary_floor_raw"] = 0.0
        m14["state"]["ate_se"] = bad_se
        m14["state"]["ate_ci_low"] = ate_v - tc_orig * bad_se
        m14["state"]["ate_ci_high"] = ate_v + tc_orig * bad_se
        _assert_rejected_everywhere(
            _pack(m14, name=f"c2_14_zero_se_{tag}.zip"),
            "Newcombe-Wilson|below recorded SE",
        )
    _assert_rejected_everywhere(
        _pack(m14, name="c2_14_zero_se_dir", as_dir=True),
        "Newcombe-Wilson|below recorded SE",
    )

    # 15. Positive check: non-V35 class (NestedSmallBaseline, 5-key config) round-trips cleanly & rejects missing key!
    est_sb = NestedSmallBaseline(n_folds=3, use_neural_text=False).fit(st_bin, seed=7)
    zp_sb = tmp_path / "sb_valid.zip"
    est_sb.save(zp_sb)
    dig_sb = compute_saved_state_digest(zp_sb)
    est_sb_ld = NestedSmallBaseline.load(zp_sb, expected_digest=dig_sb)
    _assert_preds_match(est_sb.predict(st_bin.X_manual_q), est_sb_ld.predict(st_bin.X_manual_q), tol=1e-12)
    with zipfile.ZipFile(zp_sb, "r") as zf_sb:
        m_sb = json.loads(zf_sb.read("manifest.json").decode("utf-8"))
        npz_sb = zf_sb.read("arrays.npz")
        lgb_sb = zf_sb.read("lgb_models.json")
    del m_sb["state"]["estimator_config"]["rmst_n_bins"]
    zp_sb_bad = _pack(m_sb, npz_b=npz_sb, lgb_b=lgb_sb, name="sb_miss_cfg.zip")
    with pytest.raises(ValueError, match="Missing required estimator_config keys"):
        NestedSmallBaseline.load(zp_sb_bad)
    with pytest.raises(ValueError, match="Missing required estimator_config keys"):
        compute_saved_state_digest(zp_sb_bad)


# ---------------------------------------------------------------------------
# 7. Negative / Fail-Closed API Contracts
# ---------------------------------------------------------------------------


def test_negative_fail_closed_api_contracts(tmp_path: Path) -> None:
    st_bin, _, _ = _make_tabular_studies(seed=33, n=120, nq=8, d=5)
    est = UnifiedCausalPipelineV35.round10_unified(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1)

    with pytest.raises(RuntimeError, match="fitted"):
        est.predict(QueryCohort.from_study(st_bin))
    with pytest.raises(RuntimeError, match="fitted"):
        est.save(tmp_path / "unfitted.zip")

    # Unsupported experimental flags fail closed on .fit()
    for kw in (
        {"use_neural_mil": True},
        {"use_phrase_adjustment": True},
        {"use_sparse_propensity": True},
    ):
        est_exp = UnifiedCausalPipelineV35(n_folds=3, use_neural_text=False, use_neural_numeric=False, **kw)
        with pytest.raises(NotImplementedError):
            est_exp.fit(st_bin, seed=0)

    est.fit(st_bin, seed=0)
    # Wrong d_manual
    with pytest.raises(ValueError, match="columns"):
        est.predict(np.zeros((4, 3), dtype=np.float64))
    # Infinite query value
    x_inf = st_bin.X_manual_q.copy()
    x_inf[0, 0] = np.inf
    with pytest.raises(ValueError, match="Inf"):
        est.predict(x_inf)
    # Empty query cohort
    with pytest.raises(ValueError, match="at least 1"):
        est.predict(np.zeros((0, 5), dtype=np.float64))
    # Invalid TrainingCohort (single-arm)
    with pytest.raises(ValueError, match="both control"):
        TrainingCohort(
            study_id="bad_tc",
            outcome_type="binary",
            modality="tabular_only",
            A_ctx=np.ones(10, dtype=np.int8),
            Y_ctx=np.zeros(10, dtype=np.float64),
            X_manual_ctx=np.zeros((10, 2)),
        ).validate()


def test_promoted_default_and_archival_presets_canonical_config_digests() -> None:
    """UnifiedCausalPipelineV35() defaults to promoted round10_unified while preserving v35_base() and round9_unified()."""
    from scripts.swarm import run_r10_dev_sweep as dev

    default_est = UnifiedCausalPipelineV35()
    r10_est = UnifiedCausalPipelineV35.round10_unified()
    r9_est = UnifiedCausalPipelineV35.round9_unified()
    v35_est = UnifiedCausalPipelineV35.v35_base()

    assert (
        dev._compute_estimator_config_sha256(v35_est, "v35_base")
        == "3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3"
    )
    assert (
        dev._compute_estimator_config_sha256(r9_est, "round9_unified")
        == "dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3"
    )
    expected_r10 = "c05f6421b1cbd33c1afc2e3f31b6e5714a36137a6d92690e4abceb13954497b8"
    assert dev._compute_estimator_config_sha256(r10_est, "round10_unified") == expected_r10
    assert dev._compute_estimator_config_sha256(default_est, "round10_unified") == expected_r10
    assert v35_est._implicit_encounter_mode is True and v35_est.encounter_mode == "off"
    assert default_est._implicit_encounter_mode is False and default_est.encounter_mode == "sequence"
