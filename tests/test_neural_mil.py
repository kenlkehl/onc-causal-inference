"""Leakage, invariance, AST hygiene & end-to-end V3.5 integration tests for neural_mil.py."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from oci.swarm_pipeline.neural_mil import (
    fit_transform_fold_mil,
    prepare_mil_chunk_cache,
)
from oci.swarm_pipeline.neural_text import DEFAULT_CLINICAL_ENCODER_PATH
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35, _swap_symmetric_folds

REPO_ROOT = Path(__file__).resolve().parents[1]
NEURAL_MIL_PATH = REPO_ROOT / "oci" / "swarm_pipeline" / "neural_mil.py"


def _toy_chunk_encoder(chunks: list[str]) -> np.ndarray:
    """Deterministic row-independent 12D encoder for fast exact leakage/invariance tests."""
    out = np.zeros((len(chunks), 12), dtype=np.float32)
    keys = (
        "routine", "biomarker_pos", "biomarker_neg", "frail", "independent",
        "renal_high", "renal_low", "stage_early", "stage_late", "fever", "cough", "pain",
    )
    for r, txt in enumerate(chunks):
        low = str(txt).lower()
        for j, kw in enumerate(keys):
            out[r, j] = 2.0 if kw in low else 0.05
        out[r, r % 12] += 0.01  # tiny deterministic tie-breaker on content? Wait: must be row-independent!
    # Ensure strict content-only row independence (overwrite any index dependence!)
    out = np.zeros((len(chunks), 12), dtype=np.float32)
    for r, txt in enumerate(chunks):
        low = str(txt).lower()
        for j, kw in enumerate(keys):
            out[r, j] = 2.0 if kw in low else 0.05
    return out


def _make_synthetic_note_study(n_ctx: int = 120, n_q: int = 24, outcome_type: str = "binary", seed: int = 7) -> FactualStudy:
    rng = np.random.default_rng(seed)
    h_all: list[PatientHistory] = []
    z1_all = rng.integers(0, 2, size=n_ctx + n_q)
    z2_all = rng.integers(0, 2, size=n_ctx + n_q)
    for i in range(n_ctx + n_q):
        notes = [
            PatientNote(day=-90.0, note_type="clinic", text="Routine visit with stable findings."),
            PatientNote(
                day=-45.0,
                note_type="path",
                text=f"Pathology note: {'biomarker_pos' if z1_all[i] else 'biomarker_neg'} and {'stage_late' if z2_all[i] else 'stage_early'}.",
            ),
            PatientNote(
                day=-10.0,
                note_type="clinic",
                text=f"Function: {'frail' if z2_all[i] else 'independent'}, {'renal_high' if z1_all[i] else 'renal_low'}.",
            ),
        ]
        h_all.append(PatientHistory(notes=tuple(notes)))

    p_a = np.where(z1_all[:n_ctx] == 1, 0.7, 0.3)
    A = (rng.random(n_ctx) < p_a).astype(np.int8)
    kw: dict = {}
    if outcome_type == "binary":
        p_y = np.clip(0.25 + 0.35 * z2_all[:n_ctx] + 0.2 * A * z1_all[:n_ctx] - 0.1 * A, 0.05, 0.95)
        Y = (rng.random(n_ctx) < p_y).astype(np.float64)
    elif outcome_type == "continuous":
        Y = 0.5 * z2_all[:n_ctx] + 0.4 * A * z1_all[:n_ctx] + rng.normal(0.0, 0.3, size=n_ctx)
    else:
        # Ensure realistic survival past horizon H=1.0 across both arms & subgroups so RMST is well-supported
        t_true = np.clip(0.95 - 0.25 * z2_all[:n_ctx] + 0.12 * A * z1_all[:n_ctx] + rng.normal(0.0, 0.25, size=n_ctx), 0.05, 1.2)
        c_time = rng.uniform(0.6, 1.6, size=n_ctx)
        t_obs = np.minimum(np.minimum(t_true, c_time), 1.0)
        ev = ((t_true <= c_time) & (t_true < 1.0)).astype(np.int8)
        Y = t_obs
        kw.update(event_time_ctx=t_obs, event_indicator_ctx=ev, rmst_horizon=1.0)

    st = FactualStudy(
        study_id=f"mil_syn_{outcome_type}",
        outcome_type=outcome_type,  # type: ignore[arg-type]
        modality="longitudinal_text_only",
        A_ctx=A,
        Y_ctx=Y,
        n_q=n_q,
        histories_ctx=tuple(h_all[:n_ctx]),
        histories_q=tuple(h_all[n_ctx:]),
        **kw,
    )
    st.validate()
    return st


def test_neural_mil_static_ast_zero_benchmarks_and_zero_np_empty() -> None:
    src = NEURAL_MIL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("benchmarks")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("benchmarks")
        elif isinstance(node, ast.Attribute) and node.attr == "empty":
            if isinstance(node.value, ast.Name) and node.value.id in ("np", "numpy"):
                pytest.fail(f"Forbidden np.empty at line {node.lineno}")


@pytest.mark.parametrize("outcome_type", ["binary", "continuous"])
def test_neural_mil_exact_zero_query_outer_val_and_inner_fold_leakage(outcome_type: str) -> None:
    """Verify EXACT 0.0 leakage from query, outer va, AND inner-fold Y_tr[in_folds == m] (Astra grade)."""
    st = _make_synthetic_note_study(n_ctx=100, n_q=16, outcome_type=outcome_type, seed=13)
    tr = np.arange(0, 80, dtype=np.int64)
    va = np.arange(80, 100, dtype=np.int64)
    a_tr = np.asarray(st.A_ctx, dtype=np.int64)[tr]
    y_tr = np.asarray(st.Y_ctx, dtype=np.float64)[tr]
    in_folds = _swap_symmetric_folds(a_tr, 5, seed=101)

    c1 = prepare_mil_chunk_cache(st, device="cpu", encode_fn=_toy_chunk_encoder)
    assert c1.active and c1.embed_dim == 12
    r1 = fit_transform_fold_mil(
        c1, tr, va, a_tr, y_tr, outcome_type, in_folds,
        mode="tier1_frozen", device="cpu", max_epochs_tier1=4, seed=0, fold_k=0,
    )
    assert r1.Z_tr.shape == (80, 30) and r1.Z_va.shape == (20, 30) and r1.Z_q.shape == (16, 30)
    assert np.all(np.isfinite(r1.Z_tr)) and np.all(np.isfinite(r1.Z_va)) and np.all(np.isfinite(r1.Z_q))

    # 1. Exact 0.0 query-batch leakage
    alt_q = tuple(
        PatientHistory(notes=(PatientNote(day=-5.0, note_type="x", text="Completely different fever cough pain."),))
        for _ in range(16)
    )
    st_alt_q = FactualStudy(
        st.study_id, st.outcome_type, st.modality, st.A_ctx, st.Y_ctx, 16,
        histories_ctx=st.histories_ctx, histories_q=alt_q,
    )
    c_q = prepare_mil_chunk_cache(st_alt_q, device="cpu", encode_fn=_toy_chunk_encoder)
    r_q = fit_transform_fold_mil(
        c_q, tr, va, a_tr, y_tr, outcome_type, in_folds,
        mode="tier1_frozen", device="cpu", max_epochs_tier1=4, seed=0, fold_k=0,
    )
    assert float(np.max(np.abs(r1.Z_tr - r_q.Z_tr))) == 0.0
    assert float(np.max(np.abs(r1.Z_va - r_q.Z_va))) == 0.0

    # 2. Exact 0.0 outer-validation leakage (replace va notes completely)
    alt_ctx = list(st.histories_ctx)
    for vi in va:
        alt_ctx[int(vi)] = PatientHistory(
            notes=(PatientNote(day=-3.0, note_type="x", text="Completely altered validation note fever pain."),)
        )
    st_alt_va = FactualStudy(
        st.study_id, st.outcome_type, st.modality, st.A_ctx, st.Y_ctx, 16,
        histories_ctx=tuple(alt_ctx), histories_q=st.histories_q,
    )
    c_va = prepare_mil_chunk_cache(st_alt_va, device="cpu", encode_fn=_toy_chunk_encoder)
    r_va = fit_transform_fold_mil(
        c_va, tr, va, a_tr, y_tr, outcome_type, in_folds,
        mode="tier1_frozen", device="cpu", max_epochs_tier1=4, seed=0, fold_k=0,
    )
    assert float(np.max(np.abs(r1.Z_tr - r_va.Z_tr))) == 0.0
    assert float(np.max(np.abs(r1.Z_q - r_va.Z_q))) == 0.0

    # 3. Exact 0.0 inner-fold label decoupling: perturb Y on inner fold m=0 -> Z_tr[in_folds == 0] MUST be 0.0 identical!
    y_tr_pert = y_tr.copy()
    mask_m0 = in_folds == 0
    if outcome_type == "binary":
        y_tr_pert[mask_m0] = 1.0 - y_tr_pert[mask_m0]
    else:
        y_tr_pert[mask_m0] = y_tr_pert[mask_m0] + 50.0
    r_pert = fit_transform_fold_mil(
        c1, tr, va, a_tr, y_tr_pert, outcome_type, in_folds,
        mode="tier1_frozen", device="cpu", max_epochs_tier1=4, seed=0, fold_k=0,
    )
    assert float(np.max(np.abs(r1.Z_tr[mask_m0] - r_pert.Z_tr[mask_m0]))) == 0.0


def test_neural_mil_exact_duplicate_burst_invariance_and_tabular_noop() -> None:
    st = _make_synthetic_note_study(n_ctx=80, n_q=12, outcome_type="binary", seed=21)
    burst_ctx = tuple(PatientHistory(notes=h.notes * 4) for h in st.histories_ctx)
    burst_q = tuple(PatientHistory(notes=h.notes * 4) for h in st.histories_q)
    st_burst = FactualStudy(
        st.study_id, st.outcome_type, st.modality, st.A_ctx, st.Y_ctx, st.n_q,
        histories_ctx=burst_ctx, histories_q=burst_q,
    )
    tr = np.arange(0, 64, dtype=np.int64)
    va = np.arange(64, 80, dtype=np.int64)
    a_tr = np.asarray(st.A_ctx, dtype=np.int64)[tr]
    y_tr = np.asarray(st.Y_ctx, dtype=np.float64)[tr]
    in_folds = _swap_symmetric_folds(a_tr, 3, seed=7)

    c1 = prepare_mil_chunk_cache(st, device="cpu", encode_fn=_toy_chunk_encoder)
    c2 = prepare_mil_chunk_cache(st_burst, device="cpu", encode_fn=_toy_chunk_encoder)
    r1 = fit_transform_fold_mil(c1, tr, va, a_tr, y_tr, "binary", in_folds, device="cpu", max_epochs_tier1=3, seed=0)
    r2 = fit_transform_fold_mil(c2, tr, va, a_tr, y_tr, "binary", in_folds, device="cpu", max_epochs_tier1=3, seed=0)
    assert float(np.max(np.abs(r1.Z_tr - r2.Z_tr))) == 0.0
    assert float(np.max(np.abs(r1.Z_va - r2.Z_va))) == 0.0
    assert float(np.max(np.abs(r1.Z_q - r2.Z_q))) == 0.0

    # Tabular-only study must gracefully no-op
    rng = np.random.default_rng(0)
    st_tab = FactualStudy(
        "tab_noop", "binary", "tabular_only",
        np.tile([0, 1], 40).astype(np.int8), rng.integers(0, 2, size=80).astype(float), 10,
        X_manual_ctx=rng.normal(size=(80, 4)), X_manual_q=rng.normal(size=(10, 4)),
    )
    ct = prepare_mil_chunk_cache(st_tab, device="cpu", encode_fn=_toy_chunk_encoder)
    assert ct.active is False and ct.fallback_reason == "no_notes_in_study"


@pytest.mark.parametrize("outcome_type", ["binary", "continuous", "rmst"])
def test_v35_end_to_end_fold_honest_mil_integration(outcome_type: str) -> None:
    st = _make_synthetic_note_study(n_ctx=100, n_q=16, outcome_type=outcome_type, seed=31)
    est = UnifiedCausalPipelineV35(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_text=True,
        use_neural_numeric=False,
        use_neural_mil=True,
        mil_mode="tier1_frozen",
        mil_inner_folds=3,
        mil_max_epochs_tier1=3,
        mil_encode_fn=_toy_chunk_encoder,
        neural_device="cpu",
    )
    pred = est.fit_predict(st, seed=0)
    pred.validate(16, outcome_type, horizon=1.0 if outcome_type == "rmst" else None)
    assert pred.extra["neural_mil_active"] is True
    assert pred.extra["neural_mil_mode"] == "tier1_frozen"
    assert pred.extra["neural_mil_n_features"] == 30
    assert pred.extra["neural_text_active"] is False  # Cleanly replaced by MIL!


@pytest.mark.skipif(
    not Path(DEFAULT_CLINICAL_ENCODER_PATH).exists(),
    reason="Local frozen TinyOncBERT checkpoint not available",
)
def test_v35_real_tinyoncbert_tier2_unfrozen_smoke() -> None:
    """Smoke-verify real non-LoRA unfrozen TinyOncBERT Tier 2 path end-to-end inside V3.5."""
    st = _make_synthetic_note_study(n_ctx=64, n_q=8, outcome_type="binary", seed=41)
    est = UnifiedCausalPipelineV35(
        n_folds=2,
        n_fold_jobs=1,
        use_neural_text=True,
        use_neural_numeric=False,
        use_neural_mil=True,
        mil_mode="tier2_unfrozen",
        mil_inner_folds=2,
        mil_top_k_chunks=4,
        mil_unfreeze_layers=2,
        mil_max_epochs_tier1=2,
        mil_max_epochs_tier2=2,
        neural_device="auto",
    )
    pred = est.fit_predict(st, seed=0)
    pred.validate(8, "binary")
    assert pred.extra["neural_mil_active"] is True
    assert pred.extra["neural_mil_mode"] == "tier2_unfrozen"
    assert pred.extra["neural_mil_n_features"] == 30
