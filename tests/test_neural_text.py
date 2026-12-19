"""Comprehensive unit, invariance, negation, chunking, and GPU-hygiene tests for neural_text.py."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
import torch

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from benchmarks.swarm_bench_v1.schema import FactualStudy, PatientHistory, PatientNote
from oci.swarm_pipeline.featurizer import MultimodalLongitudinalFeaturizer
from oci.swarm_pipeline.neural_text import (
    DEFAULT_CLINICAL_ENCODER_PATH,
    NEURAL_BLOCK_ORDER,
    FrozenClinicalNoteEmbedder,
    clear_global_note_cache,
    global_note_cache_stats,
    merge_block_features,
)


def _deterministic_mock_encoder(texts: Sequence[str], dim: int = 32) -> np.ndarray:
    """Fast, strictly row-independent deterministic character-ngram projection for unit tests."""
    out = np.zeros((len(texts), dim), dtype=np.float64)
    for i, t in enumerate(texts):
        low = t.lower()
        # Deterministic hashed char-trigram bag + explicit polarity cue bits
        vec = np.zeros(dim, dtype=np.float64)
        for k in range(max(len(low) - 2, 0)):
            tri = low[k : k + 3]
            h = (ord(tri[0]) * 131 + ord(tri[1]) * 37 + ord(tri[2])) % dim
            vec[h] += 1.0
        if "no " in low or "denies" in low or "absent" in low or "ruled out" in low:
            vec[0] -= 8.0
            vec[1] += 8.0
        else:
            vec[0] += 8.0
            vec[1] -= 8.0
        # Vary raw norm smoothly with text length so norm_volatility is non-trivial
        norm = float(np.linalg.norm(vec))
        target_norm = 1.0 + 0.02 * float(len(low) % 40)
        if norm > 1e-12:
            vec = vec * (target_norm / norm)
        else:
            vec[0] = target_norm
        out[i] = vec
    return out


def _make_text_study(
    *,
    n_ctx: int = 90,
    n_q: int = 24,
    seed: int = 17,
) -> FactualStudy:
    rng = np.random.default_rng(seed)
    n_tot = n_ctx + n_q
    X = rng.standard_normal((n_tot, 4))
    histories: list[PatientHistory] = []
    for i in range(n_tot):
        g = i % 3
        if g == 0:
            t1 = f"Consult {i}: Baseline scan unremarkable, no evidence of progression, denies dyspnea."
            t2 = f"Follow-up {i}: Interval imaging shows mild lesion enlargement, mild fatigue."
            t3 = f"Urgent {i}: Marked radiographic progression noted with severe dyspnea and new liver lesions."
        elif g == 1:
            t1 = f"Consult {i}: Active pulmonary lesion with severe dyspnea and elevated markers."
            t2 = f"Follow-up {i}: Partial shrinkage of lesion, dyspnea improving."
            t3 = f"Clinic {i}: Complete response achieved, progression ruled out, denies dyspnea."
        else:
            t1 = f"Consult {i}: Stable localized disease, mild fatigue, no cough."
            t2 = f"Follow-up {i}: Stable clinical status, mild fatigue, no cough."
            t3 = f"Clinic {i}: Unchanged imaging, mild fatigue, denies cough."
        notes = (
            PatientNote(day=-140.0 - float(i % 7), note_type="consult", text=t1),
            PatientNote(day=-65.0 - float(i % 5), note_type="progress", text=t2),
            PatientNote(day=-5.0 - float(i % 3), note_type="clinic", text=t3),
        )
        histories.append(PatientHistory(notes=notes))

    A_ctx = rng.integers(0, 2, size=n_ctx, dtype=np.int64)
    Y_ctx = rng.integers(0, 2, size=n_ctx).astype(np.float64)
    return FactualStudy(
        study_id="unit_neural_text_study",
        outcome_type="binary",
        modality="multimodal",
        A_ctx=A_ctx,
        Y_ctx=Y_ctx,
        n_q=n_q,
        X_manual_ctx=X[:n_ctx].copy(),
        X_manual_q=X[n_ctx:].copy(),
        manual_feature_names=("x0", "x1", "x2", "x3"),
        histories_ctx=tuple(histories[:n_ctx]),
        histories_q=tuple(histories[n_ctx:]),
    )


def test_static_anti_cheating_audit() -> None:
    root = Path(__file__).resolve().parents[1]
    rep = audit_estimator_source([root / "oci/swarm_pipeline/neural_text.py"])
    assert rep.passed, f"Static anti-cheating violations: {rep.violations}"


def test_zero_query_batch_leakage_and_merge_exact() -> None:
    study = _make_text_study(n_ctx=80, n_q=20, seed=5)
    emb = FrozenClinicalNoteEmbedder(
        encode_fn=_deterministic_mock_encoder,
        encode_fn_id="mock_leak_v1",
        semantic_mean_dim=12,
        semantic_recency_dim=6,
        drift_svd_dim=8,
        use_global_cache=False,
    )
    ctx_bf, q_bf = emb.fit_transform_study(study)

    assert ctx_bf.block_order == NEURAL_BLOCK_ORDER
    assert q_bf.block_order == NEURAL_BLOCK_ORDER
    assert ctx_bf.blocks["neural_semantic_svd"].shape[1] > 0
    assert ctx_bf.blocks["neural_drift_svd"].shape[1] > 0

    assert study.histories_q is not None
    q_single = emb.transform(study.histories_q[:1])

    # Wildly mutated companion rows in query batch
    h_q_mut = [study.histories_q[0]]
    for k in range(1, study.n_q):
        h_q_mut.append(
            PatientHistory(
                notes=(
                    PatientNote(
                        day=-1.0,
                        note_type="mut",
                        text=f"Completely unseen extreme clinical prose zzz_{k} " * 20,
                    ),
                )
            )
        )
    q_mut = emb.transform(tuple(h_q_mut))

    for b in NEURAL_BLOCK_ORDER:
        diff_orig = float(np.max(np.abs(q_single.blocks[b][0] - q_bf.blocks[b][0])))
        diff_mut = float(np.max(np.abs(q_single.blocks[b][0] - q_mut.blocks[b][0])))
        assert diff_orig == 0.0, f"Batch-size drift in {b}: {diff_orig}"
        assert diff_mut == 0.0, f"Query-batch leakage in {b}: {diff_mut}"

    # Verify merge_block_features integrates cleanly with MultimodalLongitudinalFeaturizer
    base_feat = MultimodalLongitudinalFeaturizer()
    base_ctx, base_q = base_feat.fit_transform_study(study)
    merged_ctx = merge_block_features(base_ctx, ctx_bf, insert_after="text_numeric")
    merged_q = merge_block_features(base_q, q_bf, insert_after="text_numeric")
    assert "neural_semantic_svd" in merged_ctx.block_order
    assert "neural_drift_svd" in merged_ctx.block_order
    assert merged_ctx.total_dim == base_ctx.total_dim + ctx_bf.total_dim
    assert merged_q.n_samples == study.n_q


def test_zero_val_fold_leakage_and_cache_equivalence() -> None:
    study = _make_text_study(n_ctx=90, n_q=18, seed=13)
    tr_idx = np.arange(0, 66)
    va_idx = np.arange(66, 90)

    proto = FrozenClinicalNoteEmbedder(
        encode_fn=_deterministic_mock_encoder,
        encode_fn_id="mock_fold_v1",
        semantic_mean_dim=10,
        semantic_recency_dim=6,
        drift_svd_dim=6,
        use_global_cache=False,
    )
    tr_u, va_u, q_u = proto.clone().fit_transform_fold_with_query(study, tr_idx, va_idx)

    cache = proto.prepare_cache(study)
    tr_c, va_c, q_c = proto.clone().fit_transform_fold_with_query(study, tr_idx, va_idx, cache=cache)

    for b in NEURAL_BLOCK_ORDER:
        assert float(np.max(np.abs(tr_u.blocks[b] - tr_c.blocks[b]))) == 0.0
        assert float(np.max(np.abs(va_u.blocks[b] - va_c.blocks[b]))) == 0.0
        assert float(np.max(np.abs(q_u.blocks[b] - q_c.blocks[b]))) == 0.0

    # Mutate validation rows [1:] wildly and confirm train & va[0] are 0.0 untouched
    assert study.histories_ctx is not None
    h_ctx_mut = list(study.histories_ctx)
    for idx in va_idx[1:]:
        h_ctx_mut[int(idx)] = PatientHistory(
            notes=(
                PatientNote(day=-200.0, note_type="x", text=f"Wild val early {idx}"),
                PatientNote(day=-1.0, note_type="y", text=f"Wild val late {idx} extreme shift"),
            )
        )
    study_mut = FactualStudy(
        study_id=study.study_id + "_valmut",
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx,
        Y_ctx=study.Y_ctx,
        n_q=study.n_q,
        X_manual_ctx=study.X_manual_ctx,
        X_manual_q=study.X_manual_q,
        manual_feature_names=study.manual_feature_names,
        histories_ctx=tuple(h_ctx_mut),
        histories_q=study.histories_q,
    )
    tr_m, va_m = proto.clone().fit_transform_fold(study_mut, tr_idx, va_idx)
    for b in NEURAL_BLOCK_ORDER:
        assert tr_m.feature_names[b] == tr_u.feature_names[b]
        assert float(np.max(np.abs(tr_m.blocks[b] - tr_u.blocks[b]))) == 0.0
        assert float(np.max(np.abs(va_m.blocks[b][0] - va_u.blocks[b][0]))) == 0.0


def test_row_order_and_treatment_swap_invariance_exact() -> None:
    study = _make_text_study(n_ctx=75, n_q=21, seed=29)
    emb1 = FrozenClinicalNoteEmbedder(
        encode_fn=_deterministic_mock_encoder,
        encode_fn_id="mock_inv_v1",
        semantic_mean_dim=10,
        semantic_recency_dim=6,
        drift_svd_dim=6,
        use_global_cache=False,
    )
    ctx1, q1 = emb1.fit_transform_study(study)

    # 1. Query row permutation invariance
    rng = np.random.default_rng(99)
    perm_q = rng.permutation(study.n_q)
    inv_q = np.argsort(perm_q)
    assert study.histories_q is not None
    q_perm = emb1.transform(tuple(study.histories_q[int(i)] for i in perm_q))
    for b in NEURAL_BLOCK_ORDER:
        assert float(np.max(np.abs(q_perm.blocks[b][inv_q] - q1.blocks[b]))) == 0.0

    # 2. Treatment swap (A -> 1 - A) invariance
    swapped = FactualStudy(
        study_id=study.study_id + "_swap",
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=(1 - study.A_ctx).astype(study.A_ctx.dtype),
        Y_ctx=study.Y_ctx.copy(),
        n_q=study.n_q,
        X_manual_ctx=study.X_manual_ctx,
        X_manual_q=study.X_manual_q,
        manual_feature_names=study.manual_feature_names,
        histories_ctx=study.histories_ctx,
        histories_q=study.histories_q,
    )
    emb2 = emb1.clone()
    ctx2, q2 = emb2.fit_transform_study(swapped)
    for b in NEURAL_BLOCK_ORDER:
        assert float(np.max(np.abs(ctx2.blocks[b] - ctx1.blocks[b]))) == 0.0
        assert float(np.max(np.abs(q2.blocks[b] - q1.blocks[b]))) == 0.0


def test_deterministic_content_hash_caching() -> None:
    clear_global_note_cache()
    calls: list[list[str]] = []

    def spy_encoder(texts: Sequence[str]) -> np.ndarray:
        calls.append(list(texts))
        return _deterministic_mock_encoder(texts, dim=16)

    emb = FrozenClinicalNoteEmbedder(
        encode_fn=spy_encoder,
        encode_fn_id="spy_cache_v1",
        use_global_cache=True,
    )
    notes = [
        "CT chest shows no evidence of progression.",
        "**CT chest shows no evidence of progression.**",  # identical after markdown strip
        "MRI brain reveals new enhancing lesion.",
        "CT chest shows no evidence of progression.",
    ]
    e1, n1 = emb.encode_texts(notes)
    assert len(calls) == 1
    assert len(calls[0]) == 2  # only 2 unique canonical texts encoded!
    assert float(np.max(np.abs(e1[0] - e1[1]))) == 0.0
    assert float(np.max(np.abs(e1[0] - e1[3]))) == 0.0

    # Second call in reversed order must hit cache 100% (zero new encoder invocations)
    e2, n2 = emb.encode_texts(list(reversed(notes)))
    assert len(calls) == 1
    assert emb.last_encode_stats["n_encoded"] == 0.0
    assert float(np.max(np.abs(e2[::-1] - e1))) == 0.0
    assert float(np.max(np.abs(n2[::-1] - n1))) == 0.0

    st = global_note_cache_stats()
    assert st["entries"] >= 2
    assert st["hits"] == 2  # 2 unique canonical keys looked up once each in reversed call


def test_edge_cases_empty_single_note_mixed_missing_and_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. All-empty histories -> graceful (n, 0) blocks
    empty_h = tuple(PatientHistory() for _ in range(16))
    emb_empty = FrozenClinicalNoteEmbedder(
        encode_fn=_deterministic_mock_encoder,
        encode_fn_id="mock_edge_v1",
        use_global_cache=False,
    )
    bf_empty = emb_empty.fit_transform(empty_h)
    assert bf_empty.total_dim == 0
    assert bf_empty.blocks["neural_semantic_svd"].shape == (16, 0)
    assert bf_empty.blocks["neural_drift_svd"].shape == (16, 0)
    q_empty = emb_empty.transform(empty_h[:4])
    assert q_empty.blocks["neural_semantic_svd"].shape == (4, 0)
    assert q_empty.blocks["neural_drift_svd"].shape == (4, 0)

    # 2. Single-note histories -> semantic non-empty, drift cleanly (n, 0)
    single_h = tuple(
        PatientHistory(
            notes=(PatientNote(day=-10.0, note_type="clinic", text=f"Visit {i}: {'no progression' if i % 2 == 0 else 'active progression'}"),)
        )
        for i in range(24)
    )
    emb_s = emb_empty.clone()
    bf_s = emb_s.fit_transform(single_h)
    assert bf_s.blocks["neural_semantic_svd"].shape[1] > 0
    assert bf_s.blocks["neural_drift_svd"].shape == (24, 0)

    # 3. Mixed train (some empty patients) + query with all-empty histories -> finite zero outputs
    mixed_h = tuple(
        PatientHistory() if i % 5 == 0 else single_h[i]
        for i in range(24)
    )
    emb_m = emb_empty.clone()
    bf_m = emb_m.fit_transform(mixed_h)
    assert np.all(np.isfinite(bf_m.concat()))
    q_all_missing = emb_m.transform(tuple(PatientHistory() for _ in range(5)))
    assert q_all_missing.blocks["neural_semantic_svd"].shape == (5, bf_m.blocks["neural_semantic_svd"].shape[1])
    assert np.all(np.isfinite(q_all_missing.concat()))

    # 4. Graceful CPU fallback when device="cuda:0" but CUDA unavailable
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    emb_fb = FrozenClinicalNoteEmbedder(device="cuda:0", precision="fp16")
    dev, dt, use_cuda = emb_fb._resolve_torch_device_and_dtype(torch)
    assert dev.type == "cpu"
    assert dt == torch.float32
    assert use_cuda is False


@pytest.mark.skipif(
    not Path(DEFAULT_CLINICAL_ENCODER_PATH).exists(),
    reason="Local TinyOncBERT checkpoint not available",
)
def test_tinyoncbert_negation_paraphrase_chunking_and_drift() -> None:
    """Real offline TinyOncBERT check: negation repulsion, paraphrase clustering, long-note chunking, drift."""
    emb = FrozenClinicalNoteEmbedder(
        model_name_or_path="tinyoncbert",
        device="auto",
        max_length=256,
        chunk_strategy="sliding",
        max_chunks_per_note=4,
        batch_size=32,
        use_global_cache=True,
    )

    # 1. Negation sensitivity (pre-negation + post-negation) & paraphrase clustering
    probe_texts = [
        "CT chest shows no evidence of progression.",
        "CT chest shows evidence of progression.",
        "Patient denies dyspnea and chest pain.",
        "Patient reports dyspnea and chest pain.",
        "Pleural effusion absent on chest radiograph.",
        "Pleural effusion present on chest radiograph.",
        "Liver parenchyma is unremarkable.",
        "Liver parenchyma is abnormal.",
        "CT shows progressive hepatic metastases.",
        "Imaging demonstrates worsening liver secondary lesions.",
    ]
    E, norms = emb.encode_texts(probe_texts)
    assert E.shape == (len(probe_texts), 384)
    assert np.all(np.isfinite(E)) and np.all(np.isfinite(norms))

    cos_prog_neg = float(np.dot(E[0], E[1]))
    cos_denies = float(np.dot(E[2], E[3]))
    cos_absent = float(np.dot(E[4], E[5]))
    cos_unrem = float(np.dot(E[6], E[7]))
    cos_paraphrase = float(np.dot(E[8], E[9]))

    assert cos_prog_neg < 0.35, f"Expected strong negation separation for progression pair, got {cos_prog_neg:.4f}"
    assert cos_denies < 0.35, f"Expected strong negation separation for denies pair, got {cos_denies:.4f}"
    assert cos_absent < 0.50, f"Expected post-negation separation for absent pair, got {cos_absent:.4f}"
    assert cos_unrem < 0.40, f"Expected post-negation separation for unremarkable pair, got {cos_unrem:.4f}"
    assert cos_paraphrase > 0.55, f"Expected high paraphrase similarity, got {cos_paraphrase:.4f}"
    assert cos_paraphrase - cos_prog_neg > 0.35

    # 2. Long-note chunking: >500-word note where ONLY late Assessment & Plan differs
    filler = (
        "Routine interval oncology follow-up visit. Vital signs are stable and physical "
        "examination is unremarkable. Patient continues current supportive medications "
        "without new dermatologic or gastrointestinal complaints. Laboratory review shows "
        "stable complete blood count and electrolytes within reference limits. "
    ) * 11  # ~400 words (~500 tokens > 256)
    long_prog = filler + (
        " Assessment and Plan: Interval restaging CT demonstrates rapid radiographic disease "
        "progression with multiple new enlarging hepatic metastases, worsening malignant pleural "
        "effusion, and progressive mediastinal lymphadenopathy. Patient reports severe dyspnea, "
        "progressive bone pain, and marked functional decline. Discontinue current regimen and "
        "initiate urgent salvage systemic therapy."
    )
    long_resp = filler + (
        " Assessment and Plan: Interval restaging CT demonstrates complete clinical and "
        "radiographic response with no evidence of disease progression, no hepatic metastases, "
        "pleural effusion absent, and resolution of mediastinal lymphadenopathy. Patient denies "
        "dyspnea or pain and maintains full functional independence. Continue surveillance."
    )

    emb_head = FrozenClinicalNoteEmbedder(
        model_name_or_path="tinyoncbert",
        device="auto",
        max_length=256,
        chunk_strategy="head",
        max_chunks_per_note=1,
        batch_size=16,
        use_global_cache=True,
    )
    E_head, _ = emb_head.encode_texts([long_prog, long_resp])
    E_slide, _ = emb.encode_texts([long_prog, long_resp])

    cos_head = float(np.dot(E_head[0], E_head[1]))
    l2_head = float(np.linalg.norm(E_head[0] - E_head[1]))
    l2_slide = float(np.linalg.norm(E_slide[0] - E_slide[1]))
    assert cos_head > 0.999999 and l2_head < 1e-5, (
        f"Head-only truncation should completely miss late section: cos={cos_head:.7f}, l2={l2_head:.6f}"
    )
    assert l2_slide > 0.04, (
        f"Sliding-window chunking must separate differing late Assessment & Plan: l2={l2_slide:.5f}"
    )
    # After fold-local centering, shared boilerplate prefix cancels out so SVD PC1 separates them perfectly
    long_histories = [
        PatientHistory(notes=(PatientNote(day=-5.0, note_type="clinic", text=long_prog if i % 2 == 0 else long_resp),))
        for i in range(12)
    ]
    bf_head = emb_head.clone().fit_transform(long_histories)
    bf_slide = emb.clone().fit_transform(long_histories)
    assert bf_head.blocks["neural_semantic_svd"].shape[1] == 0, "Head truncation should see zero variance"
    assert bf_slide.blocks["neural_semantic_svd"].shape[1] >= 1, "Sliding chunking should recover late variance"
    labels = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(12)])
    pc1 = bf_slide.blocks["neural_semantic_svd"][:, 0]
    assert abs(float(np.corrcoef(pc1, labels)[0, 1])) > 0.999

    # 3. Longitudinal trajectory drift + recency + zero query leakage on real TinyOncBERT
    worsening = PatientHistory(
        notes=(
            PatientNote(day=-120.0, note_type="consult", text="CT chest shows no evidence of progression."),
            PatientNote(day=-5.0, note_type="clinic", text="CT chest shows evidence of progression."),
        )
    )
    resolving = PatientHistory(
        notes=(
            PatientNote(day=-120.0, note_type="consult", text="CT chest shows evidence of progression."),
            PatientNote(day=-5.0, note_type="clinic", text="CT chest shows no evidence of progression."),
        )
    )
    stable = PatientHistory(
        notes=(
            PatientNote(day=-120.0, note_type="consult", text="CT chest shows no evidence of progression."),
            PatientNote(day=-5.0, note_type="clinic", text="CT chest shows no evidence of progression."),
        )
    )
    pbatch = emb.embed_histories([worsening, resolving, stable])
    # Worsening and resolving drifts must be exact negatives of each other
    drift_cos = float(
        np.dot(pbatch.drift_embeds[0], pbatch.drift_embeds[1])
        / (np.linalg.norm(pbatch.drift_embeds[0]) * np.linalg.norm(pbatch.drift_embeds[1]))
    )
    assert drift_cos < -0.999, f"Expected opposite drift vectors, got cos={drift_cos:.5f}"
    # Stable patient has zero drift distance; worsening/resolving have large drift distance
    late_early_idx = 7  # sem_traj__late_vs_early_cos_dist
    assert pbatch.traj_scalars[2, late_early_idx] < 1e-6
    assert pbatch.traj_scalars[0, late_early_idx] > 0.5
    assert pbatch.traj_scalars[1, late_early_idx] > 0.5
    # Recency embedding must be closer to day -5 note than day -120 note
    assert float(np.dot(pbatch.recency_embeds[0], E[1])) > float(np.dot(pbatch.recency_embeds[0], E[0]))

    # Real-model exact 0.0 query-batch leakage check
    train_h = [worsening, resolving, stable] * 8
    emb_fit = emb.clone()
    emb_fit.fit(train_h)
    q1 = emb_fit.transform([worsening])
    q4 = emb_fit.transform([worsening, resolving, stable, resolving])
    for b in NEURAL_BLOCK_ORDER:
        if q1.blocks[b].shape[1] > 0:
            assert float(np.max(np.abs(q1.blocks[b][0] - q4.blocks[b][0]))) == 0.0


@pytest.mark.skipif(
    (not torch.cuda.is_available()) or (not Path(DEFAULT_CLINICAL_ENCODER_PATH).exists()),
    reason="CUDA GPU or local TinyOncBERT unavailable",
)
def test_gpu_peak_vram_strictly_under_3gib_and_released() -> None:
    """Verify GPU inference stays strictly < 3.0 GiB VRAM and releases memory immediately."""
    clear_global_note_cache()
    notes = [
        f"Oncology clinic note #{i}. "
        + "Interval CT chest demonstrates stable pulmonary nodule without hepatic lesions. " * 22
        + ("Assessment: no evidence of progression." if i % 2 == 0 else "Assessment: progressive disease noted.")
        for i in range(96)
    ]
    emb = FrozenClinicalNoteEmbedder(
        model_name_or_path="tinyoncbert",
        device="cuda:0",
        precision="fp16",
        batch_size=32,
        max_length=256,
        chunk_strategy="sliding",
        max_chunks_per_note=4,
        use_global_cache=False,
        release_model_after_encode=True,
    )
    E, _ = emb.encode_texts(notes)
    assert E.shape == (96, 384)
    assert np.all(np.isfinite(E))
    assert emb.last_peak_vram_gib < 3.0, f"Peak VRAM exceeded 3.0 GiB: {emb.last_peak_vram_gib:.3f} GiB"
    assert emb.last_peak_vram_gib < 1.5, f"Unexpectedly high TinyOncBERT VRAM: {emb.last_peak_vram_gib:.3f} GiB"
    # Verify weights and activations were immediately released from GPU memory
    post_alloc_gib = float(torch.cuda.memory_allocated()) / (1024.0**3)
    assert post_alloc_gib < 0.05, f"GPU memory not released after encoding: {post_alloc_gib:.3f} GiB"


def test_integration_with_featurizer_v2_exact_zero_leakage() -> None:
    """Verify FrozenClinicalNoteEmbedder attaches cleanly to MultimodalLongitudinalFeaturizerV2."""
    from oci.swarm_pipeline.featurizer_v2 import (
        CANONICAL_BLOCK_ORDER_V2,
        MultimodalLongitudinalFeaturizerV2,
    )

    study = _make_text_study(n_ctx=60, n_q=16, seed=41)
    emb = FrozenClinicalNoteEmbedder(
        encode_fn=_deterministic_mock_encoder,
        encode_fn_id="mock_v2_int",
        semantic_mean_dim=10,
        semantic_recency_dim=6,
        drift_svd_dim=6,
        use_global_cache=False,
    )
    feat_v2 = MultimodalLongitudinalFeaturizerV2(note_embedder=emb)
    cache = feat_v2.prepare_cache(study)
    tr_idx = np.arange(45)
    va_idx = np.arange(45, 60)

    tr_bf, va_bf, q_bf = feat_v2.clone().fit_transform_fold_with_query(
        study, tr_idx, va_idx, cache=cache
    )
    assert tr_bf.block_order == CANONICAL_BLOCK_ORDER_V2
    assert tr_bf.blocks["text_embed_sem"].shape[1] > 0
    assert tr_bf.blocks["text_embed_drift"].shape[1] > 0

    # Query-batch independence check through FeaturizerV2
    assert study.X_manual_ctx is not None and study.X_manual_q is not None
    assert study.histories_ctx is not None and study.histories_q is not None
    f_direct = feat_v2.clone().fit(
        study.X_manual_ctx[tr_idx],
        tuple(study.histories_ctx[int(i)] for i in tr_idx),
        feature_names=study.manual_feature_names,
    )
    q_one = f_direct.transform(study.X_manual_q[:1], study.histories_q[:1])
    for b in ("text_embed_sem", "text_embed_drift"):
        assert float(np.max(np.abs(q_one.blocks[b][0] - q_bf.blocks[b][0]))) == 0.0

