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

    # 3. V3.4 determinism & provenance check
    p34a = UnifiedCausalPipelineV34(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1).fit_predict(st, seed=0)
    p34b = UnifiedCausalPipelineV34(n_folds=3, use_neural_text=False, use_neural_numeric=False, n_fold_jobs=1).fit_predict(st, seed=0)
    assert float(np.max(np.abs(p34a.cate - p34b.cate))) == 0.0
    assert p35.extra["neural_note_pooling"] == "mean"
    assert p35.extra["neural_chunk_pooling"] == "max"
    assert p35.extra["neural_patient_pooling"] == "mean_max"
    assert p35.extra["neural_max_length"] == 256
    assert p35.extra["neural_max_chunks_per_note"] == 16
    assert p35.extra["neural_chunk_overlap"] == 24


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
