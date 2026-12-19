"""Comprehensive unit, invariance, and representation tests for oci.swarm_pipeline.featurizer_v2."""
from __future__ import annotations

import hashlib
from pathlib import Path
import time

import numpy as np
import pytest

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from benchmarks.swarm_bench_v1.schema import FactualStudy, PatientHistory, PatientNote
from oci.swarm_pipeline.featurizer import BlockFeatures
from oci.swarm_pipeline.featurizer_v2 import (
    CADENCE_BLOCKS_V2,
    CANONICAL_BLOCK_ORDER_V2,
    COMPACT_BLOCKS_V2,
    HIGHDIM_BLOCKS_V2,
    BlockFeaturesV2,
    MultimodalLongitudinalFeaturizerV2,
    extract_note_numeric_mentions,
    tokenize_clinical_scope,
)
from oci.swarm_pipeline.neural_text import FrozenClinicalNoteEmbedder


def _mock_deterministic_note_encoder(texts: list[str]) -> np.ndarray:
    """Pure CPU deterministic mock note encoder capturing clinical polarity & wording."""
    d = 24
    out = np.zeros((len(texts), d), dtype=np.float64)
    for i, txt in enumerate(texts):
        low = txt.lower()
        # Deterministic hash-projected bag-of-words features
        for tok in low.replace(".", " ").replace(",", " ").replace(";", " ").split():
            h = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:2], "little") % d
            sgn = 1.0 if (h[2] & 1) else -1.0
            out[i, idx] += sgn
        # Explicit negation/severity axis for drift signal
        if "severe" in low or "worsening" in low:
            out[i, 0] += 3.0
        if "ruled out" in low or "absent" in low or "denies" in low or "no " in low:
            out[i, 1] += 3.0
        if float(np.linalg.norm(out[i])) < 1e-12:
            out[i, 0] = 1.0
    return out


class _MockCallableEmbedder:
    """Simple duck-typed note encoder exposing only encode_texts(texts)."""

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return _mock_deterministic_note_encoder(texts)


def _make_synthetic_multimodal_study(
    *,
    n_ctx: int = 160,
    n_q: int = 40,
    seed: int = 42,
) -> FactualStudy:
    rng = np.random.default_rng(seed)
    n_tot = n_ctx + n_q
    X = rng.standard_normal((n_tot, 6))
    # Correlated column 0 with columns 2, 4, 5 for MAR recovery testing
    X[:, 0] = 0.7 * X[:, 2] - 0.5 * X[:, 4] + 0.3 * X[:, 5] + 0.3 * rng.standard_normal(n_tot)
    X[:, 1] = (X[:, 1] > 0.0).astype(np.float64)
    X[:, 3] = (X[:, 3] > 0.4).astype(np.float64)
    # MAR missingness on col 0 + MCAR on col 2
    miss0 = rng.random(n_tot) < (1.0 / (1.0 + np.exp(-(X[:, 2] - 0.8))))
    miss2 = rng.random(n_tot) < 0.08
    X[miss0, 0] = np.nan
    X[miss2, 2] = np.nan

    histories: list[PatientHistory] = []
    for i in range(n_tot):
        base_v = float(rng.normal(50.0, 10.0))
        slope_v = float(rng.normal(0.0, 2.5))
        vol_v = float(rng.uniform(0.5, 4.0))
        days = (-120.0, -90.0, -60.0, -25.0, -5.0)
        vals_a = tuple(
            (d, base_v + slope_v * (d / 30.0) + float(rng.normal(0.0, vol_v)))
            for d in days
        )
        vals_b = tuple(
            (d, 10.0 + 0.05 * base_v + float(rng.normal(0.0, 1.0)))
            for d in (-80.0, -20.0, -3.0)
        )
        worsening = i % 3 == 0
        resolving = i % 3 == 1
        m_early = 12.0 + float(rng.normal(0.0, 1.0))
        m_late = m_early + (6.0 if worsening else (-5.0 if resolving else 0.0))
        if worsening:
            txt_early = (
                f"Routine check. Tremor ruled out, rash absent. "
                f"Index alpha was {m_early:.2f}, ratio 115/72."
            )
            txt_late = (
                f"Follow up. Severe tremor noted, possible rash. "
                f"Index alpha rose to {m_late:.2f}, ratio 138/88."
            )
        elif resolving:
            txt_early = (
                f"Acute visit. Severe tremor, active rash. "
                f"Index alpha measured {m_early:.2f}, ratio 140/90."
            )
            txt_late = (
                f"Follow up. Tremor not seen, rash: none. "
                f"Index alpha dropped from {m_early:.2f} down to {m_late:.2f}, ratio 112/70."
            )
        else:
            txt_early = (
                f"Baseline check. Mild fatigue, denies cough. "
                f"Index alpha of {m_early:.2f}, ratio 120/78."
            )
            txt_late = (
                f"Routine visit. Mild fatigue, cough unlikely. "
                f"Index alpha at {m_late:.2f}, ratio 121/79."
            )

        notes = (
            PatientNote(day=-110.0, note_type="consult", text=txt_early),
            PatientNote(day=-55.0, note_type="progress", text=txt_early),
            PatientNote(day=-6.0, note_type="progress" if i % 2 == 0 else "urgent", text=txt_late),
        )
        histories.append(
            PatientHistory(
                notes=notes,
                labs={"chan_a": vals_a} if i % 10 != 0 else {},
                vitals={"chan_b": vals_b},
                pros={"score_x": ((-45.0, float(rng.uniform(0, 10))), (-4.0, float(rng.uniform(0, 10))))},
            )
        )

    A_ctx = rng.integers(0, 2, size=n_ctx, dtype=np.int64)
    Y_ctx = rng.standard_normal(n_ctx)
    return FactualStudy(
        study_id="unit_test_multimodal_v2",
        outcome_type="continuous",
        modality="multimodal",
        A_ctx=A_ctx,
        Y_ctx=Y_ctx,
        n_q=n_q,
        X_manual_ctx=X[:n_ctx].copy(),
        X_manual_q=X[n_ctx:].copy(),
        manual_feature_names=("f0", "f1_bin", "f2", "f3_bin", "f4", "f5"),
        histories_ctx=tuple(histories[:n_ctx]),
        histories_q=tuple(histories[n_ctx:]),
    )


def test_static_anti_cheating_audit_v2() -> None:
    root = Path(__file__).resolve().parents[1]
    rep = audit_estimator_source([root / "oci/swarm_pipeline/featurizer_v2.py"])
    assert rep.passed, f"Static anti-cheating violations: {rep.violations}"


def test_canonical_block_order_and_separated_cadence_block() -> None:
    study = _make_synthetic_multimodal_study(n_ctx=120, n_q=30, seed=5)
    feat = MultimodalLongitudinalFeaturizerV2()
    ctx_bf, q_bf = feat.fit_transform_study(study)

    assert isinstance(ctx_bf, BlockFeatures)
    assert isinstance(ctx_bf, BlockFeaturesV2)
    assert ctx_bf.block_order == CANONICAL_BLOCK_ORDER_V2
    assert q_bf.block_order == CANONICAL_BLOCK_ORDER_V2
    assert ctx_bf.metadata["compact_blocks"] == COMPACT_BLOCKS_V2
    assert ctx_bf.metadata["highdim_blocks"] == HIGHDIM_BLOCKS_V2
    assert ctx_bf.metadata["cadence_blocks"] == CADENCE_BLOCKS_V2

    # Without note_embedder, neural blocks must be cleanly (n, 0)
    assert ctx_bf.blocks["text_embed_sem"].shape == (120, 0)
    assert ctx_bf.blocks["text_embed_drift"].shape == (120, 0)
    assert q_bf.blocks["text_embed_sem"].shape == (30, 0)
    assert q_bf.blocks["text_embed_drift"].shape == (30, 0)

    # Separated cadence block must be non-empty and hold ALL utilization/count/span/burst/days_since_last
    cad_names = ctx_bf.feature_names["cadence"]
    assert len(cad_names) > 0
    assert any(nm.startswith("ts_cad__") for nm in cad_names)
    assert any(nm.startswith("note_cad__") for nm in cad_names)
    assert any("days_since_last" in nm for nm in cad_names)
    assert any("burst" in nm for nm in cad_names)
    assert any(nm.startswith("note_type__") for nm in cad_names)

    # Clinical state blocks must have ZERO utilization/cadence leakage
    forbidden_in_state = (
        "cad__",
        "note_type__",
        "days_since_last",
        "time_since_last",
        "__count",
        "__present",
        "burst",
        "span_days",
        "obs_30d",
    )
    for b in ("longitudinal_ts", "text_numeric", "text_svd", "text_temporal", "text_lexical"):
        for nm in ctx_bf.feature_names[b]:
            assert not any(tok in nm for tok in forbidden_in_state), (
                f"Cadence/utilization feature {nm!r} leaked into clinical block {b!r}"
            )

    # Verify cadence-invariance of clinical text blocks when identical notes are duplicated
    dup_h: list[PatientHistory] = []
    for i in range(40):
        txt = "severe dyspnea noted" if i % 2 == 0 else "mild fatigue noted"
        k_copies = 1 if i < 20 else 5
        notes = tuple(PatientNote(day=-10.0, note_type="clinic", text=txt) for _ in range(k_copies))
        dup_h.append(PatientHistory(notes=notes))
    bf_dup = MultimodalLongitudinalFeaturizerV2().fit_transform(None, tuple(dup_h))
    # Patient 0 (1 copy) vs Patient 20 (5 copies of exact same note on same day):
    # cadence must differ, while text_lexical and text_svd must be identical!
    assert float(np.max(np.abs(bf_dup.blocks["cadence"][0] - bf_dup.blocks["cadence"][20]))) > 0.5
    assert float(np.max(np.abs(bf_dup.blocks["text_lexical"][0] - bf_dup.blocks["text_lexical"][20]))) < 1e-12
    assert float(np.max(np.abs(bf_dup.blocks["text_svd"][0] - bf_dup.blocks["text_svd"][20]))) < 1e-12

    # Verify unobserved lab days_since_last is upper-bound imputed (NOT median-lag conflated)
    ts_names_cad = ctx_bf.feature_names["cadence"]
    dsl_col = ts_names_cad.index("ts_cad_ch__labs__chan_a__days_since_last")
    # Patients i % 10 == 0 have labs={} (never measured); others have chan_a at day -5
    unobs_vals = ctx_bf.blocks["cadence"][[i for i in range(120) if i % 10 == 0], dsl_col]
    obs_vals = ctx_bf.blocks["cadence"][[i for i in range(120) if i % 10 != 0], dsl_col]
    assert float(np.min(unobs_vals)) > float(np.max(obs_vals)) + 0.5


@pytest.mark.parametrize("embedder_mode", ["none", "duck_typed", "frozen_provider"])
def test_zero_query_batch_leakage_and_row_order_invariance_exact(embedder_mode: str) -> None:
    study = _make_synthetic_multimodal_study(n_ctx=120, n_q=32, seed=7)
    if embedder_mode == "none":
        emb = None
    elif embedder_mode == "duck_typed":
        emb = _MockCallableEmbedder()
    else:
        emb = FrozenClinicalNoteEmbedder(
            encode_fn=_mock_deterministic_note_encoder,
            encode_fn_id="mock_v2_test",
            use_global_cache=False,
            semantic_block_name="text_embed_sem",
            drift_block_name="text_embed_drift",
        )

    feat = MultimodalLongitudinalFeaturizerV2(note_embedder=emb)
    ctx_bf, q_bf = feat.fit_transform_study(study)

    if emb is None:
        assert ctx_bf.blocks["text_embed_sem"].shape[1] == 0
        assert ctx_bf.blocks["text_embed_drift"].shape[1] == 0
    else:
        assert ctx_bf.blocks["text_embed_sem"].shape[1] > 0
        assert ctx_bf.blocks["text_embed_drift"].shape[1] > 0

    assert study.X_manual_q is not None and study.histories_q is not None
    q_single = feat.transform(study.X_manual_q[:1], study.histories_q[:1])

    X_q_mut = study.X_manual_q.copy()
    X_q_mut[1:] = X_q_mut[1:] * 100.0 + 999.0
    X_q_mut[2, :] = np.nan
    h_q_mut = [study.histories_q[0]]
    for _ in range(1, study.n_q):
        h_q_mut.append(
            PatientHistory(
                notes=(
                    PatientNote(
                        day=-1.0,
                        note_type="unseen_type",
                        text="Unseen vocabulary zeta omega 99999.5, index alpha rose to 5000.0",
                    ),
                ),
                labs={"chan_a": ((-1.0, 9999.0),), "unseen_lab": ((-2.0, 42.0),)},
                vitals={"chan_b": ((-1.0, -9999.0),)},
            )
        )
    q_mut = feat.transform(X_q_mut, tuple(h_q_mut))

    for b in CANONICAL_BLOCK_ORDER_V2:
        if q_bf.blocks[b].shape[1] > 0:
            diff_orig = float(np.max(np.abs(q_single.blocks[b][0] - q_bf.blocks[b][0])))
            diff_mut = float(np.max(np.abs(q_single.blocks[b][0] - q_mut.blocks[b][0])))
            assert diff_orig == 0.0, f"[{embedder_mode}] Batch-size drift in {b}: {diff_orig}"
            assert diff_mut == 0.0, f"[{embedder_mode}] Query-batch leakage in {b}: {diff_mut}"

    # Row-order permutation invariance
    rng = np.random.default_rng(123)
    perm = rng.permutation(study.n_q)
    inv_perm = np.argsort(perm)
    q_perm = feat.transform(
        study.X_manual_q[perm],
        tuple(study.histories_q[int(i)] for i in perm),
    )
    for b in CANONICAL_BLOCK_ORDER_V2:
        if q_bf.blocks[b].shape[1] > 0:
            diff_p = float(np.max(np.abs(q_perm.blocks[b][inv_perm] - q_bf.blocks[b])))
            assert diff_p == 0.0, f"[{embedder_mode}] Query permutation drift in {b}: {diff_p}"


@pytest.mark.parametrize("embedder_mode", ["none", "duck_typed", "frozen_provider"])
def test_fold_local_zero_val_leakage_and_cache_equivalence_exact(embedder_mode: str) -> None:
    study = _make_synthetic_multimodal_study(n_ctx=120, n_q=20, seed=19)
    tr_idx = np.arange(0, 90)
    va_idx = np.arange(90, 120)

    def _make_emb() -> object | None:
        if embedder_mode == "none":
            return None
        if embedder_mode == "duck_typed":
            return _MockCallableEmbedder()
        # Use default block names ("neural_semantic_svd", "neural_drift_svd") to verify auto-mapping!
        return FrozenClinicalNoteEmbedder(
            encode_fn=_mock_deterministic_note_encoder,
            encode_fn_id="mock_fold_v2",
            use_global_cache=False,
        )

    feat_uncached = MultimodalLongitudinalFeaturizerV2(note_embedder=_make_emb())
    tr_u, va_u, q_u = feat_uncached.fit_transform_fold_with_query(study, tr_idx, va_idx)

    feat_cached = MultimodalLongitudinalFeaturizerV2(note_embedder=_make_emb())
    cache = feat_cached.prepare_cache(study)
    tr_c, va_c, q_c = feat_cached.fit_transform_fold_with_query(study, tr_idx, va_idx, cache=cache)

    for b in CANONICAL_BLOCK_ORDER_V2:
        assert tr_u.feature_names[b] == tr_c.feature_names[b]
        if tr_u.blocks[b].shape[1] > 0:
            assert float(np.max(np.abs(tr_u.blocks[b] - tr_c.blocks[b]))) == 0.0, f"Cache mismatch tr[{b}]"
            assert float(np.max(np.abs(va_u.blocks[b] - va_c.blocks[b]))) == 0.0, f"Cache mismatch va[{b}]"
            assert float(np.max(np.abs(q_u.blocks[b] - q_c.blocks[b]))) == 0.0, f"Cache mismatch q[{b}]"

    # Mutate validation rows [1:] wildly and confirm train & val[0] are bit-for-bit untouched
    assert study.X_manual_ctx is not None and study.histories_ctx is not None
    X_ctx_mut = study.X_manual_ctx.copy()
    X_ctx_mut[va_idx[1:]] = 7777.0
    h_ctx_mut = list(study.histories_ctx)
    for idx in va_idx[1:]:
        h_ctx_mut[int(idx)] = PatientHistory(
            notes=(PatientNote(day=-1.0, note_type="mut", text="novelword 12345 severe worsening"),),
            labs={"new_only_in_val": ((-2.0, 999.0),)},
        )
    study_mut = FactualStudy(
        study_id=study.study_id + "_valmut",
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx,
        Y_ctx=study.Y_ctx,
        n_q=study.n_q,
        X_manual_ctx=X_ctx_mut,
        X_manual_q=study.X_manual_q,
        manual_feature_names=study.manual_feature_names,
        histories_ctx=tuple(h_ctx_mut),
        histories_q=study.histories_q,
    )
    feat_mut = MultimodalLongitudinalFeaturizerV2(note_embedder=_make_emb())
    tr_m, va_m = feat_mut.fit_transform_fold(study_mut, tr_idx, va_idx)
    for b in CANONICAL_BLOCK_ORDER_V2:
        assert tr_m.feature_names[b] == tr_u.feature_names[b]
        if tr_u.blocks[b].shape[1] > 0:
            assert float(np.max(np.abs(tr_m.blocks[b] - tr_u.blocks[b]))) == 0.0, f"Val leak in tr[{b}]"
            assert float(np.max(np.abs(va_m.blocks[b][0] - va_u.blocks[b][0]))) == 0.0, f"Val leak in va[0][{b}]"


def test_manual_permutation_affine_and_binary_flip_equivariance_with_mar_missingness() -> None:
    rng = np.random.default_rng(31)
    n_tr, n_te, d = 220, 60, 6
    X = rng.standard_normal((n_tr + n_te, d))
    # Strong correlations so MAR ridge imputation IS active on both col 0 (cont) and col 4 (bin)!
    X[:, 0] = 0.8 * X[:, 2] - 0.5 * X[:, 3] + 0.3 * rng.standard_normal(n_tr + n_te)
    X[:, 1] = (X[:, 1] > 0.2).astype(np.float64)
    X[:, 4] = (0.9 * X[:, 5] + 0.5 * X[:, 2] + 0.3 * rng.standard_normal(n_tr + n_te) > 0.0).astype(
        np.float64
    )
    # Inject MAR missingness in col 0 and col 4
    X[rng.random(n_tr + n_te) < (1.0 / (1.0 + np.exp(-(X[:, 2] - 0.6)))), 0] = np.nan
    X[rng.random(n_tr + n_te) < 0.18, 4] = np.nan

    X_tr, X_te = X[:n_tr], X[n_tr:]
    f1 = MultimodalLongitudinalFeaturizerV2(mar_impute_manual=True)
    bf_tr1 = f1.fit_transform(X_tr, None, feature_names=tuple(f"col_{j}" for j in range(d)))
    bf_te1 = f1.transform(X_te, None)

    assert bf_tr1.metadata["manual_binary_indices"] == (1, 4)
    assert bf_tr1.metadata["manual_continuous_indices"] == (0, 2, 3, 5)
    assert bf_tr1.metadata["manual_missing_source_cols"] == (0, 4)
    assert bf_tr1.metadata["manual_raw_slice"] == slice(0, d)
    assert bf_tr1.metadata["manual_missing_indicator_slice"] == slice(d, d + 2)
    assert 0 in bf_tr1.metadata["manual_mar_imputed_cols"]
    assert 4 in bf_tr1.metadata["manual_mar_imputed_cols"]

    # Permute columns + rename headers + binary {0,1} flip + continuous affine scaling (pos & neg)
    perm = np.array([4, 0, 5, 1, 3, 2])
    signs = np.ones(d, dtype=np.float64)
    X_mod = X.copy()
    X_mod[:, 0] = 7.5 * X_mod[:, 0] - 13.2
    X_mod[:, 2] = -3.2 * X_mod[:, 2] + 5.0
    signs[2] = -1.0
    X_mod[:, 5] = -0.4 * X_mod[:, 5] + 100.0
    signs[5] = -1.0
    X_mod[:, 1] = 1.0 - X_mod[:, 1]
    X_mod[:, 4] = 1.0 - X_mod[:, 4]
    signs[1] = -1.0
    signs[4] = -1.0

    f2 = MultimodalLongitudinalFeaturizerV2(mar_impute_manual=True)
    bf_tr2 = f2.fit_transform(X_mod[:n_tr, perm], None, feature_names=tuple(f"ren_{j}" for j in range(d)))
    bf_te2 = f2.transform(X_mod[n_tr:, perm], None)

    expected_te_raw = bf_te1.blocks["manual"][:, perm] * signs[perm][None, :]
    actual_te_raw = bf_te2.blocks["manual"][:, :d]
    assert float(np.max(np.abs(actual_te_raw - expected_te_raw))) < 1e-11

    assert bf_tr2.metadata["manual_missing_source_cols"] == (0, 1)
    expected_miss = bf_te1.blocks["manual"][:, [d + 1, d + 0]]
    actual_miss = bf_te2.blocks["manual"][:, d:]
    assert float(np.max(np.abs(actual_miss - expected_miss))) < 1e-11


def test_multivariate_mar_imputation_recovery_vs_median() -> None:
    rng = np.random.default_rng(2026)
    n_tr, n_q = 400, 250
    n_tot = n_tr + n_q
    X_true = rng.standard_normal((n_tot, 6))
    # Correlated biomarker col 0 = linear combination of observed cols 1, 2, 3 + small noise
    X_true[:, 0] = (
        0.75 * X_true[:, 1]
        - 0.60 * X_true[:, 2]
        + 0.45 * X_true[:, 3]
        + 0.25 * rng.standard_normal(n_tot)
    )
    # Independent noise column 4 (should gracefully fall back to univariate median!)
    X_true[:, 4] = rng.standard_normal(n_tot)

    X_obs = X_true.copy()
    # Strong MAR mechanism on col 0 (missing preferentially when col 1 > 0.3 -> ~40% missing)
    p_miss0 = 1.0 / (1.0 + np.exp(-2.2 * (X_true[:, 1] - 0.3)))
    miss0 = rng.random(n_tot) < p_miss0
    miss4 = rng.random(n_tot) < 0.25
    X_obs[miss0, 0] = np.nan
    X_obs[miss4, 4] = np.nan

    f_mar = MultimodalLongitudinalFeaturizerV2(mar_impute_manual=True)
    f_mar.fit_transform(X_obs[:n_tr], None)
    q_mar = f_mar.transform(X_obs[n_tr:], None)

    f_med = MultimodalLongitudinalFeaturizerV2(mar_impute_manual=False)
    f_med.fit_transform(X_obs[:n_tr], None)
    q_med = f_med.transform(X_obs[n_tr:], None)

    # Evaluate R^2 specifically on HELD-OUT MISSING entries of col 0
    q_miss0 = miss0[n_tr:]
    assert int(np.sum(q_miss0)) >= 40
    y_true_miss = X_true[n_tr:][q_miss0, 0]
    y_true_std = (y_true_miss - float(np.mean(X_true[:n_tr, 0]))) / float(np.std(X_true[:n_tr, 0]))

    pred_mar = q_mar.blocks["manual"][q_miss0, 0]
    pred_med = q_med.blocks["manual"][q_miss0, 0]

    # Exact R^2 (both direct standardized and linear-scale R^2)
    r2_mar = 1.0 - float(np.mean((y_true_std - pred_mar) ** 2) / np.var(y_true_std))
    r2_med = 1.0 - float(np.mean((y_true_std - pred_med) ** 2) / np.var(y_true_std))
    assert r2_mar > 0.85, f"Expected MAR ridge recovery R^2 > 0.85, got {r2_mar:.3f}"
    assert r2_med < 0.05, f"Expected univariate median R^2 <= 0 on MAR missing entries, got {r2_med:.3f}"

    # Uncorrelated col 4 must gracefully fall back to univariate (not MAR-imputed)
    assert 0 in q_mar.metadata["manual_mar_imputed_cols"]
    assert 4 not in q_mar.metadata["manual_mar_imputed_cols"]

    # Low-sample graceful fallback (n_tr = 10 < mar_min_obs)
    f_small = MultimodalLongitudinalFeaturizerV2(mar_impute_manual=True)
    bf_small = f_small.fit_transform(X_obs[:10], None)
    assert bf_small.metadata["manual_mar_imputed_cols"] == ()
    assert np.all(np.isfinite(bf_small.blocks["manual"]))


def test_clinical_negation_post_negation_clause_scope_and_uncertainty() -> None:
    # 1. Post-negation phrases MUST tag preceding clause tokens (never leave them affirmed!)
    post_cases = [
        ("metastasis ruled out", "NEG_metastasis", "metastasis"),
        ("Intracranial metastatic lesions ruled out.", "NEG_metastatic", "metastatic"),
        ("effusion absent", "NEG_effusion", "effusion"),
        ("Pleural effusion is absent on chest radiograph.", "NEG_effusion", "effusion"),
        ("mutation negative", "NEG_mutation", "mutation"),
        ("progression unlikely", "NEG_progression", "progression"),
        ("adenopathy not seen", "NEG_adenopathy", "adenopathy"),
        ("adenopathy excluded", "NEG_adenopathy", "adenopathy"),
        ("adenopathy denied", "NEG_adenopathy", "adenopathy"),
        ("neuropathy: none", "NEG_neuropathy", "neuropathy"),
    ]
    for sentence, expected_neg, forbidden_aff in post_cases:
        toks, _, n_neg, n_unc = tokenize_clinical_scope(sentence)
        assert expected_neg in toks, f"Expected {expected_neg!r} in {sentence!r}, got {sorted(toks)}"
        assert forbidden_aff not in toks, f"Affirmed {forbidden_aff!r} leaked in {sentence!r}: {sorted(toks)}"
        assert n_neg >= 1 and n_unc == 0

    # Active pre-negation with "ruled out"
    toks_act, _, _, _ = tokenize_clinical_scope("Imaging ruled out intracranial metastasis.")
    assert "imaging" in toks_act and "NEG_imaging" not in toks_act
    assert "NEG_intracranial" in toks_act and "NEG_metastasis" in toks_act
    assert "metastasis" not in toks_act

    # 2. Clause-bounded scope: >3 words negated within clause, stopped by punctuation/contrast conjunctions
    long_neg = "No radiological evidence of acute intracranial hemorrhage or new metastatic brain lesions."
    toks_long, _, _, _ = tokenize_clinical_scope(long_neg)
    assert "NEG_hemorrhage" in toks_long
    assert "NEG_metastatic" in toks_long
    assert "NEG_brain" in toks_long
    assert "NEG_lesions" in toks_long
    assert "metastatic" not in toks_long and "lesions" not in toks_long

    for contrast in (
        "No fever, but dyspnea.",
        "No fever but dyspnea.",
        "No fever; however dyspnea noted.",
        "No fever although dyspnea present.",
        "No fever with dyspnea.",
    ):
        toks_c, _, _, _ = tokenize_clinical_scope(contrast)
        assert "NEG_fever" in toks_c and "fever" not in toks_c, f"Failed on {contrast!r}: {toks_c}"
        assert "dyspnea" in toks_c and "NEG_dyspnea" not in toks_c, f"Failed on {contrast!r}: {toks_c}"

    # 3. Uncertainty / hedging (UNC_<tok>) strictly distinct from hard negation (NEG_<tok>)
    unc_cases = [
        ("possible effusion", "UNC_effusion", "effusion"),
        ("probable metastasis", "UNC_metastasis", "metastasis"),
        ("suspected recurrence", "UNC_recurrence", "recurrence"),
        ("cannot exclude progression", "UNC_progression", "progression"),
        ("progression cannot be excluded", "UNC_progression", "progression"),
        ("progression not ruled out", "UNC_progression", "progression"),
        ("lesion equivocal on scan", "UNC_lesion", "lesion"),
        ("adenopathy questionable", "UNC_adenopathy", "adenopathy"),
        ("CT ordered to rule out progression", "UNC_progression", "progression"),
    ]
    for sentence, expected_unc, base_tok in unc_cases:
        toks_u, _, n_neg, n_unc = tokenize_clinical_scope(sentence)
        assert expected_unc in toks_u, f"Expected {expected_unc!r} in {sentence!r}, got {sorted(toks_u)}"
        assert ("NEG_" + base_tok) not in toks_u, f"Hard NEG leaked into UNC in {sentence!r}: {sorted(toks_u)}"
        assert base_tok not in toks_u, f"Affirmed leaked into UNC in {sentence!r}: {sorted(toks_u)}"
        assert n_unc >= 1 and n_neg == 0

    # 4. End-to-end featurizer separation of "progression ruled out" vs "progression noted" vs "cannot exclude progression"
    n = 90
    labels = np.array([i % 3 for i in range(n)], dtype=np.int64)
    histories = []
    for lbl in labels:
        if lbl == 0:
            txt = "Scan summary: progression ruled out."
        elif lbl == 1:
            txt = "Scan summary: cannot exclude progression."
        else:
            txt = "Scan summary: progression noted."
        histories.append(PatientHistory(notes=(PatientNote(day=-5.0, note_type="rad", text=txt),)))

    bf = MultimodalLongitudinalFeaturizerV2().fit_transform(None, tuple(histories))
    lex_names = bf.feature_names["text_lexical"]
    assert "tlex__NEG_progression" in lex_names
    assert "tlex__UNC_progression" in lex_names
    assert "tlex__progression" in lex_names

    X_lex = bf.blocks["text_lexical"]
    # "progression ruled out" (lbl=0) must be far from "progression noted" (lbl=2) and "cannot exclude" (lbl=1)
    assert float(np.linalg.norm(X_lex[0] - X_lex[2])) > 1.0
    assert float(np.linalg.norm(X_lex[0] - X_lex[1])) > 1.0
    assert float(np.linalg.norm(X_lex[1] - X_lex[2])) > 1.0


def test_index_date_day0_recency_decay_and_trajectories() -> None:
    # 1. Single-note index-date (day = 0.0) decay: day -5 vs day -300 vs no mention
    n = 90
    groups = np.array([i % 3 for i in range(n)], dtype=np.int64)
    histories: list[PatientHistory] = []
    for g in groups:
        if g == 0:
            # Recent mention at day -5
            notes = (PatientNote(day=-5.0, note_type="clinic", text="severe dyspnea noted"),)
            labs = {"biomarker": ((-5.0, 20.0),)}
        elif g == 1:
            # Ancient mention at day -300 (same text, same lab value, much older!)
            notes = (PatientNote(day=-300.0, note_type="clinic", text="severe dyspnea noted"),)
            labs = {"biomarker": ((-300.0, 20.0),)}
        else:
            # Control: recent mention without dyspnea, normal baseline lab
            notes = (PatientNote(day=-5.0, note_type="clinic", text="stable routine check"),)
            labs = {"biomarker": ((-5.0, 10.0),)}
        histories.append(PatientHistory(notes=notes, labs=labs))

    bf = MultimodalLongitudinalFeaturizerV2(recency_taus=(30.0, 180.0)).fit_transform(
        None, tuple(histories)
    )
    temp_names = bf.feature_names["text_temporal"]
    lex_names = bf.feature_names["text_lexical"]
    ts_names = bf.feature_names["longitudinal_ts"]
    cad_names = bf.feature_names["cadence"]

    # Index-anchored note recency at tau=30: day -5 >> day -300 ~ control (no mention)
    idx_r30 = temp_names.index("trec30__dyspnea")
    v_r30 = bf.blocks["text_temporal"][:, idx_r30]
    m_rec5 = float(np.mean(v_r30[groups == 0]))
    m_anc300 = float(np.mean(v_r30[groups == 1]))
    m_none = float(np.mean(v_r30[groups == 2]))
    assert m_rec5 > m_anc300 + 1.0, f"Expected day -5 >> day -300 in trec30: {m_rec5} vs {m_anc300}"
    assert abs(m_anc300 - m_none) < 0.01 * abs(m_rec5 - m_none)

    # Index-anchored note recency at tau=180: gentler decay so day -300 > control and day -5 > day -300
    idx_r180 = temp_names.index("trec180__dyspnea")
    v_r180 = bf.blocks["text_temporal"][:, idx_r180]
    m180_5 = float(np.mean(v_r180[groups == 0]))
    m180_300 = float(np.mean(v_r180[groups == 1]))
    m180_none = float(np.mean(v_r180[groups == 2]))
    assert m180_5 > m180_300 > m180_none + 0.1

    # Ever-mentioned text_lexical still preserves day -300 == day -5
    idx_lex = lex_names.index("tlex__dyspnea")
    v_lex = bf.blocks["text_lexical"][:, idx_lex]
    assert abs(float(np.mean(v_lex[groups == 0])) - float(np.mean(v_lex[groups == 1]))) < 1e-9

    # Index-anchored lab recency deviation (ts__labs__biomarker__rec30_idx):
    # day -5 elevated lab retains high value, day -300 decays cleanly toward 0.0!
    idx_ts_r30 = ts_names.index("ts__labs__biomarker__rec30_idx")
    v_ts_r30 = bf.blocks["longitudinal_ts"][:, idx_ts_r30]
    assert float(np.mean(v_ts_r30[groups == 0])) > 0.5
    assert abs(float(np.mean(v_ts_r30[groups == 1]))) < 0.01

    # Explicit days_since_last in cadence separates day -300 from day -5
    idx_dsl = cad_names.index("note_cad__days_since_last")
    v_dsl = bf.blocks["cadence"][:, idx_dsl]
    assert float(np.mean(v_dsl[groups == 1])) > float(np.mean(v_dsl[groups == 0])) + 1.0

    # 2. Multi-point longitudinal TS dynamics (slope, nadir, peak, volatility, CV, window30 shift, accel)
    rng = np.random.default_rng(101)
    m_n = 100
    true_slopes = rng.normal(0.0, 3.0, size=m_n)
    true_nadirs = rng.normal(10.0, 2.0, size=m_n)
    true_peaks = rng.normal(35.0, 4.0, size=m_n)
    true_vols = rng.uniform(0.2, 5.0, size=m_n)
    days_base = (-120.0, -90.0, -60.0, -25.0, -2.0)
    h_ts = [
        PatientHistory(
            labs={
                "trend_sig": tuple((d, 50.0 + float(true_slopes[i]) * (d / 30.0)) for d in days_base),
                "nadir_peak": ((-120.0, 20.0), (-60.0, float(true_nadirs[i])), (-20.0, float(true_peaks[i])), (-2.0, 22.0)),
                "vol_sig": (
                    (-90.0, 20.0 - float(true_vols[i])),
                    (-60.0, 20.0 + float(true_vols[i])),
                    (-25.0, 20.0 - float(true_vols[i])),
                    (-5.0, 20.0 + float(true_vols[i])),
                ),
            }
        )
        for i in range(m_n)
    ]
    bf_ts = MultimodalLongitudinalFeaturizerV2().fit_transform(None, tuple(h_ts))
    tnm = bf_ts.feature_names["longitudinal_ts"]
    Xts = bf_ts.blocks["longitudinal_ts"]
    assert float(np.corrcoef(Xts[:, tnm.index("ts__labs__trend_sig__slope30")], true_slopes)[0, 1]) > 0.999
    assert float(np.corrcoef(Xts[:, tnm.index("ts__labs__trend_sig__delta")], true_slopes)[0, 1]) > 0.999
    assert float(np.corrcoef(Xts[:, tnm.index("ts__labs__trend_sig__win30_minus_prior")], true_slopes)[0, 1]) > 0.999
    assert float(np.corrcoef(Xts[:, tnm.index("ts__labs__nadir_peak__min")], true_nadirs)[0, 1]) > 0.999
    assert float(np.corrcoef(Xts[:, tnm.index("ts__labs__nadir_peak__max")], true_peaks)[0, 1]) > 0.999
    assert float(np.corrcoef(Xts[:, tnm.index("ts__labs__vol_sig__std")], true_vols)[0, 1]) > 0.999
    assert float(np.corrcoef(Xts[:, tnm.index("ts__labs__vol_sig__cv")], true_vols)[0, 1]) > 0.999


def test_richer_narrative_numeric_extraction_and_trajectories() -> None:
    # Direct parser verification on softer English narrative patterns (zero hardcoded lab names)
    m_prep = dict(extract_note_numeric_mentions("alpha of 4.2, beta at 5.1, gamma was 6.3."))
    assert m_prep["alpha"] == pytest.approx(4.2)
    assert m_prep["beta"] == pytest.approx(5.1)
    assert m_prep["gamma"] == pytest.approx(6.3)

    m_verb = dict(extract_note_numeric_mentions("marker rose to 7.4; score dropped to 3.1; panel measured 8.9."))
    assert m_verb["marker"] == pytest.approx(7.4)
    assert m_verb["score"] == pytest.approx(3.1)
    assert m_verb["panel"] == pytest.approx(8.9)

    # Comparative "dropped from X down to Y" binds BOTH values to subject with zero garbage "down" key
    m_comp = extract_note_numeric_mentions("biomarker dropped from 11.8 down to 8.4 g/dL.")
    comp_keys = [k for k, _ in m_comp]
    assert "down" not in comp_keys
    assert [v for k, v in m_comp if k == "biomarker"] == pytest.approx([11.8, 8.4])

    # Duration & structural ordinal filtering ("over 6 weeks", "cycle 4", "3 days ago")
    m_dur = extract_note_numeric_mentions("biomarker increased over 6 weeks since cycle 4 and 3 days ago.")
    assert m_dur == []

    # Post-value label fallback ("8.4 g/dL zval")
    m_post = dict(extract_note_numeric_mentions("8.4 g/dL zval."))
    assert m_post["zval"] == pytest.approx(8.4)

    # End-to-end narrative trajectory recovery
    rng = np.random.default_rng(202)
    n = 100
    true_slope = rng.normal(0.0, 4.0, size=n)
    true_sys = rng.normal(125.0, 15.0, size=n)
    true_dia = rng.normal(78.0, 8.0, size=n)
    histories = []
    for i in range(n):
        v0 = 20.0 - 3.0 * float(true_slope[i])
        v1 = 20.0 - 1.5 * float(true_slope[i])
        v2 = 20.0
        notes = (
            PatientNote(day=-90.0, note_type="lab", text=f"Baseline zscore was {v0:.3f}, cuff measured {true_sys[i]:.1f}/{true_dia[i]:.1f}."),
            PatientNote(day=-45.0, note_type="lab", text=f"Repeat zscore of {v1:.3f}."),
            PatientNote(day=-2.0, note_type="lab", text=f"Follow-up zscore changed from {v1:.3f} to {v2:.3f}."),
        )
        histories.append(PatientHistory(notes=notes))

    bf = MultimodalLongitudinalFeaturizerV2().fit_transform(None, tuple(histories))
    tn_names = bf.feature_names["text_numeric"]
    X_tn = bf.blocks["text_numeric"]
    assert float(np.corrcoef(X_tn[:, tn_names.index("note_num__zscore__slope30")], true_slope)[0, 1]) > 0.99
    assert float(np.corrcoef(X_tn[:, tn_names.index("note_num__zscore__delta")], true_slope)[0, 1]) > 0.995
    assert float(np.corrcoef(X_tn[:, tn_names.index("note_num__cuff__last")], true_sys)[0, 1]) > 0.995
    assert float(np.corrcoef(X_tn[:, tn_names.index("note_num__cuff__slash2__last")], true_dia)[0, 1]) > 0.995


def test_edge_cases_and_fast_5fold_runtime() -> None:
    rng = np.random.default_rng(77)

    # Case 1: Tabular-only with all-NaN col, +/-Inf, constant col, unseen query NaN
    X_tr = rng.standard_normal((40, 4))
    X_tr[:, 1] = np.nan
    X_tr[:, 2] = 5.0
    X_tr[0, 0] = np.inf
    X_tr[1, 0] = -np.inf
    X_q = rng.standard_normal((1, 4))
    X_q[0, 3] = np.nan
    X_q[0, 2] = 999.0
    f = MultimodalLongitudinalFeaturizerV2()
    tr_bf = f.fit_transform(X_tr, None)
    q_bf = f.transform(X_q, None)
    assert tr_bf.blocks["manual"].shape == (40, 5)
    assert q_bf.blocks["manual"].shape == (1, 5)
    assert q_bf.blocks["manual"][0, 2] == 0.0
    assert tr_bf.nonempty_blocks == ("manual",)
    assert q_bf.blocks["cadence"].shape == (1, 0)

    # Case 2: All-empty histories
    empty_h = tuple(PatientHistory() for _ in range(12))
    bf_empty = MultimodalLongitudinalFeaturizerV2().fit_transform(None, empty_h)
    assert bf_empty.total_dim == 0
    assert bf_empty.n_samples == 12
    assert bf_empty.compact_matrix().shape == (12, 0)
    assert bf_empty.cadence_matrix().shape == (12, 0)

    # Case 3: Single-note identical-day histories (no recency variation or temporal span -> text_temporal empty)
    single_h = tuple(
        PatientHistory(
            notes=(PatientNote(day=-5.0, note_type="clinic", text=f"symptom {'alpha' if i % 2 == 0 else 'beta'} present"),)
        )
        for i in range(30)
    )
    bf_s = MultimodalLongitudinalFeaturizerV2().fit_transform(None, single_h)
    assert bf_s.blocks["longitudinal_ts"].shape == (30, 0)
    assert bf_s.blocks["text_temporal"].shape == (30, 0)
    assert bf_s.blocks["text_lexical"].shape[1] > 0
    assert bf_s.blocks["text_svd"].shape[1] > 0

    # Case 4: Note-list order permutation invariance (exact 0.0 across all blocks)
    study_ord = _make_synthetic_multimodal_study(n_ctx=80, n_q=20, seed=66)
    assert study_ord.histories_ctx is not None and study_ord.histories_q is not None
    study_rev = FactualStudy(
        study_id=study_ord.study_id + "_rev",
        outcome_type=study_ord.outcome_type,
        modality=study_ord.modality,
        A_ctx=study_ord.A_ctx,
        Y_ctx=study_ord.Y_ctx,
        n_q=study_ord.n_q,
        X_manual_ctx=study_ord.X_manual_ctx,
        X_manual_q=study_ord.X_manual_q,
        manual_feature_names=study_ord.manual_feature_names,
        histories_ctx=tuple(
            PatientHistory(notes=tuple(reversed(h.notes)), labs=h.labs, vitals=h.vitals, pros=h.pros)
            for h in study_ord.histories_ctx
        ),
        histories_q=tuple(
            PatientHistory(notes=tuple(reversed(h.notes)), labs=h.labs, vitals=h.vitals, pros=h.pros)
            for h in study_ord.histories_q
        ),
    )
    c1, q1 = MultimodalLongitudinalFeaturizerV2().fit_transform_study(study_ord)
    c2, q2 = MultimodalLongitudinalFeaturizerV2().fit_transform_study(study_rev)
    for b in CANONICAL_BLOCK_ORDER_V2:
        if c1.blocks[b].shape[1] > 0:
            assert float(np.max(np.abs(c1.blocks[b] - c2.blocks[b]))) == 0.0
            assert float(np.max(np.abs(q1.blocks[b] - q2.blocks[b]))) == 0.0

    # Case 5: Fast 5-fold multimodal runtime check (single-threaded CPU)
    study = _make_synthetic_multimodal_study(n_ctx=800, n_q=200, seed=55)
    t0 = time.perf_counter()
    feat = MultimodalLongitudinalFeaturizerV2()
    cache = feat.prepare_cache(study)
    n = study.n_ctx
    folds = np.arange(n) % 5
    for k in range(5):
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        tr_b, va_b, q_b = feat.fit_transform_fold_with_query(study, tr_idx, va_idx, cache=cache)
        assert tr_b.n_samples == len(tr_idx)
        assert va_b.n_samples == len(va_idx)
        assert q_b.n_samples == study.n_q
    elapsed = time.perf_counter() - t0
    assert elapsed < 6.0, f"5-fold multimodal V2 featurization too slow: {elapsed:.2f}s"


def test_embedder_edge_cases_and_wide_mar() -> None:
    rng = np.random.default_rng(303)
    emb = FrozenClinicalNoteEmbedder(
        encode_fn=_mock_deterministic_note_encoder,
        encode_fn_id="mock_edge_v2",
        use_global_cache=False,
    )

    # 1. Tabular-only study with note_embedder provided -> clean (n, 0) neural blocks, zero error
    X_tab = rng.standard_normal((80, 5))
    study_tab = FactualStudy(
        study_id="tab_with_emb",
        outcome_type="continuous",
        modality="tabular_only",
        A_ctx=rng.integers(0, 2, size=60, dtype=np.int64),
        Y_ctx=rng.standard_normal(60),
        n_q=20,
        X_manual_ctx=X_tab[:60],
        X_manual_q=X_tab[60:],
    )
    f_tab = MultimodalLongitudinalFeaturizerV2(note_embedder=emb)
    c_tab = f_tab.prepare_cache(study_tab)
    tr_b, va_b, q_b = f_tab.fit_transform_fold_with_query(
        study_tab, np.arange(0, 45), np.arange(45, 60), cache=c_tab
    )
    assert tr_b.blocks["text_embed_sem"].shape == (45, 0)
    assert va_b.blocks["text_embed_drift"].shape == (15, 0)
    assert q_b.blocks["text_embed_sem"].shape == (20, 0)

    # 2. Labs-only histories (zero notes) with note_embedder provided -> clean (n, 0) neural blocks
    h_labs = tuple(
        PatientHistory(labs={"k": ((-5.0 - float(i % 15), float(rng.normal())),)}) for i in range(50)
    )
    study_labs = FactualStudy(
        study_id="labs_only_with_emb",
        outcome_type="continuous",
        modality="longitudinal_text_only",
        A_ctx=rng.integers(0, 2, size=40, dtype=np.int64),
        Y_ctx=rng.standard_normal(40),
        n_q=10,
        histories_ctx=h_labs[:40],
        histories_q=h_labs[40:],
    )
    f_labs = MultimodalLongitudinalFeaturizerV2(note_embedder=emb)
    c_labs = f_labs.prepare_cache(study_labs)
    ctx_l, q_l = f_labs.fit_transform_study(study_labs, cache=c_labs)
    assert ctx_l.blocks["longitudinal_ts"].shape[1] > 0
    assert ctx_l.blocks["cadence"].shape[1] > 0
    assert ctx_l.blocks["text_embed_sem"].shape == (40, 0)
    assert q_l.blocks["text_embed_drift"].shape == (10, 0)

    # 3. Query with all-empty notes when train had notes -> finite zero-padded neural blocks
    study_mm = _make_synthetic_multimodal_study(n_ctx=80, n_q=10, seed=88)
    f_mm = MultimodalLongitudinalFeaturizerV2(note_embedder=emb)
    f_mm.fit_transform(study_mm.X_manual_ctx, study_mm.histories_ctx)
    empty_q = tuple(PatientHistory() for _ in range(10))
    q_empty_notes = f_mm.transform(study_mm.X_manual_q, empty_q)
    assert q_empty_notes.blocks["text_embed_sem"].shape[0] == 10
    assert np.all(np.isfinite(q_empty_notes.blocks["text_embed_sem"]))
    assert np.all(np.isfinite(q_empty_notes.blocks["text_embed_drift"]))

    # 4. Wide correlated MAR (d=48, 8 missing cols) fast, finite, high recovery
    n_w = 320
    Z_lat = rng.standard_normal((n_w, 4))
    load = rng.standard_normal((4, 48))
    X_w_true = Z_lat @ load + 0.25 * rng.standard_normal((n_w, 48))
    X_w_obs = X_w_true.copy()
    for j in range(8):
        m = rng.random(n_w) < 0.25
        X_w_obs[m, j] = np.nan
    f_w = MultimodalLongitudinalFeaturizerV2(mar_impute_manual=True)
    tr_w = f_w.fit_transform(X_w_obs[:220], None)
    te_w = f_w.transform(X_w_obs[220:], None)
    assert len(tr_w.metadata["manual_mar_imputed_cols"]) == 8
    assert np.all(np.isfinite(te_w.blocks["manual"]))
    # Check recovery on held-out missing entries of col 0
    m0 = ~np.isfinite(X_w_obs[220:, 0])
    y_t = X_w_true[220:][m0, 0]
    y_t = (y_t - float(np.mean(X_w_true[:220, 0]))) / float(np.std(X_w_true[:220, 0]))
    r2_w = 1.0 - float(np.mean((y_t - te_w.blocks["manual"][m0, 0]) ** 2) / np.var(y_t))
    assert r2_w > 0.85, f"Wide MAR recovery R^2={r2_w:.3f}"

