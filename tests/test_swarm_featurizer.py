"""Comprehensive unit & invariance tests for oci.swarm_pipeline.featurizer."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from benchmarks.swarm_bench_v1.schema import FactualStudy, PatientHistory, PatientNote
from oci.swarm_pipeline import (
    CANONICAL_BLOCK_ORDER,
    BlockFeatures,
    MultimodalLongitudinalFeaturizer,
)


def _make_synthetic_multimodal_study(
    *,
    n_ctx: int = 160,
    n_q: int = 40,
    seed: int = 42,
) -> FactualStudy:
    rng = np.random.default_rng(seed)
    n_tot = n_ctx + n_q
    X = rng.standard_normal((n_tot, 6))
    X[:, 1] = (X[:, 1] > 0.0).astype(np.float64)
    X[:, 3] = (X[:, 3] > 0.4).astype(np.float64)
    # Inject missingness in col 0 and col 2
    miss0 = rng.random(n_tot) < 0.12
    miss2 = rng.random(n_tot) < 0.08
    X[miss0, 0] = np.nan
    X[miss2, 2] = np.nan

    histories: list[PatientHistory] = []
    for i in range(n_tot):
        base_v = float(rng.normal(50.0, 10.0))
        slope_v = float(rng.normal(0.0, 2.5))
        vol_v = float(rng.uniform(0.5, 4.0))
        days = (-120.0, -90.0, -60.0, -30.0, -5.0)
        vals_a = tuple(
            (d, base_v + slope_v * (d / 30.0) + float(rng.normal(0.0, vol_v)))
            for d in days
        )
        vals_b = tuple(
            (d, 10.0 + 0.5 * base_v * 0.1 + float(rng.normal(0.0, 1.0)))
            for d in (-80.0, -20.0, -3.0)
        )
        # Alternate symptoms & negations over time
        worsening = (i % 3 == 0)
        resolving = (i % 3 == 1)
        m_early = 12.0 + float(rng.normal(0.0, 1.0))
        m_late = m_early + (6.0 if worsening else (-5.0 if resolving else 0.0))
        if worsening:
            txt_early = f"Routine check. No tremor, rash absent. Index alpha is {m_early:.2f}, ratio 115/72."
            txt_late = f"Follow up. Severe tremor noted, persistent rash. Index alpha: {m_late:.2f}, ratio 138/88."
        elif resolving:
            txt_early = f"Acute visit. Severe tremor, active rash. Index alpha is {m_early:.2f}, ratio 140/90."
            txt_late = f"Follow up. Denies tremor, rash: none. Index alpha: {m_late:.2f}, ratio 112/70."
        else:
            txt_early = f"Baseline check. Mild fatigue, denies cough. Index alpha is {m_early:.2f}, ratio 120/78."
            txt_late = f"Routine visit. Mild fatigue, no cough. Index alpha: {m_late:.2f}, ratio 121/79."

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
        study_id="unit_test_multimodal",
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


def test_static_anti_cheating_audit() -> None:
    root = Path(__file__).resolve().parents[1]
    rep = audit_estimator_source(
        [
            root / "oci/swarm_pipeline/__init__.py",
            root / "oci/swarm_pipeline/featurizer.py",
        ]
    )
    assert rep.passed, f"Static anti-cheating violations: {rep.violations}"


def test_zero_query_batch_leakage_exact() -> None:
    study = _make_synthetic_multimodal_study(n_ctx=120, n_q=32, seed=7)
    feat = MultimodalLongitudinalFeaturizer()
    ctx_bf, q_bf = feat.fit_transform_study(study)

    assert ctx_bf.block_order == CANONICAL_BLOCK_ORDER
    assert q_bf.block_order == CANONICAL_BLOCK_ORDER
    assert len(ctx_bf.nonempty_blocks) == 6

    # Single query row alone
    assert study.X_manual_q is not None and study.histories_q is not None
    q_single = feat.transform(study.X_manual_q[:1], study.histories_q[:1])

    # Wildly shifted & mutated companion batch rows [1:]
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
                        text="Unseen vocabulary zeta omega 99999.5, index alpha is 5000.0",
                    ),
                ),
                labs={"chan_a": ((-1.0, 9999.0),), "unseen_lab": ((-2.0, 42.0),)},
                vitals={"chan_b": ((-1.0, -9999.0),)},
            )
        )
    q_mut = feat.transform(X_q_mut, tuple(h_q_mut))

    for b in CANONICAL_BLOCK_ORDER:
        diff_orig = float(np.max(np.abs(q_single.blocks[b][0] - q_bf.blocks[b][0]))) if q_bf.blocks[b].shape[1] > 0 else 0.0
        diff_mut = float(np.max(np.abs(q_single.blocks[b][0] - q_mut.blocks[b][0]))) if q_mut.blocks[b].shape[1] > 0 else 0.0
        assert diff_orig == 0.0, f"Batch-size discrepancy in block {b}: {diff_orig}"
        assert diff_mut == 0.0, f"Query-batch leakage in block {b}: {diff_mut}"


def test_query_row_order_invariance_exact() -> None:
    study = _make_synthetic_multimodal_study(n_ctx=100, n_q=25, seed=11)
    feat = MultimodalLongitudinalFeaturizer()
    _, q_bf = feat.fit_transform_study(study)

    rng = np.random.default_rng(123)
    perm = rng.permutation(study.n_q)
    inv_perm = np.argsort(perm)
    assert study.X_manual_q is not None and study.histories_q is not None
    q_perm_bf = feat.transform(
        study.X_manual_q[perm],
        tuple(study.histories_q[int(i)] for i in perm),
    )

    for b in CANONICAL_BLOCK_ORDER:
        if q_bf.blocks[b].shape[1] > 0:
            diff = float(np.max(np.abs(q_perm_bf.blocks[b][inv_perm] - q_bf.blocks[b])))
            assert diff == 0.0, f"Query row-order discrepancy in block {b}: {diff}"


def test_fold_local_zero_val_leakage_and_cache_equivalence() -> None:
    study = _make_synthetic_multimodal_study(n_ctx=120, n_q=20, seed=19)
    tr_idx = np.arange(0, 90)
    va_idx = np.arange(90, 120)

    feat_uncached = MultimodalLongitudinalFeaturizer()
    tr_u, va_u, q_u = feat_uncached.fit_transform_fold_with_query(study, tr_idx, va_idx)

    feat_cached = MultimodalLongitudinalFeaturizer()
    cache = feat_cached.prepare_cache(study)
    tr_c, va_c, q_c = feat_cached.fit_transform_fold_with_query(study, tr_idx, va_idx, cache=cache)

    for b in CANONICAL_BLOCK_ORDER:
        if tr_u.blocks[b].shape[1] > 0:
            assert float(np.max(np.abs(tr_u.blocks[b] - tr_c.blocks[b]))) == 0.0
            assert float(np.max(np.abs(va_u.blocks[b] - va_c.blocks[b]))) == 0.0
            assert float(np.max(np.abs(q_u.blocks[b] - q_c.blocks[b]))) == 0.0

    # Mutate validation rows [1:] wildly and confirm train & val[0] are untouched
    assert study.X_manual_ctx is not None and study.histories_ctx is not None
    X_ctx_mut = study.X_manual_ctx.copy()
    X_ctx_mut[va_idx[1:]] = 7777.0
    h_ctx_mut = list(study.histories_ctx)
    for idx in va_idx[1:]:
        h_ctx_mut[int(idx)] = PatientHistory(
            notes=(PatientNote(day=-1.0, note_type="mut", text="novelword 12345"),),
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
    feat_mut = MultimodalLongitudinalFeaturizer()
    tr_m, va_m = feat_mut.fit_transform_fold(study_mut, tr_idx, va_idx)
    for b in CANONICAL_BLOCK_ORDER:
        assert tr_m.feature_names[b] == tr_u.feature_names[b]
        if tr_u.blocks[b].shape[1] > 0:
            assert float(np.max(np.abs(tr_m.blocks[b] - tr_u.blocks[b]))) == 0.0
            assert float(np.max(np.abs(va_m.blocks[b][0] - va_u.blocks[b][0]))) == 0.0


def test_manual_column_permutation_affine_and_binary_flip_equivariance() -> None:
    rng = np.random.default_rng(31)
    n_tr, n_te, d = 200, 50, 6
    X = rng.standard_normal((n_tr + n_te, d))
    X[:, 1] = (X[:, 1] > 0.2).astype(np.float64)
    X[:, 4] = (X[:, 4] > -0.3).astype(np.float64)
    X[rng.random(n_tr + n_te) < 0.1, 0] = np.nan
    X[rng.random(n_tr + n_te) < 0.1, 4] = np.nan

    X_tr, X_te = X[:n_tr], X[n_tr:]
    f1 = MultimodalLongitudinalFeaturizer()
    bf_tr1 = f1.fit_transform(X_tr, None, feature_names=tuple(f"col_{j}" for j in range(d)))
    bf_te1 = f1.transform(X_te, None)

    assert bf_tr1.metadata["manual_binary_indices"] == (1, 4)
    assert bf_tr1.metadata["manual_continuous_indices"] == (0, 2, 3, 5)
    assert bf_tr1.metadata["manual_missing_source_cols"] == (0, 4)

    # 1. Column permutation + header rename + binary {0,1} flip + continuous affine scaling
    perm = np.array([4, 0, 5, 1, 3, 2])
    signs = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    X_mod = X.copy()
    # Continuous affine transforms (positive and negative slope)
    X_mod[:, 0] = 7.5 * X_mod[:, 0] - 13.2
    X_mod[:, 2] = -3.2 * X_mod[:, 2] + 5.0
    signs[2] = -1.0
    # Binary coding flip (x -> 1 - x)
    X_mod[:, 1] = 1.0 - X_mod[:, 1]
    X_mod[:, 4] = 1.0 - X_mod[:, 4]
    signs[1] = -1.0
    signs[4] = -1.0

    X_tr_mod = X_mod[:n_tr, perm]
    X_te_mod = X_mod[n_tr:, perm]
    f2 = MultimodalLongitudinalFeaturizer()
    bf_tr2 = f2.fit_transform(X_tr_mod, None, feature_names=tuple(f"renamed_{j}" for j in range(d)))
    bf_te2 = f2.transform(X_te_mod, None)

    # Raw columns should match permuted columns with exact sign flip
    expected_te_raw = bf_te1.blocks["manual"][:, perm] * signs[perm][None, :]
    actual_te_raw = bf_te2.blocks["manual"][:, :d]
    assert float(np.max(np.abs(actual_te_raw - expected_te_raw))) < 1e-11

    # Missingness indicators should match (col 4 is at perm pos 0, col 0 is at perm pos 1)
    assert bf_tr2.metadata["manual_missing_source_cols"] == (0, 1)
    expected_miss = bf_te1.blocks["manual"][:, [d + 1, d + 0]]
    actual_miss = bf_te2.blocks["manual"][:, d:]
    assert float(np.max(np.abs(actual_miss - expected_miss))) < 1e-11


def test_zero_nan_inf_and_modality_edge_cases() -> None:
    rng = np.random.default_rng(77)

    # Case 1: Tabular-only with all-NaN col, Inf/-Inf, constant col, unseen query NaN
    X_tr = rng.standard_normal((40, 4))
    X_tr[:, 1] = np.nan
    X_tr[:, 2] = 5.0
    X_tr[0, 0] = np.inf
    X_tr[1, 0] = -np.inf
    X_q = rng.standard_normal((1, 4))
    X_q[0, 3] = np.nan  # unseen missingness in query only
    X_q[0, 2] = 999.0   # unseen shift on train-constant col
    f = MultimodalLongitudinalFeaturizer()
    tr_bf = f.fit_transform(X_tr, None)
    q_bf = f.transform(X_q, None)
    assert tr_bf.blocks["manual"].shape[1] == 5  # 4 cols + 1 miss indicator for col 0 only
    assert q_bf.blocks["manual"].shape == (1, 5)
    assert q_bf.blocks["manual"][0, 2] == 0.0  # train-constant col stays 0.0
    assert q_bf.nonempty_blocks == ("manual",)

    # Case 2: All-empty histories only
    empty_h = tuple(PatientHistory() for _ in range(12))
    f2 = MultimodalLongitudinalFeaturizer()
    bf_empty = f2.fit_transform(None, empty_h)
    assert bf_empty.total_dim == 0
    assert bf_empty.n_samples == 12
    assert bf_empty.compact_matrix().shape == (12, 0)
    assert bf_empty.highdim_matrix().shape == (12, 0)

    # Case 3: Single-note histories (no temporal span -> text_temporal stays empty)
    single_h = tuple(
        PatientHistory(
            notes=(PatientNote(day=-5.0, note_type="clinic", text=f"symptom {'alpha' if i % 2 == 0 else 'beta'} present"),)
        )
        for i in range(30)
    )
    f3 = MultimodalLongitudinalFeaturizer()
    bf_s = f3.fit_transform(None, single_h)
    assert bf_s.blocks["longitudinal_ts"].shape == (30, 0)
    assert bf_s.blocks["text_temporal"].shape == (30, 0)
    assert bf_s.blocks["text_lexical"].shape[1] > 0
    assert bf_s.blocks["text_svd"].shape[1] > 0


def test_longitudinal_ts_slope_nadir_volatility_recovery() -> None:
    rng = np.random.default_rng(101)
    n = 120
    true_slopes = rng.normal(0.0, 3.0, size=n)
    true_nadirs = rng.normal(10.0, 2.0, size=n)
    true_vols = rng.uniform(0.2, 5.0, size=n)
    true_burst = rng.integers(1, 6, size=n)

    days_base = np.array([-120.0, -90.0, -60.0, -30.0, 0.0])
    histories: list[PatientHistory] = []
    for i in range(n):
        # Pure linear trajectory for channel "trend_sig"
        trend_obs = tuple((float(d), 50.0 + float(true_slopes[i]) * (float(d) / 30.0)) for d in days_base)
        # Trajectory with exact nadir at day -60 for channel "nadir_sig"
        nadir_obs = (
            (-120.0, 20.0),
            (-60.0, float(true_nadirs[i])),
            (-10.0, 22.0),
        )
        # Alternating trajectory with exact std == true_vols[i]
        v = float(true_vols[i])
        vol_obs = ((-90.0, 10.0 - v), (-60.0, 10.0 + v), (-30.0, 10.0 - v), (-5.0, 10.0 + v))
        # Extra recent obs in last 30 days
        burst_obs = tuple((-float(k + 1), 1.0) for k in range(int(true_burst[i])))
        histories.append(
            PatientHistory(
                labs={"trend_sig": trend_obs, "nadir_sig": nadir_obs, "vol_sig": vol_obs},
                vitals={"burst_sig": ((-150.0, 1.0),) + burst_obs},
            )
        )

    feat = MultimodalLongitudinalFeaturizer()
    bf = feat.fit_transform(None, tuple(histories))
    names = bf.feature_names["longitudinal_ts"]
    X_ts = bf.blocks["longitudinal_ts"]

    def _corr(col_name: str, target: np.ndarray) -> float:
        idx = names.index(col_name)
        return float(np.corrcoef(X_ts[:, idx], target)[0, 1])

    assert _corr("ts__labs__trend_sig__slope30", true_slopes) > 0.999
    assert _corr("ts__labs__trend_sig__delta", true_slopes) > 0.999
    assert _corr("ts__labs__trend_sig__late_minus_early", true_slopes) > 0.999
    assert _corr("ts__labs__nadir_sig__min", true_nadirs) > 0.999
    assert _corr("ts__labs__vol_sig__std", true_vols) > 0.999
    assert _corr("ts__cad__obs_30d".replace("ts__cad", "ts_cad"), np.log1p(true_burst)) > 0.95

    # Verify quadratic trajectory acceleration (accel30) recovery on synthetic curves
    true_accel = rng.normal(0.0, 2.0, size=n)
    accel_h = tuple(
        PatientHistory(
            labs={
                "curve": tuple(
                    (float(d), 10.0 + float(true_accel[i]) * ((float(d) + 120.0) / 60.0) ** 2)
                    for d in (-120.0, -90.0, -60.0, -30.0, 0.0)
                )
            }
        )
        for i in range(n)
    )
    bf_acc = MultimodalLongitudinalFeaturizer().fit_transform(None, accel_h)
    idx_acc = bf_acc.feature_names["longitudinal_ts"].index("ts__labs__curve__accel30")
    assert float(np.corrcoef(bf_acc.blocks["longitudinal_ts"][:, idx_acc], true_accel)[0, 1]) > 0.999


def test_negation_scope_and_temporal_text_dynamics() -> None:
    n = 120
    # 3 equally balanced groups:
    # 0: worsening (early negated -> late affirmed)
    # 1: resolving (early affirmed -> late negated via post-negation)
    # 2: chronic (affirmed both early and late)
    groups = np.array([i % 3 for i in range(n)], dtype=np.int64)
    histories: list[PatientHistory] = []
    for g in groups:
        if g == 0:
            n1 = PatientNote(day=-120.0, note_type="clinic", text="Patient denies vertigo; no evidence of neuropathy.")
            n2 = PatientNote(day=-5.0, note_type="clinic", text="Reports severe vertigo and active neuropathy.")
        elif g == 1:
            n1 = PatientNote(day=-120.0, note_type="clinic", text="Reports severe vertigo and active neuropathy.")
            n2 = PatientNote(day=-5.0, note_type="clinic", text="Vertigo absent; neuropathy: none.")
        else:
            n1 = PatientNote(day=-120.0, note_type="clinic", text="Reports severe vertigo and active neuropathy.")
            n2 = PatientNote(day=-5.0, note_type="clinic", text="Continues with severe vertigo and active neuropathy.")
        histories.append(PatientHistory(notes=(n1, n2)))

    feat = MultimodalLongitudinalFeaturizer()
    bf = feat.fit_transform(None, tuple(histories))

    lex_names = bf.feature_names["text_lexical"]
    temp_names = bf.feature_names["text_temporal"]
    assert any("NEG_vertigo" in nm for nm in lex_names)
    assert any("NEG_neuropathy" in nm for nm in lex_names)
    assert any(nm == "tdelta__vertigo" for nm in temp_names)

    # Check that tdelta__vertigo is strictly >0 for worsening (g=0), <0 for resolving (g=1), ~0 for chronic (g=2)
    idx_d = temp_names.index("tdelta__vertigo")
    vals_d = bf.blocks["text_temporal"][:, idx_d]
    assert float(np.mean(vals_d[groups == 0])) > float(np.mean(vals_d[groups == 2])) + 0.5
    assert float(np.mean(vals_d[groups == 2])) > float(np.mean(vals_d[groups == 1])) + 0.5

    # Check linear separability of worsening (+1) vs resolving (-1) from text_svd delta dims alone
    X_svd = bf.blocks["text_svd"]
    target = np.where(groups == 0, 1.0, np.where(groups == 1, -1.0, 0.0))
    coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(n), X_svd]), target, rcond=None)
    pred = np.column_stack([np.ones(n), X_svd]) @ coef
    r2 = 1.0 - float(np.mean((target - pred) ** 2) / np.var(target))
    assert r2 > 0.95, f"Expected text_svd to separate worsening/resolving/chronic, got R^2={r2:.3f}"

    # Verify spectrum-preserving block-RMS SVD scaling preserves singular-value ordering
    lex_svd_idx = [i for i, nm in enumerate(bf.feature_names["text_svd"]) if nm.startswith("text_svd__lex_")]
    if len(lex_svd_idx) >= 2:
        stds = np.std(bf.blocks["text_svd"][:, lex_svd_idx], axis=0)
        assert stds[0] >= stds[-1] - 1e-9

    # Verify optional peak-note mode (max_temporal_peak_features > 0) also preserves exact 0.0 cache equivalence
    study_p = _make_synthetic_multimodal_study(n_ctx=80, n_q=16, seed=99)
    tr_i = np.arange(0, 60)
    va_i = np.arange(60, 80)
    fp_u = MultimodalLongitudinalFeaturizer(max_temporal_peak_features=16)
    tr_u, va_u, q_u = fp_u.fit_transform_fold_with_query(study_p, tr_i, va_i)
    fp_c = MultimodalLongitudinalFeaturizer(max_temporal_peak_features=16)
    cp = fp_c.prepare_cache(study_p)
    tr_c, va_c, q_c = fp_c.fit_transform_fold_with_query(study_p, tr_i, va_i, cache=cp)
    assert any(nm.startswith("tpeak__") for nm in tr_u.feature_names["text_temporal"])
    for b in CANONICAL_BLOCK_ORDER:
        if tr_u.blocks[b].shape[1] > 0:
            assert float(np.max(np.abs(tr_u.blocks[b] - tr_c.blocks[b]))) == 0.0
            assert float(np.max(np.abs(va_u.blocks[b] - va_c.blocks[b]))) == 0.0
            assert float(np.max(np.abs(q_u.blocks[b] - q_c.blocks[b]))) == 0.0


def test_generic_numeric_in_text_trajectories() -> None:
    rng = np.random.default_rng(202)
    n = 100
    true_slope = rng.normal(0.0, 4.0, size=n)
    true_sys = rng.normal(125.0, 15.0, size=n)
    true_dia = rng.normal(78.0, 8.0, size=n)

    histories: list[PatientHistory] = []
    for i in range(n):
        v_early = 20.0 - 3.0 * float(true_slope[i])
        v_mid = 20.0 - 1.5 * float(true_slope[i])
        v_late = 20.0
        notes = (
            PatientNote(day=-90.0, note_type="lab", text=f"Baseline zscore is {v_early:.3f}, cuff {true_sys[i]:.1f}/{true_dia[i]:.1f}."),
            PatientNote(day=-45.0, note_type="lab", text=f"Repeat zscore: {v_mid:.3f}."),
            PatientNote(day=0.0, note_type="lab", text=f"Final zscore = {v_late:.3f}."),
        )
        histories.append(PatientHistory(notes=notes))

    feat = MultimodalLongitudinalFeaturizer()
    bf = feat.fit_transform(None, tuple(histories))
    tn_names = bf.feature_names["text_numeric"]
    X_tn = bf.blocks["text_numeric"]

    assert "note_num__zscore__slope30" in tn_names
    assert "note_num__cuff__last" in tn_names
    assert "note_num__cuff__slash2__last" in tn_names

    corr_slope = float(np.corrcoef(X_tn[:, tn_names.index("note_num__zscore__slope30")], true_slope)[0, 1])
    corr_sys = float(np.corrcoef(X_tn[:, tn_names.index("note_num__cuff__last")], true_sys)[0, 1])
    corr_dia = float(np.corrcoef(X_tn[:, tn_names.index("note_num__cuff__slash2__last")], true_dia)[0, 1])

    assert corr_slope > 0.995
    assert corr_sys > 0.995
    assert corr_dia > 0.995


def test_fast_5fold_runtime_smoke() -> None:
    study = _make_synthetic_multimodal_study(n_ctx=1000, n_q=300, seed=55)
    t0 = time.perf_counter()
    feat = MultimodalLongitudinalFeaturizer()
    cache = feat.prepare_cache(study)
    n = study.n_ctx
    folds = np.arange(n) % 5
    for k in range(5):
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]
        tr_bf, va_bf, q_bf = feat.fit_transform_fold_with_query(study, tr_idx, va_idx, cache=cache)
        assert tr_bf.n_samples == len(tr_idx)
        assert va_bf.n_samples == len(va_idx)
        assert q_bf.n_samples == study.n_q
    elapsed = time.perf_counter() - t0
    assert elapsed < 4.0, f"5-fold multimodal featurization too slow: {elapsed:.2f}s"
