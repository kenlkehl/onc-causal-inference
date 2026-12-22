"""Unit, synonym-merging, trajectory, GPU-VRAM & isolation tests for neural_numeric.py."""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from oci.swarm_pipeline.featurizer_v2 import MultimodalLongitudinalFeaturizerV2
from oci.swarm_pipeline.neural_numeric import (
    DEFAULT_CLINICAL_ENCODER_PATH,
    PREPROCESSING_VERSION,
    NeuralNumericMentionEncoder,
    canonicalize_note_units_text,
    clear_global_numeric_cache,
    extract_masked_clause_mentions,
    extract_masked_clause_mentions_with_units,
    fit_transform_fold_num_km,
    parse_patient_numeric_mentions,
)
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote

REPO_ROOT = Path(__file__).resolve().parents[1]
NEURAL_NUMERIC_PATH = REPO_ROOT / "oci" / "swarm_pipeline" / "neural_numeric.py"


# ---------------------------------------------------------------------------
# 1. Static AST, Zero Benchmarks, Zero np.empty, Zero Causal PFN Imports
# ---------------------------------------------------------------------------


def test_neural_numeric_static_ast_and_zero_benchmarks_import() -> None:
    rep = audit_estimator_source([NEURAL_NUMERIC_PATH])
    assert rep.passed, f"AST violations: {rep.violations}"
    src = NEURAL_NUMERIC_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for forbidden in ("ChunkNumberSummary", "StructuredTemporalEncoder", "_CLINICAL_NUMERIC_SPECS"):
        assert forbidden not in src, f"Forbidden symbol {forbidden!r} found in neural_numeric.py"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "benchmarks" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert "benchmarks" not in (node.module or "")
        elif isinstance(node, ast.Attribute):
            if node.attr == "empty" and isinstance(node.value, ast.Name) and node.value.id in ("np", "numpy"):
                pytest.fail(f"Forbidden np.empty at line {node.lineno}")

    # Fresh subprocess import check: zero benchmarks in sys.modules
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, oci.swarm_pipeline.neural_numeric; "
            "assert not any(m.startswith('benchmarks') for m in sys.modules)",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Subprocess import failed: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Label-Free Parser Exclusions & Edge Cases
# ---------------------------------------------------------------------------


def test_parser_exclusions_and_numeric_edge_cases() -> None:
    # Calendar dates, years, clinical IDs, 7+ digit MRNs, phones, bullets, [Day N] headers -> ZERO mentions
    non_meas = [
        "Visit on 2024-03-15 with follow-up 04/21/2025.",
        "Seen March 15, 2024 and Jan 2023 in 2022.",
        "Diagnosis R05.9, stage T2N0M0, mutation BRCA1, specimen SPEC-4412-09.",
        "MRN 1234567 and MRN 12345678 phone 617-555-0199.",
        "[Day -14] Day -7: reviewed chart from 2019.",
        "1. Stable performance status.",
        "2) Continue current plan.",
        "normal 10-20 and ref: 150-400 and reference range 12.0-16.0 g/dL.",
    ]
    for s in non_meas:
        _, vals = extract_masked_clause_mentions(s)
        assert vals == (), f"Expected no measurements from {s!r}, got {vals}"

    # Inline parenthetical reference ranges strictly excluded while keeping the actual measurement
    _, v_pr1 = extract_masked_clause_mentions("Platelets 315,000 (150,000-400,000)")
    assert v_pr1 == (315000.0,), f"Expected only 315000.0, got {v_pr1}"
    _, v_pr2 = extract_masked_clause_mentions("Hgb 11.4 g/dL (12.0\u201316.0)")
    assert v_pr2 == (11.4,), f"Expected only 11.4, got {v_pr2}"

    # Leading ASCII '-' and Unicode '\u2212' minus preserved (even at clause start!) while ranges & labels stay positive
    m_neg, v_neg, u_neg = extract_masked_clause_mentions_with_units("weight change -3.5 kg")
    assert v_neg == pytest.approx((-3500.0,)) and u_neg == ("mass",) and "[MASK]" in m_neg and "- [MASK]" not in m_neg
    _, v_uni, u_uni = extract_masked_clause_mentions_with_units("change of \u22123.5 kg")
    assert v_uni == pytest.approx((-3500.0,)) and u_uni == ("mass",)

    h_lead = PatientHistory(notes=(PatientNote(day=-7.0, note_type="n", text="-3.5 kg since baseline"),))
    m_lead = parse_patient_numeric_mentions(h_lead)
    assert len(m_lead) == 1 and m_lead[0].value == pytest.approx(-3500.0) and m_lead[0].unit_family == "mass"

    m_rng, v_rng = extract_masked_clause_mentions("values 12.0-16.0 g/dL")
    assert v_rng == (12.0, 16.0), f"Range misparsed: {v_rng}"
    assert m_rng.count("[MASK]") == 2

    _, v_grd, u_grd = extract_masked_clause_mentions_with_units("toxicities grade-3 fatigue and 3 G cohort")
    assert v_grd == (3.0, 3.0) and u_grd == ("unknown", "unknown")

    # Non-year measurements in 1900..2099 WITH physical units MUST NOT be dropped as calendar years
    assert extract_masked_clause_mentions_with_units("LDH 2000 U/L")[1:] == ((2000.0,), ("activity_per_vol",))
    assert extract_masked_clause_mentions_with_units("dose 1950 mg")[1:] == ((pytest.approx(1.95),), ("mass",))
    assert extract_masked_clause_mentions_with_units("fluid 2020 mL")[1:] == ((2020.0,), ("volume",))
    assert extract_masked_clause_mentions_with_units("count 2000 cells/uL")[1:] == ((2000.0,), ("count_per_vol",))

    # Leading decimals & scientific notation
    assert extract_masked_clause_mentions("ratio .7")[1] == pytest.approx((0.7,))
    assert extract_masked_clause_mentions("level 1.2e-3")[1] == pytest.approx((0.0012,))
    assert extract_masked_clause_mentions("count 1.5E+4")[1] == pytest.approx((15000.0,))

    # Physical SI unit & scientific multiplier canonicalization (ZERO lab names)
    equiv_plt = [
        "Platelets were 135,000 cells/uL.",
        "Platelets were 135 K/uL.",
        "Platelets were 135 x10^3/uL.",
        "Platelets were 135 \u00d7 10^3/uL.",
        "Platelets were 135 10^9/L.",
    ]
    tpls_p = set()
    canons_p = set()
    for s in equiv_plt:
        tpl, vs, us = extract_masked_clause_mentions_with_units(s)
        assert vs == pytest.approx((135000.0,)), f"{s!r} -> {vs}"
        assert us == ("count_per_vol",), f"{s!r} -> {us}"
        tpls_p.add(tpl)
        canons_p.add(canonicalize_note_units_text(s))
    assert len(tpls_p) == 1, f"Equivalent unit expressions produced differing templates: {tpls_p}"
    assert len(canons_p) == 1 and next(iter(canons_p)) == "Platelets were 135000 /uL."

    m_u, v_u, u_u = extract_masked_clause_mentions_with_units("lesion 4.2cm and 42mm and dose 5mg")
    assert v_u == pytest.approx((4.2, 4.2, 0.005)) and u_u == ("length", "length", "mass")
    assert m_u.count("[MASK]") == 3

    # Immutable cache key binds weights_sha256, tokenizer_sha256, dtype, max_length & PREPROCESSING_VERSION
    if Path(DEFAULT_CLINICAL_ENCODER_PATH).exists():
        e1 = NeuralNumericMentionEncoder(device="cpu", max_length=96, use_global_cache=False)
        e2 = NeuralNumericMentionEncoder(device="cpu", max_length=64, use_global_cache=False)
        fp1 = e1.encoder_fingerprint
        assert "w=" in fp1 and "missing_weights" not in fp1
        assert "tok=" in fp1 and "missing_tok" not in fp1
        assert f"pre={PREPROCESSING_VERSION}" in fp1
        assert fp1 != e2.encoder_fingerprint
        assert e1._cache_key("Hgb [MASK]") != e2._cache_key("Hgb [MASK]")


def test_parser_preindex_filter_and_note_order_invariance() -> None:
    from types import SimpleNamespace

    n1 = PatientNote(day=-60.0, note_type="consult", text="Score was 12.5 units")
    n2 = PatientNote(day=-10.0, note_type="followup", text="Score was 18.0 units")
    n_post = SimpleNamespace(day=5.0, note_type="post", text="Score was 99.0 units")

    h_a = SimpleNamespace(notes=(n1, n2, n_post))
    h_b = SimpleNamespace(notes=(n_post, n2, n1))

    m_a = parse_patient_numeric_mentions(h_a)
    m_b = parse_patient_numeric_mentions(h_b)
    assert m_a == m_b
    assert [m.value for m in m_a] == [12.5, 18.0]  # post-index day=5.0 strictly excluded


# ---------------------------------------------------------------------------
# 3. Synthetic Fast Tests: Longitudinal Trajectories, Cadence Isolation,
#    Zero-Note No-Op, Row-Order & Query Isolation, Lexical Dedup
# ---------------------------------------------------------------------------


def _toy_concept_encode_fn(templates: list[str]) -> list[np.ndarray]:
    """Deterministic unit-vector encoder mapping two synonym families to orthogonal axes."""
    out: list[np.ndarray] = []
    for tpl in templates:
        low = tpl.lower()
        n_slots = max(1, tpl.count("[MASK]"))
        rows = []
        for _ in range(n_slots):
            if any(k in low for k in ("alpha", "biomarker", "index")):
                v = np.array([1.0, 0.05, 0.0, 0.0], dtype=np.float32)
            elif any(k in low for k in ("beta", "burden", "mass")):
                v = np.array([0.0, 1.0, 0.05, 0.0], dtype=np.float32)
            else:
                v = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
            rows.append(v / np.linalg.norm(v))
        out.append(np.stack(rows, axis=0))
    return out


def test_longitudinal_trajectories_cadence_isolation_and_zero_leakage() -> None:
    rng = np.random.default_rng(101)
    n_ctx, n_q = 120, 30
    v_start = rng.normal(10.0, 2.0, size=n_ctx + n_q)
    v_delta = rng.normal(0.0, 1.5, size=n_ctx + n_q)
    v_mid = v_start + 0.5 * v_delta
    v_end = v_start + v_delta

    phrasings = [
        "alpha reading was {:.2f} u",
        "biomarker: {:.2f}",
        "index level reached {:.2f}",
    ]
    hists: list[PatientHistory] = []
    for i in range(n_ctx + n_q):
        notes = [
            PatientNote(day=-90.0, note_type="n", text=phrasings[i % 3].format(v_start[i])),
            PatientNote(day=-45.0, note_type="n", text=phrasings[(i + 1) % 3].format(v_mid[i])),
            PatientNote(day=0.0, note_type="n", text=phrasings[(i + 2) % 3].format(v_end[i])),
        ]
        # Make 15% of patients missing the second concept to test cadence missingness routing
        if i % 6 != 0:
            notes.append(PatientNote(day=-10.0, note_type="n", text=f"beta score: {50.0 + i * 0.2:.1f}"))
        hists.append(PatientHistory(notes=tuple(notes)))

    A = (rng.random(n_ctx) < 0.5).astype(np.int8)
    Y = rng.normal(size=n_ctx)
    st = FactualStudy(
        "traj", "continuous", "longitudinal_text_only", A, Y, n_q,
        histories_ctx=hists[:n_ctx], histories_q=hists[n_ctx:],
    )

    enc = NeuralNumericMentionEncoder(
        use_global_cache=False,
        encode_fn=_toy_concept_encode_fn,
        encode_fn_id="toy_v1",
    )
    cache = enc.prepare_study_cache(st)
    assert cache.active is True
    assert cache.fallback_reason is None

    tr = np.arange(0, 96, dtype=np.int64)
    va = np.arange(96, 120, dtype=np.int64)
    res = fit_transform_fold_num_km(cache.ctx, cache.query, tr, va, max_clusters=16, sim_threshold=0.70)
    assert res.n_clusters_kept == 2
    assert any(nm.endswith("__last") for nm in res.val_names)
    assert any(nm.endswith("__delta") for nm in res.val_names)
    assert any(nm.endswith("__min") for nm in res.val_names)
    assert any(nm.endswith("__max") for nm in res.val_names)
    # Missingness and counts MUST live strictly in cadence, never in value block
    assert all(("missing" not in nm and "count" not in nm) for nm in res.val_names)
    assert any("missing" in nm for nm in res.cad_names)
    assert any("count" in nm for nm in res.cad_names)

    # Check high correlation on query split against true last & delta
    q_last_true = v_end[n_ctx:]
    q_delta_true = v_delta[n_ctx:]
    corrs_last = [abs(float(np.corrcoef(res.Z_q[:, j], q_last_true)[0, 1])) for j in range(res.Z_q.shape[1])]
    corrs_delta = [abs(float(np.corrcoef(res.Z_q[:, j], q_delta_true)[0, 1])) for j in range(res.Z_q.shape[1])]
    assert max(corrs_last) > 0.99, f"Expected |r| > 0.99 for last, got {max(corrs_last)}"
    assert max(corrs_delta) > 0.99, f"Expected |r| > 0.99 for delta, got {max(corrs_delta)}"

    # Row-order invariance on tr
    perm = rng.permutation(tr)
    res_perm = fit_transform_fold_num_km(cache.ctx, cache.query, perm, va, max_clusters=16, sim_threshold=0.70)
    assert float(np.max(np.abs(res.Z_q - res_perm.Z_q))) == 0.0
    assert float(np.max(np.abs(res.Z_va - res_perm.Z_va))) == 0.0

    # Zero query leakage: replacing query histories completely must NOT change Z_tr or Z_va
    hists_q_alt = [
        PatientHistory(notes=(PatientNote(day=0.0, note_type="n", text="unrelated metric 9999.0"),))
        for _ in range(n_q)
    ]
    st_alt = FactualStudy(
        "traj", "continuous", "longitudinal_text_only", A, Y, n_q,
        histories_ctx=hists[:n_ctx], histories_q=hists_q_alt,
    )
    cache_alt = enc.prepare_study_cache(st_alt)
    res_alt = fit_transform_fold_num_km(cache_alt.ctx, cache_alt.query, tr, va, max_clusters=16, sim_threshold=0.70)
    assert float(np.max(np.abs(res.Z_tr - res_alt.Z_tr))) == 0.0
    assert float(np.max(np.abs(res.Z_va - res_alt.Z_va))) == 0.0

    # Collinearity dedup vs lexical_num_tr: passing identical column drops it cleanly
    res_dedup = fit_transform_fold_num_km(
        cache.ctx, cache.query, tr, va, max_clusters=16, sim_threshold=0.70,
        lexical_num_tr=res.Z_tr, lexical_dedup_corr=0.98,
    )
    assert res_dedup.Z_tr.shape[1] == 0


def test_zero_note_and_zero_numeric_graceful_noop() -> None:
    calls = {"n": 0}

    def _counting_fn(tpls: list[str]) -> list[np.ndarray]:
        calls["n"] += 1
        return _toy_concept_encode_fn(tpls)

    enc = NeuralNumericMentionEncoder(use_global_cache=False, encode_fn=_counting_fn, encode_fn_id="cnt")
    A = np.array([0, 1] * 20, dtype=np.int8)
    Y = np.zeros(40, dtype=np.float64)
    X = np.zeros((40, 2), dtype=np.float64)

    # 1. Tabular-only (no histories)
    st_tab = FactualStudy("tab", "continuous", "tabular_only", A, Y, 10, X, np.zeros((10, 2)))
    c_tab = enc.prepare_study_cache(st_tab)
    assert c_tab.active is False and c_tab.fallback_reason == "no_notes_in_study"
    assert calls["n"] == 0

    # 2. Notes with ZERO numeric measurements (only prose + dates/IDs)
    h_nonum = [
        PatientHistory(notes=(PatientNote(day=-5.0, note_type="n", text="Seen 2024-05-01, BRCA1 positive, stable."),))
        for _ in range(50)
    ]
    st_nonum = FactualStudy(
        "nonum", "continuous", "longitudinal_text_only", A, Y, 10,
        histories_ctx=h_nonum[:40], histories_q=h_nonum[40:],
    )
    c_nonum = enc.prepare_study_cache(st_nonum)
    assert c_nonum.active is False and c_nonum.fallback_reason == "no_numeric_mentions_in_notes"
    assert calls["n"] == 0


# ---------------------------------------------------------------------------
# 4. Real Frozen TinyOncBERT Synonym Merging & GPU-1 VRAM Hygiene Test
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not Path(DEFAULT_CLINICAL_ENCODER_PATH).exists(),
    reason="Local frozen TinyOncBERT checkpoint not available",
)
def test_real_tinyoncbert_synonym_merging_and_vram_release() -> None:
    """Verify 'hemoglobin was 8.2 g/dL', 'Hgb: 11.4', 'Hb fell to 9.1' merge into ONE cluster
    with |r| > 0.95 to true value while lexical text_numeric fragments, and peak VRAM < 0.5 GiB."""
    import torch

    clear_global_numeric_cache()
    rng = np.random.default_rng(2026)
    n_ctx, n_q = 120, 40
    hgb_true = rng.uniform(7.0, 15.5, size=n_ctx + n_q)
    templates = [
        "hemoglobin was {:.1f} g/dL",
        "Hgb: {:.1f}",
        "Hb fell to {:.1f}",
    ]
    hists = [
        PatientHistory(
            notes=(
                PatientNote(
                    day=0.0,
                    note_type="lab_note",
                    text=f"[Day 0] Seen 2024-06-12 MRN 87654321; {templates[i % 3].format(hgb_true[i])}.",
                ),
            )
        )
        for i in range(n_ctx + n_q)
    ]
    A = (rng.random(n_ctx) < 0.5).astype(np.int8)
    Y = rng.normal(size=n_ctx)
    st = FactualStudy(
        "hgb_syn", "continuous", "longitudinal_text_only", A, Y, n_q,
        histories_ctx=hists[:n_ctx], histories_q=hists[n_ctx:],
    )

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    enc = NeuralNumericMentionEncoder(device=dev, use_global_cache=False)
    cache = enc.prepare_study_cache(st)
    assert cache.active is True
    assert cache.weights_sha256 is not None and len(cache.weights_sha256) == 64

    if torch.cuda.is_available():
        assert enc.last_peak_vram_gib < 0.5, f"Peak VRAM {enc.last_peak_vram_gib:.3f} GiB >= 0.5 GiB"
        alloc_after = float(torch.cuda.memory_allocated()) / (1024.0**3)
        assert alloc_after < 0.05, f"GPU memory not released after encode: {alloc_after:.3f} GiB"

    tr = np.arange(0, 96, dtype=np.int64)
    va = np.arange(96, 120, dtype=np.int64)
    res = fit_transform_fold_num_km(
        cache.ctx, cache.query, tr, va, max_clusters=32, sim_threshold=0.70
    )
    assert res.n_clusters_kept == 1, f"Expected 1 merged cluster, got {res.n_clusters_kept} ({res.cluster_labels})"
    assert res.Z_q.shape[1] >= 1
    r_num_km = max(
        abs(float(np.corrcoef(res.Z_q[:, j], hgb_true[n_ctx:])[0, 1]))
        for j in range(res.Z_q.shape[1])
    )
    assert r_num_km > 0.95, f"Expected NumKM |r| > 0.95 vs true Hgb, got {r_num_km:.4f}"

    # Verify lexical text_numeric fragments the 3 synonyms across separate columns
    lex_feat = MultimodalLongitudinalFeaturizerV2(note_embedder=None)
    b_tr, _, b_q = lex_feat.fit_transform_fold_with_query(st, tr, va)
    X_lex_q = b_q.blocks.get("text_numeric", np.zeros((n_q, 0)))
    if X_lex_q.shape[1] > 0:
        max_lex_r = max(
            abs(float(np.corrcoef(X_lex_q[:, j], hgb_true[n_ctx:])[0, 1]))
            if float(np.std(X_lex_q[:, j])) > 1e-12
            else 0.0
            for j in range(X_lex_q.shape[1])
        )
    else:
        max_lex_r = 0.0
    assert r_num_km > max_lex_r + 0.25, (
        f"Expected NumKM ({r_num_km:.3f}) to substantially beat fragmented lexical text_numeric ({max_lex_r:.3f})"
    )


@pytest.mark.skipif(
    not Path(DEFAULT_CLINICAL_ENCODER_PATH).exists(),
    reason="Local frozen TinyOncBERT checkpoint not available",
)
def test_real_tinyoncbert_astra_counterexample1_scale_separation() -> None:
    """Astra §7.3 Counterexample 1: 'Hemoglobin: 12.' (day -20) vs 'Platelets: 240000.' (day -1)
    MUST stay in 2 separate clusters with ZERO cross-scale trajectories."""
    import torch

    n_ctx, n_q = 80, 20
    vals_h = np.array([12.0 + (i % 4) for i in range(n_ctx + n_q)], dtype=np.float64)
    vals_p = 20000.0 * vals_h
    hists = [
        PatientHistory(
            notes=(
                PatientNote(day=-20.0, note_type="lab", text=f"Hemoglobin: {int(vals_h[i])}."),
                PatientNote(day=-1.0, note_type="lab", text=f"Platelets: {int(vals_p[i])}."),
            )
        )
        for i in range(n_ctx + n_q)
    ]
    A = (np.arange(n_ctx) % 2).astype(np.int8)
    Y = np.zeros(n_ctx, dtype=np.float64)
    st = FactualStudy(
        "astra_ce1", "continuous", "longitudinal_text_only", A, Y, n_q,
        histories_ctx=hists[:n_ctx], histories_q=hists[n_ctx:],
    )

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    enc = NeuralNumericMentionEncoder(device=dev, use_global_cache=False)
    cache = enc.prepare_study_cache(st)
    assert cache.active is True

    tr = np.arange(0, 60, dtype=np.int64)
    va = np.arange(60, 80, dtype=np.int64)
    res = fit_transform_fold_num_km(
        cache.ctx, cache.query, tr, va, max_clusters=32, sim_threshold=0.70, internal_dedup_corr=1.01
    )
    assert res.n_clusters_kept == 2, (
        f"Expected 2 separated clusters for Hgb vs Plt, got {res.n_clusters_kept}: {res.cluster_labels}"
    )
    assert not any(nm.endswith("__delta") for nm in res.val_names), (
        f"Cross-scale trajectory fabricated: {res.val_names}"
    )


@pytest.mark.skipif(
    not Path(DEFAULT_CLINICAL_ENCODER_PATH).exists(),
    reason="Local frozen TinyOncBERT checkpoint not available",
)
def test_real_tinyoncbert_astra_counterexamples2_3_unit_and_multiplier_equivalence() -> None:
    """Astra §7.3 Counterexamples 2 & 3: '135,000 cells/uL' vs '135 K/uL' AND '135,000 /uL'
    vs '135 x10^3/uL' MUST produce 1 cluster and exact identical standardized values."""
    import torch

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    enc = NeuralNumericMentionEncoder(device=dev, use_global_cache=False)
    rng = np.random.default_rng(7814)
    v_ctx = rng.integers(120, 301, size=80)
    v_q = np.arange(120, 301, 20)

    for tag, fmt_orig, fmt_alt in (
        ("ce2_kul", "Platelets were {:,} cells/uL.", "Platelets were {} K/uL."),
        ("ce3_x10", "Platelets: {:,} /uL.", "Platelets: {} x10^3/uL."),
    ):
        h_ctx = [
            PatientHistory(notes=(PatientNote(day=-1.0, note_type="lab", text=fmt_orig.format(1000 * int(v))),))
            for v in v_ctx
        ]
        h_q = [
            PatientHistory(notes=(PatientNote(day=-1.0, note_type="lab", text=fmt_orig.format(1000 * int(v))),))
            for v in v_q
        ] + [
            PatientHistory(notes=(PatientNote(day=-1.0, note_type="lab", text=fmt_alt.format(int(v))),))
            for v in v_q
        ]
        st = FactualStudy(
            tag, "continuous", "longitudinal_text_only",
            (np.arange(80) % 2).astype(np.int8), np.zeros(80), len(h_q),
            histories_ctx=h_ctx, histories_q=h_q,
        )
        cache = enc.prepare_study_cache(st)
        assert cache.active is True
        res = fit_transform_fold_num_km(
            cache.ctx, cache.query, np.arange(60), np.arange(60, 80), max_clusters=32, sim_threshold=0.70
        )
        assert res.n_clusters_kept == 1, f"{tag}: expected 1 cluster, got {res.n_clusters_kept} ({res.cluster_labels})"
        assert res.Z_q.shape[1] == 1
        q_orig, q_alt = np.split(res.Z_q[:, 0], 2)
        assert float(np.max(np.abs(q_orig - q_alt))) == 0.0, (
            f"{tag}: unit mismatch max_diff={float(np.max(np.abs(q_orig - q_alt)))}"
        )
        assert abs(float(np.corrcoef(q_alt, v_q)[0, 1])) > 0.999


def test_v34_unit_parser_audit_regressions() -> None:
    """Comprehensive regressions for Astra 2026-12-20 §5.4 & §6.1 parser findings."""
    # 1. All 6 equivalent platelet unit spellings canonicalize to identical template, value & text
    equiv_6 = [
        "Platelets were 135,000 cells/uL.",
        "Platelets were 135 K/uL.",
        "Platelets were 135 K/ul.",
        "Platelets were 135 \u00d7 10\u2079/L.",
        "Platelets were 135 10*3/uL.",
        "Platelets were 135 x10^3/uL.",
    ]
    tpls = set()
    canons = set()
    for s in equiv_6:
        tpl, vs, us = extract_masked_clause_mentions_with_units(s)
        assert vs == pytest.approx((135000.0,)), f"{s!r} -> {vs}"
        assert us == ("count_per_vol",), f"{s!r} -> {us}"
        tpls.add(tpl)
        canons.add(canonicalize_note_units_text(s))
    assert len(tpls) == 1, f"Equivalent unit spellings diverged: {tpls}"
    assert len(canons) == 1 and next(iter(canons)) == "Platelets were 135000 /uL."

    # 2. Ultra-low concentrations must NOT round to 0 g/dL (precision-preserving formatting)
    c1 = canonicalize_note_units_text("Biomarker 1 pg/mL")
    c20 = canonicalize_note_units_text("Biomarker 20 pg/mL")
    c45 = canonicalize_note_units_text("Biomarker 45 pg/mL")
    c004 = canonicalize_note_units_text("Troponin 0.04 ng/mL")
    assert len({c1, c20, c45}) == 3, f"Precision loss collapsed distinct pg/mL values: {c1}, {c20}, {c45}"
    assert " 0 g/dL" not in c1 and " 0 g/dL" not in c20 and " 0 g/dL" not in c45 and " 0 g/dL" not in c004
    assert extract_masked_clause_mentions_with_units(c1)[1][0] == pytest.approx(1e-10)
    assert extract_masked_clause_mentions_with_units(c20)[1][0] == pytest.approx(2e-9)
    assert extract_masked_clause_mentions_with_units(c45)[1][0] == pytest.approx(4.5e-9)
    assert extract_masked_clause_mentions_with_units(c004)[1][0] == pytest.approx(4e-9)

    # 3. Incompatible quantities: mEq/L MUST stay separate from mmol/L (valence-dependent)
    _, v_meq, u_meq = extract_masked_clause_mentions_with_units("Electrolyte 4.2 mEq/L")
    _, v_mm, u_mm = extract_masked_clause_mentions_with_units("Electrolyte 4.2 mmol/L")
    assert u_meq == ("equiv_conc",) and u_mm == ("molar_conc",)
    assert u_meq != u_mm
    assert "mEq/L" in canonicalize_note_units_text("Electrolyte 4.2 mEq/L")
    assert v_meq == pytest.approx((4.2,)) and v_mm == pytest.approx((4.2,))

    # 4. Whole-unit slash parsing: '5 mg/mL' and '5 mg / mL' both parse as mass_conc, NEVER mass!
    for s_conc in ("Solution 5 mg/mL", "Solution 5 mg / mL"):
        _, v_c, u_c = extract_masked_clause_mentions_with_units(s_conc)
        assert u_c == ("mass_conc",), f"{s_conc!r} misparsed as {u_c}"
        assert v_c == pytest.approx((0.5,)), f"{s_conc!r} -> {v_c}"

    # 5. Malformed scientific overflow ('3 x10^400/L') must NEVER raise OverflowError
    tpl_ov, v_ov, u_ov = extract_masked_clause_mentions_with_units("Malformed 3 x10^400/L and Hgb 12.1 g/dL")
    assert v_ov == pytest.approx((12.1,)) and u_ov == ("mass_conc",)
    assert "3 x10^400/L" in canonicalize_note_units_text("Malformed 3 x10^400/L")

    # 6. Embedded 'Pre-index day -90' header must NOT be parsed as a clinical numeric measurement (§6.1)
    _, v_day, _ = extract_masked_clause_mentions_with_units("Pre-index day -90 | Hgb 11.2 g/dL")
    assert v_day == pytest.approx((11.2,)), f"Embedded Pre-index day leaked into numeric values: {v_day}"


def test_v35_audit_probe9_month_compound_units_and_cadence_headers() -> None:
    """Astra V3.5 Audit §7.1: exact month regex, compound unit guard, and non-destructive header stripping."""
    from oci.swarm_pipeline.unified_v3 import _strip_embedded_cadence_text

    # 1. Words starting with month prefixes ("Marker", "Marrow", "Septum", "Decubitus") must NOT be eaten as dates
    for txt, exp_val, exp_fam in (
        ("Marker 20 pg/mL", 2e-9, "mass_conc"),
        ("Marrow 10 %", 10.0, "percent"),
        ("Septum 12 mm", 1.2, "length"),
        ("Decubitus 15 cm", 15.0, "length"),
        ("Platelets 135 x 10^9 per L", 135000.0, "count_per_vol"),
    ):
        for z in (
            canonicalize_note_units_text(_strip_embedded_cadence_text(txt)),
            _strip_embedded_cadence_text(canonicalize_note_units_text(txt)),
        ):
            ms = parse_patient_numeric_mentions(PatientHistory(notes=(PatientNote(-1.0, "x", z),)))
            assert len(ms) == 1 and ms[0].unit_family == exp_fam and ms[0].value == pytest.approx(exp_val)

    # 2. Compound units ("500 ng/mL/hr", "Dose 2 mg/kg/day", "Size 2 cm2") must NOT be truncated into base units
    for txt, exp_val in (("500 ng/mL/hr", 500.0), ("Dose 2 mg/kg/day", 2.0), ("Size 2 cm2", 2.0)):
        z = canonicalize_note_units_text(txt)
        ms = parse_patient_numeric_mentions(PatientHistory(notes=(PatientNote(-1.0, "x", z),)))
        assert len(ms) == 1 and ms[0].unit_family == "unknown" and ms[0].value == pytest.approx(exp_val)
    ms_plain = parse_patient_numeric_mentions(
        PatientHistory(notes=(PatientNote(-1.0, "x", canonicalize_note_units_text("500 ng/mL")),))
    )
    assert len(ms_plain) == 1 and ms_plain[0].unit_family == "mass_conc" and ms_plain[0].value == pytest.approx(5e-5)

    # 3. Non-destructive cadence stripping preserves clinical prose while removing timestamps/dates
    for txt, expected_sub in (
        ("Patient 68-year-old male, stage 3 disease", "68-year-old"),
        ("Patient 2+ edema", "2+ edema"),
    ):
        assert expected_sub in _strip_embedded_cadence_text(txt)
    z_mg = canonicalize_note_units_text(_strip_embedded_cadence_text("Patient 7.2 mg/dL on day 3"))
    ms_mg = parse_patient_numeric_mentions(PatientHistory(notes=(PatientNote(-1.0, "x", z_mg),)))
    assert len(ms_mg) == 1 and ms_mg[0].unit_family == "mass_conc" and ms_mg[0].value == pytest.approx(0.0072)
    for ts_txt in ("Visit 3/22/2024 at 15:40", "Note 2024-05-13T12:10:04Z", "Last seen on 01/05/2026."):
        z_ts = canonicalize_note_units_text(_strip_embedded_cadence_text(ts_txt))
        ms_ts = parse_patient_numeric_mentions(PatientHistory(notes=(PatientNote(-1.0, "x", z_ts),)))
        assert ms_ts == [], f"Timestamp leaked numeric values from {ts_txt!r}: {ms_ts}"


def test_v35_audit_probe8_same_clause_distinct_slots_anti_merge() -> None:
    """Astra V3.5 Audit §5.2: independent same-unit same-clause slots never merge despite high cosine."""
    g = np.arange(8) * 5 + 20
    x, y = np.repeat(g, 8), np.tile(g, 8)
    h = tuple(
        PatientHistory(notes=(PatientNote(-2.0, "clinic", f"AST {a} U/L, ALT {b} U/L"),))
        for a, b in zip(x, y)
    )
    st = FactualStudy(
        "pair_syn", "continuous", "longitudinal_text_only",
        np.tile([0, 1], 32).astype(np.int8), np.zeros(64), 64, histories_ctx=h, histories_q=h,
    )

    def _high_sim_two_slot_enc(templates: list[str]) -> list[np.ndarray]:
        # Intentionally assign cosine = 0.88 (> merge_sim=0.72 and > seed_stop_sim=0.80) between slot 0 & slot 1!
        v0 = np.array([0.97, 0.243, 0.0], dtype=np.float32)
        v1 = np.array([0.74, 0.673, 0.0], dtype=np.float32)
        v0 /= np.linalg.norm(v0)
        v1 /= np.linalg.norm(v1)
        out = []
        for tpl in templates:
            n_s = tpl.count("[MASK]")
            out.append(np.stack([v0 if s == 0 else v1 for s in range(n_s)], axis=0))
        return out

    enc = NeuralNumericMentionEncoder(encode_fn=_high_sim_two_slot_enc, encode_fn_id="high_sim_v1", use_global_cache=False)
    cache = enc.prepare_study_cache(st)
    res = fit_transform_fold_num_km(cache.ctx, cache.query, np.arange(56), np.arange(56, 64), sim_threshold=0.70)
    assert res.n_clusters_kept == 2, f"Same-clause distinct slots merged: {res.cluster_labels}"
    corrs = [[abs(float(np.corrcoef(res.Z_q[:, c], t)[0, 1])) for t in (x, y)] for c in range(res.Z_q.shape[1])]
    assert max(c[0] for c in corrs) > 0.99 and max(c[1] for c in corrs) > 0.99


def test_audit_2026_12_21_parallel_slash_expansion_slash_sep_and_typed_comparators() -> None:
    """Astra 2026-12-21 §4 & §6: paired slash expansion, slash separators, and typed censoring comparators."""
    from oci.swarm_pipeline.neural_numeric import _expand_parallel_slash_pairs, _units_compatible

    # 1. Parallel slash list expansion (exact k-to-k match, distinct non-unit labels, shared trailing unit)
    assert _expand_parallel_slash_pairs("AST/ALT 35/42 U/L") == "AST 35 U/L, ALT 42 U/L"
    assert _expand_parallel_slash_pairs("left lesion/right lesion 20/35 mm") == "left lesion 20 mm, right lesion 35 mm"
    # Mismatched counts or compound units MUST NOT expand
    assert _expand_parallel_slash_pairs("AST/ALT/ALP 35/42 U/L") == "AST/ALT/ALP 35/42 U/L"
    assert _expand_parallel_slash_pairs("Dose 5 mg/dL") == "Dose 5 mg/dL"

    # 1b. Shared-head trailing unit propagation (only when both labels share the same head noun)
    _, vals_sh, units_sh = extract_masked_clause_mentions_with_units("left lesion 20, right lesion 25 mm")
    assert units_sh == ("length", "length") and vals_sh == pytest.approx((2.0, 2.5))
    # Heterogeneous labels MUST NOT propagate units across unrelated measurements!
    _, vals_het1, units_het1 = extract_masked_clause_mentions_with_units("Grade 2, lesion 15 mm")
    assert units_het1 == ("unknown", "length") and vals_het1 == pytest.approx((2.0, 1.5))
    _, vals_het2, units_het2 = extract_masked_clause_mentions_with_units("ECOG 1, Hgb 12.1 g/dL")
    assert units_het2 == ("unknown", "mass_conc") and vals_het2 == pytest.approx((1.0, 12.1))

    # 2. Space-padded slash separators preserve units on BOTH measurements while compound units remain blocked
    tpl_l, vals_l, units_l = extract_masked_clause_mentions_with_units("left lesion 20 mm / right lesion 25 mm")
    assert units_l == ("length", "length") and vals_l == pytest.approx((2.0, 2.5))
    assert "mm" not in tpl_l
    tpl_a, vals_a, units_a = extract_masked_clause_mentions_with_units("AST 20 U/L / ALT 25 U/L")
    assert units_a == ("activity_per_vol", "activity_per_vol") and vals_a == pytest.approx((20.0, 25.0))
    # Compound units with or without spaces around slash stay blocked as 'unknown'
    for comp_s in ("500 ng/mL/hr", "500 ng / mL / hr", "Dose 2 mg/kg/day", "ESR 15 mm/hr"):
        _, _, u_comp = extract_masked_clause_mentions_with_units(comp_s)
        assert u_comp == ("unknown",), f"Compound unit misparsed: {comp_s!r} -> {u_comp}"

    # 3. Typed censoring comparators ('<', '<=', '>', '>=', '=') preserved & never merge across directions
    m_lt = parse_patient_numeric_mentions(PatientHistory(notes=(PatientNote(-1.0, "lab", "Hgb <0.5 g/dL"),)))
    m_gt = parse_patient_numeric_mentions(PatientHistory(notes=(PatientNote(-1.0, "lab", "Hgb >0.5 g/dL"),)))
    m_eq = parse_patient_numeric_mentions(PatientHistory(notes=(PatientNote(-1.0, "lab", "Hgb 0.5 g/dL"),)))
    assert len(m_lt) == 1 and m_lt[0].comparator == "<" and m_lt[0].unit_family == "mass_conc"
    assert len(m_gt) == 1 and m_gt[0].comparator == ">" and m_gt[0].unit_family == "mass_conc"
    assert len(m_eq) == 1 and m_eq[0].comparator == "=" and m_eq[0].unit_family == "mass_conc"
    assert not _units_compatible("mass_conc:cens_lt", "mass_conc:cens_gt")
    assert not _units_compatible("mass_conc:cens_lt", "mass_conc")
    assert _units_compatible("mass_conc:cens_lt", "mass_conc:cens_lt")


def test_numkm_fold_local_anisotropy_centering_disentangles_cone_and_zero_leakage() -> None:
    """Fix #4: Fold-local centering disentangles anisotropic BERT-cone embeddings with exact 0.0 va/q leakage."""
    rng = np.random.default_rng(20261222)
    dim = 64
    # Shared cone direction with ||mean|| ~ 0.87 (mimicking Transformer [MASK] anisotropy!)
    u_cone = np.zeros(dim, dtype=np.float64)
    u_cone[0] = 1.0
    u_a = np.zeros(dim, dtype=np.float64)
    u_a[1] = 1.0
    u_b = np.zeros(dim, dtype=np.float64)
    u_b[2] = 1.0
    u_decoy = np.zeros(dim, dtype=np.float64)
    u_decoy[3] = 1.0

    def _aniso_enc(tpls: list[str]) -> list[np.ndarray]:
        out = []
        for tpl in tpls:
            low = tpl.lower()
            if "active_a" in low or "syn_a" in low:
                v = 0.88 * u_cone + 0.47 * u_a
            elif "active_b" in low or "syn_b" in low:
                v = 0.88 * u_cone + 0.47 * u_b
            else:
                v = 0.88 * u_cone + 0.47 * u_decoy
            # Add tiny deterministic phrasing jitter
            h = abs(hash(tpl)) % 1000
            v = v + 0.01 * np.sin(np.arange(dim) + h)
            v = (v / np.linalg.norm(v)).astype(np.float32)
            out.append(v[None, :])
        return out

    n_ctx, n_q = 80, 20
    xa = rng.normal(12.0, 2.0, size=n_ctx + n_q)
    xb = rng.normal(14.0, 2.0, size=n_ctx + n_q)
    xd = rng.normal(13.0, 2.0, size=n_ctx + n_q)  # same unit & scale decoy!
    ph_a = ("active_a span {:.2f} cm", "syn_a span {:.2f} cm")
    ph_b = ("active_b extent {:.2f} cm", "syn_b extent {:.2f} cm")
    ph_d = ("archived ref {:.2f} cm", "historical limit {:.2f} cm")
    hists = [
        PatientHistory(
            notes=(
                PatientNote(-10.0, "n", ph_a[i % 2].format(xa[i])),
                PatientNote(-10.0, "n", ph_b[i % 2].format(xb[i])),
                PatientNote(-10.0, "n", ph_d[i % 2].format(xd[i])),
            )
        )
        for i in range(n_ctx + n_q)
    ]
    A = (rng.random(n_ctx) < 0.5).astype(np.int8)
    Y = rng.normal(size=n_ctx)
    st1 = FactualStudy("aniso1", "continuous", "longitudinal_text_only", A, Y, n_q, histories_ctx=hists[:n_ctx], histories_q=hists[n_ctx:])
    # Perturb query completely to verify exact 0.0 query leakage into tr/va!
    h_q_pert = [PatientHistory(notes=(PatientNote(-10.0, "n", "active_a span 999.0 cm"),)) for _ in range(n_q)]
    st2 = FactualStudy("aniso2", "continuous", "longitudinal_text_only", A, Y, n_q, histories_ctx=hists[:n_ctx], histories_q=h_q_pert)

    enc = NeuralNumericMentionEncoder(encode_fn=_aniso_enc, encode_fn_id="aniso_v1", use_global_cache=False)
    c1 = enc.prepare_study_cache(st1)
    c2 = enc.prepare_study_cache(st2)
    tr = np.arange(0, 64, dtype=np.int64)
    va = np.arange(64, 80, dtype=np.int64)
    r1 = fit_transform_fold_num_km(c1.ctx, c1.query, tr, va, max_clusters=16, sim_threshold=0.70)
    r2 = fit_transform_fold_num_km(c2.ctx, c2.query, tr, va, max_clusters=16, sim_threshold=0.70)

    # All 3 same-unit same-scale concepts must stay cleanly separated (raw cos was ~0.77 > 0.72!)
    assert r1.n_clusters_kept == 3, f"Expected 3 disentangled clusters, got {r1.n_clusters_kept}: {r1.cluster_labels}"
    corrs_a = [abs(float(np.corrcoef(r1.Z_q[:, j], xa[n_ctx:])[0, 1])) for j in range(r1.Z_q.shape[1])]
    corrs_b = [abs(float(np.corrcoef(r1.Z_q[:, j], xb[n_ctx:])[0, 1])) for j in range(r1.Z_q.shape[1])]
    assert max(corrs_a) > 0.98 and max(corrs_b) > 0.98
    # Exact 0.0 query leakage into tr and va
    assert float(np.max(np.abs(r1.Z_tr - r2.Z_tr))) == 0.0
    assert float(np.max(np.abs(r1.Z_va - r2.Z_va))) == 0.0


def test_v35_astra_2026_12_22_si_katal_and_paired_slash_trailing_unit() -> None:
    """Astra 2026-12-22 §5.3 (A22-10): SI ukat/L -> U/L conversion and BP 120/80 mmHg unit propagation."""
    from oci.swarm_pipeline.neural_numeric import canonicalize_note_units_text, parse_patient_numeric_mentions

    def _p(text: str) -> list[tuple[float, str]]:
        t = canonicalize_note_units_text(text)
        return [(round(v.value, 4), v.unit_family) for v in parse_patient_numeric_mentions(PatientHistory(notes=(PatientNote(-3.0, "clinic", t),)))]

    assert _p("ALT 300 U/L") == [(300.0, "activity_per_vol")]
    assert _p("ALT 5.0 ukat/L") == [(300.0, "activity_per_vol")]
    assert _p("ALT 5.01 ukat/L") == [(300.6, "activity_per_vol")]
    assert _p("ALT 500 nkat/L") == [(30.0, "activity_per_vol")]
    assert _p("BP 120/80 mmHg") == [(120.0, "pressure"), (80.0, "pressure")]
    assert _p("AST/ALT 5/10 U/L") == [(5.0, "activity_per_vol"), (10.0, "activity_per_vol")]
    assert _p("Follow up 3/20") == []
    assert _p("CT chest/abdomen/pelvis 03/20/2025") == []


def test_neural_numeric_astra_dd3ae76a_d22_6_centering_and_threshold_provenance() -> None:
    """Astra dd3ae76a §6.3 (D22-6): Explicit centering toggle, preserved nominal thresholds, and provenance."""
    from oci.swarm_pipeline.neural_numeric import EncodedMentionSet, fit_transform_fold_num_km

    rng = np.random.default_rng(11)
    base_dir = rng.normal(size=(1, 64))
    base_dir /= np.linalg.norm(base_dir)
    raw_e = 0.88 * base_dir + 0.08 * rng.normal(size=(12, 64))
    raw_e /= np.linalg.norm(raw_e, axis=1, keepdims=True)
    n_p = 40
    pids = np.repeat(np.arange(n_p, dtype=np.int64), 3)
    aids = np.tile(np.arange(12, dtype=np.int64), 10)
    vals = rng.normal(loc=10.0, scale=2.0, size=len(pids))
    mset = EncodedMentionSet(
        unique_anchors=[(f"tpl_{i}", 0, "mass_conc") for i in range(12)],
        unique_embs=raw_e,
        patient_ids=pids,
        anchor_ids=aids,
        values=vals,
        note_days=np.full(len(pids), -5.0),
        note_pos=np.zeros(len(pids), dtype=np.int64),
        n_patients=n_p,
        embed_dim=64,
        n_unique_templates=12,
    )
    tr_idx, va_idx = np.arange(30), np.arange(30, 40)

    r_def = fit_transform_fold_num_km(
        mset, mset, tr_idx, va_idx, sim_threshold=0.85,
        enable_anisotropy_centering=True, preserve_nominal_thresholds=False,
    )
    r_pres = fit_transform_fold_num_km(
        mset, mset, tr_idx, va_idx, sim_threshold=0.85,
        enable_anisotropy_centering=True, preserve_nominal_thresholds=True,
    )
    r_off = fit_transform_fold_num_km(
        mset, mset, tr_idx, va_idx, sim_threshold=0.85,
        enable_anisotropy_centering=False, preserve_nominal_thresholds=False,
    )
    assert r_def.anisotropy_centering_enabled is True and r_def.anisotropy_centering_applied is True
    assert r_def.nominal_sim_threshold == 0.85 and r_def.eff_sim_threshold == 0.35
    assert r_def.eff_seed_stop_sim == 0.75 and r_def.eff_merge_sim == 0.55

    assert r_pres.anisotropy_centering_enabled is True and r_pres.anisotropy_centering_applied is True
    assert r_pres.nominal_sim_threshold == 0.85 and r_pres.eff_sim_threshold == 0.85
    assert r_pres.eff_seed_stop_sim == 0.85 and r_pres.eff_merge_sim == 0.85

    assert r_off.anisotropy_centering_enabled is False and r_off.anisotropy_centering_applied is False
    assert r_off.nominal_sim_threshold == 0.85 and r_off.eff_sim_threshold == 0.85



