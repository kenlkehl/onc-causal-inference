"""Unit & intrinsic verification tests for dual-channel Clinical SPLADE + numeric compatibility."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse as sp_sparse

from oci.longitudinal.clinical_splade import (
    _is_eligible_vocab_token,
    is_clinical_splade_checkpoint,
)
from oci.swarm_pipeline.featurizer_v2 import MultimodalLongitudinalFeaturizerV2
from oci.swarm_pipeline.neural_numeric import (
    EncodedMentionSet,
    NeuralNumericMentionEncoder,
    fit_transform_fold_num_km,
)
from oci.swarm_pipeline.neural_splade import (
    DEFAULT_CLINICAL_SPLADE_PATH,
    FrozenClinicalSpladeEmbedder,
)
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote


def _synthetic_splade_encode_fn(vocab: tuple[str, ...]):
    """Deterministic bag-of-concept dual-channel fake encoder for leak/invariance unit tests."""
    v = len(vocab)
    w2i = {w: i for i, w in enumerate(vocab)}

    def _enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 2 * v), dtype=np.float32)
        for r, txt in enumerate(texts):
            low = txt.lower()
            clauses = [c.strip() for c in low.replace(";", ".").split(".") if c.strip()]
            for cl in clauses:
                is_neg = any(neg in cl for neg in ("denies", "no ", "negative", "without"))
                toks = [t.strip(",.:()") for t in cl.split()]
                for tok in toks:
                    idx = w2i.get(tok)
                    if idx is not None:
                        ch = v + idx if is_neg else idx
                        out[r, ch] = max(out[r, ch], 1.5)
        return out

    return _enc


def _make_note_study(seed: int = 0) -> FactualStudy:
    rng = np.random.default_rng(seed)
    terms = ["falls", "dyspnea", "fatigue", "neuropathy", "anemia", "metastatic", "alone", "pain"]
    h_ctx: list[PatientHistory] = []
    for i in range(40):
        t1 = terms[i % len(terms)]
        t2 = terms[(i * 3 + 1) % len(terms)]
        t3 = terms[(i * 5 + 2) % len(terms)]
        n1 = PatientNote(day=-90.0, note_type="clinical_note", text=f"Patient reports {t1}. Denies {t2}.")
        n2 = PatientNote(day=-15.0, note_type="clinical_note", text=f"Follow up: {t3} present; no {t2}.")
        h_ctx.append(PatientHistory(notes=(n1, n2)))
    h_q: list[PatientHistory] = []
    for i in range(12):
        t1 = terms[(i + 2) % len(terms)]
        n1 = PatientNote(day=-30.0, note_type="clinical_note", text=f"Clinic note: {t1} noted.")
        h_q.append(PatientHistory(notes=(n1,)))
    A = (rng.random(40) < 0.5).astype(np.int64)
    Y = rng.normal(size=40).astype(np.float64)
    return FactualStudy(
        study_id="test_splade_study",
        outcome_type="continuous",
        modality="longitudinal_text_only",
        A_ctx=A,
        Y_ctx=Y,
        n_q=len(h_q),
        histories_ctx=tuple(h_ctx),
        histories_q=tuple(h_q),
    )


def test_vocab_token_filter_rules() -> None:
    special = {0, 1, 2, 3, 4}
    assert _is_eligible_vocab_token("falls", 100, special)
    assert _is_eligible_vocab_token("her2", 101, special)
    assert _is_eligible_vocab_token("ct", 102, special)
    assert not _is_eligible_vocab_token("##ing", 103, special)
    assert not _is_eligible_vocab_token("the", 104, special)
    assert not _is_eligible_vocab_token("1234", 105, special)
    assert not _is_eligible_vocab_token("a", 106, special)
    assert not _is_eligible_vocab_token("[CLS]", 2, special)


def test_splade_embedder_zero_leakage_order_and_burst_invariance() -> None:
    vocab = ("falls", "dyspnea", "fatigue", "neuropathy", "anemia", "metastatic", "alone", "pain")
    enc = FrozenClinicalSpladeEmbedder(
        encode_fn=_synthetic_splade_encode_fn(vocab),
        encode_fn_terms=vocab,
        encode_fn_id="unit_fake_v1",
        use_global_cache=False,
        min_sparse_df=0.05,
        max_sparse_features=64,
    )
    study = _make_note_study(seed=11)

    # 1. Zero query-batch leakage
    tr = np.arange(0, 30, dtype=np.int64)
    va = np.arange(30, 40, dtype=np.int64)
    cache1 = enc.prepare_cache(study)
    bf_tr1, bf_va1, bf_q1 = enc.clone().fit_transform_fold_with_query(study, tr, va, cache=cache1)

    study_alt_q = FactualStudy(
        study_id=study.study_id,
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx,
        Y_ctx=study.Y_ctx,
        n_q=2,
        histories_ctx=study.histories_ctx,
        histories_q=(
            PatientHistory(notes=(PatientNote(day=-5.0, note_type="clinical_note", text="Completely different pain."),)),
            PatientHistory(notes=(PatientNote(day=-2.0, note_type="clinical_note", text="Denies anemia."),)),
        ),
    )
    cache2 = enc.prepare_cache(study_alt_q)
    bf_tr2, bf_va2, _ = enc.clone().fit_transform_fold_with_query(study_alt_q, tr, va, cache=cache2)

    for bname in enc.block_order:
        assert np.max(np.abs(bf_tr1.blocks[bname] - bf_tr2.blocks[bname])) == 0.0
        assert np.max(np.abs(bf_va1.blocks[bname] - bf_va2.blocks[bname])) == 0.0

    # 1b. Stale cache content-hash rejection (Astra §7.2): reusing cache built on different query notes MUST rebuild!
    study_q_a = FactualStudy(
        study_id="same_id",
        outcome_type="continuous",
        modality="longitudinal_text_only",
        A_ctx=study.A_ctx[:8],
        Y_ctx=study.Y_ctx[:8],
        n_q=1,
        histories_ctx=study.histories_ctx[:8],
        histories_q=(PatientHistory(notes=(PatientNote(day=-1.0, note_type="clinical_note", text="Patient reports falls."),)),),
    )
    study_q_b = FactualStudy(
        study_id="same_id",
        outcome_type="continuous",
        modality="longitudinal_text_only",
        A_ctx=study.A_ctx[:8],
        Y_ctx=study.Y_ctx[:8],
        n_q=1,
        histories_ctx=study.histories_ctx[:8],
        histories_q=(PatientHistory(notes=(PatientNote(day=-1.0, note_type="clinical_note", text="Patient reports pain."),)),),
    )
    study_q_a.validate()
    study_q_b.validate()
    cache_a = enc.prepare_cache(study_q_a)
    _, _, q_b_fresh = enc.clone().fit_transform_fold_with_query(
        study_q_b, np.arange(6, dtype=np.int64), np.arange(6, 8, dtype=np.int64)
    )
    _, _, q_b_stale = enc.clone().fit_transform_fold_with_query(
        study_q_b, np.arange(6, dtype=np.int64), np.arange(6, 8, dtype=np.int64), cache=cache_a
    )
    assert np.allclose(q_b_fresh.blocks["text_splade_sparse"], q_b_stale.blocks["text_splade_sparse"], atol=1e-12)

    # 2. Zero validation-fold leakage
    alt_ctx = list(study.histories_ctx)
    for vi in va:
        alt_ctx[int(vi)] = PatientHistory(
            notes=(PatientNote(day=-10.0, note_type="clinical_note", text="Denies metastatic disease."),)
        )
    study_alt_va = FactualStudy(
        study_id=study.study_id,
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx,
        Y_ctx=study.Y_ctx,
        n_q=study.n_q,
        histories_ctx=tuple(alt_ctx),
        histories_q=study.histories_q,
    )
    cache3 = enc.prepare_cache(study_alt_va)
    bf_tr3, _, bf_q3 = enc.clone().fit_transform_fold_with_query(study_alt_va, tr, va, cache=cache3)
    for bname in enc.block_order:
        assert np.max(np.abs(bf_tr1.blocks[bname] - bf_tr3.blocks[bname])) == 0.0
        assert np.max(np.abs(bf_q1.blocks[bname] - bf_q3.blocks[bname])) == 0.0

    # 3. Exact duplicate-burst invariance across ALL blocks (max, rec, delta, traj, sparse)
    burst_q = []
    for h in study.histories_q:
        # Duplicate every note 4x on the same day!
        burst_q.append(PatientHistory(notes=h.notes * 4))
    b_clean = enc.embed_histories(study.histories_q)
    b_burst = enc.embed_histories(burst_q)
    assert np.max(np.abs((b_clean.max_csr - b_burst.max_csr).toarray())) == 0.0
    assert np.max(np.abs((b_clean.rec_csr - b_burst.rec_csr).toarray())) == 0.0
    assert np.max(np.abs((b_clean.delta_csr - b_burst.delta_csr).toarray())) == 0.0
    assert np.max(np.abs(b_clean.traj_scalars - b_burst.traj_scalars)) == 0.0

    # 4. Seamless 3-block integration with MultimodalLongitudinalFeaturizerV2
    feat = MultimodalLongitudinalFeaturizerV2(note_embedder=enc)
    f_cache = feat.prepare_cache(study)
    ftr, fva, fq = feat.clone().fit_transform_fold_with_query(study, tr, va, cache=f_cache)
    assert "text_splade_sparse" in ftr.block_order
    assert "text_splade_sparse" in ftr.metadata["highdim_blocks"]
    assert "text_splade_sparse" not in ftr.metadata["compact_blocks"]
    assert ftr.blocks["text_splade_sparse"].shape[1] > 0
    assert all(
        nm.startswith("splade_aff__") or nm.startswith("splade_neg__")
        for nm in ftr.feature_names["text_splade_sparse"]
    )
    assert fq.blocks["text_splade_sparse"].shape == (study.n_q, ftr.blocks["text_splade_sparse"].shape[1])


def test_sparse_csr_numkm_compatibility_and_interpretable_labels() -> None:
    """Verify CSR sparse slot embeddings work cleanly through 3-stage typed NumKM."""
    vocab = ("hemoglobin", "hgb", "anemia", "platelet", "plt", "creatinine", "renal")
    # Build 20 patients with 2 distinct numeric labs (Hgb in g/dL ~ 11, Plt in /uL ~ 200,000)
    rng = np.random.default_rng(7)
    # 3 unique anchors: (Hgb, slot 0, mass_conc), (Hemoglobin, slot 0, mass_conc), (Plt, slot 0, count_per_vol)
    anchors = (
        ("Hemoglobin [MASK]", 0, "mass_conc"),
        ("Hgb [MASK]", 0, "mass_conc"),
        ("Plt [MASK]", 0, "count_per_vol"),
    )
    embs_dense = np.array(
        [
            [0.8, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0],
            [0.7, 0.65, 0.3, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.8, 0.6, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    embs_dense /= np.linalg.norm(embs_dense, axis=1, keepdims=True)
    embs_csr = sp_sparse.csr_matrix(embs_dense)

    pids, aids, vals, days, pos = [], [], [], [], []
    for p in range(20):
        # Alternate Hgb / Hemoglobin phrasing across patients (should merge into 1 cluster!)
        pids.append(p)
        aids.append(0 if p % 2 == 0 else 1)
        vals.append(float(10.0 + rng.normal(0, 1.5)))
        days.append(-10.0)
        pos.append(1.0)
        # Platelets (incompatible unit + scale -> must remain separate!)
        pids.append(p)
        aids.append(2)
        vals.append(float(200_000.0 + rng.normal(0, 30_000.0)))
        days.append(-10.0)
        pos.append(1.0)

    mset = EncodedMentionSet(
        unique_anchors=anchors,
        unique_embs=embs_csr,
        patient_ids=np.asarray(pids, dtype=np.int64),
        anchor_ids=np.asarray(aids, dtype=np.int64),
        values=np.asarray(vals, dtype=np.float64),
        note_days=np.asarray(days, dtype=np.float64),
        note_pos=np.asarray(pos, dtype=np.float64),
        n_patients=20,
        embed_dim=len(vocab),
        n_unique_templates=3,
        vocab_terms=vocab,
    )
    tr = np.arange(0, 15, dtype=np.int64)
    va = np.arange(15, 20, dtype=np.int64)
    res = fit_transform_fold_num_km(mset, mset.subset_patients(va), tr, va, sim_threshold=0.65)
    assert res.n_clusters_kept == 2
    assert set(res.cluster_unit_families) == {"mass_conc", "count_per_vol"}
    joined_labels = " || ".join(res.cluster_labels)
    assert "hemoglobin" in joined_labels and "platelet" in joined_labels


def test_static_ast_hygiene_splade_modules() -> None:
    root = Path(__file__).resolve().parents[1]
    for rel in (
        "oci/longitudinal/clinical_splade.py",
        "oci/longitudinal/clinical_splade_v2.py",
        "oci/swarm_pipeline/neural_splade.py",
    ):
        src = (root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in node.names]
                assert not mod.startswith("benchmarks"), f"Forbidden benchmarks import in {rel}"
                assert not any(n.startswith("benchmarks") for n in names), f"Forbidden import in {rel}"
            if isinstance(node, ast.Attribute) and node.attr == "empty":
                if isinstance(node.value, ast.Name) and node.value.id in ("np", "numpy"):
                    raise AssertionError(f"Forbidden np.empty call in {rel}")


@pytest.mark.skipif(
    not is_clinical_splade_checkpoint(DEFAULT_CLINICAL_SPLADE_PATH),
    reason="Trained Clinical SPLADE checkpoint not yet present",
)
def test_trained_checkpoint_intrinsic_polarity_synonyms_buried_and_numeric() -> None:
    """Full intrinsic verification once the trained Clinical SPLADE checkpoint exists."""
    enc = FrozenClinicalSpladeEmbedder(
        model_name_or_path=DEFAULT_CLINICAL_SPLADE_PATH,
        device="auto",
        use_global_cache=False,
    )
    term_names, _ = enc._load_vocab_metadata()
    n_ch = 3 if any(t.startswith("splade_unc__") for t in term_names) else 2
    v = len(term_names) // n_ch
    assert v >= 1000

    def _to_dense(texts: list[str]) -> np.ndarray:
        pairs, d, _ = enc.encode_texts_sparse(texts)
        M = np.zeros((len(texts), d), dtype=np.float64)
        for r, (ix, vl) in enumerate(pairs):
            M[r, ix] = vl
        return M

    # 1. Negation, clause-scoped mixed polarity, and 3-channel uncertainty minimal pairs
    pol_texts = [
        "Patient reports recurrent falls at home over the past month.",
        "Patient denies any falls or gait instability.",
        "Patient reports falls and denies cough.",
        "Patient denies cough but reports falls.",
        "Present: falls. Absent: cough.",
        "Possible falls.",
    ]
    Z_pol = _to_dense(pol_texts)
    nrms = np.linalg.norm(Z_pol, axis=1, keepdims=True)
    Zn = Z_pol / np.maximum(nrms, 1e-12)
    cos_aff_neg = float(np.dot(Zn[0], Zn[1]))
    assert cos_aff_neg < 0.35, f"Affirmed vs negated falls cosine too high: {cos_aff_neg:.3f}"
    aff_mass_neg = float(Z_pol[1, :v].sum())
    neg_mass_neg = float(Z_pol[1, v : 2 * v].sum())
    assert neg_mass_neg > aff_mass_neg, "Negated sentence should place majority mass on NEG channel"

    if n_ch == 3:
        ix_falls = term_names.index("splade_aff__falls")
        ix_cough = term_names.index("splade_aff__cough")
        for row_i, desc in ((2, "and"), (3, "rev"), (4, "sections")):
            assert Z_pol[row_i, ix_falls] > Z_pol[row_i, ix_falls + v], f"falls not affirmed in {desc}"
            assert Z_pol[row_i, ix_falls] > Z_pol[row_i, ix_falls + 2 * v], f"falls unc > aff in {desc}"
            assert Z_pol[row_i, ix_cough + v] > Z_pol[row_i, ix_cough], f"cough not negated in {desc}"
            assert Z_pol[row_i, ix_cough + v] > Z_pol[row_i, ix_cough + 2 * v], f"cough unc > neg in {desc}"
        assert Z_pol[5, ix_falls + 2 * v] > Z_pol[5, ix_falls], "Possible falls did not win UNC over AFF"
        assert Z_pol[5, ix_falls + 2 * v] > Z_pol[5, ix_falls + v], "Possible falls did not win UNC over NEG"

    # 2. Synonym expansion & sparsity
    syn_texts = [
        "Patient lives alone with no caregiver at home.",
        "Limited social support and lives independently without family assistance.",
        "Hemoglobin 9.8 g/dL, platelets 145 K/uL, creatinine 1.1 mg/dL.",
    ]
    Z_syn = _to_dense(syn_texts)
    l0s = (Z_syn > 1e-3).sum(axis=1)
    assert 10 <= float(np.mean(l0s)) <= 250, f"Unexpected mean L0={np.mean(l0s):.1f}"
    Zsn = Z_syn / np.maximum(np.linalg.norm(Z_syn, axis=1, keepdims=True), 1e-12)
    assert float(np.dot(Zsn[0], Zsn[1])) > float(np.dot(Zsn[0], Zsn[2])) + 0.15

    # 3. Buried-sentence retention inside a long routine oncology note + matched filler-only negative control
    # Keep BOTH 0.70x and 0.55x thresholds checked explicitly (Astra 2026-12-21 §3.4)!
    filler = "Routine oncology visit for interval surveillance imaging and medication reconciliation. " * 60
    short_s = "Patient had two falls last month and uses a walker."
    long_s = filler + " " + short_s + " " + filler
    filler_only = filler + " " + filler
    Z_bur = _to_dense([short_s, long_s, filler_only])
    top_short = np.argsort(-Z_bur[0])[:10]
    retention_70 = float(np.mean(Z_bur[1, top_short] >= 0.70 * Z_bur[0, top_short]))
    retention_55 = float(np.mean(Z_bur[1, top_short] >= 0.55 * Z_bur[0, top_short]))
    assert retention_70 >= 0.90, f"Buried sentence top-10 retention (>=0.70x) too low: {retention_70:.2f}"
    assert retention_55 >= 0.90, f"Buried sentence top-10 retention (>=0.55x) too low: {retention_55:.2f}"
    ix_falls_b = term_names.index("splade_aff__falls")
    assert Z_bur[1, ix_falls_b] >= 0.90 * Z_bur[0, ix_falls_b], "Buried falls peak retention < 0.90x"
    assert Z_bur[2, ix_falls_b] <= 0.05, "Filler-only control falsely activated splade_aff__falls"
    # Filler-only negative control must NOT fire broadly on the inserted falls/walker top terms!
    filler_fp = float(np.mean(Z_bur[2, top_short] >= 0.50 * Z_bur[0, top_short]))
    assert filler_fp <= 0.20, f"Filler-only negative control false positive rate too high: {filler_fp:.2f}"

    # 3b. Astra 2026-12-21 §3.2: chunk-boundary denial scope invariance (prose & unpunctuated splits)
    if n_ch == 3:
        pre_base = (
            "Patient seen in clinic for routine follow up. Medications reviewed with the patient and family. "
            "Vital signs were reviewed. Physical examination was performed. The patient has been doing well "
            "since the last visit. Interval imaging and laboratory results reviewed today."
        )
        post_base = " Medications reviewed with the patient. Follow up is scheduled for the next clinic visit."
        b_syms = ("falls", "cough", "fever", "nausea", "edema", "rash")
        b_texts = (
            [pre_base.replace("Patient seen in clinic for routine follow up.", "Patient here for routine follow up.") + f" Patient denies {s}." + post_base for s in b_syms]
            + [("routine " * 43) + f"Patient denies {s}." + (" routine" * 30) for s in b_syms]
            + [("routine " * 60) + f"Patient denies {s}." + (" routine" * 30) for s in b_syms]
        )
        Z_bnd = _to_dense(b_texts)
        for bi, txt_b in enumerate(b_texts):
            s_w = b_syms[bi % len(b_syms)]
            ix_sw = term_names.index(f"splade_aff__{s_w}")
            assert Z_bnd[bi, ix_sw + v] > Z_bnd[bi, ix_sw], f"Chunk boundary flipped denial on {s_w}: {txt_b[:60]}"
            assert Z_bnd[bi, ix_sw + v] > Z_bnd[bi, ix_sw + 2 * v]

    # 4. NeuralNumericMentionEncoder works in BOTH splade_local AND hidden modes!
    h_num = tuple(
        PatientHistory(
            notes=(
                PatientNote(
                    day=-10.0,
                    note_type="clinical_note",
                    text=(
                        f"CBC: WBC {4.5 + 0.2*i:.1f} K/uL, "
                        f"{'Hemoglobin' if i % 2 == 0 else 'Hgb'} {10.5 + 0.1*i:.1f} g/dL, "
                        f"Plt {180 + 5*i} K/uL."
                    ),
                ),
            )
        )
        for i in range(16)
    )
    st = FactualStudy(
        study_id="test_splade_num",
        outcome_type="continuous",
        modality="longitudinal_text_only",
        A_ctx=np.array([i % 2 for i in range(16)], dtype=np.int64),
        Y_ctx=np.zeros(16, dtype=np.float64),
        n_q=4,
        histories_ctx=h_num,
        histories_q=h_num[:4],
    )
    st.validate()
    for smode in ("splade_local", "hidden"):
        n_enc = NeuralNumericMentionEncoder(
            model_name_or_path=DEFAULT_CLINICAL_SPLADE_PATH,
            device="auto",
            slot_mode=smode,
            use_global_cache=False,
        )
        ncache = n_enc.prepare_study_cache(st)
        assert ncache.active, f"Numeric cache failed in slot_mode={smode}: {ncache.fallback_reason}"
        res = fit_transform_fold_num_km(
            ncache.ctx,
            ncache.query,
            np.arange(0, 12, dtype=np.int64),
            np.arange(12, 16, dtype=np.int64),
            sim_threshold=0.30 if smode == "splade_local" else 0.70,
        )
        assert res.n_clusters_kept >= 2, f"Expected >=2 numeric clusters in {smode}, got {res.n_clusters_kept}"

    # 5. Astra §5.2 Probe 8 & 2026-12-21 §4: AST/ALT across paired slash, space-adjacent, 'and', '/' & comma layouts
    def _hist_pair(u_v: int, v_v: int, k: int) -> PatientHistory:
        a_s = f"AST {u_v} U/L"
        b_s = f"ALT {v_v} U/L"
        t = [
            a_s + ", " + b_s,
            b_s + ", " + a_s,
            a_s + "; " + b_s,
            b_s + "; " + a_s,
            a_s,
            b_s,
            b_s + " " + a_s,
            a_s + " and " + b_s,
            a_s + " / " + b_s,
            f"AST/ALT {u_v}/{v_v} U/L",
        ][k]
        return PatientHistory(notes=(PatientNote(-2.0, "clinic", t),))

    g_vals = np.arange(8) * 5 + 20
    x_ast, y_alt = np.repeat(g_vals, 8), np.tile(g_vals, 8)
    h_pair_ctx = tuple(_hist_pair(int(a), int(b), 0) for a, b in zip(x_ast, y_alt))
    h_pair_q = tuple(_hist_pair(int(a), int(b), k) for k in range(10) for a, b in zip(x_ast, y_alt))
    st_pair = FactualStudy(
        study_id="test_ast_alt_pair",
        outcome_type="continuous",
        modality="longitudinal_text_only",
        A_ctx=np.tile([0, 1], 32).astype(np.int8),
        Y_ctx=np.zeros(64, dtype=np.float64),
        n_q=len(h_pair_q),
        histories_ctx=h_pair_ctx,
        histories_q=h_pair_q,
    )
    st_pair.validate()
    p_enc = NeuralNumericMentionEncoder(
        model_name_or_path=DEFAULT_CLINICAL_SPLADE_PATH,
        device="auto",
        slot_mode="splade_local",
        use_global_cache=False,
    )
    pcache = p_enc.prepare_study_cache(st_pair)
    for thr in (0.70, 0.35):
        pres = fit_transform_fold_num_km(
            pcache.ctx, pcache.query, np.arange(56, dtype=np.int64), np.arange(56, 64, dtype=np.int64), sim_threshold=thr
        )
        assert pres.n_clusters_kept == 2, f"AST/ALT merged at thr={thr}: {pres.cluster_labels}"
        # Identify training column identity from layout 0 (AST x, ALT y) so swaps on AST/ALT x/y are caught!
        Z_blocks = np.array_split(pres.Z_q, 10)
        c_ast = int(np.argmax([abs(float(np.corrcoef(Z_blocks[0][:, c], x_ast)[0, 1])) for c in range(2)]))
        c_alt = 1 - c_ast
        for k_idx, Z_k in enumerate(Z_blocks):
            r_ast = float(np.corrcoef(Z_k[:, c_ast], x_ast)[0, 1]) if np.ptp(Z_k[:, c_ast]) > 1e-9 else 0.0
            r_alt = float(np.corrcoef(Z_k[:, c_alt], y_alt)[0, 1]) if np.ptp(Z_k[:, c_alt]) > 1e-9 else 0.0
            if k_idx != 5:
                assert r_ast > 0.99, f"AST lost or swapped on layout {k_idx} at thr={thr}: r_ast={r_ast}"
            if k_idx != 4:
                assert r_alt > 0.99, f"ALT lost or swapped on layout {k_idx} at thr={thr}: r_alt={r_alt}"


def test_splade_implicit_sparse_svd_and_public_api_provenance() -> None:
    """Verify implicit sparse LinearOperator SVD exactness and resolved V3.5 provenance on SPLADE."""
    from oci.swarm_pipeline.neural_splade import _fit_sparse_centered_svd, _transform_sparse_centered_svd
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    # 1. Implicit sparse centered SVD matches transform to < 1e-10 without densifying
    X_sp = sp_sparse.random(1200, 3500, density=0.015, format="csr", random_state=7, dtype=np.float64)
    vm = np.ones(1200, dtype=bool)
    ac = np.arange(3500, dtype=np.int64)
    mu, V, S_fit = _fit_sparse_centered_svd(X_sp, vm, ac, 8)
    S_tr = _transform_sparse_centered_svd(X_sp, vm, ac, mu, V)
    assert np.allclose(S_fit, S_tr, atol=1e-10)

    # 2. Public-API end-to-end V3.5 with SPLADE provider exports actual 64/16/128 provenance (not TinyOncBERT 256/24/16!)
    vocab = ("falls", "dyspnea", "fatigue", "neuropathy", "anemia", "metastatic", "alone", "pain")
    enc = FrozenClinicalSpladeEmbedder(
        encode_fn=_synthetic_splade_encode_fn(vocab),
        encode_fn_terms=vocab,
        encode_fn_id="unit_prov_v1",
        use_global_cache=False,
        include_sparse_block=False,
    )
    st = _make_note_study(seed=21)
    st.validate()
    pred = UnifiedCausalPipelineV35(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_text=True,
        use_neural_numeric=False,
        note_embedder=enc,
    ).fit_predict(st, seed=0)
    pred.validate(st.n_q, "continuous")
    assert pred.extra["neural_embedder_class"] == "FrozenClinicalSpladeEmbedder"
    assert pred.extra["neural_max_length"] == 64
    assert pred.extra["neural_chunk_overlap"] == 16
    assert pred.extra["neural_max_chunks_per_note"] == 128
    assert pred.extra["neural_include_sparse_block"] is False


def test_clinical_splade_v2_clause_labeler_overlap_scrubber_and_3channel_compat() -> None:
    """Verify v2 clause-scoped 3-channel assertion labeling, overlap scrubbing, and 3-channel embedder."""
    import random
    from oci.longitudinal.clinical_splade_v2 import (
        PURITY_AFF,
        PURITY_MIXED_OR_AMBIG,
        PURITY_NEG,
        PURITY_UNC,
        _find_contained_sentence_indices,
        compose_scoped_pair_from_affirmed,
        label_char_spans_assertions,
        make_uncertainty_flip,
    )

    def _word_map(txt: str) -> tuple[dict[str, int], int]:
        spans, pur = label_char_spans_assertions(txt)
        return ({txt[s:e].lower(): lab for s, e, lab in spans}, pur)

    m, p = _word_map("Patient reports falls and denies cough.")
    assert m["falls"] == 0 and m["cough"] == 1 and p == PURITY_MIXED_OR_AMBIG
    m, p = _word_map("Patient denies cough but reports falls.")
    assert m["cough"] == 1 and m["falls"] == 0 and p == PURITY_MIXED_OR_AMBIG
    m, p = _word_map("Present: falls. Absent: cough.")
    assert m["falls"] == 0 and m["cough"] == 1 and p == PURITY_MIXED_OR_AMBIG
    m, p = _word_map("Possible pneumonia.")
    assert m["pneumonia"] == 2 and p == PURITY_UNC
    m, p = _word_map("Cannot rule out embolism.")
    assert m["embolism"] == 2 and p == PURITY_UNC
    m, p = _word_map("Patient reports falls, denies cough, possible fever.")
    assert m["falls"] == 0 and m["cough"] == 1 and m["fever"] == 2 and p == PURITY_MIXED_OR_AMBIG
    m, p = _word_map("CT chest without IV contrast shows nodule.")
    assert m["nodule"] == 0 and p == PURITY_AFF
    m, p = _word_map("No suspicious mass.")
    assert m["mass"] == -100  # Ambiguous double scope -> abstain
    m, p = _word_map("Patient denies fever, chills, and rash.")
    assert m["fever"] == 1 and m["chills"] == 1 and m["rash"] == 1 and p == PURITY_NEG

    # Scoped pair & uncertainty flip produce exact non-double-negated spans
    rng = random.Random(123)
    for _ in range(20):
        t, sp = compose_scoped_pair_from_affirmed("Mild effusion.", "Patient reports fatigue.", 1, rng)
        assert len(sp) == 2 and {s[2] for s in sp} == {0, 1}
        assert "Absent: No" not in t and "Absent: Patient denies" not in t
        u_res = make_uncertainty_flip("Patient reports fatigue.", rng)
        assert u_res is not None
        assert "patient reports" not in u_res[0].lower()

    # Exact token subsequence scrubber catches exact and window-contained sequences
    in_s, in_w = _find_contained_sentence_indices(
        [(10, 20, 30, 40), (50, 60, 70, 80), (1, 2, 3, 4)],
        [(10, 20, 30, 40)],
        [(99, 50, 60, 70, 80, 99)],
    )
    assert in_s == {0} and in_w == {1}

    # 3-channel synthetic FrozenClinicalSpladeEmbedder works end-to-end with aff/neg/unc columns
    vocab = ("falls", "cough", "fever", "nausea", "edema", "pain")
    full_terms = (
        tuple(f"splade_aff__{w}" for w in vocab)
        + tuple(f"splade_neg__{w}" for w in vocab)
        + tuple(f"splade_unc__{w}" for w in vocab)
    )
    w2i = {w: i for i, w in enumerate(vocab)}

    def _enc3(texts: list[str]) -> np.ndarray:
        v = len(vocab)
        out = np.zeros((len(texts), 3 * v), dtype=np.float32)
        for r, txt in enumerate(texts):
            low = txt.lower()
            for w, idx in w2i.items():
                if w in low:
                    if "possible" in low:
                        out[r, 2 * v + idx] = 1.5
                    elif "denies" in low or "no " in low:
                        out[r, v + idx] = 1.5
                    else:
                        out[r, idx] = 1.5
        return out

    enc3 = FrozenClinicalSpladeEmbedder(
        encode_fn=_enc3,
        encode_fn_terms=full_terms,
        encode_fn_id="unit_fake_3ch_v2",
        use_global_cache=False,
        min_sparse_df=0.05,
        max_sparse_features=64,
    )
    h_ctx = tuple(
        PatientHistory(
            notes=(
                PatientNote(
                    day=-5.0,
                    note_type="clinical_note",
                    text=(
                        f"Possible {vocab[i % len(vocab)]}."
                        if i % 3 == 0
                        else (f"Patient denies {vocab[i % len(vocab)]}." if i % 3 == 1 else f"Patient reports {vocab[i % len(vocab)]}.")
                    ),
                ),
            )
        )
        for i in range(36)
    )
    st3 = FactualStudy(
        study_id="test_3ch_study",
        outcome_type="continuous",
        modality="longitudinal_text_only",
        A_ctx=np.tile([0, 1], 18).astype(np.int64),
        Y_ctx=np.zeros(36, dtype=np.float64),
        n_q=6,
        histories_ctx=h_ctx,
        histories_q=h_ctx[:6],
    )
    st3.validate()
    bf_tr, _, bf_q = enc3.clone().fit_transform_fold_with_query(
        st3, np.arange(24, dtype=np.int64), np.arange(24, 36, dtype=np.int64)
    )
    sp_names = bf_tr.feature_names["text_splade_sparse"]
    assert any(n.startswith("splade_aff__") for n in sp_names)
    assert any(n.startswith("splade_neg__") for n in sp_names)
    assert any(n.startswith("splade_unc__") for n in sp_names)
    assert bf_q.blocks["text_splade_sparse"].shape == (6, len(sp_names))


def test_clinical_splade_v2_audit_2026_12_21_weak_labeler_and_reuse_guard(tmp_path: Path) -> None:
    """Astra 2026-12-21 §3.1 & §6.1: expanded weak-labeler grammar + strict curation reuse guard."""
    import json
    from oci.longitudinal.clinical_splade_v2 import (
        CURATED_V2_FORMAT_VERSION,
        ClinicalSpladeV2Config,
        _verify_curated_manifest_for_cfg,
        label_char_spans_assertions,
    )

    def _word_map(txt: str) -> dict[str, int]:
        spans, _ = label_char_spans_assertions(txt)
        return {txt[s:e].lower(): lab for s, e, lab in spans}

    # §3.1 New elliptical denial, signed ROS, colon yes/no, uncertainty, and stable-disease abstention
    for txt, exp_f, exp_c in (
        ("Patient endorses falls but not cough.", 0, 1),
        ("The patient has falls, not cough.", 0, 1),
        ("ROS: falls (+), cough (-).", 0, 1),
        ("falls: yes. cough: no.", 0, 1),
        ("Patient reports falls but cough cannot be ruled out.", 0, 2),
        ("The patient reports falls and may have cough.", 0, 2),
    ):
        wm = _word_map(txt)
        assert wm["falls"] == exp_f and wm["cough"] == exp_c, f"{txt!r} -> {wm}"
    wm_nc = _word_map("No change in cough.")
    assert wm_nc["cough"] == -100, f"'No change in cough.' must abstain, got {wm_nc}"

    # §6.1 Curation reuse guard rejects mismatched seed/quotas/source and missing/corrupted shards
    fake_manifest = {
        "format_version": CURATED_V2_FORMAT_VERSION,
        "all_zero_verified": True,
        "source_parquet": "/some/real.parquet",
        "seed": 42,
        "sentence_max_length": 64,
        "window_max_length": 256,
        "quotas": {
            "train_sentences": 1200000,
            "val_sentences": 4096,
            "test_sentences": 4096,
            "train_windows": 160000,
            "val_windows": 512,
            "test_windows": 512,
        },
        "shard_sha256": {"train_sentences_000.parquet": "0" * 64},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(fake_manifest), encoding="utf-8")
    cfg_bad = ClinicalSpladeV2Config(
        curated_dir=str(tmp_path), parquet="invalid", seed=91, train_sentences=70000, window_max_length=100
    )
    assert _verify_curated_manifest_for_cfg(tmp_path, fake_manifest, cfg_bad) is False
    # Even with matching config, missing shard MUST fail verification
    cfg_match = ClinicalSpladeV2Config(curated_dir=str(tmp_path), parquet="/some/real.parquet")
    assert _verify_curated_manifest_for_cfg(tmp_path, fake_manifest, cfg_match) is False
