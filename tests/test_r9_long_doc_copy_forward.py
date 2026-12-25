"""Tests for Round 9 domain-general long-document & copy-forward hardening (Track A, #807/#809/#812)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from oci.swarm_pipeline.featurizer_v2 import MultimodalLongitudinalFeaturizerV2
from oci.swarm_pipeline.neural_numeric import (
    NeuralNumericMentionEncoder,
    _TypedCentroidSet,
    _route_and_collect_mentions,
    fit_transform_fold_num_km,
    parse_patient_numeric_mentions,
)
from oci.swarm_pipeline.neural_text import (
    DEFAULT_CLINICAL_ENCODER_PATH,
    FrozenClinicalNoteEmbedder,
    clear_global_note_cache,
    extract_cross_visit_novel_notes,
    strip_copy_forward_blocks_for_numeric,
)
from oci.swarm_pipeline.round3_components import (
    _extract_canonical_sentences_split,
    fit_transform_sentence_set_blocks,
    prepare_sentence_set_cache,
)
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote


def _make_bag_embed_fn(pos_words: tuple[str, ...], neg_words: tuple[str, ...]):
    """Deterministic unit-norm synthetic encoder separating positive vs negative concepts."""
    def _enc(texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 8), dtype=np.float64)
        for i, t in enumerate(texts):
            tl = t.lower()
            p_c = sum(tl.count(w) for w in pos_words)
            n_c = sum(tl.count(w) for w in neg_words)
            out[i, 0] = 1.0 + 0.01 * (len(tl) % 7)  # neutral baseline axis
            out[i, 1] = float(p_c - n_c)
            out[i, 2] = float(p_c)
            out[i, 3] = float(n_c)
            out[i, 4] = 0.25
        return out
    return _enc


def test_long_doc_static_hygiene_and_legacy_defaults_preserved() -> None:
    repo = Path(__file__).resolve().parents[1]
    files = [
        repo / "oci" / "swarm_pipeline" / "neural_text.py",
        repo / "oci" / "swarm_pipeline" / "neural_numeric.py",
        repo / "oci" / "swarm_pipeline" / "featurizer_v2.py",
        repo / "oci" / "swarm_pipeline" / "round3_components.py",
    ]
    for f in files:
        assert "np.empty(" not in f.read_text(encoding="utf-8")
    rep = audit_estimator_source([str(f) for f in files])
    assert rep.passed and rep.violations == [], f"AST violations: {rep}"

    # Legacy bare FrozenClinicalNoteEmbedder defaults stay untouched for V35_BASE / Probe 6 parity
    bare = FrozenClinicalNoteEmbedder()
    assert bare.max_chunks_per_note == 4
    assert bare.enable_positional_chunk_pooling is False
    assert bare.use_copy_forward_dedup is False


def test_single_visit_long_copy_forward_contradiction_with_trailing_footer() -> None:
    """1,500+ word single-visit notes with 50/50 stale-vs-current contradiction at randomized
    interior offsets (55-88%) PLUS randomized trailing neutral boilerplate footer (85-100%)."""
    rng = np.random.default_rng(1201)
    enc_fn = _make_bag_embed_fn(("progression", "refractory", "enlarging"), ("remission", "responding", "resolved"))

    neutral_sents = [
        "Routine administrative verification completed at check-in desk with standard documentation.",
        "General inventory review confirmed current mailing address and scheduled appointment logistics.",
        "Standard archival summary reviewed without operational discrepancies or administrative holds.",
        "Supportive contact preferences and standard follow-up scheduling instructions confirmed today.",
        "Billing documentation and archival clerical checklist verified per routine institutional protocol.",
    ]
    stale_pos = "Prior interval status showed progression with refractory enlarging burden across baseline regions. " * 3
    stale_neg = "Prior interval status showed remission with responding resolved burden across baseline regions. " * 3
    cur_pos = "Current interval status shows progression with refractory enlarging burden today. " * 3
    cur_neg = "Current interval status shows remission with responding resolved burden today. " * 3

    def _build_note(z_stale: int, z_cur: int, idx: int) -> str:
        # Opening neutral boilerplate (~260 words)
        pre = " ".join(neutral_sents[(idx + k) % len(neutral_sents)] for k in range(22))
        # Stale carried-forward block (~180 words, early half ~25-45%)
        st_blk = stale_pos if z_stale == 1 else stale_neg
        # Mid neutral filler (randomized length so current block lands at 55-80%)
        n_mid = 14 + (idx % 12)
        mid = " ".join(neutral_sents[(idx + 2 + k) % len(neutral_sents)] for k in range(n_mid))
        # Current update block (~180 words, deep interior 55-82%)
        cur_blk = cur_pos if z_cur == 1 else cur_neg
        # Randomized trailing neutral footer (~180-320 words, defeats last_128!)
        n_foot = 16 + ((idx * 3) % 14)
        foot = " ".join(neutral_sents[(idx + 4 + k) % len(neutral_sents)] for k in range(n_foot))
        return f"{pre} {st_blk} {mid} {cur_blk} {foot}"

    # Balanced 2x2 design: 50/50 stale==cur vs stale!=cur
    n_tr, n_va = 64, 40
    h_tr, y_tr = [], []
    for i in range(n_tr):
        z_s = (i // 2) % 2
        z_c = i % 2
        h_tr.append(PatientHistory(notes=(PatientNote(day=-5.0, note_type="clinic", text=_build_note(z_s, z_c, i)),)))
        y_tr.append(z_c)
    h_va, y_va = [], []
    for i in range(n_va):
        z_s = (i // 2) % 2
        z_c = i % 2
        h_va.append(PatientHistory(notes=(PatientNote(day=-5.0, note_type="clinic", text=_build_note(z_s, z_c, 100 + i)),)))
        y_va.append(z_c)

    # 1. Position-aware chunk pooling (late_max + intra_drift) cleanly recovers z_cur despite trailing footer!
    emb_pos = FrozenClinicalNoteEmbedder(
        encode_fn=enc_fn,
        encode_fn_id="test_cf_pos",
        chunk_pooling="max",
        max_length=160,
        max_chunks_per_note=20,
        chunk_overlap=16,
        enable_positional_chunk_pooling=True,
        use_copy_forward_dedup=True,
        use_global_cache=False,
    )
    bf_tr = emb_pos.fit_transform(h_tr)
    bf_va = emb_pos.transform(h_va)
    assert any(nm.startswith("nsem__chunk_late_") for nm in bf_tr.feature_names["neural_semantic_svd"])
    assert any(nm.startswith("ndrift__chunk_intra_") for nm in bf_tr.feature_names["neural_drift_svd"])
    X_tr = bf_tr.concat()
    X_va = bf_va.concat()
    clf = LogisticRegression(C=1.0, max_iter=500).fit(X_tr, y_tr)
    auroc_pos = float(roc_auc_score(y_va, clf.predict_proba(X_va)[:, 1]))
    assert auroc_pos >= 0.95, f"Expected positional chunk pooling to solve 50/50 copy-forward contradiction: {auroc_pos:.4f}"

    # Exact 0.0 query-batch independence on single row vs full validation batch
    bf_va1 = emb_pos.transform(h_va[:1])
    assert float(np.max(np.abs(bf_va.concat()[:1] - bf_va1.concat()))) == 0.0

    # 2. Short 1-chunk notes emit ZERO chunk_late / chunk_intra columns (zero overhead on short notes!)
    h_short = [
        PatientHistory(notes=(PatientNote(day=-5.0, note_type="clinic", text="Short note showing progression." if i % 2 else "Short note showing remission."),))
        for i in range(20)
    ]
    bf_sh = emb_pos.clone().fit_transform(h_short)
    assert not any(nm.startswith("nsem__chunk_late_") for nm in bf_sh.feature_names["neural_semantic_svd"])
    assert not any(nm.startswith("ndrift__chunk_intra_") for nm in bf_sh.feature_names["neural_drift_svd"])

    # 3. featurizer_v2 single-visit long-note midpoint split activates M_delta & M_novel and solves contradiction
    fv2 = MultimodalLongitudinalFeaturizerV2(note_embedder=None)
    st_tr = FactualStudy("ld_cf", "binary", "longitudinal_text_only", np.arange(n_tr, dtype=np.int8) % 2, np.array(y_tr, dtype=float), n_va, None, None, histories_ctx=tuple(h_tr), histories_q=tuple(h_va))
    bf2_tr, bf2_va = fv2.fit_transform_study(st_tr)
    assert bf2_tr.blocks["text_temporal"].shape[1] > 0
    clf2 = LogisticRegression(C=1.0, max_iter=500).fit(bf2_tr.blocks["text_svd"], y_tr)
    assert float(roc_auc_score(y_va, clf2.predict_proba(bf2_va.blocks["text_svd"])[:, 1])) >= 0.90

    # 4. SentenceSetSplit emits tset_late__ on single-visit long notes when pat_novel is empty
    sc = prepare_sentence_set_cache(st_tr, emb_pos)
    assert sc.active and sc.ctx is not None and sc.q is not None
    zt_s, [zq_s], snames = fit_transform_sentence_set_blocks(sc.ctx, [sc.q])
    assert any(nm.startswith("tset_late__") for nm in snames)
    assert float(np.max(np.abs(zq_s[:1] - fit_transform_sentence_set_blocks(sc.ctx, [sc.q.slice_rows(np.array([0]))])[1][0]))) == 0.0


def test_multi_visit_cross_day_copy_forward_dedup_order_burst_and_cache_isolation() -> None:
    """2-visit & 3-visit copy-forward preserves natural sentence order, exact 0.0 burst/order
    invariance, and zero global cache collision between raw and deduped views."""
    v1 = "First baseline sentence alpha. Second baseline sentence beta. Third baseline sentence gamma."
    v2 = v1 + " Fourth interval update delta. Fifth interval update epsilon."
    v3 = v2 + " Sixth latest update zeta. Seventh latest update eta."

    # 3-visit sequential cross-day dedup preserves exact document order (not alphabetical!)
    nov_3 = extract_cross_visit_novel_notes([(-90.0, v1), (-30.0, v2), (-5.0, v3)])
    assert len(nov_3) == 2
    assert nov_3[0] == (-30.0, "Fourth interval update delta. Fifth interval update epsilon.")
    assert nov_3[1] == (-5.0, "Sixth latest update zeta. Seventh latest update eta.")

    # Exact 0.0 invariance to input note permutation & duplicate-note bursts
    nov_perm = extract_cross_visit_novel_notes([(-5.0, v3), (-90.0, v1), (-30.0, v2), (-5.0, v3), (-90.0, v1)])
    assert nov_perm == nov_3

    # Cache isolation: raw vs novel_dedup domain tags produce distinct keys even for identical strings
    clear_global_note_cache()
    enc_fn = _make_bag_embed_fn(("zeta", "eta"), ("alpha", "beta"))
    emb = FrozenClinicalNoteEmbedder(
        encode_fn=enc_fn,
        encode_fn_id="test_cf_cache",
        novel_svd_dim=4,
        enable_positional_chunk_pooling=True,
        use_copy_forward_dedup=True,
        use_global_cache=True,
    )
    _, k_raw = emb._canonicalize_and_hash("Identical text.", cache_domain="raw")
    _, k_nov = emb._canonicalize_and_hash("Identical text.", cache_domain="novel_dedup")
    assert k_raw != k_nov

    h1 = PatientHistory(notes=(PatientNote(day=-60.0, note_type="c", text=v1), PatientNote(day=-5.0, note_type="c", text=v2)))
    h1_burst = PatientHistory(notes=(PatientNote(day=-5.0, note_type="c", text=v2), PatientNote(day=-60.0, note_type="c", text=v1), PatientNote(day=-5.0, note_type="c", text=v2)))
    b1 = emb.embed_histories([h1])
    b2 = emb.embed_histories([h1_burst])
    assert b1.novel_embeds is not None and b2.novel_embeds is not None
    assert float(np.max(np.abs(b1.novel_embeds - b2.novel_embeds))) == 0.0


def test_numeric_copy_forward_multi_visit_single_visit_and_non_copy_forward_safety() -> None:
    """Cross-visit block dedup strips copied HPI numeric values from Visit 2 while keeping Visit 1
    and short non-copy-forward stable values 100% intact; single-visit long notes use r_in."""
    # 1. Multi-visit copy-forward: Visit 2 verbatim copies Visit 1's 2-sentence HPI + adds new lab
    v1_num = (
        "Prior summary documented stable baseline exam with routine follow-up. "
        "Baseline analyte measured 14.2 mg/L during prior evaluation."
    )
    v2_num = v1_num + " Today interval laboratory analyte measured 28.4 mg/L."
    stripped = strip_copy_forward_blocks_for_numeric([(-60.0, v1_num), (-7.0, v2_num)])
    assert len(stripped) == 2
    assert stripped[0] == (-60.0, v1_num)  # Visit 1 NEVER modified!
    assert "14.2" not in stripped[1][1] and "28.4" in stripped[1][1]

    # Verify parse_patient_numeric_mentions extracts exact longitudinal series (14.2 at -60, 28.4 at -7)
    h_cf = PatientHistory(notes=(PatientNote(day=-60.0, note_type="c", text=v1_num), PatientNote(day=-7.0, note_type="c", text=v2_num)))
    m_cf = parse_patient_numeric_mentions(h_cf)
    vals_by_day = {round(m.note_day, 1): [] for m in m_cf}
    for m in m_cf:
        vals_by_day[round(m.note_day, 1)].append(m.value)
    assert len(vals_by_day[-60.0]) == 1 and abs(vals_by_day[-60.0][0] - 0.00142) < 1e-7
    assert len(vals_by_day[-7.0]) == 1 and abs(vals_by_day[-7.0][0] - 0.00284) < 1e-7

    # 2. Non-copy-forward safety: short isolated stable measurement on BOTH days is NEVER stripped!
    short_stable = "Analyte measured 14.2 mg/L."
    st_keep = strip_copy_forward_blocks_for_numeric([(-60.0, short_stable), (-7.0, short_stable)])
    assert st_keep == [(-60.0, short_stable), (-7.0, short_stable)]

    # 3. Single-visit long note (>= 12 clauses): later within-note reading supersedes earlier stale reading
    filler = "; ".join(f"Administrative item number {k} verified routinely without changes" for k in range(10))
    long_single = (
        f"Routine header check; {filler}; "
        f"Serum analyte measured 14.2 mg/L; "
        f"{filler}; "
        f"Serum analyte measured 28.4 mg/L; "
        f"Routine administrative closing check"
    )
    h_single = PatientHistory(notes=(PatientNote(day=-3.0, note_type="c", text=long_single),))
    ms = parse_patient_numeric_mentions(h_single)
    # Filter to our mass-concentration mentions (mg/L -> g/L)
    conc_m = [m for m in ms if m.unit_family == "mass_conc"]
    assert len(conc_m) == 2
    assert conc_m[1].note_pos - conc_m[0].note_pos >= 0.20

    # Verify _route_and_collect_mentions picks LATE reading (28.4 mg/L -> 0.00284 g/dL), NOT 14.2 or avg 21.3!
    hists_long = []
    late_vals = []
    for i in range(16):
        early_v = 10.0 + float(i % 4) * 2.0
        late_v = 25.0 + float(i) * 1.5
        late_vals.append(late_v * 1e-4)  # mg/L -> canonical g/dL
        txt = (
            f"Routine header check; {filler}; "
            f"Serum analyte measured {early_v:.1f} mg/L; "
            f"{filler}; "
            f"Serum analyte measured {late_v:.1f} mg/L; "
            f"Routine administrative closing check"
        )
        hists_long.append(PatientHistory(notes=(PatientNote(day=-3.0, note_type="c", text=txt),)))

    def _num_enc(tpls):
        out = []
        for t in tpls:
            v = np.zeros(4, dtype=np.float64)
            v[0] = 1.0 if "analyte" in t.lower() else 0.0
            v[1] = 1.0 if "analyte" not in t.lower() else 0.0
            out.append(v)
        return out

    enc = NeuralNumericMentionEncoder(encode_fn=_num_enc, encode_fn_id="test_num_r_in", use_global_cache=False)
    study_fake = FactualStudy(
        study_id="test_num_r_in",
        outcome_type="continuous",
        modality="multimodal",
        A_ctx=np.array([i % 2 for i in range(16)], dtype=np.int64),
        Y_ctx=np.zeros(16, dtype=np.float64),
        n_q=4,
        X_manual_ctx=np.zeros((16, 1), dtype=np.float64),
        X_manual_q=np.zeros((4, 1), dtype=np.float64),
        histories_ctx=tuple(hists_long),
        histories_q=tuple(hists_long[:4]),
    )
    cache = enc.prepare_study_cache(study_fake)
    assert cache.active
    tcent = _TypedCentroidSet(
        embs=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        unit_families=["mass_conc"],
        slog_meds=np.array([np.log1p(0.003)], dtype=np.float64),
        slog_iqrs=np.array([0.5], dtype=np.float64),
    )
    agg = _route_and_collect_mentions(cache.ctx, tcent, sim_threshold=0.5)
    assert float(np.max(np.abs(agg.last_raw[:, 0] - np.array(late_vals)))) < 1e-6

    res_km = fit_transform_fold_num_km(cache.ctx, cache.query, np.arange(12), np.arange(12, 16), max_clusters=4)
    assert res_km.Z_tr.shape[1] >= 1 and np.all(np.isfinite(res_km.Z_tr)) and np.all(np.isfinite(res_km.Z_q))
    # Query-batch independence check (exact 0.0)
    res_km_q1 = fit_transform_fold_num_km(
        cache.ctx, cache.query.subset_patients(np.array([0])), np.arange(12), np.arange(12, 16), max_clusters=4
    )
    assert float(np.max(np.abs(res_km.Z_q[:1] - res_km_q1.Z_q))) == 0.0


@pytest.mark.skipif(
    not Path(DEFAULT_CLINICAL_ENCODER_PATH).exists(),
    reason="Local TinyOncBERT checkpoint not available",
)
def test_tinyoncbert_long_copy_forward_positional_pooling_separates_contradictions() -> None:
    """Real offline TinyOncBERT check on >1,200-token notes with 50/50 stale-vs-current
    contradiction and randomized trailing boilerplate footer."""
    clear_global_note_cache()
    filler = (
        "Routine interval oncology outpatient visit documentation reviewed. Vital signs are within "
        "expected clinic ranges and general physical exam is unchanged. Supportive medications and "
        "routine contact details are verified without administrative discrepancies. "
    )
    blk_prog = (
        "Restaging CT shows rapid radiographic disease progression with new enlarging hepatic "
        "metastases, worsening malignant pleural effusion, severe dyspnea, and functional decline. "
    ) * 3
    blk_resp = (
        "Restaging CT shows complete radiographic response with no evidence of disease progression, "
        "no hepatic metastases, pleural effusion absent, and preserved full functional independence. "
    ) * 3

    hists = []
    labels = []
    for i in range(16):
        z_s = (i // 2) % 2
        z_c = i % 2
        note = (
            (filler * 6)
            + (blk_prog if z_s else blk_resp)
            + (filler * (6 + (i % 3)))
            + (blk_prog if z_c else blk_resp)
            + (filler * (5 + ((i * 2) % 3)))
        )
        hists.append(PatientHistory(notes=(PatientNote(day=-5.0, note_type="clinic", text=note),)))
        labels.append(z_c)

    emb = FrozenClinicalNoteEmbedder(
        model_name_or_path="tinyoncbert",
        device="auto",
        chunk_pooling="max",
        max_length=256,
        max_chunks_per_note=20,
        chunk_overlap=24,
        enable_positional_chunk_pooling=True,
        use_copy_forward_dedup=True,
        use_global_cache=False,
    )
    bf = emb.fit_transform(hists[:12])
    bf_va = emb.transform(hists[12:])
    assert any(nm.startswith("nsem__chunk_late_") for nm in bf.feature_names["neural_semantic_svd"])
    assert any(nm.startswith("ndrift__chunk_intra_") for nm in bf.feature_names["neural_drift_svd"])
    # Check exact 0.0 query-batch independence on real TinyOncBERT
    bf_va1 = emb.transform(hists[12:13])
    assert float(np.max(np.abs(bf_va.concat()[:1] - bf_va1.concat()))) == 0.0
    clf = LogisticRegression(C=1.0, max_iter=500).fit(bf.concat(), labels[:12])
    preds = clf.predict(bf_va.concat())
    assert int(np.sum(preds == np.array(labels[12:]))) == 4, f"Expected 4/4 held-out recovery on long copy-forward notes, got {preds} vs {labels[12:]}"
