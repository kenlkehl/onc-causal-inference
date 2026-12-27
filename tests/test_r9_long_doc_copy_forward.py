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
        repo / "oci" / "swarm_pipeline" / "phrase_adjustment.py",
    ]
    for f in files:
        assert "np.empty(" not in f.read_text(encoding="utf-8")
    rep = audit_estimator_source([str(f) for f in files])
    assert rep.passed and rep.violations == [], f"AST violations: {rep}"

    # Legacy bare defaults stay untouched for V35_BASE / Probe 6 parity (HG9-G2-1)
    bare = FrozenClinicalNoteEmbedder()
    assert bare.max_chunks_per_note == 4
    assert bare.enable_positional_chunk_pooling is False
    assert bare.use_copy_forward_dedup is False
    bare_fv2 = MultimodalLongitudinalFeaturizerV2(note_embedder=None)
    assert bare_fv2.use_copy_forward_dedup is False
    bare_num = NeuralNumericMentionEncoder(use_global_cache=False)
    assert bare_num.use_copy_forward_dedup is False
    assert bare_num.use_paraphrase_numkm is False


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
    fv2 = MultimodalLongitudinalFeaturizerV2(note_embedder=None, use_copy_forward_dedup=True)
    st_tr = FactualStudy("ld_cf", "binary", "longitudinal_text_only", np.arange(n_tr, dtype=np.int8) % 2, np.array(y_tr, dtype=float), n_va, None, None, histories_ctx=tuple(h_tr), histories_q=tuple(h_va))
    bf2_tr, bf2_va = fv2.fit_transform_study(st_tr)
    assert bf2_tr.blocks["text_temporal"].shape[1] > 0
    clf2 = LogisticRegression(C=1.0, max_iter=500).fit(bf2_tr.blocks["text_svd"], y_tr)
    assert float(roc_auc_score(y_va, clf2.predict_proba(bf2_va.blocks["text_svd"])[:, 1])) >= 0.90

    # 4. SentenceSetSplit emits tset_late__ on single-visit long notes when pat_novel is empty
    sc = prepare_sentence_set_cache(st_tr, emb_pos, use_copy_forward_dedup=True)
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
    m_cf = parse_patient_numeric_mentions(h_cf, use_copy_forward_dedup=True)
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
    ms = parse_patient_numeric_mentions(h_single, use_copy_forward_dedup=True)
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

    enc = NeuralNumericMentionEncoder(
        encode_fn=_num_enc, encode_fn_id="test_num_r_in", use_global_cache=False, use_copy_forward_dedup=True
    )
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
    agg = _route_and_collect_mentions(cache.ctx, tcent, sim_threshold=0.5, use_copy_forward_dedup=True)
    assert float(np.max(np.abs(agg.last_raw[:, 0] - np.array(late_vals)))) < 1e-6

    res_km = fit_transform_fold_num_km(
        cache.ctx, cache.query, np.arange(12), np.arange(12, 16), max_clusters=4, use_copy_forward_dedup=True
    )
    assert res_km.Z_tr.shape[1] >= 1 and np.all(np.isfinite(res_km.Z_tr)) and np.all(np.isfinite(res_km.Z_q))
    # Query-batch independence check (exact 0.0)
    res_km_q1 = fit_transform_fold_num_km(
        cache.ctx, cache.query.subset_patients(np.array([0])), np.arange(12), np.arange(12, 16), max_clusters=4, use_copy_forward_dedup=True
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


def test_multi_note_6_to_9_cascading_copy_forward_with_trailing_neutral_notes() -> None:
    """Rev 2 multi-note longitudinal charts (#821/#822/#823): 6-9 messy notes/patient with
    3-4x cascading verbatim copy-forward (incl. pure copy-forward interim note), disjoint K_cur
    at -7d, and randomized {0, 1, 2} trailing neutral admin/nursing notes defeating notes[-1]/[-2]."""
    from oci.swarm_pipeline.phrase_adjustment import prepare_phrase_inputs

    rng = np.random.default_rng(2026)
    enc_fn = _make_bag_embed_fn(("progression", "refractory", "enlarging"), ("remission", "responding", "resolved"))

    shell_sents = [
        "Administrative intake summary confirmed demographic contact preferences and schedule.",
        "Standard clinic checklist reviewed without clerical holds or scheduling conflicts.",
        "Archival visit registry verified routine supportive logistics for outpatient care.",
        "General communication preferences and routine clinic reminders documented today.",
    ]
    interim_neutral = [
        "Routine outpatient infusion center check completed smoothly with standard observation.",
        "Scheduling desk updated upcoming appointment calendar and transportation voucher.",
        "Clinic triage call confirmed routine supply refill request processed normally.",
    ]
    footer_sents = [
        "Standard closing instructions provided regarding routine phone hours and office location.",
        "Electronic signature verified and routine after-visit handout delivered at departure.",
    ]

    hists: list[PatientHistory] = []
    y_cur: list[int] = []
    v_early_all: list[float] = []
    v_recent_all: list[float] = []
    for i in range(48):
        z_s = (i // 2) % 2
        z_c = i % 2
        n_trail = i % 3  # randomized {0, 1, 2} trailing neutral notes independent of (z_s, z_c)!
        v_e = round(10.0 + float(rng.uniform(0.0, 5.0)), 1)
        v_r = round(25.0 + float(z_c) * 15.0 + float(rng.uniform(-1.0, 1.0)), 1)
        v_early_all.append(v_e)
        v_recent_all.append(v_r)

        k_stale = (
            (
                f"Baseline assessment documented progression with refractory enlarging lesions and analyte {v_e:.1f} mg/L. "
                "Earlier evaluation noted persistent refractory progression requiring closer review."
            )
            if z_s == 1
            else (
                f"Baseline assessment documented remission with responding resolved lesions and analyte {v_e:.1f} mg/L. "
                "Earlier evaluation noted durable responding remission on prior review."
            )
        )
        # Disjoint K_cur phrasing even when z_c == z_s (PG-9 #2!)
        k_cur = (
            (
                f"Today interval restaging revealed new progression and enlarging refractory burden with analyte {v_r:.1f} mg/L. "
                "Current visit confirms active enlarging progression despite ongoing management."
            )
            if z_c == 1
            else (
                f"Today interval restaging revealed clear remission and resolved responding status with analyte {v_r:.1f} mg/L. "
                "Current visit confirms ongoing responding remission with stable interval findings."
            )
        )

        v1_txt = " ".join(shell_sents * 3) + " " + k_stale + " " + " ".join(footer_sents * 2)
        notes = [
            PatientNote(day=-150.0, note_type="clinic", text=v1_txt),
            PatientNote(day=-120.0, note_type="nursing", text=" ".join(interim_neutral) + f" Routine log entry {i}a."),
            # Pure 100% verbatim copy-forward interim note (zero new sentences!)
            PatientNote(day=-90.0, note_type="clinic", text=v1_txt),
            PatientNote(day=-60.0, note_type="clinic", text=v1_txt + f" Interim neutral note {i}b without clinical change."),
            PatientNote(day=-35.0, note_type="infusion", text=" ".join(interim_neutral) + f" Routine log entry {i}c."),
            PatientNote(
                day=-7.0,
                note_type="clinic",
                text=" ".join(shell_sents * 3) + " " + k_stale + " " + " ".join(shell_sents * 2) + " " + k_cur + " " + " ".join(footer_sents * 3),
            ),
        ]
        if n_trail >= 1:
            notes.append(PatientNote(day=-3.0, note_type="nursing", text=" ".join(interim_neutral) + f" Trailing neutral note {i}d."))
        if n_trail >= 2:
            notes.append(PatientNote(day=-1.0, note_type="admin", text=" ".join(footer_sents * 2) + f" Trailing scheduling check {i}e."))
        hists.append(PatientHistory(notes=tuple(notes)))
        y_cur.append(z_c)

    y_arr = np.asarray(y_cur, dtype=np.int64)

    # 1. Pure copy-forward interim note (-90d) MUST be omitted (never restored!) and exact numeric delta recovered
    for idx_chk in (0, 1, 2, 5):
        h0 = hists[idx_chk]
        stripped = strip_copy_forward_blocks_for_numeric([(n.day, n.text) for n in h0.notes])
        days_out = [round(d, 1) for d, _ in stripped]
        assert -90.0 not in days_out, f"Pure copy-forward interim note (-90d) should be stripped, got {days_out}"
        ms = parse_patient_numeric_mentions(h0, use_copy_forward_dedup=True)
        conc = [m for m in ms if m.unit_family == "mass_conc"]
        by_d = {round(m.note_day, 1): m.value for m in conc}
        assert set(by_d.keys()) == {-150.0, -7.0}, f"Expected exact (-150d, -7d) series, got {by_d}"
        assert abs(by_d[-150.0] - v_early_all[idx_chk] * 1e-4) < 1e-7
        assert abs(by_d[-7.0] - v_recent_all[idx_chk] * 1e-4) < 1e-7

    # 2. Neural embedder (dedup + tau_nov=30d + positional chunk pooling) recovers Z_cur cleanly despite {0,1,2} trailing neutral notes
    emb = FrozenClinicalNoteEmbedder(
        encode_fn=enc_fn,
        encode_fn_id="test_multi6_9",
        novel_svd_dim=4,
        enable_positional_chunk_pooling=True,
        use_copy_forward_dedup=True,
        use_global_cache=False,
    )
    bf_tr = emb.fit_transform(hists[:32])
    bf_va = emb.transform(hists[32:])
    clf = LogisticRegression(C=2.0, max_iter=500).fit(bf_tr.concat(), y_arr[:32])
    auc_neural = roc_auc_score(y_arr[32:], clf.predict_proba(bf_va.concat())[:, 1])
    assert auc_neural >= 0.95, f"Expected neural multi-note AUROC >= 0.95 despite trailing neutral notes, got {auc_neural:.3f}"

    # 3. Exact 0.0 HG9-LD4 invariances: note permutation + same-day & cross-day pure-copy-forward bursts + query-batch indep
    h_base = hists[2]  # has 2 trailing neutral notes (8 notes total)
    h_perm = PatientHistory(notes=tuple(reversed(h_base.notes)))
    h_burst = PatientHistory(
        notes=h_base.notes
        + (
            h_base.notes[0],  # same-day duplicate of Visit 1 (-150d)
            h_base.notes[5],  # same-day duplicate of -7d note
            PatientNote(day=-45.0, note_type="clinic", text=h_base.notes[0].text),  # cross-day pure copy-forward burst!
        )
    )
    b_base = emb.embed_histories([h_base])
    b_perm = emb.embed_histories([h_perm])
    b_burst = emb.embed_histories([h_burst])
    assert b_base.novel_embeds is not None and b_perm.novel_embeds is not None and b_burst.novel_embeds is not None
    assert float(np.max(np.abs(b_base.novel_embeds - b_perm.novel_embeds))) == 0.0
    assert float(np.max(np.abs(b_base.novel_embeds - b_burst.novel_embeds))) == 0.0
    assert b_base.chunk_late_embeds is not None and b_perm.chunk_late_embeds is not None
    assert float(np.max(np.abs(b_base.chunk_late_embeds - b_perm.chunk_late_embeds))) == 0.0
    assert float(np.max(np.abs(b_base.chunk_intra_drift_embeds - b_perm.chunk_intra_drift_embeds))) == 0.0
    # Query-batch independence (exact 0.0)
    bf_va1 = emb.transform(hists[32:33])
    assert float(np.max(np.abs(bf_va.concat()[:1] - bf_va1.concat()))) == 0.0

    # 4. Sentence-set recency weights (tau=30d) + featurizer_v2 recency-weighted M_novel + phrase_adjustment novel view
    study_m = FactualStudy(
        study_id="test_multi6_9",
        outcome_type="binary",
        modality="multimodal",
        A_ctx=np.array([i % 2 for i in range(32)], dtype=np.int64),
        Y_ctx=y_arr[:32].astype(np.float64),
        n_q=16,
        X_manual_ctx=np.zeros((32, 1), dtype=np.float64),
        X_manual_q=np.zeros((16, 1), dtype=np.float64),
        histories_ctx=tuple(hists[:32]),
        histories_q=tuple(hists[32:]),
    )
    scache = prepare_sentence_set_cache(study_m, emb, use_copy_forward_dedup=True)
    assert scache.active and scache.ctx is not None and scache.ctx.pat_novel_weights is not None
    Z_s_tr, Z_s_evs, s_names = fit_transform_sentence_set_blocks(scache.ctx, [scache.q])
    assert any(nm.startswith("tset_nov__") for nm in s_names)
    assert any(nm.startswith("tset_late__") for nm in s_names)
    clf_s = LogisticRegression(C=2.0, max_iter=500).fit(Z_s_tr, y_arr[:32])
    auc_set = roc_auc_score(y_arr[32:], clf_s.predict_proba(Z_s_evs[0])[:, 1])
    assert auc_set >= 0.95, f"Expected recency-weighted sentence-set AUROC >= 0.95, got {auc_set:.3f}"

    pi_base = prepare_phrase_inputs([h_base], None, use_copy_forward_dedup=True)
    pi_perm = prepare_phrase_inputs([h_perm], None, use_copy_forward_dedup=True)
    assert pi_base.rows[0].novel == pi_perm.rows[0].novel
    assert len(pi_base.rows[0].novel) > 0  # captures -7d K_cur even with 2 trailing neutral notes at -3d/-1d!
    assert any("enlarging" in s or "resolved" in s or "responding" in s or "progression" in s for s in pi_base.rows[0].novel)
    assert pi_base.rows[0].series == pi_perm.rows[0].series

    f2 = MultimodalLongitudinalFeaturizerV2(note_embedder=None, use_copy_forward_dedup=True)
    f2_tr = f2.fit_transform(study_m.X_manual_ctx, study_m.histories_ctx)
    f2_q = f2.transform(study_m.X_manual_q, study_m.histories_q)
    clf_f2 = LogisticRegression(C=2.0, max_iter=500).fit(f2_tr.blocks["text_temporal"], y_arr[:32])
    auc_f2 = roc_auc_score(y_arr[32:], clf_f2.predict_proba(f2_q.blocks["text_temporal"])[:, 1])
    assert auc_f2 >= 0.95, f"Expected featurizer_v2 recency-weighted M_novel AUROC >= 0.95, got {auc_f2:.3f}"


def test_paraphrase_numkm_cooccur_vmf_log_ratio_and_invariance() -> None:
    """Domain-general paraphrase NumKM (use_paraphrase_numkm=True):
    1. Sentence splitter splits cleanly after trailing dates/numbers ('... on 2024-04-17. Next ...').
    2. Same-note co-occurrence cannot_merge separates distinct same-unit concepts while
       merging mutually exclusive cross-visit paraphrases into 1 longitudinal concept.
    3. Dispersion-aware vMF 1-to-1 routing prevents tight single-template boilerplate from
       stealing novel query paraphrases, emitting positive-scale dimensionless log_ratio.
    4. Exact 0.0 query-batch independence, 0.0 validation isolation, and row-order invariance.
    """
    from oci.swarm_pipeline.neural_numeric import (
        NeuralNumericMentionEncoder,
        fit_transform_fold_num_km,
        parse_patient_numeric_mentions,
    )

    # 1. Clean sentence splitting after trailing calendar date (never merges adjacent sentences)
    h_date = PatientHistory(
        notes=(
            PatientNote(
                day=-10.0,
                note_type="clinic",
                text="Reference interval (135-145 mEq/L) printed on 2024-04-17. Standing weight measured 68.4 kg today.",
            ),
        )
    )
    parsed_d = parse_patient_numeric_mentions(h_date, use_paraphrase_numkm=True)
    assert len(parsed_d) == 1
    assert "2024-04-17" not in parsed_d[0].template and "Reference" not in parsed_d[0].template
    assert abs(parsed_d[0].value - 68400.0) < 1e-6 and parsed_d[0].unit_family == "mass"

    # 2. Synthetic anisotropic cone embeddings (simulating BERT-family anisotropy ||mean|| ~ 0.85):
    #    - 3 mutually exclusive paraphrases of a patient length measurement across 2 visits
    #    - 1 co-occurring same-unit distractor template (calibration standard) in the SAME note
    #    - Unseen query paraphrases with moderate similarity to the 3 patient paraphrases
    rng = np.random.default_rng(9102)
    dim = 48
    cone = rng.standard_normal(dim)
    cone /= np.linalg.norm(cone)
    dir_pat = rng.standard_normal(dim)
    dir_pat -= float(dir_pat @ cone) * cone
    dir_pat /= np.linalg.norm(dir_pat)
    dir_dist = rng.standard_normal(dim)
    dir_dist -= float(dir_dist @ cone) * cone + float(dir_dist @ dir_pat) * dir_pat
    dir_dist /= np.linalg.norm(dir_dist)

    def _unit_vec(v: np.ndarray) -> np.ndarray:
        return v / max(float(np.linalg.norm(v)), 1e-12)

    # Deterministic noise directions per template so all vectors live in a realistic narrow cone
    tpl_vecs: dict[str, np.ndarray] = {}
    ctx_pat_tpls = [
        "Scan sheet recorded target focus diameter [MASK] today",
        "Radiology worksheet noted dominant focus extent [MASK] now",
        "Tomography review listed primary focus span [MASK] here",
    ]
    q_pat_tpls = [
        "External imaging dossier calculated main focus width [MASK] today",
        "Community scan review estimated chief focus caliber [MASK] now",
    ]
    dist_tpl = "Calibration phantom grid marks [MASK] on quality check"

    for i, t in enumerate(ctx_pat_tpls):
        eps = rng.standard_normal(dim)
        eps -= float(eps @ cone) * cone + float(eps @ dir_pat) * dir_pat
        eps /= np.linalg.norm(eps)
        tpl_vecs[t] = _unit_vec(0.86 * cone + 0.32 * dir_pat + 0.38 * eps)
    for i, t in enumerate(q_pat_tpls):
        eps = rng.standard_normal(dim)
        eps -= float(eps @ cone) * cone + float(eps @ dir_pat) * dir_pat
        eps /= np.linalg.norm(eps)
        tpl_vecs[t] = _unit_vec(0.86 * cone + 0.30 * dir_pat + 0.35 * eps)
    # Distractor sits in same cone along orthogonal direction dir_dist
    tpl_vecs[dist_tpl] = _unit_vec(0.86 * cone + 0.48 * dir_dist)
    # Extra unrelated templates in another unit family so centering has >= 6 anchors
    extra_mass_tpls = [
        "Intake scale recorded body mass [MASK] on arrival",
        "Nursing chart logged standing weight [MASK] today",
        "Clinic triage entered patient mass [MASK] now",
    ]
    dir_mass = rng.standard_normal(dim)
    dir_mass -= float(dir_mass @ cone) * cone
    dir_mass /= np.linalg.norm(dir_mass)
    for t in extra_mass_tpls:
        eps = rng.standard_normal(dim)
        eps /= np.linalg.norm(eps)
        tpl_vecs[t] = _unit_vec(0.86 * cone + 0.35 * dir_mass + 0.30 * eps)

    def _mock_mask_encode(tpls: list[str]) -> np.ndarray:
        out = np.zeros((len(tpls), dim), dtype=np.float64)
        for ii, s in enumerate(tpls):
            out[ii] = tpl_vecs.get(s, cone)
        return out

    n_ctx, n_q = 80, 20
    log_r_true = np.zeros(n_ctx + n_q, dtype=np.float64)
    hists_all: list[PatientHistory] = []
    for i in range(n_ctx + n_q):
        v1 = float(np.exp(rng.uniform(np.log(0.4), np.log(4.0))))
        v2 = float(np.exp(rng.uniform(np.log(0.4), np.log(4.0))))
        log_r_true[i] = float(np.log(v2 / v1))
        m1 = float(rng.uniform(55.0, 95.0))
        m2 = float(rng.uniform(55.0, 95.0))
        # Alternate cm vs mm on early/recent visits to test SI unit canonicalization + log_ratio invariance!
        u1 = f"{v1:.2f} cm" if (i % 2 == 0) else f"{v1 * 10.0:.1f} mm"
        u2 = f"{v2 * 10.0:.1f} mm" if (i % 2 == 0) else f"{v2:.2f} cm"
        pool_t = ctx_pat_tpls if i < n_ctx else q_pat_tpls
        t1 = pool_t[i % len(pool_t)].replace("[MASK]", u1)
        t2 = pool_t[(i + 1) % len(pool_t)].replace("[MASK]", u2)
        tm1 = extra_mass_tpls[i % len(extra_mass_tpls)].replace("[MASK]", f"{m1:.1f} kg")
        tm2 = extra_mass_tpls[(i + 1) % len(extra_mass_tpls)].replace("[MASK]", f"{m2:.1f} kg")
        td1 = dist_tpl.replace("[MASK]", f"{float(rng.uniform(1.0, 3.0)):.2f} cm")
        td2 = dist_tpl.replace("[MASK]", f"{float(rng.uniform(1.0, 3.0)):.2f} cm")
        hists_all.append(
            PatientHistory(
                notes=(
                    PatientNote(day=-90.0, note_type="clinic", text=f"Audit date 2024-03-01. {t1}. {td1}. {tm1}."),
                    PatientNote(day=-10.0, note_type="clinic", text=f"Audit date 2024-06-01. {t2}. {td2}. {tm2}."),
                )
            )
        )

    st = FactualStudy(
        study_id="test_paraphrase_numkm",
        outcome_type="continuous",
        modality="multimodal",
        A_ctx=np.array([i % 2 for i in range(n_ctx)], dtype=np.int8),
        Y_ctx=log_r_true[:n_ctx].copy(),
        n_q=n_q,
        X_manual_ctx=np.zeros((n_ctx, 1), dtype=np.float64),
        X_manual_q=np.zeros((n_q, 1), dtype=np.float64),
        histories_ctx=tuple(hists_all[:n_ctx]),
        histories_q=tuple(hists_all[n_ctx:]),
    )
    enc = NeuralNumericMentionEncoder(
        encode_fn=_mock_mask_encode, use_global_cache=False, use_paraphrase_numkm=True
    )
    cache = enc.prepare_study_cache(st)
    assert cache.active
    tr_idx = np.arange(0, 60, dtype=np.int64)
    va_idx = np.arange(60, n_ctx, dtype=np.int64)
    res = fit_transform_fold_num_km(
        cache.ctx, cache.query, tr_idx, va_idx, use_paraphrase_numkm=True
    )
    # Must cleanly consolidate to 3 clusters (patient length, distractor length, patient mass)
    assert res.n_clusters_kept == 3, f"Expected 3 consolidated clusters, got {res.n_clusters_kept}: {res.cluster_labels}"
    lr_cols = [j for j, nm in enumerate(res.val_names) if nm.endswith("__log_ratio")]
    assert len(lr_cols) >= 2
    # Recovered query log_ratio must correlate > 0.99 with true log(v2 / v1) across unseen query paraphrases!
    best_q_r = max(abs(float(np.corrcoef(res.Z_q[:, j], log_r_true[n_ctx:])[0, 1])) for j in lr_cols)
    assert best_q_r > 0.99, f"Expected near-exact log_ratio recovery on unseen query paraphrases, got r={best_q_r:.4f}"

    # Exact 0.0 query-batch independence (singleton vs batched query)
    q_one = cache.query.subset_patients(np.array([0], dtype=np.int64))
    res_1 = fit_transform_fold_num_km(cache.ctx, q_one, tr_idx, va_idx, use_paraphrase_numkm=True)
    assert float(np.max(np.abs(res.Z_q[:1] - res_1.Z_q))) == 0.0

    # Exact 0.0 validation/query isolation (corrupting va values cannot change Z_tr or Z_q)
    st_va_mut = FactualStudy(
        study_id="test_paraphrase_numkm_mut",
        outcome_type="continuous",
        modality="multimodal",
        A_ctx=st.A_ctx,
        Y_ctx=st.Y_ctx,
        n_q=n_q,
        X_manual_ctx=st.X_manual_ctx,
        X_manual_q=st.X_manual_q,
        histories_ctx=tuple(hists_all[:60]) + tuple(PatientHistory(notes=()) for _ in range(20)),
        histories_q=st.histories_q,
    )
    cache_mut = enc.prepare_study_cache(st_va_mut)
    res_mut = fit_transform_fold_num_km(cache_mut.ctx, cache_mut.query, tr_idx, va_idx, use_paraphrase_numkm=True)
    assert float(np.max(np.abs(res.Z_tr - res_mut.Z_tr))) == 0.0
    assert float(np.max(np.abs(res.Z_q - res_mut.Z_q))) == 0.0

    # Exact row-order invariance on tr_idx permutation
    perm_tr = rng.permutation(tr_idx)
    res_p = fit_transform_fold_num_km(cache.ctx, cache.query, perm_tr, va_idx, use_paraphrase_numkm=True)
    assert float(np.max(np.abs(res.Z_q - res_p.Z_q))) < 1e-12


def test_paraphrase_numkm_wide_dynamic_range_si_and_varying_single_template() -> None:
    """Verify #891 clinical-physics refinements:
    1) Known SI unit families route 100x-1000x wide-dynamic-range tails without dropping visits.
    2) Varying single-template training concepts (non-zero std) transfer to novel query paraphrases,
       whereas constant boilerplate single-template lines remain shielded.
    """
    rng = np.random.default_rng(77)
    dim = 32

    def _unit_vec(v: np.ndarray) -> np.ndarray:
        return v / max(float(np.linalg.norm(v)), 1e-12)

    cone = _unit_vec(rng.standard_normal(dim))
    basis = []
    for _ in range(4):
        v = rng.standard_normal(dim)
        v -= float(v @ cone) * cone
        for b in basis:
            v -= float(v @ b) * b
        basis.append(_unit_vec(v))
    d_bio, d_const, d_other, d_len = basis

    # Single training template with VARYING values + novel query paraphrase (cos ~ 0.62 after centering)
    tr_bio = "Standard assay panel returned analyte concentration [MASK] today"
    q_bio = "External lab report measured target analyte level [MASK] now"
    # Single training template with CONSTANT boilerplate value + distinct query mention
    tr_const = "Protocol quality reference standard verified at [MASK] daily"
    # Unrelated unit families so centering has >= 6 anchors (activating paraphrase NumKM!)
    tr_mass_a = "Intake scale logged body mass [MASK] today"
    tr_mass_b = "Clinic triage recorded standing weight [MASK] now"
    tr_len_a = "Imaging worksheet measured baseline target span [MASK] today"
    tr_len_b = "Scan dossier noted primary lesion diameter [MASK] now"

    tpl_vecs = {
        tr_bio: _unit_vec(0.84 * cone + 0.54 * d_bio),
        q_bio: _unit_vec(0.84 * cone + 0.44 * d_bio + 0.31 * _unit_vec(rng.standard_normal(dim))),
        tr_const: _unit_vec(0.84 * cone + 0.54 * d_const),
        tr_mass_a: _unit_vec(0.84 * cone + 0.54 * d_other),
        tr_mass_b: _unit_vec(0.84 * cone + 0.48 * d_other + 0.25 * _unit_vec(rng.standard_normal(dim))),
        tr_len_a: _unit_vec(0.84 * cone + 0.54 * d_len),
        tr_len_b: _unit_vec(0.84 * cone + 0.48 * d_len + 0.25 * _unit_vec(rng.standard_normal(dim))),
    }

    def _enc(tpls: list[str]) -> np.ndarray:
        return np.stack([tpl_vecs.get(s, cone) for s in tpls], axis=0)

    n_ctx, n_q = 60, 20
    # 1000x dynamic range across training and query tails (5.0 -> 5000.0 U/L)
    v1_all = np.exp(rng.uniform(np.log(5.0), np.log(20.0), size=n_ctx + n_q))
    v2_all = np.where(
        np.arange(n_ctx + n_q) % 5 == 0,
        np.exp(rng.uniform(np.log(2000.0), np.log(5000.0), size=n_ctx + n_q)),
        np.exp(rng.uniform(np.log(5.0), np.log(25.0), size=n_ctx + n_q)),
    )
    log_r_true = np.log(v2_all / v1_all)

    hists: list[PatientHistory] = []
    for i in range(n_ctx + n_q):
        t_bio = tr_bio if i < n_ctx else q_bio
        tm = tr_mass_a if (i % 2 == 0) else tr_mass_b
        tl = tr_len_a if (i % 2 == 0) else tr_len_b
        m1, m2 = float(rng.uniform(55.0, 95.0)), float(rng.uniform(55.0, 95.0))
        l1, l2 = float(rng.uniform(1.0, 5.0)), float(rng.uniform(1.0, 5.0))
        hists.append(
            PatientHistory(
                notes=(
                    PatientNote(
                        day=-60.0,
                        note_type="clinic",
                        text=(
                            f"{t_bio.replace('[MASK]', f'{v1_all[i]:.1f} U/L')}. "
                            f"{tr_const.replace('[MASK]', '100.0 U/L')}. "
                            f"{tm.replace('[MASK]', f'{m1:.1f} kg')}. "
                            f"{tl.replace('[MASK]', f'{l1:.1f} cm')}."
                        ),
                    ),
                    PatientNote(
                        day=-5.0,
                        note_type="clinic",
                        text=(
                            f"{t_bio.replace('[MASK]', f'{v2_all[i]:.1f} U/L')}. "
                            f"{tr_const.replace('[MASK]', '100.0 U/L')}. "
                            f"{tm.replace('[MASK]', f'{m2:.1f} kg')}. "
                            f"{tl.replace('[MASK]', f'{l2:.1f} cm')}."
                        ),
                    ),
                )
            )
        )

    st = FactualStudy(
        study_id="test_wide_range_single_tpl",
        outcome_type="continuous",
        modality="multimodal",
        A_ctx=np.array([i % 2 for i in range(n_ctx)], dtype=np.int8),
        Y_ctx=log_r_true[:n_ctx].copy(),
        n_q=n_q,
        X_manual_ctx=np.zeros((n_ctx, 1), dtype=np.float64),
        X_manual_q=np.zeros((n_q, 1), dtype=np.float64),
        histories_ctx=tuple(hists[:n_ctx]),
        histories_q=tuple(hists[n_ctx:]),
    )
    enc = NeuralNumericMentionEncoder(
        encode_fn=_enc, use_global_cache=False, use_paraphrase_numkm=True
    )
    cache = enc.prepare_study_cache(st)
    tr_idx = np.arange(0, 48, dtype=np.int64)
    va_idx = np.arange(48, n_ctx, dtype=np.int64)
    res = fit_transform_fold_num_km(
        cache.ctx, cache.query, tr_idx, va_idx, use_paraphrase_numkm=True
    )
    lr_cols = [j for j, nm in enumerate(res.val_names) if nm.endswith("__log_ratio")]
    assert len(lr_cols) >= 1
    # Query patients with 1000x tails AND unseen query paraphrase must still be recovered with r > 0.99!
    best_q_r = max(abs(float(np.corrcoef(res.Z_q[:, j], log_r_true[n_ctx:])[0, 1])) for j in lr_cols)
    assert best_q_r > 0.99, f"Expected >0.99 recovery across 1000x SI tails & novel paraphrase, got {best_q_r:.4f}"
