"""Unit and end-to-end integration tests for MultimodalTabularPFN numeric channels ([MASK]-NumKM + HTR ChunkNumberSummary)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from oci.longitudinal.mmai_v23 import (
    CACHE_FORMAT_VERSION,
    MMAIv23EpisodeStore,
    evaluate_on_v23,
    prepare_v23_cache,
    rebuild_v23_cache_factors,
)
from oci.longitudinal.model import CausalStudyModel, ModelConfig
from oci.longitudinal.note_numbers import (
    CLINICAL_NUMERIC_FACTOR_NAMES,
    encode_cohort_notes_and_numbers,
    extract_sentence_number_mentions,
    fit_and_project_num_km,
    parse_clinical_numeric_factors_from_notes,
    slice_number_mention_batch,
)
from oci.longitudinal.multimodal_pfn import (
    EXPLICIT_FEATURE_PRESETS,
    ExplicitFeatureConfig,
    MultimodalPFNConfig,
    MultimodalTabularPFN,
    StructuredTemporalEncoder,
    extract_explicit_features,
    load_multimodal_pfn_run,
    save_multimodal_pfn_checkpoint,
    train_multimodal_pfn,
)
from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig
from oci.tabular_pfn.prior import PriorConfig
from oci.tabular_pfn.training import save_tabular_checkpoint
from synthetic_data.longitudinal import draw_longitudinal_dgp, sample_longitudinal_patient


def _make_tiny_bert(tmp_path: Path):
    vocab_file = tmp_path / "vocab.txt"
    tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "patient",
        "age",
        "years",
        "sex",
        "female",
        "male",
        "stage",
        "iv",
        "ii",
        "lung",
        "breast",
        "colon",
        "prostate",
        "adenocarcinoma",
        "egfr",
        "kras",
        "tp53",
        "positive",
        "negative",
        "ecog",
        "ps",
        "hgb",
        "wbc",
        "cr",
        "nlr",
        "creatinine",
        "ratio",
        "tumor",
        "mass",
        "cm",
        "mg",
        "dl",
        "g",
        "k",
        "ul",
        "bp",
        "weight",
        "kg",
        "carboplatin",
        "pembrolizumab",
        "progression",
        "stable",
        ":",
        ".",
        "/",
        "-",
        "%",
    ]
    vocab_file.write_text("\n".join(tokens) + "\n", encoding="utf-8")
    tok = BertTokenizer(vocab_file=str(vocab_file), do_lower_case=True)
    cfg = BertConfig(
        vocab_size=len(tokens),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    torch.manual_seed(31)
    backbone = BertModel(cfg).eval()
    save_dir = tmp_path / "tiny_v8_bert"
    save_dir.mkdir(parents=True, exist_ok=True)
    backbone.save_pretrained(save_dir)
    tok.save_pretrained(save_dir)
    return backbone, tok, save_dir


def _tiny_v5_config() -> TabularModelConfig:
    return TabularModelConfig(
        col_dim=32,
        study_width=32,
        study_layers=1,
        col_attn_layers=1,
        heads=4,
        bins=17,
        top_k_nuis=12,
        top_k_cate=10,
        attn_slots=6,
        ridge_grid_size=3,
        decouple_rlearner_propensity=True,
        use_v3_solver_basis=True,
        use_v4_interactions=True,
        pair_top_k=6,
    )


def _simulate_rows_with_numeric_notes(n: int, seed: int = 404):
    dgp = draw_longitudinal_dgp(seed, "mixed", schema_version=2)
    rng = np.random.default_rng(seed + 999)
    rows = [sample_longitudinal_patient(i, seed=seed + 1000, dgp=dgp) for i in range(n)]
    for i, r in enumerate(rows):
        age = int(rng.integers(45, 86))
        hgb = round(float(rng.uniform(9.5, 16.0)), 1)
        nlr = round(float(rng.uniform(1.2, 8.5)), 2)
        cr = round(float(rng.uniform(0.6, 2.4)), 2)
        # Leave NLR missing on ~30% of patients to verify genuine NaN preservation
        nlr_line = f"NLR: {nlr}\n" if (i % 3 != 0) else ""
        extra_note_1 = {
            "day_from_index": -60,
            "note_type": "consult",
            "text": f"Age: {age} years. Hgb: {hgb - 0.5:.1f} g/dL. Cr: {cr:.2f} mg/dL.\nECOG PS 1.",
        }
        extra_note_2 = {
            "day_from_index": -5,
            "note_type": "progress",
            "text": f"Age: {age} years. Hgb: {hgb:.1f} g/dL.\n{nlr_line}Tumor mass 3.2 cm.",
        }
        r["notes"] = [extra_note_1, *(r.get("notes") or []), extra_note_2]
        # Keep chronological non-decreasing day_from_index
        r["notes"].sort(key=lambda x: float(x.get("day_from_index", 0.0)))
    return rows


def test_extract_sentence_number_mentions_clinical_filters():
    # Skips ICD/TNM/gene identifiers, dates, hyphenated IDs, list bullets; keeps labs & signed values
    s1 = "2. Specimen RT-668-01 on 2024-05-21: Hgb 14.61 g/dL [Ref: 12.0-16.0], Plt 180,000, R05.9 BRCA1 T2N0"
    masked, vals = extract_sentence_number_mentions(s1)
    assert vals == pytest.approx((14.61, 12.0, 16.0, 180000.0))
    assert masked.count("[MASK]") == 4
    assert "R05.9" in masked and "BRCA1" in masked and "T2N0" in masked and "RT-668-01" in masked

    # Preserves unary negative sign without corrupting range separator or hyphenated age
    s2 = "71-year-old male with weight change -3.5 kg and 5mg dose on Jan 15, 2025."
    masked2, vals2 = extract_sentence_number_mentions(s2)
    assert vals2 == pytest.approx((71.0, -3.5, 5.0))
    assert "[MASK] mg" in masked2  # whitespace ensures clean BERT [MASK] tokenization


def test_parse_clinical_numeric_factors_and_deltas():
    notes = [
        {"text": "Age: 62 years. ECOG PS 1. Hgb: 13.5 g/dL. Cr: 0.9 mg/dL. BP: 128/78. Lung mass 4.2 cm."},
        {"text": "ECOG PS 2. Hgb: 11.2 g/dL. Cr: 1.4 mg/dL. Platelets: 180,000. NLR: 4.5. Mass 5.1 cm."},
    ]
    vec = parse_clinical_numeric_factors_from_notes(notes)
    assert len(vec) == len(CLINICAL_NUMERIC_FACTOR_NAMES)
    by_name = dict(zip(CLINICAL_NUMERIC_FACTOR_NAMES, vec.tolist()))
    assert by_name["num_ecog"] == pytest.approx(2.0)
    assert by_name["num_hgb"] == pytest.approx(11.2)
    assert by_name["num_hgb_delta"] == pytest.approx(11.2 - 13.5, abs=1e-4)
    assert by_name["num_cr"] == pytest.approx(1.4)
    assert by_name["num_cr_delta"] == pytest.approx(1.4 - 0.9, abs=1e-4)
    assert by_name["num_plt"] == pytest.approx(180.0)
    assert by_name["num_nlr"] == pytest.approx(4.5)
    assert by_name["num_bp_sys"] == pytest.approx(128.0)
    assert by_name["num_bp_dia"] == pytest.approx(78.0)
    assert by_name["num_tumor_cm_delta"] == pytest.approx(5.1 - 4.2, abs=1e-4)
    assert np.isnan(by_name["num_psa"])


def test_num_km_strict_context_only_and_nan_preservation(tmp_path):
    backbone, tok, _ = _make_tiny_bert(tmp_path)
    rows = _simulate_rows_with_numeric_notes(28, seed=505)
    ctx_rows = rows[:20]
    q_rows_a = rows[20:]
    q_rows_b = copy.deepcopy(q_rows_a)
    # Perturb query rows aggressively including extreme outlier numbers
    for r in q_rows_b:
        r["notes"] = [{"day_from_index": -1, "text": "Age: 999999 years. Hgb: 55555 g/dL. NLR: 99999."}]

    cfg = ExplicitFeatureConfig(
        sent_km_k=8,
        num_km_k=8,
        num_km_tau=0.65,
        lex_svd_dim=6,
        use_balanced_sentences=True,
        sent_batch_size=16,
        sent_max_length=32,
    )
    Xc_a, Xq_a, names_a = extract_explicit_features(ctx_rows, q_rows_a, backbone, tok, "cpu", cfg)
    Xc_b, Xq_b, names_b = extract_explicit_features(ctx_rows, q_rows_b, backbone, tok, "cpu", cfg)

    assert names_a == names_b
    assert any(n.startswith("num_km_") for n in names_a)
    # Query perturbations MUST NOT change a single entry of Xc!
    assert torch.allclose(Xc_a, Xc_b, atol=1e-6, equal_nan=True)
    # Genuine NaNs from missing patient measurements are preserved in num_km columns
    num_cols = [i for i, n in enumerate(names_a) if n.startswith("num_km_")]
    assert torch.isnan(Xc_a[:, num_cols]).any() or torch.isnan(Xq_a[:, num_cols]).any()
    # Query outlier is safely winsorized by context bounds (no inf/blowup)
    fin_qb = Xq_b[:, num_cols][torch.isfinite(Xq_b[:, num_cols])]
    assert torch.isfinite(fin_qb).all()
    if len(fin_qb) > 0:
        assert float(fin_qb.abs().max().item()) < 500.0


def test_chunk_number_summary_zero_init_and_gradient_flow(tmp_path):
    backbone, tok, _ = _make_tiny_bert(tmp_path)
    rows = _simulate_rows_with_numeric_notes(24, seed=606)

    # 1. Verify zero-init invariance of ChunkNumberSummary inside StructuredTemporalEncoder
    mm_cfg = MultimodalPFNConfig(
        learned_temporal_dim=8,
        event_width=32,
        event_layers=1,
        event_heads=4,
        temporal_chunk_size=10,
        enable_note_numeric_stream=True,
        note_hidden_dim=32,
        note_numeric_queries=4,
    )
    _, _, _, ns_a = encode_cohort_notes_and_numbers(
        rows, backbone, tok, "cpu", need_sent=False, need_num=False, need_note_stream=True, max_length=32
    )
    assert ns_a is not None and len(ns_a.mention_vals) > 0
    ns_b = copy.deepcopy(ns_a)
    ns_b.mention_vals = ns_a.mention_vals * 100.0 + 50.0

    torch.manual_seed(41)
    enc = StructuredTemporalEncoder(mm_cfg).eval()
    with torch.no_grad():
        z_a = enc(rows, note_stream=ns_a)
        z_b = enc(rows, note_stream=ns_b)
    # Because ChunkNumberSummary.output is zero-initialized, untrained output is invariant to values
    assert torch.allclose(z_a, z_b, atol=1e-6)

    # 2. Verify end-to-end gradients flow into ChunkNumberSummary in BOTH multimodal and notes-only modes
    tab_head = SparseTabularCausalPFN(_tiny_v5_config())
    feat_cfg = ExplicitFeatureConfig(
        sent_km_k=6,
        num_km_k=6,
        lex_svd_dim=4,
        use_balanced_sentences=True,
        sent_batch_size=16,
        sent_max_length=32,
    )
    model = MultimodalTabularPFN(backbone, tok, tab_head, mm_cfg, feat_cfg)
    model.train()
    assert not model.backbone.training

    ctx_rows, q_rows = rows[:18], rows[18:]
    oracle = torch.tensor([[r["true_y0"], r["true_y1"]] for r in q_rows], dtype=torch.float32)
    true_prop = torch.tensor([r["true_treatment_prob"] for r in q_rows], dtype=torch.float32)

    for notes_only in (False, True):
        model.zero_grad(set_to_none=True)
        ol, pl, sc, _ = model(ctx_rows, q_rows, notes_only=notes_only, precision="fp32")
        loss, _ = model.tabular_head.loss_components(ol, pl, sc, oracle, true_prop, true_roles=None)
        assert torch.isfinite(loss)
        loss.backward()

        assert all(p.grad is None for p in model.backbone.parameters())
        # ChunkNumberSummary.output gets non-zero finite gradients immediately on step 1!
        out_grad = model.temporal_encoder.note_number_summary.output.weight.grad
        assert out_grad is not None and torch.isfinite(out_grad).all()
        assert float(out_grad.abs().sum().item()) > 0.0
        assert model.temporal_encoder.note_proj.weight.grad is not None


def test_numeric_warm_start_from_4modality_and_run5_and_roundtrip(tmp_path):
    backbone, tok, b_dir = _make_tiny_bert(tmp_path)

    # Build and save a 4-modality MultimodalTabularPFN checkpoint (dim=6)
    s4_cfg = MultimodalPFNConfig(
        learned_temporal_dim=6,
        event_width=32,
        event_layers=1,
        event_heads=4,
        enable_note_numeric_stream=False,
    )
    s4_model = MultimodalTabularPFN(
        backbone,
        tok,
        SparseTabularCausalPFN(_tiny_v5_config()),
        s4_cfg,
        EXPLICIT_FEATURE_PRESETS["sent_256"],
        backbone_path=str(b_dir),
    )
    s4_dir = tmp_path / "s4_run"
    save_multimodal_pfn_checkpoint(s4_dir / "best_checkpoint.pt", s4_model, None, None, 100, {}, PriorConfig())

    # Warm-start 5-modality (dim=8) directly from 4-modality checkpoint!
    s5_cfg = MultimodalPFNConfig(
        learned_temporal_dim=8,
        event_width=32,
        event_layers=1,
        event_heads=4,
        enable_note_numeric_stream=True,
        note_hidden_dim=32,
        note_numeric_queries=4,
    )
    s5_enc = StructuredTemporalEncoder(s5_cfg)
    info = s5_enc.load_from_longitudinal_checkpoint(s4_dir)
    assert info["source_kind"] == "multimodal_pfn"
    assert info["loaded_tensors"] > 10
    assert torch.allclose(
        s5_enc.cross_modal.modality.weight[:4],
        s4_model.temporal_encoder.cross_modal.modality.weight,
    )

    # Also warm-start 5-modality directly from a CausalStudyModel checkpoint!
    run5 = CausalStudyModel(
        backbone,
        tok,
        ModelConfig(
            event_width=32,
            event_layers=1,
            study_width=32,
            study_layers=1,
            heads=4,
            note_slots=2,
            bins=17,
        ),
    )
    r5_dir = tmp_path / "run5"
    r5_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"step": 50, "weights": run5.state_dict()}, r5_dir / "best_checkpoint.pt")
    info_r5 = s5_enc.load_from_longitudinal_checkpoint(r5_dir)
    assert info_r5["source_kind"] == "longitudinal"
    assert torch.allclose(
        s5_enc.cross_modal.modality.weight[:4],
        run5.patient.cross_modal.modality.weight[1:],
    )

    # Save & reload 5-modality checkpoint and verify exact output match
    s5_model = MultimodalTabularPFN(
        backbone,
        tok,
        SparseTabularCausalPFN(_tiny_v5_config()),
        s5_cfg,
        ExplicitFeatureConfig(sent_km_k=4, num_km_k=4, lex_svd_dim=4, use_balanced_sentences=True, sent_max_length=32),
        backbone_path=str(b_dir),
    ).eval()
    s5_dir = tmp_path / "s5_run"
    save_multimodal_pfn_checkpoint(s5_dir / "best_checkpoint.pt", s5_model, None, None, 200, {}, PriorConfig())
    loaded, saved = load_multimodal_pfn_run(s5_dir, device="cpu", prefer_best=True)
    assert saved["step"] == 200
    assert loaded.model_cfg.enable_note_numeric_stream is True
    assert loaded.feature_cfg.num_km_k == 4

    rows = _simulate_rows_with_numeric_notes(20, seed=707)
    with torch.inference_mode():
        ol1, pl1, _, _ = s5_model(rows[:14], rows[14:], notes_only=True, precision="fp32")
        ol2, pl2, _, _ = loaded(rows[:14], rows[14:], notes_only=True, precision="fp32")
    assert torch.allclose(ol1, ol2, atol=1e-5)
    assert torch.allclose(pl1, pl2, atol=1e-5)


def test_mmai_v23_v8_cache_end_to_end_training_and_eval(tmp_path):
    _, _, b_dir = _make_tiny_bert(tmp_path)
    rng = np.random.default_rng(808)
    ckpt_dir = tmp_path / "extraction_records" / ".n5000_all_nemotron.checkpoints" / "patient_records"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    note_rows = []
    meta_rows = []
    specs = (
        [("train", f"PAT_SEEN_{i:02d}") for i in range(6)]
        + [("train", f"PAT_UNSEEN_{i:02d}") for i in range(28)]
        + [("validation", f"PAT_VAL_{i:02d}") for i in range(24)]
        + [("test", f"PAT_TEST_{i:02d}") for i in range(12)]
    )
    cutoff = 0
    for idx, (sp, pid) in enumerate(specs):
        meta_rows.append({"patient_id": pid, "split": sp})
        age = int(rng.integers(45, 84))
        hgb1 = round(float(rng.uniform(10.0, 15.5)), 1)
        hgb2 = round(float(hgb1 + rng.uniform(-2.0, 1.5)), 1)
        cr = round(float(rng.uniform(0.6, 2.5)), 2)
        ecog = int(rng.integers(0, 4))
        tumor = round(float(rng.uniform(1.0, 8.0)), 1)
        sex = "Female" if idx % 2 == 0 else "Male"
        bio = "EGFR" if idx % 2 == 0 else "KRAS"
        for n_i in range(3):
            h_cur = hgb1 if n_i == 0 else hgb2
            txt = (
                f"Age: {age} years. Sex: {sex}. Primary lung adenocarcinoma Stage IV.\n"
                f"ECOG PS {ecog}. Hgb: {h_cur:.1f} g/dL. Cr: {cr:.2f} mg/dL. Lung mass {tumor:.1f} cm.\n"
                f"{bio} positive. Carboplatin pembrolizumab."
            )
            note_rows.append(
                {
                    "patient_id": pid,
                    "split": sp,
                    "event_number": n_i + 1,
                    "event_type": "clinical_note",
                    "date": f"2025-0{n_i + 1}-10",
                    "synthetic_note": txt,
                }
            )
        if pid == "PAT_SEEN_05":
            cutoff = len(note_rows)
        ckpt_obj = {
            "patient_id": pid,
            "status": "complete",
            "chunk_count": 1,
            "next_chunk": 1,
            "state": {
                "diagnoses": [{"fields": {"primary_site": "Lung", "histology": "Adenocarcinoma", "stage_group": "Stage IV"}}],
                "biomarkers": [{"fields": {"biomarker": bio, "result": "positive", "method": "NGS"}}],
                "treatments": [{"fields": {"treatment_type": "systemic_therapy", "agents": ["carboplatin", "pembrolizumab"], "line_of_therapy": 1 + (idx % 3)}}],
                "events": [],
                "procedures": [{"fields": {"procedure_group": "biopsy"}}],
            },
        }
        (ckpt_dir / f"{pid}.json").write_text(json.dumps(ckpt_obj), encoding="utf-8")

    notes_pq = tmp_path / "notes.parquet"
    meta_pq = tmp_path / "meta.parquet"
    pq.write_table(pa.Table.from_pylist(note_rows), notes_pq, row_group_size=30)
    pq.write_table(pa.Table.from_pylist(meta_rows), meta_pq)
    t_man = tmp_path / "tiny_manifest.json"
    t_man.write_text(json.dumps({"notes_read": cutoff}), encoding="utf-8")

    cache_dir = tmp_path / "v23_v8_cache"
    manifest = prepare_v23_cache(
        output_dir=cache_dir,
        notes_parquet=notes_pq,
        meta_parquet=meta_pq,
        extraction_source=tmp_path / "extraction_records",
        backbone_path=b_dir,
        tinyoncbert_manifest=t_man,
        include_v8_numeric=True,
        max_sentences_per_patient=64,
        sent_batch_size=32,
        sent_max_length=48,
        flush_patients=16,
        device="cpu",
        num_io_threads=2,
    )
    assert manifest["format_version"] == CACHE_FORMAT_VERSION
    assert manifest["has_v8_numeric"] is True
    assert manifest["splits"]["train_unseen"]["total_numeric_mentions"] > 0
    assert manifest["splits"]["train_unseen"]["total_notes"] == 28 * 3

    # Verify rebuild-factors preserves note-parsed continuous clinical numeric factors
    rebuilt = rebuild_v23_cache_factors(
        cache_dir, extraction_source=tmp_path / "extraction_records", min_count=2, num_io_threads=2
    )
    assert "num_hgb" in rebuilt["vocab"]["factor_names"]
    val_store = MMAIv23EpisodeStore(cache_dir, split="validation")
    assert val_store.has_num_cache and val_store.has_lex_cache and val_store.has_note_stream_cache
    hgb_col = val_store.factor_names.index("num_hgb")
    assert np.isfinite(val_store.causal_factors[:, hgb_col]).mean() > 0.9

    # Sample a full v8 episode (SentKM + NumKM + LexSVD + NoteNumericStreamData)
    ep = val_store.sample_episode(
        seed=123,
        n_ctx=20,
        n_q=4,
        device="cpu",
        sent_km_k=8,
        num_km_k=8,
        lex_svd_dim=4,
        include_note_stream=True,
        notes_only_prob=1.0,
        numeric_factor_boost=1.0,
    )
    assert ep["X_ctx"].shape == (20, 8 + 8 + 4 + 16)
    assert ep["X_q"].shape == (4, 8 + 8 + 4 + 16)
    assert ep["note_stream_ctx"] is not None and ep["note_stream_ctx"].num_patients == 20
    assert ep["note_stream_q"] is not None and ep["note_stream_q"].num_patients == 4
    assert ep["meta"]["n_active_continuous"] >= 1

    # End-to-end 2-step MultimodalTabularPFN training smoke test (tabular + nemotron notes_only + v23!)
    tab_init_dir = tmp_path / "tab_init"
    tab_cfg = _tiny_v5_config()
    tab_m = SparseTabularCausalPFN(tab_cfg)
    save_tabular_checkpoint(
        tab_init_dir / "checkpoint.pt", tab_m, None, 10, {"mock": True}, PriorConfig(design_split="train")
    )
    run_dir = tmp_path / "multimodal_numeric_smoke"
    summary = train_multimodal_pfn(
        run_dir=run_dir,
        tabular_init_dir=tab_init_dir,
        backbone_path=b_dir,
        design_bank_path=None,
        v23_cache_dir=cache_dir,
        v23_prob=0.35,
        v23_eval_split="validation",
        v23_eval_studies=2,
        v23_eval_context=18,
        v23_min_context=16,
        v23_max_context=20,
        v23_query_size=6,
        v23_notes_only_prob=0.5,
        v23_numeric_factor_boost=0.8,
        model_cfg=MultimodalPFNConfig(
            learned_temporal_dim=6,
            event_width=32,
            event_layers=1,
            event_heads=4,
            enable_note_numeric_stream=True,
            note_hidden_dim=32,
            note_numeric_queries=4,
        ),
        feature_cfg=ExplicitFeatureConfig(
            sent_km_k=6,
            num_km_k=6,
            lex_svd_dim=4,
            use_balanced_sentences=True,
            sent_batch_size=16,
            sent_max_length=48,
        ),
        steps=2,
        grad_accum_steps=3,
        multimodal_prob=0.33,
        multimodal_notes_only_prob=0.5,
        select_best_checkpoint=True,
        min_context_size=16,
        context_size=20,
        query_size=6,
        tabular_min_context=16,
        tabular_max_context=20,
        tabular_query_size=6,
        tabular_min_features=12,
        tabular_max_features=20,
        save_every=2,
        eval_every=2,
        eval_studies=2,
        eval_context_size=18,
        eval_query_size=6,
        tabular_eval_studies=2,
        tabular_eval_context=18,
        tabular_eval_features=16,
        eval_step_zero=False,
        seed=42,
        precision="fp32",
        num_workers=0,
        device="cpu",
    )
    assert summary["step"] == 2
    assert (run_dir / "best_checkpoint.pt").is_file()

    # Load trained checkpoint and run full evaluate_on_v23 with NoteNumberTemporalEncoder!
    loaded_mm, _ = load_multimodal_pfn_run(run_dir, device="cpu", prefer_best=True)
    ev_res = evaluate_on_v23(
        loaded_mm,
        val_store,
        studies=2,
        context_size=18,
        query_size=6,
        sent_km_k=6,
        num_km_k=6,
        lex_svd_dim=4,
        numeric_factor_boost=0.5,
        seed=999,
    )
    assert ev_res["used_note_stream"] is True
    assert ev_res["num_km_k"] == 6
    assert ev_res["lex_svd_dim"] == 4
    assert np.isfinite(ev_res["cate_rmse"])


def test_chart_timeline_markers_are_not_numeric_measurements():
    from oci.longitudinal.note_numbers import chunk_number_mentions

    text = "[Day -12] Recent encounters:\n- Day -12: clinic\n- Day -45: biopsy\nDay 0: Hemoglobin 10.4 g/dL"
    for extract in (extract_sentence_number_mentions, chunk_number_mentions):
        masked, values = extract(text)
        assert values == (10.4,) and masked.count("[MASK]") == 1
