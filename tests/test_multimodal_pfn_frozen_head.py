"""Unit and integration tests for frozen-head from-scratch multimodal CausalPFN training.

Covers:
  - Context-only correlation-deduplicated unhashed 1-2gram clinical TF-IDF (zero leakage, |r| bound)
  - Cached sparse lexical TF-IDF deduplication for MMAI v23 episodes
  - Zero-initialized residual embedding adapters & checkpoint warm-start compatibility
  - Smooth affine learned-column ARD gate floor & Z-only auxiliary in-context pass (with chunking)
  - End-to-end from-scratch training with frozen tabular PFN head + annealed warmup + v23 eval
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from oci.longitudinal.mmai_v23 import (
    MMAIv23EpisodeStore,
    evaluate_on_v23,
    prepare_v23_cache,
)
from oci.longitudinal.note_numbers import (
    encode_cohort_notes_and_numbers,
    extract_dedup_tfidf_features,
    patient_clinical_ngrams,
    project_dedup_tfidf_from_dense,
)
from oci.longitudinal.multimodal_pfn import (
    EXPLICIT_FEATURE_PRESETS,
    ExplicitFeatureConfig,
    MultimodalPFNConfig,
    MultimodalTabularPFN,
    StructuredTemporalEncoder,
    _ResidualEmbeddingAdapter,
    _build_multimodal_pfn_scheduler,
    _is_cate_gate_param,
    _set_tabular_head_trainable,
    _temporary_freeze_tabular_head,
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
        "mr",
        "ms",
        "he",
        "she",
        "stage",
        "iv",
        "lung",
        "adenocarcinoma",
        "egfr",
        "kras",
        "brain",
        "metastases",
        "prior",
        "platinum",
        "first",
        "line",
        "positive",
        "negative",
        "ecog",
        "ps",
        "hgb",
        "cr",
        "tumor",
        "mass",
        "cm",
        "mg",
        "dl",
        "g",
        "carboplatin",
        "pembrolizumab",
        ":",
        ".",
        "/",
        "-",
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
    torch.manual_seed(91)
    backbone = BertModel(cfg).eval()
    save_dir = tmp_path / "tiny_clinical_bert"
    save_dir.mkdir(parents=True, exist_ok=True)
    backbone.save_pretrained(save_dir)
    tok.save_pretrained(save_dir)
    return backbone, tok, save_dir


def _tiny_tabular_pfn_config() -> TabularModelConfig:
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


def _simulate_rows_with_clinical_notes(n: int, seed: int = 909):
    dgp = draw_longitudinal_dgp(seed, "mixed", schema_version=2)
    rng = np.random.default_rng(seed + 777)
    rows = [sample_longitudinal_patient(i, seed=seed + 1000, dgp=dgp) for i in range(n)]
    for i, r in enumerate(rows):
        age = int(rng.integers(48, 84))
        hgb = round(float(rng.uniform(9.8, 15.5)), 1)
        cr = round(float(rng.uniform(0.6, 2.2)), 2)
        is_male = (i % 2 == 0)
        has_brain = (i % 3 == 0)
        prior_plat = (i % 4 == 0)
        sex_txt = (
            "Mr Smith is a year-old male. He reports"
            if is_male
            else "Ms Jones is a year-old female. She reports"
        )
        brain_txt = (
            "MRI shows parietal brain metastases."
            if has_brain
            else "No intracranial metastases seen."
        )
        tx_txt = (
            "Received prior adjuvant platinum therapy."
            if prior_plat
            else "Initiating first-line systemic therapy."
        )
        extra_note = {
            "day_from_index": -10,
            "note_type": "consult",
            "text": (
                f"Age: {age} years. {sex_txt} ECOG PS 1. Hgb: {hgb:.1f} g/dL. "
                f"Cr: {cr:.2f} mg/dL. {brain_txt} {tx_txt}"
            ),
        }
        r["notes"] = [*(r.get("notes") or []), extra_note]
        r["notes"].sort(key=lambda x: float(x.get("day_from_index", 0.0)))
    return rows


def test_dedup_tfidf_context_only_no_leakage_and_corr_bound():
    rng = np.random.default_rng(123)
    ctx_notes = []
    for _ in range(60):
        is_male = bool(rng.random() < 0.5)
        has_brain = bool(rng.random() < 0.4)
        prior_plat = bool(rng.random() < 0.35)
        egfr_pos = bool(rng.random() < 0.3)
        # Deliberately repeat 4 perfectly collinear sex synonym tokens
        sex_s = "mr male gentleman he" if is_male else "ms female lady she"
        brain_s = "brain metastases parietal lesion" if has_brain else "no intracranial disease"
        tx_s = "prior platinum carboplatin" if prior_plat else "first-line naive"
        bio_s = "egfr exon positive" if egfr_pos else "egfr wild-type"
        ctx_notes.append([{"text": f"Patient {sex_s}. {brain_s}. {tx_s}. {bio_s}."}])

    q_notes_a = [
        [{"text": "Patient mr male gentleman he. brain metastases parietal lesion. first-line naive."}],
        [{"text": "Patient ms female lady she. no intracranial disease. prior platinum carboplatin."}],
    ]
    q_notes_b = [
        [{"text": "Completely unseen query token zzzalpha zzzbeta zzzgamma."}],
        [{"text": "Another unseen query token qqqdelta qqqepsilon."}],
    ]

    ctx_ng = [patient_clinical_ngrams(n) for n in ctx_notes]
    qa_ng = [patient_clinical_ngrams(n) for n in q_notes_a]
    qb_ng = [patient_clinical_ngrams(n) for n in q_notes_b]

    max_corr = 0.60
    Xc_a, Xq_a, names_a = extract_dedup_tfidf_features(
        ctx_ng, qa_ng, "cpu", max_cols=32, max_corr=max_corr, cand_vocab=200
    )
    Xc_b, Xq_b, names_b = extract_dedup_tfidf_features(
        ctx_ng, qb_ng, "cpu", max_cols=32, max_corr=max_corr, cand_vocab=200
    )

    assert Xc_a.shape == (60, 32)
    assert Xq_a.shape == (2, 32)
    # Strictly context-only: mutating query notes MUST NOT change X_ctx or vocabulary!
    assert names_a == names_b
    assert torch.equal(Xc_a, Xc_b)
    assert torch.isfinite(Xc_a).all() and torch.isfinite(Xq_a).all() and torch.isfinite(Xq_b).all()

    # Check pairwise correlation bound across all non-pad active columns on X_ctx
    active = [j for j, nm in enumerate(names_a) if not nm.startswith("tfidf_pad_")]
    assert len(active) >= 4
    X_act = Xc_a[:, active]
    Xc_c = X_act - X_act.mean(dim=0, keepdim=True)
    sd = Xc_c.std(dim=0, keepdim=True).clamp_min(1e-6)
    R = ((Xc_c / sd).T @ (Xc_c / sd)) / (len(X_act) - 1)
    R.fill_diagonal_(0.0)
    assert float(R.abs().max().item()) <= max_corr + 1e-4

    # Collinear sex synonyms MUST be deduplicated to at most 1 representative!
    sex_terms = {
        "tfidf:mr",
        "tfidf:male",
        "tfidf:gentleman",
        "tfidf:he",
        "tfidf:ms",
        "tfidf:female",
        "tfidf:lady",
        "tfidf:she",
    }
    kept_sex = [nm for nm in names_a if nm in sex_terms]
    assert len(kept_sex) <= 1


def test_project_dedup_tfidf_from_dense_cached_lex():
    rng = np.random.default_rng(456)
    n_ctx, n_q, p = 80, 16, 128
    base = (rng.random((n_ctx + n_q, 24)) < 0.35).astype(np.float32) * rng.uniform(
        1.0, 3.0, size=(n_ctx + n_q, 24)
    ).astype(np.float32)
    raw = np.zeros((n_ctx + n_q, p), dtype=np.float32)
    raw[:, :24] = base
    raw[:, 24:48] = base  # exact duplicates!
    raw[:, 48:96] = (rng.random((n_ctx + n_q, 48)) < 0.25).astype(np.float32)

    raw_ctx = torch.from_numpy(raw[:n_ctx])
    raw_q_a = torch.from_numpy(raw[n_ctx:])
    raw_q_b = torch.zeros_like(raw_q_a)

    out_c_a, out_q_a = project_dedup_tfidf_from_dense(raw_ctx, raw_q_a, max_cols=32, max_corr=0.60)
    out_c_b, out_q_b = project_dedup_tfidf_from_dense(raw_ctx, raw_q_b, max_cols=32, max_corr=0.60)

    assert out_c_a.shape == (n_ctx, 32)
    assert out_q_a.shape == (n_q, 32)
    assert torch.equal(out_c_a, out_c_b)
    sd = out_c_a.std(dim=0)
    active = torch.nonzero(sd > 1e-5, as_tuple=False).squeeze(-1)
    assert len(active) >= 10
    Xa = out_c_a[:, active]
    Xa = (Xa - Xa.mean(dim=0, keepdim=True)) / Xa.std(dim=0, keepdim=True)
    R = (Xa.T @ Xa) / (n_ctx - 1)
    R.fill_diagonal_(0.0)
    assert float(R.abs().max().item()) <= 0.60 + 1e-4


def test_residual_embedding_adapter_zero_init_and_warmstart_compat(tmp_path):
    # 1. Zero-initialized adapter starts as an exact bit-for-bit identity map
    adapter = _ResidualEmbeddingAdapter(dim=32, bottleneck=16)
    x = torch.randn(7, 32)
    assert torch.equal(adapter(x), x)
    assert adapter(torch.empty(0, 32)).shape == (0, 32)

    # 2. Invalid config (text adapter without note numeric stream) raises ValueError
    with pytest.raises(ValueError, match="enable_note_numeric_stream"):
        MultimodalPFNConfig(enable_note_numeric_stream=False, enable_text_adapter=True)

    # 3. Verify deduplicated TF-IDF presets exist with expected defaults
    p192 = EXPLICIT_FEATURE_PRESETS["sent_256_num_128_tfidf_192"]
    assert p192.sent_km_k == 256 and p192.num_km_k == 128 and p192.lex_svd_dim == 0
    assert p192.lex_tfidf_dim == 192 and p192.lex_tfidf_max_corr == pytest.approx(0.60)
    assert EXPLICIT_FEATURE_PRESETS["sent_256_num_128_tfidf_256"].lex_tfidf_dim == 256

    # 4. Warm-starting an adapter-enabled encoder from a non-adapter 5-modality checkpoint preserves step-0 output
    backbone, tok, b_dir = _make_tiny_bert(tmp_path)
    rows = _simulate_rows_with_clinical_notes(18, seed=919)
    _, _, _, ns = encode_cohort_notes_and_numbers(
        rows, backbone, tok, "cpu", need_sent=False, need_num=False, need_note_stream=True, max_length=32
    )

    base_cfg = MultimodalPFNConfig(
        learned_temporal_dim=8,
        event_width=32,
        event_layers=1,
        event_heads=4,
        enable_note_numeric_stream=True,
        note_hidden_dim=32,
        note_numeric_queries=4,
        enable_text_adapter=False,
    )
    base_model = MultimodalTabularPFN(
        backbone,
        tok,
        SparseTabularCausalPFN(_tiny_tabular_pfn_config()),
        base_cfg,
        EXPLICIT_FEATURE_PRESETS["sent_256_num_128_lex_64"],
        backbone_path=str(b_dir),
    ).eval()
    base_dir = tmp_path / "base_5modality_ckpt"
    save_multimodal_pfn_checkpoint(base_dir / "best_checkpoint.pt", base_model, None, None, 100, {}, PriorConfig())

    ad_cfg = MultimodalPFNConfig(
        learned_temporal_dim=8,
        event_width=32,
        event_layers=1,
        event_heads=4,
        enable_note_numeric_stream=True,
        note_hidden_dim=32,
        note_numeric_queries=4,
        enable_text_adapter=True,
        text_adapter_bottleneck=16,
        freeze_tabular_head=True,
    )
    ad_enc = StructuredTemporalEncoder(ad_cfg).eval()
    info = ad_enc.load_from_longitudinal_checkpoint(base_dir)
    assert info["source_kind"] == "multimodal_pfn"
    assert info["loaded_tensors"] > 30
    assert info["skipped_tensors"] == 12  # 2 residual adapters * 6 tensors each

    with torch.no_grad():
        z_base = base_model.temporal_encoder(rows, note_stream=ns)
        z_ad = ad_enc(rows, note_stream=ns)
    assert torch.allclose(z_base, z_ad, atol=1e-6)


def test_learned_gate_floor_and_z_only_aux_pass_with_chunked_checkpointing(tmp_path):
    backbone, tok, b_dir = _make_tiny_bert(tmp_path)
    rows = _simulate_rows_with_clinical_notes(24, seed=949)
    fcfg = ExplicitFeatureConfig(
        sent_km_k=6,
        num_km_k=6,
        lex_svd_dim=0,
        lex_tfidf_dim=12,
        lex_tfidf_max_corr=0.60,
        use_balanced_sentences=True,
        sent_batch_size=16,
        sent_max_length=32,
    )
    # Deliberately set temporal_chunk_size < n_patients to verify gradient checkpointing with aux_z!
    cfg = MultimodalPFNConfig(
        learned_temporal_dim=8,
        event_width=32,
        event_layers=1,
        event_heads=4,
        temporal_chunk_size=10,
        enable_note_numeric_stream=True,
        note_hidden_dim=32,
        note_numeric_queries=4,
        enable_text_adapter=True,
        text_adapter_bottleneck=16,
        freeze_tabular_head=True,
    )
    model = MultimodalTabularPFN(
        backbone, tok, SparseTabularCausalPFN(_tiny_tabular_pfn_config()), cfg, fcfg, backbone_path=str(b_dir)
    )
    model.train()
    assert not model.tabular_head.training

    ctx_rows, q_rows = rows[:18], rows[18:]
    oracle = torch.tensor([[r["true_y0"], r["true_y1"]] for r in q_rows], dtype=torch.float32)
    true_prop = torch.tensor([r["true_treatment_prob"] for r in q_rows], dtype=torch.float32)

    aux_out: list = []
    ol, pl, sc, mem = model(
        ctx_rows,
        q_rows,
        notes_only=False,
        precision="fp32",
        learned_gate_floor=0.25,
        aux_z_collector=aux_out,
    )
    assert len(aux_out) == 1
    ol_z, pl_z, sc_z, mem_z = aux_out[0]
    assert mem_z.n_features == 8  # strictly Z-only (p_exp == 0)!

    # Verify learned linear ARD gates respect the 0.25 floor in training mode
    p_exp = mem.n_features - 8
    l_nuis = mem.nuis_idx >= p_exp
    l_cate = mem.cate_idx >= p_exp
    assert float(mem.g_m_lin[l_nuis].min().item()) >= 0.25 - 1e-6
    assert float(mem.g_tau_lin[l_cate].min().item()) >= 0.25 - 1e-6

    # Single combined backward pass through chunked gradient-checkpointed StructuredTemporalEncoder!
    loss_main, _ = model.tabular_head.loss_components(ol, pl, sc, oracle, true_prop, true_roles=None)
    loss_aux, _ = model.tabular_head.loss_components(ol_z, pl_z, sc_z, oracle, true_prop, true_roles=None)
    total = loss_main + 0.35 * loss_aux
    assert torch.isfinite(total)
    total.backward()

    assert all(p.grad is None for p in model.tabular_head.parameters())
    assert all(p.grad is None for p in model.backbone.parameters())
    assert model.temporal_encoder.out_proj[3].weight.grad is not None
    assert float(model.temporal_encoder.note_number_summary.output.weight.grad.abs().sum().item()) > 0.0

    # In eval() mode, learned_gate_floor MUST be ignored (no training-only floor at inference!)
    model.eval()
    with torch.inference_mode():
        _, _, _, mem_eval = model(ctx_rows, q_rows, notes_only=False, precision="fp32", learned_gate_floor=0.50)
        _, _, _, mem_eval0 = model(ctx_rows, q_rows, notes_only=False, precision="fp32", learned_gate_floor=0.0)
    assert torch.allclose(mem_eval.g_m_lin, mem_eval0.g_m_lin, atol=1e-6)
    assert torch.allclose(mem_eval.g_tau_lin, mem_eval0.g_tau_lin, atol=1e-6)


def test_from_scratch_frozen_head_training_with_annealed_warmup_and_v23_eval(tmp_path):
    _, _, b_dir = _make_tiny_bert(tmp_path)
    rng = np.random.default_rng(929)
    ckpt_dir = tmp_path / "extraction_records" / ".n5000_all_nemotron.checkpoints" / "patient_records"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    note_rows = []
    meta_rows = []
    specs = (
        [("train", f"PAT_SEEN_{i:02d}") for i in range(4)]
        + [("train", f"PAT_UNSEEN_{i:02d}") for i in range(28)]
        + [("validation", f"PAT_VAL_{i:02d}") for i in range(24)]
        + [("test", f"PAT_TEST_{i:02d}") for i in range(8)]
    )
    cutoff = 0
    for idx, (sp, pid) in enumerate(specs):
        meta_rows.append({"patient_id": pid, "split": sp})
        age = int(rng.integers(45, 84))
        hgb1 = round(float(rng.uniform(10.0, 15.5)), 1)
        hgb2 = round(float(hgb1 + rng.uniform(-2.0, 1.5)), 1)
        cr = round(float(rng.uniform(0.6, 2.4)), 2)
        ecog = int(rng.integers(0, 4))
        tumor = round(float(rng.uniform(1.0, 8.0)), 1)
        sex = "Female" if idx % 2 == 0 else "Male"
        bio = "EGFR" if idx % 2 == 0 else "KRAS"
        brain = "Brain metastases present." if idx % 3 == 0 else "No brain metastases."
        for n_i in range(3):
            h_cur = hgb1 if n_i == 0 else hgb2
            txt = (
                f"Age: {age} years. Sex: {sex}. Primary lung adenocarcinoma Stage IV.\n"
                f"ECOG PS {ecog}. Hgb: {h_cur:.1f} g/dL. Cr: {cr:.2f} mg/dL. Lung mass {tumor:.1f} cm.\n"
                f"{bio} positive. {brain} Carboplatin pembrolizumab."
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
        if pid == "PAT_SEEN_03":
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

    cache_dir = tmp_path / "v23_cache"
    prepare_v23_cache(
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

    # Save frozen Stage-2 Tabular PFN head and snapshot EVERY parameter bit-for-bit
    tab_init_dir = tmp_path / "tab_pfn_init"
    torch.manual_seed(77)
    tab_m = SparseTabularCausalPFN(_tiny_tabular_pfn_config())
    init_tab_state = {k: v.detach().clone() for k, v in tab_m.state_dict().items()}
    save_tabular_checkpoint(
        tab_init_dir / "checkpoint.pt", tab_m, None, 10, {"mock": True}, PriorConfig(design_split="train")
    )

    # Clean from-scratch Stage-3 training (structured_init_dir=None!) with 2-step annealed warmup over 4 steps
    run_dir = tmp_path / "multimodal_frozen_head_smoke"
    summary = train_multimodal_pfn(
        run_dir=run_dir,
        tabular_init_dir=tab_init_dir,
        backbone_path=b_dir,
        structured_init_dir=None,
        design_bank_path=None,
        v23_cache_dir=cache_dir,
        v23_prob=0.50,
        v23_eval_split="validation",
        v23_eval_studies=2,
        v23_eval_context=18,
        v23_min_context=16,
        v23_max_context=20,
        v23_query_size=6,
        v23_notes_only_prob=0.55,
        v23_numeric_factor_boost=0.6,
        model_cfg=MultimodalPFNConfig(
            learned_temporal_dim=6,
            event_width=32,
            event_layers=1,
            event_heads=4,
            enable_note_numeric_stream=True,
            note_hidden_dim=32,
            note_numeric_queries=4,
            enable_text_adapter=True,
            text_adapter_bottleneck=16,
            freeze_tabular_head=True,
        ),
        feature_cfg=ExplicitFeatureConfig(
            sent_km_k=6,
            num_km_k=6,
            lex_svd_dim=0,
            lex_tfidf_dim=12,
            lex_tfidf_max_corr=0.60,
            use_balanced_sentences=True,
            sent_batch_size=16,
            sent_max_length=48,
        ),
        steps=4,
        grad_accum_steps=2,
        multimodal_prob=0.50,
        multimodal_notes_only_prob=0.50,
        select_best_checkpoint=True,
        min_context_size=16,
        context_size=20,
        query_size=6,
        temporal_lr=5e-3,
        tabular_lr=1e-2,  # deliberately non-zero to prove freeze_tabular_head overrides it!
        anchor_weight=1e-2,  # deliberately non-zero to prove freeze_tabular_head disables anchor!
        aux_z_loss_weight=0.35,
        learned_gate_floor=0.20,
        temporal_warmup_steps=2,
        warmup_steps=1,
        save_every=4,
        eval_every=4,
        eval_studies=2,
        eval_context_size=18,
        eval_query_size=6,
        tabular_eval_studies=2,
        tabular_eval_context=18,
        tabular_eval_features=16,
        eval_step_zero=True,
        seed=42,
        precision="fp32",
        num_workers=0,
        device="cpu",
    )
    assert summary["step"] == 4
    assert (run_dir / "checkpoint.pt").is_file()
    assert (run_dir / "best_checkpoint.pt").is_file()

    # Load final checkpoint and verify strict invariants
    loaded, _ = load_multimodal_pfn_run(run_dir, device="cpu", prefer_best=False)
    assert loaded.model_cfg.freeze_tabular_head is True
    assert loaded.model_cfg.enable_text_adapter is True
    assert loaded.feature_cfg.lex_tfidf_dim == 12
    assert all(not p.requires_grad for p in loaded.tabular_head.parameters())
    assert all(not p.requires_grad for p in loaded.backbone.parameters())
    loaded.train()
    assert not loaded.tabular_head.training
    assert not loaded.backbone.training
    assert loaded.temporal_encoder.training

    # Tabular head is strictly bit-for-bit identical to Stage-2 checkpoint!
    for k, orig_v in init_tab_state.items():
        cur_v = loaded.tabular_head.state_dict()[k]
        assert torch.equal(orig_v, cur_v), f"Frozen tabular_head tensor {k} drifted!"

    # Zero-initialized temporal modules all woke up and learned cleanly from scratch!
    assert float(loaded.temporal_encoder.note_text_adapter.fc2.weight.abs().sum().item()) > 0.0
    assert float(loaded.temporal_encoder.note_number_summary.output.weight.abs().sum().item()) > 0.0
    assert float(loaded.temporal_encoder.num_anchor_adapter.fc2.weight.abs().sum().item()) > 0.0

    # Verify metrics.jsonl annealing schedule: steps 1-2 active, steps 3-4 strictly 0.0!
    recs = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_recs = [r for r in recs if r["event"] == "train"]
    eval_recs = [r for r in recs if r["event"] == "eval"]
    assert len(train_recs) == 4 and len(eval_recs) == 2
    assert train_recs[0]["aux_z_weight"] == pytest.approx(0.35)
    assert train_recs[0]["learned_gate_floor"] == pytest.approx(0.20)
    assert train_recs[0]["aux_z_loss"] is not None and np.isfinite(train_recs[0]["aux_z_loss"])
    assert train_recs[1]["aux_z_weight"] == pytest.approx(0.175)
    assert train_recs[1]["learned_gate_floor"] == pytest.approx(0.10)
    assert train_recs[2]["aux_z_weight"] == 0.0 and train_recs[2]["learned_gate_floor"] == 0.0
    assert train_recs[2]["aux_z_loss"] is None
    assert train_recs[3]["aux_z_weight"] == 0.0 and train_recs[3]["aux_z_loss"] is None
    for tr in train_recs:
        assert tr["tabular_lr"] == 0.0
        assert tr["tab_loss"] is None
        assert tr["head_drift_rms"] == 0.0
        assert tr["v23_loss"] is not None and np.isfinite(tr["v23_loss"])
        assert tr["mm_loss"] is not None and np.isfinite(tr["mm_loss"])
    assert eval_recs[0]["tab_cate_rmse"] == eval_recs[1]["tab_cate_rmse"]

    # Verify evaluate_on_v23 with dedup TF-IDF + note stream runs cleanly on the trained model
    val_store = MMAIv23EpisodeStore(cache_dir, split="validation")
    ev_res = evaluate_on_v23(
        loaded,
        val_store,
        studies=2,
        context_size=18,
        query_size=6,
        sent_km_k=6,
        num_km_k=6,
        lex_svd_dim=0,
        lex_tfidf_dim=12,
        lex_tfidf_max_corr=0.60,
        numeric_factor_boost=0.5,
        seed=999,
    )
    assert ev_res["used_note_stream"] is True
    assert ev_res["lex_tfidf_dim"] == 12
    assert ev_res["lex_svd_dim"] == 0
    assert np.isfinite(ev_res["cate_rmse"])


def test_explicit_dedup_tfidf_extraction_and_notes_only_forward(tmp_path):
    backbone, tok, b_dir = _make_tiny_bert(tmp_path)
    rows = _simulate_rows_with_clinical_notes(24, seed=939)
    fcfg = ExplicitFeatureConfig(
        sent_km_k=6,
        num_km_k=6,
        lex_svd_dim=0,
        lex_tfidf_dim=12,
        lex_tfidf_max_corr=0.60,
        use_balanced_sentences=True,
        sent_batch_size=16,
        sent_max_length=32,
    )
    Xc, Xq, names = extract_explicit_features(rows[:18], rows[18:], backbone, tok, "cpu", fcfg)
    tfidf_cols = [n for n in names if n.startswith("tfidf")]
    assert len(tfidf_cols) == 12
    assert Xc.shape[0] == 18 and Xq.shape[0] == 6

    cfg = MultimodalPFNConfig(
        learned_temporal_dim=6,
        event_width=32,
        event_layers=1,
        event_heads=4,
        enable_note_numeric_stream=True,
        note_hidden_dim=32,
        note_numeric_queries=4,
        enable_text_adapter=True,
        text_adapter_bottleneck=16,
        freeze_tabular_head=True,
    )
    model = MultimodalTabularPFN(
        backbone, tok, SparseTabularCausalPFN(_tiny_tabular_pfn_config()), cfg, fcfg, backbone_path=str(b_dir)
    )
    model.eval()
    with torch.inference_mode():
        ol_mm, pl_mm, _, _ = model(rows[:18], rows[18:], notes_only=False, precision="fp32")
        ol_no, pl_no, _, _ = model(rows[:18], rows[18:], notes_only=True, precision="fp32")
    assert ol_mm.shape == (6, 2, 17) and pl_mm.shape == (6,)
    assert ol_no.shape == (6, 2, 17) and pl_no.shape == (6,)
    assert torch.isfinite(ol_mm).all() and torch.isfinite(ol_no).all()


def test_two_phase_scheduler_delay_warmup_and_resume():
    p_temp = torch.nn.Parameter(torch.ones(4))
    p_tab = torch.nn.Parameter(torch.ones(4))
    opt = torch.optim.AdamW(
        [{"params": [p_temp], "lr": 2e-4}, {"params": [p_tab], "lr": 2e-5}]
    )
    sched = _build_multimodal_pfn_scheduler(
        opt, steps=10, warmup_steps=2, tab_group_idx=1, tabular_freeze_steps=3
    )
    temp_lrs, tab_lrs = [], []
    for _ in range(10):
        temp_lrs.append(opt.param_groups[0]["lr"])
        tab_lrs.append(opt.param_groups[1]["lr"])
        opt.step()
        sched.step()

    # Phase 3a (steps 1..3): tabular LR strictly 0.0
    assert tab_lrs[0] == 0.0 and tab_lrs[1] == 0.0 and tab_lrs[2] == 0.0
    # Phase 3b (steps 4..5): smooth linear ramp 0.5x -> 1.0x base tabular LR
    assert tab_lrs[3] == pytest.approx(1e-5)
    assert tab_lrs[4] == pytest.approx(2e-5)
    # Cosine decay afterward: still positive on step 10, then hits 0.0 right after step 10
    assert tab_lrs[5] < tab_lrs[4] and 0.0 < tab_lrs[9] < tab_lrs[5]
    assert opt.param_groups[1]["lr"] == pytest.approx(0.0, abs=1e-12)
    # Temporal LR wakes up immediately and decays smoothly across all 10 steps
    assert temp_lrs[1] == pytest.approx(1e-4) and temp_lrs[2] == pytest.approx(2e-4)
    assert temp_lrs[9] < temp_lrs[2]

    # Verify resume from step 3 reproduces exact remaining Phase-3b LRs
    opt_r = torch.optim.AdamW(
        [{"params": [p_temp], "lr": 2e-4}, {"params": [p_tab], "lr": 2e-5}]
    )
    sched_r = _build_multimodal_pfn_scheduler(
        opt_r, steps=10, warmup_steps=2, tab_group_idx=1, tabular_freeze_steps=3
    )
    for _ in range(3):
        opt_r.step()
        sched_r.step()
    saved_sd = sched_r.state_dict()

    opt_r2 = torch.optim.AdamW(
        [{"params": [p_temp], "lr": 2e-4}, {"params": [p_tab], "lr": 2e-5}]
    )
    sched_r2 = _build_multimodal_pfn_scheduler(
        opt_r2, steps=10, warmup_steps=2, tab_group_idx=1, tabular_freeze_steps=3
    )
    sched_r2.load_state_dict(saved_sd)
    for grp, base_lr, fn in zip(opt_r2.param_groups, sched_r2.base_lrs, sched_r2.lr_lambdas):
        grp["lr"] = base_lr * fn(sched_r2.last_epoch)
    resumed_tab_lrs = []
    for _ in range(7):
        resumed_tab_lrs.append(opt_r2.param_groups[1]["lr"])
        opt_r2.step()
        sched_r2.step()
    assert resumed_tab_lrs == pytest.approx(tab_lrs[3:])


@pytest.mark.parametrize("permanent", [False, True])
def test_frozen_head_attention_follows_parent_phase(monkeypatch, permanent):
    torch.manual_seed(9011)
    head = SparseTabularCausalPFN(replace(_tiny_tabular_pfn_config(), attention_precision="fp32_eval"))
    model = MultimodalTabularPFN(
        torch.nn.Identity(), SimpleNamespace(pad_token="pad"), head,
        MultimodalPFNConfig(learned_temporal_dim=8, event_width=32, event_layers=1,
                            event_heads=4, freeze_tabular_head=permanent),
    )
    observed = []
    original = head._fp32_attention

    def observe(**kwargs):
        fp32 = original(**kwargs)
        observed.append(fp32)
        return fp32

    monkeypatch.setattr(head, "_fp32_attention", observe)
    x = torch.randn(32, 12)
    z = torch.randn(32, 8, requires_grad=True)
    t, y = torch.arange(24) % 2, (torch.arange(24) // 3) % 2

    def check(fp32):
        observed.clear()
        model.forward_tabular(x[:24], t, y, x[24:])
        assert observed and all(v == fp32 for v in observed)
        observed.clear()
        ol, pl, *_ = model._condition_and_query_hybrid(x[:24], z[:24], t, y, x[24:], z[24:])
        assert observed and all(v == fp32 for v in observed)
        if torch.is_grad_enabled():
            grad, = torch.autograd.grad(ol.square().mean() + pl.square().mean(), z)
            assert torch.isfinite(grad).all() and grad.abs().sum() > 0

    model.train()
    if not permanent:
        _set_tabular_head_trainable(model, False)
    assert not head.training
    check(False)
    if not permanent:
        _set_tabular_head_trainable(model, True)
        check(False)
        with _temporary_freeze_tabular_head(model, True):
            assert not head.training
            check(False)
        assert head.training
    with torch.inference_mode():
        check(True)
    model.eval()
    check(True)


def test_temporary_freeze_tabular_head_preserves_existing_grads_and_routes_to_temporal(tmp_path):
    backbone, tok, b_dir = _make_tiny_bert(tmp_path)
    rows = _simulate_rows_with_clinical_notes(24, seed=959)
    fcfg = ExplicitFeatureConfig(
        sent_km_k=6,
        num_km_k=6,
        lex_svd_dim=0,
        lex_tfidf_dim=12,
        lex_tfidf_max_corr=0.60,
        use_balanced_sentences=True,
        sent_batch_size=16,
        sent_max_length=32,
    )
    cfg = MultimodalPFNConfig(
        learned_temporal_dim=8,
        event_width=32,
        event_layers=1,
        event_heads=4,
        enable_note_numeric_stream=True,
        note_hidden_dim=32,
        note_numeric_queries=4,
        enable_text_adapter=True,
        text_adapter_bottleneck=16,
        freeze_tabular_head=False,
    )
    model = MultimodalTabularPFN(
        backbone, tok, SparseTabularCausalPFN(_tiny_tabular_pfn_config()), cfg, fcfg, backbone_path=str(b_dir)
    )
    model.train()
    assert model.tabular_head.training

    ctx_rows, q_rows = rows[:18], rows[18:]
    oracle = torch.tensor([[r["true_y0"], r["true_y1"]] for r in q_rows], dtype=torch.float32)
    true_prop = torch.tensor([r["true_treatment_prob"] for r in q_rows], dtype=torch.float32)

    # Micro-step 1 (clean hybrid): populates tabular_head grads
    ol1, pl1, sc1, _ = model(ctx_rows, q_rows, notes_only=False, precision="fp32")
    loss1, _ = model.tabular_head.loss_components(ol1, pl1, sc1, oracle, true_prop, true_roles=None)
    loss1.backward()
    snap_tab_grads = {
        k: (p.grad.detach().clone() if p.grad is not None else None)
        for k, p in model.tabular_head.named_parameters()
    }
    assert any(g is not None and float(g.abs().sum()) > 0.0 for g in snap_tab_grads.values())

    # Clear ONLY temporal grads so we can prove micro-step 2 routes fresh grads into temporal_encoder
    for p in model.temporal_encoder.parameters():
        p.grad = None

    # Micro-step 2 (notes_only with detached head): MUST leave tabular_head grads bit-identical!
    with _temporary_freeze_tabular_head(model, True):
        assert not model.tabular_head.training
        assert all(not p.requires_grad for p in model.tabular_head.parameters())
        ol2, pl2, sc2, _ = model(ctx_rows, q_rows, notes_only=True, precision="fp32")
        loss2, _ = model.tabular_head.loss_components(ol2, pl2, sc2, oracle, true_prop, true_roles=None)
        loss2.backward()

    # Restored state + exact zero change on tabular_head grads + non-zero grads on temporal & ChunkNumberSummary
    assert model.tabular_head.training
    assert all(p.requires_grad for p in model.tabular_head.parameters())
    for k, p in model.tabular_head.named_parameters():
        prev_g = snap_tab_grads[k]
        if prev_g is None:
            assert p.grad is None, f"Detached notes_only micro-step created grad on {k}"
        else:
            assert torch.equal(prev_g, p.grad), f"Detached notes_only micro-step mutated grad on {k}"
    assert float(model.temporal_encoder.out_proj[3].weight.grad.abs().sum().item()) > 0.0
    assert float(model.temporal_encoder.note_number_summary.output.weight.grad.abs().sum().item()) > 0.0


def test_two_phase_selective_head_training_and_notes_only_detach_end_to_end(tmp_path):
    _, _, b_dir = _make_tiny_bert(tmp_path)
    tab_init_dir = tmp_path / "tab_pfn_init"
    torch.manual_seed(83)
    tab_m = SparseTabularCausalPFN(_tiny_tabular_pfn_config())
    init_tab_state = {k: v.detach().clone() for k, v in tab_m.state_dict().items()}
    save_tabular_checkpoint(
        tab_init_dir / "checkpoint.pt", tab_m, None, 10, {"mock": True}, PriorConfig(design_split="train")
    )

    mm_cfg = MultimodalPFNConfig(
        learned_temporal_dim=6,
        event_width=32,
        event_layers=1,
        event_heads=4,
        enable_note_numeric_stream=True,
        note_hidden_dim=32,
        note_numeric_queries=4,
        enable_text_adapter=True,
        text_adapter_bottleneck=16,
        freeze_tabular_head=False,
    )
    feat_cfg = ExplicitFeatureConfig(
        sent_km_k=6,
        num_km_k=6,
        lex_svd_dim=0,
        lex_tfidf_dim=12,
        lex_tfidf_max_corr=0.60,
        use_balanced_sentences=True,
        sent_batch_size=16,
        sent_max_length=48,
    )

    # Part A: Phase 3a (steps 1..2, frozen head) -> save -> resume into Phase 3b (steps 3..5, gentle unfreeze)
    run_dir = tmp_path / "two_phase_multimodal"
    common_kwargs = dict(
        run_dir=run_dir,
        tabular_init_dir=tab_init_dir,
        backbone_path=b_dir,
        structured_init_dir=None,
        design_bank_path=None,
        model_cfg=mm_cfg,
        feature_cfg=feat_cfg,
        grad_accum_steps=2,
        multimodal_prob=0.50,
        multimodal_notes_only_prob=0.50,
        min_context_size=16,
        context_size=20,
        query_size=6,
        tabular_min_context=16,
        tabular_max_context=20,
        tabular_query_size=6,
        tabular_min_features=12,
        tabular_max_features=16,
        temporal_lr=5e-3,
        tabular_lr=2e-3,
        anchor_weight=2e-4,
        aux_z_loss_weight=0.35,
        learned_gate_floor=0.20,
        temporal_warmup_steps=2,
        tabular_freeze_steps=2,
        detach_head_on_notes_only=True,
        warmup_steps=1,
        save_every=2,
        eval_every=2,
        eval_studies=1,
        eval_context_size=18,
        eval_query_size=6,
        tabular_eval_studies=1,
        tabular_eval_context=18,
        tabular_eval_features=14,
        eval_step_zero=True,
        seed=42,
        precision="fp32",
        num_workers=0,
        device="cpu",
    )

    s1 = train_multimodal_pfn(**common_kwargs, steps=2, resume=False)
    assert s1["step"] == 2
    loaded_p1, _ = load_multimodal_pfn_run(run_dir, device="cpu", prefer_best=False)
    # After Phase 3a, tabular_head MUST be bit-for-bit identical to Stage 2 while temporal_encoder learned
    for k, orig_v in init_tab_state.items():
        assert torch.equal(orig_v, loaded_p1.tabular_head.state_dict()[k]), f"Phase 3a drifted {k}!"
    assert float(loaded_p1.temporal_encoder.note_number_summary.output.weight.abs().sum().item()) > 0.0

    # Resume across exact Phase 3a -> Phase 3b boundary (steps 3..5)
    s2 = train_multimodal_pfn(**common_kwargs, steps=5, resume=True)
    assert s2["step"] == 5
    loaded_p2, _ = load_multimodal_pfn_run(run_dir, device="cpu", prefer_best=False)
    tab_changed = any(
        not torch.equal(orig_v, loaded_p2.tabular_head.state_dict()[k])
        for k, orig_v in init_tab_state.items()
    )
    assert tab_changed, "Expected Phase 3b to gently update tabular_head on clean multimodal/tabular episodes!"

    recs = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tr = [r for r in recs if r["event"] == "train"]
    assert len(tr) == 5
    # Steps 1-2: Phase 3a frozen head, 0% tabular replay, 0 drift
    for r in tr[:2]:
        assert r["tabular_head_frozen"] is True
        assert r["tabular_lr"] == 0.0
        assert r["tab_loss"] is None
        assert r["head_drift_rms"] == 0.0
    # Steps 3-5: Phase 3b unfrozen head, tabular replay active, warmup annealed to 0
    for r in tr[2:]:
        assert r["tabular_head_frozen"] is False
        assert r["tab_loss"] is not None and np.isfinite(r["tab_loss"])
        assert r["aux_z_weight"] == 0.0 and r["learned_gate_floor"] == 0.0
    # Logged after scheduler.step(): steps 3 & 4 still > 0, post-step-5 decays cleanly to 0.0
    assert tr[2]["tabular_lr"] > 0.0 and tr[3]["tabular_lr"] > 0.0
    assert tr[4]["tabular_lr"] == pytest.approx(0.0, abs=1e-12)
    # Step 3 measures pre-step drift (0.0 right out of Phase 3a); steps 4-5 reflect Phase 3b updates (> 0.0)
    assert tr[2]["head_drift_rms"] == 0.0
    assert tr[3]["head_drift_rms"] > 0.0 and tr[4]["head_drift_rms"] > 0.0

    # Part B: Pure notes_only Phase 3b (n_tab=0, notes_only=1.0) with detach_head_on_notes_only=True
    # proves tabular_head stays bit-for-bit untouched while temporal_encoder still updates!
    run_no = tmp_path / "phase3b_pure_notes_only_detach"
    train_multimodal_pfn(
        **{
            **common_kwargs,
            "run_dir": run_no,
            "steps": 3,
            "tabular_freeze_steps": 0,
            "temporal_warmup_steps": 0,
            "aux_z_loss_weight": 0.0,
            "learned_gate_floor": 0.0,
            "multimodal_prob": 1.0,
            "multimodal_notes_only_prob": 1.0,
            "eval_step_zero": False,
            "eval_every": 0,
            "save_every": 3,
            "resume": False,
        }
    )
    loaded_no, _ = load_multimodal_pfn_run(run_no, device="cpu", prefer_best=False)
    for k, orig_v in init_tab_state.items():
        assert torch.equal(
            orig_v, loaded_no.tabular_head.state_dict()[k]
        ), f"notes_only detach leaked weight change into tabular_head.{k}!"
    assert float(loaded_no.temporal_encoder.note_number_summary.output.weight.abs().sum().item()) > 0.0
    no_recs = [
        json.loads(line)
        for line in (run_no / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["event"] == "train"
    ]
    assert all(r["n_head_detached_micros"] == 2 and r["head_drift_rms"] == 0.0 for r in no_recs)


def test_freeze_cate_gates_and_screen_learned_warmup_only_unit(tmp_path):
    backbone, tok, b_dir = _make_tiny_bert(tmp_path)
    rows = _simulate_rows_with_clinical_notes(24, seed=1019)
    tab_cfg = _tiny_tabular_pfn_config()
    fcfg = ExplicitFeatureConfig(
        sent_km_k=6,
        num_km_k=6,
        lex_svd_dim=0,
        lex_tfidf_dim=12,
        lex_tfidf_max_corr=0.60,
        use_balanced_sentences=True,
        sent_batch_size=16,
        sent_max_length=32,
    )
    mm_cfg = MultimodalPFNConfig(
        learned_temporal_dim=6,
        event_width=32,
        event_layers=1,
        event_heads=4,
        always_screen_learned_cols=False,
        enable_note_numeric_stream=True,
        note_hidden_dim=32,
        note_numeric_queries=4,
        enable_text_adapter=True,
        text_adapter_bottleneck=16,
        freeze_tabular_head=False,
        freeze_cate_gates=True,
    )
    model = MultimodalTabularPFN(
        backbone,
        tok,
        SparseTabularCausalPFN(tab_cfg),
        mm_cfg,
        fcfg,
        backbone_path=str(b_dir),
    )

    # 1. Verify CATE-gating params are locked while nuisance/role/study params stay trainable
    locked = [n for n, p in model.tabular_head.named_parameters() if not p.requires_grad]
    unlocked = [n for n, p in model.tabular_head.named_parameters() if p.requires_grad]
    assert locked and unlocked
    assert all(_is_cate_gate_param(n) for n in locked)
    assert all(not _is_cate_gate_param(n) for n in unlocked)
    assert any(n.startswith("cate_col_layers.") for n in locked)
    assert any(n.startswith("cate_gate_head.") for n in locked)
    assert any(n.startswith("cate_pair_gate_head.") for n in locked)
    assert "log_lam_tau" in locked
    assert any(n.startswith("arm_cal.") for n in locked)
    assert any(n.startswith("nuis_col_layers.") for n in unlocked)
    assert any(n.startswith("study_layers.") for n in unlocked)

    # 2. Phase-3b unfreeze helper and temporary notes_only detach MUST preserve locked CATE params
    _set_tabular_head_trainable(model, False)
    assert all(not p.requires_grad for p in model.tabular_head.parameters())
    _set_tabular_head_trainable(model, True)
    for n, p in model.tabular_head.named_parameters():
        assert p.requires_grad is (not _is_cate_gate_param(n)), f"Lock violated on {n}"
    with _temporary_freeze_tabular_head(model, True):
        assert all(not p.requires_grad for p in model.tabular_head.parameters())
    for n, p in model.tabular_head.named_parameters():
        assert p.requires_grad is (not _is_cate_gate_param(n)), f"Temp freeze broke lock on {n}"

    # 3. Verify competitive merit-based screening (default False) vs per-call warmup override (True)
    ctx_rows, q_rows = rows[:18], rows[18:]
    model.eval()
    with torch.no_grad():
        _, _, _, mem_merit = model(ctx_rows, q_rows, notes_only=False, precision="fp32")
        _, _, _, mem_force = model(
            ctx_rows,
            q_rows,
            notes_only=False,
            precision="fp32",
            always_screen_learned_cols=True,
        )
    assert len(mem_merit.nuis_idx) == tab_cfg.top_k_nuis
    assert len(mem_merit.cate_idx) == tab_cfg.top_k_cate
    assert len(mem_force.nuis_idx) == tab_cfg.top_k_nuis + 6
    assert len(mem_force.cate_idx) == tab_cfg.top_k_cate + 6

    # 4. Backward-compatibility: legacy MultimodalPFNConfig dict lacking freeze_cate_gates defaults False
    legacy_dict = {
        "learned_temporal_dim": 32,
        "event_width": 128,
        "event_layers": 2,
        "event_heads": 4,
        "always_screen_learned_cols": True,
        "enable_note_numeric_stream": True,
        "enable_text_adapter": True,
        "freeze_tabular_head": False,
    }
    restored = MultimodalPFNConfig(**legacy_dict)
    assert restored.freeze_cate_gates is False


def test_freeze_cate_gates_and_warmup_only_screening_end_to_end(tmp_path):
    _, _, b_dir = _make_tiny_bert(tmp_path)
    tab_init_dir = tmp_path / "tab_pfn_init"
    torch.manual_seed(97)
    tab_m = SparseTabularCausalPFN(_tiny_tabular_pfn_config())
    init_tab_state = {k: v.detach().clone() for k, v in tab_m.state_dict().items()}
    save_tabular_checkpoint(
        tab_init_dir / "checkpoint.pt", tab_m, None, 10, {"mock": True}, PriorConfig(design_split="train")
    )

    mm_cfg = MultimodalPFNConfig(
        learned_temporal_dim=6,
        event_width=32,
        event_layers=1,
        event_heads=4,
        always_screen_learned_cols=True,  # train_multimodal_pfn must flip to False when warmup-only is set
        enable_note_numeric_stream=True,
        note_hidden_dim=32,
        note_numeric_queries=4,
        enable_text_adapter=True,
        text_adapter_bottleneck=16,
        freeze_tabular_head=False,
        freeze_cate_gates=True,
    )
    feat_cfg = ExplicitFeatureConfig(
        sent_km_k=6,
        num_km_k=6,
        lex_svd_dim=0,
        lex_tfidf_dim=12,
        lex_tfidf_max_corr=0.60,
        use_balanced_sentences=True,
        sent_batch_size=16,
        sent_max_length=48,
    )

    run_dir = tmp_path / "multimodal_cate_locked"
    common_kwargs = dict(
        run_dir=run_dir,
        tabular_init_dir=tab_init_dir,
        backbone_path=b_dir,
        structured_init_dir=None,
        design_bank_path=None,
        model_cfg=mm_cfg,
        feature_cfg=feat_cfg,
        grad_accum_steps=2,
        multimodal_prob=0.50,
        multimodal_notes_only_prob=0.50,
        min_context_size=16,
        context_size=20,
        query_size=6,
        tabular_min_context=16,
        tabular_max_context=20,
        tabular_query_size=6,
        tabular_min_features=12,
        tabular_max_features=16,
        temporal_lr=5e-3,
        tabular_lr=2e-3,
        anchor_weight=2e-4,
        aux_z_loss_weight=0.35,
        learned_gate_floor=0.20,
        temporal_warmup_steps=2,
        screen_learned_during_warmup_only=True,
        tabular_freeze_steps=2,
        detach_head_on_notes_only=True,
        warmup_steps=1,
        save_every=2,
        eval_every=2,
        eval_studies=1,
        eval_context_size=18,
        eval_query_size=6,
        tabular_eval_studies=1,
        tabular_eval_context=18,
        tabular_eval_features=14,
        eval_step_zero=True,
        seed=42,
        precision="fp32",
        num_workers=0,
        device="cpu",
    )

    # Phase 3a (steps 1..2) -> save -> resume into Phase 3b (steps 3..5)
    s1 = train_multimodal_pfn(**common_kwargs, steps=2, resume=False)
    assert s1["step"] == 2
    s2 = train_multimodal_pfn(**common_kwargs, steps=5, resume=True)
    assert s2["step"] == 5

    loaded, saved = load_multimodal_pfn_run(run_dir, device="cpu", prefer_best=False)
    assert loaded.model_cfg.freeze_cate_gates is True
    assert loaded.model_cfg.always_screen_learned_cols is False
    assert saved["settings"]["freeze_cate_gates"] is True
    assert saved["settings"]["screen_learned_during_warmup_only"] is True

    # Locked CATE-gating params MUST be bit-for-bit untouched across all 5 steps; non-locked params MUST update!
    cur_state = loaded.tabular_head.state_dict()
    non_cate_changed = False
    for k, orig_v in init_tab_state.items():
        if _is_cate_gate_param(k):
            assert torch.equal(orig_v, cur_state[k]), f"Locked CATE-gate param {k} drifted!"
        elif not torch.equal(orig_v, cur_state[k]):
            non_cate_changed = True
    assert non_cate_changed, "Expected non-CATE tabular_head parameters to co-adapt in Phase 3b!"
    assert float(loaded.temporal_encoder.note_number_summary.output.weight.abs().sum().item()) > 0.0

    tr = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["event"] == "train"
    ]
    assert len(tr) == 5
    assert [r["screen_learned_active"] for r in tr] == [True, True, False, False, False]
    assert all(r["freeze_cate_gates"] is True for r in tr)
