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
from pathlib import Path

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
from oci.longitudinal.option_b import (
    OPTION_A_PRESETS,
    MultimodalTabularPFN,
    OptionAFeatureConfig,
    OptionBConfig,
    StructuredTemporalEncoder,
    _ResidualEmbeddingAdapter,
    extract_option_a_features,
    load_option_b_run,
    save_option_b_checkpoint,
    train_option_b,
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
        OptionBConfig(enable_note_numeric_stream=False, enable_text_adapter=True)

    # 3. Verify deduplicated TF-IDF presets exist with expected defaults
    p192 = OPTION_A_PRESETS["sent_256_num_128_tfidf_192"]
    assert p192.sent_km_k == 256 and p192.num_km_k == 128 and p192.lex_svd_dim == 0
    assert p192.lex_tfidf_dim == 192 and p192.lex_tfidf_max_corr == pytest.approx(0.60)
    assert OPTION_A_PRESETS["sent_256_num_128_tfidf_256"].lex_tfidf_dim == 256

    # 4. Warm-starting an adapter-enabled encoder from a non-adapter 5-stream checkpoint preserves step-0 output
    backbone, tok, b_dir = _make_tiny_bert(tmp_path)
    rows = _simulate_rows_with_clinical_notes(18, seed=919)
    _, _, _, ns = encode_cohort_notes_and_numbers(
        rows, backbone, tok, "cpu", need_sent=False, need_num=False, need_note_stream=True, max_length=32
    )

    base_cfg = OptionBConfig(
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
        OPTION_A_PRESETS["sent_256_num_128_lex_64"],
        backbone_path=str(b_dir),
    ).eval()
    base_dir = tmp_path / "base_5stream_ckpt"
    save_option_b_checkpoint(base_dir / "best_checkpoint.pt", base_model, None, None, 100, {}, PriorConfig())

    ad_cfg = OptionBConfig(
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
    assert info["source_kind"] == "option_b"
    assert info["loaded_tensors"] > 30
    assert info["skipped_tensors"] == 12  # 2 residual adapters * 6 tensors each

    with torch.no_grad():
        z_base = base_model.temporal_encoder(rows, note_stream=ns)
        z_ad = ad_enc(rows, note_stream=ns)
    assert torch.allclose(z_base, z_ad, atol=1e-6)


def test_learned_gate_floor_and_z_only_aux_pass_with_chunked_checkpointing(tmp_path):
    backbone, tok, b_dir = _make_tiny_bert(tmp_path)
    rows = _simulate_rows_with_clinical_notes(24, seed=949)
    fcfg = OptionAFeatureConfig(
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
    cfg = OptionBConfig(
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
        tab_init_dir / "best_checkpoint.pt", tab_m, None, 10, {"mock": True}, PriorConfig(design_split="train")
    )

    # Clean from-scratch Stage-3 training (structured_init_dir=None!) with 2-step annealed warmup over 4 steps
    run_dir = tmp_path / "multimodal_frozen_head_smoke"
    summary = train_option_b(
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
        option_b_cfg=OptionBConfig(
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
        feature_cfg=OptionAFeatureConfig(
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
    loaded, _ = load_option_b_run(run_dir, device="cpu", prefer_best=False)
    assert loaded.option_b_cfg.freeze_tabular_head is True
    assert loaded.option_b_cfg.enable_text_adapter is True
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
    fcfg = OptionAFeatureConfig(
        sent_km_k=6,
        num_km_k=6,
        lex_svd_dim=0,
        lex_tfidf_dim=12,
        lex_tfidf_max_corr=0.60,
        use_balanced_sentences=True,
        sent_batch_size=16,
        sent_max_length=32,
    )
    Xc, Xq, names = extract_option_a_features(rows[:18], rows[18:], backbone, tok, "cpu", fcfg)
    tfidf_cols = [n for n in names if n.startswith("tfidf")]
    assert len(tfidf_cols) == 12
    assert Xc.shape[0] == 18 and Xq.shape[0] == 6

    cfg = OptionBConfig(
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
