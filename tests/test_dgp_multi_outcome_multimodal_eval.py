"""Comprehensive tests for multi-outcome (binary, continuous, Cox survival), pre-structured
tabular-in-multimodal fusion, and user-designated role hints across ALL training and evaluation
synthetic DGPs and scoring/baseline harnesses."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import causal_programs as cp
from heldout_bench import registry
from heldout_bench.contexts import CONTEXTS
from heldout_bench.export import (
    ExportError,
    arm_paths,
    build_blinded_role_hints,
    build_prestructured_tabular,
    derive_partial_modality_corpora,
    finalize_arm,
    generate_corpus,
    verify_arm,
)
from heldout_bench.mechanisms import Draw, build_draw
from heldout_bench.modalities import sample_longitudinal
from heldout_bench.program_draws import add_program_draws
from heldout_bench.schema import (
    EXPORT_SCHEMA,
    EXPORT_SCHEMA_V2,
    FORBIDDEN_INPUT_PREFIXES,
    LABEL_COLUMNS,
    SURVIVAL_LABEL_COLUMNS,
    TABULAR_SIDECAR_FILE,
)
from heldout_bench.transport import FakeChatClient, echo_note
from oci.evaluation.cate_baselines import (
    AIPWConstant,
    ArmMean,
    CausalForest,
    DRLearner,
    RLearner,
    TLearner,
    predict_cohort,
)
from oci.evaluation.cate_metrics import (
    CohortPrediction,
    CohortTruth,
    aggregate_pooled_skill,
    cohort_metrics,
    score_cohorts,
    summarize,
    summarize_by_outcome_type,
)
from oci.evaluation.documentation_shift import documentation_view
from oci.evaluation.heldout_data import (
    CohortInputs,
    CohortSpec,
    HeldoutDataError,
    HeldoutInputReader,
    load_truths,
)
from oci.evaluation.sealed_featurizers import TextStreamFeaturizer
from oci.evaluation.sealed_report import summarize_run
from oci.longitudinal import multimodal_pfn as mm
from oci.longitudinal import rich_cache as rc
from oci.longitudinal.mmai_v23 import (
    MMAIv23EpisodeStore,
    evaluate_on_v23,
)
from oci.rounds.tabular import (
    TabularCohortReader,
    TabularPFNRawMethod,
    generate_tabular,
    load_tabular_truths,
)
from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig
from oci.tabular_pfn.outcomes import RoleHintSpec, parse_role_hints_json
from oci.tabular_pfn.prior import PriorConfig
from oci.tabular_pfn.program_prior import (
    load_library,
    sample_library_program,
    sample_small_p_monitor_study,
)
from oci.tabular_pfn.training import evaluate_tabular, save_tabular_checkpoint
from synthetic_data.longitudinal import sample_informative_presence_episode
from synthetic_data.study_designs import DEFAULT_BANK, load_bank

REPO = Path(__file__).resolve().parents[1]
MULTI_GRAMMAR_PATH = REPO / "causal_programs" / "examples" / "multi_outcome_grammar.json"
ROUND01_LIB_PATH = REPO / "benchmarks" / "prior_rounds" / "library" / "round_01.json"


def _tiny_tabular_model(*, multi_outcome: bool = True, role_hints: bool = True, rmst: bool = False) -> SparseTabularCausalPFN:
    cfg = TabularModelConfig(
        col_dim=32,
        study_width=32,
        heads=2,
        col_attn_layers=1,
        study_layers=1,
        top_k_nuis=12,
        top_k_cate=8,
        attn_slots=8,
        bins=15,
        use_v3_solver_basis=True,
        use_v4_interactions=True,
        use_v5_epistasis=False,
        small_p_fixes=True,
        enable_multi_outcome=multi_outcome,
        enable_rmst=rmst,
        enable_role_hints=role_hints,
        cate_loss_weight=0.85,
        ard_cate_loss_weight=0.35,
    )
    torch.manual_seed(0)
    return SparseTabularCausalPFN(cfg).eval()


def _make_tiny_bert(root: Path) -> Path:
    from transformers import BertConfig, BertModel, BertTokenizer

    out = root / "tiny_bert"
    out.mkdir(parents=True, exist_ok=True)
    tokens = (
        ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        + list("abcdefghijklmnopqrstuvwxyz0123456789.,:;/-()%")
        + [
            "patient", "the", "and", "of", "with", "for", "pain", "ct", "mass", "liver",
            "telephone", "note", "plan", "ecog", "stage", "albumin", "creatinine",
            "##s", "##ed", "##ing", "##a", "##e", "##i", "##o", "##n", "##t", "##r", "##l", "##y",
        ]
    )
    (out / "vocab.txt").write_text("\n".join(tokens) + "\n", encoding="utf-8")
    tok = BertTokenizer(vocab_file=str(out / "vocab.txt"), do_lower_case=True)
    cfg = BertConfig(
        vocab_size=len(tokens),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=160,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    torch.manual_seed(11)
    BertModel(cfg).eval().save_pretrained(out)
    tok.save_pretrained(out)
    return out


# ---------------------------------------------------------------------------
# 1. Native Multi-Outcome Grammar
# ---------------------------------------------------------------------------


def test_multi_outcome_grammar_samples_scores_and_simulates_all_three_outcomes():
    grammar = cp.Grammar.from_json(MULTI_GRAMMAR_PATH)
    rng = np.random.default_rng(2026)
    seen_types: set[str] = set()
    for i in range(45):
        prog = cp.sample_program(grammar, rng)
        dl = cp.description_length(prog, grammar)
        assert np.isfinite(dl.bits) and dl.bits > 0.0
        otype = cp.schema.link_outcome_type(prog["link"])
        seen_types.add(otype)
        if i < 18:
            sim = cp.simulate(prog, 96, np.random.default_rng(100 + i))
            assert sim["meta"].get("outcome_type", "binary") == otype
            assert np.all(np.isfinite(sim["true_y0"]))
            assert np.all(np.isfinite(sim["true_y1"]))
            assert np.all(np.isfinite(sim["true_ite"]))
            assert np.all(np.isfinite(sim["y"]))
            if otype == "binary":
                assert set(np.unique(sim["y"])).issubset({0.0, 1.0})
            elif otype == "survival":
                assert np.all(sim["y"] > 0.0)
                assert "event" in sim and set(np.unique(sim["event"])).issubset({0.0, 1.0})
    assert seen_types == {"binary", "continuous", "survival"}


# ---------------------------------------------------------------------------
# 2. Tabular Training, Small-P Monitor, Evaluate & Prior-Round Tabular Eval
# ---------------------------------------------------------------------------


def test_small_p_monitor_and_evaluate_tabular_multi_outcome_with_hints():
    lib = load_library(str(ROUND01_LIB_PATH))
    prior_bin = PriorConfig(library_path=str(ROUND01_LIB_PATH))
    st_default = sample_small_p_monitor_study(17, 120, library=lib)
    st_bin = sample_small_p_monitor_study(17, 120, library=lib, prior=prior_bin)
    assert st_default["meta"].get("outcome_type", "binary") == "binary"
    np.testing.assert_allclose(st_default["y"], st_bin["y"])
    np.testing.assert_allclose(st_default["true_ite"], st_bin["true_ite"])

    prior_mo = PriorConfig(
        library_path=str(ROUND01_LIB_PATH),
        continuous_outcome_prob=0.35,
        survival_outcome_prob=0.35,
        role_hint_prob=1.0,
    )
    seen = {
        sample_small_p_monitor_study(s, 120, library=lib, prior=prior_mo)["meta"].get("outcome_type", "binary")
        for s in range(1, 25)
    }
    assert seen == {"binary", "continuous", "survival"}

    model = _tiny_tabular_model()
    ev = evaluate_tabular(
        model,
        studies=6,
        context_size=64,
        query_size=24,
        num_features=20,
        prior=prior_mo,
        compute_baselines=False,
    )
    assert "norm_cate_rmse" in ev and np.isfinite(ev["norm_cate_rmse"])
    assert "by_outcome_type" in ev and len(ev["by_outcome_type"]) >= 2
    assert "hinted_norm_cate_rmse" in ev and np.isfinite(ev["hinted_norm_cate_rmse"])
    assert "unhinted_matched_norm_cate_rmse" in ev and np.isfinite(ev["unhinted_matched_norm_cate_rmse"])


def test_rounds_tabular_multi_outcome_and_role_hints_roundtrip(tmp_path):
    grammar = cp.Grammar.from_json(MULTI_GRAMMAR_PATH)
    rng = np.random.default_rng(77)
    specs_by_ot: dict[str, dict] = {}
    for _ in range(100):
        p = cp.sample_program(grammar, rng)
        ot = cp.schema.link_outcome_type(p["link"])
        if ot not in specs_by_ot and p["targets"].get("regime") != "null":
            specs_by_ot[ot] = p
        if len(specs_by_ot) == 3:
            break
    assert set(specs_by_ot) == {"binary", "continuous", "survival"}

    accepted = []
    for ot in ("binary", "continuous", "survival"):
        prog = specs_by_ot[ot]
        accepted.append({
            "spec_sha256": cp.program_sha256(prog),
            "spec": prog,
            "tag": f"test_{ot}",
            "dl_bucket": "simple",
            "p": len(prog["columns"]),
            "p_bucket": "small",
            "plugins": [],
        })

    in_dir = tmp_path / "tab_in"
    or_dir = tmp_path / "tab_or"
    summary = generate_tabular(
        accepted,
        input_dir=in_dir,
        oracle_dir=or_dir,
        entropy="test-entropy-99",
        round_number=99,
        split="val",
        draws=1,
        settings={"context_pool": 120, "query_rows": 32, "min_arm_rows": 4, "n_ctx_grid": [80]},
        sealed=False,
        include_role_hints=True,
    )
    assert summary["cohorts"] == 3

    reader = TabularCohortReader(in_dir)
    specs = reader.cohorts()
    assert {s.outcome_type for s in specs} == {"binary", "continuous", "survival"}

    # Save a tiny tabular model checkpoint to exercise TabularPFNRawMethod end-to-end
    model_dir = tmp_path / "tab_run"
    model_dir.mkdir()
    model = _tiny_tabular_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    save_tabular_checkpoint(model_dir / "checkpoint.pt", model, opt, 1, {},
                            PriorConfig(continuous_outcome_prob=.25, survival_outcome_prob=.25))
    method = TabularPFNRawMethod("pfn_raw", str(model_dir), crossfit_folds=2, device="cpu", deterministic=False)

    preds = []
    for sp in specs:
        inp = reader.inputs(sp)
        if sp.outcome_type == "survival":
            assert inp.event_ctx is not None
            assert np.all(inp.y_ctx > 0.0)
        assert inp.role_hints is not None and inp.role_hints.shape == (inp.X_ctx.shape[1], 2)
        p_list = method.predict(inp)
        assert len(p_list) == 1
        assert np.all(np.isfinite(p_list[0].cate))
        preds.extend(p_list)

    reader.freeze()
    bundle = load_tabular_truths(
        or_dir,
        specs,
        frozen_digest="abc",
        verified_digest="abc",
        reader=reader,
    )
    assert {bundle.truths[s.cohort_id].outcome_type for s in specs} == {"binary", "continuous", "survival"}
    records = score_cohorts(preds, bundle.truths)
    by_ot = summarize_by_outcome_type(records, n_boot=50)
    assert set(by_ot) == {"binary", "continuous", "survival"}


# ---------------------------------------------------------------------------
# 3. Stream A (MMAI v23): Multi-outcome, masks, role hints & evaluator
# ---------------------------------------------------------------------------


def _make_tiny_v23_store(root: Path, n: int = 80, hidden: int = 16) -> MMAIv23EpisodeStore:
    rng = np.random.default_rng(42)
    split_dir = root / "validation"
    split_dir.mkdir(parents=True, exist_ok=True)
    cancer_group = np.array([i % 2 for i in range(n)], dtype=np.int32)
    # 12 structured factors (some NaN missingness)
    factors = rng.normal(size=(n, 12)).astype(np.float32)
    factors[rng.random(factors.shape) < 0.08] = np.nan
    factor_names = [f"f_{i}" for i in range(12)]
    factor_is_binary = [False] * 12

    # 3 sentence embeddings per patient
    sent_embs = rng.normal(size=(3 * n, hidden)).astype(np.float32)
    sent_embs /= np.linalg.norm(sent_embs, axis=1, keepdims=True)
    sent_offsets = np.arange(0, 3 * n + 1, 3, dtype=np.int64)
    timeline_meta = rng.normal(size=(n, 16)).astype(np.float32)
    patient_ids = [f"PAT_{i:04d}" for i in range(n)]

    np.save(split_dir / "cancer_group.int32.npy", cancer_group)
    np.save(split_dir / "causal_factors.fp32.npy", factors)
    np.save(split_dir / "sent_embs.fp16.npy", sent_embs.astype(np.float16))
    np.save(split_dir / "sent_offsets.int64.npy", sent_offsets)
    np.save(split_dir / "timeline_meta.fp32.npy", timeline_meta)
    (split_dir / "patient_ids.json").write_text(json.dumps(patient_ids), encoding="utf-8")
    manifest = {
        "schema_version": 2,
        "hidden_size": hidden,
        "vocab": {
            "factor_names": factor_names,
            "factor_is_binary": factor_is_binary,
        },
        "note_chunk_tokens": 0,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return MMAIv23EpisodeStore(root, split="validation")


@pytest.mark.parametrize("rmst", [False, True])
def test_stream_a_v23_multi_outcome_hints_and_evaluator(tmp_path, rmst):
    store = _make_tiny_v23_store(tmp_path / "v23")
    prior = PriorConfig(
        continuous_outcome_prob=0.35,
        survival_outcome_prob=0.35,
        survival_estimand="rmst" if rmst else "log_hr",
        role_hint_prob=1.0,
    )
    seen = set()
    saw_hints = False
    for s in range(1, 20):
        ep = store.sample_episode(
            s, 48, 16, torch.device("cpu"),
            sent_km_k=8,
            notes_only_prob=0.0,
            prior=prior,
        )
        seen.add(ep["meta"]["outcome_type"])
        if ep["meta"]["outcome_type"] == "rmst":
            assert ep["meta"]["ite_sd_days"] >= 0.
            assert ep["meta"]["rmst"]["horizon_days"] == ep["meta"]["horizon_days"]
        assert ep["M_ctx"].shape == ep["X_ctx"].shape
        assert ep["M_q"].shape == ep["X_q"].shape
        if ep["role_hints"] is not None:
            saw_hints = True
            assert ep["role_hints"].shape == (ep["X_ctx"].shape[1], 2)
    assert seen == {"binary", "continuous", "rmst" if rmst else "survival"}
    assert saw_hints

    model = _tiny_tabular_model(rmst=rmst)
    ev = evaluate_on_v23(
        model,
        store,
        studies=9,
        context_size=48,
        query_size=16,
        sent_km_k=8,
        notes_only_prob=0.2,
        prior=prior,
        seed=5,
    )
    assert "norm_cate_rmse" in ev and np.isfinite(ev["norm_cate_rmse"])
    assert "by_outcome_type" in ev and len(ev["by_outcome_type"]) >= 2
    assert np.isfinite(ev["norm_zero_cate_rmse"])
    if rmst:
        assert np.isfinite(ev["by_outcome_type"]["rmst"]["cate_rmse_days"])


# ---------------------------------------------------------------------------
# 4. Stream B (Longitudinal) + MultimodalTabularPFN + Preset
# ---------------------------------------------------------------------------


def test_stream_b_extra_tabular_hints_native_library_and_multimodal_forward(tmp_path):
    bank = load_bank(DEFAULT_BANK)
    design = bank["designs"][0]

    # Bit-exact default when include_extra_tabular=False
    rows0, prov0 = sample_informative_presence_episode(design, 11, 1, 24, held_out=False)
    assert "extra_tabular" not in prov0
    assert "extra_tabular_role_hints" not in prov0

    # Opt-in pre-structured tabular + role hints
    rows1, prov1 = sample_informative_presence_episode(
        design, 11, 1, 24, held_out=False, include_extra_tabular=True, role_hint_prob=1.0
    )
    assert len(rows1) == len(rows0) == 24
    assert [r["outcome_indicator"] for r in rows1] == [r["outcome_indicator"] for r in rows0]
    assert prov1["extra_tabular"].shape[0] == 24
    assert prov1["extra_tabular_M"].shape == prov1["extra_tabular"].shape
    assert prov1["extra_tabular_roles"].shape == (prov1["extra_tabular"].shape[1],)
    if prov1.get("extra_tabular_role_hints") is not None:
        assert prov1["extra_tabular_role_hints"].shape == (prov1["extra_tabular"].shape[1], 2)

    # Native continuous and survival library programs preserve float y and event_indicator
    grammar = cp.Grammar.from_json(MULTI_GRAMMAR_PATH)
    for target_ot in ("continuous", "survival"):
        rng = np.random.default_rng(300 if target_ot == "continuous" else 400)
        found = None
        for _ in range(100):
            cand = cp.sample_program(grammar, rng)
            if cp.schema.link_outcome_type(cand["link"]) == target_ot:
                found = cand
                break
        assert found is not None
        rows_lib, prov_lib = sample_informative_presence_episode(
            design, 21, 2, 40, library=lambda _r, p=found: p, library_prob=1.0
        )
        if prov_lib.get("mechanism_source") == "library":
            assert prov_lib.get("outcome_type") == target_ot
            if target_ot == "continuous":
                assert any(isinstance(r["outcome_indicator"], float) for r in rows_lib)
            else:
                assert all("event_indicator" in r for r in rows_lib)
                assert all(r["outcome_indicator"] > 0.0 for r in rows_lib)

    # MultimodalTabularPFN.forward auto-pads (p_extra, 2) role_hints and handles all 3 outcomes
    bert_dir = _make_tiny_bert(tmp_path)
    backbone, tok = mm._load_frozen_backbone(bert_dir, torch.device("cpu"))
    tab_head = _tiny_tabular_model(rmst=True)
    mcfg = mm.MultimodalPFNConfig(
        learned_temporal_dim=8,
        event_width=32,
        event_layers=1,
        event_heads=2,
        enable_note_numeric_stream=False,
        enable_presence_features=True,
        cross_modal_clock_dim=4,
    )
    fcfg = mm.ExplicitFeatureConfig(
        sent_km_k=8,
        num_km_k=0,
        lex_tfidf_dim=0,
        include_presence_features=True,
        always_include_note_meta=True,
        note_timeline_day_from_index=True,
    )
    model = mm.MultimodalTabularPFN(backbone, tok, tab_head, mcfg, fcfg, backbone_path=str(bert_dir)).eval()

    et = prov1["extra_tabular"]
    et_m = prov1["extra_tabular_M"]
    rh_short = np.zeros((et.shape[1], 2), dtype=np.float32)
    rh_short[0, 0] = 1.0
    rh_short[min(1, et.shape[1] - 1), 1] = 1.0
    t_ctx = torch.tensor([r["treatment_indicator"] for r in rows1[:16]], dtype=torch.float32)
    # Continuous & survival forward passes with short role_hints
    for otype, y_c, ev_c in (
        ("binary", torch.tensor([r["outcome_indicator"] for r in rows1[:16]], dtype=torch.float32), None),
        ("continuous", torch.linspace(-2.0, 5.0, 16), None),
        ("survival", torch.linspace(0.5, 4.0, 16), torch.tensor([1, 0] * 8, dtype=torch.float32)),
    ):
        ol, pl, sc, _ = model(
            rows1[:16],
            rows1[16:],
            extra_tabular_ctx=et[:16],
            extra_tabular_q=et[16:],
            extra_tabular_M_ctx=et_m[:16],
            extra_tabular_M_q=et_m[16:],
            t_ctx=t_ctx,
            y_ctx=y_c,
            outcome_type=otype,
            event_ctx=ev_c,
            role_hints=rh_short,
        )
        mean, sd = model.predict_stats(ol, sc)
        assert mean.shape == (8, 2) and torch.isfinite(mean).all()
        assert torch.isfinite(sd).all() and torch.isfinite(pl).all()

    # evaluate_multimodal_pfn with multi-outcome prior + stream_b_tabular_prob
    prior_mo = PriorConfig(
        continuous_outcome_prob=0.35,
        survival_outcome_prob=0.35,
        role_hint_prob=1.0,
    )
    ev = mm.evaluate_multimodal_pfn(
        model,
        seed=7,
        studies=6,
        context_size=24,
        query_size=8,
        bank=bank,
        use_informative_presence_stream=True,
        prior=prior_mo,
        stream_b_tabular_prob=1.0,
    )
    assert "by_outcome_type" in ev and "norm_cate_rmse" in ev
    assert np.isfinite(ev["norm_cate_rmse"])
    rmst_monitor = mm.evaluate_multimodal_pfn(
        model, seed=7, studies=2, context_size=24, query_size=8, bank=bank,
        use_informative_presence_stream=True, stream_b_tabular_prob=1.0,
        prior=PriorConfig(survival_outcome_prob=1., survival_estimand="rmst"),
    )
    assert rmst_monitor["by_outcome_type"]["rmst"]["studies"] == 2
    assert sum(v["studies"] for v in rmst_monitor["by_rmst_horizon_days"].values()) == 2

    # Preset parses cleanly with new flags
    args, preset = mm.parse_train_args(
        ["train", "--run-dir", str(tmp_path / "run"), "--preset", "MultimodalTabularPFN"]
    )
    assert preset == "MultimodalTabularPFN"
    assert args.rich_longitudinal_documented_prob == pytest.approx(0.25)
    assert args.stream_b_tabular_prob == pytest.approx(0.60)


# ---------------------------------------------------------------------------
# 5. Stream C (Rich Records): longitudinal_documented + AST role hints + eval
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rmst", [False, True])
def test_stream_c_longitudinal_documented_role_hints_and_multi_outcome_eval(tmp_path, rmst):
    from synthetic_data.rich_records.corpus import GenerateConfig, generate
    from synthetic_data.rich_records.writer import FakeWriter

    corpus_dir = tmp_path / "rich_corpus"
    generate(
        GenerateConfig(
            output=corpus_dir,
            question_ids=["bile_duct_q01", "bile_duct_q02"],
            patients_per_cohort=20,
            shard_size=20,
            workers=1,
            seed=19,
        ),
        FakeWriter(),
        log=lambda _m: None,
    )
    bert_dir = _make_tiny_bert(tmp_path)
    cache_dir = tmp_path / "rich_cache"
    rc.prepare_rich_cache(
        corpus_dir,
        cache_dir,
        backbone_path=bert_dir,
        device="cpu",
        monitor_cohorts=["bile_duct_q02"],
        batch_patients=8,
        log=lambda _m: None,
    )
    store = rc.RichRecordsEpisodeStore(cache_dir, split="train")
    lib = load_library(str(ROUND01_LIB_PATH))
    sampler = partial(sample_library_program, lib)

    saw_ld = False
    saw_hints = False
    for s in range(40, 56):
        ep = store.sample_episode(
            s,
            14,
            6,
            torch.device("cpu"),
            tabular_sampler=sampler,
            sent_km_k=8,
            num_km_k=4,
            lex_tfidf_dim=8,
            notes_only_prob=0.0,
            longitudinal_prob=0.0,
            longitudinal_documented_prob=1.0,
            include_structured_rows=True,
            continuous_outcome_prob=0.4,
            survival_outcome_prob=0.4,
            survival_estimand="rmst" if rmst else "log_hr",
            role_hint_prob=1.0,
        )
        if ep is None:
            continue
        saw_ld = True
        assert ep["meta"]["obs_mode"] == "longitudinal_documented"
        if ep["meta"]["outcome_type"] == "rmst":
            assert ep["meta"]["ite_sd_days"] >= 0.
            assert ep["meta"]["rmst"]["horizon_days"] == ep["meta"]["horizon_days"]
        assert ep["meta"]["n_tabular_cols"] > 0
        assert ep["rows_ctx"] is not None and ep["rows_q"] is not None
        assert ep["M_ctx"].shape == ep["X_ctx"].shape
        assert ep["M_q"].shape == ep["X_q"].shape
        rh = ep.get("role_hints")
        if rh is not None:
            saw_hints = True
            assert rh.shape == (ep["X_ctx"].shape[1], 2)
            # Role hints must only appear in the leading revealed documented tabular block
            n_tab = ep["meta"]["n_tabular_cols"]
            assert float(rh[n_tab:].abs().sum().item()) == 0.0
    assert saw_ld and saw_hints

    # evaluate_on_rich across binary, continuous, and survival without crashing
    backbone, tok = mm._load_frozen_backbone(bert_dir, torch.device("cpu"))
    tab_head = _tiny_tabular_model(rmst=rmst)
    mcfg = mm.MultimodalPFNConfig(
        learned_temporal_dim=8,
        event_width=32,
        event_layers=1,
        event_heads=2,
        enable_note_numeric_stream=True,
        note_hidden_dim=32,
        note_numeric_queries=4,
        enable_presence_features=True,
        cross_modal_clock_dim=4,
    )
    fcfg = mm.EXPLICIT_FEATURE_PRESETS["multimodal_presence_chunks64_rich_2026-12-11"]
    model = mm.MultimodalTabularPFN(backbone, tok, tab_head, mcfg, fcfg, backbone_path=str(bert_dir)).eval()
    ev = rc.evaluate_on_rich(
        model,
        store,
        studies=6,
        context_size=14,
        query_size=6,
        seed=9,
        episode_kwargs={
            "tabular_sampler": sampler,
            "sent_km_k": 8,
            "num_km_k": 4,
            "lex_tfidf_dim": 8,
            "notes_only_prob": 0.0,
            "longitudinal_prob": 0.2,
            "longitudinal_documented_prob": 0.6,
            "include_structured_rows": True,
            "continuous_outcome_prob": 0.35,
            "survival_outcome_prob": 0.35,
            "survival_estimand": "rmst" if rmst else "log_hr",
            "role_hint_prob": 1.0,
        },
    )
    assert ev["studies"] > 0
    assert "norm_cate_rmse" in ev and np.isfinite(ev["norm_cate_rmse"])
    assert "by_outcome_type" in ev
    assert np.isfinite(ev["norm_arm_mean_cate_rmse"])
    if rmst:
        assert np.isfinite(ev["by_outcome_type"]["rmst"]["cate_rmse_days"])


# ---------------------------------------------------------------------------
# 6. Evaluation Harness: Metrics, Baselines, Heldout v2 Export & Blinding
# ---------------------------------------------------------------------------


def test_cate_metrics_multi_outcome_scale_safety_and_survival_centering():
    # Survival risk_rmse must be invariant to a global additive offset on predicted log-hazards
    t0 = np.array([-0.5, 0.0, 0.4, 0.9])
    t1 = np.array([-0.2, 0.5, 0.6, 1.3])
    truth_s = CohortTruth("s0", true_ite=t1 - t0, true_y0=t0, true_y1=t1, outcome_type="survival", outcome_scale=1.0)
    pred_s = CohortPrediction("s0", "m", cate=t1 - t0, mu0=t0 + 3.7, mu1=t1 + 3.7)
    ms = cohort_metrics(pred_s, truth_s)
    assert ms["risk_rmse"] == pytest.approx(0.0, abs=1e-12)
    assert ms["outcome_type"] == "survival"

    # Cross-scale pooled_het_skill must NOT let a continuous cohort (SD=25) drown out a binary cohort (SD=0.1)
    rng = np.random.default_rng(7)
    tb = rng.normal(0.0, 0.1, size=100)
    tc = rng.normal(0.0, 25.0, size=100)
    # Method gets perfect predictions on continuous, zero predictions on binary (true skill: 0 on bin, 1 on cont)
    r_bin = cohort_metrics(
        CohortPrediction("b0", "m", cate=np.zeros_like(tb)),
        CohortTruth("b0", true_ite=tb, outcome_type="binary", outcome_scale=1.0),
    )
    r_cont = cohort_metrics(
        CohortPrediction("c0", "m", cate=tc),
        CohortTruth("c0", true_ite=tc, outcome_type="continuous", outcome_scale=25.0),
    )
    assert r_cont["cate_nrmse"] == pytest.approx(0.0, abs=1e-12)
    pooled = aggregate_pooled_skill([r_bin, r_cont], n_boot=0)
    # Without normalization, pooled skill would be ~0.99998; with scale normalization, binary and
    # continuous contribute on comparable scale (binary var=0.01 vs continuous normalized var=1.0 -> ~0.99,
    # or with matched normalized variance both weigh equally!)
    r_bin2 = cohort_metrics(
        CohortPrediction("b1", "m", cate=np.zeros(100)),
        CohortTruth("b1", true_ite=rng.normal(0.0, 1.0, size=100), outcome_type="binary", outcome_scale=1.0),
    )
    r_cont2 = cohort_metrics(
        CohortPrediction("c1", "m", cate=tc),
        CohortTruth("c1", true_ite=tc, outcome_type="continuous", outcome_scale=25.0),
    )
    pooled_balanced = aggregate_pooled_skill([r_bin2, r_cont2], n_boot=0)
    assert 0.35 <= pooled_balanced["mean"] <= 0.65


def test_cate_baselines_continuous_and_survival_and_binary_guard():
    rng = np.random.default_rng(55)
    n_ctx, n_q, p = 180, 48, 8
    X_all = rng.normal(size=(n_ctx + n_q, p))
    X_ctx, X_q = X_all[:n_ctx], X_all[n_ctx:]
    t_ctx = rng.binomial(1, 0.5, size=n_ctx).astype(np.float64)

    # Continuous DGP
    y_cont = 10.0 + 2.0 * X_ctx[:, 0] + t_ctx * (1.5 + 2.5 * X_ctx[:, 1]) + rng.normal(0.0, 0.8, size=n_ctx)
    true_cate_cont = 1.5 + 2.5 * X_q[:, 1]

    # Binary guard still raises on non-binary y when outcome_type="binary"
    with pytest.raises(ValueError, match="binary"):
        ArmMean().fit(X_ctx, t_ctx, y_cont)

    # Survival Cox DGP
    eta_ctx = 0.6 * X_ctx[:, 0] + t_ctx * (-0.5 + 0.9 * X_ctx[:, 1])
    t_ev = (-np.log(np.clip(rng.random(n_ctx), 1e-9, 1.0))) / np.exp(np.clip(eta_ctx, -4.0, 4.0))
    t_c = -np.log(np.clip(rng.random(n_ctx), 1e-9, 1.0)) / 0.35
    time_ctx = np.maximum(np.minimum(t_ev, t_c), 1e-3)
    ev_ctx = (t_ev <= t_c).astype(np.float64)
    true_cate_surv = -0.5 + 0.9 * X_q[:, 1]

    baselines = [
        ArmMean(),
        AIPWConstant(nuisance="enet", folds=3),
        TLearner(nuisance="enet"),
        TLearner(nuisance="hgb", nuisance_params={"max_iter": 30, "min_samples_leaf": 10, "early_stopping": False}),
        RLearner(nuisance="enet", final="enet", folds=3, final_params={"cv": 3, "n_alphas": 10}),
        DRLearner(nuisance="hgb", final="hgb", folds=3,
                  nuisance_params={"max_iter": 30, "min_samples_leaf": 10, "early_stopping": False},
                  final_params={"max_iter": 30, "min_samples_leaf": 10, "early_stopping": False}),
        CausalForest(forest_params={"n_estimators": 20, "min_samples_leaf": 10}),
    ]

    for b in baselines:
        pc = predict_cohort(b, X_ctx, t_ctx, y_cont, X_q, cohort_id="c", seed=1, outcome_type="continuous")
        assert pc.cate.shape == (n_q,) and np.all(np.isfinite(pc.cate))
        # Continuous predictions must NOT be clipped to [-1, 1]
        if b.name != "arm_mean":
            assert float(np.max(np.abs(pc.cate))) > 1.0
        if isinstance(b, (AIPWConstant, DRLearner)):
            with pytest.raises(ValueError, match="censoring-adjusted"):
                predict_cohort(b, X_ctx, t_ctx, time_ctx, X_q, cohort_id="s", seed=1,
                               outcome_type="survival", event_ctx=ev_ctx)
            continue
        ps = predict_cohort(
            b, X_ctx, t_ctx, time_ctx, X_q, cohort_id="s", seed=1, outcome_type="survival", event_ctx=ev_ctx
        )
        assert ps.cate.shape == (n_q,) and np.all(np.isfinite(ps.cate))
        assert ps.ate_lo is None and ps.ate_hi is None
        assert ps.cate_lo is None and ps.cate_hi is None

    # TLearner continuous and survival should correlate positively with true CATE
    pc_t = predict_cohort(TLearner(nuisance="enet"), X_ctx, t_ctx, y_cont, X_q, cohort_id="c", seed=1, outcome_type="continuous")
    assert float(np.corrcoef(pc_t.cate, true_cate_cont)[0, 1]) > 0.75
    ps_t = predict_cohort(
        TLearner(nuisance="enet"), X_ctx, t_ctx, time_ctx, X_q, cohort_id="s", seed=1, outcome_type="survival", event_ctx=ev_ctx
    )
    assert float(np.corrcoef(ps_t.cate, true_cate_surv)[0, 1]) > 0.35


def test_heldout_bench_v2_multi_outcome_tabular_hints_blinding_and_reader(tmp_path, monkeypatch):
    small_arm = registry.ArmConfig("pilot", ("cll",), 1, 48, query_size=12, pool_size=30, context_sizes=(16, 30))
    monkeypatch.setattr(registry, "ARMS", {**registry.ARMS, "pilot": small_arm})
    monkeypatch.setattr(
        registry,
        "draw_schedule",
        lambda arm, gen: (
            [("V1", "primary"), ("L1", "primary"), ("E1", "primary")]
            if gen == "longitudinal"
            else [("V1", "primary"), ("E1", "primary"), ("E2", "primary")]
        ),
    )
    monkeypatch.setattr(registry, "supplement_schedule", lambda arm, gen: [])

    paths = arm_paths("pilot", input_root=tmp_path / "inputs")
    client = FakeChatClient(echo_note, model="fake-echo", cache_dir=paths.request_cache)
    writer = {"model": "fake-echo", "served": ["fake-echo"], "family": "fake"}

    c_idx, c_ctx, c_name = small_arm.corpora()[0]
    # Generate v2 corpus with binary + continuous + survival, pre-structured tabular.parquet, and hints/
    generate_corpus(
        "pilot",
        "longitudinal",
        c_idx,
        c_ctx,
        c_name,
        entropy=999,
        client=client,
        writer=writer,
        paths=paths,
        n_simulated=500,
        outcome_types=("binary", "continuous", "survival"),
        include_prestructured_tabular=True,
        include_role_hints=True,
    )
    derive_partial_modality_corpora(
        "pilot",
        c_idx,
        c_ctx,
        c_name,
        entropy=999,
        paths=paths,
        n_simulated=500,
        derived_generators=("notes_only",),
        outcome_types=("binary", "continuous", "survival"),
        include_prestructured_tabular=True,
        include_role_hints=True,
    )

    with pytest.raises(ExportError, match="different outcome or feature options"):
        generate_corpus("pilot", "longitudinal", c_idx, c_ctx, c_name, entropy=999,
                        client=client, writer=writer, paths=paths, n_simulated=500)
    with pytest.raises(ExportError, match="different outcome or feature options"):
        derive_partial_modality_corpora("pilot", c_idx, c_ctx, c_name, entropy=999,
                                       paths=paths, n_simulated=500, derived_generators=("notes_only",))

    # Also test program_draws.py with native continuous (identity) and survival (cox) record programs
    specs_dir = tmp_path / "rec_specs"
    specs_dir.mkdir()
    prog_cont = {
        "schema": "causal_program_v1",
        "kind": "record",
        "cell": "primary",
        "requires": ["ecog", "albumin"],
        "treatment": {"op": "col", "name": "ecog"},
        "outcome": {"op": "add", "args": [{"op": "col", "name": "ecog"}, {"op": "col", "name": "albumin"}]},
        "effect": {"op": "col", "name": "albumin"},
        "link": "identity",
        "targets": {
            "treat_rate": 0.5,
            "control_mean": 10.0,
            "noise_sd": 1.0,
            "regime": "benefit",
            "effect_size": 1.0,
            "hte_ratio": 0.5,
        },
        "meta": {"tag": "rec_cont", "author": "test"},
    }
    prog_surv = {
        "schema": "causal_program_v1",
        "kind": "record",
        "cell": "primary",
        "requires": ["ecog", "albumin"],
        "treatment": {"op": "col", "name": "ecog"},
        "outcome": {"op": "col", "name": "ecog"},
        "effect": {"op": "col", "name": "albumin"},
        "link": "cox",
        "targets": {
            "treat_rate": 0.5,
            "event_rate": 0.70,
            "weibull_shape": 1.2,
            "censor_dependence": 0.2,
            "regime": "benefit",
            "effect_size": 0.6,
            "hte_ratio": 0.5,
        },
        "meta": {"tag": "rec_surv", "author": "test"},
    }
    (specs_dir / "cont.json").write_text(json.dumps(prog_cont), encoding="utf-8")
    (specs_dir / "surv.json").write_text(json.dumps(prog_surv), encoding="utf-8")
    add_summary, _ = add_program_draws(
        "pilot",
        specs_dir=specs_dir,
        prefix="mo_",
        draws_per_spec=1,
        generators=("longitudinal",),
        input_root=tmp_path / "inputs",
        include_role_hints=True,
    )
    assert add_summary["draws_added"] >= 1

    manifest = finalize_arm(paths)
    assert manifest["schema_version"] == EXPORT_SCHEMA_V2
    verify_arm(paths)

    # Read with HeldoutInputReader (both standard draws and program draws)
    reader = HeldoutInputReader(
        tmp_path / "inputs", ["pilot"], include_prefixes=("mo_",), include_standard=True
    )
    specs = reader.cohorts()
    assert {s.outcome_type for s in specs} == {"binary", "continuous", "survival"}

    featurizer = TextStreamFeaturizer(svd_dim=8, max_numeric_keys=8)
    preds = []
    for sp in specs:
        inp = reader.inputs(sp)
        q = reader.question(sp.arm, sp.generator, sp.corpus)
        if sp.dgp in ("d00", "d01", "d02"):
            assert q["outcomes_by_draw"][sp.dgp] == inp.question["outcome"]
        assert "outcomes_by_draw" not in inp.question
        if sp.outcome_type != "binary":
            with monkeypatch.context() as patch:
                custom = {**q, "outcomes_by_draw": {sp.dgp: "explicit draw endpoint"}}
                patch.setattr(reader, "question", lambda *args: custom)
                assert reader.inputs(sp).question["outcome"] == "explicit draw endpoint"
                assert "outcomes_by_draw" in custom
        assert len(inp.tabular_cols) > 0
        # Verify ZERO forbidden prefixes leak into tabular_cols or hints
        assert not any(c.lower().startswith(FORBIDDEN_INPUT_PREFIXES) for c in inp.tabular_cols)
        if inp.role_hint_spec is not None:
            assert not any(c.lower().startswith(FORBIDDEN_INPUT_PREFIXES) for c in inp.role_hint_spec.all_cols)
        if sp.outcome_type == "survival":
            assert inp.event_ctx is not None
            assert np.all(inp.y_ctx > 0.0)
        # Verify TextStreamFeaturizer incorporates tabular_cols cleanly
        X_ctx, X_q, _, _ = featurizer.featurize(inp)
        assert X_ctx.shape[1] >= len(inp.tabular_cols)
        assert X_q.shape == (len(sp.query_ids), X_ctx.shape[1])
        # Shifted histories preserve outcomes and omit the untimed reference table.
        if sp.generator == "longitudinal":
            shifted = documentation_view(inp, "delayed_export")
            assert shifted.outcome_type == inp.outcome_type
            assert shifted.tabular_cols == () and shifted.role_hint_spec is None
            assert not set(inp.tabular_cols).intersection(shifted.patients.columns)
            np.testing.assert_equal(shifted.event_ctx, inp.event_ctx)
            assert documentation_view(inp, "reference").tabular_cols == inp.tabular_cols
        preds.append(
            predict_cohort(
                ArmMean(),
                X_ctx,
                inp.t_ctx,
                inp.y_ctx,
                X_q,
                cohort_id=sp.cohort_id,
                corpus_id=sp.cluster_key,
                dgp_id=sp.dgp_key,
                seed=sp.seed(),
                outcome_type=inp.outcome_type,
                event_ctx=inp.event_ctx,
            )
        )

    reader.freeze()
    bundle = load_truths(
        tmp_path / "inputs",
        specs,
        frozen_digest="dig",
        verified_digest="dig",
        reader=reader,
    )
    assert {bundle.truths[s.cohort_id].outcome_type for s in specs} == {"binary", "continuous", "survival"}

    records = score_cohorts(preds, bundle.truths)
    # Attach arm/generator/n_ctx labels as sealed.py does and run sealed_report.summarize_run
    spec_by_id = {s.cohort_id: s for s in specs}
    for rec in records:
        sp = spec_by_id[rec["cohort_id"]]
        rec.update(sp.labels())
    report = summarize_run(
        records,
        {"methods": [{"name": "arm_mean", "role": "model"}], "primary_comparator": None},
        n_boot=50,
    )
    assert "pilot:outcome:binary" in report["groups"]
    assert "pilot:outcome:continuous" in report["groups"]
    assert "pilot:outcome:survival" in report["groups"]


def test_heldout_reader_rejects_oracle_columns_in_tabular_sidecar_and_hints(tmp_path):
    # Ensure blinding guard refuses forbidden prefixes in tabular.parquet and hints/*.json
    world = sample_longitudinal(CONTEXTS["cll"], 20, np.random.default_rng(1)).table
    world.insert(0, "patient_id", [f"p{i:03d}" for i in range(len(world))])
    tab = build_prestructured_tabular(world, "longitudinal", "cll", np.random.default_rng(2))
    assert "patient_id" in tab.columns
    assert not any(c.lower().startswith(FORBIDDEN_INPUT_PREFIXES) for c in tab.columns)

    hints = build_blinded_role_hints(list(tab.columns), {"age", "latent_frailty"}, {"ecog", "doc_pack_years"}, np.random.default_rng(3))
    assert not any(c.lower().startswith(FORBIDDEN_INPUT_PREFIXES) for c in hints["confounders"])
    assert not any(c.lower().startswith(FORBIDDEN_INPUT_PREFIXES) for c in hints["effect_modifiers"])

    with pytest.raises(ValueError, match="Oracle-prefixed"):
        parse_role_hints_json({"confounders": ["true_ite"]})

    # Verify Draw JSON roundtrip preserves continuous/survival params and stays lean for binary
    d_bin = build_draw(world, CONTEXTS["cll"], dgp="d00", mechanism="V1", cell="primary", regime="benefit", generator="longitudinal", rng=np.random.default_rng(5))
    assert "outcome_type" not in d_bin.to_json()
    d_cont = build_draw(world, CONTEXTS["cll"], dgp="d01", mechanism="V1", cell="primary", regime="benefit", generator="longitudinal", rng=np.random.default_rng(5), outcome_type="continuous")
    d_cont2 = Draw.from_json(d_cont.to_json())
    assert d_cont2.outcome_type == "continuous" and d_cont2.link == "identity"
    d_surv = build_draw(world, CONTEXTS["cll"], dgp="d02", mechanism="V1", cell="primary", regime="benefit", generator="longitudinal", rng=np.random.default_rng(5), outcome_type="survival")
    d_surv2 = Draw.from_json(d_surv.to_json())
    assert d_surv2.outcome_type == "survival" and d_surv2.link == "cox"
    s_df = d_surv2.sample(world, np.random.default_rng(6))
    assert "event" in s_df.columns and np.all(s_df["outcome"] > 0.0)
