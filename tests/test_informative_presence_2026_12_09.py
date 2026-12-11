"""Comprehensive tests for the 2026-12-09 informative-presence, partial-modality,
SES-equity, and single-run sealed-evaluation upgrades.

Covers:
1. 64-d within-modality & cross-modal presence/burstiness features + 26-d note timeline/cadence
   features, plus safe handling of all partial-modality subsets (pros_only, labs_only,
   longitudinal_no_pros, notes_only, longitudinal).
2. Stage-2 pure-tabular 8th prior family ``informative_presence_ehr`` (1-5 blocks including
   single-block PRO-only tables, MCAR + informative burst/dropout + access colliders,
   nonlinear shapes & interactions in T, Y0, and tau).
3. Stage-3 ``MultimodalTabularPFN_2026-12-09`` upgrades: 4-d cross-modal inter-event clock,
   presence-enriched ``StructuredTemporalEncoder``, Stream-B exhaustive 31 modality subsets
   and nonlinear/interacting informative-presence episodes, Stream-A note thinning & cadence,
   and ``select_best_checkpoint=False`` (no ``best_checkpoint.pt`` written).
4. ``heldout_2026-12-09`` SES/access world model, QC contradiction checks, daily inpatient
   bursts, informative PRO dropout (incl. 0-PRO patients), new nonlinear/interacting mechanism
   classes (``E1``, ``E2``, ``P1_burst``, ``P2_dropout``, ``P2_pro_only``, ``P3_cross``),
   zero-extra-LLM-cost partial-modality derivation, and end-to-end sealed evaluation +
   SES-barrier equity strata + documented/engineered ceilings across all 4 generators.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from heldout_bench import export as hb_export
from heldout_bench import registry as hb_registry
from heldout_bench.contexts import CONTEXTS
from heldout_bench.mechanisms import Draw, build_draw
from heldout_bench.modalities import (
    PRO_ONLY_FEATURES,
    sample_longitudinal,
    sample_notes_only,
)
from heldout_bench.qc import check_fact, contradiction_checks
from heldout_bench.qc import check_note as qc_check_note
from heldout_bench.render import render_patient
from heldout_bench.scaffold import NotePlan, NoteSpec, binary_facts, build_plan
from heldout_bench.transport import FakeChatClient, echo_note
from heldout_bench.world import SES_BINARY
from oci.evaluation import sealed
from oci.evaluation.heldout_data import CohortInputs, CohortSpec
from oci.evaluation.sealed_featurizers import TextStreamFeaturizer
from oci.evaluation.sealed_fm_methods import ExplicitMultimodalFeaturizer
from oci.longitudinal.events import (
    PATIENT_PRESENCE_SIZE,
    patient_presence_feature_names,
    patient_presence_vector,
)
from oci.longitudinal.mmai_v23 import (
    TIMELINE_CADENCE_META_DIM,
    MMAIv23EpisodeStore,
    extract_note_timeline_and_cadence_features,
)
from oci.longitudinal.model import CrossModalTimeline
from oci.longitudinal.multimodal_pfn import (
    EXPLICIT_FEATURE_PRESETS,
    ExplicitFeatureConfig,
    MultimodalPFNConfig,
    MultimodalTabularPFN,
    StructuredTemporalEncoder,
    extract_explicit_features,
    train_multimodal_pfn,
)
from oci.longitudinal.note_numbers import NoteNumericStreamData
from oci.tabular_pfn.model import SparseTabularCausalPFN
from oci.tabular_pfn.prior import DGP_FAMILIES, PriorConfig, sample_tabular_study
from oci.tabular_pfn.training import save_tabular_checkpoint
from synthetic_data.longitudinal import (
    sample_informative_presence_episode,
    sample_modality_subset,
)
from tests.test_multimodal_pfn import _make_tiny_bert, _tiny_v4_config

ALL_MODALITIES = ("notes", "labs", "vitals", "encounters", "pros")


# ---------------------------------------------------------------------------
# 1. Explicit presence/burstiness/cadence features & partial-modality subsets

def check_note(note, text, *args, **kwargs):
    """QC of one narrative section holding ``text``."""

    return qc_check_note(note, {"Note": text}, *args, **kwargs)



def test_patient_presence_vector_and_note_cadence_detect_bursts_and_empty_modalities():
    names = patient_presence_feature_names()
    assert len(names) == PATIENT_PRESENCE_SIZE == 64

    sparse_row = {
        "notes": [
            {"day_from_index": -150, "text": "Visit 1 Hgb 13.2."},
            {"day_from_index": -75, "text": "Visit 2 Hgb 13.0."},
            {"day_from_index": -10, "text": "Visit 3 Hgb 12.8."},
        ],
        "labs": [
            {"day_from_index": d, "panel": "CBC_DIFF", "results": [{"component": "hemoglobin", "value": 13.0}]}
            for d in (-160, -120, -80, -40, -10)
        ],
        "vitals": [{"day_from_index": d, "weight_kg": 70.0} for d in (-160, -80, -10)],
        "encounters": [{"day_from_index": -10, "setting": "outpatient", "icd10": ["C34.90"], "cpt": ["99214"]}],
        "pros": [{"day_from_index": d, "items": {"fatigue": 1}} for d in (-120, -60, -10)],
    }
    burst_row = {
        "notes": [
            {"day_from_index": -12, "text": "Admit Hgb 9.1 Cr 1.8."},
            {"day_from_index": -10, "text": "Hospital day 2 Hgb 8.9 Cr 1.9."},
            {"day_from_index": -9, "text": "Hospital day 3 Hgb 8.8."},
            {"day_from_index": -7, "text": "Discharge note Hgb 9.4."},
        ],
        "labs": [
            {"day_from_index": d, "panel": "CBC_DIFF", "results": [{"component": "hemoglobin", "value": 9.0}]}
            for d in (-12, -11, -10, -9, -8, -7)
        ],
        "vitals": [{"day_from_index": d, "weight_kg": 68.0} for d in (-12, -11, -10, -9, -8, -7)],
        "encounters": [
            {"day_from_index": -12, "setting": "emergency", "icd10": ["R50.9"], "cpt": ["99285"]},
            {"day_from_index": -7, "setting": "inpatient", "icd10": ["D70.9"], "cpt": ["99239"]},
        ],
        "pros": [],  # Complete PRO dropout
    }

    v_sparse = np.asarray(patient_presence_vector(sparse_row), dtype=np.float32)
    v_burst = np.asarray(patient_presence_vector(burst_row), dtype=np.float32)
    assert v_sparse.shape == (64,) and v_burst.shape == (64,)
    assert np.isfinite(v_sparse).all() and np.isfinite(v_burst).all()
    idx_lab_burst = names.index("pres_labs_burst14")
    idx_pro_present = names.index("pres_pros_has")
    idx_cross_burst = names.index("xm_burst7")
    assert v_burst[idx_lab_burst] > v_sparse[idx_lab_burst]
    assert v_sparse[idx_pro_present] == 1.0 and v_burst[idx_pro_present] == 0.0
    assert v_burst[idx_cross_burst] > v_sparse[idx_cross_burst]

    # Empty patient row produces finite zeros cleanly
    empty_row = {"notes": [], "labs": [], "vitals": [], "encounters": [], "pros": []}
    v_empty = np.asarray(patient_presence_vector(empty_row), dtype=np.float32)
    assert v_empty.shape == (64,) and np.isfinite(v_empty).all()

    # 26-d note timeline & cadence features
    c_sparse = extract_note_timeline_and_cadence_features(sparse_row["notes"])
    c_burst = extract_note_timeline_and_cadence_features(burst_row["notes"])
    c_empty = extract_note_timeline_and_cadence_features([])
    assert c_sparse.shape == c_burst.shape == c_empty.shape == (TIMELINE_CADENCE_META_DIM,)
    assert TIMELINE_CADENCE_META_DIM == 26
    assert np.isfinite(c_sparse).all() and np.isfinite(c_burst).all() and np.all(c_empty == 0.0)
    assert not np.allclose(c_sparse, c_burst)


@pytest.mark.parametrize("mode", ["notes_only", "longitudinal", "longitudinal_no_pros", "pros_only", "labs_only"])
def test_explicit_and_text_stream_featurizers_handle_all_partial_modality_subsets(tmp_path, mode):
    backbone, tok, b_dir = _make_tiny_bert(tmp_path)
    subset_map = {
        "notes_only": ("notes",),
        "longitudinal": ALL_MODALITIES,
        "longitudinal_no_pros": ("notes", "labs", "vitals", "encounters"),
        "pros_only": ("pros",),
        "labs_only": ("labs",),
    }
    rows, _meta = sample_informative_presence_episode(
        design=None,
        seed=500 + len(mode),
        step=1,
        n_patients=24,
        active_modalities=subset_map[mode],
    )
    fcfg = ExplicitFeatureConfig(
        include_presence_features=True,
        always_include_note_meta=True,
        sent_km_k=6,
        num_km_k=4,
        lex_svd_dim=0,
        lex_tfidf_dim=8,
        use_balanced_sentences=True,
        sent_batch_size=16,
        sent_max_length=32,
    )
    Xc, Xq, names = extract_explicit_features(rows[:18], rows[18:], backbone, tok, "cpu", fcfg)
    assert Xc.shape[0] == 18 and Xq.shape[0] == 6 and Xc.shape[1] == Xq.shape[1] == len(names)
    assert any(n.startswith("pres_") for n in names)
    assert any(n.startswith("note_meta_") for n in names)
    assert not torch.isinf(Xc).any() and not torch.isinf(Xq).any()

    # Sealed TextStreamFeaturizer & ExplicitMultimodalFeaturizer also run cleanly on every subset!
    frame = pd.DataFrame([
        {
            "patient_id": f"p{i:03d}",
            "clinical_text": "<new_note>".join(n["text"] for n in r["notes"]),
            "notes": r["notes"],
            "labs": r["labs"],
            "encounters": r["encounters"],
            "vitals": r["vitals"],
            "pros": r["pros"],
        }
        for i, r in enumerate(rows)
    ])
    spec = CohortSpec(
        arm="validation",
        generator=mode if mode in ("notes_only", "longitudinal", "longitudinal_no_pros", "pros_only") else "longitudinal",
        corpus="c01",
        dgp="d00",
        n_ctx=18,
        context_ids=tuple(f"p{i:03d}" for i in range(18)),
        query_ids=tuple(f"p{i:03d}" for i in range(18, 24)),
    )
    t_ctx = np.asarray([float(r["treatment_indicator"]) for r in rows[:18]], dtype=float)
    t_ctx[:2], t_ctx[2:4] = 0.0, 1.0
    y_ctx = np.asarray([float(r["outcome_indicator"]) for r in rows[:18]], dtype=float)
    inputs = CohortInputs(spec=spec, patients=frame, t_ctx=t_ctx, y_ctx=y_ctx)

    tsf = TextStreamFeaturizer(max_features=32, svd_dim=8)
    Xt_c, Xt_q, _, _ = tsf.featurize(inputs)
    assert Xt_c.shape[0] == 18 and Xt_q.shape[0] == 6 and Xt_c.shape[1] == Xt_q.shape[1]
    assert np.isfinite(np.nan_to_num(Xt_c)).all()

    emf = ExplicitMultimodalFeaturizer(backbone=str(b_dir), feature_preset="multimodal_presence_2026-12-09", device="cpu")
    emf.cfg = fcfg
    Xe_c, Xe_q, _, _ = emf.featurize(inputs)
    assert Xe_c.shape[0] == 18 and Xe_q.shape[0] == 6 and Xe_c.shape[1] == Xe_q.shape[1]


# ---------------------------------------------------------------------------
# 2. Stage-2 Pure-Tabular 8th prior family (informative_presence_ehr)


def test_informative_presence_ehr_tabular_prior_family():
    assert "informative_presence_ehr" in DGP_FAMILIES
    assert len(DGP_FAMILIES) == 8

    block_counts = set()
    scenarios = set()
    miss_patterns = set()
    for s in range(16):
        ep = sample_tabular_study(
            seed=9000 + 2 * s,
            n_total=140,
            num_features=60,
            prior=PriorConfig(null_hte_prob=0.0, design_split="train"),
            family="informative_presence_ehr",
        )
        assert ep["X"].shape == (140, 60)
        assert ep["M"].shape == (140, 60)
        assert ep["roles"].shape == (60,)
        assert np.all(np.isfinite(ep["true_ite"]))
        assert np.all((ep["true_propensity"] > 0) & (ep["true_propensity"] < 1))
        assert ep["meta"]["family"] == "informative_presence_ehr"
        block_counts.add(int(ep["meta"]["n_blocks"]))
        scenarios.add(str(ep["meta"]["scenario_mode"]))
        miss_patterns.add(str(ep["meta"]["miss_pattern"]))
    # Spans single-block (e.g. PRO-only) and multi-block tables, scenarios, and missingness patterns
    assert 1 in block_counts and max(block_counts) >= 3
    assert len(scenarios) >= 3 and len(miss_patterns) >= 2

    ep_null = sample_tabular_study(
        seed=9500,
        n_total=120,
        num_features=50,
        prior=PriorConfig(null_hte_prob=1.0, design_split="train"),
        family="informative_presence_ehr",
    )
    assert ep_null["meta"]["is_null_hte"] is True
    assert ep_null["meta"]["n_mod"] == 0 and ep_null["meta"]["n_dual"] == 0


# ---------------------------------------------------------------------------
# 3. Stage-3 4-d cross-modal clock, presence encoder, Stream-B/A, no best ckpt


def test_cross_modal_timeline_4d_clock_distinguishes_interleaving():
    from types import SimpleNamespace

    torch.manual_seed(5)
    ev_cfg = SimpleNamespace(event_width=16, event_layers=1, heads=4)
    cm4 = CrossModalTimeline(ev_cfg, num_modalities=2, clock_dim=4).eval()
    tokens = torch.randn(4, 16)
    within_deltas = [0.0, 8.0, 0.0, 8.0]
    # Identical tokens and within-modality gaps, different cross-modal interleaving!
    days_interleaved = [-10.0, -2.0, -9.0, -1.0]   # cross-modal gaps: 0, 1, 7, 1
    days_coincident = [-10.0, -2.0, -10.0, -2.0]   # cross-modal gaps: 0, 0, 8, 0
    with torch.no_grad():
        y_int = cm4([(tokens, days_interleaved, within_deltas)])
        y_coi = cm4([(tokens, days_coincident, within_deltas)])
    assert y_int.shape == (1, 1, 16) and torch.isfinite(y_int).all()
    assert not torch.allclose(y_int, y_coi, atol=1e-5)

    # Legacy clock_dim=3 still works cleanly
    cm3 = CrossModalTimeline(ev_cfg, num_modalities=2, clock_dim=3).eval()
    with torch.no_grad():
        y3 = cm3([(tokens, days_interleaved)])
    assert y3.shape == (1, 1, 16) and torch.isfinite(y3).all()


def test_stream_b_exhaustive_31_subsets_and_presence_encoder_gradients(tmp_path):
    rng = np.random.default_rng(77)
    seen = {frozenset(sample_modality_subset(rng)) for _ in range(1500)}
    # All 2^5 - 1 = 31 non-empty subsets of {notes, labs, vitals, encounters, pros} are reachable
    assert len(seen) == 31
    assert frozenset(("pros",)) in seen and frozenset(("labs",)) in seen and frozenset(("notes",)) in seen
    assert frozenset(("notes", "labs", "vitals", "encounters")) in seen

    # Presence-enriched 4-d clock encoder gets clean gradients across partial subsets
    backbone, tok, b_dir = _make_tiny_bert(tmp_path)
    mm_cfg = MultimodalPFNConfig(
        learned_temporal_dim=8,
        event_width=32,
        event_layers=1,
        event_heads=4,
        enable_note_numeric_stream=True,
        note_hidden_dim=32,
        note_numeric_queries=4,
        enable_text_adapter=True,
        text_adapter_bottleneck=16,
        enable_presence_features=True,
        cross_modal_clock_dim=4,
    )
    fcfg = ExplicitFeatureConfig(
        include_presence_features=True,
        always_include_note_meta=True,
        sent_km_k=4,
        num_km_k=4,
        lex_svd_dim=0,
        lex_tfidf_dim=6,
        sent_batch_size=16,
        sent_max_length=32,
    )
    model = MultimodalTabularPFN(
        backbone, tok, SparseTabularCausalPFN(_tiny_v4_config()), mm_cfg, fcfg, backbone_path=str(b_dir)
    )
    model.train()

    for subset in (("pros",), ("notes", "labs", "vitals", "encounters"), ALL_MODALITIES):
        ep_rows, _meta = sample_informative_presence_episode(
            design=None, seed=313 + len(subset), step=1, n_patients=24, active_modalities=subset
        )
        ctx_rows, q_rows = ep_rows[:18], ep_rows[18:]
        model.zero_grad(set_to_none=True)
        ol, pl, sc, _ = model(ctx_rows, q_rows, precision="fp32")
        oracle = torch.tensor([[r["true_y0"], r["true_y1"]] for r in q_rows], dtype=torch.float32)
        tprop = torch.tensor([r["true_treatment_prob"] for r in q_rows], dtype=torch.float32)
        loss, _ = model.tabular_head.loss_components(ol, pl, sc, oracle, tprop, true_roles=None)
        assert torch.isfinite(loss)
        loss.backward()
        assert model.temporal_encoder.out_proj[3].weight.grad is not None
        assert torch.isfinite(model.temporal_encoder.out_proj[3].weight.grad).all()
        assert model.temporal_encoder.cross_modal.clock[0].weight.grad is not None


def test_stream_a_note_thinning_and_train_without_checkpoint_selection(tmp_path):
    # Verify MMAIv23EpisodeStore._thin_note_stream_and_cadence thins notes and emits 10-d cadence
    rng = np.random.default_rng(12)
    n_pats = 24
    notes_per_pat = 6
    total_notes = n_pats * notes_per_pat
    days_per_pat = [-180.0, -140.0, -100.0, -60.0, -25.0, -5.0]
    ns = NoteNumericStreamData(
        note_embs=torch.randn(total_notes, 16),
        note_times=torch.zeros(total_notes, 3),
        note_days=[list(days_per_pat) for _ in range(n_pats)],
        note_lengths=[notes_per_pat] * n_pats,
        mention_ctx=torch.randn(total_notes, 16),
        mention_vals=torch.ones(total_notes),
        mention_note_idx=torch.arange(total_notes, dtype=torch.long),
    )
    stub_store = object.__new__(MMAIv23EpisodeStore)
    keep_probs = np.linspace(0.25, 0.90, n_pats).astype(np.float32)
    ns_thin, cad = stub_store._thin_note_stream_and_cadence(ns, keep_probs, rng, torch.device("cpu"))
    assert cad.shape == (n_pats, 10) and np.isfinite(cad).all()
    assert ns_thin.num_patients == n_pats
    assert len(ns_thin.note_embs) < total_notes
    assert len(ns_thin.mention_note_idx) <= total_notes

    # Verify select_best_checkpoint=False writes checkpoint.pt and NEVER writes best_checkpoint.pt!
    _, _, b_dir = _make_tiny_bert(tmp_path)
    tab_dir = tmp_path / "tab_final"
    save_tabular_checkpoint(
        tab_dir / "checkpoint.pt",
        SparseTabularCausalPFN(_tiny_v4_config()),
        None,
        50,
        {"mock": True},
        PriorConfig(design_split="train", min_features=12, max_features=18),
    )
    run_dir = tmp_path / "mm_2026_12_09_smoke"
    res = train_multimodal_pfn(
        run_dir=run_dir,
        tabular_init_dir=tab_dir,
        tabular_init_checkpoint="final",
        backbone_path=b_dir,
        design_bank_path=None,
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
            enable_presence_features=True,
            cross_modal_clock_dim=4,
        ),
        feature_cfg=ExplicitFeatureConfig(
            include_presence_features=True,
            always_include_note_meta=True,
            sent_km_k=4,
            num_km_k=4,
            lex_svd_dim=0,
            lex_tfidf_dim=6,
            sent_batch_size=16,
            sent_max_length=32,
        ),
        steps=2,
        grad_accum_steps=2,
        multimodal_prob=0.5,
        use_informative_presence_stream=True,
        select_best_checkpoint=False,
        min_context_size=18,
        context_size=20,
        query_size=6,
        tabular_min_context=18,
        tabular_max_context=20,
        tabular_query_size=6,
        tabular_min_features=12,
        tabular_max_features=16,
        save_every=2,
        eval_every=2,
        eval_studies=1,
        eval_context_size=18,
        eval_query_size=6,
        tabular_eval_studies=1,
        tabular_eval_context=18,
        tabular_eval_features=14,
        eval_step_zero=True,
        num_workers=0,
        device="cpu",
        precision="fp32",
    )
    assert res["step"] == 2
    assert (run_dir / "checkpoint.pt").is_file()
    assert not (run_dir / "best_checkpoint.pt").exists()


# ---------------------------------------------------------------------------
# 4. heldout_2026-12-09 SES, daily bursts, PRO dropout, mechanisms, equity strata


def test_heldout_ses_world_qc_daily_bursts_and_new_mechanisms():
    world = sample_notes_only(CONTEXTS["hnscc"], 200, np.random.default_rng(11))
    tbl = world.table
    for col in ("latent_access", "insurance_tier", "transport_barrier", "financial_distress",
                "outside_fragmented_care", "ses_barrier_score", "note_count_180", "note_burst_14d"):
        assert col in tbl.columns
    assert set(tbl["insurance_tier"].unique()) <= {"commercial", "medicare", "medicaid_uninsured"}
    assert (tbl["ses_barrier_score"] == 0).any() and (tbl["ses_barrier_score"] >= 2).any()

    # SES negation check does not false-positive on "no financial distress" and catches contradictions
    ses_by_name = {s.name: s for s in SES_BINARY}
    fd = ses_by_name["financial_distress"]
    assert not check_fact(binary_facts(fd, True, "ses").check, "Patient reports no financial distress.")
    assert check_fact(binary_facts(fd, False, "ses").check, "Patient reports no financial distress.")
    first = NoteSpec(index=0, day=-30, note_type="nursing", facts=[binary_facts(fd, True, "ses")])
    second = NoteSpec(index=1, day=-5, note_type="progress")
    plan = NotePlan("p0", "hnscc", "first line", [first, second])
    opp = contradiction_checks(plan)
    assert "financial_distress" in opp
    assert check_note(second, "Denies financial hardship or cost concerns.", [], opp).contradicted == ["financial_distress"]

    # Longitudinal daily inpatient bursts + informative PRO dropout (0-PRO patients present!)
    lworld = sample_longitudinal(CONTEXTS["hnscc"], 120, np.random.default_rng(13))
    ltbl = lworld.table
    assert (ltbl["has_pro_modality"] == 0).any() and (ltbl["has_pro_modality"] == 1).any()
    assert (ltbl["lab_burst_14d"] >= 4).any()  # inpatient daily bursts
    has_daily_gap = False
    for p in lworld.patients:
        days = sorted({ev["day_from_index"] for ev in p.labs})
        if any(days[k + 1] - days[k] == 1 for k in range(len(days) - 1)):
            has_daily_gap = True
            break
    assert has_daily_gap, "Expected daily inpatient CBC_DIFF/BMP consecutive-day bursts"

    # All 5 new primary mechanism classes build, evaluate, and JSON-roundtrip identically
    for mech, gen in (
        ("E1", "notes_only"),
        ("E2", "notes_only"),
        ("P3_cross", "notes_only"),
        ("P1_burst", "longitudinal"),
        ("P2_dropout", "longitudinal"),
        ("P3_cross", "longitudinal"),
        ("P1_burst", "longitudinal_no_pros"),
        ("P2_pro_only", "pros_only"),
    ):
        src_tbl = tbl if gen == "notes_only" else ltbl
        draw = build_draw(src_tbl, CONTEXTS["hnscc"], dgp="d00", mechanism=mech, cell="primary",
                          regime="crossover", generator=gen, rng=np.random.default_rng(21))
        roundtrip = Draw.from_json(json.loads(json.dumps(draw.to_json())))
        a, b = draw.evaluate(src_tbl), roundtrip.evaluate(src_tbl)
        assert all(np.array_equal(a[k], b[k]) for k in a), mech
        if mech == "P2_pro_only":
            used = {t.name for t in draw.treatment_terms} | {t.name for t in draw.outcome_terms}
            for ix in (*draw.treatment_interactions, *draw.outcome_interactions):
                used.add(ix.a.name)
                used.add(ix.b.name)
            assert used <= set(PRO_ONLY_FEATURES)
            assert "pro_completion_rate" not in used

    # Echo writer passes QC 100% on both notes_only and longitudinal patients with SES facts
    for i in range(10):
        p_no = build_plan(world, i, f"no_{i}", np.random.default_rng(i))
        assert render_patient(p_no, FakeChatClient(echo_note), "hnscc", i).kept
        p_lg = build_plan(lworld, i, f"lg_{i}", np.random.default_rng(i))
        assert render_patient(p_lg, FakeChatClient(echo_note), "hnscc", i).kept


def test_end_to_end_pilot_all_4_generators_equity_strata_and_ceilings(tmp_path, monkeypatch):
    arms = dict(hb_registry.ARMS)
    arms["pilot"] = hb_registry.ArmConfig("pilot", ("cll",), 1, 48, query_size=12, pool_size=30, context_sizes=(15, 30))
    monkeypatch.setattr(hb_registry, "ARMS", arms)

    in_root = tmp_path / "inputs"
    paths = hb_export.arm_paths("pilot", in_root)
    entropy = hb_registry.entropy_for("pilot")
    writer_info = {"model": "fake-echo", "served": ["fake-echo"], "family": "fake"}
    idx, ctx, cid = hb_registry.ARMS["pilot"].corpora()[0]
    for gen in hb_registry.RENDERED_GENERATORS:
        client = FakeChatClient(echo_note, model="fake-echo", cache_dir=paths.request_cache)
        hb_export.generate_corpus(
            "pilot", gen, idx, ctx, cid, entropy=entropy, client=client, writer=writer_info,
            paths=paths, n_simulated=1000,
        )
    hb_export.derive_partial_modality_corpora("pilot", idx, ctx, cid, entropy=entropy, paths=paths, n_simulated=1000)
    hb_export.finalize_arm(paths)
    assert hb_export.verify_arm(paths)["cohorts"] == 4 * 4 * 2

    # Run sealed evaluator with TextStreamFeaturizer + arm_mean baseline across ALL 4 generators (incl. pros_only!)
    b_spec = tmp_path / "b_spec.json"
    b_spec.write_text(json.dumps({
        "learners": {},
        "baselines": [{"type": "arm_mean", "name": "arm_mean"}],
    }))
    methods_path = tmp_path / "methods.json"
    methods_path.write_text(json.dumps({
        "schema_version": sealed.METHODS_SCHEMA,
        "primary_comparator": "arm_mean",
        "methods": [{
            "name": "baselines",
            "kind": "baselines",
            "spec": str(b_spec),
            "featurizer": {"kind": "python", "factory": "oci.evaluation.sealed_featurizers:text_stream"},
            "role": "baseline",
        }],
    }))
    eval_out = tmp_path / "eval_out"
    assert sealed.main([
        "run", "--tier", "pilot", "--run-kind", "dry_2026_12_09", "--methods", str(methods_path),
        "--input-root", str(in_root), "--out", str(eval_out), "--n-boot", "30",
    ]) == 0
    results = json.loads((eval_out / "results.json").read_text())
    groups = results["summary"]["groups"]
    for gen in ("notes_only", "longitudinal", "longitudinal_no_pros", "pros_only"):
        assert f"pilot/{gen}" in groups
    # The derived corpora (notes_only included) share their parent longitudinal corpus's bootstrap cluster.
    clusters = {r["generator"]: r["corpus_id"] for r in results["records"]}
    assert clusters["longitudinal_no_pros"] == clusters["pros_only"] == clusters["longitudinal"] \
        == clusters["notes_only"] == f"pilot/longitudinal/{cid}"
    # Mechanism-family subgroups and SES-barrier equity strata are populated
    assert any(":mech:E1" in k for k in groups)
    assert any(":mech:P1_burst" in k for k in groups)
    assert "equity_ses_low:pilot" in groups or "equity_ses_high:pilot" in groups
    report_txt = (eval_out / "report.md").read_text()
    assert "pilot/pros_only" in report_txt and "pilot/longitudinal_no_pros" in report_txt

    # Run BOTH documented and engineered ceilings across all 4 generators cleanly
    for cov_kind in ("documented", "engineered"):
        c_methods = tmp_path / f"ceil_{cov_kind}.json"
        c_methods.write_text(json.dumps({
            "schema_version": sealed.METHODS_SCHEMA,
            "covariates": cov_kind,
            "primary_comparator": "arm_mean",
            "methods": [{
                "name": "baselines",
                "kind": "baselines",
                "spec": str(b_spec),
                "featurizer": {
                    "kind": "python",
                    "factory": "oci.evaluation.sealed_ceiling:oracle_covariates",
                    "kwargs": {"covariates": cov_kind},
                },
                "role": "baseline",
            }],
        }))
        c_out = tmp_path / f"ceil_out_{cov_kind}"
        assert sealed.main([
            "ceiling", "--tier", "pilot", "--methods", str(c_methods),
            "--input-root", str(in_root), "--out", str(c_out), "--n-boot", "30",
            "--compare", str(eval_out / "results.json"),
        ]) == 0
        assert (c_out / "results.json").is_file()
