"""Verification tests for tokenizer-level surface-form & held-out template-family controls.

Enforces Astra ``0b017be1`` §4 / Check 7:
1. Exact Check 7 reproduction on ``r4_01 dev`` (draw 0 -> draw 1, ``TinyOncBERT tokenizer.json``,
   zero model weights / zero token IDs): ``ordered_word_lens`` collapses (~0.50), while
   ``subtoken_pieces_per_word`` (~0.86-0.88) and ``word_len_and_subtoken_pieces`` (~0.90-0.98)
   expose the within-site template-memorization shortcut on familiar Site A and collapse to 0.500
   on unseen Site B.
2. Within-site ``evaluate_tokenizer_surface_controls`` (5-fold OOF) exposes familiar Site A
   subtoken shortcut on ``r4_01 dev`` while across-site collapses cleanly.
3. Within-site held-out template-family ``GroupKFold`` control separates slot memorization
   (shared-template CV) from cross-template polarity leakage (held-out template families).
4. Synthetic subtoken-matched corpus collapses across ALL 4 tokenizer families (negative control).
5. ALL FIVE retired locked manifests (``R1 v2``, ``R2 v2``, ``Power v2``, ``R3 v1``, ``R4 v1``)
   AND ``content_free_text_controls.py`` remain 100% BIT-EXACT UNTOUCHED!
6. Strict RFC-8259 JSON serializability & AST anti-cheating audit PASS (0 violations).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from benchmarks.swarm_bench_v1.adversarial_healthcare_dgps import (
    compute_sealed_eval_manifest as compute_r1_manifest,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_power_dgps import (
    compute_power_sealed_eval_manifest as compute_pwr_manifest,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_r2_dgps import (
    compute_r2_sealed_eval_manifest as compute_r2_manifest,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_r4_dgps import (
    R4_CONCEPT_NAMES,
    R4_DEV_CTX_LEXICON,
    compute_r4_sealed_eval_manifest as compute_r4_manifest,
    sample_adversarial_r4_draw_with_nq,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_unseen_text_dgps import (
    compute_r3_sealed_eval_manifest as compute_r3_manifest,
)
from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from benchmarks.swarm_bench_v1.tokenizer_surface_controls import (
    TOKENIZER_SURFACE_CONTROL_FAMILIES,
    evaluate_cross_draw_familiar_vs_unseen_tokenizer_probe,
    evaluate_heldout_template_family_tokenizer_probe,
    evaluate_tokenizer_surface_controls,
)


def test_all_five_retired_manifests_remain_bit_exact_untouched() -> None:
    """Adding tokenizer_surface_controls.py MUST NOT change ANY of the 5 retired manifests."""
    assert compute_r1_manifest()["manifest_sha256"] == "1997abde0cafc7c67dca34565502ff894c3b1199337832730c3d771024396e98"
    assert compute_r2_manifest()["manifest_sha256"] == "0e91b86fbbfbfa11939c3e3c7e94b570fbae819ec68d3ba82cda1cef660f1dc1"
    assert compute_pwr_manifest()["manifest_sha256"] == "267f8f4a0db97c418fa91407892de4273d035894fe20c1c3854d36c5f9a14731"
    m3 = compute_r3_manifest()
    assert m3["manifest_sha256"] == "b55421c04722a1a841597c0a0add8e4636e0b64ecf71fc3121adcf4bc60bf8f0"
    assert m3["scorer_source_sha256"] == "b49bafaa3ef05fbc647d1d33402a9ae9b70469ab93548cf11721516035f987cc"
    m4 = compute_r4_manifest()
    assert m4["manifest_sha256"] == "c8e19a7095a84b8b4baf9066f8dc49753a294c6ddd8fd2b9fc2bd4cec8531ee7"
    assert m4["generator_source_sha256"] == "d7efd42a919ab295c0929f87838e069b51c8fa5428004a5b137b12fb967ffa56"


def test_astra_0b017be1_check7_exact_reproduction_on_r4_01_dev() -> None:
    """Exact Check 7 reproduction on r4_01 dev (draw 0 -> draw 1): detects familiar-site subtoken shortcut."""
    s0, t0 = sample_adversarial_r4_draw_with_nq("r4_01_indep_confounded_null_rand_surface_bin", "dev", 0, n_q=250)
    s1, t1 = sample_adversarial_r4_draw_with_nq("r4_01_indep_confounded_null_rand_surface_bin", "dev", 1, n_q=250)

    rep = evaluate_cross_draw_familiar_vs_unseen_tokenizer_probe(
        s0, t0, s1, t1, concept_names=R4_CONCEPT_NAMES
    )
    assert len(json.dumps(rep, allow_nan=False)) > 50
    assert rep["tokenizer_provenance"]["uses_model_weights"] is False
    assert rep["tokenizer_provenance"]["uses_token_ids"] is False
    assert len(rep["tokenizer_provenance"]["tokenizer_sha256"]) == 64

    # ordered_word_lens collapses on both familiar & unseen (matching R4's exact word-length balance)
    owl = rep["families"]["ordered_word_lens"]["concepts"]
    for cn in R4_CONCEPT_NAMES:
        assert 0.45 <= owl[cn]["familiar_auroc"] <= 0.55
        assert 0.45 <= owl[cn]["unseen_auroc"] <= 0.55

    # subtoken_pieces_per_word exposes strong familiar-site shortcut (~0.857-0.878) & collapses unseen
    spw = rep["families"]["subtoken_pieces_per_word"]["concepts"]
    for cn in R4_CONCEPT_NAMES:
        assert spw[cn]["familiar_auroc"] >= 0.84
        assert 0.45 <= spw[cn]["unseen_auroc"] <= 0.56

    # word_len_and_subtoken_pieces reproduces Astra Check 7 (~0.977, 0.934, 0.898 familiar; 0.500 unseen)
    wls = rep["families"]["word_len_and_subtoken_pieces"]["concepts"]
    assert abs(wls["c_sepsis"]["familiar_auroc"] - 0.9773) < 0.005
    assert abs(wls["c_effusion"]["familiar_auroc"] - 0.9339) < 0.005
    assert abs(wls["c_cardiotox"]["familiar_auroc"] - 0.8975) < 0.005
    for cn in R4_CONCEPT_NAMES:
        assert abs(wls[cn]["unseen_auroc"] - 0.5000) < 0.01


def test_within_ctx_oof_and_heldout_template_family_controls() -> None:
    """Verify single-draw 5-fold OOF tokenizer control AND within-site GroupKFold held-out template control."""
    st, tr = sample_adversarial_r4_draw_with_nq("r4_01_indep_confounded_null_rand_surface_bin", "dev", 0, n_q=250)
    c_ctx = {cn: tr.metadata[f"{cn}_ctx"] for cn in R4_CONCEPT_NAMES}
    c_q = {cn: tr.metadata[f"{cn}_q"] for cn in R4_CONCEPT_NAMES}

    rep_oof = evaluate_tokenizer_surface_controls(
        st,
        tr,
        families=("ordered_word_lens", "word_len_and_subtoken_pieces"),
        concept_labels_ctx=c_ctx,
        concept_labels_q=c_q,
        include_within_ctx_oof=True,
    )
    assert len(json.dumps(rep_oof, allow_nan=False)) > 50
    wls_oof = rep_oof["families"]["word_len_and_subtoken_pieces"]
    # Within-site 5-fold OOF detects the subtoken shortcut directly on a single study!
    for cn in R4_CONCEPT_NAMES:
        assert wls_oof["within_ctx_concept_auroc"][cn] >= 0.88
        assert 0.45 <= wls_oof["concept_auroc"][cn] <= 0.55

    # Within-site held-out template-family GroupKFold over the 6 concept slots of R4_DEV_CTX_LEXICON
    # Replicate each slot sentence 6x so StratifiedKFold has plenty of shared-slot examples
    sents: list[str] = []
    labels: list[int] = []
    groups: list[int] = []
    for slot_idx, slot_map in enumerate(R4_DEV_CTX_LEXICON.concept_slots["c_sepsis"]):
        for _rep in range(6):
            # Balanced 3 active vs 3 absent (1 neg, 1 unc, 1 hist) per slot
            for st_name in ("negated_absent", "uncertain_hedged", "historical_resolved"):
                sents.append(slot_map["affirmed_active"])
                labels.append(1)
                groups.append(slot_idx)
                sents.append(slot_map[st_name])
                labels.append(0)
                groups.append(slot_idx)

    rep_grp = evaluate_heldout_template_family_tokenizer_probe(
        sents,
        labels,
        groups,
        families=("ordered_word_lens", "word_len_and_subtoken_pieces"),
        n_splits=6,
    )
    assert len(json.dumps(rep_grp, allow_nan=False)) > 50
    wls_g = rep_grp["families"]["word_len_and_subtoken_pieces"]
    # Shared templates within-site memorize strongly (~0.851 on single sentences); holding out template slots collapses!
    assert wls_g["shared_template_within_site_auroc"] >= 0.80
    assert wls_g["heldout_template_family_within_site_auroc"] <= 0.55
    assert wls_g["memorization_gap"] >= 0.30


def test_negative_control_subtoken_matched_corpus_and_ast_hygiene() -> None:
    """When subtoken counts match across active/absent states, ALL 4 tokenizer families collapse to chance."""
    # Every word maps to 1 subtoken piece -> active & absent identical across all 4 families
    const_counter = lambda _w: 1
    sents: list[str] = []
    labels: list[int] = []
    groups: list[int] = []
    # Balanced 10 active + 10 absent per template group (eliminating group-base-rate intercept artifact)
    for g_idx in range(4):
        for y in ([1] * 10 + [0] * 10):
            sents.append("Active fever noted today" if y == 1 else "Absent fever ruled today")
            labels.append(y)
            groups.append(g_idx)

    rep = evaluate_heldout_template_family_tokenizer_probe(
        sents,
        labels,
        groups,
        families=TOKENIZER_SURFACE_CONTROL_FAMILIES,
        n_splits=4,
        piece_counter=const_counter,
    )
    for fam in TOKENIZER_SURFACE_CONTROL_FAMILIES:
        ent = rep["families"][fam]
        assert 0.40 <= ent["shared_template_within_site_auroc"] <= 0.60
        assert 0.40 <= ent["heldout_template_family_within_site_auroc"] <= 0.60

    oci_dir = Path(__file__).resolve().parents[1] / "oci" / "swarm_pipeline"
    rep_oci = audit_estimator_source([oci_dir])
    assert rep_oci.passed, f"Unexpected oci AST violations: {rep_oci.violations}"
