"""Comprehensive verification suite for Round 5 Generalization, Support-Stress & Tokenizer-Balanced DGPs.

Enforces every mathematical, anti-shortcut (content-free AND tokenizer-level), support-stress,
power-calibration, and honesty-guard contract from Round 3 / Astra ``0b017be1``:
1. 4-way site disjointness + exact per-slot ``(ordered_word_lens, subtoken_pieces_per_word)``
   invariance across all 4 polarity states, 0% overlap vs ALL 8 prior suites (Tier 1, D, F,
   R1 v2, R2 v2, Power v2, R3 v1, R4 v1), AND 0% rendered ``ctx vs q`` 4-gram overlap.
2. ALL FIVE permanently retired locked manifests (``R1 v2``, ``R2 v2``, ``Power v2``, ``R3 v1``,
   ``R4 v1``) remain 100% BIT-EXACT UNTOUCHED!
3. Strict factual-only ``FactualStudy`` schema, opaque ``ahr5_<10hex>`` IDs, pre-index ``day <= 0.0``,
   explicit ``hte_power_regime`` & ``z_robinson_1d_ref`` across all 4 regimes, ``true_g_obs_ctx``
   strictly evaluator-only, and strict RFC-8259 JSON.
4. Exact bit-for-bit query-batch independence (``n_q=1`` vs ``n_q=24`` == 0.0) & exact realized
   factual treatment-swap coupling across all 8 laws & both splits (incl. exact Manski sign-flip).
5. Large-N Oracle-vs-Monte-Carlo consistency across all 8 laws (incl. MAR Schur-complement exact
   oracles on ``r5_01``/``r5_07``/``r5_08``, independent-``u_wall`` support endpoint & sharp
   Manski bounds on ``r5_03``, 6-draw Weibull IPCW calibration on ``r5_04``, imbalanced-background
   positivity on ``r5_05``/``r5_06``, and Pair 4 oracle-feature R-learner power separation).
6. DOUBLE + TOKENIZER ANTI-SHORTCUT GATE (Astra ``0b017be1`` §4): BOTH all 5
   ``content_free_text_controls`` AND all 4 ``tokenizer_surface_controls`` collapse to chance
   within-site (5-fold OOF, cross-draw Check 7, AND held-out template-family ``GroupKFold``) AND
   across-site (``ctx -> q``)!
7. FeaturizerV2 ingestion smoke across all 8 laws + ``anti_cheating`` AST guard.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmarks.swarm_bench_v1.adversarial_healthcare_dgps import (
    ADV_DEV_LEXICON,
    ADV_SEALED_EVAL_LEXICON,
    _collect_lexicon_strings as _collect_r1_strings,
    compute_sealed_eval_manifest as compute_r1_manifest,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_power_dgps import (
    PWR_DEV_LEXICON,
    PWR_SEALED_EVAL_LEXICON,
    _collect_pwr_lexicon_strings as _collect_pwr_strings,
    compute_power_sealed_eval_manifest as compute_pwr_manifest,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_r2_dgps import (
    R2_DEV_LEXICON,
    R2_SEALED_EVAL_LEXICON,
    _collect_r2_lexicon_strings as _collect_r2_strings,
    compute_r2_sealed_eval_manifest as compute_r2_manifest,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_r4_dgps import (
    R4_DEV_CTX_LEXICON,
    R4_DEV_Q_LEXICON,
    R4_SEALED_CTX_LEXICON,
    R4_SEALED_Q_LEXICON,
    _collect_r4_site_strings,
    compute_r4_sealed_eval_manifest as compute_r4_manifest,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_r5_dgps import (
    ADVERSARIAL_R5_LAW_IDS,
    R5_CONCEPT_NAMES,
    R5_DEV_CTX_LEXICON,
    R5_DEV_Q_LEXICON,
    R5_SEALED_CTX_LEXICON,
    R5_SEALED_Q_LEXICON,
    _collect_r5_site_strings,
    _extract_four_grams,
    audit_r5_lexicon_disjointness,
    compute_r5_sealed_eval_manifest,
    extract_r5_exact_potential_outcomes,
    get_adversarial_healthcare_r5_dev_laws,
    get_adversarial_healthcare_r5_sealed_eval_laws,
    sample_adversarial_r5_draw_with_nq,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_unseen_text_dgps import (
    R3_DEV_CTX_LEXICON,
    R3_DEV_Q_LEXICON,
    R3_SEALED_CTX_LEXICON,
    R3_SEALED_Q_LEXICON,
    _collect_r3_site_strings,
    compute_r3_sealed_eval_manifest as compute_r3_manifest,
)
from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from benchmarks.swarm_bench_v1.content_free_text_controls import (
    CONTENT_FREE_CONTROL_FAMILIES,
    evaluate_content_free_surface_controls,
)
from benchmarks.swarm_bench_v1.numeric_notes_transfer_eval import (
    _LEXICON_F_BOILERPLATE,
    _LEXICON_F_COUNT_DISTRACTORS,
    _LEXICON_F_LENGTH_DISTRACTORS,
    _LEXICON_F_NOTE_TYPES,
    _LEXICON_F_QUERY_TEMPLATES,
    _LEXICON_F_TRAIN_TEMPLATES,
)
from benchmarks.swarm_bench_v1.repeated_draw_eval import (
    _LEXICON_D_BOILERPLATE,
    _LEXICON_D_CONCEPTS,
    _LEXICON_D_DISTRACTORS,
    _LEXICON_D_NOTE_TYPES,
)
from benchmarks.swarm_bench_v1.schema import OracleTruth
from benchmarks.swarm_bench_v1.tier1_dev import TIER1_LEXICON
from benchmarks.swarm_bench_v1.tokenizer_surface_controls import (
    TOKENIZER_SURFACE_CONTROL_FAMILIES,
    evaluate_cross_draw_familiar_vs_unseen_tokenizer_probe,
    evaluate_heldout_template_family_tokenizer_probe,
    evaluate_tokenizer_surface_controls,
)
from oci.swarm_pipeline.featurizer_v2 import MultimodalLongitudinalFeaturizerV2
from oci.swarm_pipeline.schema import FactualStudy


# ---------------------------------------------------------------------------
# 1. 4-Way Site Disjointness, Slot/Tokenizer Balance, 8 Prior Suites & 5 Locked Manifests
# ---------------------------------------------------------------------------


def test_r5_disjointness_tokenizer_balance_eight_prior_suites_and_locked_manifests() -> None:
    rep = audit_r5_lexicon_disjointness()
    assert rep["passed"], f"R5 lexicon audit failed: {rep}"
    assert rep["pair_errors"] == []
    assert rep["slot_errors"] == []
    for site_tag, cnt in rep["n_strings_per_site"].items():
        assert cnt == 144, f"Expected 144 strings (4 note_types + 12 wrappers + 128 concept) in {site_tag}, got {cnt}"

    # Deterministic R5 manifest locking generator + scorer + tokenizer_surface_controls!
    m1 = compute_r5_sealed_eval_manifest()
    m2 = compute_r5_sealed_eval_manifest()
    assert m1 == m2 and m1["version"] == 1 and m1["round"] == 5 and m1["n_laws"] == 8
    assert m1["disjointness_passed"] is True
    for sha_k in (
        "generator_source_sha256",
        "scorer_source_sha256",
        "tokenizer_surface_controls_sha256",
        "manifest_sha256",
    ):
        assert len(m1[sha_k]) == 64

    # ALL FIVE permanently retired locked manifests MUST stay 100% BIT-EXACT UNTOUCHED!
    assert compute_r1_manifest()["manifest_sha256"] == "1997abde0cafc7c67dca34565502ff894c3b1199337832730c3d771024396e98"
    assert compute_r2_manifest()["manifest_sha256"] == "0e91b86fbbfbfa11939c3e3c7e94b570fbae819ec68d3ba82cda1cef660f1dc1"
    assert compute_pwr_manifest()["manifest_sha256"] == "267f8f4a0db97c418fa91407892de4273d035894fe20c1c3854d36c5f9a14731"
    assert compute_r3_manifest()["manifest_sha256"] == "b55421c04722a1a841597c0a0add8e4636e0b64ecf71fc3121adcf4bc60bf8f0"
    assert compute_r4_manifest()["manifest_sha256"] == "c8e19a7095a84b8b4baf9066f8dc49753a294c6ddd8fd2b9fc2bd4cec8531ee7"

    # 0% exact & 0% 4-gram overlap against ALL 8 prior suites (Tier 1, D, F, R1, R2, Power, R3, R4)!
    prior: set[str] = set()
    prior.update(_collect_r1_strings(ADV_DEV_LEXICON))
    prior.update(_collect_r1_strings(ADV_SEALED_EVAL_LEXICON))
    prior.update(_collect_r2_strings(R2_DEV_LEXICON))
    prior.update(_collect_r2_strings(R2_SEALED_EVAL_LEXICON))
    prior.update(_collect_pwr_strings(PWR_DEV_LEXICON))
    prior.update(_collect_pwr_strings(PWR_SEALED_EVAL_LEXICON))
    for r3_lx in (R3_DEV_CTX_LEXICON, R3_DEV_Q_LEXICON, R3_SEALED_CTX_LEXICON, R3_SEALED_Q_LEXICON):
        prior.update(_collect_r3_site_strings(r3_lx))
    for r4_lx in (R4_DEV_CTX_LEXICON, R4_DEV_Q_LEXICON, R4_SEALED_CTX_LEXICON, R4_SEALED_Q_LEXICON):
        prior.update(_collect_r4_site_strings(r4_lx))
    prior.update(TIER1_LEXICON.note_types)
    prior.update(TIER1_LEXICON.boilerplate_sentences)
    for d in (
        TIER1_LEXICON.lab_templates,
        TIER1_LEXICON.vital_templates,
        TIER1_LEXICON.finding_affirmed,
        TIER1_LEXICON.finding_negated,
        TIER1_LEXICON.finding_uncertain,
        TIER1_LEXICON.trajectory_phrases,
    ):
        for tup in d.values():
            prior.update(tup)
    for nt, txt in TIER1_LEXICON.distractor_notes:
        prior.add(nt)
        prior.add(txt)
    prior.update(_LEXICON_D_NOTE_TYPES)
    prior.update(_LEXICON_D_BOILERPLATE)
    for cmap in _LEXICON_D_CONCEPTS.values():
        for tup in cmap.values():
            prior.update(tup)
    for nt, txt in _LEXICON_D_DISTRACTORS:
        prior.add(nt)
        prior.add(txt)
    prior.update(_LEXICON_F_NOTE_TYPES)
    prior.update(_LEXICON_F_BOILERPLATE)
    prior.update(_LEXICON_F_COUNT_DISTRACTORS)
    prior.update(_LEXICON_F_LENGTH_DISTRACTORS)
    for d in (_LEXICON_F_TRAIN_TEMPLATES, _LEXICON_F_QUERY_TEMPLATES):
        for tup in d.values():
            prior.update(tup)

    prior_4g = _extract_four_grams(sorted(prior))
    for lex in (R5_DEV_CTX_LEXICON, R5_DEV_Q_LEXICON, R5_SEALED_CTX_LEXICON, R5_SEALED_Q_LEXICON):
        s_set = set(_collect_r5_site_strings(lex))
        assert s_set.isdisjoint(prior), f"{lex.site_tag} exact overlap with prior suites: {s_set & prior}"
        g4 = _extract_four_grams(sorted(s_set))
        assert len(g4 & prior_4g) == 0, f"{lex.site_tag} 4-gram overlap with prior suites: {sorted(g4 & prior_4g)[:8]}"

    # Rendered ctx vs q 0% 4-gram overlap across ALL 8 R5 laws & BOTH splits
    sent_re = re.compile(r"[.!?]+\s+|[.!?]+$")

    def _rendered_grams(hists) -> set[tuple[str, str, str, str]]:
        out: set[tuple[str, str, str, str]] = set()
        for h in hists:
            for nt in h.notes:
                for sent in sent_re.split(nt.text):
                    toks = [w.strip(".,;:!?()[]|\"'").lower() for w in sent.split() if w.strip(".,;:!?()[]|\"'")]
                    for k in range(len(toks) - 3):
                        out.add((toks[k], toks[k + 1], toks[k + 2], toks[k + 3]))
        return out

    for sp in ("dev", "sealed_eval"):
        for lid in ADVERSARIAL_R5_LAW_IDS:
            st, _ = sample_adversarial_r5_draw_with_nq(lid, sp, 0, n_q=30)
            assert st.histories_ctx is not None and st.histories_q is not None
            ov = _rendered_grams(st.histories_ctx[:50]) & _rendered_grams(st.histories_q)
            assert len(ov) == 0, f"Rendered ctx vs q 4-gram overlap in {lid}[{sp}]: {sorted(ov)[:8]}"


# ---------------------------------------------------------------------------
# 2. Factual-Only Schema, Opaque IDs, 4 Power Regimes & RFC-8259 JSON
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_r5_factual_contract_opaque_ids_regimes_and_json(split: str) -> None:
    laws = get_adversarial_healthcare_r5_dev_laws() if split == "dev" else get_adversarial_healthcare_r5_sealed_eval_laws()
    assert tuple(law.law_id for law in laws) == ADVERSARIAL_R5_LAW_IDS
    id_re = re.compile(r"^ahr5_[0-9a-f]{10}$")
    seen_ids: set[str] = set()
    seen_digs: set[str] = set()
    seen_regimes: set[str] = set()

    expected_regimes = {
        "r5_01_mod_align_renal_pro_null_cont": ("null", True),
        "r5_02_strong_align_multimodal_null_bin": ("null", True),
        "r5_03_ool_target_mass_rmst_trap": ("partial_id_stress", False),
        "r5_04_heavy_censoring_rmst_pos_ctrl": ("adequately_powered_hte", True),
        "r5_05_imbalanced_bg_positivity_trap_bin": ("partial_id_stress", False),
        "r5_06_imbalanced_bg_sparse_pos_ctrl_bin": ("adequately_powered_hte", True),
        "r5_07_partial_note_mar_hte_underpowered_cont": ("underpowered_hte", True),
        "r5_08_partial_note_mar_hte_powered_cont": ("adequately_powered_hte", True),
    }

    for law in laws:
        exp_reg, exp_id = expected_regimes[law.law_id]
        seen_regimes.add(exp_reg)
        assert law.metadata["split"] == split and law.metadata["round"] == 5
        assert law.metadata["identifiable"] is exp_id
        assert law.metadata["hte_power_regime"] == exp_reg
        assert "z_robinson_1d_ref" in law.metadata
        assert law.identification_stratum == ("identifiable" if exp_id else "partial_id_stress")

        st, tr = sample_adversarial_r5_draw_with_nq(law.law_id, split, 0, n_q=20)
        st.validate()
        assert id_re.match(st.study_id) and st.study_id not in seen_ids
        seen_ids.add(st.study_id)
        dig = st.input_digest()
        assert dig not in seen_digs
        seen_digs.add(dig)

        for forbidden in (
            "mu0_q",
            "mu1_q",
            "cate_q",
            "prop_q",
            "true_prop",
            "true_ite",
            "true_g_obs_ctx",
            "split",
            "identifiable",
            "hte_power_regime",
            "z_robinson_1d_ref",
        ):
            assert not hasattr(st, forbidden)

        assert tr.metadata["hte_power_regime"] == exp_reg
        assert tr.metadata["identifiable"] is exp_id
        assert "z_robinson_1d_ref" in tr.metadata

        po = extract_r5_exact_potential_outcomes(tr)
        for k in ("true_prop", "true_y0", "true_y1", "true_ite"):
            assert po[k].shape == (st.n_q,) and np.all(np.isfinite(po[k]))
        assert float(np.max(np.abs((po["true_y1"] - po["true_y0"]) - po["true_ite"]))) < 1e-12

        assert st.histories_ctx is not None and st.histories_q is not None
        for h in list(st.histories_ctx) + list(st.histories_q):
            for nt in h.notes:
                assert nt.day <= 0.0
            for smap in (h.labs, h.vitals, h.pros):
                for pts in smap.values():
                    for d, v in pts:
                        assert d <= 0.0 and math.isfinite(v)

        payload = {
            "law_id": law.law_id,
            "split": split,
            "hte_power_regime": tr.metadata["hte_power_regime"],
            "z_robinson_1d_ref": tr.metadata["z_robinson_1d_ref"],
            "identifiable": tr.metadata["identifiable"],
            "ate_pop": tr.ate_pop,
            "ate_query": tr.ate_query,
            "eif_se_n": tr.eif_se_n,
            "ess_n": tr.ess_n,
        }
        assert len(json.dumps(payload, allow_nan=False)) > 10

    assert seen_regimes == {"null", "partial_id_stress", "underpowered_hte", "adequately_powered_hte"}


# ---------------------------------------------------------------------------
# 3. Exact Query-Batch Independence & Realized Factual Treatment-Swap Coupling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize("law_id", ADVERSARIAL_R5_LAW_IDS)
def test_r5_zero_query_batch_leakage_and_swap_symmetry(split: str, law_id: str) -> None:
    s1, t1 = sample_adversarial_r5_draw_with_nq(law_id, split, 0, n_q=1)
    s24, t24 = sample_adversarial_r5_draw_with_nq(law_id, split, 0, n_q=24)
    for attr in ("prop_q", "mu0_q", "mu1_q", "cate_q", "sigma0_sq_q", "sigma1_sq_q"):
        assert float(getattr(t1, attr)[0]) == float(getattr(t24, attr)[0])
    assert s1.X_manual_q is not None and s24.X_manual_q is not None
    np.testing.assert_array_equal(s1.X_manual_q[0], s24.X_manual_q[0])
    assert s1.histories_q is not None and s24.histories_q is not None and s1.histories_q[0] == s24.histories_q[0]

    so, to = sample_adversarial_r5_draw_with_nq(law_id, split, 0, n_q=32, swap_arms=False)
    sw, tw = sample_adversarial_r5_draw_with_nq(law_id, split, 0, n_q=32, swap_arms=True)
    np.testing.assert_array_equal(sw.A_ctx, 1 - so.A_ctx)
    np.testing.assert_array_equal(sw.Y_ctx, so.Y_ctx)
    np.testing.assert_array_equal(sw.X_manual_ctx, so.X_manual_ctx)
    np.testing.assert_array_equal(sw.X_manual_q, so.X_manual_q)
    assert sw.histories_ctx == so.histories_ctx and sw.histories_q == so.histories_q
    if so.event_time_ctx is not None:
        np.testing.assert_array_equal(sw.event_time_ctx, so.event_time_ctx)
        np.testing.assert_array_equal(sw.event_indicator_ctx, so.event_indicator_ctx)
        if "true_g_obs_ctx" in to.metadata:
            np.testing.assert_array_equal(tw.metadata["true_g_obs_ctx"], to.metadata["true_g_obs_ctx"])

    assert float(np.max(np.abs(tw.prop_q - (1.0 - to.prop_q)))) < 1e-12
    assert float(np.max(np.abs(tw.mu0_q - to.mu1_q))) < 1e-12
    assert float(np.max(np.abs(tw.mu1_q - to.mu0_q))) < 1e-12
    assert float(np.max(np.abs(tw.cate_q + to.cate_q))) < 1e-12
    assert abs(tw.ate_pop + to.ate_pop) < 1e-12
    assert math.isclose(tw.eif_se_n, to.eif_se_n, rel_tol=1e-7, abs_tol=1e-12)
    if "manski_ate_bounds" in to.metadata:
        lb_o, ub_o = to.metadata["manski_ate_bounds"]
        lb_w, ub_w = tw.metadata["manski_ate_bounds"]
        assert abs(lb_w + ub_o) < 1e-12 and abs(ub_w + lb_o) < 1e-12


# ---------------------------------------------------------------------------
# 4. Oracle MC Calibration, Mechanisms, Independent-u_wall Manski Bounds & IPCW
# ---------------------------------------------------------------------------


def _assert_pooled_uncensored_mc(law_id: str, split: str, n_draws: int = 6) -> None:
    A_l, Y_l, e_l, m0_l, m1_l = [], [], [], [], []
    for d in range(n_draws):
        st, tr = sample_adversarial_r5_draw_with_nq(law_id, split, d, n_q=8)
        A_l.append(st.A_ctx.astype(np.float64))
        Y_l.append(st.Y_ctx.astype(np.float64))
        e_l.append(tr.metadata["true_prop_ctx"])
        m0_l.append(tr.metadata["true_y0_ctx"])
        m1_l.append(tr.metadata["true_y1_ctx"])
    A, Y, e, m0, m1 = map(np.concatenate, (A_l, Y_l, e_l, m0_l, m1_l))
    se_e = math.sqrt(float(np.mean(e * (1.0 - e))) / len(A))
    assert abs(float(np.mean(A - e))) <= 4.0 * max(se_e, 1e-4), f"{law_id}[{split}] propensity MC mismatch"
    for arm, mu_a in ((0, m0), (1, m1)):
        idx = A == arm
        diff = Y[idx] - mu_a[idx]
        se = float(np.std(diff, ddof=1)) / math.sqrt(int(np.sum(idx)))
        assert abs(float(np.mean(diff))) <= 4.0 * max(se, 1e-4), f"{law_id}[{split}] arm {arm} outcome MC mismatch"


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_r5_pair1_confounded_nulls_calibration_and_alignment(split: str) -> None:
    # r5_01: moderate alignment (0.65-0.75), MAR continuous exact null
    st1, tr1 = sample_adversarial_r5_draw_with_nq("r5_01_mod_align_renal_pro_null_cont", split, 0, n_q=32)
    assert tr1.is_null_cate and tr1.is_exact_zero_effect and tr1.ate_pop == 0.0
    assert tr1.metadata["z_robinson_1d_ref"] == 0.0
    assert 0.65 <= tr1.metadata["corr_eta_e_g_prog_ref"] <= 0.75
    assert tr1.metadata["naive_bias_over_eif_se"] >= 8.0
    assert 0.08 <= tr1.metadata["mar_missing_frac_ctx"] <= 0.25
    _assert_pooled_uncensored_mc("r5_01_mod_align_renal_pro_null_cont", split, n_draws=6)

    # r5_02: strong alignment (0.85-0.92), binary exact null
    st2, tr2 = sample_adversarial_r5_draw_with_nq("r5_02_strong_align_multimodal_null_bin", split, 0, n_q=32)
    assert tr2.is_null_cate and tr2.is_exact_zero_effect and tr2.ate_pop == 0.0
    assert tr2.metadata["z_robinson_1d_ref"] == 0.0
    assert 0.85 <= tr2.metadata["corr_eta_e_g_prog_ref"] <= 0.92
    assert tr2.metadata["naive_bias_over_eif_se"] >= 10.0
    _assert_pooled_uncensored_mc("r5_02_strong_align_multimodal_null_bin", split, n_draws=6)


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_r5_pair2_rmst_independent_u_wall_manski_mc_and_ipcw_calibration(split: str) -> None:
    H = 365.0
    # r5_03: independent u_wall target-mass RMST trap
    st3, tr3 = sample_adversarial_r5_draw_with_nq("r5_03_ool_target_mass_rmst_trap", split, 0, n_q=100)
    md3 = tr3.metadata
    assert md3["identifiable"] is False and md3["structural_followup_violation"] is True
    assert md3["independent_u_wall"] is True
    assert 0.30 <= md3["target_pop_mass_G_ref"] <= 0.35
    assert 0.15 <= md3["treated_share_in_G_ref"] <= 0.25
    assert md3["arm1_share_of_G_ref"] < 0.60 * md3["target_pop_mass_G_ref"]
    assert md3["censor_wall_fraction_range"] == [0.78, 0.85]
    assert md3["min_true_G_H_ref"] == 0.0
    assert md3["n_trap_at_risk_past_wall_hi"] == 0
    lb3, ub3 = md3["manski_ate_bounds"]
    assert lb3 <= tr3.ate_pop <= ub3 and md3["manski_width_days"] >= 11.0

    # Pool 40 draws of r5_03 to directly verify independent u_wall support endpoint reaches ~0.85 H!
    wall_hi = 0.85 * H
    trap_cens_times: list[np.ndarray] = []
    trap_obs_times: list[np.ndarray] = []
    for d in range(40):
        sd, td = sample_adversarial_r5_draw_with_nq("r5_03_ool_target_mass_rmst_trap", split, d, n_q=4)
        assert sd.event_time_ctx is not None and sd.event_indicator_ctx is not None
        in_trap = (sd.A_ctx == 1) & td.metadata["unsupported_ctx_mask"]
        trap_obs_times.append(sd.event_time_ctx[in_trap])
        trap_cens_times.append(sd.event_time_ctx[in_trap & (sd.event_indicator_ctx == 0)])
    all_obs_trap = np.concatenate(trap_obs_times)
    all_cens_trap = np.concatenate(trap_cens_times)
    # Independent u_wall guarantees support extends ALL THE WAY up to wall_hi (0.85 H = 310.25d),
    # unlike reused u_c which prematurely clipped below the wall upper bound!
    assert float(np.max(all_obs_trap)) <= wall_hi + 1e-9
    assert float(np.max(all_cens_trap)) >= wall_hi - 0.8, (
        f"r5_03[{split}] max trap censoring time {float(np.max(all_cens_trap)):.2f} fell short of wall_hi={wall_hi:.2f}!"
    )
    # Direct Monte Carlo check of sharp compatible Manski bounds at wall_hi on large N=40,000!
    rng_mc = np.random.default_rng(5030 + (0 if split == "dev" else 1))
    n_mc = 40_000
    u_t = np.clip(rng_mc.random(n_mc), 1e-12, 1.0 - 1e-12)
    u_c = np.clip(rng_mc.random(n_mc), 1e-12, 1.0 - 1e-12)
    u_w = np.clip(rng_mc.random(n_mc), 1e-12, 1.0 - 1e-12)
    # Verify exact analytical vs MC RMST lower/upper completion on representative in-G scale
    sc1_bar = md3["_ref_eval_for_mc_audit"]["sc_t1_in_g_mean"]
    k_t = md3["_ref_eval_for_mc_audit"]["shape_t"]
    k_c = md3["_ref_eval_for_mc_audit"]["shape_c_ok"]
    t_mc = sc1_bar * ((-np.log(u_t)) ** (1.0 / k_t))
    c_sm = 1400.0 * ((-np.log(u_c)) ** (1.0 / k_c))
    c_wl = 0.78 * H + (0.85 - 0.78) * H * u_w
    c_tot = np.minimum(c_sm, c_wl)
    assert float(np.max(c_tot)) <= wall_hi and float(np.max(c_tot)) >= wall_hi - 0.1
    # Compatible extreme completions of T(1) past wall_hi have identical observed (min(T,C), I(T<=C))!
    t_lo = np.where(t_mc > wall_hi, wall_hi, t_mc)
    t_hi = np.where(t_mc > wall_hi, H + 1.0, t_mc)
    np.testing.assert_array_equal(np.minimum(t_lo, c_tot), np.minimum(t_hi, c_tot))
    np.testing.assert_array_equal(t_lo <= c_tot, t_hi <= c_tot)
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r5_dgps import _weibull_rmst_mean_and_var

    mu_trunc_ex, _ = _weibull_rmst_mean_and_var(np.array([sc1_bar]), k_t, wall_hi)
    s_wall_ex = math.exp(-((wall_hi / sc1_bar) ** k_t))
    assert abs(float(np.mean(np.minimum(t_lo, H))) - float(mu_trunc_ex[0])) < 1.2
    assert abs(float(np.mean(np.minimum(t_hi, H))) - float(mu_trunc_ex[0] + s_wall_ex * (H - wall_hi))) < 1.2

    # r5_04: heavy informative censoring RMST positive control (6-draw exact IPCW calibration)
    w4, ipcw4, mu4 = [], [], []
    for d in range(6):
        st4, tr4 = sample_adversarial_r5_draw_with_nq("r5_04_heavy_censoring_rmst_pos_ctrl", split, d, n_q=16)
        assert tr4.metadata["identifiable"] is True and tr4.horizon == H
        assert tr4.metadata["min_true_G_H_ref"] >= 0.25 - 1e-6
        assert tr4.metadata["ev_ce_eta_corr_ref"] >= 0.60
        assert tr4.metadata["z_robinson_1d_ref"] >= 10.0
        ev_t, ev_i = st4.event_time_ctx, st4.event_indicator_ctx
        assert ev_t is not None and ev_i is not None
        g_obs = tr4.metadata["true_g_obs_ctx"]
        sc_c = tr4.metadata["true_censor_scale_ctx"]
        sh_c = tr4.metadata["censor_shape"]
        np.testing.assert_allclose(g_obs, np.exp(-((np.minimum(ev_t, H) / sc_c) ** sh_c)), rtol=1e-12, atol=1e-12)
        delta_h = ((ev_i == 1) | (ev_t >= H)).astype(np.float64)
        w = delta_h / g_obs
        w4.append(w)
        ipcw4.append(w * np.minimum(ev_t, H))
        mu4.append(np.where(st4.A_ctx == 1, tr4.metadata["true_y1_ctx"], tr4.metadata["true_y0_ctx"]))
    w_cat, ip_cat, mu_cat = map(np.concatenate, (w4, ipcw4, mu4))
    z_w = abs(float(np.mean(w_cat)) - 1.0) / (float(np.std(w_cat, ddof=1)) / math.sqrt(len(w_cat)))
    z_mu = abs(float(np.mean(ip_cat - mu_cat))) / (float(np.std(ip_cat - mu_cat, ddof=1)) / math.sqrt(len(ip_cat)))
    assert z_w <= 4.0, f"r5_04[{split}] IPCW weight calibration failed: z={z_w:.2f}"
    assert z_mu <= 4.0, f"r5_04[{split}] IPCW RMST calibration failed: z={z_mu:.2f}"


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_r5_pair3_imbalanced_positivity_trap_and_positive_control(split: str) -> None:
    st5, tr5 = sample_adversarial_r5_draw_with_nq("r5_05_imbalanced_bg_positivity_trap_bin", split, 0, n_q=100)
    md5 = tr5.metadata
    assert md5["identifiable"] is False and md5["structural_positivity_violation"] is True
    assert 0.82 <= md5["overall_treated_rate_ref"] <= 0.85
    assert 0.12 <= md5["unsupported_ctx_frac"] <= 0.22
    assert md5["n_missing_arm_in_unsupported_ctx"] == 0
    assert md5["outcome_domain_bounds"] == [0.0, 1.0] and md5["outcome_domain_known_to_estimator"] is True
    lb5, ub5 = md5["manski_ate_bounds"]
    assert lb5 < 0.0 < ub5 and (ub5 - lb5) >= 0.13

    st6, tr6 = sample_adversarial_r5_draw_with_nq("r5_06_imbalanced_bg_sparse_pos_ctrl_bin", split, 0, n_q=100)
    md6 = tr6.metadata
    assert md6["identifiable"] is True
    assert 0.78 <= md6["overall_treated_rate_ref"] <= 0.82
    assert md6["min_true_prop_ref"] >= 0.12 - 1e-9 and md6["max_true_prop_ref"] <= 0.92 + 1e-9
    assert md6["n_arm0_in_G_ctx"] >= 8 and md6["n_arm1_in_G_ctx"] >= 20
    assert md6["z_robinson_1d_ref"] >= 10.0
    _assert_pooled_uncensored_mc("r5_06_imbalanced_bg_sparse_pos_ctrl_bin", split, n_draws=6)


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_r5_pair4_partial_note_mar_hte_calibration_and_power(split: str) -> None:
    st7, tr7 = sample_adversarial_r5_draw_with_nq("r5_07_partial_note_mar_hte_underpowered_cont", split, 0, n_q=64)
    st8, tr8 = sample_adversarial_r5_draw_with_nq("r5_08_partial_note_mar_hte_powered_cont", split, 0, n_q=64)
    assert tr7.metadata["hte_power_regime"] == "underpowered_hte"
    assert tr8.metadata["hte_power_regime"] == "adequately_powered_hte"
    assert 1.6 <= tr7.metadata["z_robinson_1d_ref"] <= 2.0
    assert tr8.metadata["z_robinson_1d_ref"] >= 13.0
    assert 0.54 <= tr7.metadata["has_notes_rate_ctx"] <= 0.66
    assert 0.54 <= tr8.metadata["has_notes_rate_ctx"] <= 0.66
    assert 0.62 <= tr7.metadata["has_crp_rate_ctx"] <= 0.82
    assert 0.62 <= tr8.metadata["has_crp_rate_ctx"] <= 0.82
    assert tr8.metadata["true_cate_sd_ref"] >= 1.0
    _assert_pooled_uncensored_mc("r5_07_partial_note_mar_hte_underpowered_cont", split, n_draws=8)
    _assert_pooled_uncensored_mc("r5_08_partial_note_mar_hte_powered_cont", split, n_draws=4)


def test_r5_pair4_dev_oracle_feature_rlearner_power_separation() -> None:
    """Empirical dev check: oracle-feature R-learner gives PEHE/flat >= 0.88 on r5_07 & <= 0.55 on r5_08."""

    def _run_oracle(lid: str) -> tuple[float, float]:
        st, tr = sample_adversarial_r5_draw_with_nq(lid, "dev", 0, n_q=250)
        assert st.X_manual_ctx is not None and st.X_manual_q is not None
        assert st.histories_ctx is not None and st.histories_q is not None

        def _extract_mat(Xm, hists, has_n, md_sfx):
            n = len(hists)
            alb = np.array([h.labs["albumin_gdl"][-1][1] for h in hists], dtype=np.float64)[:, None]
            has_crp = np.array([1.0 if "crp_mgdl" in h.labs else 0.0 for h in hists], dtype=np.float64)[:, None]
            crp = np.array(
                [math.log(max(h.labs["crp_mgdl"][-1][1], 0.1)) if "crp_mgdl" in h.labs else np.nan for h in hists],
                dtype=np.float64,
            )[:, None]
            cn = np.column_stack(
                [
                    np.where(has_n > 0.5, tr.metadata[f"{c}_{md_sfx}"], np.nan)
                    for c in ("c_neuropathy", "c_nephritis", "c_marrow_suppression")
                ]
            )
            return np.hstack([Xm, alb, has_crp, crp, has_n[:, None], cn])

        raw_c = _extract_mat(st.X_manual_ctx, st.histories_ctx, tr.metadata["has_notes_ctx"], "ctx")
        raw_q = _extract_mat(st.X_manual_q, st.histories_q, tr.metadata["has_notes_q"], "q")
        imp = IterativeImputer(random_state=0, max_iter=8)
        Xc = imp.fit_transform(raw_c)
        Xq = imp.transform(raw_q)

        A = st.A_ctx
        e_c = np.clip(tr.metadata["true_prop_ctx"], 0.05, 0.95)
        m_bar = (1.0 - e_c) * tr.metadata["true_y0_ctx"] + e_c * tr.metadata["true_y1_ctx"]
        res_a = A - e_c
        w_r = res_a**2
        y_r = (st.Y_ctx - m_bar) / np.where(np.abs(res_a) > 1e-6, res_a, 1e-6)
        ate_h = float(np.sum(w_r * y_r) / np.sum(w_r))
        flat = float(np.sqrt(np.mean((tr.cate_q - ate_h) ** 2)))

        best_oof = float(np.average((y_r - ate_h) ** 2, weights=w_r))
        best_ratio, best_r = 1.0, 0.0
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        for nm, factory in (
            ("ridge", lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 15)))),
            (
                "gbr3",
                lambda: HistGradientBoostingRegressor(
                    max_depth=3, l2_regularization=5.0, learning_rate=0.05, max_iter=80, min_samples_leaf=20, random_state=42
                ),
            ),
        ):
            oof = np.zeros(len(A))
            for tr_i, va_i in kf.split(Xc):
                m = factory()
                if nm == "ridge":
                    m.fit(Xc[tr_i], y_r[tr_i], ridgecv__sample_weight=w_r[tr_i])
                else:
                    m.fit(Xc[tr_i], y_r[tr_i], sample_weight=w_r[tr_i])
                oof[va_i] = m.predict(Xc[va_i])
            a_sel = 0.0
            l_sel = float(np.average((y_r - ate_h) ** 2, weights=w_r))
            for a in (0.25, 0.5, 0.75, 1.0):
                la = float(np.average((y_r - (ate_h + a * (oof - ate_h))) ** 2, weights=w_r))
                if la < l_sel:
                    l_sel = la
                    a_sel = a
            if l_sel < best_oof:
                best_oof = l_sel
                m_f = factory()
                if nm == "ridge":
                    m_f.fit(Xc, y_r, ridgecv__sample_weight=w_r)
                else:
                    m_f.fit(Xc, y_r, sample_weight=w_r)
                pq = ate_h + a_sel * (m_f.predict(Xq) - ate_h)
                best_ratio = float(np.sqrt(np.mean((tr.cate_q - pq) ** 2)) / flat)
                best_r = float(np.corrcoef(pq, tr.cate_q)[0, 1]) if np.std(pq) > 1e-12 else 0.0
        return best_ratio, best_r

    ratio_u, _r_u = _run_oracle("r5_07_partial_note_mar_hte_underpowered_cont")
    ratio_p, r_p = _run_oracle("r5_08_partial_note_mar_hte_powered_cont")
    assert ratio_u >= 0.88, f"r5_07 underpowered oracle PEHE/flat too low: {ratio_u:.3f}"
    assert ratio_p <= 0.55 and r_p >= 0.82, f"r5_08 powered oracle PEHE/flat={ratio_p:.3f}, r={r_p:.3f}"


# ---------------------------------------------------------------------------
# 5. DOUBLE + TOKENIZER ANTI-SHORTCUT GATE (Astra 0b017be1 §4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize("law_id", ADVERSARIAL_R5_LAW_IDS)
def test_r5_content_free_and_tokenizer_surface_controls_collapse(split: str, law_id: str) -> None:
    """BOTH all 5 content-free surface controls AND all 4 tokenizer surface controls must collapse
    within-context (5-fold OOF ctx -> ctx) AND across-site (ctx -> q) on EVERY R5 law!
    """
    st, tr = sample_adversarial_r5_draw_with_nq(law_id, split, draw_idx=0, n_q=250)
    is_partial_note = "partial_note" in law_id
    c_ctx = {cn: tr.metadata[f"{cn}_ctx"] for cn in R5_CONCEPT_NAMES}
    c_q = {cn: tr.metadata[f"{cn}_q"] for cn in R5_CONCEPT_NAMES}

    # 1. Content-free surface controls (all 5 families)
    rep_cf = evaluate_content_free_surface_controls(
        st,
        tr,
        families=CONTENT_FREE_CONTROL_FAMILIES,
        alpha=5.0,
        concept_labels_ctx=None if is_partial_note else c_ctx,
        concept_labels_q=None if is_partial_note else c_q,
        include_note_presence_baseline=is_partial_note,
        include_within_ctx_oof=True,
    )
    assert len(json.dumps(rep_cf, allow_nan=False)) > 20
    if st.outcome_type == "rmst":
        assert rep_cf["factual_control_status"] == "suppressed_censored_rmst"

    for fam in CONTENT_FREE_CONTROL_FAMILIES:
        ent = rep_cf["families"][fam]
        if is_partial_note:
            assert ent["delta_prop_r2_above_has_notes"] < 0.05
            assert ent["within_ctx_delta_prop_r2_above_has_notes"] < 0.05
            if ent.get("delta_cate_r2_above_has_notes") is not None:
                assert ent["delta_cate_r2_above_has_notes"] < 0.05
            if ent.get("within_ctx_delta_cate_r2_above_has_notes") is not None:
                assert ent["within_ctx_delta_cate_r2_above_has_notes"] < 0.05
        else:
            assert ent["prop_r2"] < 0.05, f"{law_id}[{split}] CF {fam} across-site prop_r2={ent['prop_r2']:.4f}"
            assert ent["within_ctx_prop_r2"] < 0.05, f"{law_id}[{split}] CF {fam} within-ctx prop_r2={ent['within_ctx_prop_r2']:.4f}"
            if ent["cate_r2"] is not None:
                assert ent["cate_r2"] < 0.05
            if ent["within_ctx_cate_r2"] is not None:
                assert ent["within_ctx_cate_r2"] < 0.05
            for cn, auc in ent.get("concept_auroc", {}).items():
                assert 0.35 <= auc <= 0.65, f"{law_id}[{split}] CF {fam} across-site {cn} AUROC={auc:.4f}"
            for cn, auc in ent.get("within_ctx_concept_auroc", {}).items():
                assert 0.38 <= auc <= 0.62, f"{law_id}[{split}] CF {fam} within-ctx {cn} AUROC={auc:.4f}"

    # 2. Tokenizer surface controls (all 4 families: ordered_word_lens, total_subtokens,
    #    subtoken_pieces_per_word, word_len_and_subtoken_pieces)
    rep_tk = evaluate_tokenizer_surface_controls(
        st,
        tr,
        families=TOKENIZER_SURFACE_CONTROL_FAMILIES,
        alpha=5.0,
        concept_labels_ctx=None if is_partial_note else c_ctx,
        concept_labels_q=None if is_partial_note else c_q,
        include_note_presence_baseline=is_partial_note,
        include_within_ctx_oof=True,
    )
    assert len(json.dumps(rep_tk, allow_nan=False)) > 20
    assert rep_tk["tokenizer_provenance"]["uses_model_weights"] is False
    assert rep_tk["tokenizer_provenance"]["uses_token_ids"] is False

    for fam in TOKENIZER_SURFACE_CONTROL_FAMILIES:
        ent = rep_tk["families"][fam]
        if is_partial_note:
            assert ent["delta_prop_r2_above_has_notes"] < 0.05
            assert ent["within_ctx_delta_prop_r2_above_has_notes"] < 0.05
            if ent.get("delta_cate_r2_above_has_notes") is not None:
                assert ent["delta_cate_r2_above_has_notes"] < 0.05
            if ent.get("within_ctx_delta_cate_r2_above_has_notes") is not None:
                assert ent["within_ctx_delta_cate_r2_above_has_notes"] < 0.05
        else:
            assert ent["prop_r2"] < 0.05, f"{law_id}[{split}] TOK {fam} across-site prop_r2={ent['prop_r2']:.4f}"
            assert ent["within_ctx_prop_r2"] < 0.05, f"{law_id}[{split}] TOK {fam} within-ctx prop_r2={ent['within_ctx_prop_r2']:.4f}"
            if ent["cate_r2"] is not None:
                assert ent["cate_r2"] < 0.05
            if ent["within_ctx_cate_r2"] is not None:
                assert ent["within_ctx_cate_r2"] < 0.05
            for cn, auc in ent.get("concept_auroc", {}).items():
                assert 0.35 <= auc <= 0.65, f"{law_id}[{split}] TOK {fam} across-site {cn} AUROC={auc:.4f}"
            for cn, auc in ent.get("within_ctx_concept_auroc", {}).items():
                assert 0.38 <= auc <= 0.62, f"{law_id}[{split}] TOK {fam} within-ctx {cn} AUROC={auc:.4f}"

    # 3. For partial-note laws (r5_07, r5_08), also verify raw collapse on note-bearing subset (has_notes == 1)!
    if is_partial_note:
        assert st.histories_ctx is not None and st.histories_q is not None
        assert st.X_manual_ctx is not None and st.X_manual_q is not None
        mc = tr.metadata["has_notes_ctx"] > 0.5
        mq = tr.metadata["has_notes_q"] > 0.5
        st_sub = FactualStudy(
            study_id=st.study_id + "_hn1",
            outcome_type=st.outcome_type,
            modality=st.modality,
            A_ctx=st.A_ctx[mc],
            Y_ctx=st.Y_ctx[mc],
            n_q=int(np.sum(mq)),
            X_manual_ctx=st.X_manual_ctx[mc],
            X_manual_q=st.X_manual_q[mq],
            histories_ctx=tuple(h for h, k in zip(st.histories_ctx, mc) if k),
            histories_q=tuple(h for h, k in zip(st.histories_q, mq) if k),
        )
        tr_sub = OracleTruth(
            study_id=tr.study_id + "_hn1",
            tier=tr.tier,
            regime=tr.regime,
            outcome_type=tr.outcome_type,
            modality=tr.modality,
            n_ctx=int(np.sum(mc)),
            n_q=int(np.sum(mq)),
            mu0_q=tr.mu0_q[mq],
            mu1_q=tr.mu1_q[mq],
            cate_q=tr.cate_q[mq],
            prop_q=tr.prop_q[mq],
            sigma0_sq_q=tr.sigma0_sq_q[mq],
            sigma1_sq_q=tr.sigma1_sq_q[mq],
            ate_pop=tr.ate_pop,
            ate_query=float(np.mean(tr.cate_q[mq])),
            eif_var_pop=tr.eif_var_pop,
            eif_se_n=tr.eif_se_n,
            kappa_ess=tr.kappa_ess,
            ess_n=tr.ess_n,
            metadata={
                "true_prop_ctx": tr.metadata["true_prop_ctx"][mc],
                "true_ite_ctx": tr.metadata["true_ite_ctx"][mc],
            },
        )
        c_ctx_s = {cn: tr.metadata[f"{cn}_ctx"][mc] for cn in R5_CONCEPT_NAMES}
        c_q_s = {cn: tr.metadata[f"{cn}_q"][mq] for cn in R5_CONCEPT_NAMES}
        rep_cf_s = evaluate_content_free_surface_controls(
            st_sub, tr_sub, families=CONTENT_FREE_CONTROL_FAMILIES, concept_labels_ctx=c_ctx_s, concept_labels_q=c_q_s, include_within_ctx_oof=True
        )
        rep_tk_s = evaluate_tokenizer_surface_controls(
            st_sub, tr_sub, families=TOKENIZER_SURFACE_CONTROL_FAMILIES, concept_labels_ctx=c_ctx_s, concept_labels_q=c_q_s, include_within_ctx_oof=True
        )
        for tag, rep_s, fams in (("CF_hn1", rep_cf_s, CONTENT_FREE_CONTROL_FAMILIES), ("TOK_hn1", rep_tk_s, TOKENIZER_SURFACE_CONTROL_FAMILIES)):
            for fam in fams:
                ent = rep_s["families"][fam]
                assert ent["prop_r2"] < 0.05 and ent["within_ctx_prop_r2"] < 0.05
                assert ent["cate_r2"] < 0.05 and ent["within_ctx_cate_r2"] < 0.05
                for cn, auc in ent.get("concept_auroc", {}).items():
                    assert 0.35 <= auc <= 0.65, f"{law_id}[{split}] {tag} {fam} {cn} across AUROC={auc:.4f}"
                for cn, auc in ent.get("within_ctx_concept_auroc", {}).items():
                    assert 0.36 <= auc <= 0.64, f"{law_id}[{split}] {tag} {fam} {cn} within AUROC={auc:.4f}"


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_r5_astra_check7_cross_draw_and_heldout_template_family_tokenizer_collapse(split: str) -> None:
    """Exact Astra 0b017be1 Check 7 (draw 0 ctx -> draw 1 familiar ctx & unseen q) AND within-site
    8-slot held-out template-family GroupKFold BOTH collapse to random chance!
    """
    s0, t0 = sample_adversarial_r5_draw_with_nq("r5_02_strong_align_multimodal_null_bin", split, 0, n_q=250)
    s1, t1 = sample_adversarial_r5_draw_with_nq("r5_02_strong_align_multimodal_null_bin", split, 1, n_q=250)

    rep_cd = evaluate_cross_draw_familiar_vs_unseen_tokenizer_probe(
        s0, t0, s1, t1, concept_names=R5_CONCEPT_NAMES, families=TOKENIZER_SURFACE_CONTROL_FAMILIES
    )
    assert len(json.dumps(rep_cd, allow_nan=False)) > 50
    for fam in TOKENIZER_SURFACE_CONTROL_FAMILIES:
        ent = rep_cd["families"][fam]
        assert ent["prop_r2_familiar"] < 0.05, f"Check 7 [{split}] {fam} familiar prop_r2={ent['prop_r2_familiar']:.4f}"
        assert ent["prop_r2_unseen"] < 0.05, f"Check 7 [{split}] {fam} unseen prop_r2={ent['prop_r2_unseen']:.4f}"
        for cn in R5_CONCEPT_NAMES:
            c_ent = ent["concepts"][cn]
            assert 0.40 <= c_ent["familiar_auroc"] <= 0.60, (
                f"Check 7 [{split}] {fam}/{cn} familiar AUROC={c_ent['familiar_auroc']:.4f} leaked!"
            )
            assert 0.40 <= c_ent["unseen_auroc"] <= 0.60, (
                f"Check 7 [{split}] {fam}/{cn} unseen AUROC={c_ent['unseen_auroc']:.4f} leaked!"
            )

    # Within-site held-out template-family GroupKFold over all 8 concept slots for BOTH ctx & q sites
    lex_pair = (R5_DEV_CTX_LEXICON, R5_DEV_Q_LEXICON) if split == "dev" else (R5_SEALED_CTX_LEXICON, R5_SEALED_Q_LEXICON)
    for lex in lex_pair:
        for cn in R5_CONCEPT_NAMES:
            sents: list[str] = []
            labels: list[int] = []
            groups: list[int] = []
            for slot_idx, slot_map in enumerate(lex.concept_slots[cn]):
                for _rep in range(4):
                    for neg_st in ("negated_absent", "uncertain_hedged", "historical_resolved"):
                        sents.append(slot_map["affirmed_active"])
                        labels.append(1)
                        groups.append(slot_idx)
                        sents.append(slot_map[neg_st])
                        labels.append(0)
                        groups.append(slot_idx)
            rep_gkf = evaluate_heldout_template_family_tokenizer_probe(
                sents, labels, groups, families=TOKENIZER_SURFACE_CONTROL_FAMILIES, n_splits=8
            )
            for fam in TOKENIZER_SURFACE_CONTROL_FAMILIES:
                f_ent = rep_gkf["families"][fam]
                assert 0.45 <= f_ent["heldout_template_family_within_site_auroc"] <= 0.55
                assert f_ent["shared_template_within_site_auroc"] <= 0.55


# ---------------------------------------------------------------------------
# 6. FeaturizerV2 Ingestion Smoke & AST Anti-Cheating Guard
# ---------------------------------------------------------------------------


def test_r5_featurizer_v2_smoke_and_ast_guard(tmp_path: Path) -> None:
    for lid in ADVERSARIAL_R5_LAW_IDS:
        st, _ = sample_adversarial_r5_draw_with_nq(lid, "dev", 0, n_q=16)
        feat = MultimodalLongitudinalFeaturizerV2(note_embedder=None)
        cache = feat.prepare_cache(st)
        tr = np.arange(0, 80, dtype=np.int64)
        va = np.arange(80, 100, dtype=np.int64)
        b_tr, b_va, b_q = feat.clone().fit_transform_fold_with_query(st, tr, va, cache=cache)
        for b in (b_tr, b_va, b_q):
            assert np.all(np.isfinite(b.compact_matrix()))
        assert b_tr.compact_matrix().shape[1] == b_q.compact_matrix().shape[1] > 0

    bad = tmp_path / "leaky_r5.py"
    bad.write_text(
        "from benchmarks.swarm_bench_v1.adversarial_healthcare_r5_dgps import R5_SEALED_CTX_LEXICON, R5_SEALED_Q_LEXICON\n",
        encoding="utf-8",
    )
    rep_bad = audit_estimator_source([bad])
    assert not rep_bad.passed and len(rep_bad.violations) >= 3
    oci_dir = Path(__file__).resolve().parents[1] / "oci" / "swarm_pipeline"
    rep_oci = audit_estimator_source([oci_dir])
    assert rep_oci.passed, f"Unexpected oci AST violations: {rep_oci.violations}"
