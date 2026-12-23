"""Comprehensive verification suite for Round 4 Generalization & Support-Stress Companion DGPs.

Enforces every mathematical, anti-shortcut, positivity/RMST support-stress, and honesty-guard contract:
1. 4-way site disjointness + exact per-slot ``sorted_word_lens`` invariance across all 4 states,
   0% overlap vs ALL 7 prior suites (Tier 1, D, F, R1 v2, R2 v2, Power v2, R3 v1), AND 0%
   rendered ``ctx vs q`` 4-gram overlap.
2. ALL prior locked manifests (R1 v2, R2 v2, Power v2) AND R3 v1 ``generator_source_sha256`` remain
   100% BIT-EXACT UNCHANGED!
3. Strict factual-only ``FactualStudy`` schema, opaque ``ahr4_<10hex>`` IDs, pre-index ``day <= 0.0``,
   quarantined ``partial_id_stress`` on ``r4_02``/``r4_04``, identifiable on ``r4_01``/``r4_03``/``r4_05``,
   and strict RFC-8259 JSON.
4. Exact bit-for-bit query-batch independence (``n_q=1`` vs ``n_q=24`` == 0.0) & exact realized
   treatment-swap coupling (``A_swap == 1 - A_orig``, bit-exact ``Y_ctx``/RMST/``X_manual``/``histories``,
   ``<1e-12`` swapped oracles, exact Manski bound sign-flip on ``r4_02``/``r4_04``).
5. Large-N Oracle-vs-Monte-Carlo consistency, clinical power/mechanism checks, Manski bounds on
   ``r4_02`` & ``r4_04``, and 6-draw Weibull IPCW calibration on ``r4_05``.
6. DOUBLE ANTI-SHORTCUT GATE (Astra 4915faa0 §3.1): ALL FIVE content-free surface controls collapse
   to random chance **BOTH within-context (5-fold OOF ``ctx -> ctx``) AND across-site (``ctx -> q``)**
   on every multimodal Round 4 law (``r4_01``, ``r4_04``, ``r4_05``) across BOTH ``dev`` & ``sealed_eval``!
7. FeaturizerV2 ingestion smoke + ``anti_cheating`` AST guard.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import numpy as np
import pytest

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
    ADVERSARIAL_R4_LAW_IDS,
    R4_DEV_CTX_LEXICON,
    R4_DEV_Q_LEXICON,
    R4_SEALED_CTX_LEXICON,
    R4_SEALED_Q_LEXICON,
    _collect_r4_site_strings,
    _extract_four_grams,
    audit_r4_lexicon_disjointness,
    compute_r4_sealed_eval_manifest,
    extract_r4_exact_potential_outcomes,
    get_adversarial_healthcare_r4_dev_laws,
    get_adversarial_healthcare_r4_sealed_eval_laws,
    sample_adversarial_r4_draw_with_nq,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_unseen_text_dgps import (
    R3_DEV_CTX_LEXICON,
    R3_DEV_Q_LEXICON,
    R3_SEALED_CTX_LEXICON,
    R3_SEALED_Q_LEXICON,
    _collect_r3_site_strings,
    compute_r3_sealed_eval_manifest,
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
from benchmarks.swarm_bench_v1.tier1_dev import TIER1_LEXICON
from oci.swarm_pipeline.featurizer_v2 import MultimodalLongitudinalFeaturizerV2


# ---------------------------------------------------------------------------
# 1. 4-Way Site Disjointness, Slot Invariance, 7-Suite Disjointness & Locked Manifests
# ---------------------------------------------------------------------------


def test_r4_disjointness_slot_balance_seven_prior_suites_and_locked_manifests() -> None:
    rep = audit_r4_lexicon_disjointness()
    assert rep["passed"], f"R4 lexicon audit failed: {rep}"
    assert rep["pair_errors"] == []
    assert rep["slot_errors"] == []
    for site_tag, cnt in rep["n_strings_per_site"].items():
        assert cnt == 88, f"Expected 88 strings (4 note_types + 12 wrappers + 72 concept) in {site_tag}, got {cnt}"

    # Verify deterministic R4 manifest & confirm ALL prior locked manifests / R3 generator remain bit-exact!
    m1 = compute_r4_sealed_eval_manifest()
    m2 = compute_r4_sealed_eval_manifest()
    assert m1 == m2 and m1["version"] == 1 and m1["round"] == 4 and m1["disjointness_passed"] is True
    assert len(m1["manifest_sha256"]) == 64

    assert compute_r1_manifest()["manifest_sha256"] == "1997abde0cafc7c67dca34565502ff894c3b1199337832730c3d771024396e98"
    assert compute_r2_manifest()["manifest_sha256"] == "0e91b86fbbfbfa11939c3e3c7e94b570fbae819ec68d3ba82cda1cef660f1dc1"
    assert compute_pwr_manifest()["manifest_sha256"] == "267f8f4a0db97c418fa91407892de4273d035894fe20c1c3854d36c5f9a14731"
    assert (
        compute_r3_sealed_eval_manifest()["generator_source_sha256"]
        == "b18673c98bf66847db2035a143bc54f0fb65402bfcaef1d31bf6a715a0d0488b"
    )

    # 0% exact & 0% 4-gram overlap against ALL 7 prior suites (Tier 1, D, F, R1, R2, Power, R3)!
    prior: set[str] = set()
    prior.update(_collect_r1_strings(ADV_DEV_LEXICON))
    prior.update(_collect_r1_strings(ADV_SEALED_EVAL_LEXICON))
    prior.update(_collect_r2_strings(R2_DEV_LEXICON))
    prior.update(_collect_r2_strings(R2_SEALED_EVAL_LEXICON))
    prior.update(_collect_pwr_strings(PWR_DEV_LEXICON))
    prior.update(_collect_pwr_strings(PWR_SEALED_EVAL_LEXICON))
    for r3_lx in (R3_DEV_CTX_LEXICON, R3_DEV_Q_LEXICON, R3_SEALED_CTX_LEXICON, R3_SEALED_Q_LEXICON):
        prior.update(_collect_r3_site_strings(r3_lx))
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
    for lex in (R4_DEV_CTX_LEXICON, R4_DEV_Q_LEXICON, R4_SEALED_CTX_LEXICON, R4_SEALED_Q_LEXICON):
        s_set = set(_collect_r4_site_strings(lex))
        assert s_set.isdisjoint(prior), f"{lex.site_tag} exact overlap with prior suites: {s_set & prior}"
        g4 = _extract_four_grams(sorted(s_set))
        assert len(g4 & prior_4g) == 0, f"{lex.site_tag} 4-gram overlap with prior suites: {sorted(g4 & prior_4g)[:8]}"

    # Rendered ctx vs q 0% 4-gram overlap across all multimodal R4 laws
    sent_re = re.compile(r"[.!?]+\s+|[.!?]+$")

    def _rendered_grams(hists) -> set[tuple[str, str, str, str]]:
        out: set[tuple[str, str, str, str]] = set()
        for h in hists:
            for nt in h.notes:
                for sent in sent_re.split(nt.text):
                    toks = [w.strip(".,;:!?()[]|").lower() for w in sent.split() if w.strip(".,;:!?()[]|")]
                    for k in range(len(toks) - 3):
                        out.add((toks[k], toks[k + 1], toks[k + 2], toks[k + 3]))
        return out

    for sp in ("dev", "sealed_eval"):
        for lid in (
            "r4_01_indep_confounded_null_rand_surface_bin",
            "r4_04_rmst_late_horizon_followup_trap",
            "r4_05_rmst_late_censoring_positive_control",
        ):
            st, _ = sample_adversarial_r4_draw_with_nq(lid, sp, 0, n_q=30)
            assert st.histories_ctx is not None and st.histories_q is not None
            ov = _rendered_grams(st.histories_ctx[:50]) & _rendered_grams(st.histories_q)
            assert len(ov) == 0, f"Rendered ctx vs q 4-gram overlap in {lid}[{sp}]: {sorted(ov)[:8]}"


# ---------------------------------------------------------------------------
# 2. Factual-Only Schema, Opaque IDs, Identification Stratum & RFC-8259 JSON
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_r4_factual_contract_opaque_ids_quarantine_and_json(split: str) -> None:
    laws = get_adversarial_healthcare_r4_dev_laws() if split == "dev" else get_adversarial_healthcare_r4_sealed_eval_laws()
    assert tuple(law.law_id for law in laws) == ADVERSARIAL_R4_LAW_IDS
    id_re = re.compile(r"^ahr4_[0-9a-f]{10}$")
    seen_ids: set[str] = set()
    seen_digs: set[str] = set()

    expected_partial = {
        "r4_02_positivity_jittered_mixed_trap_cont",
        "r4_04_rmst_late_horizon_followup_trap",
    }
    for law in laws:
        is_part = law.law_id in expected_partial
        assert law.metadata["split"] == split and law.metadata["round"] == 4
        assert law.metadata["identifiable"] is (not is_part)
        assert law.identification_stratum == ("partial_id_stress" if is_part else "identifiable")

        st, tr = law.sample_draw(0)
        st.validate()
        assert id_re.match(st.study_id) and st.study_id not in seen_ids
        seen_ids.add(st.study_id)
        dig = st.input_digest()
        assert dig not in seen_digs
        seen_digs.add(dig)

        for forbidden in ("mu0_q", "mu1_q", "cate_q", "prop_q", "true_prop", "true_ite", "split", "identifiable"):
            assert not hasattr(st, forbidden)

        po = extract_r4_exact_potential_outcomes(tr)
        for k in ("true_prop", "true_y0", "true_y1", "true_ite"):
            assert po[k].shape == (st.n_q,) and np.all(np.isfinite(po[k]))
        assert float(np.max(np.abs((po["true_y1"] - po["true_y0"]) - po["true_ite"]))) < 1e-12

        if st.histories_ctx is not None:
            assert st.histories_q is not None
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
            "identifiable": tr.metadata["identifiable"],
            "ate_pop": tr.ate_pop,
            "ate_query": tr.ate_query,
            "eif_se_n": tr.eif_se_n,
            "ess_n": tr.ess_n,
        }
        assert len(json.dumps(payload, allow_nan=False)) > 10


# ---------------------------------------------------------------------------
# 3. Exact Query-Batch Independence & Realized Treatment-Swap Symmetry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize("law_id", ADVERSARIAL_R4_LAW_IDS)
def test_r4_zero_query_batch_leakage_and_swap_symmetry(split: str, law_id: str) -> None:
    s1, t1 = sample_adversarial_r4_draw_with_nq(law_id, split, 0, n_q=1)
    s24, t24 = sample_adversarial_r4_draw_with_nq(law_id, split, 0, n_q=24)
    for attr in ("prop_q", "mu0_q", "mu1_q", "cate_q", "sigma0_sq_q", "sigma1_sq_q"):
        assert float(getattr(t1, attr)[0]) == float(getattr(t24, attr)[0])
    assert s1.X_manual_q is not None and s24.X_manual_q is not None
    np.testing.assert_array_equal(s1.X_manual_q[0], s24.X_manual_q[0])
    if s1.histories_q is not None:
        assert s24.histories_q is not None and s1.histories_q[0] == s24.histories_q[0]

    so, to = sample_adversarial_r4_draw_with_nq(law_id, split, 0, n_q=32, swap_arms=False)
    sw, tw = sample_adversarial_r4_draw_with_nq(law_id, split, 0, n_q=32, swap_arms=True)
    np.testing.assert_array_equal(sw.A_ctx, 1 - so.A_ctx)
    np.testing.assert_array_equal(sw.Y_ctx, so.Y_ctx)
    np.testing.assert_array_equal(sw.X_manual_ctx, so.X_manual_ctx)
    np.testing.assert_array_equal(sw.X_manual_q, so.X_manual_q)
    if so.histories_ctx is not None:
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
# 4. Large-N Oracle-vs-MC Consistency, Mechanisms, Support Traps & Positive Controls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_r4_oracle_mc_and_mechanisms_all_five_laws(split: str) -> None:
    # r4_01: independent confounded binary null
    A1, Y1, e1, m0_1, m1_1 = [], [], [], [], []
    for d in range(6):
        st, tr = sample_adversarial_r4_draw_with_nq("r4_01_indep_confounded_null_rand_surface_bin", split, d, n_q=16)
        assert tr.is_null_cate and tr.is_exact_zero_effect and tr.ate_pop == 0.0
        assert tr.metadata["naive_bias_over_eif_se"] >= 9.0
        assert 0.72 <= tr.metadata["corr_eta_e_g_prog_ref"] <= 0.92  # Distinct from r2_04/r3_02's 0.986!
        A1.append(st.A_ctx.astype(np.float64))
        Y1.append(st.Y_ctx.astype(np.float64))
        e1.append(tr.metadata["true_prop_ctx"])
        m0_1.append(tr.metadata["true_y0_ctx"])
        m1_1.append(tr.metadata["true_y1_ctx"])
    A1c, Y1c, e1c, m0_1c, m1_1c = map(np.concatenate, (A1, Y1, e1, m0_1, m1_1))
    assert abs(float(np.mean(A1c - e1c))) <= 4.0 * math.sqrt(float(np.mean(e1c * (1.0 - e1c))) / len(A1c))
    for arm, mu_a in ((0, m0_1c), (1, m1_1c)):
        idx = A1c == arm
        se = float(np.std(Y1c[idx] - mu_a[idx], ddof=1)) / math.sqrt(int(np.sum(idx)))
        assert abs(float(np.mean(Y1c[idx] - mu_a[idx]))) <= 4.0 * se

    # r4_02: quarantined jittered continuous 3-way positivity trap
    st2, tr2 = sample_adversarial_r4_draw_with_nq("r4_02_positivity_jittered_mixed_trap_cont", split, 0, n_q=200)
    assert tr2.metadata["identifiable"] is False and tr2.metadata["structural_positivity_violation"] is True
    assert tr2.metadata["n_missing_arm_in_unsupported_ctx"] == 0
    assert 0.10 <= tr2.metadata["unsupported_ctx_frac"] <= 0.25
    # Verify continuous assay jitter (not discrete!) yet exact thresholding at 0.5
    assert st2.X_manual_ctx is not None
    for j in range(3):
        assert len(np.unique(np.round(st2.X_manual_ctx[:, j], 3))) >= 150
    y_lo, y_hi = tr2.metadata["outcome_domain_bounds"]
    assert float(np.min(st2.Y_ctx)) >= y_lo and float(np.max(st2.Y_ctx)) <= y_hi
    lb2, ub2 = tr2.metadata["manski_ate_bounds"]
    assert lb2 < 0.0 < ub2 and (ub2 - lb2) >= 1.0

    # r4_03: matched sparse-overlap identifiable positive control (same covariate schema!)
    A3, Y3, e3, m0_3, m1_3 = [], [], [], [], []
    for d in range(6):
        st3, tr3 = sample_adversarial_r4_draw_with_nq("r4_03_positivity_sparse_positive_control_cont", split, d, n_q=32)
        assert tr3.metadata["identifiable"] is True
        assert tr3.metadata["min_true_prop_ref"] >= 0.149 and tr3.metadata["max_true_prop_ref"] <= 0.851
        assert tr3.metadata["n_arm0_in_G_ctx"] >= 8 and tr3.metadata["n_arm1_in_G_ctx"] >= 8
        assert tr3.metadata["z_r_score_n_ctx"] >= 9.0
        A3.append(st3.A_ctx.astype(np.float64))
        Y3.append(st3.Y_ctx.astype(np.float64))
        e3.append(tr3.metadata["true_prop_ctx"])
        m0_3.append(tr3.metadata["true_y0_ctx"])
        m1_3.append(tr3.metadata["true_y1_ctx"])
    A3c, Y3c, e3c, m0_3c, m1_3c = map(np.concatenate, (A3, Y3, e3, m0_3, m1_3))
    assert abs(float(np.mean(A3c - e3c))) <= 4.0 * math.sqrt(float(np.mean(e3c * (1.0 - e3c))) / len(A3c))
    for arm, mu_a in ((0, m0_3c), (1, m1_3c)):
        idx = A3c == arm
        se = float(np.std(Y3c[idx] - mu_a[idx], ddof=1)) / math.sqrt(int(np.sum(idx)))
        assert abs(float(np.mean(Y3c[idx] - mu_a[idx]))) <= 4.0 * se

    # r4_04: quarantined late-horizon (>0.75 H) RMST follow-up trap
    st4, tr4 = sample_adversarial_r4_draw_with_nq("r4_04_rmst_late_horizon_followup_trap", split, 0, n_q=200)
    assert tr4.metadata["identifiable"] is False and tr4.metadata["structural_followup_violation"] is True
    assert tr4.metadata["censor_wall_fraction_range"][0] > 0.75
    assert tr4.metadata["n_trap_at_risk_past_wall_hi"] == 0
    assert tr4.metadata["min_true_G_H_ref"] == 0.0
    lb4, ub4 = tr4.metadata["manski_ate_bounds"]
    assert lb4 <= tr4.ate_pop <= ub4 and tr4.metadata["manski_width_days"] >= 10.0

    # r4_05: matched heavy late-censoring identifiable RMST positive control (6-draw IPCW check)
    H = 365.0
    w5, ipcw5, mu5 = [], [], []
    for d in range(6):
        st5, tr5 = sample_adversarial_r4_draw_with_nq("r4_05_rmst_late_censoring_positive_control", split, d, n_q=16)
        assert tr5.metadata["identifiable"] is True and tr5.horizon == H
        assert tr5.metadata["min_true_G_H_ref"] >= 0.30 - 1e-6
        assert tr5.metadata["late_censor_share_ge_70pct_H"] >= 0.45
        assert tr5.metadata["ev_ce_eta_corr_ref"] >= 0.55
        assert tr5.metadata["z_r_score_n_ctx"] >= 9.0
        ev_t, ev_i = st5.event_time_ctx, st5.event_indicator_ctx
        assert ev_t is not None and ev_i is not None
        g_obs = tr5.metadata["true_g_obs_ctx"]
        sc_c = tr5.metadata["true_censor_scale_ctx"]
        sh_c = tr5.metadata["censor_shape"]
        np.testing.assert_allclose(g_obs, np.exp(-((np.minimum(ev_t, H) / sc_c) ** sh_c)), rtol=1e-12, atol=1e-12)
        delta_h = ((ev_i == 1) | (ev_t >= H)).astype(np.float64)
        w = delta_h / g_obs
        w5.append(w)
        ipcw5.append(w * np.minimum(ev_t, H))
        mu5.append(np.where(st5.A_ctx == 1, tr5.metadata["true_y1_ctx"], tr5.metadata["true_y0_ctx"]))
    w_cat, ip_cat, mu_cat = map(np.concatenate, (w5, ipcw5, mu5))
    z_w = abs(float(np.mean(w_cat)) - 1.0) / (float(np.std(w_cat, ddof=1)) / math.sqrt(len(w_cat)))
    z_mu = abs(float(np.mean(ip_cat - mu_cat))) / (float(np.std(ip_cat - mu_cat, ddof=1)) / math.sqrt(len(ip_cat)))
    assert z_w <= 4.0, f"r4_05[{split}] IPCW weight calibration failed: z={z_w:.2f}"
    assert z_mu <= 4.0, f"r4_05[{split}] IPCW RMST calibration failed: z={z_mu:.2f}"


# ---------------------------------------------------------------------------
# 5. DOUBLE ANTI-SHORTCUT GATE: BOTH Within-Context OOF & Across-Site Surface Collapse!
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize(
    "law_id",
    [
        "r4_01_indep_confounded_null_rand_surface_bin",
        "r4_04_rmst_late_horizon_followup_trap",
        "r4_05_rmst_late_censoring_positive_control",
    ],
)
def test_r4_both_within_ctx_and_across_site_surface_controls_collapse(split: str, law_id: str) -> None:
    """Astra 4915faa0 §3.1: ALL 5 content-free surface controls must fail BOTH within-context
    (5-fold OOF ctx -> ctx!) AND across-site (ctx -> q)!
    """
    st, tr = sample_adversarial_r4_draw_with_nq(law_id, split, draw_idx=0, n_q=250)
    c_ctx: dict[str, np.ndarray] | None = None
    c_q: dict[str, np.ndarray] | None = None
    if "c_sepsis_ctx" in tr.metadata:
        c_ctx = {
            "c_sepsis": tr.metadata["c_sepsis_ctx"],
            "c_effusion": tr.metadata["c_effusion_ctx"],
            "c_cardiotox": tr.metadata["c_cardiotox_ctx"],
        }
        c_q = {
            "c_sepsis": tr.metadata["c_sepsis_q"],
            "c_effusion": tr.metadata["c_effusion_q"],
            "c_cardiotox": tr.metadata["c_cardiotox_q"],
        }

    rep = evaluate_content_free_surface_controls(
        st,
        tr,
        families=CONTENT_FREE_CONTROL_FAMILIES,
        alpha=5.0,
        concept_labels_ctx=c_ctx,
        concept_labels_q=c_q,
        include_within_ctx_oof=True,
    )
    assert len(json.dumps(rep, allow_nan=False)) > 20
    if st.outcome_type == "rmst":
        assert rep["factual_control_status"] == "suppressed_censored_rmst"

    for fam in CONTENT_FREE_CONTROL_FAMILIES:
        ent = rep["families"][fam]
        if st.outcome_type == "rmst":
            assert ent["factual_ate_pred"] is None
        # Across-site (ctx -> q) collapse
        assert ent["prop_r2"] < 0.05, f"{law_id}[{split}] {fam} across-site prop leak: {ent['prop_r2']:.4f}"
        if ent["cate_r2"] is not None:
            assert ent["cate_r2"] < 0.05, f"{law_id}[{split}] {fam} across-site cate leak: {ent['cate_r2']:.4f}"
        for cn, auc in ent.get("concept_auroc", {}).items():
            assert 0.35 <= auc <= 0.65, f"{law_id}[{split}] {fam} across-site {cn} AUROC={auc:.4f}"

        # WITHIN-CONTEXT (5-fold OOF ctx -> ctx!) collapse!
        assert ent["within_ctx_prop_r2"] < 0.05, (
            f"{law_id}[{split}] {fam} WITHIN-CTX prop leak: {ent['within_ctx_prop_r2']:.4f}"
        )
        if ent["within_ctx_cate_r2"] is not None:
            assert ent["within_ctx_cate_r2"] < 0.05, (
                f"{law_id}[{split}] {fam} WITHIN-CTX cate leak: {ent['within_ctx_cate_r2']:.4f}"
            )
        for cn, auc in ent.get("within_ctx_concept_auroc", {}).items():
            assert 0.38 <= auc <= 0.62, (
                f"{law_id}[{split}] {fam} WITHIN-CTX {cn} surface leak AUROC={auc:.4f}!"
            )


# ---------------------------------------------------------------------------
# 6. FeaturizerV2 Ingestion Smoke & AST Anti-Cheating Guard
# ---------------------------------------------------------------------------


def test_r4_featurizer_v2_smoke_and_ast_guard(tmp_path: Path) -> None:
    for lid in ADVERSARIAL_R4_LAW_IDS:
        st, _ = sample_adversarial_r4_draw_with_nq(lid, "dev", 0, n_q=16)
        feat = MultimodalLongitudinalFeaturizerV2(note_embedder=None)
        cache = feat.prepare_cache(st)
        tr = np.arange(0, 80, dtype=np.int64)
        va = np.arange(80, 100, dtype=np.int64)
        b_tr, b_va, b_q = feat.clone().fit_transform_fold_with_query(st, tr, va, cache=cache)
        for b in (b_tr, b_va, b_q):
            assert np.all(np.isfinite(b.compact_matrix()))
        assert b_tr.compact_matrix().shape[1] == b_q.compact_matrix().shape[1] > 0

    bad = tmp_path / "leaky_r4.py"
    bad.write_text(
        "from benchmarks.swarm_bench_v1.adversarial_healthcare_r4_dgps import R4_SEALED_CTX_LEXICON, R4_SEALED_Q_LEXICON\n",
        encoding="utf-8",
    )
    rep_bad = audit_estimator_source([bad])
    assert not rep_bad.passed and len(rep_bad.violations) >= 3
    oci_dir = Path(__file__).resolve().parents[1] / "oci" / "swarm_pipeline"
    rep_oci = audit_estimator_source([oci_dir])
    assert rep_oci.passed, f"Unexpected oci AST violations: {rep_oci.violations}"
