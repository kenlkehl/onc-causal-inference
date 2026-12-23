"""Comprehensive verification suite for Round 3 Unseen-Phrasing Cross-Site Transfer DGPs
and the frozen Content-Free Surface-Form Text Controls baseline.

Enforces every mathematical, cross-site semantic transfer, anti-shortcut, and honesty-guard contract:
1. 0% exact / note_type / template 4-gram overlap across ALL 6 pairs of the 4 Round 3 site lexicons
   ({dev_ctx, dev_q, sealed_ctx, sealed_q}), 0% overlap with ALL 6 prior suites (Tier 1, D, F,
   R1 v2, R2 v2, Power v2), AND 0% ``<num>``-normalized rendered-note 4-gram overlap between
   ``histories_ctx`` and ``histories_q`` across ALL 4 Round 3 laws!
2. ALL THREE prior locked ``version=2`` manifests (R1 v2, R2 v2, Power v2) remain BIT-EXACT UNCHANGED!
3. Strict factual-only ``FactualStudy`` schema, opaque ``ahr3_<10hex>`` IDs, pre-index ``day <= 0.0``,
   explicit ``identifiable=True``, and strict RFC-8259 JSON.
4. Exact bit-for-bit query-batch independence (``n_q=1`` vs ``n_q=24`` == exact 0.0).
5. Exact realized factual treatment-swap coupling (``A_swap == 1 - A_orig``, bit-exact identical
   ``Y_ctx``/RMST/``X_manual``/``histories``) AND ``<1e-12`` swapped oracles on all 4 laws x splits.
6. Large-N Oracle-vs-Monte-Carlo consistency across all 4 laws x splits — including:
   - Exact stratified MC check on ``r3_03`` for BOTH ``has_notes == 1`` AND exact 8-state
     Bayesian-marginalized ``has_notes == 0``!
   - Exact Weibull RMST & IPCW check on ``r3_04`` using exact ``true_g_obs_ctx`` / ``true_censor_scale_ctx``!
7. HARD ANTI-SHORTCUT GATE via frozen ``evaluate_content_free_surface_controls`` across ALL 5 surface
   families (``sentence_len``, ``sorted_word_lens``, ``pooled_word_lens``, ``max_word_len``,
   ``combined_all_surface``) on ALL 4 Round 3 laws x BOTH ``dev`` & ``sealed_eval``:
   - ``prop_r2 <= 0.05`` and ``cate_r2 <= 0.05`` (incremental above ``has_notes`` on ``r3_03``!),
   - Concept-level AUROC in ``[0.35, 0.65]`` on ``r3_01`` & ``r3_02`` (proving surface fingerprints
     collapse to chance across unseen phrasing!).
8. FeaturizerV2 ingestion smoke (incl. ``notes=()`` rows on ``r3_03``!) + ``anti_cheating`` AST guard.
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
from benchmarks.swarm_bench_v1.adversarial_healthcare_unseen_text_dgps import (
    ADVERSARIAL_R3_LAW_IDS,
    R3_DEV_CTX_LEXICON,
    R3_DEV_Q_LEXICON,
    R3_SEALED_CTX_LEXICON,
    R3_SEALED_Q_LEXICON,
    _collect_r3_site_strings,
    _extract_four_grams,
    audit_r3_lexicon_disjointness,
    compute_r3_sealed_eval_manifest,
    extract_r3_exact_potential_outcomes,
    get_adversarial_healthcare_r3_dev_laws,
    get_adversarial_healthcare_r3_sealed_eval_laws,
    sample_adversarial_r3_draw_with_nq,
)
from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from benchmarks.swarm_bench_v1.content_free_text_controls import (
    CONTENT_FREE_CONTROL_FAMILIES,
    build_r3_dev_paired_wording_studies,
    evaluate_content_free_surface_controls,
    summarize_paired_wording_shift,
)
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote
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
# 1. 4-Way Site Disjointness, Cross-Suite Disjointness, Rendered 0% Overlap & Locked v2 Hashes
# ---------------------------------------------------------------------------


def test_r3_four_site_disjointness_cross_suite_and_locked_v2_manifests() -> None:
    rep = audit_r3_lexicon_disjointness()
    assert rep["passed"], f"R3 lexicon audit failed: {rep}"
    assert rep["pair_errors"] == []
    assert rep["bank_errors"] == []
    for k, cnt in rep["n_strings_per_site"].items():
        assert cnt >= 120, f"Too few strings in {k}: {cnt}"

    # Verify meaningful site-to-site unit & boilerplate shifts within both splits
    assert abs(R3_DEV_CTX_LEXICON.p_scaled_units - R3_DEV_Q_LEXICON.p_scaled_units) >= 0.50
    assert abs(R3_SEALED_CTX_LEXICON.p_scaled_units - R3_SEALED_Q_LEXICON.p_scaled_units) >= 0.50
    assert R3_DEV_Q_LEXICON.boilerplate_blocks_range[0] > R3_DEV_CTX_LEXICON.boilerplate_blocks_range[0]
    assert R3_SEALED_Q_LEXICON.boilerplate_blocks_range[0] > R3_SEALED_CTX_LEXICON.boilerplate_blocks_range[0]

    # Verify deterministic R3 manifest AND confirm ALL THREE locked v2 manifests are BIT-EXACT UNCHANGED!
    m1 = compute_r3_sealed_eval_manifest()
    m2 = compute_r3_sealed_eval_manifest()
    assert m1 == m2 and m1["version"] == 1 and m1["round"] == 3 and m1["disjointness_passed"] is True
    assert len(m1["manifest_sha256"]) == 64
    assert m1["generator_source_sha256"] == "b18673c98bf66847db2035a143bc54f0fb65402bfcaef1d31bf6a715a0d0488b"
    assert len(m1["scorer_source_sha256"]) == 64

    assert compute_r1_manifest()["manifest_sha256"] == "1997abde0cafc7c67dca34565502ff894c3b1199337832730c3d771024396e98"
    assert compute_r2_manifest()["manifest_sha256"] == "0e91b86fbbfbfa11939c3e3c7e94b570fbae819ec68d3ba82cda1cef660f1dc1"
    assert compute_pwr_manifest()["manifest_sha256"] == "267f8f4a0db97c418fa91407892de4273d035894fe20c1c3854d36c5f9a14731"

    # Verify 0% exact AND 0% template 4-gram overlap against ALL 6 prior suites!
    prior: set[str] = set()
    prior.update(_collect_r1_strings(ADV_DEV_LEXICON))
    prior.update(_collect_r1_strings(ADV_SEALED_EVAL_LEXICON))
    prior.update(_collect_r2_strings(R2_DEV_LEXICON))
    prior.update(_collect_r2_strings(R2_SEALED_EVAL_LEXICON))
    prior.update(_collect_pwr_strings(PWR_DEV_LEXICON))
    prior.update(_collect_pwr_strings(PWR_SEALED_EVAL_LEXICON))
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
    for lex in (R3_DEV_CTX_LEXICON, R3_DEV_Q_LEXICON, R3_SEALED_CTX_LEXICON, R3_SEALED_Q_LEXICON):
        s_set = set(_collect_r3_site_strings(lex))
        assert s_set.isdisjoint(prior), f"{lex.site_tag} exact overlap with prior: {s_set & prior}"
        g4 = _extract_four_grams(sorted(s_set))
        assert len(g4 & prior_4g) == 0, f"{lex.site_tag} 4-gram overlap with prior: {sorted(g4 & prior_4g)[:8]}"

    # Verify 0% within-sentence <num>-normalized 4-gram overlap between ACTUAL rendered histories_ctx & histories_q!
    num_re = re.compile(r"^-?\d+(?:,\d{3})*(?:\.\d+)?(?:%|d|mm|cm|ml|l|g/dl|g/l|/ul)?$")
    sent_re = re.compile(r"(?<!\d)\.(?:\s+|$)|;\s+")

    def _rendered_grams(hists) -> set[tuple[str, str, str, str]]:
        out: set[tuple[str, str, str, str]] = set()
        for h in hists:
            for nt in h.notes:
                for sent in sent_re.split(nt.text):
                    toks = []
                    for raw_w in sent.split():
                        w = raw_w.strip(".,;:!?()[]|").lower()
                        if not w:
                            continue
                        toks.append("<num>" if num_re.match(w) else w)
                    for k in range(len(toks) - 3):
                        out.add((toks[k], toks[k + 1], toks[k + 2], toks[k + 3]))
        return out

    for sp in ("dev", "sealed_eval"):
        for lid in ADVERSARIAL_R3_LAW_IDS:
            st, _ = sample_adversarial_r3_draw_with_nq(lid, sp, 0, n_q=25)
            assert st.histories_ctx is not None and st.histories_q is not None
            g_ctx = _rendered_grams(st.histories_ctx[:40])
            g_q = _rendered_grams(st.histories_q)
            ov = g_ctx & g_q
            assert len(ov) == 0, f"Rendered ctx vs q 4-gram overlap in {lid}[{sp}]: {sorted(ov)[:8]}"


# ---------------------------------------------------------------------------
# 2. Factual-Only Schema, Opaque IDs, Pre-Index Timestamps & RFC-8259 JSON
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_r3_factual_contract_opaque_ids_and_json(split: str) -> None:
    laws = get_adversarial_healthcare_r3_dev_laws() if split == "dev" else get_adversarial_healthcare_r3_sealed_eval_laws()
    assert tuple(law.law_id for law in laws) == ADVERSARIAL_R3_LAW_IDS
    id_re = re.compile(r"^ahr3_[0-9a-f]{10}$")
    seen_ids: set[str] = set()
    seen_digs: set[str] = set()

    for law in laws:
        assert law.metadata["split"] == split
        assert law.metadata["round"] == 3
        assert law.metadata["identifiable"] is True
        assert law.identification_stratum == "identifiable"

        st, tr = law.sample_draw(0)
        st.validate()
        assert id_re.match(st.study_id)
        assert st.study_id not in seen_ids
        seen_ids.add(st.study_id)
        dig = st.input_digest()
        assert dig not in seen_digs
        seen_digs.add(dig)

        for forbidden in ("mu0_q", "mu1_q", "cate_q", "prop_q", "true_prop", "true_ite", "split", "identifiable"):
            assert not hasattr(st, forbidden)

        po = extract_r3_exact_potential_outcomes(tr)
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

        if law.law_id == "r3_01_unseen_site_notes_only_hte_bin":
            assert st.X_manual_ctx is None and st.X_manual_q is None
            assert all(len(h.labs) == 0 and len(h.vitals) == 0 and len(h.pros) == 0 and len(h.notes) >= 9 for h in st.histories_ctx)
        elif law.law_id == "r3_03_partial_notes_informative_presence_cross_modal_bin":
            n_empty_ctx = sum(1 for h in st.histories_ctx if len(h.notes) == 0)
            n_empty_q = sum(1 for h in st.histories_q if len(h.notes) == 0)
            assert 0.28 <= n_empty_ctx / len(st.histories_ctx) <= 0.52
            assert 0.25 <= n_empty_q / len(st.histories_q) <= 0.55

        payload = {
            "law_id": law.law_id,
            "split": split,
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
@pytest.mark.parametrize("law_id", ADVERSARIAL_R3_LAW_IDS)
def test_r3_zero_query_batch_leakage_and_swap_symmetry(split: str, law_id: str) -> None:
    # 1. Exact query-batch independence (n_q=1 vs n_q=24)
    s1, t1 = sample_adversarial_r3_draw_with_nq(law_id, split, 0, n_q=1)
    s24, t24 = sample_adversarial_r3_draw_with_nq(law_id, split, 0, n_q=24)
    for attr in ("prop_q", "mu0_q", "mu1_q", "cate_q", "sigma0_sq_q", "sigma1_sq_q"):
        assert float(getattr(t1, attr)[0]) == float(getattr(t24, attr)[0])
    if s1.X_manual_q is not None:
        assert s24.X_manual_q is not None
        np.testing.assert_array_equal(s1.X_manual_q[0], s24.X_manual_q[0])
    assert s1.histories_q is not None and s24.histories_q is not None
    assert s1.histories_q[0] == s24.histories_q[0]

    # 2. Exact coupled treatment-swap symmetry
    so, to = sample_adversarial_r3_draw_with_nq(law_id, split, 0, n_q=32, swap_arms=False)
    sw, tw = sample_adversarial_r3_draw_with_nq(law_id, split, 0, n_q=32, swap_arms=True)
    np.testing.assert_array_equal(sw.A_ctx, 1 - so.A_ctx)
    np.testing.assert_array_equal(sw.Y_ctx, so.Y_ctx)
    if so.event_time_ctx is not None:
        assert sw.event_time_ctx is not None and sw.event_indicator_ctx is not None
        np.testing.assert_array_equal(sw.event_time_ctx, so.event_time_ctx)
        np.testing.assert_array_equal(sw.event_indicator_ctx, so.event_indicator_ctx)
        np.testing.assert_array_equal(tw.metadata["true_g_obs_ctx"], to.metadata["true_g_obs_ctx"])
        np.testing.assert_array_equal(tw.metadata["true_censor_scale_ctx"], to.metadata["true_censor_scale_ctx"])
    if so.X_manual_ctx is not None:
        assert sw.X_manual_ctx is not None and sw.X_manual_q is not None
        np.testing.assert_array_equal(sw.X_manual_ctx, so.X_manual_ctx)
        np.testing.assert_array_equal(sw.X_manual_q, so.X_manual_q)
    assert sw.histories_ctx == so.histories_ctx and sw.histories_q == so.histories_q

    assert float(np.max(np.abs(tw.prop_q - (1.0 - to.prop_q)))) < 1e-12
    assert float(np.max(np.abs(tw.mu0_q - to.mu1_q))) < 1e-12
    assert float(np.max(np.abs(tw.mu1_q - to.mu0_q))) < 1e-12
    assert float(np.max(np.abs(tw.cate_q + to.cate_q))) < 1e-12
    assert float(np.max(np.abs(tw.sigma0_sq_q - to.sigma1_sq_q))) < 1e-12
    assert float(np.max(np.abs(tw.sigma1_sq_q - to.sigma0_sq_q))) < 1e-12
    assert abs(tw.ate_pop + to.ate_pop) < 1e-12
    assert abs(tw.eif_se_n - to.eif_se_n) < 1e-12


# ---------------------------------------------------------------------------
# 4. Large-N Oracle-vs-Monte-Carlo Consistency & Clinical Power Checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize(
    "law_id",
    [
        "r3_01_unseen_site_notes_only_hte_bin",
        "r3_02_unseen_site_copyforward_late_null_bin",
        "r3_03_partial_notes_informative_presence_cross_modal_bin",
    ],
)
def test_r3_oracle_vs_mc_consistency_binary_and_partial_notes(split: str, law_id: str) -> None:
    A_l, Y_l, e_l, m0_l, m1_l, hn_l = [], [], [], [], [], []
    for d in range(8):
        st, tr = sample_adversarial_r3_draw_with_nq(law_id, split, d, n_q=8)
        A_l.append(st.A_ctx.astype(np.float64))
        Y_l.append(st.Y_ctx.astype(np.float64))
        e_l.append(tr.metadata["true_prop_ctx"])
        m0_l.append(tr.metadata["true_y0_ctx"])
        m1_l.append(tr.metadata["true_y1_ctx"])
        if "has_notes_ctx" in tr.metadata:
            hn_l.append(tr.metadata["has_notes_ctx"])
    A = np.concatenate(A_l)
    Y = np.concatenate(Y_l)
    e = np.concatenate(e_l)
    m0 = np.concatenate(m0_l)
    m1 = np.concatenate(m1_l)

    se_a = math.sqrt(float(np.mean(e * (1.0 - e))) / len(A))
    assert abs(float(np.mean(A)) - float(np.mean(e))) <= 4.0 * se_a
    for arm, mu_a in ((0, m0), (1, m1)):
        idx = A == arm
        se_y = float(np.std(Y[idx] - mu_a[idx], ddof=1)) / math.sqrt(int(np.sum(idx)))
        assert abs(float(np.mean(Y[idx])) - float(np.mean(mu_a[idx]))) <= 4.0 * max(se_y, 1e-4)

    # On r3_03, verify EXACT MC match SEPARATELY inside has_notes==0 (8-state marginalized!) and has_notes==1!
    if hn_l:
        hn = np.concatenate(hn_l)
        for m_val in (0.0, 1.0):
            sm = hn == m_val
            se_am = math.sqrt(float(np.mean(e[sm] * (1.0 - e[sm]))) / int(np.sum(sm)))
            assert abs(float(np.mean(A[sm])) - float(np.mean(e[sm]))) <= 4.0 * se_am
            for arm, mu_a in ((0, m0), (1, m1)):
                idx = sm & (A == arm)
                se_ym = float(np.std(Y[idx] - mu_a[idx], ddof=1)) / math.sqrt(int(np.sum(idx)))
                assert abs(float(np.mean(Y[idx])) - float(np.mean(mu_a[idx]))) <= 4.0 * max(se_ym, 1e-4), (
                    f"r3_03[{split}] M={int(m_val)} arm={arm} MC mismatch"
                )


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_r3_04_rmst_ipcw_calibration_and_mechanisms(split: str) -> None:
    # Verify r3_04 exact IPCW calibration using true_g_obs_ctx across 6 draws (6,600 patients)
    H = 365.0
    w_all, ipcw_all, mu_all = [], [], []
    for d in range(6):
        st, tr = sample_adversarial_r3_draw_with_nq("r3_04_unseen_site_informative_rmst_multimodal", split, d, n_q=16)
        assert tr.horizon == H
        assert tr.metadata["min_true_G_H_ref"] >= 0.20 - 1e-6
        assert tr.metadata["ev_ce_eta_corr_ref"] >= 0.65
        assert tr.metadata["z_r_score_n_ctx"] >= 9.0
        assert tr.metadata["censor_rate_arm0_ctx"] - tr.metadata["censor_rate_arm1_ctx"] >= 0.06
        ev_t = st.event_time_ctx
        ev_i = st.event_indicator_ctx
        assert ev_t is not None and ev_i is not None
        g_obs = tr.metadata["true_g_obs_ctx"]
        sc_c = tr.metadata["true_censor_scale_ctx"]
        sh_c = tr.metadata["censor_shape"]
        # Verify exact Weibull G(min(T, H)) formula matches metadata
        np.testing.assert_allclose(g_obs, np.exp(-((np.minimum(ev_t, H) / sc_c) ** sh_c)), rtol=1e-12, atol=1e-12)
        delta_h = ((ev_i == 1) | (ev_t >= H)).astype(np.float64)
        w = delta_h / g_obs
        w_all.append(w)
        ipcw_all.append(w * np.minimum(ev_t, H))
        mu_f = np.where(st.A_ctx == 1, tr.metadata["true_y1_ctx"], tr.metadata["true_y0_ctx"])
        mu_all.append(mu_f)

    w_cat = np.concatenate(w_all)
    ipcw_cat = np.concatenate(ipcw_all)
    mu_cat = np.concatenate(mu_all)
    z_w = abs(float(np.mean(w_cat)) - 1.0) / (float(np.std(w_cat, ddof=1)) / math.sqrt(len(w_cat)))
    z_mu = abs(float(np.mean(ipcw_cat - mu_cat))) / (float(np.std(ipcw_cat - mu_cat, ddof=1)) / math.sqrt(len(mu_cat)))
    assert z_w <= 4.0, f"r3_04[{split}] IPCW weight E[delta/G]=1 check failed: z={z_w:.2f}"
    assert z_mu <= 4.0, f"r3_04[{split}] IPCW RMST calibration check failed: z={z_mu:.2f}"

    # Verify clinical power / null mechanisms across r3_01, r3_02, r3_03
    _, t1 = sample_adversarial_r3_draw_with_nq("r3_01_unseen_site_notes_only_hte_bin", split, 0, n_q=200)
    assert t1.metadata["z_r_score_n_ctx"] >= 10.0 and float(np.std(t1.cate_q)) >= 0.14
    _, t2 = sample_adversarial_r3_draw_with_nq("r3_02_unseen_site_copyforward_late_null_bin", split, 0, n_q=200)
    assert t2.is_null_cate and t2.is_exact_zero_effect and abs(t2.ate_pop) == 0.0 and float(np.max(np.abs(t2.cate_q))) == 0.0
    assert t2.metadata["naive_bias_over_eif_se"] >= 10.0 and t2.metadata["term_3way_sd_ref"] >= 0.80
    _, t3 = sample_adversarial_r3_draw_with_nq("r3_03_partial_notes_informative_presence_cross_modal_bin", split, 0, n_q=200)
    assert t3.metadata["z_r_score_n_ctx"] >= 10.0 and float(np.std(t3.cate_q)) >= 0.14
    assert abs(t3.metadata["prop_mean_has_notes_1_ref"] - t3.metadata["prop_mean_has_notes_0_ref"]) >= 0.10


# ---------------------------------------------------------------------------
# 5. HARD ANTI-SHORTCUT GATE: ALL 5 Frozen Content-Free Surface Controls Fail on Unseen Phrasing!
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize("law_id", ADVERSARIAL_R3_LAW_IDS)
def test_r3_all_five_content_free_surface_controls_collapse_across_sites(split: str, law_id: str) -> None:
    """Every frozen content-free surface control (sentence_len, sorted_word_lens, pooled_word_lens,
    max_word_len, combined_all_surface) must fail to transfer from Site A (ctx) -> Site B (q)!
    """
    st, tr = sample_adversarial_r3_draw_with_nq(law_id, split, draw_idx=0, n_q=250)
    is_partial = law_id == "r3_03_partial_notes_informative_presence_cross_modal_bin"
    c_ctx: dict[str, np.ndarray] | None = None
    c_q: dict[str, np.ndarray] | None = None
    if law_id == "r3_01_unseen_site_notes_only_hte_bin":
        c_ctx = {"c_pneu": tr.metadata["c_pneu_ctx"], "c_hep": tr.metadata["c_hep_ctx"], "c_esc": tr.metadata["c_esc_ctx"]}
        c_q = {"c_pneu": tr.metadata["c_pneu_q"], "c_hep": tr.metadata["c_hep_q"], "c_esc": tr.metadata["c_esc_q"]}
    elif law_id == "r3_02_unseen_site_copyforward_late_null_bin":
        c_ctx = {"c_prog": tr.metadata["c_prog_ctx"]}
        c_q = {"c_prog": tr.metadata["c_prog_q"]}

    rep = evaluate_content_free_surface_controls(
        st,
        tr,
        families=CONTENT_FREE_CONTROL_FAMILIES,
        alpha=5.0,
        concept_labels_ctx=c_ctx,
        concept_labels_q=c_q,
        include_note_presence_baseline=is_partial,
    )
    # Must be strict RFC-8259 JSON serializable
    assert len(json.dumps(rep, allow_nan=False)) > 20

    for fam in CONTENT_FREE_CONTROL_FAMILIES:
        entry = rep["families"][fam]
        if is_partial:
            assert entry["delta_prop_r2_above_has_notes"] < 0.05, (
                f"{law_id}[{split}] {fam} surface leak above has_notes on prop: {entry}"
            )
            assert entry["delta_cate_r2_above_has_notes"] < 0.05, (
                f"{law_id}[{split}] {fam} surface leak above has_notes on CATE: {entry}"
            )
        else:
            assert entry["prop_r2"] < 0.05, f"{law_id}[{split}] {fam} surface leak on prop: R^2={entry['prop_r2']:.4f}"
            if entry["cate_r2"] is not None:
                assert entry["cate_r2"] < 0.05, f"{law_id}[{split}] {fam} surface leak on CATE: R^2={entry['cate_r2']:.4f}"
        for cname, auc in entry.get("concept_auroc", {}).items():
            assert 0.35 <= auc <= 0.65, (
                f"{law_id}[{split}] {fam} surface control predicted unseen-site {cname} with AUROC={auc:.4f}!"
            )


# ---------------------------------------------------------------------------
# 6. FeaturizerV2 Ingestion Smoke (incl. empty notes on r3_03) & AST Anti-Cheating Guard
# ---------------------------------------------------------------------------


def test_r3_featurizer_v2_smoke_and_ast_guard(tmp_path: Path) -> None:
    for lid in ADVERSARIAL_R3_LAW_IDS:
        st, _ = sample_adversarial_r3_draw_with_nq(lid, "dev", 0, n_q=16)
        feat = MultimodalLongitudinalFeaturizerV2(note_embedder=None)
        cache = feat.prepare_cache(st)
        tr = np.arange(0, 80, dtype=np.int64)
        va = np.arange(80, 100, dtype=np.int64)
        b_tr, b_va, b_q = feat.clone().fit_transform_fold_with_query(st, tr, va, cache=cache)
        for b in (b_tr, b_va, b_q):
            assert np.all(np.isfinite(b.compact_matrix()))
        assert b_tr.compact_matrix().shape[1] == b_q.compact_matrix().shape[1] > 0

    bad = tmp_path / "leaky_r3.py"
    bad.write_text(
        "from benchmarks.swarm_bench_v1.adversarial_healthcare_unseen_text_dgps import R3_SEALED_CTX_LEXICON, R3_SEALED_Q_LEXICON\n",
        encoding="utf-8",
    )
    rep_bad = audit_estimator_source([bad])
    assert not rep_bad.passed and len(rep_bad.violations) >= 3
    oci_dir = Path(__file__).resolve().parents[1] / "oci" / "swarm_pipeline"
    rep_oci = audit_estimator_source([oci_dir])
    assert rep_oci.passed, f"Unexpected oci AST violations: {rep_oci.violations}"


# ---------------------------------------------------------------------------
# 7. F49-4 Regression Tests: Censored RMST Suppression, KM-IPCW, Within-Ctx OOF & Paired Wording
# ---------------------------------------------------------------------------


def test_f49_4_censored_rmst_factual_suppression_km_ipcw_and_oracle_g_optin() -> None:
    """Astra 4915faa0 §3.3 / Check 8: unequal censoring with 100% survival must suppress naive
    min(T, C, H) factual_ate_pred and yield exact 0.000d under arm-marginal KM-IPCW!
    """
    from types import SimpleNamespace

    a = np.tile([0, 1, 0, 1], 25).astype("int8")
    y = np.tile([365.0, 365.0, 365.0, 91.25], 25)
    notes = PatientHistory(notes=(PatientNote(-1.0, "clinic", "No change."),))
    s_cens = FactualStudy(
        "f49_4_const_cens",
        "rmst",
        "longitudinal_text_only",
        a,
        y,
        20,
        None,
        None,
        histories_ctx=(notes,) * 100,
        histories_q=(notes,) * 20,
        event_time_ctx=y,
        event_indicator_ctx=np.zeros(100, dtype="int8"),
        rmst_horizon=365.0,
    )
    s_cens.validate()
    t_zero = SimpleNamespace(
        metadata={"true_prop_ctx": np.full(100, 0.5), "true_ite_ctx": np.zeros(100)},
        prop_q=np.full(20, 0.5),
        cate_q=np.zeros(20),
    )

    rep = evaluate_content_free_surface_controls(s_cens, t_zero)
    assert len(json.dumps(rep, allow_nan=False)) > 20
    assert rep["factual_control_status"] == "suppressed_censored_rmst"
    assert abs(rep["censor_rate_ctx"] - 0.25) < 1e-12
    for fam in CONTENT_FREE_CONTROL_FAMILIES:
        ent = rep["families"][fam]
        assert ent["factual_control_status"] == "suppressed_censored_rmst"
        assert ent["factual_ate_pred"] is None
        assert ent["factual_cate_r2"] is None
        assert ent["factual_cate_pearson"] is None
        assert ent["ipcw_arm_km_assumption"] == "arm_marginal_km_ipcw_oof"
        assert abs(ent["ipcw_arm_km_factual_ate_pred"]) < 1e-9, (
            f"Expected 0.000d KM-IPCW on constant-notes null, got {ent['ipcw_arm_km_factual_ate_pred']}"
        )
        assert "oracle_g_ipcw_diagnostic" not in ent

    # Uncensored RMST study retains exact factual_ate_pred
    s_uncens = FactualStudy(
        "f49_4_const_uncens",
        "rmst",
        "longitudinal_text_only",
        a,
        np.where(a == 1, 300.0, 260.0),
        20,
        None,
        None,
        histories_ctx=(notes,) * 100,
        histories_q=(notes,) * 20,
        event_time_ctx=np.where(a == 1, 300.0, 260.0),
        event_indicator_ctx=np.ones(100, dtype="int8"),
        rmst_horizon=365.0,
    )
    rep_unc = evaluate_content_free_surface_controls(s_uncens, t_zero)
    assert rep_unc["factual_control_status"] == "uncensored_rmst_exact"
    assert abs(rep_unc["families"]["sentence_len"]["factual_ate_pred"] - 40.0) < 1e-6

    # r3_04 dev: suppressed by default (no silent oracle G use); opt-in oracle_g_ipcw_diagnostic works when supplied
    st4, tr4 = sample_adversarial_r3_draw_with_nq("r3_04_unseen_site_informative_rmst_multimodal", "dev", 0, n_q=64)
    rep4_def = evaluate_content_free_surface_controls(st4, tr4, families=("sentence_len", "sorted_word_lens"))
    assert rep4_def["factual_control_status"] == "suppressed_censored_rmst"
    for fam in ("sentence_len", "sorted_word_lens"):
        ent = rep4_def["families"][fam]
        assert ent["factual_ate_pred"] is None
        assert ent["ipcw_arm_km_factual_ate_pred"] is not None
        assert "oracle_g_ipcw_diagnostic" not in ent

    rep4_og = evaluate_content_free_surface_controls(
        st4,
        tr4,
        families=("sorted_word_lens",),
        oracle_g_obs_ctx=tr4.metadata["true_g_obs_ctx"],
    )
    og = rep4_og["families"]["sorted_word_lens"]["oracle_g_ipcw_diagnostic"]
    assert og["note"] == "oracle_censoring_survival_diagnostic_only_not_factual_control"
    assert math.isfinite(og["factual_ate_pred"])
    assert len(json.dumps(rep4_og, allow_nan=False)) > 20


def test_f49_4_within_ctx_oof_and_r3_dev_paired_wording_helper() -> None:
    """Astra 4915faa0 §3.1–§3.2: verify within-ctx OOF readout and strictly dev-only paired Site A vs Site B helper."""
    st2, tr2 = sample_adversarial_r3_draw_with_nq("r3_02_unseen_site_copyforward_late_null_bin", "dev", 0, n_q=100)
    rep = evaluate_content_free_surface_controls(
        st2,
        tr2,
        families=("sorted_word_lens",),
        concept_labels_ctx={"c_prog": tr2.metadata["c_prog_ctx"]},
        concept_labels_q={"c_prog": tr2.metadata["c_prog_q"]},
        include_within_ctx_oof=True,
    )
    ent = rep["families"]["sorted_word_lens"]
    # Within-site fixed Site A bank exposes high within_ctx AUROC while cross-site collapses to chance
    assert ent["within_ctx_concept_auroc"]["c_prog"] >= 0.90
    assert 0.35 <= ent["concept_auroc"]["c_prog"] <= 0.65

    # Paired wording helper across all 4 R3 dev laws
    for lid in ADVERSARIAL_R3_LAW_IDS:
        pair = build_r3_dev_paired_wording_studies(lid, draw_idx=0, n_q=24)
        assert pair["split"] == "dev"
        assert pair["site_q_familiar"] == pair["site_ctx"]
        assert pair["site_q_unseen"] != pair["site_ctx"]
        sf, su, tr = pair["study_familiar"], pair["study_unseen"], pair["truth"]
        assert sf.histories_ctx == su.histories_ctx
        # Same patients, different rendered query wording (except empty-note patients on r3_03)
        n_diff_q = sum(1 for hf, hu in zip(sf.histories_q, su.histories_q) if hf != hu)
        assert n_diff_q >= 8

    # Summarize paired wording shift check
    ct = np.array([-0.2, 0.1, 0.3, -0.1])
    cf = ct + 0.02
    cu = ct + 0.12
    summ = summarize_paired_wording_shift(cf, cu, ct, ate_familiar=0.05, ate_unseen=0.05)
    assert abs(summ["query_cate_mean_bias_familiar"] - 0.02) < 1e-12
    assert abs(summ["query_cate_mean_bias_unseen"] - 0.12) < 1e-12
    assert abs(summ["mean_cate_shift_unseen_minus_familiar"] - 0.10) < 1e-12
    assert abs(summ["centered_pehe_unseen"]) < 1e-12
    assert len(json.dumps(summ, allow_nan=False)) > 20
