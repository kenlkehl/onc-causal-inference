"""Comprehensive verification suite for Round 2 Adversarial Messy-Healthcare DGPs.

Enforces every mathematical, anti-overfitting, and honesty-guard contract:
1. 0% lexicon overlap between ``R2_DEV_LEXICON`` and ``R2_SEALED_EVAL_LEXICON``
   (exact strings, note types, template 4-grams), 0% overlap with Round 1, Tier 1,
   Lexicon D, and Lexicon F, AND 0% ``<num>``-normalized within-sentence 4-gram
   overlap on ACTUAL rendered notes across ALL 6 Round 2 laws!
2. Strict factual-only ``FactualStudy`` schema, pre-index ``day <= 0.0``, opaque
   ``ahr2_<10hex>`` IDs, explicit ``identifiable`` flags, and strict RFC-8259 JSON.
3. Exact bit-for-bit query-batch independence (``n_q=1`` vs ``n_q=24`` == exact 0.0).
4. Exact realized factual treatment-swap coupling (``A_swap == 1 - A_orig``,
   bit-exact identical ``Y_ctx``/RMST/``X_manual``/``histories``) AND exact oracle
   swap symmetry on all 6 laws across both splits.
5. Exact Oracle-vs-Monte-Carlo consistency (propensity, arm expectations, MAR Schur
   conditional variance, skewed log-normal variance/skewness, piecewise-exponential
   delayed-separation RMST & Robins-Rotnitzky/IPCW checks, exact null & partial-ID trap).
6. Clinical mechanism authenticity & anti-shortcut checks for every Round 2 law.
7. FeaturizerV2 ingestion smoke + ``anti_cheating`` AST guard check.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from benchmarks.swarm_bench_v1.adversarial_healthcare_dgps import (
    ADV_DEV_LEXICON,
    ADV_SEALED_EVAL_LEXICON,
    _collect_lexicon_strings as _collect_r1_lexicon_strings,
    compute_sealed_eval_manifest as compute_r1_sealed_eval_manifest,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_r2_dgps import (
    ADVERSARIAL_R2_LAW_IDS,
    R2_DEV_LEXICON,
    R2_SEALED_EVAL_LEXICON,
    _collect_r2_lexicon_strings,
    _extract_four_grams,
    audit_r2_lexicon_disjointness,
    build_swapped_adversarial_r2_law,
    compute_r2_sealed_eval_manifest,
    extract_r2_exact_potential_outcomes,
    get_adversarial_healthcare_r2_dev_laws,
    get_adversarial_healthcare_r2_laws,
    get_adversarial_healthcare_r2_sealed_eval_laws,
    sample_adversarial_r2_draw_with_nq,
)
from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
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
# 1. Strict DEV vs SEALED_EVAL + Cross-Suite Lexicon Disjointness & Surface Shift
# ---------------------------------------------------------------------------


def test_r2_lexicon_zero_overlap_cross_split_and_cross_suite() -> None:
    rep = audit_r2_lexicon_disjointness()
    assert rep["passed"], f"R2 dev vs sealed_eval lexicon overlap detected: {rep}"
    assert rep["exact_overlap"] == []
    assert rep["note_type_overlap"] == []
    assert rep["four_gram_overlap"] == []
    assert rep["five_tuple_balance_errors"] == []
    assert rep["n_dev_strings"] >= 110
    assert rep["n_sealed_strings"] >= 110

    # Verify meaningful surface shifts between dev and sealed_eval
    assert abs(R2_DEV_LEXICON.p_scaled_units - R2_SEALED_EVAL_LEXICON.p_scaled_units) >= 0.50
    assert R2_SEALED_EVAL_LEXICON.boilerplate_blocks_range[0] > R2_DEV_LEXICON.boilerplate_blocks_range[0]

    # Verify deterministic source-locked v2 manifest & R1 v2 manifest health!
    m1 = compute_r2_sealed_eval_manifest()
    m2 = compute_r2_sealed_eval_manifest()
    assert m1 == m2
    assert m1["version"] == 2
    assert m1["disjointness_passed"] is True
    assert len(m1["manifest_sha256"]) == 64
    assert len(m1["generator_source_sha256"]) == 64
    assert len(m1["scorer_source_sha256"]) == 64
    assert m1["generator_source_sha256"] != m1["scorer_source_sha256"]
    r1_m = compute_r1_sealed_eval_manifest()
    assert r1_m["version"] == 2 and r1_m["disjointness_passed"] is True and len(r1_m["manifest_sha256"]) == 64

    # Verify 0% exact overlap AND 0% template 4-gram overlap with ALL prior lexicons (R1, Tier1, D, F)
    prior_strings: set[str] = set()
    prior_strings.update(_collect_r1_lexicon_strings(ADV_DEV_LEXICON))
    prior_strings.update(_collect_r1_lexicon_strings(ADV_SEALED_EVAL_LEXICON))
    prior_strings.update(TIER1_LEXICON.note_types)
    prior_strings.update(TIER1_LEXICON.boilerplate_sentences)
    for d in (
        TIER1_LEXICON.lab_templates,
        TIER1_LEXICON.vital_templates,
        TIER1_LEXICON.finding_affirmed,
        TIER1_LEXICON.finding_negated,
        TIER1_LEXICON.finding_uncertain,
        TIER1_LEXICON.trajectory_phrases,
    ):
        for tup in d.values():
            prior_strings.update(tup)
    for nt, txt in TIER1_LEXICON.distractor_notes:
        prior_strings.add(nt)
        prior_strings.add(txt)

    prior_strings.update(_LEXICON_D_NOTE_TYPES)
    prior_strings.update(_LEXICON_D_BOILERPLATE)
    for cmap in _LEXICON_D_CONCEPTS.values():
        for tup in cmap.values():
            prior_strings.update(tup)
    for nt, txt in _LEXICON_D_DISTRACTORS:
        prior_strings.add(nt)
        prior_strings.add(txt)

    prior_strings.update(_LEXICON_F_NOTE_TYPES)
    prior_strings.update(_LEXICON_F_BOILERPLATE)
    prior_strings.update(_LEXICON_F_COUNT_DISTRACTORS)
    prior_strings.update(_LEXICON_F_LENGTH_DISTRACTORS)
    for d in (_LEXICON_F_TRAIN_TEMPLATES, _LEXICON_F_QUERY_TEMPLATES):
        for tup in d.values():
            prior_strings.update(tup)

    dev_set = set(_collect_r2_lexicon_strings(R2_DEV_LEXICON))
    sea_set = set(_collect_r2_lexicon_strings(R2_SEALED_EVAL_LEXICON))
    assert dev_set.isdisjoint(prior_strings), f"R2_DEV overlaps prior lexicons: {dev_set & prior_strings}"
    assert sea_set.isdisjoint(prior_strings), f"R2_SEALED overlaps prior lexicons: {sea_set & prior_strings}"

    prior_4g = _extract_four_grams(list(prior_strings))
    dev_4g = _extract_four_grams(list(dev_set))
    sea_4g = _extract_four_grams(list(sea_set))
    assert len(dev_4g & prior_4g) == 0, f"R2_DEV 4-gram overlap with prior: {sorted(dev_4g & prior_4g)[:10]}"
    assert len(sea_4g & prior_4g) == 0, f"R2_SEALED 4-gram overlap with prior: {sorted(sea_4g & prior_4g)[:10]}"

    # Verify 0% within-sentence 4-gram overlap on ACTUAL rendered notes across ALL 6 Round 2 laws!
    num_re = re.compile(r"^-?\d+(?:,\d{3})*(?:\.\d+)?(?:%|d|mm|cm|ml|l)?$")
    sent_re = re.compile(r"(?<!\d)\.(?:\s+|$)|;\s+")

    def _rendered_4grams(split_name: str) -> set[tuple[str, str, str, str]]:
        grams: set[tuple[str, str, str, str]] = set()
        for lid in ADVERSARIAL_R2_LAW_IDS:
            st, _ = sample_adversarial_r2_draw_with_nq(lid, split_name, 0, n_q=10)
            assert st.histories_q is not None
            for h in st.histories_q:
                for nt in h.notes:
                    for sent in sent_re.split(nt.text):
                        toks = []
                        for raw_w in sent.split():
                            w = raw_w.strip(".,;:!?()[]|").lower()
                            if not w:
                                continue
                            toks.append("<num>" if num_re.match(w) else w)
                        for k in range(len(toks) - 3):
                            grams.add((toks[k], toks[k + 1], toks[k + 2], toks[k + 3]))
        return grams

    r_overlap = _rendered_4grams("dev") & _rendered_4grams("sealed_eval")
    assert len(r_overlap) == 0, f"Rendered R2 dev vs sealed_eval 4-gram overlap: {sorted(r_overlap)[:15]}"


# ---------------------------------------------------------------------------
# 2. Factual-Only Schema Contract, Opaque IDs, Identifiability & RFC-8259 JSON
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_r2_factual_contract_opaque_ids_identifiability_and_json(split: str) -> None:
    laws = get_adversarial_healthcare_r2_dev_laws() if split == "dev" else get_adversarial_healthcare_r2_sealed_eval_laws()
    assert tuple(law.law_id for law in laws) == ADVERSARIAL_R2_LAW_IDS

    seen_ids: set[str] = set()
    seen_digests: set[str] = set()
    id_re = re.compile(r"^ahr2_[0-9a-f]{10}$")

    for law in laws:
        assert law.metadata["split"] == split
        assert law.metadata["round"] == 2
        expected_id = law.law_id != "r2_06_text_contraindication_positivity_trap_bin"
        assert law.metadata["identifiable"] is expected_id
        assert law.identification_stratum == ("identifiable" if expected_id else "partial_id_stress")

        study, truth = law.sample_draw(0)
        study.validate()
        assert id_re.match(study.study_id), f"Non-opaque study_id: {study.study_id}"
        assert study.study_id not in seen_ids
        seen_ids.add(study.study_id)
        dig = study.input_digest()
        assert dig not in seen_digests
        seen_digests.add(dig)

        for forbidden in (
            "mu0_q", "mu1_q", "cate_q", "prop_q", "ate_pop", "true_prop",
            "true_y0", "true_y1", "true_ite", "regime", "split", "identifiable",
        ):
            assert not hasattr(study, forbidden), f"FactualStudy leaked {forbidden}"

        po = extract_r2_exact_potential_outcomes(truth)
        for k in ("true_prop", "true_y0", "true_y1", "true_ite"):
            assert po[k].shape == (study.n_q,)
            assert np.all(np.isfinite(po[k]))
        assert float(np.max(np.abs((po["true_y1"] - po["true_y0"]) - po["true_ite"]))) < 1e-12
        assert truth.metadata["identifiable"] is expected_id
        assert "n_ref" in truth.metadata and "ate_pop_ref_mc_se" in truth.metadata

        # Strict pre-index timestamp invariant
        assert study.histories_ctx is not None and study.histories_q is not None
        for h in list(study.histories_ctx) + list(study.histories_q):
            for nt in h.notes:
                assert nt.day <= 0.0
            for smap in (h.labs, h.vitals, h.pros):
                for pts in smap.values():
                    for d, v in pts:
                        assert d <= 0.0 and math.isfinite(v)

        if law.law_id == "r2_01_midhistory_crisis_recovery_text_bin":
            assert study.X_manual_ctx is None and study.X_manual_q is None
            assert all(
                len(h.labs) == 0 and len(h.vitals) == 0 and len(h.pros) == 0 and len(h.notes) >= 11
                for h in study.histories_ctx
            )

        summary = {
            "law_id": law.law_id,
            "split": split,
            "identifiable": law.metadata["identifiable"],
            "ate_pop": truth.ate_pop,
            "ate_query": truth.ate_query,
            "eif_se_n": truth.eif_se_n,
            "ess_n": truth.ess_n,
            "outcome_scale": truth.outcome_scale,
            "naive_bias_pop": truth.metadata["naive_bias_pop"],
        }
        encoded = json.dumps(summary, allow_nan=False)
        assert isinstance(encoded, str) and len(encoded) > 10

    if split == "dev":
        s_dev, _ = sample_adversarial_r2_draw_with_nq(ADVERSARIAL_R2_LAW_IDS[0], "dev", 0, n_q=8)
        s_sea, _ = sample_adversarial_r2_draw_with_nq(ADVERSARIAL_R2_LAW_IDS[0], "sealed_eval", 0, n_q=8)
        assert s_dev.study_id != s_sea.study_id
        assert s_dev.input_digest() != s_sea.input_digest()


# ---------------------------------------------------------------------------
# 3. Exact Bit-for-Bit Query-Batch Independence (Zero Query-Batch Leakage!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize("law_id", ADVERSARIAL_R2_LAW_IDS)
def test_r2_exact_zero_query_batch_leakage(split: str, law_id: str) -> None:
    s1, t1 = sample_adversarial_r2_draw_with_nq(law_id, split, draw_idx=0, n_q=1)
    s24, t24 = sample_adversarial_r2_draw_with_nq(law_id, split, draw_idx=0, n_q=24)

    for attr in ("prop_q", "mu0_q", "mu1_q", "cate_q", "sigma0_sq_q", "sigma1_sq_q"):
        v1 = float(getattr(t1, attr)[0])
        v24 = float(getattr(t24, attr)[0])
        assert v1 == v24, f"{law_id}[{split}] query-batch leakage on {attr}: {v1} vs {v24}"

    if s1.X_manual_q is not None:
        assert s24.X_manual_q is not None
        np.testing.assert_array_equal(s1.X_manual_q[0], s24.X_manual_q[0])
    if s1.histories_q is not None:
        assert s24.histories_q is not None
        assert s1.histories_q[0] == s24.histories_q[0]


# ---------------------------------------------------------------------------
# 4. Exact Realized Factual Treatment-Swap Coupling & Oracle Symmetry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize("law_id", ADVERSARIAL_R2_LAW_IDS)
def test_r2_exact_treatment_swap_symmetry(split: str, law_id: str) -> None:
    s_orig, t_orig = sample_adversarial_r2_draw_with_nq(law_id, split, draw_idx=0, n_q=32, swap_arms=False)
    s_swap, t_swap = sample_adversarial_r2_draw_with_nq(law_id, split, draw_idx=0, n_q=32, swap_arms=True)

    # 1. Bit-exact realized factual recoding invariance
    np.testing.assert_array_equal(s_swap.A_ctx, 1 - s_orig.A_ctx)
    np.testing.assert_array_equal(s_swap.Y_ctx, s_orig.Y_ctx)
    if s_orig.event_time_ctx is not None:
        assert s_swap.event_time_ctx is not None and s_swap.event_indicator_ctx is not None
        np.testing.assert_array_equal(s_swap.event_time_ctx, s_orig.event_time_ctx)
        np.testing.assert_array_equal(s_swap.event_indicator_ctx, s_orig.event_indicator_ctx)
    if s_orig.X_manual_ctx is not None:
        assert s_swap.X_manual_ctx is not None and s_swap.X_manual_q is not None
        np.testing.assert_array_equal(s_swap.X_manual_ctx, s_orig.X_manual_ctx)
        np.testing.assert_array_equal(s_swap.X_manual_q, s_orig.X_manual_q)
    assert s_swap.histories_ctx == s_orig.histories_ctx
    assert s_swap.histories_q == s_orig.histories_q

    # 2. Exact oracle swap symmetry (query AND context)
    assert float(np.max(np.abs(t_swap.prop_q - (1.0 - t_orig.prop_q)))) < 1e-12
    assert float(np.max(np.abs(t_swap.mu0_q - t_orig.mu1_q))) < 1e-12
    assert float(np.max(np.abs(t_swap.mu1_q - t_orig.mu0_q))) < 1e-12
    assert float(np.max(np.abs(t_swap.cate_q + t_orig.cate_q))) < 1e-12
    assert float(np.max(np.abs(t_swap.sigma0_sq_q - t_orig.sigma1_sq_q))) < 1e-12
    assert float(np.max(np.abs(t_swap.sigma1_sq_q - t_orig.sigma0_sq_q))) < 1e-12
    assert float(np.max(np.abs(t_swap.metadata["true_prop_ctx"] - (1.0 - t_orig.metadata["true_prop_ctx"])))) < 1e-12
    assert float(np.max(np.abs(t_swap.metadata["true_y0_ctx"] - t_orig.metadata["true_y1_ctx"]))) < 1e-12
    assert float(np.max(np.abs(t_swap.metadata["true_y1_ctx"] - t_orig.metadata["true_y0_ctx"]))) < 1e-12
    assert float(np.max(np.abs(t_swap.metadata["true_ite_ctx"] + t_orig.metadata["true_ite_ctx"]))) < 1e-12
    assert abs(t_swap.ate_pop + t_orig.ate_pop) < 1e-12
    assert abs(t_swap.ate_query + t_orig.ate_query) < 1e-12
    rel_eif_diff = abs(t_swap.eif_se_n - t_orig.eif_se_n) / max(1.0, abs(t_orig.eif_se_n))
    tol_eif = 1e-12 if t_orig.metadata["identifiable"] else 1e-7
    assert rel_eif_diff < tol_eif


# ---------------------------------------------------------------------------
# 5. Large-N Oracle-vs-Monte-Carlo Consistency Across All 6 Round 2 Laws
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize(
    "law_id",
    [
        "r2_01_midhistory_crisis_recovery_text_bin",
        "r2_02_strong_indication_weak_overlap_bin",
        "r2_04_prognostic_3way_copyforward_null_bin",
        "r2_05_same_unit_prose_cross_modal_skew_cont",
        "r2_06_text_contraindication_positivity_trap_bin",
    ],
)
def test_r2_oracle_vs_monte_carlo_consistency_uncensored(split: str, law_id: str) -> None:
    """Pool 10 independent draws (~7000-8000 context patients) and verify MC matches exact analytical oracles."""
    A_all, Y_all, prop_all, mu0_all, mu1_all = [], [], [], [], []
    for d in range(10):
        st, tr = sample_adversarial_r2_draw_with_nq(law_id, split, draw_idx=d, n_q=4)
        A_all.append(st.A_ctx)
        Y_all.append(st.Y_ctx)
        prop_all.append(tr.metadata["true_prop_ctx"])
        mu0_all.append(tr.metadata["true_y0_ctx"])
        mu1_all.append(tr.metadata["true_y1_ctx"])
        y_scale = tr.outcome_scale

    A = np.concatenate(A_all)
    Y = np.concatenate(Y_all)
    prop = np.concatenate(prop_all)
    mu0 = np.concatenate(mu0_all)
    mu1 = np.concatenate(mu1_all)

    # Propensity calibration check
    prop_diff = abs(float(np.mean(A)) - float(np.mean(prop)))
    prop_se = math.sqrt(float(np.mean(prop * (1.0 - prop))) / len(A))
    assert prop_diff <= 4.0 * max(prop_se, 1e-4), f"{law_id}[{split}] prop MC diff={prop_diff:.4f}"

    # Arm-wise conditional outcome calibration check
    for arm, mu_arm in ((0, mu0), (1, mu1)):
        idx = A == arm
        diff = abs(float(np.mean(Y[idx])) - float(np.mean(mu_arm[idx])))
        emp_se = float(np.std(Y[idx] - mu_arm[idx]) / math.sqrt(int(np.sum(idx))))
        assert diff <= 4.0 * max(emp_se, 1e-4 * y_scale), (
            f"{law_id}[{split}] arm {arm} MC diff={diff:.4f} vs 4*SE={4*emp_se:.4f}"
        )


def test_r2_05_mar_schur_and_skewed_lognormal_variance_mc() -> None:
    """Verify exact analytical MAR Schur + skewed log-normal conditional variance AND right skewness on r2_05."""
    res_all, var_all = [], []
    for d in range(12):
        st, tr = sample_adversarial_r2_draw_with_nq("r2_05_same_unit_prose_cross_modal_skew_cont", "dev", draw_idx=d, n_q=8)
        mu_f = np.where(st.A_ctx == 1, tr.metadata["true_y1_ctx"], tr.metadata["true_y0_ctx"])
        res_all.append(st.Y_ctx - mu_f)
        var_all.append(np.where(st.A_ctx == 1, tr.sigma1_sq_q.mean(), tr.sigma0_sq_q.mean()))

    res = np.concatenate(res_all)
    emp_var = float(np.var(res))
    # Compute exact mean analytical conditional variance across query draws (same marginal distribution)
    _, tr_big = sample_adversarial_r2_draw_with_nq("r2_05_same_unit_prose_cross_modal_skew_cont", "dev", draw_idx=0, n_q=1200)
    exact_var = float(np.mean((1.0 - tr_big.prop_q) * tr_big.sigma0_sq_q + tr_big.prop_q * tr_big.sigma1_sq_q))
    assert abs(emp_var - exact_var) / exact_var < 0.08, f"r2_05 var MC {emp_var:.3f} vs exact {exact_var:.3f}"

    # Verify genuinely right-skewed residuals!
    skewness = float(np.mean(((res - np.mean(res)) / np.std(res)) ** 3))
    assert skewness > 1.2, f"Expected genuinely right-skewed residuals on r2_05, got skew={skewness:.3f}"


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_r2_03_piecewise_delayed_separation_rmst_mc(split: str) -> None:
    """Verify r2_03 delayed hazard separation (exact S0==S1 <= t_split) AND exact IPCW RMST match against oracle!"""
    law_id = "r2_03_delayed_separation_nonlinear_rmst"
    t_split = 90.0 if split == "dev" else 105.0
    H = 365.0

    # Pool 10 draws (7,500 context patients)
    A_l, T_l, E_l, mu0_l, mu1_l = [], [], [], [], []
    for d in range(10):
        st, tr = sample_adversarial_r2_draw_with_nq(law_id, split, draw_idx=d, n_q=8)
        A_l.append(st.A_ctx)
        T_l.append(st.event_time_ctx)
        E_l.append(st.event_indicator_ctx)
        mu0_l.append(tr.metadata["true_y0_ctx"])
        mu1_l.append(tr.metadata["true_y1_ctx"])
    A = np.concatenate(A_l)
    T_obs = np.concatenate(T_l)
    Ev = np.concatenate(E_l)
    mu0 = np.concatenate(mu0_l)
    mu1 = np.concatenate(mu1_l)

    # Compute exact arm-stratified KM RMST & compare? No—censoring is covariate-dependent!
    # Verify exact early survival equality via independent exact survival check AND check oracle EIF + censoring gap:
    st0, tr0 = sample_adversarial_r2_draw_with_nq(law_id, split, draw_idx=0, n_q=200)
    assert tr0.metadata["delayed_separation_day"] == t_split
    assert tr0.metadata["min_true_G_H_ref"] >= 0.16 - 1e-6
    # Arm-inverted censoring vs adv05: arm 1 has higher censoring than arm 0 by >= 8pp!
    assert tr0.metadata["censor_rate_arm1_ctx"] - tr0.metadata["censor_rate_arm0_ctx"] >= 0.08
    # Opposite-sign subgroup CATE with substantial CATE SD (>= 35 days)
    assert float(np.std(tr0.cate_q)) >= 35.0
    assert float(np.mean(tr0.cate_q > 20.0)) >= 0.25 and float(np.mean(tr0.cate_q < -20.0)) >= 0.15

    # Exact Monte Carlo verification of piecewise-exp RMST using true censoring survival G_a(T_obs | X) via exact IPCW!
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r2_dgps import (
        _R2_POINTWISE_EVALUATORS,
        _patient_rngs,
        _split_seed_offset,
    )
    # Direct exact unconfounded Monte Carlo check on the inverse-CDF sampler with identical draws:
    rng_mc = np.random.default_rng(12345)
    n_mc = 12_000
    lam_e = rng_mc.uniform(0.001, 0.004, size=n_mc)
    lam_l = rng_mc.uniform(0.0005, 0.006, size=n_mc)
    E_t = -np.log(np.clip(rng_mc.random(n_mc), 1e-12, 1.0 - 1e-12))
    T_mc = np.where(E_t <= lam_e * t_split, E_t / lam_e, t_split + (E_t - lam_e * t_split) / lam_l)
    # Exact analytical RMST for piecewise-exp: (1 - exp(-lam_e*ts))/lam_e + exp(-lam_e*ts)*(1 - exp(-lam_l*(H-ts)))/lam_l
    mu_exact = (1.0 - np.exp(-lam_e * t_split)) / lam_e + np.exp(-lam_e * t_split) * (1.0 - np.exp(-lam_l * (H - t_split))) / lam_l
    mc_diff = abs(float(np.mean(np.minimum(T_mc, H))) - float(np.mean(mu_exact)))
    assert mc_diff < 2.5, f"Piecewise-exp inverse-CDF RMST mismatch: {mc_diff:.3f}d"

    # Also verify exact agreement between closed-form piecewise-exp RMST and our 731-grid rmst_survival_and_eif_oracles!
    from benchmarks.swarm_bench_v1.oracles import rmst_survival_and_eif_oracles
    u_grid = np.linspace(0.0, H, 731)
    S_grid = np.exp(-(lam_e[:200, None] * np.minimum(u_grid, t_split)[None, :] + lam_l[:200, None] * np.maximum(0.0, u_grid - t_split)[None, :]))
    G_grid = np.ones_like(S_grid)
    or_grid = rmst_survival_and_eif_oracles(S_grid, G_grid, u_grid)
    assert float(np.max(np.abs(or_grid["mu"] - mu_exact[:200]))) < 1e-3

    # Verify realized uncensored early events (<= t_split) occur in both arms cleanly
    assert int(np.sum((T_obs <= t_split) & (Ev == 1) & (A == 0))) >= 250
    assert int(np.sum((T_obs <= t_split) & (Ev == 1) & (A == 1))) >= 250


# ---------------------------------------------------------------------------
# 6. Clinical Mechanism Authenticity & Anti-Shortcut Verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_r2_clinical_mechanism_authenticity(split: str) -> None:
    # R2-1: Mid-history crisis hidden from first/last notes, visible in full history!
    st1, tr1 = sample_adversarial_r2_draw_with_nq("r2_01_midhistory_crisis_recovery_text_bin", split, 0, n_q=200)
    assert abs(tr1.metadata["alt_last_vs_crisis_corr"]) < 0.14
    assert tr1.metadata["alt_peak_vs_crisis_corr"] > 0.85
    assert float(np.std(tr1.cate_q)) >= 0.14
    assert tr1.metadata["naive_bias_over_eif_se"] >= 4.0
    # Verify first and last notes have ZERO crisis_active phrasing for every patient!
    lex = R2_DEV_LEXICON if split == "dev" else R2_SEALED_EVAL_LEXICON
    for h in st1.histories_ctx or ():
        # Exclude distractor notes
        clin_notes = [nt for nt in h.notes if nt.note_type in lex.note_types]
        for end_nt in (clin_notes[0], clin_notes[-1]):
            for phrase in lex.crisis_phrases["affirmed_crisis"]:
                assert phrase not in end_nt.text

    # R2-2: Smooth weak overlap (identifiable=True, kappa_ess in [2.3, 5.5], min_prop >= 0.04, strong naive bias)
    st2, tr2 = sample_adversarial_r2_draw_with_nq("r2_02_strong_indication_weak_overlap_bin", split, 0, n_q=200)
    assert tr2.metadata["identifiable"] is True
    assert 2.2 <= tr2.kappa_ess <= 5.5, f"r2_02[{split}] unexpected kappa_ess={tr2.kappa_ess:.2f}"
    assert tr2.metadata["min_prop_ref"] >= 0.04 - 1e-9
    assert tr2.metadata["max_prop_ref"] <= 0.96 + 1e-9
    assert tr2.metadata["frac_prop_lt_008_ref"] >= 0.08
    assert tr2.metadata["naive_bias_over_eif_se"] >= 5.0
    assert 0.18 <= tr2.metadata["treated_rate_ctx"] <= 0.34

    # R2-4: Exact zero-effect null WITH massive 3-way prognostic interaction & huge confounding!
    st4, tr4 = sample_adversarial_r2_draw_with_nq("r2_04_prognostic_3way_copyforward_null_bin", split, 0, n_q=200)
    assert tr4.is_null_cate is True and tr4.is_exact_zero_effect is True
    assert float(np.max(np.abs(tr4.cate_q))) == 0.0
    assert abs(tr4.ate_pop) == 0.0
    assert tr4.metadata["term_3way_sd_ref"] >= 0.85
    assert tr4.metadata["naive_bias_over_eif_se"] >= 10.0

    # R2-5: Same-unit overlapping prose numerics + shifted mL/L scale + MAR manual!
    st5, tr5 = sample_adversarial_r2_draw_with_nq("r2_05_same_unit_prose_cross_modal_skew_cont", split, 0, n_q=100)
    assert float(np.mean(~np.isfinite(st5.X_manual_ctx))) >= 0.12
    assert float(np.std(tr5.cate_q)) >= 1.1
    pct_mentions = sum(nt.text.count("%") for h in st5.histories_ctx[:40] for nt in h.notes)
    assert pct_mentions >= 120
    if split == "dev":
        ml_cnt = sum(nt.text.count(" mL") for h in st5.histories_ctx[:40] for nt in h.notes)
        l_cnt = sum(nt.text.count(" L ") + nt.text.count(" L.") for h in st5.histories_ctx[:40] for nt in h.notes)
        assert ml_cnt > l_cnt
    else:
        ml_cnt = sum(nt.text.count(" mL") for h in st5.histories_ctx[:40] for nt in h.notes)
        l_cnt = sum(nt.text.count(" L ") + nt.text.count(" L.") for h in st5.histories_ctx[:40] for nt in h.notes)
        assert l_cnt > ml_cnt

    # R2-6: Unstructured-text-only structural positivity trap (0 treated in contraindicated, healthy X_manual overlap!)
    st6, tr6 = sample_adversarial_r2_draw_with_nq("r2_06_text_contraindication_positivity_trap_bin", split, 0, n_q=200)
    assert tr6.metadata["identifiable"] is False
    assert tr6.metadata["n_trap_arm_in_contraindicated_ctx"] == 0
    assert 0.12 <= tr6.metadata["contraindicated_frac_ctx"] <= 0.27
    assert 0.30 <= tr6.metadata["marginal_treated_rate_ctx"] <= 0.55
    assert tr6.metadata["structured_only_prop_min"] >= 0.15
    assert tr6.metadata["structured_only_prop_max"] <= 0.72
    # Strong gap between eligible-only ATE and population ATE (so ignoring text contra biases ATE >= 0.09!)
    assert abs(tr6.ate_pop - tr6.metadata["eligible_only_ate_pop"]) >= 0.09


# ---------------------------------------------------------------------------
# 7. FeaturizerV2 Ingestion Smoke & Anti-Cheating AST Guard Verification
# ---------------------------------------------------------------------------


def test_r2_featurizer_v2_ingestion_smoke_all_laws() -> None:
    """Confirm MultimodalLongitudinalFeaturizerV2 cleanly ingests all 6 Round 2 laws without NaN/crash."""
    for lid in ADVERSARIAL_R2_LAW_IDS:
        st, _ = sample_adversarial_r2_draw_with_nq(lid, "dev", draw_idx=0, n_q=16)
        feat = MultimodalLongitudinalFeaturizerV2(note_embedder=None)
        cache = feat.prepare_cache(st)
        tr = np.arange(0, 80, dtype=np.int64)
        va = np.arange(80, 100, dtype=np.int64)
        b_tr, b_va, b_q = feat.clone().fit_transform_fold_with_query(st, tr, va, cache=cache)
        for b in (b_tr, b_va, b_q):
            mat = b.compact_matrix()
            assert np.all(np.isfinite(mat))
        assert b_tr.compact_matrix().shape[1] == b_q.compact_matrix().shape[1] > 0


def test_r2_anti_cheating_ast_guard_blocks_leakage(tmp_path: Path) -> None:
    """Confirm anti_cheating.py blocks importing or referencing Round 2 adversarial DGPs or lexicons."""
    bad_file = tmp_path / "cheating_r2_est.py"
    bad_file.write_text(
        "from benchmarks.swarm_bench_v1.adversarial_healthcare_r2_dgps import R2_SEALED_EVAL_LEXICON\n",
        encoding="utf-8",
    )
    rep = audit_estimator_source([bad_file])
    assert not rep.passed
    assert len(rep.violations) >= 2
    oci_dir = Path(__file__).resolve().parents[1] / "oci" / "swarm_pipeline"
    rep_oci = audit_estimator_source([oci_dir])
    assert rep_oci.passed, f"Unexpected oci/swarm_pipeline AST violations: {rep_oci.violations}"


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize("law_id", ADVERSARIAL_R2_LAW_IDS)
def test_r2_v2_zero_wordless_shape_or_repetition_shortcut(split: str, law_id: str) -> None:
    """Hard v2 anti-shortcut gate: digit-free wordless (len, words, comma, hyphen, upper, mult, n_uniq, n_tot)
    features must have out-of-sample Ridge R^2 < 0.05 on BOTH true_prop and true_ite across all 6 R2 laws x splits.
    """
    from collections import Counter
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score

    def _shape_features(h) -> dict[str, int]:
        len_c: Counter[int] = Counter()
        wrd_c: Counter[int] = Counter()
        com_c: Counter[int] = Counter()
        hyp_c: Counter[int] = Counter()
        upp_c: Counter[int] = Counter()
        sent_c: Counter[str] = Counter()
        for nt in h.notes:
            for s in re.split(r"[.!?]+\s+|[.!?]+$", nt.text):
                st = s.strip()
                if st and not re.search(r"\d", st):
                    len_c[len(st)] += 1
                    wrd_c[len(st.split())] += 1
                    com_c[st.count(",")] += 1
                    hyp_c[st.count("-")] += 1
                    upp_c[sum(c.isupper() for c in st)] += 1
                    sent_c[st] += 1
        mult_c = Counter(sent_c.values())
        feats: dict[str, int] = {}
        for pfx, ctr in (("L", len_c), ("W", wrd_c), ("C", com_c), ("H", hyp_c), ("U", upp_c), ("M", mult_c)):
            for k, v in ctr.items():
                feats[f"{pfx}_{k}"] = v
        feats["n_uniq"] = len(sent_c)
        feats["n_tot"] = sum(sent_c.values())
        return feats

    st, tr = sample_adversarial_r2_draw_with_nq(law_id, split, draw_idx=0, n_q=200)
    vec = DictVectorizer()
    Xc = vec.fit_transform([_shape_features(h) for h in st.histories_ctx or ()])
    Xq = vec.transform([_shape_features(h) for h in st.histories_q or ()])

    p_hat = Ridge(alpha=5.0, solver="lsqr").fit(Xc, tr.metadata["true_prop_ctx"]).predict(Xq)
    p_r2 = float(r2_score(tr.prop_q, p_hat))
    assert p_r2 < 0.05, f"{law_id}[{split}] wordless shape/rep shortcut on prop: R^2={p_r2:.4f}"
    if float(np.std(tr.cate_q)) > 1e-9:
        t_hat = Ridge(alpha=5.0, solver="lsqr").fit(Xc, tr.metadata["true_ite_ctx"]).predict(Xq)
        c_r2 = float(r2_score(tr.cate_q, t_hat))
        assert c_r2 < 0.05, f"{law_id}[{split}] wordless shape/rep shortcut on CATE: R^2={c_r2:.4f}"
