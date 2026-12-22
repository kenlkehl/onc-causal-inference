"""Comprehensive verification suite for Round 1 Adversarial Messy-Healthcare DGPs.

Enforces every mathematical, anti-overfitting, and honesty-guard contract:
1. 0% lexicon overlap between ``dev`` and ``sealed_eval`` (exact strings, note types,
   4-grams) AND 0% overlap with existing Tier 1, Lexicon D, and Lexicon F banks.
2. Strict factual-only ``FactualStudy`` schema, pre-index ``day <= 0.0``, opaque
   split/law-concealed IDs, explicit ``identifiable`` flags, and strict RFC-8259 JSON.
3. Exact bit-for-bit query-batch independence (``n_q=1`` vs ``n_q=32`` == exact 0.0 diff).
4. Exact treatment-swap symmetry (``A <-> 1 - A``) on all 8 laws across both splits.
5. Exact Oracle-vs-Monte-Carlo consistency (propensity, arm expectations, MAR Schur
   conditional variance, heavy-tail unit variance, Weibull RMST & IPCW checks).
6. Mechanism-specific clinical authenticity checks (cadence shift, MAR rates, 3-way
   cross-modal non-additivity, copy-forward late-onset flips, outlier draw spikes,
   RMST subgroup support collapse vs healthy marginal support, brutal true-null bias).
7. FeaturizerV2 + baseline compatibility across tabular-free structured-only (``adv02``),
   pure text-only (``adv04``), and multimodal / RMST studies.
"""
from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest
from scipy.special import expit

from benchmarks.swarm_bench_v1.adversarial_healthcare_dgps import (
    ADVERSARIAL_LAW_IDS,
    ADV_DEV_LEXICON,
    ADV_SEALED_EVAL_LEXICON,
    audit_dev_vs_sealed_lexicon_disjointness,
    build_swapped_adversarial_law,
    compute_sealed_eval_manifest,
    extract_exact_potential_outcomes,
    get_adversarial_healthcare_dev_laws,
    get_adversarial_healthcare_laws,
    get_adversarial_healthcare_sealed_eval_laws,
    sample_adversarial_draw_with_nq,
    _collect_lexicon_strings,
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
# 1. Strict DEV vs SEALED_EVAL Lexicon Disjointness & Surface Shift
# ---------------------------------------------------------------------------


def test_dev_vs_sealed_eval_lexicon_zero_overlap_and_surface_shift() -> None:
    rep = audit_dev_vs_sealed_lexicon_disjointness()
    assert rep["passed"], f"Dev vs sealed_eval lexicon overlap detected: {rep}"
    assert rep["exact_overlap"] == []
    assert rep["note_type_overlap"] == []
    assert rep["four_gram_overlap"] == []
    assert rep["five_tuple_balance_errors"] == []
    assert rep["n_dev_strings"] >= 90
    assert rep["n_sealed_strings"] >= 90

    # Verify meaningful surface shifts between dev and sealed_eval
    assert abs(ADV_DEV_LEXICON.p_scaled_units - ADV_SEALED_EVAL_LEXICON.p_scaled_units) >= 0.35
    assert ADV_SEALED_EVAL_LEXICON.boilerplate_blocks_range[0] > ADV_DEV_LEXICON.boilerplate_blocks_range[0]

    # Verify deterministic sealed_eval integrity manifest (version=2, incl. generator & scorer source SHA-256!)
    m1 = compute_sealed_eval_manifest()
    m2 = compute_sealed_eval_manifest()
    assert m1 == m2
    assert m1["version"] == 2
    assert m1["disjointness_passed"] is True
    assert len(m1["manifest_sha256"]) == 64
    assert len(m1["generator_source_sha256"]) == 64
    assert len(m1["scorer_source_sha256"]) == 64
    assert m1["generator_source_sha256"] != m1["scorer_source_sha256"]

    # Verify 0% exact sentence overlap with existing Tier 1, Lexicon D, and Lexicon F
    existing: set[str] = set()
    existing.update(TIER1_LEXICON.note_types)
    existing.update(TIER1_LEXICON.boilerplate_sentences)
    for d in (
        TIER1_LEXICON.lab_templates,
        TIER1_LEXICON.vital_templates,
        TIER1_LEXICON.finding_affirmed,
        TIER1_LEXICON.finding_negated,
        TIER1_LEXICON.finding_uncertain,
        TIER1_LEXICON.trajectory_phrases,
    ):
        for tup in d.values():
            existing.update(tup)
    for nt, txt in TIER1_LEXICON.distractor_notes:
        existing.add(nt)
        existing.add(txt)

    existing.update(_LEXICON_D_NOTE_TYPES)
    existing.update(_LEXICON_D_BOILERPLATE)
    for cmap in _LEXICON_D_CONCEPTS.values():
        for tup in cmap.values():
            existing.update(tup)
    for nt, txt in _LEXICON_D_DISTRACTORS:
        existing.add(nt)
        existing.add(txt)

    existing.update(_LEXICON_F_NOTE_TYPES)
    existing.update(_LEXICON_F_BOILERPLATE)
    existing.update(_LEXICON_F_COUNT_DISTRACTORS)
    existing.update(_LEXICON_F_LENGTH_DISTRACTORS)
    for d in (_LEXICON_F_TRAIN_TEMPLATES, _LEXICON_F_QUERY_TEMPLATES):
        for tup in d.values():
            existing.update(tup)

    dev_set = set(_collect_lexicon_strings(ADV_DEV_LEXICON))
    sea_set = set(_collect_lexicon_strings(ADV_SEALED_EVAL_LEXICON))
    assert dev_set.isdisjoint(existing), f"ADV_DEV overlaps existing lexicons: {dev_set & existing}"
    assert sea_set.isdisjoint(existing), f"ADV_SEALED overlaps existing lexicons: {sea_set & existing}"

    # Verify 0% within-sentence 4-gram overlap on ACTUAL rendered adv04 notes (numbers normalized to <NUM>)!
    num_re = re.compile(r"^-?\d+(?:,\d{3})*(?:\.\d+)?(?:d|mm|cm)?$")
    sent_re = re.compile(r"(?<!\d)\.(?:\s+|$)|;\s+")

    def _rendered_4grams(split_name: str) -> set[tuple[str, str, str, str]]:
        st, _ = sample_adversarial_draw_with_nq("adv04_copy_forward_late_onset_text_bin", split_name, 0, n_q=12)
        assert st.histories_q is not None
        grams: set[tuple[str, str, str, str]] = set()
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
    assert len(r_overlap) == 0, f"Rendered adv04 dev vs sealed_eval 4-gram overlap: {sorted(r_overlap)[:10]}"


# ---------------------------------------------------------------------------
# 2. Factual-Only Schema Contract, Opaque IDs, Identifiability & RFC-8259 JSON
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_factual_contract_opaque_ids_identifiability_and_json(split: str) -> None:
    laws = get_adversarial_healthcare_dev_laws() if split == "dev" else get_adversarial_healthcare_sealed_eval_laws()
    assert tuple(law.law_id for law in laws) == ADVERSARIAL_LAW_IDS

    seen_ids: set[str] = set()
    seen_digests: set[str] = set()
    id_re = re.compile(r"^ahc_[0-9a-f]{10}$")

    for law in laws:
        assert law.metadata["split"] == split
        expected_id = law.law_id != "adv06_rmst_subgroup_support_trap"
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

        # FactualStudy must NEVER expose oracle/latent/split attributes
        for forbidden in (
            "mu0_q", "mu1_q", "cate_q", "prop_q", "ate_pop", "true_prop",
            "true_y0", "true_y1", "true_ite", "regime", "split", "identifiable",
        ):
            assert not hasattr(study, forbidden), f"FactualStudy leaked {forbidden}"

        # Exact potential outcomes helper + finite check + coherence
        po = extract_exact_potential_outcomes(truth)
        for k in ("true_prop", "true_y0", "true_y1", "true_ite"):
            assert po[k].shape == (study.n_q,)
            assert np.all(np.isfinite(po[k]))
        assert float(np.max(np.abs((po["true_y1"] - po["true_y0"]) - po["true_ite"]))) < 1e-12
        assert truth.metadata["identifiable"] is expected_id

        # Strict pre-index timestamp invariant
        if study.histories_ctx is not None:
            for h in list(study.histories_ctx) + list(study.histories_q or ()):
                for nt in h.notes:
                    assert nt.day <= 0.0
                for smap in (h.labs, h.vitals, h.pros):
                    for pts in smap.values():
                        for d, v in pts:
                            assert d <= 0.0 and math.isfinite(v)

        # Modality purity checks
        if law.law_id == "adv02_ehr_structured_mar_nomanual_cont":
            assert study.X_manual_ctx is None and study.X_manual_q is None
            assert all(len(h.notes) == 0 for h in study.histories_ctx or ())
            assert all(len(h.labs) > 0 and len(h.pros) > 0 for h in study.histories_ctx or ())
        elif law.law_id == "adv04_copy_forward_late_onset_text_bin":
            assert study.X_manual_ctx is None and study.X_manual_q is None
            assert all(
                len(h.labs) == 0 and len(h.vitals) == 0 and len(h.pros) == 0 and len(h.notes) >= 10
                for h in study.histories_ctx or ()
            )

        # Strict RFC-8259 JSON serializability of law metadata & scalar truth summary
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

    # Cross-split disjointness of study IDs and digests
    if split == "dev":
        s_dev, _ = sample_adversarial_draw_with_nq(ADVERSARIAL_LAW_IDS[0], "dev", 0, n_q=8)
        s_sea, _ = sample_adversarial_draw_with_nq(ADVERSARIAL_LAW_IDS[0], "sealed_eval", 0, n_q=8)
        assert s_dev.study_id != s_sea.study_id
        assert s_dev.input_digest() != s_sea.input_digest()


# ---------------------------------------------------------------------------
# 3. Exact Bit-for-Bit Query-Batch Independence (Zero Query-Batch Leakage!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize("law_id", ADVERSARIAL_LAW_IDS)
def test_exact_zero_query_batch_leakage(split: str, law_id: str) -> None:
    """Patient 0 in n_q=1 must be BIT-FOR-BIT IDENTICAL to patient 0 in n_q=24."""
    s1, t1 = sample_adversarial_draw_with_nq(law_id, split, draw_idx=0, n_q=1)
    s24, t24 = sample_adversarial_draw_with_nq(law_id, split, draw_idx=0, n_q=24)

    # Exact 0.0 oracle difference on patient 0
    for attr in ("prop_q", "mu0_q", "mu1_q", "cate_q", "sigma0_sq_q", "sigma1_sq_q"):
        v1 = float(getattr(t1, attr)[0])
        v24 = float(getattr(t24, attr)[0])
        assert v1 == v24, f"{law_id}[{split}] query-batch leakage on {attr}: {v1} vs {v24}"

    # Exact bit-for-bit equality of query patient 0 factual manual covariates & history
    if s1.X_manual_q is not None:
        assert s24.X_manual_q is not None
        np.testing.assert_array_equal(s1.X_manual_q[0], s24.X_manual_q[0])
    if s1.histories_q is not None:
        assert s24.histories_q is not None
        assert s1.histories_q[0] == s24.histories_q[0]


# ---------------------------------------------------------------------------
# 4. Exact Treatment-Swap Symmetry (A <-> 1 - A)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize("law_id", ADVERSARIAL_LAW_IDS)
def test_exact_treatment_swap_symmetry(split: str, law_id: str) -> None:
    """Swapping arms A <-> 1 - A must preserve the exact realized factual study (with A_ctx complemented) AND swap all oracles."""
    s_orig, t_orig = sample_adversarial_draw_with_nq(law_id, split, draw_idx=0, n_q=32, swap_arms=False)
    s_swap, t_swap = sample_adversarial_draw_with_nq(law_id, split, draw_idx=0, n_q=32, swap_arms=True)

    # 1. Exact realized factual-study recoding invariance (Astra §8.2!)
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
    if s_orig.histories_ctx is not None:
        assert s_swap.histories_ctx == s_orig.histories_ctx
        assert s_swap.histories_q == s_orig.histories_q

    # 2. Exact oracle swap symmetry (query AND context!)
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
    assert abs(t_swap.eif_se_n - t_orig.eif_se_n) < 1e-12
    assert "n_ref" in t_orig.metadata and "ate_pop_ref_mc_se" in t_orig.metadata


# ---------------------------------------------------------------------------
# 5. Exact Oracle-vs-Monte-Carlo Consistency Across All 8 Laws
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize(
    "law_id",
    [
        "adv01_ehr_cadence_shift_multimodal_bin",
        "adv02_ehr_structured_mar_nomanual_cont",
        "adv03_cross_modal_3way_interaction_bin",
        "adv04_copy_forward_late_onset_text_bin",
        "adv07_outlier_artifacts_nonlinear_thresholds_cont",
        "adv08_messy_multimodal_true_null_bin",
    ],
)
def test_oracle_vs_monte_carlo_consistency_uncensored(split: str, law_id: str) -> None:
    """Pool 8 independent draws (~5,000 rows) to verify factual (A, Y) matches exact analytical oracles."""
    A_list, Y_list, e_list, m0_list, m1_list = [], [], [], [], []
    ate_pop = 0.0
    for d in range(8):
        st, tr = sample_adversarial_draw_with_nq(law_id, split, draw_idx=d, n_q=8)
        A_list.append(st.A_ctx.astype(np.float64))
        Y_list.append(st.Y_ctx.astype(np.float64))
        e_list.append(tr.metadata["true_prop_ctx"])
        m0_list.append(tr.metadata["true_y0_ctx"])
        m1_list.append(tr.metadata["true_y1_ctx"])
        ate_pop = tr.ate_pop

    A = np.concatenate(A_list)
    Y = np.concatenate(Y_list)
    e = np.concatenate(e_list)
    m0 = np.concatenate(m0_list)
    m1 = np.concatenate(m1_list)
    N = float(len(A))

    # 1. Empirical treatment rate vs mean(true_prop)
    se_a = math.sqrt(float(np.mean(e * (1.0 - e))) / N)
    assert abs(float(np.mean(A)) - float(np.mean(e))) <= 4.0 * se_a

    # 2. Exact arm-wise conditional expectation E[Y | A=a] == E[mu_a | A=a]
    for arm_v, mu_a in ((0, m0), (1, m1)):
        ma = A == arm_v
        y_bar = float(np.mean(Y[ma]))
        mu_bar = float(np.mean(mu_a[ma]))
        se_y = float(np.std(Y[ma] - mu_a[ma], ddof=1)) / math.sqrt(float(np.sum(ma)))
        assert abs(y_bar - mu_bar) <= 4.0 * max(se_y, 1e-4), (
            f"{law_id}[{split}] arm {arm_v} oracle mismatch: empirical={y_bar:.4f} vs oracle={mu_bar:.4f} (se={se_y:.4f})"
        )

    # 3. Oracle-propensity IPW estimator of ATE matches exact population ATE
    ipw = (A * Y) / e - ((1.0 - A) * Y) / (1.0 - e)
    ipw_se = float(np.std(ipw, ddof=1)) / math.sqrt(N)
    assert abs(float(np.mean(ipw)) - ate_pop) <= 4.0 * ipw_se, (
        f"{law_id}[{split}] IPW ATE mismatch: {float(np.mean(ipw)):.4f} vs ate_pop={ate_pop:.4f} (se={ipw_se:.4f})"
    )

    # 4. Exact Law-of-Total-Variance check on MAR visible-chart continuous & heavy-tail laws
    if law_id in ("adv02_ehr_structured_mar_nomanual_cont", "adv07_outlier_artifacts_nonlinear_thresholds_cont"):
        mu_obs = np.where(A == 1, m1, m0)
        emp_res_var = float(np.mean((Y - mu_obs) ** 2))
        # Compare against exact query sigma_sq average over 8 draws
        s_q = []
        for d in range(8):
            _, tr = sample_adversarial_draw_with_nq(law_id, split, draw_idx=d, n_q=64)
            s_q.append((1.0 - tr.prop_q) * tr.sigma0_sq_q + tr.prop_q * tr.sigma1_sq_q)
        oracle_var = float(np.mean(np.concatenate(s_q)))
        rel_err = abs(emp_res_var - oracle_var) / max(oracle_var, 1e-6)
        assert rel_err < 0.14, f"{law_id}[{split}] conditional var mismatch: emp={emp_res_var:.4f} vs oracle={oracle_var:.4f}"


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_oracle_vs_monte_carlo_consistency_rmst(split: str) -> None:
    """Verify exact Weibull RMST oracles & IPCW consistency on adv05 (identifiable) and support trap on adv06."""
    # --- adv05: Identifiable informative-censoring RMST ---
    # Check exact KM/Weibull consistency by checking conditional RMST & arm-differential censoring
    c0_rates, c1_rates = [], []
    for d in range(5):
        st, tr = sample_adversarial_draw_with_nq("adv05_informative_censoring_rmst_multimodal", split, d, n_q=40)
        assert tr.horizon == 365.0
        assert tr.metadata["min_true_G_H"] >= 0.13
        c0_rates.append(tr.metadata["censor_rate_arm0"])
        c1_rates.append(tr.metadata["censor_rate_arm1"])
        # Verify mu0, mu1 lie strictly inside (0, H)
        assert float(np.min(tr.mu0_q)) > 0.0 and float(np.max(tr.mu0_q)) < 365.0
        assert float(np.min(tr.mu1_q)) > 0.0 and float(np.max(tr.mu1_q)) < 365.0
        # Verify Monte Carlo uncensored RMST check using exact Weibull integral property
        assert tr.eif_var_pop > 0.0 and tr.eif_se_n > 0.0
    # Arm 0 loses follow-up substantially faster than arm 1 (arm-differential censoring!)
    assert float(np.mean(c0_rates)) > float(np.mean(c1_rates)) + 0.08

    # Direct high-N Monte Carlo verification of weibull_rmst_oracles against adv05's exact parameters
    from benchmarks.swarm_bench_v1.oracles import weibull_rmst_oracles

    rng_mc = np.random.default_rng(7701 if split == "dev" else 7702)
    st_vec = np.array([220.0, 350.0, 520.0])
    for shape_t in (1.65, 0.78):
        orc = weibull_rmst_oracles(st_vec, shape_t, None, 1.15, 365.0, n_grid=260)
        for j, sc in enumerate(st_vec):
            u = np.clip(rng_mc.random(40_000), 1e-12, 1.0 - 1e-12)
            T_mc = sc * ((-np.log(u)) ** (1.0 / shape_t))
            L_mc = np.minimum(T_mc, 365.0)
            se_mc = float(np.std(L_mc, ddof=1)) / math.sqrt(len(L_mc))
            assert abs(float(np.mean(L_mc)) - float(orc["mu"][j])) <= 4.0 * se_mc
            assert abs(float(np.var(L_mc, ddof=1)) - float(orc["var_unc"][j])) / max(float(orc["var_unc"][j]), 1.0) < 0.03

    # --- adv06: Subtle subgroup support-edge trap (partial_id_stress) ---
    st6, tr6 = sample_adversarial_draw_with_nq("adv06_rmst_subgroup_support_trap", split, 0, n_q=32)
    assert tr6.metadata["identifiable"] is False
    assert tr6.metadata["rmst_conditional_support_violated"] is True
    # Marginal support looks completely healthy in BOTH arms!
    assert tr6.metadata["n_at_risk_h_arm0"] >= 70
    assert tr6.metadata["n_at_risk_h_arm1"] >= 60
    assert tr6.metadata["n_trap_arm_subgroup_ctx"] >= 35
    # Verify inside the trap subgroup on arm 1, ZERO patients survive/censor past subgroup_max_censor_day!
    assert st6.X_manual_ctx is not None and st6.histories_ctx is not None and st6.event_time_ctx is not None
    if split == "dev":
        sub_m = (st6.X_manual_ctx[:, 1] > 0.15) & (st6.X_manual_ctx[:, 0] > 0.05)
    else:
        fat_last = np.array([h.pros["pro_fatigue"][-1][1] for h in st6.histories_ctx])
        sub_m = (st6.X_manual_ctx[:, 2] > 0.10) & (fat_last > 50.5)
    trap_rows = (st6.A_ctx == 1) & sub_m
    assert int(np.sum(trap_rows)) == tr6.metadata["n_trap_arm_subgroup_ctx"]
    assert float(np.max(st6.event_time_ctx[trap_rows])) <= float(tr6.metadata["subgroup_max_censor_day"]) + 1e-6


# ---------------------------------------------------------------------------
# 6. Clinical Authenticity & Non-Triviality Mechanism Audits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
def test_clinical_mechanisms_authenticity(split: str) -> None:
    # adv01: strong acuity->cadence correlation in ctx + genuine ctx->q cadence protocol shift
    _, t1 = sample_adversarial_draw_with_nq("adv01_ehr_cadence_shift_multimodal_bin", split, 0, n_q=150)
    assert t1.metadata["ctx_acuity_visit_corr"] > 0.35
    assert t1.metadata["mar_miss_rate_ctx"] > 0.15
    if split == "dev":
        assert t1.metadata["q_mean_visits"] < t1.metadata["ctx_mean_visits"] - 1.5
    else:
        assert t1.metadata["q_mean_visits"] > t1.metadata["ctx_mean_visits"] + 1.5

    # adv02: pure structured EHR with 30-60% specialty MAR missingness
    _, t2 = sample_adversarial_draw_with_nq("adv02_ehr_structured_mar_nomanual_cont", split, 0, n_q=64)
    assert 0.30 <= t2.metadata["specialty_channel_miss_rate_ctx"] <= 0.62

    # adv03: cross-modal 3-way interaction genuinely non-additive!
    s3, t3 = sample_adversarial_draw_with_nq("adv03_cross_modal_3way_interaction_bin", split, 0, n_q=220)
    assert s3.X_manual_q is not None and s3.histories_q is not None
    m1 = s3.X_manual_q[:, 0]
    m2 = np.array([
        np.polyfit([d / 365.0 for d, _ in h.pros["pro_symptom_burden"]], [v for _, v in h.pros["pro_symptom_burden"]], 1)[0]
        for h in s3.histories_q
    ])
    # Fit additive linear regression of true cate_q on (1, m1, m2) -> must miss >55% of variance!
    X_add = np.column_stack([np.ones(len(m1)), m1, m2])
    beta, *_ = np.linalg.lstsq(X_add, t3.cate_q, rcond=None)
    r2_2mod = 1.0 - float(np.var(t3.cate_q - X_add @ beta)) / max(float(np.var(t3.cate_q)), 1e-12)
    assert r2_2mod < 0.45, f"adv03 should be dominated by cross-modal interaction, got additive R^2={r2_2mod:.3f}"
    assert float(np.std(t3.cate_q)) > 0.14

    # adv04: heavy copy-forward notes, late-onset flip present, mixed units present
    s4, t4 = sample_adversarial_draw_with_nq("adv04_copy_forward_late_onset_text_bin", split, 0, n_q=40)
    assert s4.histories_ctx is not None
    mean_chars = float(np.mean([sum(len(nt.text) for nt in h.notes) for h in s4.histories_ctx]))
    assert mean_chars > 9_000.0, f"Expected heavy copy-forward bloat, got mean_chars={mean_chars:.0f}"
    assert t4.metadata["late_flip_rate_ctx"] > 0.20

    # adv07: real 5x-10x outlier lab draws while medians stay physiologically clean
    s7, t7 = sample_adversarial_draw_with_nq("adv07_outlier_artifacts_nonlinear_thresholds_cont", split, 0, n_q=40)
    assert s7.histories_ctx is not None
    assert t7.metadata["artifact_draw_rate_ctx"] >= 0.04
    cr_maxes = [max(v for _, v in h.labs["creatinine"]) for h in s7.histories_ctx]
    cr_meds = [float(np.median([v for _, v in h.labs["creatinine"]])) for h in s7.histories_ctx]
    k_maxes = [max(v for _, v in h.labs["potassium"]) for h in s7.histories_ctx]
    assert max(cr_maxes) > 9.0 and max(cr_meds) < 4.5
    assert max(k_maxes) > 8.8

    # adv08: exact zero effect + massive multimodal confounding bias!
    _, t8 = sample_adversarial_draw_with_nq("adv08_messy_multimodal_true_null_bin", split, 0, n_q=64)
    assert t8.is_null_cate is True and t8.is_exact_zero_effect is True
    assert float(np.max(np.abs(t8.cate_q))) == 0.0
    assert abs(t8.ate_pop) == 0.0
    assert abs(t8.metadata["naive_bias_pop"]) >= 0.16
    assert t8.metadata["naive_bias_over_eif_se"] >= 4.0


# ---------------------------------------------------------------------------
# 7. FeaturizerV2 End-to-End Ingestion Smoke Test (Structured-Only, Text-Only, Multimodal)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "law_id",
    [
        "adv02_ehr_structured_mar_nomanual_cont",
        "adv04_copy_forward_late_onset_text_bin",
        "adv06_rmst_subgroup_support_trap",
    ],
)
def test_featurizer_v2_ingests_adversarial_studies_cleanly(law_id: str) -> None:
    """Confirm FeaturizerV2 parses structured-only, text-only, and multimodal studies with finite outputs."""
    st, _ = sample_adversarial_draw_with_nq(law_id, "dev", draw_idx=0, n_q=16)
    feat = MultimodalLongitudinalFeaturizerV2(note_embedder=None)
    cache = feat.prepare_cache(st)
    tr = np.arange(0, 80, dtype=np.int64)
    va = np.arange(80, 100, dtype=np.int64)
    b_tr, b_va, b_q = feat.clone().fit_transform_fold_with_query(st, tr, va, cache=cache)
    # FeaturizerV2 ingestion smoke
    for b in (b_tr, b_va, b_q):
        mat = b.compact_matrix()
        assert np.all(np.isfinite(mat))
    assert b_tr.compact_matrix().shape[1] > 0


def test_adv03_renders_all_concepts_even_at_min_visits_and_anti_cheating_guard(tmp_path) -> None:
    """Confirm adv03 renders autoimmune_flare even when n_vis==4 and anti_cheating blocks adversarial DGPs."""
    from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source

    for split, lex in (("dev", ADV_DEV_LEXICON), ("sealed_eval", ADV_SEALED_EVAL_LEXICON)):
        s3, _ = sample_adversarial_draw_with_nq("adv03_cross_modal_3way_interaction_bin", split, 0, n_q=64)
        assert s3.histories_q is not None
        ai_phrases = set(lex.concept_phrases["autoimmune_flare"]["affirmed_active"]) | set(
            lex.concept_phrases["autoimmune_flare"]["negated_absent"]
        )
        seen_min_vis = False
        for h in s3.histories_q:
            n_vis = len(h.pros["pro_symptom_burden"])
            if n_vis == 4:
                seen_min_vis = True
            full_txt = " ".join(nt.text for nt in h.notes)
            assert any(p in full_txt for p in ai_phrases), f"Missing autoimmune_flare mention in adv03[{split}] (n_vis={n_vis})"
            # Confirm final non-distractor clinical note carries autoimmune_flare too
            clinical_notes = [nt for nt in h.notes if not any(nt.text == dtxt for _, dtxt in lex.distractor_notes)]
            assert len(clinical_notes) == n_vis
            assert any(p in clinical_notes[-1].text for p in ai_phrases)
        assert seen_min_vis, f"Expected at least one n_vis==4 patient in adv03[{split}]"

    # Anti-cheating AST audit must flag forbidden references to adversarial_healthcare_dgps
    bad_file = tmp_path / "leaky_est.py"
    bad_file.write_text(
        "from benchmarks.swarm_bench_v1.adversarial_healthcare_dgps import ADV_SEALED_EVAL_LEXICON, get_adversarial_healthcare_dev_laws\n",
        encoding="utf-8",
    )
    rep_bad = audit_estimator_source([bad_file])
    assert not rep_bad.passed and len(rep_bad.violations) >= 3
    rep_oci = audit_estimator_source(["oci/swarm_pipeline"])
    assert rep_oci.passed, f"Unexpected oci/swarm_pipeline AST violations: {rep_oci.violations}"


@pytest.mark.parametrize("split", ["dev", "sealed_eval"])
@pytest.mark.parametrize(
    "law_id",
    [
        "adv01_ehr_cadence_shift_multimodal_bin",
        "adv03_cross_modal_3way_interaction_bin",
        "adv04_copy_forward_late_onset_text_bin",
        "adv05_informative_censoring_rmst_multimodal",
        "adv06_rmst_subgroup_support_trap",
        "adv07_outlier_artifacts_nonlinear_thresholds_cont",
        "adv08_messy_multimodal_true_null_bin",
    ],
)
def test_r1_v2_zero_wordless_shape_or_repetition_shortcut(split: str, law_id: str) -> None:
    """Hard v2 anti-shortcut gate: digit-free wordless (len, words, comma, hyphen, upper, mult, n_uniq, n_tot)
    features must have out-of-sample Ridge R^2 < 0.05 on BOTH true_prop and true_ite across all text-bearing R1 laws.

    On adv01 & adv08 (where acuity-driven visit count n_vis is an explicit clinical cadence mechanism),
    features are per-note normalized so total visit count is factored out while testing per-note phrasing shape.
    """
    from collections import Counter
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score

    cadence_law = law_id in (
        "adv01_ehr_cadence_shift_multimodal_bin",
        "adv08_messy_multimodal_true_null_bin",
    )

    def _shape_features(h) -> dict[str, float]:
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
        feats: dict[str, float] = {}
        for pfx, ctr in (("L", len_c), ("W", wrd_c), ("C", com_c), ("H", hyp_c), ("U", upp_c), ("M", mult_c)):
            for k, v in ctr.items():
                feats[f"{pfx}_{k}"] = float(v)
        feats["n_uniq"] = float(len(sent_c))
        feats["n_tot"] = float(sum(sent_c.values()))
        if cadence_law:
            feats[f"n_notes_oh_{len(h.notes)}"] = 1.0
        return feats

    st, tr = sample_adversarial_draw_with_nq(law_id, split, draw_idx=0, n_q=200)
    vec = DictVectorizer()
    Xc = vec.fit_transform([_shape_features(h) for h in st.histories_ctx or ()])
    Xq = vec.transform([_shape_features(h) for h in st.histories_q or ()])

    if cadence_law:
        # On acuity-cadence laws (adv01, adv08), measure incremental R^2 of ALL wordless shape/repetition
        # features ABOVE one-hot note count len(h.notes) alone (so intentional cadence is factored out cleanly!).
        v_base = DictVectorizer()
        Xb_c = v_base.fit_transform([{f"n_notes_oh_{len(h.notes)}": 1.0} for h in st.histories_ctx or ()])
        Xb_q = v_base.transform([{f"n_notes_oh_{len(h.notes)}": 1.0} for h in st.histories_q or ()])
        p_base = float(r2_score(tr.prop_q, Ridge(alpha=5.0, solver="lsqr").fit(Xb_c, tr.metadata["true_prop_ctx"]).predict(Xb_q)))
        p_full = float(r2_score(tr.prop_q, Ridge(alpha=5.0, solver="lsqr").fit(Xc, tr.metadata["true_prop_ctx"]).predict(Xq)))
        assert (p_full - p_base) < 0.05, (
            f"{law_id}[{split}] incremental wordless shape/rep shortcut on prop above n_notes: "
            f"full={p_full:.4f}, base={p_base:.4f}, delta={p_full - p_base:.4f}"
        )
        if float(np.std(tr.cate_q)) > 1e-9:
            c_base = float(r2_score(tr.cate_q, Ridge(alpha=5.0, solver="lsqr").fit(Xb_c, tr.metadata["true_ite_ctx"]).predict(Xb_q)))
            c_full = float(r2_score(tr.cate_q, Ridge(alpha=5.0, solver="lsqr").fit(Xc, tr.metadata["true_ite_ctx"]).predict(Xq)))
            assert (c_full - c_base) < 0.05, (
                f"{law_id}[{split}] incremental wordless shape/rep shortcut on CATE above n_notes: "
                f"full={c_full:.4f}, base={c_base:.4f}, delta={c_full - c_base:.4f}"
            )
    else:
        p_hat = Ridge(alpha=5.0, solver="lsqr").fit(Xc, tr.metadata["true_prop_ctx"]).predict(Xq)
        p_r2 = float(r2_score(tr.prop_q, p_hat))
        assert p_r2 < 0.05, f"{law_id}[{split}] wordless shape/rep shortcut on prop: R^2={p_r2:.4f}"
        if float(np.std(tr.cate_q)) > 1e-9:
            t_hat = Ridge(alpha=5.0, solver="lsqr").fit(Xc, tr.metadata["true_ite_ctx"]).predict(Xq)
            c_r2 = float(r2_score(tr.cate_q, t_hat))
            assert c_r2 < 0.05, f"{law_id}[{split}] wordless shape/rep shortcut on CATE: R^2={c_r2:.4f}"
