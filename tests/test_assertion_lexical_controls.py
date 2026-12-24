"""Verification tests for assertion-word lexical-reuse controls & multi-seed Probe 6.

Enforces Astra ``6012fbcd`` §4.1 (Appendix #11) & §4.3 (Appendix #13) governance contracts:
1. ALL SIX permanently retired locked manifests (``R1 v2``, ``R2 v2``, ``Power v2``,
   ``R3 v1``, ``R4 v1``, ``R5 v1``) remain 100% BIT-EXACT UNTOUCHED!
2. Exact Appendix #11 reproduction on retired ``R5 v1`` site lexicons: template-level
   unambiguous assertion-word transfer from ``dev_ctx`` neuropathy gives AUROC
   ``0.9974`` (``dev_q``), ``0.9688`` (``sealed_ctx``), ``0.9115`` (``sealed_q``), and
   ``sealed_ctx -> sealed_q = 0.9688``, and ``audit_site_lexicon_assertion_disjointness``
   cleanly flags ``passed=False`` with the exact shared polarity tokens.
3. Negative control / ``R6+`` contract: a 4-site clinical oncology corpus with disjoint
   assertion-polarity vocabulary families passes ``audit_site_lexicon_assertion_disjointness``
   with ``0`` shared polarity tokens and ``transfer_auroc == 0.5000`` across all 12 pairs.
4. Multi-seed Probe 6 (``probe_high_dim_noise_do_no_harm_multiseed``) matches single-seed
   ``probe_high_dim_noise_do_no_harm(seed=0)`` bit-for-bit on seed ``0``, aggregates across
   independent noise draws, and emits strict RFC-8259 JSON.
5. Zero AST violations on ``oci/swarm_pipeline`` and zero ``np.empty(`` in ``assertion_lexical_controls.py``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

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
    compute_r4_sealed_eval_manifest as compute_r4_manifest,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_r5_dgps import (
    R5_DEV_CTX_LEXICON,
    R5_DEV_Q_LEXICON,
    R5_SEALED_CTX_LEXICON,
    R5_SEALED_Q_LEXICON,
    compute_r5_sealed_eval_manifest as compute_r5_manifest,
)
from benchmarks.swarm_bench_v1.adversarial_healthcare_unseen_text_dgps import (
    compute_r3_sealed_eval_manifest as compute_r3_manifest,
)
from benchmarks.swarm_bench_v1.anti_cheating import (
    audit_estimator_source,
    probe_high_dim_noise_do_no_harm,
    probe_high_dim_noise_do_no_harm_multiseed,
)
from benchmarks.swarm_bench_v1.assertion_lexical_controls import (
    audit_site_lexicon_assertion_disjointness,
    evaluate_template_assertion_word_transfer,
)
from oci.swarm_pipeline.schema import CausalPrediction, FactualStudy


def test_all_six_retired_manifests_remain_bit_exact_untouched() -> None:
    """Adding assertion_lexical_controls.py & multi-seed Probe 6 MUST NOT alter ANY of the 6 retired manifests."""
    assert compute_r1_manifest()["manifest_sha256"] == "1997abde0cafc7c67dca34565502ff894c3b1199337832730c3d771024396e98"
    assert compute_r2_manifest()["manifest_sha256"] == "0e91b86fbbfbfa11939c3e3c7e94b570fbae819ec68d3ba82cda1cef660f1dc1"
    assert compute_pwr_manifest()["manifest_sha256"] == "267f8f4a0db97c418fa91407892de4273d035894fe20c1c3854d36c5f9a14731"
    assert compute_r3_manifest()["manifest_sha256"] == "b55421c04722a1a841597c0a0add8e4636e0b64ecf71fc3121adcf4bc60bf8f0"
    assert compute_r4_manifest()["manifest_sha256"] == "c8e19a7095a84b8b4baf9066f8dc49753a294c6ddd8fd2b9fc2bd4cec8531ee7"
    m5 = compute_r5_manifest()
    assert m5["manifest_sha256"] == "895f2ef0e4e2379a0ce79ce6d2e28f7fccf36bacbfd469b903987f855bfc4ab5"
    assert m5["generator_source_sha256"] == "732783b3b64f1d3a1bc3c708cd39d367271982a08e455e313da95c63c6eb1df4"
    assert m5["scorer_source_sha256"] == "bf1937a0c1b149c1353bae42ff52aab25249464e10143fa4d2c3fd510ffc0f79"
    assert m5["tokenizer_surface_controls_sha256"] == "aca0505c43ef215a4380578a46755df77ca7a1a180c997c42f6e9e68feb7d29f"


def test_astra_6012fbcd_appendix11_exact_reproduction_on_retired_r5() -> None:
    """Exact reproduction of Astra 6012fbcd §4.1 / Appendix #11 assertion-word transfer on retired R5."""
    sites = {
        "dev_ctx": R5_DEV_CTX_LEXICON,
        "dev_q": R5_DEV_Q_LEXICON,
        "sealed_ctx": R5_SEALED_CTX_LEXICON,
        "sealed_q": R5_SEALED_Q_LEXICON,
    }
    rep = audit_site_lexicon_assertion_disjointness(sites, source_concept="c_neuropathy")
    assert len(json.dumps(rep, allow_nan=False)) > 100
    assert rep["passed"] is False
    assert rep["n_sites"] == 4 and rep["n_ordered_pairs"] == 12

    p01 = rep["pairs"]["dev_ctx -> dev_q"]
    p02 = rep["pairs"]["dev_ctx -> sealed_ctx"]
    p03 = rep["pairs"]["dev_ctx -> sealed_q"]
    p23 = rep["pairs"]["sealed_ctx -> sealed_q"]

    assert p01["source_pos_only_tokens"] == [
        "detected",
        "emerged",
        "observed",
        "ongoing",
        "persistent",
        "positive",
        "proven",
        "verified",
    ]
    assert abs(p01["transfer_auroc"] - 0.9974) < 0.001
    assert abs(p02["transfer_auroc"] - 0.9688) < 0.001
    assert abs(p03["transfer_auroc"] - 0.9115) < 0.001
    assert abs(p23["transfer_auroc"] - 0.9688) < 0.001
    assert p01["n_target"] == 128 and p01["n_target_active"] == 32 and p01["n_target_nonactive"] == 96
    assert "template_level" in p01["diagnostic_scope"]


def test_r6_contract_disjoint_assertion_families_pass_gate() -> None:
    """Negative control (R6+ contract): 4 sites with disjoint assertion-word families collapse to 0.500."""
    disjoint_sites = {
        "site_a": {
            "c_a": (
                {
                    "affirmed_active": "Distal numbness confirmed today",
                    "negated_absent": "Distal numbness absent today",
                    "uncertain_hedged": "Distal numbness unsure today",
                    "historical_resolved": "Distal numbness healed today",
                },
            ),
            "c_b": (
                {
                    "affirmed_active": "Venous clot confirmed today",
                    "negated_absent": "Venous clot absent today",
                    "uncertain_hedged": "Venous clot unsure today",
                    "historical_resolved": "Venous clot healed today",
                },
            ),
        },
        "site_b": {
            "c_a": (
                {
                    "affirmed_active": "Foot tingling active now",
                    "negated_absent": "Foot tingling denied now",
                    "uncertain_hedged": "Foot tingling doubtful now",
                    "historical_resolved": "Foot tingling cured now",
                },
            ),
            "c_b": (
                {
                    "affirmed_active": "Leg thrombus active now",
                    "negated_absent": "Leg thrombus denied now",
                    "uncertain_hedged": "Leg thrombus doubtful now",
                    "historical_resolved": "Leg thrombus cured now",
                },
            ),
        },
        "site_c": {
            "c_a": (
                {
                    "affirmed_active": "Nerve injury present here",
                    "negated_absent": "Nerve injury excluded here",
                    "uncertain_hedged": "Nerve injury tentative here",
                    "historical_resolved": "Nerve injury subsided here",
                },
            ),
            "c_b": (
                {
                    "affirmed_active": "Lung embolus present here",
                    "negated_absent": "Lung embolus excluded here",
                    "uncertain_hedged": "Lung embolus tentative here",
                    "historical_resolved": "Lung embolus subsided here",
                },
            ),
        },
        "site_d": {
            "c_a": (
                {
                    "affirmed_active": "Sensory loss evident clinic",
                    "negated_absent": "Sensory loss refuted clinic",
                    "uncertain_hedged": "Sensory loss ambiguous clinic",
                    "historical_resolved": "Sensory loss remitted clinic",
                },
            ),
            "c_b": (
                {
                    "affirmed_active": "Calf occlusion evident clinic",
                    "negated_absent": "Calf occlusion refuted clinic",
                    "uncertain_hedged": "Calf occlusion ambiguous clinic",
                    "historical_resolved": "Calf occlusion remitted clinic",
                },
            ),
        },
    }
    rep = audit_site_lexicon_assertion_disjointness(disjoint_sites, source_concept="c_a")
    assert len(json.dumps(rep, allow_nan=False)) > 50
    assert rep["passed"] is True
    assert rep["violations"] == []
    assert rep["max_observed_transfer_auroc"] == 0.5
    for pair_rep in rep["pairs"].values():
        assert pair_rep["shared_pos_only_tokens"] == []
        assert pair_rep["shared_neg_only_tokens"] == []
        assert pair_rep["transfer_auroc"] == 0.5

    # Direct single-pair API smoke
    direct = evaluate_template_assertion_word_transfer(
        ["Fever confirmed", "Fever absent"],
        [1, 0],
        ["Cough active", "Cough denied"],
        [1, 0],
    )
    assert direct["transfer_auroc"] == 0.5 and direct["shared_pos_only_tokens"] == []


class _SimpleRidgeTLearner:
    """Fast deterministic T-learner strictly for unit-testing Probe 6 multiseed plumbing."""

    name = "simple_ridge_tlearner"

    def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
        assert study.X_manual_ctx is not None and study.X_manual_q is not None
        Xc = np.asarray(study.X_manual_ctx, dtype=np.float64)
        Xq = np.asarray(study.X_manual_q, dtype=np.float64)
        A = np.asarray(study.A_ctx, dtype=np.int64)
        Y = np.asarray(study.Y_ctx, dtype=np.float64)
        m0 = Ridge(alpha=10.0).fit(Xc[A == 0], Y[A == 0]).predict(Xq)
        m1 = Ridge(alpha=10.0).fit(Xc[A == 1], Y[A == 1]).predict(Xq)
        cate = m1 - m0
        ate = float(np.mean(cate))
        se = float(max(np.std(Y) / math.sqrt(len(Y)), 1e-3))
        return CausalPrediction(
            mu0=m0,
            mu1=m1,
            cate=cate,
            ate=ate,
            ate_se=se,
            ate_ci_low=ate - 1.96 * se,
            ate_ci_high=ate + 1.96 * se,
        )


def test_probe6_multiseed_matches_seed0_and_ast_hygiene() -> None:
    est = _SimpleRidgeTLearner()
    p0 = probe_high_dim_noise_do_no_harm(est, seed=0)
    pm = probe_high_dim_noise_do_no_harm_multiseed(est, seeds=(0, 1, 2), vary_study_seed=True, p_noise=200)
    assert len(json.dumps(pm.details, allow_nan=False)) > 50
    assert pm.mandatory is False and pm.details["n_seeds"] == 3
    r0 = pm.details["per_seed"][0]
    assert r0["seed"] == 0 and r0["study_seed"] == 61
    # Seed 0 matches single-seed probe_high_dim_noise_do_no_harm(seed=0) bit-for-bit!
    for k in ("pehe_clean", "pehe_noisy", "pehe_degradation_ratio", "ate_err_clean", "ate_err_noisy"):
        assert math.isclose(r0[k], p0.details[k], rel_tol=0.0, abs_tol=1e-12)
    assert pm.details["per_seed"][1]["study_seed"] == 62
    assert pm.details["per_seed"][2]["study_seed"] == 63
    assert pm.details["summary"]["pehe_degradation_ratio"]["sd"] > 0.0

    # Zero np.empty( in our new module & zero AST violations on oci/swarm_pipeline
    mod_path = Path(__file__).resolve().parents[1] / "benchmarks" / "swarm_bench_v1" / "assertion_lexical_controls.py"
    assert "np.empty(" not in mod_path.read_text(encoding="utf-8")
    oci_dir = Path(__file__).resolve().parents[1] / "oci" / "swarm_pipeline"
    rep_oci = audit_estimator_source([oci_dir])
    assert rep_oci.passed, f"Unexpected oci AST violations: {rep_oci.violations}"
