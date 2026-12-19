"""=============================================================================
LOCKED TIER 2: OUT-OF-FAMILY HELD-OUT DGP SUITE (DO NOT TUNE ON OR INSPECT!)
=============================================================================

ANTI-CHEATING BOUNDARY:
  Phase 2 pipeline builders MUST NEVER read, import, inspect, or tune on this
  module! It is invoked ONLY by ``benchmarks.swarm_bench_v1.runner`` on frozen
  promoted candidates, and its SHA-256 digest is verified against
  ``tier2_manifest.json`` before every locked evaluation.

STRUCTURAL DISJOINTNESS FROM TIER 1 (``tier1_dev.py``):
  1. Functional forms: Random Fourier Feature (RFF) GP surfaces, bounded
     rational ratios, pure orthogonalized 2-way & 3-way XOR/epistasis (zero
     1-D marginal signals!), depth-3 decision-tree conjunctions.
  2. Link & noise laws: Probit & complementary log-log (cloglog) binary links;
     heavy-tailed Student-t(4) & skewed exponential + covariate-dependent
     heteroskedastic continuous errors.
  3. Confounding traps: Pure product-confounded null (X1*X2 -> T, Y0, tau=0),
     3-way prognostic conjunction null, and near-positivity clinical pocket.
  4. Longitudinal motifs: Nadir (min), 60-day exponential recency decay,
     within-patient volatility (CV), and informative-presence burst-access
     collider (Severity -> 14d Burst <- Access).
  5. Clinical text lexicon: Completely disjoint Tier-2 Lexicon B (abbreviations,
     different negation markers, inverted section phrasing, distinct boilerplate).
  6. Multimodal stress: Cross-modal Z x nadir/recency(H) + 40% missing manual
     covariate Z0 rescuable ONLY from unstructured clinical notes H!
  7. Partial observation: MAR partial observation + nonlinear confounding with
     exact visible-record vs full-state oracle separation.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit

from .dgp_core import (
    ClinicalLexicon,
    assemble_study_and_truth,
    build_frozen_arms_and_propensity,
    build_symmetric_table_spec,
    sample_symmetric_table,
    simulate_longitudinal_cohort,
    visible_record_gaussian_oracle,
)
from .schema import FactualStudy, OracleTruth
from .tier1_dev import StudySpec, _std_cols

N_REF_TAB = 12_000
N_REF_LONG = 4_000
MANIFEST_PATH = Path(__file__).resolve().with_name("tier2_manifest.json")

# Completely disjoint Tier 2 Clinical Lexicon B
TIER2_LEXICON = ClinicalLexicon(
    tier_tag="tier2_lexicon_b_locked",
    note_types=("hem_onc_visit", "inpatient_consult", "results_note", "triage_encounter"),
    lab_templates={
        "creatinine": ("SCr={val} (mg/dL).", "Renal panel: Cr {val}."),
        "hemoglobin": ("CBC Hgb: {val}.", "Hb reported at {val}."),
        "albumin": ("Alb={val}.", "Hepatic panel albumin: {val}."),
        "ldh": ("Serum LDH={val}.", "LDH assay resulted {val}."),
    },
    vital_templates={
        "weight": ("Wt {val} kg.", "Measured mass: {val} kg."),
        "ecog": ("Zubrod PS {val}.", "Performance grade {val}."),
    },
    finding_affirmed={
        "brain_mets": ("Intracranial metastatic lesions present on neuroimaging.", "CNS parenchymal involvement verified."),
        "neuropathy": ("Bilateral distal sensory paresthesias confirmed.", "Documented stocking-glove sensory deficit."),
        "biomarker_pos": ("Actionable oncogenic alteration identified on NGS.", "Targetable somatic variant present."),
        "prior_plat": ("Previously exposed to carboplatin or cisplatin.", "Prior alkylating-platinum regimen completed."),
    },
    finding_negated={
        "brain_mets": ("Intracranial metastatic lesions ruled out.", "Free of CNS parenchymal involvement."),
        "neuropathy": ("Sensory paresthesias absent on exam.", "Free of distal sensory deficit."),
        "biomarker_pos": ("Actionable oncogenic alteration absent.", "NGS panel without targetable somatic variant."),
        "prior_plat": ("Platinum-naive treatment history.", "No previous carboplatin or cisplatin exposure."),
    },
    finding_uncertain={
        "brain_mets": ("Neuroimaging interpretation deferred.",),
        "neuropathy": ("Sensory exam equivocal.",),
        "biomarker_pos": ("NGS assay awaiting sign-out.",),
        "prior_plat": ("Outside oncology records incomplete.",),
    },
    trajectory_phrases={
        "worsening": ("Serial assessments demonstrate accelerating physiological deterioration.", "Recent values reflect downward drift."),
        "improving": ("Serial data indicate sustained clinical recovery.", "Upward physiological stabilization observed."),
        "stable": ("No meaningful longitudinal departure from baseline.", "Plateaued clinical profile."),
    },
    boilerplate_sentences=(
        "Consent forms archived in electronic health record.",
        "Care coordination team notified regarding upcoming infusion chair.",
        "Advance directives verified on file without requested revisions.",
        "Social work contact number handed to family member.",
        "Outpatient physical therapy referral order signed.",
        "Telemetry and clinic check-in demographics confirmed.",
    ),
    distractor_notes=(
        ("telephone_encounter", "Called patient to verify insurance pre-authorization paperwork and mailing address."),
        ("family_medicine", "Hyperlipidemia well controlled on atorvastatin; routine ophthalmology screening benign."),
        ("patient_inbox", "Patient inquired about dietary calcium supplements and clinic parking garage hours."),
        ("family_medicine", "Mild seasonal allergic rhinitis managed with cetirizine; no respiratory complaints."),
        ("telephone_encounter", "Confirmed transportation voucher pickup at main lobby desk."),
    ),
)


def tier2_source_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def verify_tier2_manifest() -> dict[str, Any]:
    """Verify locked Tier 2 source digest against committed tier2_manifest.json."""
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Missing locked Tier 2 manifest: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    actual = tier2_source_sha256()
    if manifest.get("tier2_locked_sha256") != actual:
        raise RuntimeError(
            f"Tier 2 manifest mismatch! Expected {manifest.get('tier2_locked_sha256')}, got {actual}. "
            "Locked Tier 2 DGPs must not be modified during hill-climbing."
        )
    return manifest


def _rff_surface(
    Z: np.ndarray, omega: np.ndarray, bias: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    return np.cos(Z @ omega + bias[None, :]) @ weights


def _orth_product(Z_ref: np.ndarray, Z: np.ndarray, cols: tuple[int, ...]) -> np.ndarray:
    """Strictly pure orthogonalized product (linear main effects projected out on Z_ref!)."""
    prod_ref = np.prod(Z_ref[:, list(cols)], axis=1)
    design_ref = np.column_stack((np.ones(len(Z_ref)), Z_ref[:, list(cols)]))
    beta = np.linalg.lstsq(design_ref, prod_ref, rcond=None)[0]
    prod = np.prod(Z[:, list(cols)], axis=1)
    design = np.column_stack((np.ones(len(Z)), Z[:, list(cols)]))
    return prod - design @ beta


def _tier2_tabular_study(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    p = int(spec.params.get("p", 32))
    outcome_type = str(spec.params.get("outcome_type", "binary"))
    rng_law = np.random.default_rng([20201, spec.seed])
    rng_ref = np.random.default_rng([20202, spec.seed])
    rng_ctx = np.random.default_rng([20203, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([20204, spec.seed])
    rng_out = np.random.default_rng([20205, spec.seed, spec.n_ctx])

    heavy = bool(spec.params.get("heavy_tails", True))
    table_spec = build_symmetric_table_spec(
        p, rng_law, with_proxy_clusters=True, heavy_tails=heavy
    )
    X_ref_raw, _ = sample_symmetric_table(table_spec, N_REF_TAB, rng_ref, apply_missing=False)
    X_ctx_raw, X_ctx_obs = sample_symmetric_table(table_spec, spec.n_ctx, rng_ctx, apply_missing=False)
    X_q_raw, X_q_obs = sample_symmetric_table(
        table_spec, spec.n_q, rng_q, apply_missing=False, guard_min_obs=False
    )

    Z_ref = _std_cols(X_ref_raw, X_ref_raw)
    Z_ctx = _std_cols(X_ref_raw, X_ctx_raw)
    Z_q = _std_cols(X_ref_raw, X_q_raw)

    pool = rng_law.permutation(p)
    sign = float(spec.params.get("sign", rng_law.choice([-1.0, 1.0])))
    placement = float(spec.params.get("placement", rng_law.choice([0.0, 0.5, 1.0])))
    reg = spec.regime

    # Disjoint links (probit / cloglog) & heavy-tailed / skewed continuous noise
    binary_link = str(spec.params.get("binary_link", rng_law.choice(["probit", "cloglog"])))
    noise_family = "gaussian"
    hetero_fn = None
    near_pos_fn = None
    near_pos_rate = 0.035

    c_idx = pool[:4]
    y_idx = pool[:5]
    m_idx = pool[4:8] if p >= 8 else pool[: min(4, p)]
    k_rff = 24
    omega_t = rng_law.standard_normal((len(c_idx), k_rff)) / 1.2
    bias_t = rng_law.uniform(0.0, 2.0 * np.pi, k_rff)
    w_rff_t = rng_law.standard_normal(k_rff) / np.sqrt(k_rff)

    omega_y = rng_law.standard_normal((len(y_idx), k_rff)) / 1.2
    bias_y = rng_law.uniform(0.0, 2.0 * np.pi, k_rff)
    w_rff_y = rng_law.standard_normal(k_rff) / np.sqrt(k_rff)

    omega_m = rng_law.standard_normal((len(m_idx), k_rff)) / 1.15
    bias_m = rng_law.uniform(0.0, 2.0 * np.pi, k_rff)
    w_rff_m = rng_law.standard_normal(k_rff) / np.sqrt(k_rff)

    prop_strength = 1.25
    prop_clip = (0.03, 0.97)
    target_treat = float(spec.params.get("target_treat", rng_law.uniform(0.32, 0.68)))
    target_base = float(spec.params.get("target_base", rng_law.uniform(0.22, 0.68)))
    base_strength = 1.15
    ate_shift = float(spec.params.get("ate_shift", rng_law.uniform(0.0, 0.30)))
    cate_sd = 0.70
    cont_sd = 1.0
    is_null = False
    is_zero = False

    def prop_fn(Z: np.ndarray) -> np.ndarray:
        return _rff_surface(Z[:, c_idx], omega_t, bias_t, w_rff_t)

    def base_fn(Z: np.ndarray) -> np.ndarray:
        return _rff_surface(Z[:, y_idx], omega_y, bias_y, w_rff_y)

    def cate_fn(Z: np.ndarray) -> np.ndarray:
        return _rff_surface(Z[:, m_idx], omega_m, bias_m, w_rff_m)

    if reg == "T2_product_conf_null":
        # Pure product confounder X1*X2 -> T and Y0, with strictly ZERO treatment effect!
        is_null = True
        is_zero = True
        ate_shift = 0.0
        cate_sd = 0.0
        prop_strength = 1.55
        ps = float(spec.params.get("prop_sign", 1.0))
        a0, a1, a2 = int(pool[0]), int(pool[1]), int(pool[2])

        def prop_fn(Z: np.ndarray) -> np.ndarray:
            return ps * _orth_product(Z_ref, Z, (a0, a1))

        def base_fn(Z: np.ndarray) -> np.ndarray:
            return 0.65 * Z[:, a2] + 1.15 * _orth_product(Z_ref, Z, (a0, a1))

        def cate_fn(Z: np.ndarray) -> np.ndarray:
            return np.zeros(len(Z))

        active = {a0, a1, a2}
    elif reg == "T2_prog_tree3_null":
        # 3-way prognostic conjunction with ZERO treatment effect
        is_null = True
        is_zero = True
        ate_shift = 0.0
        cate_sd = 0.0
        q0, q1, q2 = int(pool[4]), int(pool[5]), int(pool[6])
        k0 = float(np.median(Z_ref[:, q0]))
        k1 = float(np.median(Z_ref[:, q1]))
        k2 = float(np.median(Z_ref[:, q2]))

        def base_fn(Z: np.ndarray) -> np.ndarray:
            conj = ((Z[:, q0] > k0) & (Z[:, q1] > k1) & (Z[:, q2] > k2)).astype(np.float64)
            return 0.6 * Z[:, c_idx[0]] + 1.6 * conj

        def cate_fn(Z: np.ndarray) -> np.ndarray:
            return np.zeros(len(Z))

        active = set(c_idx.tolist()) | {q0, q1, q2}
    elif reg == "T2_pure_epistasis_xor":
        # Strictly zero 1-D marginal CATE: pure orthogonalized 2-way & 3-way XOR epistasis!
        ate_shift = 0.0
        cate_sd = 0.85
        e0, e1, e2 = int(m_idx[0]), int(m_idx[1]), int(m_idx[2])
        use_3way = bool(spec.params.get("three_way", False))

        def cate_fn(Z: np.ndarray) -> np.ndarray:
            if use_3way:
                return _orth_product(Z_ref, Z, (e0, e1, e2))
            return _orth_product(Z_ref, Z, (e0, e1))

        active = set(c_idx.tolist()) | set(y_idx.tolist()) | ({e0, e1, e2} if use_3way else {e0, e1})
    elif reg == "T2_rff_rational":
        # Out-of-family RFF + bounded rational ratio surface
        r0, r1 = int(m_idx[0]), int(m_idx[1])

        def cate_fn(Z: np.ndarray) -> np.ndarray:
            rat = Z[:, r0] / (1.0 + Z[:, r1] ** 2)
            return 0.7 * _rff_surface(Z[:, m_idx], omega_m, bias_m, w_rff_m) + 0.65 * rat

        active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
    elif reg == "T2_near_positivity_cloglog":
        binary_link = "cloglog"
        prop_strength = 1.9
        # Near-positivity pocket (~15% of patients have e = 0.035)
        pk_col = int(c_idx[0])
        pk_cut = float(np.quantile(Z_ref[:, pk_col], 0.85))
        near_pos_fn = lambda Z: Z[:, pk_col] > pk_cut
        near_pos_rate = 0.035
        active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
    elif reg == "T2_rare_imbalanced_cloglog":
        binary_link = "cloglog"
        target_base = float(rng_law.uniform(0.05, 0.09))
        target_treat = float(rng_law.uniform(0.15, 0.22))
        ate_shift = 0.30
        cate_sd = 0.65
        active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
    elif reg == "T2_cont_student_hetero":
        outcome_type = "continuous"
        noise_family = str(spec.params.get("noise_family", "student_t4"))
        cont_sd = float(np.exp(rng_law.uniform(-1.0, 2.5)))
        target_base = float(rng_law.uniform(-15.0, 15.0)) * cont_sd
        base_strength = 1.3 * cont_sd
        ate_shift = 0.20 * cont_sd
        cate_sd = 0.75 * cont_sd
        h_col = int(y_idx[0])
        hetero_fn = lambda Z: 0.45 * np.tanh(Z[:, h_col])
        r0, r1 = int(m_idx[0]), int(m_idx[1])

        def cate_fn(Z: np.ndarray) -> np.ndarray:
            return 0.65 * (Z[:, r0] / (1.0 + Z[:, r1] ** 2)) + 0.70 * _orth_product(
                Z_ref, Z, (r0, int(m_idx[2]))
            )

        active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
    elif reg == "T2_homog_probit":
        binary_link = "probit"
        cate_sd = 0.0
        ate_shift = 0.45
        # Constant probit shift induces baseline-risk-varying RD (not null RD!)
        is_null = False

        def cate_fn(Z: np.ndarray) -> np.ndarray:
            return np.zeros(len(Z))

        active = set(c_idx.tolist()) | set(y_idx.tolist())
    else:
        active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())

    eval_fn = build_frozen_arms_and_propensity(
        prop_fn,
        base_fn,
        cate_fn,
        Z_ref,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        target_treat_rate=target_treat,
        prop_strength=prop_strength,
        prop_clip=prop_clip,
        target_base_mean=target_base,
        base_strength=base_strength,
        ate_shift=ate_shift,
        cate_sd_target=cate_sd,
        placement=placement,
        sign=sign,
        binary_link=binary_link,
        rd_scale=False,
        continuous_noise_sd=cont_sd,
        heteroskedastic_fn=hetero_fn,
        near_positivity_mask_fn=near_pos_fn,
        near_positivity_rate=near_pos_rate,
    )
    eval_ref = eval_fn(Z_ref)
    eval_ctx = eval_fn(Z_ctx)
    eval_q = eval_fn(Z_q)

    active_exposed = tuple(sorted(int(table_spec.inv_perm[j]) for j in active))
    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier2_locked",
        regime=spec.regime,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        modality="tabular_only",
        n_ctx=spec.n_ctx,
        n_q=spec.n_q,
        eval_ref=eval_ref,
        eval_ctx=eval_ctx,
        eval_q=eval_q,
        rng_outcome=rng_out,
        X_manual_ctx=X_ctx_obs,
        X_manual_q=X_q_obs,
        manual_feature_names=tuple(f"f_{j:03d}" for j in range(p)),
        noise_family=noise_family,
        outcome_scale=cont_sd if outcome_type == "continuous" else 1.0,
        is_null_cate=is_null,
        is_exact_zero_effect=is_zero,
        active_manual_cols=active_exposed,
        metadata={
            "sign": sign,
            "placement": placement,
            "binary_link": binary_link,
            "noise_family": noise_family,
        },
    )


def _tier2_mar_vis_study(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """MAR partial observation + nonlinear confounding, with exact visible-record vs full-state oracle."""
    p = int(spec.params.get("p", 12))
    outcome_type = str(spec.params.get("outcome_type", "binary"))
    rng_law = np.random.default_rng([20301, spec.seed])
    rng_ref = np.random.default_rng([20302, spec.seed])
    rng_ctx = np.random.default_rng([20303, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([20304, spec.seed])
    rng_out = np.random.default_rng([20305, spec.seed, spec.n_ctx])

    rank = 4
    L = rng_law.standard_normal((p, rank))
    L /= np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-6)
    cov = 0.70 * (L @ L.T) + 0.30 * np.eye(p)
    chol = np.linalg.cholesky(cov)

    Z_ref = rng_ref.standard_normal((N_REF_TAB, p)) @ chol.T
    Z_ctx = rng_ctx.standard_normal((spec.n_ctx, p)) @ chol.T
    Z_q = rng_q.standard_normal((spec.n_q, p)) @ chol.T

    pool = rng_law.permutation(p)
    c_idx = pool[:3]
    m_idx = pool[2:5]
    sign = float(rng_law.choice([-1.0, 1.0]))
    placement = float(rng_law.choice([0.0, 0.5, 1.0]))
    w_t = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.5, 0.95, 3)
    w_y = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.5, 0.95, 3)

    # Full-state causal law on Z_full (also including nonlinear interaction)
    eval_full_fn = build_frozen_arms_and_propensity(
        lambda Z: Z[:, c_idx] @ w_t,
        lambda Z: Z[:, c_idx] @ w_y + 0.45 * (Z[:, c_idx[0]] * Z[:, c_idx[1]]),
        lambda Z: 0.75 * np.tanh(Z[:, m_idx[0]]) + 0.65 * (Z[:, m_idx[1]] * Z[:, m_idx[2]]),
        Z_ref,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        target_treat_rate=0.45,
        prop_strength=1.1,
        prop_clip=(0.04, 0.96),
        target_base_mean=0.35 if outcome_type == "binary" else 0.0,
        base_strength=1.15,
        ate_shift=0.10,
        cate_sd_target=0.70,
        placement=placement,
        sign=sign,
        binary_link="probit",
        continuous_noise_sd=1.0,
    )

    # Symmetric MAR missingness driven by always-observed neighbor column pool[-1]
    ref_sub = Z_ref[:2000]
    ref_mask = rng_ref.random(ref_sub.shape) < expit(-1.1 + 0.55 * ref_sub[:, pool[-1:]])
    ctx_mask = rng_ctx.random((spec.n_ctx, p)) < expit(-1.1 + 0.55 * Z_ctx[:, pool[-1:]])
    q_mask = rng_q.random((spec.n_q, p)) < expit(-1.1 + 0.55 * Z_q[:, pool[-1:]])
    # Keep driver column always observed so missingness is strictly MAR given observed features!
    ref_mask[:, pool[-1]] = False
    ctx_mask[:, pool[-1]] = False
    q_mask[:, pool[-1]] = False

    Z_ref_obs = np.where(ref_mask, np.nan, ref_sub)
    Z_ctx_obs = np.where(ctx_mask, np.nan, Z_ctx)
    Z_q_obs = np.where(q_mask, np.nan, Z_q)

    # Clinician prescribes based on visible chart e_vis(Z_obs) -> exact unconfoundedness given Z_obs,
    # while biological outcomes Y(a) depend on full state Z_full -> genuine visible vs full oracle gap!
    eval_ref_vis = visible_record_gaussian_oracle(
        Z_ref_obs, cov, eval_full_fn, n_mc=32, seed=int(rng_law.integers(1, 2**31))
    )
    eval_ctx_full = eval_full_fn(Z_ctx)
    eval_ctx_vis = visible_record_gaussian_oracle(
        Z_ctx_obs, cov, eval_full_fn, n_mc=32, seed=int(rng_law.integers(1, 2**31))
    )
    eval_ctx = {**eval_ctx_full, "prop": eval_ctx_vis["prop"]}
    eval_q_full = eval_full_fn(Z_q)
    eval_q_vis = visible_record_gaussian_oracle(
        Z_q_obs, cov, eval_full_fn, n_mc=48, seed=int(rng_law.integers(1, 2**31))
    )

    perm = rng_law.permutation(p)
    inv_perm = np.argsort(perm)
    active_exposed = tuple(sorted(int(inv_perm[j]) for j in set(c_idx.tolist()) | set(m_idx.tolist())))
    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier2_locked",
        regime=spec.regime,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        modality="tabular_only",
        n_ctx=spec.n_ctx,
        n_q=spec.n_q,
        eval_ref=eval_ref_vis,
        eval_ctx=eval_ctx,
        eval_q=eval_q_vis,
        rng_outcome=rng_out,
        X_manual_ctx=Z_ctx_obs[:, perm],
        X_manual_q=Z_q_obs[:, perm],
        manual_feature_names=tuple(f"f_{j:03d}" for j in range(p)),
        outcome_scale=1.0,
        mu0_full_q=eval_q_full["mu0"],
        mu1_full_q=eval_q_full["mu1"],
        cate_full_q=eval_q_full["cate"],
        active_manual_cols=active_exposed,
        metadata={"sign": sign, "placement": placement, "binary_link": "probit"},
    )


def _tier2_longitudinal_or_multimodal_study(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Disjoint Tier 2 longitudinal motifs (nadir, 60d recency decay, volatility CV, burst collider)
    and disjoint Lexicon B clinical notes + cross-modal Z x H with missing manual rescue.
    """
    outcome_type = str(spec.params.get("outcome_type", "binary"))
    is_mm = spec.regime == "T2_multimodal_rescue_zxh"
    include_burst = spec.regime == "T2_long_nadir_burst_collider"
    rng_law = np.random.default_rng([20401, spec.seed])
    rng_ref = np.random.default_rng([20402, spec.seed])
    rng_ctx = np.random.default_rng([20403, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([20404, spec.seed])
    rng_out = np.random.default_rng([20405, spec.seed, spec.n_ctx])

    _, obs_ref = simulate_longitudinal_cohort(
        N_REF_LONG,
        rng_ref,
        TIER2_LEXICON,
        include_burst_collider=include_burst,
        render_notes=False,
    )
    hist_ctx, obs_ctx = simulate_longitudinal_cohort(
        spec.n_ctx,
        rng_ctx,
        TIER2_LEXICON,
        include_burst_collider=include_burst,
        render_notes=True,
    )
    hist_q, obs_q = simulate_longitudinal_cohort(
        spec.n_q,
        rng_q,
        TIER2_LEXICON,
        include_burst_collider=include_burst,
        render_notes=True,
    )

    # Disjoint Tier-2 longitudinal features: nadirs, 60d recency-weighted means, CVs, bursts
    keys = [
        "cr_nadir",
        "cr_recency60",
        "cr_cv",
        "hgb_nadir",
        "hgb_recency60",
        "hgb_cv",
        "alb_nadir",
        "alb_recency60",
        "ldh_recency60",
        "burst_14d",
        "finding_brain_mets",
        "finding_neuropathy",
        "finding_biomarker_pos",
        "finding_prior_plat",
        "latent_access",
        "latent_severity",
    ]

    def _pack(obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.column_stack([obs[k] for k in keys])

    H_ref_raw, H_ctx_raw, H_q_raw = _pack(obs_ref), _pack(obs_ctx), _pack(obs_q)

    X_ctx_man: np.ndarray | None = None
    X_q_man: np.ndarray | None = None
    man_names: tuple[str, ...] = ()
    d_z = 8 if is_mm else 0

    if is_mm:
        tspec = build_symmetric_table_spec(d_z, rng_law, with_proxy_clusters=False, heavy_tails=True)
        Z_ref_raw, _ = sample_symmetric_table(tspec, N_REF_LONG, rng_ref, apply_missing=False)
        Z_ctx_raw, X_ctx_man = sample_symmetric_table(tspec, spec.n_ctx, rng_ctx, apply_missing=False)
        Z_q_raw, X_q_man = sample_symmetric_table(
            tspec, spec.n_q, rng_q, apply_missing=False, guard_min_obs=False
        )
        # In T2_multimodal_rescue_zxh, put a 40%-missing copy of text biomarker into manual col 0
        # so text notes can rescue the missing manual biomarker!
        bm_ctx = obs_ctx["finding_biomarker_pos"].copy()
        bm_q = obs_q["finding_biomarker_pos"].copy()
        bm_ctx[rng_ctx.random(spec.n_ctx) < 0.40] = np.nan
        bm_q[rng_q.random(spec.n_q) < 0.40] = np.nan
        X_ctx_man = np.column_stack([bm_ctx, X_ctx_man])
        X_q_man = np.column_stack([bm_q, X_q_man])
        man_names = tuple(f"m_{j}" for j in range(d_z + 1))

        F_ref_raw = np.column_stack([H_ref_raw, Z_ref_raw])
        F_ctx_raw = np.column_stack([H_ctx_raw, Z_ctx_raw])
        F_q_raw = np.column_stack([H_q_raw, Z_q_raw])
    else:
        F_ref_raw, F_ctx_raw, F_q_raw = H_ref_raw, H_ctx_raw, H_q_raw

    F_ref = _std_cols(F_ref_raw, F_ref_raw)
    F_ctx = _std_cols(F_ref_raw, F_ctx_raw)
    F_q = _std_cols(F_ref_raw, F_q_raw)

    sign = float(rng_law.choice([-1.0, 1.0]))
    placement = float(rng_law.choice([0.0, 0.5, 1.0]))
    wt_p = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.45, 0.90, 4)
    wt_y = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.45, 0.90, 4)

    if spec.regime == "T2_long_nadir_burst_collider":
        # Confounded by hgb_nadir (3), cr_recency60 (1), hgb_cv (5); burst_14d (9) is a Severity<-Burst->Access collider
        def prop_fn(F: np.ndarray) -> np.ndarray:
            return wt_p[0] * F[:, 1] + wt_p[1] * F[:, 3] + wt_p[2] * F[:, 9] + wt_p[3] * F[:, 5]

        def base_fn(F: np.ndarray) -> np.ndarray:
            return wt_y[0] * F[:, 3] + wt_y[1] * F[:, 6] + wt_y[2] * F[:, 8] + wt_y[3] * F[:, 2]

        def cate_fn(F: np.ndarray) -> np.ndarray:
            return 0.75 * np.tanh(F[:, 3]) - 0.65 * F[:, 1] + 0.60 * (F[:, 5] * F[:, 12])

    elif spec.regime == "T2_text_lexicon_b_negation":
        # Disjoint Lexicon B affirmed-vs-negated interaction + recency60
        def prop_fn(F: np.ndarray) -> np.ndarray:
            return wt_p[0] * F[:, 10] + wt_p[1] * F[:, 11] + wt_p[2] * F[:, 1] + wt_p[3] * F[:, 7]

        def base_fn(F: np.ndarray) -> np.ndarray:
            return wt_y[0] * F[:, 10] + wt_y[1] * F[:, 13] + wt_y[2] * F[:, 4] + wt_y[3] * F[:, 8]

        def cate_fn(F: np.ndarray) -> np.ndarray:
            return 0.80 * _orth_product(F_ref, F, (12, 13)) + 0.55 * F[:, 4]

    else:
        # T2_multimodal_rescue_zxh: cross-modal manual Z x text nadir/recency + text-rescued biomarker (col 12)
        h_dim = len(keys)
        z_pick = rng_law.permutation(d_z)
        z0, z1 = h_dim + int(z_pick[0]), h_dim + int(z_pick[1])

        def prop_fn(F: np.ndarray) -> np.ndarray:
            return wt_p[0] * F[:, z0] + wt_p[1] * F[:, 1] + wt_p[2] * F[:, 12] + wt_p[3] * F[:, 7]

        def base_fn(F: np.ndarray) -> np.ndarray:
            return wt_y[0] * F[:, z0] + wt_y[1] * F[:, 3] + wt_y[2] * F[:, 10] + wt_y[3] * F[:, 12]

        def cate_fn(F: np.ndarray) -> np.ndarray:
            # Missing manual col 0 is biomarker (12), rescuable from text notes + cross-modal Z_1 x hgb_nadir(3)
            return 0.70 * F[:, 12] + 0.80 * (F[:, z1] * np.tanh(F[:, 3]))

    eval_fn = build_frozen_arms_and_propensity(
        prop_fn,
        base_fn,
        cate_fn,
        F_ref,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        target_treat_rate=float(rng_law.uniform(0.35, 0.65)),
        prop_strength=1.15,
        prop_clip=(0.04, 0.96),
        target_base_mean=0.38 if outcome_type == "binary" else 0.0,
        base_strength=1.15,
        ate_shift=0.12,
        cate_sd_target=0.72,
        placement=placement,
        sign=sign,
        binary_link="probit",
        continuous_noise_sd=1.0,
    )
    eval_ref = eval_fn(F_ref)
    eval_ctx = eval_fn(F_ctx)
    eval_q = eval_fn(F_q)

    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier2_locked",
        regime=spec.regime,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        modality="multimodal" if is_mm else "longitudinal_text_only",
        n_ctx=spec.n_ctx,
        n_q=spec.n_q,
        eval_ref=eval_ref,
        eval_ctx=eval_ctx,
        eval_q=eval_q,
        rng_outcome=rng_out,
        X_manual_ctx=X_ctx_man,
        X_manual_q=X_q_man,
        manual_feature_names=man_names,
        histories_ctx=hist_ctx,
        histories_q=hist_q,
        noise_family="student_t4" if outcome_type == "continuous" else "gaussian",
        outcome_scale=1.0,
        metadata={"sign": sign, "placement": placement, "lexicon": TIER2_LEXICON.tier_tag},
    )


def build_tier2_study(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    if spec.regime == "T2_mar_vis_oracle":
        return _tier2_mar_vis_study(spec)
    if spec.regime in (
        "T2_long_nadir_burst_collider",
        "T2_text_lexicon_b_negation",
        "T2_multimodal_rescue_zxh",
    ):
        return _tier2_longitudinal_or_multimodal_study(spec)
    return _tier2_tabular_study(spec)


def get_tier2_specs() -> list[StudySpec]:
    """Frozen out-of-family Tier 2 suite (22 studies across all disjoint regimes & sample sizes)."""
    n_q = 800
    return [
        # Product-confounded exact-null reversal pair + 3-way prognostic null
        StudySpec("t2_prod_conf_null_pos", "T2_product_conf_null", 9001, 1500, n_q, {"p": 32, "prop_sign": 1.0}),
        StudySpec("t2_prod_conf_null_rev", "T2_product_conf_null", 9001, 1500, n_q, {"p": 32, "prop_sign": -1.0}),
        StudySpec("t2_prog_tree3_null", "T2_prog_tree3_null", 9002, 1500, n_q, {"p": 32}),
        # Constant probit effect (sign flipped)
        StudySpec("t2_homog_probit_pos", "T2_homog_probit", 9003, 1500, n_q, {"p": 32, "sign": 1.0}),
        StudySpec("t2_homog_probit_neg", "T2_homog_probit", 9004, 1500, n_q, {"p": 32, "sign": -1.0}),
        # Pure orthogonalized 2-way & 3-way XOR epistasis
        StudySpec("t2_xor2_bin", "T2_pure_epistasis_xor", 9010, 1500, n_q, {"p": 40, "three_way": False}),
        StudySpec("t2_xor2_cont", "T2_pure_epistasis_xor", 9011, 1500, n_q, {"p": 40, "three_way": False, "outcome_type": "continuous"}),
        StudySpec("t2_xor3_bin", "T2_pure_epistasis_xor", 9012, 4000, n_q, {"p": 32, "three_way": True}),
        # RFF + Rational surfaces across sample sizes n in {500, 1500, 4000}
        StudySpec("t2_rff_rat_n500", "T2_rff_rational", 9020, 500, n_q, {"p": 40}),
        StudySpec("t2_rff_rat_n1500", "T2_rff_rational", 9020, 1500, n_q, {"p": 40}),
        StudySpec("t2_rff_rat_n4000", "T2_rff_rational", 9020, 4000, n_q, {"p": 40}),
        # Near-positivity clinical pocket & rare+imbalanced cloglog
        StudySpec("t2_near_pos_cloglog", "T2_near_positivity_cloglog", 9030, 1500, n_q, {"p": 32}),
        StudySpec("t2_rare_imb_cloglog", "T2_rare_imbalanced_cloglog", 9031, 1500, n_q, {"p": 32}),
        # Heavy-tailed Student-t(4) & skewed exponential heteroskedastic continuous
        StudySpec("t2_cont_t4_hetero", "T2_cont_student_hetero", 9040, 1500, n_q, {"p": 40, "noise_family": "student_t4"}),
        StudySpec("t2_cont_skew_hetero", "T2_cont_student_hetero", 9041, 1500, n_q, {"p": 40, "noise_family": "skew_exp"}),
        # Disjoint longitudinal nadir/recency/burst-collider, Lexicon B negation, & multimodal rescue
        StudySpec("t2_long_nadir_bin", "T2_long_nadir_burst_collider", 9050, 1000, 500, {"outcome_type": "binary"}),
        StudySpec("t2_long_nadir_cont", "T2_long_nadir_burst_collider", 9051, 1000, 500, {"outcome_type": "continuous"}),
        StudySpec("t2_text_lexb_bin", "T2_text_lexicon_b_negation", 9052, 1000, 500, {"outcome_type": "binary"}),
        StudySpec("t2_mm_rescue_bin", "T2_multimodal_rescue_zxh", 9053, 1000, 500, {"outcome_type": "binary"}),
        StudySpec("t2_mm_rescue_cont", "T2_multimodal_rescue_zxh", 9054, 1000, 500, {"outcome_type": "continuous"}),
        # Partial observation visible-record vs full-state oracle
        StudySpec("t2_vis_oracle_bin", "T2_mar_vis_oracle", 9060, 1500, n_q, {"p": 12, "outcome_type": "binary"}),
        StudySpec("t2_vis_oracle_cont", "T2_mar_vis_oracle", 9061, 1500, n_q, {"p": 12, "outcome_type": "continuous"}),
    ]
