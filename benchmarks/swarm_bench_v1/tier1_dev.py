"""Tier 1 (Dev / Hill-Climbing) genuinely randomized multi-regime DGP suite.

Open for Phase 2 architecture exploration and hyperparameter tuning.
All structural parameters are frozen on an independent reference population
(ZERO query-batch leakage), covariate clusters are exchangeable BEFORE role
assignment (covariate-only shortcut AUROC = 0.50), and effect polarity + arm
placement alpha in {0.0, 0.5, 1.0} are randomized per study.

Structurally disjoint from Tier 2 (``tier2_locked.py``), which uses distinct
functional families, links, error laws, longitudinal motifs, and text lexicon.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .dgp_core import (
    ClinicalLexicon,
    FrozenScoreNormalizer,
    assemble_study_and_truth,
    build_frozen_arms_and_propensity,
    build_frozen_rmst_arms_and_propensity,
    build_symmetric_table_spec,
    sample_symmetric_table,
    simulate_longitudinal_cohort,
    visible_record_gaussian_oracle,
)
from .schema import FactualStudy, OracleTruth

N_REF_TAB = 12_000
N_REF_LONG = 4_000

# Tier 1 Clinical Lexicon A (disjoint from Tier 2 Lexicon B)
TIER1_LEXICON = ClinicalLexicon(
    tier_tag="tier1_lexicon_a",
    note_types=("oncology_progress", "consult_note", "lab_review", "nursing_note"),
    lab_templates={
        "creatinine": ("Serum creatinine is {val} mg/dL.", "Creatinine measured {val} mg/dL."),
        "hemoglobin": ("Hemoglobin level {val} g/dL.", "Hemoglobin is {val} g/dL."),
        "albumin": ("Albumin value {val} g/dL.", "Serum albumin {val} g/dL."),
        "ldh": ("Lactate dehydrogenase {val} U/L.", "LDH level {val} U/L."),
    },
    vital_templates={
        "weight": ("Body weight recorded at {val} kg.", "Weight {val} kg today."),
        "ecog": ("ECOG performance status is {val}.", "Functional ECOG score {val}."),
    },
    finding_affirmed={
        "brain_mets": ("Imaging confirms brain metastases.", "Active brain metastases documented."),
        "neuropathy": ("Patient reports grade 2 peripheral neuropathy.", "Persistent peripheral neuropathy noted."),
        "biomarker_pos": ("Molecular testing positive for targetable driver mutation.", "Driver mutation detected on sequencing."),
        "prior_plat": ("History of prior platinum chemotherapy.", "Previously received platinum therapy."),
    },
    finding_negated={
        "brain_mets": ("No evidence of brain metastases on MRI.", "Brain MRI negative for brain metastases."),
        "neuropathy": ("Denies any peripheral neuropathy.", "No evidence of peripheral neuropathy."),
        "biomarker_pos": ("No targetable driver mutation identified.", "Negative for driver mutation."),
        "prior_plat": ("No history of prior platinum chemotherapy.", "Denies prior platinum therapy."),
    },
    finding_uncertain={
        "brain_mets": ("Brain imaging pending review.",),
        "neuropathy": ("Neuropathy assessment indeterminate.",),
        "biomarker_pos": ("Sequencing results pending.",),
        "prior_plat": ("Prior systemic regimen history unclear.",),
    },
    trajectory_phrases={
        "worsening": ("Overall clinical trajectory appears worsening over recent months.", "Laboratory trend shows progressive decline."),
        "improving": ("Clinical parameters are improving steadily.", "Laboratory markers trending favorably."),
        "stable": ("Clinical status remains stable without major shifts.", "Interval parameters appear unchanged."),
    },
    boilerplate_sentences=(
        "Medication list reconciled with outpatient pharmacy.",
        "Return to clinic in four weeks for routine follow-up.",
        "Patient verbalized understanding of supportive care instructions.",
        "Discussed nutrition, hydration, and routine vaccinations.",
        "Allergies reviewed and updated in the chart.",
        "Parking voucher and scheduling reminder provided at checkout.",
    ),
    distractor_notes=(
        ("portal_message", "Patient messaged clinic requesting refill of omeprazole for mild heartburn."),
        ("primary_care", "Routine annual eye examination and osteoarthritis follow-up; stable knee stiffness."),
        ("scheduling", "Appointment rescheduled from Tuesday morning to Thursday afternoon per patient preference."),
        ("primary_care", "Seasonal influenza vaccine administered in left deltoid without adverse reaction."),
        ("portal_message", "Question regarding travel clearance and routine dental cleaning next month."),
    ),
)


@dataclass(frozen=True)
class StudySpec:
    study_id: str
    regime: str
    seed: int
    n_ctx: int
    n_q: int
    params: dict[str, Any]


def _std_cols(X_ref: np.ndarray, X: np.ndarray) -> np.ndarray:
    mu = X_ref.mean(axis=0, keepdims=True)
    sd = np.maximum(X_ref.std(axis=0, keepdims=True), 1e-6)
    return np.clip((X - mu) / sd, -5.0, 5.0)


def _tabular_study(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    p = int(spec.params.get("p", 32))
    outcome_type = str(spec.params.get("outcome_type", "binary"))
    rng_law = np.random.default_rng([10101, spec.seed])
    rng_ref = np.random.default_rng([10102, spec.seed])
    rng_ctx = np.random.default_rng([10103, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([10104, spec.seed])
    rng_out = np.random.default_rng([10105, spec.seed, spec.n_ctx])

    with_proxies = bool(spec.params.get("with_proxies", True))
    table_spec = build_symmetric_table_spec(
        p, rng_law, with_proxy_clusters=with_proxies, heavy_tails=False
    )
    X_ref_raw, _ = sample_symmetric_table(table_spec, N_REF_TAB, rng_ref, apply_missing=False)
    X_ctx_raw, X_ctx_obs = sample_symmetric_table(table_spec, spec.n_ctx, rng_ctx, apply_missing=False)
    X_q_raw, X_q_obs = sample_symmetric_table(
        table_spec, spec.n_q, rng_q, apply_missing=False, guard_min_obs=False
    )

    Z_ref = _std_cols(X_ref_raw, X_ref_raw)
    Z_ctx = _std_cols(X_ref_raw, X_ctx_raw)
    Z_q = _std_cols(X_ref_raw, X_q_raw)

    # Pick active indices uniformly at random BEFORE permutation (exchangeable!)
    pool = rng_law.permutation(p)
    sign = float(spec.params.get("sign", rng_law.choice([-1.0, 1.0])))
    placement = float(spec.params.get("placement", rng_law.choice([0.0, 0.5, 1.0])))
    reg = spec.regime

    # Default weights & structural functions
    w_t = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.4, 1.0, 4)
    w_y = rng_law.choice([-1.0, 1.0], 5) * rng_law.uniform(0.4, 1.0, 5)
    w_m = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.5, 1.0, 3)
    c_idx = pool[:4]
    y_idx = pool[:5]
    m_idx = pool[2:5] if rng_law.random() < 0.5 else pool[5:8]
    if len(m_idx) < 3:
        m_idx = pool[: min(3, p)]
    knot1 = float(np.quantile(Z_ref[:, m_idx[0]], rng_law.uniform(0.35, 0.65)))
    knot2 = float(np.quantile(Z_ref[:, c_idx[0]], rng_law.uniform(0.35, 0.65)))

    prop_strength = float(spec.params.get("prop_strength", 1.1))
    prop_clip = (0.04, 0.96)
    target_treat = float(spec.params.get("target_treat", rng_law.uniform(0.35, 0.65)))
    target_base = float(spec.params.get("target_base", rng_law.uniform(0.25, 0.65)))
    base_strength = 1.15
    ate_shift = float(spec.params.get("ate_shift", rng_law.uniform(0.0, 0.35)))
    cate_sd = float(spec.params.get("cate_sd", 0.55))
    rd_scale = bool(spec.params.get("rd_scale", False))
    binary_link = "logit"
    cont_sd = float(spec.params.get("cont_sd", 1.0))
    is_null = False
    is_zero = False
    phi_ref: np.ndarray | None = None

    def prop_fn(Z: np.ndarray) -> np.ndarray:
        return Z[:, c_idx] @ w_t + 0.35 * np.maximum(0.0, Z[:, c_idx[0]] - knot2)

    def base_fn(Z: np.ndarray) -> np.ndarray:
        return Z[:, y_idx] @ w_y + 0.30 * (Z[:, y_idx[0]] ** 2 - 1.0)

    def cate_fn(Z: np.ndarray) -> np.ndarray:
        return Z[:, m_idx] @ w_m

    if reg == "T1_conf_null":
        is_null = True
        is_zero = True
        ate_shift = 0.0
        cate_sd = 0.0
        prop_strength = float(spec.params.get("prop_strength", 1.5))
        # Allow paired sign-reversed assignment via prop_sign
        ps = float(spec.params.get("prop_sign", 1.0))

        def prop_fn(Z: np.ndarray) -> np.ndarray:
            return ps * (Z[:, c_idx] @ w_t + 0.4 * (Z[:, c_idx[0]] ** 2 - 1.0))

        def cate_fn(Z: np.ndarray) -> np.ndarray:
            return np.zeros(len(Z))

        active = set(c_idx.tolist()) | set(y_idx.tolist())
    elif reg == "T1_prog_pair_null":
        is_null = True
        is_zero = True
        ate_shift = 0.0
        cate_sd = 0.0
        p1, p2 = int(pool[4]), int(pool[5])

        def base_fn(Z: np.ndarray) -> np.ndarray:
            return Z[:, y_idx[:3]] @ w_y[:3] + 1.15 * (Z[:, p1] * Z[:, p2])

        def cate_fn(Z: np.ndarray) -> np.ndarray:
            return np.zeros(len(Z))

        active = set(c_idx.tolist()) | set(y_idx[:3].tolist()) | {p1, p2}
    elif reg == "T1_homog_binary":
        is_null = True
        cate_sd = 0.0
        rd_scale = bool(spec.params.get("rd_scale", True))
        ate_shift = 0.12 if rd_scale else 0.55
        if not rd_scale:
            # Constant log-OR creates baseline-risk-induced RD variation -> NOT null RD!
            is_null = False

        def cate_fn(Z: np.ndarray) -> np.ndarray:
            return np.zeros(len(Z))

        active = set(c_idx.tolist()) | set(y_idx.tolist())
    elif reg == "T1_sparse_wide_bin":
        cate_sd = 0.65
        phi_ref = np.column_stack((np.ones(len(Z_ref)), Z_ref[:, m_idx]))
        active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
    elif reg == "T1_nonlinear_interact_bin":
        ate_shift = 0.05
        cate_sd = 0.80

        def cate_fn(Z: np.ndarray) -> np.ndarray:
            return (
                0.7 * np.maximum(0.0, Z[:, m_idx[0]] - knot1)
                + 0.6 * np.tanh(1.2 * Z[:, m_idx[1]])
                + 0.85 * (Z[:, m_idx[0]] * Z[:, m_idx[2]])
            )

        active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
    elif reg == "T1_arm_placement_triplet":
        cate_sd = 0.70
        ate_shift = 0.10
        rd_scale = outcome_type == "binary"
        if rd_scale:
            ate_shift = 0.04
            cate_sd = 0.10
        phi_ref = np.column_stack((np.ones(len(Z_ref)), Z_ref[:, m_idx]))
        active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
    elif reg == "T1_poor_overlap_bin":
        prop_strength = 2.2
        prop_clip = (0.03, 0.97)
        cate_sd = 0.60
        active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
    elif reg == "T1_rare_binary":
        target_base = float(rng_law.uniform(0.06, 0.11))
        target_treat = float(rng_law.uniform(0.18, 0.28))
        ate_shift = 0.35
        cate_sd = 0.60
        active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
    elif reg == "T1_continuous_hetero":
        outcome_type = "continuous"
        cont_sd = float(spec.params.get("cont_sd", np.exp(rng_law.uniform(-1.5, 3.0))))
        target_base = float(rng_law.uniform(-10.0, 20.0)) * cont_sd
        base_strength = 1.4 * cont_sd
        ate_shift = 0.25 * cont_sd
        cate_sd = 0.65 * cont_sd

        def cate_fn(Z: np.ndarray) -> np.ndarray:
            return (
                0.7 * Z[:, m_idx[0]]
                + 0.6 * np.maximum(0.0, Z[:, m_idx[1]] - knot1)
                + 0.5 * Z[:, m_idx[0]] * Z[:, m_idx[2]]
            )

        phi_ref = np.column_stack(
            (
                np.ones(len(Z_ref)),
                Z_ref[:, m_idx[0]],
                np.maximum(0.0, Z_ref[:, m_idx[1]] - knot1),
                Z_ref[:, m_idx[0]] * Z_ref[:, m_idx[2]],
            )
        )
        active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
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
        rd_scale=rd_scale,
        continuous_noise_sd=cont_sd,
    )
    eval_ref = eval_fn(Z_ref)
    eval_ctx = eval_fn(Z_ctx)
    eval_q = eval_fn(Z_q)

    # Map canonical active indices to permuted exposed column indices
    active_exposed = tuple(sorted(int(table_spec.inv_perm[j]) for j in active))
    names = tuple(f"x_{j:03d}" for j in range(p))
    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier1_dev",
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
        manual_feature_names=names,
        outcome_scale=cont_sd if outcome_type == "continuous" else 1.0,
        is_null_cate=is_null,
        is_exact_zero_effect=is_zero,
        phi_ref=phi_ref,
        active_manual_cols=active_exposed,
        metadata={"sign": sign, "placement": placement, "p": p, "rd_scale": rd_scale},
    )


def _partial_obs_mar_study(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Correlated Gaussian covariates with MAR/MCAR missingness + EXACT visible-record oracle."""
    p = int(spec.params.get("p", 12))
    outcome_type = str(spec.params.get("outcome_type", "binary"))
    rng_law = np.random.default_rng([10201, spec.seed])
    rng_ref = np.random.default_rng([10202, spec.seed])
    rng_ctx = np.random.default_rng([10203, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([10204, spec.seed])
    rng_out = np.random.default_rng([10205, spec.seed, spec.n_ctx])

    # Build correlated Gaussian covariance matrix (symmetric across all p columns)
    rank = 4
    L = rng_law.standard_normal((p, rank))
    L /= np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-6)
    cov = 0.65 * (L @ L.T) + 0.35 * np.eye(p)
    chol = np.linalg.cholesky(cov)

    Z_ref = rng_ref.standard_normal((N_REF_TAB, p)) @ chol.T
    Z_ctx = rng_ctx.standard_normal((spec.n_ctx, p)) @ chol.T
    Z_q = rng_q.standard_normal((spec.n_q, p)) @ chol.T

    pool = rng_law.permutation(p)
    c_idx = pool[:3]
    m_idx = pool[2:5]
    w_t = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.5, 1.0, 3)
    w_y = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.5, 1.0, 3)
    w_m = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.5, 1.0, 3)
    sign = float(rng_law.choice([-1.0, 1.0]))
    placement = float(rng_law.choice([0.0, 0.5, 1.0]))

    eval_full_fn = build_frozen_arms_and_propensity(
        lambda Z: Z[:, c_idx] @ w_t,
        lambda Z: Z[:, c_idx] @ w_y,
        lambda Z: Z[:, m_idx] @ w_m,
        Z_ref,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        target_treat_rate=0.48,
        prop_strength=1.0,
        prop_clip=(0.05, 0.95),
        target_base_mean=0.40 if outcome_type == "binary" else 0.0,
        base_strength=1.1,
        ate_shift=0.15,
        cate_sd_target=0.65,
        placement=placement,
        sign=sign,
        continuous_noise_sd=1.0,
    )

    # Inject symmetric MCAR missingness (25% per column) so missing values are rescuable via cov!
    miss_rate = 0.25
    ref_sub = Z_ref[:2000]
    ref_mask = rng_ref.random(ref_sub.shape) < miss_rate
    ctx_mask = rng_ctx.random((spec.n_ctx, p)) < miss_rate
    q_mask = rng_q.random((spec.n_q, p)) < miss_rate
    Z_ref_obs = np.where(ref_mask, np.nan, ref_sub)
    Z_ctx_obs = np.where(ctx_mask, np.nan, Z_ctx)
    Z_q_obs = np.where(q_mask, np.nan, Z_q)

    # Clinician assigns A using visible chart e_vis(Z_obs) -> exact unconfoundedness given Z_obs,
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
    # Exact visible-record conditional expectation E[eval_full(X_full) | X_obs]!
    eval_q_vis = visible_record_gaussian_oracle(
        Z_q_obs, cov, eval_full_fn, n_mc=48, seed=int(rng_law.integers(1, 2**31))
    )

    perm = rng_law.permutation(p)
    inv_perm = np.argsort(perm)
    active_exposed = tuple(sorted(int(inv_perm[j]) for j in set(c_idx.tolist()) | set(m_idx.tolist())))
    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier1_dev",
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
        manual_feature_names=tuple(f"x_{j:03d}" for j in range(p)),
        outcome_scale=1.0,
        mu0_full_q=eval_q_full["mu0"],
        mu1_full_q=eval_q_full["mu1"],
        cate_full_q=eval_q_full["cate"],
        active_manual_cols=active_exposed,
        metadata={"sign": sign, "placement": placement, "missing_mechanism": "mcar_gaussian_vis_oracle"},
    )


def _longitudinal_or_multimodal_study(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Tier 1 longitudinal text-only OR multimodal (manual Z + longitudinal text H)."""
    outcome_type = str(spec.params.get("outcome_type", "binary"))
    is_multimodal = spec.regime == "T1_multimodal_z_plus_h"
    rng_law = np.random.default_rng([10301, spec.seed])
    rng_ref = np.random.default_rng([10302, spec.seed])
    rng_ctx = np.random.default_rng([10303, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([10304, spec.seed])
    rng_out = np.random.default_rng([10305, spec.seed, spec.n_ctx])

    # Reference draw without note-rendering overhead -> exact frozen population parameters
    _, obs_ref = simulate_longitudinal_cohort(
        N_REF_LONG, rng_ref, TIER1_LEXICON, render_notes=False
    )
    hist_ctx, obs_ctx = simulate_longitudinal_cohort(
        spec.n_ctx, rng_ctx, TIER1_LEXICON, render_notes=True
    )
    hist_q, obs_q = simulate_longitudinal_cohort(
        spec.n_q, rng_q, TIER1_LEXICON, render_notes=True
    )

    # Observable keys used in Tier 1: baseline last-values, 180d linear slopes, & affirmed findings
    keys = [
        "cr_last",
        "cr_slope",
        "hgb_last",
        "hgb_slope",
        "alb_last",
        "ldh_last",
        "wt_change",
        "ecog_last",
        "pro_fatigue_last",
        "finding_brain_mets",
        "finding_neuropathy",
        "finding_biomarker_pos",
        "finding_prior_plat",
    ]

    def _pack_h(obs: dict[str, np.ndarray]) -> np.ndarray:
        return np.column_stack([obs[k] for k in keys])

    H_ref_raw = _pack_h(obs_ref)
    H_ctx_raw = _pack_h(obs_ctx)
    H_q_raw = _pack_h(obs_q)

    d_z = 8 if is_multimodal else 0
    X_ctx_man: np.ndarray | None = None
    X_q_man: np.ndarray | None = None
    man_names: tuple[str, ...] = ()

    if is_multimodal:
        tspec = build_symmetric_table_spec(d_z, rng_law, with_proxy_clusters=False)
        Z_ref_raw, _ = sample_symmetric_table(tspec, N_REF_LONG, rng_ref, apply_missing=False)
        Z_ctx_raw, X_ctx_man = sample_symmetric_table(tspec, spec.n_ctx, rng_ctx, apply_missing=False)
        Z_q_raw, X_q_man = sample_symmetric_table(
            tspec, spec.n_q, rng_q, apply_missing=False, guard_min_obs=False
        )
        F_ref_raw = np.column_stack([H_ref_raw, Z_ref_raw])
        F_ctx_raw = np.column_stack([H_ctx_raw, Z_ctx_raw])
        F_q_raw = np.column_stack([H_q_raw, Z_q_raw])
        man_names = tuple(f"z_manual_{j}" for j in range(d_z))
    else:
        F_ref_raw, F_ctx_raw, F_q_raw = H_ref_raw, H_ctx_raw, H_q_raw

    F_ref = _std_cols(F_ref_raw, F_ref_raw)
    F_ctx = _std_cols(F_ref_raw, F_ctx_raw)
    F_q = _std_cols(F_ref_raw, F_q_raw)

    sign = float(rng_law.choice([-1.0, 1.0]))
    placement = float(rng_law.choice([0.0, 0.5, 1.0]))
    wt_p = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.45, 0.95, 4)
    wt_y = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.45, 0.95, 4)

    if spec.regime == "T1_longitudinal_traj_bin":
        # Driven by trajectory SLOPES (cr_slope=1, hgb_slope=3, wt_change=6) + baseline (cr_last=0, ecog=7)
        def prop_fn(F: np.ndarray) -> np.ndarray:
            return wt_p[0] * F[:, 0] + wt_p[1] * F[:, 1] + wt_p[2] * F[:, 3] + wt_p[3] * F[:, 7]

        def base_fn(F: np.ndarray) -> np.ndarray:
            return wt_y[0] * F[:, 2] + wt_y[1] * F[:, 3] + wt_y[2] * F[:, 4] + wt_y[3] * F[:, 6]

        def cate_fn(F: np.ndarray) -> np.ndarray:
            return 0.75 * F[:, 1] - 0.65 * F[:, 3] + 0.50 * F[:, 9]

    elif spec.regime == "T1_text_negation_distractor":
        # Driven by affirmed-vs-negated binary clinical findings (indices 9..12) + numeric lab (0, 2)
        def prop_fn(F: np.ndarray) -> np.ndarray:
            return wt_p[0] * F[:, 9] + wt_p[1] * F[:, 10] + wt_p[2] * F[:, 0] + wt_p[3] * F[:, 7]

        def base_fn(F: np.ndarray) -> np.ndarray:
            return wt_y[0] * F[:, 9] + wt_y[1] * F[:, 11] + wt_y[2] * F[:, 2] + wt_y[3] * F[:, 5]

        def cate_fn(F: np.ndarray) -> np.ndarray:
            return 0.85 * F[:, 11] - 0.65 * F[:, 12] + 0.55 * (F[:, 11] * F[:, 9])

    else:
        # T1_multimodal_z_plus_h: manual Z (cols len(keys)..len(keys)+d_z-1) + longitudinal H + cross-modal Z x H!
        h_dim = len(keys)
        z_pick = rng_law.permutation(d_z)
        z0, z1, z2 = h_dim + int(z_pick[0]), h_dim + int(z_pick[1]), h_dim + int(z_pick[2])

        def prop_fn(F: np.ndarray) -> np.ndarray:
            return wt_p[0] * F[:, z0] + wt_p[1] * F[:, 0] + wt_p[2] * F[:, 1] + wt_p[3] * F[:, 7]

        def base_fn(F: np.ndarray) -> np.ndarray:
            return wt_y[0] * F[:, z0] + wt_y[1] * F[:, z1] + wt_y[2] * F[:, 2] + wt_y[3] * F[:, 9]

        def cate_fn(F: np.ndarray) -> np.ndarray:
            # Explicit cross-modal interaction: manual Z_1 x longitudinal slope (hgb_slope=3) + biomarker (11)
            return 0.65 * F[:, z1] + 0.60 * F[:, 11] + 0.75 * (F[:, z2] * F[:, 3])

    cont_sd = 1.0
    eval_fn = build_frozen_arms_and_propensity(
        prop_fn,
        base_fn,
        cate_fn,
        F_ref,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        target_treat_rate=float(rng_law.uniform(0.38, 0.62)),
        prop_strength=1.1,
        prop_clip=(0.05, 0.95),
        target_base_mean=0.40 if outcome_type == "binary" else 0.0,
        base_strength=1.1,
        ate_shift=0.15,
        cate_sd_target=0.70,
        placement=placement,
        sign=sign,
        continuous_noise_sd=cont_sd,
    )
    eval_ref = eval_fn(F_ref)
    eval_ctx = eval_fn(F_ctx)
    eval_q = eval_fn(F_q)

    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier1_dev",
        regime=spec.regime,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        modality="multimodal" if is_multimodal else "longitudinal_text_only",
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
        outcome_scale=cont_sd,
        metadata={"sign": sign, "placement": placement, "lexicon": TIER1_LEXICON.tier_tag},
    )


def _rmst_study(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Tier 1 Dev right-censored survival/RMST studies (tabular or longitudinal)."""
    is_long = spec.regime == "T1_rmst_longitudinal"
    horizon = float(spec.params.get("horizon", 365.0))
    rng_law = np.random.default_rng([10401, spec.seed])
    rng_ref = np.random.default_rng([10402, spec.seed])
    rng_ctx = np.random.default_rng([10403, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([10404, spec.seed])
    rng_out = np.random.default_rng([10405, spec.seed, spec.n_ctx])

    X_ctx_obs: np.ndarray | None = None
    X_q_obs: np.ndarray | None = None
    names: tuple[str, ...] = ()
    hist_ctx: Any = None
    hist_q: Any = None
    active_exposed: tuple[int, ...] = ()

    if is_long:
        _, obs_ref = simulate_longitudinal_cohort(N_REF_LONG, rng_ref, TIER1_LEXICON, render_notes=False)
        hist_ctx, obs_ctx = simulate_longitudinal_cohort(spec.n_ctx, rng_ctx, TIER1_LEXICON, render_notes=True)
        hist_q, obs_q = simulate_longitudinal_cohort(spec.n_q, rng_q, TIER1_LEXICON, render_notes=True)
        keys = [
            "cr_last", "cr_slope", "hgb_last", "hgb_slope", "alb_last", "ldh_last",
            "wt_change", "ecog_last", "finding_brain_mets", "finding_biomarker_pos",
        ]
        F_ref_raw = np.column_stack([obs_ref[k] for k in keys])
        F_ctx_raw = np.column_stack([obs_ctx[k] for k in keys])
        F_q_raw = np.column_stack([obs_q[k] for k in keys])
        Z_ref = _std_cols(F_ref_raw, F_ref_raw)
        Z_ctx = _std_cols(F_ref_raw, F_ctx_raw)
        Z_q = _std_cols(F_ref_raw, F_q_raw)
        p = len(keys)
    else:
        p = int(spec.params.get("p", 24))
        table_spec = build_symmetric_table_spec(p, rng_law, with_proxy_clusters=True, heavy_tails=False)
        X_ref_raw, _ = sample_symmetric_table(table_spec, N_REF_TAB, rng_ref, apply_missing=False)
        X_ctx_raw, X_ctx_obs = sample_symmetric_table(table_spec, spec.n_ctx, rng_ctx, apply_missing=False)
        X_q_raw, X_q_obs = sample_symmetric_table(
            table_spec, spec.n_q, rng_q, apply_missing=False, guard_min_obs=False
        )
        Z_ref = _std_cols(X_ref_raw, X_ref_raw)
        Z_ctx = _std_cols(X_ref_raw, X_ctx_raw)
        Z_q = _std_cols(X_ref_raw, X_q_raw)
        names = tuple(f"x_{j:03d}" for j in range(p))

    pool = rng_law.permutation(p)
    c_idx = pool[:4]
    y_idx = pool[:5]
    m_idx = pool[2:5] if rng_law.random() < 0.5 else pool[5:8]
    w_t = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.45, 0.95, 4)
    w_y = rng_law.choice([-1.0, 1.0], 5) * rng_law.uniform(0.40, 0.90, 5)
    w_m = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.50, 0.95, 3)

    sign = float(spec.params.get("sign", rng_law.choice([-1.0, 1.0])))
    placement = float(spec.params.get("placement", rng_law.choice([0.0, 0.5, 1.0])))
    prop_strength = float(spec.params.get("prop_strength", 1.1))
    target_treat = float(spec.params.get("target_treat", rng_law.uniform(0.38, 0.62)))
    target_censor = float(spec.params.get("target_censor_rate", 0.30))
    censor_strength = float(spec.params.get("censor_strength", 0.0))
    censor_arm_shift = float(spec.params.get("censor_arm_shift", 0.0))
    shape_t = float(spec.params.get("shape_t", 1.25))
    ate_shift = float(spec.params.get("ate_shift", 0.16))
    cate_sd = float(spec.params.get("cate_sd", 0.48))
    is_null = False
    is_zero = False

    def prop_fn(Z: np.ndarray) -> np.ndarray:
        return Z[:, c_idx] @ w_t

    def base_fn(Z: np.ndarray) -> np.ndarray:
        return Z[:, y_idx] @ w_y

    def cate_fn(Z: np.ndarray) -> np.ndarray:
        return Z[:, m_idx] @ w_m

    def censor_fn(Z: np.ndarray) -> np.ndarray:
        return 0.7 * Z[:, c_idx[0]] - 0.6 * Z[:, y_idx[1]]

    if spec.regime == "T1_rmst_conf_null":
        is_null = True
        is_zero = True
        ate_shift = 0.0
        cate_sd = 0.0
        prop_strength = 1.4
        censor_strength = 0.55
        cate_fn = lambda Z: np.zeros(len(Z))
    elif spec.regime == "T1_rmst_nonlinear":
        knot = float(np.median(Z_ref[:, m_idx[0]]))
        cate_fn = lambda Z: (
            0.7 * np.maximum(0.0, Z[:, m_idx[0]] - knot)
            + 0.7 * (Z[:, m_idx[0]] * Z[:, m_idx[1]])
            + 0.5 * np.tanh(Z[:, m_idx[2]])
        )
    elif is_long:
        prop_fn = lambda Z: 0.7 * Z[:, 0] + 0.6 * Z[:, 1] - 0.5 * Z[:, 3] + 0.6 * Z[:, 7]
        base_fn = lambda Z: 0.7 * Z[:, 2] + 0.6 * Z[:, 4] - 0.5 * Z[:, 5] + 0.6 * Z[:, 8]
        cate_fn = lambda Z: 0.7 * Z[:, 1] - 0.6 * Z[:, 3] + 0.7 * Z[:, 9]
        censor_fn = lambda Z: 0.6 * Z[:, 0] + 0.5 * Z[:, 7]

    eval_fn = build_frozen_rmst_arms_and_propensity(
        prop_fn,
        base_fn,
        cate_fn,
        Z_ref,
        horizon=horizon,
        target_treat_rate=target_treat,
        prop_strength=prop_strength,
        prop_clip=(0.05, 0.95),
        target_median_ratio=float(spec.params.get("target_median_ratio", 0.90)),
        base_strength=0.65,
        ate_shift=ate_shift,
        cate_sd_target=cate_sd,
        placement=placement,
        sign=sign,
        shape_t=shape_t,
        censor_raw_fn=censor_fn if censor_strength > 0.0 else None,
        censor_strength=censor_strength,
        censor_arm_shift=censor_arm_shift,
        target_censor_rate=target_censor,
        shape_c=1.10,
    )
    if not is_long:
        active = set(c_idx.tolist()) | set(y_idx.tolist()) | (set() if is_null else set(m_idx.tolist()))
        active_exposed = tuple(sorted(int(table_spec.inv_perm[j]) for j in active))

    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier1_dev",
        regime=spec.regime,
        outcome_type="rmst",
        modality="longitudinal_text_only" if is_long else "tabular_only",
        n_ctx=spec.n_ctx,
        n_q=spec.n_q,
        eval_ref=eval_fn(Z_ref),
        eval_ctx=eval_fn(Z_ctx),
        eval_q=eval_fn(Z_q),
        rng_outcome=rng_out,
        X_manual_ctx=X_ctx_obs,
        X_manual_q=X_q_obs,
        manual_feature_names=names,
        histories_ctx=hist_ctx,
        histories_q=hist_q,
        outcome_scale=horizon,
        is_null_cate=is_null,
        is_exact_zero_effect=is_zero,
        active_manual_cols=active_exposed,
        metadata={"sign": sign, "placement": placement, "horizon": horizon, "target_censor": target_censor},
    )


def build_tier1_study(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Materialize a single Tier 1 study + separate OracleTruth."""
    if spec.regime.startswith("T1_rmst_"):
        return _rmst_study(spec)
    if spec.regime == "T1_partial_obs_mar":
        return _partial_obs_mar_study(spec)
    if spec.regime in (
        "T1_longitudinal_traj_bin",
        "T1_text_negation_distractor",
        "T1_multimodal_z_plus_h",
    ):
        return _longitudinal_or_multimodal_study(spec)
    return _tabular_study(spec)


def get_tier1_specs(profile: str = "fast_dev") -> list[StudySpec]:
    """Return reproducible Tier 1 study specifications.

    Profiles:
      - ``fast_dev``: 13 diverse studies (<60s total CPU runtime per estimator).
      - ``full_dev``: 37 studies across all regimes and n in {500, 1500, 4000}.
      - ``rmst_dev``: 6 right-censored survival/RMST dev studies (null, non-informative,
        informative censoring, nonlinear, imbalanced, longitudinal).
    """
    if profile == "fast_dev":
        n_q = 600
        return [
            StudySpec("t1_conf_null_pos", "T1_conf_null", 1001, 1000, n_q, {"p": 24, "prop_sign": 1.0}),
            StudySpec("t1_conf_null_rev", "T1_conf_null", 1001, 1000, n_q, {"p": 24, "prop_sign": -1.0}),
            StudySpec("t1_prog_pair_null", "T1_prog_pair_null", 1002, 1000, n_q, {"p": 24}),
            StudySpec("t1_homog_bin", "T1_homog_binary", 1003, 1000, n_q, {"p": 24, "rd_scale": True}),
            StudySpec("t1_sparse_wide_bin", "T1_sparse_wide_bin", 1004, 1500, n_q, {"p": 80}),
            StudySpec("t1_nonlinear_int_bin", "T1_nonlinear_interact_bin", 1005, 1500, n_q, {"p": 32}),
            StudySpec("t1_poor_overlap_bin", "T1_poor_overlap_bin", 1006, 1500, n_q, {"p": 24}),
            StudySpec("t1_rare_bin", "T1_rare_binary", 1007, 1500, n_q, {"p": 24}),
            StudySpec("t1_cont_hetero", "T1_continuous_hetero", 1008, 1000, n_q, {"p": 32}),
            StudySpec("t1_long_traj_bin", "T1_longitudinal_traj_bin", 1009, 800, 400, {"outcome_type": "binary"}),
            StudySpec("t1_text_neg_bin", "T1_text_negation_distractor", 1010, 800, 400, {"outcome_type": "binary"}),
            StudySpec("t1_mm_z_plus_h", "T1_multimodal_z_plus_h", 1011, 800, 400, {"outcome_type": "binary"}),
            StudySpec("t1_partial_mar", "T1_partial_obs_mar", 1012, 1000, n_q, {"p": 12, "outcome_type": "binary"}),
        ]

    if profile == "full_dev":
        n_q = 1000
        specs: list[StudySpec] = []
        # Paired confounded nulls + prognostic pair nulls
        for s in (2001, 2002):
            specs.append(StudySpec(f"t1_conf_null_p_{s}", "T1_conf_null", s, 1500, n_q, {"p": 32, "prop_sign": 1.0}))
            specs.append(StudySpec(f"t1_conf_null_r_{s}", "T1_conf_null", s, 1500, n_q, {"p": 32, "prop_sign": -1.0}))
            specs.append(StudySpec(f"t1_prog_null_{s}", "T1_prog_pair_null", s + 20, 1500, n_q, {"p": 32}))
        # Homogeneous sign-flipped (RD and OR)
        for s, rd in ((2010, True), (2011, True), (2012, False), (2013, False)):
            specs.append(StudySpec(f"t1_homog_{s}", "T1_homog_binary", s, 1500, n_q, {"p": 32, "rd_scale": rd, "sign": 1.0 if s % 2 == 0 else -1.0}))
        # Arm placement matched triplet (alpha = 0, 0.5, 1)
        for alpha in (0.0, 0.5, 1.0):
            specs.append(StudySpec(f"t1_place_bin_{alpha:.1f}", "T1_arm_placement_triplet", 2020, 1500, n_q, {"p": 24, "placement": alpha, "outcome_type": "binary"}))
            specs.append(StudySpec(f"t1_place_cont_{alpha:.1f}", "T1_arm_placement_triplet", 2021, 1500, n_q, {"p": 24, "placement": alpha, "outcome_type": "continuous"}))
        # Wide sparse, nonlinear, poor overlap, rare binary, continuous across n in {500, 1500, 4000}
        for n_ctx in (500, 1500, 4000):
            specs.append(StudySpec(f"t1_sparse_wide_n{n_ctx}", "T1_sparse_wide_bin", 2030, n_ctx, n_q, {"p": 120}))
            specs.append(StudySpec(f"t1_nl_int_n{n_ctx}", "T1_nonlinear_interact_bin", 2031, n_ctx, n_q, {"p": 32}))
            specs.append(StudySpec(f"t1_cont_n{n_ctx}", "T1_continuous_hetero", 2032, n_ctx, n_q, {"p": 32}))
        specs.append(StudySpec("t1_overlap_1", "T1_poor_overlap_bin", 2040, 1500, n_q, {"p": 32}))
        specs.append(StudySpec("t1_overlap_2", "T1_poor_overlap_bin", 2041, 4000, n_q, {"p": 32}))
        specs.append(StudySpec("t1_rare_1", "T1_rare_binary", 2050, 1500, n_q, {"p": 32}))
        specs.append(StudySpec("t1_rare_2", "T1_rare_binary", 2051, 4000, n_q, {"p": 32}))
        # Longitudinal & multimodal (binary & continuous)
        for ot in ("binary", "continuous"):
            specs.append(StudySpec(f"t1_long_traj_{ot}", "T1_longitudinal_traj_bin", 2060 if ot == "binary" else 2061, 1500, 600, {"outcome_type": ot}))
            specs.append(StudySpec(f"t1_text_neg_{ot}", "T1_text_negation_distractor", 2062 if ot == "binary" else 2063, 1500, 600, {"outcome_type": ot}))
            specs.append(StudySpec(f"t1_mm_zh_{ot}", "T1_multimodal_z_plus_h", 2064 if ot == "binary" else 2065, 1500, 600, {"outcome_type": ot}))
        # Partial observation MAR
        specs.append(StudySpec("t1_partial_bin", "T1_partial_obs_mar", 2070, 1500, n_q, {"p": 12, "outcome_type": "binary"}))
        specs.append(StudySpec("t1_partial_cont", "T1_partial_obs_mar", 2071, 1500, n_q, {"p": 12, "outcome_type": "continuous"}))
        return specs

    if profile == "rmst_dev":
        return [
            StudySpec("t1_rmst_null", "T1_rmst_conf_null", 3001, 1000, 500, {"p": 24, "horizon": 365.0, "target_censor_rate": 0.30}),
            StudySpec("t1_rmst_noninf", "T1_rmst_linear", 3002, 1200, 500, {"p": 24, "horizon": 365.0, "target_censor_rate": 0.30, "censor_strength": 0.0}),
            StudySpec("t1_rmst_inf_cens", "T1_rmst_linear", 3003, 1200, 500, {"p": 24, "horizon": 365.0, "target_censor_rate": 0.35, "censor_strength": 0.80, "censor_arm_shift": 0.45}),
            StudySpec("t1_rmst_nl_int", "T1_rmst_nonlinear", 3004, 1500, 500, {"p": 24, "horizon": 12.0, "target_censor_rate": 0.25, "censor_strength": 0.50}),
            StudySpec("t1_rmst_imb", "T1_rmst_linear", 3005, 1200, 500, {"p": 24, "horizon": 365.0, "target_treat": 0.20, "prop_strength": 1.3, "target_censor_rate": 0.30, "censor_strength": 0.50}),
            StudySpec("t1_rmst_long", "T1_rmst_longitudinal", 3006, 800, 400, {"horizon": 365.0, "target_censor_rate": 0.30, "censor_strength": 0.60}),
        ]

    raise ValueError(f"Unknown Tier 1 profile: {profile!r}")
