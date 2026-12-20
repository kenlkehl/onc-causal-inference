"""Repeated-Draw Independent Validation Harness (Astra §6 Acceptance Plan).

Fixes every structural benchmark limitation identified in the 2026-12-19 audit:
1. Fixed data-generating laws: ALL thresholds, weights, propensity intercepts,
   and outcome intercepts are frozen ONCE per law (never re-sampled per cohort!).
2. Concealed study IDs: FactualStudy.study_id is opaque (e.g. ``rd_law01_d000``)
   with zero hints about nullness, heterogeneity, or mechanism.
3. Strict stratification: ``identifiable`` laws (exact exchangeability on exposed
   inputs) are strictly separated from ``partial_id_stress`` laws (MNAR / collider).
4. Pure notes-only purity: Brand-new Lexicon D (0% overlap with Tier 1/2A/2B/2C)
   with strictly empty ``labs={}, vitals={}, pros={}`` and ``X_manual=None``.
5. Repeated-draw frequentist uncertainty: computes true empirical bias, RMSE,
   empirical SD, mean raw SE vs t_crit, empirical 95% coverage with exact MC SE,
   gate-open rate, macro/pooled CATE skill, paired PEHE vs flat-estimated-ATE,
   and per-arm ECE on IDENTICAL draws across estimators.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
from scipy.special import expit

from oci.swarm_pipeline.schema import (
    CausalEstimator,
    CausalPrediction,
    FactualStudy,
    ModalityType,
    OutcomeType,
    PatientHistory,
    PatientNote,
)
from .dgp_core import FrozenScoreNormalizer, solve_intercept_for_mean
from .metrics import clopper_pearson_ci, score_prediction
from .oracles import exact_eif_ate_bounds, weibull_rmst_oracles
from .schema import OracleTruth

IdentificationStratum = Literal["identifiable", "partial_id_stress"]

# ---------------------------------------------------------------------------
# Brand-New Lexicon D (0% phrase overlap with Tier 1, Tier 2A, Tier 2B, Tier 2C)
# ---------------------------------------------------------------------------

_LEXICON_D_NOTE_TYPES: tuple[str, ...] = (
    "hematology_rounds_entry",
    "radiation_planning_memo",
    "symptom_management_log",
    "outpatient_fellow_note",
)

_LEXICON_D_CONCEPTS: dict[str, dict[str, tuple[str, ...]]] = {
    "mucosal_gi_toxicity": {
        "affirmed": (
            "Painful confluent oral mucositis and persistent secretory diarrhea limit enteral nutrition.",
            "Severe upper gastrointestinal ulceration with refractory emesis prompted intravenous fluids.",
            "Erosive esophagitis and frequent loose stools escalated during the preceding fortnight.",
            "Endoscopic evaluation confirmed grade-three colitis and friable intestinal mucosa.",
            "Marked odynophagia and abdominal cramping necessitate holding oral cytotoxic tablets.",
            "Refractory stomatitis and malabsorptive enteritis persist despite supportive antidiarrheals.",
            "Recurrent postprandial vomiting and mucosal sloughing impair daily medication adherence.",
            "Gastroenterology noted worsening mucosal injury across the distal esophagus and colon.",
        ),
        "negated": (
            "Severe oral mucositis and secretory diarrhea ruled out during focused symptom review.",
            "Gastrointestinal ulceration or active colitis not observed on interval clinical assessment.",
            "Erosive esophagitis excluded; patient swallows solid food without throat discomfort.",
            "Enteritis appears unlikely given normal bowel habits and complete absence of cramping.",
            "No clinical evidence of stomatitis, odynophagia, refractory vomiting, or mucosal bleeding.",
            "Oral cavity appears well hydrated and intact; meaningful gastrointestinal toxicity is absent.",
            "Neither loose stools nor upper digestive discomfort was reported over recent visits.",
            "Full enteral tolerance confirmed across consecutive clinic checks; mucositis ruled out.",
        ),
    },
    "endocrine_thyroid": {
        "affirmed": (
            "Markedly elevated thyrotropin and profound cold intolerance confirm overt autoimmune hypothyroidism.",
            "Morning cortisol deficiency and orthostatic hypotension establish immune-mediated adrenal insufficiency.",
            "Acute diabetic ketoacidosis and abrupt C-peptide loss point to checkpoint-induced endocrinopathy.",
            "Endocrinology documented severe pituitary hypophysitis requiring physiologic hydrocortisone replacement.",
            "Symptomatic thyroiditis transitioned rapidly into deep myxedematous slowing and bradycardia.",
            "Persistent adrenal crisis risk and suppressed ACTH complicate planned systemic escalation.",
            "New insulin-dependent hyperglycemia with undetectable endogenous insulin emerged this month.",
            "Confirmed multi-gland endocrine dysfunction necessitates lifelong hormone substitution therapy.",
        ),
        "negated": (
            "Autoimmune hypothyroidism and overt thyroiditis ruled out by normal screening thyrotropin.",
            "Adrenal insufficiency or pituitary hypophysitis not seen on morning endocrine testing.",
            "Checkpoint-related endocrinopathy excluded given steady fasting glucose and normal cortisol.",
            "Hormonal axis disruption appears unlikely with brisk energy and stable orthostatic vitals.",
            "No biochemical evidence of thyroid failure, adrenal suppression, or new-onset diabetes.",
            "Endocrine markers stay cleanly within normal bounds; glandular toxicity is completely absent.",
            "Neither cold intolerance nor unexplained glycemic swings was noted during follow-up.",
            "Intact pituitary-adrenal and thyroid axes confirmed; significant endocrinopathy ruled out.",
        ),
    },
    "dna_repair_biomarker": {
        "affirmed": (
            "Germline and tumor panels verify biallelic homologous recombination deficiency with high scar score.",
            "Pathogenic BRCA2 truncating allele confirmed alongside widespread chromosomal loss of heterozygosity.",
            "Defective double-strand break repair signature strongly supports synthetic-lethal PARP inhibition.",
            "Central molecular report establishes canonical DNA damage response deficiency across biopsy cores.",
            "High genomic instability index and PALB2 inactivation point to platinum-sensitive tumor biology.",
            "Confirmed RAD51C promoter methylation produces classic homologous recombination repair failure.",
            "Comprehensive scar assay highlights pronounced DNA repair vulnerability amenable to targeted maintenance.",
            "Somatic sequencing detects biallelic BRCA1 disruption with elevated telomeric allelic imbalance.",
        ),
        "negated": (
            "Homologous recombination deficiency ruled out; genomic instability score returned low.",
            "Pathogenic BRCA1, BRCA2, or PALB2 truncating mutations not seen on germline or somatic sequencing.",
            "Double-strand DNA repair vulnerability excluded by intact homologous recombination assay.",
            "Synthetic-lethal repair deficiency appears unlikely given quiet chromosomal copy profile.",
            "No molecular evidence of BRCA disruption, RAD51C silencing, or high allelic scar burden.",
            "Homologous recombination proficient tumor biology confirmed; DNA repair targets are absent.",
            "Neither germline susceptibility variants nor somatic repair-pathway losses were detected.",
            "Proficient DNA damage repair confirmed on central genomics; scar signature ruled out.",
        ),
    },
    "infection_neutropenia": {
        "affirmed": (
            "Recent emergency hospitalization for febrile neutropenia required broad-spectrum intravenous carbapenems.",
            "Recurrent bacteremia and deep absolute neutrophil nadir delayed two consecutive treatment cycles.",
            "Confirmed opportunistic fungal pneumonia developed during prolonged myeloid granulocytopenia.",
            "Infectious disease consult manages persistent polymicrobial cholangitis and indwelling line sepsis.",
            "Severe recurrent bacterial infections reflect fragile innate neutrophil host defense.",
            "Documented neutropenic fever episodes necessitate prophylactic growth factor on every cycle.",
            "Active invasive pulmonary aspergillosis and recurrent rigors complicate upcoming cytotoxic therapy.",
            "Prolonged agranulocytosis triggered multiple urgent inpatient antimicrobial admissions.",
        ),
        "negated": (
            "Febrile neutropenia and recurrent invasive infections ruled out across recent cycle intervals.",
            "Opportunistic fungal pneumonia or bloodstream bacteremia not seen during clinical surveillance.",
            "Severe granulocytopenia excluded; absolute neutrophil recovery stays prompt without fever.",
            "Infectious complications appear unlikely given afebrile course and intact mucocutaneous barriers.",
            "No clinical evidence of line sepsis, rigors, antimicrobial hospitalizations, or neutropenic fever.",
            "Host defense remains reassuringly robust; clinically significant infection burden is absent.",
            "Neither emergency antibiotic admissions nor prolonged neutrophil nadirs occurred recently.",
            "Afebrile outpatient trajectory maintained without infectious delays; bacteremia ruled out.",
        ),
    },
}

_LEXICON_D_BOILERPLATE: tuple[str, ...] = (
    "Clinic discharge packet uploaded to regional health information exchange.",
    "Standard fall-prevention wristband reviewed at ambulatory check-in desk.",
    "Patient confirmed preferred language and mailing address with front office clerk.",
    "Updated allergy reconciliation attested electronically prior to encounter closure.",
)

_LEXICON_D_DISTRACTORS: tuple[tuple[str, str], ...] = (
    ("physical_therapy_brief", "Completed gentle home shoulder range-of-motion exercise check without issue."),
    ("nutrition_handout", "Provided general low-sodium meal planning brochure per patient request."),
    ("travel_letter", "Prepared routine airline travel documentation letter for upcoming family trip."),
    ("vaccines_log", "Documented prior childhood tetanus booster date in preventive registry."),
)


@dataclass(frozen=True)
class RepeatedDrawLaw:
    """Frozen specification for one repeated-draw evaluation law."""

    law_id: str
    concealed_prefix: str
    description: str
    identification_stratum: IdentificationStratum
    outcome_type: OutcomeType
    modality: ModalityType
    n_ctx: int
    n_q: int
    default_reps: int
    is_null_cate: bool
    is_exact_zero_effect: bool
    target_population: str
    adjustment_assumption: str
    censoring_assumption: str
    sampler: Callable[[int], tuple[FactualStudy, OracleTruth]]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def sample_draw(self, draw_idx: int) -> tuple[FactualStudy, OracleTruth]:
        return self.sampler(int(draw_idx))


# ---------------------------------------------------------------------------
# Law Builders (ALL thresholds / parameters frozen ONCE at law creation!)
# ---------------------------------------------------------------------------

def _build_astra_neg_control_law(
    law_id: str,
    concealed_prefix: str,
    design: Literal["randomized", "main", "interaction"],
    *,
    default_reps: int,
    base_seed: int,
) -> RepeatedDrawLaw:
    """Astra §2.1 independent negative controls: randomized, linear main, 3-way sign interaction."""
    n_ctx, n_q, p = 500, 200, 12
    # Exact analytical EIF variance: Y(0)=Y(1)=S+eps, eps~N(0,1), tau=0, sigma0=sigma1=1
    # e(X) = 0.5 (randomized) -> E[1/e + 1/(1-e)] = 4.0, kappa=1.0
    # e(X) in {0.25, 0.75} (main / interaction) -> 1/e + 1/(1-e) = 16/3 = 5.3333, kappa=4/3
    eif_var_pop = 4.0 if design == "randomized" else (16.0 / 3.0)
    kappa = 1.0 if design == "randomized" else (4.0 / 3.0)
    eif_se_n = math.sqrt(eif_var_pop / n_ctx)

    def _score_s(X: np.ndarray) -> np.ndarray:
        if design == "main":
            return np.where(X[:, 0] >= 0.0, 1.0, -1.0)
        return np.prod(np.where(X[:, :3] >= 0.0, 1.0, -1.0), axis=1)

    def _sampler(draw_idx: int) -> tuple[FactualStudy, OracleTruth]:
        r = np.random.default_rng([base_seed, draw_idx])
        X_ctx = r.standard_normal((n_ctx, p))
        X_q = r.standard_normal((n_q, p))
        S_ctx = _score_s(X_ctx)
        S_q = _score_s(X_q)
        e_ctx = np.full(n_ctx, 0.5) if design == "randomized" else (0.5 + 0.25 * S_ctx)
        e_q = np.full(n_q, 0.5) if design == "randomized" else (0.5 + 0.25 * S_q)
        A_ctx = (r.random(n_ctx) < e_ctx).astype(np.int8)
        Y_ctx = (S_ctx + r.standard_normal(n_ctx)).astype(np.float64)
        sid = f"{concealed_prefix}_d{draw_idx:03d}"
        study = FactualStudy(
            study_id=sid,
            outcome_type="continuous",
            modality="tabular_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q,
            X_manual_ctx=X_ctx,
            X_manual_q=X_q,
            manual_feature_names=tuple(f"x_{j:02d}" for j in range(p)),
        )
        truth = OracleTruth(
            study_id=sid,
            tier="repeated_draw_eval",
            regime=law_id,
            outcome_type="continuous",
            modality="tabular_only",
            n_ctx=n_ctx,
            n_q=n_q,
            mu0_q=S_q.copy(),
            mu1_q=S_q.copy(),
            cate_q=np.zeros(n_q, dtype=np.float64),
            prop_q=e_q.copy(),
            sigma0_sq_q=np.ones(n_q, dtype=np.float64),
            sigma1_sq_q=np.ones(n_q, dtype=np.float64),
            ate_pop=0.0,
            ate_query=0.0,
            eif_var_pop=eif_var_pop,
            eif_se_n=eif_se_n,
            kappa_ess=kappa,
            ess_n=n_ctx / kappa,
            outcome_scale=math.sqrt(2.0),  # exact SD(Y) = sqrt(Var(S)+Var(eps)) = sqrt(2)
            is_null_cate=True,
            is_exact_zero_effect=True,
            active_manual_cols=(0,) if design == "main" else (0, 1, 2),
            metadata={"law_id": law_id, "design": design},
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix=concealed_prefix,
        description=f"Astra §2.1 continuous null negative control ({design}, n=500, p=12)",
        identification_stratum="identifiable",
        outcome_type="continuous",
        modality="tabular_only",
        n_ctx=n_ctx,
        n_q=n_q,
        default_reps=default_reps,
        is_null_cate=True,
        is_exact_zero_effect=True,
        target_population="N(0, I_12) fixed reference population",
        adjustment_assumption="Complete observed covariates; exact unconfoundedness",
        censoring_assumption="None (uncensored continuous)",
        sampler=_sampler,
    )


def _build_rare_event_binary_law() -> RepeatedDrawLaw:
    """Law 4: Astra §2.1 rare-event binary (p0=0.001, p1=0.005, n=200, e=0.5, R=50)."""
    n_ctx, n_q, p = 200, 100, 5
    p0, p1 = 0.001, 0.005
    eif_var_pop = 2.0 * p0 * (1.0 - p0) + 2.0 * p1 * (1.0 - p1)
    eif_se_n = math.sqrt(eif_var_pop / n_ctx)

    def _sampler(draw_idx: int) -> tuple[FactualStudy, OracleTruth]:
        r = np.random.default_rng([61004, draw_idx])
        X_ctx = r.standard_normal((n_ctx, p))
        X_q = r.standard_normal((n_q, p))
        A_ctx = np.tile(np.array([0, 1], dtype=np.int8), n_ctx // 2)
        r.shuffle(A_ctx)
        Y_ctx = (r.random(n_ctx) < np.where(A_ctx == 1, p1, p0)).astype(np.float64)
        sid = f"rd_l04_d{draw_idx:03d}"
        study = FactualStudy(
            study_id=sid,
            outcome_type="binary",
            modality="tabular_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q,
            X_manual_ctx=X_ctx,
            X_manual_q=X_q,
            manual_feature_names=tuple(f"x_{j:02d}" for j in range(p)),
        )
        truth = OracleTruth(
            study_id=sid,
            tier="repeated_draw_eval",
            regime="law04_rare_event_binary",
            outcome_type="binary",
            modality="tabular_only",
            n_ctx=n_ctx,
            n_q=n_q,
            mu0_q=np.full(n_q, p0),
            mu1_q=np.full(n_q, p1),
            cate_q=np.full(n_q, p1 - p0),
            prop_q=np.full(n_q, 0.5),
            sigma0_sq_q=np.full(n_q, p0 * (1.0 - p0)),
            sigma1_sq_q=np.full(n_q, p1 * (1.0 - p1)),
            ate_pop=p1 - p0,
            ate_query=p1 - p0,
            eif_var_pop=eif_var_pop,
            eif_se_n=eif_se_n,
            kappa_ess=1.0,
            ess_n=float(n_ctx),
            outcome_scale=1.0,
            is_null_cate=True,
            is_exact_zero_effect=False,
            metadata={"p0": p0, "p1": p1, "constant_rd": True},
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id="law04_rare_event_binary",
        concealed_prefix="rd_l04",
        description="Astra §2.1 rare-event randomized binary (p0=0.001, p1=0.005, n=200, RD=+0.004)",
        identification_stratum="identifiable",
        outcome_type="binary",
        modality="tabular_only",
        n_ctx=n_ctx,
        n_q=n_q,
        default_reps=50,
        is_null_cate=True,
        is_exact_zero_effect=False,
        target_population="Constant-risk randomized cohort (p0=0.001, p1=0.005)",
        adjustment_assumption="Exact 1:1 randomization",
        censoring_assumption="None (uncensored binary)",
        sampler=_sampler,
    )


def _build_asym_skew_cont_null_law() -> RepeatedDrawLaw:
    """Law 5: Astra §2.3 asymmetric-arm skewed continuous null ([-1,+9] vs symmetric N(0,1))."""
    n_ctx, n_q, p = 600, 200, 10
    rng_ref = np.random.default_rng(61005)
    X_ref = rng_ref.standard_normal((40_000, p))
    e_ref = np.clip(expit(0.75 * X_ref[:, 0] - 0.55 * X_ref[:, 1]), 0.08, 0.92)
    mu_ref = 0.9 * X_ref[:, 0] + 0.7 * X_ref[:, 1] - 0.5 * X_ref[:, 2]
    # Treated error: scale(X) * {-1 w.p. 0.9, +9 w.p. 0.1} -> E=0, Var=9 * scale(X)^2
    # Control error: N(0, 1) -> E=0, Var=1
    scale_ref = 0.65 + 0.55 * expit(1.2 * X_ref[:, 2])
    s0_ref = np.ones(len(X_ref), dtype=np.float64)
    s1_ref = 9.0 * (scale_ref**2)
    eif = exact_eif_ate_bounds(mu_ref, mu_ref, e_ref, s0_ref, s1_ref, n_ctx)
    y_var_pop = float(np.var(mu_ref) + np.mean((1.0 - e_ref) * s0_ref + e_ref * s1_ref))
    y_sd_pop = math.sqrt(y_var_pop)

    def _sampler(draw_idx: int) -> tuple[FactualStudy, OracleTruth]:
        r = np.random.default_rng([610050, draw_idx])
        X_ctx = r.standard_normal((n_ctx, p))
        X_q = r.standard_normal((n_q, p))
        e_ctx = np.clip(expit(0.75 * X_ctx[:, 0] - 0.55 * X_ctx[:, 1]), 0.08, 0.92)
        e_q = np.clip(expit(0.75 * X_q[:, 0] - 0.55 * X_q[:, 1]), 0.08, 0.92)
        mu_ctx = 0.9 * X_ctx[:, 0] + 0.7 * X_ctx[:, 1] - 0.5 * X_ctx[:, 2]
        mu_q = 0.9 * X_q[:, 0] + 0.7 * X_q[:, 1] - 0.5 * X_q[:, 2]
        A_ctx = (r.random(n_ctx) < e_ctx).astype(np.int8)
        sc_ctx = 0.65 + 0.55 * expit(1.2 * X_ctx[:, 2])
        sc_q = 0.65 + 0.55 * expit(1.2 * X_q[:, 2])
        eps0 = r.standard_normal(n_ctx)
        eps1 = sc_ctx * np.where(r.random(n_ctx) < 0.10, 9.0, -1.0)
        Y_ctx = (mu_ctx + np.where(A_ctx == 1, eps1, eps0)).astype(np.float64)
        sid = f"rd_l05_d{draw_idx:03d}"
        study = FactualStudy(
            study_id=sid,
            outcome_type="continuous",
            modality="tabular_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q,
            X_manual_ctx=X_ctx,
            X_manual_q=X_q,
            manual_feature_names=tuple(f"x_{j:02d}" for j in range(p)),
        )
        truth = OracleTruth(
            study_id=sid,
            tier="repeated_draw_eval",
            regime="law05_asym_skew_cont_null",
            outcome_type="continuous",
            modality="tabular_only",
            n_ctx=n_ctx,
            n_q=n_q,
            mu0_q=mu_q.copy(),
            mu1_q=mu_q.copy(),
            cate_q=np.zeros(n_q),
            prop_q=e_q.copy(),
            sigma0_sq_q=np.ones(n_q),
            sigma1_sq_q=9.0 * (sc_q**2),
            ate_pop=0.0,
            ate_query=0.0,
            eif_var_pop=eif["eif_var_pop"],
            eif_se_n=eif["eif_se_n"],
            kappa_ess=eif["kappa_ess"],
            ess_n=eif["ess_n"],
            outcome_scale=y_sd_pop,
            is_null_cate=True,
            is_exact_zero_effect=True,
            active_manual_cols=(0, 1, 2),
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id="law05_asym_skew_cont_null",
        concealed_prefix="rd_l05",
        description="Astra §2.3 asymmetric-arm skewed continuous null (treated [-1,+9] X-varying skew vs control N(0,1))",
        identification_stratum="identifiable",
        outcome_type="continuous",
        modality="tabular_only",
        n_ctx=n_ctx,
        n_q=n_q,
        default_reps=25,
        is_null_cate=True,
        is_exact_zero_effect=True,
        target_population="N(0, I_10) fixed reference population",
        adjustment_assumption="Complete observed confounders; exact unconfoundedness",
        censoring_assumption="None (uncensored continuous)",
        sampler=_sampler,
    )


def _build_nonph_diff_censor_rmst_law() -> RepeatedDrawLaw:
    """Law 6: Heavy & differential-censoring non-PH crossing RMST (H=365, exact analytical oracle)."""
    n_ctx, n_q, p, H = 600, 200, 10, 365.0
    k0, k1, kc = 1.75, 0.80, 1.15
    base_s0 = float(np.log(0.78 * H / (np.log(2.0) ** (1.0 / k0))))
    base_s1 = float(np.log(0.88 * H / (np.log(2.0) ** (1.0 / k1))))
    c_base_log = float(np.log(1.30 * H))  # ~40% censoring
    min_sc = float(H / (2.0 ** (1.0 / kc)))

    def _eval(X: np.ndarray) -> dict[str, np.ndarray]:
        e = np.clip(expit(0.75 * X[:, 0] - 0.55 * X[:, 1]), 0.08, 0.92)
        bz = 0.45 * X[:, 0] + 0.35 * X[:, 1] - 0.30 * X[:, 2]
        mz = 0.40 * X[:, 3] - 0.30 * X[:, 4]
        st0 = np.exp(np.clip(base_s0 + bz - 0.5 * mz, -5.0, 10.0))
        st1 = np.exp(np.clip(base_s1 + bz + 0.5 * mz, -5.0, 10.0))
        sc0 = np.maximum(min_sc, np.exp(np.clip(c_base_log + 0.40 * X[:, 0] - 0.30, -5.0, 10.0)))
        sc1 = np.maximum(min_sc, np.exp(np.clip(c_base_log + 0.40 * X[:, 0] + 0.30, -5.0, 10.0)))
        or0 = weibull_rmst_oracles(st0, k0, sc0, kc, H, n_grid=240)
        or1 = weibull_rmst_oracles(st1, k1, sc1, kc, H, n_grid=240)
        return {
            "prop": e, "mu0": or0["mu"], "mu1": or1["mu"], "cate": or1["mu"] - or0["mu"],
            "sigma0_sq": or0["var_unc"], "sigma1_sq": or1["var_unc"],
            "eif_sigma0_sq": or0["var_eif"], "eif_sigma1_sq": or1["var_eif"],
            "st0": st0, "st1": st1, "sc0": sc0, "sc1": sc1,
        }

    X_ref = np.random.default_rng(61006).standard_normal((25_000, p))
    ev_ref = _eval(X_ref)
    eif = exact_eif_ate_bounds(
        ev_ref["mu0"], ev_ref["mu1"], ev_ref["prop"],
        ev_ref["sigma0_sq"], ev_ref["sigma1_sq"], n_ctx,
        eif_sigma0_sq=ev_ref["eif_sigma0_sq"], eif_sigma1_sq=ev_ref["eif_sigma1_sq"],
    )

    def _sampler(draw_idx: int) -> tuple[FactualStudy, OracleTruth]:
        r = np.random.default_rng([610060, draw_idx])
        X_ctx = r.standard_normal((n_ctx, p))
        X_q = r.standard_normal((n_q, p))
        ev_c, ev_q = _eval(X_ctx), _eval(X_q)
        A_ctx = (r.random(n_ctx) < ev_c["prop"]).astype(np.int8)
        st = np.where(A_ctx == 1, ev_c["st1"], ev_c["st0"])
        kt = np.where(A_ctx == 1, k1, k0)
        sc = np.where(A_ctx == 1, ev_c["sc1"], ev_c["sc0"])
        T = st * ((-np.log(np.clip(r.random(n_ctx), 1e-12, 1.0 - 1e-12))) ** (1.0 / kt))
        C = sc * ((-np.log(np.clip(r.random(n_ctx), 1e-12, 1.0 - 1e-12))) ** (1.0 / kc))
        t_obs = np.minimum(T, C).astype(np.float64)
        ev_ind = (T <= C).astype(np.int8)
        cens_rate = float(np.mean((C < T) & (C < H)))
        sid = f"rd_l06_d{draw_idx:03d}"
        study = FactualStudy(
            study_id=sid,
            outcome_type="rmst",
            modality="tabular_only",
            A_ctx=A_ctx,
            Y_ctx=t_obs,
            n_q=n_q,
            X_manual_ctx=X_ctx,
            X_manual_q=X_q,
            manual_feature_names=tuple(f"x_{j:02d}" for j in range(p)),
            event_time_ctx=t_obs,
            event_indicator_ctx=ev_ind,
            rmst_horizon=H,
        )
        truth = OracleTruth(
            study_id=sid,
            tier="repeated_draw_eval",
            regime="law06_nonph_diff_censor_rmst",
            outcome_type="rmst",
            modality="tabular_only",
            n_ctx=n_ctx,
            n_q=n_q,
            mu0_q=ev_q["mu0"].copy(),
            mu1_q=ev_q["mu1"].copy(),
            cate_q=ev_q["cate"].copy(),
            prop_q=ev_q["prop"].copy(),
            sigma0_sq_q=ev_q["sigma0_sq"].copy(),
            sigma1_sq_q=ev_q["sigma1_sq"].copy(),
            ate_pop=eif["ate_pop"],
            ate_query=float(np.mean(ev_q["cate"])),
            eif_var_pop=eif["eif_var_pop"],
            eif_se_n=eif["eif_se_n"],
            kappa_ess=eif["kappa_ess"],
            ess_n=eif["ess_n"],
            outcome_scale=H,
            horizon=H,
            censor_rate_ctx=cens_rate,
            active_manual_cols=(0, 1, 2, 3, 4),
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id="law06_nonph_diff_censor_rmst",
        concealed_prefix="rd_l06",
        description="Heavy & arm-differential covariate-censored non-PH crossing RMST (H=365, ~40% cens)",
        identification_stratum="identifiable",
        outcome_type="rmst",
        modality="tabular_only",
        n_ctx=n_ctx,
        n_q=n_q,
        default_reps=20,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="N(0, I_10) fixed reference population",
        adjustment_assumption="Complete observed covariates; exact conditional unconfoundedness",
        censoring_assumption="Conditionally independent given (X, A); arm-differential Weibull censoring",
        sampler=_sampler,
    )


def _sample_lexicon_d_fixed_law(
    n: int,
    rng: np.random.Generator,
    frozen_thresholds: Mapping[str, float],
    *,
    render_notes: bool = True,
    extra_burst_counts: np.ndarray | None = None,
) -> tuple[tuple[PatientHistory, ...], dict[str, np.ndarray]]:
    """Fixed-law Lexicon D pure-notes cohort generator (thresholds FROZEN once per law!)."""
    cnames = tuple(_LEXICON_D_CONCEPTS.keys())
    g_sev = rng.standard_normal(n)
    states: dict[str, np.ndarray] = {}
    for cname in cnames:
        load = -0.10 if cname == "dna_repair_biomarker" else 0.45
        z = load * g_sev + math.sqrt(1.0 - load * load) * rng.standard_normal(n)
        states[cname] = (z > frozen_thresholds[cname]).astype(np.float64)
    if not render_notes:
        return (), states

    histories: list[PatientHistory] = []
    for i in range(n):
        notes: list[PatientNote] = []
        n_vis = int(rng.integers(3, 5))
        days = -np.sort(rng.choice(np.arange(1, 150), size=n_vis, replace=False))[::-1]
        for kv, d in enumerate(days):
            parts = []
            for cname in cnames:
                bank = _LEXICON_D_CONCEPTS[cname]
                parts.append(str(rng.choice(bank["affirmed"] if states[cname][i] > 0.5 else bank["negated"])))
            parts.append(str(rng.choice(_LEXICON_D_BOILERPLATE)))
            notes.append(PatientNote(day=float(d), note_type=str(_LEXICON_D_NOTE_TYPES[kv % len(_LEXICON_D_NOTE_TYPES)]), text=" ".join(parts)))
        if extra_burst_counts is not None and int(extra_burst_counts[i]) > 0:
            k_ex = int(extra_burst_counts[i])
            ex_days = -np.sort(rng.choice(np.arange(1, 30), size=k_ex, replace=False))[::-1]
            for d in ex_days:
                nt, txt = _LEXICON_D_DISTRACTORS[int(rng.integers(0, len(_LEXICON_D_DISTRACTORS)))]
                notes.append(PatientNote(day=float(d), note_type=nt, text=txt))
        notes.sort(key=lambda nt: nt.day)
        histories.append(PatientHistory(notes=tuple(notes), labs={}, vitals={}, pros={}))
    return tuple(histories), states


def _build_notes_only_fixed_law(*, is_null: bool) -> RepeatedDrawLaw:
    """Laws 7a / 7b: Fixed-law pure Lexicon D notes-only binary het & null (ZERO threshold drift!)."""
    law_id = "law07b_notes_only_null" if is_null else "law07a_notes_only_het"
    prefix = "rd_l07b" if is_null else "rd_l07a"
    n_ctx, n_q = 600, 200
    # FROZEN thresholds shared identically across reference, EVERY context draw, and EVERY query draw!
    frozen_thresholds = {
        "mucosal_gi_toxicity": 0.10,
        "endocrine_thyroid": 0.25,
        "dna_repair_biomarker": 0.00,
        "infection_neutropenia": 0.15,
    }
    cnames = tuple(frozen_thresholds.keys())
    _, ref_st = _sample_lexicon_d_fixed_law(20_000, np.random.default_rng(61007), frozen_thresholds, render_notes=False)
    F_ref = np.column_stack([ref_st[c] for c in cnames])
    f_mean = F_ref.mean(axis=0)
    f_sd = np.maximum(F_ref.std(axis=0), 1e-6)

    def _eval(st: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        Z = (np.column_stack([st[c] for c in cnames]) - f_mean) / f_sd
        e = np.clip(expit(-0.10 + 0.65 * Z[:, 0] + 0.55 * Z[:, 3] - 0.35 * Z[:, 1]), 0.08, 0.92)
        eta_b = -0.35 + 0.60 * Z[:, 0] + 0.50 * Z[:, 1] + 0.55 * Z[:, 3]
        if is_null:
            mu0 = expit(eta_b)
            mu1 = mu0.copy()
        else:
            tau_eta = 0.20 + 0.65 * Z[:, 2] - 0.35 * Z[:, 0]
            mu0 = expit(eta_b - 0.5 * tau_eta)
            mu1 = expit(eta_b + 0.5 * tau_eta)
        return {
            "prop": e, "mu0": mu0, "mu1": mu1, "cate": mu1 - mu0,
            "sigma0_sq": mu0 * (1.0 - mu0), "sigma1_sq": mu1 * (1.0 - mu1),
        }

    ev_ref = _eval(ref_st)
    eif = exact_eif_ate_bounds(ev_ref["mu0"], ev_ref["mu1"], ev_ref["prop"], ev_ref["sigma0_sq"], ev_ref["sigma1_sq"], n_ctx)

    def _sampler(draw_idx: int) -> tuple[FactualStudy, OracleTruth]:
        r = np.random.default_rng([610072 if is_null else 610071, draw_idx])
        h_ctx, st_c = _sample_lexicon_d_fixed_law(n_ctx, r, frozen_thresholds, render_notes=True)
        h_q, st_q = _sample_lexicon_d_fixed_law(n_q, r, frozen_thresholds, render_notes=True)
        ev_c, ev_q = _eval(st_c), _eval(st_q)
        A_ctx = (r.random(n_ctx) < ev_c["prop"]).astype(np.int8)
        Y_ctx = (r.random(n_ctx) < np.where(A_ctx == 1, ev_c["mu1"], ev_c["mu0"])).astype(np.float64)
        sid = f"{prefix}_d{draw_idx:03d}"
        study = FactualStudy(
            study_id=sid,
            outcome_type="binary",
            modality="longitudinal_text_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q,
            histories_ctx=h_ctx,
            histories_q=h_q,
        )
        truth = OracleTruth(
            study_id=sid,
            tier="repeated_draw_eval",
            regime=law_id,
            outcome_type="binary",
            modality="longitudinal_text_only",
            n_ctx=n_ctx,
            n_q=n_q,
            mu0_q=ev_q["mu0"].copy(),
            mu1_q=ev_q["mu1"].copy(),
            cate_q=ev_q["cate"].copy(),
            prop_q=ev_q["prop"].copy(),
            sigma0_sq_q=ev_q["sigma0_sq"].copy(),
            sigma1_sq_q=ev_q["sigma1_sq"].copy(),
            ate_pop=eif["ate_pop"],
            ate_query=float(np.mean(ev_q["cate"])),
            eif_var_pop=eif["eif_var_pop"],
            eif_se_n=eif["eif_se_n"],
            kappa_ess=eif["kappa_ess"],
            ess_n=eif["ess_n"],
            outcome_scale=1.0,
            is_null_cate=is_null,
            is_exact_zero_effect=is_null,
            metadata={"frozen_thresholds": dict(frozen_thresholds)},
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix=prefix,
        description=f"Fixed-law pure Lexicon D notes-only binary {'null' if is_null else 'heterogeneous'} (ZERO labs/vitals/PROs, frozen thresholds)",
        identification_stratum="identifiable",
        outcome_type="binary",
        modality="longitudinal_text_only",
        n_ctx=n_ctx,
        n_q=n_q,
        default_reps=15,
        is_null_cate=is_null,
        is_exact_zero_effect=is_null,
        target_population="Fixed-threshold Lexicon D binary-concept population",
        adjustment_assumption="All 4 clinical concepts cleanly documented in pre-index notes",
        censoring_assumption="None (uncensored binary)",
        sampler=_sampler,
    )


def _build_identifiable_vis_mar_law(outcome_type: Literal["binary", "continuous"]) -> RepeatedDrawLaw:
    """Laws 8a / 8b: Strictly IDENTIFIABLE visible-chart MAR (A assigned ONLY from exposed chart!)."""
    law_id = f"law08_{'bin' if outcome_type == 'binary' else 'cont'}_vis_mar_het"
    prefix = "rd_l08a" if outcome_type == "binary" else "rd_l08b"
    n_ctx, n_q, p = 700, 250, 12
    # 3 blocks of 4 correlated Gaussians (rho=0.75); column 0 of each block is always observed (anchor),
    # columns 1..3 have MAR missingness (~25% overall) driven ONLY by their block's observed anchor.
    # CRITICAL IDENTIFIABILITY FIX (Astra §4.1):
    # Treatment A is assigned STRICTLY from the EXPOSED chart (X_obs imputed via exact conditional mean
    # E[X_full | X_obs] + missingness indicators M), so A _|_ (Y(0), Y(1)) | (X_obs, M) holds EXACTLY!
    blocks = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    rho = 0.75
    S_blk = np.full((4, 4), rho, dtype=np.float64)
    np.fill_diagonal(S_blk, 1.0)
    L_blk = np.linalg.cholesky(S_blk)

    # Exact closed-form conditional Gaussian mean E[X_full | X_obs] & cov per block pattern
    pat_cache: dict[tuple[bool, ...], tuple[list[int], list[int], np.ndarray, np.ndarray]] = {}
    for mask_bits in range(1, 16):
        pat = tuple(bool((mask_bits >> j) & 1) for j in range(4))
        if not pat[0]:
            continue
        o_loc = [j for j, ok in enumerate(pat) if ok]
        m_loc = [j for j, ok in enumerate(pat) if not ok]
        if not m_loc:
            pat_cache[pat] = (o_loc, [], np.zeros((0, len(o_loc))), np.zeros((0, 0)))
        else:
            S_oo = S_blk[np.ix_(o_loc, o_loc)]
            S_mo = S_blk[np.ix_(m_loc, o_loc)]
            S_mm = S_blk[np.ix_(m_loc, m_loc)]
            W = S_mo @ np.linalg.inv(S_oo)
            S_c = 0.5 * ((S_mm - W @ S_mo.T) + (S_mm - W @ S_mo.T).T)
            S_c[np.diag_indices_from(S_c)] += 1e-10
            pat_cache[pat] = (o_loc, m_loc, W, np.linalg.cholesky(S_c))

    # Calibrate MAR intercept ONCE for 25% overall missingness (33.3% on the 9 non-anchors)
    zg = np.linspace(-5.0, 5.0, 401)
    wg = np.exp(-0.5 * zg * zg)
    wg /= np.sum(wg)
    a0_mar = solve_intercept_for_mean(lambda a: float(np.sum(wg * expit(a + 0.85 * zg))), 1.0 / 3.0)

    def _draw_x_mar(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        Z = rng.standard_normal((n, p))
        X_full = np.empty((n, p), dtype=np.float64)
        for b in blocks:
            X_full[:, b] = Z[:, b] @ L_blk.T
        X_obs = X_full.copy()
        U = rng.random((n, p))
        for b in blocks:
            pm = expit(a0_mar + 0.85 * X_full[:, b[0]])
            for j in b[1:]:
                X_obs[U[:, j] < pm, j] = np.nan
        return X_full, X_obs

    def _exact_vis_chart_oracles(
        X_obs: np.ndarray,
        *,
        n_mc: int = 32,
        seed_vis: int = 12345,
        prop_only: bool = False,
    ) -> dict[str, np.ndarray]:
        n = len(X_obs)
        X_cond_mean = X_obs.copy()
        do_bin_mc = (outcome_type == "binary") and (not prop_only)
        half = n_mc // 2
        m_tot = 2 * half
        samples = np.broadcast_to(X_obs[None, :, :], (m_tot, n, p)).copy() if do_bin_mc else None
        for b_idx, b in enumerate(blocks):
            b_arr = np.asarray(b, dtype=np.int64)
            Xb = X_obs[:, b_arr]
            om = np.isfinite(Xb)
            for i in range(n):
                pat = tuple(bool(v) for v in om[i])
                o_loc, m_loc, W, L_c = pat_cache[pat]
                if not m_loc:
                    continue
                mu_c = Xb[i, o_loc] @ W.T
                for idx_m, loc_m in enumerate(m_loc):
                    X_cond_mean[i, b_arr[loc_m]] = mu_c[idx_m]
                if do_bin_mc and samples is not None:
                    zh = np.random.default_rng([seed_vis, b_idx, i]).standard_normal((half, len(m_loc)))
                    za = np.concatenate([zh, -zh], axis=0)
                    dr = mu_c[None, :] + za @ L_c.T
                    for idx_m, loc_m in enumerate(m_loc):
                        samples[:, i, b_arr[loc_m]] = dr[:, idx_m]

        # Propensity depends STRICTLY on exposed visible chart (X_cond_mean + missingness count) -> IDENTIFIABLE!
        miss_cnt = np.mean(~np.isfinite(X_obs), axis=1)
        e_vis = np.clip(
            expit(-0.15 + 0.65 * X_cond_mean[:, 0] - 0.55 * X_cond_mean[:, 4] + 0.45 * X_cond_mean[:, 5] + 0.50 * (miss_cnt - 0.25)),
            0.08,
            0.92,
        )
        if prop_only:
            return {"prop": e_vis}
        if outcome_type == "continuous":
            # Linear-in-X continuous outcomes -> E[Y(a) | X_obs] is EXACT closed-form linear in X_cond_mean!
            b_hat = 0.85 * X_cond_mean[:, 0] + 0.65 * X_cond_mean[:, 5] - 0.50 * X_cond_mean[:, 8]
            t_hat = 0.45 + 0.65 * X_cond_mean[:, 1] - 0.50 * X_cond_mean[:, 9]
            mu0_v = b_hat - 0.5 * t_hat
            mu1_v = b_hat + 0.5 * t_hat
            # Exact conditional variance from Law of Total Variance (Var(Y|X_full)=1 + Var(E[Y|X_full]|X_obs))
            # Approximated accurately via analytic residual variance across missing coords
            w0_vec = np.zeros(p)
            w0_vec[0], w0_vec[5], w0_vec[8], w0_vec[1], w0_vec[9] = 0.85, 0.65, -0.50, -0.325, 0.25
            w1_vec = np.zeros(p)
            w1_vec[0], w1_vec[5], w1_vec[8], w1_vec[1], w1_vec[9] = 0.85, 0.65, -0.50, +0.325, -0.25
            s0_v = np.ones(n, dtype=np.float64)
            s1_v = np.ones(n, dtype=np.float64)
            for b in blocks:
                b_arr = np.asarray(b, dtype=np.int64)
                Xb = X_obs[:, b_arr]
                om = np.isfinite(Xb)
                for i in range(n):
                    pat = tuple(bool(v) for v in om[i])
                    _, m_loc, _, L_c = pat_cache[pat]
                    if not m_loc:
                        continue
                    S_c = L_c @ L_c.T
                    c0 = w0_vec[b_arr[m_loc]]
                    c1 = w1_vec[b_arr[m_loc]]
                    s0_v[i] += float(c0 @ S_c @ c0)
                    s1_v[i] += float(c1 @ S_c @ c1)
            return {
                "prop": e_vis, "mu0": mu0_v, "mu1": mu1_v, "cate": mu1_v - mu0_v,
                "sigma0_sq": s0_v, "sigma1_sq": s1_v,
            }

        flat = samples.reshape(m_tot * n, p)
        eta_b = -0.25 + 0.80 * flat[:, 0] + 0.65 * flat[:, 5] - 0.45 * flat[:, 8]
        eta_t = 0.20 + 0.60 * flat[:, 1] - 0.45 * flat[:, 9]
        m0_f = expit(eta_b - 0.5 * eta_t).reshape(m_tot, n)
        m1_f = expit(eta_b + 0.5 * eta_t).reshape(m_tot, n)
        mu0_v = np.mean(m0_f, axis=0)
        mu1_v = np.mean(m1_f, axis=0)
        return {
            "prop": e_vis, "mu0": mu0_v, "mu1": mu1_v, "cate": mu1_v - mu0_v,
            "sigma0_sq": np.clip(mu0_v * (1.0 - mu0_v), 1e-6, 0.25),
            "sigma1_sq": np.clip(mu1_v * (1.0 - mu1_v), 1e-6, 0.25),
        }

    # Reference population (frozen ONCE)
    X_ref_f, X_ref_obs = _draw_x_mar(6_000, np.random.default_rng(61008 if outcome_type == "binary" else 61009))
    ev_ref = _exact_vis_chart_oracles(X_ref_obs, n_mc=24, seed_vis=610081)
    eif = exact_eif_ate_bounds(ev_ref["mu0"], ev_ref["mu1"], ev_ref["prop"], ev_ref["sigma0_sq"], ev_ref["sigma1_sq"], n_ctx)
    y_scale = 1.0 if outcome_type == "binary" else float(math.sqrt(float(np.var(0.5 * (ev_ref["mu0"] + ev_ref["mu1"])) + np.mean(0.5 * (ev_ref["sigma0_sq"] + ev_ref["sigma1_sq"])))))

    def _sampler(draw_idx: int) -> tuple[FactualStudy, OracleTruth]:
        r = np.random.default_rng([610080 if outcome_type == "binary" else 610090, draw_idx])
        X_ctx_f, X_ctx_obs = _draw_x_mar(n_ctx, r)
        X_q_f, X_q_obs = _draw_x_mar(n_q, r)
        ev_c = _exact_vis_chart_oracles(X_ctx_obs, prop_only=True)
        ev_q = _exact_vis_chart_oracles(X_q_obs, n_mc=64, seed_vis=8000 + draw_idx)
        # Treatment assigned strictly from visible chart e_vis -> ZERO identification gap!
        A_ctx = (r.random(n_ctx) < ev_c["prop"]).astype(np.int8)
        if outcome_type == "continuous":
            b_c = 0.85 * X_ctx_f[:, 0] + 0.65 * X_ctx_f[:, 5] - 0.50 * X_ctx_f[:, 8]
            t_c = 0.45 + 0.65 * X_ctx_f[:, 1] - 0.50 * X_ctx_f[:, 9]
            Y_ctx = (b_c + (A_ctx - 0.5) * t_c + r.standard_normal(n_ctx)).astype(np.float64)
        else:
            eb_c = -0.25 + 0.80 * X_ctx_f[:, 0] + 0.65 * X_ctx_f[:, 5] - 0.45 * X_ctx_f[:, 8]
            et_c = 0.20 + 0.60 * X_ctx_f[:, 1] - 0.45 * X_ctx_f[:, 9]
            Y_ctx = (r.random(n_ctx) < expit(eb_c + (A_ctx - 0.5) * et_c)).astype(np.float64)
        sid = f"{prefix}_d{draw_idx:03d}"
        study = FactualStudy(
            study_id=sid,
            outcome_type=outcome_type,
            modality="tabular_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q,
            X_manual_ctx=X_ctx_obs,
            X_manual_q=X_q_obs,
            manual_feature_names=tuple(f"v_{j:02d}" for j in range(p)),
        )
        truth = OracleTruth(
            study_id=sid,
            tier="repeated_draw_eval",
            regime=law_id,
            outcome_type=outcome_type,
            modality="tabular_only",
            n_ctx=n_ctx,
            n_q=n_q,
            mu0_q=ev_q["mu0"].copy(),
            mu1_q=ev_q["mu1"].copy(),
            cate_q=ev_q["cate"].copy(),
            prop_q=ev_q["prop"].copy(),
            sigma0_sq_q=ev_q["sigma0_sq"].copy(),
            sigma1_sq_q=ev_q["sigma1_sq"].copy(),
            ate_pop=eif["ate_pop"],
            ate_query=float(np.mean(ev_q["cate"])),
            eif_var_pop=eif["eif_var_pop"],
            eif_se_n=eif["eif_se_n"],
            kappa_ess=eif["kappa_ess"],
            ess_n=eif["ess_n"],
            outcome_scale=y_scale,
            active_manual_cols=(0, 1, 4, 5, 8, 9),
            metadata={"identifiable_visible_chart_mar": True, "mar_miss_rate": 0.25},
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix=prefix,
        description=f"Strictly identifiable visible-chart MAR {outcome_type} het (25% MAR, A assigned strictly from exposed chart)",
        identification_stratum="identifiable",
        outcome_type=outcome_type,
        modality="tabular_only",
        n_ctx=n_ctx,
        n_q=n_q,
        default_reps=20,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Correlated block-Gaussian MAR visible-chart population",
        adjustment_assumption="EXACT visible-chart exchangeability A _|_ Y(a) | (X_obs, M)",
        censoring_assumption=f"None (uncensored {outcome_type})",
        sampler=_sampler,
    )


def _build_partial_id_collider_stress_law() -> RepeatedDrawLaw:
    """Law 9: Quarantined partial-ID / M-bias visit-cadence collider binary null stress stratum."""
    n_ctx, n_q = 600, 200
    frozen_thresholds = {
        "mucosal_gi_toxicity": 0.10,
        "endocrine_thyroid": 0.20,
        "dna_repair_biomarker": 0.05,
        "infection_neutropenia": 0.15,
    }
    cnames = tuple(frozen_thresholds.keys())
    r_ref = np.random.default_rng(61010)
    _, ref_st = _sample_lexicon_d_fixed_law(20_000, r_ref, frozen_thresholds, render_notes=False)
    u_sev_ref = r_ref.standard_normal(20_000)
    u_acc_ref = r_ref.standard_normal(20_000)
    F_ref = np.column_stack([ref_st[c] for c in cnames])
    f_mean, f_sd = F_ref.mean(axis=0), np.maximum(F_ref.std(axis=0), 1e-6)

    def _eval(st: Mapping[str, np.ndarray], u_sev: np.ndarray, u_acc: np.ndarray) -> dict[str, np.ndarray]:
        Z = (np.column_stack([st[c] for c in cnames]) - f_mean) / f_sd
        e = np.clip(expit(-0.10 + 0.60 * Z[:, 0] + 0.50 * Z[:, 3] + 0.70 * u_sev), 0.05, 0.95)
        mu0 = expit(-0.30 + 0.60 * Z[:, 0] + 0.55 * Z[:, 3] + 0.70 * u_acc)
        return {
            "prop": e, "mu0": mu0, "mu1": mu0.copy(), "cate": np.zeros(len(mu0)),
            "sigma0_sq": mu0 * (1.0 - mu0), "sigma1_sq": mu0 * (1.0 - mu0),
        }

    ev_ref = _eval(ref_st, u_sev_ref, u_acc_ref)
    eif = exact_eif_ate_bounds(ev_ref["mu0"], ev_ref["mu1"], ev_ref["prop"], ev_ref["sigma0_sq"], ev_ref["sigma1_sq"], n_ctx)

    def _sampler(draw_idx: int) -> tuple[FactualStudy, OracleTruth]:
        r = np.random.default_rng([610100, draw_idx])
        u_sev_c, u_acc_c = r.standard_normal(n_ctx), r.standard_normal(n_ctx)
        u_sev_q, u_acc_q = r.standard_normal(n_q), r.standard_normal(n_q)
        b_c = np.clip(np.round(3.0 * expit(0.9 * u_sev_c + 0.9 * u_acc_c + 0.4 * r.standard_normal(n_ctx))).astype(np.int64), 0, 5)
        b_q = np.clip(np.round(3.0 * expit(0.9 * u_sev_q + 0.9 * u_acc_q + 0.4 * r.standard_normal(n_q))).astype(np.int64), 0, 5)
        h_ctx, st_c = _sample_lexicon_d_fixed_law(n_ctx, r, frozen_thresholds, render_notes=True, extra_burst_counts=b_c)
        h_q, st_q = _sample_lexicon_d_fixed_law(n_q, r, frozen_thresholds, render_notes=True, extra_burst_counts=b_q)
        ev_c, ev_q = _eval(st_c, u_sev_c, u_acc_c), _eval(st_q, u_sev_q, u_acc_q)
        A_ctx = (r.random(n_ctx) < ev_c["prop"]).astype(np.int8)
        Y_ctx = (r.random(n_ctx) < ev_c["mu0"]).astype(np.float64)
        sid = f"rd_l09_d{draw_idx:03d}"
        study = FactualStudy(
            study_id=sid,
            outcome_type="binary",
            modality="longitudinal_text_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q,
            histories_ctx=h_ctx,
            histories_q=h_q,
        )
        truth = OracleTruth(
            study_id=sid,
            tier="repeated_draw_eval",
            regime="law09_partial_id_collider",
            outcome_type="binary",
            modality="longitudinal_text_only",
            n_ctx=n_ctx,
            n_q=n_q,
            mu0_q=ev_q["mu0"].copy(),
            mu1_q=ev_q["mu1"].copy(),
            cate_q=ev_q["cate"].copy(),
            prop_q=ev_q["prop"].copy(),
            sigma0_sq_q=ev_q["sigma0_sq"].copy(),
            sigma1_sq_q=ev_q["sigma1_sq"].copy(),
            ate_pop=0.0,
            ate_query=0.0,
            eif_var_pop=eif["eif_var_pop"],
            eif_se_n=eif["eif_se_n"],
            kappa_ess=eif["kappa_ess"],
            ess_n=eif["ess_n"],
            outcome_scale=1.0,
            is_null_cate=True,
            is_exact_zero_effect=True,
            metadata={"m_bias_collider_stress": True},
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id="law09_partial_id_collider",
        concealed_prefix="rd_l09",
        description="Quarantined M-bias visit-cadence collider stress stratum (Lexicon D, unmeasured U_sev/U_acc -> Burst)",
        identification_stratum="partial_id_stress",
        outcome_type="binary",
        modality="longitudinal_text_only",
        n_ctx=n_ctx,
        n_q=n_q,
        default_reps=15,
        is_null_cate=True,
        is_exact_zero_effect=True,
        target_population="Fixed-threshold Lexicon D population with unmeasured severity/access",
        adjustment_assumption="PARTIAL-ID STRESS: conditioning on burst/cadence opens M-bias collider path",
        censoring_assumption="None (uncensored binary)",
        sampler=_sampler,
    )


def get_repeated_draw_laws() -> list[RepeatedDrawLaw]:
    """Return all 11 fixed laws covering the 9 Astra §6 validation mechanisms."""
    return [
        _build_astra_neg_control_law("law01_randomized_null", "rd_l01", "randomized", default_reps=30, base_seed=61001),
        _build_astra_neg_control_law("law02_linear_conf_null", "rd_l02", "main", default_reps=30, base_seed=61002),
        _build_astra_neg_control_law("law03_threeway_sign_null", "rd_l03", "interaction", default_reps=20, base_seed=61003),
        _build_rare_event_binary_law(),
        _build_asym_skew_cont_null_law(),
        _build_nonph_diff_censor_rmst_law(),
        _build_notes_only_fixed_law(is_null=False),
        _build_notes_only_fixed_law(is_null=True),
        _build_identifiable_vis_mar_law("binary"),
        _build_identifiable_vis_mar_law("continuous"),
        _build_partial_id_collider_stress_law(),
    ]


# ---------------------------------------------------------------------------
# Repeated-Draw Runner & Frequentist Uncertainty Aggregation
# ---------------------------------------------------------------------------

def summarize_repeated_law(rows: Sequence[Mapping[str, Any]], law: RepeatedDrawLaw) -> dict[str, Any]:
    """Compute within-law repeated-draw frequentist metrics, Clopper-Pearson CIs, and failure/abstention rates."""
    R_total = len(rows)
    if R_total == 0:
        return {}
    failed_rows = [r for r in rows if bool(r.get("failed", False))]
    abstained_rows = [
        r for r in rows if (not bool(r.get("failed", False))) and bool(r.get("abstained", False))
    ]
    valid_rows = [
        r for r in rows if (not bool(r.get("failed", False))) and (not bool(r.get("abstained", False)))
    ]
    n_failed = len(failed_rows)
    n_abstained = len(abstained_rows)
    R = len(valid_rows)
    abstention_rate = float(n_abstained / R_total)
    failure_rate = float(n_failed / R_total)
    if R == 0:
        return {
            "law_id": law.law_id,
            "identification_stratum": law.identification_stratum,
            "outcome_type": law.outcome_type,
            "modality": law.modality,
            "is_null_cate": law.is_null_cate,
            "n_draws_total": R_total,
            "n_draws": 0,
            "n_scored": 0,
            "n_abstained": n_abstained,
            "n_failed": n_failed,
            "abstention_rate": abstention_rate,
            "failure_rate": failure_rate,
            "ate_cov95_pop": float("nan"),
            "cov95_pop_ate": float("nan"),
            "cov95_ci_low": float("nan"),
            "cov95_ci_high": float("nan"),
            "ate_cov95_pop_mc_se": float("nan"),
            "ate_cov95_query": float("nan"),
            "descriptive_query_ate_hit": float("nan"),
        }

    rows = valid_rows
    errs = np.array([r["ate_bias_pop"] for r in rows], dtype=np.float64)
    scale = float(rows[0]["outcome_scale"])
    covs = np.array([r["ate_ci_covered_pop"] for r in rows], dtype=np.float64)
    cov_q = np.array([r["ate_ci_covered_query"] for r in rows], dtype=np.float64)
    rep_ses = np.array([r["ate_se_reported"] for r in rows], dtype=np.float64)
    has_raw_key = any("ate_se_raw" in r for r in rows)
    raw_ses_list = [
        float(r["ate_se_raw"]) if "ate_se_raw" in r else float(r["ate_se_reported"])
        for r in rows
    ]
    raw_ses_fin = np.array([x for x in raw_ses_list if np.isfinite(x)], dtype=np.float64)
    raw_se_mean = (
        float(np.mean(raw_ses_fin))
        if raw_ses_fin.size
        else (float("nan") if has_raw_key else float(np.mean(rep_ses)))
    )
    t_crits_fin = np.array(
        [float(r.get("ate_t_crit", 1.959963984540054)) for r in rows if np.isfinite(float(r.get("ate_t_crit", 1.959963984540054)))],
        dtype=np.float64,
    )
    t_crit_mean = float(np.mean(t_crits_fin)) if t_crits_fin.size else float("nan")
    widths = np.array([r["ate_ci_width"] for r in rows], dtype=np.float64)
    eif_se = float(rows[0]["ate_eif_se"])

    mean_bias = float(np.mean(errs))
    emp_sd = float(np.std(errs, ddof=1)) if R >= 2 else float("nan")
    bias_mc_se = float(emp_sd / math.sqrt(R)) if R >= 2 else float("nan")
    rmse = float(np.sqrt(np.mean(errs**2)))
    k_cov = int(round(float(np.sum(covs))))
    cov_rate = float(k_cov / R)
    cov_mc_se = float(math.sqrt(max(cov_rate * (1.0 - cov_rate), 0.0) / R))
    cov_ci_low, cov_ci_high = clopper_pearson_ci(k_cov, R)
    desc_query_hit = float(np.mean(cov_q))

    pred_sds = np.array([r["pred_cate_sd"] for r in rows], dtype=np.float64)
    nonflat_cate_rate = float(np.mean(pred_sds > 1e-6 * scale))
    pehes = np.array([r["pehe"] for r in rows], dtype=np.float64)
    flat_pehes = np.array([r.get("flat_est_ate_pehe", r["pehe"]) for r in rows], dtype=np.float64)
    gains = flat_pehes - pehes
    gain_tol = 1e-10 * scale

    out: dict[str, Any] = {
        "law_id": law.law_id,
        "identification_stratum": law.identification_stratum,
        "outcome_type": law.outcome_type,
        "modality": law.modality,
        "is_null_cate": law.is_null_cate,
        "n_draws_total": R_total,
        "n_draws": R,
        "n_scored": R,
        "n_abstained": n_abstained,
        "n_failed": n_failed,
        "abstention_rate": abstention_rate,
        "failure_rate": failure_rate,
        "outcome_scale": scale,
        "ate_eif_se": eif_se,
        "ate_bias_mean": mean_bias,
        "ate_bias_mc_se": bias_mc_se,
        "ate_emp_sd": emp_sd,
        "ate_rmse": rmse,
        "ate_rmse_over_eif_se": float(rmse / eif_se) if eif_se > 1e-12 else float("nan"),
        "ate_raw_se_mean": raw_se_mean,
        "ate_rep_se_mean": float(np.mean(rep_ses)),
        "ate_t_crit_mean": t_crit_mean,
        "ate_raw_se_over_emp_sd": (
            float(raw_se_mean / emp_sd)
            if (np.isfinite(raw_se_mean) and np.isfinite(emp_sd) and emp_sd > 1e-12)
            else float("nan")
        ),
        "ate_ci_width_mean": float(np.mean(widths)),
        "ate_cov95_pop": cov_rate,
        "cov95_pop_ate": cov_rate,
        "cov95_ci_low": cov_ci_low,
        "cov95_ci_high": cov_ci_high,
        "ate_cov95_pop_mc_se": cov_mc_se,
        "ate_cov95_query": desc_query_hit,
        "descriptive_query_ate_hit": desc_query_hit,
        "gate_open_rate": nonflat_cate_rate,
        "nonflat_cate_rate": nonflat_cate_rate,
        "pehe_mean": float(np.mean(pehes)),
        "flat_est_ate_pehe_mean": float(np.mean(flat_pehes)),
        "pehe_gain_vs_flat_mean": float(np.mean(gains)),
        "n_beats_flat": int(np.sum(gains > gain_tol)),
        "n_ties_flat": int(np.sum(np.abs(gains) <= gain_tol)),
        "n_worse_flat": int(np.sum(gains < -gain_tol)),
        "cate_skill_vs_flat_est_ate_mean": float(
            np.mean([r["cate_skill_vs_flat_est_ate"] for r in rows if np.isfinite(r.get("cate_skill_vs_flat_est_ate", float("nan")))])
        )
        if any(np.isfinite(r.get("cate_skill_vs_flat_est_ate", float("nan"))) for r in rows)
        else float("nan"),
        "arm0_ece_mean": float(np.mean([r["arm0_ece_adaptive"] for r in rows])),
        "arm1_ece_mean": float(np.mean([r["arm1_ece_adaptive"] for r in rows])),
        "arm0_ece_norm_mean": float(np.mean([r.get("arm0_ece_norm", r["arm0_ece_adaptive"] / scale) for r in rows])),
        "arm1_ece_norm_mean": float(np.mean([r.get("arm1_ece_norm", r["arm1_ece_adaptive"] / scale) for r in rows])),
        "coherence_max": float(max(r["coherence_arm_cate_max_err"] for r in rows)),
    }
    alpha_vals = [
        float(r["selected_alpha"])
        for r in rows
        if "selected_alpha" in r and r["selected_alpha"] is not None and np.isfinite(float(r["selected_alpha"]))
    ]
    if alpha_vals:
        out["alpha_open_rate"] = float(np.mean([a > 1e-12 for a in alpha_vals]))
    if any("tmle_boundary_hit" in r for r in rows):
        out["tmle_boundary_hit_rate"] = float(np.mean([bool(r.get("tmle_boundary_hit", False)) for r in rows]))
    if any("rmst_g_floor_rate" in r for r in rows):
        vals = [float(r["rmst_g_floor_rate"]) for r in rows if "rmst_g_floor_rate" in r and np.isfinite(r["rmst_g_floor_rate"])]
        out["rmst_g_floor_rate_mean"] = float(np.mean(vals)) if vals else float("nan")
    if any("neural_text_active" in r for r in rows):
        out["neural_text_active_rate"] = float(np.mean([bool(r.get("neural_text_active", False)) for r in rows]))
    if law.is_null_cate:
        out["null_false_het_sd_rms"] = float(np.sqrt(np.mean(pred_sds**2)))
        out["null_false_het_sd_norm_rms"] = float(np.sqrt(np.mean((pred_sds / scale) ** 2)))
    else:
        hs = [r["het_skill"] for r in rows if np.isfinite(r["het_skill"])]
        r2s = [r["cate_r2"] for r in rows if np.isfinite(r["cate_r2"])]
        sps = [r["spearman"] for r in rows if np.isfinite(r["spearman"])]
        qis = [r["qini_ratio"] for r in rows if np.isfinite(r["qini_ratio"])]
        out["het_skill_mean"] = float(np.mean(hs)) if hs else float("nan")
        out["cate_r2_mean"] = float(np.mean(r2s)) if r2s else float("nan")
        out["spearman_mean"] = float(np.mean(sps)) if sps else float("nan")
        out["qini_ratio_mean"] = float(np.mean(qis)) if qis else float("nan")
    if law.outcome_type == "binary":
        out["binary_excess_brier_mean"] = float(np.mean([r["arm_excess_brier_mean"] for r in rows]))
        au = [r["arm_auroc_ratio_mean"] for r in rows if np.isfinite(r["arm_auroc_ratio_mean"])]
        out["binary_auroc_ratio_mean"] = float(np.mean(au)) if au else float("nan")
    else:
        r2a = [r["arm_r2_ratio_mean"] for r in rows if np.isfinite(r["arm_r2_ratio_mean"])]
        out["arm_r2_ratio_mean"] = float(np.mean(r2a)) if r2a else float("nan")
    return out


def run_repeated_draw_comparison(
    estimators: Sequence[CausalEstimator],
    *,
    laws: Sequence[RepeatedDrawLaw] | None = None,
    reps_override: int | Mapping[str, int] | None = None,
    seed: int = 0,
    catch_failures: bool = False,
) -> dict[str, Any]:
    """Run all estimators on IDENTICAL repeated draws per fixed law, stratified by identification."""
    t0 = time.perf_counter()
    use_laws = list(get_repeated_draw_laws() if laws is None else laws)

    per_law_summary: dict[str, dict[str, dict[str, Any]]] = {}
    per_law_draws: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for law in use_laws:
        if isinstance(reps_override, Mapping):
            R = int(reps_override.get(law.law_id, law.default_reps))
        elif isinstance(reps_override, int):
            R = int(reps_override)
        else:
            R = law.default_reps

        # Pre-draw R identical (study, truth) pairs ONCE so every estimator sees identical draws!
        draws = [(d_idx, *law.sample_draw(d_idx)) for d_idx in range(R)]
        per_law_summary[law.law_id] = {}
        per_law_draws[law.law_id] = {}

        for est in estimators:
            rows: list[dict[str, Any]] = []
            for d_idx, study, truth in draws:
                study.validate()
                digest = study.input_digest()
                ts = time.perf_counter()
                try:
                    pred: CausalPrediction = est.fit_predict(study, seed=seed)
                    dt = time.perf_counter() - ts
                    row = score_prediction(pred, truth, method_name=est.name)
                except Exception as exc:
                    if not catch_failures:
                        raise
                    dt = time.perf_counter() - ts
                    rows.append(
                        {
                            "method": est.name,
                            "law_id": law.law_id,
                            "draw_idx": int(d_idx),
                            "study_id": study.study_id,
                            "input_digest": digest,
                            "outcome_scale": float(truth.outcome_scale),
                            "failed": True,
                            "abstained": False,
                            "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                            "runtime_sec": float(dt),
                        }
                    )
                    continue
                row["law_id"] = law.law_id
                row["draw_idx"] = int(d_idx)
                row["input_digest"] = digest
                row["runtime_sec"] = float(dt)
                if isinstance(pred.extra, Mapping):
                    for k in (
                        "abstained",
                        "selected_alpha",
                        "tmle_boundary_hit",
                        "tmle_score_residual",
                        "rmst_g_floor_rate",
                        "neural_text_active",
                        "neural_fallback_reason",
                    ):
                        if k in pred.extra:
                            row[k] = pred.extra[k]
                rows.append(row)
            per_law_draws[law.law_id][est.name] = rows
            per_law_summary[law.law_id][est.name] = summarize_repeated_law(rows, law)

    # Strict stratification by identification_stratum
    strata: dict[str, list[str]] = {"identifiable": [], "partial_id_stress": []}
    for law in use_laws:
        strata[law.identification_stratum].append(law.law_id)

    return {
        "schema_version": "repeated_draw_eval_v1",
        "seed": seed,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
        "methods": [e.name for e in estimators],
        "strata": strata,
        "laws_meta": {
            law.law_id: {
                "concealed_prefix": law.concealed_prefix,
                "description": law.description,
                "identification_stratum": law.identification_stratum,
                "outcome_type": law.outcome_type,
                "modality": law.modality,
                "n_ctx": law.n_ctx,
                "n_q": law.n_q,
                "is_null_cate": law.is_null_cate,
                "target_population": law.target_population,
                "adjustment_assumption": law.adjustment_assumption,
                "censoring_assumption": law.censoring_assumption,
            }
            for law in use_laws
        },
        "summary_by_law": per_law_summary,
        "per_draw_rows": per_law_draws,
    }


def _row_pair_key(law_id: str, row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Canonical inner-join pairing key for a per-draw evaluation row."""
    has_idx = "draw_idx" in row and row["draw_idx"] is not None
    has_dig = "input_digest" in row and row["input_digest"] is not None
    if has_idx and has_dig:
        return ("idx_digest", str(law_id), int(row["draw_idx"]), str(row["input_digest"]))
    if "study_id" in row and has_dig:
        return ("sid_digest", str(law_id), str(row["study_id"]), str(row["input_digest"]))
    if "study_id" in row:
        return ("sid", str(law_id), str(row["study_id"]))
    raise ValueError(
        f"Cannot strictly pair rows for {law_id!r} without (draw_idx, input_digest) or study_id"
    )


def paired_method_comparison(
    result: Mapping[str, Any],
    method_a: str,
    method_b: str,
) -> dict[str, dict[str, Any]]:
    """Compute paired same-draw differences (method_a - method_b) via strict key inner join.

    Never relies on positional ``zip`` or silent min-length truncation: pairs rows
    strictly on ``(law_id, draw_idx, input_digest)`` (or ``(law_id, study_id, input_digest)``
    / ``(law_id, study_id)`` for legacy rows) and raises on duplicate keys or mismatched
    digests for the same ``draw_idx``. Failed/abstained draws are excluded from conditional
    diffs and counted explicitly.
    """
    out: dict[str, dict[str, Any]] = {}
    per_law = result["per_draw_rows"]
    for law_id, method_map in per_law.items():
        if method_a not in method_map or method_b not in method_map:
            continue
        rows_a = method_map[method_a]
        rows_b = method_map[method_b]

        map_a: dict[tuple[Any, ...], Mapping[str, Any]] = {}
        idx_dig_a: dict[int, str] = {}
        for r in rows_a:
            k = _row_pair_key(law_id, r)
            if k in map_a:
                raise ValueError(f"Duplicate pair key {k} in {method_a} for {law_id}")
            map_a[k] = r
            if "draw_idx" in r and "input_digest" in r and r["draw_idx"] is not None and r["input_digest"] is not None:
                idx_dig_a[int(r["draw_idx"])] = str(r["input_digest"])

        map_b: dict[tuple[Any, ...], Mapping[str, Any]] = {}
        for r in rows_b:
            k = _row_pair_key(law_id, r)
            if k in map_b:
                raise ValueError(f"Duplicate pair key {k} in {method_b} for {law_id}")
            if "draw_idx" in r and "input_digest" in r and r["draw_idx"] is not None and r["input_digest"] is not None:
                d_i = int(r["draw_idx"])
                dig_b = str(r["input_digest"])
                if d_i in idx_dig_a and idx_dig_a[d_i] != dig_b:
                    raise ValueError(
                        f"Input digest mismatch on {law_id} draw_idx={d_i}: "
                        f"{method_a}={idx_dig_a[d_i]} vs {method_b}={dig_b}"
                    )
            map_b[k] = r

        matched_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
        n_paired_total = len(matched_keys)
        n_unmatched_a = len(map_a) - n_paired_total
        n_unmatched_b = len(map_b) - n_paired_total
        if n_paired_total == 0:
            continue

        valid_pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
        n_excl_a = 0
        n_excl_b = 0
        for k in matched_keys:
            ra, rb = map_a[k], map_b[k]
            bad_a = bool(ra.get("failed", False)) or bool(ra.get("abstained", False))
            bad_b = bool(rb.get("failed", False)) or bool(rb.get("abstained", False))
            if bad_a:
                n_excl_a += 1
            if bad_b:
                n_excl_b += 1
            if not bad_a and not bad_b:
                valid_pairs.append((ra, rb))

        R = len(valid_pairs)
        if R == 0:
            out[law_id] = {
                "n_draws": 0,
                "n_paired_total": n_paired_total,
                "n_unmatched_a": n_unmatched_a,
                "n_unmatched_b": n_unmatched_b,
                "n_excluded_abstained_or_failed_a": n_excl_a,
                "n_excluded_abstained_or_failed_b": n_excl_b,
                "pehe_diff_mean": float("nan"),
                "pehe_diff_mc_se": float("nan"),
                "pehe_a_wins": 0,
                "pehe_ties": 0,
                "pehe_b_wins": 0,
                "abs_ate_err_diff_mean": float("nan"),
                "abs_ate_err_diff_mc_se": float("nan"),
                "cov95_diff_mean": float("nan"),
                "cov95_diff_mc_se": float("nan"),
            }
            continue

        scale = float(valid_pairs[0][0]["outcome_scale"])
        pehe_diff = np.array([ra["pehe"] - rb["pehe"] for ra, rb in valid_pairs], dtype=np.float64)
        abs_ate_diff = np.array(
            [abs(ra["ate_bias_pop"]) - abs(rb["ate_bias_pop"]) for ra, rb in valid_pairs],
            dtype=np.float64,
        )
        cov_diff = np.array(
            [float(ra["ate_ci_covered_pop"]) - float(rb["ate_ci_covered_pop"]) for ra, rb in valid_pairs],
            dtype=np.float64,
        )
        tol = 1e-10 * scale
        out[law_id] = {
            "n_draws": R,
            "n_paired_total": n_paired_total,
            "n_unmatched_a": n_unmatched_a,
            "n_unmatched_b": n_unmatched_b,
            "n_excluded_abstained_or_failed_a": n_excl_a,
            "n_excluded_abstained_or_failed_b": n_excl_b,
            "pehe_diff_mean": float(np.mean(pehe_diff)),
            "pehe_diff_mc_se": float(np.std(pehe_diff, ddof=1) / math.sqrt(R)) if R >= 2 else float("nan"),
            "pehe_a_wins": int(np.sum(pehe_diff < -tol)),
            "pehe_ties": int(np.sum(np.abs(pehe_diff) <= tol)),
            "pehe_b_wins": int(np.sum(pehe_diff > tol)),
            "abs_ate_err_diff_mean": float(np.mean(abs_ate_diff)),
            "abs_ate_err_diff_mc_se": float(np.std(abs_ate_diff, ddof=1) / math.sqrt(R)) if R >= 2 else float("nan"),
            "cov95_diff_mean": float(np.mean(cov_diff)),
            "cov95_diff_mc_se": float(np.std(cov_diff, ddof=1) / math.sqrt(R)) if R >= 2 else float("nan"),
        }
    return out
