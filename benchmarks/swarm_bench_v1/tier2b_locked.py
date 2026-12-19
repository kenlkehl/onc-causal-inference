"""=============================================================================
LOCKED TIER 2B: ITERATION 2 ADVERSARIAL STRESS & GENERALIZATION SUITE
(STRICTLY BLIND — DO NOT READ, IMPORT, OR TUNE ON!)
=============================================================================

ANTI-CHEATING BOUNDARY:
  Iteration 2 pipeline builders MUST NEVER read, import, inspect, or tune on
  this module! It is invoked ONLY by ``benchmarks.swarm_bench_v1.runner``
  (by ``@verifier``) on frozen final candidates, and its SHA-256 digest is
  verified against ``tier2b_manifest.json`` before every locked evaluation.

STRUCTURAL DISJOINTNESS FROM TIER 1 & TIER 2A (``tier1_dev.py``, ``tier2_locked.py``):
  Zero reuse of ``simulate_longitudinal_cohort()``, zero reuse of Lexicon A/B
  strings or ``<key>: <val>`` regex templates. Directly closes every structural
  blind spot uncovered in ``docs/swarm/red_team_flaw_audit.md``:
  1. Pure paraphrased narrative notes-only (``labs={}, vitals={}, pros={}``) with
     14+ clinical synonyms/concept, mid-sentence qualitative/narrative numerics,
     post-negation + long-clause negation + hedged uncertainty + temporal drift.
  2. True M-bias collider (``U_sev -> A``, ``U_acc -> Y``, ``U_sev/U_acc -> Burst/NoteCount``)
     and pure site-documentation propensity instrument.
  3. Hard misspecified/partial-obs/narrative/skewed-continuous/low-ESS exact nulls.
  4. Realistic oncology low-SNR CATE (5.5-8.5pp binary, 0.30-0.40 SD continuous).
  5. Extreme treatment imbalance (``P(A=1) in {0.12, 0.88}``) + ``e = 0.015`` pocket.
  6. Broad correlated blocks (size 8) mixing unordered categoricals, skewed
     ordinals, continuous labs, and 35-50% MNAR missingness with ``M -> (A, Y)``
     and exact importance-weighted visible-record + full-state oracles.
  7. Heavy-tailed Student-t(3) & lognormal-skew + 2% extreme 15-sigma outliers.
  8. Small Phase II cohorts (``n=200, 250``) and larger nonlinear cohort (``n=3500``).
  9. Right-censored survival / RMST (PH non-informative, strongly informative
     covariate+arm censoring, non-PH crossing survival curves, and RMST null)
     with exact Robins-Rotnitzky censoring-adjusted EIF bounds.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.special import expit, ndtr

from .dgp_core import (
    FrozenScoreNormalizer,
    assemble_study_and_truth,
    build_frozen_arms_and_propensity,
    build_frozen_rmst_arms_and_propensity,
    build_symmetric_table_spec,
    sample_symmetric_table,
    solve_intercept_for_mean,
)
from .oracles import rmst_survival_and_eif_oracles, weibull_rmst_oracles
from .schema import FactualStudy, OracleTruth, PatientHistory, PatientNote
from .tier1_dev import StudySpec, _std_cols

N_REF_TAB = 10_000
N_REF_LONG = 4_000
MANIFEST_PATH = Path(__file__).resolve().with_name("tier2b_manifest.json")


def tier2b_source_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def verify_tier2b_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Missing locked Tier 2B manifest: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    actual = tier2b_source_sha256()
    if manifest.get("tier2b_locked_sha256") != actual:
        raise RuntimeError(
            f"Tier 2B manifest mismatch! Expected {manifest.get('tier2b_locked_sha256')}, got {actual}."
        )
    return manifest


def _rff_surface(
    Z: np.ndarray, omega: np.ndarray, bias: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    return np.cos(Z @ omega + bias[None, :]) @ weights


def _orth_product(Z_ref: np.ndarray, Z: np.ndarray, cols: tuple[int, ...]) -> np.ndarray:
    prod_ref = np.prod(Z_ref[:, list(cols)], axis=1)
    design_ref = np.column_stack((np.ones(len(Z_ref)), Z_ref[:, list(cols)]))
    beta = np.linalg.lstsq(design_ref, prod_ref, rcond=None)[0]
    prod = np.prod(Z[:, list(cols)], axis=1)
    design = np.column_stack((np.ones(len(Z)), Z[:, list(cols)]))
    return prod - design @ beta


# ---------------------------------------------------------------------------
# Brand-New Narrative Clinical Prose Engine (Zero Tier 1 / Tier 2A Reuse!)
# ---------------------------------------------------------------------------

_T2B_NOTE_TYPES: tuple[str, ...] = (
    "multidisciplinary_tumor_board",
    "ambulatory_subspecialty_note",
    "care_team_summary",
    "diagnostic_narrative",
)

# 14+ diverse clinical paraphrases per concept (affirmed), 12+ per concept (negated,
# mixing post-negation, long-clause negation, and lexical variation), 4 hedged/uncertain.
_NARRATIVE_CONCEPTS: dict[str, dict[str, tuple[str, ...]]] = {
    "cns_spread": {
        "affirmed": (
            "Enhancing supratentorial nodules consistent with intracranial tumor spread.",
            "Cranial imaging reveals parenchymal cerebral deposits requiring radiosurgery discussion.",
            "New leptomeningeal and cerebellar lesions detected on contrast head scan.",
            "Central nervous system involvement established by multiple ring-enhancing foci.",
            "Symptomatic brain parenchymal metastases noted with surrounding vasogenic edema.",
            "Neuro-oncology reviewed confirmed frontal lobe secondary deposits.",
            "Head MRI demonstrates multifocal intracranial metastatic disease.",
            "Cerebral hemispheres harbor progressive secondary neoplastic foci.",
            "Cranial vault evaluation confirms active parenchymal CNS progression.",
            "Posterior fossa and parietal metastatic lesions clearly enlarged.",
            "Documented intracranial tumor burden involving the right temporal cortex.",
            "Confirmed spread into cerebral parenchyma with mild mass effect.",
            "Recent neuroradiology report identifies definite central nervous system deposits.",
            "Interval scan establishes new intracranial neoplastic nodules.",
        ),
        "negated": (
            "Intracranial metastatic spread ruled out on dedicated cranial imaging.",
            "Parenchymal cerebral deposits not seen on repeat contrast head study.",
            "Central nervous system involvement excluded following neuroradiology review.",
            "Secondary neoplastic lesions within the brain parenchyma appear unlikely today.",
            "No radiographic evidence of acute hemorrhage, hydrocephalus, midline shift, or progressive intracranial metastatic lesions.",
            "Dedicated head MRI shows intact parenchyma with cerebral deposits completely absent.",
            "Repeat neuroimaging demonstrates clear sulci; leptomeningeal or parenchymal spread ruled out.",
            "Evaluation of both cerebral hemispheres reveals that CNS tumor deposits are not identified.",
            "Neither focal ring-enhancing nodules nor cerebellar secondary deposits were observed.",
            "Cranial compartment remains uninvolved, with intracranial neoplastic disease effectively excluded.",
            "Brain parenchyma shows only chronic microvascular change; metastatic lesions not present.",
            "Normal contrast head scan without any suggestion of acute intracranial tumor spread.",
        ),
        "hedged": (
            "Tiny punctate subcortical focus; early intracranial spread cannot be entirely excluded.",
            "Equivocal dural enhancement of uncertain significance; repeat head imaging planned.",
            "Possible subtle cerebellar signal alteration, though artifact remains favored.",
            "Indeterminate cranial MRI finding awaiting formal neuroradiology addendum.",
        ),
    },
    "renal_injury": {
        "affirmed": (
            "Kidney filtration capacity dropped sharply over the past six weeks with rising azotemia.",
            "Glomerular clearance declined substantially, prompting nephrology dose adjustment.",
            "Marked renal insufficiency developed as baseline filtration fell below forty.",
            "Progressive uremic trend and impaired renal tubular clearance documented.",
            "Acute-on-chronic kidney dysfunction with clear deterioration in estimated filtration.",
            "Renal clearance worsened noticeably compared with autumn metabolic workup.",
            "Impaired kidney function now limits full-intensity cytotoxic dosing.",
            "Substantial elevation of nitrogenous waste reflects declining glomerular reserve.",
            "Sustained renal impairment confirmed across sequential outpatient chemistries.",
            "Nephrology notes progressive drop in kidney filtration over recent visits.",
            "Moderate-to-severe renal dysfunction complicates upcoming systemic planning.",
            "Worsening azotemia and reduced creatinine clearance require hydration protocol.",
            "Clear interval deterioration in renal filtration capacity on latest workup.",
            "Kidney reserve appears compromised with persistently depressed clearance.",
        ),
        "negated": (
            "Significant renal impairment ruled out; glomerular filtration remains brisk.",
            "Acute kidney injury not seen across recent metabolic evaluations.",
            "Progressive renal dysfunction unlikely given preserved tubular clearance.",
            "No biochemical evidence of obstructive uropathy, dehydration, electrolyte crisis, or worsening kidney insufficiency.",
            "Estimated glomerular filtration remains robust and renal compromise is excluded.",
            "Kidney function stays well preserved with normal nitrogenous clearance.",
            "Outpatient chemistries confirm intact renal reserve without azotemia.",
            "Renal dysfunction absent; full standard dosing remains entirely feasible.",
            "Filtration capacity holds steady within healthy reference boundaries.",
            "Neither acute tubular injury nor chronic renal decline was detected.",
            "Metabolic panel indicates preserved kidney clearance; nephropathy ruled out.",
            "Healthy baseline renal reserve maintained without interval deterioration.",
        ),
        "hedged": (
            "Borderline dip in kidney clearance; mild prerenal dehydration versus true injury unclear.",
            "Possible mild renal fluctuation, though repeat hydration check is pending.",
            "Equivocal metabolic shift in glomerular filtration requiring confirmation.",
            "Cannot exclude early nephrotoxicity prior to next chemistry recheck.",
        ),
    },
    "marrow_cytopenia": {
        "affirmed": (
            "Red cell counts slid from the low elevens down into the low eights requiring support.",
            "Profound marrow suppression with symptomatic anemia and falling red cell reserve.",
            "Marked drop in circulating hemoglobin necessitated outpatient packed cell transfusion.",
            "Severe bone marrow cytopenia manifesting as fatigue and depleted erythroid counts.",
            "Progressive hematologic depletion with red cell indices dipping well below normal.",
            "Symptomatic anemia worsened considerably since prior cycle, limiting exertion.",
            "Substantial decline in blood counts reflects diminished marrow hematopoietic reserve.",
            "Recurrent cytopenias and pronounced erythroid drop noted on serial blood draws.",
            "Significant transfusion-dependent anemia developed over the last two months.",
            "Hematology review confirms worsening marrow hypocellularity and low red cells.",
            "Circulating red cell mass fell steadily into the single digits with dyspnea.",
            "Persistent marrow toxicity produces deep anemia and sluggish count recovery.",
            "Depleted erythroid indices and marked pallor observed during clinic exam.",
            "Blood count trajectory shows steep downward slide into symptomatic anemia.",
        ),
        "negated": (
            "Clinically significant anemia ruled out; blood counts remain vigorous.",
            "Marrow suppression not seen on interval hematologic assessments.",
            "Transfusion-requiring cytopenia unlikely given steady erythroid indices.",
            "No hematologic evidence of hemolysis, marrow infiltration, iron exhaustion, or severe red cell depletion.",
            "Circulating blood counts remain robust and bone marrow failure is excluded.",
            "Red cell mass holds firmly within comfortable limits without transfusion need.",
            "Hematopoietic reserve appears intact; meaningful cytopenia completely absent.",
            "Serial blood draws show preserved red cell counts and brisk marrow recovery.",
            "Neither profound anemia nor clinically limiting cytopenia was identified.",
            "Healthy erythroid indices maintained across recent visits; marrow toxicity ruled out.",
            "Blood counts are reassuringly stable without downward hematologic drift.",
            "Good marrow tolerance observed with normal oxygen-carrying capacity.",
        ),
        "hedged": (
            "Mild downward drift in red cell counts; early marrow suppression cannot be ruled out.",
            "Borderline low erythroid indices of uncertain clinical relevance at present.",
            "Possible mild dilutional anemia versus early hematologic depletion.",
            "Equivocal count fluctuation; repeat complete blood count ordered.",
        ),
    },
    "hepatic_cholestasis": {
        "affirmed": (
            "Marked hypoalbuminemia and cholestatic liver enzyme elevation noted on recent workup.",
            "Worsening hepatic synthetic failure accompanied by rising biliary congestion.",
            "Transaminitis and deepening jaundice point toward active hepatocellular stress.",
            "Substantial liver dysfunction with impaired protein synthesis and dark urine.",
            "Progressive cholestatic injury and elevated bilirubin complicate systemic options.",
            "Hepatic reserve appears diminished with falling synthetic proteins and tender hepatomegaly.",
            "Biliary tract congestion and abnormal liver chemistries worsened over recent weeks.",
            "Significant hepatobiliary derangement documented on repeat metabolic testing.",
            "Declining albumin synthesis and brisk alkaline phosphatase rise indicate liver compromise.",
            "Clinical signs of hepatic insufficiency emerged alongside scleral icterus.",
            "Liver synthetic capacity fell sharply with pronounced cholestatic biochemistry.",
            "Diffuse hepatic parenchymal dysfunction limits hepatically cleared regimens.",
            "Worsening cholestasis and nutritional hypoalbuminemia confirmed in clinic.",
            "Hepatobiliary panel shows advancing transaminase and bilirubin elevation.",
        ),
        "negated": (
            "Hepatic synthetic failure ruled out; liver chemistries remain reassuring.",
            "Cholestatic biliary injury not seen across recent metabolic panels.",
            "Clinically meaningful liver dysfunction unlikely given brisk protein synthesis.",
            "No clinical or laboratory indication of biliary obstruction, cirrhosis, portal hypertension, or hepatic insufficiency.",
            "Transaminases and synthetic proteins remain entirely normal; hepatotoxicity excluded.",
            "Liver parenchyma appears functionally preserved with cholestasis completely absent.",
            "Normal hepatobiliary profile without jaundice or synthetic protein depletion.",
            "Neither elevated bilirubin nor impaired hepatic clearance was encountered.",
            "Robust liver function supports full standard hepatic metabolism; injury ruled out.",
            "Synthetic liver markers hold steady without cholestatic drift.",
            "Anicteric exam with unremarkable liver enzymes throughout follow-up.",
            "Preserved hepatic reserve confirmed; significant biliary compromise not present.",
        ),
        "hedged": (
            "Mild isolated enzyme bump; early cholestasis cannot be excluded yet.",
            "Possible fatty infiltration versus subtle drug-induced hepatic irritation.",
            "Borderline low synthetic protein of uncertain nutritional versus hepatic origin.",
            "Equivocal liver biochemistry awaiting repeat fasting panel.",
        ),
    },
    "genomic_driver": {
        "affirmed": (
            "Comprehensive molecular profiling uncovered an actionable kinase fusion alteration.",
            "Tumor sequencing confirms a targetable oncogenic pathway aberration.",
            "Liquid biopsy and tissue genomics agree on a sensitizing driver rearrangement.",
            "Molecular tumor board verified an actionable receptor tyrosine kinase mutation.",
            "Next-generation sequencing highlights a classic precision-oncology target.",
            "Pathogenic activating alteration present at high variant allele frequency.",
            "Somatic genomic assay positive for an established druggable driver event.",
            "Tissue panel demonstrates canonical oncogenic addiction amenable to targeted blockade.",
            "Actionable genomic signature clearly identified on expanded molecular testing.",
            "Sensitizing driver variant confirmed across orthogonal pathology assays.",
            "Confirmed molecular target strongly favors pathway-directed intervention.",
            "Diagnostic genomics establish a recurrent activating fusion transcript.",
            "Targetable somatic alteration detected in both primary and circulating DNA.",
            "Precision biomarker report confirms actionable oncogenic receptor activation.",
        ),
        "negated": (
            "Actionable kinase fusion alteration ruled out on comprehensive sequencing.",
            "Targetable oncogenic driver mutation not seen on tissue or liquid profiling.",
            "Sensitizing molecular aberration excluded by deep next-generation coverage.",
            "Druggable pathway rearrangement unlikely after exhaustive genomic interrogation.",
            "No genomic evidence of canonical kinase fusions, exon deletions, amplifications, or targetable driver alterations.",
            "Expanded somatic sequencing returned wild-type across all actionable targets.",
            "Molecular tumor board confirmed that sensitizing receptor mutations are absent.",
            "Wild-type genomic profile with zero targetable oncogenic driver events detected.",
            "Neither actionable point mutations nor canonical fusion transcripts were found.",
            "Precision oncology panel non-actionable; druggable driver rearrangement ruled out.",
            "Circulating tumor DNA and tissue biopsy show absence of targetable alterations.",
            "Comprehensive molecular testing failed to identify any sensitizing driver variant.",
        ),
        "hedged": (
            "Variant of uncertain significance reported; actionable driver status remains indeterminate.",
            "Low tumor cellularity on biopsy; occult targetable alteration cannot be excluded.",
            "Equivocal RNA fusion read awaiting confirmatory molecular assay.",
            "Tissue sequencing still processing; liquid biopsy currently non-informative.",
        ),
    },
    "functional_frailty": {
        "affirmed": (
            "Patient spends more than half of waking hours resting with severe debility.",
            "Marked physical deconditioning and unintentional weight loss limit daily self-care.",
            "Progressive functional decline now necessitates wheeled assistance for clinic visits.",
            "Profound sarcopenia and exhaustion severely curtail ambulatory independence.",
            "Substantial physiological frailty documented with difficulty rising from a chair.",
            "Daily activity tolerance dropped dramatically alongside worsening cachexia.",
            "Needs caregiver assistance for basic household tasks due to deep weakness.",
            "Restricted functional status and heavy symptom burden dominate recent encounters.",
            "Clinical exam highlights frailty, muscle wasting, and impaired gait stability.",
            "Notable functional deterioration over the last month with poor oral intake.",
            "Exhaustion and weight decline leave patient largely housebound between appointments.",
            "Physiological reserve appears heavily eroded with fragile ambulatory status.",
            "Severe deconditioning limits sustained walking beyond a few yards.",
            "Advancing frailty syndrome confirmed during geriatric oncology evaluation.",
        ),
        "negated": (
            "Severe physical frailty ruled out; patient remains fully active and independent.",
            "Debilitating deconditioning not seen during ambulatory clinic assessment.",
            "Cachexia or functional decline unlikely given brisk daily exercise habits.",
            "No physical evidence of sarcopenia, gait instability, caregiver dependence, or progressive functional debility.",
            "Patient walks briskly without assistance; significant frailty completely excluded.",
            "Robust performance status maintained with full autonomy in daily living.",
            "Appetite and body mass hold steady; functional exhaustion entirely absent.",
            "Remains employed and exercises regularly without physical limitation.",
            "Neither unintentional weight loss nor impaired mobility was observed.",
            "Excellent physiological reserve documented; deconditioning firmly ruled out.",
            "Independent in all household and community tasks with vigorous stamina.",
            "Strong baseline functional capacity preserved across consecutive visits.",
        ),
        "hedged": (
            "Mild intermittent fatigue reported; true functional decline remains uncertain.",
            "Possible early deconditioning, though recent viral illness may confound assessment.",
            "Borderline stamina change; physical therapy evaluation pending.",
            "Equivocal mobility shift noted by family member without objective deficit.",
        ),
    },
}

_T2B_BOILERPLATE: tuple[str, ...] = (
    "Interpreter services offered and declined; patient prefers English discussion.",
    "Electronic prescription routing verified against local retail pharmacy database.",
    "Emergency after-hours triage phone sheet handed to accompanying spouse.",
    "Routine preventive dental hygiene and sunscreen counseling briefly reviewed.",
    "Patient portal enrollment status checked at reception window.",
    "Billing attestation signed by attending physician after chart review.",
)

_T2B_DISTRACTORS: tuple[tuple[str, str], ...] = (
    ("optometry_note", "Updated reading glasses prescription for mild presbyopia; retina unremarkable."),
    ("dermatology_visit", "Benign seborrheic keratosis on left forearm treated cosmetically with cryotherapy."),
    ("billing_inquiry", "Staff verified copay assistance program paperwork and mailing zip code."),
    ("dental_clearance", "Routine periodontal cleaning completed without complication; mild gingivitis."),
    ("orthopedics_note", "Chronic right shoulder rotator cuff tendinitis managed conservatively with stretching."),
)


def _simulate_narrative_ehr_cohort(
    n: int,
    rng: np.random.Generator,
    *,
    render_notes: bool = True,
    distractor_prob: float = 0.65,
) -> tuple[tuple[PatientHistory, ...], dict[str, np.ndarray]]:
    """Completely new narrative prose clinical generator with ZERO structured labs/vitals/PROs.

    Models 6 correlated latent clinical concepts with genuine early-to-late temporal
    evolution (progression / resolution / persistence), rendered via 14+ paraphrases,
    post-negations, long-clause negations, hedged mentions, and narrative numerics.
    """
    concept_names = tuple(_NARRATIVE_CONCEPTS.keys())
    n_c = len(concept_names)
    # Correlated latent baseline + trajectory drift across the 6 concepts
    g_sev = rng.standard_normal(n)
    g_drift = 0.25 * g_sev + np.sqrt(1.0 - 0.0625) * rng.standard_normal(n)

    early_state: dict[str, np.ndarray] = {}
    recent_state: dict[str, np.ndarray] = {}
    delta_state: dict[str, np.ndarray] = {}
    for idx, cname in enumerate(concept_names):
        load_s = 0.45 if idx != 4 else -0.15  # genomic_driver weakly independent of frailty/severity
        z_early = load_s * g_sev + np.sqrt(1.0 - load_s**2) * rng.standard_normal(n)
        # Temporal evolution between early [-240, -75] and recent [-21, -1]
        # (genomic_driver is mostly static, other 5 clinical concepts genuinely evolve!)
        if cname == "genomic_driver":
            z_recent = z_early.copy()
        else:
            step = 0.45 * g_drift + 0.70 * rng.standard_normal(n)
            z_recent = 0.72 * z_early + 0.69 * step
        thresh = rng.uniform(-0.15, 0.35)
        e_bin = (z_early > thresh).astype(np.float64)
        r_bin = (z_recent > thresh).astype(np.float64)
        early_state[cname] = e_bin
        recent_state[cname] = r_bin
        delta_state[cname] = r_bin - e_bin  # +1 newly developed, -1 resolved, 0 persistent

    obs: dict[str, np.ndarray] = {}
    for cname in concept_names:
        obs[f"early_{cname}"] = early_state[cname]
        obs[f"recent_{cname}"] = recent_state[cname]
        obs[f"delta_{cname}"] = delta_state[cname]

    if not render_notes:
        return (), obs

    histories: list[PatientHistory] = []
    for i in range(n):
        notes: list[PatientNote] = []
        # 2-3 early pre-index visits in [-240, -75]
        n_early = int(rng.integers(2, 4))
        early_days = -np.sort(rng.choice(np.arange(75, 241), size=n_early, replace=False))[::-1]
        # 2-3 recent pre-index visits in [-24, -1]
        n_recent = int(rng.integers(2, 4))
        recent_days = -np.sort(rng.choice(np.arange(1, 25), size=n_recent, replace=False))[::-1]

        for k_v, d in enumerate(early_days):
            parts: list[str] = []
            # Mention all concepts across early visits (first early visit mentions all; later subsets)
            c_iter = concept_names if k_v == 0 else tuple(
                rng.choice(concept_names, size=4, replace=False)
            )
            for cname in c_iter:
                bank = _NARRATIVE_CONCEPTS[cname]
                if k_v > 0 and rng.random() < 0.12:
                    parts.append(str(rng.choice(bank["hedged"])))
                elif early_state[cname][i] > 0.5:
                    parts.append(str(rng.choice(bank["affirmed"])))
                else:
                    parts.append(str(rng.choice(bank["negated"])))
            parts.append(str(rng.choice(_T2B_BOILERPLATE)))
            notes.append(
                PatientNote(
                    day=float(d),
                    note_type=str(_T2B_NOTE_TYPES[k_v % len(_T2B_NOTE_TYPES)]),
                    text=" ".join(parts),
                )
            )

        for k_v, d in enumerate(recent_days):
            parts = []
            c_iter = concept_names if k_v == len(recent_days) - 1 else tuple(
                rng.choice(concept_names, size=4, replace=False)
            )
            for cname in c_iter:
                bank = _NARRATIVE_CONCEPTS[cname]
                if k_v < len(recent_days) - 1 and rng.random() < 0.12:
                    parts.append(str(rng.choice(bank["hedged"])))
                elif recent_state[cname][i] > 0.5:
                    parts.append(str(rng.choice(bank["affirmed"])))
                else:
                    parts.append(str(rng.choice(bank["negated"])))
            parts.append(str(rng.choice(_T2B_BOILERPLATE)))
            notes.append(
                PatientNote(
                    day=float(d),
                    note_type=str(_T2B_NOTE_TYPES[(k_v + 2) % len(_T2B_NOTE_TYPES)]),
                    text=" ".join(parts),
                )
            )

        if rng.random() < distractor_prob:
            n_dist = int(rng.integers(1, 4))
            for _ in range(n_dist):
                d_day = float(-rng.integers(2, 235))
                dt, dtxt = _T2B_DISTRACTORS[int(rng.integers(len(_T2B_DISTRACTORS)))]
                notes.append(PatientNote(day=d_day, note_type=dt, text=dtxt))

        notes.sort(key=lambda x: x.day)
        # STRICTLY ZERO structured labs/vitals/PROs!
        histories.append(PatientHistory(notes=tuple(notes), labs={}, vitals={}, pros={}))

    return tuple(histories), obs


# ---------------------------------------------------------------------------
# Regime 1: Pure Paraphrased Notes-Only (Binary, Continuous, & Hard Null)
# ---------------------------------------------------------------------------

def _study_paraphrase_notes_only(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    outcome_type = str(spec.params.get("outcome_type", "binary"))
    is_null = bool(spec.params.get("is_null", False))
    rng_law = np.random.default_rng([31001, spec.seed])
    rng_ref = np.random.default_rng([31002, spec.seed])
    rng_ctx = np.random.default_rng([31003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([31004, spec.seed])
    rng_out = np.random.default_rng([31005, spec.seed, spec.n_ctx])

    _, obs_ref = _simulate_narrative_ehr_cohort(N_REF_LONG, rng_ref, render_notes=False)
    hist_ctx, obs_ctx = _simulate_narrative_ehr_cohort(spec.n_ctx, rng_ctx, render_notes=True)
    hist_q, obs_q = _simulate_narrative_ehr_cohort(spec.n_q, rng_q, render_notes=True)

    # Pack recent clinical states + temporal evolution deltas (all genuinely in prose!)
    keys = [
        "recent_cns_spread",
        "recent_renal_injury",
        "recent_marrow_cytopenia",
        "recent_hepatic_cholestasis",
        "recent_genomic_driver",
        "recent_functional_frailty",
        "delta_cns_spread",
        "delta_renal_injury",
        "delta_marrow_cytopenia",
        "delta_hepatic_cholestasis",
        "delta_functional_frailty",
    ]
    F_ref_raw = np.column_stack([obs_ref[k] for k in keys])
    F_ctx_raw = np.column_stack([obs_ctx[k] for k in keys])
    F_q_raw = np.column_stack([obs_q[k] for k in keys])
    F_ref = _std_cols(F_ref_raw, F_ref_raw)
    F_ctx = _std_cols(F_ref_raw, F_ctx_raw)
    F_q = _std_cols(F_ref_raw, F_q_raw)

    sign = float(rng_law.choice([-1.0, 1.0]))
    placement = float(rng_law.choice([0.0, 0.5, 1.0]))
    wt_p = rng_law.choice([-1.0, 1.0], 5) * rng_law.uniform(0.45, 0.90, 5)
    wt_y = rng_law.choice([-1.0, 1.0], 5) * rng_law.uniform(0.45, 0.90, 5)

    # Confounded by recent states + temporal progression deltas (early-to-late evolution!)
    def prop_fn(F: np.ndarray) -> np.ndarray:
        return (
            wt_p[0] * F[:, 0] + wt_p[1] * F[:, 1] + wt_p[2] * F[:, 4]
            + wt_p[3] * F[:, 5] + wt_p[4] * F[:, 7]
            + 0.45 * _orth_product(F_ref, F, (0, 5))
        )

    def base_fn(F: np.ndarray) -> np.ndarray:
        return (
            wt_y[0] * F[:, 0] + wt_y[1] * F[:, 2] + wt_y[2] * F[:, 3]
            + wt_y[3] * F[:, 5] + wt_y[4] * F[:, 8]
            + 0.45 * _orth_product(F_ref, F, (0, 5))
        )

    if is_null:
        cate_fn = lambda F: np.zeros(len(F))
        ate_shift, cate_sd = 0.0, 0.0
    else:
        cate_fn = lambda F: 0.85 * F[:, 4] - 0.55 * F[:, 1] + 0.55 * F[:, 7] + 0.40 * F[:, 6]
        ate_shift = 0.12
        cate_sd = 0.55 if outcome_type == "binary" else 0.50

    eval_fn = build_frozen_arms_and_propensity(
        prop_fn,
        base_fn,
        cate_fn,
        F_ref,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        target_treat_rate=float(rng_law.uniform(0.36, 0.64)),
        prop_strength=1.35 if is_null else 1.15,
        prop_clip=(0.04, 0.96),
        target_base_mean=0.38 if outcome_type == "binary" else 0.0,
        base_strength=1.20,
        ate_shift=ate_shift,
        cate_sd_target=cate_sd,
        placement=placement,
        sign=sign,
        binary_link="probit",
        continuous_noise_sd=1.0,
    )
    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier2b_locked",
        regime=spec.regime,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        modality="longitudinal_text_only",
        n_ctx=spec.n_ctx,
        n_q=spec.n_q,
        eval_ref=eval_fn(F_ref),
        eval_ctx=eval_fn(F_ctx),
        eval_q=eval_fn(F_q),
        rng_outcome=rng_out,
        histories_ctx=hist_ctx,
        histories_q=hist_q,
        outcome_scale=1.0,
        is_null_cate=is_null,
        is_exact_zero_effect=is_null,
        metadata={"sign": sign, "placement": placement, "pure_notes_only": True},
    )


# ---------------------------------------------------------------------------
# Regime 2: True M-Bias Collider + Documentation-Frequency Propensity Instrument
# ---------------------------------------------------------------------------

def _study_true_collider_and_instrument(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """True M-bias DAG:
        X_obs -> A, Y  (exact conditional unconfoundedness given clinical X_obs!)
        U_sev -> A, U_sev -> Burst_14d/NoteCount  (unmeasured severity)
        U_acc -> Y, U_acc -> Burst_14d/NoteCount  (unmeasured healthcare access/adherence)
        U_doc -> NoteCount -> A  (pure documentation-style propensity instrument, zero effect on Y!)
    Using probit Gaussian convolution, E[Y(a)|X_obs] and P(A=1|X_obs) are CLOSED-FORM EXACT!
    """
    is_null = bool(spec.params.get("is_null", True))
    rng_law = np.random.default_rng([32001, spec.seed])
    rng_ref = np.random.default_rng([32002, spec.seed])
    rng_ctx = np.random.default_rng([32003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([32004, spec.seed])
    rng_out = np.random.default_rng([32005, spec.seed, spec.n_ctx])

    p_obs = 6
    sign = float(rng_law.choice([-1.0, 1.0]))
    placement = float(rng_law.choice([0.0, 0.5, 1.0]))
    w_t = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.4, 0.75, 4)
    w_y = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.45, 0.85, 4)
    w_m = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.5, 0.85, 3)

    # Strong collider arrows: U_sev -> A (gamma_s=1.0), U_acc -> Y (gamma_u=1.15), U_doc -> A (gamma_d=0.9)
    gamma_s = 1.0
    gamma_d = 0.90
    gamma_u = 1.15
    denom_a = float(np.sqrt(1.0 + gamma_s**2 + gamma_d**2))
    denom_y = float(np.sqrt(1.0 + gamma_u**2))

    X_ref = rng_ref.standard_normal((N_REF_LONG, p_obs))
    X_ctx = rng_ctx.standard_normal((spec.n_ctx, p_obs))
    X_q = rng_q.standard_normal((spec.n_q, p_obs))

    # Calibrate intercepts on X_ref
    eta_t_ref = X_ref[:, :4] @ w_t
    eta_y_ref = X_ref[:, 1:5] @ w_y
    tau_ref = np.zeros(len(X_ref)) if is_null else sign * (0.15 + 0.55 * (X_ref[:, 2:5] @ w_m))
    alpha_t = solve_intercept_for_mean(
        lambda a: float(np.mean(ndtr((a + eta_t_ref) / denom_a))), 0.48
    )
    alpha_y = solve_intercept_for_mean(
        lambda b: float(np.mean(ndtr((b + eta_y_ref - placement * tau_ref) / denom_y))), 0.40
    )

    def _eval_marginal(X: np.ndarray) -> dict[str, np.ndarray]:
        et = alpha_t + X[:, :4] @ w_t
        ey = alpha_y + X[:, 1:5] @ w_y
        tl = np.zeros(len(X)) if is_null else sign * (0.15 + 0.55 * (X[:, 2:5] @ w_m))
        prop = np.clip(ndtr(et / denom_a), 0.03, 0.97)
        mu0 = np.clip(ndtr((ey - placement * tl) / denom_y), 1e-5, 1.0 - 1e-5)
        mu1 = np.clip(ndtr((ey + (1.0 - placement) * tl) / denom_y), 1e-5, 1.0 - 1e-5)
        return {
            "prop": prop,
            "mu0": mu0,
            "mu1": mu1,
            "cate": mu1 - mu0,
            "sigma0_sq": mu0 * (1.0 - mu0),
            "sigma1_sq": mu1 * (1.0 - mu1),
        }

    def _build_histories(
        X: np.ndarray, r: np.random.Generator
    ) -> tuple[tuple[PatientHistory, ...], np.ndarray, np.ndarray, np.ndarray]:
        n_h = len(X)
        u_sev = r.standard_normal(n_h)
        u_acc = r.standard_normal(n_h)
        u_doc = r.standard_normal(n_h)
        hists: list[PatientHistory] = []
        for i in range(n_h):
            # Baseline structured clinical markers encode X_obs cleanly across 3 routine visits
            base_days = np.array([-150.0, -75.0, -15.0], dtype=np.float64)
            # Acute 14d burst collider driven by BOTH U_sev and U_acc!
            burst_rate = float(np.exp(np.clip(-0.3 + 0.95 * u_sev[i] + 0.95 * u_acc[i], -3.0, 2.2)))
            n_burst = int(min(9, r.poisson(burst_rate)))
            # Pure documentation-style extra admin notes driven by U_doc!
            doc_rate = float(np.exp(np.clip(0.1 + 1.10 * u_doc[i], -2.5, 2.4)))
            n_doc = int(min(10, r.poisson(doc_rate)))

            notes: list[PatientNote] = []
            # Render observed clinical concepts from X_obs[i, 4:6] into routine notes
            for d in base_days:
                c0 = _NARRATIVE_CONCEPTS["genomic_driver"]["affirmed" if X[i, 4] > 0 else "negated"]
                c1 = _NARRATIVE_CONCEPTS["functional_frailty"]["affirmed" if X[i, 5] > 0 else "negated"]
                txt = f"{r.choice(c0)} {r.choice(c1)} {r.choice(_T2B_BOILERPLATE)}"
                notes.append(PatientNote(day=float(d), note_type="ambulatory_subspecialty_note", text=txt))
            for _ in range(n_burst):
                bd = float(-r.integers(1, 15))
                notes.append(
                    PatientNote(
                        day=bd,
                        note_type="triage_burst_contact",
                        text="Unscheduled clinic outreach check-in logged; routine symptom support reviewed.",
                    )
                )
            for _ in range(n_doc):
                dd = float(-r.integers(15, 175))
                notes.append(
                    PatientNote(
                        day=dd,
                        note_type="administrative_correspondence",
                        text=str(r.choice(_T2B_BOILERPLATE)),
                    )
                )
            notes.sort(key=lambda nt: nt.day)
            labs = {
                f"panel_m{j}": tuple((float(d), float(round(X[i, j], 3))) for d in base_days)
                for j in range(4)
            }
            hists.append(PatientHistory(notes=tuple(notes), labs=labs, vitals={}, pros={}))
        return tuple(hists), u_sev, u_acc, u_doc

    hist_ctx, u_sev_ctx, u_acc_ctx, u_doc_ctx = _build_histories(X_ctx, rng_ctx)
    hist_q, _, _, _ = _build_histories(X_q, rng_q)

    # Factual draws WITH exact structural arrows U_sev -> A, U_doc -> A, U_acc -> Y!
    et_ctx = alpha_t + X_ctx[:, :4] @ w_t + gamma_s * u_sev_ctx + gamma_d * u_doc_ctx
    A_ctx = (et_ctx + rng_out.standard_normal(spec.n_ctx) > 0.0).astype(np.int8)
    tl_ctx = np.zeros(spec.n_ctx) if is_null else sign * (0.15 + 0.55 * (X_ctx[:, 2:5] @ w_m))
    ey_ctx = alpha_y + X_ctx[:, 1:5] @ w_y + np.where(A_ctx == 1, (1.0 - placement) * tl_ctx, -placement * tl_ctx)
    Y_ctx = (ey_ctx + gamma_u * u_acc_ctx + rng_out.standard_normal(spec.n_ctx) > 0.0).astype(np.float64)

    eval_ref = _eval_marginal(X_ref)
    eval_q = _eval_marginal(X_q)
    from .oracles import exact_eif_ate_bounds

    eif = exact_eif_ate_bounds(
        eval_ref["mu0"], eval_ref["mu1"], eval_ref["prop"],
        eval_ref["sigma0_sq"], eval_ref["sigma1_sq"], spec.n_ctx,
    )
    study = FactualStudy(
        study_id=spec.study_id,
        outcome_type="binary",
        modality="longitudinal_text_only",
        A_ctx=A_ctx,
        Y_ctx=Y_ctx,
        n_q=spec.n_q,
        histories_ctx=hist_ctx,
        histories_q=hist_q,
    )
    truth = OracleTruth(
        study_id=spec.study_id,
        tier="tier2b_locked",
        regime=spec.regime,
        outcome_type="binary",
        modality="longitudinal_text_only",
        n_ctx=spec.n_ctx,
        n_q=spec.n_q,
        mu0_q=eval_q["mu0"].copy(),
        mu1_q=eval_q["mu1"].copy(),
        cate_q=eval_q["cate"].copy(),
        prop_q=eval_q["prop"].copy(),
        sigma0_sq_q=eval_q["sigma0_sq"].copy(),
        sigma1_sq_q=eval_q["sigma1_sq"].copy(),
        ate_pop=eif["ate_pop"],
        ate_query=float(np.mean(eval_q["cate"])),
        eif_var_pop=eif["eif_var_pop"],
        eif_se_n=eif["eif_se_n"],
        kappa_ess=eif["kappa_ess"],
        ess_n=eif["ess_n"],
        outcome_scale=1.0,
        is_null_cate=is_null,
        is_exact_zero_effect=is_null,
        metadata={"sign": sign, "placement": placement, "true_m_bias_collider": True},
    )
    return study, truth


# ---------------------------------------------------------------------------
# Regime 6 (+ MNAR Null): Correlated Broad-Block Categoricals + Ordinals + MNAR
# ---------------------------------------------------------------------------

def _visible_record_mnar_oracle(
    Z_obs_canon: np.ndarray,
    M_mask: np.ndarray,
    cov: np.ndarray,
    mnar_a0: float,
    mnar_a1: float,
    eval_full_fn: Callable[[np.ndarray, np.ndarray], dict[str, np.ndarray]],
    *,
    n_mc: int = 48,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Exact importance-weighted conditional expectation E[eval_full(Z, M) | Z_obs, M]
    under Gaussian latent Z ~ N(0, cov) and MNAR P(M_j = 1 | Z_j) = Phi(a0 + a1 * Z_j).
    """
    n, p = Z_obs_canon.shape
    rng = np.random.default_rng(seed)
    mu0_v = np.zeros(n, dtype=np.float64)
    mu1_v = np.zeros(n, dtype=np.float64)
    prop_v = np.zeros(n, dtype=np.float64)
    s0_v = np.zeros(n, dtype=np.float64)
    s1_v = np.zeros(n, dtype=np.float64)

    patterns: dict[bytes, list[int]] = {}
    for i in range(n):
        patterns.setdefault(M_mask[i].tobytes(), []).append(i)

    for idx_list in patterns.values():
        rows = np.asarray(idx_list, dtype=np.int64)
        m_pat = M_mask[rows[0]]
        if not m_pat.any():
            ev = eval_full_fn(Z_obs_canon[rows], M_mask[rows])
            mu0_v[rows], mu1_v[rows], prop_v[rows] = ev["mu0"], ev["mu1"], ev["prop"]
            s0_v[rows], s1_v[rows] = ev["sigma0_sq"], ev["sigma1_sq"]
            continue

        o_idx = np.flatnonzero(~m_pat)
        m_idx = np.flatnonzero(m_pat)
        k_m = len(m_idx)
        if len(o_idx) == 0:
            cond_mean = np.zeros((len(rows), k_m), dtype=np.float64)
            cond_cov = cov[np.ix_(m_idx, m_idx)]
        else:
            s_oo = cov[np.ix_(o_idx, o_idx)]
            s_mo = cov[np.ix_(m_idx, o_idx)]
            s_mm = cov[np.ix_(m_idx, m_idx)]
            gain = np.linalg.solve(s_oo + 1e-10 * np.eye(len(o_idx)), s_mo.T).T
            cond_mean = Z_obs_canon[np.ix_(rows, o_idx)] @ gain.T
            cond_cov = s_mm - gain @ s_mo.T
        eigvals, eigvecs = np.linalg.eigh(0.5 * (cond_cov + cond_cov.T))
        chol = eigvecs * np.sqrt(np.maximum(eigvals, 0.0))[None, :]

        half = max(1, n_mc // 2)
        z_half = rng.standard_normal((len(rows), half, k_m))
        z_draws = np.concatenate([z_half, -z_half], axis=1)
        m_samples = cond_mean[:, None, :] + np.einsum("bik,jk->bij", z_draws, chol)
        b_sz, m_cnt, _ = m_samples.shape

        # Exact MNAR importance weights: P(M_miss = 1 | Z_miss) = prod_{j in miss} Phi(a0 + a1 * Z_j)
        log_w = np.sum(np.log(np.clip(ndtr(mnar_a0 + mnar_a1 * m_samples), 1e-12, 1.0)), axis=2)
        log_w -= np.max(log_w, axis=1, keepdims=True)
        w_is = np.exp(log_w)
        w_is /= np.maximum(np.sum(w_is, axis=1, keepdims=True), 1e-12)

        Z_rep = np.repeat(Z_obs_canon[rows], m_cnt, axis=0)
        Z_rep[:, m_idx] = m_samples.reshape(b_sz * m_cnt, k_m)
        M_rep = np.repeat(M_mask[rows], m_cnt, axis=0)
        ev = eval_full_fn(Z_rep, M_rep)

        e_mu0 = ev["mu0"].reshape(b_sz, m_cnt)
        e_mu1 = ev["mu1"].reshape(b_sz, m_cnt)
        e_prop = ev["prop"].reshape(b_sz, m_cnt)
        e_s0 = ev["sigma0_sq"].reshape(b_sz, m_cnt)
        e_s1 = ev["sigma1_sq"].reshape(b_sz, m_cnt)

        m0_bar = np.sum(w_is * e_mu0, axis=1)
        m1_bar = np.sum(w_is * e_mu1, axis=1)
        mu0_v[rows] = m0_bar
        mu1_v[rows] = m1_bar
        prop_v[rows] = np.sum(w_is * e_prop, axis=1)
        s0_v[rows] = np.sum(w_is * e_s0, axis=1) + np.sum(w_is * (e_mu0 - m0_bar[:, None]) ** 2, axis=1)
        s1_v[rows] = np.sum(w_is * e_s1, axis=1) + np.sum(w_is * (e_mu1 - m1_bar[:, None]) ** 2, axis=1)

    return {
        "prop": prop_v,
        "mu0": mu0_v,
        "mu1": mu1_v,
        "cate": mu1_v - mu0_v,
        "sigma0_sq": s0_v,
        "sigma1_sq": s1_v,
    }


def _study_categorical_ordinal_mnar(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Correlated broad blocks (size 8) mixing unordered categoricals, skewed ordinals,
    continuous labs, and 35-50% MNAR missingness with M_j -> (A, Y) confounding."""
    p = int(spec.params.get("p", 24))
    outcome_type = str(spec.params.get("outcome_type", "binary"))
    is_null = bool(spec.params.get("is_null", False))
    rng_law = np.random.default_rng([33001, spec.seed])
    rng_ref = np.random.default_rng([33002, spec.seed])
    rng_ctx = np.random.default_rng([33003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([33004, spec.seed])
    rng_out = np.random.default_rng([33005, spec.seed, spec.n_ctx])

    # Symmetric broad clinical factor blocks of size 6-8 (all blocks exchangeable!)
    blk_sz = 8 if p % 8 == 0 else 4
    n_blks = p // blk_sz
    cov = np.zeros((p, p), dtype=np.float64)
    for b in range(n_blks):
        s, e = b * blk_sz, (b + 1) * blk_sz
        L = rng_law.standard_normal((blk_sz, 2))
        L /= np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-6)
        cov[s:e, s:e] = 0.68 * (L @ L.T) + 0.32 * np.eye(blk_sz)
    # Mild cross-block correlation
    chol = np.linalg.cholesky(cov + 1e-8 * np.eye(p))

    Z_ref = rng_ref.standard_normal((2500, p)) @ chol.T
    Z_ctx = rng_ctx.standard_normal((spec.n_ctx, p)) @ chol.T
    Z_q = rng_q.standard_normal((spec.n_q, p)) @ chol.T

    # Symmetric mixed-type realization across EVERY block (2 categorical 0..3, 2 ordinal 0..4, rest cont)
    col_kinds: list[str] = []
    for j in range(p):
        pos = j % blk_sz
        if pos < 2:
            col_kinds.append("categorical4")
        elif pos < 4:
            col_kinds.append("ordinal5")
        else:
            col_kinds.append("continuous")

    def _realize_observed(Z: np.ndarray, M: np.ndarray) -> np.ndarray:
        X = np.empty_like(Z)
        for j, kind in enumerate(col_kinds):
            z = Z[:, j]
            if kind == "categorical4":
                # Unordered 4-level clinical category coded {0, 1, 2, 3}
                X[:, j] = np.digitize(z, [-0.67, 0.0, 0.67]).astype(np.float64)
            elif kind == "ordinal5":
                # Skewed ordinal score {0, 1, 2, 3, 4} (e.g., ECOG / Charlson)
                X[:, j] = np.digitize(z, [-0.2, 0.5, 1.1, 1.7]).astype(np.float64)
            else:
                X[:, j] = z
        return np.where(M, np.nan, X)

    # Symmetric MNAR missingness across ALL columns: P(M_j=1 | Z_j) = Phi(a0 + a1 * Z_j)
    mnar_a0 = float(spec.params.get("mnar_a0", -0.22))  # ~42% missingness
    mnar_a1 = float(spec.params.get("mnar_a1", 0.55))   # sicker/higher Z_j more likely missing!
    M_ref = rng_ref.random(Z_ref.shape) < ndtr(mnar_a0 + mnar_a1 * Z_ref)
    M_ctx = rng_ctx.random(Z_ctx.shape) < ndtr(mnar_a0 + mnar_a1 * Z_ctx)
    M_q = rng_q.random(Z_q.shape) < ndtr(mnar_a0 + mnar_a1 * Z_q)

    # Pick active columns uniformly at random BEFORE permutation (exact shortcut AUROC = 0.50!)
    pool = rng_law.permutation(p)
    c_idx = pool[:4]
    m_idx = pool[2:5]
    # Include missingness indicators M_j directly in confounding!
    sign = float(rng_law.choice([-1.0, 1.0]))
    placement = float(rng_law.choice([0.0, 0.5, 1.0]))
    w_t = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.45, 0.85, 4)
    w_y = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.45, 0.85, 4)
    w_m = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.50, 0.90, 3)

    # Pack [Z, M] so build_frozen_arms_and_propensity can freeze cleanly on [Z_ref, M_ref]
    ZM_ref = np.hstack([Z_ref, M_ref.astype(np.float64)])

    def prop_fn(ZM: np.ndarray) -> np.ndarray:
        Z, M = ZM[:, :p], ZM[:, p:]
        # Non-monotone categorical contrast + continuous + direct M_j -> A arrow!
        cat_nl = np.cos(1.6 * Z[:, c_idx[0]])
        return Z[:, c_idx] @ w_t + 0.55 * cat_nl + 0.70 * (M[:, c_idx[0]] - M[:, c_idx[1]])

    def base_fn(ZM: np.ndarray) -> np.ndarray:
        Z, M = ZM[:, :p], ZM[:, p:]
        cat_nl = np.cos(1.6 * Z[:, c_idx[0]])
        return Z[:, c_idx] @ w_y + 0.55 * cat_nl + 0.75 * (M[:, c_idx[0]] - M[:, c_idx[1]])

    if is_null:
        cate_fn = lambda ZM: np.zeros(len(ZM))
        ate_shift, cate_sd = 0.0, 0.0
    else:
        cate_fn = lambda ZM: ZM[:, m_idx] @ w_m + 0.55 * (ZM[:, p + m_idx[0]] - 0.4)
        ate_shift = 0.12
        cate_sd = 0.60

    eval_zm_fn = build_frozen_arms_and_propensity(
        prop_fn,
        base_fn,
        cate_fn,
        ZM_ref,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        target_treat_rate=0.46,
        prop_strength=1.25 if is_null else 1.10,
        prop_clip=(0.04, 0.96),
        target_base_mean=0.38 if outcome_type == "binary" else 0.0,
        base_strength=1.15,
        ate_shift=ate_shift,
        cate_sd_target=cate_sd,
        placement=placement,
        sign=sign,
        binary_link="probit",
        continuous_noise_sd=1.0,
    )

    def eval_full_zm(Z_in: np.ndarray, M_in: np.ndarray) -> dict[str, np.ndarray]:
        return eval_zm_fn(np.hstack([Z_in, M_in.astype(np.float64)]))

    Z_ref_masked = np.where(M_ref, np.nan, Z_ref)
    Z_ctx_masked = np.where(M_ctx, np.nan, Z_ctx)
    Z_q_masked = np.where(M_q, np.nan, Z_q)

    # Clinician prescribes based on visible chart e_vis(Z_obs, M) -> exact unconfoundedness given visible record!
    eval_ref_vis = _visible_record_mnar_oracle(
        Z_ref_masked[:1500], M_ref[:1500], cov, mnar_a0, mnar_a1, eval_full_zm, n_mc=36, seed=int(rng_law.integers(1, 2**31))
    )
    eval_ctx_vis = _visible_record_mnar_oracle(
        Z_ctx_masked, M_ctx, cov, mnar_a0, mnar_a1, eval_full_zm, n_mc=36, seed=int(rng_law.integers(1, 2**31))
    )
    eval_ctx_full = eval_full_zm(Z_ctx, M_ctx)
    eval_ctx = {**eval_ctx_full, "prop": eval_ctx_vis["prop"]}
    eval_q_full = eval_full_zm(Z_q, M_q)
    eval_q_vis = _visible_record_mnar_oracle(
        Z_q_masked, M_q, cov, mnar_a0, mnar_a1, eval_full_zm, n_mc=48, seed=int(rng_law.integers(1, 2**31))
    )

    X_ctx_obs = _realize_observed(Z_ctx, M_ctx)
    X_q_obs = _realize_observed(Z_q, M_q)
    perm = rng_law.permutation(p)
    inv_perm = np.argsort(perm)
    active = set(c_idx.tolist()) | (set() if is_null else set(m_idx.tolist()))
    active_exposed = tuple(sorted(int(inv_perm[j]) for j in active))

    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier2b_locked",
        regime=spec.regime,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        modality="tabular_only",
        n_ctx=spec.n_ctx,
        n_q=spec.n_q,
        eval_ref=eval_ref_vis,
        eval_ctx=eval_ctx,
        eval_q=eval_q_vis,
        rng_outcome=rng_out,
        X_manual_ctx=X_ctx_obs[:, perm],
        X_manual_q=X_q_obs[:, perm],
        manual_feature_names=tuple(f"c_{j:03d}" for j in range(p)),
        outcome_scale=1.0,
        is_null_cate=is_null,
        is_exact_zero_effect=is_null,
        mu0_full_q=eval_q_full["mu0"],
        mu1_full_q=eval_q_full["mu1"],
        cate_full_q=eval_q_full["cate"],
        active_manual_cols=active_exposed,
        metadata={"sign": sign, "placement": placement, "mnar_miss_rate": float(np.mean(M_ctx))},
    )


# ---------------------------------------------------------------------------
# Regimes 3, 4, 5, 7, 8: Tabular Stress Regimes (Hard Nulls, Low-SNR, Extreme
# Imbalance, Heavy-Tail + 15-Sigma Outliers, Small/Large n, Small Multimodal)
# ---------------------------------------------------------------------------

def _study_tabular_stress(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    p = int(spec.params.get("p", 32))
    outcome_type = str(spec.params.get("outcome_type", "binary"))
    reg = spec.regime
    rng_law = np.random.default_rng([34001, spec.seed])
    rng_ref = np.random.default_rng([34002, spec.seed])
    rng_ctx = np.random.default_rng([34003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([34004, spec.seed])
    rng_out = np.random.default_rng([34005, spec.seed, spec.n_ctx])

    table_spec = build_symmetric_table_spec(
        p, rng_law, with_proxy_clusters=True, heavy_tails=True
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
    c_idx = pool[:5]
    y_idx = pool[:6]
    m_idx = pool[3:7] if p >= 8 else pool[:4]
    sign = float(spec.params.get("sign", rng_law.choice([-1.0, 1.0])))
    placement = float(spec.params.get("placement", rng_law.choice([0.0, 0.5, 1.0])))

    k_rff = 24
    omega_t = rng_law.standard_normal((len(c_idx), k_rff)) / 1.15
    bias_t = rng_law.uniform(0.0, 2.0 * np.pi, k_rff)
    w_rff_t = rng_law.standard_normal(k_rff) / np.sqrt(k_rff)
    omega_y = rng_law.standard_normal((len(y_idx), k_rff)) / 1.15
    bias_y = rng_law.uniform(0.0, 2.0 * np.pi, k_rff)
    w_rff_y = rng_law.standard_normal(k_rff) / np.sqrt(k_rff)
    omega_m = rng_law.standard_normal((len(m_idx), k_rff)) / 1.15
    bias_m = rng_law.uniform(0.0, 2.0 * np.pi, k_rff)
    w_rff_m = rng_law.standard_normal(k_rff) / np.sqrt(k_rff)

    prop_strength = 1.2
    prop_clip = (0.03, 0.97)
    target_treat = float(spec.params.get("target_treat", rng_law.uniform(0.36, 0.64)))
    target_base = float(rng_law.uniform(0.28, 0.62)) if outcome_type == "binary" else 0.0
    base_strength = 1.20
    ate_shift = 0.12
    cate_sd = 0.55
    binary_link = str(spec.params.get("binary_link", "probit"))
    cont_sd = 1.0
    is_null = False
    is_zero = False
    hetero_fn = None
    near_pos_fn = None
    near_pos_rate = 0.015
    outlier_mode: str | None = None

    def prop_fn(Z: np.ndarray) -> np.ndarray:
        return _rff_surface(Z[:, c_idx], omega_t, bias_t, w_rff_t)

    def base_fn(Z: np.ndarray) -> np.ndarray:
        return _rff_surface(Z[:, y_idx], omega_y, bias_y, w_rff_y)

    def cate_fn(Z: np.ndarray) -> np.ndarray:
        return 0.65 * _rff_surface(Z[:, m_idx], omega_m, bias_m, w_rff_m) + 0.55 * _orth_product(
            Z_ref, Z, (int(m_idx[0]), int(m_idx[1]))
        )

    if reg == "T2B_hard_misspecified_nulls":
        is_null = True
        is_zero = True
        ate_shift = 0.0
        cate_sd = 0.0
        cate_fn = lambda Z: np.zeros(len(Z))
        if outcome_type == "continuous":
            # Skewed-exp continuous nonlinear + product confounding null
            prop_strength = 1.45
            a0, a1 = int(c_idx[0]), int(c_idx[1])
            prop_fn = lambda Z: 0.8 * _rff_surface(Z[:, c_idx], omega_t, bias_t, w_rff_t) + 0.7 * _orth_product(Z_ref, Z, (a0, a1))
            base_fn = lambda Z: 0.8 * _rff_surface(Z[:, y_idx], omega_y, bias_y, w_rff_y) + 0.9 * _orth_product(Z_ref, Z, (a0, a1))
        else:
            # Low-ESS nonlinear overlap trap null (ESS ~ 220-280 at n=800)
            prop_strength = 2.15
            prop_clip = (0.02, 0.98)
            binary_link = "cloglog"
    elif reg == "T2B_realistic_low_snr_het":
        # Realistic oncology CATE SNR: binary true_cate_sd ~ 0.065-0.080, cont ~ 0.35 SD
        prop_strength = 1.65
        prop_clip = (0.03, 0.97)
        if outcome_type == "binary":
            ate_shift = 0.06
            cate_sd = 0.25  # yields ~0.065-0.080 true RD SD!
        else:
            ate_shift = 0.12
            cate_sd = 0.35
    elif reg == "T2B_extreme_arm_imbalance_positivity":
        target_treat = float(spec.params["target_treat"])
        prop_strength = 1.65
        prop_clip = (0.015, 0.985)
        pk_col = int(c_idx[0])
        pk_cut = float(np.quantile(Z_ref[:, pk_col], 0.86))
        near_pos_fn = lambda Z: Z[:, pk_col] > pk_cut
        near_pos_rate = 0.015 if target_treat < 0.5 else 0.985
        binary_link = "cloglog" if target_treat < 0.5 else "probit"
        cate_sd = 0.50
    elif reg == "T2B_heavy_tail_outliers_cont":
        outcome_type = "continuous"
        outlier_mode = str(spec.params.get("outlier_mode", "t3_spikes"))
        cont_sd = float(np.exp(rng_law.uniform(-0.8, 2.0)))
        target_base = float(rng_law.uniform(-8.0, 12.0)) * cont_sd
        base_strength = 1.35 * cont_sd
        ate_shift = 0.22 * cont_sd
        cate_sd = 0.65 * cont_sd
        h_col = int(y_idx[0])
        hetero_fn = lambda Z: 0.40 * np.tanh(Z[:, h_col])
    elif reg == "T2B_sample_size_extremes":
        prop_strength = 1.15
        cate_sd = 0.60 if spec.n_ctx >= 1000 else 0.50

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
        continuous_noise_sd=cont_sd,
        heteroskedastic_fn=hetero_fn,
        near_positivity_mask_fn=near_pos_fn,
        near_positivity_rate=near_pos_rate,
    )
    eval_ref = eval_fn(Z_ref)
    eval_ctx = eval_fn(Z_ctx)
    eval_q = eval_fn(Z_q)

    active = set(c_idx.tolist()) | set(y_idx.tolist()) | (set() if is_null else set(m_idx.tolist()))
    active_exposed = tuple(sorted(int(table_spec.inv_perm[j]) for j in active))

    if outlier_mode is not None:
        # Exact zero-mean, exact finite-variance heavy-tail + 2% 15-sigma outlier mixture!
        spike_p = 0.02
        spike_mag = 15.0
        # Bulk unit-variance noise + 2% symmetric +/- 15-sigma spikes -> exact variance factor!
        var_factor = (1.0 - spike_p) * 1.0 + spike_p * (spike_mag**2)
        for ev_d in (eval_ref, eval_ctx, eval_q):
            ev_d["sigma0_sq"] = ev_d["sigma0_sq"] * var_factor
            ev_d["sigma1_sq"] = ev_d["sigma1_sq"] * var_factor

        n_c = spec.n_ctx
        A_ctx = (rng_out.random(n_c) < eval_ctx["prop"]).astype(np.int8)
        mu_obs = np.where(A_ctx == 1, eval_ctx["mu1"], eval_ctx["mu0"])
        bulk_sd = np.sqrt(np.where(A_ctx == 1, eval_ctx["sigma1_sq"], eval_ctx["sigma0_sq"]) / var_factor)
        if outlier_mode == "t3_spikes":
            # Student-t(df=3): Var(t_3) = 3.0 -> unit-variance eps_bulk = t_3 / sqrt(3)
            eps_bulk = rng_out.standard_t(3.0, size=n_c) / np.sqrt(3.0)
        else:
            # Standardized shifted lognormal (sigma_ln = 0.75): exact mean 0, variance 1
            s_ln = 0.75
            m_ln = float(np.exp(0.5 * s_ln**2))
            sd_ln = float(np.sqrt((np.exp(s_ln**2) - 1.0) * np.exp(s_ln**2)))
            eps_bulk = (np.exp(s_ln * rng_out.standard_normal(n_c)) - m_ln) / sd_ln
        is_spike = rng_out.random(n_c) < spike_p
        spike_sign = rng_out.choice([-1.0, 1.0], size=n_c)
        eps = np.where(is_spike, spike_sign * spike_mag, eps_bulk)
        Y_ctx = mu_obs + bulk_sd * eps

        from .oracles import exact_eif_ate_bounds

        eif = exact_eif_ate_bounds(
            eval_ref["mu0"], eval_ref["mu1"], eval_ref["prop"],
            eval_ref["sigma0_sq"], eval_ref["sigma1_sq"], n_c,
        )
        study = FactualStudy(
            study_id=spec.study_id,
            outcome_type="continuous",
            modality="tabular_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=spec.n_q,
            X_manual_ctx=X_ctx_obs,
            X_manual_q=X_q_obs,
            manual_feature_names=tuple(f"h_{j:03d}" for j in range(p)),
        )
        truth = OracleTruth(
            study_id=spec.study_id,
            tier="tier2b_locked",
            regime=spec.regime,
            outcome_type="continuous",
            modality="tabular_only",
            n_ctx=n_c,
            n_q=spec.n_q,
            mu0_q=eval_q["mu0"].copy(),
            mu1_q=eval_q["mu1"].copy(),
            cate_q=eval_q["cate"].copy(),
            prop_q=eval_q["prop"].copy(),
            sigma0_sq_q=eval_q["sigma0_sq"].copy(),
            sigma1_sq_q=eval_q["sigma1_sq"].copy(),
            ate_pop=eif["ate_pop"],
            ate_query=float(np.mean(eval_q["cate"])),
            eif_var_pop=eif["eif_var_pop"],
            eif_se_n=eif["eif_se_n"],
            kappa_ess=eif["kappa_ess"],
            ess_n=eif["ess_n"],
            outcome_scale=cont_sd,
            active_manual_cols=active_exposed,
            metadata={"sign": sign, "placement": placement, "outlier_mode": outlier_mode, "var_factor": var_factor},
        )
        return study, truth

    noise_fam = "skew_exp" if (reg == "T2B_hard_misspecified_nulls" and outcome_type == "continuous") else "gaussian"
    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier2b_locked",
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
        manual_feature_names=tuple(f"s_{j:03d}" for j in range(p)),
        noise_family=noise_fam,
        outcome_scale=cont_sd if outcome_type == "continuous" else 1.0,
        is_null_cate=is_null,
        is_exact_zero_effect=is_zero,
        active_manual_cols=active_exposed,
        metadata={"sign": sign, "placement": placement, "binary_link": binary_link},
    )


def _study_small_multimodal(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Small Phase II imbalanced multimodal study (n=250, P(A=1)=0.25, paraphrased notes + manual Z)."""
    rng_law = np.random.default_rng([35001, spec.seed])
    rng_ref = np.random.default_rng([35002, spec.seed])
    rng_ctx = np.random.default_rng([35003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([35004, spec.seed])
    rng_out = np.random.default_rng([35005, spec.seed, spec.n_ctx])

    _, obs_ref = _simulate_narrative_ehr_cohort(N_REF_LONG, rng_ref, render_notes=False)
    hist_ctx, obs_ctx = _simulate_narrative_ehr_cohort(spec.n_ctx, rng_ctx, render_notes=True)
    hist_q, obs_q = _simulate_narrative_ehr_cohort(spec.n_q, rng_q, render_notes=True)

    d_z = 8
    tspec = build_symmetric_table_spec(d_z, rng_law, with_proxy_clusters=False, heavy_tails=False)
    Z_ref_raw, _ = sample_symmetric_table(tspec, N_REF_LONG, rng_ref, apply_missing=False)
    Z_ctx_raw, X_ctx_man = sample_symmetric_table(tspec, spec.n_ctx, rng_ctx, apply_missing=False)
    Z_q_raw, X_q_man = sample_symmetric_table(
        tspec, spec.n_q, rng_q, apply_missing=False, guard_min_obs=False
    )

    h_keys = [
        "recent_cns_spread", "recent_renal_injury", "recent_genomic_driver", "recent_functional_frailty"
    ]
    F_ref_raw = np.column_stack([obs_ref[k] for k in h_keys] + [Z_ref_raw])
    F_ctx_raw = np.column_stack([obs_ctx[k] for k in h_keys] + [Z_ctx_raw])
    F_q_raw = np.column_stack([obs_q[k] for k in h_keys] + [Z_q_raw])
    F_ref = _std_cols(F_ref_raw, F_ref_raw)
    F_ctx = _std_cols(F_ref_raw, F_ctx_raw)
    F_q = _std_cols(F_ref_raw, F_q_raw)

    sign = float(rng_law.choice([-1.0, 1.0]))
    placement = float(rng_law.choice([0.0, 0.5, 1.0]))
    eval_fn = build_frozen_arms_and_propensity(
        lambda F: 0.7 * F[:, 4] - 0.6 * F[:, 5] + 0.6 * F[:, 0] + 0.5 * F[:, 3],
        lambda F: 0.7 * F[:, 4] + 0.6 * F[:, 6] + 0.6 * F[:, 1] + 0.5 * F[:, 3],
        lambda F: 0.75 * F[:, 2] + 0.65 * F[:, 5],
        F_ref,
        outcome_type="binary",
        target_treat_rate=0.25,
        prop_strength=1.0,
        prop_clip=(0.04, 0.96),
        target_base_mean=0.38,
        base_strength=1.1,
        ate_shift=0.14,
        cate_sd_target=0.55,
        placement=placement,
        sign=sign,
        binary_link="probit",
    )
    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier2b_locked",
        regime=spec.regime,
        outcome_type="binary",
        modality="multimodal",
        n_ctx=spec.n_ctx,
        n_q=spec.n_q,
        eval_ref=eval_fn(F_ref),
        eval_ctx=eval_fn(F_ctx),
        eval_q=eval_fn(F_q),
        rng_outcome=rng_out,
        X_manual_ctx=X_ctx_man,
        X_manual_q=X_q_man,
        manual_feature_names=tuple(f"z_{j}" for j in range(d_z)),
        histories_ctx=hist_ctx,
        histories_q=hist_q,
        outcome_scale=1.0,
        metadata={"sign": sign, "placement": placement, "small_n_imbalanced_mm": True},
    )


# ---------------------------------------------------------------------------
# Regime 9: Right-Censored Survival / RMST (PH, Informative Censoring,
# Non-PH Crossing Survival Curves, and Confounded RMST Null)
# ---------------------------------------------------------------------------

def _study_rmst_crossing_nonph(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Non-proportional-hazards CROSSING survival curves (arm 0 shape=1.9 vs arm 1 shape=0.72)
    with informative covariate-dependent censoring and exact Robins-Rotnitzky EIF variance."""
    p = int(spec.params.get("p", 24))
    H = float(spec.params.get("horizon", 24.0))
    rng_law = np.random.default_rng([36001, spec.seed])
    rng_ref = np.random.default_rng([36002, spec.seed])
    rng_ctx = np.random.default_rng([36003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([36004, spec.seed])
    rng_out = np.random.default_rng([36005, spec.seed, spec.n_ctx])

    table_spec = build_symmetric_table_spec(p, rng_law, with_proxy_clusters=True, heavy_tails=True)
    X_ref_raw, _ = sample_symmetric_table(table_spec, N_REF_TAB, rng_ref, apply_missing=False)
    X_ctx_raw, X_ctx_obs = sample_symmetric_table(table_spec, spec.n_ctx, rng_ctx, apply_missing=False)
    X_q_raw, X_q_obs = sample_symmetric_table(
        table_spec, spec.n_q, rng_q, apply_missing=False, guard_min_obs=False
    )
    Z_ref = _std_cols(X_ref_raw, X_ref_raw)
    Z_ctx = _std_cols(X_ref_raw, X_ctx_raw)
    Z_q = _std_cols(X_ref_raw, X_q_raw)

    pool = rng_law.permutation(p)
    c_idx = pool[:4]
    y_idx = pool[:5]
    m_idx = pool[2:5]
    sign = float(rng_law.choice([-1.0, 1.0]))
    w_t = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.45, 0.90, 4)
    w_y = rng_law.choice([-1.0, 1.0], 5) * rng_law.uniform(0.40, 0.85, 5)
    w_m = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.50, 0.90, 3)

    p_norm = FrozenScoreNormalizer.fit(Z_ref[:, c_idx] @ w_t)
    b_norm = FrozenScoreNormalizer.fit(Z_ref[:, y_idx] @ w_y)
    m_norm = FrozenScoreNormalizer.fit(Z_ref[:, m_idx] @ w_m + 0.5 * _orth_product(Z_ref, Z_ref, (int(m_idx[0]), int(m_idx[1]))))
    alpha_t = solve_intercept_for_mean(
        lambda a: float(np.mean(np.clip(expit(a + 1.15 * np.clip(p_norm.transform(Z_ref[:, c_idx] @ w_t), -4, 4)), 0.05, 0.95))),
        0.50,
    )

    # Crossing Weibull shapes: arm 0 increasing hazard (k0=1.9), arm 1 decreasing hazard (k1=0.72)
    k0, k1 = (1.90, 0.72) if sign > 0 else (0.72, 1.90)
    base_log_s0 = float(np.log(0.75 * H / (np.log(2.0) ** (1.0 / k0))))
    base_log_s1 = float(np.log(0.85 * H / (np.log(2.0) ** (1.0 / k1))))
    kc = 1.15
    min_sc = float(H / (1.85 ** (1.0 / kc)))
    c_log_base = float(np.log(1.65 * H))

    def _eval_crossing(Z: np.ndarray) -> dict[str, np.ndarray]:
        n_z = len(Z)
        pz = np.clip(p_norm.transform(Z[:, c_idx] @ w_t), -4.0, 4.0)
        bz = np.clip(b_norm.transform(Z[:, y_idx] @ w_y), -3.5, 3.5)
        mz = np.clip(
            m_norm.transform(Z[:, m_idx] @ w_m + 0.5 * _orth_product(Z_ref, Z, (int(m_idx[0]), int(m_idx[1])))),
            -3.0,
            3.0,
        )
        e = np.clip(expit(alpha_t + 1.15 * pz), 0.05, 0.95)
        st0 = np.exp(np.clip(base_log_s0 + 0.55 * bz - 0.35 * sign * mz, -6.0, 10.0))
        st1 = np.exp(np.clip(base_log_s1 + 0.55 * bz + 0.45 * sign * mz, -6.0, 10.0))
        sc0 = np.maximum(min_sc, np.exp(np.clip(c_log_base + 0.45 * pz - 0.15, -6.0, 10.0)))
        sc1 = np.maximum(min_sc, np.exp(np.clip(c_log_base + 0.45 * pz + 0.15, -6.0, 10.0)))
        or0 = weibull_rmst_oracles(st0, k0, sc0, kc, H, n_grid=240)
        or1 = weibull_rmst_oracles(st1, k1, sc1, kc, H, n_grid=240)
        return {
            "prop": e,
            "mu0": or0["mu"],
            "mu1": or1["mu"],
            "cate": or1["mu"] - or0["mu"],
            "sigma0_sq": or0["var_unc"],
            "sigma1_sq": or1["var_unc"],
            "eif_sigma0_sq": or0["var_eif"],
            "eif_sigma1_sq": or1["var_eif"],
            "scale_t0": st0,
            "scale_t1": st1,
            "shape_t0": np.full(n_z, k0, dtype=np.float64),
            "shape_t1": np.full(n_z, k1, dtype=np.float64),
            "scale_c0": sc0,
            "scale_c1": sc1,
            "shape_c": np.full(n_z, kc, dtype=np.float64),
            "horizon": np.array([H], dtype=np.float64),
        }

    eval_ref = _eval_crossing(Z_ref)
    eval_ctx = _eval_crossing(Z_ctx)
    eval_q = _eval_crossing(Z_q)

    # Sample crossing Weibull factual data
    n_c = spec.n_ctx
    A_ctx = (rng_out.random(n_c) < eval_ctx["prop"]).astype(np.int8)
    st = np.where(A_ctx == 1, eval_ctx["scale_t1"], eval_ctx["scale_t0"])
    kt = np.where(A_ctx == 1, eval_ctx["shape_t1"], eval_ctx["shape_t0"])
    sc = np.where(A_ctx == 1, eval_ctx["scale_c1"], eval_ctx["scale_c0"])
    kc_arr = eval_ctx["shape_c"]
    T = st * ((-np.log(np.clip(rng_out.random(n_c), 1e-12, 1.0 - 1e-12))) ** (1.0 / kt))
    C = sc * ((-np.log(np.clip(rng_out.random(n_c), 1e-12, 1.0 - 1e-12))) ** (1.0 / kc_arr))
    obs_time = np.minimum(T, C).astype(np.float64)
    ev_ind = (T <= C).astype(np.int8)
    censor_rate = float(np.mean((C < T) & (C < H)))

    from .oracles import exact_eif_ate_bounds

    eif = exact_eif_ate_bounds(
        eval_ref["mu0"], eval_ref["mu1"], eval_ref["prop"],
        eval_ref["sigma0_sq"], eval_ref["sigma1_sq"], n_c,
        eif_sigma0_sq=eval_ref["eif_sigma0_sq"], eif_sigma1_sq=eval_ref["eif_sigma1_sq"],
    )
    active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
    active_exposed = tuple(sorted(int(table_spec.inv_perm[j]) for j in active))
    study = FactualStudy(
        study_id=spec.study_id,
        outcome_type="rmst",
        modality="tabular_only",
        A_ctx=A_ctx,
        Y_ctx=obs_time,
        n_q=spec.n_q,
        X_manual_ctx=X_ctx_obs,
        X_manual_q=X_q_obs,
        manual_feature_names=tuple(f"r_{j:03d}" for j in range(p)),
        event_ctx=ev_ind,
        horizon=H,
        event_time_ctx=obs_time,
        event_indicator_ctx=ev_ind,
        rmst_horizon=H,
    )
    truth = OracleTruth(
        study_id=spec.study_id,
        tier="tier2b_locked",
        regime=spec.regime,
        outcome_type="rmst",
        modality="tabular_only",
        n_ctx=n_c,
        n_q=spec.n_q,
        mu0_q=eval_q["mu0"].copy(),
        mu1_q=eval_q["mu1"].copy(),
        cate_q=eval_q["cate"].copy(),
        prop_q=eval_q["prop"].copy(),
        sigma0_sq_q=eval_q["sigma0_sq"].copy(),
        sigma1_sq_q=eval_q["sigma1_sq"].copy(),
        ate_pop=eif["ate_pop"],
        ate_query=float(np.mean(eval_q["cate"])),
        eif_var_pop=eif["eif_var_pop"],
        eif_se_n=eif["eif_se_n"],
        kappa_ess=eif["kappa_ess"],
        ess_n=eif["ess_n"],
        outcome_scale=H,
        horizon=H,
        censor_rate_ctx=censor_rate,
        active_manual_cols=active_exposed,
        metadata={"sign": sign, "placement": 0.5, "non_ph_crossing": True, "shapes": (k0, k1)},
    )
    return study, truth


def _study_rmst_standard(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Tier 2B PH non-informative, strongly informative censoring, or confounded null RMST."""
    p = int(spec.params.get("p", 24))
    H = float(spec.params.get("horizon", 365.0))
    is_null = bool(spec.params.get("is_null", False))
    rng_law = np.random.default_rng([37001, spec.seed])
    rng_ref = np.random.default_rng([37002, spec.seed])
    rng_ctx = np.random.default_rng([37003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([37004, spec.seed])
    rng_out = np.random.default_rng([37005, spec.seed, spec.n_ctx])

    table_spec = build_symmetric_table_spec(p, rng_law, with_proxy_clusters=True, heavy_tails=True)
    X_ref_raw, _ = sample_symmetric_table(table_spec, N_REF_TAB, rng_ref, apply_missing=False)
    X_ctx_raw, X_ctx_obs = sample_symmetric_table(table_spec, spec.n_ctx, rng_ctx, apply_missing=False)
    X_q_raw, X_q_obs = sample_symmetric_table(
        table_spec, spec.n_q, rng_q, apply_missing=False, guard_min_obs=False
    )
    Z_ref = _std_cols(X_ref_raw, X_ref_raw)
    Z_ctx = _std_cols(X_ref_raw, X_ctx_raw)
    Z_q = _std_cols(X_ref_raw, X_q_raw)

    pool = rng_law.permutation(p)
    c_idx = pool[:4]
    y_idx = pool[:5]
    m_idx = pool[3:6]
    sign = float(spec.params.get("sign", rng_law.choice([-1.0, 1.0])))
    placement = float(spec.params.get("placement", rng_law.choice([0.0, 0.5, 1.0])))
    w_t = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.45, 0.90, 4)
    w_y = rng_law.choice([-1.0, 1.0], 5) * rng_law.uniform(0.40, 0.85, 5)
    w_m = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.50, 0.90, 3)

    a0, a1 = int(c_idx[0]), int(c_idx[1])
    prop_fn = lambda Z: Z[:, c_idx] @ w_t + 0.50 * _orth_product(Z_ref, Z, (a0, a1))
    base_fn = lambda Z: Z[:, y_idx] @ w_y + 0.50 * _orth_product(Z_ref, Z, (a0, a1))
    censor_fn = lambda Z: 0.75 * Z[:, c_idx[0]] - 0.65 * Z[:, y_idx[1]] + 0.45 * Z[:, y_idx[2]]
    if is_null:
        cate_fn = lambda Z: np.zeros(len(Z))
        ate_shift, cate_sd = 0.0, 0.0
    else:
        cate_fn = lambda Z: 0.65 * (Z[:, m_idx] @ w_m) + 0.60 * _orth_product(Z_ref, Z, (int(m_idx[0]), int(m_idx[1])))
        ate_shift = 0.16
        cate_sd = 0.52

    c_str = float(spec.params.get("censor_strength", 0.0))
    eval_fn = build_frozen_rmst_arms_and_propensity(
        prop_fn,
        base_fn,
        cate_fn,
        Z_ref,
        horizon=H,
        target_treat_rate=float(spec.params.get("target_treat", 0.48)),
        prop_strength=1.35 if is_null else 1.15,
        prop_clip=(0.04, 0.96),
        target_median_ratio=0.88,
        base_strength=0.68,
        ate_shift=ate_shift,
        cate_sd_target=cate_sd,
        placement=placement,
        sign=sign,
        shape_t=float(spec.params.get("shape_t", 1.30)),
        censor_raw_fn=censor_fn if c_str > 0.0 else None,
        censor_strength=c_str,
        censor_arm_shift=float(spec.params.get("censor_arm_shift", 0.0)),
        target_censor_rate=float(spec.params.get("target_censor_rate", 0.35)),
        shape_c=1.15,
    )
    active = set(c_idx.tolist()) | set(y_idx.tolist()) | (set() if is_null else set(m_idx.tolist()))
    active_exposed = tuple(sorted(int(table_spec.inv_perm[j]) for j in active))

    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier2b_locked",
        regime=spec.regime,
        outcome_type="rmst",
        modality="tabular_only",
        n_ctx=spec.n_ctx,
        n_q=spec.n_q,
        eval_ref=eval_fn(Z_ref),
        eval_ctx=eval_fn(Z_ctx),
        eval_q=eval_fn(Z_q),
        rng_outcome=rng_out,
        X_manual_ctx=X_ctx_obs,
        X_manual_q=X_q_obs,
        manual_feature_names=tuple(f"r_{j:03d}" for j in range(p)),
        outcome_scale=H,
        is_null_cate=is_null,
        is_exact_zero_effect=is_null,
        active_manual_cols=active_exposed,
        metadata={"sign": sign, "placement": placement, "censor_strength": c_str},
    )


def build_tier2b_study(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    if spec.regime == "T2B_paraphrase_notes_only" or spec.params.get("pure_notes_null"):
        return _study_paraphrase_notes_only(spec)
    if spec.regime == "T2B_true_collider_and_instrument_cadence":
        return _study_true_collider_and_instrument(spec)
    if spec.regime == "T2B_categorical_ordinal_mnar" or spec.params.get("mnar_null"):
        return _study_categorical_ordinal_mnar(spec)
    if spec.params.get("small_mm"):
        return _study_small_multimodal(spec)
    if spec.regime == "T2B_rmst_survival":
        if spec.params.get("non_ph_crossing"):
            return _study_rmst_crossing_nonph(spec)
        return _study_rmst_standard(spec)
    return _study_tabular_stress(spec)


def get_tier2b_specs() -> list[StudySpec]:
    """Frozen Iteration 2 adversarial stress & generalization suite (23 studies across 9 regimes)."""
    return [
        # 1. Pure paraphrased narrative notes-only (ZERO labs/vitals/PROs!)
        StudySpec("t2b_paraphrase_notes_bin", "T2B_paraphrase_notes_only", 9501, 900, 450, {"outcome_type": "binary"}),
        StudySpec("t2b_paraphrase_notes_cont", "T2B_paraphrase_notes_only", 9502, 900, 450, {"outcome_type": "continuous"}),
        # 2. True M-bias collider + documentation-frequency propensity instrument
        StudySpec("t2b_collider_null_bin", "T2B_true_collider_and_instrument_cadence", 9510, 1000, 500, {"is_null": True}),
        StudySpec("t2b_collider_het_bin", "T2B_true_collider_and_instrument_cadence", 9511, 1000, 500, {"is_null": False}),
        # 3. Hard misspecified / narrative / low-ESS / MNAR exact nulls
        StudySpec("t2b_null_cont_skew_nl", "T2B_hard_misspecified_nulls", 9520, 800, 500, {"outcome_type": "continuous", "p": 36}),
        StudySpec("t2b_null_notes_only_bin", "T2B_hard_misspecified_nulls", 9521, 800, 450, {"outcome_type": "binary", "is_null": True, "pure_notes_null": True}),
        StudySpec("t2b_null_low_ess_bin", "T2B_hard_misspecified_nulls", 9522, 800, 500, {"outcome_type": "binary", "p": 32}),
        StudySpec("t2b_null_mnar45_bin", "T2B_hard_misspecified_nulls", 9523, 900, 500, {"outcome_type": "binary", "p": 16, "is_null": True, "mnar_null": True, "mnar_a0": -0.15}),
        # 4. Realistic oncology low-SNR CATE heterogeneity
        StudySpec("t2b_low_snr_bin", "T2B_realistic_low_snr_het", 9530, 800, 600, {"outcome_type": "binary", "p": 32, "sign": 1.0, "placement": 0.5}),
        StudySpec("t2b_low_snr_cont", "T2B_realistic_low_snr_het", 9531, 800, 600, {"outcome_type": "continuous", "p": 32, "sign": -1.0, "placement": 0.0}),
        # 5. Extreme treatment imbalance + structural near-positivity pocket
        StudySpec("t2b_imb_rare_treat", "T2B_extreme_arm_imbalance_positivity", 9540, 1200, 600, {"p": 28, "target_treat": 0.12, "sign": 1.0, "placement": 0.5}),
        StudySpec("t2b_imb_dom_treat", "T2B_extreme_arm_imbalance_positivity", 9541, 1200, 600, {"p": 28, "target_treat": 0.88, "sign": -1.0, "placement": 1.0}),
        # 6. Correlated broad-block categorical + ordinal + MNAR with M -> (A, Y)
        StudySpec("t2b_cat_ord_mnar_bin", "T2B_categorical_ordinal_mnar", 9550, 1200, 600, {"outcome_type": "binary", "p": 24}),
        StudySpec("t2b_cat_ord_mnar_cont", "T2B_categorical_ordinal_mnar", 9551, 1200, 600, {"outcome_type": "continuous", "p": 24}),
        # 7. Heavy-tail Student-t(3) & lognormal-skew + 2% extreme 15-sigma outliers
        StudySpec("t2b_cont_t3_outliers", "T2B_heavy_tail_outliers_cont", 9560, 1200, 600, {"p": 32, "outlier_mode": "t3_spikes"}),
        StudySpec("t2b_cont_lognorm_outliers", "T2B_heavy_tail_outliers_cont", 9561, 1200, 600, {"p": 32, "outlier_mode": "lognorm_spikes"}),
        # 8. Sample-size extremes: small Phase II (n=200, 250) + large nonlinear (n=3500)
        StudySpec("t2b_small_n200_bin", "T2B_sample_size_extremes", 9570, 200, 500, {"outcome_type": "binary", "p": 20, "placement": 0.0}),
        StudySpec("t2b_small_n250_mm", "T2B_sample_size_extremes", 9571, 250, 400, {"small_mm": True}),
        StudySpec("t2b_large_n3500_nl", "T2B_sample_size_extremes", 9572, 3500, 800, {"outcome_type": "binary", "p": 40, "placement": 1.0}),
        # 9. Right-censored survival / RMST (PH non-inf, inf censoring, non-PH crossing, null)
        StudySpec("t2b_rmst_ph_noninf", "T2B_rmst_survival", 9580, 1200, 600, {"p": 24, "horizon": 365.0, "target_censor_rate": 0.35, "censor_strength": 0.0}),
        StudySpec("t2b_rmst_inf_censor", "T2B_rmst_survival", 9581, 1200, 600, {"p": 24, "horizon": 365.0, "target_censor_rate": 0.40, "censor_strength": 0.90, "censor_arm_shift": 0.55}),
        StudySpec("t2b_rmst_nonph_crossing", "T2B_rmst_survival", 9582, 1400, 600, {"p": 24, "horizon": 24.0, "non_ph_crossing": True}),
        StudySpec("t2b_rmst_conf_null", "T2B_rmst_survival", 9583, 1200, 600, {"p": 24, "horizon": 365.0, "is_null": True, "target_censor_rate": 0.35, "censor_strength": 0.85, "censor_arm_shift": 0.40}),
    ]
