"""=============================================================================
LOCKED TIER 2C: SPECIFICITY-VS-POWER FRONTIER BLIND BENCHMARK SUITE (v2.1)
(STRICTLY BLIND — DO NOT READ, IMPORT, OR TUNE ON!)
=============================================================================

ANTI-CHEATING BOUNDARY:
  Pipeline builders MUST NEVER read, import, inspect, or tune on this module!
  It is invoked ONLY by ``benchmarks.swarm_bench_v1.runner`` (by ``@verifier``)
  on frozen final candidates, and its SHA-256 digest is verified against
  ``tier2c_manifest.json`` before every locked evaluation.

STRUCTURAL DISJOINTNESS FROM TIER 1, TIER 2A & TIER 2B:
  - 100% brand-new seeds (9701..9733) and RNG streams (41001..49005).
  - 100% brand-new Lexicon C (6 distinct oncology narrative domains:
    cardiopulm_toxicity, visceral_burden, immune_biomarker, metabolic_nutritional,
    neuropathy_symptom, coagulopathy_thrombosis; 0% phrase overlap with Tier 1,
    Tier 2A, and Tier 2B).
  - 16 studies specifically probing the specificity-vs-power frontier:
      * 6 Fresh Hard Adversarial Nulls (skewed-exp continuous, t3+15sigma
        outlier continuous, pure notes-only Lexicon C binary, low-ESS P=0.15
        imbalanced binary, true M-bias visit-cadence collider binary, non-PH
        informative-censoring RMST).
      * 10 Fresh Moderate-SNR Heterogeneous Studies (tabular binary w/ 25% MAR
        + exact visible-record Bayes oracle, P=0.85 imbalanced binary, t3+15sigma
        continuous, skewed-lognormal+15sigma continuous, pure Lexicon C notes
        binary & continuous, multimodal Z+H with MAR & cross-modal Z*H modifier,
        Weibull diff-censored RMST H=365, non-PH crossing RMST H=730, delayed-
        effect RMST H=180).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.special import expit

from .dgp_core import (
    FrozenScoreNormalizer,
    assemble_study_and_truth,
    build_frozen_arms_and_propensity,
    build_frozen_rmst_arms_and_propensity,
    build_symmetric_table_spec,
    sample_symmetric_table,
    solve_intercept_for_mean,
)
from .oracles import (
    exact_eif_ate_bounds,
    rmst_survival_and_eif_oracles,
    weibull_rmst_oracles,
)
from .schema import FactualStudy, OracleTruth, PatientHistory, PatientNote
from .tier1_dev import StudySpec, _std_cols

N_REF_TAB = 10_000
N_REF_LONG = 4_000
MANIFEST_PATH = Path(__file__).resolve().with_name("tier2c_manifest.json")


def tier2c_source_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def verify_tier2c_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Missing locked Tier 2C manifest: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    actual = tier2c_source_sha256()
    if manifest.get("tier2c_locked_sha256") != actual:
        raise RuntimeError(
            f"Tier 2C manifest mismatch! Expected {manifest.get('tier2c_locked_sha256')}, got {actual}."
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
# Brand-New Lexicon C (0% phrase overlap with Tier 1 / Tier 2A / Tier 2B!)
# ---------------------------------------------------------------------------

_T2C_NOTE_TYPES: tuple[str, ...] = (
    "inpatient_oncology_consult",
    "infusion_center_clearance",
    "survivorship_review",
    "palliative_triage_note",
)

_T2C_CONCEPTS: dict[str, dict[str, tuple[str, ...]]] = {
    "cardiopulm_toxicity": {
        "affirmed": (
            "Echocardiography documents declining left ventricular systolic contractility with new exertional orthopnea.",
            "Chest tomography confirms bilateral ground-glass interstitial pneumonitis requiring systemic corticosteroids.",
            "Cardio-oncology evaluation identifies treatment-related myocardial strain and falling ejection fraction.",
            "Symptomatic pleural effusion and resting hypoxemia developed alongside worsening pulmonary infiltrates.",
            "Markedly depressed cardiac pumping reserve limits anthracycline or cardiotoxic therapy selection.",
            "Interval pulmonary function testing demonstrates sharp diffusion capacity loss and organizing pneumonitis.",
            "Recurrent paroxysmal atrial fibrillation and elevated natriuretic peptide reflect active cardiac stress.",
            "Pericardial fluid accumulation and bibasilar rales point to ongoing cardiopulmonary decompensation.",
            "Confirmed interstitial lung injury manifesting as persistent dry cough and oxygen desaturation on ambulation.",
            "Progressive right-sided volume overload and diminished ventricular output noted on recent cardiology consult.",
        ),
        "negated": (
            "Left ventricular systolic dysfunction ruled out on recent transthoracic echocardiogram.",
            "Interstitial pneumonitis not seen across serial high-resolution thoracic scans.",
            "Cardiopulmonary decompensation excluded following normal exercise oximetry and chest auscultation.",
            "Myocardial injury appears unlikely given brisk cardiac contractility and normal troponin trend.",
            "No radiographic sign of pulmonary edema, pleural fluid, pericardial thickening, or drug-induced pneumonitis.",
            "Lungs remain crisp bilaterally with oxygen saturation holding solidly at room air.",
            "Cardio-oncology cleared full systemic dosing; ventricular contractility is completely preserved.",
            "Neither exertional hypoxemia nor congestive heart failure was identified on examination.",
            "Thoracic imaging demonstrates clean lung fields; interstitial pneumonitis effectively excluded.",
            "Baseline cardiac ejection fraction stays vigorous without arrhythmia or chest tightness.",
        ),
        "hedged": (
            "Minimal dependent basilar haziness; early subclinical pneumonitis cannot be definitively excluded.",
            "Borderline low-normal ventricular strain of unclear significance; repeat echo scheduled.",
            "Mild episodic dyspnea possibly reflecting seasonal allergy rather than cardiopulmonary toxicity.",
            "Subtle trace pericardial fluid noted incidentally; clinical relevance remains uncertain.",
        ),
    },
    "visceral_burden": {
        "affirmed": (
            "Restaging cross-sectional scan reveals bulky retroperitoneal adenopathy and extensive peritoneal implants.",
            "Widespread osteolytic skeletal lesions and confluent mediastinal lymphadenopathy mark heavy disease load.",
            "Cross-sectional imaging confirms rapid visceral progression across omental caking and pleural surfaces.",
            "High volumetric tumor burden documented with enlarging mesenteric and pelvic nodal conglomerates.",
            "Multifocal visceral metastases involve bilateral adrenal glands and contiguous retroperitoneal nodes.",
            "Marked interval expansion of bulky thoracic and abdominal neoplastic masses observed today.",
            "Diffuse peritoneal carcinomatosis and ascites indicate high-volume systemic disease activity.",
            "Axial skeleton and visceral organs harbor numerous enlarging hypermetabolic tumor deposits.",
            "Confluent hilar and para-aortic masses cause mild extrinsic airway and ureteral displacement.",
            "Substantial radiographic tumor growth across multiple visceral compartments requires prompt escalation.",
        ),
        "negated": (
            "Bulky visceral tumor progression ruled out on dedicated restaging body tomography.",
            "Peritoneal carcinomatosis and confluent nodal conglomerates not seen on interval imaging.",
            "Extensive skeletal or retroperitoneal metastatic burden excluded by whole-body scan.",
            "High-volume visceral disease appears unlikely given minimal subcentimeter residual findings.",
            "No cross-sectional indication of ascites, omental caking, adrenal deposits, or bulky lymphadenopathy.",
            "Restaging chest and abdomen scans demonstrate low-volume quiescent lesions without interval growth.",
            "Oligometastatic profile confirmed; widespread visceral dissemination is completely absent.",
            "Neither enlarging retroperitoneal nodes nor destructive osseous lesions were observed.",
            "Radiology report confirms stable minimal disease burden with visceral spread ruled out.",
            "Body imaging stays reassuringly quiet without bulky thoracic or abdominal tumor masses.",
        ),
        "hedged": (
            "Borderline enlarged mesenteric lymph node; reactive hyperplasia versus early visceral deposit unclear.",
            "Faint skeletal tracer uptake of indeterminate etiology awaiting targeted plain films.",
            "Tiny nonspecific peritoneal stranding; subtle early implant cannot be fully excluded.",
            "Equivocal subcentimeter pleural thickening requiring short-interval restaging follow-up.",
        ),
    },
    "immune_biomarker": {
        "affirmed": (
            "Immunohistochemistry reveals high PD-L1 combined positive score with dense tumor-infiltrating lymphocytes.",
            "Mismatch repair deficiency and elevated tumor mutational burden confirm an immune-inflamed phenotype.",
            "Pathology addendum establishes microsatellite instability high status favoring checkpoint blockade.",
            "Strong interferon-gamma transcriptional signature and brisk CD8 lymphoid infiltration observed.",
            "Biopsy staining demonstrates diffuse PD-L1 membrane positivity across the majority of neoplastic cells.",
            "Hypermutated neoantigen-rich tumor microenvironment strongly predicts immunotherapy responsiveness.",
            "Confirmed loss of mismatch repair proteins with robust peritumoral immune cell activation.",
            "Expanded immune profiling verifies high mutational load and inflamed stromal architecture.",
            "Markedly elevated checkpoint ligand expression documented on central pathology review.",
            "Immune-hot tumor biology clearly established by both immunohistochemical and genomic indices.",
        ),
        "negated": (
            "High PD-L1 ligand expression ruled out; tumor staining returned uniformly below one percent.",
            "Mismatch repair deficiency and microsatellite instability not seen on central pathology assay.",
            "Immune-inflamed microenvironment excluded by desert-like stroma lacking lymphoid infiltrates.",
            "Hypermutated checkpoint-responsive biology appears unlikely given minimal neoantigen burden.",
            "No immunohistochemical evidence of PD-L1 upregulation, mismatch repair loss, or brisk T-cell infiltration.",
            "Microsatellite stable profile confirmed with low tumor mutational burden across the panel.",
            "Immunologically cold tumor architecture noted; checkpoint-sensitizing biomarkers are absent.",
            "Neither elevated mutational load nor high PD-L1 positivity was detected on biopsy.",
            "Intact mismatch repair protein expression with immune-excluded stroma; inflamed phenotype ruled out.",
            "Pathology confirms negative immune checkpoint signature without lymphoid activation.",
        ),
        "hedged": (
            "Patchy focal PD-L1 staining near threshold; true immune-inflamed status remains borderline.",
            "Inadequate archival tissue for full mutational burden quantification; immune profile incomplete.",
            "Equivocal mismatch repair stain on crushed biopsy core awaiting repeat PCR confirmation.",
            "Intermediate lymphoid infiltration of uncertain predictive value for checkpoint response.",
        ),
    },
    "metabolic_nutritional": {
        "affirmed": (
            "Severe malignancy-associated hypercalcemia and dehydration prompted urgent intravenous bisphosphonate.",
            "Profound catabolic anorexia and refractory metabolic acidosis reflect intense paraneoplastic stress.",
            "Recurrent hyponatremia and rapid lean body mass erosion require intensive nutritional supplementation.",
            "Marked lactic acid accumulation and persistent electrolyte derangement complicate outpatient care.",
            "Uncontrolled hypercalcemic episodes accompanied by somnolence and poor enteral fluid intake.",
            "Severe protein-calorie malnutrition documented with plummeting prealbumin and ketonuria.",
            "Symptomatic hypokalemia, hypomagnesemia, and metabolic instability recurred across weekly checks.",
            "Advancing paraneoplastic metabolic derangement limits oral intake to minimal clear liquids.",
            "Substantial catabolic stress with elevated serum calcium and refractory electrolyte wasting.",
            "Dietitian and medical team document acute nutritional failure and unstable acid-base balance.",
        ),
        "negated": (
            "Malignancy-related hypercalcemia ruled out; serum calcium and electrolytes remain well balanced.",
            "Catabolic malnutrition and metabolic acidosis not seen across recent outpatient encounters.",
            "Paraneoplastic electrolyte instability excluded by normal sodium, potassium, and bicarbonate.",
            "Severe nutritional depletion appears unlikely given hearty appetite and steady body weight.",
            "No clinical or metabolic indication of lactic acidosis, hypercalcemia, ketonuria, or enteral failure.",
            "Patient tolerates regular solid meals effortlessly with normal hydration and acid-base balance.",
            "Electrolyte profile stays completely stable; clinically significant malnutrition is absent.",
            "Neither severe hypercalcemia nor symptomatic hyponatremia was encountered during follow-up.",
            "Robust nutritional intake and balanced electrolytes maintained; catabolic failure ruled out.",
            "Dietitian notes healthy caloric consumption without dehydration or metabolic disturbance.",
        ),
        "hedged": (
            "Mild transient dip in serum potassium; dietary variance versus early wasting unclear.",
            "Borderline upper-normal corrected calcium requiring fasting repeat alongside parathyroid assay.",
            "Occasional skipped meals reported, though frank catabolic malnutrition remains uncertain.",
            "Slightly reduced fluid intake over recent days without confirmed electrolyte derangement.",
        ),
    },
    "neuropathy_symptom": {
        "affirmed": (
            "Painful stocking-glove sensory dysesthesia and impaired proprioception cause frequent stumbling.",
            "Progressive distal motor neuropathy interferes with buttoning shirts and fine manual dexterity.",
            "Marked bilateral plantar numbness and neuropathic burning limit safe independent ambulation.",
            "Severe peripheral sensory-motor neuropathy developed with absent ankle reflexes on exam.",
            "Worsening vibratory loss in both feet and tingling fingertips necessitate neurotoxic dose hold.",
            "Debilitating neuropathic paresthesia disrupts sleep despite escalating gabapentinoid therapy.",
            "Objective proprioceptive ataxia and distal weakness confirmed on focused neurologic assessment.",
            "Persistent numbness extending above both ankles raises substantial fall risk at home.",
            "Pronounced sensory neuropathy impairs writing, utensil grip, and uneven-ground balance.",
            "Neurology consult documents grade-three peripheral axonal neuropathy restricting neurotoxic agents.",
        ),
        "negated": (
            "Clinically limiting peripheral neuropathy ruled out; distal sensation and reflexes stay intact.",
            "Stocking-glove dysesthesia or proprioceptive ataxia not seen on neurologic examination.",
            "Motor neuropathy affecting fine manual dexterity excluded by normal grip and gait testing.",
            "Progressive axonal sensory loss appears unlikely given preserved vibration and light touch.",
            "No neurologic sign of plantar numbness, burning paresthesia, foot drop, or proprioceptive deficit.",
            "Patient fastens buttons and walks smoothly with intact distal sensation in hands and feet.",
            "Peripheral nerves remain completely unencumbered; neuropathic toxicity is absent.",
            "Neither painful paresthesia nor balance impairment was reported during clinic review.",
            "Full sensory-motor integrity documented across all four extremities; neuropathy ruled out.",
            "Normal deep tendon reflexes and painless ambulation confirmed without tingling.",
        ),
        "hedged": (
            "Brief cold-induced fingertip tingling; persistent cumulative neuropathy cannot be ruled out.",
            "Subtle intermittent toe paresthesia of uncertain relationship to prior systemic exposure.",
            "Equivocal vibratory threshold shift at the great toes without functional impairment.",
            "Mild occasional foot discomfort possibly orthopedic rather than neuropathic in origin.",
        ),
    },
    "coagulopathy_thrombosis": {
        "affirmed": (
            "Duplex ultrasonography confirms acute proximal lower-extremity deep venous thrombosis requiring anticoagulation.",
            "Computed tomography angiography identifies bilateral segmental pulmonary emboli with mild right heart strain.",
            "Cancer-associated hypercoagulable state manifested as recurrent venous thromboembolism and elevated D-dimer.",
            "Symptomatic unilateral calf swelling and acute thrombotic occlusion documented on vascular study.",
            "Active thromboembolic event and consumptive coagulopathy complicate invasive procedural planning.",
            "Newly diagnosed splanchnic and portal venous thrombus prompted therapeutic low-molecular-weight heparin.",
            "Confirmed submassive pulmonary embolism presenting with pleuritic discomfort and tachycardia.",
            "Prolonged coagulation times and recurrent catheter-related clots signal unstable hemostasis.",
            "High-risk thrombotic burden established across femoral venous system despite prophylactic dosing.",
            "Hematology consult notes progressive malignancy-driven coagulopathy and acute thromboembolism.",
        ),
        "negated": (
            "Acute deep venous thrombosis ruled out on bilateral lower-extremity compression ultrasound.",
            "Pulmonary embolism and active venous thromboembolism not seen on contrast chest angiography.",
            "Consumptive coagulopathy excluded by normal prothrombin time, fibrinogen, and platelet stability.",
            "Cancer-associated thrombotic occlusion appears unlikely given symmetric non-tender calves.",
            "No vascular or laboratory sign of venous clot, pulmonary embolus, hemorrhage, or hypercoagulable crisis.",
            "Compression venous imaging confirms fully patent deep veins without intraluminal thrombus.",
            "Hemostatic parameters stay solidly within normal range; active thrombosis is completely absent.",
            "Neither pleuritic chest pain nor unilateral extremity edema was identified on exam.",
            "Normal coagulation panel and clear vascular ultrasound; thromboembolic disease ruled out.",
            "Uncomplicated hemostasis maintained throughout follow-up without clotting or bleeding events.",
        ),
        "hedged": (
            "Mildly elevated D-dimer without localized swelling; occult venous clot cannot be fully excluded.",
            "Indeterminate subsegmental filling defect on suboptimal contrast bolus; repeat imaging considered.",
            "Trace superficial phlebitis along prior IV site; deeper venous involvement remains uncertain.",
            "Borderline prolonged clotting time awaiting mixing study to exclude laboratory artifact.",
        ),
    },
}

_T2C_BOILERPLATE: tuple[str, ...] = (
    "Advance directive paperwork verified in electronic chart repository during check-in.",
    "Parking validation voucher issued at ambulatory infusion desk prior to departure.",
    "Seasonal influenza immunization counseling provided per institutional guidelines.",
    "Preferred emergency contact telephone number confirmed accurate with patient.",
    "Medication reconciliation list printed and handed to patient at clinic checkout.",
    "Follow-up scheduling request routed electronically to regional care coordinator.",
)

_T2C_DISTRACTORS: tuple[tuple[str, str], ...] = (
    ("podiatry_check", "Routine callus paring performed bilaterally; protective footwear recommendations given."),
    ("audiology_screen", "Mild bilateral high-frequency age-related hearing loss; hearing aid adjustment completed."),
    ("social_work_touchpoint", "Reviewed community transportation grant eligibility and lodging voucher forms."),
    ("ophthalmology_followup", "Stable mild nuclear sclerotic cataracts; annual dilated exam scheduled."),
    ("rheumatology_brief", "Longstanding knee osteoarthritis managed with topical diclofenac gel as needed."),
)


def _simulate_lexicon_c_cohort(
    n: int,
    rng: np.random.Generator,
    *,
    render_notes: bool = True,
    distractor_prob: float = 0.60,
) -> tuple[tuple[PatientHistory, ...], dict[str, np.ndarray]]:
    """Brand-new Lexicon C pure narrative cohort generator (ZERO labs/vitals/PROs)."""
    concept_names = tuple(_T2C_CONCEPTS.keys())
    g_sev = rng.standard_normal(n)
    g_drift = 0.25 * g_sev + np.sqrt(1.0 - 0.0625) * rng.standard_normal(n)

    early_state: dict[str, np.ndarray] = {}
    recent_state: dict[str, np.ndarray] = {}
    delta_state: dict[str, np.ndarray] = {}
    for idx, cname in enumerate(concept_names):
        load_s = -0.15 if cname == "immune_biomarker" else 0.42
        z_early = load_s * g_sev + np.sqrt(1.0 - load_s**2) * rng.standard_normal(n)
        if cname == "immune_biomarker":
            z_recent = z_early.copy()
        else:
            step = 0.42 * g_drift + 0.72 * rng.standard_normal(n)
            z_recent = 0.72 * z_early + 0.69 * step
        thresh = rng.uniform(-0.15, 0.30)
        e_bin = (z_early > thresh).astype(np.float64)
        r_bin = (z_recent > thresh).astype(np.float64)
        early_state[cname] = e_bin
        recent_state[cname] = r_bin
        delta_state[cname] = r_bin - e_bin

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
        n_early = int(rng.integers(2, 4))
        early_days = -np.sort(rng.choice(np.arange(80, 250), size=n_early, replace=False))[::-1]
        n_recent = int(rng.integers(2, 4))
        recent_days = -np.sort(rng.choice(np.arange(1, 26), size=n_recent, replace=False))[::-1]

        for k_v, d in enumerate(early_days):
            parts: list[str] = []
            c_iter = concept_names if k_v == 0 else tuple(rng.choice(concept_names, size=4, replace=False))
            for cname in c_iter:
                bank = _T2C_CONCEPTS[cname]
                if k_v > 0 and rng.random() < 0.12:
                    parts.append(str(rng.choice(bank["hedged"])))
                elif early_state[cname][i] > 0.5:
                    parts.append(str(rng.choice(bank["affirmed"])))
                else:
                    parts.append(str(rng.choice(bank["negated"])))
            parts.append(str(rng.choice(_T2C_BOILERPLATE)))
            notes.append(PatientNote(day=float(d), note_type=str(_T2C_NOTE_TYPES[k_v % len(_T2C_NOTE_TYPES)]), text=" ".join(parts)))

        for k_v, d in enumerate(recent_days):
            parts = []
            c_iter = concept_names if k_v == len(recent_days) - 1 else tuple(rng.choice(concept_names, size=4, replace=False))
            for cname in c_iter:
                bank = _T2C_CONCEPTS[cname]
                if k_v < len(recent_days) - 1 and rng.random() < 0.12:
                    parts.append(str(rng.choice(bank["hedged"])))
                elif recent_state[cname][i] > 0.5:
                    parts.append(str(rng.choice(bank["affirmed"])))
                else:
                    parts.append(str(rng.choice(bank["negated"])))
            parts.append(str(rng.choice(_T2C_BOILERPLATE)))
            notes.append(PatientNote(day=float(d), note_type=str(_T2C_NOTE_TYPES[(k_v + 2) % len(_T2C_NOTE_TYPES)]), text=" ".join(parts)))

        if rng.random() < distractor_prob:
            n_dist = int(rng.integers(1, 3))
            d_days = -np.sort(rng.choice(np.arange(5, 220), size=n_dist, replace=False))[::-1]
            for d in d_days:
                nt, txt = _T2C_DISTRACTORS[int(rng.integers(0, len(_T2C_DISTRACTORS)))]
                notes.append(PatientNote(day=float(d), note_type=nt, text=txt))

        notes.sort(key=lambda nt: nt.day)
        histories.append(PatientHistory(notes=tuple(notes), labs={}, vitals={}, pros={}))

    return tuple(histories), obs


# ---------------------------------------------------------------------------
# Exact Symmetric Block-Gaussian MAR Generator & Closed-Form Conditional Oracle
# ---------------------------------------------------------------------------

def _build_block_mar_spec(p: int, block_size: int, rho: float, rng: np.random.Generator) -> dict[str, Any]:
    """Symmetric block-Gaussian MAR spec with 1 observed anchor per block -> exact MAR
    and exact 0.50 covariate-only missingness/correlation/variance shortcut AUROC."""
    blocks: list[list[int]] = []
    idx = 0
    while idx < p:
        bs = min(block_size, p - idx)
        blocks.append(list(range(idx, idx + bs)))
        idx += bs
    perm = rng.permutation(p)
    inv_perm = np.argsort(perm)
    cov_blocks = []
    chol_blocks = []
    for b in blocks:
        m = len(b)
        S = np.full((m, m), rho, dtype=np.float64)
        np.fill_diagonal(S, 1.0)
        cov_blocks.append(S)
        chol_blocks.append(np.linalg.cholesky(S))
    return {
        "p": p,
        "blocks": blocks,
        "rho": rho,
        "cov_blocks": cov_blocks,
        "chol_blocks": chol_blocks,
        "perm": perm,
        "inv_perm": inv_perm,
    }


def _sample_block_mar(
    mspec: dict[str, Any],
    n: int,
    rng: np.random.Generator,
    *,
    apply_mar: bool = True,
    target_miss_overall: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (X_full_canonical, X_obs_exposed) where missingness depends ONLY on
    each block's always-observed anchor column (exact MAR!)."""
    p = int(mspec["p"])
    Z_all = rng.standard_normal((n, p))
    X_full = np.empty((n, p), dtype=np.float64)
    for b, L in zip(mspec["blocks"], mspec["chol_blocks"]):
        X_full[:, b] = Z_all[:, b] @ L.T
    X_obs = X_full.copy()
    if apply_mar:
        U_all = rng.random((n, p))
        n_anchors = len(mspec["blocks"])
        non_anchor_frac = max((p - n_anchors) / max(p, 1), 1e-6)
        p_non_anchor = float(np.clip(target_miss_overall / non_anchor_frac, 0.05, 0.65))
        # Solve intercept a0 so E[expit(a0 + 0.9 * Z)] == p_non_anchor
        z_grid = np.linspace(-5.0, 5.0, 401)
        w_grid = np.exp(-0.5 * z_grid * z_grid)
        w_grid /= np.sum(w_grid)
        a0 = solve_intercept_for_mean(lambda a: float(np.sum(w_grid * expit(a + 0.9 * z_grid))), p_non_anchor)
        for b in mspec["blocks"]:
            anchor = b[0]
            p_m = expit(a0 + 0.9 * X_full[:, anchor])
            for j in b[1:]:
                mask = U_all[:, j] < p_m
                X_obs[mask, j] = np.nan
    return X_full, X_obs[:, mspec["perm"]]


def _project_mar_visible_oracle(
    mspec: dict[str, Any],
    X_obs_exposed: np.ndarray,
    eval_full_fn: Callable[[np.ndarray], dict[str, np.ndarray]],
    seed_vis: int,
    *,
    n_mc: int = 48,
    extra_obs_mat: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Exact closed-form Gaussian conditional visible-record Bayes projection E[f(X_full) | X_obs].

    Uses row-indexed antithetic RNG streams so row i's oracle is bit-for-bit
    independent of every other query row (exact 0.0 query-batch leakage).
    """
    X_obs_can = X_obs_exposed[:, mspec["inv_perm"]]
    n, p = X_obs_can.shape
    half = max(1, n_mc // 2)
    m_tot = 2 * half
    samples = np.broadcast_to(X_obs_can[None, :, :], (m_tot, n, p)).copy()

    # Precompute Cholesky/gain matrices per (block_idx, pattern) for fast exact sampling
    for b_idx, (b, S) in enumerate(zip(mspec["blocks"], mspec["cov_blocks"])):
        b_arr = np.asarray(b, dtype=np.int64)
        Xb = X_obs_can[:, b_arr]
        obs_mask = np.isfinite(Xb)
        cache: dict[tuple[bool, ...], tuple[list[int], list[int], np.ndarray, np.ndarray]] = {}
        for i in range(n):
            pat = tuple(bool(v) for v in obs_mask[i])
            if all(pat):
                continue
            if pat not in cache:
                o_loc = [j for j, ok in enumerate(pat) if ok]
                m_loc = [j for j, ok in enumerate(pat) if not ok]
                S_oo = S[np.ix_(o_loc, o_loc)]
                S_mo = S[np.ix_(m_loc, o_loc)]
                S_mm = S[np.ix_(m_loc, m_loc)]
                W = S_mo @ np.linalg.inv(S_oo)
                S_cond = 0.5 * ((S_mm - W @ S_mo.T) + (S_mm - W @ S_mo.T).T)
                S_cond[np.diag_indices_from(S_cond)] += 1e-8
                cache[pat] = (o_loc, m_loc, W, np.linalg.cholesky(S_cond))
            o_loc, m_loc, W, L_cond = cache[pat]
            mu_cond = Xb[i, o_loc] @ W.T
            z_half = np.random.default_rng([seed_vis, b_idx, i]).standard_normal((half, len(m_loc)))
            z_anti = np.concatenate([z_half, -z_half], axis=0)
            draws = mu_cond[None, :] + z_anti @ L_cond.T
            for idx_m, loc_m in enumerate(m_loc):
                samples[:, i, b_arr[loc_m]] = draws[:, idx_m]

    flat_x = samples.reshape(m_tot * n, p)
    if extra_obs_mat is not None:
        flat_e = np.tile(extra_obs_mat, (m_tot, 1))
        flat_in = np.hstack([flat_e, flat_x])
    else:
        flat_in = flat_x
    ev = eval_full_fn(flat_in)
    out: dict[str, np.ndarray] = {}
    for k in ("prop", "mu0", "mu1", "cate"):
        out[k] = np.mean(ev[k].reshape(m_tot, n), axis=0)
    out["cate"] = out["mu1"] - out["mu0"]
    out["sigma0_sq"] = np.clip(out["mu0"] * (1.0 - out["mu0"]), 1e-6, 0.25)
    out["sigma1_sq"] = np.clip(out["mu1"] * (1.0 - out["mu1"]), 1e-6, 0.25)
    return out


# ---------------------------------------------------------------------------
# Study Builders for the 5 Tier 2C Regimes (16 Studies Total)
# ---------------------------------------------------------------------------

def _study_tabular_core(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Covers Studies 1, 2, 4, 8, 9, 10 (tabular nulls + imbalanced + heavy-tail/lognorm het)."""
    p = int(spec.params.get("p", 24))
    outcome_type = str(spec.params.get("outcome_type", "binary"))
    is_null = bool(spec.params.get("is_null", False))
    outlier_mode = spec.params.get("outlier_mode")  # None | "t3_spikes" | "lognorm_spikes"
    noise_fam = str(spec.params.get("noise_family", "gaussian"))
    binary_link = str(spec.params.get("binary_link", "logit"))
    target_treat = float(spec.params.get("target_treat", 0.50))
    sign = float(spec.params.get("sign", 1.0))
    placement = float(spec.params.get("placement", 0.5))

    rng_law = np.random.default_rng([41001, spec.seed])
    rng_ref = np.random.default_rng([41002, spec.seed])
    rng_ctx = np.random.default_rng([41003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([41004, spec.seed])
    rng_out = np.random.default_rng([41005, spec.seed, spec.n_ctx])

    tspec = build_symmetric_table_spec(p, rng_law, with_proxy_clusters=True, heavy_tails=True)
    X_ref_raw, _ = sample_symmetric_table(tspec, N_REF_TAB, rng_ref, apply_missing=False)
    X_ctx_raw, X_ctx_obs = sample_symmetric_table(tspec, spec.n_ctx, rng_ctx, apply_missing=False)
    X_q_raw, X_q_obs = sample_symmetric_table(tspec, spec.n_q, rng_q, apply_missing=False, guard_min_obs=False)
    Z_ref = _std_cols(X_ref_raw, X_ref_raw)
    Z_ctx = _std_cols(X_ref_raw, X_ctx_raw)
    Z_q = _std_cols(X_ref_raw, X_q_raw)

    pool = rng_law.permutation(p)
    c_idx = pool[:5]
    y_idx = pool[:6]
    m_idx = pool[2:5]
    w_t = rng_law.choice([-1.0, 1.0], 5) * rng_law.uniform(0.45, 0.85, 5)
    w_y = rng_law.choice([-1.0, 1.0], 6) * rng_law.uniform(0.40, 0.80, 6)
    w_m = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.50, 0.90, 3)

    omega = rng_law.standard_normal((6, 10)) * 0.55
    bias_r = rng_law.uniform(0.0, 2.0 * np.pi, size=10)
    wt_r = rng_law.standard_normal(10)

    a0, a1 = int(c_idx[0]), int(c_idx[1])
    if is_null:
        # Hard P0-2 adversarial null: dominant SHARED nonlinear confounding surface across
        # both propensity & baseline outcome (low linear R^2 <= 0.40, strong aligned corr(e, m0) >= 0.45,
        # large unadjusted bias >= 4*EIF_SE, zero accidental linear sign cancellation).
        a2, a3, a4 = int(c_idx[2]), int(c_idx[3]), int(c_idx[4])
        omega_nl = rng_law.standard_normal((5, 16)) * 0.85
        bias_nl = rng_law.uniform(0.0, 2.0 * np.pi, size=16)
        wt_nl = rng_law.standard_normal(16)
        # Residualize RFF against linear Z[:, c_idx] on Z_ref so shared surface is genuinely nonlinear!
        rff_ref_raw = _rff_surface(Z_ref[:, c_idx], omega_nl, bias_nl, wt_nl)
        des_ref = np.column_stack((np.ones(len(Z_ref)), Z_ref[:, c_idx]))
        beta_rff = np.linalg.lstsq(des_ref, rff_ref_raw, rcond=None)[0]

        def _shared_nl_raw(Z: np.ndarray) -> np.ndarray:
            des = np.column_stack((np.ones(len(Z)), Z[:, c_idx]))
            rff_orth = _rff_surface(Z[:, c_idx], omega_nl, bias_nl, wt_nl) - des @ beta_rff
            quad_c = (Z[:, a0] ** 2 - 1.0) - (Z[:, a2] ** 2 - 1.0)
            return (
                0.85 * _orth_product(Z_ref, Z, (a0, a1))
                + 0.75 * _orth_product(Z_ref, Z, (a1, a2))
                + 0.65 * _orth_product(Z_ref, Z, (a3, a4))
                + 0.55 * quad_c
                + 0.90 * rff_orth
            )

        nl_norm = FrozenScoreNormalizer.fit(_shared_nl_raw(Z_ref))
        lin_norm = FrozenScoreNormalizer.fit(Z_ref[:, c_idx] @ w_t)
        prop_fn = lambda Z: 0.48 * lin_norm.transform(Z[:, c_idx] @ w_t) + 1.05 * nl_norm.transform(_shared_nl_raw(Z)) + 0.25 * _orth_product(Z_ref, Z, (a0, a3))
        base_fn = lambda Z: 0.48 * lin_norm.transform(Z[:, c_idx] @ w_t) + 1.05 * nl_norm.transform(_shared_nl_raw(Z)) + 0.30 * np.sin(1.4 * Z[:, y_idx[5]])
        cate_fn = lambda Z: np.zeros(len(Z))
        ate_shift, cate_sd = 0.0, 0.0
    else:
        prop_fn = lambda Z: Z[:, c_idx] @ w_t + 0.55 * _orth_product(Z_ref, Z, (a0, a1))
        base_fn = lambda Z: Z[:, y_idx] @ w_y + 0.50 * _rff_surface(Z[:, y_idx], omega, bias_r, wt_r)
        cate_fn = lambda Z: 0.70 * (Z[:, m_idx] @ w_m) + 0.55 * _orth_product(Z_ref, Z, (int(m_idx[0]), int(m_idx[1])))
        ate_shift = float(spec.params.get("ate_shift", 0.14 if outcome_type == "binary" else 0.35))
        cate_sd = float(spec.params.get("cate_sd_target", 0.52 if outcome_type == "binary" else 0.55))

    cont_sd = float(spec.params.get("cont_sd", 2.8)) if outcome_type == "continuous" else 1.0
    prop_strength = float(spec.params.get("prop_strength", 1.25))
    prop_clip = (0.02, 0.98) if abs(target_treat - 0.5) >= 0.30 else (0.04, 0.96)
    base_str = float(spec.params.get("base_strength", 1.05))
    if outcome_type == "continuous":
        base_str_eff = base_str * cont_sd
        ate_eff = ate_shift * cont_sd
        cate_eff = cate_sd * cont_sd
        noise_sd_eff = 0.85 * cont_sd if outlier_mode is None else 0.55 * cont_sd
    else:
        base_str_eff = base_str
        ate_eff = ate_shift
        cate_eff = cate_sd
        noise_sd_eff = 1.0

    eval_fn = build_frozen_arms_and_propensity(
        prop_fn,
        base_fn,
        cate_fn,
        Z_ref,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        target_treat_rate=target_treat,
        prop_strength=prop_strength,
        prop_clip=prop_clip,
        target_base_mean=float(spec.params.get("target_base_mean", 0.40)),
        base_strength=base_str_eff,
        ate_shift=ate_eff,
        cate_sd_target=cate_eff,
        placement=placement,
        sign=sign,
        binary_link=binary_link,
        continuous_noise_sd=noise_sd_eff,
    )
    eval_ref, eval_ctx, eval_q = eval_fn(Z_ref), eval_fn(Z_ctx), eval_fn(Z_q)

    active = set(c_idx.tolist()) | set(y_idx.tolist()) | (set() if is_null else set(m_idx.tolist()))
    active_exposed = tuple(sorted(int(tspec.inv_perm[j]) for j in active))

    if outlier_mode is not None:
        assert outcome_type == "continuous"
        n_c = spec.n_ctx
        A_ctx = (rng_out.random(n_c) < eval_ctx["prop"]).astype(np.int8)
        mu_obs = np.where(A_ctx == 1, eval_ctx["mu1"], eval_ctx["mu0"])
        base_sig = np.sqrt(np.where(A_ctx == 1, eval_ctx["sigma1_sq"], eval_ctx["sigma0_sq"]))

        spike_mask = rng_out.random(n_c) < 0.02
        if outlier_mode == "t3_spikes":
            # Student-t(3) (Var=3.0) + 2% symmetric +/-15*sigma spikes -> E[eps]=0, Var=3.0 + 0.02*225 = 7.5
            eps_raw = rng_out.standard_t(df=3.0, size=n_c)
            spike_signs = rng_out.choice([-1.0, 1.0], size=n_c)
            eps = eps_raw + np.where(spike_mask, spike_signs * 15.0, 0.0)
            var_factor = 3.0 + 0.02 * (15.0**2)
        elif outlier_mode == "lognorm_spikes":
            # Unit-variance centered lognormal + 2% +15*sigma right-tail spikes (mean-centered so E[eps]=0!)
            s_ln = 0.85
            ln_mean = float(np.exp(0.5 * s_ln * s_ln))
            ln_sd = float(np.sqrt((np.exp(s_ln * s_ln) - 1.0) * np.exp(s_ln * s_ln)))
            eps_base = (np.exp(s_ln * rng_out.standard_normal(n_c)) - ln_mean) / ln_sd
            # Mean of 0.02 * 15.0 = 0.30; subtract 0.30 so exact E[eps] == 0!
            eps_spike = np.where(spike_mask, 15.0, 0.0) - 0.02 * 15.0
            eps = eps_base + eps_spike
            var_factor = 1.0 + 0.02 * 0.98 * (15.0**2)
        else:
            raise ValueError(outlier_mode)

        Y_ctx = (mu_obs + base_sig * eps).astype(np.float64)
        s0_ref = eval_ref["sigma0_sq"] * var_factor
        s1_ref = eval_ref["sigma1_sq"] * var_factor
        s0_q = eval_q["sigma0_sq"] * var_factor
        s1_q = eval_q["sigma1_sq"] * var_factor
        eif = exact_eif_ate_bounds(eval_ref["mu0"], eval_ref["mu1"], eval_ref["prop"], s0_ref, s1_ref, n_c)

        study = FactualStudy(
            study_id=spec.study_id,
            outcome_type="continuous",
            modality="tabular_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=spec.n_q,
            X_manual_ctx=X_ctx_obs,
            X_manual_q=X_q_obs,
            manual_feature_names=tuple(f"c_{j:03d}" for j in range(p)),
        )
        truth = OracleTruth(
            study_id=spec.study_id,
            tier="tier2c_locked",
            regime=spec.regime,
            outcome_type="continuous",
            modality="tabular_only",
            n_ctx=n_c,
            n_q=spec.n_q,
            mu0_q=eval_q["mu0"].copy(),
            mu1_q=eval_q["mu1"].copy(),
            cate_q=eval_q["cate"].copy(),
            prop_q=eval_q["prop"].copy(),
            sigma0_sq_q=s0_q,
            sigma1_sq_q=s1_q,
            ate_pop=eif["ate_pop"],
            ate_query=float(np.mean(eval_q["cate"])),
            eif_var_pop=eif["eif_var_pop"],
            eif_se_n=eif["eif_se_n"],
            kappa_ess=eif["kappa_ess"],
            ess_n=eif["ess_n"],
            outcome_scale=cont_sd,
            is_null_cate=is_null,
            is_exact_zero_effect=is_null,
            active_manual_cols=active_exposed,
            metadata={"sign": sign, "placement": placement, "outlier_mode": outlier_mode, "var_factor": var_factor},
        )
        return study, truth

    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier2c_locked",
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
        manual_feature_names=tuple(f"c_{j:03d}" for j in range(p)),
        noise_family=noise_fam,
        outcome_scale=cont_sd,
        is_null_cate=is_null,
        is_exact_zero_effect=is_null,
        active_manual_cols=active_exposed,
        metadata={"sign": sign, "placement": placement, "binary_link": binary_link},
    )


def _study_mar_binary_tabular(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Study 7: Moderate-SNR binary tabular (SD(tau)~7-9pp, n=1000, p=16, 25% exact MAR)."""
    p = int(spec.params.get("p", 16))
    sign = float(spec.params.get("sign", 1.0))
    placement = float(spec.params.get("placement", 0.5))

    rng_law = np.random.default_rng([42001, spec.seed])
    rng_ref = np.random.default_rng([42002, spec.seed])
    rng_ctx = np.random.default_rng([42003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([42004, spec.seed])
    rng_out = np.random.default_rng([42005, spec.seed, spec.n_ctx])
    rng_vis = np.random.default_rng([42006, spec.seed])

    mspec = _build_block_mar_spec(p, block_size=4, rho=0.82, rng=rng_law)
    X_ref_full, _ = _sample_block_mar(mspec, N_REF_TAB, rng_ref, apply_mar=False)
    X_ctx_full, X_ctx_obs = _sample_block_mar(mspec, spec.n_ctx, rng_ctx, apply_mar=True, target_miss_overall=0.25)
    X_q_full, X_q_obs = _sample_block_mar(mspec, spec.n_q, rng_q, apply_mar=True, target_miss_overall=0.25)

    pool = rng_law.permutation(p)
    c_idx = pool[:4]
    y_idx = pool[:5]
    m_idx = pool[2:5]
    w_t = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.45, 0.85, 4)
    w_y = rng_law.choice([-1.0, 1.0], 5) * rng_law.uniform(0.40, 0.80, 5)
    w_m = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.50, 0.90, 3)

    eval_fn = build_frozen_arms_and_propensity(
        lambda X: X[:, c_idx] @ w_t + 0.45 * _orth_product(X_ref_full, X, (int(c_idx[0]), int(c_idx[1]))),
        lambda X: X[:, y_idx] @ w_y + 0.45 * np.tanh(X[:, y_idx[0]] * X[:, y_idx[1]]),
        lambda X: 0.75 * (X[:, m_idx] @ w_m) + 0.45 * _orth_product(X_ref_full, X, (int(m_idx[0]), int(m_idx[1]))),
        X_ref_full,
        outcome_type="binary",
        target_treat_rate=0.48,
        prop_strength=1.10,
        prop_clip=(0.05, 0.95),
        target_base_mean=0.40,
        base_strength=1.00,
        ate_shift=0.18,
        cate_sd_target=0.48,
        placement=placement,
        sign=sign,
        binary_link="logit",
    )

    eval_ref = eval_fn(X_ref_full)
    eval_ctx = eval_fn(X_ctx_full)
    eval_q_full = eval_fn(X_q_full)
    eval_q_vis = _project_mar_visible_oracle(mspec, X_q_obs, eval_fn, 42006 + spec.seed, n_mc=48)

    n_c = spec.n_ctx
    A_ctx = (rng_out.random(n_c) < eval_ctx["prop"]).astype(np.int8)
    p_obs = np.where(A_ctx == 1, eval_ctx["mu1"], eval_ctx["mu0"])
    Y_ctx = (rng_out.random(n_c) < p_obs).astype(np.float64)

    # EIF computed on full reference population (and visible-record oracles stored on query)
    eif = exact_eif_ate_bounds(
        eval_ref["mu0"], eval_ref["mu1"], eval_ref["prop"],
        eval_ref["sigma0_sq"], eval_ref["sigma1_sq"], n_c,
    )
    active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
    active_exposed = tuple(sorted(int(mspec["inv_perm"][j]) for j in active))

    study = FactualStudy(
        study_id=spec.study_id,
        outcome_type="binary",
        modality="tabular_only",
        A_ctx=A_ctx,
        Y_ctx=Y_ctx,
        n_q=spec.n_q,
        X_manual_ctx=X_ctx_obs,
        X_manual_q=X_q_obs,
        manual_feature_names=tuple(f"m_{j:03d}" for j in range(p)),
    )
    truth = OracleTruth(
        study_id=spec.study_id,
        tier="tier2c_locked",
        regime=spec.regime,
        outcome_type="binary",
        modality="tabular_only",
        n_ctx=n_c,
        n_q=spec.n_q,
        mu0_q=eval_q_vis["mu0"].copy(),
        mu1_q=eval_q_vis["mu1"].copy(),
        cate_q=eval_q_vis["cate"].copy(),
        prop_q=eval_q_vis["prop"].copy(),
        sigma0_sq_q=eval_q_vis["sigma0_sq"].copy(),
        sigma1_sq_q=eval_q_vis["sigma1_sq"].copy(),
        ate_pop=eif["ate_pop"],
        ate_query=float(np.mean(eval_q_vis["cate"])),
        eif_var_pop=eif["eif_var_pop"],
        eif_se_n=eif["eif_se_n"],
        kappa_ess=eif["kappa_ess"],
        ess_n=eif["ess_n"],
        outcome_scale=1.0,
        mu0_full_q=eval_q_full["mu0"].copy(),
        mu1_full_q=eval_q_full["mu1"].copy(),
        cate_full_q=eval_q_full["cate"].copy(),
        active_manual_cols=active_exposed,
        metadata={"sign": sign, "placement": placement, "mar_missing_rate": 0.25},
    )
    return study, truth


def _study_notes_only_lexicon_c(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Covers Studies 3 (null bin), 11 (het bin), 12 (het cont) — pure Lexicon C notes-only."""
    outcome_type = str(spec.params.get("outcome_type", "binary"))
    is_null = bool(spec.params.get("is_null", False))
    sign = float(spec.params.get("sign", 1.0))
    placement = float(spec.params.get("placement", 0.5))

    rng_law = np.random.default_rng([43001, spec.seed])
    rng_ref = np.random.default_rng([43002, spec.seed])
    rng_ctx = np.random.default_rng([43003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([43004, spec.seed])
    rng_out = np.random.default_rng([43005, spec.seed, spec.n_ctx])

    _, obs_ref = _simulate_lexicon_c_cohort(N_REF_LONG, rng_ref, render_notes=False)
    hist_ctx, obs_ctx = _simulate_lexicon_c_cohort(spec.n_ctx, rng_ctx, render_notes=True)
    hist_q, obs_q = _simulate_lexicon_c_cohort(spec.n_q, rng_q, render_notes=True)

    keys = [
        "recent_cardiopulm_toxicity",
        "recent_visceral_burden",
        "recent_immune_biomarker",
        "recent_metabolic_nutritional",
        "recent_neuropathy_symptom",
        "recent_coagulopathy_thrombosis",
        "delta_cardiopulm_toxicity",
        "delta_visceral_burden",
        "delta_metabolic_nutritional",
    ]
    F_ref_raw = np.column_stack([obs_ref[k] for k in keys])
    F_ctx_raw = np.column_stack([obs_ctx[k] for k in keys])
    F_q_raw = np.column_stack([obs_q[k] for k in keys])
    F_ref = _std_cols(F_ref_raw, F_ref_raw)
    F_ctx = _std_cols(F_ref_raw, F_ctx_raw)
    F_q = _std_cols(F_ref_raw, F_q_raw)

    prop_fn = lambda F: 0.75 * F[:, 0] + 0.65 * F[:, 1] - 0.50 * F[:, 4] + 0.45 * F[:, 6] + 0.40 * F[:, 0] * F[:, 1]
    base_fn = lambda F: 0.70 * F[:, 0] + 0.75 * F[:, 1] + 0.55 * F[:, 3] + 0.50 * F[:, 5] + 0.45 * F[:, 7]
    if is_null:
        cate_fn = lambda F: np.zeros(len(F))
        ate_shift, cate_sd = 0.0, 0.0
    else:
        cate_fn = lambda F: 0.85 * F[:, 2] - 0.55 * F[:, 0] + 0.45 * F[:, 7]
        ate_shift = 0.12 if outcome_type == "binary" else 0.28
        cate_sd = 0.36 if outcome_type == "binary" else 0.48

    cont_sd = 2.6 if outcome_type == "continuous" else 1.0
    eval_fn = build_frozen_arms_and_propensity(
        prop_fn,
        base_fn,
        cate_fn,
        F_ref,
        outcome_type=outcome_type,  # type: ignore[arg-type]
        target_treat_rate=0.46,
        prop_strength=1.30 if is_null else 1.05,
        prop_clip=(0.05, 0.95),
        target_base_mean=0.40,
        base_strength=1.10 * cont_sd,
        ate_shift=ate_shift * cont_sd,
        cate_sd_target=cate_sd * cont_sd,
        placement=placement,
        sign=sign,
        binary_link="probit",
        continuous_noise_sd=0.85 * cont_sd if outcome_type == "continuous" else 1.0,
    )
    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier2c_locked",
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
        noise_family="skew_exp" if (outcome_type == "continuous" and not is_null) else "gaussian",
        outcome_scale=cont_sd,
        is_null_cate=is_null,
        is_exact_zero_effect=is_null,
        metadata={"sign": sign, "placement": placement, "pure_notes_lexicon_c": True},
    )


def _study_collider_cadence_null(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Study 5: True M-bias visit-cadence collider + unmeasured severity binary exact null."""
    rng_ref = np.random.default_rng([44002, spec.seed])
    rng_ctx = np.random.default_rng([44003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([44004, spec.seed])
    rng_out = np.random.default_rng([44005, spec.seed, spec.n_ctx])

    def _draw_collider_cohort(n: int, rng: np.random.Generator, render_notes: bool):
        base_h, obs = _simulate_lexicon_c_cohort(n, rng, render_notes=render_notes, distractor_prob=0.25)
        u_sev = rng.standard_normal(n)  # unmeasured severity driving A & burst cadence
        u_acc = rng.standard_normal(n)  # unmeasured access/utilization driving Y & burst cadence
        u_inst = rng.standard_normal(n)  # pure site-documentation propensity instrument
        burst_score = 0.85 * u_sev + 0.85 * u_acc + 0.65 * u_inst + 0.50 * rng.standard_normal(n)
        n_extra = np.clip(np.round(2.5 * expit(burst_score)).astype(np.int64), 0, 5)
        obs["u_sev"] = u_sev
        obs["u_acc"] = u_acc
        obs["u_inst"] = u_inst
        obs["n_extra_notes"] = n_extra.astype(np.float64)
        if not render_notes:
            return (), obs
        out_h: list[PatientHistory] = []
        for i, h in enumerate(base_h):
            notes = list(h.notes)
            k_ex = int(n_extra[i])
            if k_ex > 0:
                ex_days = -np.sort(rng.choice(np.arange(1, 30), size=k_ex, replace=False))[::-1]
                for d in ex_days:
                    nt, txt = _T2C_DISTRACTORS[int(rng.integers(0, len(_T2C_DISTRACTORS)))]
                    notes.append(PatientNote(day=float(d), note_type=nt, text=txt))
            notes.sort(key=lambda x: x.day)
            out_h.append(PatientHistory(notes=tuple(notes), labs={}, vitals={}, pros={}))
        return tuple(out_h), obs

    _, obs_ref = _draw_collider_cohort(N_REF_LONG, rng_ref, render_notes=False)
    hist_ctx, obs_ctx = _draw_collider_cohort(spec.n_ctx, rng_ctx, render_notes=True)
    hist_q, obs_q = _draw_collider_cohort(spec.n_q, rng_q, render_notes=True)

    # Observed clinical notes confounders + unmeasured M-bias pair (u_sev -> A, u_acc -> Y)
    keys = [
        "recent_cardiopulm_toxicity",
        "recent_visceral_burden",
        "recent_metabolic_nutritional",
        "recent_coagulopathy_thrombosis",
        "u_sev",
        "u_acc",
        "u_inst",
    ]
    F_ref_raw = np.column_stack([obs_ref[k] for k in keys])
    F_ctx_raw = np.column_stack([obs_ctx[k] for k in keys])
    F_q_raw = np.column_stack([obs_q[k] for k in keys])
    F_ref = _std_cols(F_ref_raw, F_ref_raw)
    F_ctx = _std_cols(F_ref_raw, F_ctx_raw)
    F_q = _std_cols(F_ref_raw, F_q_raw)

    # Note: u_sev and u_acc are independent (so unconditioned A _|_ Y | observed clinical notes -> identifiable ATE!),
    # while conditioning on visit-burst cadence opens the M-bias collider path A <- u_sev -> Burst <- u_acc -> Y!
    prop_fn = lambda F: 0.65 * F[:, 0] + 0.55 * F[:, 1] + 0.55 * F[:, 4] + 0.70 * F[:, 6]
    base_fn = lambda F: 0.70 * F[:, 0] + 0.65 * F[:, 1] + 0.50 * F[:, 2] + 0.45 * F[:, 3] + 0.55 * F[:, 5]
    cate_fn = lambda F: np.zeros(len(F))

    eval_fn = build_frozen_arms_and_propensity(
        prop_fn,
        base_fn,
        cate_fn,
        F_ref,
        outcome_type="binary",
        target_treat_rate=0.45,
        prop_strength=1.25,
        prop_clip=(0.04, 0.96),
        target_base_mean=0.38,
        base_strength=1.15,
        ate_shift=0.0,
        cate_sd_target=0.0,
        placement=0.5,
        sign=1.0,
        binary_link="logit",
    )
    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier2c_locked",
        regime=spec.regime,
        outcome_type="binary",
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
        is_null_cate=True,
        is_exact_zero_effect=True,
        metadata={"sign": 1.0, "placement": 0.5, "true_m_bias_collider_null": True},
    )


def _study_multimodal_zxh(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Study 13: Multimodal Z + H (Lexicon C + 25% MAR manual biomarkers + cross-modal Z*H modifier)."""
    d_z = int(spec.params.get("d_z", 10))
    sign = float(spec.params.get("sign", -1.0))
    placement = float(spec.params.get("placement", 1.0))

    rng_law = np.random.default_rng([45001, spec.seed])
    rng_ref = np.random.default_rng([45002, spec.seed])
    rng_ctx = np.random.default_rng([45003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([45004, spec.seed])
    rng_out = np.random.default_rng([45005, spec.seed, spec.n_ctx])
    rng_vis = np.random.default_rng([45006, spec.seed])

    _, obs_ref = _simulate_lexicon_c_cohort(N_REF_LONG, rng_ref, render_notes=False)
    hist_ctx, obs_ctx = _simulate_lexicon_c_cohort(spec.n_ctx, rng_ctx, render_notes=True)
    hist_q, obs_q = _simulate_lexicon_c_cohort(spec.n_q, rng_q, render_notes=True)

    mspec = _build_block_mar_spec(d_z, block_size=5, rho=0.65, rng=rng_law)
    Z_ref_full, _ = _sample_block_mar(mspec, N_REF_LONG, rng_ref, apply_mar=False)
    Z_ctx_full, Z_ctx_obs = _sample_block_mar(mspec, spec.n_ctx, rng_ctx, apply_mar=True, target_miss_overall=0.25)
    Z_q_full, Z_q_obs = _sample_block_mar(mspec, spec.n_q, rng_q, apply_mar=True, target_miss_overall=0.25)

    h_keys = [
        "recent_cardiopulm_toxicity",
        "recent_visceral_burden",
        "recent_immune_biomarker",
        "recent_metabolic_nutritional",
    ]
    H_ref_raw = np.column_stack([obs_ref[k] for k in h_keys])
    H_ctx_raw = np.column_stack([obs_ctx[k] for k in h_keys])
    H_q_raw = np.column_stack([obs_q[k] for k in h_keys])
    H_ref = _std_cols(H_ref_raw, H_ref_raw)
    H_ctx = _std_cols(H_ref_raw, H_ctx_raw)
    H_q = _std_cols(H_ref_raw, H_q_raw)

    F_ref = np.hstack([H_ref, Z_ref_full])
    F_ctx = np.hstack([H_ctx, Z_ctx_full])
    F_q = np.hstack([H_q, Z_q_full])

    z_pool = rng_law.permutation(d_z)
    zc0, zc1, zm0, zm1 = [4 + int(j) for j in z_pool[:4]]

    # Genuine cross-modal Z * H interaction modifier!
    eval_fn = build_frozen_arms_and_propensity(
        lambda F: 0.65 * F[:, 0] + 0.55 * F[:, 1] + 0.65 * F[:, zc0] - 0.55 * F[:, zc1],
        lambda F: 0.65 * F[:, 0] + 0.60 * F[:, 3] + 0.65 * F[:, zc0] + 0.55 * F[:, zm1],
        lambda F: 0.65 * F[:, 2] + 0.55 * F[:, zm0] + 0.70 * (F[:, 2] * F[:, zm0]),
        F_ref,
        outcome_type="binary",
        target_treat_rate=0.48,
        prop_strength=1.05,
        prop_clip=(0.05, 0.95),
        target_base_mean=0.40,
        base_strength=1.05,
        ate_shift=0.14,
        cate_sd_target=0.52,
        placement=placement,
        sign=sign,
        binary_link="logit",
    )

    eval_ref = eval_fn(F_ref)
    eval_ctx = eval_fn(F_ctx)
    eval_q_full = eval_fn(F_q)
    eval_q_vis = _project_mar_visible_oracle(mspec, Z_q_obs, eval_fn, 45006 + spec.seed, n_mc=48, extra_obs_mat=H_q)

    n_c = spec.n_ctx
    A_ctx = (rng_out.random(n_c) < eval_ctx["prop"]).astype(np.int8)
    Y_ctx = (rng_out.random(n_c) < np.where(A_ctx == 1, eval_ctx["mu1"], eval_ctx["mu0"])).astype(np.float64)
    eif = exact_eif_ate_bounds(
        eval_ref["mu0"], eval_ref["mu1"], eval_ref["prop"],
        eval_ref["sigma0_sq"], eval_ref["sigma1_sq"], n_c,
    )
    active_exposed = tuple(sorted(int(mspec["inv_perm"][j]) for j in z_pool[:4]))

    study = FactualStudy(
        study_id=spec.study_id,
        outcome_type="binary",
        modality="multimodal",
        A_ctx=A_ctx,
        Y_ctx=Y_ctx,
        n_q=spec.n_q,
        X_manual_ctx=Z_ctx_obs,
        X_manual_q=Z_q_obs,
        manual_feature_names=tuple(f"z_{j:02d}" for j in range(d_z)),
        histories_ctx=hist_ctx,
        histories_q=hist_q,
    )
    truth = OracleTruth(
        study_id=spec.study_id,
        tier="tier2c_locked",
        regime=spec.regime,
        outcome_type="binary",
        modality="multimodal",
        n_ctx=n_c,
        n_q=spec.n_q,
        mu0_q=eval_q_vis["mu0"].copy(),
        mu1_q=eval_q_vis["mu1"].copy(),
        cate_q=eval_q_vis["cate"].copy(),
        prop_q=eval_q_vis["prop"].copy(),
        sigma0_sq_q=eval_q_vis["sigma0_sq"].copy(),
        sigma1_sq_q=eval_q_vis["sigma1_sq"].copy(),
        ate_pop=eif["ate_pop"],
        ate_query=float(np.mean(eval_q_vis["cate"])),
        eif_var_pop=eif["eif_var_pop"],
        eif_se_n=eif["eif_se_n"],
        kappa_ess=eif["kappa_ess"],
        ess_n=eif["ess_n"],
        outcome_scale=1.0,
        mu0_full_q=eval_q_full["mu0"].copy(),
        mu1_full_q=eval_q_full["mu1"].copy(),
        cate_full_q=eval_q_full["cate"].copy(),
        active_manual_cols=active_exposed,
        metadata={"sign": sign, "placement": placement, "cross_modal_zxh": True},
    )
    return study, truth


def _study_rmst_weibull_or_null(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Covers Study 6 (non-PH informative-censoring RMST null) & Study 14 (Weibull diff-censored RMST het)."""
    p = int(spec.params.get("p", 20))
    H = float(spec.params.get("horizon", 365.0))
    is_null = bool(spec.params.get("is_null", False))
    sign = float(spec.params.get("sign", 1.0))
    placement = float(spec.params.get("placement", 0.5))

    rng_law = np.random.default_rng([46001, spec.seed])
    rng_ref = np.random.default_rng([46002, spec.seed])
    rng_ctx = np.random.default_rng([46003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([46004, spec.seed])
    rng_out = np.random.default_rng([46005, spec.seed, spec.n_ctx])

    tspec = build_symmetric_table_spec(p, rng_law, with_proxy_clusters=True, heavy_tails=True)
    X_ref_raw, _ = sample_symmetric_table(tspec, N_REF_TAB, rng_ref, apply_missing=False)
    X_ctx_raw, X_ctx_obs = sample_symmetric_table(tspec, spec.n_ctx, rng_ctx, apply_missing=False)
    X_q_raw, X_q_obs = sample_symmetric_table(tspec, spec.n_q, rng_q, apply_missing=False, guard_min_obs=False)
    Z_ref = _std_cols(X_ref_raw, X_ref_raw)
    Z_ctx = _std_cols(X_ref_raw, X_ctx_raw)
    Z_q = _std_cols(X_ref_raw, X_q_raw)

    pool = rng_law.permutation(p)
    c_idx, y_idx, m_idx = pool[:4], pool[:5], pool[2:5]
    w_t = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.45, 0.85, 4)
    w_y = rng_law.choice([-1.0, 1.0], 5) * rng_law.uniform(0.40, 0.85, 5)
    w_m = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.50, 0.90, 3)

    a0, a1 = int(c_idx[0]), int(c_idx[1])
    prop_fn = lambda Z: Z[:, c_idx] @ w_t + 0.50 * _orth_product(Z_ref, Z, (a0, a1))
    base_fn = lambda Z: Z[:, y_idx] @ w_y + 0.45 * _orth_product(Z_ref, Z, (a0, a1))
    censor_fn = lambda Z: 0.70 * Z[:, c_idx[0]] - 0.65 * Z[:, y_idx[1]] + 0.45 * Z[:, y_idx[2]]

    if is_null:
        # Non-PH time-varying piecewise hazard identical across both arms (exact null!), with informative arm+X censoring
        p_norm = FrozenScoreNormalizer.fit(prop_fn(Z_ref))
        b_norm = FrozenScoreNormalizer.fit(base_fn(Z_ref))
        c_norm = FrozenScoreNormalizer.fit(censor_fn(Z_ref))
        alpha_t = solve_intercept_for_mean(
            lambda a: float(np.mean(np.clip(expit(a + 1.30 * np.clip(p_norm.transform(prop_fn(Z_ref)), -4, 4)), 0.04, 0.96))),
            0.48,
        )
        t_cut = 120.0
        lam_early_base = 0.0022
        lam_late_base = 0.0010
        u_grid = np.linspace(0.0, H, 241)
        u_early = np.minimum(u_grid, t_cut)[None, :]
        u_late = np.maximum(u_grid - t_cut, 0.0)[None, :]
        kc = 1.15
        min_sc = float(H / (1.85 ** (1.0 / kc)))
        c_base_log = float(np.log(1.45 * H))

        def _eval_nonph_null(Z: np.ndarray) -> dict[str, np.ndarray]:
            pz = np.clip(p_norm.transform(prop_fn(Z)), -4.0, 4.0)
            bz = np.clip(b_norm.transform(base_fn(Z)), -3.5, 3.5)
            cz = np.clip(c_norm.transform(censor_fn(Z)), -3.5, 3.5)
            e = np.clip(expit(alpha_t + 1.30 * pz), 0.04, 0.96)
            # Non-PH: covariate effect shifts between early (<120d) and late (>=120d) hazard!
            l1 = lam_early_base * np.exp(np.clip(-0.75 * bz, -4.0, 4.0))
            l2 = lam_late_base * np.exp(np.clip(-0.35 * bz + 0.35 * np.tanh(pz), -4.0, 4.0))
            S_grid = np.exp(-np.clip(l1[:, None] * u_early + l2[:, None] * u_late, 0.0, 700.0))
            sc0 = np.maximum(min_sc, np.exp(np.clip(c_base_log + 0.65 * cz - 0.25, -6.0, 10.0)))
            sc1 = np.maximum(min_sc, np.exp(np.clip(c_base_log + 0.65 * cz + 0.25, -6.0, 10.0)))
            G0 = np.exp(-np.clip((u_grid[None, :] / sc0[:, None]) ** kc, 0.0, 50.0))
            G1 = np.exp(-np.clip((u_grid[None, :] / sc1[:, None]) ** kc, 0.0, 50.0))
            or0 = rmst_survival_and_eif_oracles(S_grid, G0, u_grid)
            or1 = rmst_survival_and_eif_oracles(S_grid, G1, u_grid)
            return {
                "prop": e,
                "mu0": or0["mu"],
                "mu1": or1["mu"],
                "cate": np.zeros(len(Z), dtype=np.float64),
                "sigma0_sq": or0["var_unc"],
                "sigma1_sq": or1["var_unc"],
                "eif_sigma0_sq": or0["var_eif"],
                "eif_sigma1_sq": or1["var_eif"],
                "l1": l1,
                "l2": l2,
                "sc0": sc0,
                "sc1": sc1,
            }

        eval_ref, eval_ctx, eval_q = _eval_nonph_null(Z_ref), _eval_nonph_null(Z_ctx), _eval_nonph_null(Z_q)
        n_c = spec.n_ctx
        A_ctx = (rng_out.random(n_c) < eval_ctx["prop"]).astype(np.int8)
        E = -np.log(np.clip(rng_out.random(n_c), 1e-12, 1.0 - 1e-12))
        l1_c, l2_c = eval_ctx["l1"], eval_ctx["l2"]
        cut_mass = l1_c * t_cut
        T = np.where(E <= cut_mass, E / l1_c, t_cut + (E - cut_mass) / l2_c)
        sc = np.where(A_ctx == 1, eval_ctx["sc1"], eval_ctx["sc0"])
        C = sc * ((-np.log(np.clip(rng_out.random(n_c), 1e-12, 1.0 - 1e-12))) ** (1.0 / kc))
        obs_time = np.minimum(T, C).astype(np.float64)
        ev_ind = (T <= C).astype(np.int8)
        censor_rate = float(np.mean((C < T) & (C < H)))
        eif = exact_eif_ate_bounds(
            eval_ref["mu0"], eval_ref["mu1"], eval_ref["prop"],
            eval_ref["sigma0_sq"], eval_ref["sigma1_sq"], n_c,
            eif_sigma0_sq=eval_ref["eif_sigma0_sq"], eif_sigma1_sq=eval_ref["eif_sigma1_sq"],
        )
        active = set(c_idx.tolist()) | set(y_idx.tolist())
        active_exposed = tuple(sorted(int(tspec.inv_perm[j]) for j in active))
        study = FactualStudy(
            study_id=spec.study_id,
            outcome_type="rmst",
            modality="tabular_only",
            A_ctx=A_ctx,
            Y_ctx=obs_time,
            n_q=spec.n_q,
            X_manual_ctx=X_ctx_obs,
            X_manual_q=X_q_obs,
            manual_feature_names=tuple(f"s_{j:03d}" for j in range(p)),
            event_ctx=ev_ind,
            horizon=H,
            event_time_ctx=obs_time,
            event_indicator_ctx=ev_ind,
            rmst_horizon=H,
        )
        truth = OracleTruth(
            study_id=spec.study_id,
            tier="tier2c_locked",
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
            ate_pop=0.0,
            ate_query=0.0,
            eif_var_pop=eif["eif_var_pop"],
            eif_se_n=eif["eif_se_n"],
            kappa_ess=eif["kappa_ess"],
            ess_n=eif["ess_n"],
            outcome_scale=H,
            horizon=H,
            censor_rate_ctx=censor_rate,
            is_null_cate=True,
            is_exact_zero_effect=True,
            active_manual_cols=active_exposed,
            metadata={"sign": 1.0, "placement": 0.5, "non_ph_piecewise_null": True},
        )
        return study, truth

    # Study 14: Moderate-SNR Weibull RMST with 35% arm-differential + covariate-dependent censoring
    cate_fn = lambda Z: 0.70 * (Z[:, m_idx] @ w_m) + 0.50 * _orth_product(Z_ref, Z, (int(m_idx[0]), int(m_idx[1])))
    eval_fn = build_frozen_rmst_arms_and_propensity(
        prop_fn,
        base_fn,
        cate_fn,
        Z_ref,
        horizon=H,
        target_treat_rate=0.48,
        prop_strength=1.10,
        prop_clip=(0.05, 0.95),
        target_median_ratio=0.85,
        base_strength=0.65,
        ate_shift=0.14,
        cate_sd_target=0.44,
        placement=placement,
        sign=sign,
        shape_t=1.35,
        censor_raw_fn=censor_fn,
        censor_strength=0.75,
        censor_arm_shift=0.45,
        target_censor_rate=0.35,
        shape_c=1.15,
    )
    active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
    active_exposed = tuple(sorted(int(tspec.inv_perm[j]) for j in active))
    return assemble_study_and_truth(
        study_id=spec.study_id,
        tier="tier2c_locked",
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
        manual_feature_names=tuple(f"s_{j:03d}" for j in range(p)),
        outcome_scale=H,
        active_manual_cols=active_exposed,
        metadata={"sign": sign, "placement": placement, "weibull_diff35": True},
    )


def _study_rmst_crossing_730(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Study 15: Non-PH crossing-curves moderate-SNR RMST (H=730, ~30% cov-dep censoring)."""
    p = int(spec.params.get("p", 20))
    H = float(spec.params.get("horizon", 730.0))
    sign = float(spec.params.get("sign", -1.0))
    placement = float(spec.params.get("placement", 0.0))

    rng_law = np.random.default_rng([47001, spec.seed])
    rng_ref = np.random.default_rng([47002, spec.seed])
    rng_ctx = np.random.default_rng([47003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([47004, spec.seed])
    rng_out = np.random.default_rng([47005, spec.seed, spec.n_ctx])

    tspec = build_symmetric_table_spec(p, rng_law, with_proxy_clusters=True, heavy_tails=True)
    X_ref_raw, _ = sample_symmetric_table(tspec, N_REF_TAB, rng_ref, apply_missing=False)
    X_ctx_raw, X_ctx_obs = sample_symmetric_table(tspec, spec.n_ctx, rng_ctx, apply_missing=False)
    X_q_raw, X_q_obs = sample_symmetric_table(tspec, spec.n_q, rng_q, apply_missing=False, guard_min_obs=False)
    Z_ref = _std_cols(X_ref_raw, X_ref_raw)
    Z_ctx = _std_cols(X_ref_raw, X_ctx_raw)
    Z_q = _std_cols(X_ref_raw, X_q_raw)

    pool = rng_law.permutation(p)
    c_idx, y_idx, m_idx = pool[:4], pool[:5], pool[2:5]
    w_t = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.45, 0.85, 4)
    w_y = rng_law.choice([-1.0, 1.0], 5) * rng_law.uniform(0.40, 0.85, 5)
    w_m = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.50, 0.90, 3)

    p_norm = FrozenScoreNormalizer.fit(Z_ref[:, c_idx] @ w_t)
    b_norm = FrozenScoreNormalizer.fit(Z_ref[:, y_idx] @ w_y)
    m_raw_fn = lambda Z: Z[:, m_idx] @ w_m + 0.45 * _orth_product(Z_ref, Z, (int(m_idx[0]), int(m_idx[1])))
    m_norm = FrozenScoreNormalizer.fit(m_raw_fn(Z_ref))
    alpha_t = solve_intercept_for_mean(
        lambda a: float(np.mean(np.clip(expit(a + 1.10 * np.clip(p_norm.transform(Z_ref[:, c_idx] @ w_t), -4, 4)), 0.05, 0.95))),
        0.50,
    )

    k0, k1 = (1.85, 0.76) if sign > 0 else (0.76, 1.85)
    base_log_s0 = float(np.log(0.76 * H / (np.log(2.0) ** (1.0 / k0))))
    base_log_s1 = float(np.log(0.84 * H / (np.log(2.0) ** (1.0 / k1))))
    kc = 1.15
    min_sc = float(H / (1.85 ** (1.0 / kc)))
    c_log_base = float(np.log(1.90 * H))  # ~30% censoring before H=730

    def _eval(Z: np.ndarray) -> dict[str, np.ndarray]:
        pz = np.clip(p_norm.transform(Z[:, c_idx] @ w_t), -4.0, 4.0)
        bz = np.clip(b_norm.transform(Z[:, y_idx] @ w_y), -3.5, 3.5)
        mz = np.clip(m_norm.transform(m_raw_fn(Z)), -3.0, 3.0)
        e = np.clip(expit(alpha_t + 1.10 * pz), 0.05, 0.95)
        tau_s = 0.42 * sign * mz
        st0 = np.exp(np.clip(base_log_s0 + 0.55 * bz - placement * tau_s, -6.0, 11.0))
        st1 = np.exp(np.clip(base_log_s1 + 0.55 * bz + (1.0 - placement) * tau_s, -6.0, 11.0))
        sc = np.maximum(min_sc, np.exp(np.clip(c_log_base + 0.55 * pz, -6.0, 11.0)))
        or0 = weibull_rmst_oracles(st0, k0, sc, kc, H, n_grid=240)
        or1 = weibull_rmst_oracles(st1, k1, sc, kc, H, n_grid=240)
        return {
            "prop": e,
            "mu0": or0["mu"],
            "mu1": or1["mu"],
            "cate": or1["mu"] - or0["mu"],
            "sigma0_sq": or0["var_unc"],
            "sigma1_sq": or1["var_unc"],
            "eif_sigma0_sq": or0["var_eif"],
            "eif_sigma1_sq": or1["var_eif"],
            "st0": st0,
            "st1": st1,
            "sc": sc,
        }

    eval_ref, eval_ctx, eval_q = _eval(Z_ref), _eval(Z_ctx), _eval(Z_q)
    n_c = spec.n_ctx
    A_ctx = (rng_out.random(n_c) < eval_ctx["prop"]).astype(np.int8)
    st = np.where(A_ctx == 1, eval_ctx["st1"], eval_ctx["st0"])
    kt = np.where(A_ctx == 1, k1, k0)
    T = st * ((-np.log(np.clip(rng_out.random(n_c), 1e-12, 1.0 - 1e-12))) ** (1.0 / kt))
    C = eval_ctx["sc"] * ((-np.log(np.clip(rng_out.random(n_c), 1e-12, 1.0 - 1e-12))) ** (1.0 / kc))
    obs_time = np.minimum(T, C).astype(np.float64)
    ev_ind = (T <= C).astype(np.int8)
    censor_rate = float(np.mean((C < T) & (C < H)))

    eif = exact_eif_ate_bounds(
        eval_ref["mu0"], eval_ref["mu1"], eval_ref["prop"],
        eval_ref["sigma0_sq"], eval_ref["sigma1_sq"], n_c,
        eif_sigma0_sq=eval_ref["eif_sigma0_sq"], eif_sigma1_sq=eval_ref["eif_sigma1_sq"],
    )
    active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
    active_exposed = tuple(sorted(int(tspec.inv_perm[j]) for j in active))

    study = FactualStudy(
        study_id=spec.study_id,
        outcome_type="rmst",
        modality="tabular_only",
        A_ctx=A_ctx,
        Y_ctx=obs_time,
        n_q=spec.n_q,
        X_manual_ctx=X_ctx_obs,
        X_manual_q=X_q_obs,
        manual_feature_names=tuple(f"s_{j:03d}" for j in range(p)),
        event_ctx=ev_ind,
        horizon=H,
        event_time_ctx=obs_time,
        event_indicator_ctx=ev_ind,
        rmst_horizon=H,
    )
    truth = OracleTruth(
        study_id=spec.study_id,
        tier="tier2c_locked",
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
        metadata={"sign": sign, "placement": placement, "non_ph_crossing_730": True, "shapes": (k0, k1)},
    )
    return study, truth


def _study_rmst_delayed_180(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    """Study 16: Delayed-effect moderate-SNR RMST (H=180, t_delay=45d, ~40% indep censoring)."""
    p = int(spec.params.get("p", 20))
    H = float(spec.params.get("horizon", 180.0))
    t_delay = 45.0
    sign = float(spec.params.get("sign", 1.0))
    placement = float(spec.params.get("placement", 1.0))

    rng_law = np.random.default_rng([48001, spec.seed])
    rng_ref = np.random.default_rng([48002, spec.seed])
    rng_ctx = np.random.default_rng([48003, spec.seed, spec.n_ctx])
    rng_q = np.random.default_rng([48004, spec.seed])
    rng_out = np.random.default_rng([48005, spec.seed, spec.n_ctx])

    tspec = build_symmetric_table_spec(p, rng_law, with_proxy_clusters=True, heavy_tails=True)
    X_ref_raw, _ = sample_symmetric_table(tspec, N_REF_TAB, rng_ref, apply_missing=False)
    X_ctx_raw, X_ctx_obs = sample_symmetric_table(tspec, spec.n_ctx, rng_ctx, apply_missing=False)
    X_q_raw, X_q_obs = sample_symmetric_table(tspec, spec.n_q, rng_q, apply_missing=False, guard_min_obs=False)
    Z_ref = _std_cols(X_ref_raw, X_ref_raw)
    Z_ctx = _std_cols(X_ref_raw, X_ctx_raw)
    Z_q = _std_cols(X_ref_raw, X_q_raw)

    pool = rng_law.permutation(p)
    c_idx, y_idx, m_idx = pool[:4], pool[:5], pool[2:5]
    w_t = rng_law.choice([-1.0, 1.0], 4) * rng_law.uniform(0.45, 0.85, 4)
    w_y = rng_law.choice([-1.0, 1.0], 5) * rng_law.uniform(0.40, 0.85, 5)
    w_m = rng_law.choice([-1.0, 1.0], 3) * rng_law.uniform(0.50, 0.90, 3)

    p_norm = FrozenScoreNormalizer.fit(Z_ref[:, c_idx] @ w_t)
    b_norm = FrozenScoreNormalizer.fit(Z_ref[:, y_idx] @ w_y)
    m_raw_fn = lambda Z: Z[:, m_idx] @ w_m + 0.45 * _orth_product(Z_ref, Z, (int(m_idx[0]), int(m_idx[1])))
    m_norm = FrozenScoreNormalizer.fit(m_raw_fn(Z_ref))
    alpha_t = solve_intercept_for_mean(
        lambda a: float(np.mean(np.clip(expit(a + 1.10 * np.clip(p_norm.transform(Z_ref[:, c_idx] @ w_t), -4, 4)), 0.05, 0.95))),
        0.50,
    )

    u_grid = np.linspace(0.0, H, 241)
    u_early = np.minimum(u_grid, t_delay)[None, :]
    u_late = np.maximum(u_grid - t_delay, 0.0)[None, :]
    lam_base = float(np.log(2.0) / (0.85 * H))
    lam_c = float(-np.log(0.52) / H)  # ~40% independent exponential censoring before H=180

    def _eval(Z: np.ndarray) -> dict[str, np.ndarray]:
        pz = np.clip(p_norm.transform(Z[:, c_idx] @ w_t), -4.0, 4.0)
        bz = np.clip(b_norm.transform(Z[:, y_idx] @ w_y), -3.5, 3.5)
        mz = np.clip(m_norm.transform(m_raw_fn(Z)), -3.0, 3.0)
        e = np.clip(expit(alpha_t + 1.10 * pz), 0.05, 0.95)

        # Shared early hazard before t_delay=45d; delayed heterogeneous separation ONLY for t > 45d!
        l_early = lam_base * np.exp(np.clip(0.55 * bz, -4.0, 4.0))
        delta_late = sign * (0.28 + 0.72 * mz)
        l0_late = lam_base * np.exp(np.clip(0.55 * bz + placement * delta_late, -4.0, 4.0))
        l1_late = lam_base * np.exp(np.clip(0.55 * bz - (1.0 - placement) * delta_late, -4.0, 4.0))

        S0 = np.exp(-np.clip(l_early[:, None] * u_early + l0_late[:, None] * u_late, 0.0, 700.0))
        S1 = np.exp(-np.clip(l_early[:, None] * u_early + l1_late[:, None] * u_late, 0.0, 700.0))
        G = np.broadcast_to(np.exp(-lam_c * u_grid)[None, :], S0.shape)
        or0 = rmst_survival_and_eif_oracles(S0, G, u_grid)
        or1 = rmst_survival_and_eif_oracles(S1, G, u_grid)
        return {
            "prop": e,
            "mu0": or0["mu"],
            "mu1": or1["mu"],
            "cate": or1["mu"] - or0["mu"],
            "sigma0_sq": or0["var_unc"],
            "sigma1_sq": or1["var_unc"],
            "eif_sigma0_sq": or0["var_eif"],
            "eif_sigma1_sq": or1["var_eif"],
            "l_early": l_early,
            "l0_late": l0_late,
            "l1_late": l1_late,
        }

    eval_ref, eval_ctx, eval_q = _eval(Z_ref), _eval(Z_ctx), _eval(Z_q)
    n_c = spec.n_ctx
    A_ctx = (rng_out.random(n_c) < eval_ctx["prop"]).astype(np.int8)
    E = -np.log(np.clip(rng_out.random(n_c), 1e-12, 1.0 - 1e-12))
    le = eval_ctx["l_early"]
    ll = np.where(A_ctx == 1, eval_ctx["l1_late"], eval_ctx["l0_late"])
    cut_m = le * t_delay
    T = np.where(E <= cut_m, E / le, t_delay + (E - cut_m) / ll)
    C = -np.log(np.clip(rng_out.random(n_c), 1e-12, 1.0 - 1e-12)) / lam_c
    obs_time = np.minimum(T, C).astype(np.float64)
    ev_ind = (T <= C).astype(np.int8)
    censor_rate = float(np.mean((C < T) & (C < H)))

    eif = exact_eif_ate_bounds(
        eval_ref["mu0"], eval_ref["mu1"], eval_ref["prop"],
        eval_ref["sigma0_sq"], eval_ref["sigma1_sq"], n_c,
        eif_sigma0_sq=eval_ref["eif_sigma0_sq"], eif_sigma1_sq=eval_ref["eif_sigma1_sq"],
    )
    active = set(c_idx.tolist()) | set(y_idx.tolist()) | set(m_idx.tolist())
    active_exposed = tuple(sorted(int(tspec.inv_perm[j]) for j in active))

    study = FactualStudy(
        study_id=spec.study_id,
        outcome_type="rmst",
        modality="tabular_only",
        A_ctx=A_ctx,
        Y_ctx=obs_time,
        n_q=spec.n_q,
        X_manual_ctx=X_ctx_obs,
        X_manual_q=X_q_obs,
        manual_feature_names=tuple(f"s_{j:03d}" for j in range(p)),
        event_ctx=ev_ind,
        horizon=H,
        event_time_ctx=obs_time,
        event_indicator_ctx=ev_ind,
        rmst_horizon=H,
    )
    truth = OracleTruth(
        study_id=spec.study_id,
        tier="tier2c_locked",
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
        metadata={"sign": sign, "placement": placement, "delayed_rmst_180": True, "t_delay": t_delay},
    )
    return study, truth


def build_tier2c_study(spec: StudySpec) -> tuple[FactualStudy, OracleTruth]:
    sid = spec.study_id
    if sid == "t2c_het_mod_snr_bin_mar":
        return _study_mar_binary_tabular(spec)
    if sid in ("t2c_null_notes_only_bin", "t2c_het_notes_only_bin", "t2c_het_notes_only_cont"):
        return _study_notes_only_lexicon_c(spec)
    if sid == "t2c_null_collider_cadence_bin":
        return _study_collider_cadence_null(spec)
    if sid == "t2c_het_multimodal_zxh_bin":
        return _study_multimodal_zxh(spec)
    if sid in ("t2c_null_rmst_nonph_inf", "t2c_het_rmst_weibull_diff35"):
        return _study_rmst_weibull_or_null(spec)
    if sid == "t2c_het_rmst_nonph_crossing_730":
        return _study_rmst_crossing_730(spec)
    if sid == "t2c_het_rmst_delayed_180":
        return _study_rmst_delayed_180(spec)
    return _study_tabular_core(spec)


def get_tier2c_specs() -> list[StudySpec]:
    """Frozen Specificity-vs-Power Frontier Blind Suite (16 studies: 6 hard nulls + 10 mod-SNR het)."""
    return [
        # --- 6 Fresh Hard Adversarial Nulls ---
        StudySpec("t2c_null_cont_skew_exp", "T2C_adversarial_nulls_cont", 9701, 1000, 500, {"outcome_type": "continuous", "p": 28, "is_null": True, "noise_family": "skew_exp", "prop_strength": 1.25}),
        StudySpec("t2c_null_cont_t3_outliers", "T2C_adversarial_nulls_cont", 9702, 1000, 500, {"outcome_type": "continuous", "p": 28, "is_null": True, "outlier_mode": "t3_spikes", "prop_strength": 1.25}),
        StudySpec("t2c_null_notes_only_bin", "T2C_adversarial_nulls_bin_rmst", 9703, 900, 450, {"outcome_type": "binary", "is_null": True}),
        StudySpec("t2c_null_low_ess_imb_bin", "T2C_adversarial_nulls_bin_rmst", 9704, 800, 500, {"outcome_type": "binary", "p": 24, "is_null": True, "target_treat": 0.15, "prop_strength": 1.55, "binary_link": "cloglog"}),
        StudySpec("t2c_null_collider_cadence_bin", "T2C_adversarial_nulls_bin_rmst", 9705, 1000, 500, {"outcome_type": "binary", "is_null": True}),
        StudySpec("t2c_null_rmst_nonph_inf", "T2C_adversarial_nulls_bin_rmst", 9706, 900, 500, {"outcome_type": "rmst", "p": 20, "horizon": 365.0, "is_null": True}),
        # --- 10 Fresh Moderate-SNR Heterogeneous Studies (5 pos / 5 neg; placements {0.0, 0.5, 1.0}) ---
        StudySpec("t2c_het_mod_snr_bin_mar", "T2C_mod_snr_tabular_het", 9711, 1000, 600, {"outcome_type": "binary", "p": 16, "sign": 1.0, "placement": 0.5}),
        StudySpec("t2c_het_imb85_bin", "T2C_mod_snr_tabular_het", 9712, 1200, 600, {"outcome_type": "binary", "p": 24, "target_treat": 0.85, "prop_strength": 1.15, "binary_link": "probit", "cate_sd_target": 0.40, "sign": -1.0, "placement": 1.0}),
        StudySpec("t2c_het_cont_t3_outliers", "T2C_mod_snr_tabular_het", 9713, 1000, 600, {"outcome_type": "continuous", "p": 24, "outlier_mode": "t3_spikes", "cate_sd_target": 0.54, "sign": 1.0, "placement": 0.0}),
        StudySpec("t2c_het_cont_lognorm_outliers", "T2C_mod_snr_tabular_het", 9714, 1000, 600, {"outcome_type": "continuous", "p": 24, "outlier_mode": "lognorm_spikes", "cate_sd_target": 0.56, "sign": -1.0, "placement": 0.5}),
        StudySpec("t2c_het_notes_only_bin", "T2C_mod_snr_notes_multimodal_het", 9721, 1000, 500, {"outcome_type": "binary", "sign": 1.0, "placement": 0.5}),
        StudySpec("t2c_het_notes_only_cont", "T2C_mod_snr_notes_multimodal_het", 9722, 1000, 500, {"outcome_type": "continuous", "sign": -1.0, "placement": 0.0}),
        StudySpec("t2c_het_multimodal_zxh_bin", "T2C_mod_snr_notes_multimodal_het", 9723, 1000, 500, {"outcome_type": "binary", "d_z": 10, "sign": -1.0, "placement": 1.0}),
        StudySpec("t2c_het_rmst_weibull_diff35", "T2C_mod_snr_rmst_het", 9731, 900, 500, {"outcome_type": "rmst", "p": 20, "horizon": 365.0, "sign": 1.0, "placement": 0.5}),
        StudySpec("t2c_het_rmst_nonph_crossing_730", "T2C_mod_snr_rmst_het", 9732, 1000, 500, {"outcome_type": "rmst", "p": 20, "horizon": 730.0, "sign": -1.0, "placement": 0.0}),
        StudySpec("t2c_het_rmst_delayed_180", "T2C_mod_snr_rmst_het", 9733, 900, 500, {"outcome_type": "rmst", "p": 20, "horizon": 180.0, "sign": 1.0, "placement": 1.0}),
    ]
