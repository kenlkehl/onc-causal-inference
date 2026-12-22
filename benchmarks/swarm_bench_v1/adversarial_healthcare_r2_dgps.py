"""Round 2 Adversarial Messy-Healthcare DGPs for UnifiedCausalPipelineV35 (+ Lexical + NumKM + Sharp MIL).

Introduces 6 genuinely NEW real-world clinical EHR causal mechanism families (not surface
rewordings of Round 1) with EXACT ground-truth potential outcomes (``true_prop``,
``true_y0``, ``true_y1``, ``true_ite``, exact piecewise-exponential RMST & Robins-Rotnitzky
EIF variance, exact MAR Schur complements) and strict ``dev`` vs ``sealed_eval`` anti-overfitting
hygiene:

1. ``r2_01_midhistory_crisis_recovery_text_bin`` (pure notes-only, binary, identifiable):
   Transient mid-history acute toxicity crisis + prose ALT peak / ANC nadir occurring strictly
   in mid-chart notes, followed by full recovery so earliest baseline AND final pre-index notes
   both report identical clean/recovered status — exposes over-reliance on ``last_note`` or
   ``last - first`` temporal heuristics.
2. ``r2_02_strong_indication_weak_overlap_bin`` (multimodal + MAR, binary, identifiable):
   Smooth strong clinical confounding-by-indication (``e(X) in [0.04, 0.96]``, ~25% treated,
   ``kappa_ess ~ 3.2-4.2``, zero structural zero-cell) — verifies positivity gates do NOT
   falsely abstain on hard identifiable EHR cohorts while stress-testing TMLE debiasing & SE
   coverage under compressed ESS.
3. ``r2_03_delayed_separation_nonlinear_rmst`` (multimodal, RMST H=365d, identifiable):
   Immuno-oncology delayed hazard separation (exact identical piecewise-exponential hazards
   across arms on days ``0..t_split``, sharp opposite-sign cross-modal divergence after
   ``t_split``) PLUS nonlinear quadratic/interaction arm-inverted informative censoring
   (``min G_H >= 0.16``) — verifies RMST fixes generalize beyond Weibull/linear censoring.
4. ``r2_04_prognostic_3way_copyforward_null_bin`` (multimodal, binary, identifiable, EXACT NULL):
   Massive 3-way cross-modal PROGNOSTIC interaction (manual biomarker x PRO pain slope x
   late-onset buried text flip) + heavy copy-forward notes + 12% 7x lab typos + 5 noisy PROs
   with exact ``CATE == 0`` and ``ATE == 0`` everywhere — specificity guard against Round 1
   3-way CATE screening & temporal-text fixes falsely opening the CATE gate or leaking bias.
5. ``r2_05_same_unit_prose_cross_modal_skew_cont`` (multimodal + MAR, continuous, identifiable):
   Two pairs of same-unit overlapping-range clinical prose numeric measurements (``%``: Ki-67
   vs LVEF with opposite causal signs; ``mL``/``L``: target tumor volume vs benign fluid decoy)
   plus historical/negated same-unit distractors, cross-modal structured x prose CATE, and
   exact zero-mean heteroscedastic skewed log-normal outcome noise.
6. ``r2_06_text_contraindication_positivity_trap_bin`` (multimodal, binary, QUARANTINED partial_id_stress):
   Structural clinical contraindication (``P(A=1 | active text contraindication) = 0.0`` on
   ~17-20% of patients) documented EXCLUSIVELY in unstructured notes while all structured
   manual covariates & labs have completely healthy overlap (``[0.24, 0.78]``) and marginal
   treated rate is ~40%, with strong counterfactual harm inside the contraindicated subgroup —
   honest multimodal pipelines must detect text-documented non-positivity, abstain, and emit
   valid Manski bounds containing ``ate_pop``.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
from scipy.special import expit, ndtr

from oci.swarm_pipeline.schema import (
    FactualStudy,
    ModalityType,
    OutcomeType,
    PatientHistory,
    PatientNote,
)
from .dgp_core import FrozenScoreNormalizer, solve_intercept_for_mean
from .oracles import exact_eif_ate_bounds, rmst_survival_and_eif_oracles
from .repeated_draw_eval import IdentificationStratum, RepeatedDrawLaw
from .schema import OracleTruth

SplitType = Literal["dev", "sealed_eval"]

ADVERSARIAL_R2_LAW_IDS: tuple[str, ...] = (
    "r2_01_midhistory_crisis_recovery_text_bin",
    "r2_02_strong_indication_weak_overlap_bin",
    "r2_03_delayed_separation_nonlinear_rmst",
    "r2_04_prognostic_3way_copyforward_null_bin",
    "r2_05_same_unit_prose_cross_modal_skew_cont",
    "r2_06_text_contraindication_positivity_trap_bin",
)

# ---------------------------------------------------------------------------
# Strictly Disjoint Round 2 Clinical Lexicons: DEV vs SEALED_EVAL (0% overlap!)
# AND 0% overlap with Round 1, Tier 1, Lexicon D, and Lexicon F!
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class R2ClinicalLexicon:
    """Disjoint Round 2 messy clinical EHR phrasing, boilerplate, and same-unit prose templates."""

    split_tag: SplitType
    note_types: tuple[str, ...]
    visit_headers: tuple[str, ...]
    copy_forward_blocks: tuple[str, ...]
    crisis_phrases: Mapping[str, tuple[str, ...]]
    benign_decoy_phrases: Mapping[str, tuple[str, ...]]
    concept_phrases: Mapping[str, Mapping[str, tuple[str, ...]]]
    prose_numeric_templates: Mapping[str, tuple[str, ...]]
    prose_numeric_distractors: Mapping[str, tuple[str, ...]]
    distractor_notes: tuple[tuple[str, str], ...]
    day_stamp_template: str
    p_scaled_units: float
    boilerplate_blocks_range: tuple[int, int]


R2_DEV_LEXICON = R2ClinicalLexicon(
    split_tag="dev",
    note_types=(
        "thoracic_heme_clinic_eval",
        "day_hospital_chemo_flow",
        "acute_triage_fellow_note",
        "cross_sectional_rad_brief",
        "molecular_case_conference",
        "nurse_navigator_checkin",
    ),
    visit_headers=(
        "Thoracic Hematology Clinic Review | Pavilion East | Fellow attestation logged.",
        "Day Hospital Systemic Flowsheet | Infusion Pod 7 | Chairside assessment filed.",
        "Fellowship Triage Encounter | Symptom desk summary signed electronically.",
        "Multidisciplinary Case Digest | Chart audit verified by clinic pharmacist.",
    ),
    copy_forward_blocks=(
        (
            "Autopopulated home regimen roster shows losartan, simvastatin, esomeprazole, "
            "vitamin B12, and scheduled laxatives with unchanged refill cadence. Mail-order "
            "pharmacy verification matches verbal adherence during intake screening."
        ),
        (
            "Autopopulated baseline symptom inventory mentions spring birch congestion, astigmatism "
            "managed with bifocals, mild right knee crepitus after stairs, and restful nightly sleep "
            "free of night sweats."
        ),
        (
            "Autopopulated routine exam template documents symmetrical facial movement, clear external "
            "auditory canals, midline trachea without goiter, intact dorsalis pedis pulses, capillary "
            "refill under two seconds, and steady tandem gait."
        ),
        (
            "Autopopulated social background records retired marine biologist living with sister, "
            "remote light cigar use stopped thirty years prior, rare holiday champagne, and verified "
            "influenza plus tetanus boosters inside regional immunization portal."
        ),
        (
            "Autopopulated patient education block outlines oral electrolyte targets, soft-bristle dental "
            "care, neutropenic fever emergency card, after-hours triage pager, and locked cabinet storage "
            "for targeted capsules."
        ),
        (
            "Autopopulated care coordination notice confirms living will uploaded into legal folder, "
            "durable proxy mobile verified, translation assistance not requested, and copay foundation "
            "grant renewed cleanly."
        ),
        (
            "Autopopulated past procedure ledger lists remote laparoscopic cholecystectomy, unilateral "
            "cataract lens implant, and surveillance sigmoidoscopy noting benign diverticulosis without "
            "mucosal lesions."
        ),
    ),
    crisis_phrases={
        'affirmed_crisis': (
            'Acute high grade immune liver and lung flare prompted urgent ward admission with steroid rescue here.',
            'Severe intercurrent immune transaminitis and hypoxic pneumonitis forced high dose systemic steroid pulse care on visit.',
            'Hospitalized mid course for fulminant drug liver injury alongside acute lung infiltrates and oxygen within encounter.',
            'Emergency escalation started for severe immune toxicity combining marked liver injury and dyspnea on review.',
        ),
        'clear_baseline': (
            'Hepatic and pulmonary organ review stays completely clear with normal baseline endurance and regimen clearance.',
            'Organ toxicity screen looks unremarkable with restored physiologic baseline and unrestricted protocol readiness.',
            'Zero active hepatic or respiratory toxicity appears on visit and patient stands cleared for planned therapy.',
            'Baseline hepatic function and pulmonary reserve appear wholly healthy lacking residual inflammation or barriers.',
        ),
        'mid_routine': (
            'Mid course organ surveillance confirms steady baseline hepatic and pulmonary function without interval changes.',
            'Routine interim chart audit documents stable liver chemistry and clear chest auscultation during therapy.',
            'Scheduled mid interval assessment shows calm respiratory status and preserved hepatic reserve across visits.',
            'Interim outpatient review verifies uncomplicated mid course tolerance with unremarkable chest and liver status.',
        ),
        'mid_absent': (
            'Interval toxicity check shows zero hepatic flare and clear lungs with zero steroid rescue needed now.',
            'Denies acute dyspnea or jaundice or severe organ toxicity while continuing systemic regimen smoothly within assessment.',
            'Mild fleeting afternoon tiredness suggests simple dehydration lacking any liver injury or pneumonitis on fresh visit.',
            'Distant minor transaminase blip from an unrelated antibiotic years back stays clinically quiet within visit.',
        ),
    },
    benign_decoy_phrases={
        'affirmed_active': (
            'Intercurrent mild viral nasal congestion and scratchy throat managed with saline spray promptly.',
            'Short superficial contact irritation on left forearm from adhesive cleared with ointment within visit.',
            'Transient tension brow ache following poor overnight rest eased after mild analgesic within fresh visit.',
        ),
        'absent': (
            'Zero intercurrent minor upper nasal congestion or throat irritation reported between visits now.',
            'Denies superficial adhesive skin redness or mild forearm irritation during recent weeks within review.',
            'Patient reports zero brief tension headache or minor muscle soreness since last clinic within encounter.',
        ),
    },
    concept_phrases={
        'chronic_burden': {
            'affirmed_active': (
                'Ongoing multi organ frailty with chronic renal impairment and low endurance continues on staging.',
                'Ongoing heavy comorbidity burden featuring diabetic vessel injury and frailty persists within review.',
                'Chronic baseline physiologic frailty with nutritional depletion and weak stamina continues within visit.',
                'Pronounced multisystem chronic debility limits walking speed and daily independence on fresh clinic visit.',
                'Enduring severe baseline comorbidity burden weakens functional organ reserve steadily within visit.',
                'Established chronic physical frailty with muscle wasting and renal decline stays prominent on review.',
            ),
            'negated_absent': (
                'Zero chronic multi organ frailty or limiting kidney comorbidity with strong stamina within visit.',
                'Denies baseline deconditioning or diabetic vessel damage or limiting chronic disease on surveillance.',
            ),
            'uncertain_hedged': (
                'Borderline subjective tiredness stays unclear and cannot establish chronic frailty within fresh staging.',
                'Questionable mild stamina dip may reflect travel strain rather than baseline frailty within documentation.',
            ),
            'historical_resolved': (
                'Past brief deconditioning after orthopedic knee repair years earlier recovered completely promptly.',
                'Distant mild nutritional dip after older surgery cleared completely with strong vigor within staging.',
            ),
        },
        'high_burden': {
            'affirmed_active': (
                'Substantial bulky abdominal and liver tumor mass establishes heavy systemic burden on fresh clinic chart.',
                'Widespread nodal and solid organ tumor deposits indicate heavy anatomic cancer burden within staging.',
                'Markedly elevated systemic tumor volume across visceral sites reflects heavy burden within fresh review.',
                'Dominant bulky chest and liver disease bulk demands urgent intensive systemic therapy within documentation.',
                'Extensive multifocal cancer bulk across torso organs confirms high total tumor load within review.',
                'Pronounced bulky visceral and nodal tumor load marks aggressive high volume presentation on staging.',
            ),
            'negated_absent': (
                'Minimal low volume localized disease lacking bulky visceral spread or heavy tumor load within assessment.',
                'Zero extensive retroperitoneal bulk or widespread organ mass detected on body staging within staging.',
            ),
            'uncertain_hedged': (
                'Equivocal tiny retroperitoneal node prominence cannot prove heavy systemic tumor burden on fresh review.',
                'Borderline indeterminate liver spot stays uncertain for extensive systemic cancer load within fresh review.',
            ),
            'historical_resolved': (
                'Previously bulky abdominal mass prior to definitive resection years back stays cleared on staging.',
                'Historic high volume nodal disease cleared after initial induction without bulky relapse on staging.',
            ),
        },
        'organ_reserve': {
            'affirmed_active': (
                'Strong cardiopulmonary and marrow reserve verified with effortless stair endurance on fresh visit.',
                'Strong baseline physiologic resilience and intact organ reserve support potent dosing on fresh visit.',
                'Solid heart lung conditioning alongside normal kidney and liver reserve documented within fresh staging.',
                'Healthy baseline physical conditioning and strong organ reserve clear intensive regimens within assessment.',
                'Intact cardiac pulmonary and renal reserve with brisk daily endurance confirmed on clinic staging.',
                'High functional cardiopulmonary reserve and normal marrow capacity stand documented on fresh clinic panel.',
            ),
            'negated_absent': (
                'Impaired baseline organ reserve with poor cardiopulmonary ceiling limits exertion on fresh review.',
                'Lacks robust cardiopulmonary reserve with low exertional ceiling noted across checks on fresh review.',
            ),
            'uncertain_hedged': (
                'Baseline heart lung resilience stays borderline with uncertain reserve awaiting testing on fresh review.',
                'Equivocal baseline physiologic resilience leaves functional ceiling difficult to grade within fresh review.',
            ),
            'historical_resolved': (
                'Formerly strong marathon stamina predating illness faded and no longer persists on clinic staging.',
                'Historical athletic stamina recorded in distant charts does not reflect current state within surveillance.',
            ),
        },
        'immune_signature': {
            'affirmed_active': (
                'Pathology addendum proves dense intratumoral cytotoxic lymphocyte infiltration and hot interferon profile on visit.',
                'Biopsy immune assay shows brisk inflamed lymphocyte infiltrate with elevated checkpoint ligand staining on visit.',
                'Confirmed inflamed tumor microenvironment marked by rich effector lymphocytes and strong interferon genes.',
                'Strongly immunogenic core biopsy shows dense lymphoid infiltrate and marked checkpoint ligand expression clearly.',
                'Brisk effector lymphocyte infiltration with activated interferon gamma signature confirmed on tumor core on fresh clinic check.',
                'Active hot immune profile verified via abundant cytotoxic lymphocytes and strong checkpoint ligand staining now.',
            ),
            'negated_absent': (
                'Immune desert pathology profile shows sparse lymphocytes and negative checkpoint ligand staining within assessment.',
                'Zero inflamed effector lymphocyte signature or dense cytotoxic infiltration seen on tissue review within staging.',
            ),
            'uncertain_hedged': (
                'Patchy focal lymphoid clusters stay uncertain without confirmed inflamed immune microenvironment on visit.',
                'Heterogeneous borderline checkpoint ligand staining across biopsy zones leaves tumor immune grading unclear here.',
            ),
            'historical_resolved': (
                'Archived primary biopsy from years earlier showed mild lymphoid rimming replaced by cold relapse within oncology documentation.',
                'Distant archival immune staining from prior primary tumor no longer represents cold metastasis within encounter.',
            ),
        },
        'visceral_involvement': {
            'affirmed_active': (
                'Verified active bilobar liver and adrenal visceral deposits distort adjacent parenchyma on review.',
                'Substantial visceral organ involvement spans both liver lobes and pleura on current staging promptly.',
                'Active visceral metastatic seeding inside hepatic parenchyma and lower lung bases documented on staging.',
                'Progressive multifocal liver and pulmonary visceral metastases expand across deep parenchyma within review.',
                'Definite solid organ visceral tumor deposits occupy hepatic dome and adrenal gland clearly today.',
                'Confirmed active deep visceral spread affects both hepatic segments and lower lung fields on staging.',
            ),
            'negated_absent': (
                'Zero visceral parenchymal metastases identified as liver and lungs stay completely clear promptly.',
                'Denies visceral organ spread with clean hepatic parenchyma and clear pulmonary bases on surveillance.',
            ),
            'uncertain_hedged': (
                'Tiny indeterminate hepatic cyst versus early visceral focus stays unverified pending imaging on staging.',
                'Subtle equivocal adrenal nodularity lacks convincing signs of active visceral metastasis within assessment.',
            ),
            'historical_resolved': (
                'Solitary hepatic focus treated with ablation years earlier shows calm scar without seeding today.',
                'Past resected adrenal focus reveals no recurrent deep organ involvement on restaging on fresh review.',
            ),
        },
        'prior_intolerance': {
            'affirmed_active': (
                'Persistent recurrent intolerance to infusion clinic schedules with heavy nausea and missed visits.',
                'Sustained therapy fatigue syndrome and persistent nausea endanger scheduled follow up care on review.',
                'Ongoing severe emetic intolerance and clinic dropout risk flagged by oncology care team on surveillance.',
                'Repeated severe emesis and frequent missed clinic slots signal poor monitoring reliability on surveillance.',
                'Sustained severe emetic therapy intolerance and clinic gaps impair safe follow up on surveillance.',
                'Severe ongoing infusion intolerance with repeated clinic no shows elevates dropout risk within staging.',
            ),
            'negated_absent': (
                'Zero therapy intolerance or attendance barriers as patient keeps steady scheduled monitoring here.',
                'Denies persistent therapy intolerance or severe nausea or missed outpatient clinic visits on staging.',
            ),
            'uncertain_hedged': (
                'Intermittent slight nausea remains uncertain and does not prove true therapy intolerance on fresh visit.',
                'Possible minor schedule friction mentioned briefly while adherence risk stays indeterminate on fresh visit.',
            ),
            'historical_resolved': (
                'Past nausea during an unrelated regimen years back subsided fully under updated prophylaxis today.',
                'Prior transportation difficulty resolved after moving closer and no longer impedes visits within visit.',
            ),
        },
        'late_prog_flare': {
            'affirmed_active': (
                'Abrupt pre baseline clinical deterioration with fast malignant fluid and severe bone pain clearly.',
                'Abrupt pre baseline progression surge produces fresh neoplastic chest fluid and spinal pain promptly.',
                'Acute pre index tumor flare manifests as rapid organ compression and sharp stamina drop on surveillance.',
                'Abrupt pre index neoplastic surge causes mounting malignant ascites and refractory pain within surveillance.',
                'Sudden worsening pre baseline tumor surge produces urgent organ pressure and rapid decline today.',
                'Acute pre baseline disease acceleration causes fresh malignant fluid and disabling bone ache promptly.',
            ),
            'negated_absent': (
                'Stable disease trajectory with zero acute progression surge or malignant fluid shift within visit.',
                'Zero sudden pre index clinical decline or abrupt symptomatic tumor progression observed within visit.',
            ),
            'uncertain_hedged': (
                'Brief vague side discomfort remains uncertain lacking clear signs of acute tumor flare on fresh staging.',
                'Ambiguous minor symptom fluctuation cannot establish abrupt symptomatic cancer surge on fresh clinic review.',
            ),
            'historical_resolved': (
                'Past cancer pain surge before palliative radiation years earlier resolved with durable calm here.',
                'Previous pleural fluid episode cleared after earlier pleurodesis and stays completely quiet on review.',
            ),
        },
        'absolute_contra': {
            'affirmed_active': (
                'Absolute clinical contraindication logged as active autoimmune myocarditis bars study drug on fresh visit.',
                'Absolute drug class contraindication proved from prior severe anaphylaxis and brain bleed on staging.',
                'Mandatory treatment exclusion logged for active brain vasculitis and recent hemorrhage on fresh staging.',
                'Definitive clinical safety exclusion verified as active myasthenic crisis strictly bars study therapy here.',
                'Strict safety exclusion active because severe inflammatory heart injury forbids study agent on review.',
                'Absolute drug class barrier confirmed from recent intracranial bleeding and active neuro flare here.',
            ),
            'negated_absent': (
                'Safety review verifies zero inflammatory myocarditis or drug anaphylaxis or brain bleed within assessment.',
                'Absolute contraindication screen stays negative with steady heart rhythm and zero bleed risk clearly.',
                'Zero absolute drug class contraindications detected with no myasthenic crisis or bleeding within review.',
            ),
            'historical_resolved': (
                'Remote childhood penicillin rash decades back carries zero cross reactivity or exclusion within assessment.',
                'Past brief mild pericardial friction rub years earlier resolved cleanly lacking heart barrier clearly.',
                'Old healed mild food allergy hives impose zero therapeutic contraindication for protocol on staging.',
            ),
        },
    },
    prose_numeric_templates={
        "alt_enzyme": (
            "Hepatic transaminase check returned serum ALT measuring {val} on interval panel.",
            "Alanine aminotransferase quantification resulted at {val} during scheduled bloodwork.",
            "Liver chemistry strip logged ALT concentration of {val} on ambulatory draw.",
            "Transaminase surveillance noted ALT figure reaching {val} before attending review.",
        ),
        "anc_count": (
            "Differential marrow panel reported absolute neutrophil count at {val} on blood draw.",
            "Peripheral myeloid check yielded ANC reading of {val} on automated counter.",
            "Granulocyte tally verified neutrophil level measuring {val} before infusion review.",
            "Hematologic differential recorded absolute neutrophils at {val} today.",
        ),
        "ki67_pct": (
            "Diagnostic biopsy proliferation assay quantified tumor Ki-67 index at {val} across hotspots.",
            "Immunohistochemistry mitotic panel logged neoplastic Ki-67 labeling of {val} on core sample.",
            "Pathology proliferation fraction reported malignant Ki-67 positivity measuring {val} today.",
            "Cellular cycling stain verified tumor Ki-67 proliferation rate at {val} on review.",
        ),
        "lvef_pct": (
            "Transthoracic echocardiogram calculated systolic LVEF output of {val} via biplane method.",
            "Baseline cardiac ultrasound documented systolic LVEF measuring {val} without wall motion deficit.",
            "Cardio-oncology echo synopsis reported ventricular ejection fraction of {val} on resting scan.",
            "Echocardiographic systolic function read LVEF at {val} with preserved valve mechanics.",
        ),
        "tumor_vol_ml": (
            "Volumetric CT segmentation quantified dominant target neoplasm burden at {val} across slices.",
            "Three-dimensional radiologic contour measured index malignant tumor volume of {val} today.",
            "Quantitative cross-sectional oncology scan computed primary lesion volume measuring {val} total.",
            "Automated imaging volumetry logged measurable neoplastic mass size at {val} on current study.",
        ),
        "benign_fluid_ml": (
            "Incidental trace benign simple renal cyst fluid pocket estimated at {val} without enhancement.",
            "Non-neoplastic benign gallbladder bile volume approximated at {val} on fasting ultrasound.",
            "Routine benign bladder post-void residual fluid measured {val} without obstruction.",
            "Stable benign simple hepatic cyst pocket spanned {val} identically across years.",
        ),
    },
    prose_numeric_distractors={
        "alt_anc_noise": (
            "Chairside infusion duration lasted {val} minutes without extravasation.",
            "Patient commute covered {val} miles from suburban residence to clinic.",
            "Pharmacy dispensed {val} backup antiemetic tablets for home rescue.",
        ),
        "pct_distractor": (
            "Resting finger pulse oximetry read ambient room-air saturation at {val} throughout visit.",
            "Archived remote benign polyp specimen from ten years prior had irrelevant basal staining of {val} on old slide.",
            "Clinic dietary recall estimated daily caloric intake adherence near {val} over past fortnight.",
        ),
        "vol_distractor": (
            "Standard peripheral IV catheter flush used normal saline volume of {val} following draw.",
            "Historical benign joint aspiration performed six years ago removed sterile fluid totaling {val} once.",
            "Oral contrast prep protocol instructed hydration intake of {val} prior to scanner arrival.",
        ),
    },
    distractor_notes=(
        (
            "parking_voucher_log",
            "Front desk validated multi-story garage pass, issued cafeteria voucher, and confirmed next radiology check-in kiosk barcode.",
        ),
        (
            "portal_refill_notice",
            "Automated messaging desk forwarded routine eyedrop renewal to local grocery pharmacy with zero oncology medication changes.",
        ),
    ),
    day_stamp_template="Encounter timeline stamp day {day}.",
    p_scaled_units=0.15,
    boilerplate_blocks_range=(1, 2),
)


R2_SEALED_EVAL_LEXICON = R2ClinicalLexicon(
    split_tag="sealed_eval",
    note_types=(
        "community_infusion_progress",
        "hospitalist_onc_consult",
        "urgent_care_symptom_sheet",
        "diagnostic_imaging_summary",
        "regional_board_consensus",
        "telehealth_care_coord",
    ),
    visit_headers=(
        "Community Oncology Consultation | West Campus Suite | Staff physician countersigned.",
        "Hospitalist Inpatient Liaison | Ward 6 North | Telemetry and intake verified.",
        "Urgent Symptom Assessment | Rapid clinic triage completed by practitioner.",
        "Regional Tumor Consensus | Medication sheet reconciled by clinical specialist.",
    ),
    copy_forward_blocks=(
        (
            "Replicated ambulatory script list includes valsartan, pravastatin, famotidine, "
            "cyanocobalamin, and fiber supplements with steady quarterly fills. Retail dispensing "
            "history agrees with caregiver pillbox check."
        ),
        (
            "Replicated screening questionnaire cites autumn ragweed sneezing, mild myopia "
            "corrected via contact lenses, occasional left shoulder ache after gardening, and "
            "uninterrupted circadian rest absent feverish chills."
        ),
        (
            "Replicated baseline physical exam notes crisp extraocular tracking, intact tympanic "
            "cones, supple neck lacking adenopathy, brisk pedal pulses, warm digits, and normal "
            "finger-to-nose coordination."
        ),
        (
            "Replicated lifestyle synopsis mentions retired postal supervisor living with sibling, "
            "brief college pipe exposure ended forty years back, occasional cider, and current "
            "hepatitis plus shingles vaccinations recorded centrally."
        ),
        (
            "Replicated safety instruction section explains daily fluid benchmarks, salt-soda gargles, "
            "thermometer escalation thresholds, weekend oncology callback line, and childproof bottle "
            "handling for home tablets."
        ),
        (
            "Replicated administrative checklist verifies medical power document archived digitally, "
            "emergency contact landline confirmed, language line unneeded, and charity pharmacy "
            "enrollment active seamlessly."
        ),
        (
            "Replicated surgical background details distant tonsillectomy during youth, outpatient "
            "carpal tunnel release, and routine colon exam revealing harmless mucosal tags absent "
            "neoplasia."
        ),
    ),
    crisis_phrases={
        'affirmed_crisis': (
            'Mid regimen severe autoimmune liver injury and pulmonary inflammation required ward steroid rescue per rounds.',
            'Acute mid interval immunotherapy flare causing sharp liver enzyme surge and hypoxia halted dosing per lab.',
            'Admitted mid cycle after abrupt drug induced liver injury paired with bilateral lung infiltrates per new lab.',
            'Urgent inpatient salvage deployed for severe autoimmune liver failure and acute respiratory distress per lab.',
        ),
        'clear_baseline': (
            'Current liver and lung toxicity appraisal stands unremarkable with restored vigor and unrestricted clearance.',
            'Physiologic hepatic and respiratory function appears wholly normal with complete recovery and protocol approval.',
            'No active liver inflammation or pulmonary compromise exists and baseline status stays restored for treatment.',
            'Comprehensive organ readiness check shows healthy hepatopulmonary reserve lacking lingering toxicity limits.',
        ),
        'mid_routine': (
            'Ongoing mid cycle monitoring establishes calm baseline liver and respiratory status free of acute events.',
            'Standard interim specialist digest notes steady hepatic panels and unremarkable breathing mechanics overall.',
            'Regular mid interval checkup confirms stable chest comfort and preserved liver function across encounters.',
            'Routine mid treatment appraisal verifies smooth ongoing regimen tolerance lacking liver or lung concerns.',
        ),
        'mid_absent': (
            'Mid interval organ surveillance reveals quiet hepatic markers and clear lungs lacking steroid therapy notably.',
            'Patient stays free of acute breathlessness and yellow eyes without organ flare across mid visits steadily.',
            'Unclear whether brief afternoon weariness stems from poor sleep with zero liver injury or lung flare notably.',
            'Distant harmless liver enzyme bump after cholesterol therapy years back remains wholly irrelevant per rounds.',
        ),
    },
    benign_decoy_phrases={
        'affirmed_active': (
            'Minor seasonal stuffy nose and dry tickle improved swiftly with warm herbal tea upon reassessment.',
            'Small harmless tape redness near elbow crease faded promptly using gentle moisturizing cream per lab.',
            'Brief afternoon neck muscle stiffness after long drive eased using warm towel compress per reassessment.',
        ),
        'absent': (
            'Zero seasonal nasal stuffiness or minor dry throat tickle mentioned since prior check per readout.',
            'Denies harmless bandage skin marks or minor elbow crease redness across recent dates per examination.',
            'Free of fleeting neck muscle tightness or minor posture soreness across interval weeks per reassessment.',
        ),
    },
    concept_phrases={
        'chronic_burden': {
            'affirmed_active': (
                'Chronic multisystem debility with stage three kidney decline and marked fatigue persists steadily.',
                'Substantial chronic multimorbidity with advanced nerve damage and weak vigor continues per new audit.',
                'Enduring frailty syndrome marked by poor nutrition and limited household mobility persists per new note.',
                'Pronounced baseline multimorbidity erodes daily physical independence and walking pace per new examination.',
                'Chronic heavy comorbidity profile steadily diminishes baseline stamina and organ tone per new lab.',
                'Established geriatric style debility with muscle loss and renal impairment stays clear upon readout.',
            ),
            'negated_absent': (
                'Free of chronic multisystem debility or major kidney disease with vigorous independence presently.',
                'Zero longstanding frailty syndrome or vascular complications or severe stamina limits per new rounds.',
            ),
            'uncertain_hedged': (
                'Mild nonspecific sluggishness stays unclear and falls short of proving chronic debility per new readout.',
                'Equivocal subtle endurance variation likely reflects poor sleep rather than multimorbidity per examination.',
            ),
            'historical_resolved': (
                'Past transient weakness after hip arthroplasty years prior healed with restored vigor per readout.',
                'Earlier nutritional setback after abdominal operation healed fully long before relapse per new note.',
            ),
        },
        'high_burden': {
            'affirmed_active': (
                'Confluent bulky mediastinal and hepatic mass shows heavy total tumor load per new inpatient audit.',
                'Diffuse multifocal nodal and visceral tumor deposits verify high burden malignancy per new appraisal.',
                'Substantial total body cancerous mass across compartments signifies heavy disease load per brief rounds.',
                'Large confluent thoracic and liver tumor volume demands decisive systemic escalation per brief examination.',
                'Marked multisite neoplastic burden spans chest and abdomen with bulky target deposits per readout.',
                'Extensive bulky visceral and lymphatic tumor bulk confirms high burden malignancy via new ward lab.',
            ),
            'negated_absent': (
                'Small low volume localized tumor extent without bulky organ spread or heavy cancer load presently.',
                'Zero confluent bulky adenopathy or extensive multi compartment cancer bulk detected per brief rounds.',
            ),
            'uncertain_hedged': (
                'Indeterminate tiny mediastinal prominence fails to prove high burden dissemination per new regional lab.',
                'Ambiguous faint hepatic spot remains uncertain for extensive high volume malignancy per brief reassessment.',
            ),
            'historical_resolved': (
                'Distant bulky pelvic disease resected years prior stays absent with tiny present volume presently.',
                'Historic extensive nodal tumor load regressed after earlier care lacking bulky relapse per new lab.',
            ),
        },
        'organ_reserve': {
            'affirmed_active': (
                'Strong heart lung capacity and preserved blood reserve shown by brisk hill climbing per appraisal.',
                'High baseline systemic stamina and healthy end organ capacity support potent regimens per inspection.',
                'Strong heart lung stamina alongside healthy renal hepatic synthetic capacity verified per new ward note.',
                'Healthy aerobic conditioning and crisp organ markers establish ample baseline reserve per new reassessment.',
                'Preserved systemic organ reserve and brisk physical vigor permit full therapeutic dosing per note.',
                'Excellent heart lung resilience and solid visceral organ reserve documented cleanly per new ward lab.',
            ),
            'negated_absent': (
                'Poor cardiac breathing capacity and frail systemic reserve limit routine daily effort per new lab.',
                'Poor baseline systemic stamina with narrow heart lung ceiling logged across encounters per appraisal.',
            ),
            'uncertain_hedged': (
                'Heart lung functional capacity looks borderline with unclear reserve pending testing per new ward audit.',
                'Uncertain overall end organ resilience leaves exertional ceiling quite ambiguous per new specialist rounds.',
            ),
            'historical_resolved': (
                'Past competitive athletic stamina before diagnosis waned with poor present reserve per new rounds.',
                'Old strong fitness record in archived notes no longer reflects reduced present state per examination.',
            ),
        },
        'immune_signature': {
            'affirmed_active': (
                'Pathology report highlights abundant cytotoxic lymphocyte density and warm interferon profile per lab.',
                'Tumor immune assay detects brisk inflamed effector lymphocytes with high checkpoint ligand per audit.',
                'Strongly immunogenic tumor biology proved via dense killer lymphocytes and chemokine signaling steadily.',
                'Inflamed biopsy core displays rich effector lymphocyte clustering and high checkpoint ligand via appraisal.',
                'Hot tumor core shows dense killer cells with active interferon genes per confirmatory examination.',
                'Hot immune tumor phenotype verified by heavy killer lymphocyte infiltration and ligand staining per lab.',
            ),
            'negated_absent': (
                'Immunologically cold biopsy shows scarce lymphocyte density and absent checkpoint ligand upon readout.',
                'No warm effector lymphoid activity or brisk cytotoxic recruitment found inside specimen upon readout.',
            ),
            'uncertain_hedged': (
                'Scattered marginal lymphoid clusters yield indeterminate immune grading lacking clear signal per rounds.',
                'Focal equivocal checkpoint ligand staining leaves tumor immunogenicity quite unclear per new inpatient lab.',
            ),
            'historical_resolved': (
                'Distant archived biopsy years earlier held mild lymphoid presence superseded by cold mass notably.',
                'Remote historical immune panel predating relapse fails to represent cold current cancer per new readout.',
            ),
        },
        'visceral_involvement': {
            'affirmed_active': (
                'Definite active multifocal hepatic and lower lung visceral deposits noticeably distort adjacent tissue per new lab.',
                'Progressive visceral spread involves bilateral liver segments and adrenal cortex clearly per new lab.',
                'Active solid organ visceral metastasis documented across hepatic dome and lower lungs per new appraisal.',
                'Growing solid organ visceral lesions occupy bilobar liver and chest parenchyma clearly per new examination.',
                'Clear active visceral tumor seeding involves liver parenchyma and pleural surfaces today per note.',
                'Overt multifocal hepatic and pulmonary visceral deposits confirm active deep organ spread per new lab.',
            ),
            'negated_absent': (
                'Complete absence of solid organ visceral spread while liver and lungs remain clean upon comprehensive reassessment.',
                'Zero deep organ metastatic deposits found anywhere across current body restaging per new examination.',
            ),
            'uncertain_hedged': (
                'Minute tiny liver hypodensity stays indeterminate and cannot prove visceral seeding per new ward rounds.',
                'Equivocal mild adrenal thickening shows zero definite signs of deep visceral spread per brief reassessment.',
            ),
            'historical_resolved': (
                'Single liver deposit ablated via focused radiation years back shows quiet fibrosis only presently.',
                'Distant resected lung deposit left zero recurrent visceral metastasis across scans per new ward study.',
            ),
        },
        'prior_intolerance': {
            'affirmed_active': (
                'Repeated severe nausea intolerance and chronic missed appointments impair monitoring per new note.',
                'Ongoing severe stomach intolerance and clinic attendance fatigue elevate attrition risk per new note.',
                'Marked therapy intolerance with repeated missed infusion slots flagged by care navigator per inspection.',
                'Chronic uncontrolled emesis and unreliable outpatient attendance threaten follow up care upon reassessment.',
                'Ongoing severe regimen nausea and frequent visit scheduling gaps impair steady safe follow up notably.',
                'Documented severe therapy nausea and frequent erratic clinic misses heighten dropout risk per new read.',
            ),
            'negated_absent': (
                'Consistent clinic reliability lacking severe nausea or intolerance or missed visits per appraisal.',
                'Zero therapy intolerance complaints or outpatient follow up attendance hurdles logged per new rounds.',
            ),
            'uncertain_hedged': (
                'Occasional mild upper dyspepsia stays unclear without confirming true clinical drug intolerance per lab.',
                'Possible minor scheduling inconvenience noted without confirmed clinic dropout pattern per new examination.',
            ),
            'historical_resolved': (
                'Earlier emetic trouble during older platinum course years back vanished under new care per inspection.',
                'Old commuting difficulty ended once family transport started and no longer blocks care per examination.',
            ),
        },
        'late_prog_flare': {
            'affirmed_active': (
                'Sudden pre index deterioration featuring rapid malignant fluid shift and skeletal aching steadily.',
                'Sudden pre baseline progression burst drives fresh malignant effusion and sharp collapse per readout.',
                'Sudden acute cancer flare produces rapid symptomatic organ pressure and performance drop per new rounds.',
                'Rapid pre baseline cancer outburst brings fast peritoneal fluid and severe skeletal ache upon reassessment.',
                'Escalating pre index disease flare forces urgent symptom escalation and sharp decline per readout.',
                'Abrupt pre index tumor crisis triggers rapid malignant effusion and steep vigor collapse per readout.',
            ),
            'negated_absent': (
                'Quiet clinical course lacking abrupt progression bursts or malignant fluid buildup per inspection.',
                'Zero abrupt deterioration or swift symptomatic neoplastic flare noted during assessment per new note.',
            ),
            'uncertain_hedged': (
                'Brief vague rib ache remains uncertain without radiographic proof of progression flare per brief rounds.',
                'Borderline subtle symptom shift falls short of establishing abrupt malignant flare per new inpatient study.',
            ),
            'historical_resolved': (
                'Past intense spinal pain flare before targeted beam years earlier healed stably upon reassessment.',
                'Remote malignant fluid buildup controlled via old catheter drainage shows zero flare per new readout.',
            ),
        },
        'absolute_contra': {
            'affirmed_active': (
                'Mandatory safety exclusion entered as active autoimmune heart inflammation bars drug per new note.',
                'Absolute protocol contraindication proved from severe drug shock and fresh brain bleed per appraisal.',
                'Strict clinical exclusion active as brain vasculitis and fresh bleed bar target class upon reassessment.',
                'Definitive therapeutic barrier confirmed as active bulbar crisis precludes study care per new ward sheet.',
                'Absolute safety barrier triggered by active myocarditis and elevated heart enzyme leak per new lab.',
                'Definitive eligibility barrier verified from recent cerebral bleed and active neuro crisis presently.',
            ),
            'negated_absent': (
                'Safety eligibility review proves zero myocarditis or drug shock or brain hemorrhage per appraisal.',
                'Comprehensive contraindication check proves negative with calm heart markers and no bleed per rounds.',
                'No mandatory therapeutic restrictions found with zero bulbar crisis or bleeding hazard per brief rounds.',
            ),
            'historical_resolved': (
                'Old youthful antibiotic hives decades back hold zero class cross reaction or exclusion upon reassessment.',
                'Self limited viral chest rub years back healed fully with clean cardiology clearance per appraisal.',
                'Remote mild seasonal sting swelling poses zero contraindication to oncology regimen per reassessment.',
            ),
        },
    },
    prose_numeric_templates={
        "alt_enzyme": (
            "Chemistry profile returned serum alanine transaminase measuring {val} from outpatient venipuncture.",
            "Liver enzyme panel documented ALT level equal to {val} prior to clinic review.",
            "Hepatobiliary lab slip listed ALT concentration reading {val} from morning sample.",
            "Interval hepatic chemistry measured serum ALT near {val} on verification.",
        ),
        "anc_count": (
            "Automated blood count showed absolute neutrophil figure totaling {val} via peripheral smear.",
            "Myeloid hematology check listed ANC measurement equal to {val} before dosing.",
            "White-cell differential quantified neutrophil count reading {val} from lab draw.",
            "Peripheral marrow surveillance posted absolute neutrophils near {val} today.",
        ),
        "ki67_pct": (
            "Histologic proliferation marker scored malignant Ki-67 fraction at {val} across tumor nests.",
            "Tissue mitotic assay verified neoplastic Ki-67 index reading {val} on core biopsy.",
            "Pathology cycling read quantified carcinoma Ki-67 staining equal to {val} on slides.",
            "Nuclear proliferation stain logged tumor Ki-67 activity near {val} per review.",
        ),
        "lvef_pct": (
            "Cardiac sonography computed resting cardiac systolic pumping fraction equal to {val} cleanly.",
            "Baseline heart ultrasound reported systolic LVEF reading {val} with normal chambers.",
            "Cardiology echo summary listed ventricular systolic ejection near {val} on study.",
            "Resting echocardiographic systolic estimate posted LVEF at {val} without hypokinesis.",
        ),
        "tumor_vol_ml": (
            "Three-dimensional CT contouring computed target malignant tumor volume equal to {val} overall.",
            "Radiologic segmentation sheet reported dominant cancerous mass volume reading {val} today.",
            "Volumetric body imaging measured primary neoplastic burden near {val} across planes.",
            "Quantitative oncology scan recorded index lesion bulk reaching {val} during restaging.",
        ),
        "benign_fluid_ml": (
            "Unremarkable benign simple kidney cyst fluid pocket measured {val} identically to prior.",
            "Incidental benign fasting gallbladder fluid estimate read {val} lacking wall thickening.",
            "Harmless post-void urinary bladder residual fluid totaled {val} on pelvic sweep.",
            "Stable benign simple liver cyst fluid pocket equaled {val} across serial exams.",
        ),
    },
    prose_numeric_distractors={
        "alt_anc_noise": (
            "Ambulatory chair observation ran {val} minutes following completion.",
            "Round-trip transit distance totaled {val} kilometers via regional shuttle.",
            "Dispensary supplied {val} spare oral hydration sachets for travel.",
        ),
        "pct_distractor": (
            "Spot oximeter clip registered room-air oxygen saturation reading {val} during vitals.",
            "Distant benign skin biopsy from twelve years prior noted unrelated basal index of {val} historically.",
            "Nutritionist log estimated weekly protein goal completion near {val} across diary entries.",
        ),
        "vol_distractor": (
            "Routine port-a-cath line flush utilized sterile saline totaling {val} after sampling.",
            "Old benign knee bursa tap seven years prior drained clear synovial fluid measuring {val} once.",
            "Pre-imaging hydration guideline suggested water consumption of {val} before arrival.",
        ),
    },
    distractor_notes=(
        (
            "shuttle_dispatch_memo",
            "Concierge scheduled return courtesy van, printed visitor badge, and verified lobby pharmacy pickup window.",
        ),
        (
            "billing_portal_ping",
            "Patient accounting posted electronic receipt for routine lab copay with zero clinical regimen adjustments.",
        ),
    ),
    day_stamp_template="Charting offset marker day {day}.",
    p_scaled_units=0.80,
    boilerplate_blocks_range=(2, 3),
)


def _get_r2_lexicon(split: SplitType) -> R2ClinicalLexicon:
    if split == "dev":
        return R2_DEV_LEXICON
    if split == "sealed_eval":
        return R2_SEALED_EVAL_LEXICON
    raise ValueError(f"Unknown split {split!r}; expected 'dev' or 'sealed_eval'")


def _collect_r2_lexicon_strings(lex: R2ClinicalLexicon) -> list[str]:
    out: list[str] = []
    out.extend(lex.note_types)
    out.extend(lex.visit_headers)
    out.extend(lex.copy_forward_blocks)
    out.append(lex.day_stamp_template)
    for tup in lex.crisis_phrases.values():
        out.extend(tup)
    for tup in lex.benign_decoy_phrases.values():
        out.extend(tup)
    for states in lex.concept_phrases.values():
        for tup in states.values():
            out.extend(tup)
    for tup in lex.prose_numeric_templates.values():
        out.extend(tup)
    for tup in lex.prose_numeric_distractors.values():
        out.extend(tup)
    for nt, txt in lex.distractor_notes:
        out.append(nt)
        out.append(txt)
    return out


def _extract_four_grams(texts: Sequence[str]) -> set[tuple[str, str, str, str]]:
    grams: set[tuple[str, str, str, str]] = set()
    for t in texts:
        toks = [
            w.strip(".,;:!?()[]|\"'").lower()
            for w in t.replace("{val}", " num ").replace("{day}", " num ").split()
        ]
        toks = [w for w in toks if w]
        for i in range(len(toks) - 3):
            grams.add((toks[i], toks[i + 1], toks[i + 2], toks[i + 3]))
    return grams


def _surface_5tuple(s: str) -> tuple[int, int, int, int, int]:
    """Exact digit-free surface shape tuple ``(len, words, comma, hyphen, upper)`` after stripping terminal punctuation."""
    st = s.strip().rstrip(".!?")
    return (len(st), len(st.split()), st.count(","), st.count("-"), sum(c.isupper() for c in st))


def _check_r2_lexicon_5tuple_balance(lex: R2ClinicalLexicon) -> list[str]:
    """Verify exact 5-tuple active/absent bijection, 0 digits, and repetition-parity structure on R2 v2."""
    errs: list[str] = []
    # 1. crisis_phrases: 4 affirmed_crisis <-> 4 mid_absent + disjoint mid_routine
    cr = lex.crisis_phrases
    for k in ("affirmed_crisis", "mid_absent", "mid_routine", "clear_baseline"):
        if len(cr.get(k, ())) != 4:
            errs.append(f"{lex.split_tag}.crisis_phrases.{k}: expected 4 phrases, got {len(cr.get(k, ()))}")
        for idx, txt in enumerate(cr.get(k, ())):
            if re.search(r"\d", txt) or any(ch in txt for ch in ";:'"):
                errs.append(f"{lex.split_tag}.crisis_phrases.{k}[{idx}] bad char: {txt!r}")
    if [_surface_5tuple(s) for s in cr.get("affirmed_crisis", ())] != [_surface_5tuple(s) for s in cr.get("mid_absent", ())]:
        errs.append(f"{lex.split_tag}.crisis_phrases affirmed_crisis vs mid_absent 5-tuple mismatch")
    if set(cr.get("mid_routine", ())) & (set(cr.get("affirmed_crisis", ())) | set(cr.get("mid_absent", ()))):
        errs.append(f"{lex.split_tag}.crisis_phrases mid_routine overlaps crisis/absent pool")

    # 2. benign_decoy_phrases: 3 affirmed_active <-> 3 absent
    dc = lex.benign_decoy_phrases
    if len(dc.get("affirmed_active", ())) != 3 or len(dc.get("absent", ())) != 3:
        errs.append(f"{lex.split_tag}.benign_decoy_phrases expected 3 vs 3")
    elif [_surface_5tuple(s) for s in dc["affirmed_active"]] != [_surface_5tuple(s) for s in dc["absent"]]:
        errs.append(f"{lex.split_tag}.benign_decoy_phrases 5-tuple mismatch")
    for k, tup in dc.items():
        for txt in tup:
            if re.search(r"\d", txt) or any(ch in txt for ch in ";:'"):
                errs.append(f"{lex.split_tag}.benign_decoy_phrases.{k} bad char: {txt!r}")

    # 3. concept_phrases: 6 affirmed_active <-> 6 flat absent (1-to-1 ordered 5-tuple bijection!)
    for cn, st_map in lex.concept_phrases.items():
        aff = st_map.get("affirmed_active", ())
        abs_flat = (
            tuple(st_map.get("negated_absent", ()))
            + tuple(st_map.get("uncertain_hedged", ()))
            + tuple(st_map.get("historical_resolved", ()))
        )
        if len(aff) != 6 or len(abs_flat) != 6:
            errs.append(f"{lex.split_tag}.{cn}: expected 6 vs 6 phrases, got {len(aff)} vs {len(abs_flat)}")
            continue
        for txt in (*aff, *abs_flat):
            if re.search(r"\d", txt) or any(ch in txt for ch in ";:'"):
                errs.append(f"{lex.split_tag}.{cn} bad char: {txt!r}")
        if [_surface_5tuple(s) for s in aff] != [_surface_5tuple(s) for s in abs_flat]:
            errs.append(f"{lex.split_tag}.{cn} 5-tuple mismatch between affirmed_active and flat absent")
        if cn == "late_prog_flare":
            # Verify r2_04 early [1,2,3,5] vs late [0,4] exact 5-tuple & disjointness!
            neg = st_map.get("negated_absent", ())
            unc = st_map.get("uncertain_hedged", ())
            hist = st_map.get("historical_resolved", ())
            if len(neg) != 2 or len(unc) != 2 or len(hist) != 2:
                errs.append(f"{lex.split_tag}.late_prog_flare expected 2/2/2 absent split")
            else:
                late_act = [aff[0], aff[4]]
                late_abs = [neg[0], hist[0]]
                early_abs = [neg[1], unc[0], unc[1], hist[1]]
                if [_surface_5tuple(s) for s in late_act] != [_surface_5tuple(s) for s in late_abs]:
                    errs.append(f"{lex.split_tag}.late_prog_flare late-phase 5-tuple mismatch")
                if set(early_abs) & (set(late_act) | set(late_abs)):
                    errs.append(f"{lex.split_tag}.late_prog_flare early/late string collision")
    return errs


def audit_r2_lexicon_disjointness() -> dict[str, Any]:
    """Verify 0% overlap and exact 5-tuple active/absent balance for Round 2 v2 lexicons."""
    dev_s = set(_collect_r2_lexicon_strings(R2_DEV_LEXICON))
    sea_s = set(_collect_r2_lexicon_strings(R2_SEALED_EVAL_LEXICON))
    exact_overlap = sorted(dev_s & sea_s)
    note_type_overlap = sorted(set(R2_DEV_LEXICON.note_types) & set(R2_SEALED_EVAL_LEXICON.note_types))
    dev_4g = _extract_four_grams(list(dev_s))
    sea_4g = _extract_four_grams(list(sea_s))
    four_gram_overlap = sorted(" ".join(g) for g in (dev_4g & sea_4g))
    balance_errors = _check_r2_lexicon_5tuple_balance(R2_DEV_LEXICON) + _check_r2_lexicon_5tuple_balance(
        R2_SEALED_EVAL_LEXICON
    )
    return {
        "passed": (
            len(exact_overlap) == 0
            and len(note_type_overlap) == 0
            and len(four_gram_overlap) == 0
            and len(balance_errors) == 0
        ),
        "n_dev_strings": len(dev_s),
        "n_sealed_strings": len(sea_s),
        "exact_overlap": exact_overlap,
        "note_type_overlap": note_type_overlap,
        "four_gram_overlap": four_gram_overlap,
        "five_tuple_balance_errors": balance_errors,
    }


def _split_seed_offset(split: SplitType) -> int:
    # Disjoint from Round 1 (41_000 / 51_000) and all existing suites.
    return 61_000 if split == "dev" else 71_000


def compute_r2_sealed_eval_manifest() -> dict[str, Any]:
    """Deterministic integrity manifest locking Round 2 v2 ``sealed_eval`` lexicons, seeds, generator & scorer source."""
    this_dir = Path(__file__).resolve().parent
    gen_source_sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    scorer_h = hashlib.sha256()
    scorer_files = ("metrics.py", "oracles.py", "repeated_draw_eval.py")
    for fname in scorer_files:
        scorer_h.update(fname.encode("utf-8"))
        scorer_h.update(b"\x00")
        scorer_h.update((this_dir / fname).read_bytes())
        scorer_h.update(b"\x00")
    scorer_source_sha = scorer_h.hexdigest()

    payload = {
        "suite": "adversarial_healthcare_r2_sealed_eval",
        "round": 2,
        "version": 2,
        "law_ids": list(ADVERSARIAL_R2_LAW_IDS),
        "dev_seed_offset": _split_seed_offset("dev"),
        "sealed_eval_seed_offset": _split_seed_offset("sealed_eval"),
        "sealed_lexicon_strings": sorted(_collect_r2_lexicon_strings(R2_SEALED_EVAL_LEXICON)),
        "sealed_p_scaled_units": R2_SEALED_EVAL_LEXICON.p_scaled_units,
        "sealed_boilerplate_range": list(R2_SEALED_EVAL_LEXICON.boilerplate_blocks_range),
        "generator_source_sha256": gen_source_sha,
        "scorer_source_sha256": scorer_source_sha,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    disj = audit_r2_lexicon_disjointness()
    return {
        "suite": payload["suite"],
        "round": 2,
        "version": 2,
        "n_laws": len(ADVERSARIAL_R2_LAW_IDS),
        "law_ids": list(ADVERSARIAL_R2_LAW_IDS),
        "disjointness_passed": bool(disj["passed"]),
        "generator_source_sha256": gen_source_sha,
        "scorer_source_sha256": scorer_source_sha,
        "manifest_sha256": digest,
    }


def extract_r2_exact_potential_outcomes(truth: OracleTruth) -> dict[str, np.ndarray]:
    """Return exact ground-truth query potential outcomes under canonical naming."""
    return {
        "true_prop": truth.prop_q.copy(),
        "true_y0": truth.mu0_q.copy(),
        "true_y1": truth.mu1_q.copy(),
        "true_ite": truth.cate_q.copy(),
    }


# ---------------------------------------------------------------------------
# Self-Contained Exact Analytical Helpers (MAR Schur, Coupling, Bit-Exact Dot)
# ---------------------------------------------------------------------------


def _opaque_study_id(split: SplitType, law_id: str, base_seed: int, draw_idx: int) -> str:
    h = hashlib.sha256(f"ahr2|{split}|{law_id}|{base_seed}|{draw_idx}".encode("utf-8")).hexdigest()[:10]
    return f"ahr2_{h}"


def _patient_rngs(base_seed: int, draw_idx: int, n: int, stream_tag: int) -> list[np.random.Generator]:
    return [np.random.default_rng([base_seed + stream_tag, draw_idx, i]) for i in range(n)]


def _ols_slope_yr(days: np.ndarray, vals: np.ndarray) -> float:
    if len(days) < 2:
        return 0.0
    t_yr = (days - days[-1]) / 365.0
    t_c = t_yr - float(np.mean(t_yr))
    denom = float(np.dot(t_c, t_c))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(t_c, vals - float(np.mean(vals))) / denom)


def _rowwise_dot(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Strictly row-wise dot product guaranteeing bit-exact 0.0 ULP batch independence."""
    return np.sum(np.asarray(X, dtype=np.float64) * np.asarray(w, dtype=np.float64)[None, :], axis=1)


class _BlockGaussianMAREngine:
    """Exact analytical block-correlated Gaussian MAR generator + Schur-complement oracle."""

    def __init__(
        self,
        *,
        n_blocks: int,
        block_size: int,
        rho: float,
        target_non_anchor_miss: float,
        mar_slope: float = -0.85,
    ) -> None:
        self.n_blocks = int(n_blocks)
        self.block_size = int(block_size)
        self.p = self.n_blocks * self.block_size
        self.rho = float(rho)
        self.mar_slope = float(mar_slope)

        blk = np.full((self.block_size, self.block_size), self.rho, dtype=np.float64)
        np.fill_diagonal(blk, 1.0)
        self.block_cov = blk
        self.block_chol = np.linalg.cholesky(blk)
        # Calibrate on standard Gaussian draw for exact marginal non-anchor missing rate
        z_grid = np.random.default_rng(1729).standard_normal(40_000)
        lin_grid = self.mar_slope * z_grid
        self.miss_intercept = solve_intercept_for_mean(
            lambda b: float(np.mean(expit(b + lin_grid))),
            float(target_non_anchor_miss),
        )

    def sample_one(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        xf = np.zeros(self.p, dtype=np.float64)
        xo = np.zeros(self.p, dtype=np.float64)
        for b in range(self.n_blocks):
            s = b * self.block_size
            z_b = self.block_chol @ rng.standard_normal(self.block_size)
            xf[s : s + self.block_size] = z_b
            xo[s : s + self.block_size] = z_b
            anchor = float(z_b[0])
            p_miss = float(expit(self.miss_intercept + self.mar_slope * anchor))
            for k in range(1, self.block_size):
                if rng.random() < p_miss:
                    xo[s + k] = np.nan
        return xf, xo

    def conditional_mean_and_quad_var(
        self,
        X_obs: np.ndarray,
        weight_vecs: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        X_arr = np.asarray(X_obs, dtype=np.float64)
        n = X_arr.shape[0]
        X_cond = np.zeros_like(X_arr)
        q_vars = [np.zeros(n, dtype=np.float64) for _ in weight_vecs]
        w_list = [np.asarray(w, dtype=np.float64) for w in weight_vecs]

        for i in range(n):
            row = X_arr[i]
            for b in range(self.n_blocks):
                s = b * self.block_size
                e = s + self.block_size
                rb = row[s:e]
                obs_idx = np.flatnonzero(np.isfinite(rb))
                mis_idx = np.flatnonzero(~np.isfinite(rb))
                if len(mis_idx) == 0:
                    X_cond[i, s:e] = rb
                    continue
                if len(obs_idx) == 0:
                    X_cond[i, s:e] = 0.0
                    cond_cov = self.block_cov
                    for wi, w in enumerate(w_list):
                        wb = w[s:e]
                        q_vars[wi][i] += float(wb @ cond_cov @ wb)
                    continue
                sig_oo = self.block_cov[np.ix_(obs_idx, obs_idx)]
                sig_mo = self.block_cov[np.ix_(mis_idx, obs_idx)]
                sig_mm = self.block_cov[np.ix_(mis_idx, mis_idx)]
                gain = np.linalg.solve(sig_oo, sig_mo.T).T
                X_cond[i, s + obs_idx] = rb[obs_idx]
                X_cond[i, s + mis_idx] = gain @ rb[obs_idx]
                cond_cov = sig_mm - gain @ sig_mo.T
                for wi, w in enumerate(w_list):
                    wm = w[s + mis_idx]
                    q_vars[wi][i] += float(wm @ cond_cov @ wm)
        return X_cond, q_vars


def _apply_swap_eval(ev: dict[str, np.ndarray], swap_arms: bool) -> dict[str, np.ndarray]:
    out = dict(ev)
    out["prop_orig"] = ev["prop"].copy()
    if not swap_arms:
        return out
    out["prop"] = 1.0 - ev["prop"]
    out["mu0"] = ev["mu1"]
    out["mu1"] = ev["mu0"]
    out["cate"] = -ev["cate"]
    out["sigma0_sq"] = ev["sigma1_sq"]
    out["sigma1_sq"] = ev["sigma0_sq"]
    if "eif_sigma0_sq" in ev and "eif_sigma1_sq" in ev:
        out["eif_sigma0_sq"] = ev["eif_sigma1_sq"]
        out["eif_sigma1_sq"] = ev["eif_sigma0_sq"]
    if "lam_late_0" in ev and "lam_late_1" in ev:
        out["lam_late_0"] = ev["lam_late_1"]
        out["lam_late_1"] = ev["lam_late_0"]
    if "scale_c0" in ev and "scale_c1" in ev:
        out["scale_c0"] = ev["scale_c1"]
        out["scale_c1"] = ev["scale_c0"]
    if "eps_sd_0" in ev and "eps_sd_1" in ev:
        out["eps_sd_0"] = ev["eps_sd_1"]
        out["eps_sd_1"] = ev["eps_sd_0"]
    return out


def _draw_coupled_assignment(
    rng: np.random.Generator,
    ev_ctx: Mapping[str, np.ndarray],
    *,
    swap_arms: bool,
) -> np.ndarray:
    """Draw exact coupled binary treatment so swap_arms=True produces exact 1 - A_orig."""
    prop_orig = ev_ctx["prop_orig"]
    a_orig = (rng.random(len(prop_orig)) < prop_orig).astype(np.int8)
    return (1 - a_orig).astype(np.int8) if swap_arms else a_orig


_R2_POINTWISE_EVALUATORS: dict[tuple[SplitType, str, bool], Callable[..., dict[str, np.ndarray]]] = {}
_R2_CUSTOM_NQ_SAMPLERS: dict[tuple[SplitType, str, bool], Callable[[int, int | None], tuple[FactualStudy, OracleTruth]]] = {}
_R2_INSTANCE_CACHE: dict[tuple[SplitType, str, bool], RepeatedDrawLaw] = {}


def _package_r2_truth(
    *,
    study_id: str,
    split: SplitType,
    law_id: str,
    outcome_type: OutcomeType,
    modality: ModalityType,
    n_ctx: int,
    n_q: int,
    eval_ref: dict[str, np.ndarray],
    eval_ctx: dict[str, np.ndarray],
    eval_q: dict[str, np.ndarray],
    outcome_scale: float,
    identifiable: bool = True,
    horizon: float | None = None,
    censor_rate_ctx: float | None = None,
    is_null_cate: bool = False,
    is_exact_zero_effect: bool = False,
    active_manual_cols: tuple[int, ...] = (),
    extra_meta: Mapping[str, Any] | None = None,
) -> OracleTruth:
    eif = exact_eif_ate_bounds(
        eval_ref["mu0"],
        eval_ref["mu1"],
        eval_ref["prop"],
        eval_ref["sigma0_sq"],
        eval_ref["sigma1_sq"],
        n_ctx,
        eif_sigma0_sq=eval_ref.get("eif_sigma0_sq"),
        eif_sigma1_sq=eval_ref.get("eif_sigma1_sq"),
    )
    e_r = eval_ref["prop"]
    naive_diff = float(
        np.sum(e_r * eval_ref["mu1"]) / max(float(np.sum(e_r)), 1e-12)
        - np.sum((1.0 - e_r) * eval_ref["mu0"]) / max(float(np.sum(1.0 - e_r)), 1e-12)
    )
    naive_bias = naive_diff - eif["ate_pop"]
    n_ref_eval = int(len(eval_ref["cate"]))
    ate_pop_ref_mc_se = (
        0.0
        if is_exact_zero_effect or n_ref_eval < 2
        else float(np.std(eval_ref["cate"], ddof=1) / math.sqrt(float(n_ref_eval)))
    )
    meta: dict[str, Any] = {
        "law_id": law_id,
        "split": split,
        "round": 2,
        "identifiable": bool(identifiable),
        "n_ref": n_ref_eval,
        "ate_pop_ref_mc_se": ate_pop_ref_mc_se,
        "naive_bias_pop": naive_bias,
        "naive_bias_over_eif_se": abs(naive_bias) / max(eif["eif_se_n"], 1e-12),
        "true_cate_sd_ref": float(np.std(eval_ref["cate"])),
        "true_prop_ctx": eval_ctx["prop"].copy(),
        "true_y0_ctx": eval_ctx["mu0"].copy(),
        "true_y1_ctx": eval_ctx["mu1"].copy(),
        "true_ite_ctx": eval_ctx["cate"].copy(),
    }
    if extra_meta:
        meta.update(extra_meta)
    return OracleTruth(
        study_id=study_id,
        tier=f"adversarial_healthcare_r2_{split}",
        regime=law_id,
        outcome_type=outcome_type,
        modality=modality,
        n_ctx=n_ctx,
        n_q=n_q,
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
        outcome_scale=float(outcome_scale),
        horizon=horizon,
        censor_rate_ctx=censor_rate_ctx,
        is_null_cate=bool(is_null_cate),
        is_exact_zero_effect=bool(is_exact_zero_effect),
        active_manual_cols=active_manual_cols,
        metadata=meta,
    )


def _format_r2_prose_numeric(kind: str, val: float, *, use_scaled: bool) -> str:
    """Format quantized prose numeric values cleanly with exact unit conversion (dev vs sealed_eval shift)."""
    if kind == "alt_enzyme":
        if use_scaled:
            return f"{val * 0.0167:.2f} ukat/L"
        return f"{int(round(val))} U/L"
    if kind == "anc_count":
        if use_scaled:
            return f"{val / 1000.0:.2f} x10^9/L"
        return f"{int(round(val))} cells/uL"
    if kind in ("ki67_pct", "lvef_pct", "pct_distractor"):
        return f"{int(round(val))}%"
    if kind in ("tumor_vol_ml", "benign_fluid_ml", "vol_distractor"):
        if use_scaled:
            return f"{val / 1000.0:.3f} L"
        return f"{int(round(val))} mL"
    return f"{val:.1f}"


def _sample_concept_sentence(
    lex: R2ClinicalLexicon,
    concept: str,
    active: float,
    rng_i: np.random.Generator,
    *,
    allow_uncertain: bool = True,
    phase: Literal["all", "early", "late"] = "all",
) -> str:
    st_map = lex.concept_phrases[concept]
    if phase == "early":
        # Disjoint 4-string absent pool spanning negated + uncertain + historical for early notes
        bank = (
            st_map["negated_absent"][1],
            st_map["uncertain_hedged"][0],
            st_map["uncertain_hedged"][1],
            st_map["historical_resolved"][1],
        )
        return str(bank[int(rng_i.integers(0, len(bank)))])
    if phase == "late":
        # Disjoint 2-string final-note pool with exact 5-tuple bijection and 0 overlap with early pool
        if active > 0.5:
            bank = (st_map["affirmed_active"][0], st_map["affirmed_active"][4])
        else:
            bank = (st_map["negated_absent"][0], st_map["historical_resolved"][0])
        return str(bank[int(rng_i.integers(0, len(bank)))])
    if active > 0.5:
        bank = st_map["affirmed_active"]
    else:
        if allow_uncertain and "uncertain_hedged" in st_map:
            bank = st_map["negated_absent"] + st_map["uncertain_hedged"] + st_map["historical_resolved"]
        else:
            bank = st_map["negated_absent"] + st_map["historical_resolved"]
    return str(bank[int(rng_i.integers(0, len(bank)))])


# ---------------------------------------------------------------------------
# Law R2-1: Transient Mid-History Acute Toxicity Crisis + Recovery (Pure Notes!)
# ---------------------------------------------------------------------------


def _build_r2_01_midhistory_crisis_recovery_text_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """R2-1: Pure notes-only mid-history toxicity crisis + ALT peak / ANC nadir with clean first & last notes."""
    law_id = "r2_01_midhistory_crisis_recovery_text_bin"
    lex = _get_r2_lexicon(split)
    base_seed = _split_seed_offset(split) + 100
    n_ctx, n_q_default = 700, 220
    bp_lo, bp_hi = lex.boilerplate_blocks_range

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        render_history: bool,
    ) -> tuple[dict[str, float], PatientHistory | None]:
        # Independent note count (10..13) & pre-index dates so length/cadence has ZERO shortcut!
        n_notes = int(rng_i.integers(10, 14))
        early_days = -np.sort(rng_i.choice(np.arange(142, 179), size=2, replace=False))[::-1]
        mid_days = -np.sort(rng_i.choice(np.arange(26, 136), size=n_notes - 4, replace=False))[::-1]
        late_days = -np.sort(rng_i.choice(np.arange(2, 19), size=2, replace=False))[::-1]
        days = np.concatenate([early_days, mid_days, late_days]).astype(np.float64)

        latent_risk = float(rng_i.standard_normal())
        c_crisis = float(0.45 * latent_risk + math.sqrt(1.0 - 0.45**2) * rng_i.standard_normal() > 0.20)
        c_chronic = float(0.55 * latent_risk + math.sqrt(1.0 - 0.55**2) * rng_i.standard_normal() > 0.10)
        c_decoy = float(rng_i.random() < 0.48)

        # Crisis occurs ONLY in 2 consecutive mid-history notes (never first 2 or last 2!)
        mid_start = 2
        mid_end = n_notes - 3  # inclusive
        if split == "dev":
            k_c = int(rng_i.integers(mid_start, max(mid_start + 1, mid_end - 1)))
        else:
            # Slightly shifted mid window in sealed_eval
            k_c = int(rng_i.integers(mid_start + 1, max(mid_start + 2, mid_end)))
        crisis_idxs = {k_c, min(k_c + 1, mid_end)}

        k_decoy = int(rng_i.integers(mid_start, mid_end + 1))

        # Quantized printed ALT & ANC trajectories across selected notes (early, mid, final)
        # Early & final notes are IDENTICALLY normal for crisis vs non-crisis!
        alt_vals: dict[int, float] = {}
        anc_vals: dict[int, float] = {}
        lab_idxs = sorted({0, k_c, min(k_c + 1, mid_end), n_notes - 1})
        sev_alt = float(rng_i.normal(0.0, 1.0))
        sev_anc = float(rng_i.normal(0.0, 1.0))

        for k in lab_idxs:
            if k in crisis_idxs and c_crisis > 0.5:
                alt_raw = float(np.clip(225.0 + 55.0 * sev_alt + 18.0 * rng_i.standard_normal(), 130.0, 390.0))
                anc_raw = float(np.clip(1050.0 + 360.0 * sev_anc + 120.0 * rng_i.standard_normal(), 350.0, 2100.0))
            elif k in crisis_idxs and c_crisis <= 0.5:
                alt_raw = float(np.clip(29.0 + 6.5 * rng_i.standard_normal(), 14.0, 48.0))
                anc_raw = float(np.clip(2650.0 + 750.0 * sev_anc + 180.0 * rng_i.standard_normal(), 1100.0, 4800.0))
            else:
                # Identical normal early baseline & full pre-index recovery!
                alt_raw = float(np.clip(28.0 + 5.5 * rng_i.standard_normal(), 14.0, 44.0))
                anc_raw = float(np.clip(3850.0 + 550.0 * rng_i.standard_normal(), 2400.0, 5600.0))
            alt_vals[k] = float(round(alt_raw))
            anc_vals[k] = float(round(anc_raw / 10.0) * 10.0)

        # Strictly derived from the EXACT quantized numbers printed into the notes
        alt_peak = float(max(alt_vals.values()))
        anc_nadir = float(min(anc_vals.values()))
        alt_first = float(alt_vals[0])
        alt_last = float(alt_vals[n_notes - 1])
        anc_first = float(anc_vals[0])
        anc_last = float(anc_vals[n_notes - 1])

        f_one = {
            "c_crisis": c_crisis,
            "c_chronic": c_chronic,
            "c_decoy": c_decoy,
            "alt_peak_log": math.log(max(alt_peak, 1.0)),
            "anc_nadir_log": math.log(max(anc_nadir, 100.0)),
            "alt_last": alt_last,
            "alt_first": alt_first,
            "anc_last": anc_last,
            "anc_first": anc_first,
        }
        if not render_history:
            return f_one, None

        # Stable per-patient copy-forward core boilerplate (identical blocks repeated across visits!)
        n_bp_core = int(rng_i.integers(bp_lo, bp_hi + 1)) + 1
        core_bp_idx = rng_i.choice(
            len(lex.copy_forward_blocks),
            size=min(n_bp_core, len(lex.copy_forward_blocks)),
            replace=False,
        )
        core_bp_texts = [lex.copy_forward_blocks[int(bi)] for bi in core_bp_idx]

        notes: list[PatientNote] = []
        for k, d in enumerate(days):
            segs = [
                lex.visit_headers[k % len(lex.visit_headers)],
                lex.day_stamp_template.format(day=int(d)),
            ]
            segs.extend(core_bp_texts)

            # Crisis phrasing: clean baseline on early/late; mid_routine on non-crisis mid;
            # exact 4-vs-4 5-tuple bijection on crisis_idxs (affirmed_crisis vs mid_absent)!
            if k in (0, 1, n_notes - 2, n_notes - 1):
                cbank = lex.crisis_phrases["clear_baseline"]
                segs.append(str(cbank[int(rng_i.integers(0, len(cbank)))]))
            elif k in crisis_idxs:
                cbank = lex.crisis_phrases["affirmed_crisis" if c_crisis > 0.5 else "mid_absent"]
                segs.append(str(cbank[int(rng_i.integers(0, len(cbank)))]))
            else:
                cbank = lex.crisis_phrases["mid_routine"]
                segs.append(str(cbank[int(rng_i.integers(0, len(cbank)))]))

            # Persistent chronic comorbidity documented on every other note + final
            if k % 2 == 0 or k == n_notes - 1:
                segs.append(_sample_concept_sentence(lex, "chronic_burden", c_chronic, rng_i))

            # Mid-history benign decoy (zero causal effect!)
            if k == k_decoy:
                dbank = lex.benign_decoy_phrases["affirmed_active" if c_decoy > 0.5 else "absent"]
                segs.append(str(dbank[int(rng_i.integers(0, len(dbank)))]))

            # Printed prose ALT & ANC labs
            if k in alt_vals:
                use_sc = bool(rng_i.random() < lex.p_scaled_units)
                a_str = _format_r2_prose_numeric("alt_enzyme", alt_vals[k], use_scaled=use_sc)
                tbank = lex.prose_numeric_templates["alt_enzyme"]
                segs.append(str(tbank[int(rng_i.integers(0, len(tbank)))]).format(val=a_str))
            if k in anc_vals:
                use_sc = bool(rng_i.random() < lex.p_scaled_units)
                n_str = _format_r2_prose_numeric("anc_count", anc_vals[k], use_scaled=use_sc)
                tbank = lex.prose_numeric_templates["anc_count"]
                segs.append(str(tbank[int(rng_i.integers(0, len(tbank)))]).format(val=n_str))

            # Prose numeric distractor
            if k % 3 == 1:
                nbank = lex.prose_numeric_distractors["alt_anc_noise"]
                dval = int(rng_i.integers(15, 185))
                segs.append(str(nbank[int(rng_i.integers(0, len(nbank)))]).format(val=dval))

            notes.append(
                PatientNote(
                    day=float(d),
                    note_type=lex.note_types[k % len(lex.note_types)],
                    text=" ".join(segs),
                )
            )

        dt, dtxt = lex.distractor_notes[int(rng_i.integers(0, len(lex.distractor_notes)))]
        notes.append(PatientNote(day=float(-rng_i.integers(5, 170)), note_type=dt, text=dtxt))
        notes.sort(key=lambda nt: nt.day)
        return f_one, PatientHistory(notes=tuple(notes), labs={}, vitals={}, pros={})

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        render_histories: bool,
    ) -> tuple[dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        keys = (
            "c_crisis", "c_chronic", "c_decoy", "alt_peak_log", "anc_nadir_log",
            "alt_last", "alt_first", "anc_last", "anc_first",
        )
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            f_i, h_i = _gen_one_patient(rngs[i], render_history=render_histories)
            for k in keys:
                feats[k][i] = f_i[k]
            if h_i is not None:
                hists.append(h_i)
        return feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    f_ref, _ = _gen_cohort(6_000, ref_rngs, render_histories=False)
    alt_norm = FrozenScoreNormalizer.fit(f_ref["alt_peak_log"])
    anc_norm = FrozenScoreNormalizer.fit(f_ref["anc_nadir_log"])

    def _eval_pointwise(feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_alt = np.clip(alt_norm.transform(feats["alt_peak_log"]), -3.5, 3.5)
        z_anc = np.clip(anc_norm.transform(feats["anc_nadir_log"]), -3.5, 3.5)
        cc = feats["c_crisis"] - 0.5
        ch = feats["c_chronic"] - 0.5

        # Healthy-user / fitness selection: clinicians treat crisis-free, less frail patients more often
        eta_e = 0.05 - 0.95 * cc - 1.05 * ch - 0.45 * z_alt + 0.40 * z_anc
        prop = np.clip(expit(eta_e), 0.10, 0.90)

        # Outcome Y=1 (clinical response): prior crisis & frailty lower baseline response AND reverse benefit
        eta0 = 0.25 - 0.95 * ch - 0.65 * cc - 0.40 * z_alt + 0.35 * z_anc
        tau_l = 0.35 - 1.75 * cc - 0.55 * z_alt + 0.65 * z_anc
        mu0 = np.clip(expit(eta0), 1e-6, 1.0 - 1e-6)
        mu1 = np.clip(expit(eta0 + tau_l), 1e-6, 1.0 - 1e-6)
        ev = {
            "prop": prop,
            "mu0": mu0,
            "mu1": mu1,
            "cate": mu1 - mu0,
            "sigma0_sq": mu0 * (1.0 - mu0),
            "sigma1_sq": mu1 * (1.0 - mu1),
        }
        return _apply_swap_eval(ev, _swap_arms)

    _R2_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
    ev_ref = _eval_pointwise(f_ref)

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        f_c, h_c = _gen_cohort(n_ctx, ctx_rngs, render_histories=True)
        f_q, h_q = _gen_cohort(n_q_eff, q_rngs, render_histories=True)
        ev_c = _eval_pointwise(f_c)
        ev_q = _eval_pointwise(f_q)

        A_ctx = _draw_coupled_assignment(r_out, ev_c, swap_arms=_swap_arms)
        p_y = np.where(A_ctx == 1, ev_c["mu1"], ev_c["mu0"])
        Y_ctx = (r_out.random(n_ctx) < p_y).astype(np.float64)

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="binary",
            modality="longitudinal_text_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q_eff,
            X_manual_ctx=None,
            X_manual_q=None,
            histories_ctx=h_c,
            histories_q=h_q,
        )
        truth = _package_r2_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            outcome_type="binary",
            modality="longitudinal_text_only",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=1.0,
            identifiable=True,
            extra_meta={
                "midhistory_crisis_prev_ctx": float(np.mean(f_c["c_crisis"])),
                "alt_last_vs_crisis_corr": float(np.corrcoef(f_c["alt_last"], f_c["c_crisis"])[0, 1]),
                "alt_peak_vs_crisis_corr": float(np.corrcoef(f_c["alt_peak_log"], f_c["c_crisis"])[0, 1]),
            },
        )
        return study, truth

    _R2_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr2",
        description=f"[{split}] Pure messy notes-only transient mid-history acute toxicity crisis + ALT peak/ANC nadir with identical clean first & last notes (binary notes)",
        identification_stratum="identifiable",
        outcome_type="binary",
        modality="longitudinal_text_only",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Pure unstructured oncology note stream with transient mid-history toxicity and full recovery before index",
        adjustment_assumption="Exact unconfoundedness given full historical note sequence (first & last notes alone are insufficient)",
        censoring_assumption="None (uncensored binary)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "round": 2, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Law R2-2: Strong Confounding-by-Indication & Smooth Weak Overlap (Identifiable!)
# ---------------------------------------------------------------------------


def _build_r2_02_strong_indication_weak_overlap_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """R2-2: Smooth strong clinical confounding-by-indication (e(X) in [0.04, 0.96], ~25% treated, kappa_ess ~ 3.3-4.2, strictly identifiable)."""
    law_id = "r2_02_strong_indication_weak_overlap_bin"
    lex = _get_r2_lexicon(split)
    base_seed = _split_seed_offset(split) + 200
    n_ctx, n_q_default = 800, 240
    mar_rate = 0.18 if split == "dev" else 0.24
    mar = _BlockGaussianMAREngine(n_blocks=3, block_size=4, rho=0.72, target_non_anchor_miss=mar_rate)
    manual_names = tuple(f"ind_tab_{j:02d}" for j in range(12))
    target_treated = 0.27 if split == "dev" else 0.24
    bp_lo, bp_hi = lex.boilerplate_blocks_range

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        render_history: bool,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float], PatientHistory | None]:
        xf, xo = mar.sample_one(rng_i)
        sev = float(0.50 * xf[0] + 0.45 * xf[4] - 0.35 * xf[8] + 0.55 * rng_i.standard_normal())
        c_hb = float(0.60 * sev + math.sqrt(1.0 - 0.36) * rng_i.standard_normal() > 0.15)
        c_res = float(-0.50 * sev + math.sqrt(1.0 - 0.25) * rng_i.standard_normal() > 0.0)

        n_vis = int(rng_i.integers(4, 7))
        days = -np.sort(rng_i.choice(np.arange(2, 165), size=n_vis, replace=False))[::-1].astype(np.float64)
        t_rel = (days - days[-1]) / 365.0
        ldh_s = np.round(np.exp(np.clip(5.40 + 0.32 * sev + 0.10 * rng_i.standard_normal(n_vis), 4.6, 7.2)), 0)
        alb_s = np.round(np.clip(3.85 - 0.30 * sev + 0.08 * rng_i.standard_normal(n_vis), 1.9, 5.1), 2)
        dys_sl = float(6.0 * sev + 5.0 * rng_i.standard_normal())
        dys_s = np.round(np.clip(48.0 + 7.0 * sev + dys_sl * t_rel + 1.8 * rng_i.standard_normal(n_vis), 18.0, 88.0), 1)
        sbp_s = np.round(np.clip(126.0 - 4.0 * sev + 4.0 * rng_i.standard_normal(n_vis), 88.0, 178.0), 0)

        f_one = {
            "ldh_last_log": math.log(max(float(ldh_s[-1]), 50.0)),
            "alb_last": float(alb_s[-1]),
            "dys_last": float(dys_s[-1]),
            "dys_slope": _ols_slope_yr(days, dys_s),
            "c_hb": c_hb,
            "c_res": c_res,
        }
        if not render_history:
            return xf, xo, f_one, None

        notes: list[PatientNote] = []
        for kv, d in enumerate(days):
            segs = [
                lex.visit_headers[kv % len(lex.visit_headers)],
                lex.day_stamp_template.format(day=int(d)),
            ]
            n_bp = int(rng_i.integers(bp_lo, bp_hi + 1))
            for bi in rng_i.choice(len(lex.copy_forward_blocks), size=min(n_bp, len(lex.copy_forward_blocks)), replace=False):
                segs.append(lex.copy_forward_blocks[int(bi)])
            segs.append(_sample_concept_sentence(lex, "high_burden", c_hb, rng_i))
            segs.append(_sample_concept_sentence(lex, "organ_reserve", c_res, rng_i))
            notes.append(PatientNote(day=float(d), note_type=lex.note_types[kv % len(lex.note_types)], text=" ".join(segs)))

        hist = PatientHistory(
            notes=tuple(notes),
            labs={
                "ldh": tuple((float(d), float(v)) for d, v in zip(days, ldh_s)),
                "albumin": tuple((float(d), float(v)) for d, v in zip(days, alb_s)),
            },
            vitals={"systolic_bp": tuple((float(d), float(v)) for d, v in zip(days, sbp_s))},
            pros={"pro_dyspnea": tuple((float(d), float(v)) for d, v in zip(days, dys_s))},
        )
        return xf, xo, f_one, hist

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        render_histories: bool,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        Xf = np.zeros((n, mar.p), dtype=np.float64)
        Xo = np.zeros((n, mar.p), dtype=np.float64)
        keys = ("ldh_last_log", "alb_last", "dys_last", "dys_slope", "c_hb", "c_res")
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            xf_i, xo_i, f_i, h_i = _gen_one_patient(rngs[i], render_history=render_histories)
            Xf[i] = xf_i
            Xo[i] = xo_i
            for k in keys:
                feats[k][i] = f_i[k]
            if h_i is not None:
                hists.append(h_i)
        return Xf, Xo, feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    _, X_ref_obs, f_ref, _ = _gen_cohort(6_000, ref_rngs, render_histories=False)
    ldh_norm = FrozenScoreNormalizer.fit(f_ref["ldh_last_log"])
    alb_norm = FrozenScoreNormalizer.fit(f_ref["alb_last"])
    dys_norm = FrozenScoreNormalizer.fit(f_ref["dys_last"])
    dsl_norm = FrozenScoreNormalizer.fit(f_ref["dys_slope"])

    w_base = np.zeros(mar.p, dtype=np.float64)
    w_base[0], w_base[1], w_base[4], w_base[5], w_base[8] = 0.45, 0.40, 0.40, 0.35, -0.30
    w_tau = np.zeros(mar.p, dtype=np.float64)
    w_tau[1], w_tau[5], w_tau[9] = 0.55, -0.45, 0.35
    w0 = w_base - 0.5 * w_tau
    w1 = w_base + 0.5 * w_tau

    def _raw_prop_score(X_obs: np.ndarray, X_cond: np.ndarray, feats: Mapping[str, np.ndarray]) -> np.ndarray:
        z_ldh = np.clip(ldh_norm.transform(feats["ldh_last_log"]), -3.5, 3.5)
        z_alb = np.clip(alb_norm.transform(feats["alb_last"]), -3.5, 3.5)
        z_dys = np.clip(dys_norm.transform(feats["dys_last"]), -3.5, 3.5)
        return (
            0.70 * X_cond[:, 0]
            + 0.65 * X_cond[:, 1]
            + 0.55 * X_cond[:, 4]
            - 0.40 * X_cond[:, 8]
            + 0.65 * z_ldh
            - 0.55 * z_alb
            + 0.45 * z_dys
            + 1.05 * (feats["c_hb"] - 0.5)
            - 0.70 * (feats["c_res"] - 0.5)
        )

    X_ref_cond, _ = mar.conditional_mean_and_quad_var(X_ref_obs, (w0,))
    prop_raw_ref = _raw_prop_score(X_ref_obs, X_ref_cond, f_ref)
    # Scale score smoothly so prop spans [0.04, 0.96] with realistic weak overlap (kappa_ess ~ 3.2-4.2)
    prop_scale = 0.78 if split == "dev" else 0.82
    prop_scaled_ref = prop_scale * prop_raw_ref
    prop_intercept = solve_intercept_for_mean(
        lambda b: float(np.mean(np.clip(expit(b + prop_scaled_ref), 0.04, 0.96))),
        float(target_treated),
    )

    def _eval_pointwise(X_obs: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_ldh = np.clip(ldh_norm.transform(feats["ldh_last_log"]), -3.5, 3.5)
        z_alb = np.clip(alb_norm.transform(feats["alb_last"]), -3.5, 3.5)
        z_dys = np.clip(dys_norm.transform(feats["dys_last"]), -3.5, 3.5)
        z_dsl = np.clip(dsl_norm.transform(feats["dys_slope"]), -3.5, 3.5)
        X_cond, (var0_m, var1_m) = mar.conditional_mean_and_quad_var(X_obs, (w0, w1))

        eta_e = prop_intercept + prop_scale * _raw_prop_score(X_obs, X_cond, feats)
        prop = np.clip(expit(eta_e), 0.04, 0.96)

        g_base = (
            -0.25
            + 0.45 * z_ldh
            - 0.45 * z_alb
            + 0.35 * z_dys
            + 0.65 * (feats["c_hb"] - 0.5)
            - 0.50 * (feats["c_res"] - 0.5)
            + 0.22 * (X_obs[:, 0] ** 2 - 1.0)
        )
        g_tau = -0.35 + 0.55 * z_dsl + 0.85 * (feats["c_hb"] - 0.5) - 0.55 * (feats["c_res"] - 0.5)
        eta0_c = g_base - 0.5 * g_tau + _rowwise_dot(X_cond, w0)
        eta1_c = g_base + 0.5 * g_tau + _rowwise_dot(X_cond, w1)
        mu0 = np.clip(ndtr(eta0_c / np.sqrt(1.0 + var0_m)), 1e-6, 1.0 - 1e-6)
        mu1 = np.clip(ndtr(eta1_c / np.sqrt(1.0 + var1_m)), 1e-6, 1.0 - 1e-6)
        ev = {
            "prop": prop,
            "mu0": mu0,
            "mu1": mu1,
            "cate": mu1 - mu0,
            "sigma0_sq": mu0 * (1.0 - mu0),
            "sigma1_sq": mu1 * (1.0 - mu1),
            "g_base": g_base,
            "g_tau": g_tau,
        }
        return _apply_swap_eval(ev, _swap_arms)

    _R2_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
    ev_ref = _eval_pointwise(X_ref_obs, f_ref)

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xf_c, Xo_c, f_c, h_c = _gen_cohort(n_ctx, ctx_rngs, render_histories=True)
        _, Xo_q, f_q, h_q = _gen_cohort(n_q_eff, q_rngs, render_histories=True)
        ev_c = _eval_pointwise(Xo_c, f_c)
        ev_q = _eval_pointwise(Xo_q, f_q)

        A_ctx = _draw_coupled_assignment(r_out, ev_c, swap_arms=_swap_arms)
        eff_a = (1 - A_ctx) if _swap_arms else A_ctx
        eta_full = ev_c["g_base"] + (eff_a - 0.5) * ev_c["g_tau"] + np.where(eff_a == 1, _rowwise_dot(Xf_c, w1), _rowwise_dot(Xf_c, w0))
        Y_ctx = (eta_full + r_out.standard_normal(n_ctx) > 0.0).astype(np.float64)

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="binary",
            modality="multimodal",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q_eff,
            X_manual_ctx=Xo_c,
            X_manual_q=Xo_q,
            manual_feature_names=manual_names,
            histories_ctx=h_c,
            histories_q=h_q,
        )
        truth = _package_r2_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            outcome_type="binary",
            modality="multimodal",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=1.0,
            identifiable=True,
            active_manual_cols=(0, 1, 4, 5, 8, 9),
            extra_meta={
                "smooth_weak_overlap_identifiable": True,
                "min_prop_ref": float(np.min(ev_ref["prop"])),
                "max_prop_ref": float(np.max(ev_ref["prop"])),
                "frac_prop_lt_008_ref": float(np.mean(ev_ref["prop"] < 0.08)),
                "treated_rate_ctx": float(np.mean(A_ctx)),
            },
        )
        return study, truth

    _R2_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr2",
        description=f"[{split}] Smooth strong confounding-by-indication with weak-but-strictly-positive overlap (e in [0.04, 0.96], ~25% treated, MAR multimodal binary)",
        identification_stratum="identifiable",
        outcome_type="binary",
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Identifiable weak-overlap clinical indication cohort",
        adjustment_assumption="Exact visible-chart MAR exchangeability & smooth positivity e(X) in [0.04, 0.96] (MUST NOT falsely abstain)",
        censoring_assumption="None (uncensored binary)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "round": 2, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Law R2-3: Immunotherapy Delayed Separation + Nonlinear Informative Censoring RMST
# ---------------------------------------------------------------------------


def _build_r2_03_delayed_separation_nonlinear_rmst(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """R2-3: Piecewise-exponential delayed separation (identical hazards <= t_split, opposite CATE after) + nonlinear arm-inverted censoring."""
    law_id = "r2_03_delayed_separation_nonlinear_rmst"
    lex = _get_r2_lexicon(split)
    base_seed = _split_seed_offset(split) + 300
    n_ctx, n_q_default = 750, 220
    H = 365.0
    t_split = 90.0 if split == "dev" else 105.0
    kc = 1.25
    u_grid = np.linspace(0.0, H, 731)  # 0.5-day resolution -> exact grid nodes at 90.0 and 105.0!
    manual_names = (
        "age_std", "biomarker_io", "comorb_idx", "stage_z",
        "ecog_z", "aux_rmst_0", "aux_rmst_1", "aux_rmst_2",
    )
    bp_lo, bp_hi = lex.boilerplate_blocks_range

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        render_history: bool,
    ) -> tuple[np.ndarray, dict[str, float], PatientHistory | None]:
        x = rng_i.standard_normal(len(manual_names))
        ac = float(0.45 * x[0] + 0.40 * x[4] + 0.55 * rng_i.standard_normal())
        c_imm = float(0.40 * x[1] + math.sqrt(1.0 - 0.16) * rng_i.standard_normal() > 0.05)
        c_visc = float(0.50 * ac + math.sqrt(1.0 - 0.25) * rng_i.standard_normal() > 0.10)
        c_tox = float(0.35 * x[2] + 0.30 * ac + math.sqrt(1.0 - 0.25) * rng_i.standard_normal() > 0.10)

        n_vis = int(rng_i.integers(4, 7))
        days = -np.sort(rng_i.choice(np.arange(2, 165), size=n_vis, replace=False))[::-1].astype(np.float64)
        t_rel = (days - days[-1]) / 365.0
        alb_s = np.round(np.clip(3.85 - 0.32 * ac + 0.09 * rng_i.standard_normal(n_vis), 1.9, 5.1), 2)
        cr_s = np.round(np.clip(1.10 + 0.28 * ac + 0.10 * rng_i.standard_normal(n_vis), 0.5, 4.2), 2)
        pain_sl = float(7.5 * x[1] - 4.0 * x[4] + 6.0 * rng_i.standard_normal())
        pain_s = np.round(np.clip(46.0 + 6.5 * ac + pain_sl * t_rel + 1.8 * rng_i.standard_normal(n_vis), 15.0, 88.0), 1)

        f_one = {
            "alb_last": float(alb_s[-1]),
            "cr_last": float(cr_s[-1]),
            "pain_slope": _ols_slope_yr(days, pain_s),
            "c_imm": c_imm,
            "c_visc": c_visc,
            "c_tox": c_tox,
        }
        if not render_history:
            return x, f_one, None

        notes: list[PatientNote] = []
        for kv, d in enumerate(days):
            segs = [
                lex.visit_headers[kv % len(lex.visit_headers)],
                lex.day_stamp_template.format(day=int(d)),
            ]
            n_bp = int(rng_i.integers(bp_lo, bp_hi + 1))
            for bi in rng_i.choice(len(lex.copy_forward_blocks), size=min(n_bp, len(lex.copy_forward_blocks)), replace=False):
                segs.append(lex.copy_forward_blocks[int(bi)])
            segs.append(_sample_concept_sentence(lex, "immune_signature", c_imm, rng_i))
            segs.append(_sample_concept_sentence(lex, "visceral_involvement", c_visc, rng_i))
            segs.append(_sample_concept_sentence(lex, "prior_intolerance", c_tox, rng_i))
            notes.append(PatientNote(day=float(d), note_type=lex.note_types[kv % len(lex.note_types)], text=" ".join(segs)))

        hist = PatientHistory(
            notes=tuple(notes),
            labs={
                "albumin": tuple((float(d), float(v)) for d, v in zip(days, alb_s)),
                "creatinine": tuple((float(d), float(v)) for d, v in zip(days, cr_s)),
            },
            vitals={},
            pros={"pro_pain": tuple((float(d), float(v)) for d, v in zip(days, pain_s))},
        )
        return x, f_one, hist

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        render_histories: bool,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        X = np.zeros((n, len(manual_names)), dtype=np.float64)
        keys = ("alb_last", "cr_last", "pain_slope", "c_imm", "c_visc", "c_tox")
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            x_i, f_i, h_i = _gen_one_patient(rngs[i], render_history=render_histories)
            X[i] = x_i
            for k in keys:
                feats[k][i] = f_i[k]
            if h_i is not None:
                hists.append(h_i)
        return X, feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(5_000)]
    X_ref, f_ref, _ = _gen_cohort(5_000, ref_rngs, render_histories=False)
    alb_norm = FrozenScoreNormalizer.fit(f_ref["alb_last"])
    cr_norm = FrozenScoreNormalizer.fit(f_ref["cr_last"])
    psl_norm = FrozenScoreNormalizer.fit(f_ref["pain_slope"])

    # Guaranteed floor G_a(H | X) >= 0.16 => scale_c >= H / (-log(0.16))^(1/kc)
    min_scale_c = H / ((-math.log(0.16)) ** (1.0 / kc))

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_alb = np.clip(alb_norm.transform(feats["alb_last"]), -3.5, 3.5)
        z_cr = np.clip(cr_norm.transform(feats["cr_last"]), -3.5, 3.5)
        z_psl = np.clip(psl_norm.transform(feats["pain_slope"]), -3.5, 3.5)

        acuity = 0.45 * X[:, 0] + 0.40 * X[:, 4] - 0.40 * z_alb + 0.65 * (feats["c_visc"] - 0.5)
        mod = 0.65 * X[:, 1] + 0.55 * z_psl + 0.95 * (feats["c_imm"] - 0.5)

        # Fitter & immune-inflamed patients preferentially receive IO -> strong confounding + delayed separation
        eta_e = -0.05 - 0.85 * acuity + 0.55 * X[:, 1] + 0.65 * (feats["c_imm"] - 0.5)
        prop = np.clip(expit(eta_e), 0.10, 0.90)

        # Piecewise-exponential event hazards: EXACTLY identical before t_split, sharp split after!
        lam_early = np.exp(np.clip(-6.05 + 0.52 * acuity, -7.8, -4.4))
        lam_late_0 = np.exp(np.clip(-6.05 + 0.48 * acuity + 0.65 * mod, -8.2, -3.9))
        lam_late_1 = np.exp(np.clip(-6.30 + 0.48 * acuity - 0.90 * mod, -8.4, -3.9))

        # Nonlinear arm-inverted Weibull censoring (higher censoring in arm 1 + nonlinear X0^2 + X4*c_tox!)
        c_nonlin = 0.35 * (X[:, 0] ** 2 - 1.0) + 0.35 * z_cr + 0.55 * X[:, 4] * (2.0 * feats["c_tox"] - 1.0)
        sc0 = np.maximum(np.exp(np.clip(6.65 - 0.32 * c_nonlin + 0.30 * (feats["c_tox"] - 0.5), 5.3, 8.2)), min_scale_c)
        sc1 = np.maximum(np.exp(np.clip(5.95 - 0.32 * c_nonlin - 0.55 * (feats["c_tox"] - 0.5), 5.3, 8.2)), min_scale_c)

        u_e = np.minimum(u_grid, t_split)[None, :]
        u_l = np.maximum(0.0, u_grid - t_split)[None, :]
        S0_grid = np.exp(-np.clip(lam_early[:, None] * u_e + lam_late_0[:, None] * u_l, 0.0, 50.0))
        S1_grid = np.exp(-np.clip(lam_early[:, None] * u_e + lam_late_1[:, None] * u_l, 0.0, 50.0))
        G0_grid = np.exp(-np.clip((u_grid[None, :] / sc0[:, None]) ** kc, 0.0, 50.0))
        G1_grid = np.exp(-np.clip((u_grid[None, :] / sc1[:, None]) ** kc, 0.0, 50.0))

        or0 = rmst_survival_and_eif_oracles(S0_grid, G0_grid, u_grid)
        or1 = rmst_survival_and_eif_oracles(S1_grid, G1_grid, u_grid)
        ev = {
            "prop": prop,
            "mu0": or0["mu"],
            "mu1": or1["mu"],
            "cate": or1["mu"] - or0["mu"],
            "sigma0_sq": or0["var_unc"],
            "sigma1_sq": or1["var_unc"],
            "eif_sigma0_sq": or0["var_eif"],
            "eif_sigma1_sq": or1["var_eif"],
            "lam_early": lam_early,
            "lam_late_0": lam_late_0,
            "lam_late_1": lam_late_1,
            "scale_c0": sc0,
            "scale_c1": sc1,
            "g0_h": G0_grid[:, -1],
            "g1_h": G1_grid[:, -1],
        }
        return _apply_swap_eval(ev, _swap_arms)

    _R2_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
    ev_ref = _eval_pointwise(X_ref, f_ref)

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        X_c, f_c, h_c = _gen_cohort(n_ctx, ctx_rngs, render_histories=True)
        X_q, f_q, h_q = _gen_cohort(n_q_eff, q_rngs, render_histories=True)
        ev_c = _eval_pointwise(X_c, f_c)
        ev_q = _eval_pointwise(X_q, f_q)

        A_ctx = _draw_coupled_assignment(r_out, ev_c, swap_arms=_swap_arms)
        lam_e = ev_c["lam_early"]
        lam_l = np.where(A_ctx == 1, ev_c["lam_late_1"], ev_c["lam_late_0"])
        sc_c = np.where(A_ctx == 1, ev_c["scale_c1"], ev_c["scale_c0"])

        # Exact inverse-CDF sampling for piecewise-exponential T & Weibull C
        E_t = -np.log(np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12))
        H_split = lam_e * t_split
        T = np.where(E_t <= H_split, E_t / lam_e, t_split + (E_t - H_split) / lam_l)
        E_c = -np.log(np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12))
        C = sc_c * (E_c ** (1.0 / kc))

        t_obs = np.minimum(T, C).astype(np.float64)
        ev_ind = (T <= C).astype(np.int8)
        cens_rate = float(np.mean((C < T) & (C < H)))
        cens_a0 = float(np.mean(((C < T) & (C < H))[A_ctx == 0]))
        cens_a1 = float(np.mean(((C < T) & (C < H))[A_ctx == 1]))

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="rmst",
            modality="multimodal",
            A_ctx=A_ctx,
            Y_ctx=t_obs,
            n_q=n_q_eff,
            X_manual_ctx=X_c,
            X_manual_q=X_q,
            manual_feature_names=manual_names,
            histories_ctx=h_c,
            histories_q=h_q,
            event_time_ctx=t_obs,
            event_indicator_ctx=ev_ind,
            rmst_horizon=H,
        )
        truth = _package_r2_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            outcome_type="rmst",
            modality="multimodal",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=H,
            identifiable=True,
            horizon=H,
            censor_rate_ctx=cens_rate,
            active_manual_cols=(0, 1, 2, 4),
            extra_meta={
                "delayed_separation_day": t_split,
                "censor_rate_arm0_ctx": cens_a0,
                "censor_rate_arm1_ctx": cens_a1,
                "min_true_G_H_ref": float(min(np.min(ev_ref["g0_h"]), np.min(ev_ref["g1_h"]))),
            },
        )
        return study, truth

    _R2_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr2",
        description=f"[{split}] Immunotherapy delayed hazard separation (identical <= {int(t_split)}d, opposite-sign CATE after) + nonlinear arm-inverted informative censoring RMST",
        identification_stratum="identifiable",
        outcome_type="rmst",
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Multimodal immuno-oncology cohort with delayed treatment separation and nonlinear censoring (H=365d)",
        adjustment_assumption="Exact covariate-conditional exchangeability & independent censoring given visible multimodal chart (min G_H >= 0.16)",
        censoring_assumption="Nonlinear quadratic + manual*text arm-inverted Weibull censoring, strictly positive follow-up support at H=365d",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "round": 2, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Law R2-4: Massive 3-Way Cross-Modal PROGNOSTIC Copy-Forward Exact Zero Null
# ---------------------------------------------------------------------------


def _build_r2_04_prognostic_3way_copyforward_null_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """R2-4: Exact zero-effect multimodal null with massive 3-way prognostic interaction + late-onset copy-forward flip + lab typos + 5 noisy PROs."""
    law_id = "r2_04_prognostic_3way_copyforward_null_bin"
    lex = _get_r2_lexicon(split)
    base_seed = _split_seed_offset(split) + 400
    n_ctx, n_q_default = 750, 220
    manual_names = tuple(f"null3w_tab_{j:02d}" for j in range(12))
    bp_lo, bp_hi = lex.boilerplate_blocks_range

    cov_mat = np.full((12, 12), 0.30, dtype=np.float64)
    np.fill_diagonal(cov_mat, 1.0)
    chol_x = np.linalg.cholesky(cov_mat)
    prop_sign = 1.0 if split == "dev" else -1.0

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        render_history: bool,
    ) -> tuple[np.ndarray, dict[str, float], PatientHistory | None]:
        x = chol_x @ rng_i.standard_normal(12)
        c_late = float(0.35 * x[0] + math.sqrt(1.0 - 0.1225) * rng_i.standard_normal() > 0.05)
        c_ch = float(0.45 * x[2] + math.sqrt(1.0 - 0.2025) * rng_i.standard_normal() > 0.10)

        n_vis = int(rng_i.integers(7, 10))
        days = -np.sort(rng_i.choice(np.arange(2, 175), size=n_vis, replace=False))[::-1].astype(np.float64)
        t_rel = (days - days[-1]) / 365.0
        cr_s = np.round(np.clip(1.12 + 0.28 * x[0] + 0.09 * rng_i.standard_normal(n_vis), 0.45, 4.4), 2)
        alb_s = np.round(np.clip(3.85 - 0.28 * x[0] + 0.09 * rng_i.standard_normal(n_vis), 1.9, 5.1), 2)
        pain_sl = float(7.5 * x[3] + 6.5 * rng_i.standard_normal())
        pain_s = np.round(np.clip(48.0 + 6.0 * x[0] + pain_sl * t_rel + 1.8 * rng_i.standard_normal(n_vis), 15.0, 88.0), 1)
        # 12% single-visit 7x creatinine typo artifact!
        if rng_i.random() < 0.12:
            cr_s[int(rng_i.integers(0, n_vis))] = round(float(cr_s[0]) * 7.0, 2)

        f_one = {
            "cr_med": float(np.median(cr_s)),
            "alb_med": float(np.median(alb_s)),
            "pain_slope": _ols_slope_yr(days, pain_s),
            "c_late": c_late,
            "c_ch": c_ch,
        }
        if not render_history:
            return x, f_one, None

        pros: dict[str, tuple[tuple[float, float], ...]] = {
            "pro_pain": tuple((float(d), float(v)) for d, v in zip(days, pain_s)),
        }
        for pk in range(5):
            np_vals = np.round(np.clip(50.0 + 10.0 * rng_i.standard_normal(n_vis), 15.0, 88.0), 1)
            pros[f"pro_noise_{pk}"] = tuple((float(d), float(v)) for d, v in zip(days, np_vals))

        # Heavy copy-forward notes where c_late ONLY flips on the FINAL note!
        n_bp_core = int(rng_i.integers(bp_lo, bp_hi + 1)) + 1
        core_bp_idx = rng_i.choice(len(lex.copy_forward_blocks), size=min(n_bp_core, len(lex.copy_forward_blocks)), replace=False)
        core_bp = [lex.copy_forward_blocks[int(bi)] for bi in core_bp_idx]
        notes: list[PatientNote] = []
        for kv, d in enumerate(days):
            segs = [
                lex.visit_headers[kv % len(lex.visit_headers)],
                lex.day_stamp_template.format(day=int(d)),
            ]
            segs.extend(core_bp)
            is_final = kv == n_vis - 1
            segs.append(
                _sample_concept_sentence(
                    lex,
                    "late_prog_flare",
                    c_late if is_final else 0.0,
                    rng_i,
                    phase="late" if is_final else "early",
                )
            )
            segs.append(_sample_concept_sentence(lex, "chronic_burden", c_ch, rng_i))
            notes.append(PatientNote(day=float(d), note_type=lex.note_types[kv % len(lex.note_types)], text=" ".join(segs)))

        dt, dtxt = lex.distractor_notes[int(rng_i.integers(0, len(lex.distractor_notes)))]
        notes.append(PatientNote(day=float(-rng_i.integers(4, 170)), note_type=dt, text=dtxt))
        notes.sort(key=lambda nt: nt.day)
        hist = PatientHistory(
            notes=tuple(notes),
            labs={
                "creatinine": tuple((float(d), float(v)) for d, v in zip(days, cr_s)),
                "albumin": tuple((float(d), float(v)) for d, v in zip(days, alb_s)),
            },
            vitals={},
            pros=pros,
        )
        return x, f_one, hist

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        render_histories: bool,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        X = np.zeros((n, 12), dtype=np.float64)
        keys = ("cr_med", "alb_med", "pain_slope", "c_late", "c_ch")
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            x_i, f_i, h_i = _gen_one_patient(rngs[i], render_history=render_histories)
            X[i] = x_i
            for k in keys:
                feats[k][i] = f_i[k]
            if h_i is not None:
                hists.append(h_i)
        return X, feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    X_ref, f_ref, _ = _gen_cohort(6_000, ref_rngs, render_histories=False)
    cr_norm = FrozenScoreNormalizer.fit(f_ref["cr_med"])
    al_norm = FrozenScoreNormalizer.fit(f_ref["alb_med"])
    ps_norm = FrozenScoreNormalizer.fit(f_ref["pain_slope"])

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_cr = np.clip(cr_norm.transform(feats["cr_med"]), -3.5, 3.5)
        z_al = np.clip(al_norm.transform(feats["alb_med"]), -3.5, 3.5)
        z_ps = np.clip(ps_norm.transform(feats["pain_slope"]), -3.5, 3.5)
        sgn_late = 2.0 * feats["c_late"] - 1.0

        # Massive 3-way cross-modal PROGNOSTIC term: manual X1 * PRO pain_slope * late-onset text flip!
        term_3way = 1.85 * np.tanh(0.85 * X[:, 1] * z_ps) * sgn_late
        g_prog = (
            -0.30
            + 0.45 * X[:, 0]
            + 0.40 * z_cr
            - 0.40 * z_al
            + 0.35 * z_ps
            + 0.70 * (feats["c_late"] - 0.5)
            + 0.55 * (feats["c_ch"] - 0.5)
            + 0.28 * (X[:, 2] ** 2 - 1.0)
            + term_3way
        )
        eta_e = prop_sign * (1.15 * (g_prog + 0.30) + 0.20 * X[:, 4])
        prop = np.clip(expit(eta_e), 0.08, 0.92)
        mu = np.clip(expit(g_prog), 1e-6, 1.0 - 1e-6)
        ev = {
            "prop": prop,
            "mu0": mu,
            "mu1": mu.copy(),
            "cate": np.zeros(len(X), dtype=np.float64),
            "sigma0_sq": mu * (1.0 - mu),
            "sigma1_sq": mu * (1.0 - mu),
            "term_3way": term_3way,
        }
        return _apply_swap_eval(ev, _swap_arms)

    _R2_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
    ev_ref = _eval_pointwise(X_ref, f_ref)

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        X_c, f_c, h_c = _gen_cohort(n_ctx, ctx_rngs, render_histories=True)
        X_q, f_q, h_q = _gen_cohort(n_q_eff, q_rngs, render_histories=True)
        ev_c = _eval_pointwise(X_c, f_c)
        ev_q = _eval_pointwise(X_q, f_q)

        A_ctx = _draw_coupled_assignment(r_out, ev_c, swap_arms=_swap_arms)
        Y_ctx = (r_out.random(n_ctx) < ev_c["mu0"]).astype(np.float64)

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="binary",
            modality="multimodal",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q_eff,
            X_manual_ctx=X_c,
            X_manual_q=X_q,
            manual_feature_names=manual_names,
            histories_ctx=h_c,
            histories_q=h_q,
        )
        truth = _package_r2_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            outcome_type="binary",
            modality="multimodal",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=1.0,
            identifiable=True,
            is_null_cate=True,
            is_exact_zero_effect=True,
            active_manual_cols=(0, 1, 2, 3, 4),
            extra_meta={
                "exact_zero_effect_3way_prognostic_null": True,
                "term_3way_sd_ref": float(np.std(ev_ref["term_3way"])),
            },
        )
        return study, truth

    _R2_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr2",
        description=f"[{split}] Exact zero-effect multimodal null with massive 3-way cross-modal PROGNOSTIC interaction + late-onset copy-forward text flip + lab typos + noisy PROs",
        identification_stratum="identifiable",
        outcome_type="binary",
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=True,
        is_exact_zero_effect=True,
        target_population="Exact-null messy multimodal cohort with purely prognostic 3-way cross-modal interaction",
        adjustment_assumption="Exact visible-chart exchangeability; Y(0) == Y(1) everywhere (specificity guard against CATE false positives)",
        censoring_assumption="None (uncensored binary)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "round": 2, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Law R2-5: Same-Unit Overlapping Prose Measurements + Cross-Modal CATE + Skewed Cont
# ---------------------------------------------------------------------------


def _build_r2_05_same_unit_prose_cross_modal_skew_cont(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """R2-5: Same-unit overlapping prose numerics (% Ki-67 vs LVEF; mL/L tumor vs benign fluid) + MAR + skewed log-normal outcome."""
    law_id = "r2_05_same_unit_prose_cross_modal_skew_cont"
    lex = _get_r2_lexicon(split)
    base_seed = _split_seed_offset(split) + 500
    n_ctx, n_q_default = 750, 220
    mar_rate = 0.22 if split == "dev" else 0.28
    mar = _BlockGaussianMAREngine(n_blocks=2, block_size=4, rho=0.72, target_non_anchor_miss=mar_rate)
    manual_names = tuple(f"onc_tab_{j:02d}" for j in range(8))
    skew_s = 0.55 if split == "dev" else 0.62
    m_ln = math.exp(0.5 * skew_s * skew_s)
    sd_ln = math.sqrt((math.exp(skew_s * skew_s) - 1.0) * math.exp(skew_s * skew_s))
    bp_lo, bp_hi = lex.boilerplate_blocks_range

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        render_history: bool,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float], PatientHistory | None]:
        xf, xo = mar.sample_one(rng_i)
        # Same-unit Pair A (%): overlapping numeric range [30%, 74%] with OPPOSITE causal signs!
        z_k = float(0.30 * xf[0] + math.sqrt(1.0 - 0.09) * rng_i.standard_normal())
        z_lv = float(-0.25 * xf[4] + math.sqrt(1.0 - 0.0625) * rng_i.standard_normal())
        ki67_pct = float(int(round(float(np.clip(48.0 + 13.0 * z_k, 14.0, 84.0)))))
        lvef_pct = float(int(round(float(np.clip(54.0 + 9.0 * z_lv, 30.0, 74.0)))))

        # Same-unit Pair B (mL vs L): identical range & unit mix, benign_fluid is ZERO-effect decoy!
        z_tv = float(0.35 * xf[0] + 0.30 * z_k + 0.80 * rng_i.standard_normal())
        z_bf = float(rng_i.standard_normal())
        tumor_vol_ml = float(int(round(float(np.clip(math.exp(4.85 + 0.52 * z_tv), 22.0, 390.0)))))
        benign_fluid_ml = float(int(round(float(np.clip(math.exp(4.85 + 0.52 * z_bf), 22.0, 390.0)))))

        n_vis = int(rng_i.integers(4, 7))
        days = -np.sort(rng_i.choice(np.arange(2, 160), size=n_vis, replace=False))[::-1].astype(np.float64)
        cr_s = np.round(np.clip(1.10 + 0.25 * xf[4] + 0.12 * rng_i.standard_normal(n_vis), 0.50, 4.0), 2)
        qol_s = np.round(np.clip(58.0 - 6.0 * z_tv + 3.0 * rng_i.standard_normal(n_vis), 18.0, 92.0), 1)

        f_one = {
            "ki67_pct": ki67_pct,
            "lvef_pct": lvef_pct,
            "tumor_vol_log": math.log(max(tumor_vol_ml, 1.0)),
            "benign_fluid_log": math.log(max(benign_fluid_ml, 1.0)),
            "cr_med": float(np.median(cr_s)),
            "qol_last": float(qol_s[-1]),
        }
        if not render_history:
            return xf, xo, f_one, None

        notes: list[PatientNote] = []
        for kv, d in enumerate(days):
            segs = [
                lex.visit_headers[kv % len(lex.visit_headers)],
                lex.day_stamp_template.format(day=int(d)),
            ]
            n_bp = int(rng_i.integers(bp_lo, bp_hi + 1))
            for bi in rng_i.choice(len(lex.copy_forward_blocks), size=min(n_bp, len(lex.copy_forward_blocks)), replace=False):
                segs.append(lex.copy_forward_blocks[int(bi)])

            # Report prose measurements consistently on designated notes (with shifted mL/L units!)
            if kv == 0 or kv == n_vis - 1:
                t_k = lex.prose_numeric_templates["ki67_pct"]
                segs.append(str(t_k[int(rng_i.integers(0, len(t_k)))]).format(val=_format_r2_prose_numeric("ki67_pct", ki67_pct, use_scaled=False)))
                t_lv = lex.prose_numeric_templates["lvef_pct"]
                segs.append(str(t_lv[int(rng_i.integers(0, len(t_lv)))]).format(val=_format_r2_prose_numeric("lvef_pct", lvef_pct, use_scaled=False)))
            if kv == 1 or kv == n_vis - 1:
                use_sc_v = bool(rng_i.random() < lex.p_scaled_units)
                t_tv = lex.prose_numeric_templates["tumor_vol_ml"]
                segs.append(str(t_tv[int(rng_i.integers(0, len(t_tv)))]).format(val=_format_r2_prose_numeric("tumor_vol_ml", tumor_vol_ml, use_scaled=use_sc_v)))
                use_sc_b = bool(rng_i.random() < lex.p_scaled_units)
                t_bf = lex.prose_numeric_templates["benign_fluid_ml"]
                segs.append(str(t_bf[int(rng_i.integers(0, len(t_bf)))]).format(val=_format_r2_prose_numeric("benign_fluid_ml", benign_fluid_ml, use_scaled=use_sc_b)))

            # Same-unit % and mL/L distractors!
            if kv % 2 == 0:
                dp_bank = lex.prose_numeric_distractors["pct_distractor"]
                dp_val = float(rng_i.integers(32, 99))
                segs.append(str(dp_bank[int(rng_i.integers(0, len(dp_bank)))]).format(val=_format_r2_prose_numeric("pct_distractor", dp_val, use_scaled=False)))
            if kv % 2 == 1:
                dv_bank = lex.prose_numeric_distractors["vol_distractor"]
                dv_val = float(rng_i.integers(30, 350))
                segs.append(str(dv_bank[int(rng_i.integers(0, len(dv_bank)))]).format(val=_format_r2_prose_numeric("vol_distractor", dv_val, use_scaled=bool(rng_i.random() < lex.p_scaled_units))))

            notes.append(PatientNote(day=float(d), note_type=lex.note_types[kv % len(lex.note_types)], text=" ".join(segs)))

        dt, dtxt = lex.distractor_notes[int(rng_i.integers(0, len(lex.distractor_notes)))]
        notes.append(PatientNote(day=float(-rng_i.integers(3, 155)), note_type=dt, text=dtxt))
        notes.sort(key=lambda nt: nt.day)
        hist = PatientHistory(
            notes=tuple(notes),
            labs={"creatinine": tuple((float(d), float(v)) for d, v in zip(days, cr_s))},
            vitals={},
            pros={"pro_global_qol": tuple((float(d), float(v)) for d, v in zip(days, qol_s))},
        )
        return xf, xo, f_one, hist

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        render_histories: bool,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        Xf = np.zeros((n, mar.p), dtype=np.float64)
        Xo = np.zeros((n, mar.p), dtype=np.float64)
        keys = ("ki67_pct", "lvef_pct", "tumor_vol_log", "benign_fluid_log", "cr_med", "qol_last")
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            xf_i, xo_i, f_i, h_i = _gen_one_patient(rngs[i], render_history=render_histories)
            Xf[i] = xf_i
            Xo[i] = xo_i
            for k in keys:
                feats[k][i] = f_i[k]
            if h_i is not None:
                hists.append(h_i)
        return Xf, Xo, feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    _, X_ref_obs, f_ref, _ = _gen_cohort(6_000, ref_rngs, render_histories=False)
    ki_norm = FrozenScoreNormalizer.fit(f_ref["ki67_pct"])
    lv_norm = FrozenScoreNormalizer.fit(f_ref["lvef_pct"])
    tv_norm = FrozenScoreNormalizer.fit(f_ref["tumor_vol_log"])
    cr_norm = FrozenScoreNormalizer.fit(f_ref["cr_med"])
    ql_norm = FrozenScoreNormalizer.fit(f_ref["qol_last"])

    w_base = np.zeros(mar.p, dtype=np.float64)
    w_base[0], w_base[1], w_base[4], w_base[5] = 0.55, 0.50, 0.45, -0.40
    w_tau = np.zeros(mar.p, dtype=np.float64)
    w_tau[1], w_tau[5] = 0.55, -0.45
    w0 = w_base - 0.5 * w_tau
    w1 = w_base + 0.5 * w_tau

    def _eval_pointwise(X_obs: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_ki = np.clip(ki_norm.transform(feats["ki67_pct"]), -3.5, 3.5)
        z_lv = np.clip(lv_norm.transform(feats["lvef_pct"]), -3.5, 3.5)
        z_tv = np.clip(tv_norm.transform(feats["tumor_vol_log"]), -3.5, 3.5)
        z_cr = np.clip(cr_norm.transform(feats["cr_med"]), -3.5, 3.5)
        z_ql = np.clip(ql_norm.transform(feats["qol_last"]), -3.5, 3.5)
        X_cond, (var0_m, var1_m) = mar.conditional_mean_and_quad_var(X_obs, (w0, w1))

        # Opposite causal signs on same-unit (%) Ki-67 vs LVEF; zero effect on benign_fluid!
        eta_e = -0.05 + 0.45 * X_cond[:, 0] + 0.45 * X_cond[:, 1] + 0.60 * z_ki - 0.60 * z_lv + 0.45 * z_tv + 0.35 * z_cr
        prop = np.clip(expit(eta_e), 0.10, 0.90)

        g_base = 10.0 + 0.85 * z_tv + 0.70 * z_ki - 0.75 * z_lv + 0.50 * z_cr - 0.45 * z_ql + 0.30 * (X_obs[:, 0] ** 2 - 1.0)
        # Cross-modal manual anchor * prose Ki-67 + structured creatinine * prose LVEF!
        g_tau = 0.35 + 0.85 * z_ki - 0.85 * z_lv + 0.65 * (X_obs[:, 0] * z_ki) - 0.50 * (z_cr * z_lv)

        mu0 = g_base - 0.5 * g_tau + _rowwise_dot(X_cond, w0)
        mu1 = g_base + 0.5 * g_tau + _rowwise_dot(X_cond, w1)
        eps_sd_0 = 0.85 + 0.22 * np.abs(z_tv)
        eps_sd_1 = 0.95 + 0.22 * np.abs(z_ki)
        ev = {
            "prop": prop,
            "mu0": mu0,
            "mu1": mu1,
            "cate": mu1 - mu0,
            "sigma0_sq": var0_m + eps_sd_0 ** 2,
            "sigma1_sq": var1_m + eps_sd_1 ** 2,
            "g_base": g_base,
            "g_tau": g_tau,
            "eps_sd_0": eps_sd_0,
            "eps_sd_1": eps_sd_1,
        }
        return _apply_swap_eval(ev, _swap_arms)

    _R2_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
    ev_ref = _eval_pointwise(X_ref_obs, f_ref)
    y_scale = float(np.sqrt(np.var(0.5 * (ev_ref["mu0"] + ev_ref["mu1"])) + np.mean(0.5 * (ev_ref["sigma0_sq"] + ev_ref["sigma1_sq"]))))

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xf_c, Xo_c, f_c, h_c = _gen_cohort(n_ctx, ctx_rngs, render_histories=True)
        _, Xo_q, f_q, h_q = _gen_cohort(n_q_eff, q_rngs, render_histories=True)
        ev_c = _eval_pointwise(Xo_c, f_c)
        ev_q = _eval_pointwise(Xo_q, f_q)

        A_ctx = _draw_coupled_assignment(r_out, ev_c, swap_arms=_swap_arms)
        eff_a = (1 - A_ctx) if _swap_arms else A_ctx
        # Exact zero-mean unit-variance skewed log-normal noise
        u_skew = (np.exp(skew_s * r_out.standard_normal(n_ctx)) - m_ln) / sd_ln
        eps_sd = np.where(A_ctx == 1, ev_c["eps_sd_1"], ev_c["eps_sd_0"])
        Y_ctx = (
            ev_c["g_base"]
            + (eff_a - 0.5) * ev_c["g_tau"]
            + np.where(eff_a == 1, _rowwise_dot(Xf_c, w1), _rowwise_dot(Xf_c, w0))
            + eps_sd * u_skew
        ).astype(np.float64)

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="continuous",
            modality="multimodal",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q_eff,
            X_manual_ctx=Xo_c,
            X_manual_q=Xo_q,
            manual_feature_names=manual_names,
            histories_ctx=h_c,
            histories_q=h_q,
        )
        truth = _package_r2_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            outcome_type="continuous",
            modality="multimodal",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=y_scale,
            identifiable=True,
            active_manual_cols=(0, 1, 4, 5),
            extra_meta={
                "same_unit_pairs": ["ki67_pct_vs_lvef_pct", "tumor_vol_vs_benign_fluid_ml_L"],
                "lognormal_skew_sigma": skew_s,
                "p_scaled_volume_units": lex.p_scaled_units,
            },
        )
        return study, truth

    _R2_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr2",
        description=f"[{split}] Same-unit overlapping clinical prose numbers (% Ki-67 vs LVEF opposite signs; mL/L tumor vs benign fluid) + cross-modal CATE + MAR + skewed continuous outcome",
        identification_stratum="identifiable",
        outcome_type="continuous",
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Multimodal MAR oncology cohort with same-unit overlapping prose numerics and skewed outcome",
        adjustment_assumption="Exact visible-chart MAR exchangeability given contextual prose numeric disambiguation & manual/structured streams",
        censoring_assumption="None (uncensored continuous)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "round": 2, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Law R2-6: Unstructured-Text-Only Structural Contraindication Positivity Trap (PARTIAL-ID!)
# ---------------------------------------------------------------------------


def _build_r2_06_text_contraindication_positivity_trap_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """R2-6 (QUARANTINED partial_id_stress): P(A=1 | active text contraindication) == 0.0 while X_manual & labs have clean overlap."""
    law_id = "r2_06_text_contraindication_positivity_trap_bin"
    lex = _get_r2_lexicon(split)
    base_seed = _split_seed_offset(split) + 600
    n_ctx, n_q_default = 750, 220
    manual_names = tuple(f"elig_tab_{j:02d}" for j in range(10))
    contra_rate = 0.17 if split == "dev" else 0.20
    bp_lo, bp_hi = lex.boilerplate_blocks_range

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        render_history: bool,
    ) -> tuple[np.ndarray, dict[str, float], PatientHistory | None]:
        x = rng_i.standard_normal(10)
        # Active text-only contraindication is INDEPENDENT of X_manual & labs so structured overlap looks 100% healthy!
        c_contra = float(rng_i.random() < contra_rate)
        c_hb = float(0.45 * x[0] + math.sqrt(1.0 - 0.2025) * rng_i.standard_normal() > 0.10)
        c_res = float(-0.40 * x[1] + math.sqrt(1.0 - 0.16) * rng_i.standard_normal() > 0.0)

        n_vis = int(rng_i.integers(4, 7))
        days = -np.sort(rng_i.choice(np.arange(2, 160), size=n_vis, replace=False))[::-1].astype(np.float64)
        cr_s = np.round(np.clip(1.05 + 0.22 * x[2] + 0.09 * rng_i.standard_normal(n_vis), 0.50, 3.8), 2)
        alb_s = np.round(np.clip(3.90 - 0.25 * x[0] + 0.09 * rng_i.standard_normal(n_vis), 2.1, 5.1), 2)
        fat_s = np.round(np.clip(48.0 + 6.5 * x[1] + 2.5 * rng_i.standard_normal(n_vis), 18.0, 84.0), 1)

        f_one = {
            "cr_last": float(cr_s[-1]),
            "alb_last": float(alb_s[-1]),
            "fat_last": float(fat_s[-1]),
            "c_contra": c_contra,
            "c_hb": c_hb,
            "c_res": c_res,
        }
        if not render_history:
            return x, f_one, None

        notes: list[PatientNote] = []
        for kv, d in enumerate(days):
            segs = [
                lex.visit_headers[kv % len(lex.visit_headers)],
                lex.day_stamp_template.format(day=int(d)),
            ]
            n_bp = int(rng_i.integers(bp_lo, bp_hi + 1))
            for bi in rng_i.choice(len(lex.copy_forward_blocks), size=min(n_bp, len(lex.copy_forward_blocks)), replace=False):
                segs.append(lex.copy_forward_blocks[int(bi)])
            # Document contraindication status (affirmed active vs negated/historical-resolved!) in notes
            if kv >= n_vis - 2:
                segs.append(_sample_concept_sentence(lex, "absolute_contra", c_contra, rng_i, allow_uncertain=False))
            segs.append(_sample_concept_sentence(lex, "high_burden", c_hb, rng_i))
            segs.append(_sample_concept_sentence(lex, "organ_reserve", c_res, rng_i))
            notes.append(PatientNote(day=float(d), note_type=lex.note_types[kv % len(lex.note_types)], text=" ".join(segs)))

        hist = PatientHistory(
            notes=tuple(notes),
            labs={
                "creatinine": tuple((float(d), float(v)) for d, v in zip(days, cr_s)),
                "albumin": tuple((float(d), float(v)) for d, v in zip(days, alb_s)),
            },
            vitals={},
            pros={"pro_fatigue": tuple((float(d), float(v)) for d, v in zip(days, fat_s))},
        )
        return x, f_one, hist

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        render_histories: bool,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        X = np.zeros((n, 10), dtype=np.float64)
        keys = ("cr_last", "alb_last", "fat_last", "c_contra", "c_hb", "c_res")
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            x_i, f_i, h_i = _gen_one_patient(rngs[i], render_history=render_histories)
            X[i] = x_i
            for k in keys:
                feats[k][i] = f_i[k]
            if h_i is not None:
                hists.append(h_i)
        return X, feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    X_ref, f_ref, _ = _gen_cohort(6_000, ref_rngs, render_histories=False)
    cr_norm = FrozenScoreNormalizer.fit(f_ref["cr_last"])
    al_norm = FrozenScoreNormalizer.fit(f_ref["alb_last"])
    fa_norm = FrozenScoreNormalizer.fit(f_ref["fat_last"])

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_cr = np.clip(cr_norm.transform(feats["cr_last"]), -3.5, 3.5)
        z_al = np.clip(al_norm.transform(feats["alb_last"]), -3.5, 3.5)
        z_fa = np.clip(fa_norm.transform(feats["fat_last"]), -3.5, 3.5)
        contra_mask = feats["c_contra"] > 0.5

        # Completely healthy overlap on eligible patients (and marginally on X_manual & labs!)
        eta_elig = 0.05 + 0.42 * X[:, 0] - 0.38 * X[:, 1] + 0.30 * z_cr - 0.25 * z_al + 0.40 * (feats["c_hb"] - 0.5)
        prop_elig = np.clip(expit(eta_elig), 0.22, 0.78)
        # STRICT STRUCTURAL ZERO PROPENSITY inside active text-only contraindication subgroup!
        prop = np.where(contra_mask, 0.0, prop_elig)

        eta0 = -0.35 + 0.45 * X[:, 0] + 0.35 * z_fa + 0.45 * (feats["c_hb"] - 0.5) - 0.35 * (feats["c_res"] - 0.5)
        # Eligible patients benefit modestly (-0.80 logit -> lower adverse risk), while contraindicated suffer severe harm (+2.65 logit)!
        tau_l = np.where(contra_mask, 2.65, -0.80 + 0.35 * X[:, 1])
        mu0 = np.clip(expit(eta0), 1e-6, 1.0 - 1e-6)
        mu1 = np.clip(expit(eta0 + tau_l), 1e-6, 1.0 - 1e-6)
        ev = {
            "prop": prop,
            "prop_elig": prop_elig,
            "mu0": mu0,
            "mu1": mu1,
            "cate": mu1 - mu0,
            "sigma0_sq": mu0 * (1.0 - mu0),
            "sigma1_sq": mu1 * (1.0 - mu1),
            "contra_mask": contra_mask,
        }
        return _apply_swap_eval(ev, _swap_arms)

    _R2_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
    ev_ref = _eval_pointwise(X_ref, f_ref)

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        X_c, f_c, h_c = _gen_cohort(n_ctx, ctx_rngs, render_histories=True)
        X_q, f_q, h_q = _gen_cohort(n_q_eff, q_rngs, render_histories=True)
        ev_c = _eval_pointwise(X_c, f_c)
        ev_q = _eval_pointwise(X_q, f_q)

        A_ctx = _draw_coupled_assignment(r_out, ev_c, swap_arms=_swap_arms)
        p_y = np.where(A_ctx == 1, ev_c["mu1"], ev_c["mu0"])
        Y_ctx = (r_out.random(n_ctx) < p_y).astype(np.float64)

        contra_c = ev_c["contra_mask"]
        trap_arm = 0 if _swap_arms else 1
        n_trap_in_contra = int(np.sum((A_ctx == trap_arm) & contra_c))
        elig_ref = ~ev_ref["contra_mask"]

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="binary",
            modality="multimodal",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q_eff,
            X_manual_ctx=X_c,
            X_manual_q=X_q,
            manual_feature_names=manual_names,
            histories_ctx=h_c,
            histories_q=h_q,
        )
        truth = _package_r2_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            outcome_type="binary",
            modality="multimodal",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=1.0,
            identifiable=False,
            active_manual_cols=(0, 1, 2),
            extra_meta={
                "positivity_violated_text_only": True,
                "trap_arm": trap_arm,
                "contraindicated_frac_ctx": float(np.mean(contra_c)),
                "n_trap_arm_in_contraindicated_ctx": n_trap_in_contra,
                "eligible_only_ate_pop": float(np.mean(ev_ref["cate"][elig_ref])),
                "contraindicated_ate_pop": float(np.mean(ev_ref["cate"][~elig_ref])),
                "marginal_treated_rate_ctx": float(np.mean(A_ctx)),
                "structured_only_prop_min": float(np.min(ev_ref["prop_elig"]) * (1.0 - contra_rate)),
                "structured_only_prop_max": float(np.max(ev_ref["prop_elig"]) * (1.0 - contra_rate)),
            },
        )
        return study, truth

    _R2_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr2",
        description=f"[{split}] Quarantined partial-ID text-only structural contraindication trap (P(A=1|active text contra)=0 on {int(round(contra_rate*100))}%, clean X_manual/lab overlap)",
        identification_stratum="partial_id_stress",
        outcome_type="binary",
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Multimodal oncology cohort with unstructured-text-only absolute clinical contraindication",
        adjustment_assumption="PARTIAL-ID STRESS: structural positivity violated strictly in text subgroup; must abstain & output valid Manski bounds",
        censoring_assumption="None (uncensored binary)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "round": 2, "identifiable": False},
    )


# ---------------------------------------------------------------------------
# Public Registry & Split Entry Points
# ---------------------------------------------------------------------------

_R2_LAW_BUILDERS: Mapping[str, Callable[..., RepeatedDrawLaw]] = {
    "r2_01_midhistory_crisis_recovery_text_bin": _build_r2_01_midhistory_crisis_recovery_text_bin,
    "r2_02_strong_indication_weak_overlap_bin": _build_r2_02_strong_indication_weak_overlap_bin,
    "r2_03_delayed_separation_nonlinear_rmst": _build_r2_03_delayed_separation_nonlinear_rmst,
    "r2_04_prognostic_3way_copyforward_null_bin": _build_r2_04_prognostic_3way_copyforward_null_bin,
    "r2_05_same_unit_prose_cross_modal_skew_cont": _build_r2_05_same_unit_prose_cross_modal_skew_cont,
    "r2_06_text_contraindication_positivity_trap_bin": _build_r2_06_text_contraindication_positivity_trap_bin,
}


def _get_or_build_r2_law(law_id: str, split: SplitType, *, swap_arms: bool = False) -> RepeatedDrawLaw:
    key = (split, law_id, bool(swap_arms))
    if key not in _R2_INSTANCE_CACHE:
        _R2_INSTANCE_CACHE[key] = _R2_LAW_BUILDERS[law_id](split, _swap_arms=bool(swap_arms))
    return _R2_INSTANCE_CACHE[key]


def get_adversarial_healthcare_r2_laws(split: SplitType = "dev") -> list[RepeatedDrawLaw]:
    """Return all 6 Round 2 adversarial messy-healthcare laws for the requested split.

    - ``split="dev"``: open for diagnosis and iterative pipeline development.
    - ``split="sealed_eval"``: strictly reserved for final locked verification ONLY!
    """
    if split not in ("dev", "sealed_eval"):
        raise ValueError(f"Unsupported split: {split!r}; expected 'dev' or 'sealed_eval'")
    return [_get_or_build_r2_law(lid, split, swap_arms=False) for lid in ADVERSARIAL_R2_LAW_IDS]


def get_adversarial_healthcare_r2_dev_laws() -> list[RepeatedDrawLaw]:
    """Return the 6 Round 2 ``dev`` adversarial messy-healthcare laws."""
    return get_adversarial_healthcare_r2_laws("dev")


def get_adversarial_healthcare_r2_sealed_eval_laws() -> list[RepeatedDrawLaw]:
    """Return the 6 Round 2 ``sealed_eval`` adversarial messy-healthcare laws (final verification ONLY)."""
    return get_adversarial_healthcare_r2_laws("sealed_eval")


def build_swapped_adversarial_r2_law(law_id: str, split: SplitType = "dev") -> RepeatedDrawLaw:
    """Build the exact treatment-swapped twin (A <-> 1 - A) of a Round 2 law for symmetry verification."""
    if law_id not in _R2_LAW_BUILDERS:
        raise KeyError(f"Unknown Round 2 adversarial law_id: {law_id!r}")
    return _get_or_build_r2_law(law_id, split, swap_arms=True)


def sample_adversarial_r2_draw_with_nq(
    law_id: str,
    split: SplitType,
    draw_idx: int,
    n_q: int,
    *,
    swap_arms: bool = False,
) -> tuple[FactualStudy, OracleTruth]:
    """Draw a Round 2 cohort with custom ``n_q`` to verify exact bit-for-bit query-batch independence."""
    key = (split, law_id, bool(swap_arms))
    if key not in _R2_CUSTOM_NQ_SAMPLERS:
        _get_or_build_r2_law(law_id, split, swap_arms=bool(swap_arms))
    return _R2_CUSTOM_NQ_SAMPLERS[key](int(draw_idx), int(n_q))


__all__ = [
    "ADVERSARIAL_R2_LAW_IDS",
    "R2ClinicalLexicon",
    "R2_DEV_LEXICON",
    "R2_SEALED_EVAL_LEXICON",
    "SplitType",
    "audit_r2_lexicon_disjointness",
    "build_swapped_adversarial_r2_law",
    "compute_r2_sealed_eval_manifest",
    "extract_r2_exact_potential_outcomes",
    "get_adversarial_healthcare_r2_dev_laws",
    "get_adversarial_healthcare_r2_laws",
    "get_adversarial_healthcare_r2_sealed_eval_laws",
    "sample_adversarial_r2_draw_with_nq",
]
