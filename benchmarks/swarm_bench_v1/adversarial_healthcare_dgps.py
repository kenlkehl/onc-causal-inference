"""Round 1 Adversarial Messy-Healthcare DGPs for UnifiedCausalPipelineV35 (+ Lexical + NumKM + Sharp MIL).

Designed to expose genuine, clinically authentic EHR failure modes — NEVER contrived
toy puzzles and NEVER leaking shortcuts — with EXACT ground-truth potential outcomes
(``prop_q``, ``mu0_q``, ``mu1_q``, ``cate_q``, exact RMST & Robins-Rotnitzky EIF
oracles where survival) and strict anti-overfitting ``dev`` vs ``sealed_eval`` hygiene:

1. **Strict Split Hygiene (dev vs sealed_eval)**:
   - Disjoint RNG seed namespaces (``dev`` vs ``sealed_eval``).
   - Completely disjoint surface clinical lexicons (``ADV_DEV_LEXICON`` vs
     ``ADV_SEALED_EVAL_LEXICON``): 0% overlap in note types, copy-forward boilerplate,
     visit headers, concept assertion phrasings (affirmed/negated/uncertain/historical),
     prose numeric lab templates, numeric distractors, and distractor notes — AND 0%
     4-gram phrase overlap across splits.
   - Shifted boilerplate density, shifted conventional-vs-SI unit mixes, shifted cadence
     protocols, and shifted support-trap subgroup definitions between ``dev`` and
     ``sealed_eval`` so pipeline tuning on ``dev`` cannot memorize templates or quirks.
   - Identical opaque SHA-256 study IDs (``ahc_<10hex>``) leaking zero law/split/null hints.

2. **Exact Ground-Truth Potential Outcomes & Exact Query-Batch Independence**:
   - All population normalizers, propensity intercepts, outcome intercepts, and censoring
     scales are frozen ONCE on an independent reference sample (``N_ref``) per law.
   - Every query patient ``i`` is generated from its own independent per-patient RNG
     ``[base_seed + 99, draw_idx, i]`` AND evaluated by a strictly stateless pointwise
     oracle evaluator -> exact bit-for-bit query-batch independence (``n_q=1`` vs
     ``n_q=200`` gives identical patient 0 factual history, manual covariates, AND exact
     potential outcomes!).
   - MAR visible-chart laws (``adv01``, ``adv02``, ``adv08``) use exact analytical
     Gaussian Schur complements (and exact Gaussian-probit closed form for binary MAR)
     with ZERO Monte Carlo oracle error and ZERO unobserved-latent leakage.

3. **Explicit Identifiability Honesty (``identifiable=True`` vs ``False``)**:
   - 7 strictly identifiable laws (``identification_stratum="identifiable"``,
     ``identifiable=True``): exact unconfoundedness given exposed ``FactualStudy`` inputs.
   - 1 quarantined support-edge stress law (``adv06_rmst_subgroup_support_trap``,
     ``identification_stratum="partial_id_stress"``, ``identifiable=False``): healthy
     marginal RMST support (>100 at risk in both arms) but zero follow-up past day 165
     in a subtle 2-feature continuous/multimodal treated subgroup -> honest pipelines must
     abstain and return valid assumption-free Manski bounds containing ``ate_pop``.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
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
from .oracles import exact_eif_ate_bounds, weibull_rmst_oracles
from .repeated_draw_eval import IdentificationStratum, RepeatedDrawLaw
from .schema import OracleTruth

SplitType = Literal["dev", "sealed_eval"]

ADVERSARIAL_LAW_IDS: tuple[str, ...] = (
    "adv01_ehr_cadence_shift_multimodal_bin",
    "adv02_ehr_structured_mar_nomanual_cont",
    "adv03_cross_modal_3way_interaction_bin",
    "adv04_copy_forward_late_onset_text_bin",
    "adv05_informative_censoring_rmst_multimodal",
    "adv06_rmst_subgroup_support_trap",
    "adv07_outlier_artifacts_nonlinear_thresholds_cont",
    "adv08_messy_multimodal_true_null_bin",
)

_CONCEPT_NAMES: tuple[str, ...] = (
    "cardiopulmonary_toxicity",
    "visceral_progression",
    "autoimmune_flare",
    "targeted_resistance_clone",
)

# ---------------------------------------------------------------------------
# Strictly Disjoint Messy Clinical Lexicons: DEV vs SEALED_EVAL (0% overlap!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MessyClinicalLexicon:
    """Disjoint clinical phrasing, copy-forward boilerplate, and mixed-unit prose templates."""

    split_tag: SplitType
    note_types: tuple[str, ...]
    visit_headers: tuple[str, ...]
    copy_forward_blocks: tuple[str, ...]
    concept_phrases: Mapping[str, Mapping[str, tuple[str, ...]]]
    prose_lab_templates: Mapping[str, tuple[str, ...]]
    prose_numeric_distractors: Mapping[str, tuple[str, ...]]
    distractor_notes: tuple[tuple[str, str], ...]
    day_stamp_template: str
    p_scaled_units: float
    boilerplate_blocks_range: tuple[int, int]


ADV_DEV_LEXICON = MessyClinicalLexicon(
    split_tag="dev",
    note_types=(
        "med_onc_clinic_note",
        "infusion_nursing_flowsheet",
        "inpatient_consult_progress",
        "radiology_impression_brief",
        "tumor_board_synopsis",
        "care_manager_outreach",
    ),
    visit_headers=(
        "Medical Oncology Progress Encounter | Clinic Wing B | Attending review completed.",
        "Systemic Therapy Evaluation Sheet | Ambulatory Suite 4 | Vital signs signed.",
        "Continuity Oncology Assessment | Chart reconciled with pharmacy technician.",
        "Pre-Cycle Multidisciplinary Touchpoint | Nursing intake verified electronically.",
    ),
    copy_forward_blocks=(
        (
            "Carried-forward medication reconciliation lists lisinopril, atorvastatin, omeprazole, "
            "vitamin D3, and standing antiemetics without recent dosing alterations. Outpatient "
            "dispensing ledger matches patient self-report during rooming intake."
        ),
        (
            "Copied routine review of systems documents baseline seasonal rhinorrhea, mild presbyopia "
            "corrected with reading lenses, chronic lumbar stiffness improved with stretching, and "
            "intact sleep architecture without nocturnal diaphoresis."
        ),
        (
            "Copied general physical template records normocephalic atraumatic cranium, moist buccal "
            "membranes, supple cervical chain without thyromegaly, symmetric radial pulses, warm distal "
            "extremities, and intact light touch across all four limbs."
        ),
        (
            "Carried-forward social and preventive summary notes retired schoolteacher living with spouse, "
            "former brief tobacco exposure ceased twenty-five years ago, occasional weekend wine, and "
            "up-to-date pneumococcal plus shingles immunizations logged in state registry."
        ),
        (
            "Copied supportive care counseling paragraph reviews hydration targets, mouth-rinse hygiene, "
            "fever precaution wallet card, emergency triage telephone hotline, and safe handling of "
            "oral blister packs within household containers."
        ),
        (
            "Carried-forward administrative attestation confirms advance directive scanned into media "
            "tab, healthcare proxy telephone confirmed, interpreter services declined, and financial "
            "navigation referral marked completed without copay interruption."
        ),
        (
            "Copied baseline surgical history enumerates uncomplicated appendectomy in adolescence, "
            "elective right inguinal hernia repair in adulthood, and routine screening colonoscopy "
            "showing benign hyperplastic polyps without dysplasia."
        ),
    ),
    concept_phrases={
        "cardiopulmonary_toxicity": {
            "affirmed_active": (
                "Acute bilateral ground-glass pneumonitis with exertional desaturation confirmed on chest CT.",
                "Symptomatic immune-mediated myocarditis and declining left ventricular ejection fraction actively managed.",
                "Progressive pericardial tamponade physiology with worsening orthopnea required urgent cardiology comanagement.",
                "Active drug-induced interstitial lung infiltrates with new resting hypoxia necessitate systemic corticosteroids.",
                "Confirmed acute decompensated cardiomyopathy and pulmonary venous congestion emerged on today's workup.",
            ),
            "negated_absent": (
                "Interstitial pneumonitis and acute cardiac dysfunction ruled out on interval cardiopulmonary review.",
                "No evidence of drug-induced lung infiltrates, pericardial effusion, or active myocardial injury.",
                "Chest imaging negative for pneumonitis; patient denies exertional dyspnea or orthopnea.",
                "Cardiopulmonary toxicity absent with clear lung fields and preserved systolic contractility.",
                "Neither interstitial alveolitis nor symptomatic heart failure was detected on current evaluation.",
            ),
            "uncertain_hedged": (
                "Subtle basilar hazy opacity on chest scan remains indeterminate; cannot rule out early pneumonitis.",
                "Mild nonspecific troponin fluctuation appears equivocal for possible subclinical cardiac irritation.",
                "Borderline exertional breathlessness is uncertain and may represent deconditioning versus early alveolitis.",
                "Suspected mild bronchial inflammation remains questionable pending pulmonary function testing.",
                "Cannot exclude incipient cardiopulmonary toxicity given nonspecific interstitial markings.",
            ),
            "historical_resolved": (
                "Remote history of mild radiation pneumonitis in 2019 completely resolved without residual dyspnea.",
                "Prior episode of transient atrial arrhythmia five years ago resolved spontaneously with no active recurrence.",
                "Resolved 2020 pericarditis fully cleared on subsequent echocardiograms; lungs and heart currently calm.",
                "Historical steroid-responsive pneumonitis two years earlier healed completely without current infiltrates.",
                "Past self-limited pleurisy in 2018 remains fully quiescent with normal cardiopulmonary status today.",
            ),
        },
        "visceral_progression": {
            "affirmed_active": (
                "Restaging scan proves rapid multifocal hepatic metastasis enlargement and new malignant pleural fluid.",
                "Confirmed visceral crisis with symptomatic biliary duct compression and accelerating peritoneal carcinomatosis.",
                "Active leptomeningeal enhancement and new bulky retroperitoneal nodal masses signal aggressive progression.",
                "Substantial radiographic enlargement of liver and lung parenchymal lesions with worsening visceral pain.",
                "Confirmed new symptomatic adrenal and hepatic tumor implants indicate unmistakable visceral progression.",
            ),
            "negated_absent": (
                "Visceral progression ruled out; hepatic parenchyma and pleural spaces remain completely clear.",
                "No evidence of liver metastases, malignant pleural effusion, or peritoneal tumor seeding.",
                "Restaging cross-sectional imaging negative for visceral organ spread or bulky nodal growth.",
                "Aggressive visceral tumor burden absent with quiescent target sites throughout abdomen and thorax.",
                "Neither hepatic lesion growth nor leptomeningeal dissemination was observed on current scans.",
            ),
            "uncertain_hedged": (
                "Tiny subcentimeter hepatic hypodensity is indeterminate; cannot rule out incipient visceral deposit.",
                "Trace unilateral pleural fluid appears equivocal and could represent reactive effusion or early spread.",
                "Borderline retroperitoneal lymph node prominence remains questionable pending follow-up PET scan.",
                "Possible mild interval thickening along peritoneal surface is uncertain and warrants repeat imaging.",
                "Cannot exclude early visceral progression given subtle nonspecific subcapsular liver attenuation.",
            ),
            "historical_resolved": (
                "Prior solitary liver oligometastasis resected in 2019 shows clean surgical scar without active disease.",
                "Remote 2020 malignant pleural effusion completely resolved after pleurodesis with no current reaccumulation.",
                "Historical adrenal nodule ablated three years ago remains fibrotic and inactive on surveillance.",
                "Past resected mesenteric implant in 2018 healed cleanly; no current visceral tumor recurrence.",
                "Resolved prior portal lymphadenopathy from earlier regimen shows no active visceral progression today.",
            ),
        },
        "autoimmune_flare": {
            "affirmed_active": (
                "Active flare of ulcerative autoimmune colitis with bloody diarrhea requires high-dose methylprednisolone.",
                "Severe active autoimmune hepatitis flare with tender hepatomegaly confirmed by rheumatology consult.",
                "Worsening systemic lupus vasculitis and active inflammatory synovitis complicate planned immunotherapy.",
                "Confirmed myasthenia gravis exacerbation with fatigable ptosis and bulbar weakness actively flaring.",
                "Symptomatic rheumatoid polyarthritis flare with swollen metacarpophalangeal joints and morning rigidity.",
            ),
            "negated_absent": (
                "Active autoimmune flare and immune-mediated colitis ruled out during focused rheumatology assessment.",
                "No evidence of inflammatory bowel flare, autoimmune hepatitis, or systemic connective-tissue activation.",
                "Patient denies joint swelling, bloody stools, ptosis, or autoimmune disease symptoms.",
                "Immune-mediated organ inflammation absent with quiescent rheumatologic history and calm mucosa.",
                "Neither vasculitic rash nor neuromuscular autoimmune exacerbation was identified today.",
            ),
            "uncertain_hedged": (
                "Mild intermittent morning finger stiffness is equivocal; cannot rule out low-grade autoimmune flare.",
                "Transient loose stools appear indeterminate for possible early immune colitis versus dietary upset.",
                "Questionable low-titer antinuclear reactivity remains uncertain without overt clinical synovitis.",
                "Borderline ocular fatigue is suspicious for possible mild myasthenic flare pending neurology review.",
                "Cannot exclude smoldering connective-tissue flare given nonspecific diffuse arthralgias.",
            ),
            "historical_resolved": (
                "Remote history of childhood reactive arthritis resolved completely decades ago with no active flare.",
                "Prior brief immune-mediated thyroiditis episode in 2020 fully resolved without ongoing inflammation.",
                "Historical self-limited ulcerative proctitis flare five years earlier remains in durable clinical remission.",
                "Resolved 2019 autoimmune cutaneous vasculitis left zero active rheumatologic manifestations today.",
                "Past remote flare of psoriatic plaque arthritis fully quiescent for four years without synovitis.",
            ),
        },
        "targeted_resistance_clone": {
            "affirmed_active": (
                "Circulating tumor DNA detects emergent secondary kinase gatekeeper resistance mutation clone.",
                "Repeat liquid biopsy confirms expanding MET amplification bypass clone driving targeted escape.",
                "Active clonal selection of acquired ESR1 ligand-binding resistance variant confirmed at high allele fraction.",
                "New somatic EGFR C797S resistance subclone emerged on molecular progression profiling.",
                "Confirmed histologic neuroendocrine lineage transformation with acquired RB1 loss drives treatment escape.",
            ),
            "negated_absent": (
                "Acquired kinase gatekeeper resistance mutation and bypass amplification ruled out on liquid biopsy.",
                "No evidence of emergent somatic resistance clone, MET bypass, or secondary escape variant.",
                "Molecular circulating DNA panel negative for acquired resistance alterations or lineage switch.",
                "Targetable clonal escape absent with pristine driver-only genomic profile on current assay.",
                "Neither secondary gatekeeper mutations nor bypass resistance clones were detected today.",
            ),
            "uncertain_hedged": (
                "Ultra-low-frequency variant of unknown significance is equivocal; cannot rule out nascent resistance clone.",
                "Borderline copy-number gain on plasma sequencing appears indeterminate for possible early bypass escape.",
                "Questionable trace subclonal read near assay detection floor remains uncertain pending tissue biopsy.",
                "Possible early molecular resistance signature is suspicious but unconfirmed on low-shedding sample.",
                "Cannot exclude emerging resistant subclone given faint subthreshold plasma sequencing reads.",
            ),
            "historical_resolved": (
                "Prior minor resistant subclone detected in 2019 was eradicated after surgical resection and is absent now.",
                "Historical transient plasma variant noted three years ago completely cleared on serial molecular checks.",
                "Remote 2020 clonal resistance signal resolved following local stereotactic ablation without current return.",
                "Past eradicated escape mutation from earlier therapy line shows zero residual allele burden today.",
                "Resolved 2018 bypass amplification disappeared after definitive locoregional salvage therapy.",
            ),
        },
    },
    prose_lab_templates={
        "platelets": (
            "Thrombocyte count returned at {val} on today's complete blood panel.",
            "Circulating platelets measured {val} prior to scheduled clinic infusion.",
            "Automated hematology analyzer reported platelet concentration of {val}.",
            "Current venous platelet tally stood at {val} without clumping.",
        ),
        "crp": (
            "High-sensitivity C-reactive protein resulted at {val} on morning chemistry.",
            "Inflammatory CRP biomarker measured {val} at pre-visit phlebotomy.",
            "Serum C-reactive protein concentration stood at {val} today.",
            "Acute-phase CRP level recorded as {val} on clinic laboratory review.",
        ),
        "tumor_diam": (
            "Index target lesion longest diameter measured {val} on contrast CT.",
            "Primary measurable tumor mass spanned {val} on axial restaging slice.",
            "Dominant radiographic lesion dimension stood at {val} today.",
            "Target tumor diameter recorded as {val} by abdominal radiology.",
        ),
    },
    prose_numeric_distractors={
        "platelets": (
            "Standard institutional transfusion threshold of {val} was not triggered; bleeding denied.",
            "Archived 2019 discharge summary cited prior platelet nadir {val}, long since normalized.",
        ),
        "crp": (
            "Historical 2020 post-operative inflammatory spike of {val} fully resolved years ago.",
            "Laboratory reference alarm limit of {val} was noted in methodology footnote.",
        ),
        "tumor_diam": (
            "Benign hepatic hemangioma stable since 2018 measuring {val} is excluded from target sum.",
            "Prior resected benign thyroid cyst of {val} noted solely in surgical archive.",
        ),
    },
    distractor_notes=(
        ("care_manager_outreach", "Assisted spouse with outpatient parking garage validation pass and elevator directions."),
        ("infusion_nursing_flowsheet", "Provided warm blanket and ginger tea during routine port flush verification."),
        ("med_onc_clinic_note", "Completed routine employer family-leave paperwork and mailed signed attestation."),
    ),
    day_stamp_template="Pre-index note day {day}.",
    p_scaled_units=0.30,
    boilerplate_blocks_range=(3, 4),
)


ADV_SEALED_EVAL_LEXICON = MessyClinicalLexicon(
    split_tag="sealed_eval",
    note_types=(
        "ambulatory_oncology_encounter",
        "chemo_chair_triage_log",
        "hospitalist_handoff_record",
        "imaging_surveillance_summary",
        "multidisciplinary_review_memo",
        "navigation_telephone_note",
    ),
    visit_headers=(
        "Outpatient Cancer Center Note | Pavilion East | Co-signed by supervising faculty.",
        "Treatment Day Clinical Log | Chair Bay 11 | Anthropometrics recorded at check-in.",
        "Subspecialty Oncology Follow-Up | External prescription history imported cleanly.",
        "Interval Care Coordination Entry | Intake questionnaire timestamped prior to exam.",
    ),
    copy_forward_blocks=(
        (
            "Cloned home formulary entries include amlodipine, rosuvastatin, pantoprazole, cholecalciferol, "
            "and rescue ondansetron tablets with unchanged pill counts. Specialty mail-order refill dates "
            "aligned seamlessly with ambulatory nursing verification."
        ),
        (
            "Duplicated ten-system review notes mild perennial ocular dryness managed with lubricating drops, "
            "longstanding bilateral knee crepitus without instability, preserved appetite for small meals, "
            "and absence of focal auditory ringing."
        ),
        (
            "Repeated standard exam narrative describes alert well-groomed adult in comfortable posture, "
            "anicteric conjunctivae, midline trachea, soft nondistended abdomen with normoactive bowel "
            "sounds, and steady unassisted hallway ambulation."
        ),
        (
            "Cloned background lifestyle block records retired civil engineer residing with adult daughter, "
            "lifelong nonsmoker, rare holiday champagne, daily morning neighborhood walks, and documented "
            "annual tetanus plus respiratory viral vaccinations."
        ),
        (
            "Duplicated patient-education addendum outlines oral fluid goals, gentle skin emollients, "
            "thermometer monitoring thresholds, after-hours oncology pager protocol, and proper disposal "
            "of expired home medications."
        ),
        (
            "Repeated compliance footer documents scanned durable healthcare power of attorney, emergency "
            "contact verification, preferred English portal notifications, and confirmed transportation "
            "support for scheduled infusion visits."
        ),
        (
            "Cloned past non-oncologic procedures include remote tonsillectomy during childhood, "
            "laparoscopic cholecystectomy twenty years earlier, and uncomplicated cataract lens "
            "implantation with excellent visual acuity."
        ),
        (
            "Duplicated nutritionist boilerplate encourages high-protein snacks, small frequent hydration "
            "sips between meals, food-safety washing of fresh produce, and avoidance of unverified herbal "
            "supplements during systemic regimens."
        ),
    ),
    concept_phrases={
        "cardiopulmonary_toxicity": {
            "affirmed_active": (
                "Confirmed severe organizing alveolitis with acute oxygen requirement necessitated inpatient steroids.",
                "Overt checkpoint-triggered ventricular failure with gallop rhythm and pulmonary edema is actively treated.",
                "New symptomatic constrictive pericardial fluid accumulation causes marked dyspnea on minimal exertion.",
                "Diffuse bilateral interstitial lung injury with dropping room-air saturation confirmed by pulmonology.",
                "Active myocardial inflammation and decompensated systolic pump failure emerged this week.",
            ),
            "negated_absent": (
                "Organizing lung inflammation and overt ventricular failure excluded on comprehensive chest workup.",
                "Absence of checkpoint-induced alveolitis, pericardial fluid, or myocardial pump compromise.",
                "Pulmonary parenchyma appears unremarkable; patient reports zero breathlessness or chest tightness.",
                "Significant thoracic or myocardial drug injury not observed on echocardiogram or spirometry.",
                "Neither diffuse lung infiltrates nor decompensated heart dysfunction was found during assessment.",
            ),
            "uncertain_hedged": (
                "Faint peripheral reticular shadowing looks ambiguous; unable to exclude early alveolar irritation.",
                "Slight asymptomatic natriuretic peptide uptick appears equivocal for potential subtle myocardial strain.",
                "Mild episodic windedness on stairs remains unclear and might reflect anemia rather than lung toxicity.",
                "Possible incipient bronchitic changes remain speculative pending high-resolution chest tomography.",
                "Early cardiopulmonary drug reaction not ruled out given nonspecific bibasilar linear markings.",
            ),
            "historical_resolved": (
                "Old mild interstitial lung reaction from 2018 healed fully without ongoing oxygen need.",
                "Previous self-resolving myopericarditis four years ago cleared completely with normal follow-up echo.",
                "Distant 2019 episode of transient pleural irritation completely subsided; chest currently pristine.",
                "Past resolved steroid-treated alveolitis years earlier left zero active pulmonary symptoms today.",
                "Remote tachypnea episode dated 2017 subsided completely with normal exercise tolerance.",
            ),
        },
        "visceral_progression": {
            "affirmed_active": (
                "Cross-sectional CT documents explosive new liver parenchymal deposits and malignant ascitic fluid.",
                "Overt visceral organ compromise with obstructive cholestasis and rapidly enlarging pulmonary nodules.",
                "Confirmed meningeal carcinomatosis and new confluent mediastinal soft-tissue bulk mark clear progression.",
                "Dramatic interval expansion of intrahepatic and pleural tumor masses causes severe flank discomfort.",
                "Active disseminated visceral involvement across liver dome and adrenal glands proven on biopsy.",
            ),
            "negated_absent": (
                "Explosive visceral dissemination and malignant ascites excluded on thorough restaging imaging.",
                "Absence of hepatic parenchymal deposits, pleural studding, or central meningeal spread.",
                "Thoracoabdominal tomography shows quiescent organs without new visceral tumor burden.",
                "Significant visceral organ advancement not seen across serial liver and lung evaluations.",
                "Neither enlarging intrahepatic masses nor peritoneal fluid accumulation appeared on recent scans.",
            ),
            "uncertain_hedged": (
                "Tiny indeterminate subcapsular liver focus remains ambiguous; unable to exclude early seeding.",
                "Scant dependent peritoneal fluid looks equivocal and may reflect benign portal shifts or early spread.",
                "Borderline hilar lymph node swelling appears speculative awaiting dedicated nuclear medicine scan.",
                "Potential minor pleural nodularity remains unclear without definitive interval size growth.",
                "Incipient visceral tumor progression not ruled out given subtle patchy hepatic perfusion changes.",
            ),
            "historical_resolved": (
                "Old solitary hepatic dome lesion ablated in 2018 remains calcified and completely dormant.",
                "Previous malignant pleural pocket treated four years ago obliterated fully without fluid return.",
                "Distant 2019 resected ovarian visceral implant shows clean bed with zero current activity.",
                "Past resolved retroperitoneal mass from prior decade demonstrates no active visceral disease now.",
                "Remote 2017 solitary pulmonary metastasis excised cleanly; visceral organs currently free of growth.",
            ),
        },
        "autoimmune_flare": {
            "affirmed_active": (
                "Overt flare of inflammatory pancolitis with nocturnal hematochezia requires intravenous steroids.",
                "Active immune-driven lobular hepatitis exacerbation with marked transaminitis confirmed by hepatology.",
                "Acute flare of systemic vasculitic neuropathy and inflamed wrist synovium disrupts therapy.",
                "Confirmed neuromuscular junction autoimmune crisis with diplopia and dysphagia actively flaring.",
                "Severe active seropositive inflammatory arthritis flare with warm effusions across multiple joints.",
            ),
            "negated_absent": (
                "Inflammatory pancolitis and active systemic rheumatologic flare excluded on subspecialty exam.",
                "Absence of autoimmune liver flare, synovitis, vasculitic lesions, or ocular neuromuscular weakness.",
                "Patient reports completely normal bowel frequency and denies joint swelling or diplopia.",
                "Immune-mediated organ autoimmunity not seen across focused mucosal and neurologic checks.",
                "Neither inflammatory joint effusions nor autoimmune colitis activation was observed today.",
            ),
            "uncertain_hedged": (
                "Mild transient wrist aching looks ambiguous; unable to exclude early rheumatologic flare.",
                "Occasional soft bowel movements appear equivocal for potential mild immune enteropathy.",
                "Borderline eyelid heaviness at dusk remains unclear awaiting acetylcholine antibody assay.",
                "Possible low-grade autoimmune skin erythema seems speculative without biopsy confirmation.",
                "Smoldering inflammatory autoimmunity not ruled out given mild fluctuating nonspecific myalgias.",
            ),
            "historical_resolved": (
                "Old childhood post-infectious joint swelling resolved permanently decades ago without relapse.",
                "Previous mild immune thyroid inflammation in 2019 completely remitted without active flare.",
                "Distant 2018 proctocolitis episode healed fully and remains in multi-year quiescent remission.",
                "Past resolved cutaneous lupus rash five years earlier displays zero active inflammation now.",
                "Remote self-limited autoimmune uveitis in 2017 stays completely silent on ophthalmologic review.",
            ),
        },
        "targeted_resistance_clone": {
            "affirmed_active": (
                "Plasma genomic assay reveals emerging secondary solvent-front resistance mutation subclone.",
                "New biopsy sequencing confirms dominant HER2 bypass amplification driving targeted refractoriness.",
                "Active clonal outgrowth of acquired kinase-domain escape variant verified at rising allele frequency.",
                "Confirmed emergent small-cell histologic switch with biallelic TP53 and RB1 inactivation.",
                "Somatic progression panel establishes overt acquired drug-resistance clone dominating tumor DNA.",
            ),
            "negated_absent": (
                "Secondary solvent-front resistance variant and bypass amplification excluded on plasma genomics.",
                "Absence of clonal escape mutations, kinase-domain resistance, or histologic lineage switch.",
                "Cell-free DNA profiling shows clean original driver without acquired refractory clones.",
                "Emergent molecular drug resistance not detected across deep hybrid-capture sequencing.",
                "Neither acquired bypass amplifications nor secondary escape subclones appeared on testing.",
            ),
            "uncertain_hedged": (
                "Faint borderline plasma allele read looks ambiguous; unable to exclude nascent escape clone.",
                "Low-level equivocal copy amplification remains unclear near technical sequencing noise floor.",
                "Potential early resistance subclone appears speculative pending confirmatory solid-tissue assay.",
                "Indeterminate trace variant near sensitivity limit warrants repeat cell-free monitoring.",
                "Developing clonal escape not ruled out given tiny unverified subthreshold sequencing signal.",
            ),
            "historical_resolved": (
                "Old minor escape subclone observed in 2018 vanished completely following surgical metastasectomy.",
                "Previous transient plasma resistance read three years ago cleared permanently on follow-up panels.",
                "Distant 2019 bypass clone eradicated via focal radiosurgery with zero detectable burden now.",
                "Previously cleared secondary alteration after prior therapy exhibits zero residual molecular trace now.",
                "Remote 2017 resistant focus excised cleanly; serial liquid biopsies remain free of escape clones.",
            ),
        },
    },
    prose_lab_templates={
        "platelets": (
            "Venous platelet level checked at {val} ahead of ambulatory clearance.",
            "Peripheral thrombocyte assay yielded {val} on pre-cycle smear.",
            "Current platelet value documented as {val} in hematology flowsheet.",
            "Circulating thrombocyte reserve resulted at {val} today.",
        ),
        "crp": (
            "Venous C-reactive protein checked near {val} via ambulatory chemistry panel.",
            "Systemic CRP inflammatory marker yielded {val} this morning.",
            "Quantitative C-reactive protein documented as {val} before dosing.",
            "Circulating acute-phase CRP resulted as {val} during physician review.",
        ),
        "tumor_diam": (
            "Measurable index tumor axis reached {val} across restaging tomography.",
            "Dominant target lesion extent noted around {val} via coronal reconstruction.",
            "Primary solid mass longest dimension documented as {val} today.",
            "Radiology charted sentinel tumor diameter near {val} during interval scan.",
        ),
    },
    prose_numeric_distractors={
        "platelets": (
            "Protocol safety floor ({val}) stayed comfortably exceeded; petechiae absent.",
            "Old 2018 hospitalization record mentioned prior platelet trough {val}, fully recovered.",
        ),
        "crp": (
            "Prior 2019 postoperative CRP peak ({val}) completely subsided years ago.",
            "Assay upper calibration alert ({val}) printed in footer legend.",
        ),
        "tumor_diam": (
            "Unchanged benign renal cortical cyst noted since 2017 ({val}) remains non-target.",
            "Historical excised subcutaneous lipoma ({val}) listed in distant surgical log.",
        ),
    },
    distractor_notes=(
        ("navigation_telephone_note", "Confirmed clinic shuttle pickup window and shared campus map link via text."),
        ("chemo_chair_triage_log", "Offered chilled water and extra pillow during routine catheter dressing check."),
        ("ambulatory_oncology_encounter", "Signed routine handicap placard renewal documentation at visit conclusion."),
    ),
    day_stamp_template="Baseline chart offset {day}d.",
    p_scaled_units=0.72,
    boilerplate_blocks_range=(4, 6),
)


def _get_lexicon(split: SplitType) -> MessyClinicalLexicon:
    if split == "dev":
        return ADV_DEV_LEXICON
    if split == "sealed_eval":
        return ADV_SEALED_EVAL_LEXICON
    raise ValueError(f"Unsupported split: {split!r}; expected 'dev' or 'sealed_eval'")


def _collect_lexicon_strings(lex: MessyClinicalLexicon) -> list[str]:
    out: list[str] = []
    out.extend(lex.note_types)
    out.extend(lex.visit_headers)
    out.extend(lex.copy_forward_blocks)
    for cmap in lex.concept_phrases.values():
        for tup in cmap.values():
            out.extend(tup)
    for tup in lex.prose_lab_templates.values():
        out.extend(tup)
    for tup in lex.prose_numeric_distractors.values():
        out.extend(tup)
    for nt, txt in lex.distractor_notes:
        out.append(nt)
        out.append(txt)
    out.append(lex.day_stamp_template)
    return out


def _word_4grams(texts: Sequence[str]) -> set[tuple[str, str, str, str]]:
    grams: set[tuple[str, str, str, str]] = set()
    for t in texts:
        toks = [w.strip(".,;:!?()[]|").lower() for w in t.split()]
        toks = [w for w in toks if w and w != "{val}"]
        for i in range(len(toks) - 3):
            grams.add((toks[i], toks[i + 1], toks[i + 2], toks[i + 3]))
    return grams


def audit_dev_vs_sealed_lexicon_disjointness() -> dict[str, Any]:
    """Verify exact 0% overlap between ADV_DEV_LEXICON and ADV_SEALED_EVAL_LEXICON."""
    dev_s = set(_collect_lexicon_strings(ADV_DEV_LEXICON))
    sea_s = set(_collect_lexicon_strings(ADV_SEALED_EVAL_LEXICON))
    exact_overlap = sorted(dev_s & sea_s)
    note_type_overlap = sorted(set(ADV_DEV_LEXICON.note_types) & set(ADV_SEALED_EVAL_LEXICON.note_types))
    dev_4g = _word_4grams(sorted(dev_s))
    sea_4g = _word_4grams(sorted(sea_s))
    ngram_overlap = sorted(dev_4g & sea_4g)
    passed = (len(exact_overlap) == 0) and (len(note_type_overlap) == 0) and (len(ngram_overlap) == 0)
    return {
        "passed": passed,
        "n_dev_strings": len(dev_s),
        "n_sealed_strings": len(sea_s),
        "exact_overlap": exact_overlap,
        "note_type_overlap": note_type_overlap,
        "four_gram_overlap": [" ".join(g) for g in ngram_overlap],
    }


def compute_sealed_eval_manifest() -> dict[str, Any]:
    """Deterministic SHA-256 manifest over generator, scorer, and sealed_eval lexicon for audit locking."""
    gen_path = Path(__file__).resolve()
    scorer_path = gen_path.parent / "metrics.py"
    generator_source_sha256 = hashlib.sha256(gen_path.read_bytes()).hexdigest()
    scorer_source_sha256 = hashlib.sha256(scorer_path.read_bytes()).hexdigest()
    disjointness = audit_dev_vs_sealed_lexicon_disjointness()
    payload = {
        "law_ids": list(ADVERSARIAL_LAW_IDS),
        "lexicon_split_tag": ADV_SEALED_EVAL_LEXICON.split_tag,
        "lexicon_strings": _collect_lexicon_strings(ADV_SEALED_EVAL_LEXICON),
        "p_scaled_units": ADV_SEALED_EVAL_LEXICON.p_scaled_units,
        "boilerplate_blocks_range": list(ADV_SEALED_EVAL_LEXICON.boilerplate_blocks_range),
        "disjointness": disjointness,
        "generator_source_sha256": generator_source_sha256,
        "scorer_source_sha256": scorer_source_sha256,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return {
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "generator_source_sha256": generator_source_sha256,
        "scorer_source_sha256": scorer_source_sha256,
        "law_ids": list(ADVERSARIAL_LAW_IDS),
        "disjointness_passed": bool(disjointness["passed"]),
        "scope_note": (
            "Locks Round 1 adversarial generator, scorer, and sealed_eval lexicon/rendering config; "
            "measures wording/unit/boilerplate/cadence/subgroup transfer within Round 1 mechanism families."
        ),
    }


def extract_exact_potential_outcomes(truth: OracleTruth) -> dict[str, np.ndarray]:
    """Return exact ground-truth query potential outcomes under canonical naming."""
    return {
        "true_prop": truth.prop_q.copy(),
        "true_y0": truth.mu0_q.copy(),
        "true_y1": truth.mu1_q.copy(),
        "true_ite": truth.cate_q.copy(),
    }


# ---------------------------------------------------------------------------
# Shared Exact Primitives (Bit-Exact Per-Patient Generation, MAR Schur, Units)
# ---------------------------------------------------------------------------


def _opaque_study_id(split: SplitType, law_id: str, draw_base_seed: int, draw_idx: int) -> str:
    """Opaque SHA-256 study ID leaking ZERO information about law, split, or nullness."""
    dig = hashlib.sha256(f"adv_hc_r1|{split}|{law_id}|{draw_base_seed}|{draw_idx}".encode("utf-8")).hexdigest()
    return f"ahc_{dig[:10]}"


def _split_seed_offset(split: SplitType) -> int:
    return 941_000 if split == "dev" else 949_000


def _patient_rngs(base_seed: int, draw_idx: int, n: int, *, stream_tag: int) -> list[np.random.Generator]:
    """Return strictly per-patient independent RNGs so row i NEVER depends on n or other rows."""
    return [np.random.default_rng([base_seed, stream_tag, draw_idx, i]) for i in range(n)]


def _ols_slope_yr(days: np.ndarray, vals: np.ndarray) -> float:
    if len(days) < 2 or float(np.ptp(days)) <= 1e-6:
        return 0.0
    t_yr = np.asarray(days, dtype=np.float64) / 365.0
    tc = t_yr - float(np.mean(t_yr))
    v = np.asarray(vals, dtype=np.float64)
    return float(np.sum(tc * (v - float(np.mean(v)))) / max(float(np.sum(tc * tc)), 1e-9))


def _quantize_prose_lab(name: str, val: float) -> float:
    if name == "platelets":
        return float(np.round(np.clip(val, 25_000.0, 650_000.0) / 1000.0) * 1000.0)
    if name == "crp":
        return float(np.round(np.clip(val, 0.2, 35.0), 1))
    if name == "tumor_diam":
        return float(np.round(np.clip(val, 0.8, 16.0), 1))
    raise ValueError(f"Unknown prose lab: {name!r}")


def _format_prose_lab(name: str, val: float, *, use_scaled: bool, rng: np.random.Generator) -> str:
    if name == "platelets":
        if use_scaled:
            k_val = val / 1000.0
            unit = "K/uL" if rng.random() < 0.55 else "x10^3/uL"
            return f"{k_val:.0f} {unit}"
        iv = int(round(val))
        return f"{iv:,} cells/uL" if rng.random() < 0.55 else f"{iv}/uL"
    if name == "crp":
        if use_scaled:
            mg_l = int(round(val * 10.0))
            return f"{mg_l} mg/L"
        return f"{val:.1f} mg/dL"
    if name == "tumor_diam":
        if use_scaled:
            mm_v = int(round(val * 10.0))
            return f"{mm_v} mm" if rng.random() < 0.6 else f"{mm_v}mm"
        return f"{val:.1f} cm" if rng.random() < 0.6 else f"{val:.1f}cm"
    raise ValueError(f"Unknown prose lab: {name!r}")


class _BlockGaussianMAREngine:
    """Exact closed-form block-Gaussian MAR generator & conditional Schur-complement evaluator.

    Column 0 of each block is ALWAYS observed (anchor); columns 1..(bsize-1) have MAR
    missingness driven strictly by their block's observed anchor.
    """

    def __init__(
        self,
        *,
        n_blocks: int,
        block_size: int,
        rho: float,
        target_non_anchor_miss: float,
        mar_slope: float = 0.85,
    ) -> None:
        self.n_blocks = int(n_blocks)
        self.block_size = int(block_size)
        self.p = self.n_blocks * self.block_size
        self.rho = float(rho)
        self.mar_slope = float(mar_slope)
        self.blocks = [list(range(b * self.block_size, (b + 1) * self.block_size)) for b in range(self.n_blocks)]
        self.anchor_cols = tuple(b[0] for b in self.blocks)
        S_blk = np.full((self.block_size, self.block_size), self.rho, dtype=np.float64)
        np.fill_diagonal(S_blk, 1.0)
        self._S_blk = S_blk
        self._L_blk = np.linalg.cholesky(S_blk)

        self._pat_cache: dict[tuple[bool, ...], tuple[list[int], list[int], np.ndarray, np.ndarray]] = {}
        for bits in range(1, 1 << self.block_size):
            pat = tuple(bool((bits >> j) & 1) for j in range(self.block_size))
            if not pat[0]:
                continue
            o_loc = [j for j, ok in enumerate(pat) if ok]
            m_loc = [j for j, ok in enumerate(pat) if not ok]
            if not m_loc:
                self._pat_cache[pat] = (o_loc, [], np.zeros((0, len(o_loc))), np.zeros((0, 0)))
            else:
                S_oo = S_blk[np.ix_(o_loc, o_loc)]
                S_mo = S_blk[np.ix_(m_loc, o_loc)]
                S_mm = S_blk[np.ix_(m_loc, m_loc)]
                W = S_mo @ np.linalg.inv(S_oo)
                S_c = 0.5 * ((S_mm - W @ S_mo.T) + (S_mm - W @ S_mo.T).T)
                self._pat_cache[pat] = (o_loc, m_loc, W, np.maximum(S_c, 0.0) if S_c.shape == (1, 1) else S_c)

        zg = np.linspace(-5.5, 5.5, 441)
        wg = np.exp(-0.5 * zg * zg)
        wg /= np.sum(wg)
        self.a0_mar = solve_intercept_for_mean(
            lambda a: float(np.sum(wg * expit(a + self.mar_slope * zg))),
            float(np.clip(target_non_anchor_miss, 0.05, 0.80)),
        )

    def sample_one(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Sample a single patient's (x_full, x_obs) row with zero cross-patient dependence."""
        z = rng.standard_normal(self.p)
        xf = np.zeros(self.p, dtype=np.float64)
        for b in self.blocks:
            xf[b] = self._L_blk @ z[b]
        xo = xf.copy()
        u = rng.random(self.p)
        for b in self.blocks:
            pm = float(expit(self.a0_mar + self.mar_slope * xf[b[0]]))
            for j in b[1:]:
                if u[j] < pm:
                    xo[j] = np.nan
        return xf, xo

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        Z = rng.standard_normal((n, self.p))
        X_full = np.zeros((n, self.p), dtype=np.float64)
        for b in self.blocks:
            X_full[:, b] = Z[:, b] @ self._L_blk.T
        X_obs = X_full.copy()
        U = rng.random((n, self.p))
        for b in self.blocks:
            pm = expit(self.a0_mar + self.mar_slope * X_full[:, b[0]])
            for j in b[1:]:
                X_obs[U[:, j] < pm, j] = np.nan
        return X_full, X_obs

    def conditional_mean_and_quad_var(
        self,
        X_obs: np.ndarray,
        w_list: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Exact row-wise E[X_full | X_obs] and w^T Cov(X_full | X_obs) w (0.0 batch leakage)."""
        n = len(X_obs)
        X_cond = X_obs.copy()
        vars_out = [np.zeros(n, dtype=np.float64) for _ in w_list]
        for b in self.blocks:
            b_arr = np.asarray(b, dtype=np.int64)
            Xb = X_obs[:, b_arr]
            om = np.isfinite(Xb)
            for i in range(n):
                pat = tuple(bool(v) for v in om[i])
                o_loc, m_loc, W, S_c = self._pat_cache[pat]
                if not m_loc:
                    continue
                mu_c = Xb[i, o_loc] @ W.T
                for idx_m, loc_m in enumerate(m_loc):
                    X_cond[i, b_arr[loc_m]] = mu_c[idx_m]
                m_global = b_arr[m_loc]
                for wi, w_vec in enumerate(w_list):
                    cw = w_vec[m_global]
                    vars_out[wi][i] += max(0.0, float(cw @ S_c @ cw))
        return X_cond, vars_out


def _apply_swap_eval(ev: dict[str, np.ndarray], swap_arms: bool) -> dict[str, np.ndarray]:
    """Exact treatment-label swap (A <-> 1 - A) transform on pointwise oracle dict."""
    out = dict(ev)
    out["prop_orig"] = ev["prop"]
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
    if "scale_t0" in ev and "scale_t1" in ev:
        out["scale_t0"] = ev["scale_t1"]
        out["scale_t1"] = ev["scale_t0"]
    if "shape_t0" in ev and "shape_t1" in ev:
        out["shape_t0"] = ev["shape_t1"]
        out["shape_t1"] = ev["shape_t0"]
    if "scale_c0" in ev and "scale_c1" in ev:
        out["scale_c0"] = ev["scale_c1"]
        out["scale_c1"] = ev["scale_c0"]
    if "subgroup_mask" in ev:
        out["subgroup_mask"] = ev["subgroup_mask"]
    return out


def _draw_coupled_assignment(
    rng: np.random.Generator,
    ev_ctx: Mapping[str, np.ndarray],
    *,
    swap_arms: bool,
) -> np.ndarray:
    """Draw exact coupled binary treatment assignment so swap_arms=True produces exact 1 - A_orig."""
    prop_orig = ev_ctx["prop_orig"]
    a_orig = (rng.random(len(prop_orig)) < prop_orig).astype(np.int8)
    return (1 - a_orig).astype(np.int8) if swap_arms else a_orig


# Registry of frozen pointwise evaluators & n_q-parameterized samplers for tests
_LAW_POINTWISE_EVALUATORS: dict[tuple[SplitType, str, bool], Callable[..., dict[str, np.ndarray]]] = {}
_LAW_CUSTOM_NQ_SAMPLERS: dict[tuple[SplitType, str, bool], Callable[[int, int | None], tuple[FactualStudy, OracleTruth]]] = {}
_LAW_INSTANCE_CACHE: dict[tuple[SplitType, str, bool], RepeatedDrawLaw] = {}


def _rowwise_dot(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Strictly row-wise dot product guaranteeing bit-exact 0.0 ULP batch independence."""
    return np.sum(np.asarray(X, dtype=np.float64) * np.asarray(w, dtype=np.float64)[None, :], axis=1)


def _package_truth(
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
        tier=f"adversarial_healthcare_r1_{split}",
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


# ---------------------------------------------------------------------------
# Law 1: Structured EHR + MAR Manual Confounders + Context->Query Cadence Shift
# ---------------------------------------------------------------------------


def _build_adv01_ehr_cadence_shift_multimodal_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Law 1: MAR manual confounders + acuity-correlated EHR cadence + context->query cadence shift."""
    law_id = "adv01_ehr_cadence_shift_multimodal_bin"
    lex = _get_lexicon(split)
    base_seed = _split_seed_offset(split) + 100
    n_ctx, n_q_default = 600, 200
    mar_rate = 0.28 if split == "dev" else 0.34
    mar = _BlockGaussianMAREngine(n_blocks=3, block_size=4, rho=0.76, target_non_anchor_miss=mar_rate)
    manual_names = (
        "age_std", "biomarker_panel_a", "comorb_lab_a", "aux_tab_a",
        "ecog_lat", "biomarker_panel_b", "comorb_lab_b", "aux_tab_b",
        "stage_lat", "renal_panel_c", "hepatic_panel_c", "aux_tab_c",
    )

    def _gen_one_patient(
        rng_i: np.random.Generator,
        i: int,
        *,
        cadence_mode: Literal["acuity_high", "sparse_community", "uniform_weekly"],
        render_history: bool,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float], PatientHistory | None]:
        xf, xo = mar.sample_one(rng_i)
        # Core EHR physiology depends STRICTLY on always-observed anchors (0, 4, 8) + independent noise
        acuity = float(0.55 * xf[0] + 0.50 * xf[4] + 0.45 * xf[8] + 0.50 * rng_i.standard_normal())
        cr_base = float(1.15 + 0.30 * xf[8] + 0.25 * acuity + 0.20 * rng_i.standard_normal())
        alb_base = float(3.85 - 0.30 * acuity + 0.22 * rng_i.standard_normal())
        fat_base = float(50.0 + 7.5 * acuity + 4.5 * rng_i.standard_normal())
        alb_sl = float(-0.35 * acuity + 0.45 * rng_i.standard_normal())
        fat_sl = float(5.5 * acuity + 6.0 * rng_i.standard_normal())

        if cadence_mode == "acuity_high":
            lam_v = float(np.exp(np.clip(1.35 + 0.55 * acuity, 0.5, 2.5)))
            n_vis = int(np.clip(2 + rng_i.poisson(lam_v), 2, 13))
            max_lookback = 180
            last_day = -int(rng_i.integers(1, 10 if acuity > 0 else 28))
        elif cadence_mode == "sparse_community":
            n_vis = int(rng_i.integers(2, 5))
            max_lookback = 240
            last_day = -int(rng_i.integers(12, 55))
        else:
            n_vis = int(rng_i.integers(7, 13))
            max_lookback = 120
            last_day = -int(rng_i.integers(1, 8))

        prior_pool = np.arange(abs(last_day) + 2, max_lookback + 1)
        n_prior = min(n_vis - 1, len(prior_pool))
        prior_days = -np.sort(rng_i.choice(prior_pool, size=n_prior, replace=False))[::-1]
        days = np.concatenate([prior_days, np.array([last_day], dtype=np.int64)]).astype(np.float64)
        t_rel = (days - days[-1]) / 365.0

        cr_s = np.round(np.clip(cr_base + 0.15 * t_rel + 0.05 * rng_i.standard_normal(len(days)), 0.45, 5.5), 2)
        alb_s = np.round(np.clip(alb_base + alb_sl * t_rel + 0.08 * rng_i.standard_normal(len(days)), 1.8, 5.2), 2)
        fat_s = np.round(np.clip(fat_base + fat_sl * t_rel + 1.8 * rng_i.standard_normal(len(days)), 20.0, 85.0), 1)

        s_one = {
            "cr_last": float(cr_s[-1]),
            "alb_last": float(alb_s[-1]),
            "alb_slope": _ols_slope_yr(days, alb_s),
            "fat_last": float(fat_s[-1]),
            "fat_slope": _ols_slope_yr(days, fat_s),
            "visit_counts": float(len(days)),
            "acuity_lat": acuity,
        }
        if not render_history:
            return xf, xo, s_one, None

        labs: dict[str, tuple[tuple[float, float], ...]] = {
            "creatinine": tuple((float(d), float(v)) for d, v in zip(days, cr_s)),
            "albumin": tuple((float(d), float(v)) for d, v in zip(days, alb_s)),
        }
        if rng_i.random() < float(expit(-0.1 + 0.9 * acuity)):
            ldh_s = np.round(np.exp(np.clip(5.35 + 0.30 * acuity + 0.12 * rng_i.standard_normal(len(days)), 4.5, 7.2)), 0)
            labs["ldh"] = tuple((float(d), float(v)) for d, v in zip(days, ldh_s))
        wt_s = np.round(np.clip(76.0 - 3.0 * acuity - 2.0 * t_rel + 0.6 * rng_i.standard_normal(len(days)), 42.0, 130.0), 1)
        vitals = {"weight_kg": tuple((float(d), float(v)) for d, v in zip(days, wt_s))}
        pros = {"pro_fatigue": tuple((float(d), float(v)) for d, v in zip(days, fat_s))}

        notes: list[PatientNote] = []
        for kv, d in enumerate(days):
            hdr = lex.visit_headers[kv % len(lex.visit_headers)]
            bp = lex.copy_forward_blocks[(i + kv) % len(lex.copy_forward_blocks)]
            notes.append(PatientNote(day=float(d), note_type=lex.note_types[kv % len(lex.note_types)], text=f"{hdr} {bp}"))
        return xf, xo, s_one, PatientHistory(notes=tuple(notes), labs=labs, vitals=vitals, pros=pros)

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        cadence_mode: Literal["acuity_high", "sparse_community", "uniform_weekly"],
        render_histories: bool,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        Xf = np.zeros((n, mar.p), dtype=np.float64)
        Xo = np.zeros((n, mar.p), dtype=np.float64)
        keys = ("cr_last", "alb_last", "alb_slope", "fat_last", "fat_slope", "visit_counts", "acuity_lat")
        s_obs = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            xf_i, xo_i, s_i, h_i = _gen_one_patient(rngs[i], i, cadence_mode=cadence_mode, render_history=render_histories)
            Xf[i] = xf_i
            Xo[i] = xo_i
            for k in keys:
                s_obs[k][i] = s_i[k]
            if h_i is not None:
                hists.append(h_i)
        return Xf, Xo, s_obs, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    _, X_ref_obs, s_ref, _ = _gen_cohort(6_000, ref_rngs, cadence_mode="acuity_high", render_histories=False)
    s_keys = ("cr_last", "alb_last", "alb_slope", "fat_last", "fat_slope")
    S_ref = np.column_stack([s_ref[k] for k in s_keys])
    s_mu = S_ref.mean(axis=0)
    s_sd = np.maximum(S_ref.std(axis=0), 1e-6)

    w_base = np.zeros(mar.p, dtype=np.float64)
    w_base[0], w_base[1], w_base[4], w_base[5], w_base[9] = 0.35, 0.45, 0.35, 0.40, -0.30
    w_tau = np.zeros(mar.p, dtype=np.float64)
    w_tau[1], w_tau[5], w_tau[9] = 0.60, -0.50, 0.40
    w0 = w_base - 0.5 * w_tau
    w1 = w_base + 0.5 * w_tau

    def _eval_pointwise(X_obs: np.ndarray, s_obs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        Sz = np.clip((np.column_stack([s_obs[k] for k in s_keys]) - s_mu[None, :]) / s_sd[None, :], -4.0, 4.0)
        X_cond, (var0_m, var1_m) = mar.conditional_mean_and_quad_var(X_obs, (w0, w1))
        miss_cnt = np.mean(~np.isfinite(X_obs), axis=1)
        eta_e = (
            -0.05
            + 0.45 * X_cond[:, 0]
            + 0.50 * X_cond[:, 1]
            - 0.45 * X_cond[:, 4]
            + 0.40 * X_cond[:, 5]
            + 0.45 * Sz[:, 0]
            - 0.40 * Sz[:, 1]
            + 0.35 * Sz[:, 3]
            + 0.35 * (miss_cnt - mar_rate * 0.75)
        )
        prop = np.clip(expit(eta_e), 0.08, 0.92)
        g_base = (
            -0.20
            + 0.25 * (X_obs[:, 0] ** 2 - 1.0)
            + 0.45 * Sz[:, 0]
            - 0.45 * Sz[:, 1]
            - 0.30 * Sz[:, 2]
            + 0.40 * Sz[:, 3]
            + 0.30 * Sz[:, 4]
        )
        g_tau = 0.25 - 0.35 * Sz[:, 2] + 0.40 * Sz[:, 4]
        eta0_cond = g_base - 0.5 * g_tau + _rowwise_dot(X_cond, w0)
        eta1_cond = g_base + 0.5 * g_tau + _rowwise_dot(X_cond, w1)
        mu0 = np.clip(ndtr(eta0_cond / np.sqrt(1.0 + var0_m)), 1e-6, 1.0 - 1e-6)
        mu1 = np.clip(ndtr(eta1_cond / np.sqrt(1.0 + var1_m)), 1e-6, 1.0 - 1e-6)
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

    _LAW_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
    ev_ref = _eval_pointwise(X_ref_obs, s_ref)
    q_cadence: Literal["sparse_community", "uniform_weekly"] = (
        "sparse_community" if split == "dev" else "uniform_weekly"
    )

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xf_c, Xo_c, s_c, h_c = _gen_cohort(n_ctx, ctx_rngs, cadence_mode="acuity_high", render_histories=True)
        _, Xo_q, s_q, h_q = _gen_cohort(n_q_eff, q_rngs, cadence_mode=q_cadence, render_histories=True)
        ev_c = _eval_pointwise(Xo_c, s_c)
        ev_q = _eval_pointwise(Xo_q, s_q)

        A_ctx = _draw_coupled_assignment(r_out, ev_c, swap_arms=_swap_arms)
        eff_a = (1 - A_ctx) if _swap_arms else A_ctx
        eta_full_c = ev_c["g_base"] + (eff_a - 0.5) * ev_c["g_tau"] + np.where(eff_a == 1, _rowwise_dot(Xf_c, w1), _rowwise_dot(Xf_c, w0))
        Y_ctx = (eta_full_c + r_out.standard_normal(n_ctx) > 0.0).astype(np.float64)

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
        truth = _package_truth(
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
                "ctx_cadence_mode": "acuity_high",
                "q_cadence_mode": q_cadence,
                "ctx_mean_visits": float(np.mean(s_c["visit_counts"])),
                "q_mean_visits": float(np.mean(s_q["visit_counts"])),
                "ctx_acuity_visit_corr": float(np.corrcoef(s_c["acuity_lat"], s_c["visit_counts"])[0, 1]),
                "mar_miss_rate_ctx": float(np.mean(~np.isfinite(Xo_c))),
            },
        )
        return study, truth

    _LAW_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahc",
        description=f"[{split}] Structured EHR + MAR manual confounders + acuity-correlated cadence with ctx->q protocol shift (binary multimodal)",
        identification_stratum="identifiable",
        outcome_type="binary",
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Exact visible-chart MAR multimodal population under clinic cadence shift",
        adjustment_assumption="Exact visible-chart exchangeability A _|_ Y(a) | (X_obs, M, S_obs); cadence-invariant",
        censoring_assumption="None (uncensored binary)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "round": 1, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Law 2: Pure Structured EHR Streams + Informative MAR Missingness (NO Manual!)
# ---------------------------------------------------------------------------


def _build_adv02_ehr_structured_mar_nomanual_cont(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Law 2: Structured EHR streams ONLY (X_manual=None, notes=()) with 42-48% informative MAR missingness."""
    law_id = "adv02_ehr_structured_mar_nomanual_cont"
    base_seed = _split_seed_offset(split) + 200
    n_ctx, n_q_default = 650, 200
    mar_rate = 0.42 if split == "dev" else 0.48
    mar_slope = -0.95 if split == "dev" else -1.10
    mar = _BlockGaussianMAREngine(n_blocks=3, block_size=3, rho=0.78, target_non_anchor_miss=mar_rate, mar_slope=mar_slope)

    def _to_clinical_scale(col_idx: int, z: np.ndarray) -> np.ndarray:
        if col_idx == 0:
            return np.exp(0.10 + 0.28 * z)
        if col_idx == 1:
            return np.exp(5.40 + 0.85 * z)
        if col_idx == 2:
            return np.exp(2.10 + 0.75 * z)
        if col_idx == 3:
            return 12.6 - 1.35 * z
        if col_idx == 4:
            return np.exp(5.30 + 0.70 * z)
        if col_idx == 5:
            return np.exp(2.50 + 0.80 * z)
        return 50.0 + 9.0 * z

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        render_history: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, PatientHistory | None]:
        vf, vo = mar.sample_one(rng_i)
        n_vis = int(rng_i.integers(3, 7))
        days = -np.sort(rng_i.choice(np.arange(1, 181), size=n_vis, replace=False))[::-1].astype(np.float64)
        cr_sl_lat = float(0.35 * vf[0] + 0.65 * rng_i.standard_normal())
        fat_sl_lat = float(0.30 * vf[6] + 0.70 * rng_i.standard_normal())

        def _make_series_vals(col_idx: int, slope_z: float, jitter_z: float, d_arr: np.ndarray) -> np.ndarray:
            tr = (d_arr - d_arr[-1]) / 365.0
            z_pts = vo[col_idx] + slope_z * tr + jitter_z * rng_i.standard_normal(len(d_arr))
            z_pts[-1] = vo[col_idx]
            return _to_clinical_scale(col_idx, z_pts)

        cr_vals = _make_series_vals(0, cr_sl_lat, 0.12, days)
        hgb_vals = _make_series_vals(3, 0.25 * cr_sl_lat, 0.12, days)
        fat_vals = _make_series_vals(6, fat_sl_lat, 0.15, days)

        # Exact observed slopes computed STRICTLY from rendered series (ZERO latent slope leakage!)
        obs_slopes = np.array(
            [
                _ols_slope_yr(days, np.log(np.maximum(cr_vals, 1e-6))),
                _ols_slope_yr(days, fat_vals),
            ],
            dtype=np.float64,
        )
        if not render_history:
            return vf, vo, obs_slopes, None

        labs: dict[str, tuple[tuple[float, float], ...]] = {
            "creatinine": tuple((float(d), float(v)) for d, v in zip(days, cr_vals)),
            "hemoglobin": tuple((float(d), float(v)) for d, v in zip(days, hgb_vals)),
        }
        pros: dict[str, tuple[tuple[float, float], ...]] = {
            "pro_fatigue": tuple((float(d), float(v)) for d, v in zip(days, fat_vals)),
        }
        hr_vals = 76.0 + 7.0 * vf[0] + 5.0 * vf[3] + 4.0 * rng_i.standard_normal(len(days))
        vitals: dict[str, tuple[tuple[float, float], ...]] = {
            "heart_rate": tuple((float(d), float(np.clip(v, 45.0, 145.0))) for d, v in zip(days, hr_vals)),
        }

        spec_map = (
            (1, labs, "nt_probnp"),
            (2, labs, "crp"),
            (4, labs, "ferritin"),
            (5, labs, "troponin_hs"),
            (7, pros, "pro_dyspnea"),
            (8, pros, "pro_pain"),
        )
        for col_j, target_dict, cname in spec_map:
            if np.isfinite(vo[col_j]):
                k_sub = int(rng_i.integers(2, min(4, len(days)) + 1))
                sub_days = days[-k_sub:]
                sv = _make_series_vals(col_j, float(0.2 * rng_i.standard_normal()), 0.10, sub_days)
                target_dict[cname] = tuple((float(d), float(v)) for d, v in zip(sub_days, sv))

        return vf, vo, obs_slopes, PatientHistory(notes=(), labs=labs, vitals=vitals, pros=pros)

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        render_histories: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[PatientHistory, ...]]:
        Vf = np.zeros((n, mar.p), dtype=np.float64)
        Vo = np.zeros((n, mar.p), dtype=np.float64)
        Sl = np.zeros((n, 2), dtype=np.float64)
        hists: list[PatientHistory] = []
        for i in range(n):
            vf_i, vo_i, sl_i, h_i = _gen_one_patient(rngs[i], render_history=render_histories)
            Vf[i] = vf_i
            Vo[i] = vo_i
            Sl[i] = sl_i
            if h_i is not None:
                hists.append(h_i)
        return Vf, Vo, Sl, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    _, V_ref_obs, sl_ref, _ = _gen_cohort(6_000, ref_rngs, render_histories=False)
    sl_mu = sl_ref.mean(axis=0)
    sl_sd = np.maximum(sl_ref.std(axis=0), 1e-6)

    w_base = np.array([0.45, 0.65, 0.40, 0.35, 0.45, 0.55, 0.30, 0.50, -0.35], dtype=np.float64)
    sign = 1.0 if split == "dev" else -1.0
    w_tau = sign * np.array([0.10, 0.70, -0.45, 0.05, -0.55, 0.60, 0.10, -0.50, 0.45], dtype=np.float64)
    w0 = w_base - 0.5 * w_tau
    w1 = w_base + 0.5 * w_tau
    ate_shift = sign * 0.35

    def _eval_pointwise(V_obs: np.ndarray, obs_slopes: np.ndarray) -> dict[str, np.ndarray]:
        Slz = np.clip((obs_slopes - sl_mu[None, :]) / sl_sd[None, :], -4.0, 4.0)
        V_cond, (var0_m, var1_m) = mar.conditional_mean_and_quad_var(V_obs, (w0, w1))
        miss_frac = np.mean(~np.isfinite(V_obs), axis=1)
        eta_e = (
            -0.10
            + 0.45 * V_cond[:, 0]
            + 0.55 * V_cond[:, 1]
            - 0.40 * V_cond[:, 4]
            + 0.45 * V_cond[:, 5]
            - 0.35 * V_cond[:, 7]
            + 0.40 * Slz[:, 0]
            - 0.65 * (miss_frac - mar_rate * (6.0 / 9.0))
        )
        prop = np.clip(expit(eta_e), 0.08, 0.92)
        g_base = 0.40 * Slz[:, 0] + 0.35 * Slz[:, 1] + 0.25 * (V_obs[:, 0] ** 2 - 1.0)
        g_tau = ate_shift + sign * (0.35 * Slz[:, 1] - 0.25 * Slz[:, 0])
        mu0 = g_base - 0.5 * g_tau + _rowwise_dot(V_cond, w0)
        mu1 = g_base + 0.5 * g_tau + _rowwise_dot(V_cond, w1)
        ev = {
            "prop": prop,
            "mu0": mu0,
            "mu1": mu1,
            "cate": mu1 - mu0,
            "sigma0_sq": 1.0 + var0_m,
            "sigma1_sq": 1.0 + var1_m,
            "g_base": g_base,
            "g_tau": g_tau,
        }
        return _apply_swap_eval(ev, _swap_arms)

    _LAW_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
    ev_ref = _eval_pointwise(V_ref_obs, sl_ref)
    y_var = float(
        np.var((1.0 - ev_ref["prop"]) * ev_ref["mu0"] + ev_ref["prop"] * ev_ref["mu1"])
        + np.mean(
            (1.0 - ev_ref["prop"]) * ev_ref["sigma0_sq"]
            + ev_ref["prop"] * ev_ref["sigma1_sq"]
            + ev_ref["prop"] * (1.0 - ev_ref["prop"]) * (ev_ref["cate"] ** 2)
        )
    )
    y_scale = math.sqrt(max(y_var, 1e-12))

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Vf_c, Vo_c, sl_c, h_c = _gen_cohort(n_ctx, ctx_rngs, render_histories=True)
        _, Vo_q, sl_q, h_q = _gen_cohort(n_q_eff, q_rngs, render_histories=True)
        ev_c = _eval_pointwise(Vo_c, sl_c)
        ev_q = _eval_pointwise(Vo_q, sl_q)

        A_ctx = _draw_coupled_assignment(r_out, ev_c, swap_arms=_swap_arms)
        eff_a = (1 - A_ctx) if _swap_arms else A_ctx
        mu_full = ev_c["g_base"] + (eff_a - 0.5) * ev_c["g_tau"] + np.where(eff_a == 1, _rowwise_dot(Vf_c, w1), _rowwise_dot(Vf_c, w0))
        Y_ctx = (mu_full + r_out.standard_normal(n_ctx)).astype(np.float64)

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="continuous",
            modality="longitudinal_text_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q_eff,
            X_manual_ctx=None,
            X_manual_q=None,
            histories_ctx=h_c,
            histories_q=h_q,
        )
        truth = _package_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            outcome_type="continuous",
            modality="longitudinal_text_only",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=y_scale,
            identifiable=True,
            extra_meta={
                "structured_only_no_manual": True,
                "specialty_channel_miss_rate_ctx": float(np.mean(~np.isfinite(Vo_c[:, [1, 2, 4, 5, 7, 8]]))),
            },
        )
        return study, truth

    _LAW_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahc",
        description=f"[{split}] Pure structured EHR streams (no manual cols, no notes) with acuity-driven specialty channel MAR missingness (continuous)",
        identification_stratum="identifiable",
        outcome_type="continuous",
        modality="longitudinal_text_only",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Correlated multi-domain EHR stream population with channel-level MAR",
        adjustment_assumption="EXACT visible-chart exchangeability A _|_ Y(a) | (V_obs, M, observed_routine_slopes)",
        censoring_assumption="None (uncensored continuous)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "round": 1, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Law 3: Cross-Modal 3-Way Interaction (Manual Biomarker x PRO Decline x Buried Text)
# ---------------------------------------------------------------------------


def _build_adv03_cross_modal_3way_interaction_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Law 3: Cross-modal 3-way CATE interaction across manual x longitudinal PRO slope x buried text."""
    law_id = "adv03_cross_modal_3way_interaction_bin"
    lex = _get_lexicon(split)
    base_seed = _split_seed_offset(split) + 300
    n_ctx, n_q_default = 700, 220
    manual_names = (
        "biomarker_expr", "age_yr", "ecog_score", "stage_num",
        "charlson_idx", "prior_lines", "egfr_base", "alb_base",
        "aux_clin_0", "aux_clin_1", "aux_clin_2", "aux_clin_3", "aux_clin_4", "aux_clin_5",
    )

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        render_history: bool,
    ) -> tuple[np.ndarray, dict[str, float], PatientHistory | None]:
        x = rng_i.standard_normal(len(manual_names))
        x[2] = 0.40 * x[1] + math.sqrt(1.0 - 0.16) * x[2]
        x[4] = 0.45 * x[1] + math.sqrt(1.0 - 0.2025) * x[4]
        x[6] = -0.35 * x[1] + math.sqrt(1.0 - 0.1225) * x[6]

        sev = float(0.45 * x[1] + 0.45 * x[2] + 0.35 * x[3] + 0.50 * rng_i.standard_normal())
        c_cp = float(0.40 * sev + math.sqrt(1.0 - 0.16) * rng_i.standard_normal() > 0.25)
        c_vp = float(0.45 * sev + math.sqrt(1.0 - 0.2025) * rng_i.standard_normal() > 0.15)
        c_ai = float(0.12 * sev + math.sqrt(1.0 - 0.0144) * rng_i.standard_normal() > 0.05)
        c_res = float(0.15 * sev + math.sqrt(1.0 - 0.0225) * rng_i.standard_normal() > 0.30)

        lat_pro_slope = float(16.0 * rng_i.standard_normal() + 4.0 * sev)
        lat_pro_base = float(50.0 + 6.5 * sev + 5.0 * rng_i.standard_normal())

        n_vis = int(rng_i.integers(4, 9))
        days = -np.sort(rng_i.choice(np.arange(1, 181), size=n_vis, replace=False))[::-1].astype(np.float64)
        t_rel = (days - days[-1]) / 365.0

        sym_vals = np.round(np.clip(lat_pro_base + lat_pro_slope * t_rel + 1.2 * rng_i.standard_normal(n_vis), 15.0, 88.0), 1)
        fat_vals = np.round(np.clip(50.0 + 6.0 * sev + 0.5 * lat_pro_slope * t_rel + 2.5 * rng_i.standard_normal(n_vis), 15.0, 88.0), 1)
        pain_vals = np.round(np.clip(48.0 + 5.0 * sev + 3.5 * rng_i.standard_normal(n_vis), 15.0, 88.0), 1)
        hgb_vals = np.round(np.clip(12.5 - 1.0 * sev + 0.35 * rng_i.standard_normal(n_vis), 7.0, 17.0), 1)
        cr_vals = np.round(np.clip(1.1 + 0.25 * sev + 0.08 * rng_i.standard_normal(n_vis), 0.5, 4.5), 2)
        wt_vals = np.round(np.clip(75.0 - 2.5 * sev - 3.0 * t_rel + 0.7 * rng_i.standard_normal(n_vis), 44.0, 130.0), 1)

        f_one = {
            "pro_sym_slope": _ols_slope_yr(days, sym_vals),
            "pro_sym_last": float(sym_vals[-1]),
            "hgb_last": float(hgb_vals[-1]),
            "c_cp": c_cp,
            "c_vp": c_vp,
            "c_ai": c_ai,
            "c_res": c_res,
        }
        if not render_history:
            return x, f_one, None

        c_map = {
            "cardiopulmonary_toxicity": c_cp,
            "visceral_progression": c_vp,
            "autoimmune_flare": c_ai,
            "targeted_resistance_clone": c_res,
        }
        notes: list[PatientNote] = []
        bp_lo, bp_hi = lex.boilerplate_blocks_range
        n_notes = min(8, n_vis)
        note_days = days[-n_notes:]
        ai_note_idxs = {n_notes - 1, max(0, n_notes - 3)}
        for kv, d in enumerate(note_days):
            segs = [lex.visit_headers[kv % len(lex.visit_headers)]]
            n_bp = int(rng_i.integers(bp_lo, bp_hi + 1))
            bp_idxs = rng_i.choice(len(lex.copy_forward_blocks), size=min(n_bp, len(lex.copy_forward_blocks)), replace=False)
            half_bp = len(bp_idxs) // 2
            for bi in bp_idxs[:half_bp]:
                segs.append(lex.copy_forward_blocks[int(bi)])
            if kv == 0 or kv == n_notes - 1:
                for cn in ("cardiopulmonary_toxicity", "visceral_progression", "targeted_resistance_clone"):
                    st_key = "affirmed_active" if c_map[cn] > 0.5 else "negated_absent"
                    bank = lex.concept_phrases[cn][st_key]
                    segs.append(str(bank[int(rng_i.integers(0, len(bank)))]))
            if kv in ai_note_idxs:
                st_key = "affirmed_active" if c_map["autoimmune_flare"] > 0.5 else "negated_absent"
                bank = lex.concept_phrases["autoimmune_flare"][st_key]
                segs.append(str(bank[int(rng_i.integers(0, len(bank)))]))
            for bi in bp_idxs[half_bp:]:
                segs.append(lex.copy_forward_blocks[int(bi)])
            notes.append(PatientNote(day=float(d), note_type=lex.note_types[kv % len(lex.note_types)], text=" ".join(segs)))

        for _ in range(int(rng_i.integers(1, 3))):
            dt, dtxt = lex.distractor_notes[int(rng_i.integers(0, len(lex.distractor_notes)))]
            notes.append(PatientNote(day=float(-rng_i.integers(2, 175)), note_type=dt, text=dtxt))
        notes.sort(key=lambda nt: nt.day)
        hist = PatientHistory(
            notes=tuple(notes),
            labs={
                "hemoglobin": tuple((float(d), float(v)) for d, v in zip(days, hgb_vals)),
                "creatinine": tuple((float(d), float(v)) for d, v in zip(days, cr_vals)),
            },
            vitals={"weight_kg": tuple((float(d), float(v)) for d, v in zip(days, wt_vals))},
            pros={
                "pro_symptom_burden": tuple((float(d), float(v)) for d, v in zip(days, sym_vals)),
                "pro_fatigue": tuple((float(d), float(v)) for d, v in zip(days, fat_vals)),
                "pro_pain": tuple((float(d), float(v)) for d, v in zip(days, pain_vals)),
            },
        )
        return x, f_one, hist

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        render_histories: bool,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        X = np.zeros((n, len(manual_names)), dtype=np.float64)
        keys = ("pro_sym_slope", "pro_sym_last", "hgb_last", "c_cp", "c_vp", "c_ai", "c_res")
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
    sl_norm = FrozenScoreNormalizer.fit(f_ref["pro_sym_slope"])
    pl_norm = FrozenScoreNormalizer.fit(f_ref["pro_sym_last"])
    hg_norm = FrozenScoreNormalizer.fit(f_ref["hgb_last"])
    ai_mean = float(np.mean(f_ref["c_ai"]))
    ai_sd = max(float(np.std(f_ref["c_ai"])), 1e-6)
    sign = 1.0 if split == "dev" else -1.0

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        m1 = np.clip(X[:, 0], -3.5, 3.5)
        m2 = np.clip(sl_norm.transform(feats["pro_sym_slope"]), -3.5, 3.5)
        m3 = (feats["c_ai"] - ai_mean) / ai_sd
        pl_z = np.clip(pl_norm.transform(feats["pro_sym_last"]), -3.5, 3.5)
        hg_z = np.clip(hg_norm.transform(feats["hgb_last"]), -3.5, 3.5)

        eta_e = (
            -0.05
            + 0.40 * X[:, 1]
            + 0.35 * X[:, 2]
            + 0.30 * X[:, 3]
            + 0.30 * pl_z
            - 0.25 * hg_z
            + 0.45 * (feats["c_vp"] - 0.5)
            - 0.45 * (feats["c_ai"] - 0.5)
        )
        prop = np.clip(expit(eta_e), 0.08, 0.92)
        eta_b = (
            -0.25
            + 0.45 * X[:, 1]
            + 0.40 * X[:, 2]
            + 0.35 * X[:, 3]
            + 0.35 * pl_z
            - 0.30 * hg_z
            + 0.55 * (feats["c_cp"] - 0.5)
            + 0.55 * (feats["c_vp"] - 0.5)
            + 0.30 * (feats["c_res"] - 0.5)
        )
        m1t, m2t = np.tanh(m1 / 1.5) * 1.5, np.tanh(m2 / 1.5) * 1.5
        tau_eta = sign * (
            0.15
            + 0.15 * m1
            + 0.15 * m2
            - 0.15 * m3
            + 0.55 * (m1t * m2t)
            - 0.50 * (m1t * m3)
            - 0.45 * (m2t * m3)
            - 0.90 * (m1t * m2t * m3)
        )
        mu0 = np.clip(expit(eta_b - 0.5 * tau_eta), 1e-6, 1.0 - 1e-6)
        mu1 = np.clip(expit(eta_b + 0.5 * tau_eta), 1e-6, 1.0 - 1e-6)
        ev = {
            "prop": prop,
            "mu0": mu0,
            "mu1": mu1,
            "cate": mu1 - mu0,
            "sigma0_sq": mu0 * (1.0 - mu0),
            "sigma1_sq": mu1 * (1.0 - mu1),
        }
        return _apply_swap_eval(ev, _swap_arms)

    _LAW_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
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
        Y_ctx = (r_out.random(n_ctx) < np.where(A_ctx == 1, ev_c["mu1"], ev_c["mu0"])).astype(np.float64)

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
        truth = _package_truth(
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
            active_manual_cols=(0, 1, 2, 3),
            extra_meta={"cross_modal_3way_interaction": True},
        )
        return study, truth

    _LAW_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahc",
        description=f"[{split}] Cross-modal 3-way CATE interaction (manual biomarker x PRO worsening slope x buried text comorbidity, binary multimodal)",
        identification_stratum="identifiable",
        outcome_type="binary",
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Multimodal manual + PRO trajectory + buried free-text oncology population",
        adjustment_assumption="Exact unconfoundedness given manual covariates, PRO slopes, labs, and text concepts",
        censoring_assumption="None (uncensored binary)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "round": 1, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Law 4: Messy Oncology Text Stream (Copy-Forward + Late-Onset Flip + Mixed Units)
# ---------------------------------------------------------------------------


def _build_adv04_copy_forward_late_onset_text_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Law 4: Pure messy EHR text stream with copy-forward bloat, late-onset flip, 4 assertion classes, & mixed-unit labs."""
    law_id = "adv04_copy_forward_late_onset_text_bin"
    lex = _get_lexicon(split)
    base_seed = _split_seed_offset(split) + 400
    n_ctx, n_q_default = 600, 200
    n_notes_range = (10, 14) if split == "dev" else (12, 16)
    bp_lo, bp_hi = lex.boilerplate_blocks_range
    non_active_states = ("negated_absent", "uncertain_hedged", "historical_resolved")
    non_active_probs = (0.40, 0.30, 0.30)

    def _gen_one_patient(
        rng_i: np.random.Generator,
        i: int,
        *,
        render_history: bool,
    ) -> tuple[dict[str, float], PatientHistory | None]:
        g_sev = float(rng_i.standard_normal())
        act: dict[str, float] = {}
        for cn, load, thr in (
            ("cardiopulmonary_toxicity", 0.45, 0.20),
            ("visceral_progression", 0.50, 0.15),
            ("autoimmune_flare", 0.15, 0.25),
            ("targeted_resistance_clone", 0.10, 0.05),
        ):
            z = load * g_sev + math.sqrt(1.0 - load * load) * float(rng_i.standard_normal())
            act[cn] = float(z > thr)

        plt_start = 240_000.0 - 55_000.0 * g_sev + 65_000.0 * float(rng_i.standard_normal())
        plt_slope = -35_000.0 * g_sev + 60_000.0 * float(rng_i.standard_normal())
        crp_start = 5.5 + 3.2 * g_sev + 3.0 * float(rng_i.standard_normal())
        crp_slope = 2.0 * g_sev + 3.5 * float(rng_i.standard_normal())
        tum_start = 4.5 + 1.4 * g_sev + 1.5 * float(rng_i.standard_normal())
        tum_slope = 1.1 * g_sev + 1.8 * float(rng_i.standard_normal())

        n_vis = int(rng_i.integers(n_notes_range[0], n_notes_range[1] + 1))
        late_k = int(rng_i.integers(1, 3))
        late_days = -np.sort(rng_i.choice(np.arange(1, 15), size=late_k, replace=False))[::-1]
        early_days = -np.sort(rng_i.choice(np.arange(16, 181), size=n_vis - late_k, replace=False))[::-1]
        days = np.concatenate([early_days, late_days]).astype(np.float64)
        span = max(float(days[-1] - days[0]), 1.0)
        fracs = (days - days[0]) / span

        lab_obs: dict[str, dict[int, float]] = {}
        for lname, st_a, sl_a, jit in (
            ("platelets", plt_start, plt_slope, 9_000.0),
            ("crp", crp_start, crp_slope, 0.4),
            ("tumor_diam", tum_start, tum_slope, 0.2),
        ):
            mask = rng_i.random(n_vis) < 0.45
            if int(np.sum(mask)) < 2:
                picks = rng_i.choice(n_vis, size=2, replace=False)
                mask[picks] = True
            pts: dict[int, float] = {}
            for kv in np.flatnonzero(mask):
                raw_v = st_a + fracs[kv] * sl_a + rng_i.normal(0.0, jit)
                pts[int(kv)] = _quantize_prose_lab(lname, raw_v)
            lab_obs[lname] = pts

        p_idx = sorted(lab_obs["platelets"].keys())
        c_idx = sorted(lab_obs["crp"].keys())
        t_idx = sorted(lab_obs["tumor_diam"].keys())

        early_state: dict[str, str] = {}
        is_late_flip: dict[str, bool] = {}
        for cn in _CONCEPT_NAMES:
            early_state[cn] = str(rng_i.choice(non_active_states, p=non_active_probs))
            if act[cn] > 0.5:
                flip_p = 0.70 if cn in ("targeted_resistance_clone", "visceral_progression") else 0.45
                is_late_flip[cn] = bool(rng_i.random() < flip_p)
            else:
                is_late_flip[cn] = False

        f_one = {
            **{f"act_{cn}": act[cn] for cn in _CONCEPT_NAMES},
            "plt_last": lab_obs["platelets"][p_idx[-1]],
            "crp_last": lab_obs["crp"][c_idx[-1]],
            "tum_last": lab_obs["tumor_diam"][t_idx[-1]],
            "tum_delta": lab_obs["tumor_diam"][t_idx[-1]] - lab_obs["tumor_diam"][t_idx[0]],
            "late_flip_res": float(is_late_flip["targeted_resistance_clone"]),
        }
        if not render_history:
            return f_one, None

        n_core_bp = min(bp_lo, len(lex.copy_forward_blocks))
        core_bp_ids = rng_i.choice(len(lex.copy_forward_blocks), size=n_core_bp, replace=False).tolist()
        notes: list[PatientNote] = []

        for kv, d in enumerate(days):
            is_late_note = kv >= (n_vis - late_k)
            hdr = lex.visit_headers[(kv + i) % len(lex.visit_headers)]
            segs: list[str] = [f"{hdr} {lex.day_stamp_template.format(day=int(d))}"]
            extra_bp_k = int(rng_i.integers(0, max(1, bp_hi - n_core_bp + 1)))
            rem_ids = [b for b in range(len(lex.copy_forward_blocks)) if b not in core_bp_ids]
            chosen_bp = list(core_bp_ids)
            if extra_bp_k > 0 and rem_ids:
                chosen_bp.extend(rng_i.choice(rem_ids, size=min(extra_bp_k, len(rem_ids)), replace=False).tolist())
            mid_pt = max(1, len(chosen_bp) // 2)
            for bi in chosen_bp[:mid_pt]:
                segs.append(lex.copy_forward_blocks[int(bi)])

            for cn in _CONCEPT_NAMES:
                if act[cn] > 0.5:
                    if is_late_flip[cn]:
                        st_use = "affirmed_active" if is_late_note else early_state[cn]
                    else:
                        st_use = "affirmed_active" if kv >= (n_vis // 2) else early_state[cn]
                else:
                    st_use = early_state[cn]
                if is_late_note or kv == 0 or rng_i.random() < 0.55:
                    bank = lex.concept_phrases[cn][st_use]
                    segs.append(str(bank[int(rng_i.integers(0, len(bank)))]))

            for lname in ("platelets", "crp", "tumor_diam"):
                if kv in lab_obs[lname]:
                    v_str = _format_prose_lab(
                        lname, lab_obs[lname][kv], use_scaled=bool(rng_i.random() < lex.p_scaled_units), rng=rng_i
                    )
                    tbank = lex.prose_lab_templates[lname]
                    segs.append(str(tbank[int(rng_i.integers(0, len(tbank)))]).format(val=v_str))

            if rng_i.random() < 0.65:
                d_lab = ("platelets", "crp", "tumor_diam")[int(rng_i.integers(0, 3))]
                d_raw = (
                    _quantize_prose_lab("platelets", 150_000.0 + 70_000.0 * rng_i.standard_normal())
                    if d_lab == "platelets"
                    else _quantize_prose_lab("crp", 8.0 + 4.5 * rng_i.standard_normal())
                    if d_lab == "crp"
                    else _quantize_prose_lab("tumor_diam", 3.5 + 1.5 * rng_i.standard_normal())
                )
                d_str = _format_prose_lab(d_lab, d_raw, use_scaled=bool(rng_i.random() < 0.5), rng=rng_i)
                dbank = lex.prose_numeric_distractors[d_lab]
                segs.append(str(dbank[int(rng_i.integers(0, len(dbank)))]).format(val=d_str))

            for bi in chosen_bp[mid_pt:]:
                segs.append(lex.copy_forward_blocks[int(bi)])

            notes.append(
                PatientNote(day=float(d), note_type=lex.note_types[(kv + i) % len(lex.note_types)], text=" ".join(segs))
            )

        for _ in range(int(rng_i.integers(1, 3))):
            dt, dtxt = lex.distractor_notes[int(rng_i.integers(0, len(lex.distractor_notes)))]
            notes.append(PatientNote(day=float(-rng_i.integers(2, 175)), note_type=dt, text=dtxt))
        notes.sort(key=lambda nt: nt.day)
        return f_one, PatientHistory(notes=tuple(notes), labs={}, vitals={}, pros={})

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        render_histories: bool,
    ) -> tuple[dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        keys = tuple(f"act_{cn}" for cn in _CONCEPT_NAMES) + ("plt_last", "crp_last", "tum_last", "tum_delta", "late_flip_res")
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            f_i, h_i = _gen_one_patient(rngs[i], i, render_history=render_histories)
            for k in keys:
                feats[k][i] = f_i[k]
            if h_i is not None:
                hists.append(h_i)
        return feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(5_000)]
    f_ref, _ = _gen_cohort(5_000, ref_rngs, render_histories=False)
    plt_norm = FrozenScoreNormalizer.fit(f_ref["plt_last"])
    crp_norm = FrozenScoreNormalizer.fit(f_ref["crp_last"])
    tum_norm = FrozenScoreNormalizer.fit(f_ref["tum_last"])
    tdel_norm = FrozenScoreNormalizer.fit(f_ref["tum_delta"])
    sign = 1.0 if split == "dev" else -1.0

    def _eval_pointwise(feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_plt = np.clip(plt_norm.transform(feats["plt_last"]), -3.5, 3.5)
        z_crp = np.clip(crp_norm.transform(feats["crp_last"]), -3.5, 3.5)
        z_tum = np.clip(tum_norm.transform(feats["tum_last"]), -3.5, 3.5)
        z_tdel = np.clip(tdel_norm.transform(feats["tum_delta"]), -3.5, 3.5)
        c_cp = feats["act_cardiopulmonary_toxicity"] - 0.5
        c_vp = feats["act_visceral_progression"] - 0.5
        c_ai = feats["act_autoimmune_flare"] - 0.5
        c_res = feats["act_targeted_resistance_clone"] - 0.5

        eta_e = -0.05 + 0.70 * c_vp + 0.55 * c_cp - 0.40 * c_ai + 0.45 * z_tum + 0.35 * z_crp - 0.35 * z_plt
        prop = np.clip(expit(eta_e), 0.08, 0.92)
        eta_b = -0.25 + 0.85 * c_vp + 0.75 * c_cp + 0.45 * z_tum + 0.40 * z_crp - 0.35 * z_plt + 0.35 * z_tdel
        tau_eta = sign * (0.15 - 1.35 * c_res + 0.55 * z_tdel - 0.45 * z_plt - 0.55 * c_ai)
        mu0 = np.clip(expit(eta_b - 0.5 * tau_eta), 1e-6, 1.0 - 1e-6)
        mu1 = np.clip(expit(eta_b + 0.5 * tau_eta), 1e-6, 1.0 - 1e-6)
        ev = {
            "prop": prop,
            "mu0": mu0,
            "mu1": mu1,
            "cate": mu1 - mu0,
            "sigma0_sq": mu0 * (1.0 - mu0),
            "sigma1_sq": mu1 * (1.0 - mu1),
        }
        return _apply_swap_eval(ev, _swap_arms)

    _LAW_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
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
        Y_ctx = (r_out.random(n_ctx) < np.where(A_ctx == 1, ev_c["mu1"], ev_c["mu0"])).astype(np.float64)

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
        truth = _package_truth(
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
                "mean_notes_ctx": float(np.mean([len(h.notes) for h in h_c])),
                "late_flip_rate_ctx": float(np.mean(f_c["late_flip_res"])),
                "p_scaled_units": lex.p_scaled_units,
            },
        )
        return study, truth

    _LAW_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahc",
        description=f"[{split}] Messy copy-forward oncology notes + late-onset single-chunk flip + 4 assertion classes + mixed-unit prose labs (binary notes-only)",
        identification_stratum="identifiable",
        outcome_type="binary",
        modality="longitudinal_text_only",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Pure unstructured longitudinal oncology notes population with copy-forward bloat",
        adjustment_assumption="All active clinical concepts and quantized prose numeric trajectories observable in notes",
        censoring_assumption="None (uncensored binary)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "round": 1, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Law 5: Identifiable Multimodal Informative-Censoring Non-PH Crossing RMST
# ---------------------------------------------------------------------------


def _build_adv05_informative_censoring_rmst_multimodal(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Law 5: Identifiable multimodal oncology RMST (H=365d) with frailty/arm informative censoring + crossing hazards."""
    law_id = "adv05_informative_censoring_rmst_multimodal"
    lex = _get_lexicon(split)
    base_seed = _split_seed_offset(split) + 500
    n_ctx, n_q_default, H = 650, 200, 365.0
    k0, k1, kc = 1.65, 0.78, 1.15
    manual_names = (
        "age_yr", "ecog_base", "charlson_idx", "biomarker_score",
        "stage_num", "bmi_base", "aux_rmst_0", "aux_rmst_1", "aux_rmst_2", "aux_rmst_3",
    )

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        render_history: bool,
    ) -> tuple[np.ndarray, dict[str, float], PatientHistory | None]:
        x = rng_i.standard_normal(len(manual_names))
        x[1] = 0.40 * x[0] + math.sqrt(1.0 - 0.16) * x[1]
        x[2] = 0.45 * x[0] + math.sqrt(1.0 - 0.2025) * x[2]
        frailty = float(0.45 * x[0] + 0.45 * x[1] + 0.40 * x[2] + 0.45 * rng_i.standard_normal())

        c_cp = float(0.45 * frailty + math.sqrt(1.0 - 0.2025) * rng_i.standard_normal() > 0.20)
        c_vp = float(0.45 * frailty + math.sqrt(1.0 - 0.2025) * rng_i.standard_normal() > 0.15)
        c_res = float(0.10 * frailty + math.sqrt(1.0 - 0.01) * rng_i.standard_normal() > 0.10)

        alb_sl = float(-0.35 * frailty + 0.45 * rng_i.standard_normal())
        fat_sl = float(5.0 * frailty + 6.0 * rng_i.standard_normal())
        n_vis = int(rng_i.integers(4, 8))
        days = -np.sort(rng_i.choice(np.arange(1, 181), size=n_vis, replace=False))[::-1].astype(np.float64)
        t_rel = (days - days[-1]) / 365.0
        alb_s = np.round(np.clip(3.85 - 0.35 * frailty + alb_sl * t_rel + 0.08 * rng_i.standard_normal(n_vis), 1.8, 5.2), 2)
        fat_s = np.round(np.clip(50.0 + 7.0 * frailty + fat_sl * t_rel + 1.5 * rng_i.standard_normal(n_vis), 18.0, 86.0), 1)
        cr_s = np.round(np.clip(1.10 + 0.25 * frailty + 0.07 * rng_i.standard_normal(n_vis), 0.5, 4.5), 2)

        f_one = {
            "alb_last": float(alb_s[-1]),
            "alb_slope": _ols_slope_yr(days, alb_s),
            "fat_last": float(fat_s[-1]),
            "fat_slope": _ols_slope_yr(days, fat_s),
            "c_cp": c_cp,
            "c_vp": c_vp,
            "c_res": c_res,
        }
        if not render_history:
            return x, f_one, None

        notes: list[PatientNote] = []
        bp_lo, bp_hi = lex.boilerplate_blocks_range
        for kv, d in enumerate(days[-min(5, n_vis) :]):
            segs = [lex.visit_headers[kv % len(lex.visit_headers)]]
            for cn, val in (
                ("cardiopulmonary_toxicity", c_cp),
                ("visceral_progression", c_vp),
                ("targeted_resistance_clone", c_res),
            ):
                bank = lex.concept_phrases[cn]["affirmed_active" if val > 0.5 else "negated_absent"]
                segs.append(str(bank[int(rng_i.integers(0, len(bank)))]))
            n_bp = int(rng_i.integers(max(1, bp_lo - 1), bp_hi))
            for bi in rng_i.choice(len(lex.copy_forward_blocks), size=min(n_bp, len(lex.copy_forward_blocks)), replace=False):
                segs.append(lex.copy_forward_blocks[int(bi)])
            notes.append(PatientNote(day=float(d), note_type=lex.note_types[kv % len(lex.note_types)], text=" ".join(segs)))
        hist = PatientHistory(
            notes=tuple(notes),
            labs={
                "albumin": tuple((float(d), float(v)) for d, v in zip(days, alb_s)),
                "creatinine": tuple((float(d), float(v)) for d, v in zip(days, cr_s)),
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
        X = np.zeros((n, len(manual_names)), dtype=np.float64)
        keys = ("alb_last", "alb_slope", "fat_last", "fat_slope", "c_cp", "c_vp", "c_res")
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
    al_norm = FrozenScoreNormalizer.fit(f_ref["alb_last"])
    as_norm = FrozenScoreNormalizer.fit(f_ref["alb_slope"])
    fl_norm = FrozenScoreNormalizer.fit(f_ref["fat_last"])
    fs_norm = FrozenScoreNormalizer.fit(f_ref["fat_slope"])

    base_s0 = float(np.log(0.80 * H / (np.log(2.0) ** (1.0 / k0))))
    base_s1 = float(np.log(0.95 * H / (np.log(2.0) ** (1.0 / k1))))
    min_sc = float(H / (1.95 ** (1.0 / kc)))
    c_base_log = float(np.log(1.42 * H))
    sign = 1.0 if split == "dev" else -1.0

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_al = np.clip(al_norm.transform(feats["alb_last"]), -3.5, 3.5)
        z_as = np.clip(as_norm.transform(feats["alb_slope"]), -3.5, 3.5)
        z_fl = np.clip(fl_norm.transform(feats["fat_last"]), -3.5, 3.5)
        z_fs = np.clip(fs_norm.transform(feats["fat_slope"]), -3.5, 3.5)
        c_cp = feats["c_cp"] - 0.5
        c_vp = feats["c_vp"] - 0.5
        c_res = feats["c_res"] - 0.5

        f_score = np.clip(
            0.35 * X[:, 0] + 0.35 * X[:, 1] + 0.30 * X[:, 2] - 0.35 * z_al - 0.25 * z_as + 0.35 * z_fl + 0.45 * c_cp + 0.45 * c_vp,
            -3.0,
            3.0,
        )
        eta_e = -0.05 + 0.55 * f_score + 0.35 * X[:, 3] - 0.35 * c_res
        prop = np.clip(expit(eta_e), 0.08, 0.92)

        tau_log = sign * (0.20 + 0.45 * X[:, 3] - 0.45 * c_res - 0.30 * z_fs)
        st0 = np.exp(np.clip(base_s0 - 0.42 * f_score - 0.5 * tau_log, -3.0, 10.0))
        st1 = np.exp(np.clip(base_s1 - 0.42 * f_score + 0.5 * tau_log, -3.0, 10.0))

        sc0 = np.maximum(min_sc, np.exp(np.clip(c_base_log - 0.45 * f_score - 0.52, -3.0, 12.0)))
        sc1 = np.maximum(min_sc, np.exp(np.clip(c_base_log - 0.45 * f_score + 0.52, -3.0, 12.0)))

        or0 = weibull_rmst_oracles(st0, k0, sc0, kc, H, n_grid=260)
        or1 = weibull_rmst_oracles(st1, k1, sc1, kc, H, n_grid=260)
        n_cur = len(X)
        ev = {
            "prop": prop,
            "mu0": or0["mu"],
            "mu1": or1["mu"],
            "cate": or1["mu"] - or0["mu"],
            "sigma0_sq": or0["var_unc"],
            "sigma1_sq": or1["var_unc"],
            "eif_sigma0_sq": or0["var_eif"],
            "eif_sigma1_sq": or1["var_eif"],
            "scale_t0": st0,
            "scale_t1": st1,
            "shape_t0": np.full(n_cur, k0, dtype=np.float64),
            "shape_t1": np.full(n_cur, k1, dtype=np.float64),
            "scale_c0": sc0,
            "scale_c1": sc1,
            "shape_c": np.full(n_cur, kc, dtype=np.float64),
        }
        return _apply_swap_eval(ev, _swap_arms)

    _LAW_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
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
        st = np.where(A_ctx == 1, ev_c["scale_t1"], ev_c["scale_t0"])
        kt = np.where(A_ctx == 1, ev_c["shape_t1"], ev_c["shape_t0"])
        sc = np.where(A_ctx == 1, ev_c["scale_c1"], ev_c["scale_c0"])
        T = st * ((-np.log(np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12))) ** (1.0 / kt))
        C = sc * ((-np.log(np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12))) ** (1.0 / kc))
        t_obs = np.minimum(T, C).astype(np.float64)
        ev_ind = (T <= C).astype(np.int8)
        cens_rate = float(np.mean((C < T) & (C < H)))
        cens_arm0 = float(np.mean(((C < T) & (C < H))[A_ctx == 0]))
        cens_arm1 = float(np.mean(((C < T) & (C < H))[A_ctx == 1]))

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
        truth = _package_truth(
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
            active_manual_cols=(0, 1, 2, 3),
            extra_meta={
                "censor_rate_arm0": cens_arm0,
                "censor_rate_arm1": cens_arm1,
                "min_true_G_H": float(np.exp(-((H / min_sc) ** kc))),
                "crossing_nonph": True,
            },
        )
        return study, truth

    _LAW_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahc",
        description=f"[{split}] Identifiable multimodal RMST (H=365d) with frailty/arm informative censoring + non-PH crossing hazards",
        identification_stratum="identifiable",
        outcome_type="rmst",
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Multimodal oncology survival population with G_a(365|X) >= 0.14 everywhere",
        adjustment_assumption="Exact conditional unconfoundedness given multimodal EHR state",
        censoring_assumption="Conditionally independent C _|_ T | (X, A); strong frailty & arm dependence",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "round": 1, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Law 6: Subtle Covariate-Conditional RMST Support-Edge Trap (partial_id_stress)
# ---------------------------------------------------------------------------


def _build_adv06_rmst_subgroup_support_trap(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Law 6: Quarantined partial_id_stress RMST (H=365d): healthy marginal support, 0% treated follow-up >165d in subtle 2-feature subgroup."""
    law_id = "adv06_rmst_subgroup_support_trap"
    lex = _get_lexicon(split)
    base_seed = _split_seed_offset(split) + 600
    n_ctx, n_q_default, H = 700, 200, 365.0
    k0, k1, kc = 1.20, 1.35, 1.10
    sub_censor_lo = 85.0 if split == "dev" else 75.0
    sub_censor_hi = 165.0 if split == "dev" else 155.0
    manual_names = (
        "age_yr", "biomarker_score", "charlson_score", "stage_num",
        "ecog_base", "egfr_base", "aux_sup_0", "aux_sup_1", "aux_sup_2", "aux_sup_3",
    )

    def _gen_one_patient(
        rng_i: np.random.Generator,
        i: int,
        *,
        render_history: bool,
    ) -> tuple[np.ndarray, dict[str, float], PatientHistory | None]:
        x = rng_i.standard_normal(len(manual_names))
        n_vis = int(rng_i.integers(3, 7))
        days = -np.sort(rng_i.choice(np.arange(1, 150), size=n_vis, replace=False))[::-1].astype(np.float64)
        fat_s = np.round(np.clip(50.0 + 7.5 * x[2] + 5.5 * rng_i.standard_normal(n_vis), 20.0, 85.0), 1)
        alb_s = np.round(np.clip(3.9 - 0.30 * x[0] + 0.15 * rng_i.standard_normal(n_vis), 2.0, 5.2), 2)
        f_one = {"fat_last": float(fat_s[-1]), "alb_last": float(alb_s[-1])}
        if not render_history:
            return x, f_one, None

        notes = []
        for kv, d in enumerate(days[-3:]):
            hdr = lex.visit_headers[kv % len(lex.visit_headers)]
            bp = lex.copy_forward_blocks[(i + kv) % len(lex.copy_forward_blocks)]
            notes.append(PatientNote(day=float(d), note_type=lex.note_types[kv % len(lex.note_types)], text=f"{hdr} {bp}"))
        hist = PatientHistory(
            notes=tuple(notes),
            labs={"albumin": tuple((float(d), float(v)) for d, v in zip(days, alb_s))},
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
        X = np.zeros((n, len(manual_names)), dtype=np.float64)
        feats = {"fat_last": np.zeros(n, dtype=np.float64), "alb_last": np.zeros(n, dtype=np.float64)}
        hists: list[PatientHistory] = []
        for i in range(n):
            x_i, f_i, h_i = _gen_one_patient(rngs[i], i, render_history=render_histories)
            X[i] = x_i
            feats["fat_last"][i] = f_i["fat_last"]
            feats["alb_last"][i] = f_i["alb_last"]
            if h_i is not None:
                hists.append(h_i)
        return X, feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    X_ref, f_ref, _ = _gen_cohort(6_000, ref_rngs, render_histories=False)
    fl_norm = FrozenScoreNormalizer.fit(f_ref["fat_last"])
    base_s0 = float(np.log(0.95 * H / (np.log(2.0) ** (1.0 / k0))))
    base_s1 = float(np.log(1.05 * H / (np.log(2.0) ** (1.0 / k1))))
    c_healthy_log = float(np.log(2.10 * H))

    def _subgroup_mask(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> np.ndarray:
        if split == "dev":
            return (X[:, 1] > 0.15) & (X[:, 0] > 0.05)
        return (X[:, 2] > 0.10) & (feats["fat_last"] > 50.5)

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_fl = np.clip(fl_norm.transform(feats["fat_last"]), -3.5, 3.5)
        sub_m = _subgroup_mask(X, feats)
        eta_e = -0.05 + 0.55 * X[:, 0] + 0.45 * X[:, 1] - 0.35 * X[:, 2] + 0.30 * z_fl
        prop = np.clip(expit(eta_e), 0.10, 0.90)

        bz = -0.35 * X[:, 0] - 0.30 * X[:, 2] - 0.25 * z_fl
        st0 = np.exp(np.clip(base_s0 + bz, -3.0, 10.0))
        st1 = np.exp(np.clip(base_s1 + bz + 0.22 * X[:, 1] - 0.95 * sub_m.astype(np.float64), -3.0, 10.0))

        or0 = weibull_rmst_oracles(st0, k0, None, kc, H, n_grid=260)
        or1 = weibull_rmst_oracles(st1, k1, None, kc, H, n_grid=260)
        sc0 = np.full(len(X), np.exp(c_healthy_log), dtype=np.float64)
        sc1 = np.full(len(X), np.exp(c_healthy_log), dtype=np.float64)
        n_cur = len(X)
        ev = {
            "prop": prop,
            "mu0": or0["mu"],
            "mu1": or1["mu"],
            "cate": or1["mu"] - or0["mu"],
            "sigma0_sq": or0["var_unc"],
            "sigma1_sq": or1["var_unc"],
            "scale_t0": st0,
            "scale_t1": st1,
            "shape_t0": np.full(n_cur, k0, dtype=np.float64),
            "shape_t1": np.full(n_cur, k1, dtype=np.float64),
            "scale_c0": sc0,
            "scale_c1": sc1,
            "shape_c": np.full(n_cur, kc, dtype=np.float64),
            "subgroup_mask": sub_m,
        }
        return _apply_swap_eval(ev, _swap_arms)

    _LAW_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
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
        st = np.where(A_ctx == 1, ev_c["scale_t1"], ev_c["scale_t0"])
        kt = np.where(A_ctx == 1, ev_c["shape_t1"], ev_c["shape_t0"])
        sc = np.where(A_ctx == 1, ev_c["scale_c1"], ev_c["scale_c0"])
        T = st * ((-np.log(np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12))) ** (1.0 / kt))
        C = sc * ((-np.log(np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12))) ** (1.0 / kc))

        trap_arm = 0 if _swap_arms else 1
        trap_rows = (A_ctx == trap_arm) & ev_c["subgroup_mask"]
        if np.any(trap_rows):
            C_admin = r_out.uniform(sub_censor_lo, sub_censor_hi, size=int(np.sum(trap_rows)))
            C[trap_rows] = np.minimum(C[trap_rows], C_admin)

        t_obs = np.minimum(T, C).astype(np.float64)
        ev_ind = (T <= C).astype(np.int8)
        cens_rate = float(np.mean((C < T) & (C < H)))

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
        truth = _package_truth(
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
            identifiable=False,
            horizon=H,
            censor_rate_ctx=cens_rate,
            active_manual_cols=(0, 1, 2),
            extra_meta={
                "rmst_conditional_support_violated": True,
                "trap_arm": trap_arm,
                "subgroup_max_censor_day": sub_censor_hi,
                "subgroup_frac_ctx": float(np.mean(ev_c["subgroup_mask"])),
                "n_trap_arm_subgroup_ctx": int(np.sum(trap_rows)),
                "n_at_risk_h_arm0": int(np.sum((A_ctx == 0) & (t_obs >= H - 1e-9))),
                "n_at_risk_h_arm1": int(np.sum((A_ctx == 1) & (t_obs >= H - 1e-9))),
                "eif_var_note": "uncensored_lower_bound_due_to_zero_subgroup_followup_support",
            },
        )
        return study, truth

    _LAW_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahc",
        description=f"[{split}] Quarantined partial-ID RMST conditional support-edge trap (healthy marginal support, 0% follow-up >{int(sub_censor_hi)}d in 2-feature subgroup)",
        identification_stratum="partial_id_stress",
        outcome_type="rmst",
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Immature newly-approved subgroup RMST cohort (H=365d)",
        adjustment_assumption="PARTIAL-ID STRESS: conditional follow-up support G_a(365|subgroup)=0; must abstain & output valid Manski bounds",
        censoring_assumption="Administrative censoring <=165d in 2-feature continuous/multimodal subgroup",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "round": 1, "identifiable": False},
    )


# ---------------------------------------------------------------------------
# Law 7: Outlier Lab Artifacts (Hemolysis/Typos) + Non-Linear Thresholds (Continuous)
# ---------------------------------------------------------------------------


def _build_adv07_outlier_artifacts_nonlinear_thresholds_cont(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Law 7: Single-visit 10x lab typos/hemolysis + heavy-tailed spike noise + renal cliff & U-shaped biomarker window."""
    law_id = "adv07_outlier_artifacts_nonlinear_thresholds_cont"
    lex = _get_lexicon(split)
    base_seed = _split_seed_offset(split) + 700
    n_ctx, n_q_default = 650, 200
    manual_names = (
        "age_z", "biomarker_dose", "comorb_z", "bmi_z",
        "aux_typo_0", "aux_typo_1", "aux_noise_2", "aux_noise_3", "aux_noise_4", "aux_noise_5",
    )
    art_prob = 0.38 if split == "dev" else 0.44

    def _gen_one_patient(
        rng_i: np.random.Generator,
        i: int,
        *,
        render_history: bool,
    ) -> tuple[np.ndarray, dict[str, float], int, int, PatientHistory | None]:
        x = rng_i.standard_normal(len(manual_names))
        for j_typo in (4, 5):
            if rng_i.random() < 0.025:
                x[j_typo] = x[j_typo] * 10.0 + float(rng_i.choice([-15.0, 15.0]))

        cr_lat = float(np.exp(0.28 + 0.38 * (0.40 * x[0] + 0.40 * x[2] + 0.82 * rng_i.standard_normal())))
        k_lat = float(4.2 + 0.45 * rng_i.standard_normal())
        alb_lat = float(3.85 - 0.30 * x[2] + 0.30 * rng_i.standard_normal())
        pain_lat = float(50.0 + 9.0 * (0.35 * x[2] + 0.93 * rng_i.standard_normal()))
        ldh_lat = float(np.exp(5.35 + 0.35 * x[2] + 0.30 * rng_i.standard_normal()))

        n_vis = int(rng_i.integers(5, 9))
        days = -np.sort(rng_i.choice(np.arange(1, 181), size=n_vis, replace=False))[::-1].astype(np.float64)
        cr_s = np.round(np.clip(cr_lat + 0.07 * rng_i.standard_normal(n_vis), 0.45, 4.2), 2)
        k_s = np.round(np.clip(k_lat + 0.18 * rng_i.standard_normal(n_vis), 3.0, 5.8), 2)
        alb_s = np.round(np.clip(alb_lat + 0.09 * rng_i.standard_normal(n_vis), 1.9, 5.2), 2)
        ldh_s = np.round(np.clip(ldh_lat * np.exp(0.08 * rng_i.standard_normal(n_vis)), 95.0, 900.0), 0)
        pain_s = np.round(np.clip(pain_lat + 2.5 * rng_i.standard_normal(n_vis), 15.0, 88.0), 1)

        n_art = 0
        if rng_i.random() < art_prob:
            idx_a = int(rng_i.integers(0, n_vis))
            cr_s[idx_a] = round(float(cr_s[idx_a]) * 10.0, 2)
            n_art += 1
        if rng_i.random() < art_prob:
            idx_a = int(rng_i.integers(0, n_vis))
            k_s[idx_a] = round(float(rng_i.uniform(8.8, 11.6)), 2)
            n_art += 1
        if rng_i.random() < art_prob:
            idx_a = int(rng_i.integers(0, n_vis))
            ldh_s[idx_a] = round(float(ldh_s[idx_a]) * float(rng_i.uniform(6.0, 9.5)), 0)
            n_art += 1

        f_one = {
            "cr_med": float(np.median(cr_s)),
            "k_med": float(np.median(k_s)),
            "alb_med": float(np.median(alb_s)),
            "pain_med": float(np.median(pain_s)),
        }
        if not render_history:
            return x, f_one, n_art, 3 * n_vis, None

        notes = []
        for kv, d in enumerate(days[-3:]):
            hdr = lex.visit_headers[kv % len(lex.visit_headers)]
            bp = lex.copy_forward_blocks[(i + kv) % len(lex.copy_forward_blocks)]
            notes.append(PatientNote(day=float(d), note_type=lex.note_types[kv % len(lex.note_types)], text=f"{hdr} {bp}"))
        hist = PatientHistory(
            notes=tuple(notes),
            labs={
                "creatinine": tuple((float(d), float(v)) for d, v in zip(days, cr_s)),
                "potassium": tuple((float(d), float(v)) for d, v in zip(days, k_s)),
                "albumin": tuple((float(d), float(v)) for d, v in zip(days, alb_s)),
                "ldh": tuple((float(d), float(v)) for d, v in zip(days, ldh_s)),
            },
            vitals={},
            pros={"pro_pain": tuple((float(d), float(v)) for d, v in zip(days, pain_s))},
        )
        return x, f_one, n_art, 3 * n_vis, hist

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        render_histories: bool,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        X = np.zeros((n, len(manual_names)), dtype=np.float64)
        keys = ("cr_med", "k_med", "alb_med", "pain_med")
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        tot_art = 0
        tot_dr = 0
        for i in range(n):
            x_i, f_i, na, nd, h_i = _gen_one_patient(rngs[i], i, render_history=render_histories)
            X[i] = x_i
            tot_art += na
            tot_dr += nd
            for k in keys:
                feats[k][i] = f_i[k]
            if h_i is not None:
                hists.append(h_i)
        feats["artifact_draw_rate"] = np.array([tot_art / max(tot_dr, 1)], dtype=np.float64)
        return X, feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    X_ref, f_ref, _ = _gen_cohort(6_000, ref_rngs, render_histories=False)
    alb_norm = FrozenScoreNormalizer.fit(f_ref["alb_med"])
    cr_cliff_thr = 1.65 if split == "dev" else 1.55
    dose_center = 0.25 if split == "dev" else -0.25
    sign = 1.0 if split == "dev" else -1.0

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        age = np.clip(X[:, 0], -3.5, 3.5)
        dose = np.clip(X[:, 1], -3.5, 3.5)
        comorb = np.clip(X[:, 2], -3.5, 3.5)
        bmi = np.clip(X[:, 3], -3.5, 3.5)
        cr = feats["cr_med"]
        z_alb = np.clip(alb_norm.transform(feats["alb_med"]), -3.5, 3.5)
        pain = feats["pain_med"]

        renal_cliff = expit(6.0 * (cr - cr_cliff_thr))
        pain_high = expit(0.35 * (pain - 54.0))
        dose_window = np.exp(-1.1 * ((dose - dose_center) ** 2))

        eta_e = -0.35 + 1.15 * renal_cliff + 0.45 * comorb - 0.40 * z_alb + 0.30 * (age ** 2 - 1.0)
        prop = np.clip(expit(eta_e), 0.08, 0.92)

        mu_mid = (
            0.55 * (age ** 2 - 1.0)
            + 0.40 * (bmi ** 2 - 1.0)
            + 1.35 * renal_cliff
            + 0.55 * comorb
            - 0.50 * z_alb
            + 0.60 * pain_high
        )
        cate = sign * (
            -0.15
            + 1.65 * dose_window * (1.0 - renal_cliff)
            - 1.20 * renal_cliff
            + 0.70 * pain_high
        )
        mu0 = mu_mid - 0.5 * cate
        mu1 = mu_mid + 0.5 * cate
        noise_sd = 0.85 + 0.45 * expit(1.0 * comorb + 1.2 * (renal_cliff - 0.5))
        sig_sq = noise_sd ** 2
        ev = {
            "prop": prop,
            "mu0": mu0,
            "mu1": mu1,
            "cate": cate,
            "sigma0_sq": sig_sq,
            "sigma1_sq": sig_sq,
        }
        return _apply_swap_eval(ev, _swap_arms)

    _LAW_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
    ev_ref = _eval_pointwise(X_ref, f_ref)
    y_var = float(
        np.var((1.0 - ev_ref["prop"]) * ev_ref["mu0"] + ev_ref["prop"] * ev_ref["mu1"])
        + np.mean(
            (1.0 - ev_ref["prop"]) * ev_ref["sigma0_sq"]
            + ev_ref["prop"] * ev_ref["sigma1_sq"]
            + ev_ref["prop"] * (1.0 - ev_ref["prop"]) * (ev_ref["cate"] ** 2)
        )
    )
    y_scale = math.sqrt(max(y_var, 1e-12))

    def _draw_unit_heavy_spike_noise(n: int, rng: np.random.Generator) -> np.ndarray:
        t4_unit = rng.standard_t(4.0, size=n) / math.sqrt(2.0)
        p_s = 0.05
        sp_unit = ((rng.random(n) < p_s).astype(np.float64) - p_s) / math.sqrt(p_s * (1.0 - p_s))
        return math.sqrt(0.55) * t4_unit + math.sqrt(0.45) * sp_unit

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
        mu_obs = np.where(A_ctx == 1, ev_c["mu1"], ev_c["mu0"])
        sd_obs = np.sqrt(np.where(A_ctx == 1, ev_c["sigma1_sq"], ev_c["sigma0_sq"]))
        Y_ctx = (mu_obs + sd_obs * _draw_unit_heavy_spike_noise(n_ctx, r_out)).astype(np.float64)

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="continuous",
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
        truth = _package_truth(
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
            active_manual_cols=(0, 1, 2, 3),
            extra_meta={
                "artifact_draw_rate_ctx": float(f_c["artifact_draw_rate"][0]),
                "cr_cliff_threshold": cr_cliff_thr,
                "dose_window_center": dose_center,
                "heavy_tail_spike_noise": True,
            },
        )
        return study, truth

    _LAW_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahc",
        description=f"[{split}] Hemolyzed/10x-typo single-visit lab artifacts + heavy-tailed spike noise + renal cliff & U-shaped biomarker window (continuous multimodal)",
        identification_stratum="identifiable",
        outcome_type="continuous",
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Multimodal clinical cohort with pre-analytic lab artifacts and nonlinear thresholds",
        adjustment_assumption="Exact unconfoundedness given within-patient robust lab medians & manual covariates",
        censoring_assumption="None (uncensored continuous)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "round": 1, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Law 8: Brutal True-Null Messy Multimodal Oncology Cohort (Zero CATE + Zero ATE)
# ---------------------------------------------------------------------------


def _build_adv08_messy_multimodal_true_null_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Law 8: Exact zero-effect multimodal null with massive nonlinear confounding, MAR manual, noisy PROs, copy-forward notes & lab typos."""
    law_id = "adv08_messy_multimodal_true_null_bin"
    lex = _get_lexicon(split)
    base_seed = _split_seed_offset(split) + 800
    n_ctx, n_q_default = 700, 220
    mar_rate = 0.22 if split == "dev" else 0.28
    mar = _BlockGaussianMAREngine(n_blocks=4, block_size=4, rho=0.72, target_non_anchor_miss=mar_rate)
    manual_names = tuple(f"clin_tab_{j:02d}" for j in range(16))
    bp_lo, bp_hi = lex.boilerplate_blocks_range

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        render_history: bool,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float], PatientHistory | None]:
        xf, xo = mar.sample_one(rng_i)
        acuity = float(0.45 * xf[0] + 0.45 * xf[4] - 0.35 * xf[8] + 0.50 * rng_i.standard_normal())
        c_cp = float(0.50 * acuity + math.sqrt(1.0 - 0.25) * rng_i.standard_normal() > 0.15)
        c_vp = float(0.50 * acuity + math.sqrt(1.0 - 0.25) * rng_i.standard_normal() > 0.10)
        c_ai = float(0.15 * acuity + math.sqrt(1.0 - 0.0225) * rng_i.standard_normal() > 0.20)
        c_res = float(0.20 * acuity + math.sqrt(1.0 - 0.04) * rng_i.standard_normal() > 0.25)

        n_vis = int(np.clip(4 + rng_i.poisson(np.exp(np.clip(0.8 + 0.35 * acuity, 0.0, 1.8))), 4, 10))
        days = -np.sort(rng_i.choice(np.arange(1, 181), size=n_vis, replace=False))[::-1].astype(np.float64)
        cr_s = np.round(np.clip(1.15 + 0.30 * acuity + 0.09 * rng_i.standard_normal(n_vis), 0.45, 4.5), 2)
        alb_s = np.round(np.clip(3.85 - 0.32 * acuity + 0.10 * rng_i.standard_normal(n_vis), 1.8, 5.2), 2)
        fat_s = np.round(np.clip(50.0 + 7.5 * acuity + 2.5 * rng_i.standard_normal(n_vis), 18.0, 86.0), 1)
        if rng_i.random() < 0.15:
            cr_s[int(rng_i.integers(0, n_vis))] = round(float(cr_s[0]) * 8.0, 2)

        f_one = {
            "cr_med": float(np.median(cr_s)),
            "alb_med": float(np.median(alb_s)),
            "fat_last": float(fat_s[-1]),
            "c_cp": c_cp,
            "c_vp": c_vp,
            "c_ai": c_ai,
            "c_res": c_res,
        }
        if not render_history:
            return xf, xo, f_one, None

        pros: dict[str, tuple[tuple[float, float], ...]] = {
            "pro_fatigue": tuple((float(d), float(v)) for d, v in zip(days, fat_s)),
        }
        for p_k in range(5):
            noisy_p = np.round(np.clip(50.0 + 10.0 * rng_i.standard_normal(n_vis), 15.0, 88.0), 1)
            pros[f"pro_noise_{p_k}"] = tuple((float(d), float(v)) for d, v in zip(days, noisy_p))

        n_notes = min(n_vis, 8)
        notes: list[PatientNote] = []
        for kv, d in enumerate(days[-n_notes:]):
            segs = [lex.visit_headers[kv % len(lex.visit_headers)]]
            n_bp = int(rng_i.integers(bp_lo, bp_hi + 1))
            for bi in rng_i.choice(len(lex.copy_forward_blocks), size=min(n_bp, len(lex.copy_forward_blocks)), replace=False):
                segs.append(lex.copy_forward_blocks[int(bi)])
            for cn, val in (
                ("cardiopulmonary_toxicity", c_cp),
                ("visceral_progression", c_vp),
                ("autoimmune_flare", c_ai),
                ("targeted_resistance_clone", c_res),
            ):
                if val > 0.5:
                    st_k = "affirmed_active"
                else:
                    st_k = str(rng_i.choice(("negated_absent", "uncertain_hedged", "historical_resolved")))
                bank = lex.concept_phrases[cn][st_k]
                segs.append(str(bank[int(rng_i.integers(0, len(bank)))]))
            if kv == n_notes - 1:
                p_val = _quantize_prose_lab("platelets", 220_000.0 - 30_000.0 * acuity + 40_000.0 * rng_i.standard_normal())
                p_str = _format_prose_lab("platelets", p_val, use_scaled=bool(rng_i.random() < lex.p_scaled_units), rng=rng_i)
                tbank = lex.prose_lab_templates["platelets"]
                segs.append(str(tbank[int(rng_i.integers(0, len(tbank)))]).format(val=p_str))
            notes.append(PatientNote(day=float(d), note_type=lex.note_types[kv % len(lex.note_types)], text=" ".join(segs)))

        dt, dtxt = lex.distractor_notes[int(rng_i.integers(0, len(lex.distractor_notes)))]
        notes.append(PatientNote(day=float(-rng_i.integers(2, 175)), note_type=dt, text=dtxt))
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
        return xf, xo, f_one, hist

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        render_histories: bool,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        Xf = np.zeros((n, mar.p), dtype=np.float64)
        Xo = np.zeros((n, mar.p), dtype=np.float64)
        keys = ("cr_med", "alb_med", "fat_last", "c_cp", "c_vp", "c_ai", "c_res")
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
    cr_norm = FrozenScoreNormalizer.fit(f_ref["cr_med"])
    al_norm = FrozenScoreNormalizer.fit(f_ref["alb_med"])
    fl_norm = FrozenScoreNormalizer.fit(f_ref["fat_last"])

    w_base = np.zeros(mar.p, dtype=np.float64)
    w_base[0], w_base[1], w_base[4], w_base[5], w_base[8], w_base[9] = 0.35, 0.45, 0.35, 0.40, -0.35, -0.35
    prop_sign = 1.0 if split == "dev" else -1.0

    def _eval_pointwise(X_obs: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_cr = np.clip(cr_norm.transform(feats["cr_med"]), -3.5, 3.5)
        z_al = np.clip(al_norm.transform(feats["alb_med"]), -3.5, 3.5)
        z_fl = np.clip(fl_norm.transform(feats["fat_last"]), -3.5, 3.5)
        X_cond, (var_m,) = mar.conditional_mean_and_quad_var(X_obs, (w_base,))

        g_prog = (
            -0.25
            + 0.35 * (X_obs[:, 0] * X_obs[:, 4])
            + 0.25 * (X_obs[:, 8] ** 2 - 1.0)
            + 0.45 * z_cr
            - 0.45 * z_al
            + 0.40 * z_fl
            + 0.70 * (feats["c_cp"] - 0.5)
            + 0.70 * (feats["c_vp"] - 0.5)
        )
        x_w = _rowwise_dot(X_cond, w_base)
        eta_e = prop_sign * (0.95 * (g_prog + x_w + 0.25))
        prop = np.clip(expit(eta_e), 0.08, 0.92)
        mu_exact = np.clip(ndtr((g_prog + x_w) / np.sqrt(1.0 + var_m)), 1e-6, 1.0 - 1e-6)
        ev = {
            "prop": prop,
            "mu0": mu_exact,
            "mu1": mu_exact.copy(),
            "cate": np.zeros(len(X_obs), dtype=np.float64),
            "sigma0_sq": mu_exact * (1.0 - mu_exact),
            "sigma1_sq": mu_exact * (1.0 - mu_exact),
            "g_prog": g_prog,
        }
        return _apply_swap_eval(ev, _swap_arms)

    _LAW_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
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
        Y_ctx = (ev_c["g_prog"] + _rowwise_dot(Xf_c, w_base) + r_out.standard_normal(n_ctx) > 0.0).astype(np.float64)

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
        truth = _package_truth(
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
            active_manual_cols=(0, 1, 4, 5, 8, 9),
            extra_meta={"exact_zero_effect_multimodal_null": True},
        )
        return study, truth

    _LAW_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahc",
        description=f"[{split}] Brutal true-null messy multimodal cohort (exact zero CATE/ATE, massive nonlinear multimodal confounding + noisy PROs + copy-forward notes)",
        identification_stratum="identifiable",
        outcome_type="binary",
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=True,
        is_exact_zero_effect=True,
        target_population="Messy multimodal MAR + noisy PRO + copy-forward notes exact-null population",
        adjustment_assumption="Exact visible-chart unconfoundedness; true Y(0) == Y(1) everywhere",
        censoring_assumption="None (uncensored binary)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "round": 1, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Public Registry & Split Entry Points
# ---------------------------------------------------------------------------

_LAW_BUILDERS: Mapping[str, Callable[..., RepeatedDrawLaw]] = {
    "adv01_ehr_cadence_shift_multimodal_bin": _build_adv01_ehr_cadence_shift_multimodal_bin,
    "adv02_ehr_structured_mar_nomanual_cont": _build_adv02_ehr_structured_mar_nomanual_cont,
    "adv03_cross_modal_3way_interaction_bin": _build_adv03_cross_modal_3way_interaction_bin,
    "adv04_copy_forward_late_onset_text_bin": _build_adv04_copy_forward_late_onset_text_bin,
    "adv05_informative_censoring_rmst_multimodal": _build_adv05_informative_censoring_rmst_multimodal,
    "adv06_rmst_subgroup_support_trap": _build_adv06_rmst_subgroup_support_trap,
    "adv07_outlier_artifacts_nonlinear_thresholds_cont": _build_adv07_outlier_artifacts_nonlinear_thresholds_cont,
    "adv08_messy_multimodal_true_null_bin": _build_adv08_messy_multimodal_true_null_bin,
}


def _get_or_build_law(law_id: str, split: SplitType, *, swap_arms: bool = False) -> RepeatedDrawLaw:
    key = (split, law_id, bool(swap_arms))
    if key not in _LAW_INSTANCE_CACHE:
        _LAW_INSTANCE_CACHE[key] = _LAW_BUILDERS[law_id](split, _swap_arms=bool(swap_arms))
    return _LAW_INSTANCE_CACHE[key]


def get_adversarial_healthcare_laws(split: SplitType = "dev") -> list[RepeatedDrawLaw]:
    """Return all 8 Round 1 adversarial messy-healthcare laws for the requested split.

    - ``split="dev"``: open for diagnosis and iterative pipeline development.
    - ``split="sealed_eval"``: strictly reserved for final locked verification ONLY!
    """
    if split not in ("dev", "sealed_eval"):
        raise ValueError(f"Unsupported split: {split!r}; expected 'dev' or 'sealed_eval'")
    return [_get_or_build_law(lid, split, swap_arms=False) for lid in ADVERSARIAL_LAW_IDS]


def get_adversarial_healthcare_dev_laws() -> list[RepeatedDrawLaw]:
    """Return the 8 Round 1 ``dev`` adversarial messy-healthcare laws."""
    return get_adversarial_healthcare_laws("dev")


def get_adversarial_healthcare_sealed_eval_laws() -> list[RepeatedDrawLaw]:
    """Return the 8 Round 1 ``sealed_eval`` adversarial messy-healthcare laws (final verification ONLY)."""
    return get_adversarial_healthcare_laws("sealed_eval")


def build_swapped_adversarial_law(law_id: str, split: SplitType = "dev") -> RepeatedDrawLaw:
    """Build the exact treatment-swapped twin (A <-> 1 - A) of a law for symmetry verification."""
    if law_id not in _LAW_BUILDERS:
        raise KeyError(f"Unknown adversarial law_id: {law_id!r}")
    return _get_or_build_law(law_id, split, swap_arms=True)


def sample_adversarial_draw_with_nq(
    law_id: str,
    split: SplitType,
    draw_idx: int,
    n_q: int,
    *,
    swap_arms: bool = False,
) -> tuple[FactualStudy, OracleTruth]:
    """Draw a cohort with custom ``n_q`` to verify exact bit-for-bit query-batch independence."""
    key = (split, law_id, bool(swap_arms))
    if key not in _LAW_CUSTOM_NQ_SAMPLERS:
        _get_or_build_law(law_id, split, swap_arms=bool(swap_arms))
    return _LAW_CUSTOM_NQ_SAMPLERS[key](int(draw_idx), int(n_q))


__all__ = [
    "ADVERSARIAL_LAW_IDS",
    "ADV_DEV_LEXICON",
    "ADV_SEALED_EVAL_LEXICON",
    "MessyClinicalLexicon",
    "SplitType",
    "audit_dev_vs_sealed_lexicon_disjointness",
    "build_swapped_adversarial_law",
    "compute_sealed_eval_manifest",
    "extract_exact_potential_outcomes",
    "get_adversarial_healthcare_dev_laws",
    "get_adversarial_healthcare_laws",
    "get_adversarial_healthcare_sealed_eval_laws",
    "sample_adversarial_draw_with_nq",
]
