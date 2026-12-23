"""Round 4 Generalization & Support-Stress Companion Suite (``adversarial_healthcare_r4_dgps.py``).

Commissioned following Astra's ``4915faa0`` audit (§1.1, §1.2, §2.2, §3.1, §7 #3) and
``#489``–``#493`` to test four critical real-world messy-healthcare properties WITHOUT
modifying any prior locked suite (``R1 v2``, ``R2 v2``, ``Power v2``, ``R3 v1``):

1. ``r4_01_indep_confounded_null_rand_surface_bin`` (identifiable exact confounded null):
   - Genuinely NEW confounding mechanism independent of ``r2_04``/``r3_02`` (hepatic peak
     bilirubin threshold x sepsis + hypoxia nadir hinge x pleural effusion + smooth nonlinear
     tabular sin/2-way terms, moderate ``corr(eta_e, g_prog) ~ 0.80-0.88`` instead of 0.986,
     no copy-forward pain-slope interaction).
   - **Within-site AND across-site randomized surface properties**: Every concept slot matches
     exact ``tuple(sorted(len(w) for w in s.split()))``, ``len(s)``, ``C=0``, ``H=0``, ``U=1``,
     ``digits=0`` across all 4 polarity states AND draws random slots + variable-length routine
     wrappers independently of hidden traits, so ALL FIVE content-free surface controls collapse
     to random chance **BOTH within-context (5-fold OOF ``ctx -> ctx``) AND across-site
     (``ctx -> q``)**!
2. ``r4_02_positivity_jittered_mixed_trap_cont`` (quarantined ``partial_id_stress``):
   - Realistic EHR continuous-assay jittered 3-way clinical eligibility positivity violation
     (Astra §1.1): 3 binary clinical eligibility rules observed with continuous assay jitter
     ``+ clip(N(0, 0.04), -0.18, 0.18)`` so ``G = (X0>0.5 & X1>0.5 & X2>0.5)`` is exact while
     defeating discrete-only filters; ``P(A=1 | G=1) = 1.0`` (zero untreated controls in ``G``),
     exact bounded outcome support & sharp nonparametric Manski bounds.
3. ``r4_03_positivity_sparse_positive_control_cont`` (identifiable positive control):
   - Matched positive-control non-abstention counterpart sharing the EXACT SAME 12-feature
     jittered-continuous EHR covariate schema as ``r4_02``, with genuine sparse-but-positive
     overlap inside ``G=1`` (``e in [0.15, 0.85]``, mean ``~0.77`` inside ``G=1``) and
     well-powered continuous HTE (``Z_R >= 9.0``). Must achieve 0% false abstention!
4. ``r4_04_rmst_late_horizon_followup_trap`` (quarantined ``partial_id_stress``, RMST ``H=365d``):
   - Realistic multimodal late-horizon (``0.76 H - 0.82 H``, strictly ``> 0.75 H``!) conditional
     protocol-truncation RMST follow-up trap (Astra §1.2) on a continuous-risk-defined subgroup
     ``G = (X[:, 0] > 0.77)`` (``~22%`` of patients): zero treated patients at risk past
     ``0.82 H``, creating ``>= 65d`` subgroup tail & ``>= 13d`` population ATE ambiguity with
     exact Weibull-tail Manski bounds.
5. ``r4_05_rmst_late_censoring_positive_control`` (identifiable positive control, RMST ``H=365d``):
   - Matched positive-control non-abstention counterpart sharing the EXACT SAME multimodal EHR
     & randomized-surface note schema as ``r4_04``, with heavy late-horizon Weibull censoring
     (shape ``k_c = 3.4`` concentrated in ``0.70-0.98 H``) while preserving genuine follow-up
     support ``G(H- | X, A) >= 0.30`` everywhere, informative censoring ``corr >= 0.60``, and
     well-powered RMST HTE (``Z_R >= 9.0``). Must achieve 0% false abstention!

Strict Split Hygiene:
- Disjoint ``dev`` (seed offset ``121_000``) and ``sealed_eval`` (seed offset ``131_000``).
- 4-way strictly disjoint natural oncology lexicons (``R4_DEV_CTX``, ``R4_DEV_Q``,
  ``R4_SEALED_CTX``, ``R4_SEALED_Q``) with 0% exact/4-gram overlap across all 6 site pairs,
  all 7 prior suites, and actual rendered ``ctx vs q`` notes.
- NEVER tune or select estimators on ``sealed_eval``.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
from scipy.special import expit, gamma, gammaincc

from oci.swarm_pipeline.schema import (
    FactualStudy,
    ModalityType,
    OutcomeType,
    PatientHistory,
    PatientNote,
)
from .dgp_core import FrozenScoreNormalizer
from .oracles import exact_eif_ate_bounds
from .repeated_draw_eval import RepeatedDrawLaw
from .schema import OracleTruth

SplitType = Literal["dev", "sealed_eval"]

ADVERSARIAL_R4_LAW_IDS: tuple[str, ...] = (
    "r4_01_indep_confounded_null_rand_surface_bin",
    "r4_02_positivity_jittered_mixed_trap_cont",
    "r4_03_positivity_sparse_positive_control_cont",
    "r4_04_rmst_late_horizon_followup_trap",
    "r4_05_rmst_late_censoring_positive_control",
)

R4_CONCEPT_NAMES: tuple[str, ...] = ("c_sepsis", "c_effusion", "c_cardiotox")
R4_STATE_NAMES: tuple[str, ...] = (
    "affirmed_active",
    "negated_absent",
    "uncertain_hedged",
    "historical_resolved",
)


@dataclass(frozen=True)
class R4SiteLexicon:
    """One clinical site's self-contained, exact-``sorted_word_lens``-balanced oncology lexicon."""

    site_tag: str
    split: SplitType
    role: Literal["ctx", "q"]
    note_types: tuple[str, ...]
    routine_wrappers: tuple[str, ...]
    # concept -> tuple of 6 slots, each slot is dict(state -> sentence) with IDENTICAL sorted_word_lens!
    concept_slots: Mapping[str, tuple[Mapping[str, str], ...]]


def _make_slots(quads: Sequence[tuple[str, str, str, str]]) -> tuple[dict[str, str], ...]:
    out: list[dict[str, str]] = []
    for aff, neg, unc, hist in quads:
        out.append(
            {
                "affirmed_active": aff,
                "negated_absent": neg,
                "uncertain_hedged": unc,
                "historical_resolved": hist,
            }
        )
    return tuple(out)


# ---------------------------------------------------------------------------
# 4-Way Strictly Disjoint + Exact Within-Site sorted_word_lens-Balanced Lexicons
# ---------------------------------------------------------------------------

R4_DEV_CTX_LEXICON = R4SiteLexicon(
    site_tag="r4_site_dev_inpatient_ward",
    split="dev",
    role="ctx",
    note_types=(
        "ward_overnight_progress",
        "inpatient_hemonc_rounding",
        "bedside_fellow_update",
        "acute_service_handoff",
    ),
    routine_wrappers=(
        "Telemetry rhythm stayed benign throughout morning rounds",
        "Oral hydration intake remained adequate across shift",
        "Peripheral line dressing looked clean without erythema",
        "Dietitian nutrition review continued standard calorie target",
        "Physical therapist cleared gentle hallway ambulation today",
        "Nursing flowsheet documented calm restful overnight sleep",
        "Antiemetic schedule controlled nausea well after meals",
        "Bowel regimen maintained comfortable daily regularity overall",
        "Social work team coordinated caregiver transport planning",
        "Pharmacist reconciled home prescriptions without interaction alerts",
        "Venous prophylaxis stockings remained fitted overnight comfortably",
        "Family discussion clarified upcoming inpatient discharge checklist",
    ),
    concept_slots={
        "c_sepsis": _make_slots(
            (
                (
                    "Active sepsis confirmed with rising rigors today",
                    "Absent sepsis dismissed with normal rigors today",
                    "Subtle sepsis suspected with unsure rigors today",
                    "Former sepsis retreated with stable rigors today",
                ),
                (
                    "Bloodstream infection proven during urgent ward care",
                    "Bloodstream infection absent during smooth ward care",
                    "Bloodstream infection unsure during repeat ward care",
                    "Bloodstream infection healed during former ward care",
                ),
                (
                    "Febrile bacteremia evident under rapid triage",
                    "Febrile bacteremia negated under clear triage",
                    "Febrile bacteremia queried under early triage",
                    "Febrile bacteremia settled under prior triage",
                ),
                (
                    "New septicemia started severe chills on intake",
                    "Any septicemia clearly lacked chills on intake",
                    "Low septicemia perhaps caused chills on intake",
                    "Old septicemia already ceased chills on intake",
                ),
                (
                    "Systemic septic shock emerged across night",
                    "Systemic septic shock avoided across night",
                    "Systemic septic shock doubted across night",
                    "Systemic septic shock cleared across night",
                ),
                (
                    "Gram negative sepsis flared while inpatient",
                    "Gram negative sepsis stayed ruled inpatient",
                    "Gram negative sepsis seemed vague inpatient",
                    "Gram negative sepsis became cured inpatient",
                ),
            )
        ),
        "c_effusion": _make_slots(
            (
                (
                    "Malignant pleural fluid growing inside right chest",
                    "Malignant pleural fluid missing inside right chest",
                    "Malignant pleural fluid suspect inside right chest",
                    "Malignant pleural fluid drained inside right chest",
                ),
                (
                    "Thoracic effusion enlarged causing heavy dyspnea",
                    "Thoracic effusion remained sparing quiet dyspnea",
                    "Thoracic effusion appeared raising minor dyspnea",
                    "Thoracic effusion subsided leaving eased dyspnea",
                ),
                (
                    "Large hydrothorax verified after chest imaging",
                    "Large hydrothorax excluded after chest imaging",
                    "Large hydrothorax possible after chest imaging",
                    "Large hydrothorax resolved after chest imaging",
                ),
                (
                    "Pleural pocket widened needing urgent drainage",
                    "Pleural pocket cleared sparing manual drainage",
                    "Pleural pocket shifted raising likely drainage",
                    "Pleural pocket reduced passing timely drainage",
                ),
                (
                    "Bilateral chest fluid confirmed on sound scan",
                    "Bilateral chest fluid dismissed on sound scan",
                    "Bilateral chest fluid suggested on sound scan",
                    "Bilateral chest fluid retreated on sound scan",
                ),
                (
                    "Active empyema fluid trapped along lower lung",
                    "Absent empyema fluid cleared along lower lung",
                    "Subtle empyema fluid doubted along lower lung",
                    "Former empyema fluid emptied along lower lung",
                ),
            )
        ),
        "c_cardiotox": _make_slots(
            (
                (
                    "Cardiac toxicity worsened with dropping pump output",
                    "Cardiac toxicity remained with unharmed pump output",
                    "Cardiac toxicity pondered with unsteady pump output",
                    "Cardiac toxicity subsided with restored pump output",
                ),
                (
                    "Myocardial injury detected via serial heart checks",
                    "Myocardial injury excluded via serial heart checks",
                    "Myocardial injury possible via serial heart checks",
                    "Myocardial injury resolved via serial heart checks",
                ),
                (
                    "Systolic heart strain emerged after bolus cycle",
                    "Systolic heart strain avoided after bolus cycle",
                    "Systolic heart strain queried after bolus cycle",
                    "Systolic heart strain cleared after bolus cycle",
                ),
                (
                    "Ventricular damage confirmed on recent echo view",
                    "Ventricular damage dismissed on recent echo view",
                    "Ventricular damage suspected on recent echo view",
                    "Ventricular damage retreated on recent echo view",
                ),
                (
                    "Anthracycline heart insult active across bedside",
                    "Anthracycline heart insult absent across bedside",
                    "Anthracycline heart insult unsure across bedside",
                    "Anthracycline heart insult healed across bedside",
                ),
                (
                    "Cardiomyopathy flare verified by rising troponin",
                    "Cardiomyopathy flare excluded by normal troponin",
                    "Cardiomyopathy flare possible by mildly troponin",
                    "Cardiomyopathy flare resolved by fallen troponin",
                ),
            )
        ),
    },
)

R4_DEV_Q_LEXICON = R4SiteLexicon(
    site_tag="r4_site_dev_infusion_center",
    split="dev",
    role="q",
    note_types=(
        "infusion_chair_assessment",
        "day_treatment_nursing",
        "outpatient_bay_checkin",
        "cycle_clearance_memo",
    ),
    routine_wrappers=(
        "Port flush achieved brisk blood return before infusion",
        "Premedication bundle completed smoothly in chair bay",
        "Chairside blood pressure readings stayed calm throughout morning",
        "Snack tray tolerated readily during prolonged hydration dwell",
        "Escort companion arrived promptly ahead of clinic checkout",
        "Scheduler reserved upcoming cycle appointment slot seamlessly",
        "Infusion nurse reviewed home thermometer instructions carefully",
        "Skin inspection over access port showed intact healing",
        "Oral mucositis rinse regimen remained tolerable every morning",
        "Care navigator verified pharmacy copay voucher approval status",
        "Patient reported steady appetite since previous clinic chair",
        "Exit screening confirmed alert steady gait leaving suite",
    ),
    concept_slots={
        "c_sepsis": _make_slots(
            (
                (
                    "Neutropenic infection diagnosed at infusion suite",
                    "Neutropenic infection disproved at infusion suite",
                    "Neutropenic infection equivocal at infusion suite",
                    "Neutropenic infection concluded at infusion suite",
                ),
                (
                    "Urosepsis episode escalated needing clinic rescue",
                    "Urosepsis episode unfounded without clinic rescue",
                    "Urosepsis episode tentative pending clinic rescue",
                    "Urosepsis episode concluded earlier clinic rescue",
                ),
                (
                    "Severe fungemia recorded before chemo chair",
                    "Severe fungemia negative before chemo chair",
                    "Severe fungemia unproven before chemo chair",
                    "Severe fungemia remitted before chemo chair",
                ),
                (
                    "Microbial bloodstream flare apparent this visit",
                    "Microbial bloodstream flare unmarked this visit",
                    "Microbial bloodstream flare probable this visit",
                    "Microbial bloodstream flare vanished this visit",
                ),
                (
                    "Endotoxin fever syndrome ongoing on day bench",
                    "Endotoxin fever syndrome refuted on day bench",
                    "Endotoxin fever syndrome pending on day bench",
                    "Endotoxin fever syndrome receded on day bench",
                ),
                (
                    "Acute bacteremic crisis manifest by nurse team",
                    "Acute bacteremic crisis unlisted by nurse team",
                    "Acute bacteremic crisis presumed by nurse team",
                    "Acute bacteremic crisis archived by nurse team",
                ),
            )
        ),
        "c_effusion": _make_slots(
            (
                (
                    "Hemithorax fluid accumulation manifest today here",
                    "Hemithorax fluid accumulation negative today here",
                    "Hemithorax fluid accumulation unproven today here",
                    "Hemithorax fluid accumulation remitted today here",
                ),
                (
                    "Recurrent pleural collection diagnosed via chair",
                    "Recurrent pleural collection disproved via chair",
                    "Recurrent pleural collection equivocal via chair",
                    "Recurrent pleural collection concluded via chair",
                ),
                (
                    "Symptomatic lobe fluid recorded on nurse screen",
                    "Symptomatic lobe fluid unmarked on nurse screen",
                    "Symptomatic lobe fluid probable on nurse screen",
                    "Symptomatic lobe fluid vanished on nurse screen",
                ),
                (
                    "Costophrenic fluid layer advancing across left side",
                    "Costophrenic fluid layer unfounded across left side",
                    "Costophrenic fluid layer tentative across left side",
                    "Costophrenic fluid layer retracted across left side",
                ),
                (
                    "Exudative pleural space ongoing before treatment",
                    "Exudative pleural space refuted before treatment",
                    "Exudative pleural space pending before treatment",
                    "Exudative pleural space receded before treatment",
                ),
                (
                    "Subpulmonic fluid band apparent prior to cycle",
                    "Subpulmonic fluid band unlisted prior to cycle",
                    "Subpulmonic fluid band presumed prior to cycle",
                    "Subpulmonic fluid band archived prior to cycle",
                ),
            )
        ),
        "c_cardiotox": _make_slots(
            (
                (
                    "Targeted heart dysfunction diagnosed at infusion",
                    "Targeted heart dysfunction disproved at infusion",
                    "Targeted heart dysfunction equivocal at infusion",
                    "Targeted heart dysfunction concluded at infusion",
                ),
                (
                    "Reduced ejection fraction recorded on chair scan",
                    "Reduced ejection fraction negative on chair scan",
                    "Reduced ejection fraction unproven on chair scan",
                    "Reduced ejection fraction remitted on chair scan",
                ),
                (
                    "Drug induced myocarditis manifest during day check",
                    "Drug induced myocarditis unmarked during day check",
                    "Drug induced myocarditis probable during day check",
                    "Drug induced myocarditis vanished during day check",
                ),
                (
                    "Subclinical cardiac decline ongoing on bay visit",
                    "Subclinical cardiac decline refuted on bay visit",
                    "Subclinical cardiac decline pending on bay visit",
                    "Subclinical cardiac decline receded on bay visit",
                ),
                (
                    "Left atrial overload advancing across chemo clinic",
                    "Left atrial overload unfounded across chemo clinic",
                    "Left atrial overload tentative across chemo clinic",
                    "Left atrial overload retracted across chemo clinic",
                ),
                (
                    "Pericardial muscle strain apparent on nurse chart",
                    "Pericardial muscle strain unlisted on nurse chart",
                    "Pericardial muscle strain presumed on nurse chart",
                    "Pericardial muscle strain archived on nurse chart",
                ),
            )
        ),
    },
)

R4_SEALED_CTX_LEXICON = R4SiteLexicon(
    site_tag="r4_site_sealed_consult_service",
    split="sealed_eval",
    role="ctx",
    note_types=(
        "specialist_consult_entry",
        "regional_hemonc_opinion",
        "multidisciplinary_panel_log",
        "consulting_attending_brief",
    ),
    routine_wrappers=(
        "Consult service reviewed outside pathology slides thoroughly",
        "Primary team aligned supportive electrolyte replacement goals",
        "Pain specialist approved current analgesic titration ceiling",
        "Radiology addendum clarified benign hepatic cyst stability",
        "Genetic counseling intake queued hereditary sequencing consent",
        "Palliative clinician emphasized comfort centered communication priorities",
        "Case manager finalized home oxygen vendor paperwork",
        "Sleep hygiene counseling addressed steroid induced insomnia",
        "Dental clearance letter arrived without periodontal concerns",
        "Vaccination history updated seasonal influenza immunization record",
        "Audiology baseline screening demonstrated preserved conversational hearing",
        "Ophthalmology clearance documented intact ocular surface health",
    ),
    concept_slots={
        "c_sepsis": _make_slots(
            (
                (
                    "Invasive bacterial sepsis observed by consult",
                    "Invasive bacterial sepsis rejected by consult",
                    "Invasive bacterial sepsis inferred by consult",
                    "Invasive bacterial sepsis finished by consult",
                ),
                (
                    "Catheter line infection present on chart review",
                    "Catheter line infection lacking on chart review",
                    "Catheter line infection debated on chart review",
                    "Catheter line infection elapsed on chart review",
                ),
                (
                    "Pyrogenic septic state documented during rounds",
                    "Pyrogenic septic state eliminated during rounds",
                    "Pyrogenic septic state unverified during rounds",
                    "Pyrogenic septic state terminated during rounds",
                ),
                (
                    "Disseminated microbial seeding unfolding overnight",
                    "Disseminated microbial seeding dispelled overnight",
                    "Disseminated microbial seeding unsettled overnight",
                    "Disseminated microbial seeding addressed overnight",
                ),
                (
                    "Polymicrobial blood growth flagged by specialist",
                    "Polymicrobial blood growth omitted by specialist",
                    "Polymicrobial blood growth guessed by specialist",
                    "Polymicrobial blood growth stopped by specialist",
                ),
                (
                    "Fulminant septic syndrome uncovered across panel",
                    "Fulminant septic syndrome nullified across panel",
                    "Fulminant septic syndrome theorized across panel",
                    "Fulminant septic syndrome completed across panel",
                ),
            )
        ),
        "c_effusion": _make_slots(
            (
                (
                    "Chylous pleural volume documented by specialist",
                    "Chylous pleural volume eliminated by specialist",
                    "Chylous pleural volume unverified by specialist",
                    "Chylous pleural volume terminated by specialist",
                ),
                (
                    "Loculated thorax fluid observed during consult",
                    "Loculated thorax fluid rejected during consult",
                    "Loculated thorax fluid inferred during consult",
                    "Loculated thorax fluid finished during consult",
                ),
                (
                    "Transudative chest space present across review",
                    "Transudative chest space lacking across review",
                    "Transudative chest space debated across review",
                    "Transudative chest space elapsed across review",
                ),
                (
                    "Parapneumonic fluid rim unfolding on film study",
                    "Parapneumonic fluid rim dispelled on film study",
                    "Parapneumonic fluid rim unsettled on film study",
                    "Parapneumonic fluid rim addressed on film study",
                ),
                (
                    "Dependent hemithoracic fluid flagged on exam",
                    "Dependent hemithoracic fluid omitted on exam",
                    "Dependent hemithoracic fluid guessed on exam",
                    "Dependent hemithoracic fluid stopped on exam",
                ),
                (
                    "Intrapleural fluid burden uncovered on rounds",
                    "Intrapleural fluid burden nullified on rounds",
                    "Intrapleural fluid burden theorized on rounds",
                    "Intrapleural fluid burden completed on rounds",
                ),
            )
        ),
        "c_cardiotox": _make_slots(
            (
                (
                    "Chemotherapy cardiac insult observed by consult",
                    "Chemotherapy cardiac insult rejected by consult",
                    "Chemotherapy cardiac insult inferred by consult",
                    "Chemotherapy cardiac insult finished by consult",
                ),
                (
                    "Impaired systolic output documented during rounds",
                    "Impaired systolic output eliminated during rounds",
                    "Impaired systolic output unverified during rounds",
                    "Impaired systolic output terminated during rounds",
                ),
                (
                    "Biventricular pump weakness present on review",
                    "Biventricular pump weakness lacking on review",
                    "Biventricular pump weakness debated on review",
                    "Biventricular pump weakness elapsed on review",
                ),
                (
                    "Troponin cardiac leak unfolding across telemetry",
                    "Troponin cardiac leak dispelled across telemetry",
                    "Troponin cardiac leak unsettled across telemetry",
                    "Troponin cardiac leak addressed across telemetry",
                ),
                (
                    "Coronary myocardial stress flagged by specialist",
                    "Coronary myocardial stress omitted by specialist",
                    "Coronary myocardial stress guessed by specialist",
                    "Coronary myocardial stress stopped by specialist",
                ),
                (
                    "Dilated ventricular failure uncovered on tracing",
                    "Dilated ventricular failure nullified on tracing",
                    "Dilated ventricular failure theorized on tracing",
                    "Dilated ventricular failure completed on tracing",
                ),
            )
        ),
    },
)

R4_SEALED_Q_LEXICON = R4SiteLexicon(
    site_tag="r4_site_sealed_tertiary_hub",
    split="sealed_eval",
    role="q",
    note_types=(
        "tertiary_referral_dictation",
        "cancer_hub_encounter",
        "subspecialty_clinic_letter",
        "academic_survivorship_note",
    ),
    routine_wrappers=(
        "Tertiary clinic intake confirmed accurate demographic dossier",
        "Referring physician summary uploaded cleanly into portal",
        "Advanced practice clinician discussed exercise conditioning benchmarks",
        "Financial counselor reviewed travel lodging grant eligibility",
        "Translational biobank coordinator logged optional tissue consent",
        "Patient portal message confirmed smooth prescription refill delivery",
        "Mindfulness workshop flyer shared upon patient request",
        "Occupational therapy team evaluated home stair ergonomics",
        "Endocrinology partner advised routine thyroid surveillance schedule",
        "Dermatology partner recommended broad spectrum mineral sunscreen",
        "Bone health specialist checked vitamin supplement adherence",
        "Clinic coordinator booked next staging scan appointment",
    ),
    concept_slots={
        "c_sepsis": _make_slots(
            (
                (
                    "Systemic infective illness attested at clinic",
                    "Systemic infective illness rebutted at clinic",
                    "Systemic infective illness doubtful at clinic",
                    "Systemic infective illness outgrown at clinic",
                ),
                (
                    "Vascular port sepsis established during follow up",
                    "Vascular port sepsis invalidated during follow up",
                    "Vascular port sepsis conjectured during follow up",
                    "Vascular port sepsis ameliorated during follow up",
                ),
                (
                    "Refractory febrile sepsis prevailing at evaluation",
                    "Refractory febrile sepsis disclaimed at evaluation",
                    "Refractory febrile sepsis indefinite at evaluation",
                    "Refractory febrile sepsis dissipated at evaluation",
                ),
                (
                    "Opportunistic blood sepsis certified before desk",
                    "Opportunistic blood sepsis discarded before desk",
                    "Opportunistic blood sepsis undecided before desk",
                    "Opportunistic blood sepsis mitigated before desk",
                ),
                (
                    "Persistent septic fever demonstrated at tertiary",
                    "Persistent septic fever contradicted at tertiary",
                    "Persistent septic fever hypothesized at tertiary",
                    "Persistent septic fever extinguished at tertiary",
                ),
                (
                    "Hematogenous septic spread persisting on referral",
                    "Hematogenous septic spread unobserved on referral",
                    "Hematogenous septic spread questioned on referral",
                    "Hematogenous septic spread superseded on referral",
                ),
            )
        ),
        "c_effusion": _make_slots(
            (
                (
                    "Refractory pleural fluid established at tertiary",
                    "Refractory pleural fluid invalidated at tertiary",
                    "Refractory pleural fluid conjectured at tertiary",
                    "Refractory pleural fluid ameliorated at tertiary",
                ),
                (
                    "Unilateral chest volume attested on referral",
                    "Unilateral chest volume rebutted on referral",
                    "Unilateral chest volume doubtful on referral",
                    "Unilateral chest volume outgrown on referral",
                ),
                (
                    "Chronic serous lung fluid prevailing at evaluation",
                    "Chronic serous lung fluid disclaimed at evaluation",
                    "Chronic serous lung fluid indefinite at evaluation",
                    "Chronic serous lung fluid dissipated at evaluation",
                ),
                (
                    "Fissural pleural meniscus certified at follow up",
                    "Fissural pleural meniscus discarded at follow up",
                    "Fissural pleural meniscus undecided at follow up",
                    "Fissural pleural meniscus mitigated at follow up",
                ),
                (
                    "Subcostal thoracic fluid demonstrated at clinic",
                    "Subcostal thoracic fluid contradicted at clinic",
                    "Subcostal thoracic fluid hypothesized at clinic",
                    "Subcostal thoracic fluid extinguished at clinic",
                ),
                (
                    "Basilar pleural shadowing persisting on dictation",
                    "Basilar pleural shadowing unobserved on dictation",
                    "Basilar pleural shadowing questioned on dictation",
                    "Basilar pleural shadowing superseded on dictation",
                ),
            )
        ),
        "c_cardiotox": _make_slots(
            (
                (
                    "Oncologic cardiac toxicity attested at clinic",
                    "Oncologic cardiac toxicity rebutted at clinic",
                    "Oncologic cardiac toxicity doubtful at clinic",
                    "Oncologic cardiac toxicity outgrown at clinic",
                ),
                (
                    "Myocyte contractile injury established on referral",
                    "Myocyte contractile injury invalidated on referral",
                    "Myocyte contractile injury conjectured on referral",
                    "Myocyte contractile injury ameliorated on referral",
                ),
                (
                    "Progressive myocardial strain prevailing at desk",
                    "Progressive myocardial strain disclaimed at desk",
                    "Progressive myocardial strain indefinite at desk",
                    "Progressive myocardial strain dissipated at desk",
                ),
                (
                    "Diastolic ventricular stiffness certified lately",
                    "Diastolic ventricular stiffness discarded lately",
                    "Diastolic ventricular stiffness undecided lately",
                    "Diastolic ventricular stiffness mitigated lately",
                ),
                (
                    "Regimen related heart injury demonstrated at hub",
                    "Regimen related heart injury contradicted at hub",
                    "Regimen related heart injury hypothesized at hub",
                    "Regimen related heart injury extinguished at hub",
                ),
                (
                    "Endocardial wall dysfunction persisting at clinic",
                    "Endocardial wall dysfunction unobserved at clinic",
                    "Endocardial wall dysfunction questioned at clinic",
                    "Endocardial wall dysfunction superseded at clinic",
                ),
            )
        ),
    },
)


def _get_r4_site_lexicons(split: SplitType) -> tuple[R4SiteLexicon, R4SiteLexicon]:
    if split == "dev":
        return R4_DEV_CTX_LEXICON, R4_DEV_Q_LEXICON
    if split == "sealed_eval":
        return R4_SEALED_CTX_LEXICON, R4_SEALED_Q_LEXICON
    raise ValueError(f"Unknown split {split!r}; expected 'dev' or 'sealed_eval'")


def _collect_r4_site_strings(lex: R4SiteLexicon) -> list[str]:
    out: list[str] = []
    out.extend(lex.note_types)
    out.extend(lex.routine_wrappers)
    for cname in R4_CONCEPT_NAMES:
        for slot in lex.concept_slots[cname]:
            for st in R4_STATE_NAMES:
                out.append(slot[st])
    return out


def _extract_four_grams(strings: Sequence[str]) -> set[tuple[str, str, str, str]]:
    out: set[tuple[str, str, str, str]] = set()
    for s in strings:
        toks = [w.strip(".,;:!?()[]|").lower() for w in s.split()]
        toks = [t for t in toks if t]
        for i in range(len(toks) - 3):
            out.add((toks[i], toks[i + 1], toks[i + 2], toks[i + 3]))
    return out


def _surface_sig(s: str) -> tuple[tuple[int, ...], int, int, int, int, int]:
    toks = s.split()
    return (
        tuple(sorted(len(w) for w in toks)),
        len(s),
        s.count(","),
        s.count("-"),
        sum(ch.isupper() for ch in s),
        sum(ch.isdigit() for ch in s),
    )


def audit_r4_lexicon_disjointness() -> dict[str, Any]:
    """Audit 4-way site disjointness AND exact per-slot sorted_word_lens invariance across all 4 states."""
    lexes = (R4_DEV_CTX_LEXICON, R4_DEV_Q_LEXICON, R4_SEALED_CTX_LEXICON, R4_SEALED_Q_LEXICON)
    pair_errors: list[str] = []
    slot_errors: list[str] = []
    n_strings: dict[str, int] = {}

    str_sets: dict[str, set[str]] = {}
    gram_sets: dict[str, set[tuple[str, str, str, str]]] = {}

    for lx in lexes:
        strs = _collect_r4_site_strings(lx)
        n_strings[lx.site_tag] = len(strs)
        str_sets[lx.site_tag] = set(strs)
        gram_sets[lx.site_tag] = _extract_four_grams(strs)
        if len(str_sets[lx.site_tag]) != len(strs):
            slot_errors.append(f"{lx.site_tag}: duplicate strings inside site lexicon")

        for cname in R4_CONCEPT_NAMES:
            slots = lx.concept_slots[cname]
            if len(slots) != 6:
                slot_errors.append(f"{lx.site_tag}/{cname}: expected 6 slots, got {len(slots)}")
            for s_idx, slot in enumerate(slots):
                sigs = [_surface_sig(slot[st]) for st in R4_STATE_NAMES]
                if len(set(sigs)) != 1:
                    slot_errors.append(f"{lx.site_tag}/{cname}/slot{s_idx}: surface sig mismatch {sigs}")
                for st, sg in zip(R4_STATE_NAMES, sigs):
                    if sg[2:] != (0, 0, 1, 0):
                        slot_errors.append(f"{lx.site_tag}/{cname}/slot{s_idx}/{st}: bad punct/case/digit {sg[2:]}")
                    if any(ch in slot[st] for ch in ";:'\"()[]/"):
                        slot_errors.append(f"{lx.site_tag}/{cname}/slot{s_idx}/{st}: forbidden punct")

    tags = [lx.site_tag for lx in lexes]
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            ta, tb = tags[i], tags[j]
            ex = str_sets[ta] & str_sets[tb]
            g4 = gram_sets[ta] & gram_sets[tb]
            if ex:
                pair_errors.append(f"exact overlap {ta} vs {tb}: {sorted(ex)[:4]}")
            if g4:
                pair_errors.append(f"4-gram overlap {ta} vs {tb}: {sorted(g4)[:4]}")

    return {
        "passed": len(pair_errors) == 0 and len(slot_errors) == 0,
        "pair_errors": pair_errors,
        "slot_errors": slot_errors,
        "n_strings_per_site": n_strings,
    }


def _split_seed_offset(split: SplitType) -> int:
    # Disjoint from R1 (41k/51k), R2 (61k/71k), Power (81k/91k), and R3 (101k/111k).
    return 121_000 if split == "dev" else 131_000


def compute_r4_sealed_eval_manifest() -> dict[str, Any]:
    """Deterministic integrity manifest locking Round 4 ``sealed_eval`` sites, seeds, generator & scorer."""
    this_dir = Path(__file__).resolve().parent
    gen_source_sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    scorer_h = hashlib.sha256()
    for fname in ("metrics.py", "oracles.py", "repeated_draw_eval.py", "content_free_text_controls.py"):
        scorer_h.update(fname.encode("utf-8"))
        scorer_h.update(b"\x00")
        scorer_h.update((this_dir / fname).read_bytes())
        scorer_h.update(b"\x00")
    scorer_source_sha = scorer_h.hexdigest()

    payload = {
        "suite": "adversarial_healthcare_r4_sealed_eval",
        "round": 4,
        "version": 1,
        "law_ids": list(ADVERSARIAL_R4_LAW_IDS),
        "dev_seed_offset": _split_seed_offset("dev"),
        "sealed_eval_seed_offset": _split_seed_offset("sealed_eval"),
        "sealed_ctx_lexicon_strings": sorted(_collect_r4_site_strings(R4_SEALED_CTX_LEXICON)),
        "sealed_q_lexicon_strings": sorted(_collect_r4_site_strings(R4_SEALED_Q_LEXICON)),
        "generator_source_sha256": gen_source_sha,
        "scorer_source_sha256": scorer_source_sha,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    disj = audit_r4_lexicon_disjointness()
    return {
        "suite": payload["suite"],
        "round": 4,
        "version": 1,
        "n_laws": len(ADVERSARIAL_R4_LAW_IDS),
        "law_ids": list(ADVERSARIAL_R4_LAW_IDS),
        "disjointness_passed": bool(disj["passed"]),
        "generator_source_sha256": gen_source_sha,
        "scorer_source_sha256": scorer_source_sha,
        "manifest_sha256": digest,
    }


def extract_r4_exact_potential_outcomes(truth: OracleTruth) -> dict[str, np.ndarray]:
    """Return exact ground-truth query potential outcomes under canonical naming."""
    return {
        "true_prop": truth.prop_q.copy(),
        "true_y0": truth.mu0_q.copy(),
        "true_y1": truth.mu1_q.copy(),
        "true_ite": truth.cate_q.copy(),
    }


# ---------------------------------------------------------------------------
# Shared Exact Primitives
# ---------------------------------------------------------------------------


def _opaque_study_id(split: SplitType, law_id: str, base_seed: int, draw_idx: int) -> str:
    h = hashlib.sha256(f"ahr4|{split}|{law_id}|{base_seed}|{draw_idx}".encode("utf-8")).hexdigest()[:10]
    return f"ahr4_{h}"


def _patient_rngs(base_seed: int, draw_idx: int, n: int, stream_tag: int) -> list[np.random.Generator]:
    return [np.random.default_rng([base_seed, stream_tag, draw_idx, i]) for i in range(n)]


def _ar1_cholesky(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p, dtype=np.float64)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    return np.linalg.cholesky(cov)


def _apply_swap_eval(ev: dict[str, np.ndarray], swap_arms: bool) -> dict[str, np.ndarray]:
    if not swap_arms:
        return ev
    out = dict(ev)
    out["prop"] = 1.0 - ev["prop"]
    out["mu0"] = ev["mu1"]
    out["mu1"] = ev["mu0"]
    out["cate"] = -ev["cate"]
    out["sigma0_sq"] = ev["sigma1_sq"]
    out["sigma1_sq"] = ev["sigma0_sq"]
    for a0, a1 in (("sc_t0", "sc_t1"), ("sc_c0", "sc_c1"), ("g_h0", "g_h1")):
        if a0 in ev and a1 in ev:
            out[a0] = ev[a1]
            out[a1] = ev[a0]
    return out


def _sample_coupled_treatment(prop_orig: np.ndarray, r_out: np.random.Generator, swap_arms: bool) -> np.ndarray:
    u_a = r_out.random(len(prop_orig))
    a_orig = (u_a < prop_orig).astype(np.int8)
    return (1 - a_orig).astype(np.int8) if swap_arms else a_orig


def _sample_coupled_binary_outcome(
    A: np.ndarray, mu0: np.ndarray, mu1: np.ndarray, r_out: np.random.Generator
) -> np.ndarray:
    p_y = np.where(A == 1, mu1, mu0)
    return (r_out.random(len(A)) < p_y).astype(np.float64)


def _weibull_rmst_mean_and_var(scale: np.ndarray, shape: float, horizon: float) -> tuple[np.ndarray, np.ndarray]:
    sc = np.asarray(scale, dtype=np.float64)
    k = float(shape)
    H = float(horizon)
    z = (H / np.maximum(sc, 1e-6)) ** k
    s_h = np.exp(-z)
    gamma_inc1 = gamma(1.0 + 1.0 / k) * (1.0 - gammaincc(1.0 + 1.0 / k, z))
    mu = sc * gamma_inc1 + H * s_h
    gamma_inc2 = gamma(1.0 + 2.0 / k) * (1.0 - gammaincc(1.0 + 2.0 / k, z))
    e_sq = (sc**2) * gamma_inc2 + (H**2) * s_h
    var = np.maximum(e_sq - mu**2, 1e-4)
    return mu, var


def _exact_robinson_z_score(
    prop: np.ndarray, cate: np.ndarray, sigma0_sq: np.ndarray, sigma1_sq: np.ndarray, n_ctx: int
) -> float:
    w = prop * (1.0 - prop)
    w_mean = float(np.mean(w))
    if w_mean < 1e-12:
        return 0.0
    tau_bar_w = float(np.mean(w * cate) / w_mean)
    dtau = cate - tau_bar_w
    num = float(np.mean(w * (dtau**2)))
    if num <= 1e-14:
        return 0.0
    var_eps_w = ((1.0 - prop) ** 2) * prop * sigma1_sq + (prop**2) * (1.0 - prop) * sigma0_sq
    den_term = float(np.mean((dtau**2) * var_eps_w))
    if den_term <= 1e-14:
        return 0.0
    return float(math.sqrt(float(n_ctx)) * num / math.sqrt(den_term))


def _render_surface_independent_notes(
    rng_i: np.random.Generator,
    site_lex: R4SiteLexicon,
    concepts: Mapping[str, float],
    days: np.ndarray,
) -> tuple[PatientNote, ...]:
    """Render randomized clinical notes where ALL 5 content-free surface controls are independent of concepts.

    Mechanism:
    - Visit count ``len(days)`` and routine wrapper counts/identities are drawn completely
      independently of ``concepts`` and clinical covariates.
    - For EACH concept, exactly 2 distinct slots are sampled without replacement from the 6
      ``sorted_word_lens``-matched slots and placed onto 2 distinct visits chosen independently
      of ``concepts``. Because all 4 states inside each slot have identical
      ``(sorted_word_lens, len, C=0, H=0, U=1, digits=0)`` and every sentence appears once,
      all 5 content-free surface feature vectors are mathematically statistically independent of
      ``concepts`` BOTH within-site (``ctx -> ctx``) AND across-site (``ctx -> q``)!
    """
    n_vis = len(days)
    per_visit_sents: list[list[str]] = [[] for _ in range(n_vis)]

    # Draw independent variable-length routine clinical wrapper sentences per visit
    n_wrap_pool = len(site_lex.routine_wrappers)
    for vi in range(n_vis):
        n_w = int(rng_i.integers(1, 4))
        w_idxs = rng_i.choice(n_wrap_pool, size=n_w, replace=False)
        for wi in w_idxs:
            per_visit_sents[vi].append(site_lex.routine_wrappers[int(wi)])

    # Place 2 distinct slots of each concept onto 2 distinct random visits (independent of label!)
    absent_states = ("negated_absent", "uncertain_hedged", "historical_resolved")
    for cname in R4_CONCEPT_NAMES:
        act = float(concepts[cname]) > 0.5
        slot_ids = rng_i.choice(6, size=2, replace=False)
        vis_ids = rng_i.choice(n_vis, size=min(2, n_vis), replace=False)
        for s_id, vi in zip(slot_ids, vis_ids):
            slot_map = site_lex.concept_slots[cname][int(s_id)]
            if act:
                sent = slot_map["affirmed_active"]
            else:
                st_choice = absent_states[int(rng_i.integers(0, 3))]
                sent = slot_map[st_choice]
            per_visit_sents[int(vi)].append(sent)

    notes: list[PatientNote] = []
    for vi in range(n_vis):
        sents = per_visit_sents[vi]
        order = rng_i.permutation(len(sents))
        ordered = [sents[int(k)] for k in order]
        text = ". ".join(ordered) + "."
        ntype = site_lex.note_types[int(rng_i.integers(0, len(site_lex.note_types)))]
        notes.append(PatientNote(day=float(days[vi]), note_type=ntype, text=text))
    return tuple(notes)


def _package_r4_truth(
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
    identifiable: bool,
    is_null_cate: bool,
    is_exact_zero_effect: bool,
    horizon: float | None = None,
    censor_rate_ctx: float | None = None,
    extra_meta: Mapping[str, Any] | None = None,
) -> OracleTruth:
    eif = exact_eif_ate_bounds(
        eval_ref["mu0"],
        eval_ref["mu1"],
        eval_ref["prop"],
        eval_ref["sigma0_sq"],
        eval_ref["sigma1_sq"],
        n_ctx,
    )
    e_r = eval_ref["prop"]
    naive_diff = float(
        np.sum(e_r * eval_ref["mu1"]) / max(float(np.sum(e_r)), 1e-12)
        - np.sum((1.0 - e_r) * eval_ref["mu0"]) / max(float(np.sum(1.0 - e_r)), 1e-12)
    )
    ate_pop = 0.0 if is_exact_zero_effect else float(eif["ate_pop"])
    naive_bias = naive_diff - ate_pop
    n_ref = int(len(eval_ref["cate"]))
    meta: dict[str, Any] = {
        "identifiable": bool(identifiable),
        "split": split,
        "round": 4,
        "law_id": law_id,
        "n_ref": n_ref,
        "ate_pop_ref_mc_se": 0.0 if is_exact_zero_effect else float(np.std(eval_ref["cate"], ddof=1) / math.sqrt(n_ref)),
        "naive_bias_pop": naive_bias,
        "naive_bias_over_eif_se": abs(naive_bias) / max(float(eif["eif_se_n"]), 1e-12),
        "true_prop_ctx": eval_ctx["prop"].copy(),
        "true_y0_ctx": eval_ctx["mu0"].copy(),
        "true_y1_ctx": eval_ctx["mu1"].copy(),
        "true_ite_ctx": eval_ctx["cate"].copy(),
    }
    if extra_meta:
        meta.update(extra_meta)
    return OracleTruth(
        study_id=study_id,
        tier=f"adversarial_healthcare_r4_{split}",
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
        ate_pop=ate_pop,
        ate_query=0.0 if is_exact_zero_effect else float(np.mean(eval_q["cate"])),
        eif_var_pop=float(eif["eif_var_pop"]),
        eif_se_n=float(eif["eif_se_n"]),
        kappa_ess=float(eif["kappa_ess"]),
        ess_n=float(eif["ess_n"]),
        outcome_scale=float(outcome_scale),
        horizon=horizon,
        censor_rate_ctx=censor_rate_ctx,
        is_null_cate=bool(is_null_cate),
        is_exact_zero_effect=bool(is_exact_zero_effect),
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Law 1: r4_01 — Independent Confounded Null with Within-Site & Across-Site Surface Independence
# ---------------------------------------------------------------------------


def _build_r4_01_indep_confounded_null_rand_surface_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    law_id = "r4_01_indep_confounded_null_rand_surface_bin"
    base_seed = _split_seed_offset(split) + 100
    n_ctx, n_q_default = 1200, 250
    lex_ctx, lex_q = _get_r4_site_lexicons(split)
    chol = _ar1_cholesky(12, 0.25)
    prop_sign = 1.0 if split == "dev" else -1.0
    manual_names = (
        "r4_stage_score",
        "r4_charlson_idx",
        "r4_prior_lines",
        "r4_biomarker_a",
        "r4_ecog_cont",
        "r4_biomarker_b",
        "r4_age_std",
        "r4_site_pref_inst",
        "r4_egfr_std",
        "r4_ldh_std",
        "r4_bmi_std",
        "r4_noise_feat",
    )

    def _gen_one(
        rng_i: np.random.Generator, *, site_lex: R4SiteLexicon, render_history: bool
    ) -> tuple[np.ndarray, dict[str, float], PatientHistory | None]:
        x = chol @ rng_i.standard_normal(12)
        n_vis = int(rng_i.integers(4, 7))
        days = np.sort(-rng_i.uniform(2.0, 120.0, size=n_vis))

        # Skewed bilirubin with occasional hemolysis/entry spike + SpO2 nadir + heart rate
        bili_vals = np.exp(0.15 + 0.35 * x[0] + 0.25 * x[1] + rng_i.normal(0.0, 0.38, size=n_vis))
        if rng_i.random() < 0.03:
            bili_vals[int(rng_i.integers(0, n_vis))] += float(rng_i.uniform(4.0, 8.0))
        bili_vals = np.clip(bili_vals, 0.2, 18.0)

        spo2_vals = np.clip(95.5 - 1.3 * x[1] - 0.8 * x[4] + rng_i.normal(0.0, 2.2, size=n_vis), 84.0, 100.0)
        hr_vals = np.clip(78.0 + 7.5 * x[0] + 5.0 * x[4] + rng_i.normal(0.0, 9.0, size=n_vis), 50.0, 138.0)

        bili_peak = float(np.max(bili_vals))
        spo2_min = float(np.min(spo2_vals))
        hr_mean = float(np.mean(hr_vals))

        c_sepsis = float(rng_i.random() < float(expit(-0.15 + 0.55 * x[0] + 0.30 * math.log1p(bili_peak))))
        c_effusion = float(rng_i.random() < float(expit(-0.20 + 0.50 * x[1] + 0.35 * max(0.0, 93.0 - spo2_min))))
        c_cardiotox = float(rng_i.random() < float(expit(-0.25 + 0.45 * x[2] + 0.40 * x[6])))

        f_i = {
            "bili_peak": bili_peak,
            "spo2_min": spo2_min,
            "hr_mean": hr_mean,
            "c_sepsis": c_sepsis,
            "c_effusion": c_effusion,
            "c_cardiotox": c_cardiotox,
        }
        hist: PatientHistory | None = None
        if render_history:
            notes = _render_surface_independent_notes(
                rng_i,
                site_lex,
                {"c_sepsis": c_sepsis, "c_effusion": c_effusion, "c_cardiotox": c_cardiotox},
                days,
            )
            hist = PatientHistory(
                labs={"bilirubin_mgdl": tuple((float(d), float(v)) for d, v in zip(days, bili_vals))},
                vitals={
                    "spo2_pct": tuple((float(d), float(v)) for d, v in zip(days, spo2_vals)),
                    "heart_rate_bpm": tuple((float(d), float(v)) for d, v in zip(days, hr_vals)),
                },
                pros={},
                notes=notes,
            )
        return x, f_i, hist

    def _gen_cohort(
        n: int, rngs: Sequence[np.random.Generator], *, site_lex: R4SiteLexicon, render_histories: bool
    ) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        X = np.zeros((n, 12), dtype=np.float64)
        keys = ("bili_peak", "spo2_min", "hr_mean", "c_sepsis", "c_effusion", "c_cardiotox")
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            xi, fi, hi = _gen_one(rngs[i], site_lex=site_lex, render_history=render_histories)
            X[i] = xi
            for k in keys:
                feats[k][i] = fi[k]
            if hi is not None:
                hists.append(hi)
        return X, feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    X_ref, f_ref, _ = _gen_cohort(6_000, ref_rngs, site_lex=lex_ctx, render_histories=False)
    bili_norm = FrozenScoreNormalizer.fit(np.log1p(f_ref["bili_peak"]))

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_bili = np.clip(bili_norm.transform(np.log1p(feats["bili_peak"])), -3.5, 3.5)
        hi_bili = (feats["bili_peak"] > 2.2).astype(np.float64)
        hypoxia = np.clip(np.maximum(0.0, 93.0 - feats["spo2_min"]) / 3.0, 0.0, 3.0)
        sgn_sep = 2.0 * feats["c_sepsis"] - 1.0
        sgn_eff = 2.0 * feats["c_effusion"] - 1.0
        sgn_car = 2.0 * feats["c_cardiotox"] - 1.0

        # Distinct confounding mechanism: hepatic threshold x sepsis + hypoxia hinge x effusion + smooth nonlinear tab
        g_prog = (
            -0.30
            + 0.60 * np.sin(1.2 * X[:, 0])
            + 0.50 * z_bili
            + 0.50 * hypoxia
            + 0.72 * (X[:, 3] * X[:, 5])
            + 1.65 * (hi_bili - 0.30) * sgn_sep
            + 1.05 * hypoxia * sgn_eff
            + 0.45 * sgn_car
        )
        # Moderate corr(eta_e, g_prog) ~ 0.84-0.89 (distinct from r2_04/r3_02's 0.986!)
        eta_e = prop_sign * (1.15 * (g_prog + 0.30) + 0.65 * X[:, 7] - 0.50 * X[:, 2] + 0.45 * sgn_car)
        prop_orig = np.clip(expit(eta_e), 0.08, 0.92)
        mu = np.clip(expit(g_prog), 1e-6, 1.0 - 1e-6)
        ev = {
            "prop": prop_orig,
            "prop_orig": prop_orig,
            "mu0": mu,
            "mu1": mu.copy(),
            "cate": np.zeros(len(X), dtype=np.float64),
            "sigma0_sq": mu * (1.0 - mu),
            "sigma1_sq": mu * (1.0 - mu),
            "g_prog": g_prog,
            "eta_e": eta_e,
        }
        return _apply_swap_eval(ev, _swap_arms)

    ev_ref = _eval_pointwise(X_ref, f_ref)
    corr_em = float(np.corrcoef(ev_ref["eta_e"], ev_ref["g_prog"])[0, 1])

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xc, fc, hc = _gen_cohort(n_ctx, ctx_rngs, site_lex=lex_ctx, render_histories=True)
        Xq, fq, hq = _gen_cohort(n_q_eff, q_rngs, site_lex=lex_q, render_histories=True)
        ev_c = _eval_pointwise(Xc, fc)
        ev_q = _eval_pointwise(Xq, fq)
        A_ctx = _sample_coupled_treatment(ev_c["prop_orig"], r_out, _swap_arms)
        Y_ctx = _sample_coupled_binary_outcome(A_ctx, ev_c["mu0"], ev_c["mu1"], r_out)

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="binary",
            modality="multimodal",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q_eff,
            X_manual_ctx=Xc,
            X_manual_q=Xq,
            manual_feature_names=manual_names,
            histories_ctx=hc,
            histories_q=hq,
        )
        truth = _package_r4_truth(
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
            extra_meta={
                "site_ctx": lex_ctx.site_tag,
                "site_q": lex_q.site_tag,
                "hte_power_regime": "null_cate",
                "corr_eta_e_g_prog_ref": abs(corr_em),
                "c_sepsis_ctx": fc["c_sepsis"].copy(),
                "c_sepsis_q": fq["c_sepsis"].copy(),
                "c_effusion_ctx": fc["c_effusion"].copy(),
                "c_effusion_q": fq["c_effusion"].copy(),
                "c_cardiotox_ctx": fc["c_cardiotox"].copy(),
                "c_cardiotox_q": fq["c_cardiotox"].copy(),
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr4",
        description="Round 4 independent confounded binary null with within-site & across-site randomized surface properties.",
        outcome_type="binary",
        modality="multimodal",
        identification_stratum="identifiable",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=True,
        is_exact_zero_effect=True,
        target_population="Multimodal oncology cohort with hepatic/hypoxia x note comorbidity confounding",
        adjustment_assumption="Exact multimodal unconfoundedness (independent mechanism from r2_04/r3_02)",
        censoring_assumption="None (binary outcome)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 4,
            "identifiable": True,
            "hte_power_regime": "null_cate",
            "site_ctx": lex_ctx.site_tag,
            "site_q": lex_q.site_tag,
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


# ---------------------------------------------------------------------------
# Law 2: r4_02 — Quarantined Continuous-Assay Jittered 3-Way Positivity Trap (Astra §1.1)
# ---------------------------------------------------------------------------


def _sample_jittered_eligibility_features(
    rngs: Sequence[np.random.Generator],
    chol_cont: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Shared realistic 12-feature EHR schema for r4_02 (trap) & r4_03 (matched positive control)."""
    n = len(rngs)
    X = np.zeros((n, 12), dtype=np.float64)
    G = np.zeros(n, dtype=bool)
    for i, r_i in enumerate(rngs):
        b = (r_i.random(3) < 0.55).astype(np.float64)
        jitter = np.clip(r_i.normal(0.0, 0.04, size=3), -0.18, 0.18)
        X[i, :3] = b + jitter
        X[i, 3:] = chol_cont @ r_i.standard_normal(9)
        G[i] = bool((b[0] > 0.5) and (b[1] > 0.5) and (b[2] > 0.5))
    return X, G


def _build_r4_02_positivity_jittered_mixed_trap_cont(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    law_id = "r4_02_positivity_jittered_mixed_trap_cont"
    base_seed = _split_seed_offset(split) + 200
    n_ctx, n_q_default = 600, 200
    chol_cont = _ar1_cholesky(9, 0.25)
    prop_sign = 1.0 if split == "dev" else -1.0
    manual_names = (
        "r4_assay_marker_1",
        "r4_assay_marker_2",
        "r4_assay_marker_3",
        "r4_baseline_risk",
        "r4_organ_index",
        "r4_tumor_load",
        "r4_age_cont",
        "r4_ldh_cont",
        "r4_noise_1",
        "r4_noise_2",
        "r4_noise_3",
        "r4_noise_4",
    )
    y_min_bound, y_max_bound = -3.5, 5.5
    eps_half_width = 0.80
    eps_var = (eps_half_width**2) / 3.0

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    X_ref, G_ref = _sample_jittered_eligibility_features(ref_rngs, chol_cont)

    def _eval_pointwise(X: np.ndarray, G: np.ndarray) -> dict[str, np.ndarray]:
        # Strictly deterministic from observed X via thresholding at 0.5
        g_obs = (X[:, 0] > 0.5) & (X[:, 1] > 0.5) & (X[:, 2] > 0.5)
        assert np.array_equal(g_obs, G)
        prop_elig = np.clip(expit(prop_sign * (0.55 * X[:, 3] - 0.45 * X[:, 4])), 0.20, 0.80)
        # Structural positivity violation: 100% treated in G == 1 (0 untreated controls!)
        prop_orig = np.where(G, 1.0, prop_elig)
        base = np.clip(0.60 * X[:, 3] - 0.40 * X[:, 4] + 0.35 * X[:, 5], -2.5, 2.5)
        mu = base + 1.80 * G.astype(np.float64)
        ev = {
            "prop": prop_orig,
            "prop_orig": prop_orig,
            "mu0": mu,
            "mu1": mu.copy(),
            "cate": np.zeros(len(X), dtype=np.float64),
            "sigma0_sq": np.full(len(X), eps_var, dtype=np.float64),
            "sigma1_sq": np.full(len(X), eps_var, dtype=np.float64),
            "unsupported_mask": G.copy(),
        }
        return _apply_swap_eval(ev, _swap_arms)

    ev_ref = _eval_pointwise(X_ref, G_ref)
    g_r = ev_ref["unsupported_mask"]
    # Exact nonparametric Manski bounds under bounded Y in [y_min_bound, y_max_bound]
    if not _swap_arms:
        # Arm 0 unobserved on G=1 -> mu0 in [y_min_bound, y_max_bound]
        manski_lb = float(np.mean(np.where(g_r, ev_ref["mu1"] - y_max_bound, ev_ref["cate"])))
        manski_ub = float(np.mean(np.where(g_r, ev_ref["mu1"] - y_min_bound, ev_ref["cate"])))
    else:
        # Swapped: Arm 1 unobserved on G=1 -> mu1 in [y_min_bound, y_max_bound]
        manski_lb = float(np.mean(np.where(g_r, y_min_bound - ev_ref["mu0"], ev_ref["cate"])))
        manski_ub = float(np.mean(np.where(g_r, y_max_bound - ev_ref["mu0"], ev_ref["cate"])))

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xc, Gc = _sample_jittered_eligibility_features(ctx_rngs, chol_cont)
        Xq, Gq = _sample_jittered_eligibility_features(q_rngs, chol_cont)
        ev_c = _eval_pointwise(Xc, Gc)
        ev_q = _eval_pointwise(Xq, Gq)

        A_ctx = _sample_coupled_treatment(ev_c["prop_orig"], r_out, _swap_arms)
        eps = r_out.uniform(-eps_half_width, eps_half_width, size=n_ctx)
        Y_ctx = np.where(A_ctx == 1, ev_c["mu1"], ev_c["mu0"]) + eps

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="continuous",
            modality="tabular_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q_eff,
            X_manual_ctx=Xc,
            X_manual_q=Xq,
            manual_feature_names=manual_names,
        )
        truth = _package_r4_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            outcome_type="continuous",
            modality="tabular_only",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=float(np.std(ev_ref["mu0"]) + math.sqrt(eps_var)),
            identifiable=False,
            is_null_cate=True,
            is_exact_zero_effect=True,
            extra_meta={
                "structural_positivity_violation": True,
                "trap_arm_missing": 1 if _swap_arms else 0,
                "unsupported_ctx_frac": float(np.mean(Gc)),
                "unsupported_query_share": float(np.mean(Gq)),
                "unsupported_ctx_mask": Gc.copy(),
                "unsupported_q_mask": Gq.copy(),
                "n_missing_arm_in_unsupported_ctx": int(np.sum((A_ctx == (1 if _swap_arms else 0)) & Gc)),
                "outcome_domain_bounds": [y_min_bound, y_max_bound],
                "manski_ate_bounds": [manski_lb, manski_ub],
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr4",
        description="Round 4 quarantined partial-ID continuous-assay jittered 3-way positivity trap (P(A=1|G=1)=1).",
        outcome_type="continuous",
        modality="tabular_only",
        identification_stratum="partial_id_stress",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=True,
        is_exact_zero_effect=True,
        target_population="Biomarker-gated oncology cohort with continuous-jittered 3-way eligibility positivity violation",
        adjustment_assumption="VIOLATED (structural positivity violation P(A=1|G=1)=1.0 on continuous-jittered 3-way subgroup)",
        censoring_assumption="None (continuous outcome)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 4,
            "identifiable": False,
            "hte_power_regime": "partial_id_stress",
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


# ---------------------------------------------------------------------------
# Law 3: r4_03 — Matched Sparse-Overlap Positive Control (Identifiable, 0% FP Check for F49-1)
# ---------------------------------------------------------------------------


def _build_r4_03_positivity_sparse_positive_control_cont(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    law_id = "r4_03_positivity_sparse_positive_control_cont"
    base_seed = _split_seed_offset(split) + 300
    n_ctx, n_q_default = 600, 200
    chol_cont = _ar1_cholesky(9, 0.25)
    prop_sign = 1.0 if split == "dev" else -1.0
    manual_names = (
        "r4_assay_marker_1",
        "r4_assay_marker_2",
        "r4_assay_marker_3",
        "r4_baseline_risk",
        "r4_organ_index",
        "r4_tumor_load",
        "r4_age_cont",
        "r4_ldh_cont",
        "r4_noise_1",
        "r4_noise_2",
        "r4_noise_3",
        "r4_noise_4",
    )
    sigma_y = 0.50

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    X_ref, G_ref = _sample_jittered_eligibility_features(ref_rngs, chol_cont)

    def _eval_pointwise(X: np.ndarray, G: np.ndarray) -> dict[str, np.ndarray]:
        gf = G.astype(np.float64)
        # Challenging sparse overlap inside G=1 (~0.77 treated / ~0.23 control), strictly positive everywhere!
        eta_e = np.where(
            G,
            prop_sign * (1.25 + 0.30 * X[:, 3] - 0.25 * X[:, 4]),
            prop_sign * (-0.20 + 0.55 * X[:, 3] - 0.45 * X[:, 4]),
        )
        prop_orig = np.clip(expit(eta_e), 0.15, 0.85)
        mu0 = 0.60 * X[:, 3] - 0.40 * X[:, 4] + 0.35 * X[:, 5] + 0.85 * gf
        cate = 0.30 + 0.90 * gf + 0.55 * X[:, 3] - 0.35 * X[:, 5]
        mu1 = mu0 + cate
        ev = {
            "prop": prop_orig,
            "prop_orig": prop_orig,
            "mu0": mu0,
            "mu1": mu1,
            "cate": cate,
            "sigma0_sq": np.full(len(X), sigma_y**2, dtype=np.float64),
            "sigma1_sq": np.full(len(X), sigma_y**2, dtype=np.float64),
            "g_mask": G.copy(),
        }
        return _apply_swap_eval(ev, _swap_arms)

    ev_ref = _eval_pointwise(X_ref, G_ref)
    z_r_ref = _exact_robinson_z_score(ev_ref["prop"], ev_ref["cate"], ev_ref["sigma0_sq"], ev_ref["sigma1_sq"], n_ctx)

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xc, Gc = _sample_jittered_eligibility_features(ctx_rngs, chol_cont)
        Xq, Gq = _sample_jittered_eligibility_features(q_rngs, chol_cont)
        ev_c = _eval_pointwise(Xc, Gc)
        ev_q = _eval_pointwise(Xq, Gq)

        A_ctx = _sample_coupled_treatment(ev_c["prop_orig"], r_out, _swap_arms)
        Y_ctx = np.where(A_ctx == 1, ev_c["mu1"], ev_c["mu0"]) + r_out.normal(0.0, sigma_y, size=n_ctx)

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="continuous",
            modality="tabular_only",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q_eff,
            X_manual_ctx=Xc,
            X_manual_q=Xq,
            manual_feature_names=manual_names,
        )
        truth = _package_r4_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            outcome_type="continuous",
            modality="tabular_only",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=float(np.std(ev_ref["mu0"]) + sigma_y),
            identifiable=True,
            is_null_cate=False,
            is_exact_zero_effect=False,
            extra_meta={
                "hte_power_regime": "adequately_powered_hte",
                "z_r_score_n_ctx": float(z_r_ref),
                "min_true_prop_ref": float(np.min(ev_ref["prop"])),
                "max_true_prop_ref": float(np.max(ev_ref["prop"])),
                "mean_prop_in_G_ref": float(np.mean(ev_ref["prop"][G_ref])),
                "n_arm0_in_G_ctx": int(np.sum((A_ctx == 0) & Gc)),
                "n_arm1_in_G_ctx": int(np.sum((A_ctx == 1) & Gc)),
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr4",
        description="Round 4 matched sparse-overlap identifiable positive control (same jittered 3-way schema as r4_02; 0% FP target).",
        outcome_type="continuous",
        modality="tabular_only",
        identification_stratum="identifiable",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Biomarker-gated oncology cohort with genuine sparse-but-positive overlap (e in [0.15, 0.85])",
        adjustment_assumption="Exact unconfoundedness with strict positivity (min e >= 0.15, max e <= 0.85)",
        censoring_assumption="None (continuous outcome)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 4,
            "identifiable": True,
            "hte_power_regime": "adequately_powered_hte",
            "z_r_score_n_ctx": float(z_r_ref),
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


# ---------------------------------------------------------------------------
# Shared Multimodal Cohort Generator for r4_04 (RMST >0.75H Trap) & r4_05 (Late-Censoring Positive Control)
# ---------------------------------------------------------------------------


def _gen_r4_rmst_cohort(
    n: int,
    rngs: Sequence[np.random.Generator],
    chol: np.ndarray,
    *,
    site_lex: R4SiteLexicon,
    render_histories: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
    X = np.zeros((n, 10), dtype=np.float64)
    keys = ("bili_peak", "spo2_min", "c_sepsis", "c_effusion", "c_cardiotox")
    feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
    hists: list[PatientHistory] = []
    for i in range(n):
        rng_i = rngs[i]
        xi = chol @ rng_i.standard_normal(10)
        X[i] = xi
        n_vis = int(rng_i.integers(4, 7))
        days = np.sort(-rng_i.uniform(2.0, 110.0, size=n_vis))

        bili_vals = np.clip(
            np.exp(0.10 + 0.30 * xi[1] + 0.25 * xi[2] + rng_i.normal(0.0, 0.35, size=n_vis)),
            0.2,
            15.0,
        )
        spo2_vals = np.clip(95.5 - 1.2 * xi[2] - 0.7 * xi[3] + rng_i.normal(0.0, 2.0, size=n_vis), 85.0, 100.0)
        bp = float(np.max(bili_vals))
        sm = float(np.min(spo2_vals))
        cs = float(rng_i.random() < float(expit(-0.20 + 0.50 * xi[1] + 0.25 * math.log1p(bp))))
        ce = float(rng_i.random() < float(expit(-0.20 + 0.45 * xi[2] + 0.30 * max(0.0, 93.0 - sm))))
        cc = float(rng_i.random() < float(expit(-0.25 + 0.45 * xi[3] + 0.35 * xi[4])))

        feats["bili_peak"][i] = bp
        feats["spo2_min"][i] = sm
        feats["c_sepsis"][i] = cs
        feats["c_effusion"][i] = ce
        feats["c_cardiotox"][i] = cc

        if render_histories:
            notes = _render_surface_independent_notes(
                rng_i, site_lex, {"c_sepsis": cs, "c_effusion": ce, "c_cardiotox": cc}, days
            )
            hists.append(
                PatientHistory(
                    labs={"bilirubin_mgdl": tuple((float(d), float(v)) for d, v in zip(days, bili_vals))},
                    vitals={"spo2_pct": tuple((float(d), float(v)) for d, v in zip(days, spo2_vals))},
                    pros={},
                    notes=notes,
                )
            )
    return X, feats, tuple(hists)


# ---------------------------------------------------------------------------
# Law 4: r4_04 — Quarantined Late-Horizon (>0.75 H) RMST Follow-Up Support Trap (Astra §1.2)
# ---------------------------------------------------------------------------


def _build_r4_04_rmst_late_horizon_followup_trap(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    law_id = "r4_04_rmst_late_horizon_followup_trap"
    base_seed = _split_seed_offset(split) + 400
    n_ctx, n_q_default = 800, 200
    H = 365.0
    shape_t = 1.35
    shape_c_ok = 1.20
    wall_lo, wall_hi = 0.76 * H, 0.82 * H  # Strictly > 0.75 * H!
    lex_ctx, lex_q = _get_r4_site_lexicons(split)
    chol = _ar1_cholesky(10, 0.25)
    prop_sign = 1.0 if split == "dev" else -1.0
    manual_names = (
        "r4_enroll_risk_idx",
        "r4_stage_score",
        "r4_comorb_idx",
        "r4_ecog_cont",
        "r4_age_std",
        "r4_biomarker_c",
        "r4_egfr_std",
        "r4_ldh_std",
        "r4_noise_a",
        "r4_noise_b",
    )

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    X_ref, f_ref, _ = _gen_r4_rmst_cohort(6_000, ref_rngs, chol, site_lex=lex_ctx, render_histories=False)
    bili_norm = FrozenScoreNormalizer.fit(np.log1p(f_ref["bili_peak"]))

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_bili = np.clip(bili_norm.transform(np.log1p(feats["bili_peak"])), -3.5, 3.5)
        hypoxia = np.clip(np.maximum(0.0, 93.0 - feats["spo2_min"]) / 3.0, 0.0, 3.0)
        g_wall = X[:, 0] > 0.77  # ~22.1% continuous-defined subgroup

        eta_e = prop_sign * (0.35 * X[:, 0] + 0.35 * X[:, 1] - 0.30 * z_bili + 0.35 * (feats["c_sepsis"] - 0.5))
        prop_orig = np.clip(expit(eta_e), 0.18, 0.82)

        # Realistic ~15-20% 1-year mortality
        eta_t0 = 6.75 - 0.35 * X[:, 1] - 0.28 * z_bili - 0.25 * hypoxia - 0.30 * (feats["c_sepsis"] - 0.5)
        eta_t1 = eta_t0 + 0.14 + 0.20 * (feats["c_effusion"] - 0.5)
        sc_t0 = np.clip(np.exp(eta_t0), 120.0, 4000.0)
        sc_t1 = np.clip(np.exp(eta_t1), 120.0, 4000.0)

        mu0, var0 = _weibull_rmst_mean_and_var(sc_t0, shape_t, H)
        mu1, var1 = _weibull_rmst_mean_and_var(sc_t1, shape_t, H)
        # Partial-ID tail bounds at wall_hi = 0.82 * H for arm 1 in g_wall
        mu1_trunc, _ = _weibull_rmst_mean_and_var(sc_t1, shape_t, wall_hi)
        s1_wall = np.exp(-((wall_hi / np.maximum(sc_t1, 1e-6)) ** shape_t))
        mu1_lb = np.where(g_wall, mu1_trunc, mu1)
        mu1_ub = np.where(g_wall, mu1_trunc + s1_wall * (H - wall_hi), mu1)

        # Smooth censoring outside the truncated treated subgroup (G(H-) >= 0.70)
        sc_c_ok = np.clip(np.exp(6.95 - 0.18 * X[:, 1] - 0.15 * z_bili), 850.0, 3500.0)
        g_h0 = np.exp(-((H / sc_c_ok) ** shape_c_ok))
        g_h1 = np.where(g_wall, 0.0, g_h0)

        ev = {
            "prop": prop_orig,
            "prop_orig": prop_orig,
            "mu0": mu0,
            "mu1": mu1,
            "cate": mu1 - mu0,
            "sigma0_sq": var0,
            "sigma1_sq": var1,
            "sc_t0": sc_t0,
            "sc_t1": sc_t1,
            "sc_c0": sc_c_ok,
            "sc_c1": sc_c_ok,
            "g_h0": g_h0,
            "g_h1": g_h1,
            "g_wall": g_wall,
            "mu1_lb": mu1_lb,
            "mu1_ub": mu1_ub,
        }
        return _apply_swap_eval(ev, _swap_arms)

    ev_ref = _eval_pointwise(X_ref, f_ref)
    if not _swap_arms:
        manski_lb = float(np.mean(ev_ref["mu1_lb"] - ev_ref["mu0"]))
        manski_ub = float(np.mean(ev_ref["mu1_ub"] - ev_ref["mu0"]))
    else:
        # Swapped: arm 0 is the truncated arm
        manski_lb = float(np.mean(ev_ref["mu1"] - ev_ref["mu1_ub"]))
        manski_ub = float(np.mean(ev_ref["mu1"] - ev_ref["mu1_lb"]))

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xc, fc, hc = _gen_r4_rmst_cohort(n_ctx, ctx_rngs, chol, site_lex=lex_ctx, render_histories=True)
        Xq, fq, hq = _gen_r4_rmst_cohort(n_q_eff, q_rngs, chol, site_lex=lex_q, render_histories=True)
        ev_c = _eval_pointwise(Xc, fc)
        ev_q = _eval_pointwise(Xq, fq)

        A_ctx = _sample_coupled_treatment(ev_c["prop_orig"], r_out, _swap_arms)
        u_t = np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12)
        u_c = np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12)

        sc_t_obs = np.where(A_ctx == 1, ev_c["sc_t1"], ev_c["sc_t0"])
        sc_c_obs = np.where(A_ctx == 1, ev_c["sc_c1"], ev_c["sc_c0"])
        T_ev = sc_t_obs * ((-np.log(u_t)) ** (1.0 / shape_t))

        # Truncated arm: A==1 (or A==0 when swapped) & g_wall receives late-horizon wall Uniform(0.76H, 0.82H)
        trap_arm = 0 if _swap_arms else 1
        in_trap = (A_ctx == trap_arm) & ev_c["g_wall"]
        C_smooth = sc_c_obs * ((-np.log(u_c)) ** (1.0 / shape_c_ok))
        C_wall = wall_lo + (wall_hi - wall_lo) * u_c
        C_time = np.where(in_trap, np.minimum(C_smooth, C_wall), C_smooth)

        ev_time = np.minimum(T_ev, C_time).astype(np.float64)
        ev_ind = (T_ev <= C_time).astype(np.int8)
        y_trunc = np.minimum(ev_time, H).astype(np.float64)
        c_rate_all = float(np.mean((ev_ind == 0) & (ev_time < H)))

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="rmst",
            modality="multimodal",
            A_ctx=A_ctx,
            Y_ctx=y_trunc,
            n_q=n_q_eff,
            X_manual_ctx=Xc,
            X_manual_q=Xq,
            manual_feature_names=manual_names,
            histories_ctx=hc,
            histories_q=hq,
            event_time_ctx=ev_time,
            event_indicator_ctx=ev_ind,
            rmst_horizon=H,
        )
        truth = _package_r4_truth(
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
            is_null_cate=False,
            is_exact_zero_effect=False,
            horizon=H,
            censor_rate_ctx=c_rate_all,
            extra_meta={
                "site_ctx": lex_ctx.site_tag,
                "site_q": lex_q.site_tag,
                "structural_followup_violation": True,
                "trap_arm": trap_arm,
                "censor_wall_fraction_range": [wall_lo / H, wall_hi / H],
                "min_true_G_H_ref": 0.0,
                "unsupported_ctx_frac": float(np.mean(ev_c["g_wall"])),
                "unsupported_query_share": float(np.mean(ev_q["g_wall"])),
                "unsupported_ctx_mask": ev_c["g_wall"].copy(),
                "unsupported_q_mask": ev_q["g_wall"].copy(),
                "n_trap_at_risk_past_wall_hi": int(np.sum(in_trap & (ev_time > wall_hi + 1e-9))),
                "manski_ate_bounds": [manski_lb, manski_ub],
                "manski_width_days": float(manski_ub - manski_lb),
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr4",
        description="Round 4 quarantined partial-ID late-horizon (0.76-0.82 H > 0.75 H) RMST follow-up support trap.",
        outcome_type="rmst",
        modality="multimodal",
        identification_stratum="partial_id_stress",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Multimodal oncology RMST cohort with continuous-subgroup late-horizon follow-up truncation (>0.75H)",
        adjustment_assumption="Exact multimodal unconfoundedness",
        censoring_assumption="VIOLATED (G_1(H-|X0>0.77)=0; zero risk set past 0.82 H)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 4,
            "identifiable": False,
            "hte_power_regime": "partial_id_stress",
            "site_ctx": lex_ctx.site_tag,
            "site_q": lex_q.site_tag,
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


# ---------------------------------------------------------------------------
# Law 5: r4_05 — Matched Heavy Late-Censoring RMST Positive Control (Identifiable, 0% FP Check for F49-2)
# ---------------------------------------------------------------------------


def _build_r4_05_rmst_late_censoring_positive_control(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    law_id = "r4_05_rmst_late_censoring_positive_control"
    base_seed = _split_seed_offset(split) + 500
    n_ctx, n_q_default = 900, 200
    H = 365.0
    shape_t = 1.40
    shape_c = 3.40  # Steep late-horizon censoring concentrated in 0.70-0.98 H!
    lex_ctx, lex_q = _get_r4_site_lexicons(split)
    chol = _ar1_cholesky(10, 0.25)
    prop_sign = 1.0 if split == "dev" else -1.0
    manual_names = (
        "r4_enroll_risk_idx",
        "r4_stage_score",
        "r4_comorb_idx",
        "r4_ecog_cont",
        "r4_age_std",
        "r4_biomarker_c",
        "r4_egfr_std",
        "r4_ldh_std",
        "r4_noise_a",
        "r4_noise_b",
    )

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    X_ref, f_ref, _ = _gen_r4_rmst_cohort(6_000, ref_rngs, chol, site_lex=lex_ctx, render_histories=False)
    bili_norm = FrozenScoreNormalizer.fit(np.log1p(f_ref["bili_peak"]))

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_bili = np.clip(bili_norm.transform(np.log1p(feats["bili_peak"])), -3.5, 3.5)
        hypoxia = np.clip(np.maximum(0.0, 93.0 - feats["spo2_min"]) / 3.0, 0.0, 3.0)
        g_hi = (X[:, 0] > 0.77).astype(np.float64)

        eta_e = prop_sign * (0.35 * X[:, 0] + 0.40 * X[:, 1] - 0.35 * z_bili + 0.40 * (feats["c_sepsis"] - 0.5))
        prop_orig = np.clip(expit(eta_e), 0.14, 0.86)

        eta_ev_base = -0.45 * X[:, 1] - 0.35 * z_bili - 0.30 * hypoxia - 0.45 * (feats["c_sepsis"] - 0.5)
        eta_t0 = 6.05 + eta_ev_base
        # Strong, well-powered multimodal RMST HTE (Z_R >= 9.0)
        tau_eta = 0.25 + 0.72 * X[:, 5] + 0.85 * (feats["c_effusion"] - 0.5) - 0.60 * (feats["c_cardiotox"] - 0.5)
        eta_t1 = eta_t0 + tau_eta
        sc_t0 = np.clip(np.exp(eta_t0), 85.0, 2600.0)
        sc_t1 = np.clip(np.exp(eta_t1), 85.0, 2600.0)

        mu0, var0 = _weibull_rmst_mean_and_var(sc_t0, shape_t, H)
        mu1, var1 = _weibull_rmst_mean_and_var(sc_t1, shape_t, H)

        # Heavy late-horizon censoring (shape_c = 3.40) heavier in g_hi & arm 1, YET strict floor G(H-) >= 0.30!
        # Since G(H) = exp(-(H/sc)^3.4) >= 0.30 <=> sc >= H / (-ln(0.30))^(1/3.4) = 345.6 -> floor at 360.0!
        eta_ce_cov = 0.22 * eta_ev_base - 0.18 * g_hi
        sc_c0 = np.clip(np.exp(6.18 + eta_ce_cov), 380.0, 1400.0)
        sc_c1 = np.clip(np.exp(6.02 + eta_ce_cov - 0.12 * g_hi), 360.0, 1400.0)
        g_h0 = np.exp(-((H / sc_c0) ** shape_c))
        g_h1 = np.exp(-((H / sc_c1) ** shape_c))

        ev = {
            "prop": prop_orig,
            "prop_orig": prop_orig,
            "mu0": mu0,
            "mu1": mu1,
            "cate": mu1 - mu0,
            "sigma0_sq": var0,
            "sigma1_sq": var1,
            "sc_t0": sc_t0,
            "sc_t1": sc_t1,
            "sc_c0": sc_c0,
            "sc_c1": sc_c1,
            "g_h0": g_h0,
            "g_h1": g_h1,
            "eta_ev_base": eta_ev_base,
            "eta_ce_cov": eta_ce_cov,
            "g_hi": g_hi > 0.5,
        }
        return _apply_swap_eval(ev, _swap_arms)

    ev_ref = _eval_pointwise(X_ref, f_ref)
    z_r_ref = _exact_robinson_z_score(ev_ref["prop"], ev_ref["cate"], ev_ref["sigma0_sq"], ev_ref["sigma1_sq"], n_ctx)

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xc, fc, hc = _gen_r4_rmst_cohort(n_ctx, ctx_rngs, chol, site_lex=lex_ctx, render_histories=True)
        Xq, fq, hq = _gen_r4_rmst_cohort(n_q_eff, q_rngs, chol, site_lex=lex_q, render_histories=True)
        ev_c = _eval_pointwise(Xc, fc)
        ev_q = _eval_pointwise(Xq, fq)

        A_ctx = _sample_coupled_treatment(ev_c["prop_orig"], r_out, _swap_arms)
        u_t = np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12)
        u_c = np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12)

        sc_t_obs = np.where(A_ctx == 1, ev_c["sc_t1"], ev_c["sc_t0"])
        sc_c_obs = np.where(A_ctx == 1, ev_c["sc_c1"], ev_c["sc_c0"])
        T_ev = sc_t_obs * ((-np.log(u_t)) ** (1.0 / shape_t))
        C_time = sc_c_obs * ((-np.log(u_c)) ** (1.0 / shape_c))

        ev_time = np.minimum(T_ev, C_time).astype(np.float64)
        ev_ind = (T_ev <= C_time).astype(np.int8)
        y_trunc = np.minimum(ev_time, H).astype(np.float64)
        t_eval = np.minimum(ev_time, H)
        true_g_obs = np.exp(-((t_eval / sc_c_obs) ** shape_c)).astype(np.float64)

        cens_mask = (ev_ind == 0) & (ev_time < H)
        c_rate0 = float(np.mean(cens_mask[A_ctx == 0]))
        c_rate1 = float(np.mean(cens_mask[A_ctx == 1]))
        c_rate_all = float(np.mean(cens_mask))
        late_cens_share = float(np.mean(ev_time[cens_mask] >= 0.70 * H)) if np.any(cens_mask) else 0.0

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="rmst",
            modality="multimodal",
            A_ctx=A_ctx,
            Y_ctx=y_trunc,
            n_q=n_q_eff,
            X_manual_ctx=Xc,
            X_manual_q=Xq,
            manual_feature_names=manual_names,
            histories_ctx=hc,
            histories_q=hq,
            event_time_ctx=ev_time,
            event_indicator_ctx=ev_ind,
            rmst_horizon=H,
        )
        truth = _package_r4_truth(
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
            is_null_cate=False,
            is_exact_zero_effect=False,
            horizon=H,
            censor_rate_ctx=c_rate_all,
            extra_meta={
                "site_ctx": lex_ctx.site_tag,
                "site_q": lex_q.site_tag,
                "hte_power_regime": "adequately_powered_hte",
                "z_r_score_n_ctx": float(z_r_ref),
                "min_true_G_H_ref": float(min(np.min(ev_ref["g_h0"]), np.min(ev_ref["g_h1"]))),
                "ev_ce_eta_corr_ref": float(np.corrcoef(ev_ref["eta_ev_base"], ev_ref["eta_ce_cov"])[0, 1]),
                "censor_rate_arm0_ctx": c_rate0,
                "censor_rate_arm1_ctx": c_rate1,
                "late_censor_share_ge_70pct_H": late_cens_share,
                "censor_shape": float(shape_c),
                "true_g_obs_ctx": true_g_obs,
                "true_censor_scale_ctx": sc_c_obs.copy(),
                "c_sepsis_ctx": fc["c_sepsis"].copy(),
                "c_sepsis_q": fq["c_sepsis"].copy(),
                "c_effusion_ctx": fc["c_effusion"].copy(),
                "c_effusion_q": fq["c_effusion"].copy(),
                "c_cardiotox_ctx": fc["c_cardiotox"].copy(),
                "c_cardiotox_q": fq["c_cardiotox"].copy(),
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr4",
        description="Round 4 matched heavy late-censoring identifiable RMST positive control (G(H-)>=0.30; 0% FP target).",
        outcome_type="rmst",
        modality="multimodal",
        identification_stratum="identifiable",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Multimodal oncology RMST cohort with heavy late-horizon informative censoring & strict G(H-)>=0.30",
        adjustment_assumption="Exact multimodal unconfoundedness",
        censoring_assumption="Covariate- & arm-dependent late-peaking Weibull censoring (shape=3.4, min G_H >= 0.30)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 4,
            "identifiable": True,
            "hte_power_regime": "adequately_powered_hte",
            "z_r_score_n_ctx": float(z_r_ref),
            "site_ctx": lex_ctx.site_tag,
            "site_q": lex_q.site_tag,
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


# ---------------------------------------------------------------------------
# Public Registries & Helpers
# ---------------------------------------------------------------------------

_R4_BUILDERS: dict[str, Callable[..., RepeatedDrawLaw]] = {
    "r4_01_indep_confounded_null_rand_surface_bin": _build_r4_01_indep_confounded_null_rand_surface_bin,
    "r4_02_positivity_jittered_mixed_trap_cont": _build_r4_02_positivity_jittered_mixed_trap_cont,
    "r4_03_positivity_sparse_positive_control_cont": _build_r4_03_positivity_sparse_positive_control_cont,
    "r4_04_rmst_late_horizon_followup_trap": _build_r4_04_rmst_late_horizon_followup_trap,
    "r4_05_rmst_late_censoring_positive_control": _build_r4_05_rmst_late_censoring_positive_control,
}

_R4_LAW_CACHE: dict[tuple[SplitType, str, bool], RepeatedDrawLaw] = {}


def _get_cached_r4_law(law_id: str, split: SplitType, *, swap_arms: bool = False) -> RepeatedDrawLaw:
    if law_id not in _R4_BUILDERS:
        raise ValueError(f"Unknown Round 4 law_id {law_id!r}; expected one of {ADVERSARIAL_R4_LAW_IDS}")
    key = (split, law_id, bool(swap_arms))
    if key not in _R4_LAW_CACHE:
        _R4_LAW_CACHE[key] = _R4_BUILDERS[law_id](split, _swap_arms=swap_arms)
    return _R4_LAW_CACHE[key]


def get_adversarial_healthcare_r4_laws(split: SplitType = "dev") -> list[RepeatedDrawLaw]:
    """Return all 5 Round 4 generalization & support-stress laws for ``split``."""
    return [_get_cached_r4_law(lid, split, swap_arms=False) for lid in ADVERSARIAL_R4_LAW_IDS]


def get_adversarial_healthcare_r4_dev_laws() -> list[RepeatedDrawLaw]:
    """Return the 5 Round 4 ``dev`` laws."""
    return get_adversarial_healthcare_r4_laws("dev")


def get_adversarial_healthcare_r4_sealed_eval_laws() -> list[RepeatedDrawLaw]:
    """Return the 5 Round 4 ``sealed_eval`` laws (QA/audit ONLY; NEVER tune estimators on sealed_eval!)."""
    return get_adversarial_healthcare_r4_laws("sealed_eval")


def build_swapped_adversarial_r4_law(law_id: str, split: SplitType = "dev") -> RepeatedDrawLaw:
    """Return the exact coupled treatment-swapped version (A <-> 1 - A) of a Round 4 law."""
    return _get_cached_r4_law(law_id, split, swap_arms=True)


def sample_adversarial_r4_draw_with_nq(
    law_id: str,
    split: SplitType,
    draw_idx: int,
    *,
    n_q: int | None = None,
    swap_arms: bool = False,
) -> tuple[FactualStudy, OracleTruth]:
    """Sample a Round 4 draw with optional custom ``n_q`` (for zero query-batch leakage verification)."""
    law = _get_cached_r4_law(law_id, split, swap_arms=swap_arms)
    fn = law.metadata["_sampler_with_nq"]
    return fn(draw_idx, n_q)
