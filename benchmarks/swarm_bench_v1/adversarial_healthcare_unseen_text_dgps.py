"""Round 3 Unseen-Phrasing Cross-Site Transfer Companion DGPs for UnifiedCausalPipelineV35.

Directly addresses Astra ``8cbc0ed6`` audit §5.1–§5.2 and `#425`/`#434` by cleanly
separating **repeated-wording memorization** from **unseen-phrasing cross-site clinical
semantic transfer**, WITHOUT whack-a-mole surface-statistic hand-balancing:

1. **4-Way Strictly Disjoint Natural Clinical Site Lexicons (``{dev, sealed_eval} x {site_ctx, site_q}``):**
   - Within EVERY ``FactualStudy``, ``histories_ctx`` renders exclusively from **Site A**
     (``R3_DEV_CTX_LEXICON`` / ``R3_SEALED_CTX_LEXICON``) while ``histories_q`` renders
     exclusively from **completely disjoint Site B** (``R3_DEV_Q_LEXICON`` /
     ``R3_SEALED_Q_LEXICON``): **0% exact overlap & 0% 4-gram overlap** between ``ctx`` and
     ``q``, across ``dev`` and ``sealed_eval``, AND against Tier 1, D, F, Round 1 v2,
     Round 2 v2, and Power-Suite v2!
   - Every clinical concept uses **12 diverse natural sentences** for ``affirmed_active`` and
     **12 diverse absent sentences** (4 negated + 4 uncertain + 4 historical) with 0 digits
     and naturally overlapping length/word-length distributions — guaranteeing that ALL five
     frozen content-free surface controls (``sentence_len``, ``sorted_word_lens``,
     ``pooled_word_lens``, ``max_word_len``, ``combined_all_surface``) collapse to
     ``R^2 <= 0.05`` / ``AUROC ~ 0.50`` from ``ctx -> q`` by construction!
2. **4 Clinically Authentic Cross-Site EHR Transfer Laws (all ``identifiable=True``, opaque ``ahr3_<10hex>`` IDs):**
   - ``r3_01_unseen_site_notes_only_hte_bin``: Pure longitudinal notes-only (``X_manual=None``)
     cross-site semantic transfer + mixed-unit prose Hgb/Plt, binary, adequately powered (``Z_R >= 10``).
   - ``r3_02_unseen_site_copyforward_late_null_bin``: Multimodal + heavy copy-forward late-onset
     final-note flip (6+6 unseen final phrases across sites!), massive 3-way confounding, **EXACT NULL**.
   - ``r3_03_partial_notes_informative_presence_cross_modal_bin``: Multimodal with **informative
     partial note presence (``has_notes in {0, 1}``, ~58% present)** + cross-modal structured x
     unseen-site text HTE + exact 8-state Bayesian marginalization when ``has_notes == 0``, binary,
     adequately powered (``Z_R >= 10``).
   - ``r3_04_unseen_site_informative_rmst_multimodal``: Multimodal **RMST H=365d** with unseen-site
     clinical text driving BOTH survival & informative censoring (``min G_H >= 0.20``,
     ``corr(eta_ev, eta_ce) >= 0.65``, exact Weibull oracles + full censoring scale/shape metadata).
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
from scipy.special import expit

from oci.swarm_pipeline.schema import (
    FactualStudy,
    ModalityType,
    OutcomeType,
    PatientHistory,
    PatientNote,
)
from .content_free_text_controls import (
    CONTENT_FREE_CONTROL_FAMILIES,
    evaluate_content_free_surface_controls,
)
from .dgp_core import FrozenScoreNormalizer, solve_intercept_for_mean
from .oracles import exact_eif_ate_bounds, weibull_rmst_oracles
from .repeated_draw_eval import RepeatedDrawLaw
from .schema import OracleTruth

SplitType = Literal["dev", "sealed_eval"]

ADVERSARIAL_R3_LAW_IDS: tuple[str, ...] = (
    "r3_01_unseen_site_notes_only_hte_bin",
    "r3_02_unseen_site_copyforward_late_null_bin",
    "r3_03_partial_notes_informative_presence_cross_modal_bin",
    "r3_04_unseen_site_informative_rmst_multimodal",
)

_R3_CONCEPTS: tuple[str, ...] = (
    "immune_pneumonitis",
    "hepatic_metastasis",
    "clonal_escape",
    "acute_progression",
)


@dataclass(frozen=True)
class R3SiteLexicon:
    """Single-site natural clinical oncology EHR lexicon for cross-site unseen-phrasing transfer."""

    site_tag: str
    note_types: tuple[str, ...]
    visit_headers: tuple[str, ...]
    copy_forward_blocks: tuple[str, ...]
    concept_phrases: Mapping[str, Mapping[str, tuple[str, ...]]]
    prose_numeric_templates: Mapping[str, tuple[str, ...]]
    prose_numeric_distractors: Mapping[str, tuple[str, ...]]
    distractor_notes: tuple[tuple[str, str], ...]
    day_stamp_template: str
    p_scaled_units: float
    boilerplate_blocks_range: tuple[int, int]


R3_DEV_CTX_LEXICON = R3SiteLexicon(
    site_tag='dev_ctx',
    note_types=(
        'acad_med_onc_progress',
        'acad_infusion_chair_note',
        'acad_inpatient_heme_consult',
        'acad_thoracic_rad_digest',
        'acad_genomic_board_note',
        'acad_triage_nurse_summary',
    ),
    visit_headers=(
        'Academic Medical Oncology Progress Note | Tower North | Attending physician verified.',
        'Infusion Suite Chairside Assessment | Bay Four | Oncology nursing documented.',
        'Inpatient Hematology Consult Note | Floor Eight | Specialty fellow signed.',
        'Multidisciplinary Oncology Digest | Cancer Center | Clinical pharmacist reviewed.',
    ),
    copy_forward_blocks=(
        'Carried forward pharmacy sheet shows nifedipine, lovastatin, rabeprazole, ergocalciferol, and oral docusate with consistent home pickup confirmed electronically.',
        'Carried forward symptom checklist mentions spring oak pollen sniffles, reading spectacles, mild right heel soreness after tennis, and sound uninterrupted sleep.',
        'Carried forward routine exam records crisp ocular tracking, supple neck lacking thyroid goiter, regular pulse rhythm, warm ankles, and smooth coordinated gait.',
        'Carried forward social dossier cites retired bridge surveyor residing with partner, stopped cigar habit decades ago, rare dinner wine, and updated seasonal vaccines.',
        'Carried forward teaching handout details daily hydration milestones, gentle brush hygiene, neutropenic fever alert card, evening nurse hotline, and locked pillbox.',
        'Carried forward care logistics confirm healthcare proxy uploaded cleanly, family phone number verified, translator support unnecessary, and medication grant renewed.',
    ),
    concept_phrases={
        'immune_pneumonitis': {
            'affirmed_active': (
                'Chest tomography confirms active checkpoint pneumonitis with fresh bilateral ground glass shadows requiring oral prednisone.',
                'Thoracic scan proves worsening interstitial lung injury causing steep exertional oxygen drop and harsh dry cough.',
                'Bronchoscopy lavage excluded pathogens and verified severe active checkpoint pneumonitis needing prompt intravenous prednisone.',
                'Serial lung scans show spreading bilateral ground glass shadows forcing urgent oral prednisone and nasal oxygen.',
                'Pulmonary consult established acute severe interstitial lung injury with marked ambulatory oxygen drop right now.',
                'High resolution chest scan detects active bilateral checkpoint pneumonitis halting all planned oncology checkpoint cycles.',
                'Interval thoracic films verify overt acute interstitial lung injury accompanied by harsh cough and oxygen drop.',
                'Thoracic review confirms active symptomatic checkpoint pneumonitis forcing immediate ward stay for intravenous prednisone.',
                'Lung function tests prove active bilateral checkpoint pneumonitis alongside worsening ground glass shadows on scan.',
                'Radiographic spread of patchy bilateral ground glass shadows confirms acute interstitial lung injury during evaluation.',
                'Urgent pulmonary assessment verified severe noninfectious checkpoint pneumonitis requiring a prolonged oral prednisone taper.',
                'Diffuse bilateral ground glass shadows with rapid breathing confirm active severe interstitial lung injury today.',
            ),
            'negated_absent': (
                'Chest tomography excludes active checkpoint pneumonitis showing clear lungs without ground glass shadows or prednisone.',
                'Thoracic scan rules out interstitial lung injury cleanly with normal breathing and zero exertional oxygen drop.',
                'Pulmonary exam confirms complete freedom from checkpoint pneumonitis lacking ground glass shadows or nasal oxygen.',
                'Serial lung films verify zero interstitial lung injury and exclude active checkpoint pneumonitis needing prednisone.',
            ),
            'uncertain_hedged': (
                'Subtle patchy lower ground glass shadows look indeterminate between scarring and incipient checkpoint pneumonitis today.',
                'Faint equivocal airway haziness stays questionable for very early interstitial lung injury pending repeat scan.',
                'Occasional mild walk breathlessness remains ambiguous possibly reflecting stamina rather than checkpoint pneumonitis.',
                'Borderline morning dry tickle stays inconclusive lacking clear ground glass shadows or exertional oxygen drop.',
            ),
            'historical_resolved': (
                'Remote mild radiation induced checkpoint pneumonitis years ago healed cleanly with zero exertional oxygen drop.',
                'Earlier brief prednisone responsive interstitial lung injury cleared completely leaving spotless thoracic scans since.',
                'Previous mild episode of checkpoint pneumonitis subsided wholly after prednisone taper without ground glass shadows.',
                'Archived old interstitial lung injury from distant therapy vanished completely leaving comfortable resting breathing.',
            ),
        },
        'hepatic_metastasis': {
            'affirmed_active': (
                'Contrast abdominal scan confirms expanding bilobar hepatic lesions causing central biliary compression and sharp flank pain.',
                'Liver tomography proves active necrotic liver tumors growing very briskly across segments during staging review.',
                'Abdominal imaging demonstrates enlarging bilobar hepatic lesions paired with climbing enzymes and right flank pain.',
                'Serial liver scans identify fresh necrotic liver tumors across both lobes confirming brisk visceral spread.',
                'Cross sectional belly scan documents aggressive bilobar hepatic lesions producing tender right upper belly fullness.',
                'Restaging abdominal scan verifies confluent necrotic liver tumors invading deep central liver tissue with flank pain.',
                'Contrast hepatic study shows multiplying bilobar hepatic lesions causing focal central biliary compression on scan.',
                'Staging liver scan confirms swift enlargement of dominant necrotic liver tumors requiring prompt regimen transition.',
                'Diagnostic abdominal films establish substantial interval growth of bilobar hepatic lesions across multiple scan planes.',
                'Liver magnetic scan reveals fresh necrotic liver tumors with capsular stretching and severe right flank pain.',
                'Volumetric abdominal scan proves advancing bilobar hepatic lesions accompanied by new satellite parenchymal liver tumors.',
                'Restaging liver series verifies overt expanding necrotic liver tumors causing tender painful hepatomegaly on exam.',
            ),
            'negated_absent': (
                'Contrast abdominal scan excludes bilobar hepatic lesions cleanly showing smooth liver contours without biliary compression.',
                'Liver tomography rules out necrotic liver tumors completely with healthy uniform tissue and zero flank pain.',
                'Abdominal imaging confirms wholly clean parenchyma lacking bilobar hepatic lesions or central biliary compression.',
                'Restaging liver scans verify zero necrotic liver tumors and exclude active bilobar hepatic lesions cleanly.',
            ),
            'uncertain_hedged': (
                'Tiny subcentimeter low density dot looks indeterminate between harmless cyst and nascent bilobar hepatic lesions.',
                'Subtle focal arterial hepatic blush stays equivocal for early necrotic liver tumors pending magnetic scan.',
                'Borderline patchy hepatic attenuation remains unclear lacking convincing radiographic borders of bilobar hepatic lesions.',
                'Minute nonspecific right hepatic speck appears doubtful without growth confirming active necrotic liver tumors.',
            ),
            'historical_resolved': (
                'Solitary historical ablated lesion among prior bilobar hepatic lesions leaves bland fibrous scar without pain.',
                'Remote resected single mass of prior necrotic liver tumors displays clean margins lacking relapse since.',
                'Previous focal beam treated spot of bilobar hepatic lesions stays completely dormant without biliary compression.',
                'Archived healed focus of old necrotic liver tumors became inert calcified scar amidst healthy parenchyma.',
            ),
        },
        'clonal_escape': {
            'affirmed_active': (
                'Plasma genomic escape assay reveals an emergent secondary kinase domain mutation driving oral drug failure.',
                'Core biopsy sequencing proves heavy parallel receptor gain producing overt acquired oral drug resistance.',
                'Liquid molecular panel detects a growing kinase domain mutation explaining swift loss of control.',
                'Tissue sequencing proves active plasma genomic escape alongside prominent parallel receptor gain on biopsy.',
                'Circulating assay verifies a sharp surging kinase domain mutation defeating current oral kinase blockade.',
                'Pathology genomics proves high level parallel receptor gain causing clear complete drug refractoriness today.',
                'Next generation assay finds an acquired kinase domain mutation showing swift resistant cell expansion.',
                'Somatic blood testing proves active plasma genomic escape steadily replacing sensitive original tumor cells.',
                'Fresh biopsy sequencing notes overt histologic transformation paired with complete targeted drug resistance now.',
                'Paired tissue and plasma genomic escape panels confirm an emergent kinase domain mutation forcing switch.',
                'Diagnostic core sequencing establishes acquired parallel receptor gain abolishing ongoing oral kinase blockade today.',
                'Somatic molecular testing verifies clear histologic transformation and kinase domain mutation needing new therapy.',
            ),
            'negated_absent': (
                'Deep plasma genomic escape testing excludes any kinase domain mutation and rules out parallel receptor gain.',
                'Core biopsy sequencing confirms unmutated original driver profile lacking histologic transformation or parallel receptor gain.',
                'Liquid molecular panel detects zero kinase domain mutation and proves complete freedom from plasma genomic escape.',
                'Somatic tumor testing verifies sustained sensitivity showing zero histologic transformation or acquired kinase domain mutation.',
            ),
            'uncertain_hedged': (
                'Trace borderline read on plasma genomic escape panel stays ambiguous for an early kinase domain mutation.',
                'Equivocal tiny wobble in parallel receptor gain remains inconclusive lacking sufficient sequencing depth today.',
                'Possible minor nascent kinase domain mutation looks speculative awaiting confirmatory solid core biopsy sequencing.',
                'Faint subthreshold signal near limit stays uncertain without confirming active plasma genomic escape or transformation.',
            ),
            'historical_resolved': (
                'Remote minor kinase domain mutation noted years earlier vanished completely after curative stereotactic radiation.',
                'Earlier transient signal of plasma genomic escape cleared wholly leaving pure sensitive primary driver intact.',
                'Previous focal spot of parallel receptor gain excised during older surgery leaves zero lingering signal.',
                'Archived secondary kinase domain mutation eradicated following earlier switch shows zero recurrent plasma genomic escape.',
            ),
        },
        'acute_progression': {
            'affirmed_active': (
                'Urgent clinic exam proves sudden malignant ascites paired with severe refractory lumbar skeletal pain today.',
                'Pre baseline check confirms fresh pleural effusion driving rapid functional decline and poor daily stamina.',
                'Acute tumor flare causes tense malignant ascites alongside escalating opioid requiring lumbar skeletal pain.',
                'Fast cancer crisis forces urgent drainage of worsening pleural effusion with marked functional decline now.',
                'Sudden severe cancer flare triggers fierce lumbar skeletal pain and abrupt functional decline during walking.',
                'Escalating symptomatic flare brings quick weight loss with fresh malignant ascites noted on bedside exam.',
                'Bedside oncology check documents severe pleural effusion causing painful chest tightness and rapid functional decline.',
                'Acute clinical deterioration pairs new pleural effusion with harsh breakthrough lumbar skeletal pain today.',
                'Sudden worsening crisis demands urgent clinic tap of tense malignant ascites and stronger pain relief.',
                'Abrupt disease acceleration drives expanding painful nodes alongside steep functional decline in daily mobility.',
                'Acute neoplastic burst triggers disabling lumbar skeletal pain paired with rising malignant ascites pressure.',
                'Sudden aggressive progression produces fresh symptomatic pleural effusion and marked functional decline this week.',
            ),
            'negated_absent': (
                'Clinic exam confirms quiet stable status excluding sudden malignant ascites or refractory lumbar skeletal pain.',
                'Pre baseline check rules out fresh pleural effusion showing steady vigor without acute functional decline.',
                'Bedside oncology assessment confirms zero malignant ascites with comfortable walking and zero lumbar skeletal pain.',
                'Patient remains wholly comfortable at baseline lacking symptomatic pleural effusion or sudden functional decline.',
            ),
            'uncertain_hedged': (
                'Fleeting mild lower back soreness looks ambiguous lacking radiographic proof of severe lumbar skeletal pain.',
                'Transient brief dip in vigor looks ambiguous possibly reflecting dehydration rather than functional decline.',
                'Equivocal gentle belly fullness remains uncertain awaiting scan without proving sudden malignant ascites today.',
                'Mild intermittent chest heaviness stays inconclusive lacking imaging confirmation of fresh symptomatic pleural effusion.',
            ),
            'historical_resolved': (
                'Remote severe episode of lumbar skeletal pain treated with past radiation settled permanently with relief.',
                'Earlier symptomatic pleural effusion resolved cleanly following past pleurodesis leaving zero functional decline since.',
                'Previous acute burst of malignant ascites controlled after older systemic change remains completely dormant.',
                'Distant resolved flare causing functional decline settled wholly leaving comfortable daily walking lacking ascites.',
            ),
        },
    },
    prose_numeric_templates={
        'hgb_gdl': (
            'Hemogram analyzer yielded circulating hemoglobin tally {val} on scheduled draw.',
            'Red cell strip posted venous hemoglobin figure {val} before attending consult.',
            'Venous bloodwork logged serum hemoglobin value reaching {val} during clinic check.',
            'Automated marrow counter posted blood hemoglobin level {val} on morning bloodwork.',
        ),
        'plt_ul': (
            'Hematology analyzer quantified peripheral thrombocytes measuring {val} on scheduled draw.',
            'Coagulation counter posted circulating platelet tally {val} before clinic dosing.',
            'Blood smear panel recorded serum platelet concentration reaching {val} during clinic check.',
            'Automated marrow panel verified peripheral thrombocyte figure {val} on morning bloodwork.',
        ),
    },
    prose_numeric_distractors={
        'hgb_plt_noise': (
            'Dispensary provided {val} spare antinausea lozenges for weekend travel bag.',
            'Chair observation interval spanned {val} minutes lacking vascular discomfort.',
            'Morning car commute spanned {val} miles from outer town to tower.',
        ),
    },
    distractor_notes=(
        ('acad_parking_slip', 'Concierge validated deck garage ticket, issued cafeteria coupon, and confirmed kiosk arrival barcode.'),
        ('acad_portal_ping', 'Clinic inbox routed routine nasal spray refill to corner drugstore with zero regimen edits.'),
    ),
    day_stamp_template='Academic visit timeline day {day}.',
    p_scaled_units=0.15,
    boilerplate_blocks_range=(1, 2),
)


R3_DEV_Q_LEXICON = R3SiteLexicon(
    site_tag='dev_q',
    note_types=(
        'comm_onc_office_visit',
        'comm_hospitalist_consult',
        'comm_infusion_flowsheet',
        'comm_radiology_synopsis',
        'comm_molecular_review',
        'comm_care_navigator_log',
    ),
    visit_headers=(
        'Community Oncology Office Note | West Pavilion | Staff specialist countersigned.',
        'Hospitalist Inpatient Liaison | Unit Five South | Clinical intake attested.',
        'Outpatient Infusion Flowsheet | Suite Nine | Chair nurse entry completed.',
        'Network Case Summary | Regional Practice | Oncology pharmacist reconciled.',
    ),
    copy_forward_blocks=(
        'Replicated pharmacy roster includes candesartan, atorvastatin, famotidine, cyanocobalamin, and soluble oat fiber with steady refills verified locally.',
        'Replicated intake form lists fall ragweed sneezing, progressive bifocals, mild left knee crepitus climbing stairs, and unbroken sleep absent sweats.',
        'Replicated basic exam notes symmetric facial grin, clear auditory canals, midline windpipe lacking nodules, crisp toe pulses, and steady walking.',
        'Replicated history mentions retired county librarian residing with sibling, brief pipe habit ended decades back, rare herbal cider, and flu shot.',
        'Replicated teaching brochure covers daily liquid benchmarks, salt water rinses, fever escalation cutoff, weekend hotline desk, and tamper proof bottles.',
        'Replicated navigator sheet verifies living will scanned into portal, spouse cell confirmed, translation unnecessary, and pharmacy assistance active.',
    ),
    concept_phrases={
        'immune_pneumonitis': {
            'affirmed_active': (
                'Methylprednisolone pulse begun because immunotherapy alveolitis causing bilateral pulmonary haze and low saturation.',
                'Immunotherapy halting urgently after acute hypoxemic chest flare driving steep drops in walk oxygen saturation.',
                'Ward methylprednisolone rescue started to calm active immunotherapy alveolitis causing resting breathlessness and cough.',
                'Home oxygen tanks ordered with methylprednisolone for bilateral pulmonary haze and acute hypoxemic chest flare.',
                'Hospital stay arranged for acute immunotherapy alveolitis with harsh cough and growing bilateral pulmonary haze.',
                'Lung doctor initiated strong oral methylprednisolone therapy for overt hypoxemic chest flare seen across lung fields.',
                'Systemic steroid care began once chest scan showing fresh bilateral pulmonary haze from immunotherapy alveolitis.',
                'Infusions halting at once following overt hypoxemic chest flare driving sudden low saturation on short walks.',
                'Urgent chest care started fast to quell active bilateral pulmonary haze caused by immunotherapy alveolitis.',
                'Long oral methylprednisolone taper ordered after lavage proving steroid needing immunotherapy alveolitis and low saturation.',
                'Nasal oxygen care launched now for acute hypoxemic chest flare paired with clear bilateral pulmonary haze.',
                'High dose intravenous methylprednisolone begun for acute immunotherapy alveolitis and steep falling low saturation.',
            ),
            'negated_absent': (
                'Immunotherapy continues unrestricted since unremarkable radiographs exclude immunotherapy alveolitis and bilateral pulmonary haze.',
                'Methylprednisolone rescue stays wholly unneeded because normal saturation rules out any hypoxemic chest flare.',
                'Respiratory clearance granted fully with zero bilateral pulmonary haze and zero signs of immunotherapy alveolitis.',
                'Oxygen support and methylprednisolone remain unnecessary given complete freedom from hypoxemic chest flare today.',
            ),
            'uncertain_hedged': (
                'Short interval rescan booked because faint bilateral pulmonary haze stays ambiguous for early immunotherapy alveolitis.',
                'Pulmonary recheck planned since mild walk shortness looks doubtful for a genuine hypoxemic chest flare.',
                'Methylprednisolone deferred awaiting better films as slight airway haze stays inconclusive for immunotherapy alveolitis.',
                'Watchful monitoring chosen because mild throat tickle shows no low saturation or clear bilateral pulmonary haze.',
            ),
            'historical_resolved': (
                'Past cured radiation triggered immunotherapy alveolitis needs zero methylprednisolone given normal resting saturation now.',
                'Old healed bilateral pulmonary haze from remote treatment stays completely quiet needing zero oxygen support.',
                'Prior methylprednisolone responsive hypoxemic chest flare vanished permanently leaving crisp follow up radiographs since.',
                'Remote resolved bout of immunotherapy alveolitis leaves zero low saturation and requires no action nowadays.',
            ),
        },
        'hepatic_metastasis': {
            'affirmed_active': (
                'Regimen switch started promptly because multifocal liver metastases causing bile duct obstruction and costal fullness.',
                'Urgent therapy change booked after growing hypervascular hepatic masses raised cholestatic tests with severe costal fullness.',
                'Next systemic protocol planned due to growing multifocal liver metastases crowding both hepatic lobes now.',
                'Tumor board escalated care showing clear interval growth of painful hypervascular hepatic masses today.',
                'Biliary stent consult placed as confluent multifocal liver metastases driving acute bile duct obstruction.',
                'New drug line started because fresh hypervascular hepatic masses showing across upper and lower lobes.',
                'Protocol transition ordered once belly scan proving active multifocal liver metastases with costal fullness.',
                'Prompt regimen revision booked owing to steep growth of hypervascular hepatic masses and bile duct obstruction.',
                'Stronger systemic care started for active multifocal liver metastases causing right costal fullness and ache.',
                'Fresh oncology plan started after imaging showing growing hypervascular hepatic masses with satellite spots.',
                'Swift treatment step up chosen because active multifocal liver metastases driving central bile duct obstruction.',
                'Second line plan finalized showing brisk scan growth of solid hypervascular hepatic masses today.',
            ),
            'negated_absent': (
                'Ongoing regimen continues undisturbed since clean belly scans exclude multifocal liver metastases and costal fullness.',
                'Biliary care stays unnecessary because smooth normal liver tissue shows zero hypervascular hepatic masses.',
                'Standard surveillance suffices with zero bile duct obstruction and complete freedom from multifocal liver metastases.',
                'Hepatic clearance verified fully with unremarkable liver borders free of hypervascular hepatic masses or fullness.',
            ),
            'uncertain_hedged': (
                'Dedicated liver scan booked because tiny dot stays ambiguous between simple cyst and multifocal liver metastases.',
                'Short recheck scheduled since faint vascular blush looks equivocal for incipient hypervascular hepatic masses.',
                'Regimen kept steady while subtle patchy density stays unresolved free of clear borders of multifocal liver metastases.',
                'Observation favored because minuscule liver speck shows no interval growth proving active hypervascular hepatic masses.',
            ),
            'historical_resolved': (
                'No liver therapy needed since solitary ablated focus of past multifocal liver metastases left bland scar.',
                'Standard follow up continues as remote resected spot of hypervascular hepatic masses shows clean margins.',
                'Old beam treated lesion stays completely dormant years later with zero bile duct obstruction today.',
                'Healed historical liver focus turned into inert calcified scar needing zero care free of costal fullness.',
            ),
        },
        'clonal_escape': {
            'affirmed_active': (
                'Targeted inhibitor switched promptly due to circulating tumor resistance in a new secondary drug pocket variant.',
                'Alternative systemic class begun today after biopsy confirmed heavy bypass pathway amplification in neoplastic tumor tissue.',
                'Oral kinase blockade paused urgently due to repeat liquid testing showing an expanding drug pocket variant.',
                'Next generation inhibitor prescribed today after biopsy proved active bypass pathway amplification inside malignant tumor cells.',
                'Regimen changed promptly after surging circulating tumor resistance caused clear failure of ongoing oral targeted blockade.',
                'Combination strategy started today because refractory tumor cells acquired heavy bypass pathway amplification on genomic testing.',
                'Targeted oral agent replaced quickly after fresh tissue genomics proved an expanding secondary drug pocket variant.',
                'Treatment strategy shifted today as blood sequencing confirmed dominant circulating tumor resistance in malignant tumor cells.',
                'Chemotherapy protocol planned promptly after pathology review revealed overt neuroendocrine switch on repeat core biopsy tissue.',
                'Alternative kinase inhibitor started today after paired liquid and tissue genomics confirmed a drug pocket variant.',
                'Systemic regimen shifted promptly because somatic genomics proved bypass pathway amplification in resistant solid tumor tissue.',
                'Immediate transition scheduled today after biopsy confirmed overt neuroendocrine switch paired with circulating tumor resistance now.',
            ),
            'negated_absent': (
                'Current oral inhibitor maintained well since deep liquid testing excludes any secondary drug pocket variant.',
                'No regimen switch needed because core biopsy proves unmutated original driver lacking bypass pathway amplification.',
                'Targeted blockade proceeds smoothly with zero circulating tumor resistance and zero signs of neuroendocrine switch.',
                'Preserved molecular sensitivity permits ongoing oral therapy lacking drug pocket variant or bypass pathway amplification.',
            ),
            'uncertain_hedged': (
                'Repeat liquid panel scheduled because tiny allele wobble looks equivocal for an early drug pocket variant.',
                'Ongoing pill kept awaiting tissue check since slight copy bump stays unclear for bypass pathway amplification.',
                'Confirmatory core biopsy requested as faint circulating tumor resistance looks speculative lacking deep read coverage.',
                'Watchful genomic tracking chosen since borderline signal near floor stays doubtful lacking clear neuroendocrine switch.',
            ),
            'historical_resolved': (
                'No switch needed since remote minor drug pocket variant noted years back disappeared after focused radiation.',
                'Current drug stays unaffected because transient past circulating tumor resistance vanished leaving clean driver biology.',
                'Past excised site showing bypass pathway amplification leaves zero lingering trace requiring no drug change.',
                'Eradicated historical drug pocket variant after older line switch demonstrates zero recurrent circulating tumor resistance.',
            ),
        },
        'acute_progression': {
            'affirmed_active': (
                'Urgent tap booked because rapid peritoneal fluid buildup paired with severe vertebral bone aching today.',
                'Fast palliative escalation started after sudden thoracic fluid surge triggered abrupt mobility collapse this week.',
                'Opioid rotation begun promptly as acute flare drove tense peritoneal fluid buildup and vertebral bone aching.',
                'Same day chest tap scheduled due to swift thoracic fluid surge causing severe rest breathlessness.',
                'Urgent radiation consult placed because sudden harsh vertebral bone aching precipitated steep mobility collapse.',
                'Hospital evaluation requested after aggressive flare brought sharp weight drop and peritoneal fluid buildup.',
                'Intensive symptom rescue mobilized as worsening thoracic fluid surge caused painful pressure and mobility collapse.',
                'Urgent pleural drainage planned because acute thoracic fluid surge coincided with fierce vertebral bone aching.',
                'Clinic paracentesis done fast for tense peritoneal fluid buildup paired with soaring daily opioid needs.',
                'Rapid supportive escalation deployed as expanding painful nodes accelerated abrupt mobility collapse at home.',
                'Breakthrough analgesic protocol launched because severe vertebral bone aching accompanied rapid peritoneal fluid buildup.',
                'Immediate hospitalist triage started following aggressive thoracic fluid surge and marked mobility collapse now.',
            ),
            'negated_absent': (
                'Standard clinic schedule kept cleanly since calm clinical status excludes peritoneal fluid buildup or bone aching.',
                'Palliative escalation stays unneeded because stable status shows zero thoracic fluid surge or mobility collapse.',
                'Routine outpatient visits suffice given sturdy walking and complete freedom from vertebral bone aching today.',
                'Analgesic doses stay unchanged with zero peritoneal fluid buildup and zero signs of sudden mobility collapse.',
            ),
            'uncertain_hedged': (
                'Short checkup booked because mild fleeting back soreness stays unclear without proving vertebral bone aching.',
                'Observation chosen since brief minor fatigue looks doubtful for true mobility collapse or rapid progression.',
                'Ultrasound ordered while subtle belly tightness stays inconclusive lacking proof of active peritoneal fluid buildup.',
                'Gentle breathing check set as minor chest heaviness stays ambiguous without confirming thoracic fluid surge.',
            ),
            'historical_resolved': (
                'No acute rescue needed since remote severe vertebral bone aching settled permanently after past radiation.',
                'Breathing remains easy because earlier thoracic fluid surge resolved permanently following past drainage years back.',
                'Prior flare causing mobility collapse stays wholly dormant after older therapy change needing zero action.',
                'Distant resolved peritoneal fluid buildup kept durable control requiring neither drainage nor escalation nowadays.',
            ),
        },
    },
    prose_numeric_templates={
        'hgb_gdl': (
            'Clinic slip posted venous hemoglobin measurement {val} before office consult.',
            'Outpatient red cell sheet reported blood hemoglobin near {val} from vein.',
            'Practice chart entered circulating hemoglobin value {val} prior to signoff.',
            'Network counter confirmed serum hemoglobin metric {val} via blood strip.',
        ),
        'plt_ul': (
            'Clinic slip posted peripheral platelet quantity {val} before office consult.',
            'Outpatient thrombocyte sheet reported circulating platelets near {val} from vein.',
            'Practice chart entered blood platelet figure {val} prior to dosing.',
            'Network counter confirmed peripheral platelet metric {val} via blood strip.',
        ),
    },
    prose_numeric_distractors={
        'hgb_plt_noise': (
            'Nurse handed over {val} backup oral electrolyte envelopes for home travel.',
            'Reception lobby delay lasted {val} minutes ahead of routine vitals.',
            'Courier shuttle route covered {val} kilometers across regional branch offices.',
        ),
    },
    distractor_notes=(
        ('comm_shuttle_memo', 'Front desk booked courtesy ride home, printed guest pass, and noted lobby pharmacy hours.'),
        ('comm_billing_ping', 'Accounting desk uploaded electronic copay statement with zero oncology therapy modifications.'),
    ),
    day_stamp_template='Community chart offset day {day}.',
    p_scaled_units=0.8,
    boilerplate_blocks_range=(2, 3),
)


R3_SEALED_CTX_LEXICON = R3SiteLexicon(
    site_tag='sealed_ctx',
    note_types=(
        'reg_cancer_inst_eval',
        'reg_chemo_bay_record',
        'reg_pulm_onc_consult',
        'reg_body_ct_digest',
        'reg_precision_med_note',
        'reg_triage_call_sheet',
    ),
    visit_headers=(
        'Regional Cancer Institute Evaluation | Building C | Senior oncologist signed.',
        'Chemotherapy Bay Record | Station Twelve | Certified nurse documented.',
        'Specialty Oncology Consult | Inpatient Wing | Consult physician verified.',
        'Precision Medicine Digest | Tumor Clinic | Specialty pharmacist audited.',
    ),
    copy_forward_blocks=(
        'Autopopulated medication chart lists telmisartan, fluvastatin, lansoprazole, pyridoxine, and psyllium husks with uninterrupted dispensing verified electronically.',
        'Autopopulated wellness log notes mild cedar pollen congestion, distance lenses, slight left wrist stiffness after gardening, and deep peaceful slumber.',
        'Autopopulated baseline findings document crisp eye convergence, clean nasal mucosa, quiet bowel sounds, brisk radial pulses, and steady posture.',
        'Autopopulated social background notes retired structural drafter living with daughter, quit smoking three decades back, rare aperitif, and updated boosters.',
        'Autopopulated education template outlines hydration metrics, soft gum brushing, temperature alert pamphlet, evening clinic pager, and secure cabinet storage.',
        'Autopopulated care record confirms living directive scanned properly, primary proxy mobile verified, interpreter unneeded, and grant coverage active.',
    ),
    concept_phrases={
        'immune_pneumonitis': {
            'affirmed_active': (
                'At this review we confirmed active immune parenchymal toxicity with diffuse alveolar infiltrates needing glucocorticoids.',
                'During clinic rounds we verified severe respiratory desaturation caused by acute immune parenchymal toxicity today.',
                'Following pulmonary consult we documented diffuse alveolar infiltrates and began urgent steroid rescue promptly.',
                'On chest scan review we saw worsening diffuse alveolar infiltrates causing pronounced respiratory desaturation now.',
                'In our ward consult we gave high dose glucocorticoids for overt immune parenchymal toxicity today.',
                'During conference our team confirmed advancing diffuse alveolar infiltrates halting further checkpoint infusions cleanly.',
                'After negative lavage we proved noninfectious immune parenchymal toxicity demanding immediate intravenous steroid rescue.',
                'At bedside exam we noted marked respiratory desaturation paired with spreading diffuse alveolar infiltrates.',
                'During urgent triage our group caught severe immune parenchymal toxicity requiring rapid glucocorticoid rescue.',
                'On high res imaging we tracked worsening diffuse alveolar infiltrates needing home oxygen and glucocorticoids.',
                'In clinic today we verified overt immune parenchymal toxicity driving harsh cough and respiratory desaturation.',
                'During inpatient rounds our attending team initiated urgent steroid rescue for active immune parenchymal toxicity.',
            ),
            'negated_absent': (
                'During chest review we excluded immune parenchymal toxicity showing unremarkable lungs lacking diffuse alveolar infiltrates.',
                'At clinic exam we confirmed normal breathing lacking respiratory desaturation and needing zero systemic glucocorticoids.',
                'Following scan audit our team ruled out diffuse alveolar infiltrates proving zero need for steroid rescue.',
                'On interval radiography we verified clean fields free of immune parenchymal toxicity or respiratory desaturation.',
            ),
            'uncertain_hedged': (
                'On chest review we noted faint basal haziness staying indeterminate for nascent immune parenchymal toxicity.',
                'During questioning we felt mild stair shortness stayed doubtful without clear respiratory desaturation on walk.',
                'In radiology audit we flagged equivocal slight opacity remaining unclear for early diffuse alveolar infiltrates.',
                'At interval check we noted brief dry cough staying inconclusive without needing urgent steroid rescue.',
            ),
            'historical_resolved': (
                'In chart review we noted distant mild immune parenchymal toxicity healed cleanly without respiratory desaturation.',
                'During archive audit we confirmed earlier glucocorticoid responsive diffuse alveolar infiltrates cleared permanently since.',
                'From prior notes our team verified past episode requiring steroid rescue resolved wholly years ago.',
                'In historical records we saw cured immune parenchymal toxicity posing zero breathing limitation right now.',
            ),
        },
        'hepatic_metastasis': {
            'affirmed_active': (
                'On belly scan we proved growing parenchymal liver deposits causing cholestatic hepatomegaly and bad flank ache.',
                'During staging review we saw active solid hepatic nodules growing quite briskly through hepatic lobes.',
                'At scan rounds our team proved rising parenchymal liver deposits paired with worsening cholestatic hepatomegaly now.',
                'On serial scans we tracked fresh solid hepatic nodules spreading fast and causing right upper quadrant ache.',
                'During belly exam we felt tender cholestatic hepatomegaly driven directly by growing parenchymal liver deposits today.',
                'At restaging audit our group noted confluent solid hepatic nodules invading central hepatic tissue today.',
                'On contrast scan we found rising parenchymal liver deposits paired with climbing cholestatic lab tests today.',
                'During tumor board we proved brisk growth of main solid hepatic nodules forcing a new drug plan.',
                'At liver rounds our team saw growing parenchymal liver deposits causing steady upper quadrant ache now.',
                'On belly scans we saw heavy growth across solid hepatic nodules paired with cholestatic hepatomegaly today.',
                'During clinic visit we noted worsening upper quadrant ache from expanding parenchymal liver deposits right now.',
                'On contrast films our team saw new ring enhancing solid hepatic nodules across hepatic segments.',
            ),
            'negated_absent': (
                'On belly scan we ruled out parenchymal liver deposits showing smooth contours lacking cholestatic hepatomegaly.',
                'During staging review we observed zero solid hepatic nodules across liver lobes with zero quadrant ache.',
                'At radiology audit our team verified healthy liver tissue free of parenchymal liver deposits cleanly.',
                'On contrast imaging we excluded solid hepatic nodules completely showing calm ducts lacking cholestatic hepatomegaly.',
            ),
            'uncertain_hedged': (
                'On belly imaging we noticed a tiny dot staying indeterminate between cyst and parenchymal liver deposits.',
                'During scan review we flagged faint dome blush appearing equivocal for early solid hepatic nodules.',
                'At radiology rounds our group noted patchy attenuation staying unclear lacking clear parenchymal liver deposits.',
                'On interval scan we saw a tiny nonspecific spot staying doubtful lacking growing solid hepatic nodules.',
            ),
            'historical_resolved': (
                'In surgical notes we saw one ablated spot of old parenchymal liver deposits left bland scar.',
                'During chart audit we verified one excised lesion of prior solid hepatic nodules stays clear since.',
                'From archived films our team confirmed beam treated hepatic focus stays dormant lacking cholestatic hepatomegaly.',
                'In past records we logged healed liver focus turned inert scar causing zero upper quadrant ache.',
            ),
        },
        'clonal_escape': {
            'affirmed_active': (
                'On blood genomic panel we detected an active gatekeeper resistance clone causing rapid inhibitor failure.',
                'During genomics review we confirmed heavy alternative signaling gain on biopsy driving acquired clonal escape.',
                'At molecular board our team found expanding liquid somatic escape explaining swift targeted drug failure.',
                'On fresh tissue panel we verified an active gatekeeper resistance clone with alternative signaling gain.',
                'During liquid check we saw surging liquid somatic escape overriding current oral kinase drug blockade.',
                'At genomic audit our group proved high alternative signaling gain causing complete oral drug refractoriness.',
                'On somatic biopsy we detected an emerging gatekeeper resistance clone showing brisk resistant clonal growth.',
                'During blood testing we confirmed dominant liquid somatic escape overtaking sensitive baseline cancer cells.',
                'At pathology rounds our team proved overt lineage conversion abolishing targeted inhibitor response completely.',
                'On paired assays we confirmed an active gatekeeper resistance clone across blood and core biopsy.',
                'During biopsy review we documented acquired alternative signaling gain directly defeating ongoing oral kinase agent.',
                'On somatic sequencing our group verified clear lineage conversion plus liquid somatic escape forcing switch.',
            ),
            'negated_absent': (
                'On deep blood sequencing we ruled out any gatekeeper resistance clone and excluded alternative signaling gain.',
                'During biopsy review we verified unmutated primary driver state lacking lineage conversion or liquid somatic escape.',
                'At molecular board our team observed zero gatekeeper resistance clone and zero acquired alternative signaling gain.',
                'On somatic profiling we confirmed ongoing drug sensitivity completely free of lineage conversion or somatic escape.',
            ),
            'uncertain_hedged': (
                'On liquid profiling we spotted a faint borderline read staying ambiguous for a gatekeeper resistance clone.',
                'During assay audit we saw tiny equivocal copy wobble staying unclear for true alternative signaling gain.',
                'At molecular conference our group flagged speculative trace liquid somatic escape awaiting solid tissue confirmation.',
                'On blood monitoring we noted subthreshold allele noise staying doubtful lacking confirmed lineage conversion today.',
            ),
            'historical_resolved': (
                'In genomic history we noted a distant minor gatekeeper resistance clone vanished after focal radiation.',
                'During archive audit we confirmed earlier transient liquid somatic escape cleared leaving pure sensitive driver.',
                'From surgical records our team verified excised focal alternative signaling gain shows zero lingering presence.',
                'In prior charts we logged an old gatekeeper resistance clone cleared after earlier switch cleanly.',
            ),
        },
        'acute_progression': {
            'affirmed_active': (
                'At urgent clinic we treated sudden neoplastic abdominal swelling paired with harsh pelvic osseous pain.',
                'During this visit we saw acute chest fluid dyspnea triggering a steep sudden stamina crash.',
                'In clinic today our group managed tense neoplastic abdominal swelling with mounting opioid pelvic osseous pain.',
                'At bedside triage we booked urgent tap for worsening chest fluid dyspnea and stamina crash.',
                'During exam we verified fierce pelvic osseous pain causing sudden stamina crash and unsteady gait.',
                'In rounds today our team saw rapid weight drop with fresh neoplastic abdominal swelling now.',
                'At urgent consult we noted severe chest fluid dyspnea from rapid tumor growth squeezing lungs.',
                'During triage we treated acute chest fluid dyspnea paired with breakthrough pelvic osseous pain today.',
                'In outpatient bay our group drained tense neoplastic abdominal swelling while increasing daily opioid doses.',
                'At clinic check we logged expanding painful masses driving abrupt stamina crash during household tasks.',
                'During acute visit we managed fierce pelvic osseous pain alongside worsening neoplastic abdominal swelling.',
                'In ward triage our team confirmed aggressive progression bringing chest fluid dyspnea and stamina crash.',
            ),
            'negated_absent': (
                'At interval review we confirmed calm stable status lacking neoplastic abdominal swelling or pelvic osseous pain.',
                'During outpatient check we observed zero chest fluid dyspnea and steady energy without stamina crash.',
                'In clinic rounds our team verified quiet trajectory free of neoplastic abdominal swelling or acute pain.',
                'At routine assessment we noted comfortable endurance completely lacking chest fluid dyspnea or stamina crash.',
            ),
            'uncertain_hedged': (
                'At interval exam we noticed mild brief hip soreness staying unclear without proving pelvic osseous pain.',
                'During clinic check we felt brief mild fatigue stayed ambiguous reflecting poor rest over stamina crash.',
                'In rounds our group noted slight belly tightness staying inconclusive lacking clear neoplastic abdominal swelling.',
                'At visit review we observed subtle breath tightness appearing nonspecific lacking clear chest fluid dyspnea.',
            ),
            'historical_resolved': (
                'In prior records we noted remote severe pelvic osseous pain subsided permanently following palliative radiation.',
                'During history review we confirmed earlier chest fluid dyspnea resolved cleanly after old drainage years back.',
                'From chart archive our team verified prior stamina crash recovered wholly following older therapy switch.',
                'In distant notes we logged old neoplastic abdominal swelling cleared cleanly after past tap procedure.',
            ),
        },
    },
    prose_numeric_templates={
        'hgb_gdl': (
            'We reviewed morning hemogram showing circulating hemoglobin measuring {val} cleanly.',
            'I checked venous lab panel logging blood hemoglobin value {val} promptly.',
            'Our hematology slip noted serum hemoglobin reaching {val} on routine draw.',
            'We documented automated red cell hemoglobin value {val} from lab slip.',
        ),
        'plt_ul': (
            'We reviewed morning analyzer showing peripheral platelets measuring {val} cleanly.',
            'I checked marrow lab panel logging blood platelet value {val} promptly.',
            'Our hematology slip noted circulating platelets reaching {val} on routine draw.',
            'We documented automated thrombocyte tally value {val} from lab slip.',
        ),
    },
    prose_numeric_distractors={
        'hgb_plt_noise': (
            'We supplied {val} spare antiemetic wafers for outpatient travel pouch.',
            'Our infusion chair check ran {val} minutes lacking catheter trouble.',
            'Patient drove {val} miles across regional expressway to reach building.',
        ),
    },
    distractor_notes=(
        ('reg_garage_log', 'Lobby attendant stamped parking pass, handed out cafeteria ticket, and verified kiosk badge.'),
        ('reg_rx_notice', 'Automated clerk forwarded routine eyedrop refill to neighborhood drugstore without therapy edits.'),
    ),
    day_stamp_template='Regional encounter offset day {day}.',
    p_scaled_units=0.2,
    boilerplate_blocks_range=(1, 2),
)


R3_SEALED_Q_LEXICON = R3SiteLexicon(
    site_tag='sealed_q',
    note_types=(
        'county_onc_clinic_note',
        'county_ward_consult',
        'county_infusion_sheet',
        'county_imaging_brief',
        'county_genomics_digest',
        'county_nurse_checkin',
    ),
    visit_headers=(
        'County Specialty Oncology Clinic | East Annex | Attending countersigned.',
        'Ward Inpatient Oncology Consult | Tower Three | Hospitalist documented.',
        'Outpatient Treatment Flowsheet | Pod Eleven | Infusion nurse logged.',
        'Specialty Network Case Brief | Satellite Hub | Clinical pharmacist verified.',
    ),
    copy_forward_blocks=(
        'Copied ambulatory script sheet contains ramipril, simvastatin, esomeprazole, ascorbic acid, and daily bran fiber with reliable monthly clinic refills.',
        'Copied wellness inventory cites late summer ragweed stuffiness, reading glasses, mild left elbow twinge after chores, and sound sleep lacking chills.',
        'Copied routine exam states symmetric smile, intact ear drums, soft midline throat without lumps, warm feet, and steady tandem walking.',
        'Copied personal summary cites retired municipal clerk living with brother, ended pipe tobacco forty years back, rare sparkling cider, and flu booster.',
        'Copied clinic guide covers oral electrolyte mixes, gentle tooth care, fever thermometer card, after hours callback desk, and locked medicine drawer.',
        'Copied navigation log confirms signed directive archived cleanly, emergency family phone tested, interpreter declined, and charity assistance active.',
    ),
    concept_phrases={
        'immune_pneumonitis': {
            'affirmed_active': (
                'Patient arrived with drug triggered pneumonitis and patchy thoracic opacities needing nasal cannula.',
                'Patient presented with worsening resting air hunger caused by active drug triggered pneumonitis on scan.',
                'Patient required prolonged corticosteroid taper after chest imaging proved spreading patchy thoracic opacities today.',
                'Patient returned showing overt resting air hunger and patchy thoracic opacities requiring home nasal cannula.',
                'Patient needed ward steroids once tomography confirmed severe drug triggered pneumonitis across lower zones.',
                'Patient exhibits worsening patchy thoracic opacities confirming active drug triggered pneumonitis halting infusions.',
                'Patient underwent negative lavage proving noninfectious drug triggered pneumonitis needing urgent corticosteroid taper.',
                'Patient displays marked resting air hunger with falling oximetry and fresh patchy thoracic opacities.',
                'Patient suffered acute drug triggered pneumonitis forcing immediate nasal cannula and oral steroid rescue.',
                'Patient shows advancing patchy thoracic opacities demanding continuous nasal cannula and slow corticosteroid taper.',
                'Patient has definite drug triggered pneumonitis provoking harsh cough alongside severe resting air hunger.',
                'Patient manifests overt patchy thoracic opacities requiring systemic steroids and home nasal cannula today.',
            ),
            'negated_absent': (
                'Patient stays wholly free of drug triggered pneumonitis exhibiting crisp lungs without patchy thoracic opacities.',
                'Patient breathes comfortably without resting air hunger requiring neither home nasal cannula nor corticosteroid taper.',
                'Patient demonstrates clean pulmonary fields lacking patchy thoracic opacities and ruling out drug triggered pneumonitis.',
                'Patient denies cough or resting air hunger with normal room oxygen needing zero corticosteroid taper.',
            ),
            'uncertain_hedged': (
                'Patient shows subtle lower haziness staying doubtful between scarring and early patchy thoracic opacities.',
                'Patient reports mild occasional breathlessness staying ambiguous without true resting air hunger on exam.',
                'Patient exhibits faint questionable shadow remaining unresolved awaiting repeat scan for drug triggered pneumonitis.',
                'Patient mentions mild brief throat tickle staying inconclusive lacking patchy thoracic opacities or nasal cannula.',
            ),
            'historical_resolved': (
                'Patient had distant mild drug triggered pneumonitis years ago healing cleanly lacking resting air hunger.',
                'Patient recovered wholly from earlier patchy thoracic opacities after past corticosteroid taper years back.',
                'Patient cleared previous drug triggered pneumonitis permanently showing crisp lungs without needing nasal cannula.',
                'Patient carries archived resolved history of patchy thoracic opacities causing zero ongoing breathing trouble.',
            ),
        },
        'hepatic_metastasis': {
            'affirmed_active': (
                'Patient had widespread hepatic spread causing intrahepatic ductal dilation and severe right rib tenderness.',
                'Patient shows enlarging liver foci growing briskly across both hepatic lobes on contrast scan.',
                'Patient has active widespread hepatic spread paired with rising liver labs and right rib tenderness.',
                'Patient carries new enlarging liver foci across lobes signaling brisk visceral tumor growth now.',
                'Patient shows clear intrahepatic ductal dilation from widespread hepatic spread pressing central bile ducts.',
                'Patient returned with confluent enlarging liver foci invading deep tissue with right rib tenderness.',
                'Patient has many enlarging liver foci causing tender liver bulk noted on current clinic exam.',
                'Patient shows overt widespread hepatic spread forming new satellite spots and intrahepatic ductal dilation.',
                'Patient had rapid growth of main enlarging liver foci forcing prompt systemic drug switch.',
                'Patient carries heavy widespread hepatic spread across lobes with worsening right rib tenderness now.',
                'Patient came in with growing enlarging liver foci and mild intrahepatic ductal dilation today.',
                'Patient shows advancing widespread hepatic spread with new ring enhancing enlarging liver foci today.',
            ),
            'negated_absent': (
                'Patient retains wholly clean liver tissue excluding widespread hepatic spread and intrahepatic ductal dilation.',
                'Patient demonstrates zero enlarging liver foci across belly scans with zero right rib tenderness.',
                'Patient exhibits smooth healthy liver contours free of widespread hepatic spread or painful swelling.',
                'Patient stays wholly free of enlarging liver foci showing normal bile ducts lacking intrahepatic ductal dilation.',
            ),
            'uncertain_hedged': (
                'Patient has tiny low density dot remaining unclear between benign cyst and enlarging liver foci.',
                'Patient displays faint vascular dome blush looking equivocal for early widespread hepatic spread today.',
                'Patient shows patchy mild liver density remaining inconclusive lacking clear enlarging liver foci margins.',
                'Patient carries tiny nonspecific liver spot staying uncertain without interval growth proving widespread hepatic spread.',
            ),
            'historical_resolved': (
                'Patient had solitary ablated focus among prior enlarging liver foci leaving bland fibrous scar cleanly.',
                'Patient retains clean surgical bed from remote excised spot showing zero widespread hepatic spread.',
                'Patient carries dormant beam treated focus showing quiet scans lacking intrahepatic ductal dilation now.',
                'Patient shows inert calcified scar from healed prior liver lesion lacking right rib tenderness.',
            ),
        },
        'clonal_escape': {
            'affirmed_active': (
                'Patient gained a solvent front alteration causing blood molecular resistance and rapid inhibitor failure.',
                'Patient harbors heavy compensatory gene amplification on core biopsy driving a refractory subclone today.',
                'Patient developed expanding blood molecular resistance driven by a secondary solvent front alteration now.',
                'Patient carries an active refractory subclone featuring compensatory gene amplification on fresh biopsy assay.',
                'Patient shows surging solvent front alteration in circulating blood overriding ongoing oral targeted pill.',
                'Patient exhibits a dominant refractory subclone with heavy compensatory gene amplification defeating current therapy.',
                'Patient acquired a secondary solvent front alteration on biopsy panel showing swift resistant growth.',
                'Patient demonstrates active blood molecular resistance as refractory subclone overtakes sensitive baseline tumor cells.',
                'Patient underwent histologic shift on biopsy driving complete blood molecular resistance and therapy failure.',
                'Patient harbors a clear solvent front alteration across liquid and biopsy panels forcing switch.',
                'Patient displays acquired compensatory gene amplification overriding ongoing oral kinase control on somatic test.',
                'Patient developed an unmistakable refractory subclone with solvent front alteration needing alternative drug class.',
            ),
            'negated_absent': (
                'Patient tests completely negative for any solvent front alteration or acquired compensatory gene amplification.',
                'Patient retains intact baseline driver genotype lacking blood molecular resistance or any refractory subclone.',
                'Patient shows zero solvent front alteration and zero compensatory gene amplification across deep somatic panels.',
                'Patient maintains ongoing targeted response wholly free of blood molecular resistance or refractory subclone.',
            ),
            'uncertain_hedged': (
                'Patient exhibits tiny borderline blood read looking doubtful for an early solvent front alteration.',
                'Patient displays slight equivocal copy number bump staying unresolved lacking depth for compensatory gene amplification.',
                'Patient might harbor a speculative trace refractory subclone remaining unconfirmed pending core biopsy testing.',
                'Patient carries faint circulating noise near floor staying uncertain lacking verified blood molecular resistance.',
            ),
            'historical_resolved': (
                'Patient cleared a remote tiny solvent front alteration years ago following curative focused radiation.',
                'Patient resolved transient earlier blood molecular resistance leaving pure original sensitive driver intact now.',
                'Patient had localized compensatory gene amplification excised in older surgery leaving zero lingering trace.',
                'Patient eradicated a prior refractory subclone after distant therapy switch showing zero recurrent resistance.',
            ),
        },
        'acute_progression': {
            'affirmed_active': (
                'Patient arrived with tense cancerous fluid alongside fierce refractory spine pain this week.',
                'Patient suffered symptomatic lung fluid causing rapid walking deterioration and sharp daily stamina drop.',
                'Patient developed tense cancerous fluid with escalating opioid requiring refractory spine pain today.',
                'Patient needed urgent drainage for worsening symptomatic lung fluid bringing severe walking deterioration now.',
                'Patient endured harsh refractory spine pain triggering abrupt walking deterioration and unsteady balance today.',
                'Patient exhibited sharp weight loss alongside fresh tense cancerous fluid noted during clinic exam.',
                'Patient suffered worsening symptomatic lung fluid from swift tumor growth driving walking deterioration now.',
                'Patient experienced acute symptomatic lung fluid paired with fierce breakthrough refractory spine pain today.',
                'Patient needed urgent clinic tap for tense cancerous fluid accompanied by higher opioid doses.',
                'Patient developed swiftly growing painful nodes accelerating abrupt walking deterioration inside home routines.',
                'Patient endured severe refractory spine pain alongside mounting tense cancerous fluid pressure this week.',
                'Patient presented with aggressive progression bringing fresh symptomatic lung fluid and steep walking deterioration.',
            ),
            'negated_absent': (
                'Patient enjoys calm steady clinical status lacking tense cancerous fluid or refractory spine pain.',
                'Patient exhibits zero symptomatic lung fluid with sturdy balance lacking any walking deterioration today.',
                'Patient maintains calm steady clinical course free of tense cancerous fluid and comfortable lacking refractory spine pain.',
                'Patient reports steady baseline vigor wholly free of symptomatic lung fluid or acute walking deterioration.',
            ),
            'uncertain_hedged': (
                'Patient mentions brief mild back ache looking uncertain without proving true refractory spine pain.',
                'Patient notes subtle fleeting tiredness looking ambiguous possibly reflecting poor sleep over walking deterioration.',
                'Patient feels slight gentle belly bloat staying inconclusive awaiting scan lacking tense cancerous fluid.',
                'Patient reports minor chest tightness appearing nonspecific without imaging confirmation of symptomatic lung fluid.',
            ),
            'historical_resolved': (
                'Patient recovered permanently from distant severe refractory spine pain following palliative radiation years ago.',
                'Patient breathes comfortably since earlier symptomatic lung fluid vanished completely following older drainage care.',
                'Patient stays wholly steady after past walking deterioration recovered completely following older therapy change.',
                'Patient shows zero current flare since old tense cancerous fluid cleared cleanly after previous tap.',
            ),
        },
    },
    prose_numeric_templates={
        'hgb_gdl': (
            'Patient morning venipuncture returned serum hemoglobin figure {val} ahead of rooming.',
            'Patient blood panel listed circulating hemoglobin level {val} before review.',
            'Patient red cell report posted hemoglobin measurement near {val} via lab.',
            'Patient routine hemogram verified blood hemoglobin count {val} on strip.',
        ),
        'plt_ul': (
            'Patient morning blood count returned peripheral thrombocytes reading {val} before rooming.',
            'Patient marrow panel listed circulating platelet level {val} before review.',
            'Patient thrombocyte report posted platelet measurement near {val} via lab.',
            'Patient routine bloodwork verified peripheral thrombocyte level {val} on strip.',
        ),
    },
    prose_numeric_distractors={
        'hgb_plt_noise': (
            'Patient received {val} spare hydration powder packets for home commute.',
            'Patient waited {val} minutes inside intake lobby before nurse vitals.',
            'Patient rode shuttle {val} kilometers between satellite clinics today.',
        ),
    },
    distractor_notes=(
        ('county_van_log', 'Front desk arranged return shuttle ride, printed guest tag, and checked lobby pharmacy desk.'),
        ('county_copay_ping', 'Billing desk posted electronic copay invoice with zero oncology treatment edits.'),
    ),
    day_stamp_template='County chart timeline day {day}.',
    p_scaled_units=0.85,
    boilerplate_blocks_range=(2, 3),
)


def _get_r3_site_lexicons(split: SplitType) -> tuple[R3SiteLexicon, R3SiteLexicon]:
    if split == "dev":
        return R3_DEV_CTX_LEXICON, R3_DEV_Q_LEXICON
    if split == "sealed_eval":
        return R3_SEALED_CTX_LEXICON, R3_SEALED_Q_LEXICON
    raise ValueError(f"Unknown split {split!r}; expected 'dev' or 'sealed_eval'")


def _collect_r3_site_strings(lex: R3SiteLexicon) -> list[str]:
    out: list[str] = []
    out.extend(lex.note_types)
    out.extend(lex.visit_headers)
    out.extend(lex.copy_forward_blocks)
    out.append(lex.day_stamp_template)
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


def audit_r3_lexicon_disjointness() -> dict[str, Any]:
    """Verify 0% exact/note_type/4-gram overlap across ALL 6 pairs of the 4 R3 site lexicons + 12-vs-12 balance."""
    all_sites = {
        "dev_ctx": R3_DEV_CTX_LEXICON,
        "dev_q": R3_DEV_Q_LEXICON,
        "sealed_ctx": R3_SEALED_CTX_LEXICON,
        "sealed_q": R3_SEALED_Q_LEXICON,
    }
    site_names = list(all_sites.keys())
    str_sets = {k: set(_collect_r3_site_strings(v)) for k, v in all_sites.items()}
    nt_sets = {k: set(v.note_types) for k, v in all_sites.items()}
    g4_sets = {k: _extract_four_grams(sorted(str_sets[k])) for k in site_names}

    pair_errors: list[str] = []
    for i in range(len(site_names)):
        for j in range(i + 1, len(site_names)):
            a, b = site_names[i], site_names[j]
            ex_ov = sorted(str_sets[a] & str_sets[b])
            nt_ov = sorted(nt_sets[a] & nt_sets[b])
            g4_ov = sorted(" ".join(g) for g in (g4_sets[a] & g4_sets[b]))
            if ex_ov:
                pair_errors.append(f"{a} vs {b} exact_overlap={ex_ov[:5]}")
            if nt_ov:
                pair_errors.append(f"{a} vs {b} note_type_overlap={nt_ov[:5]}")
            if g4_ov:
                pair_errors.append(f"{a} vs {b} four_gram_overlap={g4_ov[:5]}")

    bank_errors: list[str] = []
    for sname, lex in all_sites.items():
        for cn in _R3_CONCEPTS:
            stm = lex.concept_phrases.get(cn, {})
            aff = stm.get("affirmed_active", ())
            neg = stm.get("negated_absent", ())
            unc = stm.get("uncertain_hedged", ())
            hist = stm.get("historical_resolved", ())
            if not (len(aff) == 12 and len(neg) == 4 and len(unc) == 4 and len(hist) == 4):
                bank_errors.append(f"{sname}.{cn}: expected 12/4/4/4, got {len(aff)}/{len(neg)}/{len(unc)}/{len(hist)}")
            for txt in (*aff, *neg, *unc, *hist):
                if re.search(r"\d", txt):
                    bank_errors.append(f"{sname}.{cn} contains digit: {txt!r}")
                if "  " in txt:
                    bank_errors.append(f"{sname}.{cn} contains double space: {txt!r}")

    return {
        "passed": (len(pair_errors) == 0 and len(bank_errors) == 0),
        "n_strings_per_site": {k: len(v) for k, v in str_sets.items()},
        "pair_errors": pair_errors,
        "bank_errors": bank_errors,
    }


def _split_seed_offset(split: SplitType) -> int:
    # Disjoint from R1 (41k/51k), R2 (61k/71k), and Power (81k/91k).
    return 101_000 if split == "dev" else 111_000


def compute_r3_sealed_eval_manifest() -> dict[str, Any]:
    """Deterministic integrity manifest locking Round 3 unseen-phrasing ``sealed_eval`` sites, seeds, generator & scorer."""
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
        "suite": "adversarial_healthcare_unseen_text_r3_sealed_eval",
        "round": 3,
        "version": 1,
        "law_ids": list(ADVERSARIAL_R3_LAW_IDS),
        "dev_seed_offset": _split_seed_offset("dev"),
        "sealed_eval_seed_offset": _split_seed_offset("sealed_eval"),
        "sealed_ctx_lexicon_strings": sorted(_collect_r3_site_strings(R3_SEALED_CTX_LEXICON)),
        "sealed_q_lexicon_strings": sorted(_collect_r3_site_strings(R3_SEALED_Q_LEXICON)),
        "sealed_ctx_p_scaled_units": R3_SEALED_CTX_LEXICON.p_scaled_units,
        "sealed_q_p_scaled_units": R3_SEALED_Q_LEXICON.p_scaled_units,
        "sealed_ctx_boilerplate_range": list(R3_SEALED_CTX_LEXICON.boilerplate_blocks_range),
        "sealed_q_boilerplate_range": list(R3_SEALED_Q_LEXICON.boilerplate_blocks_range),
        "generator_source_sha256": gen_source_sha,
        "scorer_source_sha256": scorer_source_sha,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    disj = audit_r3_lexicon_disjointness()
    return {
        "suite": payload["suite"],
        "round": 3,
        "version": 1,
        "n_laws": len(ADVERSARIAL_R3_LAW_IDS),
        "law_ids": list(ADVERSARIAL_R3_LAW_IDS),
        "disjointness_passed": bool(disj["passed"]),
        "generator_source_sha256": gen_source_sha,
        "scorer_source_sha256": scorer_source_sha,
        "manifest_sha256": digest,
    }


def extract_r3_exact_potential_outcomes(truth: OracleTruth) -> dict[str, np.ndarray]:
    """Return exact ground-truth query potential outcomes under canonical naming."""
    return {
        "true_prop": truth.prop_q.copy(),
        "true_y0": truth.mu0_q.copy(),
        "true_y1": truth.mu1_q.copy(),
        "true_ite": truth.cate_q.copy(),
    }


# ---------------------------------------------------------------------------
# Shared Exact Primitives (Bit-Exact Per-Patient RNG, Swap Coupling, Formatting)
# ---------------------------------------------------------------------------


def _opaque_study_id(split: SplitType, law_id: str, base_seed: int, draw_idx: int) -> str:
    h = hashlib.sha256(f"ahr3|{split}|{law_id}|{base_seed}|{draw_idx}".encode("utf-8")).hexdigest()[:10]
    return f"ahr3_{h}"


def _patient_rngs(base_seed: int, draw_idx: int, n: int, stream_tag: int) -> list[np.random.Generator]:
    return [np.random.default_rng([base_seed, stream_tag, draw_idx, i]) for i in range(n)]


def _ar1_cholesky(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p, dtype=np.float64)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    return np.linalg.cholesky(cov)


def _ols_slope_yr(days: np.ndarray, vals: np.ndarray) -> float:
    t_yr = np.asarray(days, dtype=np.float64) / 365.0
    v = np.asarray(vals, dtype=np.float64)
    tc = t_yr - float(np.mean(t_yr))
    denom = float(np.dot(tc, tc))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(tc, v - float(np.mean(v))) / denom)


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
    if "sc_t0" in ev and "sc_t1" in ev:
        out["sc_t0"] = ev["sc_t1"]
        out["sc_t1"] = ev["sc_t0"]
    if "sc_c0" in ev and "sc_c1" in ev:
        out["sc_c0"] = ev["sc_c1"]
        out["sc_c1"] = ev["sc_c0"]
    if "g_h0" in ev and "g_h1" in ev:
        out["g_h0"] = ev["g_h1"]
        out["g_h1"] = ev["g_h0"]
    if "mu0_bio" in ev and "mu1_bio" in ev:
        out["mu0_bio"] = ev["mu1_bio"]
        out["mu1_bio"] = ev["mu0_bio"]
    return out


def _sample_coupled_treatment(prop: np.ndarray, r_out: np.random.Generator, swap_arms: bool) -> np.ndarray:
    u_a = r_out.random(len(prop))
    if not swap_arms:
        return (u_a < prop).astype(np.int8)
    orig_prop = 1.0 - prop
    a_orig = (u_a < orig_prop).astype(np.int8)
    return (1 - a_orig).astype(np.int8)


def _sample_coupled_binary_outcome(
    a_ctx: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    r_out: np.random.Generator,
) -> np.ndarray:
    u_y = r_out.random(len(a_ctx))
    p_obs = np.where(a_ctx == 1, mu1, mu0)
    return (u_y < p_obs).astype(np.float64)


def _compute_z_r_score(
    prop: np.ndarray,
    cate: np.ndarray,
    sigma0_sq: np.ndarray,
    sigma1_sq: np.ndarray,
    n_ctx: int,
) -> float:
    """Exact 1-DOF Robinson R-score non-centrality Z_R at sample size n_ctx."""
    w = prop * (1.0 - prop)
    w_mean = float(np.mean(w))
    if w_mean < 1e-12:
        return 0.0
    tau_bar_w = float(np.mean(w * cate) / w_mean)
    dtau = cate - tau_bar_w
    num = float(np.mean(w * (dtau ** 2)))
    if num <= 1e-14:
        return 0.0
    sigma_sq_a = (1.0 - prop) * sigma0_sq + prop * sigma1_sq
    # Under binary A, E[(A-e)^2 | X] = w, E[(A-e)^2 * eps^2 | X] = (1-e)^2*e*s1^2 + e^2*(1-e)*s0^2
    var_eps_w = ((1.0 - prop) ** 2) * prop * sigma1_sq + (prop ** 2) * (1.0 - prop) * sigma0_sq
    den_term = float(np.mean((dtau ** 2) * var_eps_w))
    if den_term <= 1e-14:
        return 0.0
    return float(math.sqrt(float(n_ctx)) * num / math.sqrt(den_term))


def _format_r3_prose_numeric(kind: str, val: float, *, use_scaled: bool) -> str:
    if kind == "hgb_gdl":
        if use_scaled:
            return f"{int(round(val * 10.0))} g/L"
        return f"{val:.1f} g/dL"
    if kind == "plt_ul":
        if use_scaled:
            return f"{int(round(val / 1000.0))} x10^9/L"
        return f"{int(round(val)):,} /uL"
    return f"{val:.1f}"


def _sample_r3_concept_sentence(
    lex: R3SiteLexicon,
    concept: str,
    active: float,
    rng_i: np.random.Generator,
    *,
    phase: Literal["all", "early", "late"] = "all",
) -> str:
    """Sample uniformly from 12-vs-12 natural clinical sentences (or disjoint 6-vs-6 early/late pools)."""
    st_map = lex.concept_phrases[concept]
    if phase == "early":
        # 6 disjoint absent sentences spanning negated(2) + uncertain(2) + historical(2)
        bank = (
            st_map["negated_absent"][0],
            st_map["negated_absent"][1],
            st_map["uncertain_hedged"][0],
            st_map["uncertain_hedged"][1],
            st_map["historical_resolved"][0],
            st_map["historical_resolved"][1],
        )
        return str(bank[int(rng_i.integers(0, len(bank)))])
    if phase == "late":
        # 6 active vs 6 remaining absent (100% unseen on early visits!)
        if active > 0.5:
            bank = st_map["affirmed_active"][:6]
        else:
            bank = (
                st_map["negated_absent"][2],
                st_map["negated_absent"][3],
                st_map["uncertain_hedged"][2],
                st_map["uncertain_hedged"][3],
                st_map["historical_resolved"][2],
                st_map["historical_resolved"][3],
            )
        return str(bank[int(rng_i.integers(0, len(bank)))])
    if active > 0.5:
        bank = st_map["affirmed_active"]
    else:
        bank = st_map["negated_absent"] + st_map["uncertain_hedged"] + st_map["historical_resolved"]
    return str(bank[int(rng_i.integers(0, len(bank)))])


def _package_r3_truth(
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
        "identifiable": True,
        "split": split,
        "round": 3,
        "n_ref": n_ref,
        "ate_pop_ref_mc_se": 0.0 if is_exact_zero_effect else float(np.std(eval_ref["cate"], ddof=1) / math.sqrt(float(n_ref))),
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
        tier=f"adversarial_healthcare_r3_{split}",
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
        is_null_cate=is_null_cate,
        is_exact_zero_effect=is_exact_zero_effect,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Law R3-1: Pure Notes-Only Cross-Site Unseen-Phrasing HTE (Binary, Powered)
# ---------------------------------------------------------------------------


def _build_r3_01_unseen_site_notes_only_hte_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """R3-1: Pure notes-only cross-site transfer (ctx=Site A, q=Site B) + shifted prose Hgb/Plt, binary HTE."""
    law_id = "r3_01_unseen_site_notes_only_hte_bin"
    lex_ctx, lex_q = _get_r3_site_lexicons(split)
    base_seed = _split_seed_offset(split) + 100
    n_ctx, n_q_default = 1200, 250
    sign = 1.0 if split == "dev" else -1.0

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        site_lex: R3SiteLexicon,
        render_history: bool,
    ) -> tuple[dict[str, float], PatientHistory | None]:
        n_notes = int(rng_i.integers(8, 12))
        days = -np.sort(rng_i.choice(np.arange(2, 178), size=n_notes, replace=False))[::-1].astype(np.float64)
        latent_sev = float(rng_i.standard_normal())
        c_pneu = float(0.45 * latent_sev + math.sqrt(1.0 - 0.45**2) * rng_i.standard_normal() > 0.10)
        c_hep = float(0.50 * latent_sev + math.sqrt(1.0 - 0.50**2) * rng_i.standard_normal() > 0.05)
        c_esc = float(0.25 * latent_sev + math.sqrt(1.0 - 0.25**2) * rng_i.standard_normal() > 0.0)

        hgb_vals = np.round(np.clip(11.8 - 1.35 * latent_sev + 0.90 * rng_i.standard_normal(n_notes), 7.2, 16.5), 1)
        plt_vals = np.round(np.clip(225_000.0 - 45_000.0 * latent_sev + 42_000.0 * rng_i.standard_normal(n_notes), 48_000.0, 480_000.0) / 1000.0) * 1000.0

        f_one = {
            "c_pneu": c_pneu,
            "c_hep": c_hep,
            "c_esc": c_esc,
            "hgb_last": float(hgb_vals[-1]),
            "plt_last": float(plt_vals[-1]),
        }
        if not render_history:
            return f_one, None

        bp_lo, bp_hi = site_lex.boilerplate_blocks_range
        n_bp_core = int(rng_i.integers(bp_lo, bp_hi + 1))
        core_bp_idx = rng_i.choice(len(site_lex.copy_forward_blocks), size=min(n_bp_core, len(site_lex.copy_forward_blocks)), replace=False)
        core_bp = [site_lex.copy_forward_blocks[int(bi)] for bi in core_bp_idx]

        notes: list[PatientNote] = []
        for k, d in enumerate(days):
            segs = [
                site_lex.visit_headers[k % len(site_lex.visit_headers)],
                site_lex.day_stamp_template.format(day=int(d)),
            ]
            segs.extend(core_bp)
            if k % 2 == 0 or k == n_notes - 1:
                segs.append(_sample_r3_concept_sentence(site_lex, "immune_pneumonitis", c_pneu, rng_i))
                segs.append(_sample_r3_concept_sentence(site_lex, "hepatic_metastasis", c_hep, rng_i))
            if k >= n_notes - 3 or k == 0:
                segs.append(_sample_r3_concept_sentence(site_lex, "clonal_escape", c_esc, rng_i))
            if k in (0, n_notes // 2, n_notes - 1):
                h_str = _format_r3_prose_numeric("hgb_gdl", float(hgb_vals[k]), use_scaled=bool(rng_i.random() < site_lex.p_scaled_units))
                t_h = site_lex.prose_numeric_templates["hgb_gdl"]
                segs.append(str(t_h[int(rng_i.integers(0, len(t_h)))]).format(val=h_str))
                p_str = _format_r3_prose_numeric("plt_ul", float(plt_vals[k]), use_scaled=bool(rng_i.random() < site_lex.p_scaled_units))
                t_p = site_lex.prose_numeric_templates["plt_ul"]
                segs.append(str(t_p[int(rng_i.integers(0, len(t_p)))]).format(val=p_str))
            if k % 3 == 1:
                nb = site_lex.prose_numeric_distractors["hgb_plt_noise"]
                segs.append(str(nb[int(rng_i.integers(0, len(nb)))]).format(val=int(rng_i.integers(12, 165))))
            notes.append(PatientNote(day=float(d), note_type=site_lex.note_types[k % len(site_lex.note_types)], text=" ".join(segs)))

        dt, dtxt = site_lex.distractor_notes[int(rng_i.integers(0, len(site_lex.distractor_notes)))]
        notes.append(PatientNote(day=float(-rng_i.integers(3, 170)), note_type=dt, text=dtxt))
        notes.sort(key=lambda nt: nt.day)
        return f_one, PatientHistory(notes=tuple(notes), labs={}, vitals={}, pros={})

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        site_lex: R3SiteLexicon,
        render_histories: bool,
    ) -> tuple[dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        keys = ("c_pneu", "c_hep", "c_esc", "hgb_last", "plt_last")
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            f_i, h_i = _gen_one_patient(rngs[i], site_lex=site_lex, render_history=render_histories)
            for k in keys:
                feats[k][i] = f_i[k]
            if h_i is not None:
                hists.append(h_i)
        return feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    f_ref, _ = _gen_cohort(6_000, ref_rngs, site_lex=lex_ctx, render_histories=False)
    hgb_norm = FrozenScoreNormalizer.fit(f_ref["hgb_last"])
    plt_norm = FrozenScoreNormalizer.fit(f_ref["plt_last"])

    def _eval_pointwise(feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_hgb = np.clip(hgb_norm.transform(feats["hgb_last"]), -3.5, 3.5)
        z_plt = np.clip(plt_norm.transform(feats["plt_last"]), -3.5, 3.5)
        c_p = feats["c_pneu"] - 0.5
        c_h = feats["c_hep"] - 0.5
        c_e = feats["c_esc"] - 0.5

        eta_e = -0.05 + 0.90 * c_h - 0.70 * c_p + 0.55 * c_e - 0.35 * z_hgb - 0.25 * z_plt
        prop = np.clip(expit(eta_e), 0.08, 0.92)
        eta_b = -0.20 + 0.95 * c_h + 0.85 * c_p - 0.40 * z_hgb - 0.30 * z_plt
        tau_l = sign * (0.20 + 2.05 * c_e - 1.65 * c_p + 0.90 * z_hgb + 0.85 * c_h)
        mu0 = np.clip(expit(eta_b - 0.5 * tau_l), 1e-6, 1.0 - 1e-6)
        mu1 = np.clip(expit(eta_b + 0.5 * tau_l), 1e-6, 1.0 - 1e-6)
        return _apply_swap_eval(
            {
                "prop": prop,
                "mu0": mu0,
                "mu1": mu1,
                "cate": mu1 - mu0,
                "sigma0_sq": mu0 * (1.0 - mu0),
                "sigma1_sq": mu1 * (1.0 - mu1),
            },
            _swap_arms,
        )

    ev_ref = _eval_pointwise(f_ref)
    z_r_ref = _compute_z_r_score(ev_ref["prop"], ev_ref["cate"], ev_ref["sigma0_sq"], ev_ref["sigma1_sq"], n_ctx)

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        f_ctx, h_ctx = _gen_cohort(n_ctx, ctx_rngs, site_lex=lex_ctx, render_histories=True)
        f_q, h_q = _gen_cohort(n_q_eff, q_rngs, site_lex=lex_q, render_histories=True)
        ev_c = _eval_pointwise(f_ctx)
        ev_q = _eval_pointwise(f_q)
        A_ctx = _sample_coupled_treatment(ev_c["prop"], r_out, _swap_arms)
        Y_ctx = _sample_coupled_binary_outcome(A_ctx, ev_c["mu0"], ev_c["mu1"], r_out)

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
            histories_ctx=h_ctx,
            histories_q=h_q,
        )
        truth = _package_r3_truth(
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
            is_null_cate=False,
            is_exact_zero_effect=False,
            extra_meta={
                "site_ctx": lex_ctx.site_tag,
                "site_q": lex_q.site_tag,
                "hte_power_regime": "adequately_powered_hte",
                "z_r_score_n_ctx": float(z_r_ref),
                "c_pneu_ctx": f_ctx["c_pneu"].copy(),
                "c_hep_ctx": f_ctx["c_hep"].copy(),
                "c_esc_ctx": f_ctx["c_esc"].copy(),
                "c_pneu_q": f_q["c_pneu"].copy(),
                "c_hep_q": f_q["c_hep"].copy(),
                "c_esc_q": f_q["c_esc"].copy(),
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr3",
        description="Round 3 pure notes-only cross-site unseen-phrasing binary HTE with shifted prose numeric units.",
        outcome_type="binary",
        modality="longitudinal_text_only",
        identification_stratum="identifiable",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Cross-site notes-only oncology EHR cohort (Site A -> Site B)",
        adjustment_assumption="Exact clinical-concept & prose-lab unconfoundedness",
        censoring_assumption="None (uncensored binary)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 3,
            "identifiable": True,
            "hte_power_regime": "adequately_powered_hte",
            "z_r_score_n_ctx": float(z_r_ref),
            "site_ctx": lex_ctx.site_tag,
            "site_q": lex_q.site_tag,
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


# ---------------------------------------------------------------------------
# Law R3-2: Cross-Site Late-Onset Copy-Forward Confounded Exact Null (Binary)
# ---------------------------------------------------------------------------


def _build_r3_02_unseen_site_copyforward_late_null_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """R3-2: Multimodal copy-forward late-onset flip (6+6 unseen phrases ctx vs q) + massive 3-way confounding EXACT NULL."""
    law_id = "r3_02_unseen_site_copyforward_late_null_bin"
    lex_ctx, lex_q = _get_r3_site_lexicons(split)
    base_seed = _split_seed_offset(split) + 200
    n_ctx, n_q_default = 1000, 250
    prop_sign = 1.0 if split == "dev" else -1.0
    chol_x = _ar1_cholesky(10, 0.25)
    manual_names = tuple(f"clin_cov_{j}" for j in range(10))

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        site_lex: R3SiteLexicon,
        render_history: bool,
    ) -> tuple[np.ndarray, dict[str, float], PatientHistory | None]:
        x = chol_x @ rng_i.standard_normal(10)
        n_vis = int(rng_i.integers(8, 11))
        days = -np.sort(rng_i.choice(np.arange(2, 175), size=n_vis, replace=False))[::-1].astype(np.float64)

        latent_d = 0.55 * x[0] + 0.835 * float(rng_i.standard_normal())
        c_prog = float(0.45 * latent_d + math.sqrt(1.0 - 0.45**2) * rng_i.standard_normal() > 0.05)
        c_pneu = float(0.35 * latent_d + math.sqrt(1.0 - 0.35**2) * rng_i.standard_normal() > 0.15)

        cr_s = np.round(np.clip(1.0 + 0.25 * latent_d + 0.12 * rng_i.standard_normal(n_vis), 0.5, 4.0), 2)
        alb_s = np.round(np.clip(3.85 - 0.30 * latent_d + 0.12 * rng_i.standard_normal(n_vis), 1.9, 5.1), 2)
        pain_base = 42.0 + 5.5 * latent_d + 4.0 * rng_i.standard_normal()
        pain_true_slope = 10.0 * rng_i.standard_normal()
        t_yr = (days - days[0]) / 365.0
        pain_s = np.round(np.clip(pain_base + pain_true_slope * t_yr + 2.2 * rng_i.standard_normal(n_vis), 10.0, 95.0), 1)

        # 10% realistic 7x lab entry typos (median stays clean!)
        if rng_i.random() < 0.10:
            cr_s[int(rng_i.integers(0, n_vis))] = round(float(cr_s[0]) * 7.0, 2)

        f_one = {
            "cr_med": float(np.median(cr_s)),
            "alb_med": float(np.median(alb_s)),
            "pain_slope": _ols_slope_yr(days, pain_s),
            "c_prog": c_prog,
            "c_pneu": c_pneu,
        }
        if not render_history:
            return x, f_one, None

        pros: dict[str, tuple[tuple[float, float], ...]] = {
            "pro_pain": tuple((float(d), float(v)) for d, v in zip(days, pain_s)),
        }
        for pk in range(4):
            nv = np.round(np.clip(50.0 + 10.0 * rng_i.standard_normal(n_vis), 15.0, 88.0), 1)
            pros[f"pro_noise_{pk}"] = tuple((float(d), float(v)) for d, v in zip(days, nv))

        bp_lo, bp_hi = site_lex.boilerplate_blocks_range
        n_bp_core = int(rng_i.integers(bp_lo, bp_hi + 1)) + 1
        core_bp_idx = rng_i.choice(len(site_lex.copy_forward_blocks), size=min(n_bp_core, len(site_lex.copy_forward_blocks)), replace=False)
        core_bp = [site_lex.copy_forward_blocks[int(bi)] for bi in core_bp_idx]

        notes: list[PatientNote] = []
        for kv, d in enumerate(days):
            segs = [
                site_lex.visit_headers[kv % len(site_lex.visit_headers)],
                site_lex.day_stamp_template.format(day=int(d)),
            ]
            segs.extend(core_bp)
            is_final = kv == n_vis - 1
            segs.append(
                _sample_r3_concept_sentence(
                    site_lex,
                    "acute_progression",
                    c_prog if is_final else 0.0,
                    rng_i,
                    phase="late" if is_final else "early",
                )
            )
            segs.append(_sample_r3_concept_sentence(site_lex, "immune_pneumonitis", c_pneu, rng_i))
            notes.append(PatientNote(day=float(d), note_type=site_lex.note_types[kv % len(site_lex.note_types)], text=" ".join(segs)))

        dt, dtxt = site_lex.distractor_notes[int(rng_i.integers(0, len(site_lex.distractor_notes)))]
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
        site_lex: R3SiteLexicon,
        render_histories: bool,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        X = np.zeros((n, 10), dtype=np.float64)
        keys = ("cr_med", "alb_med", "pain_slope", "c_prog", "c_pneu")
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            x_i, f_i, h_i = _gen_one_patient(rngs[i], site_lex=site_lex, render_history=render_histories)
            X[i] = x_i
            for k in keys:
                feats[k][i] = f_i[k]
            if h_i is not None:
                hists.append(h_i)
        return X, feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    X_ref, f_ref, _ = _gen_cohort(6_000, ref_rngs, site_lex=lex_ctx, render_histories=False)
    cr_norm = FrozenScoreNormalizer.fit(f_ref["cr_med"])
    al_norm = FrozenScoreNormalizer.fit(f_ref["alb_med"])
    ps_norm = FrozenScoreNormalizer.fit(f_ref["pain_slope"])

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_cr = np.clip(cr_norm.transform(feats["cr_med"]), -3.5, 3.5)
        z_al = np.clip(al_norm.transform(feats["alb_med"]), -3.5, 3.5)
        z_ps = np.clip(ps_norm.transform(feats["pain_slope"]), -3.5, 3.5)
        sgn_prog = 2.0 * feats["c_prog"] - 1.0

        term_3way = 1.75 * np.tanh(0.85 * X[:, 1] * z_ps) * sgn_prog
        g_prog = (
            -0.25
            + 0.45 * X[:, 0]
            + 0.35 * z_cr
            - 0.40 * z_al
            + 0.35 * z_ps
            + 0.75 * (feats["c_prog"] - 0.5)
            + 0.60 * (feats["c_pneu"] - 0.5)
            + 0.25 * (X[:, 2] ** 2 - 1.0)
            + term_3way
        )
        eta_e = prop_sign * (1.22 * (g_prog + 0.25) + 0.20 * X[:, 4])
        prop = np.clip(expit(eta_e), 0.08, 0.92)
        mu = np.clip(expit(g_prog), 1e-6, 1.0 - 1e-6)
        return _apply_swap_eval(
            {
                "prop": prop,
                "mu0": mu,
                "mu1": mu.copy(),
                "cate": np.zeros(len(X), dtype=np.float64),
                "sigma0_sq": mu * (1.0 - mu),
                "sigma1_sq": mu * (1.0 - mu),
                "term_3way": term_3way,
            },
            _swap_arms,
        )

    ev_ref = _eval_pointwise(X_ref, f_ref)

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xc, f_ctx, h_ctx = _gen_cohort(n_ctx, ctx_rngs, site_lex=lex_ctx, render_histories=True)
        Xq, f_q, h_q = _gen_cohort(n_q_eff, q_rngs, site_lex=lex_q, render_histories=True)
        ev_c = _eval_pointwise(Xc, f_ctx)
        ev_q = _eval_pointwise(Xq, f_q)
        A_ctx = _sample_coupled_treatment(ev_c["prop"], r_out, _swap_arms)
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
            histories_ctx=h_ctx,
            histories_q=h_q,
        )
        truth = _package_r3_truth(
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
            is_null_cate=True,
            is_exact_zero_effect=True,
            extra_meta={
                "site_ctx": lex_ctx.site_tag,
                "site_q": lex_q.site_tag,
                "hte_power_regime": "null",
                "term_3way_sd_ref": float(np.std(ev_ref["term_3way"])),
                "c_prog_ctx": f_ctx["c_prog"].copy(),
                "c_prog_q": f_q["c_prog"].copy(),
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr3",
        description="Round 3 cross-site unseen-phrasing late-onset copy-forward confounded exact null (binary).",
        outcome_type="binary",
        modality="multimodal",
        identification_stratum="identifiable",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=True,
        is_exact_zero_effect=True,
        target_population="Cross-site copy-forward late-onset multimodal cohort (exact null)",
        adjustment_assumption="Exact multimodal unconfoundedness with 3-way prognostic confounding",
        censoring_assumption="None (uncensored binary)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 3,
            "identifiable": True,
            "hte_power_regime": "null",
            "site_ctx": lex_ctx.site_tag,
            "site_q": lex_q.site_tag,
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


# ---------------------------------------------------------------------------
# Law R3-3: Informative Partial-Note Presence (has_notes in {0,1}) + Cross-Site Interaction
# ---------------------------------------------------------------------------


def _build_r3_03_partial_notes_informative_presence_cross_modal_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """R3-3: Informative partial-note presence (has_notes~58%, correlated with acuity/propensity) +
    unseen-site cross-modal structured x text HTE + exact 8-state Bayesian marginalization when has_notes==0!
    """
    law_id = "r3_03_partial_notes_informative_presence_cross_modal_bin"
    lex_ctx, lex_q = _get_r3_site_lexicons(split)
    base_seed = _split_seed_offset(split) + 300
    n_ctx, n_q_default = 1200, 300
    sign = 1.0 if split == "dev" else -1.0
    chol_x = _ar1_cholesky(10, 0.25)
    manual_names = tuple(f"clin_cov_{j}" for j in range(10))

    # First-pass reference to freeze alb_last & fat_last normalizers cleanly
    def _gen_structured_one(rng_i: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = chol_x @ rng_i.standard_normal(10)
        n_vis = int(rng_i.integers(4, 8))
        days = -np.sort(rng_i.choice(np.arange(2, 175), size=n_vis, replace=False))[::-1].astype(np.float64)
        ac = 0.55 * x[0] + 0.835 * float(rng_i.standard_normal())
        alb_s = np.round(np.clip(3.85 - 0.34 * ac + 0.14 * rng_i.standard_normal(n_vis), 1.8, 5.2), 2)
        fat_s = np.round(np.clip(50.0 + 7.5 * ac + 3.0 * rng_i.standard_normal(n_vis), 15.0, 88.0), 1)
        return x, days, alb_s, fat_s

    ref_s_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    alb_ref_raw = np.zeros(6_000, dtype=np.float64)
    fat_ref_raw = np.zeros(6_000, dtype=np.float64)
    for i in range(6_000):
        _, _, al_s, fa_s = _gen_structured_one(ref_s_rngs[i])
        alb_ref_raw[i] = float(al_s[-1])
        fat_ref_raw[i] = float(fa_s[-1])
    alb_norm = FrozenScoreNormalizer.fit(alb_ref_raw)
    fat_norm = FrozenScoreNormalizer.fit(fat_ref_raw)

    def _concept_probs(x: np.ndarray, z_alb: float, z_fat: float) -> tuple[float, float, float]:
        p_pneu = float(expit(-0.30 + 0.45 * x[0] + 0.30 * z_fat))
        p_hep = float(expit(-0.20 + 0.55 * x[0] - 0.40 * z_alb))
        p_esc = float(expit(-0.15 + 0.35 * x[2] + 0.25 * z_fat))
        return p_pneu, p_hep, p_esc

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        site_lex: R3SiteLexicon,
        render_history: bool,
    ) -> tuple[np.ndarray, dict[str, float], PatientHistory | None]:
        x, days, alb_s, fat_s = _gen_structured_one(rng_i)
        z_alb = float(np.clip(alb_norm.transform(np.array([float(alb_s[-1])]))[0], -3.5, 3.5))
        z_fat = float(np.clip(fat_norm.transform(np.array([float(fat_s[-1])]))[0], -3.5, 3.5))

        # Informative note presence M in {0, 1} depending ONLY on always-observed structured features!
        p_has_notes = float(expit(0.35 + 0.75 * x[0] - 0.55 * z_alb + 0.30 * z_fat))
        has_notes = float(rng_i.random() < p_has_notes)

        # True clinical concepts drawn conditionally independently given observed structured features
        # (strictly independent of has_notes given observed structured features -> exact MAR / identifiable!)
        p_pneu, p_hep, p_esc = _concept_probs(x, z_alb, z_fat)
        c_pneu = float(rng_i.random() < p_pneu)
        c_hep = float(rng_i.random() < p_hep)
        c_esc = float(rng_i.random() < p_esc)

        f_one = {
            "alb_last": float(alb_s[-1]),
            "fat_last": float(fat_s[-1]),
            "has_notes": has_notes,
            "p_pneu": p_pneu,
            "p_hep": p_hep,
            "p_esc": p_esc,
            "c_pneu": c_pneu,
            "c_hep": c_hep,
            "c_esc": c_esc,
        }
        if not render_history:
            return x, f_one, None

        notes: list[PatientNote] = []
        if has_notes > 0.5:
            bp_lo, bp_hi = site_lex.boilerplate_blocks_range
            n_bp_core = int(rng_i.integers(bp_lo, bp_hi + 1))
            core_bp_idx = rng_i.choice(len(site_lex.copy_forward_blocks), size=min(n_bp_core, len(site_lex.copy_forward_blocks)), replace=False)
            core_bp = [site_lex.copy_forward_blocks[int(bi)] for bi in core_bp_idx]
            for kv, d in enumerate(days):
                segs = [
                    site_lex.visit_headers[kv % len(site_lex.visit_headers)],
                    site_lex.day_stamp_template.format(day=int(d)),
                ]
                segs.extend(core_bp)
                segs.append(_sample_r3_concept_sentence(site_lex, "immune_pneumonitis", c_pneu, rng_i))
                segs.append(_sample_r3_concept_sentence(site_lex, "hepatic_metastasis", c_hep, rng_i))
                segs.append(_sample_r3_concept_sentence(site_lex, "clonal_escape", c_esc, rng_i))
                notes.append(PatientNote(day=float(d), note_type=site_lex.note_types[kv % len(site_lex.note_types)], text=" ".join(segs)))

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
        site_lex: R3SiteLexicon,
        render_histories: bool,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        X = np.zeros((n, 10), dtype=np.float64)
        keys = ("alb_last", "fat_last", "has_notes", "p_pneu", "p_hep", "p_esc", "c_pneu", "c_hep", "c_esc")
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            x_i, f_i, h_i = _gen_one_patient(rngs[i], site_lex=site_lex, render_history=render_histories)
            X[i] = x_i
            for k in keys:
                feats[k][i] = f_i[k]
            if h_i is not None:
                hists.append(h_i)
        return X, feats, tuple(hists)

    def _bio_mu(
        X: np.ndarray,
        z_alb: np.ndarray,
        z_fat: np.ndarray,
        c_pneu: np.ndarray | float,
        c_hep: np.ndarray | float,
        c_esc: np.ndarray | float,
    ) -> tuple[np.ndarray, np.ndarray]:
        cp = c_pneu - 0.5
        ch = c_hep - 0.5
        ce = c_esc - 0.5
        eta_b = -0.30 + 0.45 * X[:, 0] + 0.35 * z_fat - 0.35 * z_alb + 0.70 * cp + 0.80 * ch
        tau_l = sign * (
            0.20
            + 1.00 * X[:, 1]
            + 0.72 * X[:, 2]
            + 1.45 * ce
            + 1.20 * X[:, 1] * ce
            - 1.10 * cp
            + 0.72 * z_fat * cp
        )
        m0 = np.clip(expit(eta_b - 0.5 * tau_l), 1e-6, 1.0 - 1e-6)
        m1 = np.clip(expit(eta_b + 0.5 * tau_l), 1e-6, 1.0 - 1e-6)
        return m0, m1

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_alb = np.clip(alb_norm.transform(feats["alb_last"]), -3.5, 3.5)
        z_fat = np.clip(fat_norm.transform(feats["fat_last"]), -3.5, 3.5)
        has_n = feats["has_notes"] > 0.5

        # Biological arm risks given true realized concepts (used for outcome simulation AND M==1 oracle!)
        mu0_bio, mu1_bio = _bio_mu(X, z_alb, z_fat, feats["c_pneu"], feats["c_hep"], feats["c_esc"])

        # Exact 8-state Bayesian marginalization over unobserved (c_pneu, c_hep, c_esc) when M == 0!
        p1, p2, p3 = feats["p_pneu"], feats["p_hep"], feats["p_esc"]
        mu0_marg = np.zeros(len(X), dtype=np.float64)
        mu1_marg = np.zeros(len(X), dtype=np.float64)
        for b1 in (0.0, 1.0):
            w1 = p1 if b1 > 0.5 else (1.0 - p1)
            for b2 in (0.0, 1.0):
                w12 = w1 * (p2 if b2 > 0.5 else (1.0 - p2))
                for b3 in (0.0, 1.0):
                    w123 = w12 * (p3 if b3 > 0.5 else (1.0 - p3))
                    m0_b, m1_b = _bio_mu(X, z_alb, z_fat, b1, b2, b3)
                    mu0_marg += w123 * m0_b
                    mu1_marg += w123 * m1_b

        mu0 = np.where(has_n, mu0_bio, mu0_marg)
        mu1 = np.where(has_n, mu1_bio, mu1_marg)

        # Propensity strictly measurable wrt exposed chart (depends on c ONLY when has_notes == 1!)
        eta_e_m1 = (
            0.28
            + 0.55 * X[:, 0]
            - 0.40 * z_alb
            + 0.75 * (feats["c_hep"] - 0.5)
            - 0.60 * (feats["c_pneu"] - 0.5)
            + 0.45 * (feats["c_esc"] - 0.5)
        )
        eta_e_m0 = -0.35 + 0.60 * X[:, 0] - 0.45 * z_alb + 0.30 * z_fat
        prop = np.clip(expit(np.where(has_n, eta_e_m1, eta_e_m0)), 0.08, 0.92)
        return _apply_swap_eval(
            {
                "prop": prop,
                "mu0": mu0,
                "mu1": mu1,
                "cate": mu1 - mu0,
                "sigma0_sq": mu0 * (1.0 - mu0),
                "sigma1_sq": mu1 * (1.0 - mu1),
                "mu0_bio": mu0_bio,
                "mu1_bio": mu1_bio,
            },
            _swap_arms,
        )

    ref_rngs = [np.random.default_rng([base_seed, 2, i]) for i in range(6_000)]
    X_ref, f_ref, _ = _gen_cohort(6_000, ref_rngs, site_lex=lex_ctx, render_histories=False)
    ev_ref = _eval_pointwise(X_ref, f_ref)
    z_r_ref = _compute_z_r_score(ev_ref["prop"], ev_ref["cate"], ev_ref["sigma0_sq"], ev_ref["sigma1_sq"], n_ctx)

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xc, f_ctx, h_ctx = _gen_cohort(n_ctx, ctx_rngs, site_lex=lex_ctx, render_histories=True)
        Xq, f_q, h_q = _gen_cohort(n_q_eff, q_rngs, site_lex=lex_q, render_histories=True)
        ev_c = _eval_pointwise(Xc, f_ctx)
        ev_q = _eval_pointwise(Xq, f_q)
        A_ctx = _sample_coupled_treatment(ev_c["prop"], r_out, _swap_arms)
        # Draw factual Y_ctx from true underlying biology mu_bio (whose exact conditional expectation given
        # visible chart when has_notes==0 equals mu0/mu1 to machine precision!).
        Y_ctx = _sample_coupled_binary_outcome(A_ctx, ev_c["mu0_bio"], ev_c["mu1_bio"], r_out)

        m1_ref = f_ref["has_notes"] > 0.5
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
            histories_ctx=h_ctx,
            histories_q=h_q,
        )
        truth = _package_r3_truth(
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
            is_null_cate=False,
            is_exact_zero_effect=False,
            extra_meta={
                "site_ctx": lex_ctx.site_tag,
                "site_q": lex_q.site_tag,
                "hte_power_regime": "adequately_powered_hte",
                "z_r_score_n_ctx": float(z_r_ref),
                "has_notes_rate_ref": float(np.mean(m1_ref)),
                "has_notes_rate_ctx": float(np.mean(f_ctx["has_notes"])),
                "has_notes_rate_q": float(np.mean(f_q["has_notes"])),
                "prop_mean_has_notes_1_ref": float(np.mean(ev_ref["prop"][m1_ref])),
                "prop_mean_has_notes_0_ref": float(np.mean(ev_ref["prop"][~m1_ref])),
                "has_notes_ctx": f_ctx["has_notes"].copy(),
                "has_notes_q": f_q["has_notes"].copy(),
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr3",
        description="Round 3 informative partial-note presence (has_notes in {0,1}) + cross-site unseen-phrasing multimodal HTE.",
        outcome_type="binary",
        modality="multimodal",
        identification_stratum="identifiable",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Cross-site partial-note oncology EHR cohort (has_notes in {0,1})",
        adjustment_assumption="Exact visible-chart unconfoundedness with 8-state Bayesian marginalization when has_notes==0",
        censoring_assumption="None (uncensored binary)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 3,
            "identifiable": True,
            "hte_power_regime": "adequately_powered_hte",
            "z_r_score_n_ctx": float(z_r_ref),
            "site_ctx": lex_ctx.site_tag,
            "site_q": lex_q.site_tag,
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


# ---------------------------------------------------------------------------
# Law R3-4: Cross-Site Unseen-Phrasing Informative-Censoring RMST (H=365d)
# ---------------------------------------------------------------------------


def _build_r3_04_unseen_site_informative_rmst_multimodal(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """R3-4: Multimodal RMST H=365d where unseen-site clinical text drives BOTH event & censoring hazards."""
    law_id = "r3_04_unseen_site_informative_rmst_multimodal"
    lex_ctx, lex_q = _get_r3_site_lexicons(split)
    base_seed = _split_seed_offset(split) + 400
    n_ctx, n_q_default = 1100, 250
    H = 365.0
    shape_t, shape_c = 1.25, 1.15
    sign = 1.0 if split == "dev" else -1.0
    chol_x = _ar1_cholesky(10, 0.25)
    manual_names = tuple(f"clin_cov_{j}" for j in range(10))

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        site_lex: R3SiteLexicon,
        render_history: bool,
    ) -> tuple[np.ndarray, dict[str, float], PatientHistory | None]:
        x = chol_x @ rng_i.standard_normal(10)
        n_vis = int(rng_i.integers(5, 8))
        days = -np.sort(rng_i.choice(np.arange(2, 175), size=n_vis, replace=False))[::-1].astype(np.float64)
        ac = 0.50 * x[0] + 0.866 * float(rng_i.standard_normal())
        c_pneu = float(0.40 * ac + math.sqrt(1.0 - 0.40**2) * rng_i.standard_normal() > 0.10)
        c_hep = float(0.50 * ac + math.sqrt(1.0 - 0.50**2) * rng_i.standard_normal() > 0.05)
        c_esc = float(0.20 * ac + math.sqrt(1.0 - 0.20**2) * rng_i.standard_normal() > 0.0)

        alb_s = np.round(np.clip(3.85 - 0.34 * ac + 0.13 * rng_i.standard_normal(n_vis), 1.8, 5.2), 2)
        cr_s = np.round(np.clip(1.05 + 0.24 * ac + 0.12 * rng_i.standard_normal(n_vis), 0.5, 4.0), 2)
        fat_s = np.round(np.clip(50.0 + 7.5 * ac + 3.0 * rng_i.standard_normal(n_vis), 15.0, 88.0), 1)
        if rng_i.random() < 0.08:
            cr_s[int(rng_i.integers(0, n_vis))] = round(float(cr_s[0]) * 7.0, 2)

        f_one = {
            "alb_last": float(alb_s[-1]),
            "cr_med": float(np.median(cr_s)),
            "fat_last": float(fat_s[-1]),
            "c_pneu": c_pneu,
            "c_hep": c_hep,
            "c_esc": c_esc,
        }
        if not render_history:
            return x, f_one, None

        bp_lo, bp_hi = site_lex.boilerplate_blocks_range
        n_bp_core = int(rng_i.integers(bp_lo, bp_hi + 1))
        core_bp_idx = rng_i.choice(len(site_lex.copy_forward_blocks), size=min(n_bp_core, len(site_lex.copy_forward_blocks)), replace=False)
        core_bp = [site_lex.copy_forward_blocks[int(bi)] for bi in core_bp_idx]

        notes: list[PatientNote] = []
        for kv, d in enumerate(days):
            segs = [
                site_lex.visit_headers[kv % len(site_lex.visit_headers)],
                site_lex.day_stamp_template.format(day=int(d)),
            ]
            segs.extend(core_bp)
            segs.append(_sample_r3_concept_sentence(site_lex, "immune_pneumonitis", c_pneu, rng_i))
            segs.append(_sample_r3_concept_sentence(site_lex, "hepatic_metastasis", c_hep, rng_i))
            segs.append(_sample_r3_concept_sentence(site_lex, "clonal_escape", c_esc, rng_i))
            notes.append(PatientNote(day=float(d), note_type=site_lex.note_types[kv % len(site_lex.note_types)], text=" ".join(segs)))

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
        site_lex: R3SiteLexicon,
        render_histories: bool,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        X = np.zeros((n, 10), dtype=np.float64)
        keys = ("alb_last", "cr_med", "fat_last", "c_pneu", "c_hep", "c_esc")
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            x_i, f_i, h_i = _gen_one_patient(rngs[i], site_lex=site_lex, render_history=render_histories)
            X[i] = x_i
            for k in keys:
                feats[k][i] = f_i[k]
            if h_i is not None:
                hists.append(h_i)
        return X, feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(4_000)]
    X_ref, f_ref, _ = _gen_cohort(4_000, ref_rngs, site_lex=lex_ctx, render_histories=False)
    alb_norm = FrozenScoreNormalizer.fit(f_ref["alb_last"])
    cr_norm = FrozenScoreNormalizer.fit(f_ref["cr_med"])
    fat_norm = FrozenScoreNormalizer.fit(f_ref["fat_last"])

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_al = np.clip(alb_norm.transform(feats["alb_last"]), -3.5, 3.5)
        z_cr = np.clip(cr_norm.transform(feats["cr_med"]), -3.5, 3.5)
        z_fa = np.clip(fat_norm.transform(feats["fat_last"]), -3.5, 3.5)
        cp = feats["c_pneu"] - 0.5
        ch = feats["c_hep"] - 0.5
        ce = feats["c_esc"] - 0.5

        eta_e = -0.05 + 0.50 * X[:, 0] - 0.35 * z_al + 0.65 * ch - 0.50 * cp + 0.35 * ce
        prop = np.clip(expit(eta_e), 0.10, 0.90)

        # Weibull log-scale linear predictors (higher eta -> shorter survival / faster hazard!)
        eta_ev_base = 0.35 * X[:, 0] - 0.35 * z_al + 0.30 * z_fa + 0.20 * z_cr + 0.65 * ch + 0.55 * cp
        tau_ev = sign * (-0.12 - 0.92 * ce + 0.72 * cp - 0.55 * X[:, 1] - 0.45 * X[:, 1] * ce)
        sc_t0 = 320.0 * np.exp(-np.clip(eta_ev_base - 0.5 * tau_ev, -1.6, 1.6))
        sc_t1 = 320.0 * np.exp(-np.clip(eta_ev_base + 0.5 * tau_ev, -1.6, 1.6))

        # Strong covariate-dependent informative censoring correlated with event hazard & arm-differential!
        eta_ce_cov = 0.25 * X[:, 0] - 0.22 * z_al + 0.20 * z_fa + 0.45 * ch + 0.40 * cp + 0.20 * X[:, 2]
        # Cap eta_ce so min true G(H) >= 0.20 cleanly across both arms!
        # G(H) = exp(-(H / sc_c)^shape_c) >= 0.20  <=>  sc_c >= H / (-log(0.20))^(1/shape_c) ~ 241.5d
        sc_c0 = np.maximum(250.0, 520.0 * np.exp(-np.clip(eta_ce_cov + 0.25, -1.1, 0.72)))
        sc_c1 = np.maximum(250.0, 760.0 * np.exp(-np.clip(eta_ce_cov - 0.25, -1.1, 0.72)))

        or0 = weibull_rmst_oracles(sc_t0, shape_t, sc_c0, shape_c, H, n_grid=260)
        or1 = weibull_rmst_oracles(sc_t1, shape_t, sc_c1, shape_c, H, n_grid=260)
        g_h0 = np.exp(-((H / sc_c0) ** shape_c))
        g_h1 = np.exp(-((H / sc_c1) ** shape_c))

        return _apply_swap_eval(
            {
                "prop": prop,
                "mu0": or0["mu"],
                "mu1": or1["mu"],
                "cate": or1["mu"] - or0["mu"],
                "sigma0_sq": or0["var_eif"],
                "sigma1_sq": or1["var_eif"],
                "sc_t0": sc_t0,
                "sc_t1": sc_t1,
                "sc_c0": sc_c0,
                "sc_c1": sc_c1,
                "g_h0": g_h0,
                "g_h1": g_h1,
                "eta_ev_base": eta_ev_base,
                "eta_ce_cov": eta_ce_cov,
            },
            _swap_arms,
        )

    ev_ref = _eval_pointwise(X_ref, f_ref)
    z_r_ref = _compute_z_r_score(ev_ref["prop"], ev_ref["cate"], ev_ref["sigma0_sq"], ev_ref["sigma1_sq"], n_ctx)

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xc, f_ctx, h_ctx = _gen_cohort(n_ctx, ctx_rngs, site_lex=lex_ctx, render_histories=True)
        Xq, f_q, h_q = _gen_cohort(n_q_eff, q_rngs, site_lex=lex_q, render_histories=True)
        ev_c = _eval_pointwise(Xc, f_ctx)
        ev_q = _eval_pointwise(Xq, f_q)

        A_ctx = _sample_coupled_treatment(ev_c["prop"], r_out, _swap_arms)
        u_t = np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12)
        u_c = np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12)
        sc_t_obs = np.where(A_ctx == 1, ev_c["sc_t1"], ev_c["sc_t0"])
        sc_c_obs = np.where(A_ctx == 1, ev_c["sc_c1"], ev_c["sc_c0"])
        T_ev = sc_t_obs * ((-np.log(u_t)) ** (1.0 / shape_t))
        T_ce = sc_c_obs * ((-np.log(u_c)) ** (1.0 / shape_c))
        ev_time = np.minimum(T_ev, T_ce).astype(np.float64)
        ev_ind = (T_ev <= T_ce).astype(np.int8)
        y_trunc = np.minimum(ev_time, H).astype(np.float64)
        t_eval = np.minimum(ev_time, H)
        true_g_obs = np.exp(-((t_eval / sc_c_obs) ** shape_c)).astype(np.float64)

        c_rate0 = float(np.mean((ev_ind == 0) & (ev_time < H) & (A_ctx == 0)) / max(float(np.mean(A_ctx == 0)), 1e-6))
        c_rate1 = float(np.mean((ev_ind == 0) & (ev_time < H) & (A_ctx == 1)) / max(float(np.mean(A_ctx == 1)), 1e-6))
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
            histories_ctx=h_ctx,
            histories_q=h_q,
            event_time_ctx=ev_time,
            event_indicator_ctx=ev_ind,
            rmst_horizon=H,
        )
        truth = _package_r3_truth(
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
            horizon=H,
            censor_rate_ctx=c_rate_all,
            is_null_cate=False,
            is_exact_zero_effect=False,
            extra_meta={
                "site_ctx": lex_ctx.site_tag,
                "site_q": lex_q.site_tag,
                "hte_power_regime": "adequately_powered_hte",
                "z_r_score_n_ctx": float(z_r_ref),
                "min_true_G_H_ref": float(min(np.min(ev_ref["g_h0"]), np.min(ev_ref["g_h1"]))),
                "ev_ce_eta_corr_ref": float(np.corrcoef(ev_ref["eta_ev_base"], ev_ref["eta_ce_cov"])[0, 1]),
                "censor_rate_arm0_ctx": c_rate0,
                "censor_rate_arm1_ctx": c_rate1,
                "censor_shape": float(shape_c),
                "true_g_obs_ctx": true_g_obs,
                "true_censor_scale_ctx": sc_c_obs.copy(),
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr3",
        description="Round 3 cross-site unseen-phrasing multimodal RMST (H=365d) with informative censoring.",
        outcome_type="rmst",
        modality="multimodal",
        identification_stratum="identifiable",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Cross-site survival oncology EHR cohort (RMST H=365d)",
        adjustment_assumption="Exact multimodal unconfoundedness",
        censoring_assumption="Covariate- & arm-dependent Weibull informative censoring (min G_H >= 0.20)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 3,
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

_R3_BUILDERS: dict[str, Callable[..., RepeatedDrawLaw]] = {
    "r3_01_unseen_site_notes_only_hte_bin": _build_r3_01_unseen_site_notes_only_hte_bin,
    "r3_02_unseen_site_copyforward_late_null_bin": _build_r3_02_unseen_site_copyforward_late_null_bin,
    "r3_03_partial_notes_informative_presence_cross_modal_bin": _build_r3_03_partial_notes_informative_presence_cross_modal_bin,
    "r3_04_unseen_site_informative_rmst_multimodal": _build_r3_04_unseen_site_informative_rmst_multimodal,
}

_R3_LAW_CACHE: dict[tuple[SplitType, str, bool], RepeatedDrawLaw] = {}


def _get_cached_r3_law(law_id: str, split: SplitType, *, swap_arms: bool = False) -> RepeatedDrawLaw:
    if law_id not in _R3_BUILDERS:
        raise ValueError(f"Unknown Round 3 law_id {law_id!r}; expected one of {ADVERSARIAL_R3_LAW_IDS}")
    key = (split, law_id, bool(swap_arms))
    if key not in _R3_LAW_CACHE:
        _R3_LAW_CACHE[key] = _R3_BUILDERS[law_id](split, _swap_arms=swap_arms)
    return _R3_LAW_CACHE[key]


def get_adversarial_healthcare_r3_laws(split: SplitType = "dev") -> list[RepeatedDrawLaw]:
    """Return all 4 Round 3 unseen-phrasing cross-site transfer laws for ``split``."""
    return [_get_cached_r3_law(lid, split, swap_arms=False) for lid in ADVERSARIAL_R3_LAW_IDS]


def get_adversarial_healthcare_r3_dev_laws() -> list[RepeatedDrawLaw]:
    """Return the 4 Round 3 ``dev`` unseen-phrasing cross-site transfer laws."""
    return get_adversarial_healthcare_r3_laws("dev")


def get_adversarial_healthcare_r3_sealed_eval_laws() -> list[RepeatedDrawLaw]:
    """Return the 4 Round 3 ``sealed_eval`` laws (QA/audit ONLY; NEVER tune estimators on sealed_eval!)."""
    return get_adversarial_healthcare_r3_laws("sealed_eval")


def build_swapped_adversarial_r3_law(law_id: str, split: SplitType = "dev") -> RepeatedDrawLaw:
    """Return the exact coupled treatment-swapped version (A <-> 1 - A) of a Round 3 law."""
    return _get_cached_r3_law(law_id, split, swap_arms=True)


def sample_adversarial_r3_draw_with_nq(
    law_id: str,
    split: SplitType,
    draw_idx: int,
    *,
    n_q: int | None = None,
    swap_arms: bool = False,
) -> tuple[FactualStudy, OracleTruth]:
    """Sample a Round 3 draw with optional custom ``n_q`` (for zero query-batch leakage verification)."""
    law = _get_cached_r3_law(law_id, split, swap_arms=swap_arms)
    fn = law.metadata["_sampler_with_nq"]
    return fn(draw_idx, n_q)
