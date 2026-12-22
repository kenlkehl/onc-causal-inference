"""Paired Underpowered vs Adequately-Powered HTE Companion Suite for Messy Healthcare EHRs.

Directly implements the HTE statistical-power stratification standard:
each clinical EHR mechanism is instantiated as a **matched pair**:
  - ``underpowered_hte`` (small genuine ``tau_sd > 0`` at realistic ``n_ctx = 450-500``,
    Robinson 1-D non-centrality ``Z_R ~ 1.8-2.8`` where even an oracle-feature R-learner
    barely improves over flat ATE -> success = unbiased ATE + calibrated 95% CI coverage
    + safe shrinkage ``PEHE <= flat``, NOT forced ``alpha > 0``), AND
  - ``adequately_powered_hte`` (exact same messy-EHR mechanism at ``n_ctx = 1600-1800``
    with stronger modifier contrast, ``Z_R ~ 12-19`` where an oracle-feature R-learner
    cuts PEHE by ``>= 45-65%`` -> success = unbiased ATE + strong CATE recovery!).

Three Matched Messy-Healthcare Pairs (6 Laws Total, all ``identifiable=True``):
1. Pair A (Binary Multimodal + MAR Manual + Cross-Modal 3-Way Interaction):
   - ``pwr01a_cross_modal_3way_bin_underpowered`` (``n_ctx=450``)
   - ``pwr01b_cross_modal_3way_bin_powered`` (``n_ctx=1800``)
2. Pair B (Continuous Pure Notes-Only Copy-Forward + Mixed-Unit Prose Labs, ``X_manual=None``):
   - ``pwr02a_messy_notes_cont_underpowered`` (``n_ctx=450``)
   - ``pwr02b_messy_notes_cont_powered`` (``n_ctx=1600``)
3. Pair C (RMST H=365d Multimodal + Informative Covariate-Dependent Censoring + Outlier Lab Typos):
   - ``pwr03a_informative_rmst_underpowered`` (``n_ctx=500``)
   - ``pwr03b_informative_rmst_powered`` (``n_ctx=1600``)

Strict Anti-Overfitting Hygiene:
- Disjoint ``PWR_DEV_LEXICON`` vs ``PWR_SEALED_EVAL_LEXICON`` (0% exact/note-type/4-gram
  overlap across splits, 0% overlap with Round 1, Round 2, Tier 1, Lexicon D, Lexicon F,
  AND 0% ``<num>``-normalized rendered-note within-sentence 4-gram overlap!).
- Opaque SHA-256 study IDs (``ahp_<10hex>``) leaking zero power regime, pair, or split.
- Bit-exact ``0.0`` query-batch independence & bit-exact realized factual treatment-swap coupling.
- Source-locked ``compute_power_sealed_eval_manifest()`` hashing generator + scorer sources.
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
from .repeated_draw_eval import RepeatedDrawLaw
from .schema import OracleTruth

SplitType = Literal["dev", "sealed_eval"]
HTEPowerRegime = Literal["underpowered_hte", "adequately_powered_hte"]

ADVERSARIAL_POWER_LAW_IDS: tuple[str, ...] = (
    "pwr01a_cross_modal_3way_bin_underpowered",
    "pwr01b_cross_modal_3way_bin_powered",
    "pwr02a_messy_notes_cont_underpowered",
    "pwr02b_messy_notes_cont_powered",
    "pwr03a_informative_rmst_underpowered",
    "pwr03b_informative_rmst_powered",
)


# ---------------------------------------------------------------------------
# Strictly Disjoint Power-Suite Lexicons: DEV vs SEALED_EVAL (0% overlap!)
# AND 0% overlap with Round 1, Round 2, Tier 1, Lexicon D, Lexicon F!
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PowerClinicalLexicon:
    """Disjoint messy EHR clinical phrasing, boilerplate & mixed-unit prose templates."""

    split_tag: SplitType
    note_types: tuple[str, ...]
    visit_headers: tuple[str, ...]
    copy_forward_blocks: tuple[str, ...]
    concept_phrases: Mapping[str, Mapping[str, tuple[str, ...]]]
    prose_lab_templates: Mapping[str, tuple[str, ...]]
    prose_numeric_distractors: tuple[str, ...]
    distractor_notes: tuple[tuple[str, str], ...]
    day_stamp_template: str
    p_scaled_units: float
    boilerplate_blocks_range: tuple[int, int]


PWR_DEV_LEXICON = PowerClinicalLexicon(
    split_tag="dev",
    note_types=(
        "sarcoma_gi_clinic_record",
        "ambulatory_chemo_flowsheet",
        "subspecialty_consult_note",
        "cross_modality_scan_digest",
        "precision_genomics_board",
        "patient_navigation_log",
    ),
    visit_headers=(
        "Sarcoma and GI Oncology Clinic | South Tower Floor 8 | Attending note finalized.",
        "Ambulatory Infusion Flowsheet | Treatment Bay 12 | RN verification posted.",
        "Subspecialty Consult Record | Interdisciplinary plan documented in chart.",
        "Genomics Case Conference | Pharmacy reconciliation checked electronically.",
    ),
    copy_forward_blocks=(
        (
            "Prepopulated outpatient script panel names irbesartan, fluvastatin, lansoprazole, "
            "folic acid, and magnesium oxide without dosage modifications. Local chain pharmacy "
            "fill log aligns with verbal tally at rooming."
        ),
        (
            "Prepopulated general symptom template lists oak pollen itch, presbyopic reading "
            "specs, mild left ankle stiffness on waking, and consistent restorative sleep lacking "
            "drenching sweats."
        ),
        (
            "Prepopulated physical exam grid notes symmetric pupils reactive bilaterally, clear "
            "oropharynx without exudate, non-palpable thyroid isthmus, brisk radial amplitude, "
            "pink nailbeds, and balanced Romberg stance."
        ),
        (
            "Prepopulated psychosocial blurb cites retired high-school librarian living with partner, "
            "minimal youthful tobacco discontinued thirty-five years ago, rare summer beer, and "
            "documented measles plus pneumovax records in statewide registry."
        ),
        (
            "Prepopulated teaching handout explains oral fluid logs, gentle mucosal care, rapid "
            "febrile neutropenia triage card, evening oncology hotline, and dry pantry storage for "
            "specialty blister foils."
        ),
        (
            "Prepopulated legal checklist logs advance healthcare proxy scanned under documents, "
            "next-of-kin mobile verified, interpreter declined politely, and copay grant ledger "
            "active without billing lapse."
        ),
        (
            "Prepopulated operative summary notes childhood adenoidectomy, routine arthroscopic "
            "meniscus trim, and screening endoscopic exam showing benign gastric fundic polyps "
            "lacking atypia."
        ),
    ),
    concept_phrases={
        "stromal_activation": {
            "affirmed_active": (
                "Biopsy transcriptome confirms marked desmoplastic stromal remodeling as collagen pathways fire strongly.",
                "Fresh tissue profiling reveals dense cancer-associated fibroblasts with TGF-beta matrix stiffening now.",
                "Active fibrotic stromal profile shows dense myofibroblast clusters and collagen deposition on biopsy.",
                "Pronounced desmoplastic stromal remodeling drives heightened fibrotic microenvironment hyperactivation.",
                "Recent core biopsy from active tumor bed showed dense stromal fibrosis and brisk active fibroblast signaling.",
                "Current core sample from main tumor shows brisk active desmoplastic stromal activation now.",
            ),
            "negated_absent": (
                "Pathology review shows sparse quiescent stroma without desmoplastic remodeling or fibroblast activation.",
                "Zero cancer-associated fibroblast enrichment or active TGF-beta stromal signature detected on specimen.",
            ),
            "uncertain_hedged": (
                "Focal mild collagen thickening of ambiguous meaning cannot prove active stromal pathway upregulation.",
                "Borderline heterogeneous stromal staining leaves fibrotic microenvironment classification inconclusive.",
            ),
            "historical_resolved": (
                "Distant scar biopsy from nine years prior reflected healed surgical fibrosis rather than active tumor stroma.",
                "Remote historical fibrous tract near old port site carries zero current stromal activation.",
            ),
        },
        "metabolic_syndrome_flare": {
            "affirmed_active": (
                "Metabolic panel confirms severe hyperglycemia with rising insulin requirements and lipid imbalance.",
                "Documents refractory glycemic instability, severe hypertriglyceridemia, and escalating insulin need.",
                "Marked persistent postprandial glucose surges with high fasting sugars clearly confirm active flare today.",
                "Confirmed severe lipid surge directly reflecting active steroid-worsened glycemic instability in clinics.",
                "Ongoing steroid-induced glucose surges require escalating insulin doses at scheduled visits.",
                "Persistent refractory hyperglycemia drives severe metabolic derangement across all lab runs.",
            ),
            "negated_absent": (
                "Metabolic panel remains tightly euglycemic without insulin resistance flare or lipid dysregulation.",
                "Denies refractory glycemic instability, severe hypertriglyceridemia, or escalating diabetic therapy.",
            ),
            "uncertain_hedged": (
                "Single borderline postprandial glucose elevation of unclear cause does not confirm active metabolic flare.",
                "Equivocal mild triglyceride bump possibly reflecting non-fasting draw rather than systemic dysregulation.",
            ),
            "historical_resolved": (
                "Transient steroid-induced glucose spike four years earlier normalized completely upon taper.",
                "Earlier mild gestational hyperglycemia decades back left zero chronic metabolic derangement.",
            ),
        },
        "vascular_vulnerability": {
            "affirmed_active": (
                "Confirmed advanced microvascular fragility, recurrent limb claudication, and hypertensive arteriopathy persist here.",
                "Active symptomatic microvascular disease, stiff arteries, and clear peripheral perfusion losses.",
                "Persistent exertional calf cramping after brief walks clearly proves active vascular claudication now.",
                "Abnormal ankle-brachial reading confirms progressive arterial narrowing with endothelial fragility.",
                "Active peripheral arterial disease across both legs limits walking with impaired duplex flows here.",
                "Marked endothelial fragility with wide pulse pressures signals ongoing systemic vascular disease.",
            ),
            "negated_absent": (
                "Intact peripheral arterial circulation without claudication, endothelial fragility, or advanced vascular compromise.",
                "No symptomatic microvascular disease, arterial stiffness, or peripheral perfusion deficit found.",
            ),
            "uncertain_hedged": (
                "Intermittent mild calf cramping after long walks remains indeterminate for true vascular claudication.",
                "Borderline ankle-brachial reading of uncertain reproducibility without definite arterial narrowing.",
            ),
            "historical_resolved": (
                "Remote superficial calf phlebitis eight years back recanalized fully with normal duplex flow since.",
                "Old resolved radial hematoma following distant angiogram imposes zero ongoing vascular fragility.",
            ),
        },
        "cachexia_syndrome": {
            "affirmed_active": (
                "Body composition reveals pronounced wasting with steep weight drop, sparse muscle bulk, and anorexia.",
                "Severe catabolic wasting, rapid weight decline, and active neoplastic cachexia continues.",
                "Severe brisk lean-mass muscle erosion and refractory anorexia confirm active cancer cachexia now.",
                "Marked refractory appetite loss with rapid tissue erosion establishes active cachexia.",
                "Ongoing severe weight drop with deep temporal muscle wasting confirms active malignant cachexia clearly.",
                "Active refractory appetite loss with marked muscle depletion drives severe progressive wasting.",
            ),
            "negated_absent": (
                "Body composition stays well nourished with steady weight, preserved muscle bulk, and hearty appetite.",
                "Zero catabolic wasting, unintentional weight drop, or active neoplastic cachexia present.",
            ),
            "uncertain_hedged": (
                "Modest two-pound seasonal scale fluctuation of unclear origin falls short of diagnosing cachexia.",
                "Equivocal brief appetite dip after dental cleaning lacks objective sarcopenic wasting.",
            ),
            "historical_resolved": (
                "Temporary weight dip during viral gastroenteritis five years earlier rebounded fully to baseline weight.",
                "Past transient appetite loss after distant jaw procedure resolved without lingering sarcopenia.",
            ),
        },
    },
    prose_lab_templates={
        "ferritin_prose": (
            "Iron storage chemistry returned serum ferritin measuring {val} on morning tube.",
            "Inflammatory iron panel posted ferritin concentration at {val} via core lab.",
            "Hematologic iron assay quantified circulating ferritin equal to {val} today.",
            "Routine chemistry printout recorded serum ferritin value of {val} cleanly.",
        ),
        "hgb_prose": (
            "Complete blood profile logged hemoglobin concentration reaching {val} on draw.",
            "Red-cell hematology strip reported venous hemoglobin measuring {val} pre-cycle.",
            "Automated counter verified circulating hemoglobin level at {val} from sample.",
            "Baseline marrow check posted serum hemoglobin figure of {val} today.",
        ),
    },
    prose_numeric_distractors=(
        "Clinic check-in kiosk wait spanned {val} minutes before vitals intake.",
        "Patient logged {val} weekly stretching sessions inside physical therapy diary.",
        "Pharmacy courier delivered {val} ice packs inside insulated shipping cooler.",
    ),
    distractor_notes=(
        (
            "valet_ticket_record",
            "Lobby attendant scanned outpatient valet voucher, confirmed wheelchair availability, and stamped garage exit slip.",
        ),
        (
            "portal_survey_receipt",
            "Patient experience portal recorded completed waiting-room satisfaction card without any clinical symptom updates.",
        ),
    ),
    day_stamp_template="Clinical timeline index day {day}.",
    p_scaled_units=0.18,
    boilerplate_blocks_range=(1, 2),
)


PWR_SEALED_EVAL_LEXICON = PowerClinicalLexicon(
    split_tag="sealed_eval",
    note_types=(
        "satellite_infusion_summary",
        "regional_heme_onc_note",
        "telemedicine_follow_sheet",
        "radiology_correlative_memo",
        "virtual_tumor_huddle",
        "rural_care_coord_entry",
    ),
    visit_headers=(
        "Satellite Infusion Center | North Annex Wing | Physician review countersigned.",
        "Regional Hematology Oncology | Suite 210 | Nurse practitioner intake signed.",
        "Telemedicine Continuity Sheet | Remote video visit logged into repository.",
        "Virtual Tumor Huddle | Outpatient pharmacist confirmed active medication list.",
    ),
    copy_forward_blocks=(
        (
            "Duplicated home medication sheet specifies candesartan, pitavastatin, rabeprazole, "
            "biotin, and calcium citrate with steady refill intervals. Regional pharmacy claims "
            "match caregiver bottle audit."
        ),
        (
            "Duplicated baseline review mentions late-summer ragweed itch, reading magnifiers "
            "for small print, mild right wrist creakiness when typing, and dependable overnight "
            "slumber free of febrile chills."
        ),
        (
            "Duplicated routine examination documents symmetric brow elevation, clear nasal "
            "passages, mobile cervical spine lacking rigidity, strong ulnar pulses, warm toes, "
            "and smooth heel-to-shin testing."
        ),
        (
            "Duplicated lifestyle narrative notes retired municipal accountant residing with spouse, "
            "brief adolescent smoking ceased forty-five years back, occasional dinner sherry, and "
            "verified diphtheria plus zoster shots archived digitally."
        ),
        (
            "Duplicated patient safety guide outlines oral hydration goals, mild saline mouthwashes, "
            "urgent temperature escalation magnet, weekend clinician callback roster, and opaque "
            "organizer storage for oral agents."
        ),
        (
            "Duplicated administrative sheet confirms healthcare directive uploaded into chart, "
            "emergency telephone confirmed accurate, interpreter service unneeded, and foundation "
            "copay enrollment renewed smoothly."
        ),
        (
            "Duplicated surgical history cites distant wisdom tooth extraction, uncomplicated "
            "umbilical mesh repair, and screening bowel exam showing innocuous mucosal folds "
            "without dysplasia."
        ),
    ),
    concept_phrases={
        "stromal_activation": {
            "affirmed_active": (
                "Microscopic stroma looks dense and hypercellular with brisk desmoplastic expansion and fibroblast activity.",
                "Active reactive myofibroblast profile and brisk TGF-beta fibrotic remodeling on core tissue now.",
                "Dense coarse fibrous bands look widespread and clearly establish ongoing reactive stromal upregulation.",
                "Pronounced dense matrix staining proves exuberant desmoplastic microenvironment activation.",
                "Fresh biopsy of the active primary mass this week showed dense fibrotic stroma around all tumor clusters.",
                "Fresh fibrotic stromal bands around solid tumor beds show active neoplastic microstroma.",
            ),
            "negated_absent": (
                "Microscopic stroma looks quiet and paucicellular with zero desmoplastic expansion or fibroblast activation.",
                "Absent reactive myofibroblast signature and no TGF-beta fibrotic remodeling seen on core tissue.",
            ),
            "uncertain_hedged": (
                "Patchy subtle fibrous bands remain ambiguous and insufficient to establish reactive stromal activation.",
                "Indeterminate faint matrix staining leaves desmoplastic microenvironment status unresolved.",
            ),
            "historical_resolved": (
                "Old biopsy of an abdominal incision scar ten years back showed benign healed collagen unrelated to tumor.",
                "Distant fibrotic callus from prior orthopedic pin carries zero active neoplastic stroma.",
            ),
        },
        "metabolic_syndrome_flare": {
            "affirmed_active": (
                "Glycemic homeostasis stays unstable with rising insulin dosing, dyslipidemic stress, plus dysglycemia.",
                "Severe uncontrolled hyperglycemia, sharp lipid surge, and worsening diabetic instability now.",
                "Repeated steeply raised random blood sugars with poor control clearly verify metabolic flare today.",
                "Severe non-fasting lipid readout confirms ongoing cardiometabolic decompensation plus hyperglycemia.",
                "Active steroid-related sugar surges require climbing basal insulin across clinic visits today.",
                "Ongoing severe refractory glucose intolerance drives persistently high fasting blood sugar now.",
            ),
            "negated_absent": (
                "Glycemic homeostasis stays steady without insulin escalation, dyslipidemic strain, or metabolic flare.",
                "Zero uncontrolled hyperglycemia, severe lipid surge, or worsening diabetic instability noted.",
            ),
            "uncertain_hedged": (
                "Isolated mildly raised random blood sugar of uncertain relevance fails to diagnose metabolic flare.",
                "Borderline non-fasting lipid readout lacks confirmation of sustained cardiometabolic decompensation.",
            ),
            "historical_resolved": (
                "Brief dexamethasone-related sugar bump six years back resolved entirely once steroids stopped.",
                "Remote mild postpartum glucose intolerance decades prior left normal fasting sugars thereafter.",
            ),
        },
        "vascular_vulnerability": {
            "affirmed_active": (
                "Impaired peripheral vascular perfusion with severe exertional claudication and arterial fragility here.",
                "Active symptomatic vasculopathy, overt arterial rigidity, and limb perfusion insufficiency.",
                "Frequent painful shin tightness on short walks confirms active arterial claudication on exam.",
                "Abnormal damped pulse tracing yields convincing evidence of progressive arterial vasoconstriction.",
                "Ongoing diffuse arterial vessel disease across lower limbs stays clearly seen on follow-up ultrasound.",
                "Active systemic vascular disease with rigid vessels confirms marked vascular fragility today.",
            ),
            "negated_absent": (
                "Healthy peripheral vascular perfusion with zero exertional claudication or systemic arterial fragility.",
                "Absent symptomatic vasculopathy, endothelial stiffness, or limb perfusion limitation today.",
            ),
            "uncertain_hedged": (
                "Occasional mild shin tightness on steep hills stays equivocal for true arterial claudication.",
                "Indeterminate borderline pulse tracing lacks convincing evidence of peripheral vascular narrowing.",
            ),
            "historical_resolved": (
                "Prior minor superficial leg vein clot seven years earlier resolved completely on follow-up ultrasound.",
                "Healed remote forearm bruise after blood donation leaves zero lasting vascular vulnerability.",
            ),
        },
        "cachexia_syndrome": {
            "affirmed_active": (
                "Nutritional reserves drop sharply with falling scale readings, hollowed muscle mass, and sparse appetite.",
                "Marked involuntary weight decline, sarcopenic muscle erosion, and active malignant cachexia noted.",
                "Steep rapid weight drop of severe clinical impact across recent weeks confirms overt cachexia.",
                "Severe refractory early satiety accompanies marked lean-mass loss and active wasting.",
                "Fast lean-mass drop with hollowed temporal muscles clearly verifies severe malignant cachexia now.",
                "Severe ongoing appetite failure paired with hypercatabolic breakdown drives relentless skeletal wasting.",
            ),
            "negated_absent": (
                "Nutritional reserves stay intact with stable scale readings, solid lean musculature, and strong appetite.",
                "No involuntary weight decline, sarcopenic muscle erosion, or malignant cachexia syndrome detected.",
            ),
            "uncertain_hedged": (
                "Slight brief weight dip of unclear significance after travel does not establish true cachexia.",
                "Ambiguous transient early satiety lacks objective lean-mass loss or wasting criteria.",
            ),
            "historical_resolved": (
                "Short-lived weight drop during influenza recovery four years earlier fully regained baseline mass.",
                "Distant temporary appetite reduction after dental surgery resolved completely without lingering wasting.",
            ),
        },
    },
    prose_lab_templates={
        "ferritin_prose": (
            "Serum iron storage workup yielded ferritin readout hitting {val} via peripheral draw.",
            "Laboratory iron profile documented circulating ferritin totaling {val} from outpatient sample.",
            "Acute-phase iron test showed ferritin level near {val} upon verification.",
            "Chemistry ledger entered serum ferritin amount hitting {val} before review.",
        ),
        "hgb_prose": (
            "Peripheral blood count returned venous hemoglobin totaling {val} via lab analyzer.",
            "Erythroid hematology sheet documented circulating hemoglobin hitting {val} before infusion.",
            "Morning marrow panel displayed hemoglobin readout reaching {val} during morning check.",
            "Hematology summary posted venous hemoglobin amount equal to {val} from venipuncture.",
        ),
    },
    prose_numeric_distractors=(
        "Satellite lobby triage check took {val} minutes prior to rooming.",
        "Home exercise booklet recorded {val} gentle mobility drills over weekend.",
        "Mail courier packed {val} gel coolants inside pharmacy transit box.",
    ),
    distractor_notes=(
        (
            "transit_pass_memo",
            "Reception issued regional bus pass, verified elevator access, and printed appointment reminder receipt.",
        ),
        (
            "portal_feedback_ping",
            "Electronic survey system logged clinic cleanliness rating with zero medical regimen changes.",
        ),
    ),
    day_stamp_template="Visit offset stamp day {day}.",
    p_scaled_units=0.78,
    boilerplate_blocks_range=(2, 3),
)


def _get_pwr_lexicon(split: SplitType) -> PowerClinicalLexicon:
    if split == "dev":
        return PWR_DEV_LEXICON
    if split == "sealed_eval":
        return PWR_SEALED_EVAL_LEXICON
    raise ValueError(f"Unknown split {split!r}; expected 'dev' or 'sealed_eval'")


def _collect_pwr_lexicon_strings(lex: PowerClinicalLexicon) -> list[str]:
    out: list[str] = []
    out.extend(lex.note_types)
    out.extend(lex.visit_headers)
    out.extend(lex.copy_forward_blocks)
    out.append(lex.day_stamp_template)
    for states in lex.concept_phrases.values():
        for tup in states.values():
            out.extend(tup)
    for tup in lex.prose_lab_templates.values():
        out.extend(tup)
    out.extend(lex.prose_numeric_distractors)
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
    st = s.strip()
    return (len(st), len(st.split()), st.count(","), st.count("-"), sum(c.isupper() for c in st))


def _check_lexicon_state_length_word_balance(lex: PowerClinicalLexicon) -> list[str]:
    """Verify exact 6-vs-6 joint 5-tuple (len, words, comma, hyphen, upper) bijection per concept."""
    issues: list[str] = []
    for cname, states in lex.concept_phrases.items():
        aff = list(states["affirmed_active"])
        abs_pool = (
            list(states["negated_absent"])
            + list(states["uncertain_hedged"])
            + list(states["historical_resolved"])
        )
        if len(aff) != len(abs_pool):
            issues.append(f"{lex.split_tag}.{cname}: count mismatch {len(aff)} vs {len(abs_pool)}")
            continue
        aff_sig = sorted(_surface_5tuple(s) for s in aff)
        abs_sig = sorted(_surface_5tuple(s) for s in abs_pool)
        if aff_sig != abs_sig:
            issues.append(f"{lex.split_tag}.{cname}: 5-tuple mismatch {aff_sig} vs {abs_sig}")
    return issues


def audit_power_lexicon_disjointness() -> dict[str, Any]:
    """Verify 0% dev-vs-sealed overlap AND exact active-vs-absent (char_len, word_count, entropy) balance."""
    dev_s = set(_collect_pwr_lexicon_strings(PWR_DEV_LEXICON))
    sea_s = set(_collect_pwr_lexicon_strings(PWR_SEALED_EVAL_LEXICON))
    exact_overlap = sorted(dev_s & sea_s)
    note_type_overlap = sorted(set(PWR_DEV_LEXICON.note_types) & set(PWR_SEALED_EVAL_LEXICON.note_types))
    dev_4g = _extract_four_grams(list(dev_s))
    sea_4g = _extract_four_grams(list(sea_s))
    four_gram_overlap = sorted(" ".join(g) for g in (dev_4g & sea_4g))
    balance_issues = (
        _check_lexicon_state_length_word_balance(PWR_DEV_LEXICON)
        + _check_lexicon_state_length_word_balance(PWR_SEALED_EVAL_LEXICON)
    )
    return {
        "passed": (
            len(exact_overlap) == 0
            and len(note_type_overlap) == 0
            and len(four_gram_overlap) == 0
            and len(balance_issues) == 0
        ),
        "n_dev_strings": len(dev_s),
        "n_sealed_strings": len(sea_s),
        "exact_overlap": exact_overlap,
        "note_type_overlap": note_type_overlap,
        "four_gram_overlap": four_gram_overlap,
        "length_word_balance_issues": balance_issues,
    }


def _split_seed_offset(split: SplitType) -> int:
    # Disjoint from Round 1 (41k/51k), Round 2 (61k/71k), and all existing suites.
    return 81_000 if split == "dev" else 91_000


def compute_power_sealed_eval_manifest() -> dict[str, Any]:
    """Deterministic integrity manifest locking Power-Suite ``sealed_eval`` lexicons, seeds, generator & scorer source."""
    this_dir = Path(__file__).resolve().parent
    gen_source_sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    scorer_h = hashlib.sha256()
    for fname in ("metrics.py", "oracles.py", "repeated_draw_eval.py"):
        scorer_h.update(fname.encode("utf-8"))
        scorer_h.update(b"\x00")
        scorer_h.update((this_dir / fname).read_bytes())
        scorer_h.update(b"\x00")
    scorer_source_sha = scorer_h.hexdigest()

    payload = {
        "suite": "adversarial_healthcare_power_sealed_eval",
        "version": 2,
        "law_ids": list(ADVERSARIAL_POWER_LAW_IDS),
        "dev_seed_offset": _split_seed_offset("dev"),
        "sealed_eval_seed_offset": _split_seed_offset("sealed_eval"),
        "sealed_lexicon_strings": sorted(_collect_pwr_lexicon_strings(PWR_SEALED_EVAL_LEXICON)),
        "sealed_p_scaled_units": PWR_SEALED_EVAL_LEXICON.p_scaled_units,
        "sealed_boilerplate_range": list(PWR_SEALED_EVAL_LEXICON.boilerplate_blocks_range),
        "generator_source_sha256": gen_source_sha,
        "scorer_source_sha256": scorer_source_sha,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    disj = audit_power_lexicon_disjointness()
    return {
        "suite": payload["suite"],
        "version": 2,
        "n_laws": len(ADVERSARIAL_POWER_LAW_IDS),
        "law_ids": list(ADVERSARIAL_POWER_LAW_IDS),
        "disjointness_passed": bool(disj["passed"]),
        "generator_source_sha256": gen_source_sha,
        "scorer_source_sha256": scorer_source_sha,
        "manifest_sha256": digest,
    }


def extract_power_exact_potential_outcomes(truth: OracleTruth) -> dict[str, np.ndarray]:
    """Return exact ground-truth query potential outcomes under canonical naming."""
    return {
        "true_prop": truth.prop_q.copy(),
        "true_y0": truth.mu0_q.copy(),
        "true_y1": truth.mu1_q.copy(),
        "true_ite": truth.cate_q.copy(),
    }


# ---------------------------------------------------------------------------
# Self-Contained Exact Analytical Helpers
# ---------------------------------------------------------------------------


def _opaque_study_id(split: SplitType, law_id: str, base_seed: int, draw_idx: int) -> str:
    h = hashlib.sha256(f"ahp|{split}|{law_id}|{base_seed}|{draw_idx}".encode("utf-8")).hexdigest()[:10]
    return f"ahp_{h}"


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
        z_grid = np.random.default_rng(2029).standard_normal(40_000)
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
                    for wi, w in enumerate(w_list):
                        wb = w[s:e]
                        q_vars[wi][i] += float(wb @ self.block_cov @ wb)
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
    if "scale_t0" in ev and "scale_t1" in ev:
        out["scale_t0"] = ev["scale_t1"]
        out["scale_t1"] = ev["scale_t0"]
    if "scale_c0" in ev and "scale_c1" in ev:
        out["scale_c0"] = ev["scale_c1"]
        out["scale_c1"] = ev["scale_c0"]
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


def _exact_robinson_1d_z(
    eval_ref: Mapping[str, np.ndarray],
    n_ctx: int,
) -> float:
    """Exact 1-DOF Robinson R-score non-centrality parameter Z_R on reference population.

    For S = sum_i (A_i - e_i) * delta(X_i) * (Y_i - m(X_i) - (A_i - e_i) * psi):
      E[S] = n * E[e(1-e) * delta^2]
      Var_H0(S) = n * E[e(1-e) * delta^2 * ((1-e) * v1_eif + e * v0_eif)]
      Z_R = E[S] / sqrt(Var_H0(S))
    """
    e = np.clip(np.asarray(eval_ref["prop"], dtype=np.float64), 1e-4, 1.0 - 1e-4)
    cate = np.asarray(eval_ref["cate"], dtype=np.float64)
    delta = cate - float(np.mean(cate))
    v0 = np.asarray(eval_ref.get("eif_sigma0_sq", eval_ref["sigma0_sq"]), dtype=np.float64)
    v1 = np.asarray(eval_ref.get("eif_sigma1_sq", eval_ref["sigma1_sq"]), dtype=np.float64)
    num = float(np.mean(e * (1.0 - e) * (delta ** 2)))
    if num <= 1e-18:
        return 0.0
    den = float(np.mean(e * (1.0 - e) * (delta ** 2) * ((1.0 - e) * v1 + e * v0)))
    return float(math.sqrt(float(n_ctx)) * num / math.sqrt(max(den, 1e-18)))


def _sample_pwr_concept_sentence(
    lex: PowerClinicalLexicon,
    concept: str,
    active: float,
    rng_i: np.random.Generator,
) -> str:
    """Sample uniformly from 6-element length/word-matched active vs absent pools (0 length/repetition leakage!)."""
    states = lex.concept_phrases[concept]
    if active > 0.5:
        pool = states["affirmed_active"]
    else:
        pool = states["negated_absent"] + states["uncertain_hedged"] + states["historical_resolved"]
    return str(pool[int(rng_i.integers(0, len(pool)))])


def _format_pwr_prose_lab(kind: str, val: float, *, use_scaled: bool) -> str:
    if kind == "ferritin_prose":
        if use_scaled:
            return f"{val * 2.247:.1f} pmol/L"
        return f"{int(round(val))} ng/mL"
    if kind == "hgb_prose":
        if use_scaled:
            return f"{int(round(val * 10.0))} g/L"
        return f"{val:.1f} g/dL"
    return f"{val:.1f}"


_PWR_POINTWISE_EVALUATORS: dict[tuple[SplitType, str, bool], Callable[..., dict[str, np.ndarray]]] = {}
_PWR_CUSTOM_NQ_SAMPLERS: dict[tuple[SplitType, str, bool], Callable[[int, int | None], tuple[FactualStudy, OracleTruth]]] = {}
_PWR_INSTANCE_CACHE: dict[tuple[SplitType, str, bool], RepeatedDrawLaw] = {}


def _package_pwr_truth(
    *,
    study_id: str,
    split: SplitType,
    law_id: str,
    pair_id: str,
    hte_power_regime: HTEPowerRegime,
    outcome_type: OutcomeType,
    modality: ModalityType,
    n_ctx: int,
    n_q: int,
    eval_ref: dict[str, np.ndarray],
    eval_ctx: dict[str, np.ndarray],
    eval_q: dict[str, np.ndarray],
    outcome_scale: float,
    horizon: float | None = None,
    censor_rate_ctx: float | None = None,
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
    z_rob = _exact_robinson_1d_z(eval_ref, n_ctx)
    e_r = eval_ref["prop"]
    naive_diff = float(
        np.sum(e_r * eval_ref["mu1"]) / max(float(np.sum(e_r)), 1e-12)
        - np.sum((1.0 - e_r) * eval_ref["mu0"]) / max(float(np.sum(1.0 - e_r)), 1e-12)
    )
    naive_bias = naive_diff - eif["ate_pop"]
    n_ref_eval = int(len(eval_ref["cate"]))
    ate_pop_ref_mc_se = float(np.std(eval_ref["cate"], ddof=1) / math.sqrt(float(n_ref_eval)))
    meta: dict[str, Any] = {
        "law_id": law_id,
        "pair_id": pair_id,
        "hte_power_regime": hte_power_regime,
        "split": split,
        "identifiable": True,
        "n_ref": n_ref_eval,
        "ate_pop_ref_mc_se": ate_pop_ref_mc_se,
        "z_robinson_1d_ref": z_rob,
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
        tier=f"adversarial_healthcare_power_{split}",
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
        is_null_cate=False,
        is_exact_zero_effect=False,
        active_manual_cols=active_manual_cols,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Pair A: Binary Multimodal Cross-Modal 3-Way Interaction + MAR Manual
# ---------------------------------------------------------------------------


def _build_pair_a_cross_modal_3way_bin(
    split: SplitType,
    *,
    powered: bool,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Matched Pair A: Cross-modal 3-way CATE (manual anchor x PRO slope x buried text concept) + MAR."""
    law_id = (
        "pwr01b_cross_modal_3way_bin_powered"
        if powered
        else "pwr01a_cross_modal_3way_bin_underpowered"
    )
    regime: HTEPowerRegime = "adequately_powered_hte" if powered else "underpowered_hte"
    pair_id = "pair_a_cross_modal_3way_bin"
    lex = _get_pwr_lexicon(split)
    base_seed = _split_seed_offset(split) + (150 if powered else 100)
    n_ctx, n_q_default = (1800, 300) if powered else (450, 240)
    mar_rate = 0.20 if split == "dev" else 0.26
    mar = _BlockGaussianMAREngine(n_blocks=3, block_size=4, rho=0.72, target_non_anchor_miss=mar_rate)
    manual_names = tuple(f"pwr_tab_{j:02d}" for j in range(12))
    bp_lo, bp_hi = lex.boilerplate_blocks_range

    # Matched clinically authentic triple-positive cross-modal synergy (manual x PRO slope x text);
    # ONLY HTE modifier magnitude & sample size change across the matched pair!
    tau_3way_coef = 5.20 if powered else 1.05
    tau_2way_coef = 1.10 if powered else 0.22

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        render_history: bool,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float], PatientHistory | None]:
        xf, xo = mar.sample_one(rng_i)
        c_str = float(0.25 * xf[0] + math.sqrt(1.0 - 0.0625) * rng_i.standard_normal() > 0.0)
        c_met = float(0.45 * xf[4] + math.sqrt(1.0 - 0.2025) * rng_i.standard_normal() > 0.10)

        n_vis = int(rng_i.integers(4, 7))
        days = -np.sort(rng_i.choice(np.arange(2, 165), size=n_vis, replace=False))[::-1].astype(np.float64)
        t_rel = (days - days[-1]) / 365.0
        cr_s = np.round(np.clip(1.10 + 0.26 * xf[4] + 0.09 * rng_i.standard_normal(n_vis), 0.48, 4.2), 2)
        sym_sl = float(7.5 * xf[8] + 6.5 * rng_i.standard_normal())
        sym_s = np.round(np.clip(48.0 + 6.0 * xf[4] + sym_sl * t_rel + 1.8 * rng_i.standard_normal(n_vis), 15.0, 88.0), 1)

        f_one = {
            "cr_med": float(np.median(cr_s)),
            "sym_slope": _ols_slope_yr(days, sym_s),
            "c_str": c_str,
            "c_met": c_met,
        }
        if not render_history:
            return xf, xo, f_one, None

        pros: dict[str, tuple[tuple[float, float], ...]] = {
            "pro_symptom_index": tuple((float(d), float(v)) for d, v in zip(days, sym_s)),
        }
        for pk in range(3):
            nv = np.round(np.clip(50.0 + 10.0 * rng_i.standard_normal(n_vis), 15.0, 88.0), 1)
            pros[f"pro_noise_{pk}"] = tuple((float(d), float(v)) for d, v in zip(days, nv))

        notes: list[PatientNote] = []
        for kv, d in enumerate(days):
            segs = [
                lex.visit_headers[kv % len(lex.visit_headers)],
                lex.day_stamp_template.format(day=int(d)),
            ]
            n_bp = int(rng_i.integers(bp_lo, bp_hi + 1))
            for bi in rng_i.choice(len(lex.copy_forward_blocks), size=min(n_bp, len(lex.copy_forward_blocks)), replace=False):
                segs.append(lex.copy_forward_blocks[int(bi)])
            segs.append(_sample_pwr_concept_sentence(lex, "stromal_activation", c_str, rng_i))
            segs.append(_sample_pwr_concept_sentence(lex, "metabolic_syndrome_flare", c_met, rng_i))
            notes.append(PatientNote(day=float(d), note_type=lex.note_types[kv % len(lex.note_types)], text=" ".join(segs)))

        dt, dtxt = lex.distractor_notes[int(rng_i.integers(0, len(lex.distractor_notes)))]
        notes.append(PatientNote(day=float(-rng_i.integers(4, 160)), note_type=dt, text=dtxt))
        notes.sort(key=lambda nt: nt.day)
        hist = PatientHistory(
            notes=tuple(notes),
            labs={"creatinine": tuple((float(d), float(v)) for d, v in zip(days, cr_s))},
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
        keys = ("cr_med", "sym_slope", "c_str", "c_met")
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
    sl_norm = FrozenScoreNormalizer.fit(f_ref["sym_slope"])

    w_base = np.zeros(mar.p, dtype=np.float64)
    w_base[0], w_base[1], w_base[4], w_base[5] = 0.35, 0.35, 0.45, 0.35
    w0 = w_base.copy()
    w1 = w_base.copy()

    def _eval_pointwise(X_obs: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_cr = np.clip(cr_norm.transform(feats["cr_med"]), -3.5, 3.5)
        z_sl = np.clip(sl_norm.transform(feats["sym_slope"]), -3.5, 3.5)
        X_cond, (var0_m, var1_m) = mar.conditional_mean_and_quad_var(X_obs, (w0, w1))
        c_str = feats["c_str"]

        eta_e = (
            -0.05
            + 0.55 * X_cond[:, 0]
            + 0.55 * X_cond[:, 4]
            + 0.45 * X_cond[:, 5]
            + 0.45 * z_cr
            + 0.65 * (feats["c_met"] - 0.5)
        )
        prop = np.clip(expit(eta_e), 0.10, 0.90)

        g_base = -0.25 + 0.45 * z_cr + 0.65 * (feats["c_met"] - 0.5) + 0.25 * z_sl + 0.20 * (X_obs[:, 4] ** 2 - 1.0)
        # Clinically authentic triple-positive cross-modal responder synergy (manual anchor x PRO slope x buried text)
        triple_syn = expit(1.8 * (X_obs[:, 0] + 0.25)) * expit(1.8 * (z_sl + 0.25)) * c_str - 0.16
        pair_syn = (expit(1.6 * X_obs[:, 0]) - 0.5) * (c_str - 0.5)
        g_tau = 0.15 + tau_3way_coef * triple_syn + tau_2way_coef * pair_syn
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

    _PWR_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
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
        eta_full = ev_c["g_base"] + (eff_a - 0.5) * ev_c["g_tau"] + _rowwise_dot(Xf_c, w_base)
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
        truth = _package_pwr_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            pair_id=pair_id,
            hte_power_regime=regime,
            outcome_type="binary",
            modality="multimodal",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=1.0,
            active_manual_cols=(0, 1, 4, 5, 8),
            extra_meta={"tau_3way_coef": tau_3way_coef},
        )
        return study, truth

    _PWR_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahp",
        description=f"[{split} | {regime}] Matched Pair A: cross-modal 3-way CATE (MAR manual x PRO slope x buried text) at n={n_ctx}",
        identification_stratum="identifiable",
        outcome_type="binary",
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population=f"Matched multimodal 3-way EHR cohort ({regime})",
        adjustment_assumption="Exact visible-chart MAR exchangeability",
        censoring_assumption="None (uncensored binary)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "pair_id": pair_id, "hte_power_regime": regime, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Pair B: Pure Messy Notes-Only Copy-Forward + Mixed-Unit Prose Labs (Continuous)
# ---------------------------------------------------------------------------


def _build_pair_b_messy_notes_cont(
    split: SplitType,
    *,
    powered: bool,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Matched Pair B: Pure messy notes-only copy-forward + mixed-unit prose ferritin/Hgb (continuous)."""
    law_id = (
        "pwr02b_messy_notes_cont_powered"
        if powered
        else "pwr02a_messy_notes_cont_underpowered"
    )
    regime: HTEPowerRegime = "adequately_powered_hte" if powered else "underpowered_hte"
    pair_id = "pair_b_messy_notes_cont"
    lex = _get_pwr_lexicon(split)
    base_seed = _split_seed_offset(split) + (250 if powered else 200)
    n_ctx, n_q_default = (1600, 300) if powered else (450, 240)
    bp_lo, bp_hi = lex.boilerplate_blocks_range

    tau_scale = 1.15 if powered else 0.32
    noise_sd = 1.45 if powered else 1.75

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        render_history: bool,
    ) -> tuple[dict[str, float], PatientHistory | None]:
        lat = float(rng_i.standard_normal())
        c_vasc = float(0.45 * lat + math.sqrt(1.0 - 0.2025) * rng_i.standard_normal() > 0.05)
        c_cach = float(0.50 * lat + math.sqrt(1.0 - 0.25) * rng_i.standard_normal() > 0.10)

        fer_val = float(int(round(float(np.clip(math.exp(5.30 + 0.65 * (0.40 * lat + 0.90 * rng_i.standard_normal())), 28.0, 1800.0)))))
        hgb_val = round(float(np.clip(12.2 - 1.10 * lat + 1.25 * rng_i.standard_normal(), 7.4, 16.4)), 1)

        f_one = {
            "c_vasc": c_vasc,
            "c_cach": c_cach,
            "fer_log": math.log(max(fer_val, 1.0)),
            "hgb": hgb_val,
        }
        if not render_history:
            return f_one, None

        n_notes = int(rng_i.integers(6, 9))
        days = -np.sort(rng_i.choice(np.arange(2, 175), size=n_notes, replace=False))[::-1].astype(np.float64)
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
            segs.append(_sample_pwr_concept_sentence(lex, "vascular_vulnerability", c_vasc, rng_i))
            segs.append(_sample_pwr_concept_sentence(lex, "cachexia_syndrome", c_cach, rng_i))
            if kv == 0 or kv == n_notes - 1:
                use_sc_f = bool(rng_i.random() < lex.p_scaled_units)
                tf = lex.prose_lab_templates["ferritin_prose"]
                segs.append(str(tf[int(rng_i.integers(0, len(tf)))]).format(val=_format_pwr_prose_lab("ferritin_prose", fer_val, use_scaled=use_sc_f)))
                use_sc_h = bool(rng_i.random() < lex.p_scaled_units)
                th = lex.prose_lab_templates["hgb_prose"]
                segs.append(str(th[int(rng_i.integers(0, len(th)))]).format(val=_format_pwr_prose_lab("hgb_prose", hgb_val, use_scaled=use_sc_h)))
            if kv % 2 == 1:
                dn = lex.prose_numeric_distractors[int(rng_i.integers(0, len(lex.prose_numeric_distractors)))]
                segs.append(dn.format(val=int(rng_i.integers(5, 65))))
            notes.append(PatientNote(day=float(d), note_type=lex.note_types[kv % len(lex.note_types)], text=" ".join(segs)))

        dt, dtxt = lex.distractor_notes[int(rng_i.integers(0, len(lex.distractor_notes)))]
        notes.append(PatientNote(day=float(-rng_i.integers(4, 170)), note_type=dt, text=dtxt))
        notes.sort(key=lambda nt: nt.day)
        return f_one, PatientHistory(notes=tuple(notes), labs={}, vitals={}, pros={})

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        render_histories: bool,
    ) -> tuple[dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        keys = ("c_vasc", "c_cach", "fer_log", "hgb")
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
    fer_norm = FrozenScoreNormalizer.fit(f_ref["fer_log"])
    hgb_norm = FrozenScoreNormalizer.fit(f_ref["hgb"])

    def _eval_pointwise(feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_f = np.clip(fer_norm.transform(feats["fer_log"]), -3.5, 3.5)
        z_h = np.clip(hgb_norm.transform(feats["hgb"]), -3.5, 3.5)
        cv = feats["c_vasc"] - 0.5
        cc = feats["c_cach"] - 0.5

        eta_e = -0.05 + 0.90 * cc + 0.65 * cv + 0.55 * z_f - 0.50 * z_h
        prop = np.clip(expit(eta_e), 0.10, 0.90)

        g_base = 8.0 + 1.45 * cc + 0.95 * cv + 0.85 * z_f - 0.80 * z_h
        g_tau = 0.45 + tau_scale * (1.25 * cv + 0.70 * z_f - 0.60 * z_h)
        mu0 = g_base - 0.5 * g_tau
        mu1 = g_base + 0.5 * g_tau
        var_arr = np.full(len(z_f), noise_sd ** 2, dtype=np.float64)
        ev = {
            "prop": prop,
            "mu0": mu0,
            "mu1": mu1,
            "cate": mu1 - mu0,
            "sigma0_sq": var_arr,
            "sigma1_sq": var_arr.copy(),
        }
        return _apply_swap_eval(ev, _swap_arms)

    _PWR_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
    ev_ref = _eval_pointwise(f_ref)
    y_scale = float(np.sqrt(np.var(0.5 * (ev_ref["mu0"] + ev_ref["mu1"])) + noise_sd ** 2))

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
        mu_f = np.where(A_ctx == 1, ev_c["mu1"], ev_c["mu0"])
        Y_ctx = (mu_f + noise_sd * r_out.standard_normal(n_ctx)).astype(np.float64)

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
        truth = _package_pwr_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            pair_id=pair_id,
            hte_power_regime=regime,
            outcome_type="continuous",
            modality="longitudinal_text_only",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=y_scale,
            extra_meta={"tau_scale": tau_scale, "noise_sd": noise_sd},
        )
        return study, truth

    _PWR_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahp",
        description=f"[{split} | {regime}] Matched Pair B: pure messy copy-forward notes + mixed-unit prose labs (continuous) at n={n_ctx}",
        identification_stratum="identifiable",
        outcome_type="continuous",
        modality="longitudinal_text_only",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population=f"Pure unstructured oncology note stream ({regime})",
        adjustment_assumption="Exact unconfoundedness given visible note stream & prose labs",
        censoring_assumption="None (uncensored continuous)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "pair_id": pair_id, "hte_power_regime": regime, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Pair C: Multimodal Informative-Censoring RMST (H=365d) + Outlier Lab Typos
# ---------------------------------------------------------------------------


def _build_pair_c_informative_rmst(
    split: SplitType,
    *,
    powered: bool,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Matched Pair C: Multimodal informative-censoring RMST (H=365d) + outlier lab typos."""
    law_id = (
        "pwr03b_informative_rmst_powered"
        if powered
        else "pwr03a_informative_rmst_underpowered"
    )
    regime: HTEPowerRegime = "adequately_powered_hte" if powered else "underpowered_hte"
    pair_id = "pair_c_informative_rmst"
    lex = _get_pwr_lexicon(split)
    base_seed = _split_seed_offset(split) + (350 if powered else 300)
    n_ctx, n_q_default = (1600, 300) if powered else (500, 240)
    H = 365.0
    kt, kc = 1.30, 1.20
    manual_names = tuple(f"rmst_tab_{j:02d}" for j in range(8))
    bp_lo, bp_hi = lex.boilerplate_blocks_range

    mod_scale = 0.45 if powered else 0.09
    min_scale_c = H / ((-math.log(0.20)) ** (1.0 / kc))

    def _gen_one_patient(
        rng_i: np.random.Generator,
        *,
        render_history: bool,
    ) -> tuple[np.ndarray, dict[str, float], PatientHistory | None]:
        x = rng_i.standard_normal(len(manual_names))
        ac = float(0.45 * x[0] + 0.40 * x[2] + 0.55 * rng_i.standard_normal())
        c_str = float(0.35 * x[1] + math.sqrt(1.0 - 0.1225) * rng_i.standard_normal() > 0.0)
        c_cach = float(0.50 * ac + math.sqrt(1.0 - 0.25) * rng_i.standard_normal() > 0.10)

        n_vis = int(rng_i.integers(4, 7))
        days = -np.sort(rng_i.choice(np.arange(2, 165), size=n_vis, replace=False))[::-1].astype(np.float64)
        cr_s = np.round(np.clip(1.10 + 0.28 * ac + 0.09 * rng_i.standard_normal(n_vis), 0.50, 4.2), 2)
        alb_s = np.round(np.clip(3.85 - 0.30 * ac + 0.09 * rng_i.standard_normal(n_vis), 1.9, 5.1), 2)
        if rng_i.random() < 0.10:
            cr_s[int(rng_i.integers(0, n_vis))] = round(float(cr_s[0]) * 7.0, 2)
        t_rel = (days - days[-1]) / 365.0
        qol_s = np.round(np.clip(55.0 - 7.0 * ac + (6.0 * x[1] + 5.0 * rng_i.standard_normal()) * t_rel + 1.8 * rng_i.standard_normal(n_vis), 15.0, 90.0), 1)

        f_one = {
            "cr_med": float(np.median(cr_s)),
            "alb_med": float(np.median(alb_s)),
            "qol_slope": _ols_slope_yr(days, qol_s),
            "c_str": c_str,
            "c_cach": c_cach,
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
            segs.append(_sample_pwr_concept_sentence(lex, "stromal_activation", c_str, rng_i))
            segs.append(_sample_pwr_concept_sentence(lex, "cachexia_syndrome", c_cach, rng_i))
            notes.append(PatientNote(day=float(d), note_type=lex.note_types[kv % len(lex.note_types)], text=" ".join(segs)))

        hist = PatientHistory(
            notes=tuple(notes),
            labs={
                "creatinine": tuple((float(d), float(v)) for d, v in zip(days, cr_s)),
                "albumin": tuple((float(d), float(v)) for d, v in zip(days, alb_s)),
            },
            vitals={},
            pros={"pro_qol": tuple((float(d), float(v)) for d, v in zip(days, qol_s))},
        )
        return x, f_one, hist

    def _gen_cohort(
        n: int,
        rngs: Sequence[np.random.Generator],
        *,
        render_histories: bool,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        X = np.zeros((n, len(manual_names)), dtype=np.float64)
        keys = ("cr_med", "alb_med", "qol_slope", "c_str", "c_cach")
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
    cr_norm = FrozenScoreNormalizer.fit(f_ref["cr_med"])
    al_norm = FrozenScoreNormalizer.fit(f_ref["alb_med"])
    qs_norm = FrozenScoreNormalizer.fit(f_ref["qol_slope"])

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_cr = np.clip(cr_norm.transform(feats["cr_med"]), -3.5, 3.5)
        z_al = np.clip(al_norm.transform(feats["alb_med"]), -3.5, 3.5)
        z_qs = np.clip(qs_norm.transform(feats["qol_slope"]), -3.5, 3.5)

        risk = 0.45 * X[:, 0] + 0.35 * z_cr - 0.45 * z_al + 0.65 * (feats["c_cach"] - 0.5)
        mod = 0.65 * X[:, 1] + 0.55 * z_qs + 0.90 * (feats["c_str"] - 0.5)

        eta_e = -0.05 - 1.10 * risk + 0.40 * X[:, 1] + 0.40 * (feats["c_str"] - 0.5)
        prop = np.clip(expit(eta_e), 0.10, 0.90)

        st0 = np.exp(np.clip(5.78 - 0.45 * risk - mod_scale * mod, 4.1, 7.6))
        st1 = np.exp(np.clip(5.92 - 0.45 * risk + mod_scale * mod, 4.1, 7.6))

        # Covariate-dependent arm-differential informative censoring (min G_H >= 0.20)
        sc0 = np.maximum(np.exp(np.clip(6.05 - 0.38 * risk - 0.25 * (feats["c_cach"] - 0.5), 5.3, 8.2)), min_scale_c)
        sc1 = np.maximum(np.exp(np.clip(6.62 - 0.38 * risk + 0.25 * (feats["c_cach"] - 0.5), 5.3, 8.2)), min_scale_c)

        or0 = weibull_rmst_oracles(st0, kt, sc0, kc, H, n_grid=365)
        or1 = weibull_rmst_oracles(st1, kt, sc1, kc, H, n_grid=365)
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
            "scale_c0": sc0,
            "scale_c1": sc1,
        }
        return _apply_swap_eval(ev, _swap_arms)

    _PWR_POINTWISE_EVALUATORS[(split, law_id, _swap_arms)] = _eval_pointwise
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
        sc = np.where(A_ctx == 1, ev_c["scale_c1"], ev_c["scale_c0"])
        T = st * ((-np.log(np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12))) ** (1.0 / kt))
        C = sc * ((-np.log(np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12))) ** (1.0 / kc))
        t_obs = np.minimum(T, C).astype(np.float64)
        ev_ind = (T <= C).astype(np.int8)
        cens_rate = float(np.mean((C < T) & (C < H)))
        # Exact true covariate-conditional censoring survival G_{A_i}(min(T_obs_i, H) | X_i) for oracle evals
        t_eval = np.minimum(t_obs, H)
        true_g_obs_ctx = np.exp(-np.clip((t_eval / sc) ** kc, 0.0, 50.0)).astype(np.float64)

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
        truth = _package_pwr_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            pair_id=pair_id,
            hte_power_regime=regime,
            outcome_type="rmst",
            modality="multimodal",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=H,
            horizon=H,
            censor_rate_ctx=cens_rate,
            active_manual_cols=(0, 1, 2),
            extra_meta={"mod_scale": mod_scale, "true_g_obs_ctx": true_g_obs_ctx},
        )
        return study, truth

    _PWR_CUSTOM_NQ_SAMPLERS[(split, law_id, _swap_arms)] = _sampler_with_nq

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahp",
        description=f"[{split} | {regime}] Matched Pair C: multimodal informative-censoring RMST (H=365d) + lab typos at n={n_ctx}",
        identification_stratum="identifiable",
        outcome_type="rmst",
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population=f"Multimodal informative-censoring RMST cohort ({regime})",
        adjustment_assumption="Exact covariate-conditional exchangeability & independent censoring (min G_H >= 0.20)",
        censoring_assumption="Arm-differential covariate-dependent Weibull censoring with strictly positive follow-up support",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={"split": split, "law_id": law_id, "pair_id": pair_id, "hte_power_regime": regime, "identifiable": True},
    )


# ---------------------------------------------------------------------------
# Public Registry & Split Entry Points
# ---------------------------------------------------------------------------

_PWR_LAW_BUILDERS: Mapping[str, Callable[..., RepeatedDrawLaw]] = {
    "pwr01a_cross_modal_3way_bin_underpowered": lambda sp, _swap_arms=False: _build_pair_a_cross_modal_3way_bin(sp, powered=False, _swap_arms=_swap_arms),
    "pwr01b_cross_modal_3way_bin_powered": lambda sp, _swap_arms=False: _build_pair_a_cross_modal_3way_bin(sp, powered=True, _swap_arms=_swap_arms),
    "pwr02a_messy_notes_cont_underpowered": lambda sp, _swap_arms=False: _build_pair_b_messy_notes_cont(sp, powered=False, _swap_arms=_swap_arms),
    "pwr02b_messy_notes_cont_powered": lambda sp, _swap_arms=False: _build_pair_b_messy_notes_cont(sp, powered=True, _swap_arms=_swap_arms),
    "pwr03a_informative_rmst_underpowered": lambda sp, _swap_arms=False: _build_pair_c_informative_rmst(sp, powered=False, _swap_arms=_swap_arms),
    "pwr03b_informative_rmst_powered": lambda sp, _swap_arms=False: _build_pair_c_informative_rmst(sp, powered=True, _swap_arms=_swap_arms),
}


def _get_or_build_pwr_law(law_id: str, split: SplitType, *, swap_arms: bool = False) -> RepeatedDrawLaw:
    key = (split, law_id, bool(swap_arms))
    if key not in _PWR_INSTANCE_CACHE:
        _PWR_INSTANCE_CACHE[key] = _PWR_LAW_BUILDERS[law_id](split, _swap_arms=bool(swap_arms))
    return _PWR_INSTANCE_CACHE[key]


def get_adversarial_healthcare_power_laws(split: SplitType = "dev") -> list[RepeatedDrawLaw]:
    """Return all 6 paired Underpowered vs Adequately-Powered HTE laws for the requested split."""
    if split not in ("dev", "sealed_eval"):
        raise ValueError(f"Unsupported split: {split!r}; expected 'dev' or 'sealed_eval'")
    return [_get_or_build_pwr_law(lid, split, swap_arms=False) for lid in ADVERSARIAL_POWER_LAW_IDS]


def get_adversarial_healthcare_power_dev_laws() -> list[RepeatedDrawLaw]:
    """Return the 6 ``dev`` paired HTE power laws."""
    return get_adversarial_healthcare_power_laws("dev")


def get_adversarial_healthcare_power_sealed_eval_laws() -> list[RepeatedDrawLaw]:
    """Return the 6 ``sealed_eval`` paired HTE power laws (final verification ONLY)."""
    return get_adversarial_healthcare_power_laws("sealed_eval")


def build_swapped_adversarial_power_law(law_id: str, split: SplitType = "dev") -> RepeatedDrawLaw:
    """Build exact treatment-swapped twin (A <-> 1 - A) of a power-suite law."""
    if law_id not in _PWR_LAW_BUILDERS:
        raise KeyError(f"Unknown power law_id: {law_id!r}")
    return _get_or_build_pwr_law(law_id, split, swap_arms=True)


def sample_adversarial_power_draw_with_nq(
    law_id: str,
    split: SplitType,
    draw_idx: int,
    n_q: int,
    *,
    swap_arms: bool = False,
) -> tuple[FactualStudy, OracleTruth]:
    """Draw a Power-Suite cohort with custom ``n_q`` to verify exact bit-for-bit query-batch independence."""
    key = (split, law_id, bool(swap_arms))
    if key not in _PWR_CUSTOM_NQ_SAMPLERS:
        _get_or_build_pwr_law(law_id, split, swap_arms=bool(swap_arms))
    return _PWR_CUSTOM_NQ_SAMPLERS[key](int(draw_idx), int(n_q))


__all__ = [
    "ADVERSARIAL_POWER_LAW_IDS",
    "HTEPowerRegime",
    "PWR_DEV_LEXICON",
    "PWR_SEALED_EVAL_LEXICON",
    "PowerClinicalLexicon",
    "SplitType",
    "audit_power_lexicon_disjointness",
    "build_swapped_adversarial_power_law",
    "compute_power_sealed_eval_manifest",
    "extract_power_exact_potential_outcomes",
    "get_adversarial_healthcare_power_dev_laws",
    "get_adversarial_healthcare_power_laws",
    "get_adversarial_healthcare_power_sealed_eval_laws",
    "sample_adversarial_power_draw_with_nq",
]
