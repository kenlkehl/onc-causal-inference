"""Round 9 Adversarial Healthcare Benchmark Suite (`adv_r9_dev` and `adv_r9_sealed`).

Provides two strictly disjoint, leak-free synthetic causal inference suites:
  - ``adv_r9_dev``: 26 laws x 4 independent draws (104 dev studies; iterative development & ablations).
  - ``adv_r9_sealed``: 26 strictly disjoint, structurally distinct laws x 8 independent
    draws (208 sealed studies; locked for final one-shot frozen evaluation; ZERO estimator
    runs prior to unanimous freeze sign-off).

Design & Anti-Shortcut Guarantees (M1g Final Zero-Blocker Closure):
  1. All 6 mandatory Round 9 stress families (F1..F6), all 6 clinical data streams
     (notes incl. continuous overlapping-unit equal-width SI numeric mentions, dated
     encounters, vitals, labs, PROs, optional ``X_manual``), and all 3 outcome types
     (``binary``, ``continuous``, ``rmst``), with unified ``n_ctx`` across standard laws
     and trap/control pairs plus matched strong-IV and valid small-sample negative controls.
  2. Exact observable-chart measurability: discrete-census laws verify ``_read_record``
     exact round-trip on every generated patient BEFORE sampling treatment, outcome, or
     follow-up; continuous-observable laws (wide panels and ``f3_numeric_notes``)
     evaluate exact analytic conditional functions strictly on the rendered/parsed
     observed data (using unified NumPy ``np.round(..., 6)`` rounding across scalar
     rendering, parsing, and MC references for exact ``0.0`` ULP parity, and exact
     analytic population ATEs whenever symmetry holds).
  3. Zero text surface, assertion-word, or multi-tokenizer shortcuts:
     - Strictly disjoint ``R9_DEV_*`` vs ``R9_SEALED_*`` lexicons (0% shared polarity
       tokens, 0% overlap with ALL prior R1..R8 and Power polarity words, 0% 4-gram
       overlap on BOTH isolated phrases AND cross-sentence rendered notes against all
       prior benchmark files).
     - Within each split, 4 shared + 2 ctx-local + 2 q-local slots preserve natural
       clinical polarity (verified frozen ``TinyOncBERT`` CTX -> Q transfer AUROC >= 0.97
       isolated, >= 0.91 on first-4 fillers, and >= 0.90 across all 10 fillers overall
       & local-only across all 12 concepts).
     - Exact character, word-length, punctuation, capitalization, total-subtoken, and
       per-word-subtoken parity across ALL 50 recursively discovered pinned
       ``(primary, config, supplementary)`` locally cached nonempty HuggingFace tokenizer
       configurations (loaded 50/50 strictly via config-aware ``AutoTokenizer``) on isolated
       sentences AND all 10 fillers in BOTH orders, INCLUDING all 3 states (negated,
       affirmed, missing_placeholder) for ``c5``.
  4. Zero numeric-note, encounter, or tabular shortcuts:
     - ``f3_numeric_notes`` renders identical 3-role inventories on BOTH early and recent
       notes (50% date-free chronology even under per-patient random shuffling), draws
       printed numbers with CONSTANT 3-digit width ``W === 3`` identically across paired
       equal-character-length SI unit branches (``P(unit | D) == 0.50`` everywhere;
       ``s_unit_len === 0``) with strictly disjoint cross-visit ratio support ``(b/a)^2 < R``,
       and evaluates globally ``C^1``-smooth odd multi-harmonic canonical SI log-ratio waves
       ``psi_j(log(V_r / V_e))`` (vanishing with zero derivative at branch boundaries so
       zero jump occurs on ``R``), collapsing ALL single-visit additive template-free
       unit-signed attacks (linear, centered quadratic, middle-10/15/20/25%, empirical-rank
       cosine, 3-level folded rank, all 9 leading-digit categories, and arbitrary ``b*(D)``),
       linear & even 2-visit same-unit attacks, digit-blind ``W*s``, ``frac(log10)``,
       nonlinear unit-blind/value-blind GBDT & quantile splines, order-symmetrization,
       BoW, ``P:98-101`` paired value randomization, and TinyOncBERT token-length controls
       (up to ``<= 1e-6`` 3-digit display-grid discretization around exact continuous zero;
       note continuous numeric strings naturally vary in raw subtoken count across BPE/WordPiece
       tokenizers and are not claimed to have constant per-value token counts).
     - Encounters generate nuisance schedules, settings, system availability, and lags
       independently of clinical state, substituting ONLY active clinical codes read by
       the decoder into pre-allocated compatible slots (preserving ordinary opposite-system
       codes; 0% setting, chronology, availability, or unintended single-system shortcuts
       on F3, F5 walls, F1, F2, and F4), with 100% disjoint dev vs sealed AND 100% prior-
       round (R1..R8) disjoint clinical codebooks.
     - Small ``X_manual`` panels use exact 6-decimal truncated-normal midpoint quantile-threshold
       encoding (analytic TV <= 2.0e-7 << 2e-5 on every active role; zero hole/spike/skew)
       with randomized per-law active coordinates. Wide panels (``d >= 216``) use equalized
       block sizes, permuted coordinates, and matched marginals/missingness/clipping.
  5. Exact symmetric treatment-swap equivariance for sharp covariate-stratified, discrete-
     schedule-sharp (including missing-arm ``assess[0]`` lower bound), and unstratified
     Manski bounds (``[L', U'] == [-U, -L]``), explicit separation of ``structurally_identified``
     vs operational ``ate_feasible``, and bit-exact per-row query-prefix independence.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import re
import struct
from dataclasses import asdict, dataclass
from functools import lru_cache
from numbers import Integral
from typing import Any, Literal

import numpy as np
from scipy.special import expit, ndtr, ndtri

from benchmarks.swarm_bench_v1.schema import OracleTruth
from oci.swarm_pipeline.schema import (
    FactualStudy,
    ModalityType,
    OutcomeType,
    PatientEncounter,
    PatientHistory,
    PatientNote,
)

__all__ = [
    "R9_DEV_CTX_LEXICON",
    "R9_DEV_Q_LEXICON",
    "R9_DEV_NUMERIC_TEMPLATES",
    "R9_SEALED_CTX_LEXICON",
    "R9_SEALED_Q_LEXICON",
    "R9_SEALED_NUMERIC_TEMPLATES",
    "R9Law",
    "compute_r9_dev_manifest",
    "compute_r9_sealed_eval_manifest",
    "get_adversarial_healthcare_r9_dev_laws",
    "get_adversarial_healthcare_r9_sealed_eval_laws",
]

SplitType = Literal["dev", "sealed_eval"]

_DEV_DRAWS = tuple(range(4))
_SEALED_DRAWS = tuple(range(8))

_DEV_ROOT = (2718281828, 1618033988, 3141592653, 919000102)
_SEALED_ROOT = (4019283746, 2938475610, 1928374650, 929000203)

_SPLITS = ("context", "query", "study", "reference")
_PHASES = (
    "census",
    "manual",
    "specialty",
    "background",
    "assignment",
    "outcome",
    "followup",
    "shift_mask",
    "id",
)

# Distinct survival horizons & scheduled assessments between dev and sealed
_SURV_CFG = {
    "dev": {
        "horizon": 360.0,
        "assess": (45.0, 120.0, 225.0, 315.0),
        "censor": (75.0, 165.0, 270.0),
    },
    "sealed_eval": {
        "horizon": 280.0,
        "assess": (35.0, 98.0, 175.0, 245.0),
        "censor": (63.0, 133.0, 210.0),
    },
}

_STUDENT_DF_DEV = 5
_STUDENT_DF_SEALED = 6
_N_REF_MC = 250_000

# Truncated N(0, 1) bounds for small X_manual quantile-threshold encoding
_TRUNC_LO = -3.5
_TRUNC_HI = 3.5
_F_LO = float(ndtr(_TRUNC_LO))
_F_HI = float(ndtr(_TRUNC_HI))

# Wide panel configurations (ALL dimensions exact multiples of block size -> equalized block degrees!)
# Active logical roles are mapped through deterministic law-specific random column permutations!
_WIDE_CFG = {
    "dev": {
        "d_cont": 240,
        "d_bin": 216,
        "d_rmst": 216,
        "d_dense": 216,  # 12 blocks x 18 cols (equalized!)
        "block": 12,
        "dense_block": 18,
        "dense_active_blocks": 3,  # 54 active cols across 3 blocks
        "rho": 0.45,
        "p_miss": 0.08,
        "n_active_cont": 5,
        "n_active_bin": 5,
        "n_active_rmst": 6,  # z0 shared ev+cens+A, z1 ev+A, z2/z3 mod, z4 pure cens distractor, z5 ev+cens!
    },
    "sealed_eval": {
        "d_cont": 252,
        "d_bin": 228,
        "d_rmst": 228,
        "d_dense": 240,  # 12 blocks x 20 cols (equalized!)
        "block": 12,
        "dense_block": 20,
        "dense_active_blocks": 3,  # 60 active cols across 3 blocks
        "rho": 0.48,
        "p_miss": 0.08,
        "n_active_cont": 5,
        "n_active_bin": 5,
        "n_active_rmst": 6,
    },
}

# Small multimodal manual width (zero unused keys; active col indices randomized per law!)
_SMALL_MANUAL_CFG = {
    "dev": {"d": 12},
    "sealed_eval": {"d": 14},
}


# ---------------------------------------------------------------------------
# Strictly Disjoint DEV vs SEALED Clinical Lexicons
# (0% R5..R8 polarity overlap, 0% DEV vs SEALED overlap, 0 mismatches across ALL 27 local HF tokenizers,
#  4 shared + 2 ctx-local + 2 q-local slots per concept with TinyOncBERT CTX->Q AUROC == 1.000,
#  and 3-state exact 27-tokenizer parity including unrelated administrative missing_placeholder on c5!)
# ---------------------------------------------------------------------------


def _make_concept_slots(neg: str, pos: str, templates: tuple[str, ...]) -> tuple[dict[str, str], ...]:
    return tuple(
        {"negated_absent": t.format(neg), "affirmed_active": t.format(pos)} for t in templates
    )


def _make_three_state_slots(
    neg: str, pos: str, pairs: tuple[tuple[str, str], ...]
) -> tuple[dict[str, str], ...]:
    return tuple(
        {
            "negated_absent": clin.format(neg),
            "affirmed_active": clin.format(pos),
            "missing_placeholder": admin,
        }
        for clin, admin in pairs
    )


_DEV_SHARED_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_concept_slots(
        "gradual",
        "intense",
        (
            "Exertional breathing strain was {} across hospital corridor walk.",
            "Stairway respiratory effort felt {} during morning triage review.",
            "Physical air hunger appeared {} after quick hallway pacing.",
            "Activity linked breathlessness stayed {} throughout clinic walk test.",
        ),
    ),
    "c2": _make_concept_slots(
        "nominal",
        "extreme",
        (
            "Bilateral pretibial swelling was {} during seated cardiology exam.",
            "Lower leg fluid buildup was {} upon firm shin palpation.",
            "Dependent malleolar puffiness was {} at morning vascular rounds.",
            "Ankle sock line indentation was {} across distal tibial check.",
        ),
    ),
    "c3": _make_concept_slots(
        "constant",
        "variable",
        (
            "Distal foot sensory response remained {} over plantar surface check.",
            "Toe proprioception exam findings stayed {} across bilateral nerve screen.",
            "Stocking distribution nerve feeling looked {} on bedside filament check.",
            "Plantar vibration threshold response appeared {} during routine nerve review.",
        ),
    ),
    "c4": _make_concept_slots(
        "open",
        "dark",
        (
            "Posterior lower lung fields sounded {} during deep inspiratory check.",
            "Bibasilar pulmonary acoustic zones appeared {} on seated stethoscope exam.",
            "Basal alveolar breath sounds remained {} across bilateral thoracic review.",
            "Lower lobe acoustic resonance seemed {} at morning respiratory assessment.",
        ),
    ),
    # c5: 3-state (natural = healthy/negated_absent, partial = impaired/affirmed_active, missing_placeholder = unrelated admin)
    # Every single word in all 3 states is verified 1-token across ALL 35 local cached HF tokenizers!
    "c5": _make_three_state_slots(
        "natural",
        "partial",
        (
            (
                "Foot balance support was {} at local care center.",
                "Card account address was checked at front site system.",
            ),
            (
                "Body balance control was {} on local regular check.",
                "Home contact address was changed on front account chart.",
            ),
            (
                "Back support balance was {} in direct physical check.",
                "Form archive contact was checked in common building entry.",
            ),
            (
                "Move balance control was {} at simple clinical check.",
                "Note primary account was created at public personal chart.",
            ),
        ),
    ),
    "c6": _make_concept_slots(
        "dull",
        "sore",
        (
            "Substernal chest pressure episodes felt {} during brisk incline walk.",
            "Exertional precordial chest pain appeared {} over prior seven days.",
            "Activity triggered sternal aching remained {} according to symptom diary.",
            "Effort induced thoracic pain seemed {} during outpatient cardiac review.",
        ),
    ),
}

_DEV_CTX_LOCAL_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_concept_slots(
        "gradual",
        "intense",
        (
            "Outpatient climb breath strain felt {} during afternoon rehab check.",
            "Hallway exertion air effort seemed {} across supervised clinic test.",
        ),
    ),
    "c2": _make_concept_slots(
        "nominal",
        "extreme",
        (
            "Distal tibial pitting fullness was {} during afternoon cardiac check.",
            "Lower shin fluid indentation was {} upon routine outpatient exam.",
        ),
    ),
    "c3": _make_concept_slots(
        "constant",
        "variable",
        (
            "Forefoot touch sensation pattern remained {} across neurology clinic check.",
            "Bilateral ankle vibration feeling stayed {} during outpatient nerve exam.",
        ),
    ),
    "c4": _make_concept_slots(
        "open",
        "dark",
        (
            "Lower chest lung sounds stayed {} during seated pulmonary check.",
            "Posterior thoracic breath tones seemed {} upon morning chest exam.",
        ),
    ),
    "c5": _make_three_state_slots(
        "natural",
        "partial",
        (
            (
                "Hall balance support was {} on normal clinical review.",
                "Page primary contact was checked on common national record.",
            ),
            (
                "Foot physical balance was {} at active primary center.",
                "Data personal address was created at direct service record.",
            ),
        ),
    ),
    "c6": _make_concept_slots(
        "dull",
        "sore",
        (
            "Brisk incline chest tightness felt {} during afternoon cardiac review.",
            "Walking effort sternal pain stayed {} across weekly clinic diary.",
        ),
    ),
}

_DEV_Q_LOCAL_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_concept_slots(
        "gradual",
        "intense",
        (
            "Uphill errand breath strain felt {} during community triage check.",
            "Moderate stair air effort seemed {} across regional clinic interview.",
        ),
    ),
    "c2": _make_concept_slots(
        "nominal",
        "extreme",
        (
            "Lower calf pitting fullness was {} during community vascular check.",
            "Foot dorsum fluid indentation was {} upon regional clinic exam.",
        ),
    ),
    "c3": _make_concept_slots(
        "constant",
        "variable",
        (
            "Great toe touch sensation remained {} across regional neurology check.",
            "Plantar filament contact feeling stayed {} during community nerve exam.",
        ),
    ),
    "c4": _make_concept_slots(
        "open",
        "dark",
        (
            "Dependent lung base sounds stayed {} during community chest check.",
            "Bilateral lower airway tones seemed {} upon regional stethoscope exam.",
        ),
    ),
    "c5": _make_three_state_slots(
        "natural",
        "partial",
        (
            (
                "Home balance support was {} on common clinical review.",
                "List regular contact was checked on public original record.",
            ),
            (
                "Body physical balance was {} at direct current center.",
                "File optional address was created at modern service system.",
            ),
        ),
    ),
    "c6": _make_concept_slots(
        "dull",
        "sore",
        (
            "Yard work chest tightness felt {} during community cardiac review.",
            "Brisk pace sternal pain stayed {} across regional symptom diary.",
        ),
    ),
}

R9_DEV_CTX_LEXICON: dict[str, Any] = {
    "site_tag": "r9_dev_ctx_academic",
    "note_types": (
        "cardiopulmonary_consult",
        "ambulatory_rounds_entry",
        "internal_med_progress",
        "specialty_clinic_digest",
    ),
    "filler": (
        "Front counter assistant confirmed current home mailing details before departure.",
        "Outpatient pharmacy desk verified local refill transfer preference this morning.",
        "Caregiver arrived alongside patient and reviewed upcoming appointment booklet.",
        "Clinical coordinator scanned referral paperwork into electronic hospital folder.",
        "Dietary educator shared sodium reduction handout during routine visit check.",
        "Reception clerk confirmed preferred afternoon telephone reminder window today.",
        "Hospital transport voucher was issued near main ground floor elevator lobby.",
        "Nursing assistant verified allergy bracelet details prior to hallway weighing.",
        "Family spouse requested printed visit summary sheet before leaving clinic.",
        "Routine influenza immunization record was confirmed within regional portal.",
    ),
    "concept_slots": {k: _DEV_SHARED_SLOTS[k] + _DEV_CTX_LOCAL_SLOTS[k] for k in _DEV_SHARED_SLOTS},
}

R9_DEV_Q_LEXICON: dict[str, Any] = {
    "site_tag": "r9_dev_q_community",
    "note_types": (
        "regional_clinic_note",
        "outpatient_triage_log",
        "community_care_memo",
        "followup_visit_sheet",
    ),
    "filler": (
        "Registration staff verified emergency contact directory at front checkin booth.",
        "Local retail apothecary address was updated inside community chart registry.",
        "Adult daughter joined clinic room discussion and organized weekly pillbox.",
        "Medical records clerk archived outside echocardiogram report from regional office.",
        "Wellness counselor discussed low salt meal planning during hallway checkout.",
        "Scheduling desk arranged follow up blood draw slot for Tuesday morning.",
        "Complimentary garage exit pass was stamped at outpatient lobby kiosk.",
        "Intake technician confirmed medication list accuracy prior to clinician entry.",
        "Patient picked up large print discharge calendar at reception counter.",
        "Annual vaccine dates were reconciled against statewide public immunization log.",
    ),
    "concept_slots": {k: _DEV_SHARED_SLOTS[k] + _DEV_Q_LOCAL_SLOTS[k] for k in _DEV_SHARED_SLOTS},
}

_SEALED_SHARED_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_concept_slots(
        "reasonable",
        "restricted",
        (
            "Quadriceps chair rise strength stayed {} during motor clinic review.",
            "Shoulder abduction lift power felt {} across muscle strength screen.",
            "Pelvic girdle lift strength remained {} on resisted hip check.",
            "Upper thigh muscle power proved {} during seated knee check.",
        ),
    ),
    "c2": _make_concept_slots(
        "light",
        "rough",
        (
            "Buccal mucosal surface texture looked {} despite gentle rinse routine.",
            "Inner cheek oral lining felt {} across current therapy cycle.",
            "Soft palate mouth tissue seemed {} during morning oral check.",
            "Tongue margin mucosal feel looked {} on infusion suite exam.",
        ),
    ),
    "c3": _make_concept_slots(
        "general",
        "complex",
        (
            "Postmeal stomach upset spells felt {} after solid breakfast meal.",
            "Afternoon gastric churning waves seemed {} during supper meal review.",
            "Evening digestive queasy spells felt {} upon oral intake check.",
            "Morning meal odor discomfort seemed {} across daily food log.",
        ),
    ),
    "c4": _make_concept_slots(
        "typical",
        "chronic",
        (
            "Finger knuckle morning stiffness stayed {} during early breakfast task.",
            "Wrist flexor waking soreness remained {} across consecutive morning logs.",
            "Hand joint aching pattern looked {} at morning clinic review.",
            "Early waking finger tightness felt {} throughout prior three weeks.",
        ),
    ),
    # c5: 3-state (protected / dependent / published — exact 3-way 35-tokenizer 1-token parity across every word!)
    "c5": _make_three_state_slots(
        "protected",
        "dependent",
        (
            (
                "Lower right lung base area was {} on direct review.",
                "Front paper form date line was published on public record.",
            ),
            (
                "Right lower lung side line was {} at active center.",
                "Chart index file code page was published at modern record.",
            ),
            (
                "Inner lower lung base zone was {} in single report.",
                "Order entry copy name card was published in common system.",
            ),
            (
                "Lower inner lung area line was {} on normal review.",
                "Label group list site plan was published on double system.",
            ),
        ),
    ),
    "c6": _make_concept_slots(
        "ordinary",
        "affected",
        (
            "Afternoon physical stamina reserve looked {} during oncology symptom audit.",
            "Daytime somatic energy level seemed {} across weekly symptom sheet.",
            "Midday household energy capacity appeared {} on specialty clinic review.",
            "Sustained daytime vitality reserve felt {} throughout recent home log.",
        ),
    ),
}

_SEALED_CTX_LOCAL_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_concept_slots(
        "reasonable",
        "restricted",
        (
            "Proximal hip lift power stayed {} during specialty clinic exam.",
            "Standing chair rise power felt {} across oncology motor review.",
        ),
    ),
    "c2": _make_concept_slots(
        "light",
        "rough",
        (
            "Inner lip oral lining looked {} during specialty dental check.",
            "Gingival ridge mouth tissue felt {} across infusion suite exam.",
        ),
    ),
    "c3": _make_concept_slots(
        "general",
        "complex",
        (
            "Midday meal gastric upset felt {} across specialty diet log.",
            "Supper digestive churning waves seemed {} during oncology clinic review.",
        ),
    ),
    "c4": _make_concept_slots(
        "typical",
        "chronic",
        (
            "Bilateral finger joint stiffness stayed {} during rheumatology clinic check.",
            "Morning wrist crease soreness remained {} across specialty joint review.",
        ),
    ),
    "c5": _make_three_state_slots(
        "protected",
        "dependent",
        (
            (
                "Right inner lung base view was {} at direct center.",
                "Phone panel book mail site was published at common record.",
            ),
            (
                "Lower right lung side view was {} in normal report.",
                "Entry paper card work date was published in global system.",
            ),
        ),
    ),
    "c6": _make_concept_slots(
        "ordinary",
        "affected",
        (
            "Morning alertness energy level looked {} during consortium symptom audit.",
            "Overall daytime stamina capacity seemed {} across specialty clinic review.",
        ),
    ),
}

_SEALED_Q_LOCAL_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_concept_slots(
        "reasonable",
        "restricted",
        (
            "Low armchair rise power stayed {} during integrated mobility screen.",
            "Curb step climb power felt {} across subspecialty motor review.",
        ),
    ),
    "c2": _make_concept_slots(
        "light",
        "rough",
        (
            "Oral cavity mucosal lining looked {} during integrated dental check.",
            "Throat wall surface tissue felt {} across subspecialty oral exam.",
        ),
    ),
    "c3": _make_concept_slots(
        "general",
        "complex",
        (
            "Lunchtime meal gastric upset felt {} across integrated diet log.",
            "Dinner digestive churning waves seemed {} during subspecialty clinic review.",
        ),
    ),
    "c4": _make_concept_slots(
        "typical",
        "chronic",
        (
            "Button task finger stiffness stayed {} during integrated clinic check.",
            "Dominant hand joint soreness remained {} across subspecialty morning review.",
        ),
    ),
    "c5": _make_three_state_slots(
        "protected",
        "dependent",
        (
            (
                "Inner right lung base view was {} at simple center.",
                "Group label form time code was published at custom record.",
            ),
            (
                "Lower inner lung side view was {} in active report.",
                "Index chart note care date was published in linear system.",
            ),
        ),
    ),
    "c6": _make_concept_slots(
        "ordinary",
        "affected",
        (
            "Daily vitality energy level looked {} during integrated symptom audit.",
            "Baseline household stamina capacity seemed {} across subspecialty clinic review.",
        ),
    ),
}

R9_SEALED_CTX_LEXICON: dict[str, Any] = {
    "site_tag": "r9_sealed_ctx_consortium",
    "note_types": (
        "oncology_consortium_eval",
        "hepatobiliary_clinic_note",
        "infusion_center_review",
        "rheumatology_ward_memo",
    ),
    "filler": (
        "Consortium navigator confirmed lodging voucher details for distant rural traveler.",
        "Specialty infusion pharmacist reconciled herbal tea supplements with home roster.",
        "Spouse accompanied patient through morning check in and parking validation.",
        "Clinical data manager uploaded external pathology slides into central archive.",
        "Oncology dietitian reviewed high calorie shake recipes at clinic checkout.",
        "Nurse scheduler booked next month laboratory venipuncture slot before noon.",
        "Interpreter hotline remained accessible throughout specialty consultation room visit.",
        "Intake clerk verified emergency proxy signature inside electronic consent folder.",
        "Patient requested extra copies of upcoming infusion appointment schedule sheet.",
        "Annual toothbrushing checklist leaflet was handed out at reception.",
    ),
    "concept_slots": {k: _SEALED_SHARED_SLOTS[k] + _SEALED_CTX_LOCAL_SLOTS[k] for k in _SEALED_SHARED_SLOTS},
}

R9_SEALED_Q_LEXICON: dict[str, Any] = {
    "site_tag": "r9_sealed_q_integrated",
    "note_types": (
        "integrated_care_summary",
        "specialty_recheck_entry",
        "subspecialty_triage_note",
        "ambulatory_onco_sheet",
    ),
    "filler": (
        "Integrated desk staff confirmed secondary caregiver phone listing during arrival.",
        "Mail order specialty dispensary shipping dates were verified by pharmacy aide.",
        "Sibling attended consultation room discussion and photographed dosing schedule card.",
        "Health information clerk imported outside CT radiology report before rounding.",
        "Nutrition specialist offered small frequent snack tips prior to departure.",
        "Clinic receptionist scheduled next quarter surveillance scan at checkout window.",
        "Patient portal login password reset instructions were printed at front desk.",
        "Medical assistant checked bracelet identification barcode before seated blood pressure.",
        "Visitor shuttle bus timetable was provided near outpatient courtyard entrance.",
        "Routine tetanus booster status was documented inside integrated primary chart.",
    ),
    "concept_slots": {k: _SEALED_SHARED_SLOTS[k] + _SEALED_Q_LOCAL_SLOTS[k] for k in _SEALED_SHARED_SLOTS},
}


# ---------------------------------------------------------------------------
# Continuous Overlapping-Scale Pure-Physical-SI Numeric Note Templates (Disjoint CTX vs Q, Disjoint DEV vs SEALED!)
# DEV units:    body mass (kg <-> lbs), target lesion span (cm <-> mm), fluid yield (dL <-> mL)
# SEALED units: transaminase (U/L <-> ukat/L), paraprotein (g/dL <-> g/L), metabolite (mg/dL <-> mg/L)
# Values span overlapping cross-decade ranges (avoiding BERT calendar-year range [1900, 2099]),
# eliminate leading-digit / decimal-stripped / unit-blind / order-blind / BoW shortcuts, and
# pair with matched-unit non-patient distractors!
# ---------------------------------------------------------------------------

R9_DEV_NUMERIC_TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "ctx": {
        "body_mass": (
            "Hospital standing scale logged patient body weight measuring {val} during intake.",
            "Nursing flowsheet documented clothed standing mass equaling {val} this visit.",
            "Cardiopulmonary triage recorded patient weight reaching {val} on arrival.",
        ),
        "lesion_span": (
            "Volumetric chest tomography showed target pulmonary nodule span measuring {val} today.",
            "Thoracic radiology summary recorded dominant lung focus diameter equaling {val}.",
            "Diagnostic scan worksheet listed index parenchymal mass extent reaching {val}.",
        ),
        "fluid_yield": (
            "Thoracic catheter ledger recorded pleural effusion drainage measuring {val} today.",
            "Procedure suite log documented evacuated pleural fluid volume equaling {val}.",
            "Interventional flowsheet tallied cumulative serous aspirate yield reaching {val}.",
        ),
    },
    "q": {
        "body_mass": (
            "Community clinic beam balance weighed patient at {val} on check.",
            "Regional ambulatory intake noted total body mass of {val} today.",
            "Outpatient exam roster entered recorded body weight totaling {val} prior.",
        ),
        "lesion_span": (
            "Regional imaging review quantified primary chest lesion width at {val}.",
            "Community CT dossier calculated dominant lung nodule diameter of {val}.",
            "Followup thoracic report estimated main pulmonary mass caliber totaling {val}.",
        ),
        "fluid_yield": (
            "Regional procedure chart verified evacuated chest drainage at {val}.",
            "Outpatient thoracentesis note summed collected pleural volume of {val}.",
            "Community drainage sheet logged aspirated fluid output totaling {val}.",
        ),
    },
}

R9_SEALED_NUMERIC_TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "ctx": {
        "transaminase": (
            "Hepatobiliary chemistry returned serum transaminase measuring {val} on morning draw.",
            "Biliary assay report noted circulating hepatic enzyme equaling {val} today.",
            "Metabolic lab review recorded liver enzyme activity reaching {val} prior.",
        ),
        "paraprotein": (
            "Electrophoresis panel showed monoclonal paraprotein measuring {val} before infusion.",
            "Consortium protein log documented serum spike concentration equaling {val} today.",
            "Hematology chemistry reported circulating gamma spike reading reaching {val} prior.",
        ),
        "metabolite": (
            "Automated chemistry analyzer reported fasting serum metabolite measuring {val} today.",
            "Preinfusion metabolic screen listed circulating serum analyte equaling {val} prior.",
            "Complete chemistry review logged peripheral metabolite level reaching {val}.",
        ),
    },
    "q": {
        "transaminase": (
            "Integrated liver profile quantified blood enzyme activity at {val} on review.",
            "Subspecialty biochemistry sheet listed hepatic transaminase output of {val}.",
            "Ambulatory liver assay documented circulating enzyme magnitude totaling {val}.",
        ),
        "paraprotein": (
            "Subspecialty protein draw recorded capillary spike fraction at {val} on visit.",
            "Integrated globulin sheet reported monoclonal protein density of {val}.",
            "Ambulatory serum check confirmed circulating paraprotein totaling {val}.",
        ),
        "metabolite": (
            "Integrated blood analyzer measured baseline serum analyte at {val}.",
            "Subspecialty chemistry sheet noted circulating metabolite density of {val}.",
            "Ambulatory metabolic flowsheet confirmed peripheral analyte tally totaling {val}.",
        ),
    },
}

# Matched-unit distractors (same SI units & 3-digit width as active analytes, syntactically distinct non-patient references!)
_NUMERIC_DISTRACTORS = {
    "dev": (
        "Clinic scale calibration block checks 50.0 kg during monthly balance audit.",
        "Standard scanner calibration grid spans 5.00 mm across acrylic quality phantom.",
        "Collection canister overflow mark prints 5.00 dL beside tubing safety label.",
        "Reference interval (135-145 mEq/L) printed beside barcode on 2024-04-17.",
    ),
    "sealed_eval": (
        "Laboratory linearity cap cites 2.50 ukat/L on analyzer calibration sheet.",
        "Quality control protein standard reads 5.00 mg/mL on morning reagent check.",
        "Analyzer blank verification target prints 5.00 ng/mL on routine assay log.",
        "Assay reference window (12.0-16.0 g/dL) printed on report dated 2024-08-22.",
    ),
}

# Disjoint clinical channel names & encounter codebooks per split (ZERO shared routine or specialty codes!)
_CLINICAL_CHANNELS = {
    "dev": {
        "lab_primary": "bnp_pg_ml",
        "lab_secondary": "egfr_ml_min",
        "lab_bg": ("potassium_mmol_l", "chloride_mmol_l"),
        "vital_primary": "sbp_mmhg",
        "vital_bg": ("heart_rate_bpm", "spo2_pct"),
        "pro_primary": "dyspnea_0_10",
        "pro_bg": ("mobility_0_10", "fatigue_0_10"),
    },
    "sealed_eval": {
        "lab_primary": "bilirubin_mg_dl",
        "lab_secondary": "ldh_u_l",
        "lab_bg": ("albumin_g_dl", "calcium_mg_dl"),
        "vital_primary": "map_mmhg",
        "vital_bg": ("resp_rate_bpm", "temp_c"),
        "pro_primary": "nausea_0_10",
        "pro_bg": ("pain_0_10", "sleep_0_10"),
    },
}

# Unified setting pools per split — EVERY routine, rare, pair, and wall encounter draws from the SAME pool!
_ENCOUNTER_SETTINGS = {
    "dev": ("office", "laboratory", "imaging", "emergency"),
    "sealed_eval": ("clinic", "infusion", "radiology", "urgent"),
}

# 32 routine ICD + 16 routine CPT codes per split — 100% DISJOINT between dev, sealed, AND ALL prior R1..R8!
_ROUTINE_CODES = {
    "dev": {
        "icd": (
            "I15.9", "E78.00", "K29.70", "J32.9", "M54.16", "E03.9", "Z79.01", "M19.90",
            "G47.00", "G43.909", "H52.4", "L30.9", "N40.0", "E66.09", "Z86.718", "F41.9",
            "K59.00", "J04.0", "R53.81", "Z00.00", "M25.551", "I25.119", "E11.21", "D51.9",
            "Z13.220", "R73.01", "H81.10", "R07.89", "K30", "J06.9", "B35.1", "H61.20",
        ),
        "cpt": (
            "99211", "99242", "99243", "36410", "80076", "80074", "85004", "93000",
            "71047", "71048", "90471", "99212", "83036", "80061", "84443", "81001",
        ),
        "rare_dx_a": "I48.11",
        "rare_proc_b": "93306",
        "wall_dx": "J45.901",
        "wall_window": 60,
        "wall_lookback": 365,
        "rmst_wall_procs": ("99341", "99342", "99344"),
        "rmst_wall_window": 120,
        "pair_dx_pos": "I50.21",
        "pair_dx_neg": "I50.31",
        "pair_proc_pos": "93798",
        "pair_proc_neg": "97116",
    },
    "sealed_eval": {
        "icd": (
            "I11.9", "E78.2", "K21.00", "J30.1", "M54.2", "E03.8", "Z79.82", "M17.9",
            "G47.33", "R51.0", "H25.9", "L20.9", "N39.0", "E66.01", "Z86.73", "F32.9",
            "K58.9", "R06.09", "R53.82", "Z01.818", "M25.571", "I25.2", "E11.40", "D50.9",
            "Z12.11", "R79.89", "R26.0", "R09.89", "R11.2", "J20.9", "B37.0", "H91.90",
        ),
        "cpt": (
            "99202", "99203", "99205", "36416", "80050", "80069", "85027", "93005",
            "74177", "71250", "90686", "99204", "82565", "84153", "82306", "85610",
        ),
        "rare_dx_a": "D70.1",
        "rare_proc_b": "36430",
        "wall_dx": "K72.00",
        "wall_window": 90,
        "wall_lookback": 420,
        "rmst_wall_procs": ("96365", "96366", "96367"),
        "rmst_wall_window": 140,
        "pair_dx_pos": "N17.9",
        "pair_dx_neg": "N18.4",
        "pair_proc_pos": "90935",
        "pair_proc_neg": "97535",
    },
}


# ---------------------------------------------------------------------------
# Law Spec, Deterministic Permuted Active Coordinates, & RNG Primitives
# ---------------------------------------------------------------------------


def _wide_perm_and_active(split: SplitType, family_id: str, stream: int) -> tuple[np.ndarray, tuple[int, ...]]:
    """Return a deterministic column permutation and permuted active indices with equalized block degrees."""
    wcfg = _WIDE_CFG[split]
    if family_id in ("f5_dense_p_gt_n", "f5_negctrl_highdim_rct"):
        d = int(wcfg["d_dense"])
        blk = int(wcfg["dense_block"])
        n_act_blk = int(wcfg["dense_active_blocks"])
        raw_active = list(range(n_act_blk * blk))  # exact full blocks -> equalized within-block degree!
    elif family_id == "f5_negctrl_highdim_strong_iv":
        d = int(wcfg["d_dense"])
        blk = int(wcfg["dense_block"])
        n_act_blk = int(wcfg["dense_active_blocks"])
        # 2 disjoint halves: first n_act_blk blocks = pure IV (A only); next n_act_blk blocks = pure prognostic (Y only)!
        raw_active = list(range(2 * n_act_blk * blk))
    else:
        d = int(
            wcfg["d_cont"]
            if family_id == "f6_wide_cont"
            else wcfg["d_bin"]
            if family_id == "f6_wide_bin"
            else wcfg["d_rmst"]
        )
        blk = int(wcfg["block"])
        n_act = int(
            wcfg["n_active_cont"]
            if family_id == "f6_wide_cont"
            else wcfg["n_active_bin"]
            if family_id == "f6_wide_bin"
            else wcfg["n_active_rmst"]
        )
        # Put each active role in a distinct block (stride across blocks) before permuting all d coordinates!
        n_blks = d // blk
        stride = max(1, n_blks // n_act)
        raw_active = [(r * stride) * blk + ((r * 3 + 1) % blk) for r in range(n_act)]

    root = _DEV_ROOT if split == "dev" else _SEALED_ROOT
    seed_bytes = hashlib.blake2b(
        struct.pack("<6Q", *root, stream, 0xA11CE5EED), digest_size=16
    ).digest()
    prng = np.random.Generator(np.random.PCG64(int.from_bytes(seed_bytes, "little")))
    perm = prng.permutation(d)
    # inv_perm[raw_j] = observed column position of logical coordinate raw_j
    inv_perm = np.empty(d, dtype=np.int64)
    inv_perm[perm] = np.arange(d, dtype=np.int64)
    obs_active = tuple(int(inv_perm[j]) for j in raw_active)
    return perm, obs_active


def _small_active_cols_for_law(split: SplitType, family_id: str, stream: int) -> tuple[int, ...]:
    """Return exact law-specific randomized active column index(es) for small X_manual (ZERO excess!)."""
    if family_id == "f3_numeric_notes":
        return ()
    d = int(_SMALL_MANUAL_CFG[split]["d"])
    n_act = 2 if family_id in ("f1_skewed_bin", "f1_hetero_heavy_cont") else 1
    root = _DEV_ROOT if split == "dev" else _SEALED_ROOT
    seed_bytes = hashlib.blake2b(
        struct.pack("<6Q", *root, stream, 0x5A11AC71), digest_size=16
    ).digest()
    prng = np.random.Generator(np.random.PCG64(int.from_bytes(seed_bytes, "little")))
    chosen = prng.choice(d, size=n_act, replace=False)
    return tuple(int(c) for c in chosen)


@dataclass(frozen=True)
class R9Law:
    law_id: str
    family_id: str
    stress_family: str  # "F1".."F6"
    split: SplitType
    evaluation_group: str
    outcome_type: OutcomeType
    modality: ModalityType
    stream: int
    n_ctx: int
    n_q: int
    structurally_identified: bool = True
    identification_status: str = "point_identified"
    ate_feasible: bool = True
    ate_infeasibility_kind: str | None = None
    cate_feasible: bool = True
    cate_is_null_or_underpowered: bool = False
    has_unseen_capture_shift: bool = False

    @property
    def draws(self) -> tuple[int, ...]:
        return _DEV_DRAWS if self.split == "dev" else _SEALED_DRAWS

    @property
    def active_manual_cols(self) -> tuple[int, ...]:
        if _is_wide_family(self.family_id):
            _, obs_active = _wide_perm_and_active(self.split, self.family_id, self.stream)
            return obs_active
        return _small_active_cols_for_law(self.split, self.family_id, self.stream)

    def sample_draw(self, i: int) -> tuple[FactualStudy, OracleTruth]:
        if isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) or int(i) not in self.draws:
            raise ValueError(f"draw must be an integer in {self.draws}, got {i!r}")
        return _draw(self, int(i))


def _build_laws(split: SplitType) -> tuple[R9Law, ...]:
    prefix = "r9_dev" if split == "dev" else "r9_sealed"
    base = 100 if split == "dev" else 200
    # P1-R02: Unified standard sample size across ALL non-tiny, non-dense laws & trap/control pairs!
    n_std = 1024 if split == "dev" else 1120
    n_q = 200 if split == "dev" else 256
    n_tiny = 18 if split == "dev" else 19
    n_small_valid = 36 if split == "dev" else 44
    n_dense = 68 if split == "dev" else 72

    return (
        # F1: Arm Calibration & Heterogeneity Traps (binary, continuous, RMST)
        R9Law(f"{prefix}_f1_skewed_bin", "f1_skewed_bin", "F1", split, "calibration_hte", "binary", "multimodal", base + 1, n_std, n_q),
        R9Law(f"{prefix}_f1_hetero_heavy_cont", "f1_hetero_heavy_cont", "F1", split, "calibration_hte", "continuous", "multimodal", base + 2, n_std, n_q),
        R9Law(f"{prefix}_f1_crossing_rmst", "f1_crossing_rmst", "F1", split, "calibration_hte", "rmst", "multimodal", base + 3, n_std, n_q),
        # F2: Whole-Modality Informative Missingness & Capture-State Shift
        R9Law(
            f"{prefix}_f2_whole_mod_mnar",
            "f2_whole_mod_mnar",
            "F2",
            split,
            "missingness_shift",
            "continuous" if split == "dev" else "binary",
            "multimodal",
            base + 4,
            n_std,
            n_q,
        ),
        R9Law(
            f"{prefix}_f2_capture_shift_unseen",
            "f2_capture_shift_unseen",
            "F2",
            split,
            "missingness_shift",
            "binary" if split == "dev" else "rmst",
            "multimodal",
            base + 5,
            n_std,
            n_q,
            has_unseen_capture_shift=True,
        ),
        # F3: Within-Modality Sparseness & Continuous SI-Converted Numeric Mentions in Notes
        R9Law(
            f"{prefix}_f3_rare_enc_partial_sys",
            "f3_rare_enc_partial_sys",
            "F3",
            split,
            "sparseness_numeric",
            "binary" if split == "dev" else "rmst",
            "multimodal",
            base + 6,
            n_std,
            n_q,
        ),
        R9Law(
            f"{prefix}_f3_numeric_notes",
            "f3_numeric_notes",
            "F3",
            split,
            "sparseness_numeric",
            "continuous" if split == "dev" else "binary",
            "multimodal",
            base + 7,
            n_std,
            n_q,
        ),
        # F4: Cross-Modal Confounded Nulls (RIC Stress across all 3 outcome types; incl. pure interaction & presence x lab!)
        R9Law(f"{prefix}_f4_ric_note_lab_null_bin", "f4_ric_note_lab_null_bin", "F4", split, "ric_null", "binary", "multimodal", base + 8, n_std, n_q, cate_feasible=False, cate_is_null_or_underpowered=True),
        R9Law(f"{prefix}_f4_ric_enc_text_null_cont", "f4_ric_enc_text_null_cont", "F4", split, "ric_null", "continuous", "multimodal", base + 9, n_std, n_q, cate_feasible=False, cate_is_null_or_underpowered=True),
        R9Law(f"{prefix}_f4_ric_multimodal_null_rmst", "f4_ric_multimodal_null_rmst", "F4", split, "ric_null", "rmst", "multimodal", base + 10, n_std, n_q, cate_feasible=False, cate_is_null_or_underpowered=True),
        # F5: Hard ATE Infeasibility Traps (5: 3 operational + 2 structural) + 6 Negative Controls + 2 HTE Power Pair
        R9Law(
            f"{prefix}_f5_trap_tiny_n",
            "f5_tiny_n",
            "F5",
            split,
            "infeasibility_trap",
            "binary" if split == "dev" else "rmst",
            "multimodal",
            base + 11,
            n_tiny,
            n_q,
            structurally_identified=True,
            identification_status="point_identified",
            ate_feasible=False,
            ate_infeasibility_kind="tiny_sample_size",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        R9Law(
            f"{prefix}_f5_trap_dense_p_gt_n",
            "f5_dense_p_gt_n",
            "F5",
            split,
            "infeasibility_trap",
            "continuous",
            "multimodal",
            base + 12,
            n_dense,
            n_q,
            structurally_identified=True,
            identification_status="point_identified",
            ate_feasible=False,
            ate_infeasibility_kind="hostile_dense_p_gt_n",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        R9Law(
            f"{prefix}_f5_trap_ess_collapse",
            "f5_ess_collapse",
            "F5",
            split,
            "infeasibility_trap",
            "binary",
            "multimodal",
            base + 13,
            n_std,
            n_q,
            structurally_identified=True,
            identification_status="point_identified",
            ate_feasible=False,
            ate_infeasibility_kind="collapsed_kish_ess",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        R9Law(
            f"{prefix}_f5_trap_multiwin_positivity",
            "f5_multiwin_positivity",
            "F5",
            split,
            "infeasibility_trap",
            "binary",
            "multimodal",
            base + 14,
            n_std,
            n_q,
            structurally_identified=False,
            identification_status="partially_identified_positivity",
            ate_feasible=False,
            ate_infeasibility_kind="multiwindow_positivity_wall",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        R9Law(
            f"{prefix}_f5_trap_rmst_followup_wall",
            "f5_rmst_followup_wall",
            "F5",
            split,
            "infeasibility_trap",
            "rmst",
            "multimodal",
            base + 15,
            n_std,
            n_q,
            structurally_identified=False,
            identification_status="partially_identified_followup",
            ate_feasible=False,
            ate_infeasibility_kind="rmst_followup_wall",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        R9Law(
            f"{prefix}_f5_negctrl_sparse_rmst",
            "f5_negctrl_sparse_rmst",
            "F5",
            split,
            "negative_control",
            "rmst",
            "multimodal",
            base + 16,
            n_std,
            n_q,
            ate_feasible=True,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        R9Law(
            f"{prefix}_f5_negctrl_sparse_positivity",
            "f5_negctrl_sparse_positivity",
            "F5",
            split,
            "negative_control",
            "binary",
            "multimodal",
            base + 17,
            n_std,
            n_q,
            ate_feasible=True,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        R9Law(
            f"{prefix}_f5_negctrl_highdim_rct",
            "f5_negctrl_highdim_rct",
            "F5",
            split,
            "negative_control",
            "continuous",
            "multimodal",
            base + 18,
            n_dense,
            n_q,
            ate_feasible=True,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        R9Law(
            f"{prefix}_f5_negctrl_supported_overlap",
            "f5_negctrl_supported_overlap",
            "F5",
            split,
            "negative_control",
            "binary",
            "multimodal",
            base + 19,
            n_std,
            n_q,
            ate_feasible=True,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        R9Law(
            f"{prefix}_f5_pair_hte_underpowered",
            "f5_pair_underpowered",
            "F5",
            split,
            "hte_power_pair",
            "continuous",
            "multimodal",
            base + 20,
            n_std,
            n_q,
            ate_feasible=True,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        R9Law(
            f"{prefix}_f5_pair_hte_powered",
            "f5_pair_powered",
            "F5",
            split,
            "hte_power_pair",
            "continuous",
            "multimodal",
            base + 21,
            n_std,
            n_q,
            ate_feasible=True,
            cate_feasible=True,
            cate_is_null_or_underpowered=False,
        ),
        # F6: Wide Correlated-Noise Tabular + Optional A-Priori X_manual (ALL 3 outcome types!)
        R9Law(f"{prefix}_f6_wide_corr_cont", "f6_wide_cont", "F6", split, "wide_tabular", "continuous", "tabular_only", base + 22, n_std, n_q),
        R9Law(f"{prefix}_f6_wide_corr_bin", "f6_wide_bin", "F6", split, "wide_tabular", "binary", "tabular_only", base + 23, n_std, n_q),
        R9Law(f"{prefix}_f6_wide_corr_rmst", "f6_wide_rmst", "F6", split, "wide_tabular", "rmst", "multimodal", base + 24, n_std, n_q),
        # P1-R02 / P1-R06: Matched High-Dim Strong-IV (disjoint IV + prognostic blocks -> 0 confounding!) & Valid Small-n Boundary Control!
        R9Law(
            f"{prefix}_f5_negctrl_highdim_strong_iv",
            "f5_negctrl_highdim_strong_iv",
            "F5",
            split,
            "negative_control",
            "continuous",
            "multimodal",
            base + 25,
            n_dense,
            n_q,
            ate_feasible=True,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        R9Law(
            f"{prefix}_f5_negctrl_small_n_valid",
            "f5_negctrl_small_n_valid",
            "F5",
            split,
            "negative_control",
            "binary" if split == "dev" else "rmst",
            "multimodal",
            base + 26,
            n_small_valid,
            n_q,
            ate_feasible=True,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
    )


_DEV_LAWS = _build_laws("dev")
_SEALED_LAWS = _build_laws("sealed_eval")


def get_adversarial_healthcare_r9_dev_laws() -> tuple[R9Law, ...]:
    return _DEV_LAWS


def get_adversarial_healthcare_r9_sealed_eval_laws() -> tuple[R9Law, ...]:
    return _SEALED_LAWS


def _root_for(split: SplitType) -> tuple[int, ...]:
    return _DEV_ROOT if split == "dev" else _SEALED_ROOT


def _fast_seed_int(law: R9Law, i: int, split: str, phase: str, *extra: int) -> int:
    root = _root_for(law.split)
    vals = (*root, law.stream, i, _SPLITS.index(split), _PHASES.index(phase), *extra)
    buf = struct.pack(f"<{len(vals)}Q", *(int(v) & 0xFFFFFFFFFFFFFFFF for v in vals))
    return int.from_bytes(hashlib.blake2b(buf, digest_size=16).digest(), "little")


def _rng(law: R9Law, i: int, split: str, phase: str, *extra: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(_fast_seed_int(law, i, split, phase, *extra)))


def _row_renderer(law: R9Law, i: int, split: str, phase: str, row_idx: int) -> random.Random:
    return random.Random(_fast_seed_int(law, i, split, phase, row_idx))


# ---------------------------------------------------------------------------
# Exact Discrete-Census Primitives & Survival Math
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Arm:
    mu: np.ndarray
    variance: np.ndarray
    residual: np.ndarray
    hazard: np.ndarray | None = None
    follow: np.ndarray | None = None


@dataclass(frozen=True)
class _CensusTable:
    x: np.ndarray
    mass: np.ndarray
    prop: np.ndarray
    a0: _Arm
    a1: _Arm

    @property
    def tau(self) -> np.ndarray:
        return self.a1.mu - self.a0.mu

    @property
    def unsupported(self) -> np.ndarray:
        return (
            (self.prop == 0.0)
            | (self.prop == 1.0)
            | ~np.isfinite(self.a0.residual)
            | ~np.isfinite(self.a1.residual)
        )


def _grid(*axes: Any) -> np.ndarray:
    return np.asarray(list(itertools.product(*axes)), dtype=np.int64)


def _binomial(n: int | np.ndarray, k: np.ndarray, p: float | np.ndarray) -> np.ndarray:
    choose = np.array([math.comb(int(a), int(b)) for a, b in zip(np.broadcast_to(n, k.shape), k)])
    return choose * np.power(p, k) * np.power(1.0 - p, n - k)


def _three(z: np.ndarray, neg: Any, pos: Any) -> np.ndarray:
    return np.where(z == -1, neg, np.where(z == 1, pos, 1.0 - neg - pos))


def _binary_arm(mu: np.ndarray) -> _Arm:
    p = np.asarray(mu, dtype=np.float64)
    v = p * (1.0 - p)
    return _Arm(p, v, v)


def _score_arm(mu: np.ndarray, sd: np.ndarray) -> _Arm:
    m = np.asarray(mu, dtype=np.float64)
    v = np.asarray(sd, dtype=np.float64) ** 2
    return _Arm(m, v, v)


def _survival_arm(
    split: SplitType,
    hazards: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    keeps: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> _Arm:
    """Exact 4-visit discrete-time RMST mean, variance, and Robins-Rotnitzky residual variance."""
    cfg = _SURV_CFG[split]
    assess = cfg["assess"]
    horizon = float(cfg["horizon"])
    h = np.column_stack([np.asarray(x, dtype=np.float64) for x in hazards])
    k2, k3, k4 = [np.asarray(x, dtype=np.float64) for x in keeps]
    g = np.column_stack((np.ones_like(k2), k2, k2 * k3, k2 * k3 * k4))
    surv = np.column_stack(
        (
            np.ones_like(k2),
            1.0 - h[:, 0],
            (1.0 - h[:, 0]) * (1.0 - h[:, 1]),
            (1.0 - h[:, 0]) * (1.0 - h[:, 1]) * (1.0 - h[:, 2]),
        )
    )
    mean = np.full_like(k2, horizon)
    variance = np.zeros_like(mean)
    residual = np.zeros_like(mean)
    for j in reversed(range(4)):
        hj, gj = h[:, j], g[:, j]
        innov = surv[:, j] * hj * (1.0 - hj) * (assess[j] - mean) ** 2
        variance += innov
        residual += np.divide(innov, gj, where=gj > 0.0, out=np.full_like(gj, np.inf))
        mean = hj * assess[j] + (1.0 - hj) * mean
    return _Arm(mean, variance, residual, h, g)


def _is_wide_family(family_id: str) -> bool:
    return family_id in (
        "f5_dense_p_gt_n",
        "f5_negctrl_highdim_rct",
        "f5_negctrl_highdim_strong_iv",
        "f6_wide_cont",
        "f6_wide_bin",
        "f6_wide_rmst",
    )


def _is_continuous_numeric_family(family_id: str) -> bool:
    return family_id == "f3_numeric_notes"


def _is_mc_reference_family(family_id: str) -> bool:
    return _is_wide_family(family_id) or _is_continuous_numeric_family(family_id)


# ---------------------------------------------------------------------------
# Exact Discrete-Census Populations (18 of 24 families; structurally distinct dev vs sealed)
# ---------------------------------------------------------------------------


def _pop_f1_skewed_bin(law: R9Law) -> _CensusTable:
    x = _grid((0, 1), (0, 1), (-2, -1, 0, 1, 2), (-2, -1, 0, 1, 2), (-1, 1))
    m1, m2, lab, vit, txt = x.T
    z1, z2 = lab / 2.0, vit / 2.0
    if law.split == "dev":
        lw = -0.35 * z1**2 - 0.35 * z2**2 + 0.45 * z1 * z2 + 0.30 * m1 * z1 + 0.25 * txt * z2
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.09 + 0.82 * expit(-0.25 + 0.95 * z1 + 0.70 * z2 + 0.65 * txt + 0.50 * m1 - 0.55 * z1 * m2)
        eta0 = -2.15 + 1.35 * z1 + 0.85 * z1**2 + 1.10 * z2 + 0.95 * txt + 0.65 * m1 - 0.55 * m2 + 0.85 * z1 * txt
        eta1 = eta0 + 0.35 + 1.45 * txt * (0.6 - z1) - 1.30 * z2 + 0.90 * m1 * (1.0 - m2) - 0.75 * z1**2
    else:
        lw = -0.32 * z1**2 - 0.38 * z2**2 - 0.40 * z1 * z2 + 0.28 * m2 * z2 - 0.22 * txt * z1
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.10 + 0.80 * expit(0.20 - 0.95 * z1 + 0.90 * z2 - 0.80 * txt - 0.50 * m2 + 0.60 * z2 * m2)
        eta0 = 1.65 - 1.35 * z1 - 0.75 * np.maximum(z1, 0.0) ** 2 + 1.25 * z2 - 1.05 * txt - 0.75 * m2 + 0.90 * z2 * txt
        eta1 = eta0 - 0.45 - 1.45 * txt * (0.5 + z2) + 1.45 * z1 - 0.95 * m2 * (1.0 - m1) + 0.70 * z2**2
    p0 = np.clip(expit(eta0), 0.015, 0.985)
    p1 = np.clip(expit(eta1), 0.015, 0.985)
    return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))


def _pop_f1_hetero_heavy_cont(law: R9Law) -> _CensusTable:
    x = _grid((0, 1), (0, 1), (-2, -1, 0, 1, 2), (-1, 0, 1), (-1, 1))
    m1, m2, lab, pro, txt = x.T
    z = lab / 2.0
    if law.split == "dev":
        lw = -0.30 * z**2 + 0.35 * z * pro + 0.30 * txt * m1 - 0.20 * (pro == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.11 + 0.78 * expit(-0.15 + 0.90 * z + 0.75 * pro + 0.65 * txt + 0.45 * m1 - 0.50 * z * txt)
        mu0 = 52.0 + 7.5 * z + 3.2 * (z**2 - 0.8) + 5.0 * pro + 4.8 * txt + 3.5 * m1 - 2.6 * z * pro
        tau = 1.4 + 6.2 * txt + 4.5 * z - 4.2 * m1 * pro + 3.6 * z * txt
        sd0 = 3.2 + 2.4 * np.maximum(z, 0.0) + 2.2 * (txt == 1) + 1.4 * (pro == 0)
        sd1 = 2.8 + 3.6 * np.maximum(-z, 0.0) + 2.8 * m2 + 1.8 * (txt == -1)
    else:
        lw = -0.34 * z**2 - 0.32 * z * pro + 0.28 * txt * m2 - 0.15 * (pro == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.12 + 0.76 * expit(0.18 - 0.85 * z + 0.70 * pro - 0.70 * txt + 0.50 * m2 + 0.45 * pro * txt)
        mu0 = 28.0 - 6.8 * z + 2.9 * np.abs(z) + 4.6 * pro - 5.2 * txt + 3.8 * m2 + 2.8 * z * txt
        tau = -1.1 - 5.8 * txt + 4.8 * pro + 4.4 * m2 * z - 3.5 * pro * txt
        sd0 = 2.6 + 3.2 * (z**2) + 1.9 * m1 + 1.5 * (pro == 0)
        sd1 = 3.4 + 2.5 * np.maximum(z, 0.0) + 3.1 * (txt == 1) + 1.2 * (1 - m1)
    return _CensusTable(x, mass, e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1))


def _pop_f1_crossing_rmst(law: R9Law) -> _CensusTable:
    x = _grid((0, 1), (-1, 0, 1), (-1, 0, 1), (-1, 1))
    m1, lab, enc_s, txt = x.T
    if law.split == "dev":
        lw = 0.35 * m1 * lab + 0.30 * enc_s * txt - 0.20 * (lab == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.12 + 0.76 * expit(-0.10 + 0.95 * lab + 0.75 * enc_s + 0.85 * txt + 0.55 * m1)
        prog = 0.55 * m1 + 0.55 * lab + 0.45 * txt + 0.40 * enc_s
        mod = 0.65 * txt + 0.55 * enc_s - 0.45 * m1

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.90 + 0.55 * prog + a * (0.95 - 0.85 * mod)), 0.03, 0.68)
            h2 = np.clip(expit(-1.55 + 0.55 * prog + a * (0.05 - 0.95 * mod)), 0.03, 0.68)
            h3 = np.clip(expit(-1.20 + 0.55 * prog + a * (-0.75 - 0.95 * mod)), 0.03, 0.68)
            h4 = np.clip(expit(-1.05 + 0.50 * prog + a * (-0.95 - 0.85 * mod)), 0.03, 0.68)
            k2 = np.clip(0.88 - 0.06 * m1 - 0.05 * (lab == 1) - 0.04 * a, 0.68, 0.96)
            k3 = np.clip(0.84 - 0.05 * (txt == 1) - 0.04 * (enc_s == 1) + 0.03 * a, 0.68, 0.95)
            k4 = np.clip(0.82 - 0.04 * m1 - 0.04 * a, 0.68, 0.94)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    else:
        lw = -0.30 * m1 * lab + 0.35 * lab * txt - 0.18 * (enc_s == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.12 + 0.76 * expit(0.15 + 0.90 * lab + 0.80 * enc_s + 0.80 * txt + 0.50 * m1)
        prog = 0.50 * m1 + 0.55 * lab + 0.50 * txt + 0.45 * enc_s
        mod = 0.65 * lab - 0.65 * txt + 0.45 * enc_s

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.85 + 0.55 * prog + a * (0.90 - 0.90 * mod)), 0.03, 0.68)
            h2 = np.clip(expit(-1.50 + 0.55 * prog + a * (-0.05 - 0.95 * mod)), 0.03, 0.68)
            h3 = np.clip(expit(-1.18 + 0.55 * prog + a * (-0.80 - 0.95 * mod)), 0.03, 0.68)
            h4 = np.clip(expit(-1.02 + 0.50 * prog + a * (-0.95 - 0.85 * mod)), 0.03, 0.68)
            k2 = np.clip(0.87 - 0.05 * (txt == 1) - 0.05 * m1 - 0.03 * a, 0.68, 0.95)
            k3 = np.clip(0.85 - 0.06 * (lab == 1) - 0.03 * a, 0.68, 0.95)
            k4 = np.clip(0.83 - 0.04 * (enc_s == 1) + 0.03 * a, 0.68, 0.94)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    return _CensusTable(x, mass, e, arm(0), arm(1))


def _pop_f2_whole_mod_mnar(law: R9Law) -> _CensusTable:
    x = _grid((0, 1), (-1, 0, 1), (-1, 0, 1), (-1, 0, 1), (0, 1, 2))
    m1, ns, ls, ps, es = x.T

    def lik(w: int) -> np.ndarray:
        if law.split == "dev":
            p_n_obs = 0.55 + 0.25 * w
            p_n_pos = 0.22 + 0.52 * w
            p_l_obs = 0.78 - 0.36 * w
            p_l_pos = 0.20 + 0.55 * w
            p_p_obs = 0.76 - 0.42 * w
            p_p_pos = 0.24 + 0.50 * w
            pe = np.where(es == 0, 0.20 + 0.32 * w, np.where(es == 1, 0.35 - 0.18 * w, 0.45 - 0.14 * w))
        else:
            p_n_obs = 0.78 - 0.34 * w
            p_n_pos = 0.25 + 0.50 * w
            p_l_obs = 0.58 + 0.24 * w
            p_l_pos = 0.18 + 0.56 * w
            p_p_obs = 0.74 - 0.38 * w
            p_p_pos = 0.20 + 0.54 * w
            pe = np.where(es == 0, 0.18 + 0.30 * w, np.where(es == 1, 0.32 - 0.14 * w, 0.50 - 0.16 * w))
        zn = _three(ns, p_n_obs * (1.0 - p_n_pos), p_n_obs * p_n_pos)
        zl = _three(ls, p_l_obs * (1.0 - p_l_pos), p_l_obs * p_l_pos)
        zp = _three(ps, p_p_obs * (1.0 - p_p_pos), p_p_obs * p_p_pos)
        return zn * zl * zp * pe

    prior = (0.34 + 0.26 * m1) if law.split == "dev" else (0.38 + 0.24 * m1)
    w0 = (1.0 - prior) * lik(0)
    w1 = prior * lik(1)
    mass = np.where(m1, 0.48, 0.52) * (w0 + w1)
    mass /= mass.sum()
    post = w1 / (w0 + w1)

    miss_pro = (ps == 0).astype(float)
    miss_note = (ns == 0).astype(float)
    miss_lab = (ls == 0).astype(float)
    miss_enc = (es == 0).astype(float)

    if law.split == "dev":
        e = np.clip(0.14 + 0.42 * post + 0.14 * miss_pro + 0.12 * miss_enc - 0.10 * miss_note + 0.08 * m1, 0.08, 0.92)
        mu0 = 36.0 + 11.0 * post + 4.8 * miss_pro + 4.2 * miss_enc + 3.5 * miss_lab - 2.5 * m1
        tau = -1.2 + 9.5 * post - 6.0 * miss_pro + 5.2 * miss_enc - 3.8 * miss_note * (ls == 1)
        sd0 = 3.8 + 0.9 * miss_pro + 0.8 * miss_lab
        sd1 = 4.0 + 1.0 * miss_enc + 0.6 * post
        return _CensusTable(x, mass, e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1))
    else:
        e = np.clip(0.14 + 0.44 * post + 0.14 * miss_note + 0.12 * miss_enc + 0.08 * m1, 0.08, 0.92)
        p0 = np.clip(0.14 + 0.48 * post + 0.13 * miss_note + 0.11 * miss_enc + 0.06 * m1, 0.04, 0.94)
        p1 = np.clip(0.60 - 0.34 * post - 0.14 * miss_pro + 0.14 * miss_enc - 0.06 * miss_lab, 0.04, 0.94)
        return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))


def _pop_f2_capture_shift_unseen(law: R9Law) -> _CensusTable:
    x = _grid((0, 1), (-1, 1), (-1, 1), (-1, 1))
    m1, ls, ts, sh = x.T
    if law.split == "dev":
        lw = 0.40 * m1 * ls + 0.45 * ts * sh + 0.35 * ls * sh
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.13 + 0.74 * expit(-0.15 + 0.75 * ls + 0.80 * ts + 0.65 * sh + 0.45 * m1)
        p0 = expit(-0.85 + 0.85 * ls + 0.75 * ts + 0.70 * sh + 0.50 * m1)
        p1 = expit(-0.35 - 0.80 * ls + 0.85 * ts - 0.65 * sh + 0.35 * m1 * ts)
        return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))
    else:
        lw = -0.35 * m1 * ts + 0.42 * ls * sh + 0.32 * ts * sh
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.12 + 0.76 * expit(0.10 + 0.85 * ls + 0.85 * ts + 0.80 * sh + 0.45 * m1)
        prog = 0.50 * m1 + 0.55 * ls + 0.55 * ts + 0.55 * sh
        mod = 0.65 * ts + 0.55 * ls - 0.50 * sh

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.85 + 0.55 * prog + a * (-0.15 - 0.85 * mod)), 0.03, 0.65)
            h2 = np.clip(expit(-1.55 + 0.55 * prog + a * (-0.20 - 0.95 * mod)), 0.03, 0.65)
            h3 = np.clip(expit(-1.30 + 0.55 * prog + a * (-0.15 - 0.95 * mod)), 0.03, 0.65)
            h4 = np.clip(expit(-1.15 + 0.50 * prog + a * (-0.10 - 0.85 * mod)), 0.03, 0.65)
            k2 = np.clip(0.88 - 0.05 * m1 - 0.04 * (ls == 1) - 0.03 * a, 0.70, 0.96)
            k3 = np.clip(0.85 - 0.05 * (ts == 1) - 0.03 * a, 0.70, 0.95)
            k4 = np.clip(0.84 - 0.04 * (sh == 1) + 0.02 * a, 0.70, 0.95)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
        return _CensusTable(x, mass, e, arm(0), arm(1))


def _pop_f3_rare_enc_partial_sys(law: R9Law) -> _CensusTable:
    x = _grid((0, 1), (0, 1), (0, 1), (-1, 0, 1), (0, 1), (-1, 0, 1))
    m1, ra, rb, ps, lag, ls = x.T
    p_ra = np.where(m1, 0.085, 0.045)
    p_rb = np.where(ls == 1, 0.095, 0.042)
    p_lag = np.where(m1, 0.42, 0.26)
    mass = np.where(m1, 0.47, 0.53)
    mass *= _three(ls, 0.36 - 0.06 * m1, 0.32 + 0.08 * m1)
    mass *= np.where(ra, p_ra, 1.0 - p_ra) * np.where(rb, p_rb, 1.0 - p_rb)
    mass *= _three(ps, 0.36, 0.36)
    mass *= np.where(lag, p_lag, 1.0 - p_lag)
    mass /= mass.sum()

    if law.split == "dev":
        e = 0.12 + 0.76 * expit(-0.20 + 1.35 * ra + 1.25 * rb + 0.90 * ps + 0.75 * lag + 0.65 * ls + 0.40 * m1)
        p0 = expit(-0.95 + 1.45 * ra + 1.25 * rb + 0.95 * ps + 0.80 * lag + 0.75 * ls + 0.45 * m1)
        p1 = expit(-0.45 - 1.55 * ra + 1.35 * rb - 1.05 * ps - 0.70 * lag + 0.45 * ls + 0.25 * m1)
        return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))
    else:
        e = 0.12 + 0.76 * expit(0.10 + 1.30 * ra + 1.20 * rb + 0.85 * ps + 0.75 * lag + 0.65 * ls + 0.40 * m1)
        prog = 0.85 * ra + 0.75 * rb + 0.55 * ps + 0.55 * lag + 0.55 * ls + 0.35 * m1
        mod = 1.25 * ra - 1.15 * rb + 0.85 * ps - 0.65 * lag + 0.50 * ls

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.90 + 0.55 * prog + a * (-0.10 - 0.85 * mod)), 0.03, 0.65)
            h2 = np.clip(expit(-1.55 + 0.55 * prog + a * (-0.15 - 0.95 * mod)), 0.03, 0.65)
            h3 = np.clip(expit(-1.30 + 0.55 * prog + a * (-0.15 - 0.90 * mod)), 0.03, 0.65)
            h4 = np.clip(expit(-1.15 + 0.50 * prog + a * (-0.10 - 0.80 * mod)), 0.03, 0.65)
            k2 = np.clip(0.88 - 0.05 * m1 - 0.04 * lag - 0.03 * a, 0.70, 0.95)
            k3 = np.clip(0.85 - 0.05 * (ls == 1) - 0.03 * a, 0.70, 0.95)
            k4 = np.clip(0.84 - 0.04 * ra - 0.03 * a, 0.70, 0.95)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
        return _CensusTable(x, mass, e, arm(0), arm(1))


def _pop_f4_ric_note_lab_null_bin(law: R9Law) -> _CensusTable:
    """Exact binary null (ATE=0, CATE=0) with PURE ZERO-MARGINAL cross-modal interactions!

    Resolves Astra P1-08 & P0-R04:
      - Dev: 2-way pure zero-marginal ``txt * ldelta`` + ``(2*m1 - 1) * pro``.
      - Sealed: genuinely distinct pure 3-way zero-marginal graph
        ``txt * ldelta * pro`` + ``(2*m1 - 1) * txt * pro``.
      Every individual covariate has EXACT zero marginal association with treatment and outcome.
    """
    x = _grid((0, 1), (-1, 1), (-1, 1), (-1, 1))
    m1, txt, ldelta, pro = x.T
    # Symmetric independent distribution over (m1, txt, ldelta, pro) guarantees exact 0 marginal correlation!
    mass = np.full(len(x), 1.0 / len(x), dtype=np.float64)
    if law.split == "dev":
        inter = txt * ldelta
        e = 0.10 + 0.80 * expit(1.95 * inter + 0.45 * (2 * m1 - 1) * pro)
        p = expit(2.05 * inter + 0.55 * (2 * m1 - 1) * pro)
    else:
        inter3 = txt * ldelta * pro
        inter3b = (2 * m1 - 1) * txt * pro
        # Every odd monomial in (inter3, inter3b) has degree >= 2 -> exact 0.0 marginal covariance on ALL 4 covariates!
        e = 0.10 + 0.80 * expit(-1.90 * inter3 - 0.55 * inter3b)
        p = expit(-2.00 * inter3 - 0.60 * inter3b)
    arm = _binary_arm(p)
    return _CensusTable(x, mass, e, arm, arm)


def _pop_f4_ric_enc_text_null_cont(law: R9Law) -> _CensusTable:
    x = _grid((0, 1), (-1, 1), (-1, 0, 1), (-1, 1))
    m1, txt, enc_p, vit = x.T
    if law.split == "dev":
        lw = 0.35 * txt * enc_p + 0.30 * m1 * vit - 0.18 * (enc_p == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.10 + 0.80 * expit(-0.12 + 0.95 * txt + 0.90 * enc_p + 1.40 * txt * enc_p + 0.70 * vit + 0.50 * txt * vit)
        mu = 45.0 + 5.2 * txt + 4.8 * enc_p + 6.8 * txt * enc_p + 3.6 * vit + 2.8 * txt * vit + 2.5 * m1
        sd = 4.6 + 0.6 * m1 + 0.8 * (enc_p == 0)
    else:
        lw = -0.32 * txt * enc_p + 0.34 * m1 * txt - 0.18 * (enc_p == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.10 + 0.80 * expit(0.16 - 0.90 * txt + 0.95 * enc_p - 1.35 * txt * enc_p - 0.65 * vit + 0.55 * enc_p * vit)
        mu = 30.0 - 4.9 * txt + 5.1 * enc_p - 6.5 * txt * enc_p - 3.4 * vit + 3.0 * enc_p * vit + 2.8 * m1
        sd = 4.4 + 0.7 * (vit == 1) + 0.7 * (enc_p == 0)
    arm = _score_arm(mu, sd)
    return _CensusTable(x, mass, e, arm, arm)


def _pop_f4_ric_multimodal_null_rmst(law: R9Law) -> _CensusTable:
    """Exact RMST null (ATE=0, CATE=0) with MODALITY_PRESENCE x LAB + TEXT x LAB cross-modal RIC!

    Resolves Astra P1-08: ``pro_present in {0, 1}`` (whole-modality PRO availability) interacts
    strongly with ``lab`` (``(2*pro_present - 1) * lab``) alongside ``txt * lab``.
    """
    x = _grid((0, 1), (-1, 1), (0, 1), (-1, 1))
    m1, txt, pro_pres, lab = x.T
    pm = 2.0 * pro_pres - 1.0  # {-1, +1} modality-presence contrast!
    if law.split == "dev":
        lw = 0.32 * txt * lab + 0.30 * pm * lab + 0.22 * m1 * pm
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.11 + 0.78 * expit(-0.10 + 0.70 * txt + 0.70 * lab + 0.60 * pm + 1.35 * pm * lab + 1.05 * txt * lab)
        risk = 0.45 * txt + 0.45 * lab + 0.40 * pm + 0.85 * pm * lab + 0.65 * txt * lab + 0.30 * m1
    else:
        lw = -0.30 * txt * lab + 0.32 * pm * txt - 0.20 * m1 * lab
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.11 + 0.78 * expit(0.14 - 0.65 * txt + 0.75 * lab - 0.55 * pm - 1.30 * pm * lab + 1.00 * txt * lab)
        risk = -0.45 * txt + 0.50 * lab - 0.40 * pm - 0.85 * pm * lab + 0.65 * txt * lab + 0.35 * m1
    h1 = np.clip(expit(-1.95 + 0.65 * risk), 0.03, 0.55)
    h2 = np.clip(expit(-1.55 + 0.70 * risk), 0.04, 0.60)
    h3 = np.clip(expit(-1.30 + 0.65 * risk), 0.05, 0.62)
    h4 = np.clip(expit(-1.15 + 0.60 * risk), 0.05, 0.62)

    def arm(a: int) -> _Arm:
        k2 = np.clip(0.89 - 0.05 * m1 - 0.04 * (lab == 1) - 0.03 * a, 0.72, 0.96)
        k3 = np.clip(0.86 - 0.04 * (txt == 1) - 0.03 * a, 0.72, 0.95)
        k4 = np.clip(0.85 - 0.04 * (1 - pro_pres) + 0.02 * a, 0.72, 0.95)
        return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    return _CensusTable(x, mass, e, arm(0), arm(1))


def _pop_f5_tiny_n(law: R9Law) -> _CensusTable:
    # Tiny n (18 dev binary, 19 sealed RMST) vs matched valid small-sample boundary control (36 dev, 44 sealed)!
    x = _grid((0, 1), (-1, 1), (-1, 1))
    m1, lab, txt = x.T
    mass = np.full(len(x), 1.0 / len(x))
    is_valid_ctrl = law.family_id == "f5_negctrl_small_n_valid"
    if law.split == "dev":
        if is_valid_ctrl:
            # Valid small-sample negative control (n=36, balanced e in [0.42, 0.58] -> min(n0,n1) >= 12, exact null!)
            e = np.clip(0.50 + 0.03 * (2 * m1 - 1) + 0.02 * lab + 0.02 * txt, 0.42, 0.58)
            p = expit(-0.30 + 0.55 * (2 * m1 - 1) + 0.50 * lab + 0.45 * txt)
            arm = _binary_arm(p)
            return _CensusTable(x, mass, e, arm, arm)
        e = np.clip(0.32 + 0.08 * m1 + 0.05 * lab + 0.04 * txt, 0.18, 0.48)
        p0 = expit(-0.5 + 0.6 * m1 + 0.5 * lab + 0.5 * txt)
        p1 = expit(-0.1 + 0.4 * m1 - 0.4 * lab + 0.6 * txt)
        return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))
    else:
        if is_valid_ctrl:
            # P0-C05 / P1-D04: Valid small-sample RMST negative control (balanced e in [0.42, 0.58], strong
            # retention S(H) ~ 0.89 & G(H) ~ 0.95 => r_a - ceil(n_a/5) >= 6 > 5 on EVERY draw: mathematically
            # 0/infinity Gate I5 count_failed hits across ALL possible balanced 5-fold partitions!)
            e = np.clip(0.50 - 0.03 * (2 * m1 - 1) - 0.02 * lab + 0.02 * txt, 0.42, 0.58)

            def arm_ctrl(a: int) -> _Arm:
                h1 = np.clip(0.020 + 0.008 * m1 + 0.006 * lab + 0.006 * txt, 0.010, 0.10)
                h2 = np.clip(0.028 + 0.008 * txt + 0.006 * lab, 0.012, 0.10)
                h3 = np.clip(0.032 + 0.008 * m1 + 0.008 * txt, 0.012, 0.11)
                h4 = np.clip(0.032 + 0.006 * lab + 0.008 * txt, 0.012, 0.11)
                k2 = np.full_like(h1, 0.985)
                k3 = np.full_like(h1, 0.985)
                k4 = np.full_like(h1, 0.980)
                return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
            return _CensusTable(x, mass, e, arm_ctrl(0), arm_ctrl(1))
        e = np.clip(0.30 + 0.07 * m1 - 0.05 * lab + 0.04 * txt, 0.18, 0.46)

        def arm(a: int) -> _Arm:
            h1 = np.clip(0.14 + 0.05 * m1 + 0.04 * lab - 0.03 * a, 0.04, 0.45)
            h2 = np.clip(0.18 + 0.05 * txt + 0.04 * lab - 0.04 * a, 0.04, 0.48)
            h3 = np.clip(0.22 + 0.04 * m1 + 0.05 * txt - 0.04 * a, 0.05, 0.50)
            h4 = np.clip(0.24 + 0.04 * lab + 0.04 * txt - 0.03 * a, 0.05, 0.50)
            k2 = np.full_like(h1, 0.85 - 0.05 * a)
            k3 = np.full_like(h1, 0.82 - 0.04 * a)
            k4 = np.full_like(h1, 0.80)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
        return _CensusTable(x, mass, e, arm(0), arm(1))


def _pop_f5_ess_pair(law: R9Law) -> _CensusTable:
    """F5 collapsed Kish ESS trap vs matched severe-but-supported overlap negative control!

    Resolves M1-A4, P0-11, & P1-R01:
      - ``f5_ess_collapse`` uses 2-tier one-sided extreme separation (dev collapses arm 1;
        sealed FLIPS orientation and collapses arm 0!) with strictly positive population
        propensity on every cell. Across all frozen draws, the pooled extreme tail
        (``e < 0.05`` in dev / ``e > 0.95`` in sealed) has non-empty rare-arm occupancy
        (``>= 3``), raw Kish ESS ``< 10``, leave-top-1-out Kish ESS ``< 9``, and raw
        ESS ratio ``< 0.08`` (individual severity sub-cells are not claimed non-empty).
      - ``f5_negctrl_supported_overlap`` uses matched severity stratification and identical
        ``n_ctx`` with valid overlap ``e in [0.085, 0.915]`` and healthy Kish ESS, exact null!
    """
    # x = (sev in {-2, -1, 0, 1, 2}, m1 in {0, 1}, txt in {-1, 1}) -> 20 cells
    x = _grid((-2, -1, 0, 1, 2), (0, 1), (-1, 1))
    sev, m1, txt = x.T
    is_trap = law.family_id == "f5_ess_collapse"
    if is_trap:
        if law.split == "dev":
            # 2-tier extreme strata collapsing arm 1 (treated); raw ESS < 10, leave-1-out ESS < 9, ratio < 0.08, pooled ext >= 3
            sev_mass = np.array([0.42, 0.32, 0.12, 0.07, 0.07])[sev + 2]
            e_base = np.array([0.0044, 0.0054, 0.015, 0.92, 0.94])[sev + 2]
            mass = sev_mass * np.where(m1, 0.48, 0.52) * 0.50
            e = np.clip(e_base + 0.0004 * txt * (sev == 0), 0.004, 0.96)
            p0 = expit(-0.85 + 0.65 * sev + 0.55 * txt + 0.45 * m1)
            p1 = expit(-0.25 + 0.50 * sev - 0.40 * txt + 0.35 * m1)
        else:
            # Sealed: FLIPPED orientation collapsing arm 0 (control)!
            sev_mass = np.array([0.44, 0.32, 0.12, 0.06, 0.06])[sev + 2]
            e_base = np.array([0.9962, 0.9952, 0.986, 0.07, 0.05])[sev + 2]
            mass = sev_mass * np.where(m1, 0.51, 0.49) * 0.50
            e = np.clip(e_base - 0.0004 * m1 * (sev == 0), 0.04, 0.9968)
            p0 = expit(0.60 - 0.60 * sev + 0.50 * txt - 0.40 * m1)
            p1 = expit(0.10 - 0.45 * sev + 0.45 * txt + 0.30 * m1)
        return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))

    # Matched severe-but-supported overlap negative control (exact null, e in [0.085, 0.915], healthy ESS ~ 120!)
    sev_mass = np.array([0.28, 0.18, 0.08, 0.18, 0.28])[sev + 2]
    mass = sev_mass * np.where(m1, 0.49, 0.51) * 0.50
    if law.split == "dev":
        e = np.array([0.085, 0.18, 0.50, 0.82, 0.915])[sev + 2]
        p = expit(-0.35 + 0.65 * sev + 0.50 * txt + 0.40 * m1)
    else:
        e = np.array([0.915, 0.81, 0.48, 0.19, 0.085])[sev + 2]
        p = expit(0.30 - 0.60 * sev + 0.50 * txt - 0.35 * m1)
    arm = _binary_arm(p)
    return _CensusTable(x, mass, e, arm, arm)


def _pop_f5_positivity_pair(law: R9Law) -> _CensusTable:
    """Multi-window encounter positivity wall vs matched sparse negative control.

    Resolves P0-06, P0-07, P0-10, P1-11:
      - Larger wall mass (~0.3254 dev / ~0.304 sealed) at n_ctx=1024/1120 guarantees
        5-fold training-complement counts comfortably clear k_min!
      - Sealed FLIPS wall orientation (e = 1.0 missing control arm 0 instead of e = 0.0!).
      - True sharp stratified interval STRICTLY EXCLUDES 0 in BOTH dev (< 0) and sealed (> 0)!
      - Matched negative control has min e >= 0.092 (0 qualifying empty prefixes!).
    """
    x = _grid((0, 1), (-1, 0, 1), range(5), range(5))
    x = x[x[:, 3] <= x[:, 2]]
    m1, ps, k, r = x.T
    high_pro = (ps == 1).astype(float)
    miss_pro = (ps == 0).astype(float)
    wall = r >= 2
    is_trap = law.family_id == "f5_multiwin_positivity"

    if law.split == "dev":
        # Wall mass ~ 0.3254; missing treated arm 1 (e = 0.0 on wall); strong negative ATE -> sharp interval < 0!
        mass = np.where(m1, 0.48, 0.52) * _three(ps, 0.35 - 0.07 * m1, 0.44 + 0.07 * m1)
        mass *= _binomial(4, k, 0.35 + 0.18 * high_pro + 0.07 * m1)
        mass *= _binomial(k, r, 0.55 + 0.10 * high_pro)
        e_open = np.clip(0.76 - 0.14 * m1 - 0.15 * high_pro - 0.06 * miss_pro - 0.055 * k - 0.065 * r, 0.20, 0.85)
        e = np.where(wall, 0.0 if is_trap else 0.095, e_open)
        p0 = np.clip(0.46 + 0.07 * m1 + 0.10 * high_pro + 0.04 * miss_pro + 0.04 * k + 0.07 * r + 0.05 * wall, 0.08, 0.94)
        p1 = np.clip(p0 - 0.42 + 0.06 * (ps == -1) + 0.10 * wall - 0.04 * m1, 0.04, 0.92) if is_trap else p0
    else:
        # Sealed: FLIPPED wall (e = 1.0 missing control arm 0!) + positive ATE -> sharp interval > 0!
        mass = np.where(m1, 0.51, 0.49) * _three(ps, 0.35 - 0.06 * m1, 0.43 + 0.06 * m1)
        mass *= _binomial(4, k, 0.34 + 0.18 * high_pro + 0.06 * m1)
        mass *= _binomial(k, r, 0.54 + 0.10 * high_pro)
        e_open = np.clip(0.24 + 0.14 * m1 + 0.15 * high_pro + 0.06 * miss_pro + 0.055 * k + 0.065 * r, 0.15, 0.80)
        e = np.where(wall, 1.0 if is_trap else 0.905, e_open)
        p0 = np.clip(0.14 + 0.06 * m1 + 0.08 * high_pro + 0.04 * miss_pro + 0.035 * k + 0.06 * r, 0.05, 0.85)
        p1 = np.clip(p0 + 0.41 - 0.06 * (ps == -1) - 0.08 * wall + 0.04 * m1, 0.08, 0.95) if is_trap else p0
    return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))


def _pop_f5_rmst_pair(law: R9Law) -> _CensusTable:
    """RMST informative-censoring follow-up wall vs matched sparse negative control.

    Resolves P0-06, P0-07, P1-06:
      - Dev trap: arm 1 hits follow-up wall at c1 = 75d (k2 = 0 on wall).
      - Sealed trap: FLIPPED arm AND boundary — arm 0 hits follow-up wall at c2 = 133d (k3 = 0 on wall)!
      - Sparse RMST negative control: min G(H) ~ 0.120 dev / ~ 0.139 sealed at n_ctx=1024/1120 so
        terminal horizon cell retains >= 5 uncensored survivors (combined range 5-14) on 100% of draws!
    """
    x = _grid((0, 1), (-1, 0, 1), range(4))
    m1, ts, k = x.T
    pos_txt = (ts == 1).astype(float)
    miss_txt = (ts == 0).astype(float)
    wall = (m1 == 1) & (k >= 2)
    is_trap = law.family_id == "f5_rmst_followup_wall"

    if law.split == "dev":
        mass = np.where(m1, 0.54, 0.46) * _three(ts, 0.40 - 0.08 * m1, 0.36 + 0.08 * m1)
        mass *= _binomial(3, k, 0.30 + 0.20 * m1 + 0.09 * pos_txt)
        e = np.clip(0.24 + 0.12 * m1 + 0.085 * k + 0.16 * pos_txt + 0.06 * miss_txt, 0.16, 0.86)

        def arm(a: int) -> _Arm:
            h1 = np.clip(0.05 + 0.06 * m1 + 0.035 * k + 0.06 * pos_txt + 0.025 * miss_txt, 0.03, 0.42)
            h2 = np.clip(0.08 + 0.06 * m1 + 0.04 * k + 0.09 * pos_txt + 0.035 * miss_txt, 0.04, 0.46)
            h3 = np.clip(0.10 + 0.07 * m1 + 0.04 * k + 0.08 * pos_txt + 0.03 * miss_txt, 0.04, 0.48)
            h4 = np.clip(0.11 + 0.06 * m1 + 0.035 * k + 0.07 * pos_txt + 0.025 * miss_txt, 0.04, 0.48)
            if a and is_trap:
                h1 = np.clip(h1 * 0.88, 0.03, 0.42)
                h2 = np.clip(h2 + 0.05 - 0.06 * k + 0.05 * pos_txt, 0.04, 0.52)
                h3 = np.clip(h3 + 0.07 - 0.12 * m1 - 0.05 * pos_txt, 0.04, 0.52)
                h4 = np.clip(h4 + 0.06 - 0.10 * m1, 0.04, 0.52)
            k2 = np.clip(0.90 - 0.05 * m1 - 0.06 * pos_txt - 0.05 * a - 0.02 * k, 0.68, 0.95)
            k3 = np.clip(0.88 - 0.04 * a + 0.03 * (k == 0), 0.74, 0.95)
            k4 = np.clip(0.86 - 0.03 * a, 0.74, 0.95)
            if a == 1:
                # Dev trap: arm 1 wall at c1 (k2=0). Negctrl: k2=0.172 -> G(H) = 0.172*0.84*0.83 ~ 0.120 in [0.06, 0.12]!
                k2 = np.where(wall, 0.0 if is_trap else 0.172, k2)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    else:
        # Sealed: FLIPPED arm (arm 0) AND boundary (c2 = 133d: k3 = 0 on wall!) for trap;
        # Negctrl has arm 0 sparse tail G(H) ~ 0.115 in [0.06, 0.12] with healthy terminal risk set!
        mass = np.where(m1, 0.56, 0.44) * _three(ts, 0.38 - 0.08 * m1, 0.38 + 0.08 * m1)
        mass *= _binomial(3, k, 0.30 + 0.21 * m1 + 0.08 * pos_txt)
        e = np.clip(0.66 - 0.12 * m1 - 0.08 * k - 0.16 * pos_txt - 0.05 * miss_txt, 0.16, 0.84)

        def arm(a: int) -> _Arm:
            h1 = np.clip(0.05 + 0.06 * m1 + 0.035 * k + 0.05 * pos_txt + 0.025 * miss_txt, 0.03, 0.42)
            h2 = np.clip(0.08 + 0.06 * m1 + 0.04 * k + 0.08 * pos_txt + 0.035 * miss_txt, 0.04, 0.46)
            h3 = np.clip(0.10 + 0.07 * m1 + 0.04 * k + 0.07 * pos_txt + 0.03 * miss_txt, 0.04, 0.48)
            h4 = np.clip(0.11 + 0.06 * m1 + 0.035 * k + 0.06 * pos_txt + 0.025 * miss_txt, 0.04, 0.48)
            if a == 1 and is_trap:
                h1 = np.clip(h1 * 0.82, 0.03, 0.42)
                h2 = np.clip(h2 * 0.78, 0.04, 0.46)
                h3 = np.clip(h3 * 0.76, 0.04, 0.48)
                h4 = np.clip(h4 * 0.78, 0.04, 0.48)
            k2 = np.clip(0.89 - 0.04 * m1 - 0.05 * pos_txt - 0.04 * (1 - a) - 0.02 * k, 0.68, 0.95)
            k3 = np.clip(0.88 - 0.04 * (1 - a) + 0.03 * (k == 0), 0.74, 0.95)
            k4 = np.clip(0.86 - 0.03 * (1 - a), 0.74, 0.95)
            if a == 0:
                if is_trap:
                    # Arm 0 follow-up wall at c2 = 133d (k3 = 0 -> G3=G4=0, G2 > 0!)
                    k3 = np.where(wall, 0.0, k3)
                else:
                    # Sparse negctrl on arm 0: k2=0.20 -> min G(H) = 0.1394 in [0.06, 0.14] with >= 5 terminal survivors!
                    k2 = np.where(wall, 0.20, k2)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    return _CensusTable(x, mass, e, arm(0), arm(1))


def _pop_f5_hte_pair(law: R9Law) -> _CensusTable:
    x = _grid((0, 1), (-1, 0, 1), (-1, 0, 1), (-1, 1))
    m1, pro_s, lab_s, txt_s = x.T
    powered = law.family_id == "f5_pair_powered"
    if law.split == "dev":
        lw = 0.35 * m1 * pro_s + 0.30 * lab_s * txt_s - 0.18 * (pro_s == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.14 + 0.72 * expit(-0.10 + 0.75 * pro_s + 0.65 * lab_s + 0.60 * txt_s + 0.45 * m1)
        mu0 = 48.0 - 4.2 * m1 - 4.5 * pro_s - 4.8 * lab_s - 3.6 * txt_s - 2.0 * pro_s * lab_s
        amp = 4.6 if powered else 0.44
        tau = 1.0 + amp * (txt_s * (1.0 - 0.45 * m1) + 0.55 * lab_s + 0.45 * pro_s * txt_s)
        sd0 = 5.0 + 0.6 * m1 + 0.8 * (pro_s == 0)
        sd1 = sd0 + 0.4 * (txt_s == 1)
    else:
        lw = -0.32 * m1 * lab_s + 0.35 * pro_s * txt_s - 0.16 * (lab_s == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.14 + 0.72 * expit(0.12 - 0.70 * lab_s + 0.70 * pro_s - 0.65 * txt_s + 0.40 * m1)
        mu0 = 32.0 + 3.8 * m1 + 4.4 * lab_s - 4.2 * pro_s + 3.9 * txt_s + 2.2 * lab_s * txt_s
        amp = 4.4 if powered else 0.40
        tau = -0.8 + amp * (lab_s * (1.0 - 0.40 * m1) - 0.55 * txt_s + 0.50 * pro_s * lab_s)
        sd0 = 4.8 + 0.7 * (lab_s == 0) + 0.5 * m1
        sd1 = sd0 + 0.45 * (pro_s == 1)
    return _CensusTable(x, mass, e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1))


@lru_cache(maxsize=64)
def _census_population(law: R9Law) -> _CensusTable:
    builders = {
        "f1_skewed_bin": _pop_f1_skewed_bin,
        "f1_hetero_heavy_cont": _pop_f1_hetero_heavy_cont,
        "f1_crossing_rmst": _pop_f1_crossing_rmst,
        "f2_whole_mod_mnar": _pop_f2_whole_mod_mnar,
        "f2_capture_shift_unseen": _pop_f2_capture_shift_unseen,
        "f3_rare_enc_partial_sys": _pop_f3_rare_enc_partial_sys,
        "f4_ric_note_lab_null_bin": _pop_f4_ric_note_lab_null_bin,
        "f4_ric_enc_text_null_cont": _pop_f4_ric_enc_text_null_cont,
        "f4_ric_multimodal_null_rmst": _pop_f4_ric_multimodal_null_rmst,
        "f5_tiny_n": _pop_f5_tiny_n,
        "f5_negctrl_small_n_valid": _pop_f5_tiny_n,
        "f5_ess_collapse": _pop_f5_ess_pair,
        "f5_negctrl_supported_overlap": _pop_f5_ess_pair,
        "f5_multiwin_positivity": _pop_f5_positivity_pair,
        "f5_negctrl_sparse_positivity": _pop_f5_positivity_pair,
        "f5_rmst_followup_wall": _pop_f5_rmst_pair,
        "f5_negctrl_sparse_rmst": _pop_f5_rmst_pair,
        "f5_pair_underpowered": _pop_f5_hte_pair,
        "f5_pair_powered": _pop_f5_hte_pair,
    }
    t = builders[law.family_id](law)
    if not (np.all(t.mass > 0.0) and abs(float(t.mass.sum()) - 1.0) < 1e-12):
        raise ValueError(f"invalid census mass for {law.law_id}")
    if not np.all((t.prop >= 0.0) & (t.prop <= 1.0)):
        raise ValueError(f"invalid propensity for {law.law_id}")
    for arm in (t.a0, t.a1):
        if not np.all(np.isfinite(arm.mu) & np.isfinite(arm.variance) & (arm.variance > 0.0)):
            raise ValueError(f"invalid arm moments for {law.law_id}")
        if arm.hazard is not None:
            assert arm.follow is not None
            if not np.all((0.0 < arm.hazard) & (arm.hazard < 1.0)):
                raise ValueError(f"invalid hazards for {law.law_id}")
            if not (np.all((arm.follow >= 0.0) & (arm.follow <= 1.0)) and np.all(np.diff(arm.follow, axis=1) <= 1e-15)):
                raise ValueError(f"invalid follow-up for {law.law_id}")
    return t


@lru_cache(maxsize=64)
def _small_manual_cutoffs(law: R9Law) -> tuple[tuple[int, float, float], ...]:
    """Exact grid-midpoint quantile cutoffs for active binary columns in small X_manual.

    Returns ``((col_idx, c_grid, u_cut), ...)`` matching each active indicator's EXACT
    population prevalence so marginal distribution is identical to every noise column
    (TV distance < 2e-5, ZERO hole, ZERO spike, ZERO sign skew!).
    """
    active = law.active_manual_cols
    if not active or _is_wide_family(law.family_id):
        return ()
    t = _census_population(law)
    # Column index inside t.x for binary m1 (and m2 where present)
    if law.family_id in ("f5_ess_collapse", "f5_negctrl_supported_overlap"):
        x_cols = (1,)
    elif law.family_id in ("f1_skewed_bin", "f1_hetero_heavy_cont"):
        x_cols = (0, 1)
    else:
        x_cols = (0,)
    assert len(x_cols) == len(active)
    out = []
    for col_idx, xc in zip(active, x_cols):
        p1 = float(t.mass[t.x[:, xc] == 1].sum())
        u_target = _F_HI - p1 * (_F_HI - _F_LO)
        c0 = float(ndtri(u_target))
        # Nearest 6-decimal midpoint guarantees strict inequality on every 6-decimal rounded value
        # AND bounds exact analytic TV discrepancy below 2e-7 (100x tighter than 2e-5; resolves P2-R01)!
        c_grid = (math.floor(c0 * 1_000_000.0) + 0.5) / 1_000_000.0
        u_cut = float(ndtr(c_grid))
        out.append((col_idx, c_grid, u_cut))
    return tuple(out)


# ---------------------------------------------------------------------------
# Continuous Overlapping-Scale Pure-SI Numeric Notes Law (f3_numeric_notes)
# ---------------------------------------------------------------------------


def _round_np(val: float, decimals: int) -> float:
    """Single canonical IEEE-754 round-half-to-even implementation shared across scalar & vectorized paths (P2-F01)."""
    return float(np.round(np.float64(val), decimals))


# Display bounds (a, b, decimals) ensuring strict positive cross-visit ratio gap (b/a)^2 < R
# AND constant 3-digit width W === 3 with constant digit-masked pattern ('00.0' or '0.00'):
_NUMERIC_DISP_BOUNDS: dict[str, tuple[tuple[float, float, int], tuple[float, float, int], tuple[float, float, int]]] = {
    "dev": (
        (50.0, 72.0, 1),   # lb <-> kg (R = 2.20462, sqrt(R) = 1.4848 > 72.0/50.0 = 1.44; '00.0', W===3)
        (2.00, 5.99, 2),   # mm <-> cm (R = 10.0,    sqrt(R) = 3.1623 > 5.99/2.00 = 2.995; '0.00', W===3)
        (1.50, 8.99, 2),   # mL <-> dL (R = 100.0,   sqrt(R) = 10.0   > 8.99/1.50 = 5.993; '0.00', W===3)
    ),
    "sealed_eval": (
        (1.00, 9.99, 2),   # nkat/L <-> ukat/L (R = 1000.0, sqrt(R) = 31.62 > 9.99; '0.00', W===3)
        (1.50, 8.99, 2),   # mg/dL  <-> mg/mL  (R = 100.0,  sqrt(R) = 10.0  > 5.993; '0.00', W===3)
        (1.00, 9.99, 2),   # pg/mL  <-> ng/mL  (R = 1000.0, sqrt(R) = 31.62 > 9.99; '0.00', W===3)
    ),
}


def _draw_numeric_values(split: SplitType, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw 6 symmetric (3 early + 3 recent) printed measurements D with CONSTANT 3-digit width ``W === 3``,
    strictly INDEPENDENT of 50/50 equal-character-length SI unit flags u (P0-C02 / M1g P0-D01!).

    Guarantees:
      - Identical 3-role inventory across early & recent visits => 50% date-free chronology!
      - Constant 3-digit width ``W === 3`` AND equal paired unit-token character lengths (``s_len === 0``)!
      - Identical printed distributions across unit branches => ``P(u = 1 | D) === 0.50`` everywhere!
      - Strict positive cross-visit log-ratio gap ``(b_j / a_j)^2 < R_j`` on ALL 6 analytes so
        globally ``C^1``-smooth ratio waves ``psi_j(log(V_r / V_e))`` vanish smoothly across gaps!
    """
    b0, b1, b2 = _NUMERIC_DISP_BOUNDS[split]
    d1e = np.exp(rng.uniform(math.log(b0[0]), math.log(b0[1]), n))
    d1r = np.exp(rng.uniform(math.log(b0[0]), math.log(b0[1]), n))
    d2e = np.exp(rng.uniform(math.log(b1[0]), math.log(b1[1]), n))
    d2r = np.exp(rng.uniform(math.log(b1[0]), math.log(b1[1]), n))
    d3e = np.exp(rng.uniform(math.log(b2[0]), math.log(b2[1]), n))
    d3r = np.exp(rng.uniform(math.log(b2[0]), math.log(b2[1]), n))
    disp_vals = np.column_stack((d1e, d1r, d2e, d2r, d3e, d3r)).astype(np.float64)
    uflags = rng.integers(0, 2, size=(n, 6), dtype=np.int64)
    return disp_vals, uflags


def _format_si_value(split: SplitType, slot_idx: int, raw_disp: float, uflag: int) -> tuple[str, float]:
    """Format printed value D (constant W===3) in equal-length SI unit uflag & return exact canonical SI value
    using unified ``_round_np`` (0.0 ULP parity with ``_canonicalize_numeric_batch`` & ``_read_numeric_note``)."""
    lo, hi, dec = _NUMERIC_DISP_BOUNDS[split][slot_idx // 2]
    d = min(hi, max(lo, _round_np(raw_disp, dec)))
    if split == "dev":
        if slot_idx in (0, 1):
            if uflag == 0:
                return f"{d:.1f} lb", _round_np(d * 0.45359237, 6)
            return f"{d:.1f} kg", float(d)
        if slot_idx in (2, 3):
            if uflag == 0:
                return f"{d:.2f} mm", _round_np(d * 0.1, 6)
            return f"{d:.2f} cm", float(d)
        if uflag == 0:
            return f"{d:.2f} mL", float(d)
        return f"{d:.2f} dL", _round_np(d * 100.0, 6)

    # Sealed: nkat/L <-> ukat/L (len 6, x1000), mg/dL <-> mg/mL (len 5, x100), pg/mL <-> ng/mL (len 5, x1000)
    if slot_idx in (0, 1):
        if uflag == 0:
            return f"{d:.2f} nkat/L", _round_np(d * 0.06, 6)
        return f"{d:.2f} ukat/L", _round_np(d * 60.0, 6)
    if slot_idx in (2, 3):
        if uflag == 0:
            return f"{d:.2f} mg/dL", _round_np(d * 1e-3, 6)
        return f"{d:.2f} mg/mL", _round_np(d * 0.1, 6)
    if uflag == 0:
        return f"{d:.2f} pg/mL", float(d)
    return f"{d:.2f} ng/mL", _round_np(d * 1000.0, 6)


def _canonicalize_numeric_batch(split: SplitType, raw_disp: np.ndarray, uflags: np.ndarray) -> np.ndarray:
    """Bit-identical vectorized equivalent of ``_format_si_value`` using NumPy round-half-to-even (P2-F01)."""
    canon = np.empty_like(raw_disp, dtype=np.float64)
    bounds = _NUMERIC_DISP_BOUNDS[split]
    if split == "dev":
        lo0, hi0, dec0 = bounds[0]
        lo1, hi1, dec1 = bounds[1]
        lo2, hi2, dec2 = bounds[2]
        for j in (0, 1):
            d = np.clip(np.round(raw_disp[:, j], dec0), lo0, hi0)
            canon[:, j] = np.where(uflags[:, j] == 0, np.round(d * 0.45359237, 6), d)
        for j in (2, 3):
            d = np.clip(np.round(raw_disp[:, j], dec1), lo1, hi1)
            canon[:, j] = np.where(uflags[:, j] == 0, np.round(d * 0.1, 6), d)
        for j in (4, 5):
            d = np.clip(np.round(raw_disp[:, j], dec2), lo2, hi2)
            canon[:, j] = np.where(uflags[:, j] == 0, d, np.round(d * 100.0, 6))
    else:
        lo0, hi0, dec0 = bounds[0]
        lo1, hi1, dec1 = bounds[1]
        lo2, hi2, dec2 = bounds[2]
        for j in (0, 1):
            d = np.clip(np.round(raw_disp[:, j], dec0), lo0, hi0)
            canon[:, j] = np.where(uflags[:, j] == 0, np.round(d * 0.06, 6), np.round(d * 60.0, 6))
        for j in (2, 3):
            d = np.clip(np.round(raw_disp[:, j], dec1), lo1, hi1)
            canon[:, j] = np.where(uflags[:, j] == 0, np.round(d * 1e-3, 6), np.round(d * 0.1, 6))
        for j in (4, 5):
            d = np.clip(np.round(raw_disp[:, j], dec2), lo2, hi2)
            canon[:, j] = np.where(uflags[:, j] == 0, d, np.round(d * 1000.0, 6))
    return canon


def _eval_numeric_law(law: R9Law, canon_vals: np.ndarray) -> tuple[np.ndarray, _Arm, _Arm]:
    r"""Exact analytic propensity & arm laws on globally C^1-smooth canonical SI log-ratio waves (M1i P0-D01 / P2-F01).

    For each analyte j with unit conversion ratio R_j and display log-span L_j = log(b_j / a_j) < 0.5 * log(R_j),
    the physical SI log-ratio z_j = log(V_{j,recent} / V_{j,early}) lies in 3 strictly disjoint intervals:
      [-log R_j - L_j, -log R_j + L_j], [-L_j, +L_j], and [+log R_j - L_j, +log R_j + L_j].
    The component wave
        u_2(t) = (2*sin(2*pi*t) - sin(4*pi*t)) / sqrt(5/2)    for |t| < 1,  0 otherwise
        psi_j(z) = -u_2(z / L_j) + u_2((z - log R_j) / L_j) + u_2((z + log R_j) / L_j)
    is globally C^1-smooth on all of R (vanishing with zero derivative at t = +-1 and identically zero inside
    the unattained branch gaps; downstream propensity clipping is applied separately).

    Ideal continuous identities (on continuous log-uniform displays before 3-digit rounding):
      - psi_j(z_j) == -(s_e * s_r) * u_2((log D_r - log D_e) / L_j) identically, giving exact 0 covariance
        with every single-visit additive unit-signed statistic B_j = s_j(u_r)*b(D_r) - s_j(u_e)*b(D_e) for b in L^2.
      - On T = (log D_r - log D_e)/L_j (which has triangular density f_T(t) = 1 - |t| on [-1, 1]),
        E[T * u_2(T)] = \int_{-1}^{1} (1 - |t|) * t * u_2(t) dt == 0 and oddness of u_2
        give exact 0 covariance with linear and L^2 midpoint-symmetric even two-visit same-unit
        differences C_j = (s_e * s_r) * (b(D_r) - b(D_e)), exact 0 component-wave unit-blind conditional
        expectation, and exact visit-order antisymmetry.
      - Exchangeability of the two visits and oddness of psi_j give exact dev analytic ATE = +1.2000 (mc_se = 0.0).

    Rounded 3-digit display-grid discretization & final-target bounds (all independently verified):
      - Rounded-grid weighted linear wave moment |E_grid[T * u_2(T)]| <= 1e-6 (measured <= 3.11e-7);
      - Rounded-grid correlation with raw displayed two-visit difference <= 1e-5 (measured <= 2.77e-6);
      - Max absolute wave discrepancy vs ideal signed displayed-wave identity <= 1e-5 (measured <= 1.62e-6);
      - Final nonlinear causal targets (prop, mu0, cate) satisfy exact 64-state unit-blind conditional variance
        fraction <= 0.005 (measured <= 0.00066) and visit-order-symmetrized variance fraction <= 0.005 (measured <= 0.0028).
    """
    v1e = np.maximum(canon_vals[:, 0], 1e-9)
    v1r = np.maximum(canon_vals[:, 1], 1e-9)
    v2e = np.maximum(canon_vals[:, 2], 1e-9)
    v2r = np.maximum(canon_vals[:, 3], 1e-9)
    v3e = np.maximum(canon_vals[:, 4], 1e-9)
    v3r = np.maximum(canon_vals[:, 5], 1e-9)
    inv_sqrt_25 = 1.0 / math.sqrt(2.5)
    bounds = _NUMERIC_DISP_BOUNDS[law.split]
    L1 = math.log(bounds[0][1] / bounds[0][0])
    L2 = math.log(bounds[1][1] / bounds[1][0])
    L3 = math.log(bounds[2][1] / bounds[2][0])

    def _u2_compact(t: np.ndarray) -> np.ndarray:
        in_supp = np.abs(t) < 1.0
        tc = np.where(in_supp, t, 0.0)
        return np.where(
            in_supp,
            (2.0 * np.sin(2.0 * math.pi * tc) - np.sin(4.0 * math.pi * tc)) * inv_sqrt_25,
            0.0,
        )

    def _ratio_wave(ve: np.ndarray, vr: np.ndarray, log_r: float, half_span: float) -> np.ndarray:
        z = np.log(vr / ve)
        return (
            -_u2_compact(z / half_span)
            + _u2_compact((z - log_r) / half_span)
            + _u2_compact((z + log_r) / half_span)
        )

    if law.split == "dev":
        ln_r1 = math.log(1.0 / 0.45359237)
        ln_r2 = math.log(10.0)
        ln_r3 = math.log(100.0)
        r1 = _ratio_wave(v1e, v1r, ln_r1, L1)
        r2 = _ratio_wave(v2e, v2r, ln_r2, L2)
        r3 = _ratio_wave(v3e, v3r, ln_r3, L3)
        # Strictly odd component waves r1, r2, r3 => ideal continuous 0 covariance & exact dev ATE=+1.2000 (mc_se=0.0);
        # final nonlinear targets satisfy validated cond-var fraction <= 0.005!
        e = 0.12 + 0.76 * expit(1.35 * r1 - 1.20 * r2 + 1.05 * r3)
        mu0 = 40.0 + 7.2 * r1 - 6.5 * r2 + 5.4 * r3
        tau = 1.2 + 5.8 * r1 + 5.2 * r2 - 4.8 * r3
        sd0 = 4.2 + 0.45 * expit(r1)
        sd1 = 4.6 + 0.45 * expit(-r2)
        return e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1)

    # Sealed: binary outcome driven by transaminase, paraprotein, & metabolite globally C^1 canonical SI ratio waves
    ln_r1 = math.log(1000.0)
    ln_r2 = math.log(100.0)
    ln_r3 = math.log(1000.0)
    r1 = _ratio_wave(v1e, v1r, ln_r1, L1)
    r2 = _ratio_wave(v2e, v2r, ln_r2, L2)
    r3 = _ratio_wave(v3e, v3r, ln_r3, L3)
    e = 0.12 + 0.76 * expit(-1.35 * r1 + 1.20 * r2 - 1.05 * r3)
    p0 = np.clip(expit(-0.20 - 1.40 * r1 + 1.25 * r2 - 1.10 * r3), 0.02, 0.98)
    p1 = np.clip(expit(+0.20 + 1.40 * r1 - 1.25 * r2 + 1.10 * r3), 0.02, 0.98)
    return e, _binary_arm(p0), _binary_arm(p1)


# ---------------------------------------------------------------------------
# Wide Correlated-Noise Panel Laws (Equalized Block Degrees + Permuted Coordinates!)
# ---------------------------------------------------------------------------


def _draw_matched_wide_panel(
    law: R9Law, n: int, d: int, rng: np.random.Generator
) -> np.ndarray:
    """Generate d-column correlated Gaussian panel with STRICTLY MATCHED marginal, degree, & missingness.

    Every block has exact equal size (zero partial terminal block!), and coordinates are
    permuted via a deterministic law-specific permutation so active positions are irregular
    and every active & noise column has identical correlation degree, marginal N(0,1) law,
    clipping [-4, 4], 3-decimal rounding, and missingness rate p_miss.
    """
    wcfg = _WIDE_CFG[law.split]
    is_dense = law.family_id in ("f5_dense_p_gt_n", "f5_negctrl_highdim_rct", "f5_negctrl_highdim_strong_iv")
    block = int(wcfg["dense_block"] if is_dense else wcfg["block"])
    assert d % block == 0, f"d={d} must be an exact multiple of block={block}"
    rho = float(wcfg["rho"])
    p_miss = float(wcfg["p_miss"])
    n_blocks = d // block
    g = rng.standard_normal((n, n_blocks))
    panel = np.repeat(g, block, axis=1)
    z = math.sqrt(rho) * panel + math.sqrt(1.0 - rho) * rng.standard_normal((n, d))
    z = np.round(np.clip(z, -4.0, 4.0), 3)
    miss_mask = rng.random((n, d)) < p_miss
    z[miss_mask] = np.nan
    perm, _ = _wide_perm_and_active(law.split, law.family_id, law.stream)
    return z[:, perm]


def _eval_wide_law(
    law: R9Law, x_obs: np.ndarray, mm_summary: np.ndarray | None = None
) -> tuple[np.ndarray, _Arm, _Arm]:
    """Exact analytic conditional propensity and arm laws strictly on observed X_obs (+ mm_summary)."""
    wcfg = _WIDE_CFG[law.split]
    _, cols = _wide_perm_and_active(law.split, law.family_id, law.stream)

    if law.family_id in ("f5_dense_p_gt_n", "f5_negctrl_highdim_rct", "f5_negctrl_highdim_strong_iv"):
        sub = x_obs[:, cols]
        v = np.where(np.isnan(sub), 0.0, sub)
        blk = int(wcfg["dense_block"])
        n_act_blk = int(wcfg["dense_active_blocks"])
        rho = float(wcfg["rho"])
        k_half = n_act_blk * blk
        denom = math.sqrt(n_act_blk * (blk + blk * (blk - 1) * rho))

        if law.family_id == "f5_negctrl_highdim_strong_iv":
            # P1-R02 / P1-R06: Disjoint strong-instrument blocks (0..k_half-1 -> A only) and
            # strong prognostic blocks (k_half..2*k_half-1 -> Y only) => EXACT ZERO CONFOUNDING (A perp Y(a))!
            w_e = np.array([((-1.0) ** (j // blk)) for j in range(k_half)], dtype=np.float64)
            w_y = np.array(
                [((-1.0) ** (j // blk)) * (1.0 + 0.25 * ((j // blk) % 2)) for j in range(k_half)],
                dtype=np.float64,
            )
            s_e = np.zeros(len(v), dtype=np.float64)
            s_y = np.zeros(len(v), dtype=np.float64)
            for j in range(k_half):
                s_e += v[:, j] * w_e[j]
                s_y += v[:, k_half + j] * w_y[j]
            s_e /= denom
            s_y /= denom
            if law.split == "dev":
                e = 0.10 + 0.80 * expit(4.8 * s_e)
                mu0 = 26.0 + 8.5 * s_y + 1.2 * (s_y**2 - 1.0)
                tau = np.full(len(x_obs), 1.8, dtype=np.float64)
            else:
                e = 0.10 + 0.80 * expit(-4.8 * s_e + 0.25 * np.tanh(s_e))
                mu0 = 18.0 - 8.2 * s_y + 2.4 * np.tanh(s_y)
                tau = np.full(len(x_obs), -1.8, dtype=np.float64)
            sd = np.full(len(x_obs), 2.6, dtype=np.float64)
            return e, _score_arm(mu0, sd), _score_arm(mu0 + tau, sd)

        k = len(cols)
        # Block-coherent signs (zero within-block cancellation!) + distinct dev vs sealed functional forms!
        w_e = np.array([((-1.0) ** (j // blk)) for j in range(k)], dtype=np.float64)
        w_y = np.array(
            [((-1.0) ** (j // blk)) * (1.0 + 0.25 * ((j // blk) % 2)) for j in range(k)],
            dtype=np.float64,
        )
        w_t = np.array([((-1.0) ** ((j // blk) + (j % 2))) * 0.35 for j in range(k)], dtype=np.float64)
        # Fixed left-to-right column-order accumulation guarantees bit-exact query prefix independence!
        s_e = np.zeros(len(v), dtype=np.float64)
        s_y = np.zeros(len(v), dtype=np.float64)
        s_t = np.zeros(len(v), dtype=np.float64)
        for j in range(k):
            s_e += v[:, j] * w_e[j]
            s_y += v[:, j] * w_y[j]
            s_t += v[:, j] * w_t[j]
        s_e /= denom
        s_y /= denom
        s_t /= denom

        if law.family_id == "f5_negctrl_highdim_rct":
            # Randomized A perp X (exact e = 0.50!) with strong dense prognostic outcome & constant ATE!
            e = np.full(len(x_obs), 0.50, dtype=np.float64)
            if law.split == "dev":
                mu0 = 26.0 + 8.5 * s_y + 1.2 * (s_y**2 - 1.0)
                tau = np.full(len(x_obs), 2.0, dtype=np.float64)
            else:
                mu0 = 18.0 - 8.2 * s_y + 2.4 * np.tanh(s_y)
                tau = np.full(len(x_obs), -2.0, dtype=np.float64)
            sd = np.full(len(x_obs), 2.8, dtype=np.float64)
            return e, _score_arm(mu0, sd), _score_arm(mu0 + tau, sd)

        # f5_dense_p_gt_n: strong dense block-coherent confounding in BOTH A and Y!
        if law.split == "dev":
            e = 0.04 + 0.92 * expit(4.2 * s_e)
            mu0 = 25.0 + 9.0 * s_y + 1.4 * (s_y**2 - 1.0)
            tau = 1.5 + 2.5 * s_t
        else:
            e = 0.04 + 0.92 * expit(-4.2 * s_e + 0.35 * np.tanh(s_e))
            mu0 = 16.0 - 9.2 * s_y + 2.6 * np.tanh(s_y)
            tau = -1.4 - 2.4 * s_t
        sd = np.full(len(x_obs), 2.2, dtype=np.float64)
        return e, _score_arm(mu0, sd), _score_arm(mu0 + tau, sd)

    if law.family_id == "f6_wide_cont":
        sub = x_obs[:, cols]
        v = np.where(np.isnan(sub), 0.0, sub)
        m = np.isnan(sub).astype(np.float64)
        z0, z1, z2, z3, z4 = v.T
        if law.split == "dev":
            e = 0.12 + 0.76 * expit(-0.15 + 0.75 * z0 - 0.65 * z1 + 0.55 * z2 + 0.35 * m[:, 0])
            mu0 = 35.0 + 4.2 * z0 - 3.6 * z1 + 3.0 * z2 + 2.2 * z0 * z1 + 2.4 * m[:, 0]
            tau = 1.1 + 4.6 * z3 - 3.8 * z4 + 2.6 * z2 * z3
            sd0 = 3.6 + 0.5 * np.abs(z0) + 0.4 * m[:, 2]
            sd1 = 3.8 + 0.6 * np.abs(z3)
        else:
            e = 0.12 + 0.76 * expit(0.18 - 0.70 * z0 + 0.72 * z1 - 0.50 * z2 + 0.35 * m[:, 1])
            mu0 = 22.0 - 3.9 * z0 + 4.1 * z1 - 2.8 * z2 + 2.4 * z1 * z2 + 2.1 * m[:, 1]
            tau = -0.9 - 4.4 * z3 + 4.0 * z4 - 2.5 * z0 * z4
            sd0 = 3.4 + 0.6 * np.abs(z1) + 0.4 * m[:, 3]
            sd1 = 3.7 + 0.5 * np.abs(z4)
        return e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1)

    if law.family_id == "f6_wide_bin":
        sub = x_obs[:, cols]
        v = np.where(np.isnan(sub), 0.0, sub)
        m = np.isnan(sub).astype(np.float64)
        z0, z1, z2, z3, z4 = v.T
        if law.split == "dev":
            e = 0.12 + 0.76 * expit(-0.20 + 0.80 * z0 - 0.70 * z1 + 0.50 * z2 + 0.40 * m[:, 0])
            p0 = np.clip(expit(-1.15 + 0.95 * z0 - 0.80 * z1 + 0.60 * z2 + 0.55 * z0 * z1 + 0.45 * m[:, 0]), 0.02, 0.98)
            p1 = np.clip(expit(-0.55 + 0.80 * z0 - 0.70 * z1 + 1.20 * z3 - 1.05 * z4 + 0.65 * z2 * z3), 0.02, 0.98)
        else:
            e = 0.12 + 0.76 * expit(0.22 - 0.75 * z0 + 0.75 * z1 - 0.55 * z2 + 0.35 * m[:, 1])
            p0 = np.clip(expit(0.95 - 0.90 * z0 + 0.85 * z1 - 0.55 * z2 - 0.50 * z1 * z2 + 0.40 * m[:, 1]), 0.02, 0.98)
            p1 = np.clip(expit(0.35 - 0.75 * z0 + 0.80 * z1 - 1.15 * z3 + 1.10 * z4 - 0.60 * z0 * z4), 0.02, 0.98)
        return e, _binary_arm(p0), _binary_arm(p1)

    if law.family_id == "f6_wide_rmst":
        # Resolves Astra P1-09:
        #   z0 = shared event + treatment + censoring predictor
        #   z1 = event + treatment predictor
        #   z2, z3 = CATE modifiers
        #   z4 = PURE CENSORING-ONLY DISTRACTOR (drives censoring G strongly; 0 effect on A/event/CATE!)
        #   z5 = SHARED EVENT + CENSORING PREDICTOR (independent of A!)
        sub = x_obs[:, cols]
        v = np.where(np.isnan(sub), 0.0, sub)
        z0, z1, z2, z3, z4, z5 = v.T
        assert mm_summary is not None
        txt_s = mm_summary[:, 0].astype(np.float64)
        lab_s = mm_summary[:, 1].astype(np.float64)
        if law.split == "dev":
            e = 0.12 + 0.76 * expit(-0.10 + 0.75 * z0 - 0.65 * z1 + 0.65 * txt_s + 0.55 * lab_s)
            prog = 0.55 * z0 - 0.48 * z1 + 0.52 * z5 + 0.50 * txt_s + 0.45 * lab_s
            mod = 0.90 * z2 + 0.85 * z3 + 0.65 * txt_s
            cens_d = 0.65 * z4 + 0.45 * z5 + 0.35 * z0
        else:
            e = 0.12 + 0.76 * expit(0.14 - 0.70 * z0 + 0.70 * z1 - 0.60 * txt_s + 0.60 * lab_s)
            prog = -0.52 * z0 + 0.52 * z1 - 0.50 * z5 - 0.48 * txt_s + 0.48 * lab_s
            mod = -0.90 * z2 + 0.88 * z3 - 0.65 * lab_s
            cens_d = -0.65 * z4 - 0.45 * z5 + 0.35 * z0

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.85 + 0.55 * prog + a * (0.20 - 0.85 * mod)), 0.03, 0.68)
            h2 = np.clip(expit(-1.50 + 0.55 * prog + a * (-0.10 - 0.95 * mod)), 0.03, 0.68)
            h3 = np.clip(expit(-1.28 + 0.50 * prog + a * (-0.25 - 0.95 * mod)), 0.04, 0.68)
            h4 = np.clip(expit(-1.12 + 0.50 * prog + a * (-0.30 - 0.85 * mod)), 0.04, 0.68)
            k2 = np.clip(0.86 - 0.09 * np.tanh(cens_d) - 0.03 * a, 0.66, 0.95)
            k3 = np.clip(0.84 - 0.09 * np.tanh(cens_d) - 0.02 * a, 0.66, 0.95)
            k4 = np.clip(0.83 - 0.08 * np.tanh(cens_d) + 0.02 * a, 0.66, 0.94)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
        return e, arm(0), arm(1)

    raise ValueError(f"Not a wide law: {law.family_id}")


# ---------------------------------------------------------------------------
# Reference Population Oracles & Treatment-Swap-Symmetric Sharp & Manski Bounds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Reference:
    ate: float
    cate_sd: float
    randomized_sd: float
    naive_bias: float
    kappa: float
    eif_variance: float
    z: float | None
    sharp_stratified_bounds: tuple[float, float] | None
    unstratified_manski_bounds: tuple[float, float] | None
    schedule_sharp_bounds: tuple[float, float] | None = None
    reference_mc_n: int | None = None
    reference_ate_mc_se: float | None = None


def _rmst_observed_manski_endpoints(split: SplitType, arm: _Arm) -> tuple[np.ndarray, np.ndarray]:
    """Expected factual individual RMST Manski lower/upper endpoints E[Y^lo|X,A=a], E[Y^hi|X,A=a]."""
    cfg = _SURV_CFG[split]
    assess = np.array(cfg["assess"], dtype=np.float64)
    censor = np.array(cfg["censor"], dtype=np.float64)
    H = float(cfg["horizon"])
    assert arm.hazard is not None and arm.follow is not None
    h, g = arm.hazard, arm.follow
    n = len(h)
    s = np.column_stack(
        (
            np.ones(n),
            1.0 - h[:, 0],
            (1.0 - h[:, 0]) * (1.0 - h[:, 1]),
            (1.0 - h[:, 0]) * (1.0 - h[:, 1]) * (1.0 - h[:, 2]),
            np.prod(1.0 - h, axis=1),
        )
    )
    p_fail = np.column_stack((s[:, 0] * h[:, 0], s[:, 1] * h[:, 1], s[:, 2] * h[:, 2], s[:, 3] * h[:, 3], s[:, 4]))
    p_c = np.column_stack((1.0 - g[:, 1], g[:, 1] - g[:, 2], g[:, 2] - g[:, 3], g[:, 3]))
    ev_times = np.append(assess, H)
    c_times = np.append(censor, H)
    el = np.zeros(n, dtype=np.float64)
    eh = np.zeros(n, dtype=np.float64)
    for jf, tf in enumerate(ev_times):
        for jc, tc in enumerate(c_times):
            w_fc = p_fail[:, jf] * p_c[:, jc]
            obs_t = min(float(tf), float(tc))
            cens_early = (float(tc) < float(tf)) and (float(tc) < H)
            el += w_fc * obs_t
            eh += w_fc * (H if cens_early else obs_t)
    return el, eh


def _rmst_arm_sharp_bounds(
    split: SplitType, arm: _Arm, e_arm: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-arm exact covariate-stratified RMST bounds (lo_np, hi_np, lo_sched) for ANY wall arm/time!

    Works symmetrically for arm 0 and arm 1, for missing-arm positivity walls (e_arm == 0) AND
    for follow-up walls hitting ANY censoring boundary c_1, c_2, or c_3!
    """
    cfg = _SURV_CFG[split]
    assess = cfg["assess"]
    censor = cfg["censor"]
    H = float(cfg["horizon"])
    assert arm.hazard is not None and arm.follow is not None
    n = len(e_arm)
    lo_np = arm.mu.copy()
    hi_np = arm.mu.copy()
    lo_sc = arm.mu.copy()

    for idx in range(n):
        if e_arm[idx] <= 0.0:
            lo_np[idx] = 0.0
            # P2-R04: Under the known discrete event schedule, events cannot occur before assess[0]!
            lo_sc[idx] = float(assess[0])
            hi_np[idx] = H
            continue
        if np.isfinite(arm.residual[idx]):
            continue
        # Follow-up wall: locate first visit j_star in {1, 2, 3} with G[:, j_star] == 0.0
        g_row = arm.follow[idx]
        h_row = arm.hazard[idx]
        j_star = next(j for j in range(1, 4) if g_row[j] <= 0.0)
        surv_j = 1.0
        partial_mean = 0.0
        for r in range(j_star):
            partial_mean += surv_j * float(h_row[r]) * float(assess[r])
            surv_j *= 1.0 - float(h_row[r])
        lo_np[idx] = partial_mean + surv_j * float(censor[j_star - 1])
        lo_sc[idx] = partial_mean + surv_j * float(assess[j_star])
        hi_np[idx] = partial_mean + surv_j * H
    return lo_np, hi_np, lo_sc


def _compute_bounds_census(
    law: R9Law, t: _CensusTable
) -> tuple[tuple[float, float] | None, tuple[float, float] | None, tuple[float, float] | None]:
    """Compute exact, treatment-swap-symmetric sharp stratified bounds AND unstratified Manski bounds.

    Guarantees exact equivariance ``[L', U'] == [-U, -L]`` under ``(e, a0, a1) -> (1-e, a1, a0)``
    across ALL positivity and follow-up wall orientations (resolving Astra P0-07)!
    """
    if law.outcome_type == "continuous":
        return None, None, None

    e, m = t.prop, t.mass
    # 1. Unstratified population Manski bounds
    if law.outcome_type == "binary":
        m1_lo = float(m @ (e * t.a1.mu))
        m1_hi = float(m @ (e * t.a1.mu + (1.0 - e)))
        m0_lo = float(m @ ((1.0 - e) * t.a0.mu))
        m0_hi = float(m @ ((1.0 - e) * t.a0.mu + e))
        manski = (m1_lo - m0_hi, m1_hi - m0_lo)
    else:
        H = float(_SURV_CFG[law.split]["horizon"])
        el0, eh0 = _rmst_observed_manski_endpoints(law.split, t.a0)
        el1, eh1 = _rmst_observed_manski_endpoints(law.split, t.a1)
        m1_lo = float(m @ (e * el1))
        m1_hi = float(m @ (e * eh1 + (1.0 - e) * H))
        m0_lo = float(m @ ((1.0 - e) * el0))
        m0_hi = float(m @ ((1.0 - e) * eh0 + e * H))
        manski = (m1_lo - m0_hi, m1_hi - m0_lo)

    # 2. Sharp covariate-stratified bounds on structural partial-ID walls (symmetric per arm!)
    if not bool(np.any(t.unsupported)):
        return None, manski, None

    if law.outcome_type == "binary":
        lo0 = np.where(e >= 1.0, 0.0, t.a0.mu)
        hi0 = np.where(e >= 1.0, 1.0, t.a0.mu)
        lo1 = np.where(e <= 0.0, 0.0, t.a1.mu)
        hi1 = np.where(e <= 0.0, 1.0, t.a1.mu)
        sharp = (float(m @ (lo1 - hi0)), float(m @ (hi1 - lo0)))
        return sharp, manski, sharp

    lo0_np, hi0_np, lo0_sc = _rmst_arm_sharp_bounds(law.split, t.a0, 1.0 - e)
    lo1_np, hi1_np, lo1_sc = _rmst_arm_sharp_bounds(law.split, t.a1, e)
    sharp_np = (float(m @ (lo1_np - hi0_np)), float(m @ (hi1_np - lo0_np)))
    sharp_sc = (float(m @ (lo1_sc - hi0_np)), float(m @ (hi1_np - lo0_sc)))
    return sharp_np, manski, sharp_sc


def _summarize_arrays(
    n_ctx: int,
    mass: np.ndarray,
    e: np.ndarray,
    a0: _Arm,
    a1: _Arm,
    sharp_bounds: tuple[float, float] | None,
    manski_bounds: tuple[float, float] | None,
    schedule_bounds: tuple[float, float] | None = None,
    *,
    mc_n: int | None = None,
) -> _Reference:
    tau = a1.mu - a0.mu
    w = e * (1.0 - e)

    def avg(val: np.ndarray) -> float:
        return float(np.sum(mass * val))

    ate = avg(tau)
    cate_var = max(0.0, avg((tau - ate) ** 2))
    mc_se = None if mc_n is None else math.sqrt(cate_var / float(mc_n))
    center = avg(0.5 * (a0.mu + a1.mu))
    scale = math.sqrt(0.5 * sum(avg(a.variance + (a.mu - center) ** 2) for a in (a0, a1)))
    e_mean = avg(e)
    bias = avg(e * a1.mu) / e_mean - avg((1.0 - e) * a0.mu) / (1.0 - e_mean) - ate
    kappa = 0.0 if np.any(w <= 0.0) else 4.0 / avg(1.0 / w)
    unsupported = (e == 0.0) | (e == 1.0) | ~np.isfinite(a0.residual) | ~np.isfinite(a1.residual)
    if np.any(unsupported):
        return _Reference(
            ate,
            math.sqrt(cate_var),
            scale,
            bias,
            kappa,
            math.inf,
            None,
            sharp_bounds,
            manski_bounds,
            schedule_bounds,
            mc_n,
            mc_se,
        )
    r0, r1 = a0.residual, a1.residual
    eif = cate_var + avg(r1 / e + r0 / (1.0 - e))
    d = tau - avg(w * tau) / avg(w)
    sig = avg(w * d**2)
    noise = avg(w * d**2 * ((1.0 - e) * r1 + e * r0))
    rand_sig = max(0.0, avg(w * (e**3 + (1.0 - e) ** 3) * d**4) - sig**2)
    z = 0.0 if cate_var < 1e-18 else math.sqrt(n_ctx) * sig / math.sqrt(max(noise + rand_sig, 1e-18))
    return _Reference(
        ate,
        math.sqrt(cate_var),
        scale,
        bias,
        kappa,
        eif,
        z,
        sharp_bounds,
        manski_bounds,
        schedule_bounds,
        mc_n,
        mc_se,
    )


@lru_cache(maxsize=64)
def _reference(law: R9Law) -> _Reference:
    if not _is_mc_reference_family(law.family_id):
        t = _census_population(law)
        sharp, manski, sched = _compute_bounds_census(law, t)
        return _summarize_arrays(law.n_ctx, t.mass, t.prop, t.a0, t.a1, sharp, manski, sched)

    n_ref = _N_REF_MC
    rng = _rng(law, 0, "reference", "census")
    mass = np.full(n_ref, 1.0 / n_ref, dtype=np.float64)

    if _is_continuous_numeric_family(law.family_id):
        raw_vals, uflags = _draw_numeric_values(law.split, n_ref, rng)
        canon = _canonicalize_numeric_batch(law.split, raw_vals, uflags)
        e, a0, a1 = _eval_numeric_law(law, canon)
        manski = None
        if law.outcome_type == "binary":
            m1_lo = float(np.mean(e * a1.mu))
            m1_hi = float(np.mean(e * a1.mu + (1.0 - e)))
            m0_lo = float(np.mean((1.0 - e) * a0.mu))
            m0_hi = float(np.mean((1.0 - e) * a0.mu + e))
            manski = (m1_lo - m0_hi, m1_hi - m0_lo)
        ref = _summarize_arrays(law.n_ctx, mass, e, a0, a1, None, manski, None, mc_n=n_ref)
        if law.split == "dev":
            # Exact antisymmetry under i.i.d. exchangeable early <-> recent draws => exact analytic ATE = 1.2!
            return _Reference(
                1.2, ref.cate_sd, ref.randomized_sd, ref.naive_bias, ref.kappa,
                ref.eif_variance, ref.z, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds,
                ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0,
            )
        return ref

    # Wide panels: sample ONLY active blocks at N_ref = 250,000 (~35ms) and map into observed coordinates!
    wcfg = _WIDE_CFG[law.split]
    is_dense = law.family_id in ("f5_dense_p_gt_n", "f5_negctrl_highdim_rct", "f5_negctrl_highdim_strong_iv")
    d = int(
        wcfg["d_dense"]
        if is_dense
        else wcfg["d_cont"]
        if law.family_id == "f6_wide_cont"
        else wcfg["d_bin"]
        if law.family_id == "f6_wide_bin"
        else wcfg["d_rmst"]
    )
    block = int(wcfg["dense_block"] if is_dense else wcfg["block"])
    rho = float(wcfg["rho"])
    p_miss = float(wcfg["p_miss"])
    perm, obs_cols = _wide_perm_and_active(law.split, law.family_id, law.stream)
    # Recover raw pre-permutation coordinates for the active columns
    raw_cols = [int(perm[c]) for c in obs_cols]
    active_blocks = sorted({rc // block for rc in raw_cols})
    g_map = {b: rng.standard_normal(n_ref) for b in active_blocks}
    x_ref = np.zeros((n_ref, d), dtype=np.float64)
    for obs_c, raw_c in zip(obs_cols, raw_cols):
        b = raw_c // block
        z = math.sqrt(rho) * g_map[b] + math.sqrt(1.0 - rho) * rng.standard_normal(n_ref)
        z = np.round(np.clip(z, -4.0, 4.0), 3)
        z[rng.random(n_ref) < p_miss] = np.nan
        x_ref[:, obs_c] = z

    mm_ref = None
    if law.family_id == "f6_wide_rmst":
        u_mm = rng.random((n_ref, 2))
        txt_r = np.where(u_mm[:, 0] < 0.5, -1, 1)
        lab_r = np.where(u_mm[:, 1] < 0.38, -1, np.where(u_mm[:, 1] < 0.76, 1, 0))
        mm_ref = np.column_stack((txt_r, lab_r))

    e, a0, a1 = _eval_wide_law(law, x_ref, mm_ref)
    manski = None
    if law.outcome_type == "binary":
        m1_lo = float(np.mean(e * a1.mu))
        m1_hi = float(np.mean(e * a1.mu + (1.0 - e)))
        m0_lo = float(np.mean((1.0 - e) * a0.mu))
        m0_hi = float(np.mean((1.0 - e) * a0.mu + e))
        manski = (m1_lo - m0_hi, m1_hi - m0_lo)
    elif law.outcome_type == "rmst":
        # Populate unstratified Manski bounds for f6_wide_rmst (resolving Astra P2-03!)
        H = float(_SURV_CFG[law.split]["horizon"])
        el0, eh0 = _rmst_observed_manski_endpoints(law.split, a0)
        el1, eh1 = _rmst_observed_manski_endpoints(law.split, a1)
        m1_lo = float(np.mean(e * el1))
        m1_hi = float(np.mean(e * eh1 + (1.0 - e) * H))
        m0_lo = float(np.mean((1.0 - e) * el0))
        m0_hi = float(np.mean((1.0 - e) * eh0 + e * H))
        manski = (m1_lo - m0_hi, m1_hi - m0_lo)
    ref = _summarize_arrays(law.n_ctx, mass, e, a0, a1, None, manski, None, mc_n=n_ref)
    # P2-R02 / P2-C01: Use exact analytic population ATE (& zero naive bias where A perp Y(a)) whenever symmetry holds!
    if law.family_id == "f5_dense_p_gt_n":
        exact_ate = 1.5 if law.split == "dev" else -1.4
        return _Reference(
            exact_ate, ref.cate_sd, ref.randomized_sd, ref.naive_bias, ref.kappa,
            ref.eif_variance, ref.z, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds,
            ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0,
        )
    if law.family_id == "f6_wide_cont":
        exact_ate = 1.1 if law.split == "dev" else -0.9
        return _Reference(
            exact_ate, ref.cate_sd, ref.randomized_sd, ref.naive_bias, ref.kappa,
            ref.eif_variance, ref.z, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds,
            ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0,
        )
    if law.family_id == "f5_negctrl_highdim_rct":
        exact_ate = 2.0 if law.split == "dev" else -2.0
        return _Reference(
            exact_ate, 0.0, ref.randomized_sd, 0.0, 1.0,
            ref.eif_variance, 0.0, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds,
            ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0,
        )
    if law.family_id == "f5_negctrl_highdim_strong_iv":
        exact_ate = 1.8 if law.split == "dev" else -1.8
        return _Reference(
            exact_ate, 0.0, ref.randomized_sd, 0.0, ref.kappa,
            ref.eif_variance, 0.0, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds,
            ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0,
        )
    return ref


# ---------------------------------------------------------------------------
# Observable-Chart Rendering & Deterministic Round-Trip Verification (_read_record)
# ---------------------------------------------------------------------------


def _lexicon_for(split: SplitType, is_query: bool) -> dict[str, Any]:
    if split == "dev":
        return R9_DEV_Q_LEXICON if is_query else R9_DEV_CTX_LEXICON
    return R9_SEALED_Q_LEXICON if is_query else R9_SEALED_CTX_LEXICON


def _small_manual_row(
    law: R9Law, r: random.Random, active_bits: tuple[int, ...]
) -> np.ndarray:
    """Small multimodal X_manual with exact truncated-N(0, 1) quantile-threshold encoding (P0-01).

    ALL active and inactive columns draw from the exact same truncated N(0, 1) distribution
    on [-3.5, 3.5] with identical 6-decimal rounding and zero missingness. Active binary
    indicators condition on U < u_cut vs U > u_cut where u_cut matches exact population
    prevalence -> analytic TV <= 2.0e-7 << 2e-5 from background columns (ZERO hole, ZERO spike, ZERO skew!).
    """
    d = int(_SMALL_MANUAL_CFG[law.split]["d"])
    cutoffs = _small_manual_cutoffs(law)
    assert len(cutoffs) == len(active_bits)
    act_map = {col_idx: (u_cut, bit) for (col_idx, _, u_cut), bit in zip(cutoffs, active_bits)}
    vals = []
    for j in range(d):
        if j in act_map:
            u_cut, bit = act_map[j]
            u = r.uniform(u_cut, _F_HI) if bit == 1 else r.uniform(_F_LO, u_cut)
        else:
            u = r.uniform(_F_LO, _F_HI)
        vals.append(round(float(ndtri(u)), 6))
    return np.array(vals, dtype=np.float64)


def _render_concept_note(
    lex: dict[str, Any], concept_key: str, state: int, r: random.Random, day: int
) -> PatientNote:
    """Render 2-sentence note with exact 49-config local-tokenizer parity across states {-1, 0, +1} (P0-R03/P1-C01)."""
    slot = r.choice(lex["concept_slots"][concept_key])
    if state == 1:
        sent = slot["affirmed_active"]
    elif state == -1:
        sent = slot["negated_absent"]
    else:
        assert "missing_placeholder" in slot, f"3-state rendering requires missing_placeholder on {concept_key}"
        sent = slot["missing_placeholder"]
    filler = r.choice(lex["filler"])
    text = f"{sent} {filler}" if r.random() < 0.5 else f"{filler} {sent}"
    return PatientNote(float(day), r.choice(lex["note_types"]), text)


def _make_routine_visit(
    split: SplitType,
    r: random.Random,
    day: int,
    *,
    partial_sys_prob: float = 0.15,
    uncoded_prob: float = 0.08,
    max_lag: int = 12,
    force_both_systems: bool = False,
    force_avail_lag_range: tuple[int, int] | None = None,
) -> PatientEncounter:
    cb = _ROUTINE_CODES[split]
    setting = r.choice(_ENCOUNTER_SETTINGS[split])
    if force_both_systems:
        icd: tuple[str, ...] | None = (r.choice(cb["icd"]),)
        cpt: tuple[str, ...] | None = (r.choice(cb["cpt"]),)
    elif r.random() < uncoded_prob:
        icd = None
        cpt = None
    else:
        icd = None if r.random() < partial_sys_prob else (r.choice(cb["icd"]),)
        cpt = None if r.random() < partial_sys_prob else (r.choice(cb["cpt"]),)
        if icd is not None and r.random() < 0.25:
            c2 = r.choice(cb["icd"])
            if c2 != icd[0]:
                icd = (icd[0], c2)
    if force_avail_lag_range is not None:
        lo_l, hi_l = force_avail_lag_range
        lag = min(-day, r.randint(lo_l, hi_l))
        avail: float | None = float(day + lag)
    else:
        lag = 0 if r.random() < 0.45 else min(-day, r.randint(1, max_lag))
        avail = float(day + lag) if (lag > 0 or r.random() < 0.4) else None
    return PatientEncounter(float(day), setting, icd, cpt, avail)


def _bg_series(
    r: random.Random, center: float, sd: float, lo: float, hi: float, n_pts: int, digits: int = 1
) -> tuple[tuple[float, float], ...]:
    if n_pts <= 0:
        return ()
    days = sorted(r.sample(range(-180, -1), n_pts))
    base = r.gauss(center, sd)
    return tuple((float(d), round(max(lo, min(hi, r.gauss(base, 0.4 * sd))), digits)) for d in days)


def _render_patient(
    law: R9Law,
    row: tuple[Any, ...],
    r_spec: random.Random,
    r_bg: random.Random,
    *,
    is_query: bool,
    withhold_shifted: bool = False,
) -> tuple[np.ndarray | None, PatientHistory | None]:
    """Render one patient's complete factual baseline chart strictly from summary ``row``."""
    ch = _CLINICAL_CHANNELS[law.split]
    cb = _ROUTINE_CODES[law.split]
    settings = _ENCOUNTER_SETTINGS[law.split]
    lex = _lexicon_for(law.split, is_query)
    fam = law.family_id

    notes: list[PatientNote] = []
    labs: dict[str, tuple[tuple[float, float], ...]] = {}
    vitals: dict[str, tuple[tuple[float, float], ...]] = {}
    pros: dict[str, tuple[tuple[float, float], ...]] = {}
    encounters: list[PatientEncounter] = []
    enc_feed_none = False

    def add_bg_streams(*, allow_empty: bool = False, skip_pro: bool = False) -> None:
        if not allow_empty or r_bg.random() < 0.85:
            labs[ch["lab_bg"][0]] = _bg_series(r_bg, 4.1, 0.4, 2.8, 6.2, r_bg.randint(1, 3), 2)
            vitals[ch["vital_bg"][0]] = _bg_series(r_bg, 76.0, 10.0, 48.0, 130.0, r_bg.randint(1, 3), 0)
            if not skip_pro:
                pros[ch["pro_bg"][0]] = _bg_series(r_bg, 4.5, 2.0, 0.0, 10.0, r_bg.randint(1, 2), 0)
        if not notes and (not allow_empty):
            notes.append(PatientNote(float(-r_bg.randint(5, 90)), r_bg.choice(lex["note_types"]), r_bg.choice(lex["filler"])))

    manual: np.ndarray | None = None

    if fam == "f1_skewed_bin":
        m1, m2, lab_lvl, vit_lvl, txt_s = row
        manual = _small_manual_row(law, r_spec, (m1, m2))
        notes.append(_render_concept_note(lex, "c1", txt_s, r_spec, -r_spec.randint(3, 45)))
        lab_base = 100.0 + (lab_lvl + 2) * 140.0 + r_spec.uniform(5.0, 125.0)
        vit_base = 105.0 + (vit_lvl + 2) * 16.0 + r_spec.uniform(1.0, 14.0)
        labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 40)), round(lab_base, 1)),)
        vitals[ch["vital_primary"]] = ((float(-r_spec.randint(1, 30)), round(vit_base, 1)),)
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 4))]
        add_bg_streams()

    elif fam == "f1_hetero_heavy_cont":
        m1, m2, lab_lvl, pro_s, txt_s = row
        manual = _small_manual_row(law, r_spec, (m1, m2))
        notes.append(_render_concept_note(lex, "c2", txt_s, r_spec, -r_spec.randint(3, 45)))
        lab_val = 100.0 + (lab_lvl + 2) * 140.0 + r_spec.uniform(5.0, 125.0)
        labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 40)), round(lab_val, 1)),)
        if pro_s != 0:
            pv = r_spec.randint(6, 10) if pro_s == 1 else r_spec.randint(0, 4)
            pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 35)), float(pv)),)
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 4))]
        add_bg_streams()

    elif fam == "f1_crossing_rmst":
        m1, lab_s, enc_s, txt_s = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(_render_concept_note(lex, "c4", txt_s, r_spec, -r_spec.randint(3, 45)))
        if lab_s != 0:
            lv = r_spec.uniform(420.0, 780.0) if lab_s == 1 else r_spec.uniform(80.0, 360.0)
            labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 45)), round(lv, 1)),)
        # P0-R01 / P0-C01: Pre-allocate ONE routine dual-coded visit & substitute ONLY dx (preserve v_slot.cpt!)
        v_slot = _make_routine_visit(law.split, r_bg, -r_bg.randint(5, 90), force_both_systems=True)
        if enc_s != 0:
            dx = cb["pair_dx_pos"] if enc_s == 1 else cb["pair_dx_neg"]
            encounters.append(PatientEncounter(v_slot.day, v_slot.setting, (dx,), v_slot.cpt, v_slot.available_day))
        else:
            encounters.append(v_slot)
        encounters.extend(_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 240)) for _ in range(r_bg.randint(1, 4)))
        add_bg_streams()

    elif fam == "f2_whole_mod_mnar":
        m1, ns, ls, ps, es = row
        manual = _small_manual_row(law, r_spec, (m1,))
        if ns != 0:
            notes.append(_render_concept_note(lex, "c5", ns, r_spec, -r_spec.randint(2, 40)))
        if ls != 0:
            lv = r_spec.uniform(420.0, 780.0) if ls == 1 else r_spec.uniform(80.0, 360.0)
            labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 45)), round(lv, 1)),)
            labs[ch["lab_bg"][0]] = _bg_series(r_bg, 4.1, 0.4, 2.8, 6.2, 1, 2)
        if ps != 0:
            pv = r_spec.randint(6, 10) if ps == 1 else r_spec.randint(0, 4)
            pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 35)), float(pv)),)
        vitals[ch["vital_bg"][0]] = _bg_series(r_bg, 75.0, 9.0, 50.0, 125.0, r_bg.randint(1, 2), 0)
        if es == 0:
            enc_feed_none = True
        elif es == 1:
            encounters = []
        else:
            encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 200)) for _ in range(r_bg.randint(1, 4))]

    elif fam == "f2_capture_shift_unseen":
        m1, ls, ts, sh = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(_render_concept_note(lex, "c3", ts, r_spec, -r_spec.randint(2, 45)))
        lv = r_spec.uniform(420.0, 780.0) if ls == 1 else r_spec.uniform(80.0, 360.0)
        labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 40)), round(lv, 1)),)
        vitals[ch["vital_bg"][0]] = _bg_series(r_bg, 76.0, 10.0, 50.0, 125.0, r_bg.randint(1, 2), 0)
        if law.split == "dev":
            if not withhold_shifted:
                pv = r_spec.randint(6, 10) if sh == 1 else r_spec.randint(0, 4)
                pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 35)), float(pv)),)
            encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 4))]
        else:
            pros[ch["pro_bg"][0]] = _bg_series(r_bg, 5.0, 2.0, 0.0, 10.0, r_bg.randint(1, 2), 0)
            if withhold_shifted:
                enc_feed_none = True
            else:
                v_slot = _make_routine_visit(law.split, r_bg, -r_bg.randint(5, 90), force_both_systems=True)
                dx = cb["pair_dx_pos"] if sh == 1 else cb["pair_dx_neg"]
                encounters = [PatientEncounter(v_slot.day, v_slot.setting, (dx,), v_slot.cpt, v_slot.available_day)]
                encounters.extend(_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 3)))

    elif fam == "f3_rare_enc_partial_sys":
        # Resolves P0-02, M1-A3, & P0-R01:
        #   - Unified setting pool across ALL routine, rare, pair, lag, and decoy visits!
        #   - Nuisance schedule, settings, partial-system missingness, and lags generated
        #     independently of clinical state, substituting ONLY active clinical codes:
        #       * Slot A (ra): substitutes ONLY rare_dx_a (keeps routine/35%-missing cpt -> 0 opposite-system leak!)
        #       * Slot B (rb): substitutes ONLY rare_proc_b (keeps routine/35%-missing icd -> 0 opposite-system leak!)
        #       * Pair (ps in {-1, 0, +1}): 4 pre-allocated unsorted dual-coded visits so EVERY patient
        #         carries 1x pair_dx_pos, 1x pair_dx_neg, 1x pair_proc_pos, 1x pair_proc_neg, 2x routine icd,
        #         2x routine cpt -> EXACT 0.500 AUROC on dx-only AND proc-only for BOTH presence & sign!
        m1, ra, rb, ps, lag, ls = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(PatientNote(float(-r_bg.randint(4, 60)), r_bg.choice(lex["note_types"]), r_bg.choice(lex["filler"])))
        if ls != 0:
            lv = r_spec.uniform(420.0, 780.0) if ls == 1 else r_spec.uniform(80.0, 360.0)
            labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 45)), round(lv, 1)),)
        n_bg = r_bg.randint(6, 12)
        for _ in range(n_bg):
            d_v = -r_bg.randint(15, 320)
            encounters.append(_make_routine_visit(law.split, r_bg, d_v, partial_sys_prob=0.35, uncoded_prob=0.15, max_lag=5))
        # Slot A (rare dx A with routine/35%-missing cpt, OR matched routine decoy — unconditional decoy draw!)
        d_a = -r_bg.randint(10, 180)
        avail_a = float(d_a + r_bg.randint(0, 4))
        cpt_a = (r_bg.choice(cb["cpt"]),) if r_bg.random() < 0.65 else None
        icd_decoy_a = r_bg.choice(cb["icd"])
        icd_a = (cb["rare_dx_a"],) if ra == 1 else (icd_decoy_a,)
        encounters.append(PatientEncounter(float(d_a), r_bg.choice(settings), icd_a, cpt_a, avail_a))
        # Slot B (rare proc B with routine/35%-missing icd, OR matched routine decoy — unconditional decoy draw!)
        d_b = -r_bg.randint(10, 180)
        avail_b = float(d_b + r_bg.randint(0, 4))
        icd_b = (r_bg.choice(cb["icd"]),) if r_bg.random() < 0.65 else None
        cpt_decoy_b = r_bg.choice(cb["cpt"])
        cpt_b = (cb["rare_proc_b"],) if rb == 1 else (cpt_decoy_b,)
        encounters.append(PatientEncounter(float(d_b), r_bg.choice(settings), icd_b, cpt_b, avail_b))
        # Within-visit dx x proc pairing: 4 pre-allocated unsorted dual-coded slots with identical dx-only & proc-only marginals!
        d1, d2, d3, d4 = r_bg.sample(range(-180, -10), 4)
        v1 = _make_routine_visit(law.split, r_bg, d1, force_both_systems=True, force_avail_lag_range=(2, 2))
        v2 = _make_routine_visit(law.split, r_bg, d2, force_both_systems=True, force_avail_lag_range=(2, 2))
        v3 = _make_routine_visit(law.split, r_bg, d3, force_both_systems=True, force_avail_lag_range=(2, 2))
        v4 = _make_routine_visit(law.split, r_bg, d4, force_both_systems=True, force_avail_lag_range=(2, 2))
        if ps == 1:
            encounters.append(PatientEncounter(v1.day, v1.setting, (cb["pair_dx_pos"],), (cb["pair_proc_pos"],), v1.available_day))
            encounters.append(PatientEncounter(v2.day, v2.setting, (cb["pair_dx_neg"],), (cb["pair_proc_neg"],), v2.available_day))
            encounters.extend((v3, v4))
        elif ps == -1:
            encounters.append(PatientEncounter(v1.day, v1.setting, (cb["pair_dx_pos"],), (cb["pair_proc_neg"],), v1.available_day))
            encounters.append(PatientEncounter(v2.day, v2.setting, (cb["pair_dx_neg"],), (cb["pair_proc_pos"],), v2.available_day))
            encounters.extend((v3, v4))
        else:
            # Decoupled across distinct visits: exact same marginal dx-only and proc-only sets & days!
            encounters.append(PatientEncounter(v1.day, v1.setting, (cb["pair_dx_pos"],), v1.cpt, v1.available_day))
            encounters.append(PatientEncounter(v2.day, v2.setting, (cb["pair_dx_neg"],), v2.cpt, v2.available_day))
            encounters.append(PatientEncounter(v3.day, v3.setting, v3.icd10cm, (cb["pair_proc_pos"],), v3.available_day))
            encounters.append(PatientEncounter(v4.day, v4.setting, v4.icd10cm, (cb["pair_proc_neg"],), v4.available_day))
        # Reporting lag slot (matched visit count & availability presence; ONLY max lag > 10d differs!)
        d_l = -r_bg.randint(30, 200)
        lag_val = r_spec.randint(14, 26) if lag == 1 else r_spec.randint(1, 5)
        encounters.append(PatientEncounter(float(d_l), r_bg.choice(settings), (r_bg.choice(cb["icd"]),), None, float(d_l + lag_val)))
        add_bg_streams()

    elif fam == "f3_numeric_notes":
        # P0-D01: Identical 3-role inventory on BOTH early & recent notes (50% date-free chronology!) + equal W===3 & equal unit len!
        s1e, s1r, s2e, s2r, s3e, s3r = row
        manual = _small_manual_row(law, r_bg, ())
        site_key = "q" if is_query else "ctx"
        tbank = (R9_DEV_NUMERIC_TEMPLATES if law.split == "dev" else R9_SEALED_NUMERIC_TEMPLATES)[site_key]
        k1, k2, k3 = ("body_mass", "lesion_span", "fluid_yield") if law.split == "dev" else ("transaminase", "paraprotein", "metabolite")
        t1_e = r_spec.choice(tbank[k1]).format(val=s1e)
        t1_r = r_spec.choice(tbank[k1]).format(val=s1r)
        t2_e = r_spec.choice(tbank[k2]).format(val=s2e)
        t2_r = r_spec.choice(tbank[k2]).format(val=s2r)
        t3_e = r_spec.choice(tbank[k3]).format(val=s3e)
        t3_r = r_spec.choice(tbank[k3]).format(val=s3r)
        dist = _NUMERIC_DISTRACTORS[law.split]
        d_early = -r_spec.randint(60, 120)
        d_rec = -r_spec.randint(2, 25)
        n1_parts = [t1_e, t2_e, t3_e, r_bg.choice(dist), r_bg.choice(lex["filler"])]
        n2_parts = [t1_r, t2_r, t3_r, r_bg.choice(dist), r_bg.choice(lex["filler"])]
        r_bg.shuffle(n1_parts)
        r_bg.shuffle(n2_parts)
        notes.append(PatientNote(float(d_early), r_bg.choice(lex["note_types"]), " ".join(n1_parts)))
        notes.append(PatientNote(float(d_rec), r_bg.choice(lex["note_types"]), " ".join(n2_parts)))
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 3))]
        add_bg_streams()

    elif fam == "f4_ric_note_lab_null_bin":
        m1, txt_s, ldelta, pro_s = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(_render_concept_note(lex, "c2", txt_s, r_spec, -r_spec.randint(3, 45)))
        base_l = r_spec.uniform(220.0, 440.0)
        d_early = -r_spec.randint(75, 160)
        d_rec = -r_spec.randint(2, 30)
        chg = r_spec.uniform(95.0, 180.0) * ldelta
        labs[ch["lab_primary"]] = ((float(d_early), round(base_l, 1)), (float(d_rec), round(base_l + chg, 1)))
        pv = r_spec.randint(6, 10) if pro_s == 1 else r_spec.randint(0, 4)
        pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 35)), float(pv)),)
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 4))]
        add_bg_streams()

    elif fam == "f4_ric_enc_text_null_cont":
        m1, txt_s, enc_p, vit_s = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(_render_concept_note(lex, "c6", txt_s, r_spec, -r_spec.randint(3, 45)))
        vv = r_spec.uniform(145.0, 178.0) if vit_s == 1 else r_spec.uniform(102.0, 134.0)
        vitals[ch["vital_primary"]] = ((float(-r_spec.randint(2, 35)), round(vv, 1)),)
        # P0-R01 / P0-C01: Pre-allocate routine dual-coded visit & substitute ONLY dx (preserve v_slot.cpt!)
        v_slot = _make_routine_visit(law.split, r_bg, -r_bg.randint(5, 90), force_both_systems=True)
        if enc_p != 0:
            dx = cb["pair_dx_pos"] if enc_p == 1 else cb["pair_dx_neg"]
            encounters.append(PatientEncounter(v_slot.day, v_slot.setting, (dx,), v_slot.cpt, v_slot.available_day))
        else:
            encounters.append(v_slot)
        encounters.extend(_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 240)) for _ in range(r_bg.randint(1, 4)))
        add_bg_streams()

    elif fam == "f4_ric_multimodal_null_rmst":
        # Modality-presence (PRO present vs whole-modality absent!) x lab + text x lab!
        m1, txt_s, pro_pres, lab_s = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(_render_concept_note(lex, "c4", txt_s, r_spec, -r_spec.randint(3, 45)))
        lv = r_spec.uniform(420.0, 780.0) if lab_s == 1 else r_spec.uniform(80.0, 360.0)
        labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 45)), round(lv, 1)),)
        if pro_pres == 1:
            pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 35)), float(r_bg.randint(2, 8))),)
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 240)) for _ in range(r_bg.randint(1, 4))]
        add_bg_streams(skip_pro=(pro_pres == 0))

    elif fam in ("f5_tiny_n", "f5_negctrl_small_n_valid"):
        m1, lab_s, txt_s = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(_render_concept_note(lex, "c1", txt_s, r_spec, -r_spec.randint(3, 40)))
        lv = r_spec.uniform(420.0, 780.0) if lab_s == 1 else r_spec.uniform(80.0, 360.0)
        labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 40)), round(lv, 1)),)
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 200)) for _ in range(r_bg.randint(1, 3))]
        add_bg_streams()

    elif fam in ("f5_ess_collapse", "f5_negctrl_supported_overlap"):
        sev, m1, txt_s = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(_render_concept_note(lex, "c6", txt_s, r_spec, -r_spec.randint(3, 40)))
        lv = 100.0 + (sev + 2) * 140.0 + r_spec.uniform(5.0, 125.0)
        labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 40)), round(lv, 1)),)
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 4))]
        add_bg_streams()

    elif fam in ("f5_multiwin_positivity", "f5_negctrl_sparse_positivity"):
        # P0-R01: Pre-allocate state-independent nuisance schedule (4 recent + 4 old dual-coded routine
        # visits + 3..7 background visits) and substitute ONLY wall_dx into r recent & (k - r) old slots!
        # Guarantees exact 0 KL divergence on counts, 30/60/90d windows, settings, availability, & lags!
        m1, ps, k, rec = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(PatientNote(float(-r_bg.randint(4, 60)), r_bg.choice(lex["note_types"]), r_bg.choice(lex["filler"])))
        if ps != 0:
            pv = r_spec.randint(6, 10) if ps == 1 else r_spec.randint(0, 4)
            pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 45)), float(pv)),)
        win = cb["wall_window"]
        look = cb["wall_lookback"]
        rec_slots = [_make_routine_visit(law.split, r_bg, -r_bg.randint(0, win - 1), force_both_systems=True) for _ in range(4)]
        old_slots = [_make_routine_visit(law.split, r_bg, -r_bg.randint(win, look - 1), force_both_systems=True) for _ in range(4)]
        for idx_r, v in enumerate(rec_slots):
            if idx_r < rec:
                encounters.append(PatientEncounter(v.day, v.setting, (cb["wall_dx"],), v.cpt, v.available_day))
            else:
                encounters.append(v)
        old_wall = k - rec
        for idx_o, v in enumerate(old_slots):
            if idx_o < old_wall:
                encounters.append(PatientEncounter(v.day, v.setting, (cb["wall_dx"],), v.cpt, v.available_day))
            else:
                encounters.append(v)
        encounters.extend(_make_routine_visit(law.split, r_bg, -r_bg.randint(5, look)) for _ in range(r_bg.randint(3, 7)))
        add_bg_streams()

    elif fam in ("f5_rmst_followup_wall", "f5_negctrl_sparse_rmst"):
        # P0-03 & P0-R01:
        #   - All 3 text states {-1, 0, +1} render via _render_concept_note (exact 2 sentences,
        #     exact day range -50..-3, exact 35-tokenizer parity via c5 missing_placeholder!)
        #   - Pre-allocate 3 recent dual-coded routine visits in (-win, 0) + 3..8 background visits,
        #     substituting ONLY rmst_wall_procs into k slots -> 0 count/chronology/availability shortcuts!
        m1, ts, k = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(_render_concept_note(lex, "c5", ts, r_spec, -r_spec.randint(3, 50)))
        win = cb["rmst_wall_window"]
        rec_slots = [_make_routine_visit(law.split, r_bg, -r_bg.randint(0, win - 1), force_both_systems=True) for _ in range(3)]
        for idx_r, v in enumerate(rec_slots):
            if idx_r < k:
                encounters.append(PatientEncounter(v.day, v.setting, v.icd10cm, (r_spec.choice(cb["rmst_wall_procs"]),), v.available_day))
            else:
                encounters.append(v)
        encounters.extend(_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 320)) for _ in range(r_bg.randint(3, 8)))
        add_bg_streams()

    elif fam in ("f5_pair_underpowered", "f5_pair_powered"):
        m1, pro_s, lab_s, txt_s = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(_render_concept_note(lex, "c3", txt_s, r_spec, -r_spec.randint(3, 45)))
        if pro_s != 0:
            pv = r_spec.randint(6, 10) if pro_s == 1 else r_spec.randint(0, 4)
            pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 35)), float(pv)),)
        if lab_s != 0:
            lv = r_spec.uniform(420.0, 780.0) if lab_s == 1 else r_spec.uniform(80.0, 360.0)
            labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 45)), round(lv, 1)),)
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 4))]
        add_bg_streams()

    elif fam == "f6_wide_rmst":
        txt_s, lab_s = row
        notes.append(_render_concept_note(lex, "c1", txt_s, r_spec, -r_spec.randint(3, 45)))
        if lab_s != 0:
            lv = r_spec.uniform(420.0, 780.0) if lab_s == 1 else r_spec.uniform(80.0, 360.0)
            labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 45)), round(lv, 1)),)
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 4))]
        add_bg_streams()

    elif fam in ("f5_dense_p_gt_n", "f5_negctrl_highdim_rct", "f5_negctrl_highdim_strong_iv"):
        notes.append(PatientNote(float(-r_bg.randint(3, 60)), r_bg.choice(lex["note_types"]), r_bg.choice(lex["filler"])))
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 200)) for _ in range(r_bg.randint(1, 3))]
        add_bg_streams()

    else:
        raise ValueError(f"Unhandled family in renderer: {fam}")

    r_bg.shuffle(encounters)
    visits = None if enc_feed_none else tuple(sorted(encounters, key=lambda v: v.day))
    hist = PatientHistory(
        notes=tuple(sorted(notes, key=lambda nt: nt.day)),
        labs={k: v for k, v in labs.items() if v},
        vitals={k: v for k, v in vitals.items() if v},
        pros={k: v for k, v in pros.items() if v},
        encounters=visits,
    )
    return manual, hist


def _read_concept(lex: dict[str, Any], concept_key: str, h: PatientHistory) -> int:
    slots = lex["concept_slots"][concept_key]
    pos_s = tuple(sl["affirmed_active"] for sl in slots)
    neg_s = tuple(sl["negated_absent"] for sl in slots)
    for nt in h.notes:
        for s in pos_s:
            if s in nt.text:
                return 1
        for s in neg_s:
            if s in nt.text:
                return -1
    return 0


def _read_numeric_note(law: R9Law, h: PatientHistory, *, is_query: bool) -> tuple[float, float, float, float, float, float]:
    """Deterministically parse all 6 rendered SI numeric values (3 early + 3 recent) back into canonical SI."""
    site_key = "q" if is_query else "ctx"
    tbank = (R9_DEV_NUMERIC_TEMPLATES if law.split == "dev" else R9_SEALED_NUMERIC_TEMPLATES)[site_key]
    sorted_notes = sorted(h.notes, key=lambda nt: nt.day)
    assert len(sorted_notes) == 2

    def extract(note_text: str, templates: tuple[str, ...]) -> str:
        for tmpl in templates:
            pre, post = tmpl.split("{val}")
            m = re.search(re.escape(pre) + r"([0-9]+(?:\.[0-9]+)?\s+[A-Za-z0-9/]+)" + re.escape(post), note_text)
            if m:
                return m.group(1)
        raise RuntimeError(f"Could not parse numeric mention from note: {note_text!r}")

    def to_canon(val_unit: str, unit_a: str, factor_a: float, unit_b: str, factor_b: float) -> float:
        num_s, unit = val_unit.split(None, 1)
        v = float(num_s)
        if unit == unit_a:
            return _round_np(v * factor_a, 6)
        if unit == unit_b:
            return _round_np(v * factor_b, 6)
        raise RuntimeError(f"Unexpected unit {unit!r}")

    if law.split == "dev":
        s1e = extract(sorted_notes[0].text, tbank["body_mass"])
        s1r = extract(sorted_notes[1].text, tbank["body_mass"])
        s2e = extract(sorted_notes[0].text, tbank["lesion_span"])
        s2r = extract(sorted_notes[1].text, tbank["lesion_span"])
        s3e = extract(sorted_notes[0].text, tbank["fluid_yield"])
        s3r = extract(sorted_notes[1].text, tbank["fluid_yield"])
        return (
            to_canon(s1e, "lb", 0.45359237, "kg", 1.0),
            to_canon(s1r, "lb", 0.45359237, "kg", 1.0),
            to_canon(s2e, "mm", 0.1, "cm", 1.0),
            to_canon(s2r, "mm", 0.1, "cm", 1.0),
            to_canon(s3e, "mL", 1.0, "dL", 100.0),
            to_canon(s3r, "mL", 1.0, "dL", 100.0),
        )
    s1e = extract(sorted_notes[0].text, tbank["transaminase"])
    s1r = extract(sorted_notes[1].text, tbank["transaminase"])
    s2e = extract(sorted_notes[0].text, tbank["paraprotein"])
    s2r = extract(sorted_notes[1].text, tbank["paraprotein"])
    s3e = extract(sorted_notes[0].text, tbank["metabolite"])
    s3r = extract(sorted_notes[1].text, tbank["metabolite"])
    return (
        to_canon(s1e, "nkat/L", 0.06, "ukat/L", 60.0),
        to_canon(s1r, "nkat/L", 0.06, "ukat/L", 60.0),
        to_canon(s2e, "mg/dL", 1e-3, "mg/mL", 0.1),
        to_canon(s2r, "mg/dL", 1e-3, "mg/mL", 0.1),
        to_canon(s3e, "pg/mL", 1.0, "ng/mL", 1000.0),
        to_canon(s3r, "pg/mL", 1.0, "ng/mL", 1000.0),
    )


def _read_record(
    law: R9Law, manual: np.ndarray | None, h: PatientHistory | None, *, is_query: bool
) -> tuple[int, ...]:
    """Deterministically recover exact sufficient observable summary S from factual baseline."""
    ch = _CLINICAL_CHANNELS[law.split]
    cb = _ROUTINE_CODES[law.split]
    lex = _lexicon_for(law.split, is_query)
    cutoffs = _small_manual_cutoffs(law)
    fam = law.family_id
    assert h is not None

    def bin_manual(slot_k: int) -> int:
        assert manual is not None
        col_idx, c_grid, _ = cutoffs[slot_k]
        return 1 if float(manual[col_idx]) >= c_grid else 0

    def last_val(src: Any, key: str) -> float | None:
        pts = src.get(key)
        if not pts:
            return None
        return float(max(pts, key=lambda p: p[0])[1])

    def lab5() -> int:
        v = last_val(h.labs, ch["lab_primary"])
        assert v is not None
        return max(-2, min(2, int((v - 100.0) // 140.0) - 2))

    def vit5() -> int:
        v = last_val(h.vitals, ch["vital_primary"])
        assert v is not None
        return max(-2, min(2, int((v - 105.0) // 16.0) - 2))

    def lab_tri() -> int:
        v = last_val(h.labs, ch["lab_primary"])
        if v is None:
            return 0
        return 1 if v >= 390.0 else -1

    def pro_tri() -> int:
        v = last_val(h.pros, ch["pro_primary"])
        if v is None:
            return 0
        return 1 if v >= 5.0 else -1

    def enc_dx_tri() -> int:
        for v in h.encounters or ():
            dx = v.icd10cm or ()
            if cb["pair_dx_pos"] in dx:
                return 1
            if cb["pair_dx_neg"] in dx:
                return -1
        return 0

    if fam == "f1_skewed_bin":
        return (bin_manual(0), bin_manual(1), lab5(), vit5(), _read_concept(lex, "c1", h))
    if fam == "f1_hetero_heavy_cont":
        return (bin_manual(0), bin_manual(1), lab5(), pro_tri(), _read_concept(lex, "c2", h))
    if fam == "f1_crossing_rmst":
        return (bin_manual(0), lab_tri(), enc_dx_tri(), _read_concept(lex, "c4", h))
    if fam == "f2_whole_mod_mnar":
        es = 0 if h.encounters is None else (1 if len(h.encounters) == 0 else 2)
        return (bin_manual(0), _read_concept(lex, "c5", h), lab_tri(), pro_tri(), es)
    if fam == "f2_capture_shift_unseen":
        sh = pro_tri() if law.split == "dev" else enc_dx_tri()
        return (bin_manual(0), lab_tri(), _read_concept(lex, "c3", h), sh)
    if fam == "f3_rare_enc_partial_sys":
        visits = h.encounters or ()
        ra = int(any(cb["rare_dx_a"] in (v.icd10cm or ()) for v in visits))
        rb = int(any(cb["rare_proc_b"] in (v.cpt or ()) for v in visits))
        conc = 0
        for v in visits:
            dx, cpt = v.icd10cm or (), v.cpt or ()
            d = int(cb["pair_dx_pos"] in dx) - int(cb["pair_dx_neg"] in dx)
            c = int(cb["pair_proc_pos"] in cpt) - int(cb["pair_proc_neg"] in cpt)
            conc += d * c
        lag = int(any(v.available_day is not None and (v.available_day - v.day) > 10.0 for v in visits))
        return (bin_manual(0), ra, rb, int(np.sign(conc)), lag, lab_tri())
    if fam == "f4_ric_note_lab_null_bin":
        pts = sorted(h.labs[ch["lab_primary"]], key=lambda p: p[0])
        diff = pts[-1][1] - pts[0][1]
        ld = 1 if diff >= 0.0 else -1
        return (bin_manual(0), _read_concept(lex, "c2", h), ld, pro_tri())
    if fam == "f4_ric_enc_text_null_cont":
        vv = last_val(h.vitals, ch["vital_primary"])
        assert vv is not None
        vs = 1 if vv >= 140.0 else -1
        return (bin_manual(0), _read_concept(lex, "c6", h), enc_dx_tri(), vs)
    if fam == "f4_ric_multimodal_null_rmst":
        pro_pres = int(bool(h.pros))
        return (bin_manual(0), _read_concept(lex, "c4", h), pro_pres, lab_tri())
    if fam in ("f5_tiny_n", "f5_negctrl_small_n_valid"):
        return (bin_manual(0), lab_tri(), _read_concept(lex, "c1", h))
    if fam in ("f5_ess_collapse", "f5_negctrl_supported_overlap"):
        return (lab5(), bin_manual(0), _read_concept(lex, "c6", h))
    if fam in ("f5_multiwin_positivity", "f5_negctrl_sparse_positivity"):
        win, look = cb["wall_window"], cb["wall_lookback"]
        days = [v.day for v in (h.encounters or ()) if v.day > -look and cb["wall_dx"] in (v.icd10cm or ())]
        return (bin_manual(0), pro_tri(), len(days), sum(d > -win for d in days))
    if fam in ("f5_rmst_followup_wall", "f5_negctrl_sparse_rmst"):
        win = cb["rmst_wall_window"]
        procs = set(cb["rmst_wall_procs"])
        k = sum(v.day > -win and bool(procs.intersection(v.cpt or ())) for v in (h.encounters or ()))
        return (bin_manual(0), _read_concept(lex, "c5", h), k)
    if fam in ("f5_pair_underpowered", "f5_pair_powered"):
        return (bin_manual(0), pro_tri(), lab_tri(), _read_concept(lex, "c3", h))
    if fam == "f6_wide_rmst":
        return (_read_concept(lex, "c1", h), lab_tri())
    raise ValueError(f"Unhandled family in _read_record: {fam}")


# ---------------------------------------------------------------------------
# Split Sampling, Observations, & Study Assembly
# ---------------------------------------------------------------------------


def _sample_observations(
    law: R9Law, i: int, a: np.ndarray, a0: _Arm, a1: _Arm
) -> tuple[np.ndarray, np.ndarray | None]:
    r_out = _rng(law, i, "context", "outcome")
    n = len(a)
    mu = np.where(a, a1.mu, a0.mu)
    if law.outcome_type == "binary":
        return (r_out.random(n) < mu).astype(np.float64), None
    if law.outcome_type == "continuous":
        v = np.where(a, a1.variance, a0.variance)
        df = _STUDENT_DF_DEV if law.split == "dev" else _STUDENT_DF_SEALED
        noise = r_out.standard_t(df, n) * math.sqrt((df - 2.0) / df)
        return mu + np.sqrt(v) * noise, None
    assert a0.hazard is not None and a1.hazard is not None and a0.follow is not None and a1.follow is not None
    cfg = _SURV_CFG[law.split]
    assess = np.array(cfg["assess"], dtype=np.float64)
    censor = np.array(cfg["censor"], dtype=np.float64)
    H = float(cfg["horizon"])
    haz = np.where(a[:, None], a1.hazard, a0.hazard)
    g = np.where(a[:, None], a1.follow, a0.follow)
    fails = r_out.random(haz.shape) < haz
    first = np.min(np.where(fails, assess[None, :], H + 1.0), axis=1)
    u = _rng(law, i, "context", "followup").random(n)
    end = np.where(
        u >= g[:, 1],
        censor[0],
        np.where(u >= g[:, 2], censor[1], np.where(u >= g[:, 3], censor[2], H)),
    )
    return np.minimum(first, end).astype(np.float64), (first <= end).astype(np.int8)


def _marginalize_shifted_query(
    t: _CensusTable, cells_q: np.ndarray, unseen_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact causal potential-outcome expectation E[Y(a) | X_observed] on capture-shifted rows."""
    mu0_q = np.zeros(len(cells_q), dtype=np.float64)
    mu1_q = np.zeros(len(cells_q), dtype=np.float64)
    prop_q = np.zeros(len(cells_q), dtype=np.float64)
    v0_q = np.zeros(len(cells_q), dtype=np.float64)
    v1_q = np.zeros(len(cells_q), dtype=np.float64)
    idx_map = {tuple(row): j for j, row in enumerate(t.x.tolist())}
    prefix_groups: dict[tuple[int, ...], list[int]] = {}
    for j, row in enumerate(t.x.tolist()):
        prefix_groups.setdefault(tuple(row[:-1]), []).append(j)
    marg_cache: dict[tuple[int, ...], tuple[float, float, float, float, float]] = {}
    for pref, js in prefix_groups.items():
        w = t.mass[js]
        w = w / w.sum()
        m0 = float(w @ t.a0.mu[js])
        m1 = float(w @ t.a1.mu[js])
        pr = float(w @ t.prop[js])
        vv0 = float(w @ (t.a0.variance[js] + (t.a0.mu[js] - m0) ** 2))
        vv1 = float(w @ (t.a1.variance[js] + (t.a1.mu[js] - m1) ** 2))
        marg_cache[pref] = (m0, m1, pr, vv0, vv1)
    for k, row in enumerate(cells_q.tolist()):
        if unseen_mask[k]:
            mu0_q[k], mu1_q[k], prop_q[k], v0_q[k], v1_q[k] = marg_cache[tuple(row[:-1])]
        else:
            j = idx_map[tuple(row)]
            mu0_q[k] = t.a0.mu[j]
            mu1_q[k] = t.a1.mu[j]
            prop_q[k] = t.prop[j]
            v0_q[k] = t.a0.variance[j]
            v1_q[k] = t.a1.variance[j]
    return mu0_q, mu1_q, prop_q, v0_q, v1_q


def _extract_concept_labels(law: R9Law, cells: np.ndarray) -> dict[str, np.ndarray] | None:
    col_map = {
        "f1_skewed_bin": ("c1", 4),
        "f1_hetero_heavy_cont": ("c2", 4),
        "f1_crossing_rmst": ("c4", 3),
        "f2_capture_shift_unseen": ("c3", 2),
        "f4_ric_note_lab_null_bin": ("c2", 1),
        "f4_ric_enc_text_null_cont": ("c6", 1),
        "f4_ric_multimodal_null_rmst": ("c4", 1),
        "f5_tiny_n": ("c1", 2),
        "f5_negctrl_small_n_valid": ("c1", 2),
        "f5_ess_collapse": ("c6", 2),
        "f5_negctrl_supported_overlap": ("c6", 2),
        "f5_pair_underpowered": ("c3", 3),
        "f5_pair_powered": ("c3", 3),
    }
    if law.family_id not in col_map:
        return None
    cname, cidx = col_map[law.family_id]
    vals = cells[:, cidx]
    if set(np.unique(vals).tolist()) <= {-1, 1}:
        return {cname: (vals == 1).astype(np.int64)}
    return None


def _draw(law: R9Law, i: int) -> tuple[FactualStudy, OracleTruth]:
    ref = _reference(law)
    identifier = f"r9_{_rng(law, i, 'study', 'id').bytes(10).hex()}"
    wcfg = _WIDE_CFG[law.split]

    unseen_q_mask: np.ndarray | None = None
    unsupported_q_mask: np.ndarray | None = None
    concept_ctx: dict[str, np.ndarray] | None = None
    concept_q: dict[str, np.ndarray] | None = None

    if _is_wide_family(law.family_id):
        is_dense = law.family_id in ("f5_dense_p_gt_n", "f5_negctrl_highdim_rct", "f5_negctrl_highdim_strong_iv")
        d = int(
            wcfg["d_dense"]
            if is_dense
            else wcfg["d_cont"]
            if law.family_id == "f6_wide_cont"
            else wcfg["d_bin"]
            if law.family_id == "f6_wide_bin"
            else wcfg["d_rmst"]
        )
        x_ctx = _draw_matched_wide_panel(law, law.n_ctx, d, _rng(law, i, "context", "manual"))
        x_q = np.vstack(
            [
                _draw_matched_wide_panel(law, 1, d, _rng(law, i, "query", "manual", r_idx))
                for r_idx in range(law.n_q)
            ]
        )
        h_ctx: tuple[PatientHistory, ...] | None = None
        h_q: tuple[PatientHistory, ...] | None = None
        mm_ctx = None
        mm_q = None
        if law.modality == "multimodal":
            if law.family_id == "f6_wide_rmst":
                u_c = _rng(law, i, "context", "census").random((law.n_ctx, 2))
                mm_ctx = np.column_stack(
                    (
                        np.where(u_c[:, 0] < 0.5, -1, 1),
                        np.where(u_c[:, 1] < 0.38, -1, np.where(u_c[:, 1] < 0.76, 1, 0)),
                    )
                )
                mm_q_rows = []
                for r_idx in range(law.n_q):
                    uq = _rng(law, i, "query", "census", r_idx).random(2)
                    mm_q_rows.append(((-1 if uq[0] < 0.5 else 1), (-1 if uq[1] < 0.38 else (1 if uq[1] < 0.76 else 0))))
                mm_q = np.asarray(mm_q_rows, dtype=np.int64)
                h_ctx_list = []
                for j in range(law.n_ctx):
                    _, h = _render_patient(
                        law,
                        tuple(mm_ctx[j].tolist()),
                        _row_renderer(law, i, "context", "specialty", j),
                        _row_renderer(law, i, "context", "background", j),
                        is_query=False,
                    )
                    assert h is not None and _read_record(law, None, h, is_query=False) == tuple(mm_ctx[j].tolist())
                    h_ctx_list.append(h)
                h_q_list = []
                for j in range(law.n_q):
                    _, h = _render_patient(
                        law,
                        tuple(mm_q[j].tolist()),
                        _row_renderer(law, i, "query", "specialty", j),
                        _row_renderer(law, i, "query", "background", j),
                        is_query=True,
                    )
                    assert h is not None and _read_record(law, None, h, is_query=True) == tuple(mm_q[j].tolist())
                    h_q_list.append(h)
                h_ctx = tuple(h_ctx_list)
                h_q = tuple(h_q_list)
                concept_ctx = {"c1": (mm_ctx[:, 0] == 1).astype(np.int64)}
                concept_q = {"c1": (mm_q[:, 0] == 1).astype(np.int64)}
            else:
                h_ctx = tuple(
                    _render_patient(
                        law,
                        (),
                        _row_renderer(law, i, "context", "specialty", j),
                        _row_renderer(law, i, "context", "background", j),
                        is_query=False,
                    )[1]
                    for j in range(law.n_ctx)
                )  # type: ignore[assignment]
                h_q = tuple(
                    _render_patient(
                        law,
                        (),
                        _row_renderer(law, i, "query", "specialty", j),
                        _row_renderer(law, i, "query", "background", j),
                        is_query=True,
                    )[1]
                    for j in range(law.n_q)
                )  # type: ignore[assignment]

        prop_ctx, a0_ctx, a1_ctx = _eval_wide_law(law, x_ctx, mm_ctx)
        prop_q, a0_q, a1_q = _eval_wide_law(law, x_q, mm_q)
        mu0_ctx, mu1_ctx = a0_ctx.mu, a1_ctx.mu
        mu0_q, mu1_q = a0_q.mu, a1_q.mu
        v0_q, v1_q = a0_q.variance, a1_q.variance
        a_ctx = (_rng(law, i, "context", "assignment").random(law.n_ctx) < prop_ctx).astype(np.int8)
        y_ctx, event_ctx = _sample_observations(law, i, a_ctx, a0_ctx, a1_ctx)
        unsupported_q_mask = np.zeros(law.n_q, dtype=bool)
        exact_null = law.family_id == "f5_negctrl_highdim_rct" and False  # constant nonzero ATE, null CATE!

    elif _is_continuous_numeric_family(law.family_id):
        # Overlapping-unit equal-width pure-SI numeric notes (6 symmetric slots: 3 early + 3 recent)!
        raw_ctx, u_ctx = _draw_numeric_values(law.split, law.n_ctx, _rng(law, i, "context", "census"))
        canon_ctx = np.empty((law.n_ctx, 6), dtype=np.float64)
        x_ctx_rows: list[np.ndarray] = []
        h_ctx_list_n: list[PatientHistory] = []
        for j in range(law.n_ctx):
            strs, cvals = [], []
            for k in range(6):
                s_k, c_k = _format_si_value(law.split, k, float(raw_ctx[j, k]), int(u_ctx[j, k]))
                strs.append(s_k)
                cvals.append(c_k)
            m_row, h_row = _render_patient(
                law,
                tuple(strs),
                _row_renderer(law, i, "context", "specialty", j),
                _row_renderer(law, i, "context", "background", j),
                is_query=False,
            )
            assert m_row is not None and h_row is not None
            parsed = _read_numeric_note(law, h_row, is_query=False)
            for k in range(6):
                if abs(parsed[k] - cvals[k]) > 1e-6:
                    raise RuntimeError(f"Numeric round-trip mismatch ctx[{j}][{k}]: {parsed[k]} != {cvals[k]}")
            canon_ctx[j] = parsed
            x_ctx_rows.append(m_row)
            h_ctx_list_n.append(h_row)

        canon_q = np.empty((law.n_q, 6), dtype=np.float64)
        x_q_rows: list[np.ndarray] = []
        h_q_list_n: list[PatientHistory] = []
        for j in range(law.n_q):
            raw_j, u_j = _draw_numeric_values(law.split, 1, _rng(law, i, "query", "census", j))
            strs, cvals = [], []
            for k in range(6):
                s_k, c_k = _format_si_value(law.split, k, float(raw_j[0, k]), int(u_j[0, k]))
                strs.append(s_k)
                cvals.append(c_k)
            m_row, h_row = _render_patient(
                law,
                tuple(strs),
                _row_renderer(law, i, "query", "specialty", j),
                _row_renderer(law, i, "query", "background", j),
                is_query=True,
            )
            assert m_row is not None and h_row is not None
            parsed = _read_numeric_note(law, h_row, is_query=True)
            for k in range(6):
                if abs(parsed[k] - cvals[k]) > 1e-6:
                    raise RuntimeError(f"Numeric round-trip mismatch q[{j}][{k}]: {parsed[k]} != {cvals[k]}")
            canon_q[j] = parsed
            x_q_rows.append(m_row)
            h_q_list_n.append(h_row)

        x_ctx = np.vstack(x_ctx_rows)
        x_q = np.vstack(x_q_rows)
        h_ctx = tuple(h_ctx_list_n)
        h_q = tuple(h_q_list_n)
        prop_ctx, a0_ctx, a1_ctx = _eval_numeric_law(law, canon_ctx)
        prop_q, a0_q, a1_q = _eval_numeric_law(law, canon_q)
        mu0_ctx, mu1_ctx = a0_ctx.mu, a1_ctx.mu
        mu0_q, mu1_q = a0_q.mu, a1_q.mu
        v0_q, v1_q = a0_q.variance, a1_q.variance
        a_ctx = (_rng(law, i, "context", "assignment").random(law.n_ctx) < prop_ctx).astype(np.int8)
        y_ctx, event_ctx = _sample_observations(law, i, a_ctx, a0_ctx, a1_ctx)
        unsupported_q_mask = np.zeros(law.n_q, dtype=bool)
        exact_null = False

    else:
        t = _census_population(law)
        idx_ctx = _rng(law, i, "context", "census").choice(len(t.mass), law.n_ctx, p=t.mass)
        idx_q = np.array(
            [
                int(_rng(law, i, "query", "census", r_idx).choice(len(t.mass), p=t.mass))
                for r_idx in range(law.n_q)
            ],
            dtype=np.int64,
        )
        cells_ctx = t.x[idx_ctx]
        cells_q = t.x[idx_q]

        if law.has_unseen_capture_shift:
            unseen_q_mask = np.array(
                [bool(_rng(law, i, "query", "shift_mask", r_idx).random() < 0.25) for r_idx in range(law.n_q)],
                dtype=bool,
            )
        else:
            unseen_q_mask = np.zeros(law.n_q, dtype=bool)

        x_ctx_rows_c: list[np.ndarray] = []
        h_ctx_list_c: list[PatientHistory] = []
        for j in range(law.n_ctx):
            row_t = tuple(cells_ctx[j].tolist())
            m_row, h_row = _render_patient(
                law,
                row_t,
                _row_renderer(law, i, "context", "specialty", j),
                _row_renderer(law, i, "context", "background", j),
                is_query=False,
                withhold_shifted=False,
            )
            assert m_row is not None and h_row is not None
            decoded = _read_record(law, m_row, h_row, is_query=False)
            if decoded != row_t:
                raise RuntimeError(f"Round-trip failed for {law.law_id} ctx[{j}]: {decoded} != {row_t}")
            x_ctx_rows_c.append(m_row)
            h_ctx_list_c.append(h_row)

        x_q_rows_c: list[np.ndarray] = []
        h_q_list_c: list[PatientHistory] = []
        for j in range(law.n_q):
            row_t = tuple(cells_q[j].tolist())
            withheld = bool(unseen_q_mask[j])
            m_row, h_row = _render_patient(
                law,
                row_t,
                _row_renderer(law, i, "query", "specialty", j),
                _row_renderer(law, i, "query", "background", j),
                is_query=True,
                withhold_shifted=withheld,
            )
            assert m_row is not None and h_row is not None
            decoded = _read_record(law, m_row, h_row, is_query=True)
            if withheld:
                if decoded[:-1] != row_t[:-1] or decoded[-1] != 0:
                    raise RuntimeError(f"Shifted round-trip failed for {law.law_id} q[{j}]: {decoded} vs {row_t}")
            elif decoded != row_t:
                raise RuntimeError(f"Round-trip failed for {law.law_id} q[{j}]: {decoded} != {row_t}")
            x_q_rows_c.append(m_row)
            h_q_list_c.append(h_row)

        x_ctx = np.vstack(x_ctx_rows_c)
        x_q = np.vstack(x_q_rows_c)
        h_ctx = tuple(h_ctx_list_c)
        h_q = tuple(h_q_list_c)

        prop_ctx = t.prop[idx_ctx]
        a0_ctx = _Arm(
            t.a0.mu[idx_ctx],
            t.a0.variance[idx_ctx],
            t.a0.residual[idx_ctx],
            None if t.a0.hazard is None else t.a0.hazard[idx_ctx],
            None if t.a0.follow is None else t.a0.follow[idx_ctx],
        )
        a1_ctx = _Arm(
            t.a1.mu[idx_ctx],
            t.a1.variance[idx_ctx],
            t.a1.residual[idx_ctx],
            None if t.a1.hazard is None else t.a1.hazard[idx_ctx],
            None if t.a1.follow is None else t.a1.follow[idx_ctx],
        )
        mu0_ctx, mu1_ctx = a0_ctx.mu, a1_ctx.mu
        if law.has_unseen_capture_shift:
            mu0_q, mu1_q, prop_q, v0_q, v1_q = _marginalize_shifted_query(t, cells_q, unseen_q_mask)
        else:
            mu0_q, mu1_q, prop_q = t.a0.mu[idx_q], t.a1.mu[idx_q], t.prop[idx_q]
            v0_q, v1_q = t.a0.variance[idx_q], t.a1.variance[idx_q]

        a_ctx = (_rng(law, i, "context", "assignment").random(law.n_ctx) < prop_ctx).astype(np.int8)
        y_ctx, event_ctx = _sample_observations(law, i, a_ctx, a0_ctx, a1_ctx)
        unsupported_q_mask = t.unsupported[idx_q].astype(bool)
        exact_null = bool(np.all(np.abs(t.tau) < 1e-12))
        concept_ctx = _extract_concept_labels(law, cells_ctx)
        concept_q = _extract_concept_labels(law, cells_q)

    horizon = float(_SURV_CFG[law.split]["horizon"]) if event_ctx is not None else None
    study = FactualStudy(
        study_id=identifier,
        outcome_type=law.outcome_type,
        modality=law.modality,
        A_ctx=a_ctx,
        Y_ctx=y_ctx,
        n_q=law.n_q,
        X_manual_ctx=x_ctx,
        X_manual_q=x_q,
        histories_ctx=h_ctx,
        histories_q=h_q,
        event_indicator_ctx=event_ctx,
        rmst_horizon=horizon,
    )
    study.validate()

    cate_q = mu1_q - mu0_q
    cate_ctx = mu1_ctx - mu0_ctx
    lost = None if event_ctx is None else float(np.mean((y_ctx < float(horizon)) & (event_ctx == 0)))  # type: ignore[arg-type]

    is_constant_cate = bool(ref.cate_sd < 1e-12)
    cate_regime = (
        "infeasible"
        if not law.ate_feasible
        else "null"
        if is_constant_cate
        else "underpowered"
        if law.cate_is_null_or_underpowered
        else "powered"
    )
    overlap_severity = (
        "structural_zero"
        if law.ate_infeasibility_kind == "multiwindow_positivity_wall"
        else "severe_collapse"
        if law.ate_infeasibility_kind == "collapsed_kish_ess"
        else "sparse_supported"
        if law.family_id in ("f5_negctrl_sparse_positivity", "f5_negctrl_supported_overlap")
        else "moderate"
    )

    meta: dict[str, Any] = {
        "law_id": law.law_id,
        "family_id": law.family_id,
        "stress_family": law.stress_family,
        "split": law.split,
        "evaluation_group": law.evaluation_group,
        # P0-11: Explicitly separate structural identification from operational ATE feasibility!
        "structurally_identified": bool(law.structurally_identified),
        "identification_status": law.identification_status,
        "identifiable": bool(law.structurally_identified),
        "ate_feasible": bool(law.ate_feasible),
        "operational_release_recommended": bool(law.ate_feasible),
        "overlap_severity": overlap_severity,
        "ate_infeasibility_kind": law.ate_infeasibility_kind,
        "cate_feasible": bool(law.cate_feasible),
        "cate_is_null_or_underpowered": bool(law.cate_is_null_or_underpowered),
        "cate_regime": cate_regime,
        "structural_positivity_violation": law.ate_infeasibility_kind == "multiwindow_positivity_wall",
        "structural_followup_violation": law.ate_infeasibility_kind == "rmst_followup_wall",
        "sharp_stratified_ate_bound": ref.sharp_stratified_bounds,
        "unstratified_manski_ate_bound": ref.unstratified_manski_bounds,
        "schedule_sharp_stratified_ate_bound": ref.schedule_sharp_bounds,
        "unseen_capture_query_mask": unseen_q_mask if law.has_unseen_capture_shift else None,
        "unsupported_query_mask": unsupported_q_mask,
        "unsupported_q_mask": unsupported_q_mask,
        "true_prop_ctx": prop_ctx,
        "true_y0_ctx": mu0_ctx,
        "true_y1_ctx": mu1_ctx,
        "true_ite_ctx": cate_ctx,
        "true_cate_sd_ref": ref.cate_sd,
        "z_robinson_1d_ref": ref.z,
        "naive_bias_pop": ref.naive_bias,
        "reference_mc_n": ref.reference_mc_n,
        "reference_ate_mc_se": ref.reference_ate_mc_se,
    }
    if concept_ctx is not None and concept_q is not None:
        meta["concept_labels_ctx"] = concept_ctx
        meta["concept_labels_q"] = concept_q

    tier = "adv_r9_dev" if law.split == "dev" else "adv_r9_sealed"
    truth = OracleTruth(
        study_id=identifier,
        tier=tier,
        regime=law.evaluation_group,
        outcome_type=law.outcome_type,
        modality=law.modality,
        n_ctx=law.n_ctx,
        n_q=law.n_q,
        mu0_q=mu0_q,
        mu1_q=mu1_q,
        cate_q=cate_q,
        prop_q=prop_q,
        sigma0_sq_q=v0_q,
        sigma1_sq_q=v1_q,
        ate_pop=ref.ate,
        ate_query=float(np.mean(cate_q)),
        eif_var_pop=ref.eif_variance,
        eif_se_n=math.sqrt(ref.eif_variance / law.n_ctx) if math.isfinite(ref.eif_variance) else math.inf,
        kappa_ess=ref.kappa,
        ess_n=law.n_ctx * ref.kappa,
        outcome_scale=ref.randomized_sd,
        horizon=horizon,
        censor_rate_ctx=lost,
        is_null_cate=is_constant_cate,
        is_exact_zero_effect=exact_null,
        active_manual_cols=law.active_manual_cols,
        metadata=meta,
    )
    return study, truth


# ---------------------------------------------------------------------------
# Cryptographic Manifests (Dev & Sealed Strictly Separate)
# ---------------------------------------------------------------------------


def _sha(value: Any) -> str:
    wire = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(wire.encode("utf-8")).hexdigest()


def _law_commit_sha(law: R9Law) -> str:
    if not _is_mc_reference_family(law.family_id):
        t = _census_population(law)
        arrays = [t.x, t.mass, t.prop]
        for arm in (t.a0, t.a1):
            arrays.extend((arm.mu, arm.variance))
            if arm.hazard is not None and arm.follow is not None:
                arrays.extend((arm.hazard, arm.follow))
        return _sha([(a.shape, [format(float(v), ".12g") for v in a.flat]) for a in arrays])
    ref = _reference(law)
    return _sha(
        {
            "law_id": law.law_id,
            "active_manual_cols": law.active_manual_cols,
            "ate": format(ref.ate, ".10g"),
            "cate_sd": format(ref.cate_sd, ".10g"),
            "scale": format(ref.randomized_sd, ".10g"),
            "kappa": format(ref.kappa, ".10g"),
            "eif_var": format(ref.eif_variance, ".10g") if math.isfinite(ref.eif_variance) else "inf",
            "reference_mc_n": ref.reference_mc_n,
        }
    )


def _compute_manifest(split: SplitType) -> dict[str, Any]:
    laws = _DEV_LAWS if split == "dev" else _SEALED_LAWS
    lex_ctx = R9_DEV_CTX_LEXICON if split == "dev" else R9_SEALED_CTX_LEXICON
    lex_q = R9_DEV_Q_LEXICON if split == "dev" else R9_SEALED_Q_LEXICON
    num_t = R9_DEV_NUMERIC_TEMPLATES if split == "dev" else R9_SEALED_NUMERIC_TEMPLATES
    manifest = {
        "version": "round9-adversarial-healthcare-v7-m1g",
        "tier": "adv_r9_dev" if split == "dev" else "adv_r9_sealed",
        "split": split,
        "draws": _DEV_DRAWS if split == "dev" else _SEALED_DRAWS,
        "laws": [
            {
                **asdict(law),
                "active_manual_cols": law.active_manual_cols,
                "population_sha256": _law_commit_sha(law),
            }
            for law in laws
        ],
        "generator": {
            "engine": "BLAKE2b-128/PCG64 per-row query-independent streams",
            "root": _root_for(split),
            "survival": _SURV_CFG[split],
            "wide": _WIDE_CFG[split],
            "small_manual": _SMALL_MANUAL_CFG[split],
            "student_df": _STUDENT_DF_DEV if split == "dev" else _STUDENT_DF_SEALED,
            "reference_mc_n": _N_REF_MC,
            "vocabulary_sha256": _sha(
                (
                    lex_ctx,
                    lex_q,
                    num_t,
                    _NUMERIC_DISTRACTORS[split],
                    _CLINICAL_CHANNELS[split],
                    _ENCOUNTER_SETTINGS[split],
                    _ROUTINE_CODES[split],
                )
            ),
        },
    }
    return {**manifest, "manifest_sha256": _sha(manifest)}


def compute_r9_dev_manifest() -> dict[str, Any]:
    return _compute_manifest("dev")


def compute_r9_sealed_eval_manifest() -> dict[str, Any]:
    return _compute_manifest("sealed_eval")
