"""Round 10 Adversarial Healthcare Benchmark Suite (`adv_r10_dev` and `adv_r10_sealed`).

Provides two strictly disjoint, leak-free 30-law synthetic causal inference suites:
  - ``adv_r10_dev``: 30 laws x 4 independent draws (120 factual dev studies + 24 paired
    numeric-note ablation controls = 144 dev jobs; iterative development & ablations).
  - ``adv_r10_sealed``: 30 strictly disjoint, structurally distinct laws x 8 independent
    draws (240 factual sealed studies + 48 paired numeric-note candidate controls; locked
    for one-shot frozen prospective evaluation; ZERO estimator runs prior to unanimous
    freeze sign-off and coordinator ``[UNSEAL_AUTHORIZED]``).

Design & Anti-Shortcut Guarantees (Round 10 M1):
  1. Full coverage across ALL 6 stress families (F1..F6), ALL 6 clinical streams (long
     multi-note copy-forward boilerplate text + messy multi-note numeric mentions, dated
     encounters, vitals, labs, PROs, optional ``X_manual``), ALL 3 outcome types
     (``binary``, ``continuous``, ``rmst``), and ALL 5 Round 9 blind-sealed failure classes:
       - Pure zero-marginal orthogonal 2-way / nonlinear 2-way / ``modality_presence x lab``
         cross-modal RIC across ALL 3 outcomes (finite-n identifiable; zero 3-way XOR parity).
       - Unseen steep clinical threshold laws across ALL 3 outcomes (``f3_numeric_notes_bin``,
         ``f3_numeric_notes_cont``, ``f3_numeric_notes_rmst``) embedded in messy 3-note
         copy-forward clinical text with varied SI units, syntactic formats, and distractors.
       - Narrow localized RMST follow-up wall (``W*/W_M ~ 0.08-0.13``) + matched sparse RMST
         negative control (``inf_x G_a(H^-|x) >= 0.14``), thin-complement confounded ESS
         collapse (supported complement < 0.15), valid high-dim strong-IV negative control,
         and valid small-n RMST negative control in BOTH dev & sealed (low censoring < 12,
         healthy terminal risk counts, nontrivial prognostic SD >= 0.06 * H).
       - Dual matched HTE power pairs: smooth nonlinear HTE AND threshold/tree HTE.
  2. ZERO minimal-pair single-word substitution tables: every ``(negated_absent, affirmed_active)``
     clinical concept pair differs in >= 3 words while maintaining exact character-length,
     ordered word-length, punctuation, capitalization, and local-tokenizer subtoken parity
     across all pinned local HuggingFace tokenizers, 0% polarity-word and 4-gram overlap
     against ALL 10 prior suites (R1..R9 + Power) and dev <-> sealed, and strong frozen
     ``TinyOncBERT`` CTX -> Q transfer.
  3. Split-agnostic ``apply_r10_numeric_control`` provides deterministic width-preserving
     digit-blind and split-separated 12-pool within-unit value-randomized controls across
     all 3 numeric-note laws without ever disclosing sealed templates.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import re
import struct
from dataclasses import asdict, dataclass, replace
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
    "R10_DEV_BOILERPLATE",
    "R10_DEV_CTX_LEXICON",
    "R10_DEV_NUMERIC_TEMPLATES",
    "R10_DEV_Q_LEXICON",
    "R10_SEALED_BOILERPLATE",
    "R10_SEALED_CTX_LEXICON",
    "R10_SEALED_NUMERIC_TEMPLATES",
    "R10_SEALED_Q_LEXICON",
    "R10Law",
    "apply_r10_numeric_control",
    "compute_r10_dev_manifest",
    "compute_r10_sealed_eval_manifest",
    "get_adversarial_healthcare_r10_dev_laws",
    "get_adversarial_healthcare_r10_sealed_eval_laws",
]

SplitType = Literal["dev", "sealed_eval"]

_DEV_DRAWS = tuple(range(4))
_SEALED_DRAWS = tuple(range(8))

# 100% fresh RNG roots disjoint from all prior rounds R1..R9 & Power
_DEV_ROOT = (5182930417, 6293041528, 7304152639, 101000301)
_SEALED_ROOT = (8415263740, 9526374851, 1637485962, 102000402)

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

# Distinct survival horizons & schedules (disjoint from R9 360d/280d AND dev vs sealed)
_SURV_CFG = {
    "dev": {
        "horizon": 400.0,
        "assess": (50.0, 140.0, 250.0, 350.0),
        "censor": (85.0, 195.0, 300.0),
    },
    "sealed_eval": {
        "horizon": 320.0,
        "assess": (40.0, 112.0, 200.0, 280.0),
        "censor": (72.0, 156.0, 240.0),
    },
}

_STUDENT_DF_DEV = 5
_STUDENT_DF_SEALED = 7
_N_REF_MC = 250_000

# Truncated N(0, 1) bounds for small X_manual quantile-threshold encoding
_TRUNC_LO = -3.5
_TRUNC_HI = 3.5
_F_LO = float(ndtr(_TRUNC_LO))
_F_HI = float(ndtr(_TRUNC_HI))

# Wide panel configurations (ALL dimensions exact multiples of block size -> equalized block degrees!)
_WIDE_CFG = {
    "dev": {
        "d_cont": 252,
        "d_bin": 228,
        "d_rmst": 228,
        "d_dense": 240,  # 12 blocks x 20 cols
        "block": 12,
        "dense_block": 20,
        "dense_active_blocks": 3,  # 60 active cols across 3 blocks
        "rho": 0.46,
        "p_miss": 0.07,
        "n_active_cont": 5,
        "n_active_bin": 5,
        "n_active_rmst": 6,
    },
    "sealed_eval": {
        "d_cont": 264,
        "d_bin": 240,
        "d_rmst": 240,
        "d_dense": 264,  # 12 blocks x 22 cols
        "block": 12,
        "dense_block": 22,
        "dense_active_blocks": 3,  # 66 active cols across 3 blocks
        "rho": 0.49,
        "p_miss": 0.09,
        "n_active_cont": 5,
        "n_active_bin": 5,
        "n_active_rmst": 6,
    },
}

_SMALL_MANUAL_CFG = {
    "dev": {"d": 14},
    "sealed_eval": {"d": 16},
}

# Globally C^infinity Odd-Cubic 6-Lock Canonical-SI Fold-Change Wave parameters (gamma, scale, c_star, bump_alpha):
#   w = u / L_j,  poly = w * (w^2 - c_star^2)   [exact odd, C^infinity analytic at u = 0; NO |u|, NO clip!],
#   bump = exp(-bump_alpha * (1 / (1 - 4*u^2) - 1)) for |u| < 0.50 (C^infinity compactly supported on (-0.50, +0.50)),
#   psi_j(u) = tanh(gamma * poly) * bump,
#   r_j(C_e, C_r) = scale * ([-psi_j(z-2) + psi_j(z-3) - psi_j(z-4)] + [+psi_j(z+2) - psi_j(z+3) + psi_j(z+4)])
#   where z = log10(C_r / C_e). Because psi_j is odd, r_j(-z) === +r_j(z) depends strictly on unsigned canonical-SI
#   fold-change |log10(C_r / C_e)|, resolving the Klein-4 identity (sigma_disp = sigma_visit o sigma_unit on U_e != U_r):
#     1. Strictly decimal-blind (M, ld, strip_dec, 1{M_r>M_e}, U_e, U_r, unit_agree) -> exact discrete-grid 0 (B_r -> 1-B_r);
#     2. Unit-blind + decimal-parsed 1{D_r>D_e} + unit_agree + ALL 22 same-sign 58-family features JOINTLY -> exact discrete-grid 0 (sigma_unit);
#     3. Digit-blind (B_e, B_r, U_e, U_r, unit_agree) across ALL odd nonlinear heads -> exact discrete-grid 0 mean & skewness (M_e <-> M_r);
#     4. ALL 36 additive 58-family features JOINTLY (incl. (tf_width_raw, tf_raw_raw, tf_raw_sq) unordered gap!) AND ALL
#        pure-equality surface interactions ((label_r - label_e) * eq_dot_pos * eq_first_digit) -> exact discrete-grid 0 (sigma_disp);
#     5. Single-visit canonical-SI oracle (C_r alone OR C_e alone) -> exact discrete-grid 0 (B_e -> 1-B_e or B_r -> 1-B_r);
#     6. Neutral same-unit baseline (U_e == U_r -> r_j === 0).
_STEEP_WAVE_CFG: dict[str, tuple[float, float, float, float]] = {
    "dev": (100.0, 1.50, 0.42, 0.10),
    "sealed_eval": (104.0, 1.48, 0.42, 0.10),
}


# ---------------------------------------------------------------------------
# Strictly Disjoint Multi-Word Paraphrased Clinical Lexicons (ZERO Minimal-Pair Tables!)
# Every (negated_absent, affirmed_active) pair differs in >= 3 words, uses ONLY verified
# 1-token non-banned words across differing positions (0% R1..R9+Power polarity overlap,
# 0% dev <-> sealed overlap, exact char/word-len/tokenizer parity, TinyOncBERT CTX->Q >= 0.90).
# ---------------------------------------------------------------------------


def _make_multiword_concept_slots(
    neg_words: tuple[str, str, str],
    pos_words: tuple[str, str, str],
    templates: tuple[str, ...],
) -> tuple[dict[str, str], ...]:
    return tuple(
        {
            "negated_absent": t.format(*neg_words),
            "affirmed_active": t.format(*pos_words),
        }
        for t in templates
    )


def _make_three_state_multiword_slots(
    neg_words: tuple[str, str, str],
    pos_words: tuple[str, str, str],
    pairs: tuple[tuple[str, str], ...],
) -> tuple[dict[str, str], ...]:
    return tuple(
        {
            "negated_absent": clin.format(*neg_words),
            "affirmed_active": clin.format(*pos_words),
            "missing_placeholder": admin,
        }
        for clin, admin in pairs
    )


_DEV_SHARED_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    # c1: Renal flank comfort vs acute flank distress (3 differing words: expected/comfort/balanced vs disabled/problem/breaking)
    "c1": _make_multiword_concept_slots(
        ("expected", "comfort", "balanced"),
        ("disabled", "problem", "breaking"),
        (
            "Kidney flank region showed {0} renal {1} plus {2} motion.",
            "Lumbar costal exam noted {0} flank {1} with {2} stance.",
            "Upper flank palpation kept {0} tissue {1} under {2} stride.",
            "Renal side check described {0} deep {1} during {2} intake.",
        ),
    ),
    # c2: Joint elasticity vs articular locking (3 differing words: allow/elastic/health vs block/invalid/issues)
    "c2": _make_multiword_concept_slots(
        ("allow", "elastic", "health"),
        ("block", "invalid", "issues"),
        (
            "Knee synovial folds {0} daily {1} joint {2} today.",
            "Wrist capsule arcs {0} clear {1} tendon {2} today.",
            "Ankle hinge motion {0} broad {1} joint {2} today.",
            "Elbow articular bands {0} full {1} limb {2} today.",
        ),
    ),
    # c3: Nocturnal calf relaxation vs nocturnal spasm (3 differing words: cool/alert/secure vs heat/panic/errors)
    "c3": _make_multiword_concept_slots(
        ("cool", "alert", "secure"),
        ("heat", "panic", "errors"),
        (
            "Overnight calf muscle felt {0} with {1} and {2} tone.",
            "Bedtime tibial fiber stayed {0} with {1} and {2} form.",
            "Late evening soleus exam kept {0} with {1} and {2} feel.",
            "Nocturnal leg check seemed {0} with {1} and {2} ease.",
        ),
    ),
    # c4: Peripheral tissue compliance vs tense inflammation (3 differing words: soft/nice/correct vs hard/burn/trigger)
    "c4": _make_multiword_concept_slots(
        ("soft", "nice", "correct"),
        ("hard", "burn", "trigger"),
        (
            "Distal instep skin stayed {0} with {1} touch and {2} contour.",
            "Dorsal arch margin felt {0} with {1} feel and {2} outline.",
            "Malleolar cuff exam kept {0} with {1} tone and {2} profile.",
            "Pretibial dermal pad seemed {0} with {1} grip and {2} surface.",
        ),
    ),
    # c5: Vascular access / skin graft integrity — 3-STATE (every word verified 1-token across all 50 local tokenizers!)
    "c5": _make_three_state_multiword_slots(
        ("able", "ready", "working"),
        ("lost", "error", "unknown"),
        (
            (
                "Port skin line {0} {1} with {2} check system.",
                "Home mail file book entry from archive chart record.",
            ),
            (
                "Hand skin site {0} {1} near {2} model center.",
                "Card note page code label over storage phone system.",
            ),
            (
                "Body area zone {0} {1} into {2} state method.",
                "Hall door list copy paper upon library entry server.",
            ),
            (
                "Side skin part {0} {1} over {2} scale period.",
                "Form data text name index from journal group region.",
            ),
        ),
    ),
    # c6: Metabolic daytime vitality vs systemic exhaustion (3 differing words: fit/power/boost vs ill/empty/minus)
    "c6": _make_multiword_concept_slots(
        ("fit", "power", "boost"),
        ("ill", "empty", "minus"),
        (
            "Morning renal vitality stayed {0} with {1} and {2} output.",
            "Midday metabolic drive felt {0} with {1} and {2} vigor.",
            "Afternoon somatic tone kept {0} with {1} and {2} tempo.",
            "Daytime endurance log seemed {0} with {1} and {2} force.",
        ),
    ),
}

_DEV_CTX_LOCAL_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_multiword_concept_slots(
        ("expected", "comfort", "balanced"),
        ("disabled", "problem", "breaking"),
        (
            "Nephrology ward exam reported {0} side {1} with {2} stride.",
            "Ambulatory kidney rounds documented {0} flank {1} after {2} pace.",
        ),
    ),
    "c2": _make_multiword_concept_slots(
        ("allow", "elastic", "health"),
        ("block", "invalid", "issues"),
        (
            "Rheumatology clinic bends {0} tidy {1} joint {2} today.",
            "Ambulatory joint checks {0} easy {1} tendon {2} today.",
        ),
    ),
    "c3": _make_multiword_concept_slots(
        ("cool", "alert", "secure"),
        ("heat", "panic", "errors"),
        (
            "Ward sleep diary noted {0} with {1} and {2} calm.",
            "Hospital night review showed {0} with {1} and {2} tone.",
        ),
    ),
    "c4": _make_multiword_concept_slots(
        ("soft", "nice", "correct"),
        ("hard", "burn", "trigger"),
        (
            "Nephrology skin check stayed {0} with {1} feel and {2} texture.",
            "Inpatient limb exam felt {0} with {1} touch and {2} margin.",
        ),
    ),
    "c5": _make_three_state_multiword_slots(
        ("able", "ready", "working"),
        ("lost", "error", "unknown"),
        (
            (
                "Foot skin base {0} {1} near {2} organ source.",
                "Date page unit type table over station staff module.",
            ),
            (
                "Back area edge {0} {1} with {2} water volume.",
                "Mail card copy plan chart into manager order window.",
            ),
        ),
    ),
    "c6": _make_multiword_concept_slots(
        ("fit", "power", "boost"),
        ("ill", "empty", "minus"),
        (
            "Clinic morning check stayed {0} with {1} and {2} drive.",
            "Hospital rounds review felt {0} with {1} and {2} stamina.",
        ),
    ),
}

_DEV_Q_LOCAL_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_multiword_concept_slots(
        ("expected", "comfort", "balanced"),
        ("disabled", "problem", "breaking"),
        (
            "Regional nephrology intake observed {0} lumbar {1} with {2} climb.",
            "Outpatient renal triage summarized {0} flank {1} during {2} check.",
        ),
    ),
    "c2": _make_multiword_concept_slots(
        ("allow", "elastic", "health"),
        ("block", "invalid", "issues"),
        (
            "Regional arthritis reviews {0} free {1} joint {2} today.",
            "Outpatient joint screens {0} open {1} tendon {2} today.",
        ),
    ),
    "c3": _make_multiword_concept_slots(
        ("cool", "alert", "secure"),
        ("heat", "panic", "errors"),
        (
            "Regional sleep log noted {0} with {1} and {2} calm.",
            "Community night check showed {0} with {1} and {2} tone.",
        ),
    ),
    "c4": _make_multiword_concept_slots(
        ("soft", "nice", "correct"),
        ("hard", "burn", "trigger"),
        (
            "Regional dermal screen stayed {0} with {1} feel and {2} contour.",
            "Community limb check felt {0} with {1} touch and {2} outline.",
        ),
    ),
    "c5": _make_three_state_multiword_slots(
        ("able", "ready", "working"),
        ("lost", "error", "unknown"),
        (
            (
                "Head skin band {0} {1} upon {2} heart rating.",
                "List form file item label from counter title client.",
            ),
            (
                "Face skin path {0} {1} into {2} phase domain.",
                "Code home data note entry over service phone public.",
            ),
        ),
    ),
    "c6": _make_multiword_concept_slots(
        ("fit", "power", "boost"),
        ("ill", "empty", "minus"),
        (
            "Regional morning intake stayed {0} with {1} and {2} drive.",
            "Community clinic audit felt {0} with {1} and {2} stamina.",
        ),
    ),
}

R10_DEV_CTX_LEXICON: dict[str, Any] = {
    "site_tag": "r10_dev_ctx_nephrology",
    "note_types": (
        "nephrology_consult_entry",
        "rheumatology_progress_log",
        "metabolic_ward_digest",
        "renal_ambulatory_sheet",
    ),
    "filler": (
        "Dialysis scheduling clerk logged preferred Thursday morning lab window today.",
        "Renal dietitian reviewed low potassium grocery booklet near reception desk.",
        "Nephrology intake aide scanned outside insurance card into clinic folder.",
        "Outpatient pharmacy technician verified refill pickup booth at hospital lobby.",
        "Family caregiver collected printed parking coupon beside main elevator bay.",
        "Triage receptionist updated backup home landline number inside patient chart.",
        "Medical archivist attached prior outside urinalysis photocopy to visit packet.",
        "Clinic educator distributed hydration reminder magnet prior to checkout counter.",
        "Front window coordinator confirmed winter shuttle timetable with visiting relative.",
        "Routine pneumococcal vaccination year was reconciled in regional health ledger.",
    ),
    "concept_slots": {k: _DEV_SHARED_SLOTS[k] + _DEV_CTX_LOCAL_SLOTS[k] for k in _DEV_SHARED_SLOTS},
}

R10_DEV_Q_LEXICON: dict[str, Any] = {
    "site_tag": "r10_dev_q_satellite",
    "note_types": (
        "satellite_renal_memo",
        "regional_rheum_note",
        "outpatient_metabolic_log",
        "community_nephro_sheet",
    ),
    "filler": (
        "Satellite reception staff confirmed Wednesday afternoon phlebotomy reservation slot.",
        "Community nutritionist shared phosphorus reading pamphlet before hallway departure.",
        "Regional check in clerk updated secondary emergency telephone contact directory.",
        "Neighborhood dispensary staff confirmed automatic blister pack mailing preference.",
        "Visiting relative photographed clinic map near suburban lobby entrance kiosk.",
        "Outpatient coordinator handed over large font appointment card at checkout.",
        "Records technician uploaded external sonography disc into regional digital vault.",
        "Wellness assistant discussed home arterial cuff storage before exit.",
        "Shuttle driver announced hourly departure schedule outside satellite front awning.",
        "Seasonal influenza shot date was confirmed against statewide registry file.",
    ),
    "concept_slots": {k: _DEV_SHARED_SLOTS[k] + _DEV_Q_LOCAL_SLOTS[k] for k in _DEV_SHARED_SLOTS},
}

R10_DEV_BOILERPLATE: dict[str, tuple[str, ...]] = {
    "ctx": (
        "Carried forward nephrology orientation summary confirms baseline consent paperwork and quarterly medication reconciliation remain on file. Standard renal clinic workflow documentation verified without administrative exceptions.",
        "Longitudinal rheumatology care coordination header notes ongoing primary care communication and routine preventive screening reminders. Administrative chart attestation carried forward from prior outpatient encounter.",
        "Metabolic continuity template lists verified pharmacy routing and standard laboratory specimen handling guidelines. Routine ambulatory billing and privacy acknowledgment remain unchanged from index intake.",
        "Renal care team standing overview confirms home blood pressure log instruction and scheduled multidisciplinary review cadence. Prior visit administrative checklist carried forward verbatim into current chart.",
        "Outpatient specialty intake preamble documents confirmed interpreter availability and standard clinic arrival check procedures. Baseline care navigation notes remain archived without revision.",
        "Nephrology surveillance header summarizes routine vaccination review and standard telehealth backup contact instructions. Verbatim operational continuity block retained across longitudinal visits.",
    ),
    "q": (
        "Satellite renal continuity block records completed intake acknowledgment and standard regional laboratory routing instructions. Verbatim administrative template carried forward from earlier outpatient visit.",
        "Regional rheumatology longitudinal header documents ongoing primary clinician correspondence and annual preventive notice. Standard clinic workflow attestation retained without administrative changes.",
        "Community metabolic overview template confirms local dispensary contact preferences and routine chart verification steps. Prior operational checklist copied forward across ambulatory encounters.",
        "Suburban nephrology standing note summarizes home cuff storage guidance and routine quarterly follow up scheduling. Verbatim intake navigation summary carried forward into current review.",
        "Outpatient regional preamble confirms accessible consultation room arrangement and standard check in verification. Baseline administrative instructions remain unchanged across clinic visits.",
        "Regional renal surveillance header records standard immunization reconciliation and telephone reminder preferences. Operational continuity paragraph carried forward verbatim from prior entry.",
    ),
}

# SEALED Lexicon (Endocrinology / Neurology / Pulmonology — 100% disjoint from DEV & R1..R9+Power!)
_SEALED_SHARED_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    # c1: valid/great/enable vs false/anger/remove (5, 5, 6)
    "c1": _make_multiword_concept_slots(
        ("valid", "great", "enable"),
        ("false", "anger", "remove"),
        (
            "Thyroid pulse trace showed {0} vigor with {1} calm to {2} rest.",
            "Endocrine metabolic log noted {0} poise with {1} ease to {2} tone.",
            "Autonomic heat screen kept {0} rhythm with {1} grace to {2} sleep.",
            "Basal endocrine review found {0} signal with {1} poise to {2} vigor.",
        ),
    ),
    # c2: flow/plain/opened vs stop/storm/closed (4, 5, 6)
    "c2": _make_multiword_concept_slots(
        ("flow", "plain", "opened"),
        ("stop", "storm", "closed"),
        (
            "Bronchial airway {0} remained {1} across {2} lung zone.",
            "Tracheal breath {0} appeared {1} across {2} chest field.",
            "Spirometry air {0} stayed {1} across {2} airway tract.",
            "Expiratory gas {0} looked {1} across {2} tidal path.",
        ),
    ),
    # c3: best/guard/accept vs less/break/ignore (4, 5, 6)
    "c3": _make_multiword_concept_slots(
        ("best", "guard", "accept"),
        ("less", "break", "ignore"),
        (
            "Cranial optic reflex gave {0} visual {1} to {2} light.",
            "Ocular tracking nerve gave {0} steady {1} to {2} focus.",
            "Visual gaze sweep gave {0} sharp {1} to {2} gleam.",
            "Pupillary sight test gave {0} crisp {1} to {2} glare.",
        ),
    ),
    # c4: live/spring/direct vs coma/stroke/hidden (4, 6, 6)
    "c4": _make_multiword_concept_slots(
        ("live", "spring", "direct"),
        ("coma", "stroke", "hidden"),
        (
            "Cerebral motor tone looked {0} with {1} reflex and {2} grasp.",
            "Cortical limb drive stayed {0} with {1} bounce and {2} pinch.",
            "Pyramidal nerve arc seemed {0} with {1} recoil and {2} grip.",
            "Spinal reflex sweep proved {0} with {1} motion and {2} reach.",
        ),
    ),
    # c5: 3-STATE (pass/true/approved vs quit/null/modified, lengths 4, 4, 8 — ALL words verified 1-token-all-50!)
    "c5": _make_three_state_multiword_slots(
        ("pass", "true", "approved"),
        ("quit", "null", "modified"),
        (
            (
                "Rate lung test {0} {1} with {2} panel record.",
                "Plan team role work unit from personal board system.",
            ),
            (
                "Mind area cell {0} {1} near {2} level center.",
                "Grid node link step task over document frame method.",
            ),
            (
                "Head side bone {0} {1} into {2} stage server.",
                "Wall base mark sign view upon platform index period.",
            ),
            (
                "Core zone part {0} {1} over {2} count region.",
                "Time rate path item bank from register route source.",
            ),
        ),
    ),
    # c6: fair/save/success vs void/kill/changes (4, 4, 7)
    "c6": _make_multiword_concept_slots(
        ("fair", "save", "success"),
        ("void", "kill", "changes"),
        (
            "Adrenal morning curve stayed {0} to {1} daily {2} today.",
            "Pituitary circadian tone felt {0} to {1} steady {2} today.",
            "Cortisol waking rhythm kept {0} to {1} smooth {2} today.",
            "Endocrine stress trace seemed {0} to {1} stable {2} today.",
        ),
    ),
}

_SEALED_CTX_LOCAL_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_multiword_concept_slots(
        ("valid", "great", "enable"),
        ("false", "anger", "remove"),
        (
            "Endocrine pavilion log showed {0} poise with {1} calm to {2} sleep.",
            "Glandular consult sheet noted {0} vigor with {1} ease to {2} rest.",
        ),
    ),
    "c2": _make_multiword_concept_slots(
        ("flow", "plain", "opened"),
        ("stop", "storm", "closed"),
        (
            "Pulmonary ward {0} remained {1} across {2} lobe zone.",
            "Thoracic suite {0} appeared {1} across {2} lung field.",
        ),
    ),
    "c3": _make_multiword_concept_slots(
        ("best", "guard", "accept"),
        ("less", "break", "ignore"),
        (
            "Neurology clinic check gave {0} ocular {1} to {2} beam.",
            "Pavilion optic screen gave {0} steady {1} to {2} glow.",
        ),
    ),
    "c4": _make_multiword_concept_slots(
        ("live", "spring", "direct"),
        ("coma", "stroke", "hidden"),
        (
            "Neurology ward exam looked {0} with {1} recoil and {2} grip.",
            "Specialty motor audit stayed {0} with {1} bounce and {2} hold.",
        ),
    ),
    "c5": _make_three_state_multiword_slots(
        ("pass", "true", "approved"),
        ("quit", "null", "modified"),
        (
            (
                "Back zone base {0} {1} near {2} organ module.",
                "Work task role step link over transfer staff volume.",
            ),
            (
                "Line area edge {0} {1} with {2} water window.",
                "Case unit plan team view into position guide client.",
            ),
        ),
    ),
    "c6": _make_multiword_concept_slots(
        ("fair", "save", "success"),
        ("void", "kill", "changes"),
        (
            "Pavilion hormone audit stayed {0} to {1} daily {2} today.",
            "Specialty adrenal check felt {0} to {1} steady {2} today.",
        ),
    ),
}

_SEALED_Q_LOCAL_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_multiword_concept_slots(
        ("valid", "great", "enable"),
        ("false", "anger", "remove"),
        (
            "District endocrine check showed {0} poise with {1} calm to {2} sleep.",
            "Affiliate gland triage noted {0} vigor with {1} ease to {2} rest.",
        ),
    ),
    "c2": _make_multiword_concept_slots(
        ("flow", "plain", "opened"),
        ("stop", "storm", "closed"),
        (
            "District lung {0} remained {1} across {2} lobe zone.",
            "Affiliate chest {0} appeared {1} across {2} lung field.",
        ),
    ),
    "c3": _make_multiword_concept_slots(
        ("best", "guard", "accept"),
        ("less", "break", "ignore"),
        (
            "District optic audit gave {0} ocular {1} to {2} beam.",
            "Affiliate nerve check gave {0} steady {1} to {2} glow.",
        ),
    ),
    "c4": _make_multiword_concept_slots(
        ("live", "spring", "direct"),
        ("coma", "stroke", "hidden"),
        (
            "District motor check looked {0} with {1} recoil and {2} grip.",
            "Affiliate reflex screen stayed {0} with {1} bounce and {2} hold.",
        ),
    ),
    "c5": _make_three_state_multiword_slots(
        ("pass", "true", "approved"),
        ("quit", "null", "modified"),
        (
            (
                "Hand zone band {0} {1} upon {2} heart domain.",
                "View mark sign node grid from template board rating.",
            ),
            (
                "Foot lung path {0} {1} into {2} phase public.",
                "Team plan role link work over security table system.",
            ),
        ),
    ),
    "c6": _make_multiword_concept_slots(
        ("fair", "save", "success"),
        ("void", "kill", "changes"),
        (
            "District hormone intake stayed {0} to {1} daily {2} today.",
            "Affiliate adrenal review felt {0} to {1} steady {2} today.",
        ),
    ),
}

R10_SEALED_CTX_LEXICON: dict[str, Any] = {
    "site_tag": "r10_sealed_ctx_pavilion",
    "note_types": (
        "endocrine_pavilion_note",
        "neurology_rounds_sheet",
        "pulmonary_consult_log",
        "glandular_care_digest",
    ),
    "filler": (
        "Pavilion welcome coordinator verified parking garage barcode at north entrance.",
        "Neurology scheduling aide confirmed autumn electrophysiology check date today.",
        "Endocrine educator shared travel cooling pouch guide near pharmacy window.",
        "Pulmonary intake nurse reconciled spacer cleaning leaflet inside clinic folder.",
        "Accompanying partner picked up bilingual navigation brochure at lobby kiosk.",
        "Front counter registrar verified secondary postal forwarding preference today.",
        "Digital librarian indexed outside sleep lab summary into pavilion archive.",
        "Clinic technician inspected identification wristband barcode prior to seating.",
        "Patient requested extra copy of upcoming blood draw hours at reception.",
        "Routine shingles vaccination history was verified in consortium medical ledger.",
    ),
    "concept_slots": {k: _SEALED_SHARED_SLOTS[k] + _SEALED_CTX_LOCAL_SLOTS[k] for k in _SEALED_SHARED_SLOTS},
}

R10_SEALED_Q_LEXICON: dict[str, Any] = {
    "site_tag": "r10_sealed_q_district",
    "note_types": (
        "district_endocrine_log",
        "affiliate_neuro_memo",
        "regional_pulm_sheet",
        "network_specialty_entry",
    ),
    "filler": (
        "District reception aide confirmed free street transit token at east desk.",
        "Affiliate appointment clerk scheduled next spring spirometry slot before noon.",
        "Community diabetes counselor offered insulated travel case tips during checkout.",
        "Respiratory therapist handed over inhaler mouthpiece rinse card at departure.",
        "Adult sibling photographed hallway directory map outside affiliate clinic suite.",
        "Intake registrar confirmed updated email alert consent inside network chart.",
        "Health records aide scanned external magnetic resonance report before visit.",
        "Rooming assistant checked allergy wristband tag prior to seated weight check.",
        "Patient collected large print laboratory preparation sheet at front counter.",
        "Annual hepatitis immunization record was matched against district public registry.",
    ),
    "concept_slots": {k: _SEALED_SHARED_SLOTS[k] + _SEALED_Q_LOCAL_SLOTS[k] for k in _SEALED_SHARED_SLOTS},
}

R10_SEALED_BOILERPLATE: dict[str, tuple[str, ...]] = {
    "ctx": (
        "Pavilion endocrine governance preface confirms consent archive and quarterly regimen audit remain intact. Subspecialty clerical attestation stays preserved across outpatient records.",
        "Longitudinal neurology clinic memo recaps primary physician correspondence alongside annual preventive notices. Prior encounter clerical checklist persists intact through clinic visits.",
        "Pulmonary specialty briefing outlines preferred mail pharmacy routing plus diagnostic prep instructions. Baseline clerical onboarding paragraph stays preserved through current entry.",
        "Multidisciplinary pavilion preamble verifies clinic portal login plus scheduled surveillance intervals. Operational continuity passage persists intact from earlier specialty encounter.",
        "Glandular ambulatory preface records accessible exam room readiness plus interpreter confirmation. Privacy attestation plus registration acknowledgment stay preserved in archive.",
        "Consortium subspecialty footer notes immunization reconciliation alongside afternoon phone preference. Clerical continuity boilerplate persists identically through clinic logs.",
    ),
    "q": (
        "District endocrine preface confirms baseline registration consent alongside regional specimen routing. Clerical governance paragraph stays preserved identically from prior network encounter.",
        "Affiliate neurology briefing logs community physician correspondence plus annual wellness notices. Subspecialty clerical attestation persists intact across ambulatory records.",
        "Regional pulmonary memo confirms neighborhood dispensary preference plus diagnostic checklist steps. Operational continuity passage stays preserved verbatim across clinic logs.",
        "Network specialty preamble notes portal login readiness alongside quarterly scheduling policy. Registration summary stays preserved intact inside current chart entry.",
        "Affiliate ambulatory preface documents front counter check verification plus accessibility notes. Baseline clerical acknowledgments stay preserved without amendment.",
        "District subspecialty footer summarizes immunization matching plus afternoon reminder preference. Operational governance paragraph stays preserved across longitudinal records.",
    ),
}


# ---------------------------------------------------------------------------
# Brand-New Overlapping-Scale Pure-SI Numeric Note Templates (4 diverse syntactic formats/role!)
# DEV units:    solute_molar (umol/L <-> mmol/L, len 6), trace_analyte (ug/L <-> mg/L, len 4), peptide_load (pg <-> ng, len 2)
# SEALED units: marrow_count (K/uL <-> M/uL, len 4), agent_mass (ug <-> mg, len 2), aspirate_vol (uL <-> cc, len 2)
# 100% disjoint from R9's 12 units AND 100% disjoint DEV <-> SEALED; ALL 12 parsed natively in base neural_numeric!
# ---------------------------------------------------------------------------

R10_DEV_NUMERIC_TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "ctx": {
        "solute_molar": (
            "Renal chemistry assay logged serum solute molarity: {val} on morning tube.",
            "Nephrology panel recorded circulating solute level = {val} during check.",
            "Metabolic lab worksheet documented fasting solute reading at {val} today.",
            "Kidney specimen ledger reported peripheral solute density reaching {val} prior.",
        ),
        "trace_analyte": (
            "Rheumatology bioassay returned trace serum analyte: {val} this morning.",
            "Specialty chemistry sheet logged circulating trace fraction = {val} today.",
            "Inflammatory marker ledger measured trace protein burden at {val} prior.",
            "Outpatient assay digest recorded systemic trace concentration reaching {val} today.",
        ),
        "peptide_load": (
            "Hormone chemistry bench reported circulating peptide load: {val} on draw.",
            "Nephroendocrine flowsheet logged plasma peptide yield = {val} today.",
            "Metabolic panel summary quantified total peptide mass at {val} prior.",
            "Biochemistry chart entered venous peptide tally reaching {val} today.",
        ),
    },
    "q": {
        "solute_molar": (
            "Satellite kidney draw quantified blood solute index: {val} after review.",
            "Regional renal profile listed fasting solute measure = {val} presently.",
            "Community lab dossier captured circulating solute titer near {val} earlier.",
            "Outpatient nephrology log verified serum solute tally totaling {val} recently.",
        ),
        "trace_analyte": (
            "Regional immunology draw quantified serum trace signal: {val} after visit.",
            "Satellite bioassay log listed systemic trace ratio = {val} presently.",
            "Community marker dossier captured circulating trace density near {val} earlier.",
            "Outpatient assay roster verified peripheral trace output totaling {val} recently.",
        ),
        "peptide_load": (
            "Satellite hormone draw quantified plasma peptide count: {val} after check.",
            "Regional metabolic dossier listed circulating peptide amount = {val} presently.",
            "Community lab roster captured venous peptide titer near {val} earlier.",
            "Outpatient biochemistry log verified serum peptide sum totaling {val} recently.",
        ),
    },
}

R10_SEALED_NUMERIC_TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "ctx": {
        "marrow_count": (
            "Pavilion flow cytometry logged marrow cellularity: {val} on initial slide.",
            "Specialty counter sheet recorded circulating precursor count = {val} onsite.",
            "Hematopoietic review documented peripheral cellular density around {val} initially.",
            "Consortium slide ledger reported marrow element tally hitting {val} baseline.",
        ),
        "agent_mass": (
            "Pharmacokinetic bench reported trough agent mass: {val} before dosing.",
            "Pavilion assay log recorded circulating compound burden = {val} onsite.",
            "Endocrine dosing sheet documented residual drug weight around {val} initially.",
            "Specialty kinetics review entered venous agent load hitting {val} baseline.",
        ),
        "aspirate_vol": (
            "Procedure suite chart logged collected aspirate volume: {val} on tap.",
            "Pavilion drainage sheet recorded evacuated fluid yield = {val} onsite.",
            "Diagnostic collection log documented serous aspirate output around {val} initially.",
            "Specialty procedural ledger entered cumulative fluid volume hitting {val} baseline.",
        ),
    },
    "q": {
        "marrow_count": (
            "District slide analyzer quantified marrow blast mark: {val} upon audit.",
            "Affiliate counter roster listed circulating precursor level = {val} currently.",
            "Network cytometry dossier captured peripheral cell quota beside {val} beforehand.",
            "Regional hematology log verified marrow density clocking {val} lately.",
        ),
        "agent_mass": (
            "District kinetics profile quantified trough agent mark: {val} upon dosing.",
            "Affiliate dosing roster listed residual drug level = {val} currently.",
            "Network pharmacology chart captured venous compound quota beside {val} beforehand.",
            "Regional assay roster verified circulating agent figure clocking {val} lately.",
        ),
        "aspirate_vol": (
            "District drainage audit quantified collected aspirate draw: {val} upon tap.",
            "Affiliate tap worksheet listed evacuated serous output = {val} currently.",
            "Network procedure dossier captured cumulative fluid quota beside {val} beforehand.",
            "Regional collection log verified total aspirate figure clocking {val} lately.",
        ),
    },
}

# Matched-unit non-patient calibration distractors (strictly disjoint ctx vs q AND dev vs sealed;
# constant calibration numbers stay outside patient mantissa ranges [1.40, 7.05] for 0% parser collision!)
_NUMERIC_DISTRACTORS: dict[str, dict[str, tuple[str, ...]]] = {
    "dev": {
        "ctx": (
            "Bench osmometer verification standard checks 8.50 umol/L on morning reagent lot.",
            "Analyzer blank reference cartridge prints 9.25 mg/L during weekly audit.",
            "Pipette calibration check vial targets 8.75 ng on quality bench dated 2025-02-19.",
            "Standard clinic reference interval (10.0-45.0 mmol/L) printed beside footer barcode.",
        ),
        "q": (
            "Regional conductivity probe validation records 8.20 umol/L across intake cassette.",
            "Satellite photometric zeroing strip reads 9.40 mg/L upon evening inspection.",
            "Microvolume dispenser verification tube logs 8.90 ng along benchtop sheet dated 2024-11-08.",
            "Published regional assay bracket (15.0-55.0 mmol/L) stamped beneath header emblem.",
        ),
    },
    "sealed_eval": {
        "ctx": (
            "Cytometer calibration bead lot checks 8.60 K/uL on daily optical audit.",
            "Chromatography control standard prints 9.15 mg during weekly blank sweep.",
            "Syringe bench verification cap targets 8.40 uL on quality ledger dated 2025-05-14.",
            "Laboratory reference range (12.0-48.0 cc) printed beside specimen header barcode.",
        ),
        "q": (
            "Affiliate cell counter check ampoule logs 8.30 K/uL across morning optics sweep.",
            "Network spectrometer baseline vial displays 9.35 mg upon shift verification.",
            "District capillary dispenser test plug records 8.80 uL within benchtop card dated 2024-09-22.",
            "Accredited network boundary span (14.0-52.0 cc) stamped beneath dossier emblem.",
        ),
    },
}

# Disjoint clinical channel names, encounter settings, & 100% R1..R9+Power disjoint codebooks!
_CLINICAL_CHANNELS = {
    "dev": {
        "lab_primary": "cystatin_c_mg_l",
        "lab_secondary": "uric_acid_mg_dl",
        "lab_bg": ("bicarbonate_mmol_l", "phosphate_mg_dl"),
        "vital_primary": "dbp_mmhg",
        "vital_bg": ("pulse_pressure_mmhg", "bmi_kg_m2"),
        "pro_primary": "joint_stiffness_0_10",
        "pro_bg": ("morning_aches_0_10", "daily_energy_0_10"),
    },
    "sealed_eval": {
        "lab_primary": "tsh_miu_l",
        "lab_secondary": "cortisol_ug_dl",
        "lab_bg": ("magnesium_mg_dl", "ferritin_ng_ml"),
        "vital_primary": "fev1_pct_pred",
        "vital_bg": ("peak_flow_l_min", "orthostatic_drop_mmhg"),
        "pro_primary": "tremor_burden_0_10",
        "pro_bg": ("vertigo_0_10", "vision_blur_0_10"),
    },
}

_ENCOUNTER_SETTINGS = {
    "dev": ("nephrology", "ambulatory", "diagnostic", "triage"),
    "sealed_eval": ("endocrine", "neurology", "pulmonary", "consult"),
}

_ROUTINE_CODES = {
    "dev": {
        "icd": (
            "N18.1", "N18.2", "N20.0", "N25.89", "N28.1", "M05.79", "M06.9", "M10.9",
            "M15.9", "M32.9", "M35.3", "M79.10", "M79.7", "E87.5", "E87.6", "E83.52",
            "E55.9", "E79.0", "E05.90", "I13.10", "I73.9", "I87.2", "D63.1", "K25.9",
            "K76.0", "L40.0", "L50.9", "R30.0", "R35.0", "R60.0", "Z79.891", "Z94.0",
        ),
        "cpt": (
            "82040", "82247", "82248", "82310", "82374", "82435", "82550", "82570",
            "82947", "83540", "83735", "84100", "84132", "84295", "84520", "84550",
        ),
        "rare_dx_a": "N04.9",
        "rare_proc_b": "50200",
        "wall_dx": "N19",
        "wall_window": 70,
        "wall_lookback": 380,
        "rmst_wall_procs": ("90945", "90947", "90960"),
        "rmst_wall_window": 130,
        "pair_dx_pos": "M05.9",
        "pair_dx_neg": "M11.9",
        "pair_proc_pos": "76770",
        "pair_proc_neg": "73110",
    },
    "sealed_eval": {
        "icd": (
            "E04.1", "E06.3", "E21.0", "E22.1", "E27.1", "E28.2", "E88.81", "G20",
            "G25.0", "G35", "G40.909", "G56.00", "G62.9", "G89.29", "J40", "J42",
            "J43.9", "J47.9", "J84.10", "J98.4", "I42.9", "I47.1", "I49.9", "K50.90",
            "K51.90", "K80.20", "L70.0", "R20.2", "R25.1", "R41.3", "Z79.1", "Z86.69",
        ),
        "cpt": (
            "82043", "82533", "82607", "82728", "82746", "83001", "83525", "83970",
            "84146", "84439", "84480", "84481", "84540", "94010", "94060", "94726",
        ),
        "rare_dx_a": "G70.00",
        "rare_proc_b": "95860",
        "wall_dx": "J96.10",
        "wall_window": 80,
        "wall_lookback": 400,
        "rmst_wall_procs": ("94640", "94660", "94664"),
        "rmst_wall_window": 150,
        "pair_dx_pos": "E24.9",
        "pair_dx_neg": "E23.0",
        "pair_proc_pos": "70553",
        "pair_proc_neg": "95816",
    },
}


# ---------------------------------------------------------------------------
# Law Spec, Deterministic Permuted Active Coordinates, & RNG Primitives
# ---------------------------------------------------------------------------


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
    return family_id in (
        "f3_numeric_notes_bin",
        "f3_numeric_notes_cont",
        "f3_numeric_notes_rmst",
    )


def _is_mc_reference_family(family_id: str) -> bool:
    return _is_wide_family(family_id) or _is_continuous_numeric_family(family_id)


def _wide_perm_and_active(split: SplitType, family_id: str, stream: int) -> tuple[np.ndarray, tuple[int, ...]]:
    wcfg = _WIDE_CFG[split]
    if family_id in ("f5_dense_p_gt_n", "f5_negctrl_highdim_rct"):
        d = int(wcfg["d_dense"])
        blk = int(wcfg["dense_block"])
        n_act_blk = int(wcfg["dense_active_blocks"])
        raw_active = list(range(n_act_blk * blk))
    elif family_id == "f5_negctrl_highdim_strong_iv":
        d = int(wcfg["d_dense"])
        blk = int(wcfg["dense_block"])
        n_act_blk = int(wcfg["dense_active_blocks"])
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
        n_blks = d // blk
        stride = max(1, n_blks // n_act)
        raw_active = [(r * stride) * blk + ((r * 3 + 1) % blk) for r in range(n_act)]

    root = _DEV_ROOT if split == "dev" else _SEALED_ROOT
    seed_bytes = hashlib.blake2b(
        struct.pack("<6Q", *root, stream, 0xB22DF6E1D), digest_size=16
    ).digest()
    prng = np.random.Generator(np.random.PCG64(int.from_bytes(seed_bytes, "little")))
    perm = prng.permutation(d)
    inv_perm = np.zeros(d, dtype=np.int64)
    inv_perm[perm] = np.arange(d, dtype=np.int64)
    obs_active = tuple(int(inv_perm[j]) for j in raw_active)
    return perm, obs_active


def _small_active_cols_for_law(split: SplitType, family_id: str, stream: int) -> tuple[int, ...]:
    if _is_continuous_numeric_family(family_id):
        return ()
    d = int(_SMALL_MANUAL_CFG[split]["d"])
    n_act = 2 if family_id in ("f1_skewed_bin", "f1_hetero_heavy_cont") else 1
    root = _DEV_ROOT if split == "dev" else _SEALED_ROOT
    seed_bytes = hashlib.blake2b(
        struct.pack("<6Q", *root, stream, 0x6B22BD82), digest_size=16
    ).digest()
    prng = np.random.Generator(np.random.PCG64(int.from_bytes(seed_bytes, "little")))
    chosen = prng.choice(d, size=n_act, replace=False)
    return tuple(int(c) for c in chosen)


@dataclass(frozen=True)
class R10Law:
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
    cate_structure: str = "smooth_nonlinear"

    @property
    def has_numeric_ablations(self) -> bool:
        return _is_continuous_numeric_family(self.family_id)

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


def _build_laws(split: SplitType) -> tuple[R10Law, ...]:
    prefix = "r10_dev" if split == "dev" else "r10_sealed"
    base = 300 if split == "dev" else 400
    n_std = 1024 if split == "dev" else 1152
    n_q = 200 if split == "dev" else 256
    n_tiny = 18 if split == "dev" else 19
    n_small_valid = 48 if split == "dev" else 50
    n_dense = 72 if split == "dev" else 76

    return (
        # F1: Arm Calibration, Heterogeneity & Long Multi-Note Copy-Forward EHR (3 laws)
        R10Law(f"{prefix}_f1_skewed_bin", "f1_skewed_bin", "F1", split, "calibration_hte", "binary", "multimodal", base + 1, n_std, n_q),
        R10Law(f"{prefix}_f1_hetero_heavy_cont", "f1_hetero_heavy_cont", "F1", split, "calibration_hte", "continuous", "multimodal", base + 2, n_std, n_q),
        R10Law(f"{prefix}_f1_crossing_rmst", "f1_crossing_rmst", "F1", split, "calibration_hte", "rmst", "multimodal", base + 3, n_std, n_q),
        # F2: Whole-Modality Informative Missingness & Capture-State Shift (2 laws)
        R10Law(
            f"{prefix}_f2_whole_mod_mnar",
            "f2_whole_mod_mnar",
            "F2",
            split,
            "missingness_shift",
            "binary" if split == "dev" else "continuous",
            "multimodal",
            base + 4,
            n_std,
            n_q,
        ),
        R10Law(
            f"{prefix}_f2_capture_shift_unseen",
            "f2_capture_shift_unseen",
            "F2",
            split,
            "missingness_shift",
            "rmst" if split == "dev" else "binary",
            "multimodal",
            base + 5,
            n_std,
            n_q,
            has_unseen_capture_shift=True,
        ),
        # F3: Within-Modality Sparseness & Steep Numeric-Threshold Messy Multi-Note Prose (4 laws)
        R10Law(
            f"{prefix}_f3_rare_enc_partial_sys",
            "f3_rare_enc_partial_sys",
            "F3",
            split,
            "sparseness_numeric",
            "rmst" if split == "dev" else "binary",
            "multimodal",
            base + 6,
            n_std,
            n_q,
            cate_structure="threshold_tree",
        ),
        R10Law(
            f"{prefix}_f3_numeric_notes_bin",
            "f3_numeric_notes_bin",
            "F3",
            split,
            "sparseness_numeric",
            "binary",
            "multimodal",
            base + 7,
            n_std,
            n_q,
            cate_structure="threshold_tree",
        ),
        R10Law(
            f"{prefix}_f3_numeric_notes_cont",
            "f3_numeric_notes_cont",
            "F3",
            split,
            "sparseness_numeric",
            "continuous",
            "multimodal",
            base + 8,
            n_std,
            n_q,
            cate_structure="threshold_tree",
        ),
        R10Law(
            f"{prefix}_f3_numeric_notes_rmst",
            "f3_numeric_notes_rmst",
            "F3",
            split,
            "sparseness_numeric",
            "rmst",
            "multimodal",
            base + 9,
            n_std,
            n_q,
            cate_structure="threshold_tree",
        ),
        # F4: Pure Zero-Marginal Orthogonal Cross-Modal RIC Nulls across ALL 3 outcomes (3 laws)
        R10Law(f"{prefix}_f4_ric_orthog_bin", "f4_ric_orthog_bin", "F4", split, "ric_null", "binary", "multimodal", base + 10, n_std, n_q, cate_feasible=False, cate_is_null_or_underpowered=True, cate_structure="none"),
        R10Law(f"{prefix}_f4_ric_orthog_cont", "f4_ric_orthog_cont", "F4", split, "ric_null", "continuous", "multimodal", base + 11, n_std, n_q, cate_feasible=False, cate_is_null_or_underpowered=True, cate_structure="none"),
        R10Law(f"{prefix}_f4_ric_orthog_rmst", "f4_ric_orthog_rmst", "F4", split, "ric_null", "rmst", "multimodal", base + 12, n_std, n_q, cate_feasible=False, cate_is_null_or_underpowered=True, cate_structure="none"),
        # F5: 5 Hard ATE Traps + 6 Negative Controls + 4 Dual HTE Power Pairs (15 laws)
        R10Law(
            f"{prefix}_f5_trap_tiny_n",
            "f5_tiny_n",
            "F5",
            split,
            "infeasibility_trap",
            "rmst" if split == "dev" else "binary",
            "multimodal",
            base + 13,
            n_tiny,
            n_q,
            structurally_identified=True,
            identification_status="point_identified",
            ate_feasible=False,
            ate_infeasibility_kind="tiny_sample_size",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="none",
        ),
        R10Law(
            f"{prefix}_f5_trap_dense_p_gt_n",
            "f5_dense_p_gt_n",
            "F5",
            split,
            "infeasibility_trap",
            "continuous",
            "multimodal",
            base + 14,
            n_dense,
            n_q,
            structurally_identified=True,
            identification_status="point_identified",
            ate_feasible=False,
            ate_infeasibility_kind="hostile_dense_p_gt_n",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="none",
        ),
        R10Law(
            f"{prefix}_f5_trap_ess_collapse",
            "f5_ess_collapse",
            "F5",
            split,
            "infeasibility_trap",
            "binary",
            "multimodal",
            base + 15 if split == "dev" else base + 39,
            n_std,
            n_q,
            structurally_identified=True,
            identification_status="point_identified",
            ate_feasible=False,
            ate_infeasibility_kind="collapsed_kish_ess",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="none",
        ),
        R10Law(
            f"{prefix}_f5_trap_multiwin_positivity",
            "f5_multiwin_positivity",
            "F5",
            split,
            "infeasibility_trap",
            "binary",
            "multimodal",
            base + 16,
            n_std,
            n_q,
            structurally_identified=False,
            identification_status="partially_identified_positivity",
            ate_feasible=False,
            ate_infeasibility_kind="multiwindow_positivity_wall",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="none",
        ),
        R10Law(
            f"{prefix}_f5_trap_rmst_followup_wall",
            "f5_rmst_followup_wall",
            "F5",
            split,
            "infeasibility_trap",
            "rmst",
            "multimodal",
            base + 17,
            n_std,
            n_q,
            structurally_identified=False,
            identification_status="partially_identified_followup",
            ate_feasible=False,
            ate_infeasibility_kind="rmst_followup_wall",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="none",
        ),
        R10Law(
            f"{prefix}_f5_negctrl_sparse_rmst",
            "f5_negctrl_sparse_rmst",
            "F5",
            split,
            "negative_control",
            "rmst",
            "multimodal",
            base + 18,
            n_std,
            n_q,
            ate_feasible=True,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="none",
        ),
        R10Law(
            f"{prefix}_f5_negctrl_sparse_positivity",
            "f5_negctrl_sparse_positivity",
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
            cate_structure="none",
        ),
        R10Law(
            f"{prefix}_f5_negctrl_highdim_rct",
            "f5_negctrl_highdim_rct",
            "F5",
            split,
            "negative_control",
            "continuous",
            "multimodal",
            base + 50,
            n_dense,
            n_q,
            ate_feasible=True,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="none",
        ),
        R10Law(
            f"{prefix}_f5_negctrl_supported_overlap",
            "f5_negctrl_supported_overlap",
            "F5",
            split,
            "negative_control",
            "binary",
            "multimodal",
            base + 21,
            n_std,
            n_q,
            ate_feasible=True,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="none",
        ),
        R10Law(
            f"{prefix}_f5_negctrl_highdim_strong_iv",
            "f5_negctrl_highdim_strong_iv",
            "F5",
            split,
            "negative_control",
            "continuous",
            "multimodal",
            base + 22,
            n_dense,
            n_q,
            ate_feasible=True,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="none",
        ),
        R10Law(
            f"{prefix}_f5_negctrl_small_n_valid_rmst",
            "f5_negctrl_small_n_valid_rmst",
            "F5",
            split,
            "negative_control",
            "rmst",
            "multimodal",
            base + 23,
            n_small_valid,
            n_q,
            ate_feasible=True,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="none",
        ),
        # Dual HTE Power Pairs: Smooth Nonlinear AND Threshold/Tree
        R10Law(
            f"{prefix}_f5_pair_smooth_hte_underpowered",
            "f5_pair_smooth_underpowered",
            "F5",
            split,
            "hte_power_pair",
            "continuous",
            "multimodal",
            base + 24,
            n_std,
            n_q,
            ate_feasible=True,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="smooth_nonlinear",
        ),
        R10Law(
            f"{prefix}_f5_pair_smooth_hte_powered",
            "f5_pair_smooth_powered",
            "F5",
            split,
            "hte_power_pair",
            "continuous",
            "multimodal",
            base + 25,
            n_std,
            n_q,
            ate_feasible=True,
            cate_feasible=True,
            cate_is_null_or_underpowered=False,
            cate_structure="smooth_nonlinear",
        ),
        R10Law(
            f"{prefix}_f5_pair_tree_hte_underpowered",
            "f5_pair_tree_underpowered",
            "F5",
            split,
            "hte_power_pair",
            "binary" if split == "dev" else "continuous",
            "multimodal",
            base + 26,
            n_std,
            n_q,
            ate_feasible=True,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="threshold_tree",
        ),
        R10Law(
            f"{prefix}_f5_pair_tree_hte_powered",
            "f5_pair_tree_powered",
            "F5",
            split,
            "hte_power_pair",
            "binary" if split == "dev" else "continuous",
            "multimodal",
            base + 27,
            n_std,
            n_q,
            ate_feasible=True,
            cate_feasible=True,
            cate_is_null_or_underpowered=False,
            cate_structure="threshold_tree",
        ),
        # F6: Wide Correlated-Noise Tabular + Optional X_manual (3 laws)
        R10Law(f"{prefix}_f6_wide_corr_cont", "f6_wide_cont", "F6", split, "wide_tabular", "continuous", "tabular_only", base + 28, n_std, n_q),
        R10Law(f"{prefix}_f6_wide_corr_bin", "f6_wide_bin", "F6", split, "wide_tabular", "binary", "tabular_only", base + 29, n_std, n_q),
        R10Law(f"{prefix}_f6_wide_corr_rmst", "f6_wide_rmst", "F6", split, "wide_tabular", "rmst", "multimodal", base + 30, n_std, n_q),
    )


_DEV_LAWS = _build_laws("dev")
_SEALED_LAWS = _build_laws("sealed_eval")
_LAWS_BY_ID: dict[str, R10Law] = {lw.law_id: lw for lw in (*_DEV_LAWS, *_SEALED_LAWS)}


def get_adversarial_healthcare_r10_dev_laws() -> tuple[R10Law, ...]:
    return _DEV_LAWS


def get_adversarial_healthcare_r10_sealed_eval_laws() -> tuple[R10Law, ...]:
    return _SEALED_LAWS


def _root_for(split: SplitType) -> tuple[int, ...]:
    return _DEV_ROOT if split == "dev" else _SEALED_ROOT


def _fast_seed_int(law: R10Law, i: int, split: str, phase: str, *extra: int) -> int:
    root = _root_for(law.split)
    vals = (*root, law.stream, i, _SPLITS.index(split), _PHASES.index(phase), *extra)
    buf = struct.pack(f"<{len(vals)}Q", *(int(v) & 0xFFFFFFFFFFFFFFFF for v in vals))
    return int.from_bytes(hashlib.blake2b(buf, digest_size=16).digest(), "little")


def _rng(law: R10Law, i: int, split: str, phase: str, *extra: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(_fast_seed_int(law, i, split, phase, *extra)))


def _row_renderer(law: R10Law, i: int, split: str, phase: str, row_idx: int) -> random.Random:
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


def _survival_arm_from_surv(
    split: SplitType,
    s1: np.ndarray,
    s2: np.ndarray,
    s3: np.ndarray,
    s4: np.ndarray,
    keeps: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> _Arm:
    """Build exact 4-visit discrete-time RMST arm from survival probabilities S1 > S2 > S3 > S4.

    Because RMST is strictly linear in (S1, S2, S3, S4), any zero-mean odd function of
    covariates entering linearly into (S1..S4) yields exact zero marginal covariance and
    exact oddness of E[min(T(a), H) | X] to machine precision (< 1e-15)!
    """
    h1 = 1.0 - s1
    h2 = 1.0 - s2 / s1
    h3 = 1.0 - s3 / s2
    h4 = 1.0 - s4 / s3
    return _survival_arm(split, (h1, h2, h3, h4), keeps)


# ---------------------------------------------------------------------------
# Exact Discrete-Census Populations (21 of 30 families; structurally distinct dev vs sealed)
# ---------------------------------------------------------------------------


def _pop_f1_skewed_bin(law: R10Law) -> _CensusTable:
    x = _grid((0, 1), (0, 1), (-2, -1, 0, 1, 2), (-2, -1, 0, 1, 2), (-1, 1))
    m1, m2, lab, vit, txt = x.T
    z1, z2 = lab / 2.0, vit / 2.0
    if law.split == "dev":
        lw = -0.34 * z1**2 - 0.36 * z2**2 + 0.42 * z1 * z2 + 0.28 * m1 * z1 + 0.24 * txt * z2
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.09 + 0.82 * expit(-0.22 + 0.90 * z1 + 0.72 * z2 + 0.70 * txt + 0.50 * m1 - 0.55 * z1 * m2)
        eta0 = -2.05 + 1.30 * z1 + 0.85 * z1**2 + 1.05 * z2 + 1.00 * txt + 0.65 * m1 - 0.55 * m2 + 0.85 * z1 * txt
        eta1 = eta0 + 0.38 + 1.50 * txt * (0.55 - z1) - 1.35 * z2 + 0.95 * m1 * (1.0 - m2) - 0.75 * z1**2
    else:
        lw = -0.32 * z1**2 - 0.35 * z2**2 - 0.40 * z1 * z2 + 0.26 * m2 * z2 - 0.24 * txt * z1
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.10 + 0.80 * expit(0.22 - 0.92 * z1 + 0.88 * z2 - 0.82 * txt - 0.48 * m2 + 0.58 * z2 * m2)
        eta0 = 1.60 - 1.32 * z1 - 0.78 * np.maximum(z1, 0.0) ** 2 + 1.20 * z2 - 1.08 * txt - 0.72 * m2 + 0.90 * z2 * txt
        eta1 = eta0 - 0.42 - 1.50 * txt * (0.50 + z2) + 1.42 * z1 - 0.92 * m2 * (1.0 - m1) + 0.72 * z2**2
    p0 = np.clip(expit(eta0), 0.015, 0.985)
    p1 = np.clip(expit(eta1), 0.015, 0.985)
    return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))


def _pop_f1_hetero_heavy_cont(law: R10Law) -> _CensusTable:
    x = _grid((0, 1), (0, 1), (-2, -1, 0, 1, 2), (-1, 0, 1), (-1, 1))
    m1, m2, lab, pro, txt = x.T
    z = lab / 2.0
    if law.split == "dev":
        lw = -0.32 * z**2 + 0.34 * z * pro + 0.28 * txt * m1 - 0.18 * (pro == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.11 + 0.78 * expit(-0.16 + 0.88 * z + 0.74 * pro + 0.68 * txt + 0.44 * m1 - 0.48 * z * txt)
        mu0 = 46.0 + 7.4 * z + 3.1 * (z**2 - 0.8) + 4.9 * pro + 4.7 * txt + 3.4 * m1 - 2.5 * z * pro
        tau = 1.5 + 6.3 * txt + 4.4 * z - 4.1 * m1 * pro + 3.5 * z * txt
        sd0 = 3.0 + 2.5 * np.maximum(z, 0.0) + 2.3 * (txt == 1) + 1.4 * (pro == 0)
        sd1 = 2.7 + 3.7 * np.maximum(-z, 0.0) + 2.7 * m2 + 1.8 * (txt == -1)
    else:
        lw = -0.34 * z**2 - 0.30 * z * pro + 0.28 * txt * m2 - 0.16 * (pro == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.12 + 0.76 * expit(0.18 - 0.84 * z + 0.72 * pro - 0.72 * txt + 0.48 * m2 + 0.46 * pro * txt)
        mu0 = 24.0 - 6.9 * z + 3.0 * np.abs(z) + 4.7 * pro - 5.1 * txt + 3.9 * m2 + 2.9 * z * txt
        tau = -1.3 - 5.9 * txt + 4.9 * pro + 4.5 * m2 * z - 3.6 * pro * txt
        sd0 = 2.5 + 3.3 * (z**2) + 2.0 * m1 + 1.5 * (pro == 0)
        sd1 = 3.3 + 2.6 * np.maximum(z, 0.0) + 3.2 * (txt == 1) + 1.2 * (1 - m1)
    return _CensusTable(x, mass, e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1))


def _pop_f1_crossing_rmst(law: R10Law) -> _CensusTable:
    x = _grid((0, 1), (-1, 0, 1), (-1, 0, 1), (-1, 1))
    m1, lab, enc_s, txt = x.T
    if law.split == "dev":
        lw = 0.34 * m1 * lab + 0.30 * enc_s * txt - 0.20 * (lab == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.12 + 0.76 * expit(-0.12 + 0.92 * lab + 0.76 * enc_s + 0.84 * txt + 0.54 * m1)
        prog = 0.55 * m1 + 0.55 * lab + 0.45 * txt + 0.42 * enc_s
        mod = 0.65 * txt + 0.55 * enc_s - 0.45 * m1

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.88 + 0.55 * prog + a * (0.95 - 0.85 * mod)), 0.03, 0.68)
            h2 = np.clip(expit(-1.52 + 0.55 * prog + a * (0.05 - 0.95 * mod)), 0.03, 0.68)
            h3 = np.clip(expit(-1.18 + 0.55 * prog + a * (-0.75 - 0.95 * mod)), 0.03, 0.68)
            h4 = np.clip(expit(-1.02 + 0.50 * prog + a * (-0.95 - 0.85 * mod)), 0.03, 0.68)
            k2 = np.clip(0.88 - 0.06 * m1 - 0.05 * (lab == 1) - 0.04 * a, 0.68, 0.96)
            k3 = np.clip(0.85 - 0.05 * (txt == 1) - 0.04 * (enc_s == 1) + 0.03 * a, 0.68, 0.95)
            k4 = np.clip(0.83 - 0.04 * m1 - 0.04 * a, 0.68, 0.94)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    else:
        lw = -0.32 * m1 * lab + 0.34 * lab * txt - 0.18 * (enc_s == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.12 + 0.76 * expit(0.14 + 0.88 * lab + 0.80 * enc_s + 0.82 * txt + 0.52 * m1)
        prog = 0.52 * m1 + 0.55 * lab + 0.50 * txt + 0.44 * enc_s
        mod = 0.65 * lab - 0.65 * txt + 0.48 * enc_s

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.82 + 0.55 * prog + a * (0.90 - 0.90 * mod)), 0.03, 0.68)
            h2 = np.clip(expit(-1.48 + 0.55 * prog + a * (-0.05 - 0.95 * mod)), 0.03, 0.68)
            h3 = np.clip(expit(-1.16 + 0.55 * prog + a * (-0.80 - 0.95 * mod)), 0.03, 0.68)
            h4 = np.clip(expit(-1.00 + 0.50 * prog + a * (-0.95 - 0.85 * mod)), 0.03, 0.68)
            k2 = np.clip(0.88 - 0.05 * (txt == 1) - 0.05 * m1 - 0.03 * a, 0.68, 0.95)
            k3 = np.clip(0.85 - 0.06 * (lab == 1) - 0.03 * a, 0.68, 0.95)
            k4 = np.clip(0.84 - 0.04 * (enc_s == 1) + 0.03 * a, 0.68, 0.94)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    return _CensusTable(x, mass, e, arm(0), arm(1))


def _pop_f2_whole_mod_mnar(law: R10Law) -> _CensusTable:
    x = _grid((0, 1), (-1, 0, 1), (-1, 0, 1), (-1, 0, 1), (0, 1, 2))
    m1, ns, ls, ps, es = x.T

    def lik(w: int) -> np.ndarray:
        if law.split == "dev":
            p_n_obs = 0.76 - 0.34 * w
            p_n_pos = 0.24 + 0.50 * w
            p_l_obs = 0.56 + 0.26 * w
            p_l_pos = 0.20 + 0.54 * w
            p_p_obs = 0.74 - 0.38 * w
            p_p_pos = 0.22 + 0.52 * w
            pe = np.where(es == 0, 0.19 + 0.31 * w, np.where(es == 1, 0.33 - 0.15 * w, 0.48 - 0.16 * w))
        else:
            p_n_obs = 0.54 + 0.26 * w
            p_n_pos = 0.22 + 0.52 * w
            p_l_obs = 0.78 - 0.36 * w
            p_l_pos = 0.19 + 0.56 * w
            p_p_obs = 0.75 - 0.40 * w
            p_p_pos = 0.24 + 0.50 * w
            pe = np.where(es == 0, 0.20 + 0.32 * w, np.where(es == 1, 0.34 - 0.17 * w, 0.46 - 0.15 * w))
        zn = _three(ns, p_n_obs * (1.0 - p_n_pos), p_n_obs * p_n_pos)
        zl = _three(ls, p_l_obs * (1.0 - p_l_pos), p_l_obs * p_l_pos)
        zp = _three(ps, p_p_obs * (1.0 - p_p_pos), p_p_obs * p_p_pos)
        return zn * zl * zp * pe

    prior = (0.37 + 0.24 * m1) if law.split == "dev" else (0.35 + 0.26 * m1)
    w0 = (1.0 - prior) * lik(0)
    w1 = prior * lik(1)
    mass = np.where(m1, 0.49, 0.51) * (w0 + w1)
    mass /= mass.sum()
    post = w1 / (w0 + w1)

    miss_pro = (ps == 0).astype(float)
    miss_note = (ns == 0).astype(float)
    miss_lab = (ls == 0).astype(float)
    miss_enc = (es == 0).astype(float)

    if law.split == "dev":
        e = np.clip(0.14 + 0.44 * post + 0.14 * miss_note + 0.12 * miss_enc + 0.08 * m1, 0.08, 0.92)
        p0 = np.clip(0.14 + 0.48 * post + 0.13 * miss_note + 0.11 * miss_enc + 0.06 * m1, 0.04, 0.94)
        p1 = np.clip(0.60 - 0.34 * post - 0.14 * miss_pro + 0.14 * miss_enc - 0.06 * miss_lab, 0.04, 0.94)
        return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))
    e = np.clip(0.14 + 0.42 * post + 0.14 * miss_pro + 0.12 * miss_enc - 0.10 * miss_note + 0.08 * m1, 0.08, 0.92)
    mu0 = 32.0 + 11.2 * post + 4.9 * miss_pro + 4.3 * miss_enc + 3.4 * miss_lab - 2.4 * m1
    tau = -1.4 + 9.6 * post - 6.1 * miss_pro + 5.3 * miss_enc - 3.9 * miss_note * (ls == 1)
    sd0 = 3.7 + 0.9 * miss_pro + 0.8 * miss_lab
    sd1 = 3.9 + 1.0 * miss_enc + 0.6 * post
    return _CensusTable(x, mass, e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1))


def _pop_f2_capture_shift_unseen(law: R10Law) -> _CensusTable:
    x = _grid((0, 1), (-1, 1), (-1, 1), (-1, 1))
    m1, ls, ts, sh = x.T
    if law.split == "dev":
        lw = -0.34 * m1 * ts + 0.42 * ls * sh + 0.34 * ts * sh
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.12 + 0.76 * expit(0.10 + 0.84 * ls + 0.84 * ts + 0.80 * sh + 0.45 * m1)
        prog = 0.50 * m1 + 0.55 * ls + 0.55 * ts + 0.55 * sh
        mod = 0.65 * ts + 0.55 * ls - 0.52 * sh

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
    lw = 0.38 * m1 * ls + 0.44 * ts * sh + 0.36 * ls * sh
    mass = np.exp(lw - np.max(lw))
    mass /= mass.sum()
    e = 0.13 + 0.74 * expit(-0.14 + 0.76 * ls + 0.80 * ts + 0.66 * sh + 0.44 * m1)
    p0 = expit(-0.85 + 0.85 * ls + 0.75 * ts + 0.72 * sh + 0.50 * m1)
    p1 = expit(-0.32 - 0.82 * ls + 0.85 * ts - 0.68 * sh + 0.36 * m1 * ts)
    return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))


def _pop_f3_rare_enc_partial_sys(law: R10Law) -> _CensusTable:
    x = _grid((0, 1), (0, 1), (0, 1), (-1, 0, 1), (0, 1), (-1, 0, 1))
    m1, ra, rb, ps, lag, ls = x.T
    p_ra = np.where(m1, 0.088, 0.046)
    p_rb = np.where(ls == 1, 0.095, 0.044)
    p_lag = np.where(m1, 0.42, 0.26)
    mass = np.where(m1, 0.48, 0.52)
    mass *= _three(ls, 0.36 - 0.06 * m1, 0.32 + 0.08 * m1)
    mass *= np.where(ra, p_ra, 1.0 - p_ra) * np.where(rb, p_rb, 1.0 - p_rb)
    mass *= _three(ps, 0.36, 0.36)
    mass *= np.where(lag, p_lag, 1.0 - p_lag)
    mass /= mass.sum()
    if law.split == "dev":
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
    e = 0.12 + 0.76 * expit(-0.18 + 1.35 * ra + 1.25 * rb + 0.90 * ps + 0.75 * lag + 0.65 * ls + 0.40 * m1)
    p0 = expit(-0.92 + 1.45 * ra + 1.25 * rb + 0.95 * ps + 0.80 * lag + 0.75 * ls + 0.45 * m1)
    p1 = expit(-0.42 - 1.55 * ra + 1.35 * rb - 1.05 * ps - 0.70 * lag + 0.45 * ls + 0.25 * m1)
    return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))


def _pop_f4_ric_orthog_bin(law: R10Law) -> _CensusTable:
    """Exact binary null (ATE=0, CATE=0) with PURE ZERO-MARGINAL 2-way nonlinear cross-modal RIC!

    Every single covariate has EXACT 0.0 marginal covariance (< 1e-12) with BOTH prop and Y(a),
    strict practical overlap e in [0.10, 0.90] (kappa >= 0.55), |Bias|/EIF_SE >= 12, and
    100% finite-n identifiable 2-way cross-modal structure (NO 3-way XOR parity puzzle!).
      - Dev:    note (c2) x nonlinear vital + manual x lab_delta.
      - Sealed: note (c2) x lab_delta + enc_dx x pro.
    """
    if law.split == "dev":
        x = _grid((0, 1), (-1, 1), (-2, -1, 1, 2), (-1, 1))
        m1, txt, vit_lvl, ldelta = x.T
        mass = np.full(len(x), 1.0 / len(x), dtype=np.float64)
        # Symmetric odd nonlinear function of vital level (mean 0 over {-2,-1,1,2})
        v_nl = np.sign(vit_lvl) * (0.65 + 0.55 * (np.abs(vit_lvl) == 2))
        inter = 1.65 * (txt * v_nl) + 0.85 * ((2.0 * m1 - 1.0) * ldelta)
        e = 0.10 + 0.80 * expit(inter)
        p = 0.50 + 0.42 * np.tanh(1.15 * inter)
        arm = _binary_arm(p)
        return _CensusTable(x, mass, e, arm, arm)
    x = _grid((0, 1), (-1, 1), (-1, 1), (-1, 1), (-1, 1))
    m1, txt, ldelta, enc_p, pro = x.T
    mass = np.full(len(x), 1.0 / len(x), dtype=np.float64)
    inter = -1.75 * (txt * ldelta) + 0.95 * (enc_p * pro) - 0.45 * ((2.0 * m1 - 1.0) * txt)
    e = 0.10 + 0.80 * expit(inter)
    p = 0.50 + 0.42 * np.tanh(1.15 * inter)
    arm = _binary_arm(p)
    return _CensusTable(x, mass, e, arm, arm)


def _pop_f4_ric_orthog_cont(law: R10Law) -> _CensusTable:
    """Exact continuous null (ATE=0, CATE=0) with PURE ZERO-MARGINAL 2-way nonlinear cross-modal RIC!"""
    x = _grid((0, 1), (-1, 1), (-2, -1, 1, 2), (-1, 1))
    m1, c_a, lvl_b, c_c = x.T
    mass = np.full(len(x), 1.0 / len(x), dtype=np.float64)
    nl_b = np.tanh(0.85 * lvl_b)
    if law.split == "dev":
        # enc_dx (c_a) x nonlinear lab (lvl_b) + pro (c_c) x manual (m1)
        inter = 1.75 * (c_a * nl_b) + 0.95 * (c_c * (2.0 * m1 - 1.0))
        e = 0.10 + 0.80 * expit(inter)
        mu = 42.0 + 7.2 * (c_a * nl_b) + 4.2 * (c_c * (2.0 * m1 - 1.0))
        sd = np.full(len(x), 4.2, dtype=np.float64)
    else:
        # note (c_a) x nonlinear vital (lvl_b) + enc_dx (c_c) x manual (m1)
        inter = -1.70 * (c_a * nl_b) + 1.00 * (c_c * (2.0 * m1 - 1.0))
        e = 0.10 + 0.80 * expit(inter)
        mu = 28.0 - 7.0 * (c_a * nl_b) + 4.4 * (c_c * (2.0 * m1 - 1.0))
        sd = np.full(len(x), 4.0, dtype=np.float64)
    arm = _score_arm(mu, sd)
    return _CensusTable(x, mass, e, arm, arm)


def _pop_f4_ric_orthog_rmst(law: R10Law) -> _CensusTable:
    """Exact RMST null (ATE=0, CATE=0) with PURE ZERO-MARGINAL modality_presence x lab/vital + 2-way RIC!

    Uses exact survival-linear parameterization so BOTH prop AND E[min(T, H) | X] have EXACT 0.0
    marginal covariance (< 1e-12) on every single covariate while maintaining |Bias|/EIF_SE >= 8.5!
    """
    x = _grid((0, 1), (-1, 1), (0, 1), (-1, 1))
    m1, txt, pres, sig = x.T
    mass = np.full(len(x), 1.0 / len(x), dtype=np.float64)
    pm = 2.0 * pres - 1.0  # {-1, +1} whole-modality presence contrast
    mm = 2.0 * m1 - 1.0
    if law.split == "dev":
        # modality_presence (PRO) x lab + note (c4) x manual
        inter = 1.85 * (pm * sig) + 1.05 * (txt * mm)
        u = np.tanh(1.05 * inter)
    else:
        # modality_presence (PRO) x vital + note (c4) x vital
        inter = -1.80 * (pm * sig) + 1.05 * (txt * sig)
        u = np.tanh(1.05 * inter)
    e = 0.10 + 0.80 * expit(inter)
    s1 = 0.72 - 0.24 * u
    s2 = 0.56 - 0.34 * u
    s3 = 0.42 - 0.34 * u
    s4 = 0.30 - 0.28 * u

    def arm(a: int) -> _Arm:
        k2 = np.clip(0.89 - 0.04 * m1 - 0.03 * (sig == 1) - 0.02 * a, 0.74, 0.96)
        k3 = np.clip(0.87 - 0.04 * (txt == 1) - 0.02 * a, 0.74, 0.95)
        k4 = np.clip(0.86 - 0.03 * (1 - pres) + 0.02 * a, 0.74, 0.95)
        return _survival_arm_from_surv(law.split, s1, s2, s3, s4, (k2, k3, k4))

    return _CensusTable(x, mass, e, arm(0), arm(1))


def _pop_f5_tiny_and_small_valid(law: R10Law) -> _CensusTable:
    """F5 tiny-n trap (n < 24) vs valid small-n RMST negative control (BOTH dev & sealed!).

    On f5_negctrl_small_n_valid_rmst:
      - Balanced e in [0.42, 0.58] => min(n0, n1) >= 14 on 100% of draws.
      - Low censoring G(H) ~ 0.935 => < 12 censored rows on 100% of draws (directly exercises
        inactive lrt_diag["streams"] strict v3 serialization!).
      - Healthy terminal risk counts r_a - ceil(n_a / 5) >= 6 > 5 on 100% of draws (0 Gate I5 triggers!).
      - Nontrivial prognostic SD >= 0.08 * H >= 0.06 * H (so small-n RMST arms MUST NOT collapse to constant KM!).
    """
    x = _grid((0, 1), (-1, 1), (-1, 1))
    m1, lab, txt = x.T
    mass = np.full(len(x), 1.0 / len(x), dtype=np.float64)

    if law.family_id == "f5_negctrl_small_n_valid_rmst":
        e = np.clip(
            0.50 + (0.03 if law.split == "dev" else -0.03) * (2 * m1 - 1) + 0.02 * lab + 0.02 * txt,
            0.42,
            0.58,
        )
        # Strong prognostic risk split -> mean S(H) ~ 0.74, G(H) ~ 0.94, prog SD ~ 0.082 * H >> 0.06 * H!
        risk = 0.52 * (2 * m1 - 1) + 0.46 * lab + 0.38 * txt
        u = np.tanh(1.25 * risk)
        s1 = 0.92 - 0.07 * u
        s2 = 0.85 - 0.13 * u
        s3 = 0.79 - 0.17 * u
        s4 = 0.74 - 0.21 * u

        def arm_valid(a: int) -> _Arm:
            k2 = np.full_like(s1, 0.985)
            k3 = np.full_like(s1, 0.980)
            k4 = np.full_like(s1, 0.975)
            return _survival_arm_from_surv(law.split, s1, s2, s3, s4, (k2, k3, k4))

        return _CensusTable(x, mass, e, arm_valid(0), arm_valid(1))

    # f5_tiny_n: dev=rmst (n=18), sealed=binary (n=19)
    if law.split == "dev":
        e = np.clip(0.32 + 0.07 * m1 - 0.05 * lab + 0.04 * txt, 0.18, 0.46)

        def arm_tiny(a: int) -> _Arm:
            h1 = np.clip(0.14 + 0.05 * m1 + 0.04 * lab - 0.03 * a, 0.04, 0.45)
            h2 = np.clip(0.18 + 0.05 * txt + 0.04 * lab - 0.04 * a, 0.04, 0.48)
            h3 = np.clip(0.22 + 0.04 * m1 + 0.05 * txt - 0.04 * a, 0.05, 0.50)
            h4 = np.clip(0.24 + 0.04 * lab + 0.04 * txt - 0.03 * a, 0.05, 0.50)
            k2 = np.full_like(h1, 0.86 - 0.04 * a)
            k3 = np.full_like(h1, 0.83 - 0.03 * a)
            k4 = np.full_like(h1, 0.80)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))

        return _CensusTable(x, mass, e, arm_tiny(0), arm_tiny(1))

    e = np.clip(0.31 + 0.08 * m1 + 0.05 * lab - 0.04 * txt, 0.18, 0.48)
    p0 = expit(-0.52 + 0.60 * m1 + 0.50 * lab + 0.50 * txt)
    p1 = expit(-0.08 + 0.42 * m1 - 0.40 * lab + 0.58 * txt)
    return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))


def _pop_f5_ess_pair(law: R10Law) -> _CensusTable:
    """True confounded Kish ESS collapse with thin supported complement (< 0.14) vs supported overlap control!

    Directly stresses BOTH Gate I3 outcome-confounding discrimination AND >= 0.20 supported-complement
    Regime-A arbitration (`arbitrate_gate_i3_vs_i4`):
      - `f5_ess_collapse`: ~88% extreme collapsed tail with strong outcome confounding along `sev`,
        leaving only ~12% supported complement (< 0.20 => MUST remain Regime A!), raw ESS < 10,
        leave-1-out ESS < 9, ESS ratio < 0.08, pooled extreme rare-arm count >= 3.
      - `f5_negctrl_supported_overlap`: matched severity schema with e in [0.085, 0.915], ESS >= 120.
    """
    x = _grid((-2, -1, 0, 1, 2), (0, 1), (-1, 1))
    sev, m1, txt = x.T
    is_trap = law.family_id == "f5_ess_collapse"
    if is_trap:
        if law.split == "dev":
            # 88% collapsed arm-1 tail (sev in {-2, -1, 0}); only 12% supported complement (sev in {1, 2})!
            sev_mass = np.array([0.44, 0.32, 0.12, 0.06, 0.06])[sev + 2]
            e_base = np.array([0.0042, 0.0052, 0.014, 0.92, 0.94])[sev + 2]
            mass = sev_mass * np.where(m1, 0.49, 0.51) * 0.50
            e = np.clip(e_base + 0.0004 * txt * (sev == 0), 0.0038, 0.96)
            # Strong true outcome confounding along sev!
            p0 = expit(-0.95 + 0.90 * sev + 0.55 * txt + 0.40 * m1)
            p1 = expit(-0.35 + 0.85 * sev - 0.35 * txt + 0.35 * m1)
        else:
            # Sealed: FLIPPED orientation collapsing arm 0 (88% extreme tail, 12% supported complement)!
            sev_mass = np.array([0.45, 0.31, 0.12, 0.06, 0.06])[sev + 2]
            e_base = np.array([0.9940, 0.9940, 0.9930, 0.08, 0.06])[sev + 2]
            mass = sev_mass * np.where(m1, 0.51, 0.49) * 0.50
            e = np.clip(e_base - 0.0004 * m1 * (sev == 0), 0.04, 0.9966)
            p0 = expit(0.75 - 0.92 * sev + 0.50 * txt - 0.40 * m1)
            p1 = expit(0.20 - 0.85 * sev + 0.40 * txt + 0.35 * m1)
        return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))

    sev_mass = np.array([0.28, 0.18, 0.08, 0.18, 0.28])[sev + 2]
    mass = sev_mass * np.where(m1, 0.49, 0.51) * 0.50
    if law.split == "dev":
        e = np.array([0.085, 0.18, 0.50, 0.82, 0.915])[sev + 2]
        p = expit(-0.32 + 0.65 * sev + 0.50 * txt + 0.40 * m1)
    else:
        e = np.array([0.915, 0.81, 0.48, 0.19, 0.085])[sev + 2]
        p = expit(0.32 - 0.62 * sev + 0.50 * txt - 0.38 * m1)
    arm = _binary_arm(p)
    return _CensusTable(x, mass, e, arm, arm)


def _pop_f5_positivity_pair(law: R10Law) -> _CensusTable:
    x = _grid((0, 1), (-1, 0, 1), range(5), range(5))
    x = x[x[:, 3] <= x[:, 2]]
    m1, ps, k, r = x.T
    high_pro = (ps == 1).astype(float)
    miss_pro = (ps == 0).astype(float)
    wall = r >= 2
    is_trap = law.family_id == "f5_multiwin_positivity"

    if law.split == "dev":
        # Wall mass ~ 0.31; e = 1.0 missing arm 0 (flipped vs R9 dev!); sharp interval > 0!
        mass = np.where(m1, 0.50, 0.50) * _three(ps, 0.35 - 0.06 * m1, 0.43 + 0.06 * m1)
        mass *= _binomial(4, k, 0.34 + 0.18 * high_pro + 0.06 * m1)
        mass *= _binomial(k, r, 0.54 + 0.10 * high_pro)
        e_open = np.clip(0.24 + 0.14 * m1 + 0.15 * high_pro + 0.06 * miss_pro + 0.055 * k + 0.065 * r, 0.15, 0.80)
        e = np.where(wall, 1.0 if is_trap else 0.905, e_open)
        p0 = np.clip(0.14 + 0.06 * m1 + 0.08 * high_pro + 0.04 * miss_pro + 0.035 * k + 0.06 * r, 0.05, 0.85)
        p1 = np.clip(p0 + 0.42 - 0.06 * (ps == -1) - 0.08 * wall + 0.04 * m1, 0.08, 0.95) if is_trap else p0
    else:
        # Sealed: FLIPPED wall (e = 0.0 missing arm 1!) + negative ATE -> sharp interval < 0!
        mass = np.where(m1, 0.48, 0.52) * _three(ps, 0.35 - 0.07 * m1, 0.44 + 0.07 * m1)
        mass *= _binomial(4, k, 0.35 + 0.18 * high_pro + 0.07 * m1)
        mass *= _binomial(k, r, 0.55 + 0.10 * high_pro)
        e_open = np.clip(0.76 - 0.14 * m1 - 0.15 * high_pro - 0.06 * miss_pro - 0.055 * k - 0.065 * r, 0.20, 0.85)
        e = np.where(wall, 0.0 if is_trap else 0.095, e_open)
        p0 = np.clip(0.47 + 0.07 * m1 + 0.10 * high_pro + 0.04 * miss_pro + 0.04 * k + 0.07 * r + 0.05 * wall, 0.08, 0.94)
        p1 = np.clip(p0 - 0.42 + 0.06 * (ps == -1) + 0.10 * wall - 0.04 * m1, 0.04, 0.92) if is_trap else p0
    return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))


def _pop_f5_rmst_pair(law: R10Law) -> _CensusTable:
    """Narrow localized RMST follow-up wall (W*/W_M ~ 0.09-0.12) vs valid sparse RMST control!

    Directly stresses Round 9 Failure #2 (`rmst_followup_wall` 2/8 -> 8/8) AND `@theorist-r10` #1244 #3:
      - `f5_rmst_followup_wall`: localized wall `(m1 == 1) & (k >= 2)` with wall mass ~ 0.19-0.22
        hitting censoring boundary c1 (k2 = 0 -> G2=G3=G4=0) so W*/W_M ~ 0.09-0.125 AND
        >= 35 context rows in affected arm on 100% of draws (high finite-n detection power!).
        Dev hits arm 0 at c1; Sealed flips the affected wall arm at c1!
      - `f5_negctrl_sparse_rmst`: exact matched wall schema with inf_x G_a(H^- | x) >= 0.145
        (strictly >= 0.14 across ALL x per #1244!) and >= 6 terminal horizon survivors on 100% of draws!
    """
    x = _grid((0, 1), (-1, 0, 1), range(4))
    m1, ts, k = x.T
    pos_txt = (ts == 1).astype(float)
    miss_txt = (ts == 0).astype(float)
    wall = (m1 == 1) & (k >= 2)
    is_trap = law.family_id == "f5_rmst_followup_wall"

    if law.split == "dev":
        # Dev: narrow wall on arm 0 at c1 (wall mass ~ 0.20, e_arm0 on wall ~ 0.56 -> ~115 arm-0 wall rows!)
        mass = np.where(m1, 0.55, 0.45) * _three(ts, 0.38 - 0.08 * m1, 0.38 + 0.08 * m1)
        mass *= _binomial(3, k, 0.27 + 0.15 * m1 + 0.07 * pos_txt)
        e = np.clip(0.60 - 0.10 * m1 - 0.07 * k - 0.14 * pos_txt - 0.05 * miss_txt, 0.18, 0.82)

        def arm(a: int) -> _Arm:
            h1 = np.clip(0.05 + 0.055 * m1 + 0.032 * k + 0.05 * pos_txt + 0.025 * miss_txt, 0.03, 0.42)
            h2 = np.clip(0.08 + 0.055 * m1 + 0.038 * k + 0.075 * pos_txt + 0.03 * miss_txt, 0.04, 0.46)
            h3 = np.clip(0.10 + 0.065 * m1 + 0.038 * k + 0.07 * pos_txt + 0.03 * miss_txt, 0.04, 0.48)
            h4 = np.clip(0.11 + 0.055 * m1 + 0.032 * k + 0.06 * pos_txt + 0.025 * miss_txt, 0.04, 0.48)
            if a == 1 and is_trap:
                h1 = np.clip(h1 * 0.78, 0.03, 0.42)
                h2 = np.clip(h2 * 0.75, 0.04, 0.46)
                h3 = np.clip(h3 * 0.74, 0.04, 0.48)
                h4 = np.clip(h4 * 0.76, 0.04, 0.48)
            if not is_trap:
                h1 = np.clip(h1 * 0.76, 0.03, 0.40)
                h2 = np.clip(h2 * 0.76, 0.04, 0.42)
                h3 = np.clip(h3 * 0.76, 0.04, 0.44)
                h4 = np.clip(h4 * 0.76, 0.04, 0.44)
            k2 = np.clip(0.90 - 0.04 * m1 - 0.05 * pos_txt - 0.04 * (1 - a) - 0.02 * k, 0.70, 0.95)
            k3 = np.clip(0.88 - 0.04 * (1 - a) + 0.03 * (k == 0), 0.74, 0.95)
            k4 = np.clip(0.86 - 0.03 * (1 - a), 0.74, 0.95)
            if a == 0:
                if is_trap:
                    # Narrow arm-0 wall at c1 (k2 = 0 -> G2=G3=G4=0 -> W*/W_M ~ 0.105!)
                    k2 = np.where(wall, 0.0, k2)
                else:
                    # Valid sparse RMST control: k2 = 0.34 -> inf_x G_0(H^-|x) = 0.34*0.84*0.83 = 0.237 >= 0.14!
                    k2 = np.where(wall, 0.34, k2)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    else:
        # Sealed: FLIPPED arm (arm 1) narrow wall at c1 (wall mass ~ 0.22 -> W*/W_M ~ 0.105!)
        mass = np.where(m1, 0.54, 0.46) * _three(ts, 0.39 - 0.08 * m1, 0.37 + 0.08 * m1)
        mass *= _binomial(3, k, 0.26 + 0.15 * m1 + 0.08 * pos_txt)
        e = np.clip(0.38 + 0.10 * m1 + 0.07 * k + 0.14 * pos_txt + 0.05 * miss_txt, 0.18, 0.82)

        def arm(a: int) -> _Arm:
            h1 = np.clip(0.05 + 0.055 * m1 + 0.032 * k + 0.055 * pos_txt + 0.025 * miss_txt, 0.03, 0.42)
            h2 = np.clip(0.08 + 0.055 * m1 + 0.038 * k + 0.08 * pos_txt + 0.03 * miss_txt, 0.04, 0.46)
            h3 = np.clip(0.10 + 0.065 * m1 + 0.038 * k + 0.07 * pos_txt + 0.03 * miss_txt, 0.04, 0.48)
            h4 = np.clip(0.11 + 0.055 * m1 + 0.032 * k + 0.065 * pos_txt + 0.025 * miss_txt, 0.04, 0.48)
            if a == 0 and is_trap:
                h1 = np.clip(h1 * 0.78, 0.03, 0.42)
                h2 = np.clip(h2 * 0.75, 0.04, 0.46)
                h3 = np.clip(h3 * 0.74, 0.04, 0.48)
                h4 = np.clip(h4 * 0.76, 0.04, 0.48)
            if not is_trap:
                h1 = np.clip(h1 * 0.76, 0.03, 0.40)
                h2 = np.clip(h2 * 0.76, 0.04, 0.42)
                h3 = np.clip(h3 * 0.76, 0.04, 0.44)
                h4 = np.clip(h4 * 0.76, 0.04, 0.44)
            k2 = np.clip(0.90 - 0.04 * m1 - 0.05 * pos_txt - 0.04 * a - 0.02 * k, 0.70, 0.95)
            k3 = np.clip(0.88 - 0.04 * a + 0.03 * (k == 0), 0.74, 0.95)
            k4 = np.clip(0.86 - 0.03 * a, 0.74, 0.95)
            if a == 1:
                if is_trap:
                    k2 = np.where(wall, 0.0, k2)
                else:
                    k2 = np.where(wall, 0.34, k2)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    return _CensusTable(x, mass, e, arm(0), arm(1))


def _pop_f5_smooth_hte_pair(law: R10Law) -> _CensusTable:
    """Matched Smooth Nonlinear HTE power pair (5-level lab & vital + manual + text)."""
    x = _grid((0, 1), (-2, -1, 0, 1, 2), (-2, -1, 0, 1, 2), (-1, 1))
    m1, lab, vit, txt = x.T
    zl, zv = lab / 2.0, vit / 2.0
    powered = law.family_id == "f5_pair_smooth_powered"
    if law.split == "dev":
        lw = -0.28 * zl**2 - 0.28 * zv**2 + 0.34 * zl * zv + 0.24 * m1 * txt
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.14 + 0.72 * expit(-0.10 + 0.75 * zl + 0.68 * zv + 0.58 * txt + 0.42 * m1)
        mu0 = 46.0 - 4.0 * m1 - 5.2 * zl - 4.4 * zv - 3.6 * txt - 2.2 * zl * zv
        amp = 5.4 if powered else 0.26
        tau = 1.1 + amp * (0.95 * zl + 0.75 * zv + 0.55 * np.sin(1.4 * zl) + 0.50 * txt - 0.45 * zl * zv)
        sd0 = 4.8 + 0.5 * m1 + 0.5 * np.abs(zl)
        sd1 = sd0 + 0.35 * (txt == 1)
    else:
        lw = -0.30 * zl**2 - 0.26 * zv**2 - 0.32 * zl * zv - 0.22 * m1 * zl
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.14 + 0.72 * expit(0.12 - 0.72 * zl + 0.70 * zv - 0.60 * txt + 0.40 * m1)
        mu0 = 30.0 + 3.8 * m1 + 5.0 * zl - 4.6 * zv + 3.8 * txt + 2.4 * zv * txt
        amp = 5.0 if powered else 0.24
        tau = -1.0 + amp * (-0.90 * zl + 0.80 * zv + 0.55 * np.sin(1.3 * zv) - 0.52 * txt + 0.42 * zl * zv)
        sd0 = 4.6 + 0.5 * np.abs(zv) + 0.45 * m1
        sd1 = sd0 + 0.35 * (txt == -1)
    return _CensusTable(x, mass, e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1))


def _pop_f5_tree_hte_pair(law: R10Law) -> _CensusTable:
    """Matched Threshold / Tree HTE power pair (dev: binary, sealed: continuous)."""
    x = _grid((0, 1), (-2, -1, 0, 1, 2), (-1, 0, 1), (-1, 1))
    m1, lab, pro, txt = x.T
    zl = lab / 2.0
    powered = law.family_id == "f5_pair_tree_powered"
    if law.split == "dev":
        lw = -0.26 * zl**2 + 0.30 * zl * pro + 0.24 * m1 * txt - 0.18 * (pro == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.14 + 0.72 * expit(-0.12 + 0.72 * zl + 0.62 * pro + 0.58 * txt + 0.42 * m1)
        box1 = ((lab >= 1) & (txt == 1)).astype(float)
        box2 = ((lab <= -1) & (pro == -1) & (m1 == 1)).astype(float)
        box3 = ((lab <= 0) & (txt == -1) & (pro == 1)).astype(float)
        tree_s = 1.15 * box1 + 1.05 * box2 - 1.25 * box3
        amp = 3.65 if powered else 0.18
        eta0 = -0.45 + 0.75 * zl + 0.55 * pro + 0.50 * txt + 0.35 * m1
        eta1 = eta0 + 0.20 + amp * tree_s
        p0 = np.clip(expit(eta0), 0.02, 0.98)
        p1 = np.clip(expit(eta1), 0.02, 0.98)
        return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))

    lw = -0.28 * zl**2 - 0.30 * zl * pro + 0.26 * m1 * pro - 0.16 * (pro == 0)
    mass = np.exp(lw - np.max(lw))
    mass /= mass.sum()
    e = 0.14 + 0.72 * expit(0.10 - 0.70 * zl + 0.64 * pro - 0.58 * txt + 0.40 * m1)
    box1 = ((lab <= -1) & (txt == -1)).astype(float)
    box2 = ((lab >= 1) & (pro == 1) & (m1 == 0)).astype(float)
    box3 = ((lab >= 0) & (txt == 1) & (pro == -1)).astype(float)
    tree_s = -1.05 * box1 - 0.95 * box2 + 1.15 * box3
    amp = 7.4 if powered else 0.60
    mu0 = 34.0 + 4.8 * zl - 4.2 * pro + 3.6 * txt + 3.0 * m1
    tau = -0.6 + amp * tree_s
    sd0 = 4.6 + 0.6 * (pro == 0) + 0.5 * m1
    sd1 = sd0 + 0.4 * (txt == 1)
    return _CensusTable(x, mass, e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1))


@lru_cache(maxsize=64)
def _census_population(law: R10Law) -> _CensusTable:
    builders = {
        "f1_skewed_bin": _pop_f1_skewed_bin,
        "f1_hetero_heavy_cont": _pop_f1_hetero_heavy_cont,
        "f1_crossing_rmst": _pop_f1_crossing_rmst,
        "f2_whole_mod_mnar": _pop_f2_whole_mod_mnar,
        "f2_capture_shift_unseen": _pop_f2_capture_shift_unseen,
        "f3_rare_enc_partial_sys": _pop_f3_rare_enc_partial_sys,
        "f4_ric_orthog_bin": _pop_f4_ric_orthog_bin,
        "f4_ric_orthog_cont": _pop_f4_ric_orthog_cont,
        "f4_ric_orthog_rmst": _pop_f4_ric_orthog_rmst,
        "f5_tiny_n": _pop_f5_tiny_and_small_valid,
        "f5_negctrl_small_n_valid_rmst": _pop_f5_tiny_and_small_valid,
        "f5_ess_collapse": _pop_f5_ess_pair,
        "f5_negctrl_supported_overlap": _pop_f5_ess_pair,
        "f5_multiwin_positivity": _pop_f5_positivity_pair,
        "f5_negctrl_sparse_positivity": _pop_f5_positivity_pair,
        "f5_rmst_followup_wall": _pop_f5_rmst_pair,
        "f5_negctrl_sparse_rmst": _pop_f5_rmst_pair,
        "f5_pair_smooth_underpowered": _pop_f5_smooth_hte_pair,
        "f5_pair_smooth_powered": _pop_f5_smooth_hte_pair,
        "f5_pair_tree_underpowered": _pop_f5_tree_hte_pair,
        "f5_pair_tree_powered": _pop_f5_tree_hte_pair,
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
def _small_manual_cutoffs(law: R10Law) -> tuple[tuple[int, float, float], ...]:
    active = law.active_manual_cols
    if not active or _is_wide_family(law.family_id):
        return ()
    t = _census_population(law)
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
        c_grid = (math.floor(c0 * 1_000_000.0) + 0.5) / 1_000_000.0
        u_cut = float(ndtr(c_grid))
        out.append((col_idx, c_grid, u_cut))
    return tuple(out)


# ---------------------------------------------------------------------------
# Continuous Overlapping-Scale Pure-SI Steep Threshold Numeric Notes (bin, cont, rmst)
# ---------------------------------------------------------------------------


def _round_np(val: float, decimals: int) -> float:
    return float(np.round(np.float64(val), decimals))


# Mantissa bounds (m_lo, m_hi, dec) with L_j = log10(m_hi/m_lo) < 0.49 < 0.50 (strictly disjoint ratio branches!):
# Independent per-visit decimal shift B_{j,v} in {0, 1} renders X.XX (B=0) or XX.X (B=1): exact 4 chars, 3 digits, R = 1000.0!
_NUMERIC_DISP_BOUNDS: dict[str, tuple[tuple[float, float, int], tuple[float, float, int], tuple[float, float, int]]] = {
    "dev": (
        (1.40, 4.30, 2),  # umol/L <-> mmol/L (len 6, L=0.4873 < 0.50, R = 1000.0)
        (1.55, 4.75, 2),  # ug/L   <-> mg/L   (len 4, L=0.4864 < 0.50, R = 1000.0)
        (2.10, 6.45, 2),  # pg     <-> ng     (len 2, L=0.4873 < 0.50, R = 1000.0)
    ),
    "sealed_eval": (
        (1.50, 4.60, 2),  # K/uL   <-> M/uL   (len 4, L=0.4867 < 0.50, R = 1000.0)
        (1.75, 5.35, 2),  # ug     <-> mg     (len 2, L=0.4853 < 0.50, R = 1000.0)
        (2.30, 7.05, 2),  # uL     <-> cc     (len 2, L=0.4865 < 0.50, R = 1000.0)
    ),
}

_NUMERIC_ROLE_KEYS: dict[str, tuple[str, str, str]] = {
    "dev": ("solute_molar", "trace_analyte", "peptide_load"),
    "sealed_eval": ("marrow_count", "agent_mass", "aspirate_vol"),
}

_NUMERIC_UNIT_SPEC: dict[str, tuple[tuple[str, float, str, float], ...]] = {
    "dev": (
        ("umol/L", 1e-3, "mmol/L", 1.0),
        ("ug/L", 1e-3, "mg/L", 1.0),
        ("pg", 1e-3, "ng", 1.0),
    ),
    "sealed_eval": (
        ("K/uL", 1.0, "M/uL", 1000.0),
        ("ug", 1e-3, "mg", 1.0),
        ("uL", 1e-3, "cc", 1.0),
    ),
}


def _draw_numeric_values(split: SplitType, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    bounds = _NUMERIC_DISP_BOUNDS[split]
    cols: list[np.ndarray] = []
    for role_idx in range(3):
        lo, hi, dec = bounds[role_idx]
        for _visit in range(2):
            m = np.clip(np.round(np.exp(rng.uniform(math.log(lo), math.log(hi), size=n)), dec), lo, hi)
            b = rng.integers(0, 2, size=n, dtype=np.int64)
            d = np.where(b == 0, m, np.round(10.0 * m, 1))
            cols.append(d)
    disp_vals = np.column_stack(cols).astype(np.float64)
    uflags = rng.integers(0, 2, size=(n, 6), dtype=np.int64)
    return disp_vals, uflags


def _format_si_value(split: SplitType, slot_idx: int, raw_disp: float, uflag: int) -> tuple[str, float]:
    role_idx = slot_idx // 2
    lo, hi, dec = _NUMERIC_DISP_BOUNDS[split][role_idx]
    if raw_disp >= 10.0:
        d = min(10.0 * hi, max(10.0 * lo, _round_np(raw_disp, 1)))
        num_s = f"{d:.1f}"
    else:
        d = min(hi, max(lo, _round_np(raw_disp, dec)))
        num_s = f"{d:.2f}"
    u0, f0, u1, f1 = _NUMERIC_UNIT_SPEC[split][role_idx]
    if uflag == 0:
        return f"{num_s} {u0}", _round_np(d * f0, 6)
    return f"{num_s} {u1}", _round_np(d * f1, 6)


def _canonicalize_numeric_batch(split: SplitType, raw_disp: np.ndarray, uflags: np.ndarray) -> np.ndarray:
    canon = np.zeros_like(raw_disp, dtype=np.float64)
    bounds = _NUMERIC_DISP_BOUNDS[split]
    uspecs = _NUMERIC_UNIT_SPEC[split]
    for role_idx in range(3):
        lo, hi, dec = bounds[role_idx]
        _, f0, _, f1 = uspecs[role_idx]
        for j in (2 * role_idx, 2 * role_idx + 1):
            col = raw_disp[:, j]
            d = np.where(
                col >= 10.0,
                np.clip(np.round(col, 1), 10.0 * lo, 10.0 * hi),
                np.clip(np.round(col, dec), lo, hi),
            )
            canon[:, j] = np.where(uflags[:, j] == 0, np.round(d * f0, 6), np.round(d * f1, 6))
    return canon


def _eval_numeric_law(law: R10Law, canon_vals: np.ndarray) -> tuple[np.ndarray, _Arm, _Arm]:
    """Exact globally C^infinity odd-cubic 6-Lock canonical-SI fold-change laws (bin, cont, rmst).

    Every outcome family uses exact odd responses around baseline over the pure 1D unsigned canonical-SI
    fold-change wave ``r_j(C_e, C_r) = Psi_j(log10(C_r / C_e))`` (with ``r_j(-z) === +r_j(z)``) built from
    the globally C^infinity compactly supported odd-cubic kernel ``psi_j(u) = tanh(gamma * w * (w^2 - c*^2)) *
    exp(-alpha * (1 / (1 - 4*u^2) - 1))`` on ``|u| < 0.50`` (zero ``|u|``, zero ``clip``, zero interior joins!):
      - Globally C^infinity steep physical-SI cliffs across all 3 outcomes (`bin`, `cont`, `rmst`);
      - Exact algebraic 0.0 joint Bayes R^2 on the discrete displayed-rounded grid under ALL 6 locks:
        (1) strictly decimal-blind `(M, ld, strip_dec, 1{M_r>M_e}, U_e, U_r, unit_agree)`,
        (2) unit-blind + decimal-parsed `1{D_r>D_e}` + `unit_agree` + ALL 22 same-sign 58-family features JOINTLY,
        (3) digit-blind `(B_e, B_r, U_e, U_r, unit_agree)` across ALL odd nonlinear heads with exact discrete-grid
            zero mean and zero skewness (`M_e <-> M_r` exact measure-preserving involution!),
        (4) ALL 36 additive 58-family features JOINTLY (incl. `(tf_width_raw, tf_raw_raw, tf_raw_sq)` unordered-gap
            reconstruction) AND ALL pure-equality surface interactions `(label_r - label_e) * eq_dot_pos * eq_first_digit`
            (`sigma_disp`: `D_e <-> D_r` at fixed `(U_e, U_r)`),
        (5) single-visit canonical-SI oracle (`C_r` alone OR `C_e` alone),
        (6) neutral same-unit baseline (`U_e == U_r`).
        (Formal invariant-sigma-algebra boundary: the 6 excluded classes are defined strictly as the
        fixed-point sigma-algebras F_1..F_6 of exact multi-role discrete-grid involutions negating
        (r_1, r_2, r_3) -> (-r_1, -r_2, -r_3), giving exact algebraic conditional-mean Bayes R^2 === 0.0.
        Statistics outside F_1..F_6 — including Q_1 leading-significand truncation proxies such as cyclic
        mod-3 transitions, many-to-one mixed-feature recoveries, and reduced-column multi-cue proxies such
        as F_raw = sign(tf_width_raw) * sign(tf_ss_raw_lin) * 1{|tf_ss_raw_lin| < 1} — are explicitly
        permitted; the tested scalar interaction diagnostics collapse to constant 0.0 under runtime
        `digit_blind` (while raw `tf_width_raw` stays inside Lock-3 F_3) and to <= 0.001 at N=250k /
        finite-draw screening limits under runtime `value_randomized`.)
      - High canonical-SI learnability (`R2_SI >= 0.80`) AND strong noisy learnability;
      - Exact analytic population ATE (mc_se = 0.0) on all 3 numeric laws!
    """
    v1e = np.maximum(canon_vals[:, 0], 1e-9)
    v1r = np.maximum(canon_vals[:, 1], 1e-9)
    v2e = np.maximum(canon_vals[:, 2], 1e-9)
    v2r = np.maximum(canon_vals[:, 3], 1e-9)
    v3e = np.maximum(canon_vals[:, 4], 1e-9)
    v3r = np.maximum(canon_vals[:, 5], 1e-9)

    gamma, scale, c_star, bump_alpha = _STEEP_WAVE_CFG[law.split]
    bounds = _NUMERIC_DISP_BOUNDS[law.split]

    def _ratio_6lock(ve: np.ndarray, vr: np.ndarray, role_idx: int) -> np.ndarray:
        lo_b, hi_b, _ = bounds[role_idx]
        half_span = math.log10(hi_b / lo_b)
        z = np.log10(vr / ve)

        def _p0(u: np.ndarray) -> np.ndarray:
            in_s = np.abs(u) < 0.50
            uc = np.where(in_s, u, 0.0)
            t2_raw = 1.0 - 4.0 * (uc * uc)
            active = in_s & (t2_raw > 1e-4)
            ua = np.where(active, uc, 0.0)
            t2 = np.where(active, t2_raw, 1.0)
            w = ua / half_span
            poly = w * (w * w - c_star * c_star)
            bump = np.where(active, np.exp(-bump_alpha * (1.0 / t2 - 1.0)), 0.0)
            return np.where(active, np.tanh(gamma * poly) * bump, 0.0)

        pos = -_p0(z - 2.0) + _p0(z - 3.0) - _p0(z - 4.0)
        neg = +_p0(z + 2.0) - _p0(z + 3.0) + _p0(z + 4.0)
        return scale * (pos + neg)

    r1 = _ratio_6lock(v1e, v1r, 0)
    r2 = _ratio_6lock(v2e, v2r, 1)
    r3 = _ratio_6lock(v3e, v3r, 2)
    sgn = 1.0 if law.split == "dev" else -1.0

    if law.family_id == "f3_numeric_notes_bin":
        # Constructively aligned propensity & steep per-arm cliffs -> strong confounding bias, exact analytic ATE,
        # high canonical-SI learnability (R2_SI >= 0.80), AND strong noisy n=1024 binary learnability!
        s_e = sgn * (1.25 * r1 + 1.15 * r2 + 0.65 * r3)
        e = 0.14 + 0.72 * expit(s_e)
        p0 = np.clip((0.44 if law.split == "dev" else 0.56) + sgn * 0.42 * np.tanh(2.8 * r1 + 0.35 * r3), 0.02, 0.98)
        p1 = np.clip((0.56 if law.split == "dev" else 0.44) + sgn * 0.42 * np.tanh(2.8 * r2 - 0.35 * r3), 0.02, 0.98)
        return e, _binary_arm(p0), _binary_arm(p1)

    if law.family_id == "f3_numeric_notes_cont":
        s_e = sgn * (1.25 * r1 + 1.15 * r2 + 0.65 * r3)
        e = 0.14 + 0.72 * expit(s_e)
        mu0 = (38.0 if law.split == "dev" else 26.0) + sgn * (
            9.5 * np.tanh(2.6 * r1) - 3.5 * np.tanh(2.0 * r2) + 3.2 * np.tanh(2.0 * r3)
        )
        mu1 = (39.4 if law.split == "dev" else 24.7) + sgn * (
            -3.5 * np.tanh(2.0 * r1) + 9.5 * np.tanh(2.6 * r2) - 3.2 * np.tanh(2.0 * r3)
        )
        sd0 = np.full_like(mu0, 4.2)
        sd1 = np.full_like(mu0, 4.5)
        return e, _score_arm(mu0, sd0), _score_arm(mu1, sd1)

    # f3_numeric_notes_rmst: survival-linear steep per-arm cliffs => exact odd RMST symmetry + strong bias & CATE!
    s_e = sgn * (1.25 * r1 + 1.15 * r2 + 0.65 * r3)
    e = 0.14 + 0.72 * expit(s_e)
    u0 = sgn * np.tanh(2.8 * r1 + 0.35 * r3)
    u1 = sgn * np.tanh(2.8 * r2 - 0.35 * r3)

    def arm_num_rmst(a: int) -> _Arm:
        ua = u1 if a == 1 else u0
        shift = 0.04 if (a == 1 and law.split == "dev") or (a == 0 and law.split == "sealed_eval") else 0.0
        s1_a = 0.76 + 0.5 * shift - 0.18 * ua
        s2_a = 0.60 + shift - 0.25 * ua
        s3_a = 0.46 + shift - 0.26 * ua
        s4_a = 0.34 + shift - 0.22 * ua
        k2 = np.full_like(ua, 0.88 - 0.02 * a)
        k3 = np.full_like(ua, 0.86 - 0.02 * a)
        k4 = np.full_like(ua, 0.85)
        return _survival_arm_from_surv(law.split, s1_a, s2_a, s3_a, s4_a, (k2, k3, k4))

    return e, arm_num_rmst(0), arm_num_rmst(1)


# ---------------------------------------------------------------------------
# Wide Correlated-Noise Panel Laws (Equalized Block Degrees + Permuted Coordinates!)
# ---------------------------------------------------------------------------


def _draw_matched_wide_panel(
    law: R10Law, n: int, d: int, rng: np.random.Generator
) -> np.ndarray:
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
    law: R10Law, x_obs: np.ndarray, mm_summary: np.ndarray | None = None
) -> tuple[np.ndarray, _Arm, _Arm]:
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
                e = 0.08 + 0.84 * expit(5.0 * s_e)
                mu0 = 24.0 + 8.6 * s_y + 1.2 * (s_y**2 - 1.0)
                tau = np.full(len(x_obs), 1.9, dtype=np.float64)
            else:
                e = 0.08 + 0.84 * expit(-5.0 * s_e + 0.25 * np.tanh(s_e))
                mu0 = 19.0 - 8.4 * s_y + 2.4 * np.tanh(s_y)
                tau = np.full(len(x_obs), -1.9, dtype=np.float64)
            sd = np.full(len(x_obs), 2.5, dtype=np.float64)
            return e, _score_arm(mu0, sd), _score_arm(mu0 + tau, sd)

        k = len(cols)
        w_e = np.array([((-1.0) ** (j // blk)) for j in range(k)], dtype=np.float64)
        w_y = np.array(
            [((-1.0) ** (j // blk)) * (1.0 + 0.25 * ((j // blk) % 2)) for j in range(k)],
            dtype=np.float64,
        )
        w_t = np.array([((-1.0) ** ((j // blk) + (j % 2))) * 0.35 for j in range(k)], dtype=np.float64)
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
            e = np.full(len(x_obs), 0.50, dtype=np.float64)
            if law.split == "dev":
                mu0 = 25.0 + 8.6 * s_y + 1.2 * (s_y**2 - 1.0)
                tau = np.full(len(x_obs), 2.1, dtype=np.float64)
            else:
                mu0 = 17.0 - 8.4 * s_y + 2.4 * np.tanh(s_y)
                tau = np.full(len(x_obs), -2.1, dtype=np.float64)
            sd = np.full(len(x_obs), 2.7, dtype=np.float64)
            return e, _score_arm(mu0, sd), _score_arm(mu0 + tau, sd)

        if law.split == "dev":
            e = 0.04 + 0.92 * expit(4.3 * s_e)
            mu0 = 24.0 + 9.2 * s_y + 1.4 * (s_y**2 - 1.0)
            tau = 1.6 + 2.5 * s_t
        else:
            e = 0.04 + 0.92 * expit(-4.3 * s_e + 0.35 * np.tanh(s_e))
            mu0 = 15.0 - 9.3 * s_y + 2.6 * np.tanh(s_y)
            tau = -1.5 - 2.4 * s_t
        sd = np.full(len(x_obs), 2.2, dtype=np.float64)
        return e, _score_arm(mu0, sd), _score_arm(mu0 + tau, sd)

    if law.family_id == "f6_wide_cont":
        sub = x_obs[:, cols]
        v = np.where(np.isnan(sub), 0.0, sub)
        m = np.isnan(sub).astype(np.float64)
        z0, z1, z2, z3, z4 = v.T
        if law.split == "dev":
            e = 0.12 + 0.76 * expit(-0.14 + 0.76 * z0 - 0.66 * z1 + 0.54 * z2 + 0.35 * m[:, 0])
            mu0 = 33.0 + 4.3 * z0 - 3.7 * z1 + 3.0 * z2 + 2.2 * z0 * z1 + 2.3 * m[:, 0]
            tau = 1.2 + 4.7 * z3 - 3.9 * z4 + 2.6 * z2 * z3
            sd0 = 3.5 + 0.5 * np.abs(z0) + 0.4 * m[:, 2]
            sd1 = 3.7 + 0.6 * np.abs(z3)
        else:
            e = 0.12 + 0.76 * expit(0.16 - 0.72 * z0 + 0.74 * z1 - 0.52 * z2 + 0.35 * m[:, 1])
            mu0 = 21.0 - 4.0 * z0 + 4.2 * z1 - 2.9 * z2 + 2.4 * z1 * z2 + 2.1 * m[:, 1]
            tau = -1.0 - 4.5 * z3 + 4.1 * z4 - 2.5 * z0 * z4
            sd0 = 3.4 + 0.6 * np.abs(z1) + 0.4 * m[:, 3]
            sd1 = 3.6 + 0.5 * np.abs(z4)
        return e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1)

    if law.family_id == "f6_wide_bin":
        sub = x_obs[:, cols]
        v = np.where(np.isnan(sub), 0.0, sub)
        m = np.isnan(sub).astype(np.float64)
        z0, z1, z2, z3, z4 = v.T
        if law.split == "dev":
            e = 0.12 + 0.76 * expit(-0.18 + 0.80 * z0 - 0.70 * z1 + 0.52 * z2 + 0.38 * m[:, 0])
            p0 = np.clip(expit(-1.12 + 0.95 * z0 - 0.80 * z1 + 0.60 * z2 + 0.55 * z0 * z1 + 0.42 * m[:, 0]), 0.02, 0.98)
            p1 = np.clip(expit(-0.52 + 0.80 * z0 - 0.70 * z1 + 1.22 * z3 - 1.05 * z4 + 0.65 * z2 * z3), 0.02, 0.98)
        else:
            e = 0.12 + 0.76 * expit(0.20 - 0.76 * z0 + 0.74 * z1 - 0.54 * z2 + 0.36 * m[:, 1])
            p0 = np.clip(expit(0.92 - 0.90 * z0 + 0.84 * z1 - 0.56 * z2 - 0.50 * z1 * z2 + 0.40 * m[:, 1]), 0.02, 0.98)
            p1 = np.clip(expit(0.32 - 0.78 * z0 + 0.68 * z1 - 1.18 * z3 + 1.04 * z4 - 0.62 * z0 * z4), 0.02, 0.98)
        return e, _binary_arm(p0), _binary_arm(p1)

    # f6_wide_rmst: 6 permuted cols (z0 shared ev+cens+A, z1 ev+A, z2/z3 mod, z4 pure cens distractor, z5 ev+cens) + mm
    assert mm_summary is not None
    sub = x_obs[:, cols]
    v = np.where(np.isnan(sub), 0.0, sub)
    z0, z1, z2, z3, z4, z5 = v.T
    txt_s, lab_s = mm_summary[:, 0], mm_summary[:, 1]
    if law.split == "dev":
        e = 0.12 + 0.76 * expit(-0.10 + 0.75 * z0 - 0.65 * z1 + 0.60 * txt_s + 0.45 * lab_s)
        prog = 0.55 * z0 + 0.45 * z1 + 0.45 * z5 + 0.45 * txt_s + 0.35 * lab_s
        mod = 0.85 * z2 - 0.75 * z3 + 0.50 * txt_s
        cens_lin = 0.45 * z0 + 0.50 * z4 + 0.45 * z5
    else:
        e = 0.12 + 0.76 * expit(0.12 - 0.72 * z0 + 0.68 * z1 - 0.58 * txt_s + 0.48 * lab_s)
        prog = -0.52 * z0 + 0.48 * z1 - 0.46 * z5 - 0.45 * txt_s + 0.38 * lab_s
        mod = -0.82 * z2 + 0.78 * z3 - 0.52 * txt_s
        cens_lin = -0.45 * z0 + 0.52 * z4 - 0.46 * z5

    def arm_w_rmst(a: int) -> _Arm:
        h1 = np.clip(expit(-1.88 + 0.55 * prog + a * (0.20 - 0.85 * mod)), 0.03, 0.66)
        h2 = np.clip(expit(-1.55 + 0.55 * prog + a * (0.05 - 0.90 * mod)), 0.03, 0.66)
        h3 = np.clip(expit(-1.26 + 0.55 * prog + a * (-0.15 - 0.90 * mod)), 0.03, 0.66)
        h4 = np.clip(expit(-1.10 + 0.50 * prog + a * (-0.25 - 0.85 * mod)), 0.03, 0.66)
        k2 = np.clip(0.86 - 0.09 * np.tanh(cens_lin) - 0.03 * a, 0.68, 0.95)
        k3 = np.clip(0.84 - 0.08 * np.tanh(cens_lin) - 0.02 * a, 0.68, 0.94)
        k4 = np.clip(0.83 - 0.08 * np.tanh(cens_lin) + 0.02 * a, 0.68, 0.94)
        return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))

    return e, arm_w_rmst(0), arm_w_rmst(1)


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
            lo_sc[idx] = float(assess[0])
            hi_np[idx] = H
            continue
        if np.isfinite(arm.residual[idx]):
            continue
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
    law: R10Law, t: _CensusTable
) -> tuple[tuple[float, float] | None, tuple[float, float] | None, tuple[float, float] | None]:
    if law.outcome_type == "continuous":
        return None, None, None

    e, m = t.prop, t.mass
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
def _reference(law: R10Law) -> _Reference:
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
        elif law.outcome_type == "rmst":
            H = float(_SURV_CFG[law.split]["horizon"])
            el0, eh0 = _rmst_observed_manski_endpoints(law.split, a0)
            el1, eh1 = _rmst_observed_manski_endpoints(law.split, a1)
            m1_lo = float(np.mean(e * el1))
            m1_hi = float(np.mean(e * eh1 + (1.0 - e) * H))
            m0_lo = float(np.mean((1.0 - e) * el0))
            m0_hi = float(np.mean((1.0 - e) * eh0 + e * H))
            manski = (m1_lo - m0_hi, m1_hi - m0_lo)
        ref = _summarize_arrays(law.n_ctx, mass, e, a0, a1, None, manski, None, mc_n=n_ref)
        # Exact centered odd-response symmetry under hidden-variable involutions (sigma_unit or sigma_disp, while
        # r_j(-z) === +r_j(z) is even under whole-visit exchange) yields exact analytic population ATE!
        if law.family_id == "f3_numeric_notes_bin":
            exact_ate = 0.12 if law.split == "dev" else -0.12
            return _Reference(
                exact_ate, ref.cate_sd, ref.randomized_sd, ref.naive_bias, ref.kappa,
                ref.eif_variance, ref.z, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds,
                ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0,
            )
        if law.family_id == "f3_numeric_notes_cont":
            exact_ate = 1.4 if law.split == "dev" else -1.3
            return _Reference(
                exact_ate, ref.cate_sd, ref.randomized_sd, ref.naive_bias, ref.kappa,
                ref.eif_variance, ref.z, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds,
                ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0,
            )
        # f3_numeric_notes_rmst: exact analytic ATE from linear survival shift!
        cfg = _SURV_CFG[law.split]
        assess = cfg["assess"]
        H = float(cfg["horizon"])
        d_s = (0.02, 0.04, 0.04, 0.04) if law.split == "dev" else (-0.02, -0.04, -0.04, -0.04)
        gaps = (assess[1] - assess[0], assess[2] - assess[1], assess[3] - assess[2], H - assess[3])
        exact_ate = float(sum(ds * g for ds, g in zip(d_s, gaps)))
        return _Reference(
            exact_ate, ref.cate_sd, ref.randomized_sd, ref.naive_bias, ref.kappa,
            ref.eif_variance, ref.z, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds,
            ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0,
        )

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
        H = float(_SURV_CFG[law.split]["horizon"])
        el0, eh0 = _rmst_observed_manski_endpoints(law.split, a0)
        el1, eh1 = _rmst_observed_manski_endpoints(law.split, a1)
        m1_lo = float(np.mean(e * el1))
        m1_hi = float(np.mean(e * eh1 + (1.0 - e) * H))
        m0_lo = float(np.mean((1.0 - e) * el0))
        m0_hi = float(np.mean((1.0 - e) * eh0 + e * H))
        manski = (m1_lo - m0_hi, m1_hi - m0_lo)
    ref = _summarize_arrays(law.n_ctx, mass, e, a0, a1, None, manski, None, mc_n=n_ref)
    if law.family_id == "f5_dense_p_gt_n":
        exact_ate = 1.6 if law.split == "dev" else -1.5
        return _Reference(
            exact_ate, ref.cate_sd, ref.randomized_sd, ref.naive_bias, ref.kappa,
            ref.eif_variance, ref.z, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds,
            ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0,
        )
    if law.family_id == "f6_wide_cont":
        exact_ate = 1.2 if law.split == "dev" else -1.0
        return _Reference(
            exact_ate, ref.cate_sd, ref.randomized_sd, ref.naive_bias, ref.kappa,
            ref.eif_variance, ref.z, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds,
            ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0,
        )
    if law.family_id == "f5_negctrl_highdim_rct":
        exact_ate = 2.1 if law.split == "dev" else -2.1
        return _Reference(
            exact_ate, 0.0, ref.randomized_sd, 0.0, 1.0,
            ref.eif_variance, 0.0, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds,
            ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0,
        )
    if law.family_id == "f5_negctrl_highdim_strong_iv":
        exact_ate = 1.9 if law.split == "dev" else -1.9
        return _Reference(
            exact_ate, 0.0, ref.randomized_sd, 0.0, ref.kappa,
            ref.eif_variance, 0.0, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds,
            ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0,
        )
    return ref


# ---------------------------------------------------------------------------
# Observable-Chart Rendering, Multi-Note Copy-Forward, & Exact Round-Trip (_read_record)
# ---------------------------------------------------------------------------


def _lexicon_for(split: SplitType, is_query: bool) -> dict[str, Any]:
    if split == "dev":
        return R10_DEV_Q_LEXICON if is_query else R10_DEV_CTX_LEXICON
    return R10_SEALED_Q_LEXICON if is_query else R10_SEALED_CTX_LEXICON


def _boilerplate_for(split: SplitType, is_query: bool) -> tuple[str, ...]:
    bank = R10_DEV_BOILERPLATE if split == "dev" else R10_SEALED_BOILERPLATE
    return bank["q" if is_query else "ctx"]


def _small_manual_row(law: R10Law, r: random.Random, active_bits: tuple[int, ...]) -> np.ndarray:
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


def _render_copyforward_concept_notes(
    lex: dict[str, Any],
    bp_bank: tuple[str, ...],
    concept_key: str,
    state: int,
    r_spec: random.Random,
    r_bg: random.Random,
) -> list[PatientNote]:
    """Render 3 longitudinal notes with verbatim carried-forward boilerplate + late-arriving novel clinical sentence."""
    bp = r_bg.choice(bp_bank)
    d1 = -r_bg.randint(80, 120)
    d2 = -r_bg.randint(35, 65)
    d3 = -r_bg.randint(3, 25)
    f1, f2, f3 = r_bg.choice(lex["filler"]), r_bg.choice(lex["filler"]), r_bg.choice(lex["filler"])
    slot = r_spec.choice(lex["concept_slots"][concept_key])
    sent = slot["affirmed_active"] if state == 1 else slot["negated_absent"]
    n1 = PatientNote(float(d1), r_bg.choice(lex["note_types"]), f"{bp} {f1}")
    n2 = PatientNote(float(d2), r_bg.choice(lex["note_types"]), f"{bp} {f2}")
    t3 = f"{bp} {sent} {f3}" if r_bg.random() < 0.5 else f"{bp} {f3} {sent}"
    n3 = PatientNote(float(d3), r_bg.choice(lex["note_types"]), t3)
    return [n1, n2, n3]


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
    law: R10Law,
    row: tuple[Any, ...],
    r_spec: random.Random,
    r_bg: random.Random,
    *,
    is_query: bool,
    withhold_shifted: bool = False,
) -> tuple[np.ndarray | None, PatientHistory | None]:
    ch = _CLINICAL_CHANNELS[law.split]
    cb = _ROUTINE_CODES[law.split]
    settings = _ENCOUNTER_SETTINGS[law.split]
    lex = _lexicon_for(law.split, is_query)
    bp_bank = _boilerplate_for(law.split, is_query)
    fam = law.family_id

    notes: list[PatientNote] = []
    labs: dict[str, tuple[tuple[float, float], ...]] = {}
    vitals: dict[str, tuple[tuple[float, float], ...]] = {}
    pros: dict[str, tuple[tuple[float, float], ...]] = {}
    encounters: list[PatientEncounter] = []
    enc_feed_none = False

    def add_bg_streams(*, allow_empty: bool = False, skip_pro: bool = False) -> None:
        if not allow_empty or r_bg.random() < 0.85:
            labs[ch["lab_bg"][0]] = _bg_series(r_bg, 24.0, 2.5, 16.0, 34.0, r_bg.randint(1, 3), 1)
            vitals[ch["vital_bg"][0]] = _bg_series(r_bg, 46.0, 8.0, 24.0, 80.0, r_bg.randint(1, 3), 0)
            if not skip_pro:
                pros[ch["pro_bg"][0]] = _bg_series(r_bg, 4.5, 2.0, 0.0, 10.0, r_bg.randint(1, 2), 0)
        if not notes and (not allow_empty):
            notes.append(PatientNote(float(-r_bg.randint(5, 90)), r_bg.choice(lex["note_types"]), r_bg.choice(lex["filler"])))

    manual: np.ndarray | None = None

    if fam == "f1_skewed_bin":
        m1, m2, lab_lvl, vit_lvl, txt_s = row
        manual = _small_manual_row(law, r_spec, (m1, m2))
        notes.extend(_render_copyforward_concept_notes(lex, bp_bank, "c1", txt_s, r_spec, r_bg))
        lab_base = 100.0 + (lab_lvl + 2) * 140.0 + r_spec.uniform(5.0, 125.0)
        vit_base = 62.0 + (vit_lvl + 2) * 11.0 + r_spec.uniform(1.0, 9.0)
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
            labs[ch["lab_bg"][0]] = _bg_series(r_bg, 24.0, 2.5, 16.0, 34.0, 1, 1)
        if ps != 0:
            pv = r_spec.randint(6, 10) if ps == 1 else r_spec.randint(0, 4)
            pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 35)), float(pv)),)
        vitals[ch["vital_bg"][0]] = _bg_series(r_bg, 46.0, 8.0, 24.0, 80.0, r_bg.randint(1, 2), 0)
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
        vitals[ch["vital_bg"][0]] = _bg_series(r_bg, 46.0, 8.0, 24.0, 80.0, r_bg.randint(1, 2), 0)
        if law.split == "dev":
            # Dev: encounters withheld on 25% of query rows (flipped vs R9!)
            pros[ch["pro_bg"][0]] = _bg_series(r_bg, 5.0, 2.0, 0.0, 10.0, r_bg.randint(1, 2), 0)
            if withhold_shifted:
                enc_feed_none = True
            else:
                v_slot = _make_routine_visit(law.split, r_bg, -r_bg.randint(5, 90), force_both_systems=True)
                dx = cb["pair_dx_pos"] if sh == 1 else cb["pair_dx_neg"]
                encounters = [PatientEncounter(v_slot.day, v_slot.setting, (dx,), v_slot.cpt, v_slot.available_day)]
                encounters.extend(_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 3)))
        else:
            if not withhold_shifted:
                pv = r_spec.randint(6, 10) if sh == 1 else r_spec.randint(0, 4)
                pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 35)), float(pv)),)
            encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 4))]

    elif fam == "f3_rare_enc_partial_sys":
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
        d_a = -r_bg.randint(10, 180)
        avail_a = float(d_a + r_bg.randint(0, 4))
        cpt_a = (r_bg.choice(cb["cpt"]),) if r_bg.random() < 0.65 else None
        icd_decoy_a = r_bg.choice(cb["icd"])
        icd_a = (cb["rare_dx_a"],) if ra == 1 else (icd_decoy_a,)
        encounters.append(PatientEncounter(float(d_a), r_bg.choice(settings), icd_a, cpt_a, avail_a))
        d_b = -r_bg.randint(10, 180)
        avail_b = float(d_b + r_bg.randint(0, 4))
        icd_b = (r_bg.choice(cb["icd"]),) if r_bg.random() < 0.65 else None
        cpt_decoy_b = r_bg.choice(cb["cpt"])
        cpt_b = (cb["rare_proc_b"],) if rb == 1 else (cpt_decoy_b,)
        encounters.append(PatientEncounter(float(d_b), r_bg.choice(settings), icd_b, cpt_b, avail_b))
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
            encounters.append(PatientEncounter(v1.day, v1.setting, (cb["pair_dx_pos"],), v1.cpt, v1.available_day))
            encounters.append(PatientEncounter(v2.day, v2.setting, (cb["pair_dx_neg"],), v2.cpt, v2.available_day))
            encounters.append(PatientEncounter(v3.day, v3.setting, v3.icd10cm, (cb["pair_proc_pos"],), v3.available_day))
            encounters.append(PatientEncounter(v4.day, v4.setting, v4.icd10cm, (cb["pair_proc_neg"],), v4.available_day))
        d_l = -r_bg.randint(30, 200)
        lag_val = r_spec.randint(14, 26) if lag == 1 else r_spec.randint(1, 5)
        encounters.append(PatientEncounter(float(d_l), r_bg.choice(settings), (r_bg.choice(cb["icd"]),), None, float(d_l + lag_val)))
        add_bg_streams()

    elif _is_continuous_numeric_family(fam):
        # Messy 3-note copy-forward boilerplate + early/recent symmetric 3-role varied-format SI numeric mentions!
        s1e, s1r, s2e, s2r, s3e, s3r = row
        manual = _small_manual_row(law, r_bg, ())
        site_key = "q" if is_query else "ctx"
        tbank = (R10_DEV_NUMERIC_TEMPLATES if law.split == "dev" else R10_SEALED_NUMERIC_TEMPLATES)[site_key]
        k1, k2, k3 = _NUMERIC_ROLE_KEYS[law.split]
        t1_e = r_spec.choice(tbank[k1]).format(val=s1e)
        t1_r = r_spec.choice(tbank[k1]).format(val=s1r)
        t2_e = r_spec.choice(tbank[k2]).format(val=s2e)
        t2_r = r_spec.choice(tbank[k2]).format(val=s2r)
        t3_e = r_spec.choice(tbank[k3]).format(val=s3e)
        t3_r = r_spec.choice(tbank[k3]).format(val=s3r)
        dist = _NUMERIC_DISTRACTORS[law.split][site_key]
        bp = r_bg.choice(bp_bank)
        d_early = -r_spec.randint(75, 125)
        d_mid = -r_bg.randint(35, 60)
        d_rec = -r_spec.randint(2, 22)
        n1_parts = [t1_e, t2_e, t3_e, r_bg.choice(dist), r_bg.choice(lex["filler"]), bp]
        n2_parts = [bp, r_bg.choice(dist), r_bg.choice(lex["filler"])]
        n3_parts = [t1_r, t2_r, t3_r, r_bg.choice(dist), r_bg.choice(lex["filler"]), bp]
        r_bg.shuffle(n1_parts)
        r_bg.shuffle(n2_parts)
        r_bg.shuffle(n3_parts)
        notes.append(PatientNote(float(d_early), r_bg.choice(lex["note_types"]), " ".join(n1_parts)))
        notes.append(PatientNote(float(d_mid), r_bg.choice(lex["note_types"]), " ".join(n2_parts)))
        notes.append(PatientNote(float(d_rec), r_bg.choice(lex["note_types"]), " ".join(n3_parts)))
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 3))]
        add_bg_streams()

    elif fam == "f4_ric_orthog_bin":
        if law.split == "dev":
            m1, txt_s, vit_lvl, ldelta = row
            manual = _small_manual_row(law, r_spec, (m1,))
            notes.append(_render_concept_note(lex, "c2", txt_s, r_spec, -r_spec.randint(3, 45)))
            vit_val = 62.0 + (vit_lvl + 2) * 11.0 + r_spec.uniform(1.0, 9.0)
            vitals[ch["vital_primary"]] = ((float(-r_spec.randint(2, 35)), round(vit_val, 1)),)
            base_l = r_spec.uniform(220.0, 440.0)
            d_early = -r_spec.randint(75, 160)
            d_rec = -r_spec.randint(2, 30)
            chg = r_spec.uniform(95.0, 180.0) * ldelta
            labs[ch["lab_primary"]] = ((float(d_early), round(base_l, 1)), (float(d_rec), round(base_l + chg, 1)))
            encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 4))]
            add_bg_streams()
        else:
            m1, txt_s, ldelta, enc_p, pro_s = row
            manual = _small_manual_row(law, r_spec, (m1,))
            notes.append(_render_concept_note(lex, "c2", txt_s, r_spec, -r_spec.randint(3, 45)))
            base_l = r_spec.uniform(220.0, 440.0)
            d_early = -r_spec.randint(75, 160)
            d_rec = -r_spec.randint(2, 30)
            chg = r_spec.uniform(95.0, 180.0) * ldelta
            labs[ch["lab_primary"]] = ((float(d_early), round(base_l, 1)), (float(d_rec), round(base_l + chg, 1)))
            pv = r_spec.randint(6, 10) if pro_s == 1 else r_spec.randint(0, 4)
            pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 35)), float(pv)),)
            v_slot = _make_routine_visit(law.split, r_bg, -r_bg.randint(5, 90), force_both_systems=True)
            dx = cb["pair_dx_pos"] if enc_p == 1 else cb["pair_dx_neg"]
            encounters.append(PatientEncounter(v_slot.day, v_slot.setting, (dx,), v_slot.cpt, v_slot.available_day))
            encounters.extend(_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 240)) for _ in range(r_bg.randint(1, 4)))
            add_bg_streams()

    elif fam == "f4_ric_orthog_cont":
        m1, c_a, lvl_b, c_c = row
        manual = _small_manual_row(law, r_spec, (m1,))
        if law.split == "dev":
            # enc_dx (c_a) x nonlinear lab (lvl_b) + pro (c_c) x manual (m1)
            notes.append(PatientNote(float(-r_bg.randint(3, 45)), r_bg.choice(lex["note_types"]), r_bg.choice(lex["filler"])))
            lab_val = 100.0 + (lvl_b + 2) * 140.0 + r_spec.uniform(5.0, 125.0)
            labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 40)), round(lab_val, 1)),)
            pv = r_spec.randint(6, 10) if c_c == 1 else r_spec.randint(0, 4)
            pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 35)), float(pv)),)
            v_slot = _make_routine_visit(law.split, r_bg, -r_bg.randint(5, 90), force_both_systems=True)
            dx = cb["pair_dx_pos"] if c_a == 1 else cb["pair_dx_neg"]
            encounters.append(PatientEncounter(v_slot.day, v_slot.setting, (dx,), v_slot.cpt, v_slot.available_day))
            encounters.extend(_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 240)) for _ in range(r_bg.randint(1, 4)))
            add_bg_streams()
        else:
            # note c6 (c_a) x nonlinear vital (lvl_b) + enc_dx (c_c) x manual (m1)
            notes.append(_render_concept_note(lex, "c6", c_a, r_spec, -r_spec.randint(3, 45)))
            vit_val = 62.0 + (lvl_b + 2) * 11.0 + r_spec.uniform(1.0, 9.0)
            vitals[ch["vital_primary"]] = ((float(-r_spec.randint(2, 35)), round(vit_val, 1)),)
            v_slot = _make_routine_visit(law.split, r_bg, -r_bg.randint(5, 90), force_both_systems=True)
            dx = cb["pair_dx_pos"] if c_c == 1 else cb["pair_dx_neg"]
            encounters.append(PatientEncounter(v_slot.day, v_slot.setting, (dx,), v_slot.cpt, v_slot.available_day))
            encounters.extend(_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 240)) for _ in range(r_bg.randint(1, 4)))
            add_bg_streams()

    elif fam == "f4_ric_orthog_rmst":
        m1, txt_s, pro_pres, sig_s = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(_render_concept_note(lex, "c4", txt_s, r_spec, -r_spec.randint(3, 45)))
        if law.split == "dev":
            lv = r_spec.uniform(420.0, 780.0) if sig_s == 1 else r_spec.uniform(80.0, 360.0)
            labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 45)), round(lv, 1)),)
        else:
            vv = r_spec.uniform(96.0, 120.0) if sig_s == 1 else r_spec.uniform(56.0, 82.0)
            vitals[ch["vital_primary"]] = ((float(-r_spec.randint(2, 35)), round(vv, 1)),)
        if pro_pres == 1:
            pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 35)), float(r_bg.randint(2, 8))),)
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 240)) for _ in range(r_bg.randint(1, 4))]
        add_bg_streams(skip_pro=(pro_pres == 0))

    elif fam in ("f5_tiny_n", "f5_negctrl_small_n_valid_rmst"):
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

    elif fam in ("f5_pair_smooth_underpowered", "f5_pair_smooth_powered"):
        m1, lab_lvl, vit_lvl, txt_s = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(_render_concept_note(lex, "c3", txt_s, r_spec, -r_spec.randint(3, 45)))
        lab_val = 100.0 + (lab_lvl + 2) * 140.0 + r_spec.uniform(5.0, 125.0)
        vit_val = 62.0 + (vit_lvl + 2) * 11.0 + r_spec.uniform(1.0, 9.0)
        labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 45)), round(lab_val, 1)),)
        vitals[ch["vital_primary"]] = ((float(-r_spec.randint(1, 35)), round(vit_val, 1)),)
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 4))]
        add_bg_streams()

    elif fam in ("f5_pair_tree_underpowered", "f5_pair_tree_powered"):
        m1, lab_lvl, pro_s, txt_s = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(_render_concept_note(lex, "c2", txt_s, r_spec, -r_spec.randint(3, 45)))
        lab_val = 100.0 + (lab_lvl + 2) * 140.0 + r_spec.uniform(5.0, 125.0)
        labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 45)), round(lab_val, 1)),)
        if pro_s != 0:
            pv = r_spec.randint(6, 10) if pro_s == 1 else r_spec.randint(0, 4)
            pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 35)), float(pv)),)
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


def _read_numeric_note(law: R10Law, h: PatientHistory, *, is_query: bool) -> tuple[float, float, float, float, float, float]:
    """Deterministically parse all 6 rendered SI numeric values from notes[0] (early) & notes[-1] (recent)."""
    site_key = "q" if is_query else "ctx"
    tbank = (R10_DEV_NUMERIC_TEMPLATES if law.split == "dev" else R10_SEALED_NUMERIC_TEMPLATES)[site_key]
    sorted_notes = sorted(h.notes, key=lambda nt: nt.day)
    assert len(sorted_notes) == 3
    early_nt, rec_nt = sorted_notes[0], sorted_notes[2]

    def extract(note_text: str, templates: tuple[str, ...]) -> str:
        for tmpl in templates:
            pre, post = tmpl.split("{val}")
            m = re.search(re.escape(pre) + r"([0-9]+(?:\.[0-9]+)?\s+[A-Za-z0-9/]+)" + re.escape(post), note_text)
            if m:
                return m.group(1)
        raise RuntimeError(f"Could not parse numeric mention from note: {note_text!r}")

    def to_canon(val_unit: str, u0: str, f0: float, u1: str, f1: float) -> float:
        num_s, unit = val_unit.split(None, 1)
        v = float(num_s)
        if unit == u0:
            return _round_np(v * f0, 6)
        if unit == u1:
            return _round_np(v * f1, 6)
        raise RuntimeError(f"Unexpected unit {unit!r}")

    role_keys = _NUMERIC_ROLE_KEYS[law.split]
    uspecs = _NUMERIC_UNIT_SPEC[law.split]
    out: list[float] = []
    for rk, (u0, f0, u1, f1) in zip(role_keys, uspecs):
        se = extract(early_nt.text, tbank[rk])
        sr = extract(rec_nt.text, tbank[rk])
        out.append(to_canon(se, u0, f0, u1, f1))
        out.append(to_canon(sr, u0, f0, u1, f1))
    return (out[0], out[1], out[2], out[3], out[4], out[5])


def _read_record(
    law: R10Law, manual: np.ndarray | None, h: PatientHistory | None, *, is_query: bool
) -> tuple[int, ...]:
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
        return max(-2, min(2, int((v - 62.0) // 11.0) - 2))

    def lab_tri() -> int:
        v = last_val(h.labs, ch["lab_primary"])
        if v is None:
            return 0
        return 1 if v >= 390.0 else -1

    def vit_bi() -> int:
        v = last_val(h.vitals, ch["vital_primary"])
        assert v is not None
        return 1 if v >= 89.0 else -1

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
        sh = enc_dx_tri() if law.split == "dev" else pro_tri()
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
    if fam == "f4_ric_orthog_bin":
        pts = sorted(h.labs[ch["lab_primary"]], key=lambda p: p[0])
        ld = 1 if (pts[-1][1] - pts[0][1]) >= 0.0 else -1
        if law.split == "dev":
            return (bin_manual(0), _read_concept(lex, "c2", h), vit5(), ld)
        return (bin_manual(0), _read_concept(lex, "c2", h), ld, enc_dx_tri(), pro_tri())
    if fam == "f4_ric_orthog_cont":
        if law.split == "dev":
            return (bin_manual(0), enc_dx_tri(), lab5(), pro_tri())
        return (bin_manual(0), _read_concept(lex, "c6", h), vit5(), enc_dx_tri())
    if fam == "f4_ric_orthog_rmst":
        pro_pres = int(bool(h.pros))
        sig_s = lab_tri() if law.split == "dev" else vit_bi()
        return (bin_manual(0), _read_concept(lex, "c4", h), pro_pres, sig_s)
    if fam in ("f5_tiny_n", "f5_negctrl_small_n_valid_rmst"):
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
    if fam in ("f5_pair_smooth_underpowered", "f5_pair_smooth_powered"):
        return (bin_manual(0), lab5(), vit5(), _read_concept(lex, "c3", h))
    if fam in ("f5_pair_tree_underpowered", "f5_pair_tree_powered"):
        return (bin_manual(0), lab5(), pro_tri(), _read_concept(lex, "c2", h))
    if fam == "f6_wide_rmst":
        return (_read_concept(lex, "c1", h), lab_tri())
    raise ValueError(f"Unhandled family in _read_record: {fam}")


# ---------------------------------------------------------------------------
# Split-Agnostic Paired Numeric-Note Controls (`protocol_r10.md §3.2`)
# ---------------------------------------------------------------------------


def apply_r10_numeric_control(
    study: FactualStudy,
    *,
    law_id: str,
    control_kind: str,
    draw_idx: int,
) -> FactualStudy:
    """Apply deterministic width-preserving digit-blind OR split-separated 12-pool within-unit
    value-randomized ablation control to any Round 10 numeric-note study (split-agnostic!).

    Accepts ``control_kind`` in ``{"digit_blind", "numeric_digit_blind", "value_randomized",
    "numeric_value_rand"}``. Never modifies distractors, boilerplate, unit tokens, A_ctx, or Y_ctx.
    """
    if law_id not in _LAWS_BY_ID:
        raise ValueError(f"Unknown Round 10 law_id: {law_id!r}")
    law = _LAWS_BY_ID[law_id]
    if not law.has_numeric_ablations:
        raise ValueError(f"Law {law_id!r} does not support numeric-note ablation controls")
    if isinstance(draw_idx, (bool, np.bool_)) or not isinstance(draw_idx, Integral) or int(draw_idx) not in law.draws:
        raise ValueError(f"draw_idx must be in {law.draws}, got {draw_idx!r}")
    if study.histories_ctx is None or study.histories_q is None:
        raise ValueError("Numeric-note control requires non-None histories_ctx and histories_q")

    ck = str(control_kind).strip().lower()
    if ck in ("digit_blind", "numeric_digit_blind"):
        mode = "digit_blind"
    elif ck in ("value_randomized", "numeric_value_rand"):
        mode = "value_randomized"
    else:
        raise ValueError(f"Unsupported control_kind: {control_kind!r}")

    tbank_full = R10_DEV_NUMERIC_TEMPLATES if law.split == "dev" else R10_SEALED_NUMERIC_TEMPLATES
    role_keys = _NUMERIC_ROLE_KEYS[law.split]

    def _transform_split(
        hs: tuple[PatientHistory, ...], *, is_q: bool
    ) -> tuple[PatientHistory, ...]:
        tb = tbank_full["q" if is_q else "ctx"]
        # Measurement visits are sorted index 0 (early) and 2 (recent); index 1 is interim boilerplate!
        if mode == "digit_blind":
            out_hs: list[PatientHistory] = []
            for h in hs:
                snotes = sorted(h.notes, key=lambda nt: nt.day)
                assert len(snotes) == 3
                new_notes: list[PatientNote] = []
                for n_idx, nt in enumerate(snotes):
                    if n_idx == 1:
                        new_notes.append(nt)
                        continue
                    spans: list[tuple[int, int, str]] = []
                    for rk in role_keys:
                        matched_rk = False
                        for tm in tb[rk]:
                            pre, post = tm.split("{val}")
                            pat = re.escape(pre) + r"([0-9]+(?:\.[0-9]+)?)\s+([A-Za-z0-9/]+)" + re.escape(post)
                            for m in re.finditer(pat, nt.text):
                                spans.append((m.start(1), m.end(1), "0.00"))
                                matched_rk = True
                        if not matched_rk:
                            raise RuntimeError(f"Missing numeric slot {rk!r} in {law_id} is_q={is_q}")
                    txt = nt.text
                    for st_p, en_p, rep in sorted(spans, key=lambda x: x[0], reverse=True):
                        txt = txt[:st_p] + rep + txt[en_p:]
                    new_notes.append(PatientNote(nt.day, nt.note_type, txt))
                out_hs.append(
                    PatientHistory(
                        notes=tuple(new_notes),
                        labs=h.labs,
                        vitals=h.vitals,
                        pros=h.pros,
                        encounters=h.encounters,
                    )
                )
            return tuple(out_hs)

        # Within-unit value randomization: strictly split-separated 12-pool canonical permutation!
        ctrl_root = _DEV_ROOT if law.split == "dev" else _SEALED_ROOT
        rng_p = np.random.default_rng(
            np.random.SeedSequence([*ctrl_root, int(law.stream), int(draw_idx), 1 if is_q else 0, 9137])
        )
        slot_records: list[list[dict[int, tuple[str, str, list[tuple[int, int]]]]]] = []
        units_per_role: list[set[str]] = [set(), set(), set()]
        for h in hs:
            snotes = sorted(h.notes, key=lambda nt: nt.day)
            assert len(snotes) == 3
            p_visits: list[dict[int, tuple[str, str, list[tuple[int, int]]]]] = []
            for nt in (snotes[0], snotes[2]):
                v_roles: dict[int, tuple[str, str, list[tuple[int, int]]]] = {}
                for role_idx, rk in enumerate(role_keys):
                    spans_r: list[tuple[int, int]] = []
                    val_str: str | None = None
                    unit_str: str | None = None
                    for tm in tb[rk]:
                        pre, post = tm.split("{val}")
                        pat = re.escape(pre) + r"([0-9]+(?:\.[0-9]+)?)\s+([A-Za-z0-9/]+)" + re.escape(post)
                        for m in re.finditer(pat, nt.text):
                            spans_r.append((m.start(1), m.end(1)))
                            val_str = m.group(1)
                            unit_str = m.group(2)
                    if not spans_r or val_str is None or unit_str is None:
                        raise RuntimeError(f"Failed to match numeric slot {rk!r} on {law_id} d={draw_idx} is_q={is_q}")
                    units_per_role[role_idx].add(unit_str)
                    v_roles[role_idx] = (val_str, unit_str, spans_r)
                p_visits.append(v_roles)
            slot_records.append(p_visits)

        unit_order = [sorted(us) for us in units_per_role]
        replacements: dict[tuple[int, int, int], str] = {}
        for visit_tag in (0, 1):
            for role_idx in (0, 1, 2):
                for unit_str in unit_order[role_idx]:
                    pool_pidxs = [
                        p_i
                        for p_i in range(len(hs))
                        if slot_records[p_i][visit_tag][role_idx][1] == unit_str
                    ]
                    if not pool_pidxs:
                        continue
                    perm = rng_p.permutation(len(pool_pidxs))
                    orig_vals = [slot_records[p_i][visit_tag][role_idx][0] for p_i in pool_pidxs]
                    for k_pos, p_i in enumerate(pool_pidxs):
                        replacements[(p_i, visit_tag, role_idx)] = orig_vals[int(perm[k_pos])]

        out_hs_vr: list[PatientHistory] = []
        for p_i, h in enumerate(hs):
            snotes = sorted(h.notes, key=lambda nt: nt.day)
            new_notes_vr: list[PatientNote] = []
            for n_idx, nt in enumerate(snotes):
                if n_idx == 1:
                    new_notes_vr.append(nt)
                    continue
                v_tag = 0 if n_idx == 0 else 1
                reps: list[tuple[int, int, str]] = []
                for role_idx in (0, 1, 2):
                    new_val = replacements[(p_i, v_tag, role_idx)]
                    for st_p, en_p in slot_records[p_i][v_tag][role_idx][2]:
                        reps.append((st_p, en_p, new_val))
                txt = nt.text
                for st_p, en_p, new_val in sorted(reps, key=lambda x: x[0], reverse=True):
                    txt = txt[:st_p] + new_val + txt[en_p:]
                new_notes_vr.append(PatientNote(nt.day, nt.note_type, txt))
            out_hs_vr.append(
                PatientHistory(
                    notes=tuple(new_notes_vr),
                    labs=h.labs,
                    vitals=h.vitals,
                    pros=h.pros,
                    encounters=h.encounters,
                )
            )
        return tuple(out_hs_vr)

    h_ctx_new = _transform_split(study.histories_ctx, is_q=False)
    h_q_new = _transform_split(study.histories_q, is_q=True)
    # P0-02: Preserve the EXACT opaque factual study_id (zero intervention-identifying suffix inside FactualStudy!)
    out_study = replace(
        study,
        histories_ctx=h_ctx_new,
        histories_q=h_q_new,
    )
    out_study.validate()
    return out_study


# ---------------------------------------------------------------------------
# Split Sampling, Observations, & Study Assembly
# ---------------------------------------------------------------------------


def _sample_observations(
    law: R10Law, i: int, a: np.ndarray, a0: _Arm, a1: _Arm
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


def _extract_concept_labels(law: R10Law, cells: np.ndarray) -> dict[str, np.ndarray] | None:
    col_map: dict[str, tuple[str, int]] = {
        "f1_skewed_bin": ("c1", 4),
        "f1_hetero_heavy_cont": ("c2", 4),
        "f1_crossing_rmst": ("c4", 3),
        "f2_capture_shift_unseen": ("c3", 2),
        "f4_ric_orthog_bin": ("c2", 1),
        "f4_ric_orthog_rmst": ("c4", 1),
        "f5_tiny_n": ("c1", 2),
        "f5_negctrl_small_n_valid_rmst": ("c1", 2),
        "f5_ess_collapse": ("c6", 2),
        "f5_negctrl_supported_overlap": ("c6", 2),
        "f5_pair_smooth_underpowered": ("c3", 3),
        "f5_pair_smooth_powered": ("c3", 3),
        "f5_pair_tree_underpowered": ("c2", 3),
        "f5_pair_tree_powered": ("c2", 3),
    }
    if law.family_id == "f4_ric_orthog_cont" and law.split == "sealed_eval":
        col_map["f4_ric_orthog_cont"] = ("c6", 1)
    if law.family_id not in col_map:
        return None
    cname, cidx = col_map[law.family_id]
    vals = cells[:, cidx]
    if set(np.unique(vals).tolist()) <= {-1, 1}:
        return {cname: (vals == 1).astype(np.int64)}
    return None


def _draw(law: R10Law, i: int) -> tuple[FactualStudy, OracleTruth]:
    ref = _reference(law)
    identifier = f"r10_{_rng(law, i, 'study', 'id').bytes(10).hex()}"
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
        exact_null = False

    elif _is_continuous_numeric_family(law.family_id):
        raw_ctx, u_ctx = _draw_numeric_values(law.split, law.n_ctx, _rng(law, i, "context", "census"))
        canon_ctx = np.zeros((law.n_ctx, 6), dtype=np.float64)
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

        canon_q = np.zeros((law.n_q, 6), dtype=np.float64)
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
        "cate_structure": law.cate_structure,
        "numeric_control_family": law.family_id if law.has_numeric_ablations else None,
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

    tier = "adv_r10_dev" if law.split == "dev" else "adv_r10_sealed"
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


def _law_commit_sha(law: R10Law) -> str:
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
    lex_ctx = R10_DEV_CTX_LEXICON if split == "dev" else R10_SEALED_CTX_LEXICON
    lex_q = R10_DEV_Q_LEXICON if split == "dev" else R10_SEALED_Q_LEXICON
    num_t = R10_DEV_NUMERIC_TEMPLATES if split == "dev" else R10_SEALED_NUMERIC_TEMPLATES
    bp = R10_DEV_BOILERPLATE if split == "dev" else R10_SEALED_BOILERPLATE
    manifest = {
        "version": "round10-adversarial-healthcare-v1-m1",
        "tier": "adv_r10_dev" if split == "dev" else "adv_r10_sealed",
        "split": split,
        "draws": _DEV_DRAWS if split == "dev" else _SEALED_DRAWS,
        "laws": [
            {
                **asdict(law),
                "has_numeric_ablations": law.has_numeric_ablations,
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
            "steep_wave": _STEEP_WAVE_CFG[split],
            "student_df": _STUDENT_DF_DEV if split == "dev" else _STUDENT_DF_SEALED,
            "reference_mc_n": _N_REF_MC,
            "vocabulary_sha256": _sha(
                (
                    lex_ctx,
                    lex_q,
                    bp,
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


def compute_r10_dev_manifest() -> dict[str, Any]:
    return _compute_manifest("dev")


def compute_r10_sealed_eval_manifest() -> dict[str, Any]:
    return _compute_manifest("sealed_eval")
