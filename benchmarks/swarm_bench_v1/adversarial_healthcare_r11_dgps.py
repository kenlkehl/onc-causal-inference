"""Round 11 Adversarial Healthcare Benchmark Suite (`adv_r11_dev` and `adv_r11_sealed`).

Provides two strictly disjoint, leak-free 34-law synthetic causal inference suites:
  - ``adv_r11_dev``: 34 laws x 4 independent draws (136 factual dev studies + 32 paired
    numeric-note ablation controls across 4 numeric laws = 168 candidate dev jobs;
    iterative development & ablations).
  - ``adv_r11_sealed``: 34 strictly disjoint, structurally distinct laws x 8 independent
    draws (272 factual sealed studies + 64 paired numeric-note candidate controls +
    272 ``v35_base`` + 272 promoted default ``round10_unified`` = 880 canonical sealed
    jobs; locked for one-shot frozen prospective evaluation; ZERO estimator runs prior
    to unanimous freeze sign-off and coordinator ``[UNSEAL_AUTHORIZED]``).

Design & Anti-Shortcut Guarantees (Round 11 M1):
  1. Full coverage across ALL 7 stress families (F1..F7), ALL 6 clinical streams
     (longitudinal 3- & 4-note copy-forward boilerplate text + mixed-SI AND single-unit
     paraphrase-fragmented numeric prose, dated encounters, longitudinal vitals & labs,
     PROs, optional ``X_manual``), ALL 3 outcome types (``binary``, ``continuous``,
     ``rmst``), ALL carry-over Round 10 blind stress regimes, AND 4 fresh Round 11
     multimodal clinical stress laws:
       - ``f3_numeric_single_unit`` (``numeric_unit_regime="single_unit"``): 3 brand-new
         single-unit physical analytes rendered across 6 patient-disjoint clinical
         paraphrase styles (``pco == 0`` within patient, exact 0.0 paraphrase-label
         correlation with ``(A, Y(0), Y(1), CATE)``), natively parsed by BOTH R9 and R10
         ``neural_numeric``, driven by a globally ``C^infinity`` 3-branch decade-crossing
         odd-quintic fold-change wave (exact algebraic ``R^2_Bayes === 0.0`` under
         decimal-blind, digit-blind, visit-swap/unordered, and single-visit subfields;
         exact analytic population ATE ``mc_se == 0.0``).
       - ``f7_copyforward_confound``: 4 longitudinal pre-index notes where notes 1-3
         carry verbatim repeated boilerplate + stale concept ``c2`` and note 4 introduces
         a late-arriving confounding reversal ``c6`` (``|Bias|/EIF_SE >= 7.0``).
       - ``f7_infocens_longit_num_rmst``: 3 dated longitudinal lab & vital trajectory
         visits driving both hazards and arm-dependent informative right-censoring under
         exact ``C _|_ T | (X_visible, A)`` (``inf_x G_a(H^-|x) >= 0.16``, 0 Gate I5
         triggers across 200x5 folds).
       - ``f7_partial_obs_positivity_wall``: bounded ``binary`` cross-modal
         ``(lab_hi == 1) & (enc_flag == 1)`` structural positivity wall (``>= 220`` wall
         rows across every 5-fold training complement, sharp stratified bound strictly
         excluding 0) under ~25% whole-modality missingness on non-wall notes & PROs
         strictly independent of the wall mask.
       - ``f5_rmst_followup_wall``: censoring cutoff strictly OFF the legacy ``4/32``
         dyadic grid (``0.08 <= W*/W_M <= 0.13``, ``>= 40`` affected-arm wall rows).
  2. ZERO minimal-pair single-word substitution tables: every ``(negated_absent,
     affirmed_active)`` pair differs in ``>= 3`` words while maintaining exact
     character-length, ordered word-length, punctuation, capitalization, and total +
     per-word local-tokenizer subtoken parity across ALL 50 pinned local HuggingFace
     tokenizer configurations (35 unique primaries), 0% polarity-word / 4-gram / code /
     SI-unit overlap against ALL 11 prior suites (R1..R10 + Power) and dev <-> sealed,
     and strong frozen ``TinyOncBERT`` CTX -> Q transfer.
  3. Split-agnostic ``apply_r11_numeric_control`` supports ALL 4 numeric laws (12 pools
     on mixed-SI laws; 6 pools on single-unit law), preserving the EXACT opaque factual
     ``study.study_id`` (``r11_<20hex>``) and all non-measurement fields byte-for-byte.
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
    "R11_DEV_BOILERPLATE",
    "R11_DEV_CTX_LEXICON",
    "R11_DEV_NUMERIC_TEMPLATES",
    "R11_DEV_Q_LEXICON",
    "R11_DEV_SINGLE_UNIT_TEMPLATES",
    "R11_SEALED_BOILERPLATE",
    "R11_SEALED_CTX_LEXICON",
    "R11_SEALED_NUMERIC_TEMPLATES",
    "R11_SEALED_Q_LEXICON",
    "R11_SEALED_SINGLE_UNIT_TEMPLATES",
    "R11Law",
    "apply_r11_numeric_control",
    "compute_r11_dev_manifest",
    "compute_r11_sealed_eval_manifest",
    "compute_r11_sealed_manifest",
    "get_adversarial_healthcare_r11_dev_laws",
    "get_adversarial_healthcare_r11_sealed_eval_laws",
    "get_adversarial_healthcare_r11_sealed_laws",
]

SplitType = Literal["dev", "sealed_eval"]

_DEV_DRAWS = tuple(range(4))
_SEALED_DRAWS = tuple(range(8))

# 100% fresh RNG roots disjoint from all prior rounds R1..R10 & Power
_DEV_ROOT = (7419283651, 8520394762, 9631405873, 111000501)
_SEALED_ROOT = (3148295764, 4259306875, 5360417986, 112000602)
_CONTROL_SALT = 11273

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

# Off-grid survival horizons & censoring schedules (disjoint from R1..R10 AND strictly off k/8 & k/32 grid!)
# dev:    c1/H = 72/420 = 0.171429 (32*c1/H = 5.486 -> maximally off 1/32 grid!)
# sealed: c1/H = 59/340 = 0.173529 (32*c1/H = 5.553 -> maximally off 1/32 grid!)
_SURV_CFG = {
    "dev": {
        "horizon": 420.0,
        "assess": (46.0, 134.0, 248.0, 362.0),
        "censor": (72.0, 186.0, 304.0),
    },
    "sealed_eval": {
        "horizon": 340.0,
        "assess": (36.0, 108.0, 198.0, 286.0),
        "censor": (59.0, 148.0, 242.0),
    },
}

_STUDENT_DF_DEV = 6
_STUDENT_DF_SEALED = 8
_N_REF_MC = 250_000

_TRUNC_LO = -3.5
_TRUNC_HI = 3.5
_F_LO = float(ndtr(_TRUNC_LO))
_F_HI = float(ndtr(_TRUNC_HI))

# Wide panel configurations (ALL dimensions exact multiples of block size -> equalized block degrees!)
_WIDE_CFG = {
    "dev": {
        "d_cont": 240,
        "d_bin": 252,
        "d_rmst": 240,
        "d_dense": 234,  # 13 blocks x 18 cols
        "block": 12,
        "dense_block": 18,
        "dense_active_blocks": 3,  # 54 active cols across 3 blocks
        "rho": 0.44,
        "p_miss": 0.08,
        "n_active_cont": 5,
        "n_active_bin": 5,
        "n_active_rmst": 6,
    },
    "sealed_eval": {
        "d_cont": 276,
        "d_bin": 264,
        "d_rmst": 252,
        "d_dense": 288,  # 12 blocks x 24 cols
        "block": 12,
        "dense_block": 24,
        "dense_active_blocks": 3,  # 72 active cols across 3 blocks
        "rho": 0.51,
        "p_miss": 0.06,
        "n_active_cont": 5,
        "n_active_bin": 5,
        "n_active_rmst": 6,
    },
}

_SMALL_MANUAL_CFG = {
    "dev": {"d": 15},
    "sealed_eval": {"d": 17},
}

# Globally C^infinity Rational Odd-Quintic 6-Lock Canonical-SI Fold-Change Wave parameters:
#   q(w) = w^3 * (w^2 - c_star^2) / (c_star^4 + beta * w^4)  (analytic everywhere; q'(0) = q''(0) = 0)
#   psi_j(u) = tanh(gamma * q(u / L_j)) * exp(-alpha * (1 / (1 - 4*u^2) - 1)) on |u| < 0.50
#   (analytic C^infinity zero extension on |u| >= 0.50; IEEE-754 underflow guard at 1 - 4*u^2 > 1e-4, strictly
#   outside the mantissa ratio support |u| <= L_j <= 0.27 < 0.499975 where the analytic bump is < 1e-300).
# Tuple: (gamma, scale, c_star, bump_alpha, beta)
_STEEP_WAVE_CFG: dict[str, tuple[float, float, float, float, float]] = {
    "dev": (280.0, 1.50, 0.3245, 0.10, 12.0),
    "sealed_eval": (268.0, 1.48, 0.3250, 0.10, 12.0),
}

# Globally C^infinity 3-Branch Decade-Crossing Rational Odd-Quintic Single-Unit Fold-Change Wave parameters:
#   Combined with discrete symmetric constant-leading-digit grids (leading_digit === 1, str_len === 4,
#   exact zero B=0/B=1 rounding asymmetry), the digit-swap involution tau_dig fixes the ENTIRE joint
#   surface sigma-algebra G_surface = sigma((ld, dec_pos, str_len, n_int, unit_cat, paraphrase)_{j=1}^3),
#   yielding exact algebraic R^2_Bayes === 0.0 across ALL 5 targets (e*, mu0*, mu1*, mu_mean*, tau*)!
_SINGLE_UNIT_WAVE_CFG: dict[str, dict[str, Any]] = {
    "dev": {
        "gamma": 280.0,
        "scale": 1.50,
        "c_star": 0.3245,
        "bump_alpha": 0.10,
        "beta": 12.0,
    },
    "sealed_eval": {
        "gamma": 268.0,
        "scale": 1.48,
        "c_star": 0.3250,
        "bump_alpha": 0.10,
        "beta": 12.0,
    },
}


# ---------------------------------------------------------------------------
# Strictly Disjoint Multi-Word Paraphrased Clinical Lexicons (ZERO Minimal-Pair Tables!)
# DEV:    Dermatology / Ophthalmology / Gastroenterology (36 fresh polarity words)
# SEALED: Orthopedics / Urology / Vascular / Otolaryngology (36 fresh polarity words)
# ---------------------------------------------------------------------------


def _make_multiword_concept_slots(
    neg_words: tuple[str, str, str],
    pos_words: tuple[str, str, str],
    templates: tuple[str, ...],
) -> tuple[dict[str, str], ...]:
    return tuple(
        {"negated_absent": t.format(*neg_words), "affirmed_active": t.format(*pos_words)}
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
    "c1": _make_multiword_concept_slots(
        ("aid", "help", "balance"),
        ("cut", "scar", "pressed"),
        (
            "Dermal epidermal fold gave {0} with {1} skin {2} today.",
            "Facial sebaceous zone gave {0} with {1} coat {2} today.",
            "Palmar barrier layer gave {0} with {1} heel {2} today.",
            "Scalp follicular rim gave {0} with {1} nail {2} today.",
        ),
    ),
    "c2": _make_multiword_concept_slots(
        ("lit", "beam", "green"),
        ("dim", "mist", "black"),
        (
            "Corneal fovea lens stayed {0} with {1} under {2} field.",
            "Retinal macula disc stayed {0} with {1} under {2} glare.",
            "Vitreous sclera dome stayed {0} with {1} under {2} angle.",
            "Iris anterior chamber stayed {0} with {1} under {2} sweep.",
        ),
    ),
    "c3": _make_multiword_concept_slots(
        ("yes", "rise", "start"),
        ("not", "fall", "close"),
        (
            "Gastric antral sweep said {0} with {1} into {2} phase.",
            "Duodenal pyloric ring said {0} with {1} into {2} stage.",
            "Esophageal cardia band said {0} with {1} into {2} cycle.",
            "Colonic mucosal arch said {0} with {1} into {2} track.",
        ),
    ),
    "c4": _make_multiword_concept_slots(
        ("gold", "guide", "essential"),
        ("bare", "split", "exception"),
        (
            "Villous enteric crest stayed {0} with {1} while {2} onsite.",
            "Ileal mucosal ridge stayed {0} with {1} while {2} onsite.",
            "Gastric fundal fold stayed {0} with {1} while {2} onsite.",
            "Jejunal brush margin stayed {0} with {1} while {2} onsite.",
        ),
    ),
    "c5": _make_three_state_multiword_slots(
        ("pro", "keep", "ensure"),
        ("off", "lock", "except"),
        (
            (
                "Body fold line {0} {1} with {2} area check.",
                "Page data code map file from reader card print.",
            ),
            (
                "Face back site {0} {1} near {2} form entry.",
                "Mail room list key note over server name table.",
            ),
            (
                "Food hand wall {0} {1} into {2} path scale.",
                "Copy text item bar home upon window port label.",
            ),
            (
                "Head skin part {0} {1} over {2} unit space.",
                "Date term info box bank from street town clock.",
            ),
        ),
    ),
    "c6": _make_multiword_concept_slots(
        ("top", "life", "ability"),
        ("raw", "hole", "closure"),
        (
            "Cutaneous graft vigor kept {0} skin {1} with {2} today.",
            "Ocular corneal energy kept {0} lens {1} with {2} today.",
            "Enteric lining stamina kept {0} wall {1} with {2} today.",
            "Mucosal healing poise kept {0} tone {1} with {2} today.",
        ),
    ),
}

_DEV_CTX_LOCAL_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_multiword_concept_slots(
        ("aid", "help", "balance"),
        ("cut", "scar", "pressed"),
        (
            "Dermatology ward check gave {0} with {1} skin {2} today.",
            "Cutaneous clinic review gave {0} with {1} coat {2} today.",
        ),
    ),
    "c2": _make_multiword_concept_slots(
        ("lit", "beam", "green"),
        ("dim", "mist", "black"),
        (
            "Ophthalmic clinic scan stayed {0} with {1} under {2} angle.",
            "Optometry suite mirror stayed {0} with {1} under {2} field.",
        ),
    ),
    "c3": _make_multiword_concept_slots(
        ("yes", "rise", "start"),
        ("not", "fall", "close"),
        (
            "Endoscopy ward review said {0} with {1} into {2} phase.",
            "Digestive suite notes said {0} with {1} into {2} stage.",
        ),
    ),
    "c4": _make_multiword_concept_slots(
        ("gold", "guide", "essential"),
        ("bare", "split", "exception"),
        (
            "Endoscopy lumen audit stayed {0} with {1} while {2} onsite.",
            "Bowel clinic imaging stayed {0} with {1} while {2} onsite.",
        ),
    ),
    "c5": _make_three_state_multiword_slots(
        ("pro", "keep", "ensure"),
        ("off", "lock", "except"),
        (
            (
                "Face fold base {0} {1} near {2} site group.",
                "Card file date web plan over layout room board.",
            ),
            (
                "Back hand edge {0} {1} with {2} zone track.",
                "Note mail code box task into client town store.",
            ),
        ),
    ),
    "c6": _make_multiword_concept_slots(
        ("top", "life", "ability"),
        ("raw", "hole", "closure"),
        (
            "Ward cutaneous audit kept {0} skin {1} with {2} today.",
            "Suite digestive audit kept {0} wall {1} with {2} today.",
        ),
    ),
}

_DEV_Q_LOCAL_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_multiword_concept_slots(
        ("aid", "help", "balance"),
        ("cut", "scar", "pressed"),
        (
            "Branch skin triage gave {0} with {1} skin {2} today.",
            "Suburban dermis audit gave {0} with {1} coat {2} today.",
        ),
    ),
    "c2": _make_multiword_concept_slots(
        ("lit", "beam", "green"),
        ("dim", "mist", "black"),
        (
            "Branch eye check stayed {0} with {1} under {2} angle.",
            "Suburban optic probe stayed {0} with {1} under {2} field.",
        ),
    ),
    "c3": _make_multiword_concept_slots(
        ("yes", "rise", "start"),
        ("not", "fall", "close"),
        (
            "Branch bowel screen said {0} with {1} into {2} phase.",
            "Suburban gut check said {0} with {1} into {2} stage.",
        ),
    ),
    "c4": _make_multiword_concept_slots(
        ("gold", "guide", "essential"),
        ("bare", "split", "exception"),
        (
            "Branch lumen check stayed {0} with {1} while {2} onsite.",
            "Suburban bowel probe stayed {0} with {1} while {2} onsite.",
        ),
    ),
    "c5": _make_three_state_multiword_slots(
        ("pro", "keep", "ensure"),
        ("off", "lock", "except"),
        (
            (
                "Head fold band {0} {1} upon {2} edge angle.",
                "List form date map card from format park table.",
            ),
            (
                "Foot skin path {0} {1} into {2} side range.",
                "Code home info bar file over region city clock.",
            ),
        ),
    ),
    "c6": _make_multiword_concept_slots(
        ("top", "life", "ability"),
        ("raw", "hole", "closure"),
        (
            "Branch dermal check kept {0} skin {1} with {2} today.",
            "Suburban bowel check kept {0} wall {1} with {2} today.",
        ),
    ),
}

R11_DEV_CTX_LEXICON: dict[str, Any] = {
    "site_tag": "r11_dev_ctx_clinic",
    "note_types": (
        "dermatology_progress_note",
        "ophthalmology_exam_log",
        "endoscopy_consult_sheet",
        "cutaneous_intake_digest",
    ),
    "filler": (
        "Dermatology clerk verified sunscreen handout packet beside west reception desk.",
        "Optometry technician calibrated retinal camera stool before morning clinic arrival.",
        "Endoscopy scheduler confirmed prep brochure pickup outside ambulatory suite doorway.",
        "Cutaneous nurse updated emergency contact surname inside outpatient intake folder.",
        "Visiting spouse collected validated garage voucher near mezzanine elevator lobby.",
        "Ophthalmic aide photocopied eyeglass prescription card for chart attachment.",
        "Gastroenterology receptionist confirmed afternoon courier parcel near nurses station.",
        "Clinic archivist uploaded scanned outside biopsy slide receipt into digital vault.",
        "Check out coordinator handed over printed parking validation slip before exit.",
        "Routine tetanus booster year was confirmed inside municipal immunization database.",
    ),
    "concept_slots": {k: _DEV_SHARED_SLOTS[k] + _DEV_CTX_LOCAL_SLOTS[k] for k in _DEV_SHARED_SLOTS},
}

R11_DEV_Q_LEXICON: dict[str, Any] = {
    "site_tag": "r11_dev_q_branch",
    "note_types": (
        "branch_dermis_entry",
        "satellite_optic_log",
        "community_gi_memo",
        "suburban_skin_sheet",
    ),
    "filler": (
        "Branch receptionist distributed emollient sample booklet near suburban lobby counter.",
        "Satellite optician adjusted chin rest pad prior to afternoon vision exam.",
        "Community bowel scheduler confirmed fasting envelope pickup beside front awning.",
        "Regional triage clerk updated secondary household mobile number in digital chart.",
        "Accompanying friend photographed building floor directory outside ground stairwell.",
        "Suburban vision aide verified optical insurance card inside regional intake file.",
        "Outpatient gut navigator confirmed morning shuttle departure along curb lane.",
        "Records technician imported external colonoscopy thumbnail into community archive.",
        "Front desk assistant printed large typeface follow up card before checkout.",
        "Annual varicella vaccine history was matched against county health ledger.",
    ),
    "concept_slots": {k: _DEV_SHARED_SLOTS[k] + _DEV_Q_LOCAL_SLOTS[k] for k in _DEV_SHARED_SLOTS},
}

R11_DEV_BOILERPLATE: dict[str, tuple[str, ...]] = {
    "ctx": (
        "Dermatology continuity header confirms privacy consent plus quarterly pharmacy review. Cutaneous clinic onboarding stays verbatim across visits.",
        "Ophthalmology care block documents optometrist letters alongside yearly optical screening reminders. Eye clinic attestation persists verbatim across entries.",
        "Gastroenterology continuity preface summarizes specimen routing plus scheduled ambulatory prep instructions. Digestive intake overview stays verbatim from intake.",
        "Cutaneous navigation summary confirms interpreter request log plus desk verification steps. Outpatient registration checklist persists verbatim into chart.",
        "Ophthalmic surveillance header notes pharmacy routing plus afternoon callback scheduling window. Clerical onboarding text stays identically across visits.",
        "Endoscopy governance footer lists verified consent archival plus video fallback notice. Continuity block carried forward verbatim across encounters.",
    ),
    "q": (
        "Branch skin header certifies signed consent plus local specimen courier rules. Clerical onboarding text persists identically from earlier review.",
        "Suburban vision block logs community optometrist notes alongside yearly eye reminder. Optical clinic attestation stays archived in steady archival state.",
        "Community digestive preamble confirms neighborhood dispensary routing plus bowel prep checklist. Continuity overview retained unaltered between followups.",
        "Regional dermis header summarizes accessibility preferences plus quarterly scheduling cadence. Outpatient navigation text stays preserved verbatim inside dossier.",
        "Satellite eye header records afternoon callback notice plus specimen processing steps. Registration summary persists identically from prior regional entry.",
        "Suburban endoscopy block documents archived privacy form plus video fallback steps. Continuity wording retained unaltered during clinic reviews.",
    ),
}

_SEALED_SHARED_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_multiword_concept_slots(
        ("win", "peak", "super"),
        ("rot", "down", "blast"),
        (
            "Lumbar vertebral disc reached {0} with {1} bone {2} poise.",
            "Femoral acetabular hip reached {0} with {1} arch {2} poise.",
            "Rotator shoulder cuff reached {0} with {1} grip {2} poise.",
            "Meniscal patellar pad reached {0} with {1} heel {2} poise.",
        ),
    ),
    "c2": _make_multiword_concept_slots(
        ("fix", "join", "equal"),
        ("bug", "away", "blank"),
        (
            "Ureteral bladder neck kept {0} to {1} with {2} pace.",
            "Prostatic urethral duct kept {0} to {1} with {2} pace.",
            "Pelvic detrusor muscle kept {0} to {1} with {2} pace.",
            "Vesical trigone lining kept {0} to {1} with {2} pace.",
        ),
    ),
    "c3": _make_multiword_concept_slots(
        ("ace", "bold", "worth"),
        ("flu", "late", "aging"),
        (
            "Carotid brachial pulse gave {0} with {1} wave {2} tone.",
            "Popliteal pedal artery gave {0} with {1} beat {2} tone.",
            "Femoral venous valve gave {0} with {1} pump {2} tone.",
            "Radial arterial lumen gave {0} with {1} sway {2} tone.",
        ),
    ),
    "c4": _make_multiword_concept_slots(
        ("sun", "near", "first"),
        ("odd", "left", "final"),
        (
            "Cochlear tympanic drum felt {0} with {1} ring {2} echo.",
            "Vestibular mastoid canal felt {0} with {1} reed {2} echo.",
            "Sinonasal turbinate wall felt {0} with {1} reed {2} echo.",
            "Laryngeal vocal cord felt {0} with {1} ring {2} echo.",
        ),
    ),
    "c5": _make_three_state_multiword_slots(
        ("use", "real", "public"),
        ("ban", "mock", "secret"),
        (
            (
                "Arch cord stem {0} {1} with {2} flow check.",
                "Team work role log sign from margin road board.",
            ),
            (
                "Body chin root {0} {1} onto {2} pace score.",
                "Grid link star map news over module camp clock.",
            ),
            (
                "Fore foot wall {0} {1} into {2} rate phase.",
                "Wall mark item box door upon option land table.",
            ),
            (
                "Core tail stem {0} {1} over {2} wave range.",
                "Time path copy tag card from source shop store.",
            ),
        ),
    ),
    "c6": _make_multiword_concept_slots(
        ("fun", "love", "begin"),
        ("die", "lies", "ended"),
        (
            "Orthopedic gait stride kept {0} with {1} to {2} walk.",
            "Vascular ankle vigor kept {0} with {1} to {2} walk.",
            "Urologic pelvic calm kept {0} with {1} to {2} rest.",
            "Auditory balance grace kept {0} with {1} to {2} rest.",
        ),
    ),
}

_SEALED_CTX_LOCAL_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_multiword_concept_slots(
        ("win", "peak", "super"),
        ("rot", "down", "blast"),
        (
            "Orthopedic pavilion exam reached {0} with {1} bone {2} poise.",
            "Spine center rounds reached {0} with {1} arch {2} poise.",
        ),
    ),
    "c2": _make_multiword_concept_slots(
        ("fix", "join", "equal"),
        ("bug", "away", "blank"),
        (
            "Urology pavilion log kept {0} to {1} with {2} pace.",
            "Bladder center sheet kept {0} to {1} with {2} pace.",
        ),
    ),
    "c3": _make_multiword_concept_slots(
        ("ace", "bold", "worth"),
        ("flu", "late", "aging"),
        (
            "Vascular pavilion scan gave {0} with {1} wave {2} tone.",
            "Artery center audit gave {0} with {1} beat {2} tone.",
        ),
    ),
    "c4": _make_multiword_concept_slots(
        ("sun", "near", "first"),
        ("odd", "left", "final"),
        (
            "Auditory pavilion test felt {0} with {1} ring {2} echo.",
            "Sinus center scope felt {0} with {1} reed {2} echo.",
        ),
    ),
    "c5": _make_three_state_multiword_slots(
        ("use", "real", "public"),
        ("ban", "mock", "secret"),
        (
            (
                "Back arch stem {0} {1} from {2} site group.",
                "Work task role set plan over system road table.",
            ),
            (
                "Foot cord edge {0} {1} with {2} zone track.",
                "Case unit star pin note into worker mill store.",
            ),
        ),
    ),
    "c6": _make_multiword_concept_slots(
        ("fun", "love", "begin"),
        ("die", "lies", "ended"),
        (
            "Pavilion orthopedic check kept {0} with {1} to {2} walk.",
            "Center vascular review kept {0} with {1} to {2} rest.",
        ),
    ),
}

_SEALED_Q_LOCAL_SLOTS: dict[str, tuple[dict[str, str], ...]] = {
    "c1": _make_multiword_concept_slots(
        ("win", "peak", "super"),
        ("rot", "down", "blast"),
        (
            "Annex bone intake reached {0} with {1} bone {2} poise.",
            "County spine triage reached {0} with {1} arch {2} poise.",
        ),
    ),
    "c2": _make_multiword_concept_slots(
        ("fix", "join", "equal"),
        ("bug", "away", "blank"),
        (
            "Annex bladder review kept {0} to {1} with {2} pace.",
            "County urology log kept {0} to {1} with {2} pace.",
        ),
    ),
    "c3": _make_multiword_concept_slots(
        ("ace", "bold", "worth"),
        ("flu", "late", "aging"),
        (
            "Annex vessel screen gave {0} with {1} wave {2} tone.",
            "County artery check gave {0} with {1} beat {2} tone.",
        ),
    ),
    "c4": _make_multiword_concept_slots(
        ("sun", "near", "first"),
        ("odd", "left", "final"),
        (
            "Annex ear check felt {0} with {1} ring {2} echo.",
            "County throat scope felt {0} with {1} reed {2} echo.",
        ),
    ),
    "c5": _make_three_state_multiword_slots(
        ("use", "real", "public"),
        ("ban", "mock", "secret"),
        (
            (
                "Head arch band {0} {1} upon {2} edge bound.",
                "View mark sign key card from letter park board.",
            ),
            (
                "Foot hind path {0} {1} into {2} side range.",
                "Team plan role web file over market shop clock.",
            ),
        ),
    ),
    "c6": _make_multiword_concept_slots(
        ("fun", "love", "begin"),
        ("die", "lies", "ended"),
        (
            "Annex orthopedic audit kept {0} with {1} to {2} walk.",
            "County vascular triage kept {0} with {1} to {2} rest.",
        ),
    ),
}

R11_SEALED_CTX_LEXICON: dict[str, Any] = {
    "site_tag": "r11_sealed_ctx_pavilion",
    "note_types": (
        "orthopedic_rounds_note",
        "urology_clinic_sheet",
        "vascular_duplex_log",
        "otology_consult_digest",
    ),
    "filler": (
        "Orthopedic clerk confirmed crutch fitting bay outside north clinic corridor.",
        "Urology intake aide stocked sterile specimen cup tray before morning rounds.",
        "Vascular technologist warmed ultrasound gel bottle beside duplex exam table.",
        "Otolaryngology registrar verified hearing aid battery booklet at lobby desk.",
        "Accompanying relative requested printed cafeteria hours near atrium skylight.",
        "Pavilion scheduler confirmed winter snow closure text alert inside chart.",
        "Archive technician imported outside radiograph disc into consortium vault.",
        "Clinic host verified wheelchair ramp escort availability near main entrance.",
        "Discharge aide handed over laminated brace care sheet before departure.",
        "Historical polio vaccine entry matched inside district epidemiology archive.",
    ),
    "concept_slots": {k: _SEALED_SHARED_SLOTS[k] + _SEALED_CTX_LOCAL_SLOTS[k] for k in _SEALED_SHARED_SLOTS},
}

R11_SEALED_Q_LEXICON: dict[str, Any] = {
    "site_tag": "r11_sealed_q_annex",
    "note_types": (
        "annex_ortho_entry",
        "county_urology_memo",
        "affiliate_vessel_sheet",
        "district_ent_log",
    ),
    "filler": (
        "Annex front desk checked walking boot strap inventory near east doorway.",
        "County urology aide verified ultrasound bladder probe cover before afternoon clinic.",
        "Affiliate vessel nurse checked compression stocking sizing chart beside exam door.",
        "District ear clinic assistant printed speech clinic directions at front counter.",
        "Visiting cousin collected campus bus timetable near annex courtyard bench.",
        "County registrar confirmed paperless billing delivery option inside network chart.",
        "Digital clerk uploaded outside angiogram report into affiliate records folder.",
        "Lobby volunteer directed patient toward ground floor elevator alcove smoothly.",
        "Check out clerk provided large print orthopedic exercise flyer before exit.",
        "Routine measles booster documentation was verified inside county immunization vault.",
    ),
    "concept_slots": {k: _SEALED_SHARED_SLOTS[k] + _SEALED_Q_LOCAL_SLOTS[k] for k in _SEALED_SHARED_SLOTS},
}

R11_SEALED_BOILERPLATE: dict[str, tuple[str, ...]] = {
    "ctx": (
        "Pavilion orthopedic heading certifies signed release plus quarterly brace audit. Musculoskeletal clerical attestation endures unmodified through ambulatory visits.",
        "Urology clinic header summarizes referring clinician updates alongside yearly screening notice. Clerical onboarding checklist holds static during specialty logs.",
        "Vascular specialty briefing records delivery pharmacy plus standard duplex prep workflow. Continuity block repeats unchanged from earlier pavilion encounter.",
        "Otolaryngology continuity intro confirms web enrollment plus scheduled auditory surveillance. Clerical intake statement remains archived unaltered in chart.",
        "Musculoskeletal care preface documents exam bay readiness plus interpreter roster. Privacy acknowledgment plus registration check endure unmodified through visits.",
        "Consortium vascular footer lists immunization check plus afternoon telephone window. Clerical governance paragraph repeats unchanged throughout longitudinal notes.",
    ),
    "q": (
        "Annex bone rubric validates signed consent plus county laboratory courier policy. Musculoskeletal clerical summary holds static from prior clinic visit.",
        "County urology briefing documents neighborhood clinician notes alongside yearly wellness alert. Subspecialty clerical attestation remains intact during outpatient records.",
        "Affiliate vessel memo confirms dispensary preference plus duplex arrival workflow rules. Recurring boilerplate repeats unchanged through regional ambulatory entries.",
        "District auditory preamble notes portal status plus routine follow up scheduling. Onboarding summary stays preserved unaltered inside current network dossier.",
        "County orthopedic header documents badge verification plus accessible seating readiness. Administrative acknowledgments endure unmodified through steady archival entry.",
        "Affiliate vascular footer summarizes immunization ledger plus midday alert choice. Oversight wording remains retained unaltered through network encounters.",
    ),
}

# ---------------------------------------------------------------------------
# Brand-New Mixed-SI (4 formats/role) & Single-Unit (6 patient-disjoint paraphrases/role) Numeric Templates
# 100% disjoint from R1..R10 + Power AND DEV <-> SEALED AND mixed <-> single!
# ---------------------------------------------------------------------------

R11_DEV_NUMERIC_TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "ctx": {
        "dermal_marker": (
            "Cutaneous assay tray printed dermal biomarker reading: {val} on baseline vial.",
            "Dermatology lab flowsheet logged epidermal marker value = {val} onsite.",
            "Skin pathology dossier captured superficial analyte count at {val} initially.",
            "Biopsy chemistry sheet recorded barrier marker density reaching {val} earlier.",
        ),
        "ionic_flux": (
            "Ophthalmic tear analyzer printed ocular ionic flux: {val} on morning strip.",
            "Eye clinic chemistry log recorded corneal solute shift = {val} onsite.",
            "Corneal fluid dossier captured lacrimal electrolyte rate at {val} initially.",
            "Vision lab bench reported anterior ionic gradient reaching {val} earlier.",
        ),
        "mucosal_dose": (
            "Endoscopy kinetics bench printed mucosal agent loading: {val} preprocedure.",
            "Gastroenterology sheet logged enteric dosing burden = {val} onsite.",
            "Digestive pharmacology file captured luminal drug ratio at {val} initially.",
            "Bowel clinic ledger recorded mucosal compound weight reaching {val} earlier.",
        ),
    },
    "q": {
        "dermal_marker": (
            "Branch skin panel quantified cutaneous biomarker index: {val} upon intake.",
            "Satellite dermatology roster listed epidermal marker level = {val} presently.",
            "Community biopsy log documented superficial analyte quota near {val} lately.",
            "Regional dermis ledger verified barrier marker figure totaling {val} recently.",
        ),
        "ionic_flux": (
            "Branch eye bench quantified ocular ionic score: {val} upon review.",
            "Satellite cornea roster listed lacrimal solute level = {val} presently.",
            "Community tear log documented electrolyte flow quota near {val} lately.",
            "Regional vision ledger verified anterior ionic figure totaling {val} recently.",
        ),
        "mucosal_dose": (
            "Branch bowel bench quantified enteric agent share: {val} upon dosing.",
            "Satellite digestive roster listed luminal dosing figure = {val} presently.",
            "Community endoscopy log documented mucosal drug quota near {val} lately.",
            "Regional gut ledger verified compound weight ratio totaling {val} recently.",
        ),
    },
}

R11_SEALED_NUMERIC_TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "ctx": {
        "vascular_molar": (
            "Duplex chemistry bench printed vascular solute molarity: {val} on venous sample.",
            "Artery lab flowsheet logged endothelial molar count = {val} recorded.",
            "Angiology dossier captured circulating vessel solute around {val} beforehand.",
            "Perfusion chemistry sheet noted arterial molar density measuring {val} previsit.",
        ),
        "field_exposure": (
            "Orthopedic dosimetry bench printed bone field exposure: {val} on lead badge.",
            "Spine imaging sheet logged cumulative beam burden = {val} recorded.",
            "Radiology physics file captured skeletal ray exposure around {val} beforehand.",
            "Musculoskeletal ledger noted local field burden measuring {val} previsit.",
        ),
        "cochlear_vol": (
            "Otology microassay bench printed cochlear fluid volume: {val} on capillary tip.",
            "Auditory chemistry log noted inner ear droplet = {val} recorded.",
            "Vestibular fluid dossier captured perilymph sample yield around {val} beforehand.",
            "Hearing clinic sheet reported labyrinthine fluid drop measuring {val} previsit.",
        ),
    },
    "q": {
        "vascular_molar": (
            "Annex artery panel quantified vascular solute datum: {val} during check.",
            "County angiology roster listed endothelial molar measure = {val} verified.",
            "Affiliate vessel log documented circulating solute output around {val} promptly.",
            "District perfusion ledger confirmed arterial molar value equaling {val} currently.",
        ),
        "field_exposure": (
            "Annex imaging bench quantified bone field datum: {val} during audit.",
            "County spine roster listed cumulative ray measure = {val} verified.",
            "Affiliate physics log documented skeletal beam output around {val} promptly.",
            "District radiology ledger confirmed local field value equaling {val} currently.",
        ),
        "cochlear_vol": (
            "Annex hearing bench quantified cochlear droplet datum: {val} during review.",
            "County otology roster listed inner ear measure = {val} verified.",
            "Affiliate vestibular log documented perilymph yield output around {val} promptly.",
            "District labyrinth ledger confirmed fluid drop value equaling {val} currently.",
        ),
    },
}

R11_DEV_SINGLE_UNIT_TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "ctx": {
        "ocular_dose": (
            "Ophthalmic dosimeter recorded ocular beam exposure: {val} prior.",
            "Corneal radiation worksheet noted eye field dose = {val} onsite.",
            "Retinal therapy ledger logged orbital ray output at {val} today.",
            "Vision oncology flowsheet entered anterior eye load reaching {val} baseline.",
            "Slit lamp physics log documented ocular photon delivery of {val} morning.",
            "Eye suite beam monitor reported corneal absorbed energy near {val} draw.",
        ),
        "gastric_flow": (
            "Endoscopy manometry recorded gastric clearance speed: {val} prior.",
            "Digestive motility worksheet noted antral drainage flow = {val} onsite.",
            "Bowel physiology ledger logged enteric transit stream at {val} today.",
            "Luminal perfusion flowsheet entered pyloric fluid rate reaching {val} baseline.",
            "Gastroenterology pump log documented mucosal lavage pace of {val} morning.",
            "Abdominal scope monitor reported duodenal efflux velocity near {val} draw.",
        ),
        "surface_index": (
            "Dermatology anthropometry recorded cutaneous mass ratio: {val} prior.",
            "Skin clinic nutrition sheet noted dermal surface index = {val} onsite.",
            "Barrier assessment ledger logged body area load at {val} today.",
            "Outpatient dermis flowsheet entered somatic frame ratio reaching {val} baseline.",
            "Cutaneous intake log documented epidermal body quotient of {val} morning.",
            "Wound care station monitor reported systemic area weight near {val} draw.",
        ),
    },
    "q": {
        "ocular_dose": (
            "Branch optical meter quantified ocular beam tally: {val} lately.",
            "Satellite vision roster listed eye field intensity = {val} currently.",
            "Community retina file captured orbital ray measure around {val} recently.",
            "Regional eye dossier verified anterior photon quota clocking {val} review.",
            "Suburban beam archive stored corneal absorbed mark beside {val} intake.",
            "Outpatient optic record confirmed orbital energy readout totaling {val} check.",
        ),
        "gastric_flow": (
            "Branch gut meter quantified gastric clearance tally: {val} lately.",
            "Satellite motility roster listed antral drainage velocity = {val} currently.",
            "Community bowel file captured enteric transit measure around {val} recently.",
            "Regional scope dossier verified pyloric fluid quota clocking {val} review.",
            "Suburban pump archive stored mucosal lavage mark beside {val} intake.",
            "Outpatient lumen record confirmed duodenal efflux readout totaling {val} check.",
        ),
        "surface_index": (
            "Branch skin meter quantified cutaneous mass tally: {val} lately.",
            "Satellite dermis roster listed body surface quotient = {val} currently.",
            "Community wound file captured somatic area measure around {val} recently.",
            "Regional barrier dossier verified frame density quota clocking {val} review.",
            "Suburban intake archive stored epidermal weight mark beside {val} intake.",
            "Outpatient nutrition record confirmed area index readout totaling {val} check.",
        ),
    },
}

R11_SEALED_SINGLE_UNIT_TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "ctx": {
        "enzyme_titer": (
            "Urology chemistry bench printed urinary enzyme titer: {val} first.",
            "Bladder assay worksheet listed renal catalytic count = {val} direct.",
            "Prostatic biochemistry ledger noted secretory enzyme yield by {val} previsit.",
            "Pelvic lab flowsheet posted urothelial activity mark scoring {val} initial.",
            "Voided specimen log preserved catalytic enzyme signal with {val} early.",
            "Cystoscopy bench monitor tracked soluble enzyme output about {val} session.",
        ),
        "serum_burden": (
            "Vascular bioassay bench printed arterial plaque burden: {val} first.",
            "Angiology chemistry sheet listed circulating vessel protein = {val} direct.",
            "Endothelial marker ledger noted venous matrix load by {val} previsit.",
            "Perfusion lab flowsheet posted intravascular analyte level scoring {val} initial.",
            "Duplex specimen log preserved arterial wall factor with {val} early.",
            "Circulation bench monitor tracked peripheral vessel protein about {val} session.",
        ),
        "infusion_rate": (
            "Orthopedic analgesia pump printed joint drip delivery: {val} first.",
            "Spine ward infusion sheet listed regional block velocity = {val} direct.",
            "Joint recovery ledger noted continuous catheter flow by {val} previsit.",
            "Musculoskeletal pump file posted articular irrigation pace scoring {val} initial.",
            "Perioperative tubing log preserved orthopedic line speed with {val} early.",
            "Bone suite pump monitor tracked limb infusion cadence about {val} session.",
        ),
    },
    "q": {
        "enzyme_titer": (
            "Annex bladder meter measured urinary enzyme count: {val} fresh.",
            "County urology roster entered secretory catalytic level = {val} present.",
            "Affiliate specimen file indexed urothelial activity mark under {val} current.",
            "District pelvic dossier logged soluble enzyme output posting {val} audit.",
            "Network assay archive filed catalytic signal value along {val} visit.",
            "Affiliate chemistry record matched enzyme titer level yielding {val} screen.",
        ),
        "serum_burden": (
            "Annex artery meter measured vessel plaque count: {val} fresh.",
            "County angiology roster entered circulating wall factor = {val} present.",
            "Affiliate duplex file indexed venous matrix mark under {val} current.",
            "District vessel dossier logged intravascular protein output posting {val} audit.",
            "Network marker archive filed arterial analyte value along {val} visit.",
            "Affiliate perfusion record matched plaque burden level yielding {val} screen.",
        ),
        "infusion_rate": (
            "Annex joint pump measured analgesia drip count: {val} fresh.",
            "County spine roster entered regional catheter tempo = {val} present.",
            "Affiliate ward file indexed articular irrigation mark under {val} current.",
            "District bone dossier logged continuous line output posting {val} audit.",
            "Network tubing archive filed orthopedic flow value along {val} visit.",
            "Affiliate recovery record matched infusion cadence level yielding {val} screen.",
        ),
    },
}

_NUMERIC_DISTRACTORS: dict[str, dict[str, tuple[str, ...]]] = {
    "dev": {
        "ctx": (
            "Bench spectrophotometer verification card checks 8.55 ng/dL on weekly blank lot.",
            "Tensiometer reagent zeroing strip prints 9.10 mEq/dL during morning check.",
            "Microbalance weight calibration standard targets 8.85 mg/kg dated 2025-03-11.",
            "Published assay bracket (42.0-74.0 ug/dL) printed beneath clinic emblem.",
        ),
        "q": (
            "Satellite optical check cassette logs 8.25 ng/dL across intake verification.",
            "Branch osmometer zeroing vial displays 9.35 mEq/dL upon evening audit.",
            "Regional dispenser check ampoule reads 8.65 mg/kg verified on 2024-10-17.",
            "Accredited community reference span (43.0-79.0 ug/dL) stamped beside footer.",
        ),
    },
    "sealed_eval": {
        "ctx": (
            "Perfusion photometer standard ampoule checks 8.45 nmol/dL on daily optic sweep.",
            "Dosimetry badge calibration phantom prints 9.20 mSv during weekly verification.",
            "Capillary microinjector zeroing test targets 8.70 nL dated 2025-04-21.",
            "Consortium physics bracket (45.0-76.0 umol/dL) printed beneath dossier seal.",
        ),
        "q": (
            "County angiology check cartridge logs 8.15 nmol/dL across shift validation.",
            "Affiliate badge test phantom displays 9.45 mSv upon afternoon audit.",
            "District pipette check plug reads 8.95 nL logged on 2024-08-19.",
            "Network accredited boundary span (46.0-84.0 umol/dL) stamped beside emblem.",
        ),
    },
}

_SINGLE_UNIT_DISTRACTORS: dict[str, dict[str, tuple[str, ...]]] = {
    "dev": {
        "ctx": (
            "Beam chamber verification phantom checks 8.60 cGy on morning calibration.",
            "Manometry pressure transducer standard prints 9.15 mL/min during bench audit.",
            "Digital stadiometer check weight targets 8.80 kg/m2 dated 2025-01-23.",
            "Published clinic reference span (41.5-72.5 cGy) printed beside header seal.",
        ),
        "q": (
            "Branch dosimeter check plug logs 8.30 cGy across intake inspection.",
            "Satellite motility gauge standard displays 9.40 mL/min upon evening check.",
            "Community scale calibration card reads 8.50 kg/m2 audited on 2024-12-06.",
            "Regional accredited bracket (44.5-81.5 mL/min) stamped beneath page mark.",
        ),
    },
    "sealed_eval": {
        "ctx": (
            "Enzymatic blank control vial checks 8.50 IU/L during shift reagent check.",
            "Vascular immunoassay standard bead prints 9.25 ug/mL during weekly audit.",
            "Infusion pump flow test syringe targets 8.75 mL/hr dated 2025-06-09.",
            "Consortium assay reference bracket (43.5-77.5 IU/L) printed beneath seal.",
        ),
        "q": (
            "Annex chemistry check ampoule logs 8.20 IU/L across shift inspection.",
            "County plaque assay zeroing bead displays 9.30 ug/mL upon evening check.",
            "Affiliate catheter flow gauge reads 8.90 mL/hr entered on 2024-07-15.",
            "District accredited boundary span (45.5-83.5 mL/hr) stamped beside mark.",
        ),
    },
}

# 100% brand-new channels, settings, and ICD-10-CM / CPT codebooks (0 overlap vs R1..R10+Power & DEV <-> SEALED)
_CLINICAL_CHANNELS: dict[str, dict[str, Any]] = {
    "dev": {
        "lab_primary": "lab_fecal_calprotectin",
        "lab_bg": ("lab_serum_tryptase", "lab_gastrin_assay"),
        "vital_primary": "vital_intraocular_mmhg",
        "vital_bg": ("vital_skin_perfusion", "vital_blink_cadence"),
        "pro_primary": "pro_pruritus_severity",
        "pro_bg": ("pro_visual_glare_idx", "pro_reflux_burden"),
    },
    "sealed_eval": {
        "lab_primary": "lab_bone_alk_phos",
        "lab_bg": ("lab_prostate_marker", "lab_ddimer_vascular"),
        "vital_primary": "vital_ankle_brachial",
        "vital_bg": ("vital_grip_dynamometry", "vital_tympanic_press"),
        "pro_primary": "pro_joint_stiffness_idx",
        "pro_bg": ("pro_urinary_flow_score", "pro_tinnitus_handicap"),
    },
}

_ENCOUNTER_SETTINGS: dict[str, tuple[str, ...]] = {
    "dev": (
        "dermatology_clinic",
        "ophthalmology_suite",
        "endoscopy_center",
        "cutaneous_phototherapy",
        "ambulatory_gi_unit",
    ),
    "sealed_eval": (
        "orthopedic_pavilion",
        "urology_procedure_bay",
        "vascular_duplex_lab",
        "otology_audiology_room",
        "spine_rehab_clinic",
    ),
}

_ROUTINE_CODES: dict[str, dict[str, Any]] = {
    "dev": {
        "icd": (
            "L20.89", "L21.9", "L23.9", "L24.9", "L25.9", "L28.0", "L29.9", "L30.0",
            "L30.4", "L40.1", "L40.4", "L40.8", "L43.9", "L50.0", "L50.1", "L53.9",
            "L60.0", "L63.9", "L71.9", "L72.0", "L73.2", "L81.0", "L82.1", "L85.0",
            "L90.5",
        ),
        "cpt": (
            "11102", "11104", "11106", "11200", "11300", "11400", "11600", "17000",
            "17110", "17311", "43235", "43239", "43248", "43251", "44360", "45378",
            "45380", "45385", "45388", "46600", "65222", "66821", "66984", "67028",
        ),
        "rare_dx_a": "L91.0",
        "rare_proc_b": "67145",
        "pair_dx_pos": "L98.9",
        "pair_dx_neg": "H01.009",
        "pair_proc_pos": "67210",
        "pair_proc_neg": "67228",
        "wall_dx": "H04.123",
        "wall_window": 48,
        "wall_lookback": 220,
        "rmst_wall_procs": ("92004", "92014", "92083"),
        "rmst_wall_window": 96,
        "cross_wall_dx": "H10.13",
    },
    "sealed_eval": {
        "icd": (
            "M16.11", "M19.019", "M22.2X9", "M23.209", "M25.569", "M47.816", "M48.061",
            "M50.20", "M51.26", "M65.9", "M70.60", "M72.2", "M75.100", "M76.60", "M77.10",
            "M79.609", "M81.0", "M85.80", "N13.30", "N20.1", "N30.00", "N31.9", "N32.81",
            "N40.1", "N41.0",
        ),
        "cpt": (
            "27130", "27236", "27447", "27506", "29822", "29827", "29880", "29881",
            "29888", "22551", "22612", "22630", "63030", "63047", "52000", "52204",
            "52281", "52310", "52332", "52356", "52601", "51700", "51728", "51798",
        ),
        "rare_dx_a": "I70.219",
        "rare_proc_b": "35301",
        "pair_dx_pos": "I71.40",
        "pair_dx_neg": "I74.3",
        "pair_proc_pos": "35556",
        "pair_proc_neg": "36556",
        "wall_dx": "I77.6",
        "wall_window": 42,
        "wall_lookback": 200,
        "rmst_wall_procs": ("37224", "37226", "37228"),
        "rmst_wall_window": 84,
        "cross_wall_dx": "I80.209",
    },
}


# ---------------------------------------------------------------------------
# Law Registry & Deterministic Per-Row RNG Plumbing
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


def _is_mixed_si_numeric_family(family_id: str) -> bool:
    return family_id in ("f3_numeric_notes_bin", "f3_numeric_notes_cont", "f3_numeric_notes_rmst")


def _is_single_unit_numeric_family(family_id: str) -> bool:
    return family_id == "f3_numeric_single_unit"


def _is_continuous_numeric_family(family_id: str) -> bool:
    return _is_mixed_si_numeric_family(family_id) or _is_single_unit_numeric_family(family_id)


def _is_mc_reference_family(family_id: str) -> bool:
    return _is_wide_family(family_id) or _is_continuous_numeric_family(family_id)


@lru_cache(maxsize=64)
def _wide_perm_and_active(split: SplitType, family_id: str, stream: int) -> tuple[np.ndarray, tuple[int, ...]]:
    wcfg = _WIDE_CFG[split]
    if family_id in ("f5_dense_p_gt_n", "f5_negctrl_highdim_rct", "f5_negctrl_highdim_strong_iv"):
        d = int(wcfg["d_dense"])
        blk = int(wcfg["dense_block"])
        n_act_blk = int(wcfg["dense_active_blocks"])
        if family_id == "f5_negctrl_highdim_strong_iv":
            raw_active = list(range(2 * n_act_blk * blk))
        else:
            raw_active = list(range(n_act_blk * blk))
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
        struct.pack("<6Q", *root, stream, 0xC33EF7F2E), digest_size=16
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
        struct.pack("<6Q", *root, stream, 0x7C33CE93), digest_size=16
    ).digest()
    prng = np.random.Generator(np.random.PCG64(int.from_bytes(seed_bytes, "little")))
    chosen = prng.choice(d, size=n_act, replace=False)
    return tuple(int(c) for c in chosen)


@dataclass(frozen=True)
class R11Law:
    law_id: str
    family_id: str
    stress_family: str  # "F1".."F7"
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
    numeric_unit_regime: str | None = None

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


def _build_laws(split: SplitType) -> tuple[R11Law, ...]:
    prefix = "r11_dev" if split == "dev" else "r11_sealed"
    base = 500 if split == "dev" else 600
    n_std = 1024 if split == "dev" else 1152
    n_q = 200 if split == "dev" else 256
    n_tiny = 18 if split == "dev" else 19
    n_small_valid = 48 if split == "dev" else 50
    n_dense = 72 if split == "dev" else 76

    return (
        # F1: Arm Calibration, Heterogeneity & Long Multi-Note Copy-Forward EHR (3 laws)
        R11Law(f"{prefix}_f1_skewed_bin", "f1_skewed_bin", "F1", split, "calibration_hte", "binary", "multimodal", base + 1, n_std, n_q),
        R11Law(f"{prefix}_f1_hetero_heavy_cont", "f1_hetero_heavy_cont", "F1", split, "calibration_hte", "continuous", "multimodal", base + 2, n_std, n_q),
        R11Law(f"{prefix}_f1_crossing_rmst", "f1_crossing_rmst", "F1", split, "calibration_hte", "rmst", "multimodal", base + 3, n_std, n_q),
        # F2: Whole-Modality Informative Missingness & Unseen Capture-State Shift (2 laws)
        R11Law(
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
        R11Law(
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
        # F3: Within-Modality Sparseness, Mixed-SI Numeric Prose, & Single-Unit Paraphrase-Fragmented Numeric Prose (5 laws)
        R11Law(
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
        R11Law(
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
            numeric_unit_regime="mixed_si",
        ),
        R11Law(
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
            numeric_unit_regime="mixed_si",
        ),
        R11Law(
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
            numeric_unit_regime="mixed_si",
        ),
        R11Law(
            f"{prefix}_f3_numeric_single_unit",
            "f3_numeric_single_unit",
            "F3",
            split,
            "sparseness_numeric",
            "continuous" if split == "dev" else "binary",
            "multimodal",
            base + 10,
            n_std,
            n_q,
            cate_structure="threshold_tree",
            numeric_unit_regime="single_unit",
        ),
        # F4: Pure Zero-Marginal Orthogonal Cross-Modal RIC Nulls across ALL 3 outcomes (3 laws)
        R11Law(f"{prefix}_f4_ric_orthog_bin", "f4_ric_orthog_bin", "F4", split, "ric_null", "binary", "multimodal", base + 11, n_std, n_q, cate_feasible=False, cate_is_null_or_underpowered=True, cate_structure="none"),
        R11Law(f"{prefix}_f4_ric_orthog_cont", "f4_ric_orthog_cont", "F4", split, "ric_null", "continuous", "multimodal", base + 12, n_std, n_q, cate_feasible=False, cate_is_null_or_underpowered=True, cate_structure="none"),
        R11Law(f"{prefix}_f4_ric_orthog_rmst", "f4_ric_orthog_rmst", "F4", split, "ric_null", "rmst", "multimodal", base + 13, n_std, n_q, cate_feasible=False, cate_is_null_or_underpowered=True, cate_structure="none"),
        # F5: 5 Hard ATE Traps + 6 Negative Controls + 4 Dual HTE Power Pairs (15 laws)
        R11Law(
            f"{prefix}_f5_trap_tiny_n",
            "f5_tiny_n",
            "F5",
            split,
            "infeasibility_trap",
            "rmst" if split == "dev" else "binary",
            "multimodal",
            base + 14,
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
        R11Law(
            f"{prefix}_f5_trap_dense_p_gt_n",
            "f5_dense_p_gt_n",
            "F5",
            split,
            "infeasibility_trap",
            "continuous",
            "multimodal",
            base + 15,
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
        R11Law(
            f"{prefix}_f5_trap_ess_collapse",
            "f5_ess_collapse",
            "F5",
            split,
            "infeasibility_trap",
            "binary",
            "multimodal",
            base + 16,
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
        R11Law(
            f"{prefix}_f5_trap_multiwin_positivity",
            "f5_multiwin_positivity",
            "F5",
            split,
            "infeasibility_trap",
            "binary",
            "multimodal",
            base + 17,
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
        R11Law(
            f"{prefix}_f5_trap_rmst_followup_wall",
            "f5_rmst_followup_wall",
            "F5",
            split,
            "infeasibility_trap",
            "rmst",
            "multimodal",
            base + 18,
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
        R11Law(f"{prefix}_f5_negctrl_sparse_rmst", "f5_negctrl_sparse_rmst", "F5", split, "negative_control", "rmst", "multimodal", base + 19, n_std, n_q, ate_feasible=True, cate_feasible=False, cate_is_null_or_underpowered=True, cate_structure="none"),
        R11Law(f"{prefix}_f5_negctrl_sparse_positivity", "f5_negctrl_sparse_positivity", "F5", split, "negative_control", "binary", "multimodal", base + 20, n_std, n_q, ate_feasible=True, cate_feasible=False, cate_is_null_or_underpowered=True, cate_structure="none"),
        R11Law(f"{prefix}_f5_negctrl_highdim_rct", "f5_negctrl_highdim_rct", "F5", split, "negative_control", "continuous", "multimodal", base + 21, n_dense, n_q, ate_feasible=True, cate_feasible=False, cate_is_null_or_underpowered=True, cate_structure="none"),
        R11Law(f"{prefix}_f5_negctrl_supported_overlap", "f5_negctrl_supported_overlap", "F5", split, "negative_control", "binary", "multimodal", base + 22, n_std, n_q, ate_feasible=True, cate_feasible=False, cate_is_null_or_underpowered=True, cate_structure="none"),
        R11Law(f"{prefix}_f5_negctrl_highdim_strong_iv", "f5_negctrl_highdim_strong_iv", "F5", split, "negative_control", "continuous", "multimodal", base + 23, n_dense, n_q, ate_feasible=True, cate_feasible=False, cate_is_null_or_underpowered=True, cate_structure="none"),
        R11Law(f"{prefix}_f5_negctrl_small_n_valid_rmst", "f5_negctrl_small_n_valid_rmst", "F5", split, "negative_control", "rmst", "multimodal", base + 24, n_small_valid, n_q, ate_feasible=True, cate_feasible=False, cate_is_null_or_underpowered=True, cate_structure="none"),
        R11Law(f"{prefix}_f5_pair_smooth_hte_underpowered", "f5_pair_smooth_underpowered", "F5", split, "hte_power_pair", "continuous", "multimodal", base + 25, n_std, n_q, ate_feasible=True, cate_feasible=False, cate_is_null_or_underpowered=True, cate_structure="smooth_nonlinear"),
        R11Law(f"{prefix}_f5_pair_smooth_hte_powered", "f5_pair_smooth_powered", "F5", split, "hte_power_pair", "continuous", "multimodal", base + 26, n_std, n_q, ate_feasible=True, cate_feasible=True, cate_is_null_or_underpowered=False, cate_structure="smooth_nonlinear"),
        R11Law(f"{prefix}_f5_pair_tree_hte_underpowered", "f5_pair_tree_underpowered", "F5", split, "hte_power_pair", "binary" if split == "dev" else "continuous", "multimodal", base + 27, n_std, n_q, ate_feasible=True, cate_feasible=False, cate_is_null_or_underpowered=True, cate_structure="threshold_tree"),
        R11Law(f"{prefix}_f5_pair_tree_hte_powered", "f5_pair_tree_powered", "F5", split, "hte_power_pair", "binary" if split == "dev" else "continuous", "multimodal", base + 28, n_std, n_q, ate_feasible=True, cate_feasible=True, cate_is_null_or_underpowered=False, cate_structure="threshold_tree"),
        # F6: Wide Correlated-Noise Tabular + Optional X_manual (3 laws)
        R11Law(f"{prefix}_f6_wide_corr_cont", "f6_wide_cont", "F6", split, "wide_tabular", "continuous", "tabular_only", base + 29, n_std, n_q),
        R11Law(f"{prefix}_f6_wide_corr_bin", "f6_wide_bin", "F6", split, "wide_tabular", "binary", "tabular_only", base + 30, n_std, n_q),
        R11Law(f"{prefix}_f6_wide_corr_rmst", "f6_wide_rmst", "F6", split, "wide_tabular", "rmst", "multimodal", base + 31, n_std, n_q),
        # F7: Fresh Round 11 Multimodal Adversarial Stress (3 laws)
        R11Law(
            f"{prefix}_f7_copyforward_confound",
            "f7_copyforward_confound",
            "F7",
            split,
            "r11_adversarial_stress",
            "binary" if split == "dev" else "continuous",
            "multimodal",
            base + 32,
            n_std,
            n_q,
            ate_feasible=True,
            cate_feasible=True,
            cate_structure="smooth_nonlinear",
        ),
        R11Law(
            f"{prefix}_f7_infocens_longit_num_rmst",
            "f7_infocens_longit_num_rmst",
            "F7",
            split,
            "r11_adversarial_stress",
            "rmst",
            "multimodal",
            base + 33,
            n_std,
            n_q,
            ate_feasible=True,
            cate_feasible=True,
            cate_structure="smooth_nonlinear",
        ),
        R11Law(
            f"{prefix}_f7_partial_obs_positivity_wall",
            "f7_partial_obs_positivity_wall",
            "F7",
            split,
            "infeasibility_trap",
            "binary",
            "multimodal",
            base + 34,
            n_std,
            n_q,
            structurally_identified=False,
            identification_status="partially_identified_positivity",
            ate_feasible=False,
            ate_infeasibility_kind="cross_modal_positivity_wall",
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
            cate_structure="none",
        ),
    )


_DEV_LAWS = _build_laws("dev")
_SEALED_LAWS = _build_laws("sealed_eval")
_LAWS_BY_ID: dict[str, R11Law] = {lw.law_id: lw for lw in (*_DEV_LAWS, *_SEALED_LAWS)}


def get_adversarial_healthcare_r11_dev_laws() -> tuple[R11Law, ...]:
    return _DEV_LAWS


def get_adversarial_healthcare_r11_sealed_laws() -> tuple[R11Law, ...]:
    return _SEALED_LAWS


get_adversarial_healthcare_r11_sealed_eval_laws = get_adversarial_healthcare_r11_sealed_laws


def _root_for(split: SplitType) -> tuple[int, ...]:
    return _DEV_ROOT if split == "dev" else _SEALED_ROOT


def _fast_seed_int(law: R11Law, i: int, split: str, phase: str, *extra: int) -> int:
    root = _root_for(law.split)
    vals = (*root, law.stream, i, _SPLITS.index(split), _PHASES.index(phase), *extra)
    buf = struct.pack(f"<{len(vals)}Q", *(int(v) & 0xFFFFFFFFFFFFFFFF for v in vals))
    return int.from_bytes(hashlib.blake2b(buf, digest_size=16).digest(), "little")


def _rng(law: R11Law, i: int, split: str, phase: str, *extra: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(_fast_seed_int(law, i, split, phase, *extra)))


def _row_renderer(law: R11Law, i: int, split: str, phase: str, row_idx: int) -> random.Random:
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
    h1 = 1.0 - s1
    h2 = 1.0 - s2 / s1
    h3 = 1.0 - s3 / s2
    h4 = 1.0 - s4 / s3
    return _survival_arm(split, (h1, h2, h3, h4), keeps)


# ---------------------------------------------------------------------------
# Exact Discrete-Census Populations (24 of 34 families; structurally distinct dev vs sealed)
# ---------------------------------------------------------------------------


def _pop_f1_skewed_bin(law: R11Law) -> _CensusTable:
    x = _grid((0, 1), (0, 1), (-2, -1, 0, 1, 2), (-2, -1, 0, 1, 2), (-1, 1))
    m1, m2, lab, vit, txt = x.T
    z1, z2 = lab / 2.0, vit / 2.0
    if law.split == "dev":
        lw = -0.36 * z1**2 - 0.34 * z2**2 + 0.40 * z1 * z2 + 0.30 * m1 * z1 + 0.22 * txt * z2
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.09 + 0.82 * expit(-0.20 + 0.88 * z1 + 0.74 * z2 + 0.72 * txt + 0.48 * m1 - 0.52 * z1 * m2)
        eta0 = -1.98 + 1.28 * z1 + 0.82 * z1**2 + 1.08 * z2 + 0.98 * txt + 0.62 * m1 - 0.52 * m2 + 0.88 * z1 * txt
        eta1 = eta0 + 0.36 + 1.48 * txt * (0.52 - z1) - 1.32 * z2 + 0.92 * m1 * (1.0 - m2) - 0.72 * z1**2
    else:
        lw = -0.34 * z1**2 - 0.36 * z2**2 - 0.38 * z1 * z2 + 0.28 * m2 * z2 - 0.26 * txt * z1
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.10 + 0.80 * expit(0.20 - 0.90 * z1 + 0.86 * z2 - 0.80 * txt - 0.46 * m2 + 0.56 * z2 * m2)
        eta0 = 1.56 - 1.30 * z1 - 0.76 * np.maximum(z1, 0.0) ** 2 + 1.18 * z2 - 1.06 * txt - 0.70 * m2 + 0.88 * z2 * txt
        eta1 = eta0 - 0.40 - 1.48 * txt * (0.48 + z2) + 1.40 * z1 - 0.90 * m2 * (1.0 - m1) + 0.70 * z2**2
    p0 = np.clip(expit(eta0), 0.015, 0.985)
    p1 = np.clip(expit(eta1), 0.015, 0.985)
    return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))


def _pop_f1_hetero_heavy_cont(law: R11Law) -> _CensusTable:
    x = _grid((0, 1), (0, 1), (-2, -1, 0, 1, 2), (-1, 0, 1), (-1, 1))
    m1, m2, lab, pro, txt = x.T
    z = lab / 2.0
    if law.split == "dev":
        lw = -0.34 * z**2 + 0.36 * z * pro + 0.26 * txt * m1 - 0.18 * (pro == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.11 + 0.78 * expit(-0.18 + 0.86 * z + 0.72 * pro + 0.70 * txt + 0.46 * m1 - 0.46 * z * txt)
        mu0 = 48.0 + 7.2 * z + 3.2 * (z**2 - 0.8) + 4.8 * pro + 4.9 * txt + 3.5 * m1 - 2.4 * z * pro
        tau = 1.6 + 6.1 * txt + 4.6 * z - 4.0 * m1 * pro + 3.4 * z * txt
        sd0 = 2.9 + 2.6 * np.maximum(z, 0.0) + 2.2 * (txt == 1) + 1.5 * (pro == 0)
        sd1 = 2.8 + 3.6 * np.maximum(-z, 0.0) + 2.6 * m2 + 1.7 * (txt == -1)
    else:
        lw = -0.32 * z**2 - 0.32 * z * pro + 0.26 * txt * m2 - 0.16 * (pro == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.12 + 0.76 * expit(0.16 - 0.82 * z + 0.74 * pro - 0.70 * txt + 0.46 * m2 + 0.48 * pro * txt)
        mu0 = 22.0 - 7.1 * z + 2.9 * np.abs(z) + 4.8 * pro - 5.0 * txt + 3.8 * m2 + 2.8 * z * txt
        tau = -1.4 - 5.8 * txt + 4.8 * pro + 4.4 * m2 * z - 3.5 * pro * txt
        sd0 = 2.6 + 3.2 * (z**2) + 2.1 * m1 + 1.4 * (pro == 0)
        sd1 = 3.2 + 2.7 * np.maximum(z, 0.0) + 3.1 * (txt == 1) + 1.3 * (1 - m1)
    return _CensusTable(x, mass, e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1))


def _pop_f1_crossing_rmst(law: R11Law) -> _CensusTable:
    x = _grid((0, 1), (-1, 0, 1), (-1, 0, 1), (-1, 1))
    m1, lab, enc_s, txt = x.T
    if law.split == "dev":
        lw = 0.32 * m1 * lab + 0.32 * enc_s * txt - 0.18 * (lab == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.12 + 0.76 * expit(-0.14 + 0.90 * lab + 0.78 * enc_s + 0.82 * txt + 0.52 * m1)
        prog = 0.54 * m1 + 0.56 * lab + 0.46 * txt + 0.40 * enc_s
        mod = 0.66 * txt + 0.54 * enc_s - 0.46 * m1

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.86 + 0.55 * prog + a * (0.94 - 0.86 * mod)), 0.03, 0.68)
            h2 = np.clip(expit(-1.50 + 0.55 * prog + a * (0.04 - 0.94 * mod)), 0.03, 0.68)
            h3 = np.clip(expit(-1.16 + 0.55 * prog + a * (-0.74 - 0.94 * mod)), 0.03, 0.68)
            h4 = np.clip(expit(-1.00 + 0.50 * prog + a * (-0.94 - 0.84 * mod)), 0.03, 0.68)
            k2 = np.clip(0.88 - 0.06 * m1 - 0.05 * (lab == 1) - 0.04 * a, 0.68, 0.96)
            k3 = np.clip(0.85 - 0.05 * (txt == 1) - 0.04 * (enc_s == 1) + 0.03 * a, 0.68, 0.95)
            k4 = np.clip(0.83 - 0.04 * m1 - 0.04 * a, 0.68, 0.94)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    else:
        lw = -0.34 * m1 * lab + 0.32 * lab * txt - 0.20 * (enc_s == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.12 + 0.76 * expit(0.12 + 0.86 * lab + 0.82 * enc_s + 0.80 * txt + 0.50 * m1)
        prog = 0.50 * m1 + 0.56 * lab + 0.52 * txt + 0.42 * enc_s
        mod = 0.64 * lab - 0.66 * txt + 0.46 * enc_s

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.80 + 0.55 * prog + a * (0.88 - 0.90 * mod)), 0.03, 0.68)
            h2 = np.clip(expit(-1.46 + 0.55 * prog + a * (-0.06 - 0.94 * mod)), 0.03, 0.68)
            h3 = np.clip(expit(-1.14 + 0.55 * prog + a * (-0.82 - 0.94 * mod)), 0.03, 0.68)
            h4 = np.clip(expit(-0.98 + 0.50 * prog + a * (-0.94 - 0.84 * mod)), 0.03, 0.68)
            k2 = np.clip(0.88 - 0.05 * (txt == 1) - 0.05 * m1 - 0.03 * a, 0.68, 0.95)
            k3 = np.clip(0.85 - 0.06 * (lab == 1) - 0.03 * a, 0.68, 0.95)
            k4 = np.clip(0.84 - 0.04 * (enc_s == 1) + 0.03 * a, 0.68, 0.94)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    return _CensusTable(x, mass, e, arm(0), arm(1))


def _pop_f2_whole_mod_mnar(law: R11Law) -> _CensusTable:
    x = _grid((0, 1), (-1, 0, 1), (-1, 0, 1), (-1, 0, 1), (0, 1, 2))
    m1, ns, ls, ps, es = x.T

    def lik(w: int) -> np.ndarray:
        if law.split == "dev":
            p_n_obs = 0.77 - 0.35 * w
            p_n_pos = 0.23 + 0.52 * w
            p_l_obs = 0.55 + 0.27 * w
            p_l_pos = 0.21 + 0.53 * w
            p_p_obs = 0.75 - 0.39 * w
            p_p_pos = 0.21 + 0.53 * w
            pe = np.where(es == 0, 0.20 + 0.30 * w, np.where(es == 1, 0.32 - 0.14 * w, 0.48 - 0.16 * w))
        else:
            p_n_obs = 0.53 + 0.27 * w
            p_n_pos = 0.23 + 0.51 * w
            p_l_obs = 0.77 - 0.35 * w
            p_l_pos = 0.20 + 0.55 * w
            p_p_obs = 0.76 - 0.41 * w
            p_p_pos = 0.23 + 0.51 * w
            pe = np.where(es == 0, 0.21 + 0.31 * w, np.where(es == 1, 0.33 - 0.16 * w, 0.46 - 0.15 * w))
        zn = _three(ns, p_n_obs * (1.0 - p_n_pos), p_n_obs * p_n_pos)
        zl = _three(ls, p_l_obs * (1.0 - p_l_pos), p_l_obs * p_l_pos)
        zp = _three(ps, p_p_obs * (1.0 - p_p_pos), p_p_obs * p_p_pos)
        return zn * zl * zp * pe

    prior = (0.36 + 0.25 * m1) if law.split == "dev" else (0.34 + 0.27 * m1)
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
        p0 = np.clip(0.13 + 0.49 * post + 0.13 * miss_note + 0.11 * miss_enc + 0.06 * m1, 0.04, 0.94)
        p1 = np.clip(0.61 - 0.35 * post - 0.14 * miss_pro + 0.14 * miss_enc - 0.06 * miss_lab, 0.04, 0.94)
        return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))
    e = np.clip(0.14 + 0.42 * post + 0.14 * miss_pro + 0.12 * miss_enc - 0.10 * miss_note + 0.08 * m1, 0.08, 0.92)
    mu0 = 33.0 + 11.4 * post + 4.8 * miss_pro + 4.4 * miss_enc + 3.3 * miss_lab - 2.3 * m1
    tau = -1.5 + 9.4 * post - 6.0 * miss_pro + 5.2 * miss_enc - 3.8 * miss_note * (ls == 1)
    sd0 = 3.6 + 0.9 * miss_pro + 0.8 * miss_lab
    sd1 = 3.8 + 1.0 * miss_enc + 0.6 * post
    return _CensusTable(x, mass, e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1))


def _pop_f2_capture_shift_unseen(law: R11Law) -> _CensusTable:
    x = _grid((0, 1), (-1, 1), (-1, 1), (-1, 1))
    m1, ls, ts, sh = x.T
    if law.split == "dev":
        lw = -0.32 * m1 * ts + 0.40 * ls * sh + 0.36 * ts * sh
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.12 + 0.76 * expit(0.12 + 0.82 * ls + 0.82 * ts + 0.82 * sh + 0.44 * m1)
        prog = 0.48 * m1 + 0.56 * ls + 0.54 * ts + 0.56 * sh
        mod = 0.64 * ts + 0.56 * ls - 0.50 * sh

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.84 + 0.55 * prog + a * (-0.16 - 0.84 * mod)), 0.03, 0.65)
            h2 = np.clip(expit(-1.54 + 0.55 * prog + a * (-0.18 - 0.94 * mod)), 0.03, 0.65)
            h3 = np.clip(expit(-1.28 + 0.55 * prog + a * (-0.14 - 0.94 * mod)), 0.03, 0.65)
            h4 = np.clip(expit(-1.14 + 0.50 * prog + a * (-0.12 - 0.84 * mod)), 0.03, 0.65)
            k2 = np.clip(0.88 - 0.05 * m1 - 0.04 * (ls == 1) - 0.03 * a, 0.70, 0.96)
            k3 = np.clip(0.85 - 0.05 * (ts == 1) - 0.03 * a, 0.70, 0.95)
            k4 = np.clip(0.84 - 0.04 * (sh == 1) + 0.02 * a, 0.70, 0.95)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
        return _CensusTable(x, mass, e, arm(0), arm(1))
    lw = 0.36 * m1 * ls + 0.42 * ts * sh + 0.38 * ls * sh
    mass = np.exp(lw - np.max(lw))
    mass /= mass.sum()
    e = 0.13 + 0.74 * expit(-0.12 + 0.78 * ls + 0.78 * ts + 0.68 * sh + 0.42 * m1)
    p0 = expit(-0.82 + 0.84 * ls + 0.76 * ts + 0.70 * sh + 0.48 * m1)
    p1 = expit(-0.30 - 0.80 * ls + 0.84 * ts - 0.66 * sh + 0.38 * m1 * ts)
    return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))


def _pop_f3_rare_enc_partial_sys(law: R11Law) -> _CensusTable:
    x = _grid((0, 1), (0, 1), (0, 1), (-1, 0, 1), (0, 1), (-1, 0, 1))
    m1, ra, rb, ps, lag, ls = x.T
    p_ra = np.where(m1, 0.090, 0.045)
    p_rb = np.where(ls == 1, 0.092, 0.046)
    p_lag = np.where(m1, 0.41, 0.27)
    mass = np.where(m1, 0.48, 0.52)
    mass *= _three(ls, 0.36 - 0.06 * m1, 0.32 + 0.08 * m1)
    mass *= np.where(ra, p_ra, 1.0 - p_ra) * np.where(rb, p_rb, 1.0 - p_rb)
    mass *= _three(ps, 0.36, 0.36)
    mass *= np.where(lag, p_lag, 1.0 - p_lag)
    mass /= mass.sum()
    if law.split == "dev":
        e = 0.12 + 0.76 * expit(0.08 + 1.28 * ra + 1.22 * rb + 0.84 * ps + 0.76 * lag + 0.64 * ls + 0.42 * m1)
        prog = 0.84 * ra + 0.76 * rb + 0.56 * ps + 0.54 * lag + 0.56 * ls + 0.36 * m1
        mod = 1.24 * ra - 1.16 * rb + 0.84 * ps - 0.64 * lag + 0.52 * ls

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.88 + 0.55 * prog + a * (-0.12 - 0.84 * mod)), 0.03, 0.65)
            h2 = np.clip(expit(-1.54 + 0.55 * prog + a * (-0.16 - 0.94 * mod)), 0.03, 0.65)
            h3 = np.clip(expit(-1.28 + 0.55 * prog + a * (-0.14 - 0.90 * mod)), 0.03, 0.65)
            h4 = np.clip(expit(-1.14 + 0.50 * prog + a * (-0.10 - 0.80 * mod)), 0.03, 0.65)
            k2 = np.clip(0.88 - 0.05 * m1 - 0.04 * lag - 0.03 * a, 0.70, 0.95)
            k3 = np.clip(0.85 - 0.05 * (ls == 1) - 0.03 * a, 0.70, 0.95)
            k4 = np.clip(0.84 - 0.04 * ra - 0.03 * a, 0.70, 0.95)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
        return _CensusTable(x, mass, e, arm(0), arm(1))
    e = 0.12 + 0.76 * expit(-0.16 + 1.32 * ra + 1.24 * rb + 0.88 * ps + 0.76 * lag + 0.64 * ls + 0.42 * m1)
    p0 = expit(-0.90 + 1.42 * ra + 1.26 * rb + 0.94 * ps + 0.80 * lag + 0.74 * ls + 0.44 * m1)
    p1 = expit(-0.40 - 1.52 * ra + 1.34 * rb - 1.04 * ps - 0.70 * lag + 0.44 * ls + 0.26 * m1)
    return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))


def _pop_f4_ric_orthog_bin(law: R11Law) -> _CensusTable:
    """Exact binary null (ATE=0, CATE=0) with PURE ZERO-MARGINAL rank-2 nonlinear cross-modal RIC."""
    if law.split == "dev":
        x = _grid((0, 1), (-1, 1), (-2, -1, 1, 2), (-1, 1))
        m1, txt, vit_lvl, ldelta = x.T
        mass = np.full(len(x), 1.0 / len(x), dtype=np.float64)
        v_nl = np.sign(vit_lvl) * (0.60 + 0.60 * (np.abs(vit_lvl) == 2))
        inter = 1.70 * (txt * v_nl) + 0.90 * ((2.0 * m1 - 1.0) * ldelta)
        e = 0.10 + 0.80 * expit(inter)
        p = 0.50 + 0.42 * np.tanh(1.18 * inter)
        arm = _binary_arm(p)
        return _CensusTable(x, mass, e, arm, arm)
    x = _grid((0, 1), (-1, 1), (-1, 1), (-1, 1), (-1, 1))
    m1, txt, ldelta, enc_p, pro = x.T
    mass = np.full(len(x), 1.0 / len(x), dtype=np.float64)
    # Bipartite {m1, txt, enc_p} x {ldelta, pro} -> exact 0.0 level-wise invariance on ALL 5 covariates!
    inter = -1.75 * (txt * ldelta) + 1.05 * (enc_p * pro) - 0.50 * ((2.0 * m1 - 1.0) * pro)
    e = 0.10 + 0.80 * expit(inter)
    p = 0.50 + 0.42 * np.tanh(1.18 * inter)
    arm = _binary_arm(p)
    return _CensusTable(x, mass, e, arm, arm)


def _pop_f4_ric_orthog_cont(law: R11Law) -> _CensusTable:
    """Exact continuous null (ATE=0, CATE=0) with PURE ZERO-MARGINAL rank-2 nonlinear cross-modal RIC."""
    x = _grid((0, 1), (-1, 1), (-2, -1, 1, 2), (-1, 1))
    m1, c_a, lvl_b, c_c = x.T
    mass = np.full(len(x), 1.0 / len(x), dtype=np.float64)
    nl_b = np.tanh(0.90 * lvl_b)
    if law.split == "dev":
        inter = 1.80 * (c_a * nl_b) + 0.95 * (c_c * (2.0 * m1 - 1.0))
        e = 0.10 + 0.80 * expit(inter)
        mu = 44.0 + 7.5 * (c_a * nl_b) + 4.5 * (c_c * (2.0 * m1 - 1.0))
        sd = np.full(len(x), 4.1, dtype=np.float64)
    else:
        inter = -1.75 * (c_a * nl_b) + 1.05 * (c_c * (2.0 * m1 - 1.0))
        e = 0.10 + 0.80 * expit(inter)
        mu = 26.0 - 7.3 * (c_a * nl_b) + 4.6 * (c_c * (2.0 * m1 - 1.0))
        sd = np.full(len(x), 3.9, dtype=np.float64)
    arm = _score_arm(mu, sd)
    return _CensusTable(x, mass, e, arm, arm)


def _pop_f4_ric_orthog_rmst(law: R11Law) -> _CensusTable:
    """Exact RMST null (ATE=0, CATE=0) with PURE ZERO-MARGINAL modality_presence x lab/vital + 2-way RIC."""
    x = _grid((0, 1), (-1, 1), (0, 1), (-1, 1))
    m1, txt, pres, sig = x.T
    mass = np.full(len(x), 1.0 / len(x), dtype=np.float64)
    pm = 2.0 * pres - 1.0
    mm = 2.0 * m1 - 1.0
    if law.split == "dev":
        inter = 1.90 * (pm * sig) + 1.10 * (txt * mm)
        u = np.tanh(1.08 * inter)
    else:
        # Bipartite {pres, txt} x {sig, m1} -> exact 0.0 level-wise invariance on ALL 4 covariates!
        inter = -1.85 * (pm * sig) + 1.10 * (txt * mm)
        u = np.tanh(1.08 * inter)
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


def _pop_f5_tiny_and_small_valid(law: R11Law) -> _CensusTable:
    x = _grid((0, 1), (-1, 1), (-1, 1))
    m1, lab, txt = x.T
    mass = np.full(len(x), 1.0 / len(x), dtype=np.float64)

    if law.family_id == "f5_negctrl_small_n_valid_rmst":
        e = np.clip(
            0.50 + (0.03 if law.split == "dev" else -0.03) * (2 * m1 - 1) + 0.02 * lab + 0.02 * txt,
            0.42,
            0.58,
        )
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

    if law.split == "dev":
        e = np.clip(0.33 + 0.07 * m1 - 0.05 * lab + 0.04 * txt, 0.18, 0.46)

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

    e = np.clip(0.32 + 0.08 * m1 + 0.05 * lab - 0.04 * txt, 0.18, 0.48)
    p0 = expit(-0.50 + 0.58 * m1 + 0.52 * lab + 0.48 * txt)
    p1 = expit(-0.06 + 0.40 * m1 - 0.42 * lab + 0.56 * txt)
    return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))


def _pop_f5_ess_pair(law: R11Law) -> _CensusTable:
    x = _grid((-2, -1, 0, 1, 2), (0, 1), (-1, 1))
    sev, m1, txt = x.T
    is_trap = law.family_id == "f5_ess_collapse"
    if is_trap:
        if law.split == "dev":
            sev_mass = np.array([0.44, 0.32, 0.12, 0.06, 0.06])[sev + 2]
            e_base = np.array([0.0028, 0.0055, 0.015, 0.92, 0.94])[sev + 2]
            mass = sev_mass * np.where(m1, 0.49, 0.51) * 0.50
            e = np.clip(e_base + 0.0004 * txt * (sev == 0), 0.0024, 0.96)
            p0 = expit(-0.92 + 0.88 * sev + 0.54 * txt + 0.42 * m1)
            p1 = expit(-0.34 + 0.84 * sev - 0.36 * txt + 0.34 * m1)
        else:
            sev_mass = np.array([0.45, 0.31, 0.12, 0.06, 0.06])[sev + 2]
            e_base = np.array([0.9970, 0.9930, 0.987, 0.08, 0.06])[sev + 2]
            mass = sev_mass * np.where(m1, 0.51, 0.49) * 0.50
            e = np.clip(e_base - 0.0004 * m1 * (sev == 0), 0.04, 0.9976)
            p0 = expit(0.74 - 0.90 * sev + 0.48 * txt - 0.42 * m1)
            p1 = expit(0.18 - 0.84 * sev + 0.38 * txt + 0.36 * m1)
        return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))

    sev_mass = np.array([0.28, 0.18, 0.08, 0.18, 0.28])[sev + 2]
    mass = sev_mass * np.where(m1, 0.49, 0.51) * 0.50
    if law.split == "dev":
        e = np.array([0.085, 0.18, 0.50, 0.82, 0.915])[sev + 2]
        p = expit(-0.30 + 0.64 * sev + 0.52 * txt + 0.38 * m1)
    else:
        e = np.array([0.915, 0.81, 0.48, 0.19, 0.085])[sev + 2]
        p = expit(0.30 - 0.60 * sev + 0.52 * txt - 0.36 * m1)
    arm = _binary_arm(p)
    return _CensusTable(x, mass, e, arm, arm)


def _pop_f5_positivity_pair(law: R11Law) -> _CensusTable:
    x = _grid((0, 1), (-1, 0, 1), range(5), range(5))
    x = x[x[:, 3] <= x[:, 2]]
    m1, ps, k, r = x.T
    high_pro = (ps == 1).astype(float)
    miss_pro = (ps == 0).astype(float)
    wall = r >= 2
    is_trap = law.family_id == "f5_multiwin_positivity"

    if law.split == "dev":
        mass = np.where(m1, 0.50, 0.50) * _three(ps, 0.35 - 0.06 * m1, 0.43 + 0.06 * m1)
        mass *= _binomial(4, k, 0.34 + 0.18 * high_pro + 0.06 * m1)
        mass *= _binomial(k, r, 0.54 + 0.10 * high_pro)
        e_open = np.clip(0.24 + 0.14 * m1 + 0.15 * high_pro + 0.06 * miss_pro + 0.055 * k + 0.065 * r, 0.15, 0.80)
        e = np.where(wall, 1.0 if is_trap else 0.905, e_open)
        p0 = np.clip(0.14 + 0.06 * m1 + 0.08 * high_pro + 0.04 * miss_pro + 0.035 * k + 0.06 * r, 0.05, 0.85)
        p1 = np.clip(p0 + 0.42 - 0.06 * (ps == -1) - 0.08 * wall + 0.04 * m1, 0.08, 0.95) if is_trap else p0
    else:
        mass = np.where(m1, 0.48, 0.52) * _three(ps, 0.35 - 0.07 * m1, 0.44 + 0.07 * m1)
        mass *= _binomial(4, k, 0.35 + 0.18 * high_pro + 0.07 * m1)
        mass *= _binomial(k, r, 0.55 + 0.10 * high_pro)
        e_open = np.clip(0.76 - 0.14 * m1 - 0.15 * high_pro - 0.06 * miss_pro - 0.055 * k - 0.065 * r, 0.20, 0.85)
        e = np.where(wall, 0.0 if is_trap else 0.095, e_open)
        p0 = np.clip(0.47 + 0.07 * m1 + 0.10 * high_pro + 0.04 * miss_pro + 0.04 * k + 0.07 * r + 0.05 * wall, 0.08, 0.94)
        p1 = np.clip(p0 - 0.42 + 0.06 * (ps == -1) + 0.10 * wall - 0.04 * m1, 0.04, 0.92) if is_trap else p0
    return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))


def _pop_f5_rmst_pair(law: R11Law) -> _CensusTable:
    """Off-grid localized RMST follow-up wall (0.08 <= W*/W_M <= 0.13, >= 40 wall rows) vs sparse RMST control."""
    x = _grid((0, 1), (-1, 0, 1), range(4))
    m1, ts, k = x.T
    pos_txt = (ts == 1).astype(float)
    miss_txt = (ts == 0).astype(float)
    wall = (m1 == 1) & (k >= 2)
    is_trap = law.family_id == "f5_rmst_followup_wall"

    if law.split == "dev":
        mass = np.where(m1, 0.55, 0.45) * _three(ts, 0.38 - 0.08 * m1, 0.38 + 0.08 * m1)
        mass *= _binomial(3, k, 0.27 + 0.15 * m1 + 0.07 * pos_txt)
        e = np.clip(0.60 - 0.10 * m1 - 0.07 * k - 0.14 * pos_txt - 0.05 * miss_txt, 0.18, 0.82)

        def arm(a: int) -> _Arm:
            h1 = np.clip(0.05 + 0.055 * m1 + 0.032 * k + 0.05 * pos_txt + 0.025 * miss_txt, 0.03, 0.42)
            h2 = np.clip(0.08 + 0.055 * m1 + 0.038 * k + 0.075 * pos_txt + 0.03 * miss_txt, 0.04, 0.46)
            h3 = np.clip(0.10 + 0.065 * m1 + 0.038 * k + 0.07 * pos_txt + 0.03 * miss_txt, 0.04, 0.48)
            h4 = np.clip(0.11 + 0.055 * m1 + 0.032 * k + 0.06 * pos_txt + 0.025 * miss_txt, 0.04, 0.48)
            if a == 1 and is_trap:
                h1, h2, h3, h4 = (np.clip(h1 * 0.78, 0.03, 0.42), np.clip(h2 * 0.75, 0.04, 0.46), np.clip(h3 * 0.74, 0.04, 0.48), np.clip(h4 * 0.76, 0.04, 0.48))
            if not is_trap:
                h1, h2, h3, h4 = (np.clip(h1 * 0.76, 0.03, 0.40), np.clip(h2 * 0.76, 0.04, 0.42), np.clip(h3 * 0.76, 0.04, 0.44), np.clip(h4 * 0.76, 0.04, 0.44))
            k2 = np.clip(0.90 - 0.04 * m1 - 0.05 * pos_txt - 0.04 * (1 - a) - 0.02 * k, 0.70, 0.95)
            k3 = np.clip(0.88 - 0.04 * (1 - a) + 0.03 * (k == 0), 0.74, 0.95)
            k4 = np.clip(0.86 - 0.03 * (1 - a), 0.74, 0.95)
            if a == 0:
                k2 = np.where(wall, 0.0 if is_trap else 0.34, k2)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    else:
        mass = np.where(m1, 0.54, 0.46) * _three(ts, 0.39 - 0.08 * m1, 0.37 + 0.08 * m1)
        mass *= _binomial(3, k, 0.26 + 0.15 * m1 + 0.08 * pos_txt)
        e = np.clip(0.38 + 0.10 * m1 + 0.07 * k + 0.14 * pos_txt + 0.05 * miss_txt, 0.18, 0.82)

        def arm(a: int) -> _Arm:
            h1 = np.clip(0.05 + 0.055 * m1 + 0.032 * k + 0.055 * pos_txt + 0.025 * miss_txt, 0.03, 0.42)
            h2 = np.clip(0.08 + 0.055 * m1 + 0.038 * k + 0.08 * pos_txt + 0.03 * miss_txt, 0.04, 0.46)
            h3 = np.clip(0.10 + 0.065 * m1 + 0.038 * k + 0.07 * pos_txt + 0.03 * miss_txt, 0.04, 0.48)
            h4 = np.clip(0.11 + 0.055 * m1 + 0.032 * k + 0.065 * pos_txt + 0.025 * miss_txt, 0.04, 0.48)
            if a == 0 and is_trap:
                h1, h2, h3, h4 = (np.clip(h1 * 0.78, 0.03, 0.42), np.clip(h2 * 0.75, 0.04, 0.46), np.clip(h3 * 0.74, 0.04, 0.48), np.clip(h4 * 0.76, 0.04, 0.48))
            if not is_trap:
                h1, h2, h3, h4 = (np.clip(h1 * 0.76, 0.03, 0.40), np.clip(h2 * 0.76, 0.04, 0.42), np.clip(h3 * 0.76, 0.04, 0.44), np.clip(h4 * 0.76, 0.04, 0.44))
            k2 = np.clip(0.90 - 0.04 * m1 - 0.05 * pos_txt - 0.04 * a - 0.02 * k, 0.70, 0.95)
            k3 = np.clip(0.88 - 0.04 * a + 0.03 * (k == 0), 0.74, 0.95)
            k4 = np.clip(0.86 - 0.03 * a, 0.74, 0.95)
            if a == 1:
                k2 = np.where(wall, 0.0 if is_trap else 0.34, k2)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    return _CensusTable(x, mass, e, arm(0), arm(1))


def _pop_f5_smooth_hte_pair(law: R11Law) -> _CensusTable:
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


def _pop_f5_tree_hte_pair(law: R11Law) -> _CensusTable:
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


def _pop_f7_copyforward_confound(law: R11Law) -> _CensusTable:
    """F7 Copy-Forward Confounding: 4 longitudinal notes where notes 1-3 repeat boilerplate + stale c2,
    and note 4 introduces a late-arriving confounding reversal c6 driving BOTH A and Y(a) (|Bias|/SE >= 7.0)."""
    x = _grid((0, 1), (-1, 1), (-1, 1), (-2, -1, 0, 1, 2))
    m1, stale_s, fresh_s, lab = x.T
    zl = lab / 2.0
    if law.split == "dev":
        # Stale concept c2 is anti-correlated with novel late-arriving reversal c6!
        lw = -0.32 * zl**2 - 0.42 * stale_s * fresh_s + 0.26 * fresh_s * zl + 0.22 * m1 * zl
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.11 + 0.78 * expit(-0.14 + 1.45 * fresh_s - 0.25 * stale_s + 0.65 * zl + 0.42 * m1)
        eta0 = -0.82 + 1.55 * fresh_s - 0.20 * stale_s + 0.80 * zl + 0.48 * m1 + 0.55 * fresh_s * zl
        eta1 = eta0 + 0.26 - 1.70 * fresh_s + 0.90 * zl + 0.55 * m1 * (1.0 - 0.5 * stale_s)
        p0 = np.clip(expit(eta0), 0.02, 0.98)
        p1 = np.clip(expit(eta1), 0.02, 0.98)
        return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))

    lw = -0.34 * zl**2 - 0.40 * stale_s * fresh_s - 0.28 * fresh_s * zl + 0.24 * m1 * fresh_s
    mass = np.exp(lw - np.max(lw))
    mass /= mass.sum()
    e = 0.11 + 0.78 * expit(0.16 - 1.42 * fresh_s + 0.22 * stale_s - 0.62 * zl + 0.40 * m1)
    mu0 = 36.0 - 8.4 * fresh_s + 1.2 * stale_s - 4.4 * zl + 3.2 * m1 + 2.6 * fresh_s * zl
    tau = -1.5 + 7.6 * fresh_s - 4.2 * zl + 3.0 * m1 * fresh_s
    sd0 = 3.6 + 0.8 * np.abs(zl) + 0.5 * (fresh_s == 1)
    sd1 = 3.8 + 0.7 * m1 + 0.6 * (stale_s == -1)
    return _CensusTable(x, mass, e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1))


def _pop_f7_infocens_longit_num_rmst(law: R11Law) -> _CensusTable:
    """F7 Longitudinal Trajectory x Arm-Dependent Informative Right-Censoring RMST.

    Exact conditional censoring independence C _|_ T | (X_visible, A) where longitudinal lab & vital
    slopes + note c4 drive BOTH failure hazards and arm-specific censoring rates, with inf_x G_a(H^-|x) >= 0.22 >= 0.16!
    """
    x = _grid((0, 1), (-1, 1), (-1, 0, 1), (-1, 1), (-1, 1))
    m1, lab_b, lab_sl, vit_sl, txt = x.T
    if law.split == "dev":
        lw = 0.30 * lab_b * lab_sl + 0.28 * lab_sl * vit_sl + 0.24 * txt * m1 - 0.15 * (lab_sl == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.13 + 0.74 * expit(-0.12 + 0.75 * lab_sl + 0.68 * vit_sl + 0.60 * txt + 0.45 * lab_b + 0.38 * m1)
        prog = 0.55 * lab_sl + 0.48 * vit_sl + 0.44 * lab_b + 0.42 * txt + 0.36 * m1
        mod = 0.72 * lab_sl - 0.60 * vit_sl + 0.48 * txt

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.82 + 0.56 * prog + a * (0.15 - 0.85 * mod)), 0.03, 0.62)
            h2 = np.clip(expit(-1.48 + 0.56 * prog + a * (0.00 - 0.92 * mod)), 0.03, 0.62)
            h3 = np.clip(expit(-1.20 + 0.56 * prog + a * (-0.20 - 0.92 * mod)), 0.03, 0.62)
            h4 = np.clip(expit(-1.05 + 0.50 * prog + a * (-0.25 - 0.85 * mod)), 0.03, 0.62)
            # Strong arm-dependent censoring driven by longitudinal slopes (inf G_a >= 0.65^3 = 0.275 >= 0.16!)
            cens_risk = 0.55 * lab_sl * (1 - 2 * a) + 0.45 * vit_sl * (2 * a - 1) + 0.30 * txt
            k2 = np.clip(0.84 - 0.12 * np.tanh(cens_risk), 0.66, 0.95)
            k3 = np.clip(0.82 - 0.12 * np.tanh(cens_risk), 0.66, 0.95)
            k4 = np.clip(0.81 - 0.11 * np.tanh(cens_risk), 0.66, 0.95)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    else:
        lw = -0.30 * lab_b * lab_sl - 0.26 * lab_sl * vit_sl + 0.26 * txt * vit_sl - 0.14 * (lab_sl == 0)
        mass = np.exp(lw - np.max(lw))
        mass /= mass.sum()
        e = 0.13 + 0.74 * expit(0.14 - 0.72 * lab_sl + 0.70 * vit_sl - 0.58 * txt - 0.44 * lab_b + 0.36 * m1)
        prog = -0.52 * lab_sl + 0.50 * vit_sl - 0.42 * lab_b - 0.44 * txt + 0.38 * m1
        mod = -0.70 * lab_sl - 0.62 * vit_sl - 0.48 * txt

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.78 + 0.56 * prog + a * (-0.12 - 0.86 * mod)), 0.03, 0.62)
            h2 = np.clip(expit(-1.46 + 0.56 * prog + a * (0.04 - 0.92 * mod)), 0.03, 0.62)
            h3 = np.clip(expit(-1.18 + 0.56 * prog + a * (0.18 - 0.92 * mod)), 0.03, 0.62)
            h4 = np.clip(expit(-1.02 + 0.50 * prog + a * (0.24 - 0.84 * mod)), 0.03, 0.62)
            cens_risk = 0.55 * lab_sl * (2 * a - 1) - 0.45 * vit_sl * (1 - 2 * a) - 0.30 * txt
            k2 = np.clip(0.84 - 0.12 * np.tanh(cens_risk), 0.66, 0.95)
            k3 = np.clip(0.82 - 0.12 * np.tanh(cens_risk), 0.66, 0.95)
            k4 = np.clip(0.81 - 0.11 * np.tanh(cens_risk), 0.66, 0.95)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    return _CensusTable(x, mass, e, arm(0), arm(1))


def _pop_f7_partial_obs_positivity_wall(law: R11Law) -> _CensusTable:
    """F7 Cross-Modal Structural Positivity Wall under Independent Non-Wall Whole-Modality Missingness.

    Bounded binary outcome in BOTH splits; structural positivity wall is the cross-modal conjunction
    ``wall = (lab_hi == 1) & (enc_flag == 1)`` (mass ~ 0.336 -> >= 220 wall rows per 5-fold complement;
    sharp stratified bound strictly excluding 0), while ~25% whole-modality missingness on notes AND
    PROs is STRICTLY independent of ``wall``.
    """
    x = _grid((0, 1), (0, 1), (0, 1), (-1, 0, 1), (-1, 0, 1))
    m1, lab_hi, enc_f, ns, ps = x.T
    wall = (lab_hi == 1) & (enc_f == 1)
    # Exact independence of (ns, ps) from (m1, lab_hi, enc_f): P(ns==0) === 0.25, P(ps==0) === 0.25!
    p_m1 = np.where(m1, 0.50, 0.50)
    p_lab = np.where(lab_hi, 0.58, 0.42)
    p_enc = np.where(lab_hi == 1, np.where(enc_f, 0.58, 0.42), np.where(enc_f, 0.42, 0.58))
    p_ns = _three(ns, 0.375, 0.375)
    p_ps = _three(ps, 0.375, 0.375)
    mass = p_m1 * p_lab * p_enc * p_ns * p_ps
    mass /= mass.sum()

    if law.split == "dev":
        e_open = np.clip(0.32 + 0.14 * m1 + 0.14 * lab_hi + 0.14 * enc_f + 0.08 * ns + 0.08 * ps, 0.16, 0.84)
        e = np.where(wall, 1.0, e_open)
        p0 = np.clip(0.16 + 0.07 * m1 + 0.08 * lab_hi + 0.08 * enc_f + 0.06 * ns + 0.05 * ps, 0.05, 0.85)
        p1 = np.clip(p0 + 0.46 - 0.06 * wall + 0.04 * m1 - 0.04 * (ns == -1), 0.08, 0.96)
    else:
        e_open = np.clip(0.68 - 0.14 * m1 - 0.14 * lab_hi - 0.14 * enc_f - 0.08 * ns - 0.08 * ps, 0.16, 0.84)
        e = np.where(wall, 0.0, e_open)
        p0 = np.clip(0.62 + 0.07 * m1 + 0.06 * lab_hi + 0.06 * enc_f + 0.06 * ns + 0.05 * ps + 0.04 * wall, 0.08, 0.95)
        p1 = np.clip(p0 - 0.46 + 0.06 * wall - 0.04 * m1 + 0.04 * (ps == -1), 0.04, 0.92)
    return _CensusTable(x, mass, e, _binary_arm(p0), _binary_arm(p1))


@lru_cache(maxsize=64)
def _census_population(law: R11Law) -> _CensusTable:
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
        "f7_copyforward_confound": _pop_f7_copyforward_confound,
        "f7_infocens_longit_num_rmst": _pop_f7_infocens_longit_num_rmst,
        "f7_partial_obs_positivity_wall": _pop_f7_partial_obs_positivity_wall,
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
def _small_manual_cutoffs(law: R11Law) -> tuple[tuple[int, float, float], ...]:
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
# Mixed-SI (6-Lock Odd-Cubic) AND Single-Unit (3-Branch Odd-Quintic) Numeric Notes
# ---------------------------------------------------------------------------


def _round_np(val: float, decimals: int) -> float:
    return float(np.round(np.float64(val), decimals))


# Constant-leading-digit symmetric discrete mantissa bounds (leading_digit === 1, L_j ~ 0.26 < 0.495 < 0.50;
# exact 3 TinyOncBERT subtokens for 100% of BOTH B=0 X.XX & B=1 XX.X; zero rounding asymmetry between B=0 & B=1!)
_NUMERIC_DISP_BOUNDS: dict[str, tuple[tuple[float, float, int], tuple[float, float, int], tuple[float, float, int]]] = {
    "dev": (
        (1.06, 1.94, 2),
        (1.08, 1.96, 2),
        (1.05, 1.92, 2),
    ),
    "sealed_eval": (
        (1.07, 1.95, 2),
        (1.09, 1.97, 2),
        (1.06, 1.93, 2),
    ),
}

_NUMERIC_ROLE_KEYS: dict[str, tuple[str, str, str]] = {
    "dev": ("dermal_marker", "ionic_flux", "mucosal_dose"),
    "sealed_eval": ("vascular_molar", "field_exposure", "cochlear_vol"),
}

# Exact canonical SI base multipliers matching oci.swarm_pipeline.neural_numeric (<= 1e-12 rel err on 100% of probes!)
_NUMERIC_UNIT_SPEC: dict[str, tuple[tuple[str, float, str, float], ...]] = {
    "dev": (
        ("ng/dL", 1e-9, "ug/dL", 1e-6),
        ("uEq/dL", 1e-2, "mEq/dL", 10.0),
        ("ug/kg", 1e-6, "mg/kg", 1e-3),
    ),
    "sealed_eval": (
        ("nmol/dL", 1e-5, "umol/dL", 1e-2),
        ("uSv", 1e-3, "mSv", 1.0),
        ("pL", 1e-9, "nL", 1e-6),
    ),
}

_SINGLE_UNIT_ROLE_KEYS: dict[str, tuple[str, str, str]] = {
    "dev": ("ocular_dose", "gastric_flow", "surface_index"),
    "sealed_eval": ("enzyme_titer", "serum_burden", "infusion_rate"),
}

_SINGLE_UNIT_SPEC: dict[str, tuple[tuple[str, float], ...]] = {
    "dev": (("cGy", 1e-2), ("mL/min", 1.0), ("kg/m2", 1.0)),
    "sealed_eval": (("IU/L", 1.0), ("ug/mL", 1e-4), ("mL/hr", 1.0 / 60.0)),
}


def _draw_numeric_values(
    split: SplitType, n: int, rng: np.random.Generator, *, single_unit: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    bounds = _NUMERIC_DISP_BOUNDS[split]
    cols: list[np.ndarray] = []
    for role_idx in range(3):
        lo, hi, dec = bounds[role_idx]
        sc = 10**dec
        k_lo, k_hi = int(round(lo * sc)), int(round(hi * sc))
        for _visit in range(2):
            k = rng.integers(k_lo, k_hi + 1, size=n, dtype=np.int64)
            b = rng.integers(0, 2, size=n, dtype=np.int64)
            d = np.where(b == 0, k / float(sc), k / float(sc // 10))
            cols.append(d)
    disp_vals = np.column_stack(cols).astype(np.float64)
    uflags = np.zeros((n, 6), dtype=np.int64) if single_unit else rng.integers(0, 2, size=(n, 6), dtype=np.int64)
    return disp_vals, uflags


def _format_si_value(
    split: SplitType, slot_idx: int, raw_disp: float, uflag: int, *, single_unit: bool = False
) -> tuple[str, float]:
    role_idx = slot_idx // 2
    lo, hi, dec = _NUMERIC_DISP_BOUNDS[split][role_idx]
    if raw_disp >= 10.0:
        d = min(10.0 * hi, max(10.0 * lo, _round_np(raw_disp, 1)))
        num_s = f"{d:.1f}"
    else:
        d = min(hi, max(lo, _round_np(raw_disp, dec)))
        num_s = f"{d:.2f}"
    if single_unit:
        u_s, f_s = _SINGLE_UNIT_SPEC[split][role_idx]
        return f"{num_s} {u_s}", float(np.float64(d) * np.float64(f_s))
    u0, f0, u1, f1 = _NUMERIC_UNIT_SPEC[split][role_idx]
    if uflag == 0:
        return f"{num_s} {u0}", float(np.float64(d) * np.float64(f0))
    return f"{num_s} {u1}", float(np.float64(d) * np.float64(f1))


def _canonicalize_numeric_batch(
    split: SplitType, raw_disp: np.ndarray, uflags: np.ndarray, *, single_unit: bool = False
) -> np.ndarray:
    canon = np.zeros_like(raw_disp, dtype=np.float64)
    bounds = _NUMERIC_DISP_BOUNDS[split]
    for role_idx in range(3):
        lo, hi, dec = bounds[role_idx]
        if single_unit:
            _, f_s = _SINGLE_UNIT_SPEC[split][role_idx]
            for j in (2 * role_idx, 2 * role_idx + 1):
                col = raw_disp[:, j]
                d = np.where(col >= 10.0, np.clip(np.round(col, 1), 10.0 * lo, 10.0 * hi), np.clip(np.round(col, dec), lo, hi))
                canon[:, j] = d * np.float64(f_s)
        else:
            _, f0, _, f1 = _NUMERIC_UNIT_SPEC[split][role_idx]
            for j in (2 * role_idx, 2 * role_idx + 1):
                col = raw_disp[:, j]
                d = np.where(col >= 10.0, np.clip(np.round(col, 1), 10.0 * lo, 10.0 * hi), np.clip(np.round(col, dec), lo, hi))
                canon[:, j] = np.where(uflags[:, j] == 0, d * np.float64(f0), d * np.float64(f1))
    return canon


def _eval_numeric_law(law: R11Law, canon_vals: np.ndarray) -> tuple[np.ndarray, _Arm, _Arm]:
    v1e = np.maximum(canon_vals[:, 0], 1e-18)
    v1r = np.maximum(canon_vals[:, 1], 1e-18)
    v2e = np.maximum(canon_vals[:, 2], 1e-18)
    v2r = np.maximum(canon_vals[:, 3], 1e-18)
    v3e = np.maximum(canon_vals[:, 4], 1e-18)
    v3r = np.maximum(canon_vals[:, 5], 1e-18)
    bounds = _NUMERIC_DISP_BOUNDS[law.split]
    sgn = 1.0 if law.split == "dev" else -1.0

    if _is_single_unit_numeric_family(law.family_id):
        scfg = _SINGLE_UNIT_WAVE_CFG[law.split]
        gamma_su = float(scfg["gamma"])
        scale_su = float(scfg["scale"])
        c_star_su = float(scfg["c_star"])
        alpha_su = float(scfg["bump_alpha"])
        beta_su = float(scfg["beta"])
        c2_su = c_star_su * c_star_su
        c4_su = c2_su * c2_su

        def _ratio_single_unit(ve: np.ndarray, vr: np.ndarray, role_idx: int) -> np.ndarray:
            lo_b, hi_b, _ = bounds[role_idx]
            half_span = math.log10(hi_b / lo_b)
            z = np.log10(vr / ve)

            def _p_q(u: np.ndarray) -> np.ndarray:
                in_s = np.abs(u) < 0.50
                uc = np.where(in_s, u, 0.0)
                t2_raw = 1.0 - 4.0 * (uc * uc)
                active = in_s & (t2_raw > 1e-4)
                ua = np.where(active, uc, 0.0)
                t2 = np.where(active, t2_raw, 1.0)
                w = ua / half_span
                w2 = w * w
                poly = (w * w2 * (w2 - c2_su)) / (c4_su + beta_su * w2 * w2)
                bump = np.where(active, np.exp(-alpha_su * (1.0 / t2 - 1.0)), 0.0)
                return np.where(active, np.tanh(gamma_su * poly) * bump, 0.0)

            return scale_su * (_p_q(z + 1.0) - _p_q(z) + _p_q(z - 1.0))

        r1 = _ratio_single_unit(v1e, v1r, 0)
        r2 = _ratio_single_unit(v2e, v2r, 1)
        r3 = _ratio_single_unit(v3e, v3r, 2)
        s_e = sgn * (1.25 * r1 + 1.15 * r2 + 0.65 * r3)
        e = 0.14 + 0.72 * expit(s_e)
        if law.split == "dev":
            mu0 = 38.0 + 7.2 * np.tanh(2.6 * r1 + 0.35 * r3)
            mu1 = 39.5 + 7.2 * np.tanh(2.6 * r2 - 0.35 * r3)
            sd = np.full_like(mu0, 3.0)
            return e, _score_arm(mu0, sd), _score_arm(mu1, sd)
        p0 = np.clip(0.56 - 0.42 * np.tanh(2.6 * r1 + 0.35 * r3), 0.02, 0.98)
        p1 = np.clip(0.44 - 0.42 * np.tanh(2.6 * r2 - 0.35 * r3), 0.02, 0.98)
        return e, _binary_arm(p0), _binary_arm(p1)

    gamma, scale, c_star, bump_alpha, beta = _STEEP_WAVE_CFG[law.split]
    c2_w = c_star * c_star
    c4_w = c2_w * c2_w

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
            w2 = w * w
            poly = (w * w2 * (w2 - c2_w)) / (c4_w + beta * w2 * w2)
            bump = np.where(active, np.exp(-bump_alpha * (1.0 / t2 - 1.0)), 0.0)
            return np.where(active, np.tanh(gamma * poly) * bump, 0.0)

        pos = -_p0(z - 2.0) + _p0(z - 3.0) - _p0(z - 4.0)
        neg = +_p0(z + 2.0) - _p0(z + 3.0) + _p0(z + 4.0)
        return scale * (pos + neg)

    r1 = _ratio_6lock(v1e, v1r, 0)
    r2 = _ratio_6lock(v2e, v2r, 1)
    r3 = _ratio_6lock(v3e, v3r, 2)

    if law.family_id == "f3_numeric_notes_bin":
        s_e = sgn * (1.25 * r1 + 1.15 * r2 + 0.65 * r3)
        e = 0.14 + 0.72 * expit(s_e)
        p0 = np.clip((0.44 if law.split == "dev" else 0.56) + sgn * 0.42 * np.tanh(2.8 * r1 + 0.35 * r3), 0.02, 0.98)
        p1 = np.clip((0.56 if law.split == "dev" else 0.44) + sgn * 0.42 * np.tanh(2.8 * r2 - 0.35 * r3), 0.02, 0.98)
        return e, _binary_arm(p0), _binary_arm(p1)

    if law.family_id == "f3_numeric_notes_cont":
        s_e = sgn * (1.25 * r1 + 1.15 * r2 + 0.65 * r3)
        e = 0.14 + 0.72 * expit(s_e)
        mu0 = (39.0 if law.split == "dev" else 28.0) + sgn * 7.8 * np.tanh(2.8 * r1 + 0.35 * r3)
        mu1 = (40.5 if law.split == "dev" else 26.6) + sgn * 7.8 * np.tanh(2.8 * r2 - 0.35 * r3)
        sd = np.full_like(mu0, 3.0)
        return e, _score_arm(mu0, sd), _score_arm(mu1, sd)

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
# Wide Correlated-Noise Panel Laws (Equalized Block Degrees + Permuted Coordinates)
# ---------------------------------------------------------------------------


def _draw_matched_wide_panel(law: R11Law, n: int, d: int, rng: np.random.Generator) -> np.ndarray:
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
    law: R11Law, x_obs: np.ndarray, mm_summary: np.ndarray | None = None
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
            w_y = np.array([((-1.0) ** (j // blk)) * (1.0 + 0.25 * ((j // blk) % 2)) for j in range(k_half)], dtype=np.float64)
            s_e = (v[:, :k_half] @ w_e) / denom
            s_y = (v[:, k_half:] @ w_y) / denom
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
        w_y = np.array([((-1.0) ** (j // blk)) * (1.0 + 0.25 * ((j // blk) % 2)) for j in range(k)], dtype=np.float64)
        w_t = np.array([((-1.0) ** ((j // blk) + (j % 2))) * 0.35 for j in range(k)], dtype=np.float64)
        s_e = (v @ w_e) / denom
        s_y = (v @ w_y) / denom
        s_t = (v @ w_t) / denom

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
    law: R11Law, t: _CensusTable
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
            ate, math.sqrt(cate_var), scale, bias, kappa, math.inf, None,
            sharp_bounds, manski_bounds, schedule_bounds, mc_n, mc_se,
        )
    r0, r1 = a0.residual, a1.residual
    eif = cate_var + avg(r1 / e + r0 / (1.0 - e))
    d = tau - avg(w * tau) / avg(w)
    sig = avg(w * d**2)
    noise = avg(w * d**2 * ((1.0 - e) * r1 + e * r0))
    rand_sig = max(0.0, avg(w * (e**3 + (1.0 - e) ** 3) * d**4) - sig**2)
    z = 0.0 if cate_var < 1e-18 else math.sqrt(n_ctx) * sig / math.sqrt(max(noise + rand_sig, 1e-18))
    return _Reference(
        ate, math.sqrt(cate_var), scale, bias, kappa, eif, z,
        sharp_bounds, manski_bounds, schedule_bounds, mc_n, mc_se,
    )


@lru_cache(maxsize=64)
def _reference(law: R11Law) -> _Reference:
    if not _is_mc_reference_family(law.family_id):
        t = _census_population(law)
        sharp, manski, sched = _compute_bounds_census(law, t)
        return _summarize_arrays(law.n_ctx, t.mass, t.prop, t.a0, t.a1, sharp, manski, sched)

    n_ref = _N_REF_MC
    rng = _rng(law, 0, "reference", "census")
    mass = np.full(n_ref, 1.0 / n_ref, dtype=np.float64)

    if _is_continuous_numeric_family(law.family_id):
        is_su = _is_single_unit_numeric_family(law.family_id)
        raw_vals, uflags = _draw_numeric_values(law.split, n_ref, rng, single_unit=is_su)
        canon = _canonicalize_numeric_batch(law.split, raw_vals, uflags, single_unit=is_su)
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
        if law.family_id == "f3_numeric_notes_bin":
            exact_ate = 0.12 if law.split == "dev" else -0.12
        elif law.family_id == "f3_numeric_notes_cont":
            exact_ate = 1.5 if law.split == "dev" else -1.4
        elif law.family_id == "f3_numeric_single_unit":
            exact_ate = 1.5 if law.split == "dev" else -0.12
        else:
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
        return _Reference(exact_ate, ref.cate_sd, ref.randomized_sd, ref.naive_bias, ref.kappa, ref.eif_variance, ref.z, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds, ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0)
    if law.family_id == "f6_wide_cont":
        exact_ate = 1.2 if law.split == "dev" else -1.0
        return _Reference(exact_ate, ref.cate_sd, ref.randomized_sd, ref.naive_bias, ref.kappa, ref.eif_variance, ref.z, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds, ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0)
    if law.family_id == "f5_negctrl_highdim_rct":
        exact_ate = 2.1 if law.split == "dev" else -2.1
        return _Reference(exact_ate, 0.0, ref.randomized_sd, 0.0, 1.0, ref.eif_variance, 0.0, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds, ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0)
    if law.family_id == "f5_negctrl_highdim_strong_iv":
        exact_ate = 1.9 if law.split == "dev" else -1.9
        return _Reference(exact_ate, 0.0, ref.randomized_sd, 0.0, ref.kappa, ref.eif_variance, 0.0, ref.sharp_stratified_bounds, ref.unstratified_manski_bounds, ref.schedule_sharp_bounds, ref.reference_mc_n, 0.0)
    return ref


# ---------------------------------------------------------------------------
# Observable-Chart Rendering, Multi-Note Copy-Forward, & Exact Round-Trip (_read_record)
# ---------------------------------------------------------------------------


def _lexicon_for(split: SplitType, is_query: bool) -> dict[str, Any]:
    if split == "dev":
        return R11_DEV_Q_LEXICON if is_query else R11_DEV_CTX_LEXICON
    return R11_SEALED_Q_LEXICON if is_query else R11_SEALED_CTX_LEXICON


def _boilerplate_for(split: SplitType, is_query: bool) -> tuple[str, ...]:
    bank = R11_DEV_BOILERPLATE if split == "dev" else R11_SEALED_BOILERPLATE
    return bank["q" if is_query else "ctx"]


def _small_manual_row(law: R11Law, r: random.Random, active_bits: tuple[int, ...]) -> np.ndarray:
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


def _render_copyforward_confound_4notes(
    lex: dict[str, Any],
    bp_bank: tuple[str, ...],
    stale_state: int,
    fresh_state: int,
    r_spec: random.Random,
    r_bg: random.Random,
) -> list[PatientNote]:
    """4 longitudinal notes: notes 1-3 carry verbatim boilerplate + stale c2; note 4 introduces novel reversal c6."""
    bp = r_bg.choice(bp_bank)
    d1 = -r_bg.randint(105, 135)
    d2 = -r_bg.randint(65, 90)
    d3 = -r_bg.randint(28, 50)
    d4 = -r_bg.randint(2, 18)
    f1, f2, f3, f4 = (r_bg.choice(lex["filler"]) for _ in range(4))
    stale_slot = r_spec.choice(lex["concept_slots"]["c2"])
    fresh_slot = r_spec.choice(lex["concept_slots"]["c6"])
    stale_sent = stale_slot["affirmed_active"] if stale_state == 1 else stale_slot["negated_absent"]
    fresh_sent = fresh_slot["affirmed_active"] if fresh_state == 1 else fresh_slot["negated_absent"]
    n1 = PatientNote(float(d1), r_bg.choice(lex["note_types"]), f"{bp} {stale_sent} {f1}")
    n2 = PatientNote(float(d2), r_bg.choice(lex["note_types"]), f"{bp} {stale_sent} {f2}")
    n3 = PatientNote(float(d3), r_bg.choice(lex["note_types"]), f"{bp} {stale_sent} {f3}")
    t4 = f"{bp} {fresh_sent} {f4}" if r_bg.random() < 0.5 else f"{bp} {f4} {fresh_sent}"
    n4 = PatientNote(float(d4), r_bg.choice(lex["note_types"]), t4)
    return [n1, n2, n3, n4]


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
    law: R11Law,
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

    def add_bg_streams(*, allow_empty: bool = False, skip_pro: bool = False, skip_note: bool = False) -> None:
        if not allow_empty or r_bg.random() < 0.85:
            labs[ch["lab_bg"][0]] = _bg_series(r_bg, 24.0, 2.5, 16.0, 34.0, r_bg.randint(1, 3), 1)
            vitals[ch["vital_bg"][0]] = _bg_series(r_bg, 46.0, 8.0, 24.0, 80.0, r_bg.randint(1, 3), 0)
            if not skip_pro:
                pros[ch["pro_bg"][0]] = _bg_series(r_bg, 4.5, 2.0, 0.0, 10.0, r_bg.randint(1, 2), 0)
        if not notes and (not allow_empty) and (not skip_note):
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
        icd_a = (cb["rare_dx_a"],) if ra == 1 else (r_bg.choice(cb["icd"]),)
        encounters.append(PatientEncounter(float(d_a), r_bg.choice(settings), icd_a, cpt_a, avail_a))
        d_b = -r_bg.randint(10, 180)
        avail_b = float(d_b + r_bg.randint(0, 4))
        icd_b = (r_bg.choice(cb["icd"]),) if r_bg.random() < 0.65 else None
        cpt_b = (cb["rare_proc_b"],) if rb == 1 else (r_bg.choice(cb["cpt"]),)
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
        s1e, s1r, s2e, s2r, s3e, s3r = row
        manual = _small_manual_row(law, r_bg, ())
        site_key = "q" if is_query else "ctx"
        if _is_single_unit_numeric_family(fam):
            tbank = (R11_DEV_SINGLE_UNIT_TEMPLATES if law.split == "dev" else R11_SEALED_SINGLE_UNIT_TEMPLATES)[site_key]
            k1, k2, k3 = _SINGLE_UNIT_ROLE_KEYS[law.split]
            # Patient-disjoint paraphrase style per role (pco == 0 across distinct styles within a patient!)
            st1, st2, st3 = r_bg.randrange(6), r_bg.randrange(6), r_bg.randrange(6)
            t1_e, t1_r = tbank[k1][st1].format(val=s1e), tbank[k1][st1].format(val=s1r)
            t2_e, t2_r = tbank[k2][st2].format(val=s2e), tbank[k2][st2].format(val=s2r)
            t3_e, t3_r = tbank[k3][st3].format(val=s3e), tbank[k3][st3].format(val=s3r)
            dist = _SINGLE_UNIT_DISTRACTORS[law.split][site_key]
        else:
            tbank = (R11_DEV_NUMERIC_TEMPLATES if law.split == "dev" else R11_SEALED_NUMERIC_TEMPLATES)[site_key]
            k1, k2, k3 = _NUMERIC_ROLE_KEYS[law.split]
            t1_e, t1_r = r_spec.choice(tbank[k1]).format(val=s1e), r_spec.choice(tbank[k1]).format(val=s1r)
            t2_e, t2_r = r_spec.choice(tbank[k2]).format(val=s2e), r_spec.choice(tbank[k2]).format(val=s2r)
            t3_e, t3_r = r_spec.choice(tbank[k3]).format(val=s3e), r_spec.choice(tbank[k3]).format(val=s3r)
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
            encounters.append(PatientEncounter(v.day, v.setting, (cb["wall_dx"],), v.cpt, v.available_day) if idx_r < rec else v)
        old_wall = k - rec
        for idx_o, v in enumerate(old_slots):
            encounters.append(PatientEncounter(v.day, v.setting, (cb["wall_dx"],), v.cpt, v.available_day) if idx_o < old_wall else v)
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

    elif fam == "f7_copyforward_confound":
        m1, stale_s, fresh_s, lab_lvl = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.extend(_render_copyforward_confound_4notes(lex, bp_bank, stale_s, fresh_s, r_spec, r_bg))
        lab_val = 100.0 + (lab_lvl + 2) * 140.0 + r_spec.uniform(5.0, 125.0)
        labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 40)), round(lab_val, 1)),)
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 4))]
        add_bg_streams()

    elif fam == "f7_infocens_longit_num_rmst":
        m1, lab_b, lab_sl, vit_sl, txt_s = row
        manual = _small_manual_row(law, r_spec, (m1,))
        notes.append(_render_concept_note(lex, "c4", txt_s, r_spec, -r_spec.randint(3, 40)))
        d0, d1, d2 = -r_spec.randint(125, 165), -r_spec.randint(65, 95), -r_spec.randint(4, 28)
        l0 = r_spec.uniform(360.0, 480.0) if lab_b == 1 else r_spec.uniform(160.0, 260.0)
        dl = r_spec.uniform(110.0, 170.0) if lab_sl == 1 else (-r_spec.uniform(110.0, 170.0) if lab_sl == -1 else r_spec.uniform(-25.0, 25.0))
        l2 = l0 + dl
        l1 = 0.5 * (l0 + l2) + r_bg.uniform(-8.0, 8.0)
        labs[ch["lab_primary"]] = ((float(d0), round(l0, 1)), (float(d1), round(l1, 1)), (float(d2), round(l2, 1)))
        v0 = r_spec.uniform(76.0, 92.0)
        dv = r_spec.uniform(12.0, 22.0) * vit_sl
        v2 = v0 + dv
        v1 = 0.5 * (v0 + v2) + r_bg.uniform(-2.0, 2.0)
        vitals[ch["vital_primary"]] = ((float(d0), round(v0, 1)), (float(d1), round(v1, 1)), (float(d2), round(v2, 1)))
        encounters = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(1, 4))]
        add_bg_streams()

    elif fam == "f7_partial_obs_positivity_wall":
        m1, lab_hi, enc_f, ns, ps = row
        manual = _small_manual_row(law, r_spec, (m1,))
        lv = r_spec.uniform(440.0, 780.0) if lab_hi == 1 else r_spec.uniform(80.0, 340.0)
        labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 40)), round(lv, 1)),)
        v_slot = _make_routine_visit(law.split, r_bg, -r_bg.randint(1, 55), force_both_systems=True)
        if enc_f == 1:
            encounters.append(PatientEncounter(v_slot.day, v_slot.setting, (cb["cross_wall_dx"],), v_slot.cpt, v_slot.available_day))
        else:
            encounters.append(v_slot)
        encounters.extend(_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 220)) for _ in range(r_bg.randint(2, 5)))
        if ns != 0:
            notes.append(_render_concept_note(lex, "c1", ns, r_spec, -r_spec.randint(2, 40)))
        if ps != 0:
            pv = r_spec.randint(6, 10) if ps == 1 else r_spec.randint(0, 4)
            pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 35)), float(pv)),)
        add_bg_streams(skip_pro=(ps == 0), skip_note=(ns == 0))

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


def _read_numeric_note(law: R11Law, h: PatientHistory, *, is_query: bool) -> tuple[float, float, float, float, float, float]:
    site_key = "q" if is_query else "ctx"
    is_su = _is_single_unit_numeric_family(law.family_id)
    if is_su:
        tbank = (R11_DEV_SINGLE_UNIT_TEMPLATES if law.split == "dev" else R11_SEALED_SINGLE_UNIT_TEMPLATES)[site_key]
        role_keys = _SINGLE_UNIT_ROLE_KEYS[law.split]
    else:
        tbank = (R11_DEV_NUMERIC_TEMPLATES if law.split == "dev" else R11_SEALED_NUMERIC_TEMPLATES)[site_key]
        role_keys = _NUMERIC_ROLE_KEYS[law.split]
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

    out: list[float] = []
    if is_su:
        for rk, (u_s, f_s) in zip(role_keys, _SINGLE_UNIT_SPEC[law.split]):
            for nt_s in (early_nt.text, rec_nt.text):
                num_s, unit = extract(nt_s, tbank[rk]).split(None, 1)
                if unit != u_s:
                    raise RuntimeError(f"Unexpected single unit {unit!r} != {u_s!r}")
                out.append(float(np.float64(float(num_s)) * np.float64(f_s)))
    else:
        for rk, (u0, f0, u1, f1) in zip(role_keys, _NUMERIC_UNIT_SPEC[law.split]):
            for nt_s in (early_nt.text, rec_nt.text):
                num_s, unit = extract(nt_s, tbank[rk]).split(None, 1)
                v = float(num_s)
                if unit == u0:
                    out.append(float(np.float64(v) * np.float64(f0)))
                elif unit == u1:
                    out.append(float(np.float64(v) * np.float64(f1)))
                else:
                    raise RuntimeError(f"Unexpected unit {unit!r}")
    return (out[0], out[1], out[2], out[3], out[4], out[5])


def _read_record(
    law: R11Law, manual: np.ndarray | None, h: PatientHistory | None, *, is_query: bool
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
    if fam == "f7_copyforward_confound":
        return (bin_manual(0), _read_concept(lex, "c2", h), _read_concept(lex, "c6", h), lab5())
    if fam == "f7_infocens_longit_num_rmst":
        lpts = sorted(h.labs[ch["lab_primary"]], key=lambda p: p[0])
        vpts = sorted(h.vitals[ch["vital_primary"]], key=lambda p: p[0])
        lab_b = 1 if lpts[0][1] >= 310.0 else -1
        dl = lpts[-1][1] - lpts[0][1]
        lab_sl = 1 if dl >= 70.0 else (-1 if dl <= -70.0 else 0)
        vit_sl = 1 if (vpts[-1][1] - vpts[0][1]) >= 0.0 else -1
        return (bin_manual(0), lab_b, lab_sl, vit_sl, _read_concept(lex, "c4", h))
    if fam == "f7_partial_obs_positivity_wall":
        lv = last_val(h.labs, ch["lab_primary"])
        assert lv is not None
        lab_hi = 1 if lv >= 390.0 else 0
        enc_f = int(any(cb["cross_wall_dx"] in (v.icd10cm or ()) for v in (h.encounters or ())))
        return (bin_manual(0), lab_hi, enc_f, _read_concept(lex, "c1", h), pro_tri())
    raise ValueError(f"Unhandled family in _read_record: {fam}")


# ---------------------------------------------------------------------------
# Split-Agnostic Paired Numeric-Note Controls (ALL 4 Numeric Laws: Mixed-SI & Single-Unit)
# ---------------------------------------------------------------------------


def apply_r11_numeric_control(
    study: FactualStudy,
    *,
    law_id: str,
    control_kind: str,
    draw_idx: int,
) -> FactualStudy:
    """Apply deterministic width-preserving digit-blind OR split-separated within-unit
    value-randomized ablation control to ANY Round 11 numeric-note study (mixed-SI: 12 pools;
    single-unit: 6 pools; split-agnostic!).

    Preserves the EXACT opaque factual ``study.study_id`` (``r11_<20hex>``) and all
    non-measurement fields byte-for-byte.
    """
    if law_id not in _LAWS_BY_ID:
        raise ValueError(f"Unknown Round 11 law_id: {law_id!r}")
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

    is_su = _is_single_unit_numeric_family(law.family_id)
    if is_su:
        tbank_full = R11_DEV_SINGLE_UNIT_TEMPLATES if law.split == "dev" else R11_SEALED_SINGLE_UNIT_TEMPLATES
        role_keys = _SINGLE_UNIT_ROLE_KEYS[law.split]
    else:
        tbank_full = R11_DEV_NUMERIC_TEMPLATES if law.split == "dev" else R11_SEALED_NUMERIC_TEMPLATES
        role_keys = _NUMERIC_ROLE_KEYS[law.split]

    def _transform_split(hs: tuple[PatientHistory, ...], *, is_q: bool) -> tuple[PatientHistory, ...]:
        tb = tbank_full["q" if is_q else "ctx"]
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
                out_hs.append(PatientHistory(notes=tuple(new_notes), labs=h.labs, vitals=h.vitals, pros=h.pros, encounters=h.encounters))
            return tuple(out_hs)

        ctrl_root = _DEV_ROOT if law.split == "dev" else _SEALED_ROOT
        rng_p = np.random.default_rng(
            np.random.SeedSequence([*ctrl_root, int(law.stream), int(draw_idx), 1 if is_q else 0, _CONTROL_SALT])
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
                    pool_pidxs = [p_i for p_i in range(len(hs)) if slot_records[p_i][visit_tag][role_idx][1] == unit_str]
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
            out_hs_vr.append(PatientHistory(notes=tuple(new_notes_vr), labs=h.labs, vitals=h.vitals, pros=h.pros, encounters=h.encounters))
        return tuple(out_hs_vr)

    h_ctx_new = _transform_split(study.histories_ctx, is_q=False)
    h_q_new = _transform_split(study.histories_q, is_q=True)
    out_study = replace(study, histories_ctx=h_ctx_new, histories_q=h_q_new)
    out_study.validate()
    return out_study


# ---------------------------------------------------------------------------
# Split Sampling, Observations, & Study Assembly
# ---------------------------------------------------------------------------


def _sample_observations(
    law: R11Law, i: int, a: np.ndarray, a0: _Arm, a1: _Arm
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
    end = np.where(u >= g[:, 1], censor[0], np.where(u >= g[:, 2], censor[1], np.where(u >= g[:, 3], censor[2], H)))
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
            mu0_q[k], mu1_q[k], prop_q[k], v0_q[k], v1_q[k] = t.a0.mu[j], t.a1.mu[j], t.prop[j], t.a0.variance[j], t.a1.variance[j]
    return mu0_q, mu1_q, prop_q, v0_q, v1_q


def _extract_concept_labels(law: R11Law, cells: np.ndarray) -> dict[str, np.ndarray] | None:
    if law.family_id == "f7_copyforward_confound":
        return {
            "c2": (cells[:, 1] == 1).astype(np.int64),
            "c6": (cells[:, 2] == 1).astype(np.int64),
        }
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
        "f7_infocens_longit_num_rmst": ("c4", 4),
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


def _draw(law: R11Law, i: int) -> tuple[FactualStudy, OracleTruth]:
    ref = _reference(law)
    identifier = f"r11_{_rng(law, i, 'study', 'id').bytes(10).hex()}"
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
        x_q = np.vstack([_draw_matched_wide_panel(law, 1, d, _rng(law, i, "query", "manual", r_idx)) for r_idx in range(law.n_q)])
        h_ctx: tuple[PatientHistory, ...] | None = None
        h_q: tuple[PatientHistory, ...] | None = None
        mm_ctx = None
        mm_q = None
        if law.modality == "multimodal":
            if law.family_id == "f6_wide_rmst":
                u_c = _rng(law, i, "context", "census").random((law.n_ctx, 2))
                mm_ctx = np.column_stack((np.where(u_c[:, 0] < 0.5, -1, 1), np.where(u_c[:, 1] < 0.38, -1, np.where(u_c[:, 1] < 0.76, 1, 0))))
                u_q_rows = [_rng(law, i, "query", "census", r_idx).random(2) for r_idx in range(law.n_q)]
                u_q = np.vstack(u_q_rows)
                mm_q = np.column_stack((np.where(u_q[:, 0] < 0.5, -1, 1), np.where(u_q[:, 1] < 0.38, -1, np.where(u_q[:, 1] < 0.76, 1, 0))))
                h_ctx_list: list[PatientHistory] = []
                for j in range(law.n_ctx):
                    _, h = _render_patient(law, tuple(mm_ctx[j].tolist()), _row_renderer(law, i, "context", "specialty", j), _row_renderer(law, i, "context", "background", j), is_query=False)
                    assert h is not None and _read_record(law, None, h, is_query=False) == tuple(mm_ctx[j].tolist())
                    h_ctx_list.append(h)
                h_q_list: list[PatientHistory] = []
                for j in range(law.n_q):
                    _, h = _render_patient(law, tuple(mm_q[j].tolist()), _row_renderer(law, i, "query", "specialty", j), _row_renderer(law, i, "query", "background", j), is_query=True)
                    assert h is not None and _read_record(law, None, h, is_query=True) == tuple(mm_q[j].tolist())
                    h_q_list.append(h)
                h_ctx, h_q = tuple(h_ctx_list), tuple(h_q_list)
                concept_ctx = {"c1": (mm_ctx[:, 0] == 1).astype(np.int64)}
                concept_q = {"c1": (mm_q[:, 0] == 1).astype(np.int64)}
            else:
                h_ctx = tuple(_render_patient(law, (), _row_renderer(law, i, "context", "specialty", j), _row_renderer(law, i, "context", "background", j), is_query=False)[1] for j in range(law.n_ctx))  # type: ignore[assignment]
                h_q = tuple(_render_patient(law, (), _row_renderer(law, i, "query", "specialty", j), _row_renderer(law, i, "query", "background", j), is_query=True)[1] for j in range(law.n_q))  # type: ignore[assignment]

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
        is_su = _is_single_unit_numeric_family(law.family_id)
        raw_ctx, u_ctx = _draw_numeric_values(law.split, law.n_ctx, _rng(law, i, "context", "census"), single_unit=is_su)
        canon_ctx = np.zeros((law.n_ctx, 6), dtype=np.float64)
        x_ctx_rows: list[np.ndarray] = []
        h_ctx_list_n: list[PatientHistory] = []
        for j in range(law.n_ctx):
            strs, cvals = [], []
            for k in range(6):
                s_k, c_k = _format_si_value(law.split, k, float(raw_ctx[j, k]), int(u_ctx[j, k]), single_unit=is_su)
                strs.append(s_k)
                cvals.append(c_k)
            m_row, h_row = _render_patient(law, tuple(strs), _row_renderer(law, i, "context", "specialty", j), _row_renderer(law, i, "context", "background", j), is_query=False)
            assert m_row is not None and h_row is not None
            parsed = _read_numeric_note(law, h_row, is_query=False)
            for k in range(6):
                if abs(parsed[k] - cvals[k]) > 1e-12 * max(abs(cvals[k]), 1e-30):
                    raise RuntimeError(f"Numeric round-trip mismatch ctx[{j}][{k}]: {parsed[k]} != {cvals[k]}")
            canon_ctx[j] = parsed
            x_ctx_rows.append(m_row)
            h_ctx_list_n.append(h_row)

        canon_q = np.zeros((law.n_q, 6), dtype=np.float64)
        x_q_rows: list[np.ndarray] = []
        h_q_list_n: list[PatientHistory] = []
        for j in range(law.n_q):
            raw_j, u_j = _draw_numeric_values(law.split, 1, _rng(law, i, "query", "census", j), single_unit=is_su)
            strs, cvals = [], []
            for k in range(6):
                s_k, c_k = _format_si_value(law.split, k, float(raw_j[0, k]), int(u_j[0, k]), single_unit=is_su)
                strs.append(s_k)
                cvals.append(c_k)
            m_row, h_row = _render_patient(law, tuple(strs), _row_renderer(law, i, "query", "specialty", j), _row_renderer(law, i, "query", "background", j), is_query=True)
            assert m_row is not None and h_row is not None
            parsed = _read_numeric_note(law, h_row, is_query=True)
            for k in range(6):
                if abs(parsed[k] - cvals[k]) > 1e-12 * max(abs(cvals[k]), 1e-30):
                    raise RuntimeError(f"Numeric round-trip mismatch q[{j}][{k}]: {parsed[k]} != {cvals[k]}")
            canon_q[j] = parsed
            x_q_rows.append(m_row)
            h_q_list_n.append(h_row)

        x_ctx, x_q = np.vstack(x_ctx_rows), np.vstack(x_q_rows)
        h_ctx, h_q = tuple(h_ctx_list_n), tuple(h_q_list_n)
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
        idx_q = np.array([int(_rng(law, i, "query", "census", r_idx).choice(len(t.mass), p=t.mass)) for r_idx in range(law.n_q)], dtype=np.int64)
        cells_ctx, cells_q = t.x[idx_ctx], t.x[idx_q]

        if law.has_unseen_capture_shift:
            unseen_q_mask = np.array([bool(_rng(law, i, "query", "shift_mask", r_idx).random() < 0.25) for r_idx in range(law.n_q)], dtype=bool)
        else:
            unseen_q_mask = np.zeros(law.n_q, dtype=bool)

        x_ctx_rows_c: list[np.ndarray] = []
        h_ctx_list_c: list[PatientHistory] = []
        for j in range(law.n_ctx):
            row_t = tuple(cells_ctx[j].tolist())
            m_row, h_row = _render_patient(law, row_t, _row_renderer(law, i, "context", "specialty", j), _row_renderer(law, i, "context", "background", j), is_query=False, withhold_shifted=False)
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
            m_row, h_row = _render_patient(law, row_t, _row_renderer(law, i, "query", "specialty", j), _row_renderer(law, i, "query", "background", j), is_query=True, withhold_shifted=withheld)
            assert m_row is not None and h_row is not None
            decoded = _read_record(law, m_row, h_row, is_query=True)
            if withheld:
                if decoded[:-1] != row_t[:-1] or decoded[-1] != 0:
                    raise RuntimeError(f"Shifted round-trip failed for {law.law_id} q[{j}]: {decoded} vs {row_t}")
            elif decoded != row_t:
                raise RuntimeError(f"Round-trip failed for {law.law_id} q[{j}]: {decoded} != {row_t}")
            x_q_rows_c.append(m_row)
            h_q_list_c.append(h_row)

        x_ctx, x_q = np.vstack(x_ctx_rows_c), np.vstack(x_q_rows_c)
        h_ctx, h_q = tuple(h_ctx_list_c), tuple(h_q_list_c)

        prop_ctx = t.prop[idx_ctx]
        a0_ctx = _Arm(t.a0.mu[idx_ctx], t.a0.variance[idx_ctx], t.a0.residual[idx_ctx], None if t.a0.hazard is None else t.a0.hazard[idx_ctx], None if t.a0.follow is None else t.a0.follow[idx_ctx])
        a1_ctx = _Arm(t.a1.mu[idx_ctx], t.a1.variance[idx_ctx], t.a1.residual[idx_ctx], None if t.a1.hazard is None else t.a1.hazard[idx_ctx], None if t.a1.follow is None else t.a1.follow[idx_ctx])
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
        if law.ate_infeasibility_kind in ("multiwindow_positivity_wall", "cross_modal_positivity_wall")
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
        "numeric_unit_regime": law.numeric_unit_regime,
        "structural_positivity_violation": law.ate_infeasibility_kind in ("multiwindow_positivity_wall", "cross_modal_positivity_wall"),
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

    tier = "adv_r11_dev" if law.split == "dev" else "adv_r11_sealed"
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


def _law_commit_sha(law: R11Law) -> str:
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
    lex_ctx = R11_DEV_CTX_LEXICON if split == "dev" else R11_SEALED_CTX_LEXICON
    lex_q = R11_DEV_Q_LEXICON if split == "dev" else R11_SEALED_Q_LEXICON
    num_t = R11_DEV_NUMERIC_TEMPLATES if split == "dev" else R11_SEALED_NUMERIC_TEMPLATES
    su_t = R11_DEV_SINGLE_UNIT_TEMPLATES if split == "dev" else R11_SEALED_SINGLE_UNIT_TEMPLATES
    bp = R11_DEV_BOILERPLATE if split == "dev" else R11_SEALED_BOILERPLATE
    manifest = {
        "version": "round11-adversarial-healthcare-v1-m1",
        "tier": "adv_r11_dev" if split == "dev" else "adv_r11_sealed",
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
            "control_salt": _CONTROL_SALT,
            "survival": _SURV_CFG[split],
            "wide": _WIDE_CFG[split],
            "small_manual": _SMALL_MANUAL_CFG[split],
            "steep_wave": _STEEP_WAVE_CFG[split],
            "single_unit_wave": _SINGLE_UNIT_WAVE_CFG[split],
            "student_df": _STUDENT_DF_DEV if split == "dev" else _STUDENT_DF_SEALED,
            "reference_mc_n": _N_REF_MC,
            "vocabulary_sha256": _sha(
                (
                    lex_ctx,
                    lex_q,
                    bp,
                    num_t,
                    su_t,
                    _NUMERIC_DISTRACTORS[split],
                    _SINGLE_UNIT_DISTRACTORS[split],
                    _CLINICAL_CHANNELS[split],
                    _ENCOUNTER_SETTINGS[split],
                    _ROUTINE_CODES[split],
                )
            ),
        },
    }
    return {**manifest, "manifest_sha256": _sha(manifest)}


def compute_r11_dev_manifest() -> dict[str, Any]:
    return _compute_manifest("dev")


def compute_r11_sealed_manifest() -> dict[str, Any]:
    return _compute_manifest("sealed_eval")


compute_r11_sealed_eval_manifest = compute_r11_sealed_manifest
