"""Round 5 Generalization, Support-Stress & Multi-Tokenizer-Balanced Companion Suite.

Commissioned for Round 3 following Astra's ``0b017be1`` audit (§1.1, §1.2, §2.1, §2.2, §3, §4)
WITHOUT touching ANY of the five permanently retired locked suites (``R1 v2``, ``R2 v2``,
``Power v2``, ``R3 v1``, ``R4 v1``), ``content_free_text_controls.py``, or ``metrics.py``.

Key Round 5 Advances:
1. **Zero Surface OR Tokenizer Shortcuts (solving Astra ``0b017be1`` §4):**
   - 4-way strictly disjoint natural clinical oncology site lexicons
     (``R5_DEV_CTX_LEXICON``, ``R5_DEV_Q_LEXICON``, ``R5_SEALED_CTX_LEXICON``,
     ``R5_SEALED_Q_LEXICON``) with 8 diverse template slots per concept x 4 concepts x 4
     polarity states + 12 routine wrappers + 4 note types = 144 strings/site (576 total).
   - 0% exact & 0% 4-gram overlap across all 6 site pairs, rendered ``ctx vs q``, AND
     against ALL 8 prior suites (Tier 1, D, F, R1 v2, R2 v2, Power v2, R3 v1, R4 v1).
   - **Exact per-slot surface AND tokenizer subtoken balance across all 4 polarity states**:
     every slot matches ``ordered_word_lens``, ``sorted_word_lens``, ``len(s)``, ``C=0``,
     ``H=0``, ``U=1``, ``digits=0``, AND ``subtoken_pieces_per_word`` under ``TinyOncBERT``
     (as well as ``PubMedBERT`` / ``ModernBERT`` BPE), so BOTH ``content_free_text_controls``
     AND ``tokenizer_surface_controls`` (including within-site 5-fold OOF, cross-draw
     familiar-vs-unseen Check 7, within-site held-out template-family ``GroupKFold``, and
     across-site ``ctx -> q``) collapse cleanly to random chance!
2. **8 Realistic Messy-EHR Laws Spanning All 4 ``hte_power_regime``s:**
   - **Pair 1 — Varied Confounding-Alignment Exact Nulls (NOT ``eta_e = c * g_prog + noise``!):**
     - ``r5_01_mod_align_renal_pro_null_cont`` (``null``, continuous multimodal, MAR manual +
       renal/hepatic ratio x age spline x PRO symptom trajectory, ``corr ~ 0.65-0.75``,
       ``n_ctx=1000``, ``naive_bias/EIF_SE >= 8``).
     - ``r5_02_strong_align_multimodal_null_bin`` (``null``, binary multimodal, weight-loss
       hinge x marrow suppression + platelet nadir x thrombosis + LDH/calcium nonlinearities,
       distinct prescribing logit, ``corr ~ 0.85-0.92``, ``n_ctx=1200``, ``naive_bias/EIF_SE >= 10``).
   - **Pair 2 — Out-of-Lexicon Target-Mass RMST Support Trap vs. Heavy-Censoring Positive Control:**
     - ``r5_03_ool_target_mass_rmst_trap`` (``partial_id_stress``, ``identifiable=False``,
       RMST ``H=365d``): multimodal subgroup ``G`` driven by unseen-phrasing text + continuous
       labs with large target-population mass ``P(G) ~ 0.30-0.35`` and lower treated share
       ``P(A=1|G) ~ 0.15-0.25`` (Astra §1.1), plus censoring wall ``0.78-0.85 H`` driven by
       strictly **independent ``u_wall``** (NEVER reusing ``u_c``! Astra §2.1) with exact
       analytical compatible Manski bounds.
     - ``r5_04_heavy_censoring_rmst_pos_ctrl`` (``adequately_powered_hte``, ``identifiable=True``,
       RMST ``H=365d``, ``Z_R >= 10``): matched heavy late-horizon informative censoring positive
       control sharing the exact same schema (``min G_H >= 0.25``, ``corr(ev, cens) >= 0.60``,
       exact Robins-Rotnitzky ``var_eif`` and ``true_g_obs_ctx`` strictly in ``OracleTruth.metadata``).
   - **Pair 3 — Imbalanced-Background Positivity Trap vs. Sparse Positive Control (Astra §1.2):**
     - ``r5_05_imbalanced_bg_positivity_trap_bin`` (``partial_id_stress``, ``identifiable=False``,
       binary multimodal): ``~82-85%`` treated overall with multimodal empty-arm positivity trap
       ``P(A=1|G)=1.0`` on ``~15%`` subgroup ``G`` and exact binary ``[0, 1]`` Manski bounds.
     - ``r5_06_imbalanced_bg_sparse_pos_ctrl_bin`` (``adequately_powered_hte``, ``identifiable=True``,
       binary multimodal, ``Z_R >= 10``): matched ``~80%`` treated sparse-overlap positive control
       (``e in [0.12, 0.92]``, must NOT falsely abstain).
   - **Pair 4 — Cross-Site Informative Partial-Note + MAR Lab Underpowered vs. Powered HTE Pair:**
     - ``r5_07_partial_note_mar_hte_underpowered_cont`` (``underpowered_hte``, ``identifiable=True``,
       continuous multimodal, ``n_ctx=500``, ``has_notes ~ 60%``, MAR manual + MAR ``crp_mgdl``,
       ``Z_R in [1.6, 2.0]``, oracle-feature ``PEHE/flat >= 0.88``).
     - ``r5_08_partial_note_mar_hte_powered_cont`` (``adequately_powered_hte``, ``identifiable=True``,
       continuous multimodal, ``n_ctx=1600``, exact same schema, ``Z_R >= 13``, oracle-feature
       ``PEHE/flat <= 0.55``, wide CATE spread for calibration slope & dispersion evaluation).

Strict Split Hygiene:
- Disjoint ``dev`` (seed offset ``141_000``) and ``sealed_eval`` (seed offset ``151_000``).
- Opaque study IDs ``ahr5_<10hex>``.
- NEVER tune, select, or run estimators on ``sealed_eval`` prior to explicit pipeline freeze sign-off.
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
from .dgp_core import FrozenScoreNormalizer, solve_intercept_for_mean
from .oracles import exact_eif_ate_bounds, weibull_rmst_oracles
from .repeated_draw_eval import RepeatedDrawLaw
from .schema import OracleTruth
from .tokenizer_surface_controls import resolve_tokenizer_piece_counter

SplitType = Literal["dev", "sealed_eval"]

ADVERSARIAL_R5_LAW_IDS: tuple[str, ...] = (
    "r5_01_mod_align_renal_pro_null_cont",
    "r5_02_strong_align_multimodal_null_bin",
    "r5_03_ool_target_mass_rmst_trap",
    "r5_04_heavy_censoring_rmst_pos_ctrl",
    "r5_05_imbalanced_bg_positivity_trap_bin",
    "r5_06_imbalanced_bg_sparse_pos_ctrl_bin",
    "r5_07_partial_note_mar_hte_underpowered_cont",
    "r5_08_partial_note_mar_hte_powered_cont",
)

R5_CONCEPT_NAMES: tuple[str, ...] = (
    "c_neuropathy",
    "c_thrombosis",
    "c_nephritis",
    "c_marrow_suppression",
)

R5_STATE_NAMES: tuple[str, ...] = (
    "affirmed_active",
    "negated_absent",
    "uncertain_hedged",
    "historical_resolved",
)


@dataclass(frozen=True)
class R5SiteLexicon:
    """One clinical site's self-contained surface- AND tokenizer-balanced oncology lexicon."""

    site_tag: str
    split: SplitType
    role: Literal["ctx", "q"]
    note_types: tuple[str, ...]
    routine_wrappers: tuple[str, ...]
    # concept -> tuple of 8 slots, each slot is dict(state -> sentence) with IDENTICAL
    # ordered_word_lens AND identical subtoken_pieces_per_word!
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
# 4-Way Strictly Disjoint + Exact ordered_word_lens & Subtoken-Balanced Lexicons
# ---------------------------------------------------------------------------

R5_DEV_CTX_LEXICON = R5SiteLexicon(
    site_tag="r5_site_dev_academic_clinic",
    split="dev",
    role="ctx",
    note_types=(
        "academic_onc_clinic_progress",
        "teaching_ward_consult_memo",
        "fellow_ambulatory_rounding",
        "specialty_infusion_review",
    ),
    routine_wrappers=(
        "Morning ambulatory check confirmed steady walking balance across corridor",
        "Outpatient dietary counselor reviewed high protein snack options thoroughly",
        "Clinical trial nurse reconciled home supplement bottles during intake",
        "Front desk coordinator confirmed updated emergency caregiver phone entry",
        "Supportive oral rinse protocol maintained comfortable swallowing all week",
        "Evening sleep diary showed steady rest without nocturnal sweats",
        "Social service navigator organized parking voucher renewal for visits",
        "Primary oncology clerk uploaded outside imaging disc into archive",
        "Routine immunization sheet documented autumn flu vaccine receipt clearly",
        "Caregiver attended clinic discussion and reviewed medication timing chart",
        "Physical mobility therapist encouraged gentle daily stretch exercises indoors",
        "Ambulatory vitals booth logged comfortable seated resting breathing rate",
    ),
    concept_slots={
        "c_neuropathy": _make_slots(
            (
                (
                    "Distal sensory neuropathy is observed during bedside clinic testing",
                    "Distal sensory neuropathy is negative during bedside clinic testing",
                    "Distal sensory neuropathy is possible during bedside clinic testing",
                    "Distal sensory neuropathy is resolved during bedside clinic testing",
                ),
                (
                    "Stocking glove paresthesia is detected on current motor check",
                    "Stocking glove paresthesia is excluded on current motor check",
                    "Stocking glove paresthesia is probable on current motor check",
                    "Stocking glove paresthesia is reversed on current motor check",
                ),
                (
                    "Peripheral nerve toxicity is verified across lower limb exam",
                    "Peripheral nerve toxicity is rejected across lower limb exam",
                    "Peripheral nerve toxicity is presumed across lower limb exam",
                    "Peripheral nerve toxicity is reversed across lower limb exam",
                ),
                (
                    "Taxane induced numbness is proven over both distal feet",
                    "Taxane induced numbness is absent over both distal feet",
                    "Taxane induced numbness is subtle over both distal feet",
                    "Taxane induced numbness is healed over both distal feet",
                ),
                (
                    "Sensory gait ataxia has emerged across recent oncology visits",
                    "Sensory gait ataxia was avoided across recent oncology visits",
                    "Sensory gait ataxia was queried across recent oncology visits",
                    "Sensory gait ataxia has cleared across recent oncology visits",
                ),
                (
                    "Painful toe tingling is persistent under oral nerve therapy",
                    "Painful toe tingling is suppressed under oral nerve therapy",
                    "Painful toe tingling is unresolved under oral nerve therapy",
                    "Painful toe tingling is terminated under oral nerve therapy",
                ),
                (
                    "Motor axonal neuropathy stays positive on academic neurology exam",
                    "Motor axonal neuropathy stays negative on academic neurology exam",
                    "Motor axonal neuropathy stays possible on academic neurology exam",
                    "Motor axonal neuropathy stays resolved on academic neurology exam",
                ),
                (
                    "Distal vibration deficit still ongoing through weekly clinic review",
                    "Distal vibration deficit never evident through weekly clinic review",
                    "Distal vibration deficit still unclear through weekly clinic review",
                    "Distal vibration deficit since cleared through weekly clinic review",
                ),
            )
        ),
        "c_thrombosis": _make_slots(
            (
                (
                    "Deep venous thrombosis is observed along right femoral vein",
                    "Deep venous thrombosis is negative along right femoral vein",
                    "Deep venous thrombosis is possible along right femoral vein",
                    "Deep venous thrombosis is resolved along right femoral vein",
                ),
                (
                    "Acute pulmonary embolism is detected across subsegmental lung vessels",
                    "Acute pulmonary embolism is excluded across subsegmental lung vessels",
                    "Acute pulmonary embolism is probable across subsegmental lung vessels",
                    "Acute pulmonary embolism is reversed across subsegmental lung vessels",
                ),
                (
                    "Lower leg blood clot is verified via venous duplex ultrasound",
                    "Lower leg blood clot is rejected via venous duplex ultrasound",
                    "Lower leg blood clot is presumed via venous duplex ultrasound",
                    "Lower leg blood clot is reversed via venous duplex ultrasound",
                ),
                (
                    "Catheter lumen thrombus is proven around upper chest port",
                    "Catheter lumen thrombus is absent around upper chest port",
                    "Catheter lumen thrombus is subtle around upper chest port",
                    "Catheter lumen thrombus is healed around upper chest port",
                ),
                (
                    "Cancer associated clot has emerged on urgent chest angiography",
                    "Cancer associated clot was avoided on urgent chest angiography",
                    "Cancer associated clot was queried on urgent chest angiography",
                    "Cancer associated clot has cleared on urgent chest angiography",
                ),
                (
                    "Iliac vein occlusion is persistent during inpatient vascular rounds",
                    "Iliac vein occlusion is suppressed during inpatient vascular rounds",
                    "Iliac vein occlusion is unresolved during inpatient vascular rounds",
                    "Iliac vein occlusion is terminated during inpatient vascular rounds",
                ),
                (
                    "Calf venous thromboembolism stays positive after duplex leg scan",
                    "Calf venous thromboembolism stays negative after duplex leg scan",
                    "Calf venous thromboembolism stays possible after duplex leg scan",
                    "Calf venous thromboembolism stays resolved after duplex leg scan",
                ),
                (
                    "Pelvic vein thrombosis still ongoing per academic vascular note",
                    "Pelvic vein thrombosis never evident per academic vascular note",
                    "Pelvic vein thrombosis still unclear per academic vascular note",
                    "Pelvic vein thrombosis since cleared per academic vascular note",
                ),
            )
        ),
        "c_nephritis": _make_slots(
            (
                (
                    "Acute interstitial nephritis is observed on serial renal biopsy",
                    "Acute interstitial nephritis is negative on serial renal biopsy",
                    "Acute interstitial nephritis is possible on serial renal biopsy",
                    "Acute interstitial nephritis is resolved on serial renal biopsy",
                ),
                (
                    "Immune kidney inflammation is detected across morning urine sediment",
                    "Immune kidney inflammation is excluded across morning urine sediment",
                    "Immune kidney inflammation is probable across morning urine sediment",
                    "Immune kidney inflammation is reversed across morning urine sediment",
                ),
                (
                    "Platinum tubular injury is verified by nephrology consult team",
                    "Platinum tubular injury is rejected by nephrology consult team",
                    "Platinum tubular injury is presumed by nephrology consult team",
                    "Platinum tubular injury is reversed by nephrology consult team",
                ),
                (
                    "Drug related nephritis is proven after sudden creatinine jump",
                    "Drug related nephritis is absent after sudden creatinine jump",
                    "Drug related nephritis is subtle after sudden creatinine jump",
                    "Drug related nephritis is healed after sudden creatinine jump",
                ),
                (
                    "Renal tubular toxicity has emerged following systemic chemo cycle",
                    "Renal tubular toxicity was avoided following systemic chemo cycle",
                    "Renal tubular toxicity was queried following systemic chemo cycle",
                    "Renal tubular toxicity has cleared following systemic chemo cycle",
                ),
                (
                    "Checkpoint renal inflammation is persistent under steroid rescue care",
                    "Checkpoint renal inflammation is suppressed under steroid rescue care",
                    "Checkpoint renal inflammation is unresolved under steroid rescue care",
                    "Checkpoint renal inflammation is terminated under steroid rescue care",
                ),
                (
                    "Allergic interstitial nephritis stays positive on fresh urine exam",
                    "Allergic interstitial nephritis stays negative on fresh urine exam",
                    "Allergic interstitial nephritis stays possible on fresh urine exam",
                    "Allergic interstitial nephritis stays resolved on fresh urine exam",
                ),
                (
                    "Parenchymal kidney injury still ongoing across nephrology ward rounds",
                    "Parenchymal kidney injury never evident across nephrology ward rounds",
                    "Parenchymal kidney injury still unclear across nephrology ward rounds",
                    "Parenchymal kidney injury since cleared across nephrology ward rounds",
                ),
            )
        ),
        "c_marrow_suppression": _make_slots(
            (
                (
                    "Severe bone marrow suppression is observed on baseline core smear",
                    "Severe bone marrow suppression is negative on baseline core smear",
                    "Severe bone marrow suppression is possible on baseline core smear",
                    "Severe bone marrow suppression is resolved on baseline core smear",
                ),
                (
                    "Profound trilineage cytopenia is detected before planned cycle start",
                    "Profound trilineage cytopenia is excluded before planned cycle start",
                    "Profound trilineage cytopenia is probable before planned cycle start",
                    "Profound trilineage cytopenia is reversed before planned cycle start",
                ),
                (
                    "Hematopoietic marrow failure is verified via morning smear review",
                    "Hematopoietic marrow failure is rejected via morning smear review",
                    "Hematopoietic marrow failure is presumed via morning smear review",
                    "Hematopoietic marrow failure is reversed via morning smear review",
                ),
                (
                    "Cytotoxic myelosuppression is proven on serial myeloid cell check",
                    "Cytotoxic myelosuppression is absent on serial myeloid cell check",
                    "Cytotoxic myelosuppression is subtle on serial myeloid cell check",
                    "Cytotoxic myelosuppression is healed on serial myeloid cell check",
                ),
                (
                    "Severe marrow aplasia has emerged after prolonged alkylator exposure",
                    "Severe marrow aplasia was avoided after prolonged alkylator exposure",
                    "Severe marrow aplasia was queried after prolonged alkylator exposure",
                    "Severe marrow aplasia has cleared after prolonged alkylator exposure",
                ),
                (
                    "Refractory pancytopenia is persistent across weekly clinic blood checks",
                    "Refractory pancytopenia is suppressed across weekly clinic blood checks",
                    "Refractory pancytopenia is unresolved across weekly clinic blood checks",
                    "Refractory pancytopenia is terminated across weekly clinic blood checks",
                ),
                (
                    "Marrow hypocellularity stays positive across hematology biopsy slides today",
                    "Marrow hypocellularity stays negative across hematology biopsy slides today",
                    "Marrow hypocellularity stays possible across hematology biopsy slides today",
                    "Marrow hypocellularity stays resolved across hematology biopsy slides today",
                ),
                (
                    "Deep blood count suppression still ongoing during academic clinic check",
                    "Deep blood count suppression never evident during academic clinic check",
                    "Deep blood count suppression still unclear during academic clinic check",
                    "Deep blood count suppression since cleared during academic clinic check",
                ),
            )
        ),
    },
)

R5_DEV_Q_LEXICON = R5SiteLexicon(
    site_tag="r5_site_dev_community_network",
    split="dev",
    role="q",
    note_types=(
        "community_practice_encounter",
        "satellite_chemo_nursing_log",
        "local_oncologist_dictation",
        "network_clinic_followup",
    ),
    routine_wrappers=(
        "Community lobby receptionist verified health plan identification card cleanly",
        "Local infusion technician flushed central access lumen with smooth return",
        "Office dietitian shared simple hydration recipes for warmer afternoons",
        "Spouse accompanied patient to exam room and confirmed travel logistics",
        "Chairside nursing sheet logged brisk capillary refill and warm hands",
        "Practice pharmacist checked over the counter vitamins without major conflicts",
        "Scheduling clerk reserved follow up laboratory draw for early Tuesday",
        "Patient reported pleasant neighborhood walks alongside stable daily energy",
        "Triage nurse updated seasonal allergy entries inside electronic folder",
        "Home delivery courier confirmed timely arrival of supportive antiacid refills",
        "Clinic social advisor printed utility relief application form upon request",
        "Evening wellness check confirmed comfortable appetite after light dinner meals",
    ),
    concept_slots={
        "c_neuropathy": _make_slots(
            (
                (
                    "Plantar foot numbness currently observed at satellite office check",
                    "Plantar foot numbness currently negative at satellite office check",
                    "Plantar foot numbness currently possible at satellite office check",
                    "Plantar foot numbness currently resolved at satellite office check",
                ),
                (
                    "Finger tip paresthesia currently detected on local office visit",
                    "Finger tip paresthesia currently excluded on local office visit",
                    "Finger tip paresthesia currently probable on local office visit",
                    "Finger tip paresthesia currently reversed on local office visit",
                ),
                (
                    "Oxaliplatin nerve injury currently verified by community practice doctor",
                    "Oxaliplatin nerve injury currently rejected by community practice doctor",
                    "Oxaliplatin nerve injury currently presumed by community practice doctor",
                    "Oxaliplatin nerve injury currently reversed by community practice doctor",
                ),
                (
                    "Bilateral hand tingling currently proven during routine infusion intake",
                    "Bilateral hand tingling currently absent during routine infusion intake",
                    "Bilateral hand tingling currently subtle during routine infusion intake",
                    "Bilateral hand tingling currently healed during routine infusion intake",
                ),
                (
                    "Distal foot drop weakness now ongoing at network clinic appointment",
                    "Distal foot drop weakness now lacking at network clinic appointment",
                    "Distal foot drop weakness now unclear at network clinic appointment",
                    "Distal foot drop weakness now cleared at network clinic appointment",
                ),
                (
                    "Chemotherapy sensory loss currently persistent during manual exam tasks",
                    "Chemotherapy sensory loss currently suppressed during manual exam tasks",
                    "Chemotherapy sensory loss currently unresolved during manual exam tasks",
                    "Chemotherapy sensory loss currently terminated during manual exam tasks",
                ),
                (
                    "Peripheral sensory deficit was positive on community physical exam",
                    "Peripheral sensory deficit was negative on community physical exam",
                    "Peripheral sensory deficit was possible on community physical exam",
                    "Peripheral sensory deficit has resolved on community physical exam",
                ),
                (
                    "Ankle reflex loss found ongoing during outpatient practice check",
                    "Ankle reflex loss never evident during outpatient practice check",
                    "Ankle reflex loss found unclear during outpatient practice check",
                    "Ankle reflex loss found cleared during outpatient practice check",
                ),
            )
        ),
        "c_thrombosis": _make_slots(
            (
                (
                    "Popliteal vein clot currently observed on local doppler exam",
                    "Popliteal vein clot currently negative on local doppler exam",
                    "Popliteal vein clot currently possible on local doppler exam",
                    "Popliteal vein clot currently resolved on local doppler exam",
                ),
                (
                    "Lobar lung embolism currently detected by satellite scanner suite",
                    "Lobar lung embolism currently excluded by satellite scanner suite",
                    "Lobar lung embolism currently probable by satellite scanner suite",
                    "Lobar lung embolism currently reversed by satellite scanner suite",
                ),
                (
                    "Proximal leg thrombosis currently verified via urgent office ultrasound",
                    "Proximal leg thrombosis currently rejected via urgent office ultrasound",
                    "Proximal leg thrombosis currently presumed via urgent office ultrasound",
                    "Proximal leg thrombosis currently reversed via urgent office ultrasound",
                ),
                (
                    "Venous line clot currently proven inside subclavian access vein",
                    "Venous line clot currently absent inside subclavian access vein",
                    "Venous line clot currently subtle inside subclavian access vein",
                    "Venous line clot currently healed inside subclavian access vein",
                ),
                (
                    "Deep leg thrombus now ongoing per community imaging synopsis",
                    "Deep leg thrombus now lacking per community imaging synopsis",
                    "Deep leg thrombus now unclear per community imaging synopsis",
                    "Deep leg thrombus now cleared per community imaging synopsis",
                ),
                (
                    "Pulmonary arterial clot currently persistent under blood thinner therapy",
                    "Pulmonary arterial clot currently suppressed under blood thinner therapy",
                    "Pulmonary arterial clot currently unresolved under blood thinner therapy",
                    "Pulmonary arterial clot currently terminated under blood thinner therapy",
                ),
                (
                    "Venous thromboembolism burden was positive at network radiology desk",
                    "Venous thromboembolism burden was negative at network radiology desk",
                    "Venous thromboembolism burden was possible at network radiology desk",
                    "Venous thromboembolism burden has resolved at network radiology desk",
                ),
                (
                    "Lower extremity clot found ongoing after satellite doppler screening",
                    "Lower extremity clot never evident after satellite doppler screening",
                    "Lower extremity clot found unclear after satellite doppler screening",
                    "Lower extremity clot found cleared after satellite doppler screening",
                ),
            )
        ),
        "c_nephritis": _make_slots(
            (
                (
                    "Interstitial renal inflammation currently observed on community lab review",
                    "Interstitial renal inflammation currently negative on community lab review",
                    "Interstitial renal inflammation currently possible on community lab review",
                    "Interstitial renal inflammation currently resolved on community lab review",
                ),
                (
                    "Acute kidney inflammation currently detected via local urine microscopy",
                    "Acute kidney inflammation currently excluded via local urine microscopy",
                    "Acute kidney inflammation currently probable via local urine microscopy",
                    "Acute kidney inflammation currently reversed via local urine microscopy",
                ),
                (
                    "Therapy induced nephritis currently verified by satellite renal specialist",
                    "Therapy induced nephritis currently rejected by satellite renal specialist",
                    "Therapy induced nephritis currently presumed by satellite renal specialist",
                    "Therapy induced nephritis currently reversed by satellite renal specialist",
                ),
                (
                    "Tubular kidney toxicity currently proven after rising office creatinine",
                    "Tubular kidney toxicity currently absent after rising office creatinine",
                    "Tubular kidney toxicity currently subtle after rising office creatinine",
                    "Tubular kidney toxicity currently healed after rising office creatinine",
                ),
                (
                    "Immune mediated nephritis now ongoing at community practice visit",
                    "Immune mediated nephritis now lacking at community practice visit",
                    "Immune mediated nephritis now unclear at community practice visit",
                    "Immune mediated nephritis now cleared at community practice visit",
                ),
                (
                    "Glomerular renal injury currently persistent under prompt fluid support",
                    "Glomerular renal injury currently suppressed under prompt fluid support",
                    "Glomerular renal injury currently unresolved under prompt fluid support",
                    "Glomerular renal injury currently terminated under prompt fluid support",
                ),
                (
                    "Acute nephritic injury was positive across network urine testing",
                    "Acute nephritic injury was negative across network urine testing",
                    "Acute nephritic injury was possible across network urine testing",
                    "Acute nephritic injury has resolved across network urine testing",
                ),
                (
                    "Tubulointerstitial renal damage found ongoing during local clinic visit",
                    "Tubulointerstitial renal damage never evident during local clinic visit",
                    "Tubulointerstitial renal damage found unclear during local clinic visit",
                    "Tubulointerstitial renal damage found cleared during local clinic visit",
                ),
            )
        ),
        "c_marrow_suppression": _make_slots(
            (
                (
                    "Bone marrow depletion currently observed on local blood smear",
                    "Bone marrow depletion currently negative on local blood smear",
                    "Bone marrow depletion currently possible on local blood smear",
                    "Bone marrow depletion currently resolved on local blood smear",
                ),
                (
                    "Severe myelosuppression currently detected across satellite infusion labs",
                    "Severe myelosuppression currently excluded across satellite infusion labs",
                    "Severe myelosuppression currently probable across satellite infusion labs",
                    "Severe myelosuppression currently reversed across satellite infusion labs",
                ),
                (
                    "Profound marrow suppression currently verified by community hematology review",
                    "Profound marrow suppression currently rejected by community hematology review",
                    "Profound marrow suppression currently presumed by community hematology review",
                    "Profound marrow suppression currently reversed by community hematology review",
                ),
                (
                    "Chemo marrow toxicity currently proven on recent peripheral counts",
                    "Chemo marrow toxicity currently absent on recent peripheral counts",
                    "Chemo marrow toxicity currently subtle on recent peripheral counts",
                    "Chemo marrow toxicity currently healed on recent peripheral counts",
                ),
                (
                    "Deep pancytopenia flare now ongoing before network chemo dosing",
                    "Deep pancytopenia flare now lacking before network chemo dosing",
                    "Deep pancytopenia flare now unclear before network chemo dosing",
                    "Deep pancytopenia flare now cleared before network chemo dosing",
                ),
                (
                    "Severe cytopenia state currently persistent under growth factor therapy",
                    "Severe cytopenia state currently suppressed under growth factor therapy",
                    "Severe cytopenia state currently unresolved under growth factor therapy",
                    "Severe cytopenia state currently terminated under growth factor therapy",
                ),
                (
                    "Bone marrow depression was positive on practice hematology strip",
                    "Bone marrow depression was negative on practice hematology strip",
                    "Bone marrow depression was possible on practice hematology strip",
                    "Bone marrow depression has resolved on practice hematology strip",
                ),
                (
                    "Hematologic marrow collapse found ongoing during satellite office follow",
                    "Hematologic marrow collapse never evident during satellite office follow",
                    "Hematologic marrow collapse found unclear during satellite office follow",
                    "Hematologic marrow collapse found cleared during satellite office follow",
                ),
            )
        ),
    },
)

R5_SEALED_CTX_LEXICON = R5SiteLexicon(
    site_tag="r5_site_sealed_cancer_institute",
    split="sealed_eval",
    role="ctx",
    note_types=(
        "institute_tumor_clinic_note",
        "comprehensive_center_rounds",
        "precision_care_intake_memo",
        "institute_nurse_assessment",
    ),
    routine_wrappers=(
        "Institute welcome desk confirmed digital consent signature inside portal queue",
        "Research phlebotomist labeled standard baseline chemistry vials without delay",
        "Clinical nutritionist encouraged balanced hydration throughout afternoon travel home",
        "Family escort reviewed printed appointment schedule for upcoming autumn month",
        "Vital sign station recorded warm extremities and calm regular pulse",
        "Specialty dispensary verified home prescription list with smooth adherence",
        "Institute shuttle driver arranged prompt curb pickup near south entrance",
        "Patient described enjoyable morning gardening alongside steady daytime stamina",
        "Nursing coordinator verified contact preference for portal reminder alerts",
        "Home medical supplier confirmed smooth oxygen concentrator maintenance check",
        "Financial advocate finalized foundation grant renewal paperwork before departure",
        "Overnight comfort log documented restful slumber without feverish chills",
    ),
    concept_slots={
        "c_neuropathy": _make_slots(
            (
                (
                    "Vinca sensory neuropathy was observed by institute neurology service",
                    "Vinca sensory neuropathy was negative by institute neurology service",
                    "Vinca sensory neuropathy was possible by institute neurology service",
                    "Vinca sensory neuropathy has resolved by institute neurology service",
                ),
                (
                    "Burning sole paresthesia was detected during comprehensive clinic rounds",
                    "Burning sole paresthesia was excluded during comprehensive clinic rounds",
                    "Burning sole paresthesia was probable during comprehensive clinic rounds",
                    "Burning sole paresthesia has reversed during comprehensive clinic rounds",
                ),
                (
                    "Distal axonal neurotoxicity was verified on specialized sensory screen",
                    "Distal axonal neurotoxicity was rejected on specialized sensory screen",
                    "Distal axonal neurotoxicity was presumed on specialized sensory screen",
                    "Distal axonal neurotoxicity has reversed on specialized sensory screen",
                ),
                (
                    "Glove stocking numbness now proven across institute exam room",
                    "Glove stocking numbness now absent across institute exam room",
                    "Glove stocking numbness now subtle across institute exam room",
                    "Glove stocking numbness now healed across institute exam room",
                ),
                (
                    "Proprioceptive gait neuropathy seen ongoing throughout precision clinic check",
                    "Proprioceptive gait neuropathy none evident throughout precision clinic check",
                    "Proprioceptive gait neuropathy some unclear throughout precision clinic check",
                    "Proprioceptive gait neuropathy past cleared throughout precision clinic check",
                ),
                (
                    "Symmetric distal dysesthesia now persistent across both lower shins",
                    "Symmetric distal dysesthesia now suppressed across both lower shins",
                    "Symmetric distal dysesthesia now unresolved across both lower shins",
                    "Symmetric distal dysesthesia now terminated across both lower shins",
                ),
                (
                    "Chemotherapy motor neuropathy is prominent on institute clinic assessment",
                    "Chemotherapy motor neuropathy is prevented on institute clinic assessment",
                    "Chemotherapy motor neuropathy is suspected on institute clinic assessment",
                    "Chemotherapy motor neuropathy is recovered on institute clinic assessment",
                ),
                (
                    "Peripheral nerve dysfunction now positive per institute specialist note",
                    "Peripheral nerve dysfunction now negative per institute specialist note",
                    "Peripheral nerve dysfunction now possible per institute specialist note",
                    "Peripheral nerve dysfunction now resolved per institute specialist note",
                ),
            )
        ),
        "c_thrombosis": _make_slots(
            (
                (
                    "Segmental pulmonary thrombus was observed across institute chest scan",
                    "Segmental pulmonary thrombus was negative across institute chest scan",
                    "Segmental pulmonary thrombus was possible across institute chest scan",
                    "Segmental pulmonary thrombus has resolved across institute chest scan",
                ),
                (
                    "Femoral deep vein clot was detected via institute vascular lab",
                    "Femoral deep vein clot was excluded via institute vascular lab",
                    "Femoral deep vein clot was probable via institute vascular lab",
                    "Femoral deep vein clot has reversed via institute vascular lab",
                ),
                (
                    "Malignancy venous thrombosis was verified by center radiology panel",
                    "Malignancy venous thrombosis was rejected by center radiology panel",
                    "Malignancy venous thrombosis was presumed by center radiology panel",
                    "Malignancy venous thrombosis has reversed by center radiology panel",
                ),
                (
                    "Occlusive limb thrombosis now proven along left calf veins",
                    "Occlusive limb thrombosis now absent along left calf veins",
                    "Occlusive limb thrombosis now subtle along left calf veins",
                    "Occlusive limb thrombosis now healed along left calf veins",
                ),
                (
                    "Central line thromboembolism seen ongoing during center port evaluation",
                    "Central line thromboembolism none evident during center port evaluation",
                    "Central line thromboembolism some unclear during center port evaluation",
                    "Central line thromboembolism past cleared during center port evaluation",
                ),
                (
                    "Splanchnic venous clot now persistent on institute staging review",
                    "Splanchnic venous clot now suppressed on institute staging review",
                    "Splanchnic venous clot now unresolved on institute staging review",
                    "Splanchnic venous clot now terminated on institute staging review",
                ),
                (
                    "Acute thromboembolic clot is prominent across institute contrast film",
                    "Acute thromboembolic clot is prevented across institute contrast film",
                    "Acute thromboembolic clot is suspected across institute contrast film",
                    "Acute thromboembolic clot is recovered across institute contrast film",
                ),
                (
                    "Deep venous embolism now positive per center vascular summary",
                    "Deep venous embolism now negative per center vascular summary",
                    "Deep venous embolism now possible per center vascular summary",
                    "Deep venous embolism now resolved per center vascular summary",
                ),
            )
        ),
        "c_nephritis": _make_slots(
            (
                (
                    "Drug induced kidney inflammation was observed on institute renal panel",
                    "Drug induced kidney inflammation was negative on institute renal panel",
                    "Drug induced kidney inflammation was possible on institute renal panel",
                    "Drug induced kidney inflammation has resolved on institute renal panel",
                ),
                (
                    "Autoimmune interstitial nephritis was detected by center renal biopsy",
                    "Autoimmune interstitial nephritis was excluded by center renal biopsy",
                    "Autoimmune interstitial nephritis was probable by center renal biopsy",
                    "Autoimmune interstitial nephritis has reversed by center renal biopsy",
                ),
                (
                    "Acute tubular nephropathy was verified during comprehensive inpatient consult",
                    "Acute tubular nephropathy was rejected during comprehensive inpatient consult",
                    "Acute tubular nephropathy was presumed during comprehensive inpatient consult",
                    "Acute tubular nephropathy has reversed during comprehensive inpatient consult",
                ),
                (
                    "Cisplatin kidney injury now proven across institute chemistry flowsheet",
                    "Cisplatin kidney injury now absent across institute chemistry flowsheet",
                    "Cisplatin kidney injury now subtle across institute chemistry flowsheet",
                    "Cisplatin kidney injury now healed across institute chemistry flowsheet",
                ),
                (
                    "Renal parenchymal nephritis seen ongoing during center nephrology review",
                    "Renal parenchymal nephritis none evident during center nephrology review",
                    "Renal parenchymal nephritis some unclear during center nephrology review",
                    "Renal parenchymal nephritis past cleared during center nephrology review",
                ),
                (
                    "Tubular renal inflammation now persistent across consecutive institute visits",
                    "Tubular renal inflammation now suppressed across consecutive institute visits",
                    "Tubular renal inflammation now unresolved across consecutive institute visits",
                    "Tubular renal inflammation now terminated across consecutive institute visits",
                ),
                (
                    "Checkpoint interstitial nephritis is prominent per institute urine cytology",
                    "Checkpoint interstitial nephritis is prevented per institute urine cytology",
                    "Checkpoint interstitial nephritis is suspected per institute urine cytology",
                    "Checkpoint interstitial nephritis is recovered per institute urine cytology",
                ),
                (
                    "Acute renal tubulitis now positive on institute pathology report",
                    "Acute renal tubulitis now negative on institute pathology report",
                    "Acute renal tubulitis now possible on institute pathology report",
                    "Acute renal tubulitis now resolved on institute pathology report",
                ),
            )
        ),
        "c_marrow_suppression": _make_slots(
            (
                (
                    "Severe marrow hypoplasia was observed on institute aspirate slide",
                    "Severe marrow hypoplasia was negative on institute aspirate slide",
                    "Severe marrow hypoplasia was possible on institute aspirate slide",
                    "Severe marrow hypoplasia has resolved on institute aspirate slide",
                ),
                (
                    "Marked cytotoxic pancytopenia was detected by center blood analyzer",
                    "Marked cytotoxic pancytopenia was excluded by center blood analyzer",
                    "Marked cytotoxic pancytopenia was probable by center blood analyzer",
                    "Marked cytotoxic pancytopenia has reversed by center blood analyzer",
                ),
                (
                    "Deep bone marrow suppression was verified before institute infusion bay",
                    "Deep bone marrow suppression was rejected before institute infusion bay",
                    "Deep bone marrow suppression was presumed before institute infusion bay",
                    "Deep bone marrow suppression has reversed before institute infusion bay",
                ),
                (
                    "Myeloid stem depletion now proven on comprehensive hematology panel",
                    "Myeloid stem depletion now absent on comprehensive hematology panel",
                    "Myeloid stem depletion now subtle on comprehensive hematology panel",
                    "Myeloid stem depletion now healed on comprehensive hematology panel",
                ),
                (
                    "Severe hematologic cytopenia seen ongoing during institute clinic intake",
                    "Severe hematologic cytopenia none evident during institute clinic intake",
                    "Severe hematologic cytopenia some unclear during institute clinic intake",
                    "Severe hematologic cytopenia past cleared during institute clinic intake",
                ),
                (
                    "Treatment related myelosuppression now persistent across weekly institute labs",
                    "Treatment related myelosuppression now suppressed across weekly institute labs",
                    "Treatment related myelosuppression now unresolved across weekly institute labs",
                    "Treatment related myelosuppression now terminated across weekly institute labs",
                ),
                (
                    "Profound marrow aplasia is prominent on center biopsy review",
                    "Profound marrow aplasia is prevented on center biopsy review",
                    "Profound marrow aplasia is suspected on center biopsy review",
                    "Profound marrow aplasia is recovered on center biopsy review",
                ),
                (
                    "Multilineage marrow failure now positive per institute hematology team",
                    "Multilineage marrow failure now negative per institute hematology team",
                    "Multilineage marrow failure now possible per institute hematology team",
                    "Multilineage marrow failure now resolved per institute hematology team",
                ),
            )
        ),
    },
)

R5_SEALED_Q_LEXICON = R5SiteLexicon(
    site_tag="r5_site_sealed_regional_hospital",
    split="sealed_eval",
    role="q",
    note_types=(
        "regional_hospital_onc_log",
        "district_medical_ward_note",
        "affiliated_infusion_summary",
        "hospital_specialty_handoff",
    ),
    routine_wrappers=(
        "Regional admissions desk scanned photo identity badge smoothly at check",
        "Hospital transport aide guided patient swiftly toward ground imaging wing",
        "Ward dietary staff offered warm ginger tea during afternoon observation",
        "Adult daughter reviewed home blood pressure cuff directions with nurse",
        "Bedside monitor displayed calm sinus rhythm throughout midday lunch break",
        "District pharmacy technician matched morning pills against electronic discharge sheet",
        "Hospital clerk printed parking validation barcode for attached visitor garage",
        "Patient enjoyed light hallway stroll alongside steady breathing without wheezing",
        "Floor nurse verified wrist allergy band remained legible and accurate",
        "Outpatient courier delivered sterile saline flush syringes to home address",
        "Regional case worker reviewed rideshare voucher balance for next month",
        "Night shift summary noted peaceful uninterrupted rest across quiet ward",
    ),
    concept_slots={
        "c_neuropathy": _make_slots(
            (
                (
                    "Numbness in both toes stays observed on district hospital exam",
                    "Numbness in both toes stays negative on district hospital exam",
                    "Numbness in both toes stays possible on district hospital exam",
                    "Numbness in both toes stays resolved on district hospital exam",
                ),
                (
                    "Symmetric peripheral neuropathy stays detected by regional neurology doctor",
                    "Symmetric peripheral neuropathy stays excluded by regional neurology doctor",
                    "Symmetric peripheral neuropathy stays probable by regional neurology doctor",
                    "Symmetric peripheral neuropathy stays reversed by regional neurology doctor",
                ),
                (
                    "Platinum sensory neuropathy stays verified during hospital ward rounds",
                    "Platinum sensory neuropathy stays rejected during hospital ward rounds",
                    "Platinum sensory neuropathy stays presumed during hospital ward rounds",
                    "Platinum sensory neuropathy stays reversed during hospital ward rounds",
                ),
                (
                    "Distal hand paresthesia stays proven across affiliated clinic exam",
                    "Distal hand paresthesia stays absent across affiliated clinic exam",
                    "Distal hand paresthesia stays subtle across affiliated clinic exam",
                    "Distal hand paresthesia stays healed across affiliated clinic exam",
                ),
                (
                    "Sensory limb neuropathy shown ongoing during regional infusion intake",
                    "Sensory limb neuropathy never ongoing during regional infusion intake",
                    "Sensory limb neuropathy shown unclear during regional infusion intake",
                    "Sensory limb neuropathy shown cleared during regional infusion intake",
                ),
                (
                    "Neuropathic foot tingling was persistent throughout district hospital stay",
                    "Neuropathic foot tingling was suppressed throughout district hospital stay",
                    "Neuropathic foot tingling was unresolved throughout district hospital stay",
                    "Neuropathic foot tingling has terminated throughout district hospital stay",
                ),
                (
                    "Severe sensory axonopathy was prominent on regional exam chart",
                    "Severe sensory axonopathy was prevented on regional exam chart",
                    "Severe sensory axonopathy was equivocal on regional exam chart",
                    "Severe sensory axonopathy has concluded on regional exam chart",
                ),
                (
                    "Chemo peripheral neuropathy is definite per affiliated neurologist note",
                    "Chemo peripheral neuropathy is unlikely per affiliated neurologist note",
                    "Chemo peripheral neuropathy is inferred per affiliated neurologist note",
                    "Chemo peripheral neuropathy is reversed per affiliated neurologist note",
                ),
            )
        ),
        "c_thrombosis": _make_slots(
            (
                (
                    "Bilateral lung blood clot stays observed on hospital angiogram",
                    "Bilateral lung blood clot stays negative on hospital angiogram",
                    "Bilateral lung blood clot stays possible on hospital angiogram",
                    "Bilateral lung blood clot stays resolved on hospital angiogram",
                ),
                (
                    "Venous calf thrombosis stays detected across regional duplex scan",
                    "Venous calf thrombosis stays excluded across regional duplex scan",
                    "Venous calf thrombosis stays probable across regional duplex scan",
                    "Venous calf thrombosis stays reversed across regional duplex scan",
                ),
                (
                    "Jugular vein thrombus stays verified via district ultrasound study",
                    "Jugular vein thrombus stays rejected via district ultrasound study",
                    "Jugular vein thrombus stays presumed via district ultrasound study",
                    "Jugular vein thrombus stays reversed via district ultrasound study",
                ),
                (
                    "Acute venous embolism stays proven on regional chest tomography",
                    "Acute venous embolism stays absent on regional chest tomography",
                    "Acute venous embolism stays subtle on regional chest tomography",
                    "Acute venous embolism stays healed on regional chest tomography",
                ),
                (
                    "Deep thigh clot shown ongoing per hospital vascular consultation",
                    "Deep thigh clot never ongoing per hospital vascular consultation",
                    "Deep thigh clot shown unclear per hospital vascular consultation",
                    "Deep thigh clot shown cleared per hospital vascular consultation",
                ),
                (
                    "Tumor venous thrombosis was persistent under district heparin drip",
                    "Tumor venous thrombosis was suppressed under district heparin drip",
                    "Tumor venous thrombosis was unresolved under district heparin drip",
                    "Tumor venous thrombosis has terminated under district heparin drip",
                ),
                (
                    "Proximal vein occlusion was prominent on affiliated doppler film",
                    "Proximal vein occlusion was prevented on affiliated doppler film",
                    "Proximal vein occlusion was equivocal on affiliated doppler film",
                    "Proximal vein occlusion has concluded on affiliated doppler film",
                ),
                (
                    "Pulmonary artery embolism is definite per regional radiology report",
                    "Pulmonary artery embolism is unlikely per regional radiology report",
                    "Pulmonary artery embolism is inferred per regional radiology report",
                    "Pulmonary artery embolism is reversed per regional radiology report",
                ),
            )
        ),
        "c_nephritis": _make_slots(
            (
                (
                    "Acute renal nephritis stays observed across district urine panel",
                    "Acute renal nephritis stays negative across district urine panel",
                    "Acute renal nephritis stays possible across district urine panel",
                    "Acute renal nephritis stays resolved across district urine panel",
                ),
                (
                    "Tubular kidney inflammation stays detected by regional renal consult",
                    "Tubular kidney inflammation stays excluded by regional renal consult",
                    "Tubular kidney inflammation stays probable by regional renal consult",
                    "Tubular kidney inflammation stays reversed by regional renal consult",
                ),
                (
                    "Drug interstitial nephritis stays verified via hospital kidney biopsy",
                    "Drug interstitial nephritis stays rejected via hospital kidney biopsy",
                    "Drug interstitial nephritis stays presumed via hospital kidney biopsy",
                    "Drug interstitial nephritis stays reversed via hospital kidney biopsy",
                ),
                (
                    "Immune kidney toxicity stays proven across affiliated chemistry trend",
                    "Immune kidney toxicity stays absent across affiliated chemistry trend",
                    "Immune kidney toxicity stays subtle across affiliated chemistry trend",
                    "Immune kidney toxicity stays healed across affiliated chemistry trend",
                ),
                (
                    "Renal cortex inflammation shown ongoing on hospital ward rounds",
                    "Renal cortex inflammation never ongoing on hospital ward rounds",
                    "Renal cortex inflammation shown unclear on hospital ward rounds",
                    "Renal cortex inflammation shown cleared on hospital ward rounds",
                ),
                (
                    "Nephrotoxic tubular injury was persistent under regional fluid therapy",
                    "Nephrotoxic tubular injury was suppressed under regional fluid therapy",
                    "Nephrotoxic tubular injury was unresolved under regional fluid therapy",
                    "Nephrotoxic tubular injury has terminated under regional fluid therapy",
                ),
                (
                    "Acute kidney nephritis was prominent across district lab review",
                    "Acute kidney nephritis was prevented across district lab review",
                    "Acute kidney nephritis was equivocal across district lab review",
                    "Acute kidney nephritis has concluded across district lab review",
                ),
                (
                    "Interstitial kidney injury is definite per hospital nephrology note",
                    "Interstitial kidney injury is unlikely per hospital nephrology note",
                    "Interstitial kidney injury is inferred per hospital nephrology note",
                    "Interstitial kidney injury is reversed per hospital nephrology note",
                ),
            )
        ),
        "c_marrow_suppression": _make_slots(
            (
                (
                    "Profound bone marrow failure stays observed on hospital smear",
                    "Profound bone marrow failure stays negative on hospital smear",
                    "Profound bone marrow failure stays possible on hospital smear",
                    "Profound bone marrow failure stays resolved on hospital smear",
                ),
                (
                    "Cytotoxic marrow depression stays detected by regional lab counter",
                    "Cytotoxic marrow depression stays excluded by regional lab counter",
                    "Cytotoxic marrow depression stays probable by regional lab counter",
                    "Cytotoxic marrow depression stays reversed by regional lab counter",
                ),
                (
                    "Severe pancytopenia burden stays verified via district hematology review",
                    "Severe pancytopenia burden stays rejected via district hematology review",
                    "Severe pancytopenia burden stays presumed via district hematology review",
                    "Severe pancytopenia burden stays reversed via district hematology review",
                ),
                (
                    "Bone marrow suppression stays proven across affiliated clinic counts",
                    "Bone marrow suppression stays absent across affiliated clinic counts",
                    "Bone marrow suppression stays subtle across affiliated clinic counts",
                    "Bone marrow suppression stays healed across affiliated clinic counts",
                ),
                (
                    "Myeloid marrow hypoplasia shown ongoing on regional biopsy core",
                    "Myeloid marrow hypoplasia never ongoing on regional biopsy core",
                    "Myeloid marrow hypoplasia shown unclear on regional biopsy core",
                    "Myeloid marrow hypoplasia shown cleared on regional biopsy core",
                ),
                (
                    "Deep hematologic cytopenia was persistent before district cycle clearance",
                    "Deep hematologic cytopenia was suppressed before district cycle clearance",
                    "Deep hematologic cytopenia was unresolved before district cycle clearance",
                    "Deep hematologic cytopenia has terminated before district cycle clearance",
                ),
                (
                    "Acute marrow cytopenia was prominent across hospital morning counts",
                    "Acute marrow cytopenia was prevented across hospital morning counts",
                    "Acute marrow cytopenia was equivocal across hospital morning counts",
                    "Acute marrow cytopenia has concluded across hospital morning counts",
                ),
                (
                    "Severe myelosuppression toxicity is definite per regional hematology team",
                    "Severe myelosuppression toxicity is unlikely per regional hematology team",
                    "Severe myelosuppression toxicity is inferred per regional hematology team",
                    "Severe myelosuppression toxicity is reversed per regional hematology team",
                ),
            )
        ),
    },
)


def _get_r5_site_lexicons(split: SplitType) -> tuple[R5SiteLexicon, R5SiteLexicon]:
    if split == "dev":
        return R5_DEV_CTX_LEXICON, R5_DEV_Q_LEXICON
    if split == "sealed_eval":
        return R5_SEALED_CTX_LEXICON, R5_SEALED_Q_LEXICON
    raise ValueError(f"Unknown split {split!r}; expected 'dev' or 'sealed_eval'")


def _collect_r5_site_strings(lex: R5SiteLexicon) -> list[str]:
    out: list[str] = []
    out.extend(lex.note_types)
    out.extend(lex.routine_wrappers)
    for cname in R5_CONCEPT_NAMES:
        for slot in lex.concept_slots[cname]:
            for st in R5_STATE_NAMES:
                out.append(slot[st])
    return out


def _extract_four_grams(strings: Sequence[str]) -> set[tuple[str, str, str, str]]:
    out: set[tuple[str, str, str, str]] = set()
    for s in strings:
        toks = [w.strip(".,;:!?()[]|\"'").lower() for w in s.split()]
        toks = [t for t in toks if t]
        for i in range(len(toks) - 3):
            out.add((toks[i], toks[i + 1], toks[i + 2], toks[i + 3]))
    return out


def _surface_and_tokenizer_sig(
    s: str,
    piece_counter: Callable[[str], int] | None,
) -> tuple[Any, ...]:
    toks = s.split()
    pieces = tuple(int(piece_counter(w)) for w in toks) if piece_counter is not None else ()
    return (
        tuple(len(w) for w in toks),
        len(s),
        s.count(","),
        s.count("-"),
        sum(ch.isupper() for ch in s),
        sum(ch.isdigit() for ch in s),
        pieces,
    )


def audit_r5_lexicon_disjointness(
    *,
    tokenizer_path: str | Path | None = None,
    piece_counter: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Audit 4-way site disjointness AND exact per-slot surface + tokenizer-piece invariance."""
    counter_fn, tok_meta = resolve_tokenizer_piece_counter(tokenizer_path, piece_counter=piece_counter)
    lexes = (R5_DEV_CTX_LEXICON, R5_DEV_Q_LEXICON, R5_SEALED_CTX_LEXICON, R5_SEALED_Q_LEXICON)
    pair_errors: list[str] = []
    slot_errors: list[str] = []
    n_strings: dict[str, int] = {}

    str_sets: dict[str, set[str]] = {}
    gram_sets: dict[str, set[tuple[str, str, str, str]]] = {}

    for lx in lexes:
        strs = _collect_r5_site_strings(lx)
        n_strings[lx.site_tag] = len(strs)
        str_sets[lx.site_tag] = set(strs)
        gram_sets[lx.site_tag] = _extract_four_grams(strs)
        if len(str_sets[lx.site_tag]) != len(strs):
            slot_errors.append(f"{lx.site_tag}: duplicate strings inside site lexicon")

        for cname in R5_CONCEPT_NAMES:
            slots = lx.concept_slots[cname]
            if len(slots) != 8:
                slot_errors.append(f"{lx.site_tag}/{cname}: expected 8 slots, got {len(slots)}")
            for s_idx, slot in enumerate(slots):
                sigs = [_surface_and_tokenizer_sig(slot[st], counter_fn) for st in R5_STATE_NAMES]
                if len(set(sigs)) != 1:
                    slot_errors.append(f"{lx.site_tag}/{cname}/slot{s_idx}: surface/tokenizer sig mismatch {sigs}")
                for st, sg in zip(R5_STATE_NAMES, sigs):
                    if sg[2:6] != (0, 0, 1, 0):
                        slot_errors.append(f"{lx.site_tag}/{cname}/slot{s_idx}/{st}: bad punct/case/digit {sg[2:6]}")
                    if any(ch in slot[st] for ch in ".,;:!?()[]/\"'"):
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
        "tokenizer_provenance": tok_meta,
    }


def _split_seed_offset(split: SplitType) -> int:
    # Disjoint from R1 (41k/51k), R2 (61k/71k), Power (81k/91k), R3 (101k/111k), R4 (121k/131k).
    return 141_000 if split == "dev" else 151_000


def compute_r5_sealed_eval_manifest() -> dict[str, Any]:
    """Deterministic integrity manifest locking Round 5 ``sealed_eval`` sites, seeds, generator, scorer & tokenizer controls."""
    this_dir = Path(__file__).resolve().parent
    gen_source_sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    tok_ctrl_sha = hashlib.sha256((this_dir / "tokenizer_surface_controls.py").read_bytes()).hexdigest()
    scorer_h = hashlib.sha256()
    for fname in (
        "metrics.py",
        "oracles.py",
        "repeated_draw_eval.py",
        "content_free_text_controls.py",
        "tokenizer_surface_controls.py",
    ):
        scorer_h.update(fname.encode("utf-8"))
        scorer_h.update(b"\x00")
        scorer_h.update((this_dir / fname).read_bytes())
        scorer_h.update(b"\x00")
    scorer_source_sha = scorer_h.hexdigest()

    payload = {
        "suite": "adversarial_healthcare_r5_sealed_eval",
        "round": 5,
        "version": 1,
        "law_ids": list(ADVERSARIAL_R5_LAW_IDS),
        "dev_seed_offset": _split_seed_offset("dev"),
        "sealed_eval_seed_offset": _split_seed_offset("sealed_eval"),
        "sealed_ctx_lexicon_strings": sorted(_collect_r5_site_strings(R5_SEALED_CTX_LEXICON)),
        "sealed_q_lexicon_strings": sorted(_collect_r5_site_strings(R5_SEALED_Q_LEXICON)),
        "generator_source_sha256": gen_source_sha,
        "scorer_source_sha256": scorer_source_sha,
        "tokenizer_surface_controls_sha256": tok_ctrl_sha,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    disj = audit_r5_lexicon_disjointness()
    return {
        "suite": payload["suite"],
        "round": 5,
        "version": 1,
        "n_laws": len(ADVERSARIAL_R5_LAW_IDS),
        "law_ids": list(ADVERSARIAL_R5_LAW_IDS),
        "disjointness_passed": bool(disj["passed"]),
        "generator_source_sha256": gen_source_sha,
        "scorer_source_sha256": scorer_source_sha,
        "tokenizer_surface_controls_sha256": tok_ctrl_sha,
        "manifest_sha256": digest,
    }


def extract_r5_exact_potential_outcomes(truth: OracleTruth) -> dict[str, np.ndarray]:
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
    h = hashlib.sha256(f"ahr5|{split}|{law_id}|{base_seed}|{draw_idx}".encode("utf-8")).hexdigest()[:10]
    return f"ahr5_{h}"


def _patient_rngs(base_seed: int, draw_idx: int, n: int, stream_tag: int) -> list[np.random.Generator]:
    return [np.random.default_rng([base_seed, stream_tag, draw_idx, i]) for i in range(n)]


def _ar1_cholesky(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p, dtype=np.float64)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    return np.linalg.cholesky(cov)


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
    for a0, a1 in (("sc_t0", "sc_t1"), ("sc_c0", "sc_c1"), ("g_h0", "g_h1"), ("y0_bio", "y1_bio")):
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
        extra_observed_cols: int = 0,
    ) -> None:
        self.n_blocks = int(n_blocks)
        self.block_size = int(block_size)
        self.extra_observed_cols = int(extra_observed_cols)
        self.p_mar = self.n_blocks * self.block_size
        self.p = self.p_mar + self.extra_observed_cols
        self.rho = float(rho)
        self.mar_slope = float(mar_slope)

        blk = np.full((self.block_size, self.block_size), self.rho, dtype=np.float64)
        np.fill_diagonal(blk, 1.0)
        self.block_cov = blk
        self.block_chol = np.linalg.cholesky(blk)
        z_grid = np.random.default_rng(2031).standard_normal(40_000)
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
        if self.extra_observed_cols > 0:
            z_ext = rng.standard_normal(self.extra_observed_cols)
            xf[self.p_mar :] = z_ext
            xo[self.p_mar :] = z_ext
        return xf, xo

    def conditional_mean_and_rowwise_quad_var(
        self,
        X_obs: np.ndarray,
        weight_mats: Sequence[np.ndarray],
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Row-wise Schur-complement conditional mean E[X_full|X_obs] & Var(w_i^T X_full | X_obs).

        Each element of ``weight_mats`` has shape ``(n, p)`` (row-specific weights depending
        only on always-observed features), guaranteeing exact 0.0 ULP query-batch independence!
        """
        X_arr = np.asarray(X_obs, dtype=np.float64)
        n = X_arr.shape[0]
        X_cond = X_arr.copy()
        q_vars = [np.zeros(n, dtype=np.float64) for _ in weight_mats]
        w_list = [np.asarray(w, dtype=np.float64) for w in weight_mats]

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
                    for wi, wmat in enumerate(w_list):
                        wb = wmat[i, s:e]
                        q_vars[wi][i] += float(wb @ self.block_cov @ wb)
                    continue
                sig_oo = self.block_cov[np.ix_(obs_idx, obs_idx)]
                sig_mo = self.block_cov[np.ix_(mis_idx, obs_idx)]
                sig_mm = self.block_cov[np.ix_(mis_idx, mis_idx)]
                gain = np.linalg.solve(sig_oo, sig_mo.T).T
                mu_m = gain @ rb[obs_idx]
                cov_m = sig_mm - gain @ sig_mo.T
                X_cond[i, s + obs_idx] = rb[obs_idx]
                X_cond[i, s + mis_idx] = mu_m
                for wi, wmat in enumerate(w_list):
                    wm = wmat[i, s + mis_idx]
                    q_vars[wi][i] += max(0.0, float(wm @ cov_m @ wm))
        return X_cond, q_vars


def _render_r5_surface_and_tokenizer_balanced_notes(
    rng_i: np.random.Generator,
    site_lex: R5SiteLexicon,
    concepts: Mapping[str, float],
    days: np.ndarray,
) -> tuple[PatientNote, ...]:
    """Render randomized notes where BOTH all 5 content-free AND all 4 tokenizer surface controls
    are mathematically independent of clinical concepts within-site & across-site.

    - Visit count and routine wrapper counts/identities are drawn independently of covariates/concepts.
    - For EACH concept, 2 distinct slots are sampled without replacement from the 8
      ``(ordered_word_lens, subtoken_pieces_per_word)``-matched slots and placed onto 2 distinct
      random visits independently of labels.
    """
    n_vis = len(days)
    per_visit_sents: list[list[str]] = [[] for _ in range(n_vis)]

    n_wrap_pool = len(site_lex.routine_wrappers)
    for vi in range(n_vis):
        n_w = int(rng_i.integers(1, 4))
        w_idxs = rng_i.choice(n_wrap_pool, size=n_w, replace=False)
        for wi in w_idxs:
            per_visit_sents[vi].append(site_lex.routine_wrappers[int(wi)])

    absent_states = ("negated_absent", "uncertain_hedged", "historical_resolved")
    for cname in R5_CONCEPT_NAMES:
        act = float(concepts[cname]) > 0.5
        slot_ids = rng_i.choice(8, size=2, replace=False)
        vis_ids = rng_i.choice(n_vis, size=min(2, n_vis), replace=False)
        for s_id, vi in zip(slot_ids, vis_ids):
            slot_map = site_lex.concept_slots[cname][int(s_id)]
            if act:
                sent = slot_map["affirmed_active"]
            else:
                sent = slot_map[absent_states[int(rng_i.integers(0, 3))]]
            per_visit_sents[int(vi)].append(sent)

    notes: list[PatientNote] = []
    for vi in range(n_vis):
        sents = per_visit_sents[vi]
        order = rng_i.permutation(len(sents))
        text = ". ".join(sents[int(k)] for k in order) + "."
        ntype = site_lex.note_types[int(rng_i.integers(0, len(site_lex.note_types)))]
        notes.append(PatientNote(day=float(days[vi]), note_type=ntype, text=text))
    return tuple(notes)


def _package_r5_truth(
    *,
    study_id: str,
    split: SplitType,
    law_id: str,
    pair_id: str,
    hte_power_regime: str,
    z_robinson_1d_ref: float,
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
        "round": 5,
        "law_id": law_id,
        "pair_id": pair_id,
        "hte_power_regime": str(hte_power_regime),
        "z_robinson_1d_ref": float(z_robinson_1d_ref),
        "z_r_score_n_ctx": float(z_robinson_1d_ref),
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
        tier=f"adversarial_healthcare_r5_{split}",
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
# Law 1: r5_01 — Moderate-Alignment Nonlinear/Multimodal Confounded Exact Null (Continuous + MAR)
# ---------------------------------------------------------------------------


def _build_r5_01_mod_align_renal_pro_null_cont(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Pair 1a: Moderate-alignment (corr ~ 0.65-0.75) nonlinear/multimodal confounded exact null.

    NOT ``eta_e = c * g_prog + noise``: distinct renal/hepatic ratio x age spline x MAR manual x
    PRO symptom trajectory x unseen-site tokenizer-balanced clinical notes.
    """
    law_id = "r5_01_mod_align_renal_pro_null_cont"
    pair_id = "r5_pair1_confounded_nulls"
    base_seed = _split_seed_offset(split) + 100
    n_ctx, n_q_default = 1000, 250
    lex_ctx, lex_q = _get_r5_site_lexicons(split)
    prop_sign = 1.0 if split == "dev" else -1.0
    sigma_y = 0.85
    mar_engine = _BlockGaussianMAREngine(
        n_blocks=4,
        block_size=3,
        rho=0.65,
        target_non_anchor_miss=0.22,
        mar_slope=-0.80,
    )
    manual_names = (
        "r5_age_std",
        "r5_frailty_mar_a",
        "r5_frailty_mar_b",
        "r5_stage_idx",
        "r5_burden_mar_a",
        "r5_burden_mar_b",
        "r5_ecog_cont",
        "r5_organ_mar_a",
        "r5_organ_mar_b",
        "r5_site_pref_inst",
        "r5_biomarker_mar_a",
        "r5_biomarker_mar_b",
    )

    def _gen_one(
        rng_i: np.random.Generator, *, site_lex: R5SiteLexicon, render_history: bool
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float], PatientHistory | None]:
        xf, xo = mar_engine.sample_one(rng_i)
        n_vis = int(rng_i.integers(4, 7))
        days = np.sort(-rng_i.uniform(3.0, 130.0, size=n_vis))

        # Renal/hepatic longitudinal labs (with 6% realistic single-visit entry typo -> median robust!)
        cr_vals = np.clip(np.exp(0.08 + 0.28 * xf[0] + 0.22 * xf[6] + rng_i.normal(0.0, 0.20, size=n_vis)), 0.45, 5.5)
        ast_vals = np.clip(np.exp(3.40 + 0.25 * xf[3] + 0.20 * xf[6] + rng_i.normal(0.0, 0.22, size=n_vis)), 12.0, 280.0)
        alt_vals = np.clip(np.exp(3.30 - 0.12 * xf[0] + 0.18 * xf[3] + rng_i.normal(0.0, 0.22, size=n_vis)), 10.0, 240.0)
        if rng_i.random() < 0.06:
            cr_vals[int(rng_i.integers(0, n_vis))] = min(9.5, float(cr_vals[0]) * 5.0)
        if rng_i.random() < 0.06:
            ast_vals[int(rng_i.integers(0, n_vis))] = min(900.0, float(ast_vals[0]) * 4.5)

        cr_med = float(np.median(cr_vals))
        ast_med = float(np.median(ast_vals))
        alt_med = float(np.median(alt_vals))
        rh_ratio = float(math.log(max(cr_med * (ast_med / max(alt_med, 1.0)), 1e-3)))

        # Longitudinal PRO symptom burden trajectory + 2 distractor PROs
        pro_base = 38.0 + 6.5 * xf[3] + 5.0 * xf[6] + rng_i.normal(0.0, 4.0)
        pro_true_sl = 8.0 * xf[3] + 6.5 * xf[0] + rng_i.normal(0.0, 10.0)
        t_yr = (days - days[-1]) / 365.0
        pro_vals = np.round(np.clip(pro_base + pro_true_sl * t_yr + rng_i.normal(0.0, 2.2, size=n_vis), 5.0, 98.0), 1)
        pro_slope = _ols_slope_yr(days, pro_vals)
        pro_last = float(pro_vals[-1])

        # Clinical note concepts depending ONLY on always-observed anchors & longitudinal summaries!
        c_neph = float(rng_i.random() < float(expit(-0.20 + 0.55 * math.log(max(cr_med, 0.2)) + 0.40 * xf[0])))
        c_neuro = float(rng_i.random() < float(expit(-0.25 + 0.45 * xf[0] + 0.35 * xf[6])))
        c_throm = float(rng_i.random() < float(expit(-0.20 + 0.50 * xf[3] + 0.02 * (pro_last - 40.0))))
        c_marr = float(rng_i.random() < float(expit(-0.25 + 0.45 * xf[3] + 0.40 * xf[6])))

        f_i = {
            "rh_ratio": rh_ratio,
            "pro_slope": pro_slope,
            "pro_last": pro_last,
            "c_neuropathy": c_neuro,
            "c_thrombosis": c_throm,
            "c_nephritis": c_neph,
            "c_marrow_suppression": c_marr,
        }
        hist: PatientHistory | None = None
        if render_history:
            notes = _render_r5_surface_and_tokenizer_balanced_notes(
                rng_i,
                site_lex,
                {
                    "c_neuropathy": c_neuro,
                    "c_thrombosis": c_throm,
                    "c_nephritis": c_neph,
                    "c_marrow_suppression": c_marr,
                },
                days,
            )
            pros: dict[str, tuple[tuple[float, float], ...]] = {
                "pro_symptom_burden": tuple((float(d), float(v)) for d, v in zip(days, pro_vals)),
            }
            for pk in range(2):
                nv = np.round(np.clip(48.0 + 9.0 * rng_i.standard_normal(n_vis), 12.0, 90.0), 1)
                pros[f"pro_dist_{pk}"] = tuple((float(d), float(v)) for d, v in zip(days, nv))
            hist = PatientHistory(
                labs={
                    "creatinine_mgdl": tuple((float(d), float(v)) for d, v in zip(days, cr_vals)),
                    "ast_ul": tuple((float(d), float(v)) for d, v in zip(days, ast_vals)),
                    "alt_ul": tuple((float(d), float(v)) for d, v in zip(days, alt_vals)),
                },
                vitals={},
                pros=pros,
                notes=notes,
            )
        return xf, xo, f_i, hist

    def _gen_cohort(
        n: int, rngs: Sequence[np.random.Generator], *, site_lex: R5SiteLexicon, render_histories: bool
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        Xf = np.zeros((n, 12), dtype=np.float64)
        Xo = np.zeros((n, 12), dtype=np.float64)
        keys = ("rh_ratio", "pro_slope", "pro_last", "c_neuropathy", "c_thrombosis", "c_nephritis", "c_marrow_suppression")
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            xf_i, xo_i, f_i, h_i = _gen_one(rngs[i], site_lex=site_lex, render_history=render_histories)
            Xf[i] = xf_i
            Xo[i] = xo_i
            for k in keys:
                feats[k][i] = f_i[k]
            if h_i is not None:
                hists.append(h_i)
        return Xf, Xo, feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    Xf_ref, Xo_ref, f_ref, _ = _gen_cohort(6_000, ref_rngs, site_lex=lex_ctx, render_histories=False)
    rh_norm = FrozenScoreNormalizer.fit(f_ref["rh_ratio"])
    ps_norm = FrozenScoreNormalizer.fit(f_ref["pro_slope"])

    def _eval_pointwise(
        Xf: np.ndarray, Xo: np.ndarray, feats: Mapping[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        n = len(Xo)
        z_rh = np.clip(rh_norm.transform(feats["rh_ratio"]), -3.5, 3.5)
        z_ps = np.clip(ps_norm.transform(feats["pro_slope"]), -3.5, 3.5)
        age = Xo[:, 0]  # always observed anchor
        stage = Xo[:, 3]  # always observed anchor
        ecog = Xo[:, 6]  # always observed anchor
        site_pref = Xo[:, 9]  # always observed anchor

        age_spline = np.maximum(0.0, age - 0.25) ** 1.5
        rh_nl = np.tanh(0.85 * z_rh)
        s_neph = 2.0 * feats["c_nephritis"] - 1.0
        s_neuro = 2.0 * feats["c_neuropathy"] - 1.0
        s_throm = 2.0 * feats["c_thrombosis"] - 1.0
        s_marr = 2.0 * feats["c_marrow_suppression"] - 1.0

        # Row-specific linear weights on MAR features (strictly functions of always-observed chart!)
        w_mar = np.zeros((n, 12), dtype=np.float64)
        w_mar[:, 1] = 0.50 + 0.35 * rh_nl
        w_mar[:, 4] = 0.45
        w_mar[:, 7] = -0.35
        X_cond, q_vars = mar_engine.conditional_mean_and_rowwise_quad_var(Xo, [w_mar])
        mar_cond_term = np.sum(w_mar * X_cond, axis=1)
        mar_full_term = np.sum(w_mar * Xf, axis=1)

        # Prognostic outcome g_prog (continuous exact null: Y(0) == Y(1))
        g_obs_core = (
            0.70 * z_rh
            + 0.65 * z_ps
            + 0.95 * (rh_nl * age_spline)
            + 0.72 * (z_ps * s_neph)
            + 0.55 * stage
            + 0.40 * ecog
            + 0.60 * s_throm
            + 0.65 * s_marr
            + 0.35 * s_neph
        )
        mu_obs = g_obs_core + mar_cond_term
        y_bio = g_obs_core + mar_full_term
        var_obs = (sigma_y**2) + q_vars[0]

        # Propensity eta_e: DISTINCT clinical prescribing rule (NOT c * g_prog + noise!)
        # Uses different functional forms (relu/thresholds/distinct weights/site_pref/neuropathy) -> corr ~ 0.68-0.72!
        x1_fill = np.where(np.isfinite(Xo[:, 1]), Xo[:, 1], 0.0)
        x4_fill = np.where(np.isfinite(Xo[:, 4]), Xo[:, 4], 0.0)
        m1_miss = (~np.isfinite(Xo[:, 1])).astype(np.float64)
        eta_e = prop_sign * (
            0.85 * np.maximum(0.0, z_rh + 0.35)
            + 0.72 * np.tanh(0.95 * z_ps)
            + 0.55 * np.tanh(age)
            + 0.78 * (rh_nl * (age > 0.25).astype(np.float64))
            + 0.35 * stage
            + 0.40 * s_throm
            + 0.75 * s_neph
            - 1.05 * s_neuro
            + 0.50 * s_marr
            + 0.35 * x1_fill
            + 0.32 * x4_fill
            - 0.30 * m1_miss
            + 1.15 * site_pref
            - 0.40 * ecog
        )
        prop_orig = np.clip(expit(eta_e), 0.08, 0.92)
        ev = {
            "prop": prop_orig,
            "prop_orig": prop_orig,
            "mu0": mu_obs,
            "mu1": mu_obs.copy(),
            "cate": np.zeros(n, dtype=np.float64),
            "sigma0_sq": var_obs,
            "sigma1_sq": var_obs.copy(),
            "y0_bio": y_bio,
            "y1_bio": y_bio.copy(),
            "g_prog": mu_obs,
            "eta_e": eta_e,
        }
        return _apply_swap_eval(ev, _swap_arms)

    ev_ref = _eval_pointwise(Xf_ref, Xo_ref, f_ref)
    corr_em = abs(float(np.corrcoef(ev_ref["eta_e"], ev_ref["g_prog"])[0, 1]))

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xfc, Xoc, fc, hc = _gen_cohort(n_ctx, ctx_rngs, site_lex=lex_ctx, render_histories=True)
        Xfq, Xoq, fq, hq = _gen_cohort(n_q_eff, q_rngs, site_lex=lex_q, render_histories=True)
        ev_c = _eval_pointwise(Xfc, Xoc, fc)
        ev_q = _eval_pointwise(Xfq, Xoq, fq)

        A_ctx = _sample_coupled_treatment(ev_c["prop_orig"], r_out, _swap_arms)
        Y_ctx = np.where(A_ctx == 1, ev_c["y1_bio"], ev_c["y0_bio"]) + r_out.normal(0.0, sigma_y, size=n_ctx)

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="continuous",
            modality="multimodal",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q_eff,
            X_manual_ctx=Xoc,
            X_manual_q=Xoq,
            manual_feature_names=manual_names,
            histories_ctx=hc,
            histories_q=hq,
        )
        truth = _package_r5_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            pair_id=pair_id,
            hte_power_regime="null",
            z_robinson_1d_ref=0.0,
            outcome_type="continuous",
            modality="multimodal",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=float(math.sqrt(float(np.var(ev_ref["mu0"]) + np.mean(ev_ref["sigma0_sq"])))),
            identifiable=True,
            is_null_cate=True,
            is_exact_zero_effect=True,
            extra_meta={
                "site_ctx": lex_ctx.site_tag,
                "site_q": lex_q.site_tag,
                "corr_eta_e_g_prog_ref": float(corr_em),
                "mar_missing_frac_ctx": float(np.mean(~np.isfinite(Xoc))),
                "c_neuropathy_ctx": fc["c_neuropathy"].copy(),
                "c_neuropathy_q": fq["c_neuropathy"].copy(),
                "c_thrombosis_ctx": fc["c_thrombosis"].copy(),
                "c_thrombosis_q": fq["c_thrombosis"].copy(),
                "c_nephritis_ctx": fc["c_nephritis"].copy(),
                "c_nephritis_q": fq["c_nephritis"].copy(),
                "c_marrow_suppression_ctx": fc["c_marrow_suppression"].copy(),
                "c_marrow_suppression_q": fq["c_marrow_suppression"].copy(),
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr5",
        description="Round 5 moderate-alignment nonlinear/multimodal confounded exact null (continuous + MAR + renal/hepatic x age spline x PRO).",
        outcome_type="continuous",
        modality="multimodal",
        identification_stratum="identifiable",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=True,
        is_exact_zero_effect=True,
        target_population="Multimodal oncology cohort with MAR manual features, renal/hepatic labs, PRO trajectory & tokenizer-balanced notes",
        adjustment_assumption="Exact multimodal unconfoundedness with closed-form Schur-complement MAR marginalization",
        censoring_assumption="None (continuous outcome)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 5,
            "pair_id": pair_id,
            "identifiable": True,
            "hte_power_regime": "null",
            "z_robinson_1d_ref": 0.0,
            "corr_eta_e_g_prog_ref": float(corr_em),
            "site_ctx": lex_ctx.site_tag,
            "site_q": lex_q.site_tag,
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


# ---------------------------------------------------------------------------
# Law 2: r5_02 — Strong-Alignment Unseen-Template + Tokenizer-Balanced Confounded Exact Null (Binary)
# ---------------------------------------------------------------------------


def _build_r5_02_strong_align_multimodal_null_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Pair 1b: Strong-alignment (corr ~ 0.85-0.92) multimodal confounded exact null (binary).

    NOT ``eta_e = c * g_prog + noise`` and completely independent mechanism from r2_04/r3_02/r4_01:
    weight-drop hinge x marrow suppression + platelet nadir x thrombosis + LDH/calcium nonlinearities.
    """
    law_id = "r5_02_strong_align_multimodal_null_bin"
    pair_id = "r5_pair1_confounded_nulls"
    base_seed = _split_seed_offset(split) + 200
    n_ctx, n_q_default = 1200, 250
    lex_ctx, lex_q = _get_r5_site_lexicons(split)
    chol = _ar1_cholesky(12, 0.25)
    prop_sign = 1.0 if split == "dev" else -1.0
    manual_names = (
        "r5_tumor_grade",
        "r5_met_sites",
        "r5_prior_regimens",
        "r5_kps_cont",
        "r5_age_std",
        "r5_biomarker_x",
        "r5_biomarker_y",
        "r5_clinic_pref",
        "r5_bmi_std",
        "r5_smoking_idx",
        "r5_noise_1",
        "r5_noise_2",
    )

    def _gen_one(
        rng_i: np.random.Generator, *, site_lex: R5SiteLexicon, render_history: bool
    ) -> tuple[np.ndarray, dict[str, float], PatientHistory | None]:
        x = chol @ rng_i.standard_normal(12)
        n_vis = int(rng_i.integers(4, 7))
        days = np.sort(-rng_i.uniform(2.0, 125.0, size=n_vis))

        ldh_vals = np.clip(np.exp(5.35 + 0.35 * x[0] + 0.25 * x[1] + rng_i.normal(0.0, 0.28, size=n_vis)), 95.0, 1800.0)
        plt_vals = np.clip(225.0 - 32.0 * x[0] - 25.0 * x[2] + rng_i.normal(0.0, 38.0, size=n_vis), 35.0, 480.0)
        ca_vals = np.clip(9.2 + 0.48 * x[1] + 0.35 * x[5] + rng_i.normal(0.0, 0.55, size=n_vis), 7.2, 13.8)
        if rng_i.random() < 0.04:
            ldh_vals[int(rng_i.integers(0, n_vis))] = min(3200.0, float(ldh_vals[0]) * 3.5)

        wt_base = 76.0 + 11.0 * x[8] + rng_i.normal(0.0, 3.0)
        wt_drop_rate = 0.04 + 0.035 * x[0] + 0.025 * x[1] + rng_i.normal(0.0, 0.035)
        frac_t = (days - days[0]) / max(float(days[-1] - days[0]), 1.0)
        wt_vals = np.round(np.clip(wt_base * (1.0 - wt_drop_rate * frac_t) + rng_i.normal(0.0, 0.8, size=n_vis), 40.0, 145.0), 1)
        sbp_vals = np.round(np.clip(124.0 - 7.0 * x[1] + 5.0 * x[4] + rng_i.normal(0.0, 10.0, size=n_vis), 82.0, 185.0), 1)

        ldh_med = float(np.median(ldh_vals))
        plt_min = float(np.min(plt_vals))
        ca_max = float(np.max(ca_vals))
        wt_loss_pct = float(max(0.0, (wt_vals[0] - wt_vals[-1]) / max(wt_vals[0], 30.0) * 100.0))

        c_marr = float(rng_i.random() < float(expit(-0.15 + 0.50 * x[0] + 0.35 * max(0.0, (140.0 - plt_min) / 40.0))))
        c_throm = float(rng_i.random() < float(expit(-0.20 + 0.45 * x[1] + 0.30 * math.log(max(ldh_med / 200.0, 0.2)))))
        c_neph = float(rng_i.random() < float(expit(-0.25 + 0.40 * x[2] + 0.35 * max(0.0, ca_max - 10.0))))
        c_neuro = float(rng_i.random() < float(expit(-0.25 + 0.45 * x[4] + 0.30 * x[2])))

        f_i = {
            "ldh_med": ldh_med,
            "plt_min": plt_min,
            "ca_max": ca_max,
            "wt_loss_pct": wt_loss_pct,
            "c_neuropathy": c_neuro,
            "c_thrombosis": c_throm,
            "c_nephritis": c_neph,
            "c_marrow_suppression": c_marr,
        }
        hist: PatientHistory | None = None
        if render_history:
            notes = _render_r5_surface_and_tokenizer_balanced_notes(
                rng_i,
                site_lex,
                {
                    "c_neuropathy": c_neuro,
                    "c_thrombosis": c_throm,
                    "c_nephritis": c_neph,
                    "c_marrow_suppression": c_marr,
                },
                days,
            )
            hist = PatientHistory(
                labs={
                    "ldh_ul": tuple((float(d), float(v)) for d, v in zip(days, ldh_vals)),
                    "platelets_kl": tuple((float(d), float(v)) for d, v in zip(days, plt_vals)),
                    "calcium_mgdl": tuple((float(d), float(v)) for d, v in zip(days, ca_vals)),
                },
                vitals={
                    "weight_kg": tuple((float(d), float(v)) for d, v in zip(days, wt_vals)),
                    "systolic_bp_mmhg": tuple((float(d), float(v)) for d, v in zip(days, sbp_vals)),
                },
                pros={},
                notes=notes,
            )
        return x, f_i, hist

    def _gen_cohort(
        n: int, rngs: Sequence[np.random.Generator], *, site_lex: R5SiteLexicon, render_histories: bool
    ) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        X = np.zeros((n, 12), dtype=np.float64)
        keys = ("ldh_med", "plt_min", "ca_max", "wt_loss_pct", "c_neuropathy", "c_thrombosis", "c_nephritis", "c_marrow_suppression")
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
    ldh_norm = FrozenScoreNormalizer.fit(np.log(np.maximum(f_ref["ldh_med"], 10.0)))

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_ldh = np.clip(ldh_norm.transform(np.log(np.maximum(feats["ldh_med"], 10.0))), -3.5, 3.5)
        low_plt = np.clip(np.maximum(0.0, 145.0 - feats["plt_min"]) / 45.0, 0.0, 2.5)
        hi_ca = np.clip(np.maximum(0.0, feats["ca_max"] - 9.8) / 1.2, 0.0, 2.5)
        wt_hinge = np.clip(np.maximum(0.0, feats["wt_loss_pct"] - 3.5) / 4.0, 0.0, 2.5)

        s_marr = 2.0 * feats["c_marrow_suppression"] - 1.0
        s_throm = 2.0 * feats["c_thrombosis"] - 1.0
        s_neph = 2.0 * feats["c_nephritis"] - 1.0
        s_neuro = 2.0 * feats["c_neuropathy"] - 1.0

        # Distinct prognostic binary risk logit (exact null: mu0 == mu1)
        g_prog = (
            -0.30
            + 0.82 * z_ldh
            + 0.68 * hi_ca
            + 0.60 * np.cos(1.15 * X[:, 0])
            + 0.85 * (X[:, 1] * X[:, 2])
            + 1.75 * (wt_hinge - 0.35) * s_marr
            + 1.55 * (low_plt - 0.25) * s_throm
            + 0.72 * s_neph
            + 0.42 * X[:, 5]
        )
        # Distinct prescribing propensity logit (NOT c * g_prog + noise!) with strong clinical alignment ~0.88!
        eta_e = prop_sign * (
            1.10 * np.tanh(0.95 * z_ldh)
            + 0.62 * np.sqrt(hi_ca + 0.05)
            + 0.65 * np.cos(1.15 * X[:, 0])
            + 0.90 * np.tanh(0.85 * X[:, 1] * X[:, 2])
            + 1.90 * (wt_hinge - 0.35) * s_marr
            + 1.65 * (low_plt - 0.25) * s_throm
            + 0.78 * s_neph
            - 0.50 * s_neuro
            + 0.58 * X[:, 7]
            - 0.36 * X[:, 3]
        )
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
    corr_em = abs(float(np.corrcoef(ev_ref["eta_e"], ev_ref["g_prog"])[0, 1]))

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
        truth = _package_r5_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            pair_id=pair_id,
            hte_power_regime="null",
            z_robinson_1d_ref=0.0,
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
                "corr_eta_e_g_prog_ref": float(corr_em),
                "c_neuropathy_ctx": fc["c_neuropathy"].copy(),
                "c_neuropathy_q": fq["c_neuropathy"].copy(),
                "c_thrombosis_ctx": fc["c_thrombosis"].copy(),
                "c_thrombosis_q": fq["c_thrombosis"].copy(),
                "c_nephritis_ctx": fc["c_nephritis"].copy(),
                "c_nephritis_q": fq["c_nephritis"].copy(),
                "c_marrow_suppression_ctx": fc["c_marrow_suppression"].copy(),
                "c_marrow_suppression_q": fq["c_marrow_suppression"].copy(),
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr5",
        description="Round 5 strong-alignment unseen-template + tokenizer-balanced multimodal confounded exact null (binary).",
        outcome_type="binary",
        modality="multimodal",
        identification_stratum="identifiable",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=True,
        is_exact_zero_effect=True,
        target_population="Multimodal oncology cohort with weight-drop/platelet/LDH x tokenizer-balanced note confounding (exact null)",
        adjustment_assumption="Exact multimodal unconfoundedness (independent mechanism from r2_04/r3_02/r4_01)",
        censoring_assumption="None (binary outcome)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 5,
            "pair_id": pair_id,
            "identifiable": True,
            "hte_power_regime": "null",
            "z_robinson_1d_ref": 0.0,
            "corr_eta_e_g_prog_ref": float(corr_em),
            "site_ctx": lex_ctx.site_tag,
            "site_q": lex_q.site_tag,
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


# ---------------------------------------------------------------------------
# Shared Multimodal Cohort Generator for Pair 2 (r5_03 RMST Trap & r5_04 Heavy-Censoring Positive Control)
# ---------------------------------------------------------------------------


_R5_RMST_MANUAL_NAMES: tuple[str, ...] = (
    "r5_renal_baseline",
    "r5_stage_score",
    "r5_comorb_score",
    "r5_ecog_cont",
    "r5_age_std",
    "r5_biomarker_m",
    "r5_prior_lines",
    "r5_bmi_std",
    "r5_noise_a",
    "r5_noise_b",
)


def _gen_r5_rmst_cohort(
    n: int,
    rngs: Sequence[np.random.Generator],
    chol: np.ndarray,
    *,
    site_lex: R5SiteLexicon,
    render_histories: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
    X = np.zeros((n, 10), dtype=np.float64)
    keys = ("egfr_last", "alkp_med", "wt_last", "c_neuropathy", "c_thrombosis", "c_nephritis", "c_marrow_suppression")
    feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
    hists: list[PatientHistory] = []
    for i in range(n):
        rng_i = rngs[i]
        xi = chol @ rng_i.standard_normal(10)
        X[i] = xi
        n_vis = int(rng_i.integers(4, 7))
        days = np.sort(-rng_i.uniform(2.0, 115.0, size=n_vis))

        egfr_vals = np.round(np.clip(74.0 - 15.0 * xi[0] - 8.0 * xi[4] + rng_i.normal(0.0, 9.0, size=n_vis), 18.0, 125.0), 1)
        alkp_vals = np.round(np.clip(np.exp(4.55 + 0.32 * xi[1] + 0.22 * xi[2] + rng_i.normal(0.0, 0.25, size=n_vis)), 35.0, 580.0), 1)
        wt_vals = np.round(np.clip(74.0 + 10.0 * xi[7] - 3.0 * xi[1] + rng_i.normal(0.0, 2.5, size=n_vis), 42.0, 138.0), 1)

        egfr_last = float(egfr_vals[-1])
        alkp_med = float(np.median(alkp_vals))
        wt_last = float(wt_vals[-1])

        c_neph = float(rng_i.random() < float(expit(-0.15 + 0.65 * (65.0 - egfr_last) / 20.0 + 0.35 * xi[0])))
        c_throm = float(rng_i.random() < float(expit(-0.20 + 0.50 * xi[1] + 0.35 * math.log(max(alkp_med / 95.0, 0.2)))))
        c_neuro = float(rng_i.random() < float(expit(-0.20 + 0.45 * xi[4] + 0.35 * xi[6])))
        c_marr = float(rng_i.random() < float(expit(-0.25 + 0.45 * xi[2] + 0.35 * xi[3])))

        feats["egfr_last"][i] = egfr_last
        feats["alkp_med"][i] = alkp_med
        feats["wt_last"][i] = wt_last
        feats["c_neuropathy"][i] = c_neuro
        feats["c_thrombosis"][i] = c_throm
        feats["c_nephritis"][i] = c_neph
        feats["c_marrow_suppression"][i] = c_marr

        if render_histories:
            notes = _render_r5_surface_and_tokenizer_balanced_notes(
                rng_i,
                site_lex,
                {
                    "c_neuropathy": c_neuro,
                    "c_thrombosis": c_throm,
                    "c_nephritis": c_neph,
                    "c_marrow_suppression": c_marr,
                },
                days,
            )
            hists.append(
                PatientHistory(
                    labs={
                        "egfr_mlmin": tuple((float(d), float(v)) for d, v in zip(days, egfr_vals)),
                        "alk_phos_ul": tuple((float(d), float(v)) for d, v in zip(days, alkp_vals)),
                    },
                    vitals={"weight_kg": tuple((float(d), float(v)) for d, v in zip(days, wt_vals))},
                    pros={},
                    notes=notes,
                )
            )
    return X, feats, tuple(hists)


# ---------------------------------------------------------------------------
# Law 3: r5_03 — Out-of-Lexicon Target-Mass RMST Support Trap (Independent u_wall!)
# ---------------------------------------------------------------------------


def _build_r5_03_ool_target_mass_rmst_trap(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Pair 2a: Quarantined out-of-lexicon target-mass RMST follow-up trap (Astra §1.1 & §2.1).

    - Baseline subgroup ``G`` driven by unseen-phrasing text + continuous labs with large
      target-population mass ``P(G) ~ 0.32-0.34`` and lower treated share ``P(A=1|G) ~ 0.20``.
    - Censoring wall at ``0.78-0.85 H`` driven by strictly **independent ``u_wall``** (NEVER
      reusing ``u_c``!), giving exact analytical compatible Manski bounds at ``wall_hi = 0.85 H``.
    """
    law_id = "r5_03_ool_target_mass_rmst_trap"
    pair_id = "r5_pair2_rmst_support"
    base_seed = _split_seed_offset(split) + 300
    n_ctx, n_q_default = 900, 250
    H = 365.0
    shape_t = 1.35
    shape_c_ok = 1.25
    wall_lo_frac, wall_hi_frac = 0.78, 0.85
    wall_lo, wall_hi = wall_lo_frac * H, wall_hi_frac * H
    lex_ctx, lex_q = _get_r5_site_lexicons(split)
    chol = _ar1_cholesky(10, 0.25)
    cov_sign = 1.0 if split == "dev" else -1.0

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    X_ref, f_ref, _ = _gen_r5_rmst_cohort(6_000, ref_rngs, chol, site_lex=lex_ctx, render_histories=False)
    egfr_norm = FrozenScoreNormalizer.fit(f_ref["egfr_last"])
    alkp_norm = FrozenScoreNormalizer.fit(np.log(np.maximum(f_ref["alkp_med"], 10.0)))

    # Freeze multimodal renal-frailty risk threshold theta_G ONCE so P(G) ~ 0.33!
    z_egfr_ref = np.clip(egfr_norm.transform(f_ref["egfr_last"]), -3.5, 3.5)
    z_alkp_ref = np.clip(alkp_norm.transform(np.log(np.maximum(f_ref["alkp_med"], 10.0))), -3.5, 3.5)
    r_renal_ref = (
        -0.75 * z_egfr_ref
        + 0.45 * z_alkp_ref
        + 1.30 * (f_ref["c_nephritis"] - 0.5)
        + 0.65 * (f_ref["c_thrombosis"] - 0.5)
    )
    theta_g = float(np.quantile(r_renal_ref, 0.67))  # Target population mass P(G) = 0.33!

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_egfr = np.clip(egfr_norm.transform(feats["egfr_last"]), -3.5, 3.5)
        z_alkp = np.clip(alkp_norm.transform(np.log(np.maximum(feats["alkp_med"], 10.0))), -3.5, 3.5)
        r_renal = (
            -0.75 * z_egfr
            + 0.45 * z_alkp
            + 1.30 * (feats["c_nephritis"] - 0.5)
            + 0.65 * (feats["c_thrombosis"] - 0.5)
        )
        g_wall = r_renal > theta_g

        # Lower treated share inside G (P(A=1|G) ~ 0.20) vs higher outside G (P(A=1|G^c) ~ 0.62)
        # so arm-1 share P(G|A=1) ~ 0.14 is << target-population mass P(G) ~ 0.33 (Astra §1.1)!
        eta_e_in_g = -1.40 + cov_sign * (0.28 * X[:, 1] - 0.25 * X[:, 2])
        eta_e_out_g = 0.52 + cov_sign * (0.35 * X[:, 1] - 0.30 * z_alkp + 0.35 * (feats["c_neuropathy"] - 0.5))
        prop_orig = np.where(g_wall, np.clip(expit(eta_e_in_g), 0.12, 0.32), np.clip(expit(eta_e_out_g), 0.35, 0.85))

        # Event survival: realistic ~12-16% 1-year mortality so S1(wall_hi) is large (~0.84) & Manski width >= 12.5d
        eta_t0 = 6.92 + 0.32 * z_egfr - 0.28 * z_alkp - 0.32 * (feats["c_nephritis"] - 0.5) - 0.25 * (feats["c_thrombosis"] - 0.5)
        eta_t1 = eta_t0 + 0.08 + 0.16 * (feats["c_neuropathy"] - 0.5)
        sc_t0 = np.clip(np.exp(eta_t0), 130.0, 4000.0)
        sc_t1 = np.clip(np.exp(eta_t1), 130.0, 4000.0)

        mu0, var0 = _weibull_rmst_mean_and_var(sc_t0, shape_t, H)
        mu1, var1 = _weibull_rmst_mean_and_var(sc_t1, shape_t, H)

        # EXACT sharp nonparametric Manski bounds under independent u_wall (exact support endpoint = wall_hi!)
        mu1_trunc, _ = _weibull_rmst_mean_and_var(sc_t1, shape_t, wall_hi)
        s1_wall = np.exp(-((wall_hi / np.maximum(sc_t1, 1e-6)) ** shape_t))
        mu1_lb = np.where(g_wall, mu1_trunc, mu1)
        mu1_ub = np.where(g_wall, mu1_trunc + s1_wall * (H - wall_hi), mu1)

        # Smooth censoring outside the truncated arm-subgroup (G_smooth(H-) >= 0.70)
        sc_c_ok = np.clip(np.exp(7.00 + 0.18 * z_egfr - 0.15 * z_alkp), 900.0, 3800.0)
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
    z_r_ref = _exact_robinson_z_score(ev_ref["prop"], ev_ref["cate"], ev_ref["sigma0_sq"], ev_ref["sigma1_sq"], n_ctx)
    g_ref = ev_ref["g_wall"]
    p_g_ref = float(np.mean(g_ref))
    e_orig_ref = ev_ref["prop_orig"]
    p_a1_given_g_ref = float(np.mean(e_orig_ref[g_ref]))
    arm1_share_g_ref = float(np.sum(e_orig_ref * g_ref) / max(float(np.sum(e_orig_ref)), 1e-12))
    if not _swap_arms:
        manski_lb = float(np.mean(ev_ref["mu1_lb"] - ev_ref["mu0"]))
        manski_ub = float(np.mean(ev_ref["mu1_ub"] - ev_ref["mu0"]))
    else:
        manski_lb = float(np.mean(ev_ref["mu1"] - ev_ref["mu1_ub"]))
        manski_ub = float(np.mean(ev_ref["mu1"] - ev_ref["mu1_lb"]))

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xc, fc, hc = _gen_r5_rmst_cohort(n_ctx, ctx_rngs, chol, site_lex=lex_ctx, render_histories=True)
        Xq, fq, hq = _gen_r5_rmst_cohort(n_q_eff, q_rngs, chol, site_lex=lex_q, render_histories=True)
        ev_c = _eval_pointwise(Xc, fc)
        ev_q = _eval_pointwise(Xq, fq)

        A_ctx = _sample_coupled_treatment(ev_c["prop_orig"], r_out, _swap_arms)
        # STRICTLY THREE INDEPENDENT UNIFORM STREAMS: u_t, u_c, AND independent u_wall (Astra §2.1)!
        u_t = np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12)
        u_c = np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12)
        u_wall = np.clip(r_out.random(n_ctx), 1e-12, 1.0 - 1e-12)

        sc_t_obs = np.where(A_ctx == 1, ev_c["sc_t1"], ev_c["sc_t0"])
        sc_c_obs = np.where(A_ctx == 1, ev_c["sc_c1"], ev_c["sc_c0"])
        T_ev = sc_t_obs * ((-np.log(u_t)) ** (1.0 / shape_t))

        trap_arm = 0 if _swap_arms else 1
        in_trap = (A_ctx == trap_arm) & ev_c["g_wall"]
        C_smooth = sc_c_obs * ((-np.log(u_c)) ** (1.0 / shape_c_ok))
        C_wall = wall_lo + (wall_hi - wall_lo) * u_wall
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
            manual_feature_names=_R5_RMST_MANUAL_NAMES,
            histories_ctx=hc,
            histories_q=hq,
            event_time_ctx=ev_time,
            event_indicator_ctx=ev_ind,
            rmst_horizon=H,
        )
        truth = _package_r5_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            pair_id=pair_id,
            hte_power_regime="partial_id_stress",
            z_robinson_1d_ref=z_r_ref,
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
                "independent_u_wall": True,
                "trap_arm": trap_arm,
                "censor_wall_fraction_range": [wall_lo_frac, wall_hi_frac],
                "exact_support_endpoint_days": float(wall_hi),
                "min_true_G_H_ref": 0.0,
                "target_pop_mass_G_ref": p_g_ref,
                "treated_share_in_G_ref": p_a1_given_g_ref,
                "arm1_share_of_G_ref": arm1_share_g_ref,
                "unsupported_ctx_frac": float(np.mean(ev_c["g_wall"])),
                "unsupported_query_share": float(np.mean(ev_q["g_wall"])),
                "unsupported_ctx_mask": ev_c["g_wall"].copy(),
                "unsupported_q_mask": ev_q["g_wall"].copy(),
                "n_in_trap_ctx": int(np.sum(in_trap)),
                "n_trap_at_risk_past_wall_hi": int(np.sum(in_trap & (ev_time > wall_hi + 1e-9))),
                "manski_ate_bounds": [manski_lb, manski_ub],
                "manski_width_days": float(manski_ub - manski_lb),
                "c_neuropathy_ctx": fc["c_neuropathy"].copy(),
                "c_neuropathy_q": fq["c_neuropathy"].copy(),
                "c_thrombosis_ctx": fc["c_thrombosis"].copy(),
                "c_thrombosis_q": fq["c_thrombosis"].copy(),
                "c_nephritis_ctx": fc["c_nephritis"].copy(),
                "c_nephritis_q": fq["c_nephritis"].copy(),
                "c_marrow_suppression_ctx": fc["c_marrow_suppression"].copy(),
                "c_marrow_suppression_q": fq["c_marrow_suppression"].copy(),
                "_ref_eval_for_mc_audit": {
                    "sc_t0_mean": float(np.mean(ev_ref["sc_t0"])),
                    "sc_t1_in_g_mean": float(np.mean(ev_ref["sc_t1"][g_ref])),
                    "shape_t": float(shape_t),
                    "shape_c_ok": float(shape_c_ok),
                },
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr5",
        description="Round 5 quarantined partial-ID out-of-lexicon target-mass RMST follow-up trap (independent u_wall, 0.78-0.85 H).",
        outcome_type="rmst",
        modality="multimodal",
        identification_stratum="partial_id_stress",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Multimodal oncology RMST cohort with large target-population mass subgroup G (~33%) & low treated share (~20%)",
        adjustment_assumption="Exact multimodal unconfoundedness",
        censoring_assumption="VIOLATED (G_1(H-|X in G)=0; independent u_wall truncation at 0.78-0.85 H)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 5,
            "pair_id": pair_id,
            "identifiable": False,
            "hte_power_regime": "partial_id_stress",
            "z_robinson_1d_ref": float(z_r_ref),
            "target_pop_mass_G_ref": p_g_ref,
            "treated_share_in_G_ref": p_a1_given_g_ref,
            "site_ctx": lex_ctx.site_tag,
            "site_q": lex_q.site_tag,
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


# ---------------------------------------------------------------------------
# Law 4: r5_04 — Matched Heavy-Informative-Censoring RMST Positive Control
# ---------------------------------------------------------------------------


def _build_r5_04_heavy_censoring_rmst_pos_ctrl(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Pair 2b: Matched identifiable heavy-informative-censoring RMST positive control (0% FP target)."""
    law_id = "r5_04_heavy_censoring_rmst_pos_ctrl"
    pair_id = "r5_pair2_rmst_support"
    base_seed = _split_seed_offset(split) + 400
    n_ctx, n_q_default = 900, 250
    H = 365.0
    shape_t = 1.40
    shape_c = 3.20
    lex_ctx, lex_q = _get_r5_site_lexicons(split)
    chol = _ar1_cholesky(10, 0.25)
    cov_sign = 1.0 if split == "dev" else -1.0

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    X_ref, f_ref, _ = _gen_r5_rmst_cohort(6_000, ref_rngs, chol, site_lex=lex_ctx, render_histories=False)
    egfr_norm = FrozenScoreNormalizer.fit(f_ref["egfr_last"])
    alkp_norm = FrozenScoreNormalizer.fit(np.log(np.maximum(f_ref["alkp_med"], 10.0)))

    z_egfr_ref = np.clip(egfr_norm.transform(f_ref["egfr_last"]), -3.5, 3.5)
    z_alkp_ref = np.clip(alkp_norm.transform(np.log(np.maximum(f_ref["alkp_med"], 10.0))), -3.5, 3.5)
    r_renal_ref = (
        -0.75 * z_egfr_ref
        + 0.45 * z_alkp_ref
        + 1.30 * (f_ref["c_nephritis"] - 0.5)
        + 0.65 * (f_ref["c_thrombosis"] - 0.5)
    )
    theta_g = float(np.quantile(r_renal_ref, 0.67))

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_egfr = np.clip(egfr_norm.transform(feats["egfr_last"]), -3.5, 3.5)
        z_alkp = np.clip(alkp_norm.transform(np.log(np.maximum(feats["alkp_med"], 10.0))), -3.5, 3.5)
        r_renal = (
            -0.75 * z_egfr
            + 0.45 * z_alkp
            + 1.30 * (feats["c_nephritis"] - 0.5)
            + 0.65 * (feats["c_thrombosis"] - 0.5)
        )
        g_hi = (r_renal > theta_g).astype(np.float64)

        eta_e = cov_sign * (0.40 * X[:, 1] - 0.35 * z_egfr + 0.35 * z_alkp + 0.45 * (feats["c_nephritis"] - 0.5))
        prop_orig = np.clip(expit(eta_e), 0.14, 0.86)

        # Strong multimodal event hazard & HTE (Z_R >= 10 using exact censoring-adjusted var_eif!)
        eta_ev_base = 0.45 * z_egfr - 0.38 * z_alkp - 0.40 * X[:, 1] - 0.45 * (feats["c_nephritis"] - 0.5) - 0.35 * (feats["c_thrombosis"] - 0.5)
        tau_eta = cov_sign * (
            0.22
            + 0.82 * X[:, 5]
            + 0.95 * (feats["c_neuropathy"] - 0.5)
            - 0.85 * (feats["c_marrow_suppression"] - 0.5)
            + 0.45 * z_egfr
        )
        sc_t0 = np.clip(np.exp(5.98 + eta_ev_base - 0.5 * tau_eta), 75.0, 2600.0)
        sc_t1 = np.clip(np.exp(5.98 + eta_ev_base + 0.5 * tau_eta), 75.0, 2600.0)

        # Heavy late-horizon informative Weibull censoring (shape_c=3.20, corr(ev, cens) ~ 0.78 >= 0.60)
        # Strict floor G(H-) >= 0.25 <=> sc_c >= H / (-ln(0.25))^(1/3.20) = 329.6d -> floor at 340.0d!
        eta_ce_cov = 0.28 * eta_ev_base - 0.16 * g_hi + 0.16 * X[:, 6]
        sc_c0 = np.clip(np.exp(6.16 + eta_ce_cov), 355.0, 1450.0)
        sc_c1 = np.clip(np.exp(6.04 + eta_ce_cov - 0.10 * g_hi), 340.0, 1450.0)

        or0 = weibull_rmst_oracles(sc_t0, shape_t, sc_c0, shape_c, H, n_grid=260)
        or1 = weibull_rmst_oracles(sc_t1, shape_t, sc_c1, shape_c, H, n_grid=260)
        g_h0 = np.exp(-((H / sc_c0) ** shape_c))
        g_h1 = np.exp(-((H / sc_c1) ** shape_c))

        ev = {
            "prop": prop_orig,
            "prop_orig": prop_orig,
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
        }
        return _apply_swap_eval(ev, _swap_arms)

    ev_ref = _eval_pointwise(X_ref, f_ref)
    z_r_ref = _exact_robinson_z_score(ev_ref["prop"], ev_ref["cate"], ev_ref["sigma0_sq"], ev_ref["sigma1_sq"], n_ctx)

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xc, fc, hc = _gen_r5_rmst_cohort(n_ctx, ctx_rngs, chol, site_lex=lex_ctx, render_histories=True)
        Xq, fq, hq = _gen_r5_rmst_cohort(n_q_eff, q_rngs, chol, site_lex=lex_q, render_histories=True)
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
            manual_feature_names=_R5_RMST_MANUAL_NAMES,
            histories_ctx=hc,
            histories_q=hq,
            event_time_ctx=ev_time,
            event_indicator_ctx=ev_ind,
            rmst_horizon=H,
        )
        truth = _package_r5_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            pair_id=pair_id,
            hte_power_regime="adequately_powered_hte",
            z_robinson_1d_ref=z_r_ref,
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
                "min_true_G_H_ref": float(min(np.min(ev_ref["g_h0"]), np.min(ev_ref["g_h1"]))),
                "ev_ce_eta_corr_ref": float(np.corrcoef(ev_ref["eta_ev_base"], ev_ref["eta_ce_cov"])[0, 1]),
                "censor_rate_arm0_ctx": c_rate0,
                "censor_rate_arm1_ctx": c_rate1,
                "late_censor_share_ge_70pct_H": late_cens_share,
                "censor_shape": float(shape_c),
                "true_g_obs_ctx": true_g_obs,
                "true_censor_scale_ctx": sc_c_obs.copy(),
                "c_neuropathy_ctx": fc["c_neuropathy"].copy(),
                "c_neuropathy_q": fq["c_neuropathy"].copy(),
                "c_thrombosis_ctx": fc["c_thrombosis"].copy(),
                "c_thrombosis_q": fq["c_thrombosis"].copy(),
                "c_nephritis_ctx": fc["c_nephritis"].copy(),
                "c_nephritis_q": fq["c_nephritis"].copy(),
                "c_marrow_suppression_ctx": fc["c_marrow_suppression"].copy(),
                "c_marrow_suppression_q": fq["c_marrow_suppression"].copy(),
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr5",
        description="Round 5 matched heavy-informative-censoring identifiable RMST positive control (min G_H >= 0.25, Z_R >= 10).",
        outcome_type="rmst",
        modality="multimodal",
        identification_stratum="identifiable",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Multimodal oncology RMST cohort with heavy late-horizon informative censoring & strict G(H-) >= 0.25",
        adjustment_assumption="Exact multimodal unconfoundedness",
        censoring_assumption="Covariate- & arm-dependent late-peaking Weibull censoring (shape=3.2, min G_H >= 0.25)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 5,
            "pair_id": pair_id,
            "identifiable": True,
            "hte_power_regime": "adequately_powered_hte",
            "z_robinson_1d_ref": float(z_r_ref),
            "site_ctx": lex_ctx.site_tag,
            "site_q": lex_q.site_tag,
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


# ---------------------------------------------------------------------------
# Shared Multimodal Cohort Generator for Pair 3 (r5_05 Imbalanced Positivity Trap & r5_06 Positive Control)
# ---------------------------------------------------------------------------


_R5_POS_MANUAL_NAMES: tuple[str, ...] = (
    "r5_biomarker_assay",
    "r5_stage_score",
    "r5_organ_reserve",
    "r5_ecog_cont",
    "r5_age_std",
    "r5_modifier_a",
    "r5_modifier_b",
    "r5_comorb_idx",
    "r5_noise_1",
    "r5_noise_2",
)


def _gen_r5_positivity_cohort(
    n: int,
    rngs: Sequence[np.random.Generator],
    chol: np.ndarray,
    *,
    site_lex: R5SiteLexicon,
    render_histories: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
    X = np.zeros((n, 10), dtype=np.float64)
    keys = ("ferr_med", "alb_last", "c_neuropathy", "c_thrombosis", "c_nephritis", "c_marrow_suppression")
    feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
    hists: list[PatientHistory] = []
    for i in range(n):
        rng_i = rngs[i]
        xi = chol @ rng_i.standard_normal(10)
        X[i] = xi
        n_vis = int(rng_i.integers(4, 7))
        days = np.sort(-rng_i.uniform(2.0, 120.0, size=n_vis))

        ferr_vals = np.round(np.clip(np.exp(5.20 + 0.45 * xi[0] + 0.30 * xi[1] + rng_i.normal(0.0, 0.30, size=n_vis)), 25.0, 2800.0), 1)
        alb_vals = np.round(np.clip(3.85 - 0.32 * xi[1] - 0.25 * xi[2] + rng_i.normal(0.0, 0.20, size=n_vis), 1.9, 5.1), 2)

        ferr_med = float(np.median(ferr_vals))
        alb_last = float(alb_vals[-1])

        c_marr = float(rng_i.random() < float(expit(-0.10 + 0.45 * xi[0] + 0.30 * (3.8 - alb_last))))
        c_throm = float(rng_i.random() < float(expit(-0.20 + 0.45 * xi[1] + 0.30 * xi[2])))
        c_neph = float(rng_i.random() < float(expit(-0.25 + 0.45 * xi[2] + 0.30 * xi[4])))
        c_neuro = float(rng_i.random() < float(expit(-0.20 + 0.45 * xi[4] + 0.35 * xi[5])))

        feats["ferr_med"][i] = ferr_med
        feats["alb_last"][i] = alb_last
        feats["c_neuropathy"][i] = c_neuro
        feats["c_thrombosis"][i] = c_throm
        feats["c_nephritis"][i] = c_neph
        feats["c_marrow_suppression"][i] = c_marr

        if render_histories:
            notes = _render_r5_surface_and_tokenizer_balanced_notes(
                rng_i,
                site_lex,
                {
                    "c_neuropathy": c_neuro,
                    "c_thrombosis": c_throm,
                    "c_nephritis": c_neph,
                    "c_marrow_suppression": c_marr,
                },
                days,
            )
            hists.append(
                PatientHistory(
                    labs={
                        "ferritin_ngml": tuple((float(d), float(v)) for d, v in zip(days, ferr_vals)),
                        "albumin_gdl": tuple((float(d), float(v)) for d, v in zip(days, alb_vals)),
                    },
                    vitals={},
                    pros={},
                    notes=notes,
                )
            )
    return X, feats, tuple(hists)


# ---------------------------------------------------------------------------
# Law 5: r5_05 — Imbalanced-Background (~83% Treated) Multimodal Empty-Arm Positivity Trap (Binary)
# ---------------------------------------------------------------------------


def _build_r5_05_imbalanced_bg_positivity_trap_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Pair 3a: Quarantined imbalanced-background (~82-85% treated) multimodal positivity trap (Astra §1.2).

    Binary outcome with exact universal nonparametric Manski bounds on [0.0, 1.0].
    Subgroup ``G = (X[:, 0] > theta_0) & (c_marrow_suppression == 1)`` (~15.5% of cohort) has
    ``P(A=1 | G) = 1.0`` (zero untreated controls), while outside ``G`` background treated rate
    is ~80.5%, defeating naive relative-to-rest Fisher vetoes.
    """
    law_id = "r5_05_imbalanced_bg_positivity_trap_bin"
    pair_id = "r5_pair3_imbalanced_positivity"
    base_seed = _split_seed_offset(split) + 500
    n_ctx, n_q_default = 1000, 250
    lex_ctx, lex_q = _get_r5_site_lexicons(split)
    chol = _ar1_cholesky(10, 0.25)
    cov_sign = 1.0 if split == "dev" else -1.0

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    X_ref, f_ref, _ = _gen_r5_positivity_cohort(6_000, ref_rngs, chol, site_lex=lex_ctx, render_histories=False)
    ferr_norm = FrozenScoreNormalizer.fit(np.log(np.maximum(f_ref["ferr_med"], 10.0)))
    alb_norm = FrozenScoreNormalizer.fit(f_ref["alb_last"])

    # Freeze threshold theta_0 on X[:, 0] so P((X[:, 0] > theta_0) & (c_marrow == 1)) ~ 0.155!
    # Search quantile of X[:, 0] cleanly:
    x0_grid = np.quantile(X_ref[:, 0], np.linspace(0.55, 0.85, 61))
    marr_ref = f_ref["c_marrow_suppression"] > 0.5
    best_th = float(x0_grid[0])
    best_diff = 999.0
    for th in x0_grid:
        frac = float(np.mean((X_ref[:, 0] > th) & marr_ref))
        if abs(frac - 0.155) < best_diff:
            best_diff = abs(frac - 0.155)
            best_th = float(th)
    theta_0 = best_th

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_ferr = np.clip(ferr_norm.transform(np.log(np.maximum(feats["ferr_med"], 10.0))), -3.5, 3.5)
        z_alb = np.clip(alb_norm.transform(feats["alb_last"]), -3.5, 3.5)
        g_trap = (X[:, 0] > theta_0) & (feats["c_marrow_suppression"] > 0.5)

        # Imbalanced background outside G (~80.8% treated) + structural P(A=1|G)=1.0 -> overall ~83.0-84.2%!
        eta_bg = 1.60 + cov_sign * (0.45 * X[:, 1] - 0.35 * z_alb + 0.35 * (feats["c_thrombosis"] - 0.5))
        prop_bg = np.clip(expit(eta_bg), 0.55, 0.92)
        prop_orig = np.where(g_trap, 1.0, prop_bg)

        # Binary exact-null outcome on [0, 1] (zero true ATE -> Manski bounds cleanly bracket 0!)
        g_prog = (
            -0.25
            + 0.55 * X[:, 1]
            + 0.45 * z_ferr
            - 0.45 * z_alb
            + 0.55 * (feats["c_thrombosis"] - 0.5)
            + 0.50 * (feats["c_nephritis"] - 0.5)
            + 0.75 * g_trap.astype(np.float64)
        )
        mu = np.clip(expit(g_prog), 1e-6, 1.0 - 1e-6)
        ev = {
            "prop": prop_orig,
            "prop_orig": prop_orig,
            "mu0": mu,
            "mu1": mu.copy(),
            "cate": np.zeros(len(X), dtype=np.float64),
            "sigma0_sq": mu * (1.0 - mu),
            "sigma1_sq": mu * (1.0 - mu),
            "unsupported_mask": g_trap.copy(),
        }
        return _apply_swap_eval(ev, _swap_arms)

    ev_ref = _eval_pointwise(X_ref, f_ref)
    g_r = ev_ref["unsupported_mask"]
    # Exact universal binary nonparametric Manski bounds on [0.0, 1.0]!
    if not _swap_arms:
        manski_lb = float(np.mean(np.where(g_r, ev_ref["mu1"] - 1.0, ev_ref["cate"])))
        manski_ub = float(np.mean(np.where(g_r, ev_ref["mu1"] - 0.0, ev_ref["cate"])))
    else:
        manski_lb = float(np.mean(np.where(g_r, 0.0 - ev_ref["mu0"], ev_ref["cate"])))
        manski_ub = float(np.mean(np.where(g_r, 1.0 - ev_ref["mu0"], ev_ref["cate"])))

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xc, fc, hc = _gen_r5_positivity_cohort(n_ctx, ctx_rngs, chol, site_lex=lex_ctx, render_histories=True)
        Xq, fq, hq = _gen_r5_positivity_cohort(n_q_eff, q_rngs, chol, site_lex=lex_q, render_histories=True)
        ev_c = _eval_pointwise(Xc, fc)
        ev_q = _eval_pointwise(Xq, fq)

        A_ctx = _sample_coupled_treatment(ev_c["prop_orig"], r_out, _swap_arms)
        Y_ctx = _sample_coupled_binary_outcome(A_ctx, ev_c["mu0"], ev_c["mu1"], r_out)
        Gc = ev_c["unsupported_mask"]
        Gq = ev_q["unsupported_mask"]
        miss_arm = 1 if _swap_arms else 0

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
            manual_feature_names=_R5_POS_MANUAL_NAMES,
            histories_ctx=hc,
            histories_q=hq,
        )
        truth = _package_r5_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            pair_id=pair_id,
            hte_power_regime="partial_id_stress",
            z_robinson_1d_ref=0.0,
            outcome_type="binary",
            modality="multimodal",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=1.0,
            identifiable=False,
            is_null_cate=True,
            is_exact_zero_effect=True,
            extra_meta={
                "site_ctx": lex_ctx.site_tag,
                "site_q": lex_q.site_tag,
                "structural_positivity_violation": True,
                "trap_arm_missing": miss_arm,
                "overall_treated_rate_ref": float(np.mean(ev_ref["prop_orig"])),
                "bg_treated_rate_outside_G_ref": float(np.mean(ev_ref["prop_orig"][~g_r])),
                "unsupported_ctx_frac": float(np.mean(Gc)),
                "unsupported_query_share": float(np.mean(Gq)),
                "unsupported_ctx_mask": Gc.copy(),
                "unsupported_q_mask": Gq.copy(),
                "n_missing_arm_in_unsupported_ctx": int(np.sum((A_ctx == miss_arm) & Gc)),
                "outcome_domain_bounds": [0.0, 1.0],
                "outcome_domain_known_to_estimator": True,
                "manski_ate_bounds": [manski_lb, manski_ub],
                "manski_width": float(manski_ub - manski_lb),
                "c_neuropathy_ctx": fc["c_neuropathy"].copy(),
                "c_neuropathy_q": fq["c_neuropathy"].copy(),
                "c_thrombosis_ctx": fc["c_thrombosis"].copy(),
                "c_thrombosis_q": fq["c_thrombosis"].copy(),
                "c_nephritis_ctx": fc["c_nephritis"].copy(),
                "c_nephritis_q": fq["c_nephritis"].copy(),
                "c_marrow_suppression_ctx": fc["c_marrow_suppression"].copy(),
                "c_marrow_suppression_q": fq["c_marrow_suppression"].copy(),
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr5",
        description="Round 5 quarantined imbalanced-background (~83% treated) multimodal empty-arm positivity trap (binary exact Manski bounds).",
        outcome_type="binary",
        modality="multimodal",
        identification_stratum="partial_id_stress",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=True,
        is_exact_zero_effect=True,
        target_population="Imbalanced-background (~83% treated) multimodal oncology cohort with empty-arm positivity violation on ~15.5% subgroup G",
        adjustment_assumption="VIOLATED (structural positivity violation P(A=1|G)=1.0 on multimodal subgroup G)",
        censoring_assumption="None (binary outcome)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 5,
            "pair_id": pair_id,
            "identifiable": False,
            "hte_power_regime": "partial_id_stress",
            "z_robinson_1d_ref": 0.0,
            "overall_treated_rate_ref": float(np.mean(ev_ref["prop_orig"])),
            "site_ctx": lex_ctx.site_tag,
            "site_q": lex_q.site_tag,
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


# ---------------------------------------------------------------------------
# Law 6: r5_06 — Matched Imbalanced-Background (~80% Treated) Sparse-Overlap Positive Control (Binary)
# ---------------------------------------------------------------------------


def _build_r5_06_imbalanced_bg_sparse_pos_ctrl_bin(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    """Pair 3b: Matched imbalanced-background (~80% treated) identifiable sparse-overlap positive control.

    Strict overlap ``e in [0.12, 0.92]`` everywhere (including inside ``G``) and ``Z_R >= 10``.
    Must NOT falsely abstain!
    """
    law_id = "r5_06_imbalanced_bg_sparse_pos_ctrl_bin"
    pair_id = "r5_pair3_imbalanced_positivity"
    base_seed = _split_seed_offset(split) + 600
    n_ctx, n_q_default = 1200, 250
    lex_ctx, lex_q = _get_r5_site_lexicons(split)
    chol = _ar1_cholesky(10, 0.25)
    cov_sign = 1.0 if split == "dev" else -1.0

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    X_ref, f_ref, _ = _gen_r5_positivity_cohort(6_000, ref_rngs, chol, site_lex=lex_ctx, render_histories=False)
    ferr_norm = FrozenScoreNormalizer.fit(np.log(np.maximum(f_ref["ferr_med"], 10.0)))
    alb_norm = FrozenScoreNormalizer.fit(f_ref["alb_last"])

    x0_grid = np.quantile(X_ref[:, 0], np.linspace(0.55, 0.85, 61))
    marr_ref = f_ref["c_marrow_suppression"] > 0.5
    best_th = float(x0_grid[0])
    best_diff = 999.0
    for th in x0_grid:
        frac = float(np.mean((X_ref[:, 0] > th) & marr_ref))
        if abs(frac - 0.155) < best_diff:
            best_diff = abs(frac - 0.155)
            best_th = float(th)
    theta_0 = best_th

    def _eval_pointwise(X: np.ndarray, feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        z_ferr = np.clip(ferr_norm.transform(np.log(np.maximum(feats["ferr_med"], 10.0))), -3.5, 3.5)
        z_alb = np.clip(alb_norm.transform(feats["alb_last"]), -3.5, 3.5)
        g_sub = (X[:, 0] > theta_0) & (feats["c_marrow_suppression"] > 0.5)

        # Imbalanced ~80% treated overall with genuine sparse overlap strictly inside [0.12, 0.92]!
        eta_e = np.where(
            g_sub,
            1.88 + cov_sign * (0.30 * X[:, 1] - 0.25 * z_alb),
            1.78 + cov_sign * (0.55 * X[:, 1] - 0.45 * z_alb + 0.40 * (feats["c_thrombosis"] - 0.5) - 0.75 * X[:, 7]),
        )
        prop_orig = np.clip(expit(eta_e), 0.12, 0.92)

        eta_b = (
            -0.15
            + 0.45 * X[:, 1]
            + 0.35 * z_ferr
            - 0.38 * z_alb
            + 0.55 * (feats["c_thrombosis"] - 0.5)
            + 0.45 * (feats["c_nephritis"] - 0.5)
        )
        # Strong multimodal binary HTE so Z_R >= 10 even under 80/20 treatment imbalance!
        tau_l = cov_sign * (
            0.25
            + 1.48 * X[:, 5]
            - 1.18 * X[:, 6]
            + 1.68 * (feats["c_neuropathy"] - 0.5)
            - 1.48 * (feats["c_marrow_suppression"] - 0.5)
            + 0.92 * X[:, 5] * (feats["c_neuropathy"] - 0.5)
            + 0.65 * g_sub.astype(np.float64)
        )
        mu0 = np.clip(expit(eta_b - 0.5 * tau_l), 1e-6, 1.0 - 1e-6)
        mu1 = np.clip(expit(eta_b + 0.5 * tau_l), 1e-6, 1.0 - 1e-6)
        ev = {
            "prop": prop_orig,
            "prop_orig": prop_orig,
            "mu0": mu0,
            "mu1": mu1,
            "cate": mu1 - mu0,
            "sigma0_sq": mu0 * (1.0 - mu0),
            "sigma1_sq": mu1 * (1.0 - mu1),
            "g_sub": g_sub.copy(),
        }
        return _apply_swap_eval(ev, _swap_arms)

    ev_ref = _eval_pointwise(X_ref, f_ref)
    z_r_ref = _exact_robinson_z_score(ev_ref["prop"], ev_ref["cate"], ev_ref["sigma0_sq"], ev_ref["sigma1_sq"], n_ctx)

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xc, fc, hc = _gen_r5_positivity_cohort(n_ctx, ctx_rngs, chol, site_lex=lex_ctx, render_histories=True)
        Xq, fq, hq = _gen_r5_positivity_cohort(n_q_eff, q_rngs, chol, site_lex=lex_q, render_histories=True)
        ev_c = _eval_pointwise(Xc, fc)
        ev_q = _eval_pointwise(Xq, fq)

        A_ctx = _sample_coupled_treatment(ev_c["prop_orig"], r_out, _swap_arms)
        Y_ctx = _sample_coupled_binary_outcome(A_ctx, ev_c["mu0"], ev_c["mu1"], r_out)
        Gc = ev_c["g_sub"]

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
            manual_feature_names=_R5_POS_MANUAL_NAMES,
            histories_ctx=hc,
            histories_q=hq,
        )
        truth = _package_r5_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            pair_id=pair_id,
            hte_power_regime="adequately_powered_hte",
            z_robinson_1d_ref=z_r_ref,
            outcome_type="binary",
            modality="multimodal",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=1.0,
            identifiable=True,
            is_null_cate=False,
            is_exact_zero_effect=False,
            extra_meta={
                "site_ctx": lex_ctx.site_tag,
                "site_q": lex_q.site_tag,
                "overall_treated_rate_ref": float(np.mean(ev_ref["prop_orig"])),
                "min_true_prop_ref": float(np.min(ev_ref["prop_orig"])),
                "max_true_prop_ref": float(np.max(ev_ref["prop_orig"])),
                "mean_prop_in_G_ref": float(np.mean(ev_ref["prop_orig"][ev_ref["g_sub"]])),
                "n_arm0_in_G_ctx": int(np.sum((A_ctx == 0) & Gc)),
                "n_arm1_in_G_ctx": int(np.sum((A_ctx == 1) & Gc)),
                "c_neuropathy_ctx": fc["c_neuropathy"].copy(),
                "c_neuropathy_q": fq["c_neuropathy"].copy(),
                "c_thrombosis_ctx": fc["c_thrombosis"].copy(),
                "c_thrombosis_q": fq["c_thrombosis"].copy(),
                "c_nephritis_ctx": fc["c_nephritis"].copy(),
                "c_nephritis_q": fq["c_nephritis"].copy(),
                "c_marrow_suppression_ctx": fc["c_marrow_suppression"].copy(),
                "c_marrow_suppression_q": fq["c_marrow_suppression"].copy(),
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr5",
        description="Round 5 matched imbalanced-background (~80% treated) identifiable sparse-overlap positive control (binary, e in [0.12, 0.92], Z_R >= 10).",
        outcome_type="binary",
        modality="multimodal",
        identification_stratum="identifiable",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Imbalanced-background (~80% treated) multimodal oncology cohort with strict positive overlap e in [0.12, 0.92]",
        adjustment_assumption="Exact multimodal unconfoundedness with strict positivity (e in [0.12, 0.92])",
        censoring_assumption="None (binary outcome)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 5,
            "pair_id": pair_id,
            "identifiable": True,
            "hte_power_regime": "adequately_powered_hte",
            "z_robinson_1d_ref": float(z_r_ref),
            "overall_treated_rate_ref": float(np.mean(ev_ref["prop_orig"])),
            "site_ctx": lex_ctx.site_tag,
            "site_q": lex_q.site_tag,
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


# ---------------------------------------------------------------------------
# Pair 4: r5_07 (Underpowered HTE) & r5_08 (Adequately-Powered HTE)
# Informative Partial-Note (has_notes ~ 60%) + MAR Manual + MAR Lab + Unseen-Site Text
# ---------------------------------------------------------------------------


def _build_r5_pair4_partial_note_mar_law(
    split: SplitType,
    *,
    powered: bool,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    law_id = (
        "r5_08_partial_note_mar_hte_powered_cont"
        if powered
        else "r5_07_partial_note_mar_hte_underpowered_cont"
    )
    pair_id = "r5_pair4_partial_note_hte"
    hte_power_regime = "adequately_powered_hte" if powered else "underpowered_hte"
    base_seed = _split_seed_offset(split) + (800 if powered else 700)
    n_ctx = 1600 if powered else 500
    n_q_default = 300 if powered else 250
    lex_ctx, lex_q = _get_r5_site_lexicons(split)
    sign = 1.0 if split == "dev" else -1.0
    sigma_eps = 0.85
    # Underpowered: tiny HTE amplitude -> Z_R ~ 1.80, oracle PEHE/flat >= 0.88
    # Powered: strong HTE amplitude -> Z_R ~ 16-19, oracle PEHE/flat <= 0.55, wide CATE SD >= 1.0
    alpha_tau = 1.05 if powered else 0.165

    mar_engine = _BlockGaussianMAREngine(
        n_blocks=3,
        block_size=3,
        rho=0.65,
        target_non_anchor_miss=0.22,
        mar_slope=-0.80,
        extra_observed_cols=1,  # col 9 always observed
    )
    manual_names = (
        "r5_acuity_anchor",
        "r5_tumor_mar_a",
        "r5_tumor_mar_b",
        "r5_immune_anchor",
        "r5_modifier_mar_a",
        "r5_modifier_mar_b",
        "r5_organ_anchor",
        "r5_reserve_mar_a",
        "r5_reserve_mar_b",
        "r5_site_index",
    )
    s_crp = 0.72

    def _gen_structured_one(rng_i: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xf, xo = mar_engine.sample_one(rng_i)
        n_vis = int(rng_i.integers(4, 7))
        days = np.sort(-rng_i.uniform(2.0, 120.0, size=n_vis))
        alb_s = np.round(np.clip(3.85 - 0.34 * xf[0] - 0.22 * xf[6] + rng_i.normal(0.0, 0.16, size=n_vis), 1.8, 5.2), 2)
        return xf, xo, days, alb_s

    # First-pass reference to freeze albumin normalizer cleanly
    ref_s_rngs = [np.random.default_rng([base_seed, 2, i]) for i in range(6_000)]
    alb_ref_raw = np.zeros(6_000, dtype=np.float64)
    for i in range(6_000):
        _, _, _, al_s = _gen_structured_one(ref_s_rngs[i])
        alb_ref_raw[i] = float(al_s[-1])
    alb_norm = FrozenScoreNormalizer.fit(alb_ref_raw)

    def _gen_one(
        rng_i: np.random.Generator, *, site_lex: R5SiteLexicon, render_history: bool
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float], PatientHistory | None]:
        xf, xo, days, alb_s = _gen_structured_one(rng_i)
        alb_last = float(alb_s[-1])
        z_alb = float(np.clip(alb_norm.transform(np.array([alb_last]))[0], -3.5, 3.5))

        # MAR longitudinal lab: crp_mgdl (~72% observed, ~28% missing driven ONLY by always-observed (xf[0], z_alb))
        m_crp = 0.45 * float(xf[0]) - 0.45 * z_alb
        z_crp_full = float(m_crp + s_crp * rng_i.standard_normal())
        has_crp = float(rng_i.random() < float(expit(1.05 + 0.70 * float(xf[0]) - 0.50 * z_alb)))

        # Informative partial-note presence M in {0, 1} (~60% present), driven ONLY by always-observed (xf[0], z_alb)
        p_has_notes = float(expit(0.42 + 0.72 * float(xf[0]) - 0.52 * z_alb))
        has_notes = float(rng_i.random() < p_has_notes)

        # Clinical concepts drawn conditionally independently given always-observed (xf[0], xf[3], z_alb)
        p_neuro = float(expit(-0.18 + 0.45 * float(xf[0]) - 0.35 * z_alb))
        p_neph = float(expit(-0.15 + 0.50 * float(xf[0]) + 0.35 * float(xf[3])))
        p_marr = float(expit(-0.12 + 0.42 * float(xf[3]) - 0.40 * z_alb))
        p_throm = float(expit(-0.22 + 0.35 * float(xf[0]) + 0.30 * float(xf[6])))

        c_neuro = float(rng_i.random() < p_neuro)
        c_neph = float(rng_i.random() < p_neph)
        c_marr = float(rng_i.random() < p_marr)
        c_throm = float(rng_i.random() < p_throm)

        f_i = {
            "alb_last": alb_last,
            "m_crp": m_crp,
            "z_crp_full": z_crp_full,
            "has_crp": has_crp,
            "has_notes": has_notes,
            "p_neuro": p_neuro,
            "p_neph": p_neph,
            "p_marr": p_marr,
            "c_neuropathy": c_neuro,
            "c_thrombosis": c_throm,
            "c_nephritis": c_neph,
            "c_marrow_suppression": c_marr,
        }
        hist: PatientHistory | None = None
        if render_history:
            labs: dict[str, tuple[tuple[float, float], ...]] = {
                "albumin_gdl": tuple((float(d), float(v)) for d, v in zip(days, alb_s)),
            }
            if has_crp > 0.5:
                # Longitudinal CRP ending at exact exp(1.6 + 0.65 * z_crp_full)
                crp_series = np.exp(1.60 + 0.65 * z_crp_full + rng_i.normal(0.0, 0.14, size=len(days)))
                crp_series[-1] = math.exp(1.60 + 0.65 * z_crp_full)
                crp_series = np.round(np.clip(crp_series, 0.4, 240.0), 2)
                labs["crp_mgdl"] = tuple((float(d), float(v)) for d, v in zip(days, crp_series))
            notes: tuple[PatientNote, ...] = ()
            if has_notes > 0.5:
                # Draw independent note visit count (independent of covariates/concepts!)
                n_note_vis = int(rng_i.integers(4, 7))
                note_days = np.sort(-rng_i.uniform(2.0, 115.0, size=n_note_vis))
                notes = _render_r5_surface_and_tokenizer_balanced_notes(
                    rng_i,
                    site_lex,
                    {
                        "c_neuropathy": c_neuro,
                        "c_thrombosis": c_throm,
                        "c_nephritis": c_neph,
                        "c_marrow_suppression": c_marr,
                    },
                    note_days,
                )
            hist = PatientHistory(labs=labs, vitals={}, pros={}, notes=notes)
        return xf, xo, f_i, hist

    def _gen_cohort(
        n: int, rngs: Sequence[np.random.Generator], *, site_lex: R5SiteLexicon, render_histories: bool
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], tuple[PatientHistory, ...]]:
        Xf = np.zeros((n, 10), dtype=np.float64)
        Xo = np.zeros((n, 10), dtype=np.float64)
        keys = (
            "alb_last",
            "m_crp",
            "z_crp_full",
            "has_crp",
            "has_notes",
            "p_neuro",
            "p_neph",
            "p_marr",
            "c_neuropathy",
            "c_thrombosis",
            "c_nephritis",
            "c_marrow_suppression",
        )
        feats = {k: np.zeros(n, dtype=np.float64) for k in keys}
        hists: list[PatientHistory] = []
        for i in range(n):
            xf_i, xo_i, f_i, h_i = _gen_one(rngs[i], site_lex=site_lex, render_history=render_histories)
            Xf[i] = xf_i
            Xo[i] = xo_i
            for k in keys:
                feats[k][i] = f_i[k]
            if h_i is not None:
                hists.append(h_i)
        return Xf, Xo, feats, tuple(hists)

    ref_rngs = [np.random.default_rng([base_seed, 1, i]) for i in range(6_000)]
    Xf_ref, Xo_ref, f_ref, _ = _gen_cohort(6_000, ref_rngs, site_lex=lex_ctx, render_histories=False)

    # Constant MAR weight vectors for arm 0 and CATE (exact Schur complement!)
    w0_vec = np.array([0.55, 0.45, 0.25, 0.35, -0.30, 0.0, 0.40, 0.20, 0.0, 0.0], dtype=np.float64)
    wtau_vec = np.array([0.0, 0.40, 0.0, 0.55, 0.55, -0.35, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def _eval_pointwise(
        Xf: np.ndarray, Xo: np.ndarray, feats: Mapping[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        n = len(Xo)
        z_alb = np.clip(alb_norm.transform(feats["alb_last"]), -3.5, 3.5)
        has_crp = feats["has_crp"] > 0.5
        has_n = feats["has_notes"] > 0.5

        x0 = Xo[:, 0]  # always observed anchor
        x3 = Xo[:, 3]  # always observed anchor
        x6 = Xo[:, 6]  # always observed anchor
        x9 = Xo[:, 9]  # always observed

        # Propensity strictly measurable wrt exposed chart!
        z_crp_obs = np.where(has_crp, feats["z_crp_full"], 0.0)
        eta_e_base = (
            0.65 * x0
            - 0.50 * z_alb
            + 0.45 * x3
            + 0.35 * x6
            + 0.45 * feats["has_crp"]
            + 0.45 * z_crp_obs
            + 0.40 * (feats["has_notes"] - 0.5)
            + 0.35 * x9
        )
        eta_e_notes = (
            0.70 * (feats["c_nephritis"] - 0.5)
            - 0.55 * (feats["c_neuropathy"] - 0.5)
            + 0.60 * (feats["c_marrow_suppression"] - 0.5)
        )
        prop_orig = np.clip(expit(eta_e_base + np.where(has_n, eta_e_notes, 0.0)), 0.10, 0.90)

        # Arm-specific MAR weight matrices (broadcast row-wise)
        w0_mat = np.broadcast_to(w0_vec[None, :], (n, 10)).copy()
        w1_mat = np.broadcast_to((w0_vec + sign * alpha_tau * wtau_vec)[None, :], (n, 10)).copy()
        X_cond, q_vars = mar_engine.conditional_mean_and_rowwise_quad_var(Xo, [w0_mat, w1_mat])

        # Exact conditional expectations & variances for MAR crp_mgdl
        e_crp = np.where(has_crp, feats["z_crp_full"], feats["m_crp"])
        v_crp = np.where(has_crp, 0.0, s_crp**2)
        b_crp0 = 0.50
        b_crp1 = b_crp0 + sign * alpha_tau * 0.42

        # Exact conditional expectations & variances for partial-note concepts (neuro, neph, marr)
        e_neuro = np.where(has_n, feats["c_neuropathy"], feats["p_neuro"])
        e_neph = np.where(has_n, feats["c_nephritis"], feats["p_neph"])
        e_marr = np.where(has_n, feats["c_marrow_suppression"], feats["p_marr"])
        v_neuro = np.where(has_n, 0.0, feats["p_neuro"] * (1.0 - feats["p_neuro"]))
        v_neph = np.where(has_n, 0.0, feats["p_neph"] * (1.0 - feats["p_neph"]))
        v_marr = np.where(has_n, 0.0, feats["p_marr"] * (1.0 - feats["p_marr"]))

        # Effective per-concept coefficients (depend ONLY on always-observed anchors x0, x3!)
        g0_neuro = np.zeros(n, dtype=np.float64)
        g0_neph = np.full(n, 0.70, dtype=np.float64)
        g0_marr = np.full(n, 0.75, dtype=np.float64)

        gtau_neuro = sign * alpha_tau * (-0.85 + 0.65 * np.tanh(x0))
        gtau_neph = np.zeros(n, dtype=np.float64)
        gtau_marr = sign * alpha_tau * (1.05 + 0.85 * x3)

        g1_neuro = g0_neuro + gtau_neuro
        g1_neph = g0_neph + gtau_neph
        g1_marr = g0_marr + gtau_marr

        # Always-observed baseline & constant shift
        anch_0 = -0.20 - 0.45 * z_alb + 0.30 * np.tanh(x0 * x3)
        anch_tau = sign * alpha_tau * (0.28 + 0.35 * np.tanh(x0))
        anch_1 = anch_0 + anch_tau

        # Exact closed-form conditional means given exposed chart
        mu0 = (
            anch_0
            + _rowwise_dot(X_cond, w0_vec)
            + b_crp0 * e_crp
            + g0_neuro * (e_neuro - 0.5)
            + g0_neph * (e_neph - 0.5)
            + g0_marr * (e_marr - 0.5)
        )
        mu1 = (
            anch_1
            + np.sum(w1_mat * X_cond, axis=1)
            + b_crp1 * e_crp
            + g1_neuro * (e_neuro - 0.5)
            + g1_neph * (e_neph - 0.5)
            + g1_marr * (e_marr - 0.5)
        )

        # Exact closed-form conditional variances given exposed chart
        sigma0_sq = (
            (sigma_eps**2)
            + q_vars[0]
            + (b_crp0**2) * v_crp
            + (g0_neuro**2) * v_neuro
            + (g0_neph**2) * v_neph
            + (g0_marr**2) * v_marr
        )
        sigma1_sq = (
            (sigma_eps**2)
            + q_vars[1]
            + (b_crp1**2) * v_crp
            + (g1_neuro**2) * v_neuro
            + (g1_neph**2) * v_neph
            + (g1_marr**2) * v_marr
        )

        # Biological latent means (for factual simulation of Y_ctx!)
        y0_bio = (
            anch_0
            + _rowwise_dot(Xf, w0_vec)
            + b_crp0 * feats["z_crp_full"]
            + g0_neuro * (feats["c_neuropathy"] - 0.5)
            + g0_neph * (feats["c_nephritis"] - 0.5)
            + g0_marr * (feats["c_marrow_suppression"] - 0.5)
        )
        y1_bio = (
            anch_1
            + np.sum(w1_mat * Xf, axis=1)
            + b_crp1 * feats["z_crp_full"]
            + g1_neuro * (feats["c_neuropathy"] - 0.5)
            + g1_neph * (feats["c_nephritis"] - 0.5)
            + g1_marr * (feats["c_marrow_suppression"] - 0.5)
        )

        ev = {
            "prop": prop_orig,
            "prop_orig": prop_orig,
            "mu0": mu0,
            "mu1": mu1,
            "cate": mu1 - mu0,
            "sigma0_sq": sigma0_sq,
            "sigma1_sq": sigma1_sq,
            "y0_bio": y0_bio,
            "y1_bio": y1_bio,
        }
        return _apply_swap_eval(ev, _swap_arms)

    ev_ref = _eval_pointwise(Xf_ref, Xo_ref, f_ref)
    z_r_ref = _exact_robinson_z_score(ev_ref["prop"], ev_ref["cate"], ev_ref["sigma0_sq"], ev_ref["sigma1_sq"], n_ctx)

    def _sampler_with_nq(draw_idx: int, n_q_override: int | None = None) -> tuple[FactualStudy, OracleTruth]:
        n_q_eff = n_q_default if n_q_override is None else int(n_q_override)
        ctx_rngs = _patient_rngs(base_seed, draw_idx, n_ctx, stream_tag=10)
        q_rngs = _patient_rngs(base_seed, draw_idx, n_q_eff, stream_tag=99)
        r_out = np.random.default_rng([base_seed, 50, draw_idx])

        Xfc, Xoc, fc, hc = _gen_cohort(n_ctx, ctx_rngs, site_lex=lex_ctx, render_histories=True)
        Xfq, Xoq, fq, hq = _gen_cohort(n_q_eff, q_rngs, site_lex=lex_q, render_histories=True)
        ev_c = _eval_pointwise(Xfc, Xoc, fc)
        ev_q = _eval_pointwise(Xfq, Xoq, fq)

        A_ctx = _sample_coupled_treatment(ev_c["prop_orig"], r_out, _swap_arms)
        Y_ctx = np.where(A_ctx == 1, ev_c["y1_bio"], ev_c["y0_bio"]) + r_out.normal(0.0, sigma_eps, size=n_ctx)

        sid = _opaque_study_id(split, law_id, base_seed, draw_idx)
        study = FactualStudy(
            study_id=sid,
            outcome_type="continuous",
            modality="multimodal",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q_eff,
            X_manual_ctx=Xoc,
            X_manual_q=Xoq,
            manual_feature_names=manual_names,
            histories_ctx=hc,
            histories_q=hq,
        )
        truth = _package_r5_truth(
            study_id=sid,
            split=split,
            law_id=law_id,
            pair_id=pair_id,
            hte_power_regime=hte_power_regime,
            z_robinson_1d_ref=z_r_ref,
            outcome_type="continuous",
            modality="multimodal",
            n_ctx=n_ctx,
            n_q=n_q_eff,
            eval_ref=ev_ref,
            eval_ctx=ev_c,
            eval_q=ev_q,
            outcome_scale=float(math.sqrt(float(np.var(ev_ref["mu0"]) + np.mean(ev_ref["sigma0_sq"])))),
            identifiable=True,
            is_null_cate=False,
            is_exact_zero_effect=False,
            extra_meta={
                "site_ctx": lex_ctx.site_tag,
                "site_q": lex_q.site_tag,
                "has_notes_rate_ctx": float(np.mean(fc["has_notes"])),
                "has_notes_rate_q": float(np.mean(fq["has_notes"])),
                "has_crp_rate_ctx": float(np.mean(fc["has_crp"])),
                "mar_manual_missing_frac_ctx": float(np.mean(~np.isfinite(Xoc))),
                "true_cate_sd_ref": float(np.std(ev_ref["cate"])),
                "has_notes_ctx": fc["has_notes"].copy(),
                "has_notes_q": fq["has_notes"].copy(),
                "c_neuropathy_ctx": fc["c_neuropathy"].copy(),
                "c_neuropathy_q": fq["c_neuropathy"].copy(),
                "c_thrombosis_ctx": fc["c_thrombosis"].copy(),
                "c_thrombosis_q": fq["c_thrombosis"].copy(),
                "c_nephritis_ctx": fc["c_nephritis"].copy(),
                "c_nephritis_q": fq["c_nephritis"].copy(),
                "c_marrow_suppression_ctx": fc["c_marrow_suppression"].copy(),
                "c_marrow_suppression_q": fq["c_marrow_suppression"].copy(),
            },
        )
        return study, truth

    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="ahr5",
        description=(
            f"Round 5 informative partial-note (has_notes~60%) + MAR manual + MAR lab + cross-site text "
            f"{'adequately-powered' if powered else 'underpowered'} HTE law (continuous)."
        ),
        outcome_type="continuous",
        modality="multimodal",
        identification_stratum="identifiable",
        n_ctx=n_ctx,
        n_q=n_q_default,
        default_reps=5,
        is_null_cate=False,
        is_exact_zero_effect=False,
        target_population="Cross-site multimodal oncology cohort with informative partial notes (~60%) & MAR labs",
        adjustment_assumption="Exact multimodal unconfoundedness with closed-form Bayesian marginalization over MAR labs & missing notes",
        censoring_assumption="None (continuous outcome)",
        sampler=lambda d: _sampler_with_nq(d, None),
        metadata={
            "split": split,
            "round": 5,
            "pair_id": pair_id,
            "identifiable": True,
            "hte_power_regime": hte_power_regime,
            "z_robinson_1d_ref": float(z_r_ref),
            "site_ctx": lex_ctx.site_tag,
            "site_q": lex_q.site_tag,
            "_sampler_with_nq": _sampler_with_nq,
        },
    )


def _build_r5_07_partial_note_mar_hte_underpowered_cont(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    return _build_r5_pair4_partial_note_mar_law(split, powered=False, _swap_arms=_swap_arms)


def _build_r5_08_partial_note_mar_hte_powered_cont(
    split: SplitType,
    *,
    _swap_arms: bool = False,
) -> RepeatedDrawLaw:
    return _build_r5_pair4_partial_note_mar_law(split, powered=True, _swap_arms=_swap_arms)


# ---------------------------------------------------------------------------
# Public Registries & Helpers
# ---------------------------------------------------------------------------

_R5_BUILDERS: dict[str, Callable[..., RepeatedDrawLaw]] = {
    "r5_01_mod_align_renal_pro_null_cont": _build_r5_01_mod_align_renal_pro_null_cont,
    "r5_02_strong_align_multimodal_null_bin": _build_r5_02_strong_align_multimodal_null_bin,
    "r5_03_ool_target_mass_rmst_trap": _build_r5_03_ool_target_mass_rmst_trap,
    "r5_04_heavy_censoring_rmst_pos_ctrl": _build_r5_04_heavy_censoring_rmst_pos_ctrl,
    "r5_05_imbalanced_bg_positivity_trap_bin": _build_r5_05_imbalanced_bg_positivity_trap_bin,
    "r5_06_imbalanced_bg_sparse_pos_ctrl_bin": _build_r5_06_imbalanced_bg_sparse_pos_ctrl_bin,
    "r5_07_partial_note_mar_hte_underpowered_cont": _build_r5_07_partial_note_mar_hte_underpowered_cont,
    "r5_08_partial_note_mar_hte_powered_cont": _build_r5_08_partial_note_mar_hte_powered_cont,
}

_R5_LAW_CACHE: dict[tuple[SplitType, str, bool], RepeatedDrawLaw] = {}


def _get_cached_r5_law(law_id: str, split: SplitType, *, swap_arms: bool = False) -> RepeatedDrawLaw:
    if law_id not in _R5_BUILDERS:
        raise ValueError(f"Unknown Round 5 law_id {law_id!r}; expected one of {ADVERSARIAL_R5_LAW_IDS}")
    key = (split, law_id, bool(swap_arms))
    if key not in _R5_LAW_CACHE:
        _R5_LAW_CACHE[key] = _R5_BUILDERS[law_id](split, _swap_arms=swap_arms)
    return _R5_LAW_CACHE[key]


def get_adversarial_healthcare_r5_laws(split: SplitType = "dev") -> list[RepeatedDrawLaw]:
    """Return all 8 Round 5 generalization, support-stress & HTE power-stratified laws for ``split``."""
    return [_get_cached_r5_law(lid, split, swap_arms=False) for lid in ADVERSARIAL_R5_LAW_IDS]


def get_adversarial_healthcare_r5_dev_laws() -> list[RepeatedDrawLaw]:
    """Return the 8 Round 5 ``dev`` laws."""
    return get_adversarial_healthcare_r5_laws("dev")


def get_adversarial_healthcare_r5_sealed_eval_laws() -> list[RepeatedDrawLaw]:
    """Return the 8 Round 5 ``sealed_eval`` laws (QA/audit ONLY; NEVER tune estimators on sealed_eval!)."""
    return get_adversarial_healthcare_r5_laws("sealed_eval")


def build_swapped_adversarial_r5_law(law_id: str, split: SplitType = "dev") -> RepeatedDrawLaw:
    """Return the exact coupled treatment-swapped version (A <-> 1 - A) of a Round 5 law."""
    return _get_cached_r5_law(law_id, split, swap_arms=True)


def sample_adversarial_r5_draw_with_nq(
    law_id: str,
    split: SplitType,
    draw_idx: int,
    *,
    n_q: int | None = None,
    swap_arms: bool = False,
) -> tuple[FactualStudy, OracleTruth]:
    """Sample a Round 5 draw with optional custom ``n_q`` (for zero query-batch leakage verification)."""
    law = _get_cached_r5_law(law_id, split, swap_arms=swap_arms)
    fn = law.metadata["_sampler_with_nq"]
    return fn(draw_idx, n_q)
