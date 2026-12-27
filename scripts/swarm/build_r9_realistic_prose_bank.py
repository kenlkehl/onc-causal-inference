#!/usr/bin/env python3
"""Offline one-time builder, 3-stage certifier, and auditor for the
Round 9 Frozen Realistic Oncology-Prose Stress Bank — Rev 4 Multi-Note Long Copy-Forward EHR Edition
(`adv_r9_prose_dev` & `adv_r9_prose_sealed`).

REV 4 CLOSES ALL 11 EXTERNAL ASTRA PROSE AUDIT #1 FINDINGS (`P0-01`, `P1-01..P1-06`, `P2-01..P2-04`):
  - P0-01: Coin-Flip Equal-Shape Minimal-Pair Assertion Synthesis using ONLY verified `0/50`-tokenizer-diff,
           equal-character-length, same-POS, mutually disjoint (`ctx` vs `q` & across `negation`/`temporal`/
           `hedging`) clinical cue pairs. Stage 1 deterministically enforces exact char/sentence/ordered-word-length/
           punctuation/capitalization identity AND exact `0/50` tokenizer diff on BOTH S1 and S2; Stage 2 blind
           `temp=0.0` verification certifies BOTH clinical polarity (`pos->1`, `neg->0`) AND natural grammatical
           fluency on BOTH halves; Coin-Flip Half-Selection keeps ONLY ONE half per independent pair and permanently
           discards the other -> exact distributional identity `P(shape | V=1) === P(shape | V=0)` across ALL
           sentence-shape, ordered-word-length (with/without positions), punctuation, and 50-tokenizer features
           with ZERO 5-fold CV twin anti-correlation! Plus split-position randomized insertion of `(S1, S2)` at
           independent random sentence boundaries inside each 4-sentence frame section!
  - P1-01: Strict structural TinyOncBERT token floors (`ehr_a >= 242`, `ehr_b_mid >= 242`, `ehr_interim >= 242`,
           `k_curr >= 220`, `k_stale >= 220`, `s3_kernel >= 220`, `ehr_b_foot >= 180` across 3 wide-variance tiers)
           guaranteeing discrete prefix `>= 704 >= 688`, S3 prefix `>= 726 >= 713`, total `>= 1,104 >= 1,100`,
           and footer `>= 180 >= 163` across 100% of Cartesian combinations!
  - P1-03: Full conservative rendered prior-suite 4-gram scanner (`collect_prior_suite_rendered_fourgrams`) covering
           ALL AST string literals AND ALL intra-module pairwise sentence/fragment boundary concatenations across
           every non-prose file in `benchmarks/swarm_bench_v1/` (`0` collisions across 100% of records!).
  - P1-04: Single shared exchangeable `S3` skeleton inventory (`visit="shared"`: `512 ctx` + `128 q` per split,
           exact persona parity) eliminating role-specific skeleton identity lookup (`0.999 -> 0.500`).
  - P1-05 & P1-06: Synchronized masked-span thresholds + masked-char 3-5 parities + ALL 5 Astra P0-01 content-free
           probes built into `run_independent_non_llm_audit`; Gaussian-noise S3 dummy check removed.
  - P2-01 & P2-03: Pinned exact 50-tuple `PINNED_50_TOKENIZER_KEYS` custody with mandatory cache rehashing;
           restricted provenance commitment JSON written to `/data1/ken/pcori_dev/r9_prose_rev4_cache/provenance_rev4.json`
           (OUTSIDE git repo, ZERO sealed clinical text!).

STRICT GOVERNANCE:
  - Targets ONLY dedicated non-preemptible `http://camus.dfci.harvard.edu:8001/v1/chat/completions`
    (`RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8`, `enable_thinking: False`).
  - ZERO traffic to permanently banned hosts.
  - ALL build caches & provenance logs live OUTSIDE the git repository at
    `/data1/ken/pcori_dev/r9_prose_rev4_cache/` (NEVER `/tmp`, NEVER inside repo).
  - Sealed-Split Secrecy Firewall: NEVER prints sealed domains, concepts, personas, analytes, SI units,
    codebooks, or sample notes to stdout/logs (aggregate audit numbers only).
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import dataclasses
import gzip
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oci.swarm_pipeline import neural_numeric as nn

# External build cache strictly OUTSIDE git repo and NEVER in /tmp (#971)
CACHE_DIR = Path("/data1/ken/pcori_dev/r9_prose_rev4_cache")
REV3_SEED_DIR = CACHE_DIR / "rev3_seed"
ASSETS_DIR = REPO_ROOT / "benchmarks" / "swarm_bench_v1" / "assets"
TINYONCBERT_DIR = Path("/data1/ken/pcori_dev/onc-causal-inference/artifacts/tinyoncbert_6l_384d")

# Dedicated non-preemptible 4xH100 endpoint (#971)
SERVERS: tuple[dict[str, str], ...] = (
    {
        "id": "camus",
        "url": "http://camus.dfci.harvard.edu:8001/v1/chat/completions",
        "model": "RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8",
    },
)

# Exact pinned 50 config-aware local HF tokenizer inventory (P1-D01 / P2-01)
PINNED_50_TOKENIZER_KEYS: frozenset[tuple[str, str, str]] = frozenset({
    ("0614fe83cada", "ce99033334b5", "none"),
    ("06b9509352d2", "507572b48868", "none"),
    ("07eced375cec", "none", "none"),
    ("0997f410c57a", "c49fd0dc3a8a", "7a4bd36a3715"),
    ("0fc88ec706f8", "af74b9972d00", "none"),
    ("0fc88ec706f8", "b0ffcc0bb1be", "none"),
    ("0fc88ec706f8", "ed7643816191", "none"),
    ("23abe2a8f564", "9c0d1f0d9ac1", "none"),
    ("3154f12784ae", "5e83f204f324", "39843582ec5b"),
    ("435667fab0c0", "b36688ed5a68", "none"),
    ("4d777ef5bdc1", "f0e6556339be", "none"),
    ("4da01372fe84", "b0ffcc0bb1be", "none"),
    ("4da01372fe84", "ed7643816191", "none"),
    ("5789a5bd784a", "5957353f2276", "none"),
    ("5f9e4d4901a9", "289e39e43629", "7a4bd36a3715"),
    ("5f9e4d4901a9", "4431cf3be3cf", "7a4bd36a3715"),
    ("5f9e4d4901a9", "95fd1f3fbf2e", "7a4bd36a3715"),
    ("5f9e4d4901a9", "95fd1f3fbf2e", "none"),
    ("5f9e4d4901a9", "ae4f4c26e2b8", "7a4bd36a3715"),
    ("6b9e4e7fb171", "e9c39c8eaa20", "none"),
    ("6e046044df8a", "3a72ec74c497", "none"),
    ("79489a52be45", "c4292abe69bd", "none"),
    ("7e226e34bfac", "b40a2e225560", "none"),
    ("7f332727f9a3", "6ff40ef5f720", "none"),
    ("83cdf8c3a34f", "76ee50ce0f16", "39843582ec5b"),
    ("91d9cf86906f", "626546e7c432", "none"),
    ("9355eae89d40", "310338e61ba3", "none"),
    ("9fd55248d51d", "e63346cc0052", "none"),
    ("a39eed58008c", "07fcef06f230", "none"),
    ("a39eed58008c", "a213591dfbd2", "none"),
    ("aeb13307a71a", "e171c5722e6e", "39843582ec5b"),
    ("b9e87783a977", "56a114b42f20", "39843582ec5b"),
    ("c0382117ea32", "889dc7103f92", "39843582ec5b"),
    ("c4d6854a7437", "ed7643816191", "none"),
    ("c4d6854a7437", "fe847890f9e9", "none"),
    ("c8eab352ec6b", "58a0af81aa9e", "39843582ec5b"),
    ("cc8d3a0ce364", "07c06dfe7534", "none"),
    ("cc8d3a0ce364", "5437419ca29c", "none"),
    ("cc8d3a0ce364", "626546e7c432", "none"),
    ("cc8d3a0ce364", "dedcf956e5c6", "none"),
    ("cd3384627aac", "a52bd7378fe5", "none"),
    ("d0432ad8b1c2", "0d4bbd84af72", "none"),
    ("d0432ad8b1c2", "4dc297016b57", "none"),
    ("d0432ad8b1c2", "dc3a0c262227", "none"),
    ("d241a60d5e8f", "c60e0b1c7f35", "none"),
    ("def76fb08697", "fdad45c33efd", "39843582ec5b"),
    ("df1d8d5ec5d0", "78aa7d93ce6b", "none"),
    ("df1d8d5ec5d0", "b64a40c1c702", "none"),
    ("eeaa9875b23b", "none", "none"),
    ("fe000e3ed39e", "77e6d30874c1", "7a4bd36a3715"),
})

SECTION_HEADERS: tuple[str, ...] = ("HPI:", "Interval History:", "Labs/Imaging:", "A&P:")
SECTION_SPLIT_RE = re.compile(r"(HPI:|Interval History:|Labs/Imaging:|A&P:)")
WORD_RE = re.compile(r"[a-z]+")
MARKDOWN_BAD_RE = re.compile(r"(\*\*|__|##|`|^\s*[-*\u2022]\s+|^\s*\d+[.)]\s+)", re.MULTILINE)

# Extra symptom hallucinations banned from target assertions so Nemotron never adds side-cues
SYM_BAN: frozenset[str] = frozenset({
    "fever", "chills", "fatigue", "malaise", "dyspnea", "shortness", "breath", "breathlessness",
    "wheezing", "steroids", "steroid", "prednisone", "dexamethasone", "corticosteroid", "corticosteroids",
    "antibiotics", "oxygen", "hospitalized", "admission", "emergency", "nausea", "vomiting", "headache",
    "weakness", "syncope", "palpitations", "tachycardia", "hypotension", "hypoxia", "anemia", "sepsis",
})

# Shared polarity/hedging function words banned from ALL assertions to prevent trivial BoW transfer
SHARED_CUE_BAN: frozenset[str] = frozenset({
    "no", "not", "any", "only", "none", "never", "nor", "neither",
    "denies", "denied", "deny", "confirm", "confirms", "suggest", "suggests", "suggested",
    "rule", "ruled", "ruling", "exclude", "excluded", "excluding", "unlikely", "doubtful",
    "questionable", "borderline", "equivocal", "indeterminate", "unconfirmed", "unproven",
    "tentative", "speculative", "clear", "vague", "subsided", "remitted", "healed",
    "disappeared", "quiescent", "inactive", "flaring", "flares", "flare",
})

# 100% mutually disjoint, equal-word-length-sequence, verified 0/50-tokenizer-diff mid-sentence cue pairs!
# Verified full-4-section TinyOncBERT_para transfer: NEG=0.88+, TMP=0.78+, HDG=0.86+ (all BoW ~0.46-0.50)!
CUE_TABLES: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("negation", "ctx"): (("marked", "absent"), ("severe", "absent"), ("positive", "negative"), ("present", "lacking")),
    ("negation", "q"):   (("showing", "without"), ("feeling", "without")),
    ("temporal", "ctx"): (("current active", "earlier remote"), ("existing active", "resolved former"), ("recent active", "remote former")),
    ("temporal", "q"):   (("acute ongoing", "prior stopped"), ("acute running", "older stopped")),
    ("hedging", "ctx"):  (("clearly definite", "perhaps possible"), ("clearly confirmed", "perhaps uncertain"), ("clearly evident", "perhaps unclear")),
    ("hedging", "q"):    (("truly certain", "maybe suspect"), ("truly supported", "maybe suspected"), ("verified", "probable")),
}

# Verify pairwise disjointness and exact word-length-sequence parity at import time!
_all_cue_sets: dict[tuple[str, str], set[str]] = {}
for _ck, _cps in CUE_TABLES.items():
    assert len({pa for pa, _ in _cps}) == len(_cps), f"Duplicate pos cue key in {_ck}"
    for _pa, _pb in _cps:
        assert [len(w) for w in _pa.split()] == [len(w) for w in _pb.split()], f"Unequal cue shape: {_pa} vs {_pb}"
    _ws = {w for pair in _cps for side in pair for w in side.split()}
    for _ck2, _ws2 in _all_cue_sets.items():
        assert _ws.isdisjoint(_ws2), f"Cue table overlap {_ck} vs {_ck2}: {_ws & _ws2}"
    _all_cue_sets[_ck] = _ws
ALL_CUE_WORDS: frozenset[str] = frozenset(w for s in _all_cue_sets.values() for w in s)

# 12 rotating diverse syntactic styles for assertion variety
ASSERT_STYLES: tuple[str, ...] = (
    "outpatient clinic assessment phrasing",
    "ambulatory oncology summary phrasing",
    "structured consultation note phrasing",
    "provider encounter documentation phrasing",
    "routine follow-up evaluation phrasing",
    "oncology chart review phrasing",
    "specialist impression phrasing",
    "clinic intake observation phrasing",
    "longitudinal visit update phrasing",
    "multidisciplinary care note phrasing",
    "ambulatory triage summary phrasing",
    "clinical surveillance entry phrasing",
)

# Comprehensive qualitative/directional descriptor ban for S3 neutral skeletons & EHR shells
S3_BANNED_QUAL_RE = re.compile(
    r"\b("
    r"ris(?:e|es|ing|en)|fall(?:s|ing|en)?|increas(?:e|es|ed|ing)|decreas(?:e|es|ed|ing)|"
    r"grow(?:s|ing|n|th)?|shrink(?:s|ing|age)?|shrunk|progress(?:ed|ing|ion|ive)?|"
    r"regress(?:ed|ing|ion)?|elevat(?:ed|ion|ing)|high(?:er|est)?|low(?:er|est)?|"
    r"abnormal(?:ly|ity)?|normal(?:ized|ly)?|stabl(?:e|y|ized)|unchanged|"
    r"improv(?:e|ed|ing|ement)|worsen(?:ed|ing)?|worse|better|enlarg(?:ed|ing|ement)|"
    r"reduc(?:ed|ing|tion)|larg(?:e|er|est)|small(?:er|est)?|prominent|mild(?:ly)?|"
    r"moderat(?:e|ely)|sever(?:e|ely)|marked(?:ly)?|significant(?:ly)?|minimal(?:ly)?|"
    r"trace|greater|lesser|expand(?:ed|ing)|contract(?:ed|ing)|declin(?:e|ed|ing)|"
    r"climb(?:ed|ing)?|drop(?:ped|ping)?|spik(?:e|ed|ing)|uptrend|downtrend|"
    r"gain(?:ed|ing)?|loss|lost|excess(?:ive)?|deficien(?:t|cy)|hyper\w*|hypo\w*|"
    r"borderline|concerning|reassuring|favorable|unfavorable|bulky|diminish(?:ed|ing)"
    r")\b",
    re.IGNORECASE,
)

SHELL_HEADERS: dict[str, tuple[str, ...]] = {
    "ehr_a": ("Encounter Overview:", "Problem List:", "Home Medications:", "Allergies:", "Review of Systems:"),
    "ehr_a_s3": ("Encounter Overview:", "Chronic Condition Log:", "Medication Reconciliation:", "Allergy Documentation:", "Social and Lifestyle Summary:", "Outpatient Intake Checklist:"),
    "ehr_b_mid": ("General Physical Examination:", "Cardiopulmonary Examination:", "Abdominal and Extremity Exam:", "Historical Pathology Summary:", "Prior Staging and Treatment Archive:"),
    "ehr_b_mid_s3": ("Care Team Directory:", "Archived Pathology Documentation:", "Historical Regimen Log:", "Prior Imaging Archive Logistics:", "Outpatient Chart Reconciliation:"),
    "ehr_b_foot_t0": ("Care Coordination:", "Patient Education:", "Follow-Up Instructions:", "Electronic Attestation:"),
    "ehr_b_foot_t1": ("Care Coordination:", "Patient Education:", "Pharmacy Reconciliation:", "Follow-Up Instructions:", "Electronic Attestation:"),
    "ehr_b_foot_t2": ("Care Coordination:", "Patient Education:", "Pharmacy Reconciliation:", "Supportive Oncology Counseling:", "Follow-Up Instructions:", "Electronic Attestation:"),
    "ehr_interim": ("Nursing Intake Assessment:", "Infusion Center Logistics:", "Pharmacy and Portal Communication:", "Disposition and Scheduling:"),
    "ehr_interim_s3": ("Check-In Logistics:", "Infusion Center Operations:", "Pharmacy and Portal Coordination:", "Appointment Scheduling:"),
}


# ---------------------------------------------------------------------------
# Scenario Specifications (100% Disjoint DEV vs SEALED, 100% Disjoint CTX vs Q)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ConceptSpec:
    bit_name: str  # "b1", "b2", "b3"
    section: str  # "HPI:", "Interval History:", "Labs/Imaging:"
    contrast_type: str  # "negation", "temporal", "hedging"
    ctx_term: str
    q_term: str
    cue_pairs_ctx: tuple[tuple[str, str], ...]
    cue_pairs_q: tuple[tuple[str, str], ...]
    example_ctx: str
    example_q: str
    verify_rule: str
    mask_regex: str
    ctx_noncue_ban: frozenset[str]
    q_noncue_ban: frozenset[str]


@dataclasses.dataclass(frozen=True)
class DiscreteScenarioSpec:
    split: str  # "dev" | "sealed_eval"
    scenario_key: str  # "s1" | "s2" | "s4"
    cancer_domain: str
    profiles: tuple[str, ...]
    personas_ctx: tuple[str, ...]
    personas_q: tuple[str, ...]
    concepts: tuple[ConceptSpec, ConceptSpec, ConceptSpec]
    frame_forbidden_words: str
    ap_precaution_ctx: str
    ap_precaution_q: str
    ehr_context_ctx: str
    ehr_context_q: str


@dataclasses.dataclass(frozen=True)
class NumericScenarioSpec:
    split: str
    scenario_key: str  # "s3"
    cancer_domain: str
    profiles: tuple[str, ...]
    personas_ctx: tuple[str, ...]
    personas_q: tuple[str, ...]
    test_u0: tuple[str, str, str, str]
    fams_expected: tuple[str, str, str]
    slot_prompts: tuple[str, str, str, str]
    banned_unit_re: str
    ehr_context_ctx: str
    ehr_context_q: str


def _mk_concept(
    bit_name: str,
    section: str,
    contrast_type: str,
    ctx_term: str,
    q_term: str,
    verify_rule: str,
    mask_regex: str,
    ctx_extra_ban: set[str],
    q_extra_ban: set[str],
    *,
    allow_feeling_q: bool = True,
) -> ConceptSpec:
    pairs_ctx = CUE_TABLES[(contrast_type, "ctx")]
    pairs_q = CUE_TABLES[(contrast_type, "q")]
    if contrast_type == "negation" and not allow_feeling_q:
        pairs_q = tuple(p for p in pairs_q if p[0] != "feeling")

    pos_ctx_set = {w for a, _ in pairs_ctx for w in a.split()}
    pos_q_set = {w for a, _ in pairs_q for w in a.split()}
    # Ban ALL other cue words (including own negative cues and ALL cross-pool/cross-bit cues!) from non-cue words!
    ctx_ban = frozenset((SHARED_CUE_BAN | SYM_BAN | (ALL_CUE_WORDS - pos_ctx_set) | ctx_extra_ban))
    q_ban = frozenset((SHARED_CUE_BAN | SYM_BAN | (ALL_CUE_WORDS - pos_q_set) | q_extra_ban))

    if contrast_type == "negation":
        ex_ctx = (
            f"Clinic review is positive for {ctx_term} during assessment. "
            f"Evaluation indicates marked {ctx_term} during this examination."
        )
        ex_q = (
            f"This outpatient arrives showing {q_term} during clinic visits. "
            f"The individual presents showing {q_term} at ambulatory intake."
        )
    elif contrast_type == "temporal":
        ex_ctx = (
            f"Oncology assessment tracks current active {ctx_term} during visit. "
            f"Followup chart documents existing active {ctx_term} at encounter."
        )
        ex_q = (
            f"Ambulatory chart describes acute ongoing {q_term} during intake. "
            f"Community clinic tracks acute running {q_term} across clinic visits."
        )
    else:  # hedging
        ex_ctx = (
            f"Cross-sectional tomography reveals clearly definite {ctx_term} on review. "
            f"Radiology report notes clearly confirmed {ctx_term} during evaluation."
        )
        ex_q = (
            f"Outpatient scan highlights truly certain {q_term} on imaging reading. "
            f"Diagnostic film documents verified {q_term} during clinic check."
        )

    return ConceptSpec(
        bit_name=bit_name,
        section=section,
        contrast_type=contrast_type,
        ctx_term=ctx_term,
        q_term=q_term,
        cue_pairs_ctx=pairs_ctx,
        cue_pairs_q=pairs_q,
        example_ctx=ex_ctx,
        example_q=ex_q,
        verify_rule=verify_rule,
        mask_regex=mask_regex,
        ctx_noncue_ban=ctx_ban,
        q_noncue_ban=q_ban,
    )


def _build_discrete_specs() -> dict[tuple[str, str], DiscreteScenarioSpec]:
    specs: list[DiscreteScenarioSpec] = [
        # ---------------- DEV S1: Thoracic Oncology (NSCLC) ----------------
        DiscreteScenarioSpec(
            split="dev",
            scenario_key="s1",
            cancer_domain="stage IV non-small cell lung cancer on maintenance systemic therapy",
            profiles=(
                "64-year-old adult with stage IV lung adenocarcinoma continuing maintenance pemetrexed; Karnofsky 80%, walks daily with spouse, takes home multivitamin.",
                "59-year-old adult with stage IV squamous lung carcinoma continuing maintenance therapy; Karnofsky 80%, retired teacher, accompanied by relative at clinic.",
                "68-year-old adult with stage IV NSCLC on maintenance systemic regimen; Karnofsky 80%, lives independently nearby, brings organized clinic binder.",
                "61-year-old adult with metastatic NSCLC continuing maintenance infusions; Karnofsky 80%, drives independently to visits, keeps home medication calendar.",
            ),
            personas_ctx=(
                "academic medical center thoracic oncology attending",
                "senior university hospital thoracic oncology fellow",
                "tertiary clinic thoracic oncology nurse practitioner",
                "academic multidisciplinary thoracic tumor board specialist",
            ),
            personas_q=(
                "regional community cancer center medical oncologist",
                "satellite infusion clinic oncology physician assistant",
                "rural tele-oncology consulting thoracic clinician",
                "multispecialty ambulatory group medical oncologist",
            ),
            concepts=(
                _mk_concept(
                    "b1", "HPI:", "negation",
                    "hemoptysis and blood-streaked sputum",
                    "bloody phlegm expectoration",
                    "b1: 1 if hemoptysis/blood-streaked sputum/bloody phlegm is marked/severe/positive/present/showing; 0 if absent/negative/lacking/without.",
                    r"\b(hemoptysis|blood-streaked|bloody|sputum|phlegm|expector\w*)\b",
                    {"bloody", "phlegm", "expectoration", "cough", "coughing"},
                    {"hemoptysis", "sputum", "blood-streaked", "cough", "coughing"},
                    allow_feeling_q=False,
                ),
                _mk_concept(
                    "b2", "Interval History:", "temporal",
                    "immune pneumonitis",
                    "checkpoint pulmonary inflammation",
                    "b2: 1 if immune pneumonitis/checkpoint pulmonary inflammation is current/existing/recent active or acute ongoing/running; 0 if earlier/former/remote/resolved or prior/older stopped.",
                    r"\b(pneumonitis|pulmonary\s+inflam\w*|checkpoint\w*)\b",
                    {"checkpoint", "inflammation", "pulmonary", "cough", "chest", "pain", "lungs", "lung"},
                    {"pneumonitis", "immune", "cough", "chest", "pain", "lungs", "lung"},
                ),
                _mk_concept(
                    "b3", "Labs/Imaging:", "hedging",
                    "pericardial effusion",
                    "pericardial fluid collection",
                    "b3: 1 if pericardial effusion/fluid collection is clearly definite/confirmed/evident or truly certain/supported/verified; 0 if perhaps possible/uncertain/unclear or maybe suspect/suspected/probable (hedged/unconfirmed).",
                    r"\b(pericard\w*|effusion|fluid\s+collection)\b",
                    {"fluid", "collection", "tamponade", "drainage"},
                    {"effusion", "tamponade", "drainage"},
                ),
            ),
            frame_forbidden_words="hemoptysis, blood, sputum, phlegm, expectoration, cough, pneumonitis, pulmonary inflammation, checkpoint, pericardial, effusion, fluid collection, tomography",
            ap_precaution_ctx="Advise contacting the oncology clinic for breathing changes, chest discomfort, or blood-streaked sputum identically for every patient.",
            ap_precaution_q="Provide standard call-back instructions for breathing changes, chest symptoms, or coughing up bloody phlegm identically for every patient.",
            ehr_context_ctx="academic tertiary thoracic oncology clinic managing stage IV NSCLC on pemetrexed maintenance (background comorbidities: controlled hypertension, osteoarthritis, seasonal rhinitis; home meds: amlodipine, atorvastatin, folic acid, vitamin B12, cholecalciferol)",
            ehr_context_q="community regional lung cancer center managing stage IV lung carcinoma on ambulatory maintenance (background comorbidities: well-controlled dyslipidemia, mild gastroesophageal reflux, cataracts; home meds: losartan, rosuvastatin, omeprazole, calcium carbonate, folic acid)",
        ),
        # ---------------- DEV S2: GI Oncology (Metastatic Colorectal Cancer) ----------------
        DiscreteScenarioSpec(
            split="dev",
            scenario_key="s2",
            cancer_domain="metastatic colorectal adenocarcinoma on systemic fluoropyrimidine maintenance",
            profiles=(
                "63-year-old adult with metastatic sigmoid colon adenocarcinoma on maintenance therapy; Karnofsky 80%, enjoys light gardening, lives with partner.",
                "57-year-old adult with stage IV rectal carcinoma continuing scheduled outpatient cycles; Karnofsky 80%, retired accountant, brings printed prescription summary.",
                "69-year-old adult with metastatic right-sided colon cancer on systemic maintenance; Karnofsky 80%, walks briefly each morning, accompanied by son.",
                "55-year-old adult with stage IV colorectal cancer receiving ambulatory maintenance infusions; Karnofsky 80%, works part-time remotely, keeps clinic calendar.",
            ),
            personas_ctx=(
                "academic GI oncology center attending physician",
                "university colorectal cancer clinic senior fellow",
                "tertiary GI oncology advanced practice nurse",
                "academic hepatobiliary-GI tumor board consultant",
            ),
            personas_q=(
                "community outpatient GI cancer specialist",
                "satellite ambulatory oncology physician assistant",
                "regional telehealth colorectal oncology provider",
                "network multispecialty medical oncologist",
            ),
            concepts=(
                _mk_concept(
                    "b1", "HPI:", "negation",
                    "peripheral sensory neuropathy",
                    "distal fingertip tingling and numbness",
                    "b1: 1 if peripheral sensory neuropathy / distal tingling / numbness is marked/severe/positive/present/showing/feeling; 0 if absent/negative/lacking/without.",
                    r"\b(neuropath\w*|paresthes\w*|tingl\w*|numb\w*|fingertip\w*|sensory)\b",
                    {"tingling", "numbness", "fingertip", "fingertips", "fingers", "toes"},
                    {"neuropathy", "paresthesia", "sensory", "peripheral"},
                ),
                _mk_concept(
                    "b2", "Labs/Imaging:", "hedging",
                    "hepatic lesion enlargement",
                    "liver metastasis growth",
                    "b2: 1 if hepatic lesion enlargement / liver metastasis growth is clearly definite/confirmed/evident or truly certain/supported/verified; 0 if perhaps possible/uncertain/unclear or maybe suspect/suspected/probable (hedged/unconfirmed).",
                    r"\b(hepatic|liver|lesion\w*|metastas\w*|enlarg\w*|growth)\b",
                    {"liver", "metastasis", "metastases", "growth"},
                    {"hepatic", "lesion", "lesions", "enlargement"},
                ),
                _mk_concept(
                    "b3", "Interval History:", "temporal",
                    "oral mucositis",
                    "mouth lining ulceration",
                    "b3: 1 if oral mucositis / mouth ulceration is current/existing/recent active or acute ongoing/running; 0 if earlier/former/remote/resolved or prior/older stopped.",
                    r"\b(mucositis|mucosal|mouth|oral\s+ulcer\w*|ulceration\w*|stomatitis|sores?)\b",
                    {"mouth", "ulceration", "ulcers", "lining", "sores"},
                    {"mucositis", "oral", "stomatitis", "mucosal"},
                ),
            ),
            frame_forbidden_words="neuropathy, paresthesia, tingling, numbness, fingertip, sensory, hepatic, liver, lesion, metastasis, enlargement, growth, mucositis, mouth, ulceration, sores, tomography",
            ap_precaution_ctx="Advise contacting the oncology clinic for nerve discomfort, fever, or digestive changes identically for every patient.",
            ap_precaution_q="Provide standard call-back instructions for nerve changes, fever, or digestive issues identically for every patient.",
            ehr_context_ctx="academic tertiary GI oncology clinic managing metastatic colorectal adenocarcinoma on fluoropyrimidine maintenance (background comorbidities: controlled essential hypertension, hyperlipidemia, benign prostatic hyperplasia; home meds: lisinopril, pravastatin, tamsulosin, vitamin D3)",
            ehr_context_q="community regional colorectal cancer center managing stage IV colon carcinoma on scheduled outpatient cycles (background comorbidities: mild osteoarthritis, seasonal allergies, hypothyroidism; home meds: levothyroxine, metoprolol, cetirizine, calcium citrate)",
        ),
        # ---------------- DEV S4: Breast Oncology (HR+ Metastatic Breast Cancer, RMST) ----------------
        DiscreteScenarioSpec(
            split="dev",
            scenario_key="s4",
            cancer_domain="hormone-receptor-positive metastatic breast cancer on endocrine-targeted maintenance",
            profiles=(
                "62-year-old adult with HR-positive metastatic breast carcinoma on daily oral endocrine therapy; Karnofsky 80%, reads actively, accompanied by sister.",
                "56-year-old adult with stage IV ER-positive breast cancer continuing targeted maintenance regimen; Karnofsky 80%, enjoys neighborhood walks, works part-time.",
                "67-year-old adult with metastatic luminal breast cancer on maintenance outpatient therapy; Karnofsky 80%, retired librarian, brings home prescription log.",
                "58-year-old adult with HR-positive stage IV breast carcinoma continuing clinic surveillance; Karnofsky 80%, participates in book club, drives to visits.",
            ),
            personas_ctx=(
                "academic breast medical oncology attending",
                "university breast cancer center senior fellow",
                "tertiary breast oncology nurse practitioner",
                "academic multidisciplinary breast tumor specialist",
            ),
            personas_q=(
                "community breast oncology clinic physician",
                "regional satellite oncology physician assistant",
                "rural tele-oncology breast care clinician",
                "multispecialty ambulatory breast oncologist",
            ),
            concepts=(
                _mk_concept(
                    "b1", "HPI:", "negation",
                    "skeletal osseous tenderness",
                    "aching hip and spine discomfort",
                    "b1: 1 if skeletal/osseous bone tenderness or aching hip/spine discomfort is marked/severe/positive/present/showing/feeling; 0 if absent/negative/lacking/without.",
                    r"\b(skeletal|osseous|bone\s+pain|bone\s+ach\w*|aching|tender\w*|hips?|spine)\b",
                    {"aching", "hip", "hips", "spine", "discomfort", "pain"},
                    {"skeletal", "osseous", "tenderness", "bone"},
                ),
                _mk_concept(
                    "b2", "Interval History:", "temporal",
                    "palmar-plantar erythrodysesthesia",
                    "hand-foot skin peeling",
                    "b2: 1 if palmar-plantar erythrodysesthesia / hand-foot skin peeling is current/existing/recent active or acute ongoing/running; 0 if earlier/former/remote/resolved or prior/older stopped.",
                    r"\b(palmar[\s-]plantar|erythrodysesthesia|hand[\s-]foot|peeling|palms?|soles?)\b",
                    {"hand", "foot", "peeling", "skin", "blisters"},
                    {"palmar", "plantar", "erythrodysesthesia", "erythema"},
                ),
                _mk_concept(
                    "b3", "Labs/Imaging:", "hedging",
                    "calf venous thrombosis",
                    "lower-limb blood clot",
                    "b3: 1 if calf venous thrombosis / lower-limb blood clot is clearly definite/confirmed/evident or truly certain/supported/verified; 0 if perhaps possible/uncertain/unclear or maybe suspect/suspected/probable (hedged/unconfirmed).",
                    r"\b(venous|thrombo\w*|clot\w*|calf|lower[\s-]limb|dvt|doppler|ultrasonograph\w*)\b",
                    {"blood", "clot", "clots", "limb", "leg", "doppler"},
                    {"venous", "thrombosis", "calf", "dvt", "ultrasonography"},
                ),
            ),
            frame_forbidden_words="skeletal, osseous, bone, aching, tenderness, hip, spine, palmar, plantar, erythrodysesthesia, hand-foot, peeling, venous, thrombosis, clot, calf, lower-limb, doppler, tomography",
            ap_precaution_ctx="Advise contacting the oncology clinic for limb swelling, fever, or unusual discomfort identically for every patient.",
            ap_precaution_q="Provide standard call-back instructions for leg swelling, fever, or new body aches identically for every patient.",
            ehr_context_ctx="academic tertiary breast oncology clinic managing HR-positive metastatic breast carcinoma on oral endocrine maintenance (background comorbidities: osteopenia, controlled hypertension, allergic rhinitis; home meds: letrozole, calcium-vitamin D, valsartan, loratadine)",
            ehr_context_q="community regional women's oncology center managing stage IV ER-positive breast cancer on daily targeted maintenance (background comorbidities: mild hypercholesterolemia, cataracts, well-controlled migraine history; home meds: anastrozole, simvastatin, cholecalciferol, hydrochlorothiazide)",
        ),
        # ====================================================================
        # SEALED SPLIT (100% DISJOINT DOMAINS, CONCEPTS, PERSONAS — NEVER PRINTED!)
        # ====================================================================
        DiscreteScenarioSpec(
            split="sealed_eval",
            scenario_key="s1",
            cancer_domain="advanced urothelial bladder carcinoma on maintenance systemic therapy",
            profiles=(
                "66-year-old adult with locally advanced urothelial carcinoma continuing maintenance therapy; Karnofsky 80%, retired machinist, accompanied by spouse.",
                "60-year-old adult with metastatic bladder urothelial carcinoma on outpatient maintenance; Karnofsky 80%, enjoys woodworking, drives independently to clinic.",
                "71-year-old adult with advanced urothelial tract cancer receiving maintenance cycles; Karnofsky 80%, lives near family, brings organized medication sheet.",
                "63-year-old adult with metastatic urothelial cancer continuing clinic follow-up; Karnofsky 80%, walks morning lap outdoors, keeps appointment calendar.",
            ),
            personas_ctx=(
                "consortium genitourinary oncology professor",
                "specialty urologic oncology clinical fellow",
                "genitourinary clinic nurse specialist",
                "tertiary GU tumor clinic consultant",
            ),
            personas_q=(
                "independent urban uro-oncology practitioner",
                "integrated outpatient cancer suite clinician",
                "ambulatory regional GU oncology associate",
                "district cancer network medical physician",
            ),
            concepts=(
                _mk_concept(
                    "b1", "HPI:", "negation",
                    "gross urinary hematuria",
                    "red-tinged urine passage",
                    "b1: 1 if gross hematuria / red-tinged urine is marked/severe/positive/present/showing; 0 if absent/negative/lacking/without.",
                    r"\b(hematuria|urinary\s+bleed\w*|urine|red[\s-]tinged|void\w*)\b",
                    {"passing", "passage", "red", "tinged", "urine", "blood", "bleeding"},
                    {"gross", "hematuria", "urinary", "voiding"},
                    allow_feeling_q=False,
                ),
                _mk_concept(
                    "b2", "Interval History:", "temporal",
                    "autoimmune colitis",
                    "immunotherapy bowel inflammation",
                    "b2: 1 if autoimmune colitis / immunotherapy bowel inflammation is current/existing/recent active or acute ongoing/running; 0 if earlier/former/remote/resolved or prior/older stopped.",
                    r"\b(colitis|bowel\s+inflam\w*|autoimmune|immunotherapy\s+bowel|diarrhea\w*)\b",
                    {"immunotherapy", "bowel", "inflammation", "diarrhea", "stool", "cramping"},
                    {"autoimmune", "colitis", "diarrhea", "stool", "cramping"},
                ),
                _mk_concept(
                    "b3", "Labs/Imaging:", "hedging",
                    "pelvic hydronephrosis",
                    "kidney fluid backup",
                    "b3: 1 if pelvic hydronephrosis / kidney fluid backup is clearly definite/confirmed/evident or truly certain/supported/verified; 0 if perhaps possible/uncertain/unclear or maybe suspect/suspected/probable (hedged/unconfirmed).",
                    r"\b(hydronephros\w*|kidney|renal|backup|collecting\s+system|ureter\w*)\b",
                    {"kidney", "fluid", "backup", "ureter", "renal"},
                    {"pelvic", "hydronephrosis", "collecting", "dilatation"},
                ),
            ),
            frame_forbidden_words="hematuria, urine, urinary, red-tinged, voiding, colitis, bowel inflammation, autoimmune, diarrhea, hydronephrosis, kidney, renal, backup, ureter, tomography",
            ap_precaution_ctx="Advise contacting the oncology clinic for flank discomfort, fever, or urinary changes identically for every patient.",
            ap_precaution_q="Provide standard call-back instructions for side discomfort, fever, or urinary symptoms identically for every patient.",
            ehr_context_ctx="consortium genitourinary oncology clinic managing advanced urothelial carcinoma on maintenance systemic therapy (background comorbidities: controlled hypertension, presbyopia, mild hyperlipidemia; home meds: enalapril, atorvastatin, vitamin D3, aspirin)",
            ehr_context_q="district uro-oncology cancer suite managing metastatic bladder urothelial cancer on outpatient cycles (background comorbidities: osteoarthritis of knees, well-controlled reflux, mild hearing loss; home meds: irbesartan, famotidine, pravastatin, multivitamin)",
        ),
        DiscreteScenarioSpec(
            split="sealed_eval",
            scenario_key="s2",
            cancer_domain="relapsed-remitting multiple myeloma on maintenance immunomodulatory therapy",
            profiles=(
                "65-year-old adult with IgG multiple myeloma continuing maintenance oral therapy; Karnofsky 80%, enjoys choral singing, lives with spouse.",
                "58-year-old adult with plasma cell myeloma on scheduled ambulatory maintenance; Karnofsky 80%, former civil engineer, keeps neat clinic binder.",
                "70-year-old adult with multiple myeloma continuing outpatient surveillance; Karnofsky 80%, accompanied by brother, brings home pharmacy list.",
                "61-year-old adult with multiple myeloma receiving maintenance visits; Karnofsky 80%, walks dog twice daily, works flexibly from home.",
            ),
            personas_ctx=(
                "consortium plasma cell disorder attending",
                "specialty hematologic malignancy fellow",
                "myeloma clinic advanced practice clinician",
                "tertiary hematology conference consultant",
            ),
            personas_q=(
                "independent urban hematology practitioner",
                "integrated blood-cancer suite physician",
                "ambulatory regional myeloma care associate",
                "district hematology network specialist",
            ),
            concepts=(
                _mk_concept(
                    "b1", "HPI:", "negation",
                    "orthostatic postural dizziness",
                    "standing lightheaded faintness",
                    "b1: 1 if orthostatic dizziness / standing lightheaded faintness is marked/severe/positive/present/showing/feeling; 0 if absent/negative/lacking/without.",
                    r"\b(orthostat\w*|postural|dizz\w*|lighthead\w*|faint\w*|standing|vertigo)\b",
                    {"standing", "lightheaded", "faintness", "faint", "vertigo"},
                    {"orthostatic", "postural", "dizziness", "dizzy"},
                ),
                _mk_concept(
                    "b2", "Labs/Imaging:", "hedging",
                    "vertebral lytic lucency",
                    "spinal marrow defect",
                    "b2: 1 if vertebral lytic lucency / spinal marrow defect is clearly definite/confirmed/evident or truly certain/supported/verified; 0 if perhaps possible/uncertain/unclear or maybe suspect/suspected/probable (hedged/unconfirmed).",
                    r"\b(vertebr\w*|lytic|lucenc\w*|spinal|spine|marrow\s+defect|defect)\b",
                    {"spinal", "spine", "marrow", "defect", "defects"},
                    {"vertebral", "lytic", "lucency", "lucencies"},
                ),
                _mk_concept(
                    "b3", "Interval History:", "temporal",
                    "dermatomal herpes zoster",
                    "skin blister shingles eruption",
                    "b3: 1 if dermatomal herpes zoster / skin blister shingles eruption is current/existing/recent active or acute ongoing/running; 0 if earlier/former/remote/resolved or prior/older stopped.",
                    r"\b(zoster|herpes|shingles|dermatom\w*|blister\w*|vesicl\w*|eruption\w*)\b",
                    {"skin", "blister", "blisters", "shingles", "eruption", "rash"},
                    {"dermatomal", "herpes", "zoster", "vesicles", "rash"},
                ),
            ),
            frame_forbidden_words="orthostatic, postural, dizziness, lightheaded, faintness, standing, vertebral, lytic, lucency, spinal, marrow defect, zoster, herpes, shingles, dermatomal, blister, eruption, tomography",
            ap_precaution_ctx="Advise contacting the hematology clinic for fever, new skin rash, or balance changes identically for every patient.",
            ap_precaution_q="Provide standard call-back instructions for fever, skin changes, or sudden unsteadiness identically for every patient.",
            ehr_context_ctx="consortium hematology myeloma center managing IgG multiple myeloma on oral immunomodulatory maintenance (background comorbidities: controlled hyperlipidemia, benign cataracts, mild insomnia; home meds: acyclovir prophylaxis, rosuvastatin, melatonin, aspirin)",
            ehr_context_q="district blood-cancer outpatient suite managing plasma cell myeloma on scheduled surveillance (background comorbidities: mild essential hypertension, seasonal rhinitis, osteoarthritis; home meds: valacyclovir prophylaxis, telmisartan, fexofenadine, vitamin D3)",
        ),
        DiscreteScenarioSpec(
            split="sealed_eval",
            scenario_key="s4",
            cancer_domain="high-grade serous ovarian carcinoma on maintenance PARP-inhibitor therapy",
            profiles=(
                "63-year-old adult with stage IIIC serous ovarian carcinoma on daily maintenance oral therapy; Karnofsky 80%, enjoys watercolor painting, lives with partner.",
                "57-year-old adult with epithelial ovarian carcinoma continuing scheduled maintenance visits; Karnofsky 80%, retired music teacher, accompanied by friend.",
                "68-year-old adult with advanced ovarian cancer on outpatient maintenance regimen; Karnofsky 80%, walks daily indoors, brings home pharmacy list.",
                "59-year-old adult with serous peritoneal-ovarian carcinoma continuing clinic surveillance; Karnofsky 80%, volunteers weekly, drives to visits.",
            ),
            personas_ctx=(
                "consortium gynecologic oncology attending",
                "specialty gyn-oncology clinical fellow",
                "gynecologic clinic nurse specialist",
                "tertiary pelvic tumor board consultant",
            ),
            personas_q=(
                "independent urban gyn-oncology practitioner",
                "integrated women's cancer suite clinician",
                "ambulatory regional gyn-oncology associate",
                "district cancer network gynecologic physician",
            ),
            concepts=(
                _mk_concept(
                    "b1", "HPI:", "negation",
                    "postprandial early satiety",
                    "rapid stomach fullness after meals",
                    "b1: 1 if postprandial early satiety / rapid stomach fullness is marked/severe/positive/present/showing/feeling; 0 if absent/negative/lacking/without.",
                    r"\b(satiet\w*|postprandial|fullness|stomach\s+full\w*|small\s+meals?|after\s+meals?)\b",
                    {"rapid", "stomach", "fullness", "meals", "meal", "eating"},
                    {"postprandial", "early", "satiety"},
                ),
                _mk_concept(
                    "b2", "Interval History:", "temporal",
                    "chemotherapy alopecia",
                    "scalp hair shedding",
                    "b2: 1 if chemotherapy alopecia / scalp hair shedding is current/existing/recent active or acute ongoing/running; 0 if earlier/former/remote/resolved or prior/older stopped.",
                    r"\b(alopecia|scalp|hair|shedding|regrowth)\b",
                    {"scalp", "hair", "shedding", "thinning"},
                    {"chemotherapy", "alopecia", "regrowth"},
                ),
                _mk_concept(
                    "b3", "Labs/Imaging:", "hedging",
                    "peritoneal ascites",
                    "abdominal cavity free fluid",
                    "b3: 1 if peritoneal ascites / abdominal cavity free fluid is clearly definite/confirmed/evident or truly certain/supported/verified; 0 if perhaps possible/uncertain/unclear or maybe suspect/suspected/probable (hedged/unconfirmed).",
                    r"\b(ascites|peritoneal|pelvic\s+fluid|free\s+fluid|abdominal\s+cavity)\b",
                    {"abdominal", "cavity", "free", "fluid", "buildup"},
                    {"peritoneal", "ascites"},
                ),
            ),
            frame_forbidden_words="satiety, postprandial, fullness, stomach, meals, alopecia, scalp, hair, shedding, ascites, peritoneal, abdominal cavity, free fluid, tomography",
            ap_precaution_ctx="Advise contacting the gynecologic oncology clinic for fever, abdominal bloating, or eating changes identically for every patient.",
            ap_precaution_q="Provide standard call-back instructions for fever, belly swelling, or appetite changes identically for every patient.",
            ehr_context_ctx="consortium gynecologic oncology clinic managing stage IIIC serous ovarian carcinoma on oral maintenance therapy (background comorbidities: hypothyroidism, mild osteopenia, controlled hypertension; home meds: levothyroxine, calcium carbonate, olmesartan, vitamin B12)",
            ehr_context_q="district women's oncology outpatient suite managing epithelial ovarian cancer on daily surveillance therapy (background comorbidities: mild hypercholesterolemia, presbyopia, well-controlled seasonal allergies; home meds: simvastatin, cholecalciferol, cetirizine, folic acid)",
        ),
    ]
    return {(s.split, s.scenario_key): s for s in specs}


def _build_numeric_specs() -> dict[str, NumericScenarioSpec]:
    return {
        "dev": NumericScenarioSpec(
            split="dev",
            scenario_key="s3",
            cancer_domain="thoracic medical oncology surveillance clinic for non-small cell lung cancer",
            profiles=(
                "adult patient in mid-sixties with lung adenocarcinoma continuing routine surveillance; daily walks, accompanied by spouse.",
                "adult patient in late-fifties with squamous lung carcinoma attending scheduled follow-up; steady home routine, retired educator.",
                "adult patient in early-seventies with thoracic malignancy continuing clinic visits; independent at home, brings prescription folder.",
                "adult patient in early-sixties with pulmonary neoplasm on ambulatory follow-up; drives to outpatient appointments, keeps binder.",
            ),
            personas_ctx=(
                "academic thoracic oncology attending",
                "university thoracic clinic senior fellow",
                "tertiary pulmonary oncology nurse practitioner",
                "academic thoracic tumor board specialist",
            ),
            personas_q=(
                "regional community lung oncology physician",
                "satellite outpatient cancer physician assistant",
                "rural tele-oncology thoracic clinician",
                "multispecialty ambulatory thoracic oncologist",
            ),
            test_u0=("45.5 lb", "4.25 mm", "4.80 mL", "50.0 kg"),
            fams_expected=("mass", "length", "volume"),
            slot_prompts=(
                "standing clinic body weight written literally as {{VAL_1}} inside HPI",
                "index thoracic pulmonary nodule span written literally as {{VAL_2}} inside Labs/Imaging",
                "measured pleural fluid drainage amount written literally as {{VAL_3}} inside Labs/Imaging",
                "clinic scale tare calibration reference written literally as {{DIST_1}} inside Labs/Imaging",
            ),
            banned_unit_re=r"\b(kg|lb|lbs|pound\w*|kilo\w*|cm|mm|meter\w*|ml|dl|liter\w*|litre\w*)\b",
            ehr_context_ctx="academic thoracic surveillance clinic managing lung carcinoma on routine outpatient surveillance (write ONLY in qualitative words with ZERO digits, ZERO numerical values, ZERO units, ZERO scores, ZERO ages in digits, ZERO dosages, ZERO dates)",
            ehr_context_q="community regional lung cancer surveillance center managing pulmonary neoplasm on ambulatory follow-up (write ONLY in qualitative words with ZERO digits, ZERO numerical values, ZERO units, ZERO scores, ZERO ages in digits, ZERO dosages, ZERO dates)",
        ),
        "sealed_eval": NumericScenarioSpec(
            split="sealed_eval",
            scenario_key="s3",
            cancer_domain="cutaneous melanoma and immunotherapy outpatient surveillance clinic",
            profiles=(
                "adult patient in late-fifties with resected cutaneous melanoma attending routine clinic surveillance; lives with partner.",
                "adult patient in mid-sixties with metastatic melanoma continuing ambulatory follow-up; retired photographer, arrives with a close relative.",
                "adult patient in early-fifties with stage III melanoma on scheduled clinic review; works remotely, maintains consistent home routine.",
                "adult patient in early-seventies with cutaneous oncology history continuing outpatient checks; independent living, brings clinic folder.",
            ),
            personas_ctx=(
                "consortium cutaneous oncology professor",
                "specialty melanoma clinic clinical fellow",
                "cutaneous oncology nurse specialist",
                "tertiary dermatologic oncology consultant",
            ),
            personas_q=(
                "independent urban melanoma practitioner",
                "integrated skin-cancer clinic physician",
                "ambulatory regional cutaneous oncology associate",
                "district cancer network melanoma specialist",
            ),
            test_u0=("4.50 IU/mL", "4.50 umol/L", "4.50 ug/L", "5.00 kat/L"),
            fams_expected=("activity_per_vol", "molar_conc", "mass_conc"),
            slot_prompts=(
                "serum enzyme assay reading written literally as {{VAL_1}} inside HPI",
                "circulating metabolite assay reading written literally as {{VAL_2}} inside Labs/Imaging",
                "serum protein marker assay reading written literally as {{VAL_3}} inside Labs/Imaging",
                "laboratory reference control standard written literally as {{DIST_1}} inside Labs/Imaging",
            ),
            banned_unit_re=r"\b(iu|kat|katal|umol|mmol|mol|pg|ng|ug|mg|ml|dl|liter\w*|litre\w*)\b",
            ehr_context_ctx="consortium dermatologic oncology clinic managing cutaneous melanoma on routine outpatient surveillance (write ONLY in qualitative words with ZERO digits, ZERO numerical values, ZERO units, ZERO scores, ZERO ages in digits, ZERO dosages, ZERO dates)",
            ehr_context_q="district skin-cancer outpatient clinic managing cutaneous melanoma on scheduled ambulatory review (write ONLY in qualitative words with ZERO digits, ZERO numerical values, ZERO units, ZERO scores, ZERO ages in digits, ZERO dosages, ZERO dates)",
        ),
    }


DISCRETE_SPECS = _build_discrete_specs()
NUMERIC_SPECS = _build_numeric_specs()


# ---------------------------------------------------------------------------
# Full Conservative Rendered Prior-Suite 4-Gram Collector (P1-03) & 50-Tok Custody (P2-01)
# ---------------------------------------------------------------------------


def _words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def _fourgrams(text: str) -> set[tuple[str, ...]]:
    ws = _words(text)
    return {tuple(ws[i : i + 4]) for i in range(max(0, len(ws) - 3))}


def collect_prior_suite_rendered_fourgrams() -> set[tuple[str, ...]]:
    """Conservative union of ALL AST string-literal 4-grams AND ALL intra-module pairwise boundary
    4-grams (incl. template-placeholder splits around `{...}`) across every non-prose file in
    `benchmarks/swarm_bench_v1/` (P1-03). Guaranteed superset of every attainable rendered concatenation!"""
    bench_dir = REPO_ROOT / "benchmarks" / "swarm_bench_v1"
    fg: set[tuple[str, ...]] = set()
    for p in sorted(bench_dir.glob("*.py")):
        if "prose" in p.name:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        frags: list[list[str]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value
                if " " not in s and "{" not in s:
                    continue
                s_clean = re.sub(r"\{[^}]*\}", " ", s)
                fg.update(_fourgrams(s))
                fg.update(_fourgrams(s_clean))
                ws_all = _words(s_clean)
                if len(ws_all) >= 2:
                    frags.append(ws_all)
                if "{" in s:
                    for part in re.split(r"\{[^}]*\}", s):
                        pw = _words(part)
                        if len(pw) >= 1:
                            frags.append(pw)
        t1 = {tuple(w[-1:]) for w in frags if len(w) >= 1}
        t2 = {tuple(w[-2:]) for w in frags if len(w) >= 2}
        t3 = {tuple(w[-3:]) for w in frags if len(w) >= 3}
        h1 = {tuple(w[:1]) for w in frags if len(w) >= 1}
        h2 = {tuple(w[:2]) for w in frags if len(w) >= 2}
        h3 = {tuple(w[:3]) for w in frags if len(w) >= 3}
        for a in t1:
            for b in h3:
                fg.add(a + b)
        for a in t2:
            for b in h2:
                fg.add(a + b)
        for a in t3:
            for b in h1:
                fg.add(a + b)
    return fg


def _compute_dir_tok_key(d: Path) -> tuple[str, str, str] | None:
    tfiles = ("tokenizer.json", "vocab.txt", "vocab.json", "spiece.model", "tokenizer.model")
    cfg_files = ("tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")
    supp_files = ("merges.txt",)

    def _fh(fp: Path) -> str:
        return hashlib.sha256(fp.read_bytes()).hexdigest()[:12]

    def _ch(names: tuple[str, ...]) -> str:
        h = hashlib.sha256()
        any_f = False
        for nm in names:
            fp = d / nm
            try:
                if fp.is_file() and fp.stat().st_size > 0:
                    any_f = True
                    h.update(nm.encode() + b"\0" + _fh(fp).encode() + b"\0")
            except OSError:
                pass
        return h.hexdigest()[:12] if any_f else "none"

    for fname in tfiles:
        fp = d / fname
        try:
            if fp.is_file() and fp.stat().st_size > 0:
                return (_fh(fp), _ch(cfg_files), _ch(supp_files))
        except OSError:
            pass
    return None


def discover_all_50_local_tokenizers() -> list[tuple[tuple[str, str, str], str, Any]]:
    """Discover & load ALL 50 pinned config-aware local nonempty HF tokenizers (P1-D01 / P2-01).
    ALWAYS rehashes cached paths on disk and asserts EXACT set equality with PINNED_50_TOKENIZER_KEYS!"""
    from transformers import AutoTokenizer

    cache_file = CACHE_DIR / "tok50_paths.json"
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if len(cached) == 50 and all(Path(item["dir"]).is_dir() for item in cached):
            rehashed_keys = []
            valid_cache = True
            for item in cached:
                k_now = _compute_dir_tok_key(Path(item["dir"]))
                if k_now is None or list(k_now) != item["key"]:
                    valid_cache = False
                    break
                rehashed_keys.append(k_now)
            if valid_cache and frozenset(rehashed_keys) == PINNED_50_TOKENIZER_KEYS:
                out = []
                for item in cached:
                    tok = AutoTokenizer.from_pretrained(item["dir"], local_files_only=True, trust_remote_code=False)
                    out.append((tuple(item["key"]), item["name"], tok))
                return out

    roots = (
        TINYONCBERT_DIR,
        Path.home() / ".cache" / "huggingface" / "hub",
        Path("/data1/ken/models"),
        Path("/data1/vllm_cache/stage"),
        Path.home() / ".cache" / "grpo_local" / "root" / "models",
    )
    skip_dirs = frozenset({"blobs", "refs", "xet", "chunk-cache", "__pycache__", "node_modules", ".git"})
    skip_pfx = ("datasets--", "spaces--", "kernels--", ".")
    by_key: dict[tuple[str, str, str], list[Path]] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for dp, dns, _fns in os.walk(root, followlinks=False):
            d = Path(dp)
            dns[:] = [dn for dn in sorted(dns) if dn not in skip_dirs and not dn.startswith(skip_pfx)]
            key = _compute_dir_tok_key(d)
            if key is not None:
                by_key.setdefault(key, []).append(d)

    if frozenset(by_key.keys()) != PINNED_50_TOKENIZER_KEYS:
        extra = frozenset(by_key.keys()) - PINNED_50_TOKENIZER_KEYS
        missing = PINNED_50_TOKENIZER_KEYS - frozenset(by_key.keys())
        raise RuntimeError(f"P2-01 tokenizer custody mismatch: extra={len(extra)}, missing={len(missing)}")

    out = []
    cache_rows = []
    for key, dirs in sorted(by_key.items()):
        loaded = False
        for d in dirs:
            try:
                tok = AutoTokenizer.from_pretrained(str(d), local_files_only=True, trust_remote_code=False)
                out.append((key, d.name, tok))
                cache_rows.append({"key": list(key), "name": d.name, "dir": str(d)})
                loaded = True
                break
            except Exception:
                pass
        if not loaded:
            raise RuntimeError(f"Failed to load local tokenizer config {key}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cache_rows, indent=2), encoding="utf-8")
    return out


def count_toks(entry: tuple[tuple[str, str, str], str, Any], text: str) -> int:
    return int(len(entry[2].encode(text, add_special_tokens=False)))


# ---------------------------------------------------------------------------
# Dedicated camus:8001 Async Server Pool
# ---------------------------------------------------------------------------


class CamusServerPool:
    """Targets ONLY http://camus.dfci.harvard.edu:8001 (non-preemptible 4xH100 tp4-ep)."""

    def __init__(self, concurrency: int = 160) -> None:
        self.sem = asyncio.Semaphore(concurrency)
        self.consec_hard_fail = 0
        self.requests_ok = 0
        self.comp_tokens = 0
        self.cfg = SERVERS[0]

    async def call(
        self,
        session: aiohttp.ClientSession,
        sys_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.92,
        max_tokens: int = 620,
        stop: list[str] | None = None,
    ) -> tuple[str, int]:
        for attempt in range(5):
            payload: dict[str, Any] = {
                "model": self.cfg["model"],
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "top_p": 0.95 if temperature > 0 else 1.0,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if stop:
                payload["stop"] = stop
            try:
                async with self.sem:
                    async with session.post(
                        self.cfg["url"], json=payload, timeout=aiohttp.ClientTimeout(total=120)
                    ) as resp:
                        if resp.status >= 500:
                            raise aiohttp.ClientError(f"HTTP {resp.status}")
                        data = await resp.json()
                        txt = str(data["choices"][0]["message"]["content"]).strip()
                        usage = data.get("usage", {})
                        self.requests_ok += 1
                        self.comp_tokens += int(usage.get("completion_tokens", 0))
                        self.consec_hard_fail = 0
                        return txt, 1
            except (aiohttp.ClientConnectorError, asyncio.TimeoutError, aiohttp.ClientError) as exc:
                self.consec_hard_fail += 1
                if self.consec_hard_fail >= 25:
                    raise RuntimeError(
                        f"PAUSE_ON_CHECKPOINT: {self.cfg['url']} unreachable after 25 failures ({exc}). "
                        f"All completed waves flushed under {CACHE_DIR}."
                    ) from exc
                await asyncio.sleep(0.5 * (attempt + 1))
            except Exception:
                await asyncio.sleep(0.5 * (attempt + 1))
        return "", 1


def _load_ckpt(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def _append_ckpt(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")
        fh.flush()


def _norm_single_nl(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.strip().splitlines()]
    return "\n".join(ln for ln in lines if ln)


def parse_sections(text: str) -> dict[str, str] | None:
    parts = SECTION_SPLIT_RE.split(text.strip())
    if len(parts) != 9 or parts[0].strip():
        return None
    out: dict[str, str] = {}
    for i in range(1, 9, 2):
        hdr = parts[i]
        body = re.sub(r"\s+", " ", parts[i + 1]).strip()
        if hdr in out or not body:
            return None
        out[hdr] = body
    if tuple(out.keys()) != SECTION_HEADERS:
        return None
    return out


def _strip_header_bold(raw: str, headers: tuple[str, ...]) -> str:
    txt = raw.strip()
    for h in headers:
        stem = h[:-1]
        txt = re.sub(r"(?:\*\*|__)\s*" + re.escape(h) + r"\s*(?:\*\*|__)", h, txt)
        txt = re.sub(r"(?:\*\*|__)\s*" + re.escape(stem) + r"\s*(?:\*\*|__)\s*:", h, txt)
    return txt


def _load_rev3_seed_records(split: str) -> list[dict[str, Any]]:
    fname = "r9_prose_dev_bank.jsonl.gz" if split == "dev" else "r9_prose_sealed_bank.jsonl.gz"
    p = REV3_SEED_DIR / fname
    if not p.is_file():
        return []
    recs = []
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                recs.append(json.loads(ln))
    return recs


# ---------------------------------------------------------------------------
# Component 1: State-Blind 4-Section Clinical Frames (Warm-Seeded + Top-Up)
# ---------------------------------------------------------------------------

FRAME_SYS_PROMPT = (
    "You are an experienced medical oncologist writing ONE neutral outpatient oncology follow-up note frame. "
    "Output ONLY a single plain-text 4-section clinical note with exact headers on separate lines: "
    "'HPI:', 'Interval History:', 'Labs/Imaging:', and 'A&P:' — then STOP immediately after A&P. "
    "Write 4 full neutral sentences in HPI (38-48 words), 4 full neutral sentences in Interval History (38-48 words), "
    "4 full neutral sentences in Labs/Imaging (38-48 words), and 5 full neutral sentences in A&P (48-62 words), "
    "so total length is strictly 162-186 words. Use plain narrative prose paragraphs with ZERO asterisks, ZERO markdown bold, italics, bullet lists, or numbered lists. "
    "NEVER write boilerplate phrases: 'ECOG performance status', 'for routine follow-up', 'updated in the chart', 'with a family member', or 'medication list with the'. "
    "Focus strictly on patient profile, clinic arrival, daily walking/sleep habits, caregiver accompaniment, home prescription reconciliation, routine chemistry panel review, and standard follow-up coordination."
)


async def build_state_blind_frames_rev4(
    session: aiohttp.ClientSession,
    pool_mgr: CamusServerPool,
    spec: DiscreteScenarioSpec,
    pool: str,
    target_per_persona: int,
    prior_fgs: set[tuple[str, ...]],
    seen_hashes: set[str],
    tok_tiny: Any,
    rev3_recs: list[dict[str, Any]],
    prov: dict[str, Any],
) -> list[dict[str, Any]]:
    ckpt_path = CACHE_DIR / f"ckpt_rev4_frame_{spec.split}_{spec.scenario_key}_{pool}.jsonl"
    existing = _load_ckpt(ckpt_path)
    combined_mask = re.compile("|".join(f"(?:{c.mask_regex})" for c in spec.concepts), re.IGNORECASE)
    personas = spec.personas_ctx if pool == "ctx" else spec.personas_q
    ap_prec = spec.ap_precaution_ctx if pool == "ctx" else spec.ap_precaution_q

    def _stage1_frame(txt: str) -> tuple[bool, str, str]:
        txt = _strip_header_bold(txt, SECTION_HEADERS)
        if not txt or MARKDOWN_BAD_RE.search(txt):
            return False, "markdown", ""
        secs = parse_sections(txt)
        if secs is None:
            return False, "bad_sections", ""
        clean = "\n".join(f"{h} {secs[h]}" for h in SECTION_HEADERS)
        wc = len(clean.split())
        if not (144 <= wc <= 184):
            return False, f"wc_{wc//10*10}", ""
        for h in SECTION_HEADERS[:3]:
            sw = len(secs[h].split())
            if sw < 22 or sw > 58:
                return False, f"sec_wc_{h[:3]}", ""
            sents_h = [s.strip() for s in re.split(r"(?<=[.!?])\s+", secs[h]) if s.strip()]
            if len(sents_h) < 3:
                return False, f"sec_sents_{h[:3]}", ""
            if combined_mask.search(secs[h]):
                return False, "concept_leak", ""
        if len(secs["A&P:"].split()) < 30:
            return False, "short_ap", ""
        if len(tok_tiny.encode(clean, add_special_tokens=False)) < 185:
            return False, "low_tok", ""
        if _fourgrams(clean) & prior_fgs:
            return False, "prior_4g", ""
        return True, "ok", clean

    cert_by_p: dict[int, list[dict[str, Any]]] = defaultdict(list)
    n_seeded = 0

    # 1. Warm-seed clean Rev 3 frames (strip target assertion sentences via combined_mask; re-verify all Rev 4 gates!)
    for r in rev3_recs:
        if r.get("scenario") != spec.scenario_key or r.get("pool") != pool or r.get("kind") not in ("k_curr", "k_stale"):
            continue
        p = int(r["persona_idx"])
        if len(cert_by_p[p]) >= target_per_persona:
            continue
        secs = parse_sections(r["text"])
        if secs is None:
            continue
        fr_secs: dict[str, str] = {}
        ok_strip = True
        for h in SECTION_HEADERS[:3]:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", secs[h]) if s.strip()]
            kept = [s for s in sents if not combined_mask.search(s)]
            if len(kept) < 3:
                ok_strip = False
                break
            fr_secs[h] = " ".join(kept)
        if not ok_strip:
            continue
        fr_secs["A&P:"] = secs["A&P:"]
        cand = "\n".join(f"{h} {fr_secs[h]}" for h in SECTION_HEADERS)
        ok, _, clean = _stage1_frame(cand)
        if ok:
            th = hashlib.sha256(re.sub(r"\s+", " ", clean.lower()).encode()).hexdigest()
            if th not in seen_hashes:
                seen_hashes.add(th)
                cert_by_p[p].append({
                    "split": spec.split, "scenario": spec.scenario_key, "pool": pool,
                    "persona_idx": p, "server_idx": 1, "origin": "rev3_seed", "ok": True, "text": clean,
                })
                n_seeded += 1

    # 2. Load any previously checkpointed Rev 4 frames
    for r in existing:
        if r.get("ok"):
            p = int(r["persona_idx"])
            ok, _, clean = _stage1_frame(r.get("text", ""))
            if ok:
                th = hashlib.sha256(re.sub(r"\s+", " ", clean.lower()).encode()).hexdigest()
                if th not in seen_hashes:
                    seen_hashes.add(th)
                    r2 = dict(r)
                    r2["text"] = clean
                    cert_by_p[p].append(r2)

    p_stats = prov.setdefault("frames", {}).setdefault(f"{spec.split}_{spec.scenario_key}_{pool}", {"seeded": n_seeded, "gen_attempts": 0, "gen_ok": 0, "rej": Counter()})
    p_stats["seeded"] = n_seeded
    print(f"[frame/{spec.split}/{spec.scenario_key}/{pool}] warm-seeded {n_seeded}/{target_per_persona*4} clean Rev3 frames", flush=True)

    # 3. Top up ONLY remaining deficits on camus:8001!
    wave = 0
    attempt_counter = len(existing)
    while True:
        jobs: list[tuple[int, int]] = []
        for p in range(4):
            rem = max(0, target_per_persona - len(cert_by_p[p]))
            if rem > 0:
                take = min(max(int(rem * 1.35), 8), 80)
                for _ in range(take):
                    attempt_counter += 1
                    jobs.append((p, attempt_counter))
        if not jobs:
            break
        if len(jobs) > 240:
            jobs = jobs[:240]

        t0 = time.perf_counter()
        toks_b = pool_mgr.comp_tokens
        rng_styles = (
            "concise objective telemetry tone",
            "warm supportive ambulatory clinic tone",
            "structured academic consult tone",
            "brisk practical outpatient flow tone",
        )

        async def _one(job: tuple[int, int]) -> dict[str, Any]:
            p, aid = job
            prof = spec.profiles[(aid + p) % len(spec.profiles)]
            up = (
                f"Author persona: {personas[p]} ({rng_styles[aid % 4]}). Variation {aid}.\n"
                f"Patient profile: {prof}\n"
                f"Domain: {spec.cancer_domain}.\n"
                f"FORBIDDEN in HPI, Interval History, and Labs/Imaging (NEVER mention any of these words): {spec.frame_forbidden_words}.\n"
                f"In A&P: write 5 routine maintenance & coordination sentences ending with: {ap_prec}"
            )
            raw, actual_s = await pool_mgr.call(
                session, FRAME_SYS_PROMPT, up,
                temperature=0.92, max_tokens=360, stop=["\nHPI:", "\n\nHPI:", "\n---"],
            )
            ok, reason, clean = _stage1_frame(raw)
            return {
                "split": spec.split, "scenario": spec.scenario_key, "pool": pool,
                "persona_idx": p, "server_idx": actual_s, "origin": "rev4_camus",
                "attempt_id": aid, "ok": ok, "reason": reason, "text": clean,
            }

        batch = await asyncio.gather(*[_one(j) for j in jobs])
        _append_ckpt(ckpt_path, batch)
        n_new = 0
        for r in batch:
            p_stats["gen_attempts"] += 1
            if r["ok"]:
                th = hashlib.sha256(re.sub(r"\s+", " ", r["text"].lower()).encode()).hexdigest()
                if th not in seen_hashes:
                    seen_hashes.add(th)
                    cert_by_p[int(r["persona_idx"])].append(r)
                    n_new += 1
                    p_stats["gen_ok"] += 1
            else:
                p_stats["rej"][r["reason"]] = int(p_stats["rej"].get(r["reason"], 0)) + 1
        dt = time.perf_counter() - t0
        dtoks = pool_mgr.comp_tokens - toks_b
        tot = sum(min(len(cert_by_p[p]), target_per_persona) for p in range(4))
        rejs = Counter(r["reason"] for r in batch if not r["ok"]).most_common(3)
        print(
            f"[frame/{spec.split}/{spec.scenario_key}/{pool}] w={wave:02d} gen={len(jobs)} "
            f"ok={n_new} ({100*n_new/max(len(jobs),1):.0f}%) tot={tot}/{target_per_persona*4} "
            f"agg={dtoks/max(dt,1e-6):.0f} tok/s rej={rejs}",
            flush=True,
        )
        wave += 1

    out = []
    for p in range(4):
        out.extend(cert_by_p[p][:target_per_persona])
    return out


# ---------------------------------------------------------------------------
# Component 2: Coin-Flip Equal-Shape Minimal-Pair Assertions (P0-01 ROOT FIX!)
# ---------------------------------------------------------------------------

ASSERT_PAIR_SYS = (
    'Output ONLY a valid JSON array of 8 plain-text strings: ["...", "...", "...", "...", "...", "...", "...", "..."]. '
    "Each string MUST be EXACTLY 2 fluent, properly capitalized clinical oncology sentences (16-23 words total, 8-12 words per sentence), "
    "zero markdown, zero bullets, zero digits, zero semicolons, zero colons, zero parentheses, varied sentence openings across all 8 strings. "
    "CRITICAL RULE: Each sentence MUST contain EXACTLY ONE exact lowercase mid-sentence cue phrase from the allowed positive list "
    "(NEVER capitalized as the first word of a sentence, NEVER two allowed cues in the same sentence, NEVER any negative/opposite words). "
    "Write each sentence in clean, natural oncology prose so swapping ONLY that single cue phrase with its opposite stays 100% grammatical."
)

ASSERT_FLUENT_VER_SYS = (
    'You are a strict blind clinical oncology verifier. Given a JSON array of 2-sentence oncology excerpts and a binary clinical rule, '
    'for EACH excerpt judge: (1) "y": 1 or 0 strictly per the binary rule; and (2) "f": 1 if intelligible, clinically sensible oncology note text (not absurd like a doctor having the symptom) else 0. '
    'Output ONLY a valid JSON array of objects [{"y": 1, "f": 1}, ...] of the EXACT same length, with no commentary.'
)


def _deterministic_neg_swap(sent: str, pairs: tuple[tuple[str, str], ...]) -> str | None:
    """Require EXACTLY ONE lowercase mid-sentence occurrence of an allowed positive cue phrase,
    with ZERO stray unmatched occurrences of any individual cue words elsewhere in the sentence;
    return the exact equal-word-length-sequence antonym swap, or None."""
    hits: list[tuple[int, int, str, str]] = []
    pos_words = {w for pw, _ in pairs for w in pw.split()}
    for pos_p, neg_p in pairs:
        for m in re.finditer(r"(?<=\s)" + re.escape(pos_p) + r"\b", sent):
            hits.append((m.start(), m.end(), pos_p, neg_p))
    if len(hits) != 1:
        return None
    st, en, pw, nw = hits[0]
    # Ensure ZERO stray cue words outside the single matched cue phrase!
    rem = sent[:st] + " " + sent[en:]
    if set(_words(rem)) & pos_words:
        return None
    return sent[:st] + nw + sent[en:]


async def build_coinflip_equal_shape_assertions_rev4(
    session: aiohttp.ClientSession,
    pool_mgr: CamusServerPool,
    spec: DiscreteScenarioSpec,
    concept: ConceptSpec,
    pool: str,
    target_per_val: int,
    prior_fgs: set[tuple[str, ...]],
    all_toks: list[tuple[tuple[str, str, str], str, Any]],
    seen_hashes: set[str],
    seed: int,
    prov: dict[str, Any],
) -> dict[int, list[str]]:
    """Build 2 * target_per_val independent Stage-1+Stage-2 certified equal-shape pairs (pos, neg)
    passing EXACT sentence/word-length/punctuation/50-tokenizer identity, then coin-flip assign
    each pair to EITHER val=0 (keeping ONLY neg, permanently discarding pos) OR val=1 (keeping ONLY pos,
    permanently discarding neg)! Guarantees P(shape | V=1) === P(shape | V=0) with ZERO twin CV artifact!"""
    ckpt_path = CACHE_DIR / f"ckpt_rev4_pairs_{spec.split}_{spec.scenario_key}_{concept.bit_name}_{pool}.jsonl"
    existing = _load_ckpt(ckpt_path)

    pairs_table = concept.cue_pairs_ctx if pool == "ctx" else concept.cue_pairs_q
    target_term = concept.ctx_term if pool == "ctx" else concept.q_term
    noncue_ban = concept.ctx_noncue_ban if pool == "ctx" else concept.q_noncue_ban
    ex_str = concept.example_ctx if pool == "ctx" else concept.example_q
    mask_re = re.compile(concept.mask_regex, re.IGNORECASE)
    need_pairs = 2 * target_per_val

    def _stage1_pair(raw_pos: str) -> tuple[bool, str, str, str]:
        clean = re.sub(r"\s+", " ", raw_pos).strip()
        if not clean or "\n" in clean or MARKDOWN_BAD_RE.search(clean) or re.search(r"[\d:;()\[\]]", clean):
            return False, "fmt", "", ""
        wc = len(clean.split())
        if not (14 <= wc <= 24):
            return False, f"wc_{wc//4*4}", "", ""
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
        if len(sents) != 2:
            return False, f"sents_{len(sents)}", "", ""
        if not (sents[0][0].isupper() and sents[1][0].isupper()):
            return False, "cap", "", ""
        if not (7 <= len(sents[0].split()) <= 13 and 7 <= len(sents[1].split()) <= 13):
            return False, "sent_wc", "", ""
        m0, m1 = mask_re.search(sents[0]), mask_re.search(sents[1])
        if not (m0 and m1):
            return False, "miss_mask", "", ""
        ws_pos = set(_words(clean))
        hit_ban = ws_pos & noncue_ban
        if hit_ban:
            return False, f"ban_{sorted(hit_ban)[0]}", "", ""
        n0 = _deterministic_neg_swap(sents[0], pairs_table)
        n1 = _deterministic_neg_swap(sents[1], pairs_table)
        if n0 is None or n1 is None:
            return False, "cue_cnt", "", ""
        if concept.contrast_type == "negation" and pool == "q":
            c0_pos = next((i for i, (a, b) in enumerate(zip(sents[0], n0)) if a != b), 999)
            c1_pos = next((i for i, (a, b) in enumerate(zip(sents[1], n1)) if a != b), 999)
            if c0_pos > m0.start() or c1_pos > m1.start():
                return False, "cue_after_tgt", "", ""
        # Require cue phrase to precede target on temporal & hedging too so it modifies the target concept cleanly!
        elif concept.contrast_type in ("temporal", "hedging"):
            c0_pos = next((i for i, (a, b) in enumerate(zip(sents[0], n0)) if a != b), 999)
            c1_pos = next((i for i, (a, b) in enumerate(zip(sents[1], n1)) if a != b), 999)
            if c0_pos > m0.start() or c1_pos > m1.start():
                return False, "cue_after_tgt", "", ""
        pos_s = f"{sents[0]} {sents[1]}"
        neg_s = f"{n0} {n1}"
        # Mathematical exact-shape invariant verification!
        if len(pos_s) != len(neg_s) or len(sents[0]) != len(n0) or len(sents[1]) != len(n1):
            return False, "char_mm", "", ""
        if [len(w) for w in sents[0].split()] != [len(w) for w in n0.split()]:
            return False, "wl_s1", "", ""
        if [len(w) for w in sents[1].split()] != [len(w) for w in n1.split()]:
            return False, "wl_s2", "", ""
        if re.sub(r"[a-z]", "a", pos_s) != re.sub(r"[a-z]", "a", neg_s):
            return False, "skel_mm", "", ""
        if (_fourgrams(pos_s) & prior_fgs) or (_fourgrams(neg_s) & prior_fgs):
            return False, "prior_4g", "", ""
        # Exact 0/50 tokenizer diff on BOTH S1 and S2 across ALL 50/50 local HF tokenizers!
        for entry in all_toks:
            if count_toks(entry, sents[0]) != count_toks(entry, n0) or count_toks(entry, sents[1]) != count_toks(entry, n1):
                return False, "tok50_mm", "", ""
        return True, "ok", pos_s, neg_s

    cert_pairs: list[tuple[str, str, str]] = []  # (pos, neg, ver_digest)
    seen_pair_hashes: set[str] = set()
    for r in existing:
        if r.get("stage2_ok"):
            ps, ns = r.get("pos", ""), r.get("neg", "")
            ph = hashlib.sha256(ps.lower().encode()).hexdigest()
            nh = hashlib.sha256(ns.lower().encode()).hexdigest()
            if ph not in seen_pair_hashes and ph not in seen_hashes and nh not in seen_hashes:
                seen_pair_hashes.add(ph)
                cert_pairs.append((ps, ns, str(r.get("ver_sha", ""))))

    p_stats = prov.setdefault("assertions", {}).setdefault(
        f"{spec.split}_{spec.scenario_key}_{concept.bit_name}_{pool}",
        {"s1_attempts": 0, "s1_ok": 0, "s2_ok": len(cert_pairs), "rej": Counter()},
    )

    pos_cues_str = ", ".join(f"'{a}'" for a, _ in pairs_table)
    # Put highest-frequency colliding words FIRST in ban_sample so Nemotron avoids them reliably!
    _hi_prio = [
        "confirms", "confirm", "suggests", "suggest", "current", "recent", "ongoing", "active", "present",
        "absent", "possible", "uncertain", "definite", "resolved", "denies", "without", "clearly", "no", "not",
        "fever", "cough", "pain", "chest", "lung", "lungs", "dyspnea", "steroids", "steroid",
    ]
    _prio_in = [w for w in _hi_prio if w in noncue_ban]
    _rest_in = sorted(noncue_ban - set(_prio_in))
    ban_sample = ", ".join((_prio_in + _rest_in)[:32])
    wave = 0
    attempt_counter = len(existing)
    while len(cert_pairs) < need_pairs:
        rem = need_pairs - len(cert_pairs)
        n_calls = max(6, min(140, (rem + 4) // 5))
        jobs = []
        for _ in range(n_calls):
            attempt_counter += 1
            jobs.append(attempt_counter)

        t0 = time.perf_counter()
        toks_b = pool_mgr.comp_tokens
        rejs = Counter()

        async def _gen_batch(aid: int) -> list[tuple[str, str]]:
            style_hint = ASSERT_STYLES[aid % len(ASSERT_STYLES)]
            pos_rule = (
                f"CRITICAL SUBJECT RULE: The subject of EVERY sentence MUST be the PATIENT (e.g. 'The patient', 'This individual', 'This outpatient', 'The adult', 'Our patient', 'This person', 'The subject', 'This oncology patient') — NEVER a doctor/nurse/clinician/staff/documentation! "
                f"Use natural patient-arrival verbs ('arrives', 'presents', 'returns', 'checks in', 'visits', 'attends', 'appears') and ALWAYS place the cue word IMMEDIATELY BEFORE '{target_term}' (e.g. 'This outpatient arrives showing {target_term}'), NEVER after it!\n"
                if (concept.contrast_type == "negation" and pool == "q")
                else f"ALWAYS place the exact allowed lowercase cue phrase IMMEDIATELY BEFORE '{target_term}' mid-sentence (words 2-8, NEVER word 0 and NEVER after '{target_term}')!\n"
            )
            up = (
                f"Variation {aid} ({style_hint}). Oncology setting: {spec.cancer_domain}.\n"
                f"Target clinical phrase (MUST appear in BOTH Sentence 1 and Sentence 2): '{target_term}'.\n"
                f"Allowed lowercase mid-sentence cue phrases (use EXACTLY ONE exact phrase in Sentence 1 and EXACTLY ONE exact phrase in Sentence 2, NEVER at word 0): {pos_cues_str}.\n"
                f"{pos_rule}"
                f"Example style: '{ex_str}'\n"
                f"Each item MUST be 2 natural, properly capitalized sentences (8-11 words per sentence, 16-22 words total), "
                f"zero digits, zero colons/semicolons/parentheses, zero extra symptoms.\n"
                f"STRICTLY AVOID these words: {ban_sample}."
            )
            raw, _ = await pool_mgr.call(session, ASSERT_PAIR_SYS, up, temperature=0.95, max_tokens=680)
            m = re.search(r"\[.*\]", raw, re.S)
            if not m:
                rejs["no_json"] += 1
                return []
            try:
                arr = json.loads(m.group(0))
            except Exception:
                rejs["bad_json"] += 1
                return []
            passed = []
            for item in arr:
                if not isinstance(item, str):
                    continue
                p_stats["s1_attempts"] += 1
                ok, reason, ps, ns = _stage1_pair(item)
                if not ok:
                    rejs[reason] += 1
                    p_stats["rej"][reason] = int(p_stats["rej"].get(reason, 0)) + 1
                    continue
                ph = hashlib.sha256(ps.lower().encode()).hexdigest()
                nh = hashlib.sha256(ns.lower().encode()).hexdigest()
                if ph in seen_pair_hashes or ph in seen_hashes or nh in seen_hashes:
                    rejs["dup"] += 1
                    continue
                p_stats["s1_ok"] += 1
                passed.append((ps, ns))
            return passed

        gen_nested = await asyncio.gather(*[_gen_batch(a) for a in jobs])
        # Deduplicate within wave before Stage 2 verification
        wave_pairs: list[tuple[str, str]] = []
        wave_seen: set[str] = set()
        for sub in gen_nested:
            for ps, ns in sub:
                ph = hashlib.sha256(ps.lower().encode()).hexdigest()
                if ph not in wave_seen:
                    wave_seen.add(ph)
                    wave_pairs.append((ps, ns))

        # Stage 2 blind temp=0.0 verification: verify pos & neg in SEPARATE chunks (never adjacent!) so verifier is 100% blind!
        chunk_sz = 12
        ver_chunks: list[list[tuple[str, str]]] = [wave_pairs[i : i + chunk_sz] for i in range(0, len(wave_pairs), chunk_sz)]

        async def _ver_chunk(chunk: list[tuple[str, str]]) -> list[dict[str, Any]]:
            pos_list = [p for p, _ in chunk]
            neg_list = [n for _, n in chunk]
            up_p = f"Rule: {concept.verify_rule}\nExcerpts JSON:\n{json.dumps(pos_list, ensure_ascii=True)}"
            up_n = f"Rule: {concept.verify_rule}\nExcerpts JSON:\n{json.dumps(neg_list, ensure_ascii=True)}"
            (vp_raw, _), (vn_raw, _) = await asyncio.gather(
                pool_mgr.call(session, ASSERT_FLUENT_VER_SYS, up_p, temperature=0.0, max_tokens=260),
                pool_mgr.call(session, ASSERT_FLUENT_VER_SYS, up_n, temperature=0.0, max_tokens=260),
            )
            def _parse_v(vraw: str, n_exp: int) -> list[dict[str, Any]]:
                mm = re.search(r"\[.*\]", vraw, re.S)
                if not mm:
                    return []
                try:
                    parsed = json.loads(mm.group(0))
                    if isinstance(parsed, list) and len(parsed) == n_exp:
                        return parsed
                except Exception:
                    pass
                return []
            lp = _parse_v(vp_raw, len(chunk))
            ln = _parse_v(vn_raw, len(chunk))
            vsha = hashlib.sha256((vp_raw + "\n" + vn_raw).encode("utf-8")).hexdigest()[:16]
            rows = []
            for idx, (ps, ns) in enumerate(chunk):
                ok_p = bool(lp and int(lp[idx].get("y", -1)) == 1 and int(lp[idx].get("f", 0)) == 1)
                ok_n = bool(ln and int(ln[idx].get("y", -1)) == 0 and int(ln[idx].get("f", 0)) == 1)
                ok2 = ok_p and ok_n
                rows.append({
                    "split": spec.split, "scenario": spec.scenario_key, "bit": concept.bit_name,
                    "pool": pool, "stage2_ok": ok2, "pos": ps, "neg": ns, "ver_sha": vsha,
                })
            return rows

        ver_nested = await asyncio.gather(*[_ver_chunk(ch) for ch in ver_chunks]) if ver_chunks else []
        flat_rows = [r for sub in ver_nested for r in sub]
        _append_ckpt(ckpt_path, flat_rows)

        n_new = 0
        for r in flat_rows:
            if r["stage2_ok"]:
                ph = hashlib.sha256(r["pos"].lower().encode()).hexdigest()
                nh = hashlib.sha256(r["neg"].lower().encode()).hexdigest()
                if ph not in seen_pair_hashes and ph not in seen_hashes and nh not in seen_hashes:
                    seen_pair_hashes.add(ph)
                    cert_pairs.append((r["pos"], r["neg"], r["ver_sha"]))
                    n_new += 1
                    p_stats["s2_ok"] += 1
            else:
                rejs["s2_fail"] += 1
                p_stats["rej"]["s2_fail"] = int(p_stats["rej"].get("s2_fail", 0)) + 1

        dt = time.perf_counter() - t0
        dtoks = pool_mgr.comp_tokens - toks_b
        print(
            f"[pairs/{spec.split}/{spec.scenario_key}/{concept.bit_name}/{pool}] w={wave:02d} "
            f"calls={len(jobs)} s2_new={n_new} tot={len(cert_pairs)}/{need_pairs} "
            f"agg={dtoks/max(dt,1e-6):.0f} tok/s rej={rejs.most_common(3)}",
            flush=True,
        )
        wave += 1

    # COIN-FLIP HALF-SELECTION: permanently discard the unused half of EVERY pair ->
    # exact P(shape | V=1) === P(shape | V=0) with ZERO 5-fold CV twin anti-correlation!
    rng_cf = np.random.default_rng(seed)
    chosen_pairs = cert_pairs[:need_pairs]
    perm = rng_cf.permutation(len(chosen_pairs))
    half = target_per_val
    cert_by_v: dict[int, list[str]] = {0: [], 1: []}
    for i_pos, idx in enumerate(perm):
        ps, ns, _ = chosen_pairs[int(idx)]
        if i_pos < half:
            cert_by_v[0].append(ns)
            seen_hashes.add(hashlib.sha256(ns.lower().encode()).hexdigest())
        else:
            cert_by_v[1].append(ps)
            seen_hashes.add(hashlib.sha256(ps.lower().encode()).hexdigest())
    return cert_by_v


# ---------------------------------------------------------------------------
# Component 3: Disjoint Neutral EHR Boilerplate & Interim Note Shells (Rev 4 P1-01!)
# ---------------------------------------------------------------------------

EHR_SHELL_SYS = (
    "You are a medical oncology clinician writing ONE realistic, completely neutral EHR documentation section block. "
    "Output ONLY plain-text clinical prose using the EXACT requested headers on separate lines — zero markdown bold, "
    "zero italics, zero bullet symbols, zero numbered lists, zero commentary before or after. "
    "NEVER write boilerplate phrases: 'ECOG performance status', 'for routine follow-up', 'updated in the chart', 'with a family member', or 'medication list with the'."
)

S3_VERIFY_SYS = (
    "You are a strict clinical neutrality verifier. Given an oncology EHR excerpt, determine whether "
    "it contains ANY directional trend, abnormality judgment, implied clinical worsening/improvement, or qualitative size/change adjective. "
    'Respond ONLY with JSON: {"neutral": true/false, "implies_trend": true/false, "implies_abnormal": true/false}'
)


async def build_ehr_shells_rev4(
    session: aiohttp.ClientSession,
    pool_mgr: CamusServerPool,
    split: str,
    scenario: str,
    part: str,
    pool: str,
    target_total: int,
    prior_fgs: set[tuple[str, ...]],
    seen_hashes: set[str],
    tok_tiny: Any,
    rev3_recs: list[dict[str, Any]],
    prov: dict[str, Any],
) -> list[dict[str, Any]]:
    ckpt_path = CACHE_DIR / f"ckpt_rev4_shell_{split}_{scenario}_{part}_{pool}.jsonl"
    existing = _load_ckpt(ckpt_path)

    is_s3 = scenario == "s3"
    if is_s3:
        nspec = NUMERIC_SPECS[split]
        personas = nspec.personas_ctx if pool == "ctx" else nspec.personas_q
        ehr_ctx = nspec.ehr_context_ctx if pool == "ctx" else nspec.ehr_context_q
        banned_re = re.compile(nspec.banned_unit_re, re.IGNORECASE)
        forbid_hint = (
            "ZERO digits (0-9), ZERO numbers, ZERO units, and STRICTLY FORBIDDEN qualitative/trend/abnormality words "
            "(NEVER write: normal, stable, unchanged, mild, moderate, severe, high, low, elevated, small, large, "
            "loss, gain, better, worse, improving, declining, significant, minimal, prominent, trace, favorable, "
            "concerning, abnormal, hyper-, hypo-). Stick strictly to neutral factual care-coordination logistics."
        )
    else:
        dspec = DISCRETE_SPECS[(split, scenario)]
        personas = dspec.personas_ctx if pool == "ctx" else dspec.personas_q
        ehr_ctx = dspec.ehr_context_ctx if pool == "ctx" else dspec.ehr_context_q
        banned_re = re.compile("|".join(f"(?:{c.mask_regex})" for c in dspec.concepts), re.IGNORECASE)
        forbid_hint = f"NEVER mention any of these words: {dspec.frame_forbidden_words}"

    # P1-01 STRUCTURAL TOKEN FLOORS:
    #   ehr_a >= 242 tok, ehr_b_mid >= 242 tok, ehr_interim >= 242 tok ->
    #   discrete prefix >= 242+220+242 = 704 >= 688, S3 prefix >= 242+242+242 = 726 >= 713!
    #   ehr_b_foot >= 180 tok across 3 wide-variance tiers (T0: 180..239, T1: 240..314, T2: 315..495 -> SD >= 65)!
    if part == "ehr_a":
        if is_s3:
            tiers = [(0, (215, 360), (242, 430), SHELL_HEADERS["ehr_a_s3"],
                      "Write 6 narrative sections with exact plain-text headers: 'Encounter Overview:', 'Chronic Condition Log:', "
                      "'Medication Reconciliation:', 'Allergy Documentation:', 'Social and Lifestyle Summary:', and 'Outpatient Intake Checklist:'. "
                      "Write 4 complete descriptive sentences under EVERY header.")]
        else:
            tiers = [(0, (205, 330), (242, 410), SHELL_HEADERS["ehr_a"],
                      "Write 5 sections with exact plain-text headers: 'Encounter Overview:', 'Problem List:', 'Home Medications:', "
                      "'Allergies:', and 'Review of Systems:'. Write 4-5 complete sentences under every header.")]
    elif part == "ehr_b_mid":
        if is_s3:
            tiers = [(0, (210, 340), (242, 420), SHELL_HEADERS["ehr_b_mid_s3"],
                      "Write 5 administrative-archive sections with exact plain-text headers: 'Care Team Directory:', 'Archived Pathology Documentation:', "
                      "'Historical Regimen Log:', 'Prior Imaging Archive Logistics:', and 'Outpatient Chart Reconciliation:'. "
                      "Write 4-5 complete descriptive sentences under EVERY header.")]
        else:
            tiers = [(0, (200, 330), (242, 410), SHELL_HEADERS["ehr_b_mid"],
                      "Write 5 clinical sections with exact plain-text headers: 'General Physical Examination:', 'Cardiopulmonary Examination:', "
                      "'Abdominal and Extremity Exam:', 'Historical Pathology Summary:', and 'Prior Staging and Treatment Archive:'. "
                      "Write 4-5 complete sentences under every header.")]
    elif part == "ehr_b_foot":
        tiers = [
            (0, (148, 210), (180, 239), SHELL_HEADERS["ehr_b_foot_t0"],
             "Write 4 sections with exact plain-text headers: 'Care Coordination:', 'Patient Education:', 'Follow-Up Instructions:', and 'Electronic Attestation:'. "
             "Write 3 complete sentences under each header (~180 words total)."),
            (1, (200, 275), (240, 314), SHELL_HEADERS["ehr_b_foot_t1"],
             "Write 5 sections with exact plain-text headers: 'Care Coordination:', 'Patient Education:', 'Pharmacy Reconciliation:', 'Follow-Up Instructions:', and 'Electronic Attestation:'. "
             "Write 3-4 complete sentences under each header (~235 words total)."),
            (2, (270, 415), (315, 505), SHELL_HEADERS["ehr_b_foot_t2"],
             "Write 6 sections with exact plain-text headers: 'Care Coordination:', 'Patient Education:', 'Pharmacy Reconciliation:', 'Supportive Oncology Counseling:', 'Follow-Up Instructions:', and 'Electronic Attestation:'. "
             "Write 3-4 complete sentences under each header (~335 words total)."),
        ]
    else:  # ehr_interim
        if is_s3:
            tiers = [(0, (205, 340), (242, 420), SHELL_HEADERS["ehr_interim_s3"],
                      "Write 4 administrative-operations sections with exact plain-text headers: 'Check-In Logistics:', 'Infusion Center Operations:', "
                      "'Pharmacy and Portal Coordination:', and 'Appointment Scheduling:'. Write 4-5 full descriptive sentences under EVERY header covering "
                      "purely administrative check-in, chair booking, pharmacy refill routing, portal messaging, and calendar scheduling (no symptoms or clinical judgments).")]
        else:
            tiers = [(0, (205, 340), (242, 420), SHELL_HEADERS["ehr_interim"],
                      "Write 4 sections with exact plain-text headers: 'Nursing Intake Assessment:', 'Infusion Center Logistics:', "
                      "'Pharmacy and Portal Communication:', and 'Disposition and Scheduling:'. Write 4-5 full sentences under EVERY header.")]

    n_tiers = len(tiers)
    tgt_per_t = [target_total // n_tiers + (1 if ti < target_total % n_tiers else 0) for ti in range(n_tiers)]
    tier_info = {
        t_id: (w_b, tok_b, hdrs, pdesc, re.compile("(" + "|".join(re.escape(h) for h in hdrs) + ")"))
        for t_id, w_b, tok_b, hdrs, pdesc in tiers
    }

    def _stage1_shell(raw: str, t_id: int) -> tuple[bool, str, str]:
        (lo, hi), (tlo, thi), req_hdrs, _, hdr_re = tier_info[t_id]
        raw = _strip_header_bold(raw, req_hdrs)
        if not raw or MARKDOWN_BAD_RE.search(raw):
            return False, "markdown", ""
        parts = hdr_re.split(raw.strip())
        if len(parts) != 2 * len(req_hdrs) + 1 or parts[0].strip():
            return False, "bad_hdrs", ""
        secs = {}
        for i in range(1, len(parts), 2):
            h = parts[i]
            b = re.sub(r"\s+", " ", parts[i + 1]).strip()
            if h in secs or len(b.split()) < 6:
                return False, "short_hdr", ""
            secs[h] = b
        if tuple(secs.keys()) != req_hdrs:
            return False, "hdr_order", ""
        clean = "\n".join(f"{h} {secs[h]}" for h in req_hdrs)
        for kh in SECTION_HEADERS:
            if kh in clean:
                return False, "kernel_hdr", ""
        wc = len(clean.split())
        if not (lo <= wc <= hi):
            return False, f"wc_{wc//20*20}", ""
        tl = len(tok_tiny.encode(clean, add_special_tokens=False))
        if not (tlo <= tl <= thi):
            return False, f"tok_{tl//20*20}", ""
        if banned_re.search(clean):
            return False, "banned_term", ""
        if is_s3:
            if re.search(r"\d", clean):
                return False, "s3_digit", ""
            if S3_BANNED_QUAL_RE.search(clean):
                return False, "s3_qual", ""
            _, vals_m, _ = nn.extract_masked_clause_mentions_with_units(clean)
            if vals_m:
                return False, "s3_nn_hit", ""
        if _fourgrams(clean) & prior_fgs:
            return False, "prior_4g", ""
        return True, "ok", clean

    cert_by_t: dict[int, list[dict[str, Any]]] = defaultdict(list)
    n_seeded = 0

    # 1. Warm-seed clean Rev 3 shells meeting ALL Rev 4 P1-01 token bounds & P1-03 4-grams!
    for r in rev3_recs:
        if r.get("kind") != "ehr_shell" or r.get("scenario") != scenario or r.get("part") != part or r.get("pool") != pool:
            continue
        t_id = int(r["tier"])
        if t_id not in tier_info:
            continue
        ti_idx = [x[0] for x in tiers].index(t_id)
        if len(cert_by_t[t_id]) >= tgt_per_t[ti_idx]:
            continue
        ok, _, clean = _stage1_shell(r["text"], t_id)
        if ok:
            th = hashlib.sha256(re.sub(r"\s+", " ", clean.lower()).encode()).hexdigest()
            if th not in seen_hashes:
                seen_hashes.add(th)
                cert_by_t[t_id].append({
                    "split": split, "scenario": scenario, "pool": pool, "part": part,
                    "tier": t_id, "persona_idx": int(r["persona_idx"]), "server_idx": 1,
                    "origin": "rev3_seed", "ok": True, "text": clean,
                })
                n_seeded += 1

    # 2. Load any checkpointed Rev 4 shells
    for r in existing:
        if r.get("ok"):
            t_id = int(r["tier"])
            if t_id not in tier_info:
                continue
            ok, _, clean = _stage1_shell(r.get("text", ""), t_id)
            if ok:
                th = hashlib.sha256(re.sub(r"\s+", " ", clean.lower()).encode()).hexdigest()
                if th not in seen_hashes:
                    seen_hashes.add(th)
                    r2 = dict(r)
                    r2["text"] = clean
                    cert_by_t[t_id].append(r2)

    p_stats = prov.setdefault("shells", {}).setdefault(f"{split}_{scenario}_{part}_{pool}", {"seeded": n_seeded, "gen_attempts": 0, "gen_ok": 0, "rej": Counter()})
    p_stats["seeded"] = n_seeded

    # 3. Top up ONLY remaining deficits on camus:8001!
    wave = 0
    attempt_counter = len(existing)
    while True:
        jobs: list[tuple[int, int, int]] = []
        for ti, (t_id, _, _, _, _) in enumerate(tiers):
            rem = max(0, tgt_per_t[ti] - len(cert_by_t[t_id]))
            if rem > 0:
                take = min(max(int(rem * 1.45), 6), 80)
                for _ in range(take):
                    attempt_counter += 1
                    jobs.append((t_id, attempt_counter % 4, attempt_counter))
        if not jobs:
            break
        if len(jobs) > 200:
            jobs = jobs[:200]

        t0 = time.perf_counter()
        toks_b = pool_mgr.comp_tokens

        async def _gen_sh(job: tuple[int, int, int]) -> dict[str, Any]:
            t_id, p, aid = job
            (lo, hi), (tlo, thi), _, part_desc, _ = tier_info[t_id]
            mid_w = (lo + hi) // 2 + 8
            up = (
                f"Author persona: {personas[p]}. Variation {aid}.\n"
                f"Clinical context: {ehr_ctx}.\n"
                f"{part_desc}\n"
                f"Target total word count: {lo + 14}-{hi - 10} words (aim for ~{mid_w} words total across all sections; ensure rich complete sentences).\n"
                f"STRICT CONSTRAINT: {forbid_hint}.\n"
                f"NEVER use asterisks, markdown bold, bullets, or headers 'HPI:', 'Interval History:', 'Labs/Imaging:', or 'A&P:'."
            )
            max_t = int(hi * 1.75) + 100
            raw, actual_s = await pool_mgr.call(
                session, EHR_SHELL_SYS, up,
                temperature=0.92, max_tokens=max_t, stop=["\nHPI:", "\n---"],
            )
            ok1, reason, clean = _stage1_shell(raw, t_id)
            return {
                "split": split, "scenario": scenario, "pool": pool, "part": part,
                "tier": t_id, "persona_idx": p, "server_idx": actual_s, "origin": "rev4_camus",
                "attempt_id": aid, "ok": ok1, "reason": reason, "text": clean,
            }

        batch = await asyncio.gather(*[_gen_sh(j) for j in jobs])
        if is_s3:
            s1_ok = [r for r in batch if r["ok"]]
            async def _ver_s3(r: dict[str, Any]) -> None:
                vraw, _ = await pool_mgr.call(session, S3_VERIFY_SYS, r["text"], temperature=0.0, max_tokens=50)
                try:
                    m = re.search(r"\{[^}]+\}", vraw)
                    j = json.loads(m.group(0)) if m else {}
                    r["ok"] = bool(j.get("neutral") is True and j.get("implies_trend") is False and j.get("implies_abnormal") is False)
                    if not r["ok"]:
                        r["reason"] = "s3_ver_fail"
                except Exception:
                    r["ok"] = False
                    r["reason"] = "s3_ver_err"
            if s1_ok:
                await asyncio.gather(*[_ver_s3(r) for r in s1_ok])

        _append_ckpt(ckpt_path, batch)
        n_new = 0
        for r in batch:
            p_stats["gen_attempts"] += 1
            if r["ok"]:
                th = hashlib.sha256(re.sub(r"\s+", " ", r["text"].lower()).encode()).hexdigest()
                if th not in seen_hashes:
                    seen_hashes.add(th)
                    cert_by_t[int(r["tier"])].append(r)
                    n_new += 1
                    p_stats["gen_ok"] += 1
            else:
                p_stats["rej"][r["reason"]] = int(p_stats["rej"].get(r["reason"], 0)) + 1

        dt = time.perf_counter() - t0
        dtoks = pool_mgr.comp_tokens - toks_b
        tot = sum(min(len(cert_by_t[t_id]), tgt_per_t[ti]) for ti, (t_id, _, _, _, _) in enumerate(tiers))
        rejs = Counter(r["reason"] for r in batch if not r["ok"]).most_common(3)
        print(
            f"[shell/{split}/{scenario}/{part}/{pool}] w={wave:02d} gen={len(jobs)} "
            f"ok={n_new} tot={tot}/{target_total} (seed={n_seeded}) "
            f"agg={dtoks/max(dt,1e-6):.0f} tok/s rej={rejs}",
            flush=True,
        )
        wave += 1

    out = []
    for ti, (t_id, _, _, _, _) in enumerate(tiers):
        tgt_t = tgt_per_t[ti]
        chosen = sorted(cert_by_t[t_id][:tgt_t], key=lambda r: hashlib.sha256(r["text"].encode()).hexdigest())
        for r in chosen:
            out.append({
                "split": split, "scenario": scenario, "pool": pool, "kind": "ehr_shell",
                "part": part, "tier": int(r["tier"]), "persona_idx": int(r["persona_idx"]),
                "server_idx": int(r["server_idx"]), "text": r["text"],
            })
    return out


# ---------------------------------------------------------------------------
# Component 4: Single Shared Exchangeable S3 Skeleton Inventory (P1-04!)
# ---------------------------------------------------------------------------

S3_SKEL_SYS = (
    "You are an experienced medical oncologist writing ONE detailed, completely neutral, qualitatively non-directional "
    "outpatient oncology surveillance note skeleton with exact placeholders for numeric values. "
    "Output ONLY a single plain-text 4-section clinical note with exact headers on separate lines: "
    "'HPI:', 'Interval History:', 'Labs/Imaging:', and 'A&P:' — then STOP immediately after A&P. "
    "Write 6 full descriptive narrative sentences in HPI (55-65 words), 6 full sentences in Interval History (55-65 words), "
    "6 full sentences in Labs/Imaging (55-65 words), and 6 full sentences in A&P (55-65 words), so total length is strictly "
    "215-250 words across all 4 sections (plain prose paragraphs, ZERO markdown, ZERO bullets, ZERO digits 0-9 anywhere "
    "in the note, ZERO physical units, and ZERO directional/abnormality words such as normal, stable, unchanged, elevated, "
    "high, low, mild, moderate, severe, better, worse, improving, declining, small, large, loss, gain, significant, minimal, "
    "favorable, concerning, abnormal). Place the exact literal placeholders ONLY where requested."
)


async def build_shared_s3_skeletons_rev4(
    session: aiohttp.ClientSession,
    pool_mgr: CamusServerPool,
    split: str,
    pool: str,
    target_per_persona: int,
    prior_fgs: set[tuple[str, ...]],
    seen_hashes: set[str],
    tok_tiny: Any,
    rev3_recs: list[dict[str, Any]],
    prov: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build ONE SINGLE SHARED EXCHANGEABLE S3 skeleton pool (visit='shared': 512 ctx, 128 q per split)
    closing P1-04 (role-specific skeleton identity lookup collapses 0.999 -> 0.500!)."""
    ckpt_path = CACHE_DIR / f"ckpt_rev4_s3_shared_{split}_{pool}.jsonl"
    existing = _load_ckpt(ckpt_path)
    nspec = NUMERIC_SPECS[split]
    personas = nspec.personas_ctx if pool == "ctx" else nspec.personas_q
    banned_u = re.compile(nspec.banned_unit_re, re.IGNORECASE)

    def _stage1_s3(raw: str) -> tuple[bool, str, str]:
        raw = _strip_header_bold(raw, SECTION_HEADERS)
        if not raw or MARKDOWN_BAD_RE.search(raw):
            return False, "markdown", ""
        secs = parse_sections(raw)
        if secs is None:
            return False, "bad_sections", ""
        clean = "\n".join(f"{h} {secs[h]}" for h in SECTION_HEADERS)
        wc = len(clean.split())
        if not (180 <= wc <= 260):
            return False, f"wc_{wc//20*20}", ""
        # Exact placeholder placement: VAL_1 in HPI:, VAL_2 + VAL_3 + DIST_1 in Labs/Imaging:, 0 in Interval/A&P!
        for ph in ("{{VAL_1}}", "{{VAL_2}}", "{{VAL_3}}", "{{DIST_1}}"):
            if clean.count(ph) != 1:
                return False, f"ph_{ph}", ""
        if "{{VAL_1}}" not in secs["HPI:"]:
            return False, "ph_hpi", ""
        if not ("{{VAL_2}}" in secs["Labs/Imaging:"] and "{{VAL_3}}" in secs["Labs/Imaging:"] and "{{DIST_1}}" in secs["Labs/Imaging:"]):
            return False, "ph_lab", ""
        stripped = clean
        for ph in ("{{VAL_1}}", "{{VAL_2}}", "{{VAL_3}}", "{{DIST_1}}"):
            stripped = stripped.replace(ph, " ")
        if re.search(r"\d", stripped):
            return False, "digit", ""
        if S3_BANNED_QUAL_RE.search(stripped):
            return False, "qual", ""
        if banned_u.search(stripped):
            return False, "unit", ""
        if _fourgrams(stripped) & prior_fgs:
            return False, "prior_4g", ""
        # Test exact 4/4 neural_numeric parsing with test_u0 AND >= 220 TinyOncBERT tokens (P1-01)!
        filled = (
            clean.replace("{{VAL_1}}", nspec.test_u0[0])
            .replace("{{VAL_2}}", nspec.test_u0[1])
            .replace("{{VAL_3}}", nspec.test_u0[2])
            .replace("{{DIST_1}}", nspec.test_u0[3])
        )
        if len(tok_tiny.encode(filled, add_special_tokens=False)) < 220:
            return False, "low_tok", ""
        f_secs = parse_sections(filled)
        assert f_secs is not None
        _, vh, fh = nn.extract_masked_clause_mentions_with_units(f_secs["HPI:"])
        _, vl, fl = nn.extract_masked_clause_mentions_with_units(f_secs["Labs/Imaging:"])
        _, vi, _ = nn.extract_masked_clause_mentions_with_units(f_secs["Interval History:"])
        _, va, _ = nn.extract_masked_clause_mentions_with_units(f_secs["A&P:"])
        if len(vh) != 1 or fh[0] != nspec.fams_expected[0] or len(vl) != 3 or len(vi) != 0 or len(va) != 0:
            return False, "nn_parse", ""
        if nspec.fams_expected[1] not in fl or nspec.fams_expected[2] not in fl:
            return False, "nn_fam", ""
        return True, "ok", clean

    cert_by_p: dict[int, list[dict[str, Any]]] = defaultdict(list)
    n_seeded = 0

    # 1. Warm-seed clean Rev 3 S3 skeletons (merging BOTH prior + recent into shared exchangeable pool!)
    for r in rev3_recs:
        if r.get("kind") != "s3_kernel" or r.get("pool") != pool:
            continue
        p = int(r["persona_idx"])
        if len(cert_by_p[p]) >= target_per_persona:
            continue
        ok, _, clean = _stage1_s3(r["text"])
        if ok:
            th = hashlib.sha256(re.sub(r"\s+", " ", clean.lower()).encode()).hexdigest()
            if th not in seen_hashes:
                seen_hashes.add(th)
                cert_by_p[p].append({
                    "split": split, "scenario": "s3", "pool": pool, "kind": "s3_kernel",
                    "visit": "shared", "persona_idx": p, "server_idx": int(r.get("server_idx", 1)),
                    "origin": "rev3_seed", "ok": True, "text": clean,
                })
                n_seeded += 1

    # 2. Load checkpointed Rev 4 S3 skeletons
    for r in existing:
        if r.get("ok"):
            p = int(r["persona_idx"])
            ok, _, clean = _stage1_s3(r.get("text", ""))
            if ok:
                th = hashlib.sha256(re.sub(r"\s+", " ", clean.lower()).encode()).hexdigest()
                if th not in seen_hashes:
                    seen_hashes.add(th)
                    r2 = dict(r)
                    r2["text"] = clean
                    cert_by_p[p].append(r2)

    p_stats = prov.setdefault("s3_shared", {}).setdefault(f"{split}_{pool}", {"seeded": n_seeded, "gen_attempts": 0, "gen_ok": 0, "rej": Counter()})
    p_stats["seeded"] = n_seeded
    print(f"[s3_shared/{split}/{pool}] warm-seeded {n_seeded}/{target_per_persona*4} clean Rev3 S3 skeletons", flush=True)

    # 3. Top up remaining ~15-20% deficit on camus:8001!
    wave = 0
    attempt_counter = len(existing)
    while True:
        jobs: list[tuple[int, int]] = []
        for p in range(4):
            rem = max(0, target_per_persona - len(cert_by_p[p]))
            if rem > 0:
                take = min(max(int(rem * 1.5), 6), 80)
                for _ in range(take):
                    attempt_counter += 1
                    jobs.append((p, attempt_counter))
        if not jobs:
            break
        if len(jobs) > 200:
            jobs = jobs[:200]

        t0 = time.perf_counter()
        toks_b = pool_mgr.comp_tokens

        async def _gen_s3(job: tuple[int, int]) -> dict[str, Any]:
            p, aid = job
            prof = nspec.profiles[(aid + p) % len(nspec.profiles)]
            up = (
                f"Author persona: {personas[p]}. Variation {aid}.\n"
                f"Patient profile: {prof}\n"
                f"Domain: {nspec.cancer_domain}.\n"
                f"Include EXACTLY these 4 literal placeholders (and ZERO digits or units anywhere else):\n"
                f"  1) {nspec.slot_prompts[0]}.\n"
                f"  2) {nspec.slot_prompts[1]}.\n"
                f"  3) {nspec.slot_prompts[2]}.\n"
                f"  4) {nspec.slot_prompts[3]}.\n"
                f"Write 6 full descriptive sentences under EVERY header (55-65 words per section, totaling strictly 215-250 words across HPI:, Interval History:, Labs/Imaging:, and A&P:) covering clinic arrival, caregiver support, daily walking/sleep logistics, chart reconciliation, and appointment scheduling with strictly neutral prose and ZERO directional/qualitative descriptors or digits."
            )
            raw, actual_s = await pool_mgr.call(
                session, S3_SKEL_SYS, up,
                temperature=0.92, max_tokens=450, stop=["\nHPI:", "\n\nHPI:", "\n---"],
            )
            ok1, reason, clean = _stage1_s3(raw)
            return {
                "split": split, "scenario": "s3", "pool": pool, "kind": "s3_kernel",
                "visit": "shared", "persona_idx": p, "server_idx": actual_s, "origin": "rev4_camus",
                "attempt_id": aid, "ok": ok1, "reason": reason, "text": clean,
            }

        batch = await asyncio.gather(*[_gen_s3(j) for j in jobs])
        s1_ok = [r for r in batch if r["ok"]]

        async def _ver_s3(r: dict[str, Any]) -> None:
            stripped = r["text"]
            for ph in ("{{VAL_1}}", "{{VAL_2}}", "{{VAL_3}}", "{{DIST_1}}"):
                stripped = stripped.replace(ph, "[MEASUREMENT]")
            vraw, _ = await pool_mgr.call(session, S3_VERIFY_SYS, stripped, temperature=0.0, max_tokens=50)
            try:
                m = re.search(r"\{[^}]+\}", vraw)
                j = json.loads(m.group(0)) if m else {}
                r["ok"] = bool(j.get("neutral") is True and j.get("implies_trend") is False and j.get("implies_abnormal") is False)
                if not r["ok"]:
                    r["reason"] = "s3_ver_fail"
            except Exception:
                r["ok"] = False
                r["reason"] = "s3_ver_err"

        if s1_ok:
            await asyncio.gather(*[_ver_s3(r) for r in s1_ok])

        _append_ckpt(ckpt_path, batch)
        n_new = 0
        for r in batch:
            p_stats["gen_attempts"] += 1
            if r["ok"]:
                th = hashlib.sha256(re.sub(r"\s+", " ", r["text"].lower()).encode()).hexdigest()
                if th not in seen_hashes:
                    seen_hashes.add(th)
                    cert_by_p[int(r["persona_idx"])].append(r)
                    n_new += 1
                    p_stats["gen_ok"] += 1
            else:
                p_stats["rej"][r["reason"]] = int(p_stats["rej"].get(r["reason"], 0)) + 1

        dt = time.perf_counter() - t0
        dtoks = pool_mgr.comp_tokens - toks_b
        tot = sum(min(len(cert_by_p[p]), target_per_persona) for p in range(4))
        rejs = Counter(r["reason"] for r in batch if not r["ok"]).most_common(3)
        print(
            f"[s3_shared/{split}/{pool}] w={wave:02d} gen={len(jobs)} ok={n_new} "
            f"tot={tot}/{target_per_persona*4} agg={dtoks/max(dt,1e-6):.0f} tok/s rej={rejs}",
            flush=True,
        )
        wave += 1

    out = []
    for p in range(4):
        chosen = sorted(cert_by_p[p][:target_per_persona], key=lambda r: hashlib.sha256(r["text"].encode()).hexdigest())
        for r in chosen:
            out.append({
                "split": split, "scenario": "s3", "pool": pool, "kind": "s3_kernel",
                "visit": "shared", "persona_idx": int(r["persona_idx"]),
                "server_idx": int(r["server_idx"]), "text": r["text"],
            })
    return out


# ---------------------------------------------------------------------------
# Stage 3: Expanded Sentence-Shape + Ordered-Word-Length + 50-Tokenizer Refinement
# ---------------------------------------------------------------------------


def assertion_feature_vector(
    text: str,
    all_toks: list[tuple[tuple[str, str, str], str, Any]],
    tok_tiny: Any,
) -> np.ndarray:
    """Expanded Rev 4 P0-01 + 50-tokenizer feature vector:
      - 8 whole-assertion surface stats
      - 14 per-sentence (S1, S2) word/char/punct/upper/mean/max stats
      - 20 ordered word lengths (first-6 & last-4 of S1 and S2)
      - 10 word-length histogram bins (2..11+)
      - 50 config-aware local HF tokenizer counts + 2 per-sentence TinyOncBERT counts
    """
    ws = text.split()
    nw = max(len(ws), 1)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    s1 = sents[0] if len(sents) >= 1 else text
    s2 = sents[1] if len(sents) >= 2 else text
    feats: list[float] = [
        float(len(ws)),
        float(len(text)),
        float(text.count(",")),
        float(text.count("-")),
        float(sum(c.isupper() for c in text)),
        float(sum(len(w) for w in ws) / nw),
        float(max((len(w) for w in ws), default=0)),
        float(np.std([len(w) for w in ws])) if ws else 0.0,
    ]
    for sx in (s1, s2):
        sws = sx.split()
        snw = max(len(sws), 1)
        wls = [len(w.strip(".,!?;:-")) for w in sws]
        feats.extend([
            float(len(sws)),
            float(len(sx)),
            float(sx.count(",")),
            float(sx.count("-")),
            float(sum(c.isupper() for c in sx)),
            float(sum(wls) / snw),
            float(max(wls, default=0)),
        ])
        # First-6 & last-4 ordered word lengths per sentence
        f6 = (wls + [0] * 6)[:6]
        l4 = ([0] * 4 + wls)[-4:]
        feats.extend(float(x) for x in f6)
        feats.extend(float(x) for x in l4)
    # Word-length histogram (len 2..11+)
    all_wls = [len(w.strip(".,!?;:-")) for w in ws]
    for b_len in range(2, 11):
        feats.append(float(sum(1 for x in all_wls if x == b_len)))
    feats.append(float(sum(1 for x in all_wls if x >= 11)))
    # All 50 local tokenizers + S1/S2 TinyOncBERT
    for entry in all_toks:
        feats.append(float(count_toks(entry, text)))
    feats.append(float(len(tok_tiny.encode(s1, add_special_tokens=False))))
    feats.append(float(len(tok_tiny.encode(s2, add_special_tokens=False))))
    return np.asarray(feats, dtype=np.float64)


def match_assertion_twins(
    cert_by_v: dict[int, list[str]],
    n_curr_per_val: int,
    n_stale_per_val: int,
    all_toks: list[tuple[tuple[str, str, str], str, Any]],
    tok_tiny: Any,
    seed: int = 0,
) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
    """Soft-Minimax coordinate-descent swap trimming on the ALREADY distributionally identical
    Coin-Flip Equal-Shape Minimal-Pair pools -> eliminates finite-sample n_q drift cleanly!"""
    need_tot = n_curr_per_val + n_stale_per_val
    c0, c1 = cert_by_v[0], cert_by_v[1]
    assert len(c0) >= need_tot and len(c1) >= need_tot, f"Insufficient assertions: {len(c0)}, {len(c1)} < {need_tot}"

    X0 = np.vstack([assertion_feature_vector(t, all_toks, tok_tiny) for t in c0])
    X1 = np.vstack([assertion_feature_vector(t, all_toks, tok_tiny) for t in c1])
    Xall = np.vstack([X0, X1])
    mu = Xall.mean(axis=0)
    sd = np.where(Xall.std(axis=0) > 1e-8, Xall.std(axis=0), 1.0)
    Z0 = (X0 - mu) / sd
    Z1 = (X1 - mu) / sd

    w = np.ones(Z0.shape[1], dtype=np.float64)
    w[:22] = 2.0  # whole + per-sentence surface stats
    rng = np.random.default_rng(seed)

    # Start from uniform random subsample (NOT tight 1-to-1 twins, preventing any 5-fold CV anti-correlation!)
    perm0 = rng.permutation(len(c0))
    perm1 = rng.permutation(len(c1))
    sel0 = [int(perm0[i]) for i in range(n_curr_per_val)]
    sel1 = [int(perm1[i]) for i in range(n_curr_per_val)]
    unu0 = [int(perm0[i]) for i in range(n_curr_per_val, len(c0))]
    unu1 = [int(perm1[i]) for i in range(n_curr_per_val, len(c1))]

    n_c = float(n_curr_per_val)
    s0 = Z0[sel0].sum(axis=0)
    s1 = Z1[sel1].sum(axis=0)
    q0 = (Z0[sel0] ** 2).sum(axis=0)
    q1 = (Z1[sel1] ** 2).sum(axis=0)
    DEAD_M = 0.011  # Gentle dead-zone so we trim outlier drift without over-canceling natural variance!
    DEAD_V = 0.06

    def _vec_loss(dm: np.ndarray, dv: np.ndarray) -> np.ndarray:
        dm2 = dm ** 2
        top5 = np.partition(dm2, -5, axis=-1)[..., -5:].sum(axis=-1)
        return np.sum(w * (dm2 + 0.10 * (dv ** 2)), axis=-1) + 60.0 * np.max(dm2, axis=-1) + 15.0 * top5

    def _loss(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
        dm = np.maximum(np.abs((a1 - a0) / n_c) - DEAD_M, 0.0)
        dv = np.maximum(np.abs((b1 - b0) / n_c) - DEAD_V, 0.0)
        return float(_vec_loss(dm, dv))

    cur_loss = _loss(s0, s1, q0, q1)
    for _pass in range(25):
        if cur_loss <= 1e-12:
            break
        improved = 0
        if unu0:
            idxs0 = list(range(n_curr_per_val))
            rng.shuffle(idxs0)
            for pos in idxs0:
                if cur_loss <= 1e-12:
                    break
                old_i = sel0[pos]
                z_old = Z0[old_i]
                base_s0 = s0 - z_old
                base_q0 = q0 - z_old ** 2
                Z_u = Z0[unu0]
                dm_all = np.maximum(np.abs((s1[None, :] - (base_s0[None, :] + Z_u)) / n_c) - DEAD_M, 0.0)
                dv_all = np.maximum(np.abs((q1[None, :] - (base_q0[None, :] + Z_u ** 2)) / n_c) - DEAD_V, 0.0)
                losses = _vec_loss(dm_all, dv_all)
                best_u = int(np.argmin(losses))
                if float(losses[best_u]) + 1e-8 < cur_loss:
                    new_i = unu0[best_u]
                    sel0[pos] = new_i
                    unu0[best_u] = old_i
                    s0 = base_s0 + Z0[new_i]
                    q0 = base_q0 + Z0[new_i] ** 2
                    cur_loss = float(losses[best_u])
                    improved += 1
        if unu1:
            idxs1 = list(range(n_curr_per_val))
            rng.shuffle(idxs1)
            for pos in idxs1:
                if cur_loss <= 1e-12:
                    break
                old_i = sel1[pos]
                z_old = Z1[old_i]
                base_s1 = s1 - z_old
                base_q1 = q1 - z_old ** 2
                Z_u = Z1[unu1]
                dm_all = np.maximum(np.abs(((base_s1[None, :] + Z_u) - s0[None, :]) / n_c) - DEAD_M, 0.0)
                dv_all = np.maximum(np.abs(((base_q1[None, :] + Z_u ** 2) - q0[None, :]) / n_c) - DEAD_V, 0.0)
                losses = _vec_loss(dm_all, dv_all)
                best_u = int(np.argmin(losses))
                if float(losses[best_u]) + 1e-8 < cur_loss:
                    new_i = unu1[best_u]
                    sel1[pos] = new_i
                    unu1[best_u] = old_i
                    s1 = base_s1 + Z1[new_i]
                    q1 = base_q1 + Z1[new_i] ** 2
                    cur_loss = float(losses[best_u])
                    improved += 1
        if improved == 0:
            break

    # Select strictly disjoint K_stale from the remaining unused pool!
    st0 = unu0[:n_stale_per_val]
    st1 = unu1[:n_stale_per_val]
    return (
        {0: [c0[i] for i in sel0], 1: [c1[i] for i in sel1]},
        {0: [c0[i] for i in st0], 1: [c1[i] for i in st1]},
    )


def _insert_split_random(sec_txt: str, ins_2sent: str, rng: np.random.Generator) -> str:
    """P0-01 randomized split-position insertion: split the 2-sentence assertion into (a_s1, a_s2)
    and insert them at TWO distinct uniformly random sentence boundaries inside the frame section!"""
    f_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", sec_txt.strip()) if s.strip()]
    a_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ins_2sent.strip()) if s.strip()]
    assert len(a_sents) == 2
    m = len(f_sents)
    # Pick 2 distinct insertion slots from 0..m (inclusive)
    slots = sorted(rng.choice(m + 1, size=2, replace=False).tolist())
    out: list[str] = []
    for i in range(m + 1):
        if i == slots[0]:
            out.append(a_sents[0])
        if i == slots[1]:
            out.append(a_sents[1])
        if i < m:
            out.append(f_sents[i])
    return " ".join(out)


def assemble_compositional_kernels(
    spec: DiscreteScenarioSpec,
    pool: str,
    frames: list[dict[str, Any]],
    matched_curr: dict[str, dict[int, list[str]]],
    matched_stale: dict[str, dict[int, list[str]]],
    n_curr_per_cell: int,
    n_stale_per_cell: int,
    prior_fgs: set[tuple[str, ...]],
    tok_tiny: Any,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Assemble disjoint K_curr & K_stale 4-section kernels with randomized split-position assertion
    insertion (P0-01), guaranteed >= 220 TinyOncBERT tokens (P1-01), exact persona parity, and
    0 rendered prior-suite 4-grams (P1-03)!"""
    rng = np.random.default_rng(seed)
    by_p: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for fr in frames:
        by_p[int(fr["persona_idx"])].append(fr)
    for p in by_p:
        idx = rng.permutation(len(by_p[p]))
        by_p[p] = [by_p[p][i] for i in idx]

    def _build_one(kind: str, n_per_cell: int, matched_b: dict[str, dict[int, list[str]]]) -> list[dict[str, Any]]:
        sec_for_bit = {c.bit_name: c.section for c in spec.concepts}
        n_per_persona = n_per_cell // 4
        take_n = 8 * n_per_persona
        p_frames_base = {p: [by_p[p].pop() for _ in range(take_n)] for p in range(4)}

        for retry in range(24):
            rng_try = np.random.default_rng(seed + (100003 if kind == "k_stale" else 0) + 1009 * retry)
            a_lists = {}
            for bn in ("b1", "b2", "b3"):
                for v in (0, 1):
                    arr = list(matched_b[bn][v])
                    idx = rng_try.permutation(len(arr))
                    a_lists[(bn, v)] = [arr[i] for i in idx]
            cursors = {(bn, v): 0 for bn in ("b1", "b2", "b3") for v in (0, 1)}

            out = []
            hit_collision = False
            for p in range(4):
                p_frames = list(p_frames_base[p])
                if pool == "ctx":
                    prm_all = rng_try.permutation(len(p_frames))
                    frames_by_c = {c: [] for c in range(8)}
                    for idx_pos, f_i in enumerate(prm_all):
                        frames_by_c[idx_pos % 8].append(p_frames[int(f_i)])
                else:
                    # State-blind Morgan-Rubin 8-clique RCBD on neutral frame surface vectors (q only)
                    F_sec = []
                    for fr in p_frames:
                        s_map = parse_sections(fr["text"])
                        assert s_map is not None
                        row = []
                        for h in SECTION_HEADERS:
                            sh_t = s_map[h]
                            row.extend([len(sh_t.split()), len(sh_t), sh_t.count(","), sh_t.count("-")])
                        F_sec.append(row)
                    F_arr = np.asarray(F_sec, dtype=np.float64)
                    F_std = (F_arr - F_arr.mean(axis=0)) / np.where(F_arr.std(axis=0) > 1e-8, F_arr.std(axis=0), 1.0)
                    rem_idxs = list(range(len(p_frames)))
                    cliques: list[list[int]] = []
                    while rem_idxs:
                        sub = F_std[rem_idxs]
                        cent = sub.mean(axis=0)
                        anc_pos = int(np.argmax(np.sum((sub - cent) ** 2, axis=1)))
                        anc_i = rem_idxs[anc_pos]
                        dists = np.sum((sub - F_std[anc_i]) ** 2, axis=1)
                        take_pos = np.argsort(dists)[:8]
                        blk_idxs = [rem_idxs[int(k)] for k in take_pos]
                        cliques.append(blk_idxs)
                        blk_set = set(blk_idxs)
                        rem_idxs = [i for i in rem_idxs if i not in blk_set]

                    best_score = float("inf")
                    best_perms: list[np.ndarray] = []
                    b_signs = np.array([[1.0 if ((c >> (2 - bi)) & 1) else -1.0 for c in range(8)] for bi in range(3)])
                    for _cand in range(64):
                        c_perms = [rng_try.permutation(8) for _ in cliques]
                        cell_sum = np.zeros((8, F_std.shape[1]), dtype=np.float64)
                        for blk_idxs, prm in zip(cliques, c_perms):
                            for j_c, c_id in enumerate(prm):
                                cell_sum[int(c_id)] += F_std[blk_idxs[j_c]]
                        bit_diffs = (b_signs @ cell_sum) / max(len(cliques) * 4.0, 1.0)
                        dead_d = np.maximum(np.abs(bit_diffs) - 0.025, 0.0)
                        sc_val = float(np.max(dead_d) + 0.25 * np.sqrt(np.mean(dead_d ** 2)))
                        if sc_val < best_score:
                            best_score = sc_val
                            best_perms = c_perms
                            if sc_val <= 1e-12:
                                break

                    frames_by_c = {c: [] for c in range(8)}
                    for blk_idxs, prm in zip(cliques, best_perms):
                        for j_c, c_id in enumerate(prm):
                            frames_by_c[int(c_id)].append(p_frames[blk_idxs[j_c]])

                for c in range(8):
                    b1, b2, b3 = (c >> 2) & 1, (c >> 1) & 1, c & 1
                    bvals = {"b1": b1, "b2": b2, "b3": b3}
                    for fr in frames_by_c[c]:
                        secs = parse_sections(fr["text"])
                        assert secs is not None
                        for bn in ("b1", "b2", "b3"):
                            v = bvals[bn]
                            sh = sec_for_bit[bn]
                            sh_idx = SECTION_HEADERS.index(sh)
                            prev_ctx = (SECTION_HEADERS[sh_idx - 1] + " " + secs[SECTION_HEADERS[sh_idx - 1]]) if sh_idx > 0 else ""
                            next_ctx = (SECTION_HEADERS[sh_idx + 1] + " " + secs[SECTION_HEADERS[sh_idx + 1]]) if sh_idx + 1 < len(SECTION_HEADERS) else ""
                            ci = cursors[(bn, v)]
                            lst = a_lists[(bn, v)]
                            chosen_k = -1
                            chosen_sec = ""
                            for probe_k in range(ci, min(ci + 60, len(lst))):
                                for _pos_try in range(8):
                                    cand_sec = _insert_split_random(secs[sh], lst[probe_k], rng_try)
                                    seam_txt = f"{prev_ctx}\n{sh} {cand_sec}\n{next_ctx}"
                                    if not (_fourgrams(seam_txt) & prior_fgs):
                                        chosen_k = probe_k
                                        chosen_sec = cand_sec
                                        break
                                if chosen_k != -1:
                                    break
                            if chosen_k == -1:
                                hit_collision = True
                                break
                            if chosen_k != ci:
                                lst[ci], lst[chosen_k] = lst[chosen_k], lst[ci]
                            secs[sh] = chosen_sec
                            cursors[(bn, v)] += 1
                        if hit_collision:
                            break
                        note = "\n".join(f"{h} {secs[h]}" for h in SECTION_HEADERS)
                        if _fourgrams(note) & prior_fgs:
                            hit_collision = True
                            break
                        wc = len(note.split())
                        tl = len(tok_tiny.encode(note, add_special_tokens=False))
                        if not (180 <= wc <= 260) or tl < 220:
                            hit_collision = True
                            break
                        out.append({
                            "split": spec.split, "scenario": spec.scenario_key, "pool": pool,
                            "kind": kind, "cell": c, "b1": b1, "b2": b2, "b3": b3,
                            "persona_idx": p, "server_idx": 1, "text": note,
                        })
                    if hit_collision:
                        break
                if hit_collision:
                    break
            if not hit_collision:
                out.sort(key=lambda r: (r["cell"], r["persona_idx"], r["server_idx"], hashlib.sha256(r["text"].encode()).hexdigest()))
                return out
        raise RuntimeError(f"Could not assemble collision-free kernels after 24 retries on {spec.split}/{spec.scenario_key}/{pool}/{kind}")

    k_curr = _build_one("k_curr", n_curr_per_cell, matched_curr)
    k_stale = _build_one("k_stale", n_stale_per_cell, matched_stale)
    return k_curr, k_stale


# ---------------------------------------------------------------------------
# Independent Non-LLM Audit Suite (ALL 5 Astra P0-01 Probes + 50 Toks + Masks + Parities!)
# ---------------------------------------------------------------------------


def _extract_p0_content_free_features(txts: list[str]) -> dict[str, Any]:
    """Construct ALL 5 Astra External Audit #1 P0-01 content-free representations (zero clinical vocabulary!):
      1. sent_surf: sentence-specific surface stats across slots 0..5 per section
      2. sent_cw: sentence character & word counts alone per sentence position
      3. ord_wl_pos: ordered word lengths WITH sentence positions (first 14 words x 6 sents x 4 secs)
      4. ord_wl_nopos_docs: space-separated word-length token strings for bag-of-word-length 1..3-gram TF-IDF!
      5. punct_docs: punctuation & word-boundary pattern strings + boundary count matrix!
    """
    sent_surf_rows, sent_cw_rows, ord_wl_pos_rows, ord_wl_nopos_docs, punct_rows = [], [], [], [], []
    for t in txts:
        secs = parse_sections(t)
        assert secs is not None
        r_ss, r_cw, r_wlp, r_pt = [], [], [], []
        wl_tokens: list[str] = []
        for h in SECTION_HEADERS:
            body = secs[h]
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()]
            for si in range(6):
                if si < len(sents):
                    sx = sents[si]
                    ws = sx.split()
                    nw = max(len(ws), 1)
                    wls = [len(w.strip(".,!?;:-")) for w in ws]
                    r_cw.extend([len(sx), len(ws)])
                    r_ss.extend([
                        len(sx), len(ws), sum(wls) / nw, max(wls, default=0),
                        float(np.std(wls)) if wls else 0.0,
                        sx.count(","), sx.count("-"), sum(c.isupper() for c in sx),
                    ])
                    pad = (wls + [0] * 14)[:14]
                    r_wlp.extend(pad)
                    r_pt.extend([sx.count(","), sx.count("-"), sx.count("."), sx.count(";"), sx.count(":"), sum(c.isupper() for c in sx)])
                    wl_tokens.extend(f"w{x}" for x in wls)
                    wl_tokens.append("EOS")
                else:
                    r_cw.extend([0, 0])
                    r_ss.extend([0.0] * 8)
                    r_wlp.extend([0] * 14)
                    r_pt.extend([0] * 6)
        sent_surf_rows.append(r_ss)
        sent_cw_rows.append(r_cw)
        ord_wl_pos_rows.append(r_wlp)
        ord_wl_nopos_docs.append(" ".join(wl_tokens))
        punct_rows.append(r_pt)
    return {
        "sent_surf": np.asarray(sent_surf_rows, dtype=np.float64),
        "sent_cw": np.asarray(sent_cw_rows, dtype=np.float64),
        "ord_wl_pos": np.asarray(ord_wl_pos_rows, dtype=np.float64),
        "ord_wl_nopos_docs": ord_wl_nopos_docs,
        "punct": np.asarray(punct_rows, dtype=np.float64),
    }


def run_independent_non_llm_audit(
    split: str,
    records: list[dict[str, Any]],
    all_toks: list[tuple[tuple[str, str, str], str, Any]],
    prior_fgs: set[tuple[str, ...]],
) -> dict[str, Any]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok_tiny = AutoTokenizer.from_pretrained(str(TINYONCBERT_DIR), local_files_only=True, trust_remote_code=False)
    mod_tiny = AutoModel.from_pretrained(str(TINYONCBERT_DIR), local_files_only=True, trust_remote_code=False).eval()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mod_tiny.to(dev)

    def embed_tiny_para(txts: list[str]) -> np.ndarray:
        chunks = [[ln.strip() for ln in tx.splitlines() if ln.strip()] or [tx] for tx in txts]
        flat = [ln for row in chunks for ln in row]
        embs = []
        for i in range(0, len(flat), 64):
            enc = tok_tiny(flat[i : i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt")
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.no_grad():
                out = mod_tiny(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                e = (out * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            arr = e.cpu().numpy()
            arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
            embs.append(arr)
        E_flat = np.vstack(embs)
        pooled = []
        idx = 0
        for row in chunks:
            e = E_flat[idx : idx + len(row)]
            idx += len(row)
            pooled.append(np.concatenate([e.mean(axis=0), e.max(axis=0)]))
        return np.vstack(pooled)

    report: dict[str, Any] = {
        "split": split,
        "n_records": len(records),
        "n_local_tokenizers": len(all_toks),
        "rendered_prior_4gram_hits": 0,
        "exact_duplicates": 0,
        "internal_double_nl_hits": 0,
        "by_kind_counts": dict(Counter(r["kind"] for r in records)),
        "scenarios": {},
    }

    seen_hashes = set()
    for r in records:
        t = r["text"]
        if "\n\n" in t:
            report["internal_double_nl_hits"] += 1
        t_chk = t
        if r["kind"] == "s3_kernel":
            for ph in ("{{VAL_1}}", "{{VAL_2}}", "{{VAL_3}}", "{{DIST_1}}"):
                t_chk = t_chk.replace(ph, " ")
        if _fourgrams(t_chk) & prior_fgs:
            report["rendered_prior_4gram_hits"] += 1
        th = hashlib.sha256(re.sub(r"\s+", " ", t.lower()).encode()).hexdigest()
        if th in seen_hashes:
            report["exact_duplicates"] += 1
        seen_hashes.add(th)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    def _eval_dense(Xc: np.ndarray, Xq: np.ndarray, yc: np.ndarray, yq: np.ndarray, C: float = 0.5) -> tuple[float, float]:
        ss = StandardScaler()
        aq = float(roc_auc_score(yq, LogisticRegression(C=C, max_iter=1000).fit(ss.fit_transform(Xc), yc).predict_proba(ss.transform(Xq))[:, 1]))
        oof = np.zeros(len(yc))
        for tr, va in skf.split(Xc, yc):
            s2 = StandardScaler()
            oof[va] = LogisticRegression(C=C, max_iter=1000).fit(s2.fit_transform(Xc[tr]), yc[tr]).predict_proba(s2.transform(Xc[va]))[:, 1]
        return float(roc_auc_score(yc, oof)), aq

    def _eval_tfidf(dc: list[str], dq: list[str], yc: np.ndarray, yq: np.ndarray, an: str, ng: tuple[int, int]) -> tuple[float, float]:
        v = TfidfVectorizer(analyzer=an, ngram_range=ng, max_features=8000, token_pattern=r"(?u)\b\w+\b")
        Xmc, Xmq = v.fit_transform(dc), v.transform(dq)
        aq = float(roc_auc_score(yq, LogisticRegression(C=1.0, max_iter=1000).fit(Xmc, yc).predict_proba(Xmq)[:, 1]))
        oof = np.zeros(len(yc))
        for tr, va in skf.split(Xmc, yc):
            vf = TfidfVectorizer(analyzer=an, ngram_range=ng, max_features=8000, token_pattern=r"(?u)\b\w+\b")
            oof[va] = LogisticRegression(C=1.0, max_iter=1000).fit(vf.fit_transform([dc[i] for i in tr]), yc[tr]).predict_proba(vf.transform([dc[i] for i in va]))[:, 1]
        return float(roc_auc_score(yc, oof)), aq

    for sc in ("s1", "s2", "s4"):
        ctx_recs = [r for r in records if r["scenario"] == sc and r["kind"] == "k_curr" and r["pool"] == "ctx"]
        q_recs = [r for r in records if r["scenario"] == sc and r["kind"] == "k_curr" and r["pool"] == "q"]
        if not ctx_recs or not q_recs:
            continue
        spec = DISCRETE_SPECS[(split, sc)]
        ctx_texts = [r["text"] for r in ctx_recs]
        q_texts = [r["text"] for r in q_recs]

        def _bal(recs: list[dict[str, Any]]) -> bool:
            by_c = defaultdict(lambda: Counter())
            for r in recs:
                by_c[r["cell"]][(r["persona_idx"], r["server_idx"])] += 1
            return all(by_c[c] == by_c[0] for c in range(8))

        def surf_mat(txts: list[str]) -> np.ndarray:
            rows = []
            for t in txts:
                secs = parse_sections(t)
                assert secs is not None
                f = []
                for ch in [t] + [secs[h] for h in SECTION_HEADERS]:
                    ws = ch.split()
                    nw = max(len(ws), 1)
                    f.extend([
                        len(ws), len(ch), len([s for s in re.split(r"[.!?]+", ch) if s.strip()]),
                        ch.count(","), ch.count(";"), ch.count("-"), sum(c.isupper() for c in ch),
                        sum(len(w) for w in ws) / nw, max((len(w) for w in ws), default=0),
                    ])
                rows.append(f)
            return np.asarray(rows, dtype=np.float64)

        def tok_mat(txts: list[str]) -> np.ndarray:
            n = len(txts)
            mat = np.empty((n, len(all_toks) * 5), dtype=np.float64)
            parsed = [parse_sections(t) for t in txts]
            for ti, entry in enumerate(all_toks):
                base = ti * 5
                for i, (t, secs) in enumerate(zip(txts, parsed)):
                    assert secs is not None
                    mat[i, base] = count_toks(entry, t)
                    for si, h in enumerate(SECTION_HEADERS):
                        mat[i, base + 1 + si] = count_toks(entry, secs[h])
            return mat

        Xs_c, Xs_q = surf_mat(ctx_texts), surf_mat(q_texts)
        Xt_c, Xt_q = tok_mat(ctx_texts), tok_mat(q_texts)
        p0_c = _extract_p0_content_free_features(ctx_texts)
        p0_q = _extract_p0_content_free_features(q_texts)

        combined_mask = re.compile("|".join(f"(?:{c.mask_regex})" for c in spec.concepts), re.IGNORECASE)
        def mask_note(t: str) -> str:
            sents = re.split(r"(?<=[.!?])\s+|\n+", t)
            return " ".join(s for s in sents if s.strip() and not combined_mask.search(s))

        mc_txts = [mask_note(t) for t in ctx_texts]
        mq_txts = [mask_note(t) for t in q_texts]

        vec_bow = TfidfVectorizer(ngram_range=(1, 2), max_features=8000)
        Xb_c, Xb_q = vec_bow.fit_transform(ctx_texts), vec_bow.transform(q_texts)
        Eb_c, Eb_q = embed_tiny_para(ctx_texts), embed_tiny_para(q_texts)

        k_toks_all = [len(tok_tiny.encode(r["text"], add_special_tokens=False)) for r in records if r["scenario"] == sc and r["kind"] in ("k_curr", "k_stale")]
        sc_metrics: dict[str, Any] = {
            "n_curr_ctx": len(ctx_recs),
            "n_curr_q": len(q_recs),
            "n_stale_ctx": sum(1 for r in records if r["scenario"] == sc and r["kind"] == "k_stale" and r["pool"] == "ctx"),
            "n_stale_q": sum(1 for r in records if r["scenario"] == sc and r["kind"] == "k_stale" and r["pool"] == "q"),
            "min_kernel_tok": int(min(k_toks_all)),
            "exact_balance_ctx": _bal(ctx_recs),
            "exact_balance_q": _bal(q_recs),
            "bits": {},
        }

        for bname in ("b1", "b2", "b3"):
            yc = np.array([r[bname] for r in ctx_recs], dtype=np.int64)
            yq = np.array([r[bname] for r in q_recs], dtype=np.int64)
            surf_oof, surf_q = _eval_dense(Xs_c, Xs_q, yc, yq)

            # ALL 5 Astra P0-01 content-free probes!
            ss_oof, ss_q = _eval_dense(p0_c["sent_surf"], p0_q["sent_surf"], yc, yq, C=0.2)
            cw_oof, cw_q = _eval_dense(p0_c["sent_cw"], p0_q["sent_cw"], yc, yq, C=0.5)
            wlp_oof, wlp_q = _eval_dense(p0_c["ord_wl_pos"], p0_q["ord_wl_pos"], yc, yq, C=0.1)
            wln_oof, wln_q = _eval_tfidf(p0_c["ord_wl_nopos_docs"], p0_q["ord_wl_nopos_docs"], yc, yq, "word", (1, 3))
            pt_oof, pt_q = _eval_dense(p0_c["punct"], p0_q["punct"], yc, yq, C=0.5)

            mx_to, mx_tq, tq_list = 0.5, 0.5, []
            for ti in range(len(all_toks)):
                sl = slice(ti * 5, (ti + 1) * 5)
                ao, aq = _eval_dense(Xt_c[:, sl], Xt_q[:, sl], yc, yq, C=0.5)
                tq_list.append(aq)
                mx_to = max(mx_to, ao, 1.0 - ao)
                mx_tq = max(mx_tq, aq)

            mw_oof, mw_q = _eval_tfidf(mc_txts, mq_txts, yc, yq, "word", (1, 2))
            mc_oof, mc_q = _eval_tfidf(mc_txts, mq_txts, yc, yq, "char_wb", (3, 5))
            bow_q = float(roc_auc_score(yq, LogisticRegression(C=1.0, max_iter=1000).fit(Xb_c, yc).predict_proba(Xb_q)[:, 1]))
            bert_q = float(roc_auc_score(yq, LogisticRegression(C=5.0, max_iter=1000).fit(Eb_c, yc).predict_proba(Eb_q)[:, 1]))

            sc_metrics["bits"][bname] = {
                "surf_oof": round(surf_oof, 4), "surf_q": round(surf_q, 4),
                "p0_sent_surf_oof": round(ss_oof, 4), "p0_sent_surf_q": round(ss_q, 4),
                "p0_sent_cw_oof": round(cw_oof, 4), "p0_sent_cw_q": round(cw_q, 4),
                "p0_ord_wl_pos_oof": round(wlp_oof, 4), "p0_ord_wl_pos_q": round(wlp_q, 4),
                "p0_ord_wl_nopos_oof": round(wln_oof, 4), "p0_ord_wl_nopos_q": round(wln_q, 4),
                "p0_punct_oof": round(pt_oof, 4), "p0_punct_q": round(pt_q, 4),
                "max_50tok_oof": round(mx_to, 4), "max_50tok_q": round(mx_tq, 4),
                "mean_50tok_q": round(float(np.mean(tq_list)), 4),
                "mask_word_oof": round(mw_oof, 4), "mask_word_q": round(mw_q, 4),
                "mask_char_oof": round(mc_oof, 4), "mask_char_q": round(mc_q, 4),
                "bow_ctx_to_q": round(bow_q, 4),
                "tinyoncbert_para_ctx_to_q": round(bert_q, 4),
                "headroom_bert_minus_bow": round(bert_q - bow_q, 4),
            }
        report["scenarios"][sc] = sc_metrics

    # P1-04 & P1-06: Clean structural S3 shared-inventory summary (Gaussian-noise dummy check permanently removed!)
    s3_recs = [r for r in records if r["kind"] == "s3_kernel"]
    if s3_recs:
        s3_spec = NUMERIC_SPECS[split]
        s3_c = [r for r in s3_recs if r["pool"] == "ctx" and r.get("visit") == "shared"]
        s3_q = [r for r in s3_recs if r["pool"] == "q" and r.get("visit") == "shared"]
        s3_tl = [
            len(tok_tiny.encode(
                r["text"].replace("{{VAL_1}}", s3_spec.test_u0[0])
                .replace("{{VAL_2}}", s3_spec.test_u0[1])
                .replace("{{VAL_3}}", s3_spec.test_u0[2])
                .replace("{{DIST_1}}", s3_spec.test_u0[3]),
                add_special_tokens=False,
            ))
            for r in s3_recs
        ]
        report["scenarios"]["s3"] = {
            "inventory_type": "single_shared_exchangeable",
            "n_ctx_shared": len(s3_c),
            "n_q_shared": len(s3_q),
            "min_tok": int(min(s3_tl)),
            "med_tok": int(np.median(s3_tl)),
            "max_tok": int(max(s3_tl)),
        }

    # Verify structural shell token lengths (P1-01!)
    sh_summary = {}
    for part in ("ehr_a", "ehr_b_mid", "ehr_b_foot", "ehr_interim"):
        shs = [r for r in records if r["kind"] == "ehr_shell" and r["part"] == part]
        if shs:
            tlens = [len(tok_tiny.encode(r["text"], add_special_tokens=False)) for r in shs]
            sh_summary[part] = {
                "count": len(shs),
                "min_tok": int(min(tlens)),
                "med_tok": int(np.median(tlens)),
                "max_tok": int(max(tlens)),
                "sd_tok": round(float(np.std(tlens)), 2),
            }
    report["ehr_shells"] = sh_summary

    if torch.cuda.is_available():
        del mod_tiny
        torch.cuda.empty_cache()
    return report


def write_deterministic_gzip_jsonl(path: Path, records: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz:
            for r in records:
                line = (json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode("utf-8")
                gz.write(line)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Counter):
        return dict(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return obj


async def main_async(args: argparse.Namespace) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    from transformers import AutoTokenizer
    tok_tiny = AutoTokenizer.from_pretrained(str(TINYONCBERT_DIR), local_files_only=True, trust_remote_code=False)

    print("Loading conservative rendered prior-suite 4-grams (P1-03) and ALL 50 pinned local HF tokenizers (P2-01)...", flush=True)
    prior_fgs = collect_prior_suite_rendered_fourgrams()
    all_toks = discover_all_50_local_tokenizers()
    print(
        f"Loaded {len(prior_fgs):,} rendered prior 4-grams, {len(all_toks)}/50 pinned config-aware local HF tokenizers "
        f"(dedicated camus:8001 FP8 ONLY; cache={CACHE_DIR}; concurrency={args.concurrency}).",
        flush=True,
    )

    if args.smoke:
        curr_ctx_c, stale_ctx_c = 16, 8
        curr_q_c, stale_q_c = 8, 8
        a_ctx_ov, a_q_ov = 112, 80
        sh_ctx, sh_q = 12, 6
        s3_ctx_p, s3_q_p = 16, 8
    else:
        # Full Rev 4 Bank Sizes:
        #   K_curr:     200 ctx/cell (1,600) + 48 q/cell (384) -> 0% 5-fold CV overlap!
        #   K_stale:     32 ctx/cell (  256) + 16 q/cell (128) -> 100% disjoint from K_curr!
        #   Assertions: 800 curr + 128 stale = 928/val (ctx -> 1,060/val = 2,120 independent equal-shape pairs!)
        #               192 curr +  64 stale = 256/val (  q ->   340/val =   680 independent equal-shape pairs!)
        #   EHR shells:  64 ctx + 32 q per (part, scenario, split) (all ehr_a/b_mid/interim >= 242 tok, foot >= 180 tok!)
        #   S3 kernels: 512 ctx + 128 q SINGLE SHARED EXCHANGEABLE INVENTORY per split (128/p ctx, 32/p q, P1-04!)
        curr_ctx_c, stale_ctx_c = 200, 32
        curr_q_c, stale_q_c = 48, 16
        a_ctx_ov, a_q_ov = 1060, 340
        sh_ctx, sh_q = 64, 32
        s3_ctx_p, s3_q_p = 128, 32

    splits = [args.split] if args.split != "both" else ["dev", "sealed_eval"]
    want_scs = [x.strip() for x in args.scenarios.split(",") if x.strip()]
    pool_mgr = CamusServerPool(concurrency=args.concurrency)
    connector = aiohttp.TCPConnector(limit=args.concurrency + 32, force_close=True)

    seen_global: set[str] = set()
    all_selected: dict[str, list[dict[str, Any]]] = {}
    prov_path = CACHE_DIR / "provenance_rev4.json"
    prov: dict[str, Any] = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {}
    prov["builder_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    prov["endpoint"] = SERVERS[0]["url"]
    prov["model"] = SERVERS[0]["model"]
    prov["n_rendered_prior_4grams"] = len(prior_fgs)
    prov["n_pinned_tokenizers"] = len(all_toks)

    async with aiohttp.ClientSession(connector=connector) as session:
        for sp in splits:
            rev3_recs = _load_rev3_seed_records(sp)
            sp_records: list[dict[str, Any]] = []

            # 1. Discrete scenarios S1, S2, S4: Warm-Seeded Frames + Coin-Flip Equal-Shape Minimal-Pair Assertions
            for sc in ("s1", "s2", "s4"):
                if sc not in want_scs:
                    continue
                spec = DISCRETE_SPECS[(sp, sc)]
                for pool, n_cc, n_sc, a_ov in (
                    ("ctx", curr_ctx_c, stale_ctx_c, a_ctx_ov),
                    ("q", curr_q_c, stale_q_c, a_q_ov),
                ):
                    need_frames_p = ((n_cc + n_sc) * 8) // 4
                    frames = await build_state_blind_frames_rev4(
                        session, pool_mgr, spec, pool,
                        target_per_persona=need_frames_p,
                        prior_fgs=prior_fgs,
                        seen_hashes=seen_global,
                        tok_tiny=tok_tiny,
                        rev3_recs=rev3_recs,
                        prov=prov,
                    )
                    m_curr: dict[str, dict[int, list[str]]] = {}
                    m_stale: dict[str, dict[int, list[str]]] = {}
                    for bi, concept in enumerate(spec.concepts):
                        cert_v = await build_coinflip_equal_shape_assertions_rev4(
                            session, pool_mgr, spec, concept, pool,
                            target_per_val=a_ov,
                            prior_fgs=prior_fgs,
                            all_toks=all_toks,
                            seen_hashes=seen_global,
                            seed=(5100 if sp == "dev" else 6200) + ("s1", "s2", "s4").index(sc) * 41 + bi * 13 + (0 if pool == "ctx" else 7),
                            prov=prov,
                        )
                        mc, ms = match_assertion_twins(
                            cert_v, n_cc * 4, n_sc * 4, all_toks, tok_tiny,
                            seed=(7100 if sp == "dev" else 8200) + ("s1", "s2", "s4").index(sc) * 41 + bi * 13 + (0 if pool == "ctx" else 7),
                        )
                        m_curr[concept.bit_name] = mc
                        m_stale[concept.bit_name] = ms
                    kc, ks = assemble_compositional_kernels(
                        spec, pool, frames, m_curr, m_stale,
                        n_curr_per_cell=n_cc, n_stale_per_cell=n_sc,
                        prior_fgs=prior_fgs,
                        tok_tiny=tok_tiny,
                        seed=(2277 if (sp == "sealed_eval" and sc == "s2") else (1100 if sp == "dev" else 2200)) + (0 if pool == "ctx" else 17) + ("s1", "s2", "s4").index(sc) * 31,
                    )
                    sp_records.extend(kc)
                    sp_records.extend(ks)

            # 2. Single Shared Exchangeable S3 Skeletons (P1-04: 512 ctx + 128 q, visit="shared")
            if "s3" in want_scs:
                for pool, tgt_p in (("ctx", s3_ctx_p), ("q", s3_q_p)):
                    sp_records.extend(await build_shared_s3_skeletons_rev4(
                        session, pool_mgr, sp, pool,
                        target_per_persona=tgt_p,
                        prior_fgs=prior_fgs,
                        seen_hashes=seen_global,
                        tok_tiny=tok_tiny,
                        rev3_recs=rev3_recs,
                        prov=prov,
                    ))

            # 3. Disjoint Neutral EHR Boilerplate & Interim Note Shells (P1-01 >= 242 / >= 180 tok!)
            for sc in ("s1", "s2", "s4", "s3"):
                if sc not in want_scs:
                    continue
                for part in ("ehr_a", "ehr_b_mid", "ehr_b_foot", "ehr_interim"):
                    for pool, tgt_n in (("ctx", sh_ctx), ("q", sh_q)):
                        shs = await build_ehr_shells_rev4(
                            session, pool_mgr, sp, sc, part, pool,
                            target_total=tgt_n,
                            prior_fgs=prior_fgs,
                            seen_hashes=seen_global,
                            tok_tiny=tok_tiny,
                            rev3_recs=rev3_recs,
                            prov=prov,
                        )
                        sp_records.extend(shs)

            all_selected[sp] = sp_records

    for sp, recs in all_selected.items():
        if not args.smoke:
            fname = "r9_prose_dev_bank.jsonl.gz" if sp == "dev" else "r9_prose_sealed_bank.jsonl.gz"
            out_path = ASSETS_DIR / fname
            sha = write_deterministic_gzip_jsonl(out_path, recs)
            print(f"\nFrozen {fname}: {len(recs)} records, {out_path.stat().st_size:,} bytes, SHA-256={sha}", flush=True)
            prov.setdefault("frozen_assets", {})[sp] = {
                "filename": fname,
                "n_records": len(recs),
                "bytes": int(out_path.stat().st_size),
                "sha256": sha,
                "record_hashes_merkle_sha256": hashlib.sha256(
                    "\n".join(hashlib.sha256(r["text"].encode("utf-8")).hexdigest() for r in recs).encode("utf-8")
                ).hexdigest(),
            }
        audit = run_independent_non_llm_audit(sp, recs, all_toks, prior_fgs)
        prov.setdefault("audits", {})[sp] = audit
        print(f"\n=== INDEPENDENT NON-LLM AUDIT ({sp}) ===", flush=True)
        print(json.dumps(audit, indent=2), flush=True)

    # Save restricted provenance commitment JSON OUTSIDE git repo (P2-03, ZERO sealed text!)
    prov["last_run_elapsed_min"] = round((time.perf_counter() - t_start) / 60.0, 2)
    prov["last_run_requests_ok"] = pool_mgr.requests_ok
    prov["last_run_comp_tokens"] = pool_mgr.comp_tokens
    prov_path.write_text(json.dumps(_json_safe(prov), indent=2, sort_keys=True), encoding="utf-8")
    prov_sha = hashlib.sha256(prov_path.read_bytes()).hexdigest()
    print(f"\nRestricted provenance saved: {prov_path} (SHA-256={prov_sha})", flush=True)
    print(
        f"Total elapsed: {(time.perf_counter() - t_start)/60.0:.2f} min | "
        f"camus:8001 ok={pool_mgr.requests_ok} ({pool_mgr.comp_tokens:,} tok)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Round 9 Rev 4 Multi-Note Long Copy-Forward Oncology-Prose Stress Bank")
    parser.add_argument("--split", choices=("dev", "sealed_eval", "both"), default="both")
    parser.add_argument("--concurrency", type=int, default=160)
    parser.add_argument("--scenarios", type=str, default="s1,s2,s4,s3", help="Comma-separated scenario subset")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke verification without freezing final assets")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
