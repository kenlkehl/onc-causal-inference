"""MMAI v23 long-note pan-cancer oncology corpus integration for MultimodalTabularPFN training.

Provides:
  1. Exact patient-disjoint split resolution against TinyOncBERT's curated note cutoff
     (``artifacts/tinyoncbert_6l_384d/work/curated/manifest.json``, ``notes_read = 564,224``),
     isolating the ``37,631`` ``v23`` ``split == "train"`` patients never read by TinyOncBERT
     (``train_unseen``) while keeping ``validation`` (``8,470``) and ``test`` (``8,340``)
     strictly reserved for zero-shot evaluation.
  2. Dual-format ``mmai-clinical-extraction-v4`` structured patient record parsing
     (supporting both consolidated ``patient_records.parquet`` and live checkpoint JSONs in
     ``.n5000_all_nemotron.checkpoints/patient_records/``) with strict train-only clinical
     vocabulary construction (~579 note-verified covariates across demographics, TNM/stage,
     organ-system site, histology, positive & tested-negative biomarkers, prior therapies/agents,
     toxicities, metastatic sites, trajectory events, and procedures).
  3. Streaming one-time frozen ``TinyOncBERT`` sentence pre-embedding cache builder using
     balanced multi-note sentence extraction (``note_sentences_balanced``, cap ``320`` clauses
     across all ~14 notes/patient so late/impression/NGS clauses are never truncated) written
     as memory-mapped fp16 arrays (``< 2 GB`` peak host RAM during build, ``< 20 MB`` at load).
     ``--note-chunk-tokens N`` builds the units as clause-aware chunks of at most ``N``
     tokens (``note_chunks``) encoded without truncation; the manifest records ``N``
     (``0``: clauses), and Stage-3 training refuses a cache whose ``N`` differs from its
     feature preset's ``note_chunk_tokens``. Every note needs a day (``--undated-note-days``,
     default ``error``; ``synthetic_spacing`` gives undated notes the 30-day fill and the
     manifest records the policy).
  4. Fast GPU-accelerated on-the-fly causal study re-equater (``MMAIv23EpisodeStore``) that
     samples within-cancer (65%) or pan-cancer (35%) cohorts, computes strictly context-only
     chunked spherical k-means MaxSim (``< 50 MB`` VRAM), and re-equates diverse causal DGPs
     (sparse clinical, strictly null-HTE, pure-epistatic ``M1 x M2`` / biomarker conjunctions,
     and dense nonlinear surfaces) with optional MCAR & informative/access-collider note
     thinning and note-cadence/burstiness features in both notes-only and hybrid modes.

CLI:
  python -m oci.longitudinal.mmai_v23 prepare --output-dir artifacts/mmai_v23_multimodal_cache
  python -m oci.longitudinal.mmai_v23 rebuild-factors --cache-dir artifacts/mmai_v23_multimodal_cache
  python -m oci.longitudinal.mmai_v23 evaluate --cache-dir artifacts/mmai_v23_multimodal_cache --split validation ...
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from oci.tabular_pfn.prior import (
    PriorConfig,
    _standardize_vec,
)

from .events import (
    LEXICAL_BUCKETS,
    NOTE_CADENCE_SIZE,
    note_cadence_stats,
    note_lexical_vector,
    note_sentences_balanced,
)
from .model import _BIDIRECTIONAL_MODELS, _fit_lexical_basis
from .note_chunks import encode_mask_anchors_lossless, encode_pooled_lossless, make_note_chunker
from .note_numbers import (
    CLINICAL_NUMERIC_FACTOR_NAMES,
    UNDATED_NOTE_DAY_POLICIES,
    NoteNumericStreamData,
    chunk_cohort_notes,
    chunk_number_mentions,
    days_to_event_times,
    encode_masked_number_templates,
    extract_sentence_number_mentions,
    note_clauses_with_notes,
    note_relative_days,
    parse_clinical_numeric_factors_from_notes,
    project_cached_num_km,
    project_dedup_tfidf_from_dense,
)
from .note_types import NOTE_TYPE_VOCABS, RICH_TIMELINE_DIM, rich_timeline_features_from_parts, v23_type_to_canonical

DEFAULT_V23_ROOT = Path("/ksg/kehl_mm_data/mmai/v23/data/no_phi")
DEFAULT_V23_NOTES_PARQUET = (
    DEFAULT_V23_ROOT
    / "synthetic_dataset_n5000_screened_20261106"
    / "patient_summaries"
    / "all_synthetic_notes.parquet"
)
DEFAULT_V23_META_PARQUET = (
    DEFAULT_V23_ROOT
    / "synthetic_dataset_n5000_screened_20261106"
    / "patient_summaries"
    / "synthetic_patient_metadata.parquet"
)
DEFAULT_V23_EXTRACTION_ROOT = DEFAULT_V23_ROOT / "dashboard_synthetic" / "extraction_records"
DEFAULT_TINYONCBERT_MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "artifacts"
    / "tinyoncbert_6l_384d"
    / "work"
    / "curated"
    / "manifest.json"
)
DEFAULT_BACKBONE_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "tinyoncbert_6l_384d"

#: 3 adds the per-note provenance sidecars (``sent_note_local.int16.npy``,
#: ``note_timeline_parts.int32.npy``) that Stream-A note thinning needs.
CACHE_FORMAT_VERSION = 3
#: Columns of ``note_timeline_parts.int32.npy``: event-type index (-1 for other types),
#: word count, and the ISO-date proleptic ordinal (0 when the note is undated).
NOTE_TIMELINE_PARTS_DIM = 3
TIMELINE_META_DIM = 16
#: Random-stream tag of the Stream-A note-day shift (``sample_episode(note_day_shift_gaps=...)``).
NOTE_DAY_SHIFT_RNG_TAG = 6007
TIMELINE_CADENCE_META_DIM = TIMELINE_META_DIM + NOTE_CADENCE_SIZE  # 26
V23_DGP_MODES = ("sparse_clinical", "null_hte", "epistatic_subgroup", "dense_nonlinear")

# Canonical cancer organ-system buckets for realistic within-cancer cohort sampling
CANCER_GROUPS: tuple[str, ...] = (
    "lung",
    "breast",
    "prostate",
    "colorectal",
    "hematologic",
    "pancreas",
    "liver_biliary",
    "gastric_esophageal",
    "ovary_gyn",
    "renal_urothelial",
    "head_neck",
    "cns_brain",
    "melanoma_skin",
    "sarcoma",
    "endocrine_thyroid",
    "other",
)
CANCER_GROUP_TO_ID = {name: idx for idx, name in enumerate(CANCER_GROUPS)}

_CANCER_GROUP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "hematologic",
        re.compile(
            r"\b(?:bone marrow|lymph node|myeloma|leukemia|lymphoma|mds\b|myelodysplastic|"
            r"myeloproliferative|cll\b|aml\b|b-all\b|t-all\b|acute lymphoblastic|cml\b|"
            r"dlbcl\b|follicular|mantle cell|hodgkin|plasma cell)",
            re.I,
        ),
    ),
    (
        "lung",
        re.compile(
            r"\b(?:lung|pulmonary|bronch|hilar|pleura|mesothelioma|nsclc\b|sclc\b|"
            r"(?:right|left)\s+(?:upper|middle|lower)\s+lobe)",
            re.I,
        ),
    ),
    ("breast", re.compile(r"\b(?:breast|mammary|ductal carcinoma|lobular carcinoma)", re.I)),
    ("prostate", re.compile(r"\b(?:prostat|acinar adenocarcinoma|crpc\b|mcrpc\b)", re.I)),
    (
        "colorectal",
        re.compile(r"\b(?:colon|colorectal|rectum|rectal|cecum|sigmoid|appendix|anal\b|anus\b)", re.I),
    ),
    ("pancreas", re.compile(r"\bpancrea", re.I)),
    (
        "liver_biliary",
        re.compile(r"\b(?:liver|hepat|cholangio|biliary|gallbladder|bile duct|hcc\b)", re.I),
    ),
    (
        "gastric_esophageal",
        re.compile(r"\b(?:gastric|stomach|esophag|gastroesophageal|gej\b|small bowel|duoden)", re.I),
    ),
    (
        "ovary_gyn",
        re.compile(r"\b(?:ovar|endometr|uter|cervi[cx]|fallopian|vulva|vagina|peritone)", re.I),
    ),
    (
        "renal_urothelial",
        re.compile(r"\b(?:kidney|renal|bladder|urothel|ureter|testic|penile)", re.I),
    ),
    (
        "head_neck",
        re.compile(
            r"\b(?:tongue|tonsil|oropharyn|laryn|pharyn|oral\b|nasopharyn|salivary|parotid|"
            r"hypopharyn|sinus|head and neck|mandib|buccal|floor of mouth)",
            re.I,
        ),
    ),
    (
        "cns_brain",
        re.compile(
            r"\b(?:brain|glioma|glioblastoma|astrocytoma|oligodendroglioma|meningioma|"
            r"medulloblastoma|cns\b|cerebr|frontal lobe|temporal lobe|parietal lobe|spinal cord)",
            re.I,
        ),
    ),
    (
        "melanoma_skin",
        re.compile(
            r"\b(?:melanoma|skin|cutaneous|basal cell|merkel cell|scalp|dermis)",
            re.I,
        ),
    ),
    (
        "sarcoma",
        re.compile(
            r"\b(?:sarcoma|gist\b|gastrointestinal stromal|osteosarcoma|liposarcoma|leiomyosarcoma|"
            r"synovial|chondrosarcoma|soft tissue)",
            re.I,
        ),
    ),
    (
        "endocrine_thyroid",
        re.compile(r"\b(?:thyroid|adrenal|neuroendocrine|pituitary|parathyroid|pheochromocytoma)", re.I),
    ),
)

_HISTOLOGY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hist_adenocarcinoma", re.compile(r"\badenocarcinoma\b", re.I)),
    ("hist_squamous", re.compile(r"\bsquamous\b", re.I)),
    ("hist_ductal", re.compile(r"\bductal\b", re.I)),
    ("hist_small_cell", re.compile(r"\bsmall cell\b", re.I)),
    ("hist_melanoma", re.compile(r"\bmelanoma\b", re.I)),
    ("hist_hcc", re.compile(r"\bhepatocellular\b", re.I)),
    ("hist_lymphoma", re.compile(r"\blymphoma\b", re.I)),
    ("hist_leukemia", re.compile(r"\bleukemia\b", re.I)),
    ("hist_myeloma", re.compile(r"\b(myeloma|plasma cell)\b", re.I)),
    ("hist_glioma", re.compile(r"\b(glioma|glioblastoma|astrocytoma)\b", re.I)),
    ("hist_sarcoma", re.compile(r"\bsarcoma\b", re.I)),
    ("hist_urothelial", re.compile(r"\b(urothelial|transitional cell)\b", re.I)),
    ("hist_neuroendocrine", re.compile(r"\b(neuroendocrine|carcinoid)\b", re.I)),
    ("hist_serous", re.compile(r"\bserous\b", re.I)),
)

_DRUG_CLASS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "tx_cls_platinum",
        re.compile(r"\b(cisplatin|carboplatin|oxaliplatin)\b", re.I),
    ),
    (
        "tx_cls_immunotherapy",
        re.compile(
            r"\b(pembrolizumab|nivolumab|atezolizumab|durvalumab|ipilimumab|cemiplimab|"
            r"avelumab|tremelimumab|dostarlimab|relatlimab)\b",
            re.I,
        ),
    ),
    (
        "tx_cls_taxane",
        re.compile(r"\b(paclitaxel|docetaxel|nab-paclitaxel|cabazitaxel)\b", re.I),
    ),
    (
        "tx_cls_anti_vegf",
        re.compile(r"\b(bevacizumab|ramucirumab|aflibercept|lenvatinib|cabozantinib|axitinib|sorafenib|sunitinib)\b", re.I),
    ),
    (
        "tx_cls_targeted_tki",
        re.compile(
            r"\b(osimertinib|erlotinib|gefitinib|afatinib|alectinib|lorlatinib|crizotinib|"
            r"dabrafenib|trametinib|vemurafenib|encorafenib|binimetinib|sotorasib|adagrasib|"
            r"imatinib|dasatinib|ibrutinib|acalabrutinib|zanubrutinib|venetoclax|olaparib|"
            r"niraparib|rucaparib|palbociclib|ribociclib|abemaciclib|alpelisib|trastuzumab|"
            r"pertuzumab|tucatinib|lapatinib|cetuximab|panitumumab)\b",
            re.I,
        ),
    ),
    (
        "tx_cls_hormonal",
        re.compile(
            r"\b(tamoxifen|letrozole|anastrozole|exemestane|fulvestrant|leuprolide|"
            r"goserelin|enzalutamide|abiraterone|apalutamide|darolutamide|bicalutamide)\b",
            re.I,
        ),
    ),
    (
        "tx_cls_anthracycline",
        re.compile(r"\b(doxorubicin|epirubicin|daunorubicin|idarubicin)\b", re.I),
    ),
    (
        "tx_cls_fluoropyrimidine",
        re.compile(r"\b(fluorouracil|5-fu|5fu|capecitabine|leucovorin|folfox|folfiri|folfirinox)\b", re.I),
    ),
    (
        "tx_cls_antimetabolite",
        re.compile(r"\b(gemcitabine|pemetrexed|methotrexate|cytarabine|azacitidine|decitabine)\b", re.I),
    ),
    (
        "tx_cls_alkylator",
        re.compile(r"\b(cyclophosphamide|ifosfamide|temozolomide|bendamustine|melphalan|lomustine)\b", re.I),
    ),
)

_AGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bage\s*[:=]\s*(\d{2,3})(?:\s*(?:years?|yo|y/o|yrs?))?\b", re.I),
    re.compile(r"\baged?\s+(\d{2,3})\s*(?:years?|yo|y/o)\b", re.I),
    re.compile(r"\b(\d{2,3})\s*-\s*year\s*-\s*old\b", re.I),
    re.compile(r"\b(\d{2,3})\s*(?:yo|y/o)\s+(?:male|female|man|woman|patient)\b", re.I),
)
_SEX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:sex|gender)\s*[:=]\s*(female|male)\b", re.I),
    re.compile(r"\b\d{2,3}\s*-\s*year\s*-\s*old\s+(female|male|woman|man)\b", re.I),
    re.compile(r"\bthe patient is a\s+(female|male)\b", re.I),
)

_STAGE_NUM_RE = re.compile(r"\b(?:stage\s*)?(iv|iii|ii|i|0|4|3|2|1)[a-c]?\b", re.I)
_ROMAN_STAGE = {"0": 0.0, "i": 1.0, "1": 1.0, "ii": 2.0, "2": 2.0, "iii": 3.0, "3": 3.0, "iv": 4.0, "4": 4.0}
_T_CAT_RE = re.compile(r"\b[cpyr]*t([0-4])\b|\b[cpyr]*t([0-4])[a-d]\b", re.I)
_N_CAT_RE = re.compile(r"\b[cpyr]*n([0-3])\b|\b[cpyr]*n([0-3])[a-c]\b", re.I)
_M_CAT_RE = re.compile(r"\b[cpyr]*m(1)[a-c]?\b", re.I)
_HIGH_GRADE_RE = re.compile(r"\b(high[\s-]*grade|poorly differentiated|grade\s*[34]|grade\s*iii|grade\s*iv|undifferentiated)\b", re.I)
_TOX_GRADE_RE = re.compile(r"\b(?:grade|gr\.?)\s*([1-5])\b", re.I)
_BIO_CLEAN_RE = re.compile(r"[^A-Z0-9+-]+")
_EVENT_TYPES_ORDER = ("clinical_note", "imaging_report", "pathology_report", "ngs_report")

_TOXICITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tox_fatigue", re.compile(r"\b(fatigue|asthenia|malaise|lethargy)\b", re.I)),
    ("tox_nausea_vomiting", re.compile(r"\b(nausea|vomit|emesis)\b", re.I)),
    ("tox_neutropenia", re.compile(r"\b(neutropeni|agranulocyt|anc\b|leukopeni)", re.I)),
    ("tox_neuropathy", re.compile(r"\b(neuropath|paresthesi|numbness|tingling)\b", re.I)),
    ("tox_diarrhea", re.compile(r"\b(diarrhea|colitis)\b", re.I)),
    ("tox_thrombocytopenia", re.compile(r"\b(thrombocytopeni|low platelet)", re.I)),
    ("tox_anemia", re.compile(r"\b(anemi|low hemoglobin)\b", re.I)),
    ("tox_rash_dermatitis", re.compile(r"\b(rash|dermatit|prurit|skin toxic|hand[\s-]*foot|palmar[\s-]*plantar)", re.I)),
    ("tox_mucositis_stomatitis", re.compile(r"\b(mucositi|stomatiti|oral ulcer|esophagiti)", re.I)),
    ("tox_hepatotoxicity", re.compile(r"\b(hepatotox|transaminit|hepatiti|elevated\s+(?:ast|alt|liver|bilirubin))", re.I)),
    ("tox_nephrotoxicity", re.compile(r"\b(nephrotox|acute kidney|renal\s+(?:impair|insuff|fail|injur)|elevated creatinine)", re.I)),
    ("tox_pneumonitis", re.compile(r"\b(pneumoniti|interstitial lung|pulmonary toxic)", re.I)),
    ("tox_thyroid_endocrine", re.compile(r"\b(hypothyroid|hyperthyroid|thyroiditi|adrenal insuff|hypophysiti|endocrin)", re.I)),
    ("tox_cardiotoxicity", re.compile(r"\b(cardiotox|myocarditi|heart failure|lvef|qtc|arrhythmi|hypertension)", re.I)),
    ("tox_infection_febrile", re.compile(r"\b(febrile|sepsis|infection|pneumonia|bacteremi|fever)", re.I)),
    ("tox_constipation", re.compile(r"\b(constipat|ileus)\b", re.I)),
    ("tox_anorexia_weight", re.compile(r"\b(anorexi|decreased appetite|weight loss|cachexi)\b", re.I)),
    ("tox_pain_myalgia", re.compile(r"\b(myalgi|arthralgi|bone pain|pain)\b", re.I)),
    ("tox_alopecia", re.compile(r"\b(alopeci|hair loss)\b", re.I)),
)

_MET_SITE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("met_bone", re.compile(r"\b(bone|osseous|skeletal|vertebr|spine|rib|pelvi[cs])\s+(?:met|lesion|involv|disease)|metasta\w*\s+to\s+(?:the\s+)?(?:bone|spine|skeleton)", re.I)),
    ("met_liver", re.compile(r"\b(liver|hepatic)\s+(?:met|lesion|mass|involv|disease)|metasta\w*\s+to\s+(?:the\s+)?liver", re.I)),
    ("met_lung", re.compile(r"\b(lung|pulmonary)\s+(?:met|nodule|lesion|disease)|metasta\w*\s+to\s+(?:the\s+)?lung", re.I)),
    ("met_brain_cns", re.compile(r"\b(brain|cerebral|intracranial|leptomeningeal|cns)\s+(?:met|lesion|disease|involv)|metasta\w*\s+to\s+(?:the\s+)?brain", re.I)),
    ("met_lymph_node", re.compile(r"\b(lymph node|nodal|lymphadenopath|mediastinal|retroperitoneal|supraclavicular)\s+(?:met|involv|disease|enlarg)", re.I)),
    ("met_pleural", re.compile(r"\b(pleura|pleural effusion|pleural\s+met)", re.I)),
    ("met_peritoneal", re.compile(r"\b(peritone|omental|carcinomatosis|ascites)", re.I)),
    ("met_adrenal", re.compile(r"\b(adrenal)\s+(?:met|lesion|mass|nodule)", re.I)),
    ("met_soft_tissue", re.compile(r"\b(soft tissue|subcutaneous|muscle|distant skin)\s+(?:met|lesion)", re.I)),
    ("met_marrow", re.compile(r"\b(bone marrow)\s+(?:involv|met|infiltrat)", re.I)),
)


# ==============================================================================
# 1. EXACT TINYONCBERT-DISJOINT SPLIT RESOLUTION
# ==============================================================================
def load_tinyoncbert_notes_cutoff(manifest_path: str | Path | None = DEFAULT_TINYONCBERT_MANIFEST) -> int:
    """Read exact ``notes_read`` cutoff from TinyOncBERT's curation ``manifest.json``."""
    if manifest_path is None:
        return 0
    p = Path(manifest_path)
    if not p.is_file():
        return 0
    data = json.loads(p.read_text(encoding="utf-8"))
    return int(data.get("notes_read", 0))


def resolve_v23_splits(
    notes_parquet: str | Path,
    meta_parquet: str | Path | None = None,
    *,
    tinyoncbert_notes_cutoff: int | None = None,
    tinyoncbert_manifest: str | Path | None = DEFAULT_TINYONCBERT_MANIFEST,
) -> dict[str, Any]:
    """Resolve exact patient splits ensuring zero overlap with TinyOncBERT's training notes.

    Because ``oci.longitudinal.tinyoncbert`` streamed ``all_synthetic_notes.parquet``
    sequentially from row group 0 and stopped after ``notes_read`` rows (564,224), any
    ``patient_id`` appearing in rows ``[0, cutoff)`` is placed into ``train_seen`` (or
    flagged if non-train) so ``train_unseen`` contains strictly ``split == "train"``
    patients with **zero** notes ever read by TinyOncBERT.
    """
    notes_pq = Path(notes_parquet)
    cutoff = (
        int(tinyoncbert_notes_cutoff)
        if tinyoncbert_notes_cutoff is not None
        else load_tinyoncbert_notes_cutoff(tinyoncbert_manifest)
    )

    pf = pq.ParquetFile(notes_pq)
    cols = pf.schema_arrow.names
    read_cols = ["patient_id"] + (["split"] if "split" in cols else [])
    tbl = pf.read(columns=read_cols)
    pids = tbl["patient_id"].to_pylist()
    note_splits = tbl["split"].to_pylist() if "split" in read_cols else ["train"] * len(pids)

    note_counts: Counter[str] = Counter(pids)
    pid_to_split: dict[str, str] = {}
    if meta_parquet is not None and Path(meta_parquet).is_file():
        mtbl = pq.read_table(meta_parquet, columns=["patient_id", "split"])
        for pid, sp in zip(mtbl["patient_id"].to_pylist(), mtbl["split"].to_pylist()):
            pid_to_split[str(pid)] = str(sp)
    for pid, sp in zip(pids, note_splits):
        pid_s = str(pid)
        if pid_s not in pid_to_split:
            pid_to_split[pid_s] = str(sp)

    eff_cutoff = max(0, min(cutoff, len(pids)))
    seen_any_pids = {str(p) for p in pids[:eff_cutoff]}
    seen_train_notes = sum(1 for sp in note_splits[:eff_cutoff] if str(sp) == "train")

    splits: dict[str, set[str]] = {
        "train_unseen": set(),
        "train_seen": set(),
        "validation": set(),
        "test": set(),
    }
    for pid in note_counts:
        pid_s = str(pid)
        sp = pid_to_split.get(pid_s, "train")
        if sp == "train":
            if eff_cutoff > 0 and pid_s in seen_any_pids:
                splits["train_seen"].add(pid_s)
            else:
                splits["train_unseen"].add(pid_s)
        elif sp in ("validation", "val"):
            splits["validation"].add(pid_s)
        elif sp == "test":
            splits["test"].add(pid_s)
        else:
            # Unknown split string defaults conservatively out of train_unseen
            splits.setdefault(sp, set()).add(pid_s)

    return {
        "splits": splits,
        "note_counts": dict(note_counts),
        "total_notes": len(pids),
        "tinyoncbert_notes_cutoff": eff_cutoff,
        "tinyoncbert_train_notes_before_cutoff": seen_train_notes,
        "counts": {k: len(v) for k, v in splits.items()},
    }


# ==============================================================================
# 2. MMAI-CLINICAL-EXTRACTION-V4 PARSER & TRAIN-ONLY FACTOR FEATURIZER
# ==============================================================================
def _normalize_extraction_items(raw_obj: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Normalize both ``patient_records.parquet`` and checkpoint JSON extraction formats."""
    domains = ("diagnoses", "biomarkers", "treatments", "events", "procedures")
    src = None
    if isinstance(raw_obj.get("items"), dict):
        src = raw_obj["items"]
    elif isinstance(raw_obj.get("state"), dict):
        src = raw_obj["state"]
    elif isinstance(raw_obj.get("record"), dict):
        return _normalize_extraction_items(raw_obj["record"])
    out: dict[str, list[dict[str, Any]]] = {d: [] for d in domains}
    if not isinstance(src, dict):
        return out
    for dom in domains:
        lst = src.get(dom) or ()
        norm_list: list[dict[str, Any]] = []
        for entry in lst:
            if not isinstance(entry, dict):
                continue
            fields = entry.get("fields")
            norm_list.append(fields if isinstance(fields, dict) else entry)
        out[dom] = norm_list
    return out


def _resolve_extraction_source(extraction_source: str | Path) -> tuple[str, Path]:
    """Resolve ``extraction_source`` to ``('parquet', path)`` or ``('checkpoint_dir', path)``."""
    p = Path(extraction_source)
    if p.is_file() and p.suffix == ".parquet":
        return "parquet", p
    if p.is_dir():
        for cand in (
            p / "patient_records.parquet",
            p / "n5000_all_nemotron" / "patient_records.parquet",
        ):
            if cand.is_file():
                return "parquet", cand
        for cand in (
            p / ".n5000_all_nemotron.checkpoints" / "patient_records",
            p / "patient_records",
            p,
        ):
            if cand.is_dir() and any(cand.glob("*.json")):
                return "checkpoint_dir", cand
    raise FileNotFoundError(
        f"Could not find patient_records.parquet or patient checkpoint JSONs under {p}"
    )


def load_v23_extraction_records(
    extraction_source: str | Path,
    target_pids: set[str] | None = None,
    *,
    allow_partial: bool = False,
    num_threads: int = 16,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Load patient-level ``mmai-clinical-extraction-v4`` items keyed by ``patient_id``."""
    kind, resolved = _resolve_extraction_source(extraction_source)
    allowed = {"complete", "partial"} if allow_partial else {"complete"}
    records: dict[str, dict[str, list[dict[str, Any]]]] = {}

    if kind == "parquet":
        tbl = pq.read_table(
            resolved, columns=["patient_id", "extraction_status", "record_json"]
        )
        for pid, status, rec_json in zip(
            tbl["patient_id"].to_pylist(),
            tbl["extraction_status"].to_pylist(),
            tbl["record_json"].to_pylist(),
        ):
            pid_s = str(pid)
            if target_pids is not None and pid_s not in target_pids:
                continue
            if str(status or "").lower() not in allowed:
                continue
            if not rec_json:
                continue
            try:
                obj = json.loads(rec_json)
            except Exception:
                continue
            records[pid_s] = _normalize_extraction_items(obj)
        return records

    # Checkpoint directory of per-patient JSON files
    json_files = sorted(resolved.glob("*.json"))

    def _read_one(fpath: Path):
        try:
            obj = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception:
            return None
        pid_s = str(obj.get("patient_id") or "")
        if not pid_s:
            return None
        if target_pids is not None and pid_s not in target_pids:
            return None
        status = str(obj.get("status") or obj.get("extraction_status") or "").lower()
        if status not in allowed:
            return None
        if not allow_partial and obj.get("chunk_count") is not None and obj.get("next_chunk") is not None:
            if int(obj["next_chunk"]) < int(obj["chunk_count"]):
                return None
        return pid_s, _normalize_extraction_items(obj)

    workers = max(1, min(int(num_threads), len(json_files) or 1))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_read_one, json_files, chunksize=64):
            if res is not None:
                records[res[0]] = res[1]
    return records


def _clean_biomarker_name(name: Any) -> str:
    raw = str(name or "").upper().strip()
    if not raw:
        return ""
    # Normalize common clinical aliases to prevent redundant duplicate factors
    if raw in ("PDL1", "PD-L1", "CD274", "PD-L1 (CD274)", "PDL-1"):
        return "PD-L1"
    if raw in ("ERBB2", "HER-2", "HER2/NEU", "HER2", "HER-2/NEU"):
        return "HER2"
    if raw in ("KI67", "KI-67", "MKI67", "KI 67"):
        return "KI-67"
    if raw in ("MSI-H", "MSI", "MMR", "DMMR", "MICROSATELLITE INSTABILITY"):
        return "MSI"
    if raw in ("ESR1", "ER", "ESTROGEN RECEPTOR", "ESTROGEN RECEPTOR (ER)", "ESTROGEN_RECEPTOR_ER"):
        return "ER"
    if raw in ("PGR", "PR", "PROGESTERONE RECEPTOR", "PROGESTERONE RECEPTOR (PR)", "PROGESTERONE_RECEPTOR_PR"):
        return "PR"
    if raw in ("P53", "TP53"):
        return "TP53"
    if raw in ("TMB", "TUMOR MUTATIONAL BURDEN", "TUMOR MUTATION BURDEN"):
        return "TMB"
    cleaned = _BIO_CLEAN_RE.sub("_", raw).strip("_")
    if cleaned in ("ESTROGEN_RECEPTOR_ER", "ESTROGEN_RECEPTOR"):
        return "ER"
    if cleaned in ("PROGESTERONE_RECEPTOR_PR", "PROGESTERONE_RECEPTOR"):
        return "PR"
    if cleaned in ("P53",):
        return "TP53"
    return cleaned[:24]


def _clean_agent_name(agent: Any) -> str:
    s = re.sub(r"[^a-z0-9-]+", "_", str(agent or "").lower().strip()).strip("_")
    if s in ("5-fluorouracil", "5_fluorouracil", "5-fu", "5_fu", "5fu"):
        return "fluorouracil"
    return s[:28]


def _classify_cancer_group(items: dict[str, list[dict[str, Any]]]) -> str:
    blobs: list[str] = []
    for d in items.get("diagnoses") or ():
        blobs.append(str(d.get("primary_site") or ""))
        blobs.append(str(d.get("histology") or ""))
    for ev in items.get("events") or ():
        if str(ev.get("event_type") or "").lower() == "initial_diagnosis":
            blobs.append(str(ev.get("description") or ""))
    text = " ".join(blobs)
    for group_name, pat in _CANCER_GROUP_PATTERNS:
        if pat.search(text):
            return group_name
    return "other"


def parse_demographics_from_notes(notes: list[dict[str, Any]]) -> tuple[float, float]:
    """Parse ``(age_years, sex_female)`` from pretreatment note headers (NaN if absent)."""
    age_val = float("nan")
    sex_val = float("nan")
    for note in notes:
        head = str(note.get("text") or "")[:450]
        if not head:
            continue
        if math.isnan(age_val):
            for pat in _AGE_PATTERNS:
                m = pat.search(head)
                if m:
                    v = float(m.group(1))
                    if 18.0 <= v <= 105.0:
                        age_val = v
                        break
        if math.isnan(sex_val):
            for pat in _SEX_PATTERNS:
                m = pat.search(head)
                if m:
                    tok = m.group(1).lower()
                    sex_val = 1.0 if tok in ("female", "woman") else 0.0
                    break
        if (not math.isnan(age_val)) and (not math.isnan(sex_val)):
            break
    return age_val, sex_val


def _parse_iso_day(date_val: Any) -> float | None:
    if not date_val:
        return None
    s = str(date_val).strip()[:10]
    try:
        dt = datetime.strptime(s, "%Y-%m-%d")
        return float(dt.toordinal())
    except Exception:
        return None


def _note_event_type_index(note: dict[str, Any]) -> int:
    """Index of ``note['event_type']`` in ``_EVENT_TYPES_ORDER`` (``-1`` for any other type)."""
    et = str(note.get("event_type") or "").lower()
    for i, ref in enumerate(_EVENT_TYPES_ORDER):
        if et == ref:
            return i
    return -1


def _note_iso_days(notes: list[dict[str, Any]]) -> list[float]:
    """Proleptic ordinal days of the notes with an ISO ``date`` (undated notes are skipped)."""
    days: list[float] = []
    for n in notes:
        d = _parse_iso_day(n.get("date"))
        if d is not None:
            days.append(d)
    return days


def _timeline_features_from_parts(
    type_index: list[int], words: list[int], days: list[float]
) -> np.ndarray:
    """16 timeline features from per-note event-type indices, word counts, and dated days.

    ``days`` holds one value per dated note on any common origin (the features use only
    differences from the latest day), so ISO ordinals and days relative to the index give
    the same result.
    """
    n_notes = len(type_index)
    if n_notes == 0:
        return np.zeros(TIMELINE_META_DIM, dtype=np.float32)

    type_counts = [0, 0, 0, 0]
    for t in type_index:
        if 0 <= int(t) < len(type_counts):
            type_counts[int(t)] += 1

    w_arr = np.asarray(words, dtype=np.float64)
    if days:
        max_d = max(days)
        min_d = min(days)
        span_days = max(0.0, max_d - min_d)
        n_last_90 = sum(1 for d in days if (max_d - d) <= 90.0)
        n_last_180 = sum(1 for d in days if (max_d - d) <= 180.0)
    else:
        span_days = 0.0
        n_last_90 = 0
        n_last_180 = 0

    inv_n = 1.0 / max(n_notes, 1)
    feats = [
        math.log1p(n_notes),
        math.log1p(type_counts[0]),
        math.log1p(type_counts[1]),
        math.log1p(type_counts[2]),
        math.log1p(type_counts[3]),
        type_counts[0] * inv_n,
        type_counts[1] * inv_n,
        type_counts[2] * inv_n,
        type_counts[3] * inv_n,
        math.log1p(span_days),
        math.log1p(n_last_90),
        math.log1p(n_last_180),
        math.log1p(float(w_arr.mean())),
        math.log1p(float(w_arr.std())),
        math.log1p(float(w_arr.max())),
        math.log1p(float(w_arr.sum())),
    ]
    return np.asarray(feats, dtype=np.float32)


def extract_note_timeline_features(
    notes: list[dict[str, Any]], *, use_day_from_index: bool = False, undated_note_days: str = "error"
) -> np.ndarray:
    """Compute 16 safe operational chart-timeline features (zero clinical/oracle leakage).

    Columns 9-11 (span, notes in the last 90 and 180 days) read note days. By default
    (``use_day_from_index=False``) only ISO ``date`` fields count, so notes that carry only
    ``day_from_index`` give zeros there. ``use_day_from_index=True`` (the
    ``multimodal_presence_2026-12-09`` feature preset) reads the days of
    :func:`note_numbers.note_relative_days`: every note's ``day_from_index``, or every note's
    ISO date, with ``undated_note_days`` (``note_numbers.compute_note_days``'s ``undated``
    policy) deciding records with notes without a usable day.
    """
    if len(notes) == 0:
        return np.zeros(TIMELINE_META_DIM, dtype=np.float32)
    type_index = [_note_event_type_index(n) for n in notes]
    words = [len(str(n.get("text") or "").split()) for n in notes]
    days = note_relative_days(notes, undated=undated_note_days) if use_day_from_index else _note_iso_days(notes)
    return _timeline_features_from_parts(type_index, words, days)


def extract_note_timeline_and_cadence_features(
    notes: list[dict[str, Any]],
    numeric_mention_count: int = 0,
    *,
    use_day_from_index: bool = True,
    undated_note_days: str = "error",
) -> np.ndarray:
    """Compute 26-d note timeline + burstiness/cadence/dropoff features.

    The 10 cadence columns always use :func:`note_numbers.note_relative_days` (with the
    ``undated_note_days`` policy); ``use_day_from_index`` applies to the 16 timeline columns
    (see :func:`extract_note_timeline_features`).
    """
    base16 = extract_note_timeline_features(
        notes, use_day_from_index=use_day_from_index, undated_note_days=undated_note_days
    )
    days = note_relative_days(notes, undated=undated_note_days)
    cad10 = np.asarray(
        note_cadence_stats(days, numeric_mention_count=numeric_mention_count), dtype=np.float32
    )
    return np.concatenate([base16, cad10], axis=0)


def _most_frequent(counts: Counter[str], top_k: int, min_count: int) -> list[str]:
    """The ``top_k`` most frequent names with at least ``min_count`` patients, ties broken by name, so the
    vocabulary does not depend on the order the records were loaded in."""

    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top_k]
    return [name for name, count in ranked if count >= min_count]


def fit_v23_factor_vocab(
    train_records: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    top_k_biomarkers: int = 250,
    top_k_neg_biomarkers: int = 100,
    top_k_agents: int = 100,
    min_count: int = 10,
) -> dict[str, Any]:
    """Fit expanded (~580-factor) clinical vocabulary strictly on the training split."""
    bio_pos_cnt: Counter[str] = Counter()
    bio_neg_cnt: Counter[str] = Counter()
    agent_cnt: Counter[str] = Counter()
    eff_min = max(2, min(min_count, max(2, len(train_records) // 25)))

    for items in train_records.values():
        seen_bp: set[str] = set()
        seen_bn: set[str] = set()
        for b in items.get("biomarkers") or ():
            bname = _clean_biomarker_name(b.get("biomarker"))
            res = str(b.get("result") or "").lower().strip()
            if not bname:
                continue
            if res == "positive" and bname not in seen_bp:
                bio_pos_cnt[bname] += 1
                seen_bp.add(bname)
            elif res == "negative" and bname not in seen_bn:
                bio_neg_cnt[bname] += 1
                seen_bn.add(bname)
        seen_a: set[str] = set()
        for t in items.get("treatments") or ():
            for ag in t.get("agents") or ():
                aname = _clean_agent_name(ag)
                if aname and aname not in seen_a:
                    agent_cnt[aname] += 1
                    seen_a.add(aname)

    biomarkers = _most_frequent(bio_pos_cnt, top_k_biomarkers, eff_min)
    neg_biomarkers = _most_frequent(bio_neg_cnt, top_k_neg_biomarkers, eff_min)
    agents = _most_frequent(agent_cnt, top_k_agents, eff_min)

    names: list[str] = []
    is_binary: list[bool] = []

    def _add(name: str, binary: bool):
        names.append(name)
        is_binary.append(binary)

    # Demographics (2 — ALWAYS columns 0 & 1 so rebuild-factors preserves note-parsed values!)
    _add("demo_age", False)
    _add("demo_sex_female", True)
    # Diagnosis & TNM staging (11)
    _add("diag_stage_ordinal", False)
    _add("diag_stage_iv_metastatic", True)
    _add("diag_high_grade", True)
    _add("diag_count", False)
    _add("diag_t_ordinal", False)
    _add("diag_t34_locally_advanced", True)
    _add("diag_n_ordinal", False)
    _add("diag_n_positive", True)
    _add("diag_m_distant", True)
    _add("diag_localized_extent", True)
    _add("diag_regional_extent", True)
    # Cancer organ groups (15 — all except 'other')
    for cg in CANCER_GROUPS[:-1]:
        _add(f"site_{cg}", True)
    # Histologies (14)
    for hname, _ in _HISTOLOGY_PATTERNS:
        _add(hname, True)
    # Aggregate biomarker summary & alteration classes (12)
    _add("bio_n_tested", False)
    _add("bio_n_positive", False)
    _add("bio_n_negative", False)
    _add("bio_has_ngs", True)
    _add("bio_has_ihc", True)
    _add("bio_has_fish_pcr", True)
    _add("bio_has_amplification", True)
    _add("bio_has_deletion_loss", True)
    _add("bio_has_fusion", True)
    _add("bio_has_msi_high", True)
    _add("bio_has_mss", True)
    _add("bio_has_germline", True)
    # Specific positive biomarkers (up to 250) + tested-negative biomarkers (up to 100)
    for bname in biomarkers:
        _add(f"bio_{bname}_pos", True)
    for bname in neg_biomarkers:
        _add(f"bio_{bname}_neg", True)
    # Treatment summary, setting, best response, end reason (19)
    _add("tx_count", False)
    _add("tx_max_line", False)
    _add("tx_had_systemic", True)
    _add("tx_had_surgery", True)
    _add("tx_had_radiation", True)
    _add("tx_had_transplant", True)
    _add("tx_set_metastatic", True)
    _add("tx_set_definitive", True)
    _add("tx_set_adjuvant", True)
    _add("tx_set_neoadjuvant", True)
    _add("tx_set_maintenance", True)
    _add("tx_resp_cr", True)
    _add("tx_resp_pr", True)
    _add("tx_resp_sd", True)
    _add("tx_resp_pd", True)
    _add("tx_end_progression", True)
    _add("tx_end_toxicity", True)
    _add("tx_end_completed", True)
    _add("tx_active_ongoing", True)
    # Drug classes (10) + specific agents (up to 100)
    for cname, _ in _DRUG_CLASS_PATTERNS:
        _add(cname, True)
    for aname in agents:
        _add(f"agent_{aname}", True)
    # Treatment toxicities summary (3) + canonical toxicity families (19)
    _add("tox_count", False)
    _add("tox_any_grade2_plus", True)
    _add("tox_any_grade3_plus", True)
    for tname, _ in _TOXICITY_PATTERNS:
        _add(tname, True)
    # Trajectory events (7) + metastatic organ sites (10)
    _add("ev_had_progression", True)
    _add("ev_n_progressions", False)
    _add("ev_had_remission", True)
    _add("ev_had_new_metastasis", True)
    _add("ev_had_recurrence", True)
    _add("ev_had_hospitalization", True)
    _add("ev_had_hospice", True)
    for mname, _ in _MET_SITE_PATTERNS:
        _add(mname, True)
    # Procedures (7)
    _add("proc_count", False)
    _add("proc_had_resection", True)
    _add("proc_had_bone_marrow", True)
    _add("proc_had_biopsy", True)
    _add("proc_had_cytology", True)
    _add("proc_had_blood_liquid", True)
    _add("proc_had_malignant_specimen", True)
    # Continuous note-verified clinical measurements & longitudinal deltas (29, non-binary)
    for cname in CLINICAL_NUMERIC_FACTOR_NAMES:
        _add(cname, False)

    return {
        "biomarkers": biomarkers,
        "neg_biomarkers": neg_biomarkers,
        "agents": agents,
        "clinical_numeric_names": list(CLINICAL_NUMERIC_FACTOR_NAMES),
        "factor_names": names,
        "factor_is_binary": is_binary,
    }


def featurize_v23_patient(
    items: dict[str, list[dict[str, Any]]],
    vocab: dict[str, Any],
    *,
    age_years: float = float("nan"),
    sex_female: float = float("nan"),
    note_numeric_factors: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Convert one patient's ``mmai-clinical-extraction-v4`` record into a float32 factor vector."""
    biomarkers = vocab["biomarkers"]
    neg_biomarkers = vocab.get("neg_biomarkers") or []
    agents = vocab["agents"]
    bio_idx = {b: i for i, b in enumerate(biomarkers)}
    neg_bio_idx = {b: i for i, b in enumerate(neg_biomarkers)}
    agent_idx = {a: i for i, a in enumerate(agents)}

    diags = items.get("diagnoses") or ()
    bios = items.get("biomarkers") or ()
    txs = items.get("treatments") or ()
    evs = items.get("events") or ()
    procs = items.get("procedures") or ()

    # Staging, TNM, & diagnosis attributes
    stage_vals: list[float] = []
    t_vals: list[float] = []
    n_vals: list[float] = []
    stage_iv = high_grade = m_distant = loc_ext = reg_ext = 0.0
    hist_blob_parts: list[str] = []
    met_blob_parts: list[str] = []
    for d in diags:
        st_raw = str(d.get("stage_group") or d.get("stage") or "").strip()
        m_st = _STAGE_NUM_RE.search(st_raw)
        if m_st:
            sv = _ROMAN_STAGE.get(m_st.group(1).lower())
            if sv is not None:
                stage_vals.append(sv)
                if sv >= 4.0:
                    stage_iv = 1.0
        t_raw = str(d.get("t_category") or "").strip()
        m_t = _T_CAT_RE.search(t_raw)
        if m_t:
            t_vals.append(float(m_t.group(1) or m_t.group(2)))
        n_raw = str(d.get("n_category") or "").strip()
        m_n = _N_CAT_RE.search(n_raw)
        if m_n:
            n_vals.append(float(m_n.group(1) or m_n.group(2)))
        m_raw = str(d.get("m_category") or "").strip()
        if _M_CAT_RE.search(m_raw):
            m_distant = 1.0
            stage_iv = 1.0
        ext = str(d.get("extent_at_diagnosis") or "").lower()
        if "metast" in ext or "distant" in ext:
            stage_iv = 1.0
            m_distant = 1.0
        if "local" in ext:
            loc_ext = 1.0
        if "region" in ext or "nodal" in ext:
            reg_ext = 1.0
        gr = f"{d.get('grade') or ''} {d.get('histology') or ''}"
        if _HIGH_GRADE_RE.search(gr):
            high_grade = 1.0
        hist_blob_parts.append(str(d.get("histology") or ""))
        met_blob_parts.append(str(d.get("extent_at_diagnosis") or ""))

    stage_ord = max(stage_vals) if stage_vals else (4.0 if stage_iv > 0.5 else float("nan"))
    t_ord = max(t_vals) if t_vals else float("nan")
    t34_flag = 1.0 if (t_vals and max(t_vals) >= 3.0) else 0.0
    n_ord = max(n_vals) if n_vals else float("nan")
    n_pos_flag = 1.0 if (n_vals and max(n_vals) >= 1.0) else 0.0
    cancer_group = _classify_cancer_group(items)
    cg_id = CANCER_GROUP_TO_ID[cancer_group]
    hist_blob = " ".join(hist_blob_parts)

    # Biomarkers (positive, tested-negative, assay methods, & alteration classes)
    bio_vec = np.zeros(len(biomarkers), dtype=np.float32)
    neg_bio_vec = np.zeros(len(neg_biomarkers), dtype=np.float32)
    n_bio_pos = n_bio_neg = 0
    has_ngs = has_ihc = has_fish_pcr = 0.0
    has_amp = has_del = has_fus = has_msih = has_mss = has_germ = 0.0
    for b in bios:
        meth = str(b.get("method") or "").lower()
        if "ngs" in meth or "seq" in meth:
            has_ngs = 1.0
        if "ihc" in meth or "immuno" in meth:
            has_ihc = 1.0
        if "fish" in meth or "pcr" in meth or "ish" in meth or "flow" in meth:
            has_fish_pcr = 1.0
        alt = f"{b.get('alteration') or ''} {b.get('value') or ''}".lower()
        if "amplif" in alt or "gain" in alt:
            has_amp = 1.0
        if "delet" in alt or "loss" in alt:
            has_del = 1.0
        if "fusion" in alt or "rearrang" in alt or "translocat" in alt:
            has_fus = 1.0
        if "msi-h" in alt or "msi high" in alt or "microsatellite instability-high" in alt or "dmmr" in alt:
            has_msih = 1.0
        if "mss" in alt or "microsatellite stable" in alt or "pmmr" in alt:
            has_mss = 1.0
        if "germline" in str(b.get("origin") or "").lower():
            has_germ = 1.0
        res = str(b.get("result") or "").lower().strip()
        bname = _clean_biomarker_name(b.get("biomarker"))
        if res == "positive":
            n_bio_pos += 1
            idx = bio_idx.get(bname)
            if idx is not None:
                bio_vec[idx] = 1.0
        elif res == "negative":
            n_bio_neg += 1
            nidx = neg_bio_idx.get(bname)
            if nidx is not None:
                neg_bio_vec[nidx] = 1.0

    # Treatments, settings, responses, end reasons, agents, & toxicities
    max_line = 0.0
    had_sys = had_surg = had_rad = had_txp = 0.0
    set_met = set_def = set_adj = set_neo = set_mnt = 0.0
    resp_cr = resp_pr = resp_sd = resp_pd = 0.0
    end_prog = end_tox = end_comp = tx_act = 0.0
    tox_count = 0
    tox_g2 = tox_g3 = 0.0
    tx_blob_parts: list[str] = []
    tox_blob_parts: list[str] = []
    agent_vec = np.zeros(len(agents), dtype=np.float32)
    for t in txs:
        ttype = str(t.get("treatment_type") or "").lower()
        if "systemic" in ttype:
            had_sys = 1.0
        elif "surg" in ttype:
            had_surg = 1.0
        elif "rad" in ttype:
            had_rad = 1.0
        elif "transplant" in ttype:
            had_txp = 1.0
        tset = str(t.get("setting") or "").lower()
        if "metast" in tset or "advanced" in tset or "palliat" in tset:
            set_met = 1.0
        elif "definit" in tset or "curat" in tset:
            set_def = 1.0
        elif "neoadj" in tset:
            set_neo = 1.0
        elif "adjuv" in tset:
            set_adj = 1.0
        elif "maint" in tset:
            set_mnt = 1.0
        tresp = str(t.get("best_response") or "").lower()
        if "complete" in tresp:
            resp_cr = 1.0
        elif "partial" in tresp:
            resp_pr = 1.0
        elif "stable" in tresp:
            resp_sd = 1.0
        elif "progress" in tresp:
            resp_pd = 1.0
        tend = str(t.get("end_reason") or "").lower()
        if "progress" in tend or "relaps" in tend or "refract" in tend:
            end_prog = 1.0
        elif "toxic" in tend or "intoler" in tend or "adverse" in tend:
            end_tox = 1.0
        elif "complet" in tend or "planned" in tend:
            end_comp = 1.0
        tstat = str(t.get("treatment_status") or "").lower()
        if "ongoing" in tstat or "active" in tstat or "continu" in tstat:
            tx_act = 1.0
        try:
            ln = float(t.get("line_of_therapy") or 0)
            if 0.0 <= ln <= 15.0:
                max_line = max(max_line, ln)
        except Exception:
            pass
        tx_blob_parts.append(str(t.get("regimen") or ""))
        for ag in t.get("agents") or ():
            tx_blob_parts.append(str(ag))
            aname = _clean_agent_name(ag)
            idx = agent_idx.get(aname)
            if idx is not None:
                agent_vec[idx] = 1.0
        for tx_item in t.get("toxicities") or ():
            if isinstance(tx_item, dict):
                tstr = f"{tx_item.get('grade') or ''} {tx_item.get('toxicity') or tx_item.get('name') or tx_item.get('term') or ''}"
            else:
                tstr = str(tx_item)
            tstr_s = tstr.strip()
            if not tstr_s:
                continue
            tox_count += 1
            tox_blob_parts.append(tstr_s)
            mg = _TOX_GRADE_RE.search(tstr_s)
            if mg:
                gv = int(mg.group(1))
                if gv >= 2:
                    tox_g2 = 1.0
                if gv >= 3:
                    tox_g3 = 1.0
    tx_blob = " ".join(tx_blob_parts)
    tox_blob = " ".join(tox_blob_parts)

    # Events & metastatic organ sites
    n_prog = 0
    had_rem = had_nmet = had_rec = had_hosp = had_hospc = 0.0
    for ev in evs:
        et = str(ev.get("event_type") or "").lower()
        desc = str(ev.get("description") or "")
        if desc:
            met_blob_parts.append(desc)
        if et == "progression":
            n_prog += 1
        elif et == "remission":
            had_rem = 1.0
        elif et == "new_metastasis":
            had_nmet = 1.0
        elif et == "recurrence":
            had_rec = 1.0
        elif et == "hospitalization":
            had_hosp = 1.0
        elif et == "hospice_enrollment":
            had_hospc = 1.0
    met_blob = " ".join(met_blob_parts)

    # Procedures
    had_resect = had_bm = had_biop = had_cyto = had_blood = had_malig = 0.0
    for pr in procs:
        pg = str(pr.get("procedure_group") or "").lower()
        if "resection" in pg or "surg" in pg:
            had_resect = 1.0
        elif "bone_marrow" in pg:
            had_bm = 1.0
        elif "biopsy" in pg:
            had_biop = 1.0
        elif "cytolog" in pg or "aspirat" in pg:
            had_cyto = 1.0
        elif "blood" in pg:
            had_blood = 1.0
        sres = f"{pr.get('specimen_result') or ''} {pr.get('result_text') or ''}".lower()
        if "malignan" in sres or "carcinoma" in sres or "positive" in sres:
            had_malig = 1.0

    vals: list[float] = [
        float(age_years),
        float(sex_female),
        float(stage_ord),
        float(stage_iv),
        float(high_grade),
        float(len(diags)),
        float(t_ord),
        t34_flag,
        float(n_ord),
        n_pos_flag,
        m_distant,
        loc_ext,
        reg_ext,
    ]
    for cg in CANCER_GROUPS[:-1]:
        vals.append(1.0 if cancer_group == cg else 0.0)
    for _, hpat in _HISTOLOGY_PATTERNS:
        vals.append(1.0 if hpat.search(hist_blob) else 0.0)
    vals.extend(
        [
            float(len(bios)),
            float(n_bio_pos),
            float(n_bio_neg),
            has_ngs,
            has_ihc,
            has_fish_pcr,
            has_amp,
            has_del,
            has_fus,
            has_msih,
            has_mss,
            has_germ,
        ]
    )
    vals.extend(bio_vec.tolist())
    vals.extend(neg_bio_vec.tolist())
    vals.extend(
        [
            float(len(txs)),
            max_line,
            had_sys,
            had_surg,
            had_rad,
            had_txp,
            set_met,
            set_def,
            set_adj,
            set_neo,
            set_mnt,
            resp_cr,
            resp_pr,
            resp_sd,
            resp_pd,
            end_prog,
            end_tox,
            end_comp,
            tx_act,
        ]
    )
    for _, dpat in _DRUG_CLASS_PATTERNS:
        vals.append(1.0 if dpat.search(tx_blob) else 0.0)
    vals.extend(agent_vec.tolist())
    vals.extend([float(tox_count), tox_g2, tox_g3])
    for _, tpat in _TOXICITY_PATTERNS:
        vals.append(1.0 if tpat.search(tox_blob) else 0.0)
    vals.extend(
        [
            1.0 if n_prog > 0 else 0.0,
            float(n_prog),
            had_rem,
            had_nmet,
            had_rec,
            had_hosp,
            had_hospc,
        ]
    )
    for _, mpat in _MET_SITE_PATTERNS:
        vals.append(1.0 if mpat.search(met_blob) else 0.0)
    vals.extend(
        [
            float(len(procs)),
            had_resect,
            had_bm,
            had_biop,
            had_cyto,
            had_blood,
            had_malig,
        ]
    )
    num_names = vocab.get("clinical_numeric_names") or []
    if num_names:
        if note_numeric_factors is not None and len(note_numeric_factors) == len(num_names):
            vals.extend(float(x) for x in note_numeric_factors)
        else:
            vals.extend([float("nan")] * len(num_names))
    return np.asarray(vals, dtype=np.float32), cg_id


# ==============================================================================
# 3. STREAMING FROZEN TINYONCBERT PRE-EMBEDDING CACHE BUILDER
# ==============================================================================
@torch.no_grad()
def _encode_sentence_list(
    sentences: list[str],
    backbone,
    tokenizer,
    device: torch.device,
    *,
    batch_size: int = 1024,
    max_length: int = 96,
) -> np.ndarray:
    """Encode unique sentences with frozen TinyOncBERT into L2-normalized fp16 numpy array."""
    hidden_size = int(backbone.config.hidden_size)
    if not sentences:
        return np.empty((0, hidden_size), dtype=np.float16)

    is_bidir = getattr(backbone.config, "model_type", "") in _BIDIRECTIONAL_MODELS
    accepts_use_cache = "use_cache" in inspect.signature(backbone.forward).parameters
    limit = int(getattr(backbone.config, "max_position_embeddings", max_length))
    eff_len = min(max_length, limit)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    order = sorted(range(len(sentences)), key=lambda i: (len(sentences[i]), i))
    out = np.empty((len(sentences), hidden_size), dtype=np.float16)

    for start in range(0, len(order), batch_size):
        b_idx = order[start : start + batch_size]
        b_txt = [sentences[i] for i in b_idx]
        enc = tokenizer(
            b_txt,
            padding=True,
            truncation=True,
            max_length=eff_len,
            return_tensors="pt",
            return_attention_mask=True,
        ).to(device)
        kwargs = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        if accepts_use_cache:
            kwargs["use_cache"] = False
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            hidden = backbone(**kwargs).last_hidden_state
        hidden = hidden.float()
        mask = enc["attention_mask"]
        if is_bidir:
            w = mask.unsqueeze(-1).float()
            pooled = (hidden * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        else:
            last_pos = mask.sum(dim=1).clamp_min(1) - 1
            pooled = hidden[torch.arange(len(b_txt), device=device), last_pos]
        pooled = F.normalize(pooled, p=2, dim=-1).to(torch.float16).cpu().numpy()
        out[np.asarray(b_idx, dtype=np.int64)] = pooled
    return out


def _finalize_fp16_bin_to_npy(bin_path: Path, npy_path: Path, n_rows: int, dim: int) -> None:
    """Convert a raw streamed fp16 binary file cleanly into a memmap-friendly ``.npy`` file."""
    mm = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.float16, shape=(n_rows, dim))
    if n_rows > 0:
        row_bytes = dim * 2
        chunk_rows = 65536
        cursor = 0
        with bin_path.open("rb") as rfh:
            while cursor < n_rows:
                take = min(chunk_rows, n_rows - cursor)
                raw = rfh.read(take * row_bytes)
                mm[cursor : cursor + take] = np.frombuffer(raw, dtype=np.float16).reshape(take, dim)
                cursor += take
        mm.flush()
    del mm
    if bin_path.is_file():
        bin_path.unlink()


class _SplitWriter:
    """Streaming writer appending fp16 embeddings & v8 numeric/note/lexical sidecars to disk."""

    def __init__(self, split_dir: Path, hidden_size: int, *, include_v8_numeric: bool = True):
        self.split_dir = split_dir
        self.split_dir.mkdir(parents=True, exist_ok=True)
        self.hidden_size = hidden_size
        self.include_v8_numeric = bool(include_v8_numeric)
        self.bin_path = split_dir / "_sent_embs.fp16.bin"
        self._bin_fh = self.bin_path.open("wb")
        self.offsets: list[int] = [0]
        self.patient_ids: list[str] = []
        self.timeline_rows: list[np.ndarray] = []
        self.factor_rows: list[np.ndarray] = []
        self.cancer_groups: list[int] = []

        if self.include_v8_numeric:
            self.num_bin_path = split_dir / "_num_embs.fp16.bin"
            self._num_bin_fh = self.num_bin_path.open("wb")
            self.num_offsets: list[int] = [0]
            self.num_vals_chunks: list[np.ndarray] = []
            self.num_pos_chunks: list[np.ndarray] = []
            self.num_note_local_chunks: list[np.ndarray] = []

            self.note_bin_path = split_dir / "_note_embs.fp16.bin"
            self._note_bin_fh = self.note_bin_path.open("wb")
            self.note_offsets: list[int] = [0]
            self.note_days_chunks: list[np.ndarray] = []
            self.sent_note_local_chunks: list[np.ndarray] = []
            self.note_parts_chunks: list[np.ndarray] = []

            self.lex_indptr: list[int] = [0]
            self.lex_indices_chunks: list[np.ndarray] = []
            self.lex_data_chunks: list[np.ndarray] = []
            self.note_num_factor_rows: list[np.ndarray] = []

    def append_patient(
        self,
        patient_id: str,
        embs_fp16: np.ndarray,
        timeline_meta: np.ndarray,
        causal_factors: np.ndarray,
        cancer_group: int,
        *,
        num_embs_fp16: np.ndarray | None = None,
        num_vals: np.ndarray | None = None,
        num_pos: np.ndarray | None = None,
        num_note_local: np.ndarray | None = None,
        note_embs_fp16: np.ndarray | None = None,
        note_days: np.ndarray | None = None,
        lex_vec: np.ndarray | None = None,
        note_numeric_factors: np.ndarray | None = None,
        sent_note_local: np.ndarray | None = None,
        note_timeline_parts: np.ndarray | None = None,
    ) -> None:
        if embs_fp16.ndim != 2 or embs_fp16.shape[1] != self.hidden_size:
            raise ValueError(f"Expected (M, {self.hidden_size}) fp16 array, got {embs_fp16.shape}")
        if len(embs_fp16) > 0:
            self._bin_fh.write(np.ascontiguousarray(embs_fp16, dtype=np.float16).tobytes())
        self.offsets.append(self.offsets[-1] + int(len(embs_fp16)))
        self.patient_ids.append(patient_id)
        self.timeline_rows.append(np.asarray(timeline_meta, dtype=np.float32))
        self.factor_rows.append(np.asarray(causal_factors, dtype=np.float32))
        self.cancer_groups.append(int(cancer_group))

        if self.include_v8_numeric:
            ne = (
                num_embs_fp16
                if num_embs_fp16 is not None
                else np.empty((0, self.hidden_size), dtype=np.float16)
            )
            nv = num_vals if num_vals is not None else np.empty((0,), dtype=np.float32)
            np_pos = num_pos if num_pos is not None else np.empty((0,), dtype=np.float16)
            nnl = num_note_local if num_note_local is not None else np.empty((0,), dtype=np.int16)
            if len(ne) > 0:
                self._num_bin_fh.write(np.ascontiguousarray(ne, dtype=np.float16).tobytes())
                self.num_vals_chunks.append(np.asarray(nv, dtype=np.float32))
                self.num_pos_chunks.append(np.asarray(np_pos, dtype=np.float16))
                self.num_note_local_chunks.append(np.asarray(nnl, dtype=np.int16))
            self.num_offsets.append(self.num_offsets[-1] + int(len(ne)))

            nte = (
                note_embs_fp16
                if note_embs_fp16 is not None
                else np.empty((0, self.hidden_size), dtype=np.float16)
            )
            ntd = note_days if note_days is not None else np.empty((0,), dtype=np.float32)
            if len(nte) > 0:
                self._note_bin_fh.write(np.ascontiguousarray(nte, dtype=np.float16).tobytes())
                self.note_days_chunks.append(np.asarray(ntd, dtype=np.float32))
            self.note_offsets.append(self.note_offsets[-1] + int(len(nte)))

            # Per-note provenance: each cached sentence's local note index (-1 if unknown) and
            # each note's timeline parts, so thinned episodes can rebuild every note channel.
            snl = (
                np.asarray(sent_note_local, dtype=np.int16)
                if sent_note_local is not None
                else np.full(len(embs_fp16), -1, dtype=np.int16)
            )
            if len(snl) != len(embs_fp16):
                raise ValueError("sent_note_local must have one entry per cached sentence")
            if len(snl) > 0:
                self.sent_note_local_chunks.append(snl)
            parts = (
                np.asarray(note_timeline_parts, dtype=np.int32).reshape(-1, NOTE_TIMELINE_PARTS_DIM)
                if note_timeline_parts is not None
                else np.full((len(nte), NOTE_TIMELINE_PARTS_DIM), -1, dtype=np.int32)
            )
            if len(parts) != len(nte):
                raise ValueError("note_timeline_parts must have one row per cached note")
            if len(parts) > 0:
                self.note_parts_chunks.append(parts)

            if lex_vec is not None:
                lv = np.asarray(lex_vec, dtype=np.float32)
                nz = np.flatnonzero(lv > 0.0)
                if len(nz) > 0:
                    self.lex_indices_chunks.append(nz.astype(np.int16))
                    self.lex_data_chunks.append(lv[nz].astype(np.float16))
                self.lex_indptr.append(self.lex_indptr[-1] + int(len(nz)))
            else:
                self.lex_indptr.append(self.lex_indptr[-1])

            if note_numeric_factors is not None:
                self.note_num_factor_rows.append(np.asarray(note_numeric_factors, dtype=np.float32))
            else:
                self.note_num_factor_rows.append(
                    np.full(len(CLINICAL_NUMERIC_FACTOR_NAMES), np.nan, dtype=np.float32)
                )

    def finalize(self) -> dict[str, Any]:
        self._bin_fh.close()
        total_sents = self.offsets[-1]
        n_pats = len(self.patient_ids)

        _finalize_fp16_bin_to_npy(
            self.bin_path, self.split_dir / "sent_embs.fp16.npy", total_sents, self.hidden_size
        )
        np.save(self.split_dir / "sent_offsets.int64.npy", np.asarray(self.offsets, dtype=np.int64))
        tl_mat = (
            np.stack(self.timeline_rows, axis=0).astype(np.float32)
            if self.timeline_rows
            else np.empty((0, TIMELINE_META_DIM), dtype=np.float32)
        )
        np.save(self.split_dir / "timeline_meta.fp32.npy", tl_mat)
        f_mat = (
            np.stack(self.factor_rows, axis=0).astype(np.float32)
            if self.factor_rows
            else np.empty((0, 0), dtype=np.float32)
        )
        np.save(self.split_dir / "causal_factors.fp32.npy", f_mat)
        np.save(
            self.split_dir / "cancer_group.int32.npy",
            np.asarray(self.cancer_groups, dtype=np.int32),
        )
        (self.split_dir / "patient_ids.json").write_text(
            json.dumps(self.patient_ids), encoding="utf-8"
        )

        summary: dict[str, Any] = {
            "num_patients": n_pats,
            "total_sentences": total_sents,
            "mean_sentences_per_patient": round(total_sents / max(n_pats, 1), 2),
            "cancer_group_counts": {
                CANCER_GROUPS[g]: int(c) for g, c in sorted(Counter(self.cancer_groups).items())
            },
        }
        if self.include_v8_numeric:
            self._num_bin_fh.close()
            self._note_bin_fh.close()
            total_nums = self.num_offsets[-1]
            total_notes = self.note_offsets[-1]

            _finalize_fp16_bin_to_npy(
                self.num_bin_path, self.split_dir / "num_embs.fp16.npy", total_nums, self.hidden_size
            )
            np.save(
                self.split_dir / "num_vals.fp32.npy",
                np.concatenate(self.num_vals_chunks, axis=0)
                if self.num_vals_chunks
                else np.empty((0,), dtype=np.float32),
            )
            np.save(
                self.split_dir / "num_pos.fp16.npy",
                np.concatenate(self.num_pos_chunks, axis=0)
                if self.num_pos_chunks
                else np.empty((0,), dtype=np.float16),
            )
            np.save(
                self.split_dir / "num_note_local.int16.npy",
                np.concatenate(self.num_note_local_chunks, axis=0)
                if self.num_note_local_chunks
                else np.empty((0,), dtype=np.int16),
            )
            np.save(
                self.split_dir / "num_offsets.int64.npy",
                np.asarray(self.num_offsets, dtype=np.int64),
            )

            _finalize_fp16_bin_to_npy(
                self.note_bin_path,
                self.split_dir / "note_embs.fp16.npy",
                total_notes,
                self.hidden_size,
            )
            np.save(
                self.split_dir / "note_days.fp32.npy",
                np.concatenate(self.note_days_chunks, axis=0)
                if self.note_days_chunks
                else np.empty((0,), dtype=np.float32),
            )
            np.save(
                self.split_dir / "note_offsets.int64.npy",
                np.asarray(self.note_offsets, dtype=np.int64),
            )
            np.save(
                self.split_dir / "sent_note_local.int16.npy",
                np.concatenate(self.sent_note_local_chunks, axis=0)
                if self.sent_note_local_chunks
                else np.empty((0,), dtype=np.int16),
            )
            np.save(
                self.split_dir / "note_timeline_parts.int32.npy",
                np.concatenate(self.note_parts_chunks, axis=0)
                if self.note_parts_chunks
                else np.empty((0, NOTE_TIMELINE_PARTS_DIM), dtype=np.int32),
            )

            np.save(
                self.split_dir / "lex_csr_indptr.int64.npy",
                np.asarray(self.lex_indptr, dtype=np.int64),
            )
            np.save(
                self.split_dir / "lex_csr_indices.int16.npy",
                np.concatenate(self.lex_indices_chunks, axis=0)
                if self.lex_indices_chunks
                else np.empty((0,), dtype=np.int16),
            )
            np.save(
                self.split_dir / "lex_csr_data.fp16.npy",
                np.concatenate(self.lex_data_chunks, axis=0)
                if self.lex_data_chunks
                else np.empty((0,), dtype=np.float16),
            )
            nnf_mat = (
                np.stack(self.note_num_factor_rows, axis=0).astype(np.float32)
                if self.note_num_factor_rows
                else np.empty((0, len(CLINICAL_NUMERIC_FACTOR_NAMES)), dtype=np.float32)
            )
            np.save(self.split_dir / "note_numeric_factors.fp32.npy", nnf_mat)

            summary["total_numeric_mentions"] = total_nums
            summary["mean_numeric_mentions_per_patient"] = round(total_nums / max(n_pats, 1), 2)
            summary["total_notes"] = total_notes
            summary["mean_notes_per_patient"] = round(total_notes / max(n_pats, 1), 2)
        return summary


def prepare_v23_cache(
    *,
    output_dir: str | Path,
    notes_parquet: str | Path = DEFAULT_V23_NOTES_PARQUET,
    meta_parquet: str | Path | None = DEFAULT_V23_META_PARQUET,
    extraction_source: str | Path = DEFAULT_V23_EXTRACTION_ROOT,
    backbone_path: str | Path = DEFAULT_BACKBONE_PATH,
    tinyoncbert_manifest: str | Path | None = DEFAULT_TINYONCBERT_MANIFEST,
    tinyoncbert_notes_cutoff: int | None = None,
    include_seen_train: bool = False,
    allow_partial_extractions: bool = False,
    include_v8_numeric: bool = True,
    max_sentences_per_patient: int = 320,
    min_sentence_chars: int = 12,
    sent_batch_size: int = 1024,
    sent_max_length: int = 96,
    flush_patients: int = 256,
    max_patients_per_split: int | None = None,
    device: str = "cuda",
    num_io_threads: int = 16,
    note_chunk_tokens: int = 0,
    undated_note_days: str = "error",
) -> dict[str, Any]:
    """Build memory-mapped frozen TinyOncBERT + numeric/note/lexical + factor cache for MMAI v23.

    Streams ``all_synthetic_notes.parquet`` in a single sequential pass, flushing each
    patient immediately once all of their notes arrive so peak host RAM stays low (<2 GB).
    By default excludes every patient read by TinyOncBERT (``train_unseen`` only) while
    preserving ``validation`` and ``test`` splits cleanly for zero-shot evaluation.
    ``undated_note_days`` is ``note_numbers.compute_note_days``'s ``undated`` policy for the
    cached note days (``"error"``: a patient with a note without a usable day stops the build);
    the manifest records it.
    """
    t0 = time.monotonic()
    if undated_note_days not in UNDATED_NOTE_DAY_POLICIES:
        raise ValueError(f"undated_note_days must be one of {UNDATED_NOTE_DAY_POLICIES}")
    note_chunk_tokens = int(note_chunk_tokens)
    if note_chunk_tokens < 0 or note_chunk_tokens > int(sent_max_length):
        raise ValueError(f"note_chunk_tokens must be in [0, sent_max_length={sent_max_length}]")
    if note_chunk_tokens and not include_v8_numeric:
        raise ValueError("note_chunk_tokens needs the v8 numeric cache (drop --no-v8-numeric)")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    print(f"[mmai_v23] Resolving disjoint splits from {notes_parquet} ...", file=sys.stderr, flush=True)
    split_info = resolve_v23_splits(
        notes_parquet,
        meta_parquet,
        tinyoncbert_notes_cutoff=tinyoncbert_notes_cutoff,
        tinyoncbert_manifest=tinyoncbert_manifest,
    )
    splits_map: dict[str, set[str]] = split_info["splits"]
    note_counts: dict[str, int] = split_info["note_counts"]

    active_splits = ["train_unseen", "validation", "test"]
    if include_seen_train:
        active_splits.append("train_seen")

    # Apply optional cap per split (useful for fast smoke tests / dev subsets)
    if max_patients_per_split is not None and max_patients_per_split > 0:
        for sp in active_splits:
            splits_map[sp] = set(sorted(splits_map[sp])[:max_patients_per_split])

    pid_to_target_split: dict[str, str] = {}
    for sp in active_splits:
        for pid in splits_map[sp]:
            pid_to_target_split[pid] = sp

    print(
        f"[mmai_v23] Split counts: {split_info['counts']} | cutoff={split_info['tinyoncbert_notes_cutoff']:,} | "
        f"loading extraction records for {len(pid_to_target_split):,} patients ...",
        file=sys.stderr,
        flush=True,
    )
    records = load_v23_extraction_records(
        extraction_source,
        target_pids=set(pid_to_target_split.keys()),
        allow_partial=allow_partial_extractions,
        num_threads=num_io_threads,
    )
    # Keep only patients with valid extracted structured records
    pid_to_target_split = {pid: sp for pid, sp in pid_to_target_split.items() if pid in records}
    extracted_counts = Counter(pid_to_target_split.values())
    print(
        f"[mmai_v23] Loaded {len(records):,} complete extracted records: {dict(extracted_counts)}",
        file=sys.stderr,
        flush=True,
    )

    # Fit clinical factor vocabulary STRICTLY on train_unseen (or train_seen if train_unseen empty in unit test)
    vocab_pids = [pid for pid, sp in pid_to_target_split.items() if sp == "train_unseen"]
    if not vocab_pids:
        vocab_pids = [pid for pid, sp in pid_to_target_split.items() if sp.startswith("train")]
    if not vocab_pids:
        vocab_pids = list(pid_to_target_split.keys())
    vocab = fit_v23_factor_vocab({pid: records[pid] for pid in vocab_pids})
    print(
        f"[mmai_v23] Fitted clinical factor vocab strictly on {len(vocab_pids):,} train patients: "
        f"{len(vocab['factor_names'])} factors ({len(vocab['biomarkers'])} biomarkers, "
        f"{len(vocab['agents'])} drug agents, {len(vocab.get('clinical_numeric_names') or [])} continuous note numerics)",
        file=sys.stderr,
        flush=True,
    )

    # Load frozen TinyOncBERT backbone
    tokenizer = AutoTokenizer.from_pretrained(backbone_path)
    backbone = AutoModel.from_pretrained(backbone_path).to(dev).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    hidden_size = int(backbone.config.hidden_size)
    mask_token = str(getattr(tokenizer, "mask_token", None) or "[MASK]")
    chunker = make_note_chunker(tokenizer, note_chunk_tokens) if note_chunk_tokens else None
    parse_mentions = chunk_number_mentions if chunker is not None else extract_sentence_number_mentions

    writers = {
        sp: _SplitWriter(out_dir / sp, hidden_size, include_v8_numeric=include_v8_numeric)
        for sp in active_splits
    }

    # Stream all_synthetic_notes.parquet in a single pass, flushing completed patients immediately
    pf = pq.ParquetFile(notes_parquet)
    avail_cols = set(pf.schema_arrow.names)
    read_cols = ["patient_id", "synthetic_note"]
    if "event_type" in avail_cols:
        read_cols.append("event_type")
    if "date" in avail_cols:
        read_cols.append("date")
    if "event_number" in avail_cols:
        read_cols.append("event_number")

    buffers: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ready_batch: list[tuple[str, str, list[dict[str, Any]]]] = []
    encoded_patients = 0
    total_target = len(pid_to_target_split)

    def _flush_ready():
        nonlocal encoded_patients
        if not ready_batch:
            return
        all_sents: list[str] = []
        per_pat_spans: list[tuple[int, int]] = []
        per_pat_sent_nidx: list[list[int]] = []
        per_pat_note_days: list[list[float]] = []
        per_pat_note_parts: list[np.ndarray] = []
        per_pat_meta: list[tuple[str, str, np.ndarray, np.ndarray, int, np.ndarray | None, np.ndarray | None]] = []

        # Deduplicated numeric [MASK] templates within this flush batch
        tpl_to_id: dict[str, int] = {}
        uniq_tpls: list[str] = []
        tpl_counts: list[int] = []
        per_pat_raw_nums: list[list[tuple[int, int, float, float, int]]] = []
        clause_parse_cache: dict[str, tuple[str, tuple[float, ...]]] = {}

        for _, _, pat_notes in ready_batch:
            # Sort chronologically by (date, event_number)
            pat_notes.sort(key=lambda x: (x.get("date") or "", int(x.get("event_number") or 0)))
        batch_units = (
            chunk_cohort_notes([{"notes": pat_notes} for _, _, pat_notes in ready_batch], chunker)
            if chunker is not None
            else [None] * len(ready_batch)
        )

        for (sp, pid, pat_notes), units in zip(ready_batch, batch_units):
            if include_v8_numeric:
                clauses_meta, note_days = note_clauses_with_notes(
                    pat_notes,
                    max_sentences=max_sentences_per_patient,
                    min_chars=min_sentence_chars,
                    numeric_min_chars=5,
                    balanced=True,
                    note_units=units,
                    undated_note_days=undated_note_days,
                )
                sents = [c for c, _, _ in clauses_meta]
                s_nidxs = [ni for _, ni, _ in clauses_meta]
            else:
                sents = note_sentences_balanced(
                    pat_notes,
                    max_sentences=max_sentences_per_patient,
                    min_chars=min_sentence_chars,
                )
                s_nidxs = []
                note_days = []
                clauses_meta = []

            s0 = len(all_sents)
            all_sents.extend(sents)
            per_pat_spans.append((s0, len(all_sents)))
            per_pat_sent_nidx.append(s_nidxs)
            per_pat_note_days.append(note_days)

            tl_meta = extract_note_timeline_features(pat_notes)
            if include_v8_numeric:
                # Same non-empty-note list (and order) as note_clauses_with_notes / note_days
                valid_pat_notes = [n for n in pat_notes if n.get("text")]
                per_pat_note_parts.append(
                    np.asarray(
                        [
                            (
                                _note_event_type_index(n),
                                len(str(n.get("text") or "").split()),
                                int(_parse_iso_day(n.get("date")) or 0),
                            )
                            for n in valid_pat_notes
                        ],
                        dtype=np.int32,
                    ).reshape(-1, NOTE_TIMELINE_PARTS_DIM)
                )
            age_y, sex_f = parse_demographics_from_notes(pat_notes)
            note_num_fac = parse_clinical_numeric_factors_from_notes(pat_notes)
            factors, cg_id = featurize_v23_patient(
                records[pid],
                vocab,
                age_years=age_y,
                sex_female=sex_f,
                note_numeric_factors=note_num_fac,
            )
            lex_v = (
                np.asarray(note_lexical_vector(pat_notes), dtype=np.float32)
                if include_v8_numeric
                else None
            )
            per_pat_meta.append((sp, pid, tl_meta, factors, cg_id, lex_v, note_num_fac))

            if include_v8_numeric:
                pat_nums: list[tuple[int, int, float, float, int]] = []
                for cl, n_idx, n_pos in clauses_meta:
                    parsed = clause_parse_cache.get(cl)
                    if parsed is None:
                        parsed = parse_mentions(cl, mask_token=mask_token)
                        clause_parse_cache[cl] = parsed
                    masked, vals = parsed
                    if not vals:
                        continue
                    tid = tpl_to_id.get(masked)
                    if tid is None:
                        tid = len(uniq_tpls)
                        tpl_to_id[masked] = tid
                        uniq_tpls.append(masked)
                        tpl_counts.append(len(vals))
                    elif len(vals) > tpl_counts[tid]:
                        tpl_counts[tid] = len(vals)
                    for s_i, v in enumerate(vals):
                        pat_nums.append((tid, s_i, v, n_pos, n_idx))
                # Sort mentions chronologically by local note_idx so downstream ChunkNumberSummary
                # receives sorted chunk_index on any sliced cohort!
                pat_nums.sort(key=lambda item: item[4])
                per_pat_raw_nums.append(pat_nums)

        # Deduplicate sentences within this flush batch before TinyOncBERT forward pass!
        uniq_map: dict[str, int] = {}
        uniq_list: list[str] = []
        remap = np.empty(len(all_sents), dtype=np.int64)
        for idx, s in enumerate(all_sents):
            uid = uniq_map.get(s)
            if uid is None:
                uid = len(uniq_list)
                uniq_map[s] = uid
                uniq_list.append(s)
            remap[idx] = uid

        if chunker is not None:
            uniq_embs = (
                encode_pooled_lossless(
                    uniq_list, backbone, tokenizer, dev, max_length=sent_max_length, batch_size=sent_batch_size
                )
                .to(torch.float16)
                .cpu()
                .numpy()
            )
        else:
            uniq_embs = _encode_sentence_list(
                uniq_list,
                backbone,
                tokenizer,
                dev,
                batch_size=sent_batch_size,
                max_length=sent_max_length,
            )

        anchor_embs_fp16 = None
        slot_indices: list[list[int]] = []
        if include_v8_numeric and uniq_tpls:
            encode_templates = encode_mask_anchors_lossless if chunker is not None else encode_masked_number_templates
            anchor_embs_t, slot_indices = encode_templates(
                uniq_tpls,
                tpl_counts,
                backbone,
                tokenizer,
                dev,
                batch_size=sent_batch_size,
                max_length=sent_max_length,
            )
            anchor_embs_fp16 = anchor_embs_t.to(torch.float16).cpu().numpy()

        for p_local, ((sp, pid, tl_meta, factors, cg_id, lex_v, note_num_fac), (s0, s1)) in enumerate(
            zip(per_pat_meta, per_pat_spans, strict=True)
        ):
            pat_embs = (
                uniq_embs[remap[s0:s1]] if s1 > s0 else np.empty((0, hidden_size), dtype=np.float16)
            )
            if not include_v8_numeric:
                writers[sp].append_patient(pid, pat_embs, tl_meta, factors, cg_id)
                continue

            # Pool per-note embeddings directly from pat_embs (zero extra BERT pass)
            n_days_list = per_pat_note_days[p_local]
            n_notes_p = len(n_days_list)
            if n_notes_p > 0:
                note_sum = np.zeros((n_notes_p, hidden_size), dtype=np.float32)
                note_cnt = np.zeros((n_notes_p,), dtype=np.float32)
                for local_s, n_i in enumerate(per_pat_sent_nidx[p_local]):
                    if 0 <= n_i < n_notes_p:
                        note_sum[n_i] += pat_embs[local_s].astype(np.float32)
                        note_cnt[n_i] += 1.0
                has_c = note_cnt > 0
                if np.any(has_c):
                    note_sum[has_c] /= note_cnt[has_c, None]
                    norms = np.linalg.norm(note_sum[has_c], axis=1, keepdims=True)
                    note_sum[has_c] /= np.maximum(norms, 1e-8)
                note_embs_p = note_sum.astype(np.float16)
                note_days_p = np.asarray(n_days_list, dtype=np.float32)
            else:
                note_embs_p = np.empty((0, hidden_size), dtype=np.float16)
                note_days_p = np.empty((0,), dtype=np.float32)

            # Gather patient's sorted numeric mentions
            pat_raw_m = per_pat_raw_nums[p_local]
            if pat_raw_m and anchor_embs_fp16 is not None:
                m_rows, m_vals, m_pos, m_nloc = [], [], [], []
                for tid, s_i, v, n_pos, n_idx in pat_raw_m:
                    slots = slot_indices[tid]
                    if s_i < len(slots) and 0 <= n_idx < max(n_notes_p, 1):
                        m_rows.append(slots[s_i])
                        m_vals.append(v)
                        m_pos.append(n_pos)
                        m_nloc.append(min(n_idx, 32767))
                if m_rows:
                    num_e_p = anchor_embs_fp16[np.asarray(m_rows, dtype=np.int64)]
                    num_v_p = np.asarray(m_vals, dtype=np.float32)
                    num_p_p = np.asarray(m_pos, dtype=np.float16)
                    num_n_p = np.asarray(m_nloc, dtype=np.int16)
                else:
                    num_e_p = np.empty((0, hidden_size), dtype=np.float16)
                    num_v_p = np.empty((0,), dtype=np.float32)
                    num_p_p = np.empty((0,), dtype=np.float16)
                    num_n_p = np.empty((0,), dtype=np.int16)
            else:
                num_e_p = np.empty((0, hidden_size), dtype=np.float16)
                num_v_p = np.empty((0,), dtype=np.float32)
                num_p_p = np.empty((0,), dtype=np.float16)
                num_n_p = np.empty((0,), dtype=np.int16)

            writers[sp].append_patient(
                pid,
                pat_embs,
                tl_meta,
                factors,
                cg_id,
                num_embs_fp16=num_e_p,
                num_vals=num_v_p,
                num_pos=num_p_p,
                num_note_local=num_n_p,
                note_embs_fp16=note_embs_p,
                note_days=note_days_p,
                lex_vec=lex_v,
                note_numeric_factors=note_num_fac,
                sent_note_local=np.asarray(per_pat_sent_nidx[p_local], dtype=np.int16),
                note_timeline_parts=(
                    per_pat_note_parts[p_local]
                    if n_notes_p > 0
                    else np.empty((0, NOTE_TIMELINE_PARTS_DIM), dtype=np.int32)
                ),
            )

        encoded_patients += len(ready_batch)
        ready_batch.clear()
        if encoded_patients % 2000 < flush_patients or encoded_patients == total_target:
            elapsed = time.monotonic() - t0
            rate = encoded_patients / max(elapsed, 1e-3)
            eta = (total_target - encoded_patients) / max(rate, 1e-3)
            print(
                f"[mmai_v23] Encoded {encoded_patients:,}/{total_target:,} patients "
                f"({rate:.1f} pat/s, elapsed {elapsed/60:.1f}m, ETA {eta/60:.1f}m)",
                file=sys.stderr,
                flush=True,
            )

    for rg_idx in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg_idx, columns=read_cols)
        pids_c = tbl["patient_id"].to_pylist()
        notes_c = tbl["synthetic_note"].to_pylist()
        etypes_c = tbl["event_type"].to_pylist() if "event_type" in read_cols else [""] * len(pids_c)
        dates_c = tbl["date"].to_pylist() if "date" in read_cols else [""] * len(pids_c)
        enums_c = tbl["event_number"].to_pylist() if "event_number" in read_cols else [0] * len(pids_c)

        for pid, txt, et, dt, en in zip(pids_c, notes_c, etypes_c, dates_c, enums_c):
            pid_s = str(pid)
            sp = pid_to_target_split.get(pid_s)
            if sp is None:
                continue
            buf = buffers[pid_s]
            buf.append(
                {
                    "text": str(txt or ""),
                    "event_type": str(et or ""),
                    "date": str(dt or ""),
                    "event_number": int(en or 0),
                }
            )
            if len(buf) >= note_counts[pid_s]:
                ready_batch.append((sp, pid_s, buffers.pop(pid_s)))
                if len(ready_batch) >= flush_patients:
                    _flush_ready()

    # Flush any remaining buffered patients (defensive against rare count mismatch)
    for pid_s, pat_notes in list(buffers.items()):
        sp = pid_to_target_split.get(pid_s)
        if sp is not None:
            ready_batch.append((sp, pid_s, pat_notes))
    buffers.clear()
    _flush_ready()

    split_summaries = {sp: w.finalize() for sp, w in writers.items()}
    manifest = {
        "format_version": CACHE_FORMAT_VERSION if include_v8_numeric else 1,
        "has_v8_numeric": bool(include_v8_numeric),
        "has_note_provenance": bool(include_v8_numeric),
        "lexical_buckets": LEXICAL_BUCKETS if include_v8_numeric else 0,
        "notes_parquet": str(notes_parquet),
        "meta_parquet": str(meta_parquet) if meta_parquet is not None else None,
        "extraction_source": str(extraction_source),
        "backbone_path": str(backbone_path),
        "hidden_size": hidden_size,
        "tinyoncbert_notes_cutoff": split_info["tinyoncbert_notes_cutoff"],
        "tinyoncbert_train_notes_before_cutoff": split_info["tinyoncbert_train_notes_before_cutoff"],
        "disjoint_train_only": not include_seen_train,
        "max_sentences_per_patient": max_sentences_per_patient,
        "min_sentence_chars": min_sentence_chars,
        "note_chunk_tokens": note_chunk_tokens,
        "sent_max_length": int(sent_max_length),
        "undated_note_days": undated_note_days,
        "timeline_meta_dim": TIMELINE_META_DIM,
        "cancer_groups": list(CANCER_GROUPS),
        "vocab": vocab,
        "splits": split_summaries,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[mmai_v23] Cache complete in {(time.monotonic() - t0)/60:.1f}m -> {out_dir}",
        file=sys.stderr,
        flush=True,
    )
    return manifest


def rebuild_v23_cache_factors(
    cache_dir: str | Path,
    *,
    extraction_source: str | Path | None = None,
    allow_partial_extractions: bool = False,
    top_k_biomarkers: int = 250,
    top_k_neg_biomarkers: int = 100,
    top_k_agents: int = 100,
    min_count: int = 10,
    num_io_threads: int = 16,
) -> dict[str, Any]:
    """Refresh ``causal_factors.fp32.npy`` and ``manifest.json['vocab']`` in-place on CPU.

    Leaves pre-embedded ``sent_embs.fp16.npy`` / ``num_embs.fp16.npy`` / ``note_embs.fp16.npy``
    arrays completely untouched and preserves note-parsed ``demo_age``, ``demo_sex_female``,
    and ``note_numeric_factors.fp32.npy`` (when present).
    """
    t0 = time.monotonic()
    cdir = Path(cache_dir)
    manifest_path = cdir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ext_src = Path(extraction_source) if extraction_source is not None else Path(manifest["extraction_source"])

    old_names = list((manifest.get("vocab") or {}).get("factor_names") or [])
    has_demo_cols = len(old_names) >= 2 and old_names[0] == "demo_age" and old_names[1] == "demo_sex_female"

    active_splits = [sp for sp in manifest.get("splits", {}) if (cdir / sp / "patient_ids.json").is_file()]
    split_pids: dict[str, list[str]] = {}
    demo_by_pid: dict[str, tuple[float, float]] = {}
    num_fac_by_pid: dict[str, np.ndarray] = {}
    all_pids: set[str] = set()
    for sp in active_splits:
        sp_dir = cdir / sp
        pids = json.loads((sp_dir / "patient_ids.json").read_text(encoding="utf-8"))
        split_pids[sp] = pids
        all_pids.update(pids)
        if has_demo_cols and (sp_dir / "causal_factors.fp32.npy").is_file():
            old_f = np.load(sp_dir / "causal_factors.fp32.npy")
            if len(old_f) == len(pids) and old_f.shape[1] >= 2:
                for pid, row in zip(pids, old_f[:, :2]):
                    demo_by_pid[pid] = (float(row[0]), float(row[1]))
        nnf_path = sp_dir / "note_numeric_factors.fp32.npy"
        if nnf_path.is_file():
            nnf = np.load(nnf_path)
            if len(nnf) == len(pids):
                for pid, row in zip(pids, nnf):
                    num_fac_by_pid[pid] = row

    print(
        f"[mmai_v23] Loading extraction records for {len(all_pids):,} cached patients from {ext_src} ...",
        file=sys.stderr,
        flush=True,
    )
    records = load_v23_extraction_records(
        ext_src,
        target_pids=all_pids,
        allow_partial=allow_partial_extractions,
        num_threads=num_io_threads,
    )

    vocab_pids = [pid for pid in split_pids.get("train_unseen", []) if pid in records]
    if not vocab_pids:
        vocab_pids = [pid for sp in active_splits if sp.startswith("train") for pid in split_pids[sp] if pid in records]
    if not vocab_pids:
        vocab_pids = [pid for pid in all_pids if pid in records]
    vocab = fit_v23_factor_vocab(
        {pid: records[pid] for pid in vocab_pids},
        top_k_biomarkers=top_k_biomarkers,
        top_k_neg_biomarkers=top_k_neg_biomarkers,
        top_k_agents=top_k_agents,
        min_count=min_count,
    )
    print(
        f"[mmai_v23] Fitted expanded vocab strictly on {len(vocab_pids):,} train patients: "
        f"{len(vocab['factor_names'])} factors ({len(vocab['biomarkers'])} pos biomarkers, "
        f"{len(vocab['neg_biomarkers'])} neg biomarkers, {len(vocab['agents'])} agents)",
        file=sys.stderr,
        flush=True,
    )

    empty_items: dict[str, list[dict[str, Any]]] = {
        "diagnoses": [],
        "biomarkers": [],
        "treatments": [],
        "events": [],
        "procedures": [],
    }
    for sp in active_splits:
        sp_dir = cdir / sp
        pids = split_pids[sp]
        f_rows: list[np.ndarray] = []
        cg_rows: list[int] = []
        for pid in pids:
            age_y, sex_f = demo_by_pid.get(pid, (float("nan"), float("nan")))
            vec, cg_id = featurize_v23_patient(
                records.get(pid, empty_items),
                vocab,
                age_years=age_y,
                sex_female=sex_f,
                note_numeric_factors=num_fac_by_pid.get(pid),
            )
            f_rows.append(vec)
            cg_rows.append(cg_id)
        f_mat = (
            np.stack(f_rows, axis=0).astype(np.float32)
            if f_rows
            else np.empty((0, len(vocab["factor_names"])), dtype=np.float32)
        )
        cg_arr = np.asarray(cg_rows, dtype=np.int32)
        tmp_f = sp_dir / "causal_factors.fp32.tmp.npy"
        tmp_g = sp_dir / "cancer_group.int32.tmp.npy"
        np.save(tmp_f, f_mat)
        np.save(tmp_g, cg_arr)
        os.replace(tmp_f, sp_dir / "causal_factors.fp32.npy")
        os.replace(tmp_g, sp_dir / "cancer_group.int32.npy")
        manifest["splits"][sp]["cancer_group_counts"] = {
            CANCER_GROUPS[g]: int(c) for g, c in sorted(Counter(cg_rows).items())
        }

    manifest["vocab"] = vocab
    manifest["factors_rebuilt_elapsed_s"] = round(time.monotonic() - t0, 2)
    tmp_m = cdir / "manifest.json.tmp"
    tmp_m.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_m, manifest_path)
    print(
        f"[mmai_v23] Rebuilt factors ({len(vocab['factor_names'])} cols) across {len(all_pids):,} "
        f"patients in {time.monotonic() - t0:.1f}s -> {cdir}",
        file=sys.stderr,
        flush=True,
    )
    return manifest


# ==============================================================================
# 4. FAST MEMORY-MAPPED EPISODE STORE & ON-THE-FLY CAUSAL RE-EQUATER
# ==============================================================================
@torch.no_grad()
def project_cached_sent_km(
    sent_embs_mm: np.ndarray,
    sent_offsets: np.ndarray,
    ctx_idx: np.ndarray,
    q_idx: np.ndarray,
    sent_km_k: int,
    device: torch.device,
    *,
    max_pool: int = 4096,
    n_iter: int = 10,
    chunk_patients: int = 256,
    unit_keys: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-bounded, strictly context-only spherical k-means MaxSim projection on GPU.

    Never reads ``q_idx`` while fitting ``centroids`` (exact zero query leakage) and chunks
    projection over patients so peak VRAM stays ``< 50 MB`` even at ``N_ctx = 5,000``.

    Without ``unit_keys`` the mean direction and the ``max_pool`` farthest units are taken over
    every context unit occurrence (the ``mmai/v23`` stores). ``unit_keys`` (one integer per unit
    row, equal for units of the same text) fits the centroids on each distinct context unit once,
    as ``model._fit_sentence_concepts`` does on live records, so a paragraph copied into every
    note is one unit of the pool, not one per copy. The MaxSim projection reads every unit either
    way.
    """
    n_ctx = len(ctx_idx)
    n_q = len(q_idx)
    if sent_km_k <= 0 or n_ctx == 0:
        return (
            torch.zeros((n_ctx, 0), device=device, dtype=torch.float32),
            torch.zeros((n_q, 0), device=device, dtype=torch.float32),
        )

    first_mask: np.ndarray | None = None
    if unit_keys is not None:
        from .note_numbers import _ragged_rows, first_occurrence_rows

        ctx_rows = _ragged_rows(sent_offsets, np.asarray(ctx_idx, dtype=np.int64))
        first_rows, _ = first_occurrence_rows(ctx_rows, unit_keys)
        first_mask = np.zeros(len(unit_keys), dtype=bool)
        first_mask[first_rows] = True

    def _gather_slice(indices: np.ndarray, *, distinct: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        starts = sent_offsets[indices]
        ends = sent_offsets[indices + 1]
        lens = ends - starts
        total = int(lens.sum())
        if total == 0:
            return (
                torch.empty((0, sent_embs_mm.shape[1]), device=device, dtype=torch.float32),
                torch.empty((0,), device=device, dtype=torch.long),
            )
        chunks = [sent_embs_mm[int(s) : int(e)] for s, e in zip(starts, ends) if e > s]
        mat_np = np.concatenate(chunks, axis=0)
        pat_ids_np = np.repeat(np.arange(len(indices), dtype=np.int64), lens)
        if distinct and first_mask is not None:
            keep = np.concatenate([first_mask[int(s) : int(e)] for s, e in zip(starts, ends) if e > s])
            mat_np, pat_ids_np = mat_np[keep], pat_ids_np[keep]
        embs_t = torch.from_numpy(mat_np).to(device=device, dtype=torch.float32, non_blocking=False)
        pids_t = torch.from_numpy(pat_ids_np).to(device=device, dtype=torch.long, non_blocking=False)
        return embs_t, pids_t

    # Pass 1 (context only): compute global mean direction & top-max_pool farthest sentences
    dim = int(sent_embs_mm.shape[1])
    sum_v = torch.zeros((1, dim), device=device, dtype=torch.float32)
    total_ctx_sents = 0
    for s in range(0, n_ctx, chunk_patients):
        embs_c, _ = _gather_slice(ctx_idx[s : s + chunk_patients], distinct=True)
        if len(embs_c) > 0:
            sum_v += embs_c.sum(dim=0, keepdim=True)
            total_ctx_sents += len(embs_c)

    if total_ctx_sents == 0:
        return (
            torch.zeros((n_ctx, sent_km_k), device=device, dtype=torch.float32),
            torch.zeros((n_q, sent_km_k), device=device, dtype=torch.float32),
        )

    mean_v = F.normalize(sum_v, p=2, dim=-1)

    # Maintain exact top-max_pool farthest vectors from mean_v across context chunks
    pool_embs: torch.Tensor | None = None
    pool_dists: torch.Tensor | None = None
    for s in range(0, n_ctx, chunk_patients):
        embs_c, _ = _gather_slice(ctx_idx[s : s + chunk_patients], distinct=True)
        if len(embs_c) == 0:
            continue
        dist_c = 1.0 - (embs_c @ mean_v.T).squeeze(-1)
        if len(embs_c) > max_pool:
            top = torch.topk(dist_c, max_pool, largest=True).indices
            embs_c = embs_c[top]
            dist_c = dist_c[top]
        if pool_embs is None:
            pool_embs = embs_c
            pool_dists = dist_c
        else:
            cand_e = torch.cat([pool_embs, embs_c], dim=0)
            cand_d = torch.cat([pool_dists, dist_c], dim=0)
            if len(cand_d) > max_pool:
                top = torch.topk(cand_d, max_pool, largest=True).indices
                pool_embs = cand_e[top]
                pool_dists = cand_d[top]
            else:
                pool_embs = cand_e
                pool_dists = cand_d

    assert pool_embs is not None
    # Deterministic farthest-point initialization + spherical Lloyd iterations
    k_eff = min(sent_km_k, len(pool_embs))
    p_mean = F.normalize(pool_embs.mean(dim=0, keepdim=True), p=2, dim=-1)
    first_idx = int((1.0 - (pool_embs @ p_mean.T).squeeze(-1)).argmax().item())
    centroids = torch.empty((k_eff, dim), device=device, dtype=torch.float32)
    centroids[0] = pool_embs[first_idx]
    max_sim = pool_embs @ centroids[0]
    for ci in range(1, k_eff):
        nxt = int(max_sim.argmin().item())
        centroids[ci] = pool_embs[nxt]
        max_sim = torch.maximum(max_sim, pool_embs @ centroids[ci])

    for _ in range(n_iter):
        sims = pool_embs @ centroids.T
        labels = sims.argmax(dim=1)
        new_c = torch.zeros_like(centroids)
        new_c.index_add_(0, labels, pool_embs)
        norms = new_c.norm(dim=1, keepdim=True)
        empty = norms[:, 0] < 1e-6
        if empty.any():
            n_empty = int(empty.sum().item())
            worst = torch.topk(sims.max(dim=1).values, n_empty, largest=False).indices
            new_c[empty] = pool_embs[worst]
            norms = new_c.norm(dim=1, keepdim=True)
        centroids = new_c / norms.clamp_min(1e-8)

    # Pass 2: chunked MaxSim projection for context and query independently
    def _project_indices(indices: np.ndarray) -> torch.Tensor:
        out = torch.zeros((len(indices), k_eff), device=device, dtype=torch.float32)
        for s in range(0, len(indices), chunk_patients):
            sub_idx = indices[s : s + chunk_patients]
            embs_c, pids_c = _gather_slice(sub_idx)
            if len(embs_c) == 0:
                continue
            vals = embs_c @ centroids.T
            sub_out = torch.full((len(sub_idx), k_eff), -1.0, device=device, dtype=torch.float32)
            sub_out.scatter_reduce_(
                0, pids_c.unsqueeze(-1).expand(-1, k_eff), vals, reduce="amax", include_self=False
            )
            has_s = torch.zeros(len(sub_idx), device=device, dtype=torch.bool)
            has_s[pids_c] = True
            out[s : s + len(sub_idx)] = torch.where(has_s.unsqueeze(-1), sub_out, torch.zeros_like(sub_out))
        return out

    s_ctx = _project_indices(ctx_idx)
    s_q = _project_indices(q_idx)
    if k_eff < sent_km_k:
        s_ctx = F.pad(s_ctx, (0, sent_km_k - k_eff))
        s_q = F.pad(s_q, (0, sent_km_k - k_eff))
    return s_ctx, s_q


UNMEASURED_CONF_SIGNS = ("same", "independent")


def check_v23_cache_note_units(store: MMAIv23EpisodeStore, note_chunk_tokens: int) -> None:
    """Refuse a cache whose text units differ from the model's feature preset."""
    if store.note_chunk_tokens != int(note_chunk_tokens):
        built = f"note_chunk_tokens={store.note_chunk_tokens}" if store.note_chunk_tokens else "clause units"
        raise ValueError(
            f"the mmai_v23 cache {store.cache_dir} was built with {built}, but the feature preset "
            f"uses note_chunk_tokens={int(note_chunk_tokens)}; build a cache for it with `python -m "
            f"oci.longitudinal.mmai_v23 prepare --note-chunk-tokens {int(note_chunk_tokens)} "
            f"--output-dir NEW_DIR` (scripts/prepare_mmai_v23_cache_h200.sh: NOTE_CHUNK_TOKENS)"
        )


def _add_unmeasured_confounder(t_signal, y_base, rng, prior, n_tot, *, sign_mode="same", sign_seed=0):
    """Add Stream A's optional unmeasured confounder (at most 20% of episodes).

    ``sign_mode="same"`` (legacy) adds it with the same sign to the treatment and
    outcome signals, so the confounding bias always has one sign.
    ``"independent"`` draws each sign from a dedicated stream seeded by
    ``[sign_seed, 0x5151]``; the episode's own ``rng`` is consumed exactly as in
    the legacy mode, so every other part of the episode is unchanged.
    """

    if sign_mode not in UNMEASURED_CONF_SIGNS:
        raise ValueError(f"sign_mode must be one of {UNMEASURED_CONF_SIGNS}")
    if rng.random() < min(prior.unmeasured_conf_prob, 0.20):
        u_lat = rng.standard_normal(n_tot).astype(np.float32)
        u_str = float(rng.uniform(0.25, 0.65))
        if sign_mode == "same":
            t_signal = t_signal + u_str * u_lat
            y_base = y_base + u_str * u_lat
        else:
            s_t, s_y = np.random.default_rng([int(sign_seed), 0x5151]).choice((-1.0, 1.0), size=2)
            t_signal = t_signal + (float(s_t) * u_str) * u_lat
            y_base = y_base + (float(s_y) * u_str) * u_lat
    return t_signal, y_base


def _legacy_v23_mechanism(F_std, valid_bin, pres_loc_start, rng, seed, prior, numeric_factor_boost,
                          dgp_mode, unmeasured_conf_sign):
    """Reproduce the original v23 equations for archived runs and the independent monitor."""
    from oci.tabular_pfn.historical_families import (
        _apply_nonlinear,
        _eval_rule_ensemble,
        _finalize_outcomes,
        _orthogonalize_interaction,
        _rbf_kernel_surface,
    )

    n_tot = len(F_std)
    n_avail = F_std.shape[1]

    # 3. Choose causal DGP regime & draw active real clinical + optional presence factors
    if dgp_mode is None:
        mode = str(rng.choice(V23_DGP_MODES, p=[0.35, 0.22, 0.18, 0.25]))
    else:
        mode = str(dgp_mode)
    is_null_hte = mode == "null_hte"

    perm = rng.permutation(n_avail)
    # Promote note-cadence features on presence episodes so they participate across roles
    if n_avail > pres_loc_start:
        pres_locs = np.arange(pres_loc_start, n_avail, dtype=np.int64)
        n_promote = min(len(pres_locs), int(rng.integers(1, min(3, len(pres_locs)) + 1)))
        picked_p = rng.choice(pres_locs, size=n_promote, replace=False)
        picked_p_set = set(picked_p.tolist())
        rest_p = np.asarray([int(i) for i in perm if int(i) not in picked_p_set], dtype=np.int64)
        perm = np.concatenate([picked_p, rest_p], axis=0)
    # Optional boost so continuous note-grounded clinical measurements (age, Hgb, Cr, tumor cm,
    # ECOG, longitudinal deltas) regularly serve as confounders & modifiers!
    elif numeric_factor_boost > 0.0 and rng.random() < numeric_factor_boost:
        cont_locs = np.flatnonzero(~valid_bin)
        if len(cont_locs) > 0:
            n_front = min(len(cont_locs), int(rng.integers(1, min(4, len(cont_locs)) + 1)))
            picked_cont = rng.choice(cont_locs, size=n_front, replace=False)
            picked_set = set(picked_cont.tolist())
            rest = np.asarray([int(i) for i in perm if int(i) not in picked_set], dtype=np.int64)
            perm = np.concatenate([picked_cont, rest], axis=0)

    if mode == "dense_nonlinear":
        n_conf = min(int(rng.integers(8, min(24, max(9, n_avail // 2)) + 1)), max(2, n_avail - 2))
        rem = n_avail - n_conf
        n_prog = min(int(rng.integers(2, min(10, max(3, rem // 2)) + 1)), max(0, rem - 1))
        rem -= n_prog
        n_mod = min(int(rng.integers(4, min(16, max(5, rem)) + 1)), max(1, rem)) if rem > 0 else 0
        n_dual = min(int(rng.integers(1, min(6, n_conf) + 1)), n_conf)
    else:
        n_conf = min(int(rng.integers(2, min(10, max(3, n_avail // 2)) + 1)), max(1, n_avail - 1))
        rem = n_avail - n_conf
        n_prog = min(int(rng.integers(1, min(6, max(2, rem // 2)) + 1)), max(0, rem))
        rem -= n_prog
        if is_null_hte:
            n_mod, n_dual = 0, 0
        elif mode == "epistatic_subgroup":
            n_mod = min(int(rng.integers(2, min(7, max(3, rem)) + 1)), max(0, rem))
            n_dual = min(int(rng.integers(0, min(3, n_conf) + 1)), n_conf)
            if n_mod + n_dual < 2 and n_conf >= 2:
                n_dual = min(2, n_conf)
        else:
            n_mod = min(int(rng.integers(1, min(6, max(2, rem)) + 1)), max(0, rem))
            n_dual = min(int(rng.integers(0, min(3, n_conf) + 1)), n_conf)
            if n_mod + n_dual == 0:
                n_dual = 1

    c_loc = perm[:n_conf]
    p_loc = perm[n_conf : n_conf + n_prog]
    m_loc = perm[n_conf + n_prog : n_conf + n_prog + n_mod]
    d_loc = c_loc[:n_dual] if n_dual > 0 else np.empty(0, dtype=np.int64)

    mech = str(rng.choice(["linear", "linear", "threshold", "quadratic", "hinge", "saturating"]))

    def _xf(loc_idx: np.ndarray) -> np.ndarray:
        if len(loc_idx) == 0:
            return np.empty((n_tot, 0), dtype=np.float32)
        cols_out = []
        for li in loc_idx:
            m_i = "linear" if valid_bin[li] else (mech if rng.random() < 0.65 else "linear")
            cols_out.append(_apply_nonlinear(F_std[:, li], m_i, rng))
        return np.stack(cols_out, axis=1)

    # Build treatment propensity & baseline outcome equations
    t_signal = np.zeros(n_tot, dtype=np.float32)
    y_base = np.zeros(n_tot, dtype=np.float32)
    ht_part = np.zeros(n_tot, dtype=np.float32)

    y_locs = np.unique(np.concatenate([c_loc, p_loc]))
    if len(m_loc) > 0 and mode != "epistatic_subgroup" and rng.random() < 0.45:
        y_locs = np.unique(np.concatenate([y_locs, m_loc]))

    if mode == "dense_nonlinear":
        if len(c_loc):
            t_lin = _standardize_vec(
                F_std[:, c_loc] @ rng.normal(0.0, 1.0 / math.sqrt(len(c_loc)), size=len(c_loc)).astype(np.float32)
            )
            t_nl = _rbf_kernel_surface(F_std[:, c_loc], rng)
            wt = float(rng.uniform(0.35, 0.75))
            t_signal = _standardize_vec((1.0 - wt) * t_lin + wt * t_nl)
        if len(y_locs):
            y_lin = _standardize_vec(
                F_std[:, y_locs] @ rng.normal(0.0, 1.0 / math.sqrt(len(y_locs)), size=len(y_locs)).astype(np.float32)
            )
            y_nl = _rbf_kernel_surface(F_std[:, y_locs], rng)
            wy = float(rng.uniform(0.35, 0.75))
            y_base = _standardize_vec((1.0 - wy) * y_lin + wy * y_nl)
    else:
        if len(c_loc):
            phi_t = _xf(c_loc)
            t_signal += phi_t @ rng.normal(0.0, 1.0 / math.sqrt(len(c_loc)), size=len(c_loc)).astype(np.float32)
            if len(c_loc) >= 2 and rng.random() < 0.45:
                for _ in range(int(rng.integers(1, min(4, len(c_loc)) + 1))):
                    a, b = rng.choice(len(c_loc), size=2, replace=False)
                    t_signal += float(rng.normal(0.0, 0.50)) * _standardize_vec(phi_t[:, a] * phi_t[:, b])
        if len(y_locs):
            phi_y = _xf(y_locs)
            y_base += phi_y @ rng.normal(0.0, 1.0 / math.sqrt(len(y_locs)), size=len(y_locs)).astype(np.float32)
            if len(y_locs) >= 2 and rng.random() < 0.55:
                for _ in range(int(rng.integers(1, min(5, len(y_locs)) + 1))):
                    a, b = rng.choice(len(y_locs), size=2, replace=False)
                    y_base += float(rng.normal(0.0, 0.50)) * _standardize_vec(phi_y[:, a] * phi_y[:, b])

    # Build HTE equation
    ht_locs = np.unique(np.concatenate([m_loc, d_loc])) if not is_null_hte else np.empty(0, dtype=np.int64)
    interaction_modifiers = set()
    if not is_null_hte and len(ht_locs) > 0:
        if mode == "epistatic_subgroup":
            if len(ht_locs) >= 2 and rng.random() < 0.55:
                # Strictly pure orthogonal M1 x M2 crossover epistasis (zero 1D slope!)
                n_pairs = int(rng.integers(2, min(6, len(ht_locs) * (len(ht_locs) - 1) // 2 + 1) + 1))
                for _ in range(n_pairs):
                    a, b = rng.choice(ht_locs, size=2, replace=False)
                    term = _orthogonalize_interaction(F_std[:, int(a)], F_std[:, int(b)])
                    if float(term.std()) > 1e-4:
                        ht_part += float(rng.normal(0.0, 1.0)) * term
            else:
                # Depth 2-3 biomarker / clinical conjunction subgroup rules
                ht_rules, _ = _eval_rule_ensemble(
                    F_std, ht_locs, int(rng.integers(2, 6)), rng, min_depth=2, max_depth=3
                )
                ht_part = ht_rules
            if float(ht_part.std()) < 1e-4:
                ht_part = F_std[:, int(ht_locs[0])]
        elif mode == "dense_nonlinear":
            ht_lin = _standardize_vec(
                F_std[:, ht_locs] @ rng.normal(0.0, 1.0 / math.sqrt(len(ht_locs)), size=len(ht_locs)).astype(np.float32)
            )
            ht_nl = _rbf_kernel_surface(F_std[:, ht_locs], rng)
            wh = float(rng.uniform(0.45, 0.85))
            ht_part = _standardize_vec((1.0 - wh) * ht_lin + wh * ht_nl)
        else:
            phi_h = _xf(ht_locs)
            ht_part += phi_h @ rng.normal(0.0, 1.0 / math.sqrt(len(ht_locs)), size=len(ht_locs)).astype(np.float32)
            if len(ht_locs) >= 2 and rng.random() < 0.45:
                for _ in range(int(rng.integers(1, min(3, len(ht_locs)) + 1))):
                    a, b = rng.choice(len(ht_locs), size=2, replace=False)
                    ht_part += float(rng.normal(0.0, 0.65)) * _standardize_vec(phi_h[:, a] * phi_h[:, b])
            if len(c_loc) >= 1 and rng.random() < 0.45:
                phi_c = _xf(c_loc)
                for _ in range(int(rng.integers(1, min(3, len(c_loc)) + 1))):
                    ci = int(rng.integers(0, len(c_loc)))
                    mi = int(rng.integers(0, len(ht_locs)))
                    interaction_modifiers.add(int(c_loc[ci]))
                    ht_part += float(rng.normal(0.0, 0.70)) * _standardize_vec(phi_c[:, ci] * phi_h[:, mi])

    # Optional unmeasured confounding (20%)
    t_signal, y_base = _add_unmeasured_confounder(
        t_signal, y_base, rng, prior, n_tot, sign_mode=unmeasured_conf_sign, sign_seed=seed
    )

    t_obs, y_obs, true_prop, true_y0, true_y1, true_ite, scale_mode, coefficient = _finalize_outcomes(
        t_signal, y_base, ht_part, not is_null_hte, prior, rng
    )

    return (t_obs, y_obs, true_prop, true_y0, true_y1, true_ite, scale_mode, coefficient, mode,
            is_null_hte, c_loc, p_loc, ht_locs, y_locs, interaction_modifiers)


class MMAIv23EpisodeStore:
    """Memory-mapped MMAI v23 long-note cache + on-the-fly causal study re-equater."""

    def __init__(self, cache_dir: str | Path, split: str = "train_unseen"):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.manifest = json.loads((self.cache_dir / "manifest.json").read_text(encoding="utf-8"))
        sp_dir = self.cache_dir / split
        if not sp_dir.is_dir():
            raise FileNotFoundError(f"Split {split!r} not found in {self.cache_dir}")

        self.sent_embs = np.load(sp_dir / "sent_embs.fp16.npy", mmap_mode="r")
        self.sent_offsets = np.load(sp_dir / "sent_offsets.int64.npy")
        self.timeline_meta = np.load(sp_dir / "timeline_meta.fp32.npy")
        self.causal_factors = np.load(sp_dir / "causal_factors.fp32.npy")
        self.cancer_group = np.load(sp_dir / "cancer_group.int32.npy")
        self.patient_ids: list[str] = json.loads(
            (sp_dir / "patient_ids.json").read_text(encoding="utf-8")
        )
        self.factor_names: list[str] = list(self.manifest["vocab"]["factor_names"])
        self.factor_is_binary = np.asarray(self.manifest["vocab"]["factor_is_binary"], dtype=bool)
        self.num_patients = len(self.patient_ids)
        #: Token budget of the cached text units (0: legacy clauses; see ``note_chunks``).
        self.note_chunk_tokens = int(self.manifest.get("note_chunk_tokens") or 0)

        # Optional v8 (CACHE_FORMAT_VERSION >= 2) numeric, note-stream, and lexical sidecars
        self.has_num_cache = (
            (sp_dir / "num_embs.fp16.npy").is_file()
            and (sp_dir / "num_vals.fp32.npy").is_file()
            and (sp_dir / "num_pos.fp16.npy").is_file()
            and (sp_dir / "num_offsets.int64.npy").is_file()
        )
        if self.has_num_cache:
            self.num_embs = np.load(sp_dir / "num_embs.fp16.npy", mmap_mode="r")
            self.num_vals = np.load(sp_dir / "num_vals.fp32.npy", mmap_mode="r")
            self.num_pos = np.load(sp_dir / "num_pos.fp16.npy", mmap_mode="r")
            self.num_offsets = np.load(sp_dir / "num_offsets.int64.npy")
            self.num_note_local = (
                np.load(sp_dir / "num_note_local.int16.npy", mmap_mode="r")
                if (sp_dir / "num_note_local.int16.npy").is_file()
                else None
            )
        else:
            self.num_embs = self.num_vals = self.num_pos = self.num_offsets = self.num_note_local = None

        self.has_note_stream_cache = (
            self.has_num_cache
            and self.num_note_local is not None
            and (sp_dir / "note_embs.fp16.npy").is_file()
            and (sp_dir / "note_days.fp32.npy").is_file()
            and (sp_dir / "note_offsets.int64.npy").is_file()
        )
        if self.has_note_stream_cache:
            self.note_embs = np.load(sp_dir / "note_embs.fp16.npy", mmap_mode="r")
            self.note_days = np.load(sp_dir / "note_days.fp32.npy", mmap_mode="r")
            self.note_offsets = np.load(sp_dir / "note_offsets.int64.npy")
        else:
            self.note_embs = self.note_days = self.note_offsets = None

        # Per-note provenance (cache format >= 3): needed to thin every note-derived channel
        self.has_note_provenance_cache = bool(
            self.has_note_stream_cache
            and (sp_dir / "sent_note_local.int16.npy").is_file()
            and (sp_dir / "note_timeline_parts.int32.npy").is_file()
        )
        if self.has_note_provenance_cache:
            self.sent_note_local = np.load(sp_dir / "sent_note_local.int16.npy", mmap_mode="r")
            self.note_timeline_parts = np.load(sp_dir / "note_timeline_parts.int32.npy", mmap_mode="r")
            self.has_note_provenance_cache = bool(
                len(self.sent_note_local) == int(self.sent_offsets[-1])
                and self.note_timeline_parts.shape == (int(self.note_offsets[-1]), NOTE_TIMELINE_PARTS_DIM)
                and bool((np.asarray(self.sent_note_local) >= 0).all())
                and bool((np.asarray(self.note_timeline_parts[:, 1]) >= 0).all())
            )
        if not self.has_note_provenance_cache:
            self.sent_note_local = self.note_timeline_parts = None

        self.has_lex_cache = (
            (sp_dir / "lex_csr_indptr.int64.npy").is_file()
            and (sp_dir / "lex_csr_indices.int16.npy").is_file()
            and (sp_dir / "lex_csr_data.fp16.npy").is_file()
        )
        if self.has_lex_cache:
            self.lex_indptr = np.load(sp_dir / "lex_csr_indptr.int64.npy")
            self.lex_indices = np.load(sp_dir / "lex_csr_indices.int16.npy", mmap_mode="r")
            self.lex_data = np.load(sp_dir / "lex_csr_data.fp16.npy", mmap_mode="r")
            self.lex_buckets = int(self.manifest.get("lexical_buckets") or LEXICAL_BUCKETS)
        else:
            self.lex_indptr = self.lex_indices = self.lex_data = None
            self.lex_buckets = 0

        # Pre-index patients by cancer group for fast realistic single-cancer cohort draws
        self.group_to_indices: dict[int, np.ndarray] = {}
        for g in np.unique(self.cancer_group):
            self.group_to_indices[int(g)] = np.where(self.cancer_group == g)[0]

        # Precompute split-level median fill values for continuous factors (e.g. age, stage, labs)
        self._col_medians = np.zeros(self.causal_factors.shape[1], dtype=np.float32)
        for j in range(self.causal_factors.shape[1]):
            col = self.causal_factors[:, j]
            fin = col[np.isfinite(col)]
            self._col_medians[j] = float(np.median(fin)) if len(fin) > 0 else 0.0

    def _materialize_lex_rows(self, indices: np.ndarray, device: torch.device) -> torch.Tensor:
        assert self.has_lex_cache
        n = len(indices)
        dense = np.zeros((n, self.lex_buckets), dtype=np.float32)
        for row_i, p_idx in enumerate(indices):
            s0 = int(self.lex_indptr[p_idx])
            s1 = int(self.lex_indptr[p_idx + 1])
            if s1 > s0:
                cols = np.asarray(self.lex_indices[s0:s1], dtype=np.int64)
                vals = np.asarray(self.lex_data[s0:s1], dtype=np.float32)
                dense[row_i, cols] = vals
        return torch.from_numpy(dense).to(device)

    def _gather_note_stream(
        self,
        indices: np.ndarray,
        device: torch.device,
        *,
        include_chunks: bool = False,
        include_types: bool = False,
        day_shift: np.ndarray | None = None,
    ) -> NoteNumericStreamData:
        """Note stream of ``indices``. ``include_chunks`` adds every cached text unit with its
        note (the chunk stream), ``include_types`` each note's canonical type
        (:func:`~oci.longitudinal.note_types.v23_type_to_canonical`; both need per-note
        provenance), and ``day_shift`` subtracts a per-patient gap from the note days."""
        assert self.has_note_stream_cache
        if (include_chunks or include_types) and not self.has_note_provenance_cache:
            raise ValueError(
                f"the chunk stream and note types need per-note provenance (cache format 3) in "
                f"{self.cache_dir / self.split}; rebuild the cache with `prepare`"
            )
        dim = int(self.note_embs.shape[1])
        c_e_chunks: list[np.ndarray] = []
        c_gn_chunks: list[np.ndarray] = []
        t_chunks: list[np.ndarray] = []
        note_e_chunks: list[np.ndarray] = []
        note_days_lists: list[list[float]] = []
        note_lengths: list[int] = []
        flat_times: list[list[float]] = []

        m_e_chunks: list[np.ndarray] = []
        m_v_chunks: list[np.ndarray] = []
        m_gn_chunks: list[np.ndarray] = []
        note_base = 0

        for p_i, p_idx in enumerate(indices):
            n0 = int(self.note_offsets[p_idx])
            n1 = int(self.note_offsets[p_idx + 1])
            n_len = n1 - n0
            note_lengths.append(n_len)
            if n_len > 0:
                note_e_chunks.append(np.asarray(self.note_embs[n0:n1], dtype=np.float32))
                if day_shift is None:
                    d_arr = np.asarray(self.note_days[n0:n1], dtype=np.float32).tolist()
                else:
                    d_arr = (np.asarray(self.note_days[n0:n1], dtype=np.float32)
                             - np.float32(day_shift[p_i])).tolist()
                note_days_lists.append(d_arr)
                flat_times.extend(days_to_event_times(d_arr))
                if include_types:
                    t_chunks.append(np.asarray(
                        [v23_type_to_canonical(int(t)) for t in self.note_timeline_parts[n0:n1, 0]], dtype=np.int64
                    ))
                if include_chunks:
                    s0, s1 = int(self.sent_offsets[p_idx]), int(self.sent_offsets[p_idx + 1])
                    if s1 > s0:
                        loc = np.clip(np.asarray(self.sent_note_local[s0:s1], dtype=np.int64), 0, n_len - 1)
                        order = np.argsort(loc, kind="stable")
                        c_e_chunks.append(np.asarray(self.sent_embs[s0:s1])[order])
                        c_gn_chunks.append(loc[order] + note_base)

                m0 = int(self.num_offsets[p_idx])
                m1 = int(self.num_offsets[p_idx + 1])
                if m1 > m0:
                    loc = np.clip(
                        np.asarray(self.num_note_local[m0:m1], dtype=np.int64), 0, n_len - 1
                    )
                    m_e_chunks.append(np.asarray(self.num_embs[m0:m1]))
                    m_v_chunks.append(np.asarray(self.num_vals[m0:m1], dtype=np.float32))
                    m_gn_chunks.append(loc + note_base)
            else:
                note_days_lists.append([])
            note_base += n_len

        if note_e_chunks:
            note_embs_t = torch.from_numpy(np.concatenate(note_e_chunks, axis=0)).to(device)
            note_times_t = torch.tensor(flat_times, device=device, dtype=torch.float32)
        else:
            note_embs_t = torch.empty((0, dim), device=device, dtype=torch.float32)
            note_times_t = torch.empty((0, 3), device=device, dtype=torch.float32)

        if m_e_chunks:
            m_ctx_t = torch.from_numpy(np.concatenate(m_e_chunks, axis=0)).to(device)
            if device.type != "cpu":
                m_ctx_t = m_ctx_t.float()
            m_val_t = torch.from_numpy(np.concatenate(m_v_chunks, axis=0)).to(device)
            m_gn_t = torch.from_numpy(np.concatenate(m_gn_chunks, axis=0)).to("cpu", dtype=torch.long)
            # Ensure global note index order (already sorted per patient in v2 caches, defensive guard)
            if len(m_gn_t) > 1 and bool((m_gn_t[1:] < m_gn_t[:-1]).any()):
                ord_m = torch.argsort(m_gn_t, stable=True)
                m_gn_t = m_gn_t[ord_m]
                ord_dev = ord_m.to(device)
                m_ctx_t = m_ctx_t[ord_dev]
                m_val_t = m_val_t[ord_dev]
        else:
            m_ctx_t = torch.empty((0, dim), device=device, dtype=torch.float32)
            m_val_t = torch.empty((0,), device=device, dtype=torch.float32)
            m_gn_t = torch.empty((0,), device="cpu", dtype=torch.long)

        out = NoteNumericStreamData(
            note_embs=note_embs_t,
            note_times=note_times_t,
            note_days=note_days_lists,
            note_lengths=note_lengths,
            mention_ctx=m_ctx_t,
            mention_vals=m_val_t,
            mention_note_idx=m_gn_t,
        )
        if include_chunks:
            out.chunk_embs = (torch.from_numpy(np.concatenate(c_e_chunks, axis=0)).to(device)
                              if c_e_chunks else torch.empty((0, int(self.sent_embs.shape[1])), device=device,
                                                             dtype=torch.float16))
            out.chunk_note_idx = (torch.from_numpy(np.concatenate(c_gn_chunks).astype(np.int64))
                                  if c_gn_chunks else torch.empty((0,), dtype=torch.long))
        if include_types:
            out.note_type_ids = (torch.from_numpy(np.concatenate(t_chunks).astype(np.int64))
                                 if t_chunks else torch.empty((0,), dtype=torch.long))
        return out

    def _thin_note_stream_and_cadence(
        self,
        ns: NoteNumericStreamData,
        keep_probs: np.ndarray | None,
        rng: np.random.Generator,
        device: torch.device,
        *,
        return_kept: bool = False,
    ):
        """Optionally thin per-patient notes in ``ns`` and compute 10-d cadence stats.

        Returns ``(ns, cadence)``, or ``(ns, cadence, kept)`` with ``return_kept=True``, where
        ``kept`` lists each patient's retained local note indices (``None`` without thinning).
        """
        n_pats = ns.num_patients
        total_notes = int(len(ns.note_embs))
        if total_notes == 0:
            empty_cad = np.zeros((n_pats, NOTE_CADENCE_SIZE), dtype=np.float32)
            if return_kept:
                return ns, empty_cad, (None if keep_probs is None else [[] for _ in range(n_pats)])
            return ns, empty_cad

        m_note_cpu = ns.mention_note_idx.detach().cpu().numpy() if len(ns.mention_note_idx) > 0 else np.empty(0, dtype=np.int64)
        m_counts_orig = np.bincount(m_note_cpu, minlength=total_notes) if len(m_note_cpu) > 0 else np.zeros(total_notes, dtype=np.int64)

        if keep_probs is None:
            cad = np.zeros((n_pats, NOTE_CADENCE_SIZE), dtype=np.float32)
            cursor = 0
            for p_i, (n_len, d_list) in enumerate(zip(ns.note_lengths, ns.note_days)):
                n_m = int(m_counts_orig[cursor : cursor + n_len].sum()) if n_len > 0 else 0
                cursor += n_len
                cad[p_i] = note_cadence_stats([float(d) for d in d_list], numeric_mention_count=n_m)
            return (ns, cad, None) if return_kept else (ns, cad)

        # Thin notes per patient while preserving chronological order & updating mention indices
        keep_global: list[int] = []
        old_to_new = np.full(total_notes, -1, dtype=np.int64)
        new_lengths: list[int] = []
        new_days: list[list[float]] = []
        new_times_flat: list[list[float]] = []
        cad = np.zeros((n_pats, NOTE_CADENCE_SIZE), dtype=np.float32)
        kept_all: list[list[int]] = []
        cursor = 0
        for p_i, (n_len, d_list) in enumerate(zip(ns.note_lengths, ns.note_days)):
            kp = float(np.clip(keep_probs[p_i], 0.15, 1.0))
            kept_local: list[int] = []
            if n_len > 0:
                mask = rng.random(n_len) < kp
                if not mask.any() and (kp > 0.25 or rng.random() < 0.85):
                    mask[-1] = True  # retain at least latest note for most patients
                kept_local = np.flatnonzero(mask).tolist()
            kept_all.append(kept_local)
            p_days: list[float] = []
            p_mentions = 0
            for loc in kept_local:
                g_old = cursor + loc
                old_to_new[g_old] = len(keep_global)
                keep_global.append(g_old)
                p_days.append(float(d_list[loc]))
                p_mentions += int(m_counts_orig[g_old])
            cursor += n_len
            new_lengths.append(len(p_days))
            new_days.append(p_days)
            if p_days:
                new_times_flat.extend(days_to_event_times(p_days))
            cad[p_i] = note_cadence_stats(p_days, numeric_mention_count=p_mentions)

        if ns.chunk_embs is not None or ns.note_type_ids is not None:
            # Chunk stream or note types: keep them with their notes
            thinned = ns.select_notes(keep_global, new_lengths, new_days, device)
            return (thinned, cad, kept_all) if return_kept else (thinned, cad)
        if not keep_global:
            empty_ns = NoteNumericStreamData.empty(n_pats, int(ns.note_embs.shape[1]), device)
            return (empty_ns, cad, kept_all) if return_kept else (empty_ns, cad)

        kg_t = torch.tensor(keep_global, device=ns.note_embs.device, dtype=torch.long)
        new_embs = ns.note_embs[kg_t]
        new_times = torch.tensor(new_times_flat, device=device, dtype=torch.float32)
        if len(m_note_cpu) > 0:
            mapped = old_to_new[m_note_cpu]
            valid_m = mapped >= 0
            if valid_m.any():
                vm_t = torch.from_numpy(np.flatnonzero(valid_m)).to(device=ns.mention_ctx.device, dtype=torch.long)
                new_m_ctx = ns.mention_ctx[vm_t]
                new_m_vals = ns.mention_vals[vm_t]
                new_m_idx = torch.from_numpy(mapped[valid_m]).to(device=device, dtype=torch.long)
            else:
                new_m_ctx = ns.mention_ctx.new_empty((0, ns.mention_ctx.shape[1]))
                new_m_vals = ns.mention_vals.new_empty((0,))
                new_m_idx = torch.empty((0,), device=device, dtype=torch.long)
        else:
            new_m_ctx = ns.mention_ctx
            new_m_vals = ns.mention_vals
            new_m_idx = ns.mention_note_idx

        thinned = NoteNumericStreamData(
            note_embs=new_embs,
            note_times=new_times,
            note_days=new_days,
            note_lengths=new_lengths,
            mention_ctx=new_m_ctx,
            mention_vals=new_m_vals,
            mention_note_idx=new_m_idx,
        )
        return (thinned, cad, kept_all) if return_kept else (thinned, cad)

    def _rich_timeline_rows(self, sel: np.ndarray, kept: list[list[int]] | None) -> np.ndarray:
        """Rich note timeline (``note_types.RICH_TIMELINE_DIM`` columns, canonical note types)
        per selected patient over all notes (``kept`` None) or the retained notes."""
        assert self.has_note_provenance_cache
        rows = np.zeros((len(sel), RICH_TIMELINE_DIM), dtype=np.float32)
        for i, p_idx in enumerate(sel):
            n0, n1 = int(self.note_offsets[p_idx]), int(self.note_offsets[p_idx + 1])
            parts = np.asarray(self.note_timeline_parts[n0:n1], dtype=np.int64).reshape(-1, NOTE_TIMELINE_PARTS_DIM)
            if kept is not None:
                parts = parts[np.asarray(kept[i], dtype=np.int64)]
            if not len(parts):
                continue
            rows[i] = rich_timeline_features_from_parts(
                [v23_type_to_canonical(int(t)) for t in parts[:, 0]],
                parts[:, 1].tolist(),
                [float(o) for o in parts[:, 2] if o > 0],
            )
        return rows

    def _thinned_timeline_rows(self, sel: np.ndarray, kept: list[list[int]]) -> np.ndarray:
        """16 timeline features per selected patient, recomputed over the retained notes only."""
        assert self.has_note_provenance_cache
        rows = np.zeros((len(sel), TIMELINE_META_DIM), dtype=np.float32)
        for i, (p_idx, kept_local) in enumerate(zip(sel, kept)):
            if not kept_local:
                continue
            n0 = int(self.note_offsets[p_idx])
            parts = np.asarray(self.note_timeline_parts[n0 : n0 + max(kept_local) + 1], dtype=np.int64)
            parts = parts[np.asarray(kept_local, dtype=np.int64)]
            rows[i] = _timeline_features_from_parts(
                parts[:, 0].tolist(),
                parts[:, 1].tolist(),
                [float(o) for o in parts[:, 2] if o > 0],
            )
        return rows

    def _thinned_sentence_arrays(
        self, sel: np.ndarray, kept: list[list[int]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compact ``(sent_embs, sent_offsets)`` for the selected patients' retained notes."""
        assert self.has_note_provenance_cache
        dim = int(self.sent_embs.shape[1])
        chunks: list[np.ndarray] = []
        offsets = [0]
        for p_idx, kept_local in zip(sel, kept):
            s0, s1 = int(self.sent_offsets[p_idx]), int(self.sent_offsets[p_idx + 1])
            n_keep = 0
            if s1 > s0 and kept_local:
                loc = np.asarray(self.sent_note_local[s0:s1], dtype=np.int64)
                mask = np.isin(loc, np.asarray(kept_local, dtype=np.int64))
                n_keep = int(mask.sum())
                if n_keep:
                    chunks.append(np.asarray(self.sent_embs[s0:s1])[mask])
            offsets.append(offsets[-1] + n_keep)
        embs = np.concatenate(chunks, axis=0) if chunks else np.empty((0, dim), dtype=np.float16)
        return embs, np.asarray(offsets, dtype=np.int64)

    def _thinned_mention_arrays(
        self, sel: np.ndarray, kept: list[list[int]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compact ``(num_embs, num_vals, num_pos, num_offsets)`` for the retained notes.

        A mention's note position is recomputed over the retained notes exactly as the cache
        builder computes it (``rank / (n_kept - 1)``, ``1.0`` for a single note, stored fp16).
        """
        assert self.has_note_provenance_cache and self.has_num_cache
        dim = int(self.num_embs.shape[1])
        e_chunks: list[np.ndarray] = []
        v_chunks: list[np.ndarray] = []
        p_chunks: list[np.ndarray] = []
        offsets = [0]
        for p_idx, kept_local in zip(sel, kept):
            m0, m1 = int(self.num_offsets[p_idx]), int(self.num_offsets[p_idx + 1])
            n_len = int(self.note_offsets[p_idx + 1]) - int(self.note_offsets[p_idx])
            n_keep = 0
            if m1 > m0 and kept_local and n_len > 0:
                loc = np.clip(np.asarray(self.num_note_local[m0:m1], dtype=np.int64), 0, n_len - 1)
                rank = np.full(n_len, -1, dtype=np.int64)
                rank[np.asarray(kept_local, dtype=np.int64)] = np.arange(len(kept_local))
                new_rank = rank[loc]
                mask = new_rank >= 0
                n_keep = int(mask.sum())
                if n_keep:
                    n_kept = len(kept_local)
                    pos = [float(r) / float(n_kept - 1) if n_kept > 1 else 1.0 for r in new_rank[mask]]
                    e_chunks.append(np.asarray(self.num_embs[m0:m1])[mask])
                    v_chunks.append(np.asarray(self.num_vals[m0:m1], dtype=np.float32)[mask])
                    p_chunks.append(np.asarray(pos, dtype=np.float16))
            offsets.append(offsets[-1] + n_keep)
        return (
            np.concatenate(e_chunks, axis=0) if e_chunks else np.empty((0, dim), dtype=np.float16),
            np.concatenate(v_chunks, axis=0) if v_chunks else np.empty((0,), dtype=np.float32),
            np.concatenate(p_chunks, axis=0) if p_chunks else np.empty((0,), dtype=np.float16),
            np.asarray(offsets, dtype=np.int64),
        )

    def sample_episode(
        self,
        seed: int,
        n_ctx: int,
        n_q: int,
        device: str | torch.device,
        *,
        sent_km_k: int = 256,
        num_km_k: int = 0,
        num_km_tau: float = 0.70,
        lex_svd_dim: int = 0,
        lex_tfidf_dim: int = 0,
        lex_tfidf_max_corr: float = 0.60,
        include_note_stream: bool = False,
        include_note_cadence: bool = False,
        note_presence_prob: float = 0.0,
        within_cancer_prob: float = 0.65,
        notes_only_prob: float = 0.55,
        numeric_factor_boost: float = 0.0,
        dgp_mode: str | None = None,
        unified_prior=None,
        prior: PriorConfig = PriorConfig(),
        unmeasured_conf_sign: str = "same",
        include_chunk_stream: bool = False,
        note_type_vocab: str = "",
        note_day_shift_gaps: np.ndarray | None = None,
        host_note_stream: bool = False,
    ) -> dict[str, Any]:
        """Sample one long-note MMAI v23 causal study directly onto ``device``.

        ``include_chunk_stream`` adds every cached text unit to the note stream (for learned
        pooling within each note) and ``note_type_vocab`` (``note_types.NOTE_TYPE_VOCAB``)
        gives the note stream each note's canonical type and replaces the 16 timeline columns
        with the rich timeline over canonical types; both need per-note provenance (format
        3). ``note_day_shift_gaps`` (for example the training rich corpus's last-note-to-index
        gaps, ``rich_cache.rich_cache_last_note_gaps``) moves each patient's notes back by a
        gap drawn from it (a separate random stream, so every other draw is unchanged), since
        the cache dates every patient's last note at day 0: the note times and cadence are
        computed from the shifted days, and the timeline columns depend only on differences
        between note days. With the defaults episodes are unchanged. ``host_note_stream`` keeps
        the note stream in host memory (the temporal encoder moves each block of patients to its
        device; the same values); every other tensor is on ``device``.

        ``unmeasured_conf_sign`` (``"same"`` or ``"independent"``) sets the signs
        of the optional unmeasured confounder; see :func:`_add_unmeasured_confounder`.

        ``note_presence_prob > 0`` thins notes (MCAR or informative) in 40% of episodes and
        requires ``include_note_cadence`` and a cache with per-note provenance (format 3).
        A thinned episode rebuilds every note-derived channel from the retained notes: the
        note stream, cadence, SentKM (sentences of retained notes), NumKM (mentions of
        retained notes, positions recomputed), and the 16 timeline columns. The cache
        stores lexical counts per patient only, so thinned episodes omit the lexical SVD and
        TF-IDF columns rather than expose text from notes the episode treats as unrecorded.
        With ``note_presence_prob = 0`` episodes are unchanged.
        """
        if unmeasured_conf_sign not in UNMEASURED_CONF_SIGNS:
            raise ValueError(f"unmeasured_conf_sign must be one of {UNMEASURED_CONF_SIGNS}")
        if not 0.0 <= float(note_presence_prob) <= 1.0:
            raise ValueError("note_presence_prob must be in [0, 1]")
        if note_presence_prob > 0.0:
            if not include_note_cadence:
                raise ValueError("note_presence_prob > 0 requires include_note_cadence=True")
            if not self.has_note_provenance_cache:
                raise ValueError(
                    f"note_presence_prob > 0 requires per-note provenance sidecars "
                    f"(sent_note_local.int16.npy, note_timeline_parts.int32.npy) in "
                    f"{self.cache_dir / self.split}; rebuild the cache with `prepare`"
                )
        if note_type_vocab and note_type_vocab not in NOTE_TYPE_VOCABS:
            raise ValueError(f"note_type_vocab must be one of {NOTE_TYPE_VOCABS}")
        if (include_chunk_stream or note_type_vocab) and not self.has_note_provenance_cache:
            raise ValueError(
                f"include_chunk_stream and note_type_vocab need per-note provenance sidecars in "
                f"{self.cache_dir / self.split}; rebuild the cache with `prepare`"
            )
        dev = torch.device(device)
        rng = np.random.default_rng(seed)
        n_tot = min(int(n_ctx + n_q), self.num_patients)
        eff_q = min(int(n_q), max(1, n_tot // 5))
        eff_ctx = n_tot - eff_q
        day_shift = None
        if note_day_shift_gaps is not None:
            gaps = np.asarray(note_day_shift_gaps, dtype=np.float64)
            if not len(gaps) or not np.isfinite(gaps).all() or (gaps < 0).any():
                raise ValueError("note_day_shift_gaps must be a non-empty array of finite gaps >= 0")
            shift_rng = np.random.default_rng([int(seed), NOTE_DAY_SHIFT_RNG_TAG])
            day_shift = gaps[shift_rng.integers(0, len(gaps), size=n_tot)].astype(np.float32)

        # 1. Sample cohort: 65% realistic single-cancer study (when group is large enough) vs 35% pan-cancer
        eligible_groups = [
            g for g, idxs in self.group_to_indices.items()
            if len(idxs) >= n_tot and g != CANCER_GROUP_TO_ID["other"]
        ]
        if eligible_groups and rng.random() < within_cancer_prob:
            chosen_g = int(rng.choice(eligible_groups))
            pool_idx = self.group_to_indices[chosen_g]
            sel = rng.choice(pool_idx, size=n_tot, replace=False)
            cohort_scope = f"cancer:{CANCER_GROUPS[chosen_g]}"
        else:
            sel = rng.choice(self.num_patients, size=n_tot, replace=False)
            cohort_scope = "pan_cancer"

        ctx_idx = sel[:eff_ctx]
        q_idx = sel[eff_ctx:]

        # 2. Extract cohort's real mmai-clinical-extraction-v4 + note-numeric latent factors
        F_raw = self.causal_factors[sel].copy()
        F_fill = np.where(np.isfinite(F_raw), F_raw, self._col_medians[None, :]).astype(np.float32)
        col_std = F_fill.std(axis=0)
        col_mean = F_fill.mean(axis=0)
        col_obs_frac = np.isfinite(F_raw).mean(axis=0)
        valid_cols: list[int] = []
        for j in range(F_fill.shape[1]):
            if self.factor_is_binary[j]:
                if 0.03 <= col_mean[j] <= 0.97:
                    valid_cols.append(j)
            else:
                if col_std[j] > 0.08 and col_obs_frac[j] >= 0.10:
                    valid_cols.append(j)
        if len(valid_cols) < 4:
            # Fallback to highest-variance columns if cohort is unusually homogeneous
            valid_cols = list(np.argsort(-col_std)[: min(12, F_fill.shape[1])])

        valid_arr = np.asarray(valid_cols, dtype=np.int64)
        F_std = (F_fill[:, valid_arr] - col_mean[None, valid_arr]) / np.maximum(
            col_std[None, valid_arr], 1e-5
        )
        valid_bin = self.factor_is_binary[valid_arr]

        # Optional note-stream gathering + MCAR or informative/access-collider note thinning
        # + 10-d cadence features (computed strictly before DGP equation draws so thinned cadence
        # can participate cleanly as confounders, instruments, prognostic, or modifiers!).
        thin_mode = "none"
        cad_all_np: np.ndarray | None = None
        kept_notes: list[list[int]] | None = None
        note_stream_ctx = note_stream_q = None
        if (include_note_stream or include_note_cadence) and self.has_note_stream_cache:
            note_dev = torch.device("cpu") if host_note_stream else dev
            ns_all = self._gather_note_stream(
                sel, note_dev, include_chunks=bool(include_chunk_stream and include_note_stream),
                include_types=bool(note_type_vocab and include_note_stream), day_shift=day_shift,
            )
            keep_probs = None
            if note_presence_prob > 0.0:
                thin_u = float(rng.random())
                if thin_u < 0.15:
                    thin_mode = "mcar"
                    keep_probs = rng.uniform(0.30, 0.90, size=n_tot).astype(np.float32)
                elif thin_u < 0.40:
                    thin_mode = "access_collider"
                    sev_proxy = _standardize_vec(F_std[:, : min(6, F_std.shape[1])].mean(axis=1))
                    acc_lat = _standardize_vec(
                        -0.25 * sev_proxy + rng.standard_normal(n_tot).astype(np.float32)
                    )
                    keep_probs = (
                        1.0 / (1.0 + np.exp(-np.clip(0.6 + 0.55 * sev_proxy + 0.85 * acc_lat, -6.0, 6.0)))
                    ).astype(np.float32)
            ns_all, cad_all_np, kept_notes = self._thin_note_stream_and_cadence(
                ns_all, keep_probs, rng, note_dev, return_kept=True
            )
            if include_note_stream:
                note_stream_ctx = ns_all.slice_patients(0, eff_ctx)
                note_stream_q = ns_all.slice_patients(eff_ctx, n_tot)

        # Optionally append observed note-cadence/burst/dropout features into F_std so
        # Stream-A's nonlinear & interacting equations exercise note-level informative presence.
        if note_type_vocab:
            # Rich timeline over canonical note types (all notes, or the retained ones)
            tl_all = self._rich_timeline_rows(sel, kept_notes)
        else:
            tl_all = self.timeline_meta[sel].copy()
            if kept_notes is not None:
                # Thinned episode: all 16 timeline columns over the retained notes only
                tl_all = self._thinned_timeline_rows(sel, kept_notes)
        n_orig_valid = len(valid_arr)
        pres_loc_start = n_orig_valid
        if note_presence_prob > 0.0 and cad_all_np is not None and rng.random() < note_presence_prob:
            # Select [log1p(n_notes), count_14d, burst_14d, median_gap, dropoff_60d]
            cand_pres = np.column_stack(
                [tl_all[:, 0], cad_all_np[:, 0], cad_all_np[:, 3], cad_all_np[:, 5], cad_all_np[:, 8]]
            ).astype(np.float32)
            p_sds = cand_pres.std(axis=0)
            p_keep = np.flatnonzero(p_sds > 1e-4)
            if len(p_keep) > 0:
                pres_std = (cand_pres[:, p_keep] - cand_pres[:, p_keep].mean(axis=0, keepdims=True)) / np.maximum(
                    p_sds[None, p_keep], 1e-5
                )
                F_std = np.concatenate([F_std, pres_std], axis=1)
                valid_bin = np.concatenate([valid_bin, np.zeros(len(p_keep), dtype=bool)])

        # The training draw uses only episode-eligible factors. Clinical measurements
        # and cadence are already in F_std, before revealing a structured subset.
        unified = None
        if unified_prior is not None:
            from causal_programs.unified import draw_mechanism, render

            mech_seed = int(np.random.default_rng([int(seed), 0x413233]).integers(0, 2**63))
            from oci.tabular_pfn.prior import sample_outcome_type
            from .record_capture import utilization_censor_score
            unified = draw_mechanism(unified_prior, mech_seed, F_std, n_ctx=eff_ctx)
            native_type = sample_outcome_type(prior, np.random.default_rng([int(seed), 0x413234])) if prior else "binary"
            study = render(unified, native_type, censor_score=utilization_censor_score(tl_all[:, 0], eff_ctx)
                           if native_type == "rmst" else None)
            mode, scale_mode = "unified", study["meta"]["treatment_scale"]
            is_null_hte = study["meta"]["structural_constant"]
            t_obs, y_obs, true_prop = study["t"], study["y"], study["true_propensity"]
            true_y0, true_y1, true_ite = study["true_y0"], study["true_y1"], study["true_ite"]
            c_loc = np.flatnonzero(np.isin(unified.roles, [3, 5]))
            p_loc = np.flatnonzero(np.isin(unified.roles, [1, 2]))
            ht_locs = np.flatnonzero(unified.roles >= 4)
            coefficient = None
        else:
            (t_obs, y_obs, true_prop, true_y0, true_y1, true_ite, scale_mode, coefficient, mode,
             is_null_hte, c_loc, p_loc, ht_locs, y_locs, interaction_modifiers) = _legacy_v23_mechanism(
                F_std, valid_bin, pres_loc_start, rng, seed, prior, numeric_factor_boost,
                dgp_mode, unmeasured_conf_sign,
            )

        # 4. Compute strictly context-only GPU SentKM + optional NumKM + optional LexSVD
        # (thinned episodes project compact arrays holding only the retained notes' entries)
        thin_omitted: list[str] = []
        if kept_notes is not None:
            sent_src, sent_off = self._thinned_sentence_arrays(sel, kept_notes)
            sent_ctx_idx = np.arange(eff_ctx, dtype=np.int64)
            sent_q_idx = np.arange(eff_ctx, n_tot, dtype=np.int64)
        else:
            sent_src, sent_off, sent_ctx_idx, sent_q_idx = self.sent_embs, self.sent_offsets, ctx_idx, q_idx
        s_ctx, s_q = project_cached_sent_km(sent_src, sent_off, sent_ctx_idx, sent_q_idx, sent_km_k, dev)
        text_ctx_parts = [s_ctx]
        text_q_parts = [s_q]

        if num_km_k > 0 and self.has_num_cache:
            if kept_notes is not None:
                num_src = self._thinned_mention_arrays(sel, kept_notes)
            else:
                num_src = (self.num_embs, self.num_vals, self.num_pos, self.num_offsets)
            n_c, n_q_t = project_cached_num_km(
                *num_src,
                sent_ctx_idx,
                sent_q_idx,
                num_km_k,
                dev,
                tau=num_km_tau,
            )
            text_ctx_parts.append(n_c)
            text_q_parts.append(n_q_t)

        if (lex_svd_dim > 0 or lex_tfidf_dim > 0) and self.has_lex_cache and kept_notes is not None:
            thin_omitted.append("lexical")
        elif (lex_svd_dim > 0 or lex_tfidf_dim > 0) and self.has_lex_cache:
            c_lex = self._materialize_lex_rows(ctx_idx, dev)
            q_lex = self._materialize_lex_rows(q_idx, dev)
            if lex_svd_dim > 0:
                mu_l, basis_l, rms_l = _fit_lexical_basis(c_lex, lex_svd_dim)
                text_ctx_parts.append(((c_lex - mu_l) @ basis_l) / rms_l)
                text_q_parts.append(((q_lex - mu_l) @ basis_l) / rms_l)
            if lex_tfidf_dim > 0:
                tf_c, tf_q = project_dedup_tfidf_from_dense(
                    c_lex, q_lex, max_cols=lex_tfidf_dim, max_corr=lex_tfidf_max_corr
                )
                text_ctx_parts.append(tf_c)
                text_q_parts.append(tf_q)

        if include_note_cadence and cad_all_np is not None:
            tl_full = np.concatenate([tl_all, cad_all_np], axis=1).astype(np.float32)
        else:
            tl_full = tl_all
        tl_ctx = torch.from_numpy(tl_full[:eff_ctx]).to(dev)
        tl_q = torch.from_numpy(tl_full[eff_ctx:]).to(dev)
        text_ctx_parts.append(tl_ctx)
        text_q_parts.append(tl_q)

        # 5. Assemble observed input columns: notes-only vs hybrid structured + long-note
        is_notes_only = bool(rng.random() < notes_only_prob)
        n_tabular_cols = 0
        rev_loc_sorted = np.empty(0, dtype=np.int64)
        if is_notes_only:
            X_ctx = torch.cat(text_ctx_parts, dim=1)
            X_q = torch.cat(text_q_parts, dim=1)
            obs_mode = "notes_only"
        else:
            # Reveal a random 30-70% subset of active clinical factors as structured columns
            # (note-cadence columns >= n_orig_valid are already exposed via tl_full)
            active_loc = np.unique(np.concatenate([c_loc, p_loc, ht_locs]))
            active_clin = active_loc[active_loc < n_orig_valid]
            inactive_clin = np.setdiff1d(np.arange(n_orig_valid), active_clin)
            reveal_frac = float(rng.uniform(0.30, 0.70))
            if len(active_clin) > 0:
                n_rev = max(1, int(round(len(active_clin) * reveal_frac)))
                rev_act = rng.choice(active_clin, size=min(n_rev, len(active_clin)), replace=False)
            else:
                rev_act = np.empty(0, dtype=np.int64)
            n_inact_keep = min(len(inactive_clin), int(rng.integers(15, 65)))
            rev_inact = (
                rng.choice(inactive_clin, size=n_inact_keep, replace=False)
                if n_inact_keep > 0
                else np.empty(0, dtype=np.int64)
            )
            rev_loc_sorted = np.sort(np.concatenate([rev_act, rev_inact])).astype(np.int64)
            obs_orig = valid_arr[rev_loc_sorted]
            n_tabular_cols = int(len(obs_orig))
            X_struct_np = F_raw[:, obs_orig].copy()
            # Realistic EHR structured missingness (MCAR/MAR 0-30%) on half of hybrid episodes
            if rng.random() < 0.50 and X_struct_np.shape[1] > 0:
                miss_p = rng.uniform(0.0, 0.30, size=X_struct_np.shape[1]).astype(np.float32)
                miss_mask = rng.random(X_struct_np.shape) < miss_p[None, :]
                X_struct_np[miss_mask] = np.nan
            X_s_ctx = torch.from_numpy(X_struct_np[:eff_ctx]).to(dev)
            X_s_q = torch.from_numpy(X_struct_np[eff_ctx:]).to(dev)
            X_ctx = torch.cat([X_s_ctx, *text_ctx_parts], dim=1)
            X_q = torch.cat([X_s_q, *text_q_parts], dim=1)
            obs_mode = "hybrid"

        # Exact 6-class roles on leading revealed pre-structured columns & optional user role hints
        # (uses a dedicated RNG so legacy binary draws without role_hint_prob stay bit-identical).
        p_tot = int(X_ctx.shape[1])
        role_hints_t = None
        M_ctx_t = None
        M_q_t = None
        if n_tabular_cols > 0:
            M_ctx_t = (~torch.isfinite(X_ctx)).float()
            M_q_t = (~torch.isfinite(X_q)).float()
        n_active_cont = int(np.sum(~valid_bin[np.unique(np.concatenate([c_loc, ht_locs]))]))
        otype = "binary"
        event_ctx_t = None
        y_ctx_np = y_obs[:eff_ctx]
        t0_q_np = true_y0[eff_ctx:]
        t1_q_np = true_y1[eff_ctx:]
        ite_q_np = true_ite[eff_ctx:]
        if prior is not None and (
            getattr(prior, "continuous_outcome_prob", 0.0) > 0.0
            or getattr(prior, "survival_outcome_prob", 0.0) > 0.0
        ):
            from oci.tabular_pfn.prior import convert_study_outcome, sample_outcome_type
            from .record_capture import utilization_censor_score

            otype = native_type if unified is not None else sample_outcome_type(prior, rng)
            if otype != "binary":
                conv = study if unified is not None else convert_study_outcome(
                    {
                        "t": t_obs,
                        "y": y_obs,
                        "true_propensity": true_prop,
                        "true_y0": true_y0,
                        "true_y1": true_y1,
                        "true_ite": true_ite,
                        "_conversion_effect": coefficient,
                        "_unified": unified,
                        "meta": {"is_null_hte": is_null_hte},
                    },
                    otype,
                    rng,
                    censor_score=utilization_censor_score(tl_all[:, 0], eff_ctx),
                )
                y_ctx_np = conv["y"][:eff_ctx]
                t0_q_np = conv["true_y0"][eff_ctx:]
                t1_q_np = conv["true_y1"][eff_ctx:]
                ite_q_np = conv["true_ite"][eff_ctx:]
                scale_mode = str(conv["meta"].get("scale", scale_mode))
                if otype == "survival":
                    eta_obs_ctx = np.where(
                        t_obs[:eff_ctx] > 0.5, conv["true_y1"][:eff_ctx], conv["true_y0"][:eff_ctx]
                    )
                    shift = float(eta_obs_ctx.mean())
                    t0_q_np = t0_q_np - shift
                    t1_q_np = t1_q_np - shift
                if otype in ("survival", "rmst"):
                    event_ctx_t = torch.from_numpy(conv["event"][:eff_ctx]).to(dev)
        if n_tabular_cols > 0:
            if prior is not None and float(getattr(prior, "role_hint_prob", 0.0)) > 0.0:
                from oci.tabular_pfn.outcomes import sample_training_role_hints

                col_roles = np.zeros(p_tot, dtype=np.int64)
                if unified is not None:
                    col_roles[:n_tabular_cols] = unified.roles[rev_loc_sorted]
                else:
                    c_set = set(map(int, c_loc)) if np.ptp(true_prop) > 0 else set()
                    p_set = set(map(int, y_locs))
                    m_set = (set(map(int, ht_locs)) | interaction_modifiers) if (conv["meta"]["rmst"]["effect_structure"] == "heterogeneous" if otype == "rmst" else np.ptp(coefficient) > 1e-6) else set()
                    for j_col, loc_id in enumerate(rev_loc_sorted):
                        li = int(loc_id)
                        is_c = li in c_set
                        is_m = li in m_set
                        if is_c and is_m:
                            col_roles[j_col] = 5  # dual_role
                        elif is_m:
                            col_roles[j_col] = 4  # modifier
                        elif is_c:
                            col_roles[j_col] = 3  # confounder
                        elif li in p_set:
                            col_roles[j_col] = 2  # prognostic
                rh_np = sample_training_role_hints(
                    col_roles[:n_tabular_cols],
                    np.random.default_rng([int(seed) & 0xFFFFFFFF, 0x56323348]),
                    prob=float(prior.role_hint_prob), context=X_struct_np[:eff_ctx],
                )
                if rh_np is not None:
                    full_rh = np.zeros((p_tot, 2), dtype=np.float32)
                    full_rh[:n_tabular_cols] = rh_np
                    role_hints_t = torch.from_numpy(full_rh).to(dev)

        out = {
            "X_ctx": X_ctx,
            "X_q": X_q,
            "note_stream_ctx": note_stream_ctx,
            "note_stream_q": note_stream_q,
            "t_ctx": torch.from_numpy(t_obs[:eff_ctx]).to(dev),
            "y_ctx": torch.from_numpy(y_ctx_np).to(dev),
            "true_y0_q": torch.from_numpy(t0_q_np).to(dev),
            "true_y1_q": torch.from_numpy(t1_q_np).to(dev),
            "true_prop_q": torch.from_numpy(true_prop[eff_ctx:]).to(dev),
            "true_ite_q": ite_q_np,
            "meta": {
                "split": self.split,
                "cohort_scope": cohort_scope,
                "dgp_mode": mode,
                "obs_mode": obs_mode,
                "thin_mode": thin_mode,
                "thin_omitted": thin_omitted,
                "scale": scale_mode,
                **({key: conv["meta"][key] for key in ("horizon_days", "rmst", "is_null_hte", "ite_sd_days")}
                   if otype == "rmst" else {}),
                "outcome_type": otype,
                "n_ctx": eff_ctx,
                "n_q": eff_q,
                "p": int(X_ctx.shape[1]),
                "n_tabular_cols": n_tabular_cols,
                "n_conf": int(len(c_loc)),
                "n_mod": int(len(ht_locs)),
                "n_active_continuous": n_active_cont,
            },
        }
        if event_ctx_t is not None:
            out["event_ctx"] = event_ctx_t
        if M_ctx_t is not None:
            out["M_ctx"] = M_ctx_t
            out["M_q"] = M_q_t
        if role_hints_t is not None:
            out["role_hints"] = role_hints_t
        return out


# ==============================================================================
# 5. ZERO-SHOT HELD-OUT EVALUATION ON REALISTIC 14-NOTE MMAI V23 BENCHMARK
# ==============================================================================
@torch.inference_mode()
def evaluate_on_v23(
    tabular_head,
    store: MMAIv23EpisodeStore,
    *,
    precision: str = "fp32",
    unified_prior=None,
    studies: int = 32,
    context_size: int = 800,
    query_size: int = 128,
    sent_km_k: int = 256,
    num_km_k: int = 0,
    num_km_tau: float = 0.70,
    lex_svd_dim: int = 0,
    lex_tfidf_dim: int = 0,
    lex_tfidf_max_corr: float = 0.60,
    numeric_factor_boost: float = 0.0,
    include_note_cadence: bool = False,
    note_presence_prob: float = 0.0,
    seed: int = 777_001,
    notes_only_prob: float = 0.55,
    prior: PriorConfig = PriorConfig(),
    unmeasured_conf_sign: str = "same",
    include_chunk_stream: bool = False,
    note_type_vocab: str = "",
    note_day_shift_gaps: np.ndarray | None = None,
    host_note_stream: bool = False,
) -> dict[str, Any]:
    """Evaluate a ``SparseTabularCausalPFN`` or ``MultimodalTabularPFN`` on ``mmai/v23``.

    ``include_chunk_stream``, ``note_type_vocab``, ``note_day_shift_gaps``, and
    ``host_note_stream`` are passed to :meth:`MMAIv23EpisodeStore.sample_episode` (the chunk
    stream only with the note stream).
    """
    was_training = tabular_head.training
    tabular_head.eval()
    device = tabular_head.centers.device

    use_note_stream = bool(
        store.has_note_stream_cache
        and hasattr(tabular_head, "forward_notes_only_from_explicit")
        and getattr(tabular_head, "temporal_encoder", None) is not None
        and getattr(tabular_head.temporal_encoder, "has_note_numeric", False)
    )
    eff_num_km_k = int(num_km_k) if store.has_num_cache else 0
    eff_lex_dim = int(lex_svd_dim) if store.has_lex_cache else 0
    eff_lex_tfidf_dim = int(lex_tfidf_dim) if store.has_lex_cache else 0

    sq_cate, sq_zero, sq_arm, sq_risk, sq_prop = [], [], [], [], []
    ate_errs, within_rs = [], []
    by_mode: dict[str, dict[str, list]] = {}
    by_obs: dict[str, dict[str, list]] = {}
    monitor_records = []
    from oci.evaluation.cate_metrics import CohortPrediction, CohortTruth, score_cohorts, summarize
    from oci.tabular_pfn.outcomes import (
        cox_arm_log_hazard_centers, evaluation_scale, monitor_study_score, pooled_monitor_correlations, training_monitor_metrics,
    )

    harness_preds: list = []
    harness_truths: dict = {}

    context_sizes = []
    for i in range(studies):
        # Odd seeds strictly reserved for held-out evaluation!
        ep_seed = 2 * (seed + i) + 1
        ep = store.sample_episode(
            ep_seed,
            context_size,
            query_size,
            device,
            sent_km_k=sent_km_k,
            num_km_k=eff_num_km_k,
            num_km_tau=num_km_tau,
            lex_svd_dim=eff_lex_dim,
            lex_tfidf_dim=eff_lex_tfidf_dim,
            lex_tfidf_max_corr=lex_tfidf_max_corr,
            include_note_stream=use_note_stream,
            include_note_cadence=include_note_cadence,
            note_presence_prob=note_presence_prob,
            notes_only_prob=notes_only_prob,
            numeric_factor_boost=numeric_factor_boost,
            prior=prior, unified_prior=unified_prior,
            unmeasured_conf_sign=unmeasured_conf_sign,
            include_chunk_stream=bool(include_chunk_stream and use_note_stream),
            note_type_vocab=note_type_vocab,
            note_day_shift_gaps=note_day_shift_gaps,
            **({"host_note_stream": True} if host_note_stream else {}),
        )
        ep_otype = str(ep["meta"].get("outcome_type", "binary"))
        ep_ev = ep.get("event_ctx") if ep_otype in ("survival", "rmst") else None
        ep_rh = ep.get("role_hints")
        ep_mc = ep.get("M_ctx")
        ep_mq = ep.get("M_q")
        if use_note_stream and ep.get("note_stream_ctx") is not None:
            ol, pl, sc, _ = tabular_head.forward_notes_only_from_explicit(
                ep["X_ctx"],
                ep["X_q"],
                ep["note_stream_ctx"],
                ep["note_stream_q"],
                ep["t_ctx"],
                ep["y_ctx"],
                precision=precision, M_exp_ctx=ep_mc,
                M_exp_q=ep_mq,
                outcome_type=ep_otype,
                event_ctx=ep_ev,
                role_hints=ep_rh,
            )
        elif hasattr(tabular_head, "forward_tabular"):
            ol, pl, sc, _ = tabular_head.forward_tabular(
                ep["X_ctx"],
                ep["t_ctx"],
                ep["y_ctx"],
                ep["X_q"],
                M_ctx=ep_mc,
                M_q=ep_mq,
                outcome_type=ep_otype,
                event_ctx=ep_ev,
                role_hints=ep_rh,
            )
        else:
            ol, pl, sc, _ = tabular_head(
                ep["X_ctx"],
                ep["t_ctx"],
                ep["y_ctx"],
                ep["X_q"],
                M_ctx=ep_mc,
                M_q=ep_mq,
                outcome_type=ep_otype,
                event_ctx=ep_ev,
                role_hints=ep_rh,
            )
        pred_m, _ = tabular_head.risk_stats(ol, sc)
        pred_np = pred_m.float().cpu().numpy()
        pred_ite = pred_np[:, 1] - pred_np[:, 0]
        true_y0 = ep["true_y0_q"].float().cpu().numpy()
        true_y1 = ep["true_y1_q"].float().cpu().numpy()
        true_ite = ep["true_ite_q"]
        true_prop = ep["true_prop_q"].float().cpu().numpy()
        pred_prop = pl.float().sigmoid().cpu().numpy()

        context_sizes.append(len(ep["t_ctx"]))
        t_np = ep["t_ctx"].float().cpu().numpy()
        y_np = ep["y_ctx"].float().cpu().numpy()
        if ep_otype == "rmst":
            arm_ite = float((sc.rate[1] - sc.rate[0]).item())
        elif ep_otype == "survival" and ep_ev is not None:
            arm_c, _, _ = cox_arm_log_hazard_centers(ep["y_ctx"], ep_ev, ep["t_ctx"])
            arm_ite = float((arm_c[1] - arm_c[0]).item())
        else:
            fallback = float(y_np.mean()) if ep_otype == "continuous" else 0.5
            p1_bar = float(y_np[t_np > 0.5].mean()) if (t_np > 0.5).any() else fallback
            p0_bar = float(y_np[t_np <= 0.5].mean()) if (t_np <= 0.5).any() else fallback
            arm_ite = p1_bar - p0_bar

        err_c = (pred_ite - true_ite) ** 2
        norm_s = evaluation_scale(ep_otype, y_np)
        monitor_records.append(dict(
            outcome_type=ep_otype, outcome_scale=norm_s, pred_ite=pred_ite, true_ite=true_ite,
            arm_mean_err=arm_ite - true_ite, horizon_days=ep["meta"].get("horizon_days"),
        ))
        sq_cate.append(err_c)
        sq_zero.append(true_ite ** 2)
        sq_arm.append((arm_ite - true_ite) ** 2)
        sq_risk.append(((pred_np[:, 0] - true_y0) ** 2 + (pred_np[:, 1] - true_y1) ** 2) * 0.5)
        sq_prop.append((pred_prop - true_prop) ** 2)
        ate_errs.append(float(pred_ite.mean() - true_ite.mean()) ** 2)
        cohort = f"study_{i:05d}"
        oscale = norm_s
        harness_truths[cohort] = CohortTruth(
            cohort_id=cohort,
            true_ite=true_ite,
            true_y0=true_y0,
            true_y1=true_y1,
            true_prop=true_prop,
            outcome_type=ep_otype,
            outcome_scale=oscale,
        )
        harness_preds.append(CohortPrediction(cohort_id=cohort, method="model", cate=pred_ite,
                                              mu0=pred_np[:, 0], mu1=pred_np[:, 1], prop=pred_prop))
        harness_preds.append(CohortPrediction(cohort_id=cohort, method="arm_mean_raw",
                                              cate=np.full(true_ite.shape, arm_ite)))

        w_r = monitor_study_score(monitor_records[-1])["pearson"]
        if w_r is not None:
            within_rs.append(w_r)

        for bucket_map, key in ((by_mode, ep["meta"]["dgp_mode"]), (by_obs, ep["meta"]["obs_mode"])):
            b = bucket_map.setdefault(key, {"sq": [], "zero": [], "wr": [], "prop": []})
            b["sq"].append(err_c)
            b["zero"].append(true_ite ** 2)
            b["prop"].append((pred_prop - true_prop) ** 2)
            if w_r is not None:
                b["wr"].append(w_r)

    pool_r, _ = pooled_monitor_correlations(monitor_records)

    def _summarize_buckets(bmap):
        out = {}
        for k, v in sorted(bmap.items()):
            out[k] = {
                "studies": len(v["sq"]),
                "cate_rmse": float(np.sqrt(np.mean(np.concatenate(v["sq"])))),
                "zero_cate_rmse": float(np.sqrt(np.mean(np.concatenate(v["zero"])))),
                "within_r": float(np.mean(v["wr"])) if v["wr"] else None,
                "prop_rmse": float(np.sqrt(np.mean(np.concatenate(v["prop"])))),
            }
        return out

    if was_training:
        tabular_head.train()

    out_eval = {
        "split": store.split,
        "studies": studies,
        "context_size": context_size,
        "mean_n_ctx": float(np.mean(context_sizes)),
        "sent_km_k": sent_km_k,
        "num_km_k": eff_num_km_k,
        "lex_svd_dim": eff_lex_dim,
        "lex_tfidf_dim": eff_lex_tfidf_dim,
        "used_note_stream": use_note_stream,
        "cate_rmse": float(np.sqrt(np.mean(np.concatenate(sq_cate)))),
        "zero_cate_rmse": float(np.sqrt(np.mean(np.concatenate(sq_zero)))),
        "arm_mean_cate_rmse": float(np.sqrt(np.mean(np.concatenate(sq_arm)))),
        "within_r": float(np.mean(within_rs)) if within_rs else None,
        "pool_r": pool_r,
        "risk_rmse": float(np.sqrt(np.mean(np.concatenate(sq_risk)))),
        "prop_rmse": float(np.sqrt(np.mean(np.concatenate(sq_prop)))),
        "ate_rmse": float(np.sqrt(np.mean(ate_errs))),
        "by_dgp_mode": _summarize_buckets(by_mode),
        "by_obs_mode": _summarize_buckets(by_obs),
        "eval_seed": int(seed),
        "harness": summarize(score_cohorts(harness_preds, harness_truths), n_boot=1000),
    }
    out_eval.update(training_monitor_metrics(monitor_records))
    for metrics in out_eval.get("by_outcome_type", {}).values():
        metrics["within_r"] = metrics["within_study_cate_pearson"]
    return out_eval


# ==============================================================================
# 6. CLI ENTRYPOINT (python -m oci.longitudinal.mmai_v23 prepare|evaluate)
# ==============================================================================
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MMAI v23 long-note pan-cancer cache builder & MultimodalTabularPFN evaluator"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("prepare", help="Pre-embed v23 notes & extract causal factors into cache")
    pr.add_argument("--output-dir", required=True, type=Path)
    pr.add_argument("--notes-parquet", default=DEFAULT_V23_NOTES_PARQUET, type=Path)
    pr.add_argument("--meta-parquet", default=DEFAULT_V23_META_PARQUET, type=Path)
    pr.add_argument("--extraction-source", default=DEFAULT_V23_EXTRACTION_ROOT, type=Path)
    pr.add_argument("--backbone-path", default=DEFAULT_BACKBONE_PATH, type=Path)
    pr.add_argument("--tinyoncbert-manifest", default=DEFAULT_TINYONCBERT_MANIFEST, type=Path)
    pr.add_argument("--tinyoncbert-notes-cutoff", default=None, type=int)
    pr.add_argument("--include-seen-train", action="store_true")
    pr.add_argument("--allow-partial-extractions", action="store_true")
    pr.add_argument("--no-v8-numeric", action="store_true", help="Build legacy v1 cache without numeric/note/lex sidecars")
    pr.add_argument("--max-sentences-per-patient", default=320, type=int)
    pr.add_argument("--min-sentence-chars", default=12, type=int)
    pr.add_argument("--sent-batch-size", default=1024, type=int)
    pr.add_argument("--sent-max-length", default=96, type=int)
    pr.add_argument(
        "--note-chunk-tokens",
        default=0,
        type=int,
        help="Text units as clause-aware chunks of at most this many tokens, encoded without "
        "truncation (0: legacy clauses)",
    )
    pr.add_argument(
        "--undated-note-days",
        default="error",
        choices=UNDATED_NOTE_DAY_POLICIES,
        help="Notes without a usable day: error (default) stops the build; synthetic_spacing gives "
        "them the 30-day fill (recorded in the manifest)",
    )
    pr.add_argument("--flush-patients", default=256, type=int)
    pr.add_argument("--max-patients-per-split", default=None, type=int)
    pr.add_argument("--num-io-threads", default=16, type=int)
    pr.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    rb = sub.add_parser(
        "rebuild-factors",
        help="Refresh causal_factors.fp32.npy & vocab in-place on CPU without re-embedding notes",
    )
    rb.add_argument("--cache-dir", required=True, type=Path)
    rb.add_argument("--extraction-source", default=None, type=Path)
    rb.add_argument("--allow-partial-extractions", action="store_true")
    rb.add_argument("--top-k-biomarkers", default=250, type=int)
    rb.add_argument("--top-k-neg-biomarkers", default=100, type=int)
    rb.add_argument("--top-k-agents", default=100, type=int)
    rb.add_argument("--min-count", default=10, type=int)
    rb.add_argument("--num-io-threads", default=16, type=int)

    ev = sub.add_parser("evaluate", help="Evaluate a SparseTabularCausalPFN or MultimodalTabularPFN on v23 val/test")
    ev.add_argument("--cache-dir", required=True, type=Path)
    ev.add_argument("--split", default="validation")
    ev.add_argument("--precision", choices=("auto","bf16","fp32"), default=None)
    ev.add_argument("--prior-library", type=Path)
    ev.add_argument("--tabular-run-dir", default=None, type=Path)
    ev.add_argument("--multimodal-run-dir", default=None, type=Path)
    ev.add_argument("--backbone-path", default=DEFAULT_BACKBONE_PATH, type=Path)
    ev.add_argument("--studies", default=64, type=int)
    ev.add_argument("--context-size", default=800, type=int)
    ev.add_argument("--query-size", default=128, type=int)
    ev.add_argument("--sent-km-k", default=256, type=int)
    ev.add_argument("--num-km-k", default=None, type=int)
    ev.add_argument("--num-km-tau", default=0.70, type=float)
    ev.add_argument("--lex-svd-dim", default=None, type=int)
    ev.add_argument("--lex-tfidf-dim", default=None, type=int)
    ev.add_argument("--lex-tfidf-max-corr", default=None, type=float)
    ev.add_argument("--numeric-factor-boost", default=0.0, type=float)
    ev.add_argument("--notes-only-prob", default=0.55, type=float)
    ev.add_argument(
        "--seed",
        default=None,
        type=int,
        help="Development seed base. Omit to use the tier registry's validation_final base "
        "(benchmarks/pfn_tiers.json); mid-training selection uses the selection base.",
    )
    ev.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ev.add_argument("--output", default=None, type=Path)
    return parser


def _v23_eval_seed(seed: int | None) -> int:
    if seed is not None:
        return int(seed)
    from oci.evaluation.tiers import TierRegistry

    return TierRegistry.load().base_seed("mmai_v23", "validation_final")


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.cmd == "prepare":
        manifest = prepare_v23_cache(
            output_dir=args.output_dir,
            notes_parquet=args.notes_parquet,
            meta_parquet=args.meta_parquet,
            extraction_source=args.extraction_source,
            backbone_path=args.backbone_path,
            tinyoncbert_manifest=args.tinyoncbert_manifest,
            tinyoncbert_notes_cutoff=args.tinyoncbert_notes_cutoff,
            include_seen_train=args.include_seen_train,
            allow_partial_extractions=args.allow_partial_extractions,
            include_v8_numeric=not args.no_v8_numeric,
            max_sentences_per_patient=args.max_sentences_per_patient,
            min_sentence_chars=args.min_sentence_chars,
            sent_batch_size=args.sent_batch_size,
            sent_max_length=args.sent_max_length,
            flush_patients=args.flush_patients,
            max_patients_per_split=args.max_patients_per_split,
            device=args.device,
            num_io_threads=args.num_io_threads,
            note_chunk_tokens=args.note_chunk_tokens,
            undated_note_days=args.undated_note_days,
        )
        print(json.dumps({"splits": manifest["splits"], "elapsed_s": manifest["elapsed_s"]}, indent=2))
    elif args.cmd == "rebuild-factors":
        manifest = rebuild_v23_cache_factors(
            cache_dir=args.cache_dir,
            extraction_source=args.extraction_source,
            allow_partial_extractions=args.allow_partial_extractions,
            top_k_biomarkers=args.top_k_biomarkers,
            top_k_neg_biomarkers=args.top_k_neg_biomarkers,
            top_k_agents=args.top_k_agents,
            min_count=args.min_count,
            num_io_threads=args.num_io_threads,
        )
        v = manifest["vocab"]
        print(
            json.dumps(
                {
                    "num_factors": len(v["factor_names"]),
                    "pos_biomarkers": len(v["biomarkers"]),
                    "neg_biomarkers": len(v.get("neg_biomarkers") or []),
                    "agents": len(v["agents"]),
                    "elapsed_s": manifest["factors_rebuilt_elapsed_s"],
                },
                indent=2,
            )
        )
    elif args.cmd == "evaluate":
        from oci.tabular_pfn.training import load_tabular_run
        from .multimodal_pfn import _v23_rich_kwargs, load_multimodal_pfn_run

        store = MMAIv23EpisodeStore(args.cache_dir, split=args.split)
        results: dict[str, Any] = {}
        mm_m = mm_s = None
        if args.multimodal_run_dir is not None:
            mm_m, mm_s = load_multimodal_pfn_run(
                args.multimodal_run_dir,
                device=args.device,
                prefer_best=False,
                backbone_override=args.backbone_path,
            )
        eff_num_k = (
            args.num_km_k
            if args.num_km_k is not None
            else (
                int(mm_m.feature_cfg.num_km_k)
                if mm_m is not None
                else (128 if store.has_num_cache else 0)
            )
        )
        eff_lex_d = (
            args.lex_svd_dim
            if args.lex_svd_dim is not None
            else (
                int(mm_m.feature_cfg.lex_svd_dim)
                if mm_m is not None
                else (64 if store.has_lex_cache else 0)
            )
        )
        eff_lex_tfidf_d = (
            args.lex_tfidf_dim
            if args.lex_tfidf_dim is not None
            else (int(mm_m.feature_cfg.lex_tfidf_dim) if mm_m is not None else 0)
        )
        eff_lex_tfidf_mc = (
            args.lex_tfidf_max_corr
            if args.lex_tfidf_max_corr is not None
            else (float(mm_m.feature_cfg.lex_tfidf_max_corr) if mm_m is not None else 0.60)
        )
        def _saved_prior(saved: dict) -> PriorConfig | None:
            raw = saved.get("prior")
            if not isinstance(raw, dict):
                return None
            from dataclasses import fields

            valid = {f.name for f in fields(PriorConfig)}
            return PriorConfig(**{k: v for k, v in raw.items() if k in valid})

        def _source(saved):
            from oci.tabular_pfn.program_prior import load_library, UnifiedPrior
            settings = saved.get("settings", {})
            path = args.prior_library or settings.get("prior_library") or (saved.get("prior") or {}).get("library_path")
            lib = load_library(path) if path else None
            return dict(precision=args.precision or settings.get("precision","fp32"),
                        unified_prior=lib if isinstance(lib, UnifiedPrior) else None)

        if args.tabular_run_dir is not None:
            tab_m, tab_s = load_tabular_run(args.tabular_run_dir, device=args.device, prefer_best=False)
            res_t = evaluate_on_v23(
                tab_m,
                store,
                studies=args.studies,
                context_size=args.context_size,
                query_size=args.query_size,
                sent_km_k=args.sent_km_k,
                num_km_k=eff_num_k,
                num_km_tau=args.num_km_tau,
                lex_svd_dim=eff_lex_d,
                lex_tfidf_dim=eff_lex_tfidf_d,
                lex_tfidf_max_corr=eff_lex_tfidf_mc,
                numeric_factor_boost=args.numeric_factor_boost,
                seed=_v23_eval_seed(args.seed),
                notes_only_prob=args.notes_only_prob,
                prior=_saved_prior(tab_s), **_source(tab_s),
            )
            res_t["checkpoint_step"] = int(tab_s.get("step", -1))
            results["SparseTabularCausalPFN"] = res_t
        if mm_m is not None:
            # The cache's text units must be the model's, and the model's chunk stream and note
            # vocabulary reach the episodes as in training (rich presets only)
            check_v23_cache_note_units(store, int(mm_m.feature_cfg.note_chunk_tokens))
            mm_target = (
                mm_m
                if (
                    mm_m.temporal_encoder is not None
                    and mm_m.temporal_encoder.has_note_numeric
                    and store.has_note_stream_cache
                )
                else mm_m.tabular_head
            )
            res_b = evaluate_on_v23(
                mm_target,
                store,
                studies=args.studies,
                context_size=args.context_size,
                query_size=args.query_size,
                sent_km_k=args.sent_km_k,
                num_km_k=eff_num_k,
                num_km_tau=args.num_km_tau,
                lex_svd_dim=eff_lex_d,
                lex_tfidf_dim=eff_lex_tfidf_d,
                lex_tfidf_max_corr=eff_lex_tfidf_mc,
                numeric_factor_boost=args.numeric_factor_boost,
                include_note_cadence=bool(mm_m.feature_cfg.include_presence_features),
                seed=_v23_eval_seed(args.seed),
                notes_only_prob=args.notes_only_prob,
                prior=_saved_prior(mm_s), **_source(mm_s),
                **_v23_rich_kwargs(mm_m.feature_cfg, None),
            )
            res_b["checkpoint_step"] = int(mm_s.get("step", -1))
            results["MultimodalTabularPFN"] = res_b
        if not results:
            raise ValueError("Provide at least one of --tabular-run-dir or --multimodal-run-dir")
        text = json.dumps(results, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
