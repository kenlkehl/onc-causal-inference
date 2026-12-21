"""Clinical SPLADE v2: patient-disjoint, clause-scoped 3-channel (aff/neg/unc) sparse encoder.

Directly resolves every encoder and data-hygiene limitation identified in the 2026-12-20 audit:
1. **Strictly patient-disjoint partitioning FIRST (`train` 96% / `val` 2% / `test` 2%)** from raw
   ``all_synthetic_notes.parquet`` (upstream ``split == "train"`` only), with single-note window
   generation, hashed group/source pointers, and verified exact + token-subsequence overlap
   scrubbing at exact training token limits (64 / 256) published in ``manifest.json``.
2. **Strictly ``train``-only corpus transformations**: both pruned vocabulary DF selection
   (``V_p <= 6,000``) and ``google/embeddinggemma-biomed`` mean-centering vector ``mu_train``
   are fitted exclusively on the ``train`` partition.
3. **Explicit 3-channel token assertion gate (``aff``, ``neg``, ``unc``)** trained with:
   - Syntactic clause-scoped token assertion supervision (pure general English scope rules;
     zero clinical concept lists; abstains with ``-100`` on cues and ambiguous spans).
   - Online mixed-polarity multi-clause composition on real ``train`` sentences (both orders,
     varied connectors including subject-elided coordination and labeled sections) matching
     exact token labels AND exact compositional sparse max ``max(sg[z(s_1)], sg[z(s_2)])``.
   - Bidirectional ``aff <-> neg`` flips AND online ``aff -> unc`` flips with channel-swap
     alignment, plus channel purity applied ONLY to verified pure single-polarity sentences.

Strictly ZERO ``benchmarks`` imports, ZERO ``np.empty``, ZERO hardcoded clinical vocabulary.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from .clinical_splade import (
    BiomedClinicalSpladeModel,
    DEFAULT_BASE_MODEL,
    DEFAULT_TEACHER_MODEL,
    DEFAULT_TEACHER_PROMPT_NAME,
    _barrier,
    _flops_global_loss,
    _init_dist,
    _is_eligible_vocab_token,
    _is_main,
    _seed_everything,
    compute_window_step,
    load_clinical_splade_checkpoint,
    save_clinical_splade_checkpoint,
)
from .tinyoncbert import (
    DEFAULT_PARQUET,
    POLARITY_AFFIRMED,
    POLARITY_NEGATED,
    POLARITY_UNCERTAIN,
    _extract_contiguous_windows,
    _open_parquet_file,
    _sentence_digest,
    _water_fill_select,
    _write_parquet_shards,
    flip_clinical_negation,
    mask_tokens_bert,
    split_clinical_sentences,
    strip_markdown,
)

LOGGER = logging.getLogger(__name__)

PURITY_AFF = 0
PURITY_NEG = 1
PURITY_UNC = 2
PURITY_MIXED_OR_AMBIG = 3

DEFAULT_V2_WORK_DIR = "artifacts/clinical_splade_v2_biomedbert/work"
DEFAULT_V2_OUTPUT_DIR = "artifacts/clinical_splade_v2_biomedbert"
CURATED_V2_FORMAT_VERSION = 2


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ClinicalSpladeV2Config:
    """Configuration for 3-channel clause-scoped Clinical SPLADE v2."""

    base_model: str = DEFAULT_BASE_MODEL
    teacher_model: str = DEFAULT_TEACHER_MODEL
    teacher_prompt_name: str = DEFAULT_TEACHER_PROMPT_NAME
    parquet: str = DEFAULT_PARQUET
    curated_dir: str = f"{DEFAULT_V2_WORK_DIR}/curated_v2"
    work_dir: str = DEFAULT_V2_WORK_DIR
    output_dir: str = DEFAULT_V2_OUTPUT_DIR

    # Grouped curation quotas
    train_sentences: int = 1_200_000
    train_windows: int = 160_000
    val_sentences: int = 4_096
    val_windows: int = 512
    test_sentences: int = 4_096
    test_windows: int = 512
    markdown_strip_prob: float = 0.5

    # Strictly train-only pruned vocabulary (zero hardcoded clinical keywords)
    max_vocab: int = 6000
    df_min: float = 5e-5
    df_max: float = 0.25

    # Teacher precomputation
    teacher_batch_size: int = 512
    teacher_max_length: int = 128

    # Sequence lengths & 3-channel assertion architecture
    n_channels: int = 3
    sentence_max_length: int = 64
    window_max_length: int = 256
    max_sentences_per_window: int = 8

    # Loss weights
    lambda_rel: float = 1.0
    lambda_kl: float = 0.5
    kl_temp: float = 0.08
    lambda_neg: float = 0.6
    neg_margin: float = 0.12
    lambda_swap: float = 0.45
    lambda_unc_flip: float = 0.40
    lambda_pol: float = 0.35
    lambda_mix_comp: float = 0.65
    lambda_mix_pol: float = 0.45
    lambda_win: float = 0.50
    lambda_flops: float = 1.6e-2
    flops_warmup_frac: float = 0.30
    lambda_mlm: float = 0.20
    mlm_probability: float = 0.15
    lambda_dense: float = 0.10
    window_every: int = 4
    polarity_mask_tea_thresh: float = 0.20
    mix_pairs_per_gpu: int = 64
    unc_flips_per_gpu: int = 48

    # Optimization & runtime
    epochs: int = 2
    per_gpu_batch_size: int = 256
    per_gpu_window_batch_size: int = 32
    lr: float = 5e-5
    head_lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    log_every: int = 50
    eval_every: int = 500
    num_workers: int = 4
    seed: int = 42


# ---------------------------------------------------------------------------
# General Syntactic Clause-Scoped Token Assertion Labeler (ZERO domain words!)
# ---------------------------------------------------------------------------

# Purely general English syntactic triggers (NegEx / ConText style; zero disease/symptom words).
_HARD_CLAUSE_SPLIT_RE = re.compile(r"(?:\n+|;\s*|\|\s*|(?<!\d)\.(?:\s+|$))")
_WORD_SPAN_RE = re.compile(r"\([+-]\)|[A-Za-z0-9]+(?:[-'/][A-Za-z0-9]+)*|[?,:;]")

_NEUTRAL_SUBJECT_WORDS: frozenset[str] = frozenset(
    {
        "patient", "pt", "she", "he", "they", "subject", "individual",
        "the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "for", "with", "by", "from",
        "is", "are", "was", "were", "be", "been", "being", "there", "here", "this", "that",
    }
)

_CONTRAST_TERMINATORS: frozenset[str] = frozenset(
    {
        "but", "however", "although", "though", "yet", "whereas", "while",
        "except", "besides", "apart", "instead", "nevertheless", "nonetheless",
    }
)

_AFF_REASSERT_WORDS: frozenset[str] = frozenset(
    {
        "reports", "reported", "reporting",
        "endorses", "endorsed", "endorsing",
        "notes", "noted", "noting",
        "confirmed", "confirms", "confirming",
        "demonstrates", "demonstrated", "shows", "showed", "reveals", "revealed",
        "presents", "presented", "complains", "complained",
        "experiences", "experienced", "experiencing",
        "present", "positive", "active", "evident",
    }
)

_PRE_NEG_SINGLE: frozenset[str] = frozenset(
    {
        "no", "none", "neither", "nor", "never",
        "denies", "denied", "denying",
        "without", "absent", "absence", "negative", "unremarkable",
        "doesn't", "didn't", "don't", "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't",
    }
)

_POST_NEG_SINGLE: frozenset[str] = frozenset(
    {"absent", "excluded", "negative", "unremarkable"}
)

_PRE_UNC_SINGLE: frozenset[str] = frozenset(
    {
        "possible", "possibly", "probable", "probably", "likely",
        "suspicious", "suspicion", "questionable", "equivocal",
        "indeterminate", "uncertain", "unclear", "pending", "versus", "vs",
    }
)

_POST_UNC_SINGLE: frozenset[str] = frozenset(
    {"questionable", "equivocal", "indeterminate", "uncertain", "unclear", "pending", "?"}
)

_CONTRAST_MEDIA_WORDS: frozenset[str] = frozenset({"iv", "intravenous", "oral", "contrast"})

# Multi-word cue patterns matched over normalized lower-case token sequence
_MULTI_WORD_CUES: tuple[tuple[tuple[str, ...], str], ...] = (
    # Stability / absence-of-change phrases -> abstain (NOT negation of the underlying finding!)
    (("no", "interval", "change", "in"), "pre_abstain"),
    (("no", "interval", "change", "of"), "pre_abstain"),
    (("no", "change", "in"), "pre_abstain"),
    (("no", "change", "of"), "pre_abstain"),
    (("no", "worsening", "of"), "pre_abstain"),
    (("no", "worsening", "in"), "pre_abstain"),
    (("no", "progression", "of"), "pre_abstain"),
    (("no", "increase", "in"), "pre_abstain"),
    (("no", "significant", "change", "in"), "pre_abstain"),
    # Post-target uncertainty ("Y cannot be ruled out" / "Y cannot be excluded")
    (("cannot", "be", "ruled", "out"), "post_unc"),
    (("can", "not", "be", "ruled", "out"), "post_unc"),
    (("cannot", "be", "excluded"), "post_unc"),
    (("can", "not", "be", "excluded"), "post_unc"),
    # Uncertainty multi-word cues (e.g. "cannot rule out" is UNCERTAIN, not negated!)
    (("cannot", "rule", "out"), "pre_unc"),
    (("can", "not", "rule", "out"), "pre_unc"),
    (("unable", "to", "rule", "out"), "pre_unc"),
    (("cannot", "exclude"), "pre_unc"),
    (("unable", "to", "exclude"), "pre_unc"),
    (("cannot", "assess"), "pre_unc"),
    (("unable", "to", "assess"), "pre_unc"),
    (("cannot", "determine"), "pre_unc"),
    (("rule", "out"), "pre_unc"),
    (("r/o",), "pre_unc"),
    (("suspicious", "for"), "pre_unc"),
    (("suspicion", "for"), "pre_unc"),
    (("suspicion", "of"), "pre_unc"),
    (("concerning", "for"), "pre_unc"),
    (("concern", "for"), "pre_unc"),
    (("differential", "includes"), "pre_unc"),
    (("differential", "diagnosis"), "pre_unc"),
    (("may", "represent"), "pre_unc"),
    (("might", "represent"), "pre_unc"),
    (("could", "represent"), "pre_unc"),
    (("may", "indicate"), "pre_unc"),
    (("might", "indicate"), "pre_unc"),
    (("could", "indicate"), "pre_unc"),
    (("may", "be"), "pre_unc"),
    (("might", "be"), "pre_unc"),
    (("could", "be"), "pre_unc"),
    (("may", "have"), "pre_unc"),
    (("might", "have"), "pre_unc"),
    (("could", "have"), "pre_unc"),
    (("may", "suggest"), "pre_unc"),
    # Negation multi-word cues
    (("no", "evidence", "of"), "pre_neg"),
    (("no", "signs", "of"), "pre_neg"),
    (("no", "sign", "of"), "pre_neg"),
    (("no", "history", "of"), "pre_neg"),
    (("no", "findings", "of"), "pre_neg"),
    (("no", "indication", "of"), "pre_neg"),
    (("tested", "negative", "for"), "pre_neg"),
    (("negative", "for"), "pre_neg"),
    (("free", "of"), "pre_neg"),
    (("absence", "of"), "pre_neg"),
    (("does", "not", "have"), "pre_neg"),
    (("did", "not", "have"), "pre_neg"),
    (("do", "not", "have"), "pre_neg"),
    (("does", "not"), "pre_neg"),
    (("did", "not"), "pre_neg"),
    (("do", "not"), "pre_neg"),
    (("is", "not"), "pre_neg"),
    (("are", "not"), "pre_neg"),
    (("was", "not"), "pre_neg"),
    (("were", "not"), "pre_neg"),
    (("has", "not"), "pre_neg"),
    (("have", "not"), "pre_neg"),
    (("had", "not"), "pre_neg"),
    (("ruled", "out"), "post_or_pre_neg"),
    (("not", "present"), "post_or_pre_neg"),
    (("not", "noted"), "post_or_pre_neg"),
    (("not", "seen"), "post_or_pre_neg"),
    (("not", "identified"), "post_or_pre_neg"),
    (("not", "detected"), "post_or_pre_neg"),
    (("not", "observed"), "post_or_pre_neg"),
    (("not", "evident"), "post_or_pre_neg"),
    (("not", "demonstrated"), "post_or_pre_neg"),
    (("not", "palpable"), "post_or_pre_neg"),
    (("not", "appreciated"), "post_or_pre_neg"),
    (("not", "reported"), "post_or_pre_neg"),
    (("not", "endorsed"), "post_or_pre_neg"),
    # Affirmative multi-word cues
    (("positive", "for"), "pre_aff"),
    (("tested", "positive", "for"), "pre_aff"),
    (("presence", "of"), "pre_aff"),
    (("presents", "with"), "pre_aff"),
    (("presented", "with"), "pre_aff"),
    (("complains", "of"), "pre_aff"),
    (("complained", "of"), "pre_aff"),
    (("no", "doubt"), "pre_aff"),
)

_MAX_CUE_LEN = max(len(pat) for pat, _ in _MULTI_WORD_CUES)
_MULTI_WORD_CUE_MAP: dict[tuple[str, ...], str] = {pat: kind for pat, kind in _MULTI_WORD_CUES}


def _label_clause_word_spans(clause_text: str, base_offset: int) -> list[tuple[int, int, int]]:
    """Assign scoped assertion labels (0=aff, 1=neg, 2=unc, -100=ignore) to word spans in one clause."""
    raw_spans = [(m.start(), m.end(), m.group(0).lower()) for m in _WORD_SPAN_RE.finditer(clause_text)]
    if not raw_spans:
        return []
    words = [w for _, _, w in raw_spans]
    n_w = len(words)
    labels = [POLARITY_AFFIRMED] * n_w
    is_cue = [False] * n_w
    is_delim = [False] * n_w

    state = POLARITY_AFFIRMED
    # Track start index of the current local noun-phrase sub-segment (for post-target cues)
    seg_start = 0
    i = 0
    while i < n_w:
        w = words[i]

        # Punctuation boundaries inside a clause
        if w == "?":
            is_cue[i] = True
            labels[i] = -100
            for j in range(seg_start, i):
                if not is_cue[j] and labels[j] == POLARITY_AFFIRMED:
                    labels[j] = POLARITY_UNCERTAIN
            seg_start = i + 1
            state = POLARITY_AFFIRMED
            i += 1
            continue

        # Signed ROS markers: "X (+)" -> AFFIRMED, "Y (-)" -> NEGATED
        if w in ("(+)", "(-)"):
            is_cue[i] = True
            labels[i] = -100
            tgt_lab = POLARITY_AFFIRMED if w == "(+)" else POLARITY_NEGATED
            for j in range(seg_start, i):
                if not is_cue[j] and not is_delim[j] and words[j] not in _NEUTRAL_SUBJECT_WORDS:
                    labels[j] = tgt_lab
            state = POLARITY_AFFIRMED
            seg_start = i + 1
            i += 1
            continue

        if w == ":":
            is_delim[i] = True
            labels[i] = -100
            # Check post-colon yes/no answers ("X: yes", "Y: no") BEFORE header checks
            if i + 1 < n_w and words[i + 1] in ("yes", "no", "present", "absent", "positive", "negative"):
                ans_w = words[i + 1]
                is_val_end = (i + 2 == n_w) or (words[i + 2] in (",", "and", "but"))
                has_prev_c = any(
                    (not is_cue[j] and not is_delim[j] and words[j] not in _NEUTRAL_SUBJECT_WORDS)
                    for j in range(seg_start, i)
                )
                if is_val_end and has_prev_c:
                    is_cue[i + 1] = True
                    labels[i + 1] = -100
                    tgt_lab = (
                        POLARITY_AFFIRMED
                        if ans_w in ("yes", "present", "positive")
                        else POLARITY_NEGATED
                    )
                    for j in range(seg_start, i):
                        if not is_cue[j] and not is_delim[j] and words[j] not in _NEUTRAL_SUBJECT_WORDS:
                            labels[j] = tgt_lab
                    state = POLARITY_AFFIRMED
                    seg_start = i + 2
                    i += 2
                    continue
            # Check header word immediately before ":" ("Absent: Y", "Present: X", "Pending: Z")
            if i > 0:
                prev_w = words[i - 1]
                if prev_w in ("absent", "negatives", "negative", "denied", "denies", "none"):
                    state = POLARITY_NEGATED
                    labels[i - 1] = -100
                    is_cue[i - 1] = True
                elif prev_w in ("possible", "uncertain", "pending", "differential", "indeterminate", "equivocal"):
                    state = POLARITY_UNCERTAIN
                    labels[i - 1] = -100
                    is_cue[i - 1] = True
                elif prev_w in ("present", "positives", "positive", "confirmed", "reported", "findings", "active"):
                    state = POLARITY_AFFIRMED
                    labels[i - 1] = -100
                    is_cue[i - 1] = True
                else:
                    state = POLARITY_AFFIRMED
            seg_start = i + 1
            i += 1
            continue

        if w == ",":
            is_delim[i] = True
            labels[i] = -100
            # Comma does NOT cancel "denies a, b, and c", UNLESS followed by an explicit new
            # contrastive/affirmative/uncertainty/negation clause starter or elliptical "not".
            if i + 1 < n_w and (
                words[i + 1] in _CONTRAST_TERMINATORS
                or words[i + 1] in _AFF_REASSERT_WORDS
                or words[i + 1] in _PRE_UNC_SINGLE
                or words[i + 1] in _PRE_NEG_SINGLE
                or words[i + 1] == "not"
            ):
                state = POLARITY_AFFIRMED
                seg_start = i + 1
            i += 1
            continue

        # Elliptical negation ("but not Y", ", not Y"): standalone "not" right after boundary
        if w == "not" and (i == seg_start) and i > 0 and words[i - 1] in (",", "but", "however", "yet", "while"):
            is_cue[i] = True
            labels[i] = -100
            state = POLARITY_NEGATED
            seg_start = i + 1
            i += 1
            continue

        # Multi-word cue check (longest match first)
        matched_len = 0
        matched_kind = ""
        for k_len in range(min(_MAX_CUE_LEN, n_w - i), 1, -1):
            cand = tuple(words[i : i + k_len])
            kind = _MULTI_WORD_CUE_MAP.get(cand)
            if kind is not None:
                matched_len = k_len
                matched_kind = kind
                break
        if matched_len == 0:
            kind1 = _MULTI_WORD_CUE_MAP.get((w,))
            if kind1 is not None:
                matched_len = 1
                matched_kind = kind1

        if matched_len > 0:
            for k in range(i, i + matched_len):
                is_cue[k] = True
                labels[k] = -100
            if matched_kind == "pre_abstain":
                state = -100
                seg_start = i + matched_len
            elif matched_kind == "post_unc":
                for j in range(seg_start, i):
                    if not is_cue[j] and not is_delim[j] and words[j] not in _NEUTRAL_SUBJECT_WORDS:
                        labels[j] = POLARITY_UNCERTAIN if labels[j] == POLARITY_AFFIRMED else -100
                state = POLARITY_AFFIRMED
                seg_start = i + matched_len
            elif matched_kind == "pre_unc":
                # If already negated (e.g. "no suspicious ..."), abstain on ambiguous double scope
                state = -100 if state == POLARITY_NEGATED else POLARITY_UNCERTAIN
                seg_start = i + matched_len
            elif matched_kind == "pre_neg":
                state = -100 if state == POLARITY_UNCERTAIN else POLARITY_NEGATED
                seg_start = i + matched_len
            elif matched_kind == "pre_aff":
                state = POLARITY_AFFIRMED
                seg_start = i + matched_len
            elif matched_kind == "post_or_pre_neg":
                # Decide post vs pre: if preceding content words exist since seg_start and no content after
                # or followed by delimiter, apply retroactively; otherwise apply forward.
                has_prev_content = any(
                    (not is_cue[j] and not is_delim[j] and words[j] not in _NEUTRAL_SUBJECT_WORDS)
                    for j in range(seg_start, i)
                )
                has_next_content = (i + matched_len < n_w) and (words[i + matched_len] not in (",", ":", ";", "?"))
                if has_prev_content and not has_next_content:
                    for j in range(seg_start, i):
                        if not is_cue[j] and not is_delim[j]:
                            labels[j] = POLARITY_NEGATED if labels[j] == POLARITY_AFFIRMED else -100
                    state = POLARITY_AFFIRMED
                elif has_prev_content and has_next_content and words[i] in ("ruled", "not"):
                    # E.g. "X not seen, Y present" vs "not present in X"
                    if words[i + matched_len] in ("and", "but", "however", "while", "with", "for", "on", "in"):
                        for j in range(seg_start, i):
                            if not is_cue[j] and not is_delim[j]:
                                labels[j] = POLARITY_NEGATED if labels[j] == POLARITY_AFFIRMED else -100
                        state = POLARITY_AFFIRMED
                    else:
                        state = POLARITY_NEGATED
                else:
                    state = POLARITY_NEGATED
                seg_start = i + matched_len
            i += matched_len
            continue

        # Contrastive terminators reset scope to AFFIRMED
        if w in _CONTRAST_TERMINATORS:
            is_cue[i] = True
            labels[i] = -100
            state = POLARITY_AFFIRMED
            seg_start = i + 1
            i += 1
            continue

        # Coordinating conjunctions ("and", "or"): keep active scope UNLESS next word triggers a new verb/assertion
        if w in ("and", "or"):
            is_cue[i] = True
            labels[i] = -100
            if i + 1 < n_w and words[i + 1] in _AFF_REASSERT_WORDS:
                state = POLARITY_AFFIRMED
            seg_start = i + 1
            i += 1
            continue

        # Single-word affirmative re-assertion ("reports", "present", "confirmed", ...)
        if w in _AFF_REASSERT_WORDS:
            is_cue[i] = True
            labels[i] = -100
            if w in ("present", "positive", "evident") and state == POLARITY_AFFIRMED:
                # Post-positive marker ("falls present") — keep preceding words AFFIRMED
                seg_start = i + 1
            else:
                state = POLARITY_AFFIRMED
                seg_start = i + 1
            i += 1
            continue

        # Single-word pre-negation triggers
        if w in _PRE_NEG_SINGLE:
            # Exempt "without [IV/intravenous/oral] contrast"
            if w == "without":
                nxt1 = words[i + 1] if i + 1 < n_w else ""
                nxt2 = words[i + 2] if i + 2 < n_w else ""
                if nxt1 == "contrast" or (nxt1 in _CONTRAST_MEDIA_WORDS and nxt2 == "contrast"):
                    labels[i] = POLARITY_AFFIRMED
                    i += 1
                    continue
            # Check post-target single-word negation ("X absent", "X negative", "X unremarkable")
            if w in _POST_NEG_SINGLE:
                has_prev_content = any(
                    (not is_cue[j] and not is_delim[j] and words[j] not in _NEUTRAL_SUBJECT_WORDS)
                    for j in range(seg_start, i)
                )
                is_clause_end = (i + 1 == n_w) or (words[i + 1] in (",", "and", "but", "however", "while", "yet"))
                is_header = (i + 1 < n_w) and (words[i + 1] == ":")
                if has_prev_content and is_clause_end and not is_header:
                    is_cue[i] = True
                    labels[i] = -100
                    for j in range(seg_start, i):
                        if not is_cue[j] and not is_delim[j]:
                            labels[j] = POLARITY_NEGATED if labels[j] == POLARITY_AFFIRMED else -100
                    state = POLARITY_AFFIRMED
                    seg_start = i + 1
                    i += 1
                    continue
            is_cue[i] = True
            labels[i] = -100
            state = -100 if state == POLARITY_UNCERTAIN else POLARITY_NEGATED
            seg_start = i + 1
            i += 1
            continue

        # Single-word uncertainty triggers (pre or post)
        if w in _PRE_UNC_SINGLE:
            if w in _POST_UNC_SINGLE:
                has_prev_content = any(
                    (not is_cue[j] and not is_delim[j] and words[j] not in _NEUTRAL_SUBJECT_WORDS)
                    for j in range(seg_start, i)
                )
                is_clause_end = (i + 1 == n_w) or (words[i + 1] in (",", "and", "but", "however", "while"))
                if has_prev_content and is_clause_end:
                    is_cue[i] = True
                    labels[i] = -100
                    for j in range(seg_start, i):
                        if not is_cue[j] and not is_delim[j]:
                            labels[j] = POLARITY_UNCERTAIN if labels[j] == POLARITY_AFFIRMED else -100
                    state = POLARITY_AFFIRMED
                    seg_start = i + 1
                    i += 1
                    continue
            is_cue[i] = True
            labels[i] = -100
            state = -100 if state == POLARITY_NEGATED else POLARITY_UNCERTAIN
            seg_start = i + 1
            i += 1
            continue

        # Hyphenated negative/positive tokens like "her2-negative" / "triple-negative"
        if w.endswith("-negative"):
            labels[i] = POLARITY_NEGATED
            i += 1
            continue
        if w.endswith("-positive"):
            labels[i] = POLARITY_AFFIRMED
            i += 1
            continue

        # Neutral function/subject words don't carry clinical assertion labels
        if w in _NEUTRAL_SUBJECT_WORDS:
            labels[i] = -100
        else:
            labels[i] = state
        i += 1

    return [(base_offset + st, base_offset + en, lab) for (st, en, _), lab in zip(raw_spans, labels)]


def label_char_spans_assertions(text: str) -> tuple[list[tuple[int, int, int]], int]:
    """Compute clause-scoped assertion labels over character spans + sentence purity code.

    Returns ``(spans, purity)`` where each span is ``(char_start, char_end, label)`` with
    ``label in {0 (aff), 1 (neg), 2 (unc), -100 (ignore)}``, and ``purity`` is one of
    ``PURITY_AFF (0)``, ``PURITY_NEG (1)``, ``PURITY_UNC (2)``, or ``PURITY_MIXED_OR_AMBIG (3)``.
    """
    if not text or not text.strip():
        return [], PURITY_MIXED_OR_AMBIG
    spans: list[tuple[int, int, int]] = []
    pos = 0
    for m in _HARD_CLAUSE_SPLIT_RE.finditer(text):
        seg = text[pos : m.start()]
        if seg.strip():
            spans.extend(_label_clause_word_spans(seg, pos))
        pos = m.end()
    if pos < len(text):
        tail = text[pos:]
        if tail.strip():
            spans.extend(_label_clause_word_spans(tail, pos))

    active_labs = {lab for _, _, lab in spans if lab >= 0}
    has_ambig = any(lab == -100 for _, _, lab in spans) and not active_labs
    if len(active_labs) == 1 and not has_ambig:
        only = next(iter(active_labs))
        return spans, int(only)
    return spans, PURITY_MIXED_OR_AMBIG


def align_token_assertion_labels(
    text: str,
    offsets: Sequence[tuple[int, int]],
    content_mask: Sequence[bool],
) -> tuple[list[int], int]:
    """Align clause-scoped character-span assertion labels onto fast-tokenizer wordpiece offsets."""
    spans, purity = label_char_spans_assertions(text)
    tok_labels = [-100] * len(offsets)
    if not spans:
        return tok_labels, purity

    si = 0
    n_sp = len(spans)
    for ti, ((ts, te), is_c) in enumerate(zip(offsets, content_mask)):
        if (not is_c) or te <= ts:
            continue
        while si < n_sp and spans[si][1] <= ts:
            si += 1
        if si < n_sp:
            ss, se, lab = spans[si]
            if ts < se and te > ss:
                tok_labels[ti] = lab
    return tok_labels, purity


# ---------------------------------------------------------------------------
# Online Uncertainty Flip & Mixed-Polarity Composition Helpers (ZERO domain words)
# ---------------------------------------------------------------------------

_UNC_PREFIX_TEMPLATES: tuple[str, ...] = (
    "Possible {low}",
    "Probable {low}",
    "Suspicious for {low}",
    "Cannot rule out {low}",
    "Concerning for {low}",
    "Questionable {low}",
    "Rule out {low}",
    "Differential includes {low}",
    "Equivocal for {low}",
)

_UNC_SUFFIX_TEMPLATES: tuple[str, ...] = (
    "{body}; uncertain.",
    "{body}, pending evaluation.",
    "{body} (indeterminate).",
    "{body} cannot be excluded.",
    "{body}?",
)

_LEAD_PATIENT_RE = re.compile(r"^(?:the\s+)?(?:patient|pt)\s+", flags=re.IGNORECASE)
_LEAD_AFF_VERB_RE = re.compile(
    r"^(?:the\s+)?(?:patient|pt)\s+(?:reports|reported|endorses|endorsed|has|had|notes|noted|"
    r"presents\s+with|presented\s+with|complains\s+of|complained\s+of|experiences|experienced|"
    r"exhibits|exhibited)\s+",
    flags=re.IGNORECASE,
)
_LEAD_UPPER_KEEP_RE = re.compile(r"^[A-Z]{2,}\b")


def _strip_end_punct(s: str) -> str:
    return s.strip().rstrip(".!?;:, ")


def _soft_lower(s: str) -> str:
    s = s.strip()
    if not s or _LEAD_UPPER_KEEP_RE.match(s):
        return s
    return s[0].lower() + s[1:]


def _extract_bare_predicate(sentence: str) -> str:
    """Strip optional generic leading 'Patient reports/has/...' wrapper to get a bare clinical phrase."""
    body = _strip_end_punct(sentence)
    m = _LEAD_AFF_VERB_RE.match(body)
    if m and len(body) > m.end() + 4:
        return body[m.end() :].strip()
    return body


def make_uncertainty_flip(sentence: str, rng: random.Random) -> tuple[str, int, int] | None:
    """Wrap a pure-affirmed clinical sentence into an uncertain phrasing; returns (text, body_char_start, body_char_end)."""
    body = _extract_bare_predicate(sentence)
    if len(body) < 4 or sum(1 for c in body if c.isalpha()) < 3:
        return None
    if rng.random() < 0.72:
        tmpl = rng.choice(_UNC_PREFIX_TEMPLATES)
        low = _soft_lower(body)
        prefix = tmpl.split("{low}", 1)[0]
        text = f"{prefix}{low}."
        return text, len(prefix), len(prefix) + len(low)
    tmpl = rng.choice(_UNC_SUFFIX_TEMPLATES)
    text = tmpl.format(body=body)
    return text, 0, len(body)


def compose_mixed_clauses(
    components: Sequence[tuple[str, int]],
    rng: random.Random,
) -> tuple[str, list[tuple[int, int, int]]]:
    """Compose 2 or 3 pure-polarity real train sentences into one mixed-polarity text with exact char spans.

    Returns ``(composed_text, [(char_start, char_end, polarity_label), ...])``.
    Connectors and subject-elision glue fall outside all returned spans (so they receive ``-100``).
    """
    pieces = [(_strip_end_punct(txt), int(pol)) for txt, pol in components]
    mode = rng.random()

    # 2-component subject-elision coordination when both start with "Patient ..." / "The patient ..."
    if len(pieces) == 2 and mode < 0.30:
        m0 = _LEAD_PATIENT_RE.match(pieces[0][0])
        m1 = _LEAD_PATIENT_RE.match(pieces[1][0])
        if m0 and m1 and len(pieces[0][0]) > m0.end() + 4 and len(pieces[1][0]) > m1.end() + 4:
            pred1 = pieces[1][0][m1.end() :].strip()
            conn = rng.choice((" and ", " but ", ", however ", ", while ", ", yet "))
            s0 = pieces[0][0]
            text = f"{s0}{conn}{pred1}."
            spans = [
                (0, len(s0), pieces[0][1]),
                (len(s0) + len(conn), len(s0) + len(conn) + len(pred1), pieces[1][1]),
            ]
            return text, spans

    # General multi-clause connectors (single sentence & adjacent sentences, all orders)
    connectors = (
        " and ",
        " but ",
        ", however ",
        ", while ",
        ", although ",
        ", ",
        "; ",
        ". ",
    )
    out_parts: list[str] = []
    spans: list[tuple[int, int, int]] = []
    cursor = 0
    for idx, (seg, pol) in enumerate(pieces):
        if idx > 0:
            conn = rng.choice(connectors)
            out_parts.append(conn)
            cursor += len(conn)
            seg_use = _soft_lower(seg) if conn not in (". ", "; ") else seg
        else:
            seg_use = seg
        st = cursor
        out_parts.append(seg_use)
        cursor += len(seg_use)
        spans.append((st, cursor, pol))
    out_parts.append(".")
    return "".join(out_parts), spans


def compose_scoped_pair_from_affirmed(
    aff_text: str,
    other_aff_text: str,
    other_target_pol: int,
    rng: random.Random,
) -> tuple[str, list[tuple[int, int, int]]]:
    """Compose TWO pure-affirmed clinical phrases into a scoped mixed-polarity pattern without double negation.

    Randomizes clause order (aff-first vs neg/unc-first) across section headers ("Present: ... Absent: ..."),
    pre-cues ("Positive for ..., no ..."), and post-cues ("... present; ... absent") using purely generic
    English assertion syntax (ZERO clinical terms).
    """
    p_aff = _extract_bare_predicate(aff_text)
    p_oth = _extract_bare_predicate(other_aff_text)
    aff_first = rng.random() < 0.5
    sep = rng.choice((". ", "; ", ", "))

    if int(other_target_pol) == POLARITY_NEGATED:
        style = rng.randint(0, 3)
        if style == 0:
            # Labeled section headers ("Present: X. Absent: Y." or reversed)
            h_a = rng.choice(("Present: ", "Confirmed: ", "Reported: ", "Positive: "))
            h_n = rng.choice(("Absent: ", "Denied: ", "Negative: "))
            sep_s = rng.choice((". ", "; ", " | "))
            c_a = (h_a, p_aff, "", POLARITY_AFFIRMED)
            c_n = (h_n, p_oth, "", POLARITY_NEGATED)
            first, second = (c_a, c_n) if aff_first else (c_n, c_a)
            sep_use = sep_s
        elif style == 1:
            # Pre-target cues ("Positive for X, no Y." or "No Y, positive for X.")
            h_a = rng.choice(("Positive for ", "Confirmed ", "Presence of "))
            h_n = rng.choice(("no ", "without ", "negative for ", "denies "))
            c_a = (h_a, _soft_lower(p_aff), "", POLARITY_AFFIRMED)
            c_n = (h_n, _soft_lower(p_oth), "", POLARITY_NEGATED)
            first, second = (c_a, c_n) if aff_first else (c_n, c_a)
            first = (first[0][0].upper() + first[0][1:], first[1], first[2], first[3])
            sep_use = rng.choice((", ", "; ", ", however ", " but "))
        elif style == 2:
            # Post-target cues ("X present; Y absent." or reversed)
            s_a = rng.choice((" present", " noted", " confirmed"))
            s_n = rng.choice((" absent", " negative", " not seen", " ruled out"))
            c_a = ("", p_aff, s_a, POLARITY_AFFIRMED)
            c_n = ("", p_oth, s_n, POLARITY_NEGATED)
            first, second = (c_a, c_n) if aff_first else (c_n, c_a)
            sep_use = sep
        else:
            # Bare affirmed + pre-neg ("X, no Y." or "No Y. X.")
            h_n = rng.choice(("no ", "without ", "denies "))
            c_a = ("", p_aff, "", POLARITY_AFFIRMED)
            c_n = (h_n, _soft_lower(p_oth), "", POLARITY_NEGATED)
            first, second = (c_a, c_n) if aff_first else (c_n, c_a)
            if not aff_first:
                first = (first[0][0].upper() + first[0][1:], first[1], first[2], first[3])
                sep_use = rng.choice((". ", "; ", ", however "))
            else:
                sep_use = rng.choice((", ", "; ", " without " if h_n == "without " else ", "))
                if sep_use == " without ":
                    second = ("", second[1], second[2], second[3])
    else:
        # POLARITY_UNCERTAIN paired with POLARITY_AFFIRMED
        style = rng.randint(0, 1)
        if style == 0:
            h_a = rng.choice(("Confirmed: ", "Present: ", ""))
            h_u = rng.choice(("Possible: ", "Possible ", "Suspicious for ", "Cannot rule out "))
            c_a = (h_a, p_aff if h_a.endswith(": ") or not h_a else _soft_lower(p_aff), "", POLARITY_AFFIRMED)
            c_u = (h_u, p_oth if h_u.endswith(": ") else _soft_lower(p_oth), "", POLARITY_UNCERTAIN)
            first, second = (c_a, c_u) if aff_first else (c_u, c_a)
            sep_use = rng.choice((". ", "; "))
        else:
            c_a = ("", p_aff, "", POLARITY_AFFIRMED)
            c_u = (rng.choice(("possible ", "suspicious for ", "questionable ")), _soft_lower(p_oth), "", POLARITY_UNCERTAIN)
            first, second = (c_a, c_u) if aff_first else (c_u, c_a)
            if not aff_first:
                first = (first[0][0].upper() + first[0][1:], first[1], first[2], first[3])
            sep_use = rng.choice(("; ", ", ", ". "))

    out_parts: list[str] = []
    spans: list[tuple[int, int, int]] = []
    cursor = 0
    for idx_p, (pre, body, suf, pol) in enumerate((first, second)):
        if idx_p > 0:
            out_parts.append(sep_use)
            cursor += len(sep_use)
        if pre:
            out_parts.append(pre)
            cursor += len(pre)
        st = cursor
        out_parts.append(body)
        cursor += len(body)
        spans.append((st, cursor, pol))
        if suf:
            out_parts.append(suf)
            cursor += len(suf)
    out_parts.append(".")
    return "".join(out_parts), spans


# ---------------------------------------------------------------------------
# Stage 1: Strictly Patient-Disjoint Grouped Curation + Overlap Audit (§4.1)
# ---------------------------------------------------------------------------


def _patient_partition_bucket(patient_id: str, seed: int) -> str:
    h = hashlib.sha256(f"splade_v2_split:{seed}:{patient_id}".encode("utf-8")).digest()
    b = int.from_bytes(h[:4], "big") % 1000
    if b < 960:
        return "train"
    if b < 980:
        return "val"
    return "test"


def _hash_group_id(patient_id: str) -> str:
    return hashlib.sha256(f"grp:{patient_id}".encode("utf-8")).hexdigest()[:16]


def _tokenize_content_seqs(
    texts: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    batch_size: int = 8192,
) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(
            list(texts[start : start + batch_size]),
            add_special_tokens=False,
            truncation=True,
            max_length=max_length - 2,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        out.extend(tuple(ids) for ids in enc["input_ids"])
    return out


def _find_contained_sentence_indices(
    target_sents: Sequence[tuple[int, ...]],
    source_sents: Sequence[tuple[int, ...]],
    source_wins: Sequence[tuple[int, ...]],
) -> tuple[set[int], set[int]]:
    """Exact Astra Probe 5 token-subsequence check at exact training token limits.

    Returns ``(in_source_sents, in_source_wins)`` sets of indices into ``target_sents``.
    """
    src_sent_set = set(source_sents)
    in_sent = {i for i, seq in enumerate(target_sents) if seq in src_sent_set}

    # Build 4-token prefix index (and direct set for <4-token sentences)
    prefix_idx: dict[tuple[int, ...], list[int]] = defaultdict(list)
    short_idx: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for i, seq in enumerate(target_sents):
        if len(seq) >= 4:
            prefix_idx[seq[:4]].append(i)
        elif len(seq) > 0:
            short_idx[seq].append(i)

    in_win: set[int] = set()
    for wseq in source_wins:
        wlen = len(wseq)
        if wlen >= 4 and prefix_idx:
            for pos in range(wlen - 3):
                key = wseq[pos : pos + 4]
                cands = prefix_idx.get(key)
                if cands is not None:
                    for ci in cands:
                        if ci in in_win:
                            continue
                        tseq = target_sents[ci]
                        if pos + len(tseq) <= wlen and wseq[pos : pos + len(tseq)] == tseq:
                            in_win.add(ci)
        if short_idx:
            for slen in (1, 2, 3):
                if wlen >= slen:
                    for pos in range(wlen - slen + 1):
                        cands = short_idx.get(wseq[pos : pos + slen])
                        if cands is not None:
                            in_win.update(cands)
    return in_sent, in_win


def _verify_curated_manifest_for_cfg(cdir: Path, m: dict[str, Any], cfg: ClinicalSpladeV2Config) -> bool:
    """Strictly verify cached curated corpus matches source, config, quotas, and shard SHA-256 digests."""
    try:
        fmt_v = int(m.get("format_version", 0))
    except (TypeError, ValueError):
        return False
    if fmt_v != CURATED_V2_FORMAT_VERSION:
        return False
    if m.get("overlap_audit", {}).get("all_zero_verified") is not True:
        return False
    if str(m.get("source_parquet", "")) != str(cfg.parquet):
        return False
    if int(m.get("seed", -1)) != int(cfg.seed):
        return False
    if int(m.get("sentence_max_length", -1)) != int(cfg.sentence_max_length):
        return False
    if int(m.get("window_max_length", -1)) != int(cfg.window_max_length):
        return False
    counts = m.get("counts", {})
    expected_q = {
        "train": (int(cfg.train_sentences), int(cfg.train_windows)),
        "val": (int(cfg.val_sentences), int(cfg.val_windows)),
        "test": (int(cfg.test_sentences), int(cfg.test_windows)),
    }
    for part, (ns_exp, nw_exp) in expected_q.items():
        pc = counts.get(part, {})
        if int(pc.get("n_sentences", -1)) != ns_exp or int(pc.get("n_windows", -1)) != nw_exp:
            return False
    shard_hashes = m.get("shard_sha256", {})
    if not isinstance(shard_hashes, dict) or not shard_hashes:
        return False
    for fname, exp_sha in shard_hashes.items():
        sp = cdir / str(fname)
        if not sp.is_file():
            return False
        h = hashlib.sha256()
        with sp.open("rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        if h.hexdigest() != str(exp_sha):
            return False
    return True


def curate_grouped_corpus(cfg: ClinicalSpladeV2Config, *, overwrite: bool = False) -> Path:
    """Curate strictly patient-disjoint train/val/test sentences & single-note windows with verified 0 overlap."""
    cdir = Path(cfg.curated_dir)
    manifest_p = cdir / "manifest.json"
    if (not overwrite) and manifest_p.exists():
        m = json.loads(manifest_p.read_text(encoding="utf-8"))
        if _verify_curated_manifest_for_cfg(cdir, m, cfg):
            LOGGER.info("Reusing verified zero-overlap grouped corpus at %s (sig=%s)", cdir, m.get("signature"))
            return cdir
        LOGGER.warning("Existing manifest at %s does not match requested config/shards; regenerating.", cdir)

    cdir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, local_files_only=True, use_fast=True)
    rng = random.Random(cfg.seed)

    # Target raw reservoirs (oversample val & test 2.5x before cross-partition scrubbing!)
    quotas = {
        "train": (cfg.train_sentences, cfg.train_windows),
        "val": (cfg.val_sentences, cfg.val_windows),
        "test": (cfg.test_sentences, cfg.test_windows),
    }
    raw_quotas = {
        "train": (cfg.train_sentences, cfg.train_windows),
        "val": (int(cfg.val_sentences * 2.5), int(cfg.val_windows * 2.5)),
        "test": (int(cfg.test_sentences * 2.5), int(cfg.test_windows * 2.5)),
    }

    sent_buckets: dict[str, dict[str, list[tuple[str, str, int]]]] = {
        p: defaultdict(list) for p in ("train", "val", "test")
    }
    sent_seen: dict[str, dict[str, int]] = {p: defaultdict(int) for p in ("train", "val", "test")}
    win_buckets: dict[str, dict[str, list[tuple[str, str, int]]]] = {
        p: defaultdict(list) for p in ("train", "val", "test")
    }
    win_seen: dict[str, dict[str, int]] = {p: defaultdict(int) for p in ("train", "val", "test")}
    seen_hashes: dict[str, set[bytes]] = {p: set() for p in ("train", "val", "test")}
    seen_win_hashes: dict[str, set[bytes]] = {p: set() for p in ("train", "val", "test")}

    def _cap(part: str, is_win: bool) -> int:
        tgt = raw_quotas[part][1 if is_win else 0]
        b = win_buckets[part] if is_win else sent_buckets[part]
        k = max(1, len(b))
        return max(min(tgt, 2_000), math.ceil(tgt * 1.35 / k))

    def _res_add(
        buckets: dict[str, list[tuple[str, str, int]]],
        seen_c: dict[str, int],
        etype: str,
        item: tuple[str, str, int],
        cap: int,
    ) -> None:
        if cap <= 0:
            return
        seen_c[etype] += 1
        b = buckets[etype]
        if len(b) < cap:
            b.append(item)
        else:
            j = rng.randrange(seen_c[etype])
            if j < cap:
                b[j] = item

    def _enough(rg_idx: int, num_rgs: int) -> bool:
        if rg_idx + 1 < min(num_rgs, max(30, num_rgs // 4)):
            return False
        for part in ("train", "val", "test"):
            ts, tw = raw_quotas[part]
            if sum(len(v) for v in sent_buckets[part].values()) < math.ceil(ts * 1.15):
                return False
            if sum(len(v) for v in win_buckets[part].values()) < math.ceil(tw * 1.10):
                return False
        return True

    notes_read = 0
    notes_kept = 0
    t0 = time.time()

    with _open_parquet_file(cfg.parquet) as pf:
        cols_avail = set(pf.schema_arrow.names)
        for req in ("synthetic_note", "patient_id"):
            if req not in cols_avail:
                raise ValueError(f"Source parquet missing required column {req!r}")
        cols_read = ["patient_id", "synthetic_note"]
        has_row_id = "row_id" in cols_avail
        has_et = "event_type" in cols_avail
        has_split = "split" in cols_avail
        if has_row_id:
            cols_read.append("row_id")
        if has_et:
            cols_read.append("event_type")
        if has_split:
            cols_read.append("split")

        num_rgs = pf.num_row_groups
        LOGGER.info("Curating patient-disjoint v2 corpus from %s (%d row groups, cols=%s)", cfg.parquet, num_rgs, cols_read)
        for rg_idx in range(num_rgs):
            tbl = pf.read_row_group(rg_idx, columns=cols_read)
            pids = tbl["patient_id"].to_pylist()
            notes = tbl["synthetic_note"].to_pylist()
            rids = tbl["row_id"].to_pylist() if has_row_id else list(range(notes_read, notes_read + len(notes)))
            ets = tbl["event_type"].to_pylist() if has_et else ["default"] * len(notes)
            sps = tbl["split"].to_pylist() if has_split else ["train"] * len(notes)

            for pid, raw_note, rid, raw_et, raw_sp in zip(pids, notes, rids, ets, sps):
                notes_read += 1
                if has_split and raw_sp != "train":
                    continue
                if not isinstance(raw_note, str) or not raw_note.strip() or not pid:
                    continue
                notes_kept += 1
                part = _patient_partition_bucket(str(pid), cfg.seed)
                ghash = _hash_group_id(str(pid))
                etype = str(raw_et) if raw_et is not None else "default"
                rid_i = int(rid) if rid is not None else notes_read
                note = strip_markdown(raw_note) if rng.random() < cfg.markdown_strip_prob else raw_note.strip()
                if not note:
                    continue

                # Extract unique sentences strictly inside this patient's partition
                s_cap = _cap(part, is_win=False)
                for clause in split_clinical_sentences(note):
                    dig = _sentence_digest(clause)
                    if dig in seen_hashes[part]:
                        continue
                    seen_hashes[part].add(dig)
                    _res_add(sent_buckets[part], sent_seen[part], etype, (clause, ghash, rid_i), s_cap)

                # Extract single-note contiguous windows (zero cross-patient stitching!)
                w_cap = _cap(part, is_win=True)
                if win_seen[part][etype] < w_cap * 3:
                    emitted, rem = _extract_contiguous_windows(note, tokenizer, cfg.window_max_length)
                    if not emitted and len(rem.strip()) >= 80 and sum(1 for c in rem if c.isalpha()) >= 20:
                        emitted = [rem.strip()]
                    for win in emitted[:2]:
                        wdig = _sentence_digest(win)
                        if wdig in seen_win_hashes[part]:
                            continue
                        seen_win_hashes[part].add(wdig)
                        _res_add(win_buckets[part], win_seen[part], etype, (win, ghash, rid_i), w_cap)

            if (rg_idx + 1) % 25 == 0 or rg_idx + 1 == num_rgs:
                LOGGER.info(
                    "RG %d/%d | kept=%d | tr_s=%d tr_w=%d | va_s=%d va_w=%d | te_s=%d te_w=%d | %.1fs",
                    rg_idx + 1, num_rgs, notes_kept,
                    sum(len(v) for v in sent_buckets["train"].values()),
                    sum(len(v) for v in win_buckets["train"].values()),
                    sum(len(v) for v in sent_buckets["val"].values()),
                    sum(len(v) for v in win_buckets["val"].values()),
                    sum(len(v) for v in sent_buckets["test"].values()),
                    sum(len(v) for v in win_buckets["test"].values()),
                    time.time() - t0,
                )
            if _enough(rg_idx, num_rgs):
                LOGGER.info("Reached balanced train/val/test quotas at RG %d/%d.", rg_idx + 1, num_rgs)
                break

    # Balanced water-fill selection per partition
    sel_sents: dict[str, list[tuple[str, tuple[str, str, int]]]] = {}
    sel_wins: dict[str, list[tuple[str, tuple[str, str, int]]]] = {}
    for part in ("train", "val", "test"):
        rs, rw = raw_quotas[part]
        sel_sents[part] = _water_fill_select(sent_buckets[part], rs, rng)
        sel_wins[part] = _water_fill_select(win_buckets[part], rw, rng)

    # Cross-partition exact & token-subsequence overlap scrubbing (exact training token limits 64 / 256!)
    LOGGER.info("Running exact token-level cross-partition overlap scrubbing (64/256 limits)...")
    tr_s_toks = _tokenize_content_seqs([it[1][0] for it in sel_sents["train"]], tokenizer, cfg.sentence_max_length)
    tr_w_toks = _tokenize_content_seqs([it[1][0] for it in sel_wins["train"]], tokenizer, cfg.window_max_length)
    tr_s_digs = {_sentence_digest(it[1][0]) for it in sel_sents["train"]}
    tr_w_set = set(tr_w_toks)
    tr_pats = {it[1][1] for it in sel_sents["train"]} | {it[1][1] for it in sel_wins["train"]}

    scrub_stats: dict[str, Any] = {}
    clean_sents: dict[str, list[tuple[str, tuple[str, str, int]]]] = {"train": sel_sents["train"]}
    clean_wins: dict[str, list[tuple[str, tuple[str, str, int]]]] = {"train": sel_wins["train"]}

    # Scrub val against train, then scrub test against (train U clean_val)
    cum_s_toks = list(tr_s_toks)
    cum_w_toks = list(tr_w_toks)
    cum_s_digs = set(tr_s_digs)
    cum_w_set = set(tr_w_set)

    for part in ("val", "test"):
        cand_s = sel_sents[part]
        cand_w = sel_wins[part]
        cand_s_toks = _tokenize_content_seqs([it[1][0] for it in cand_s], tokenizer, cfg.sentence_max_length)
        cand_w_toks = _tokenize_content_seqs([it[1][0] for it in cand_w], tokenizer, cfg.window_max_length)
        in_s, in_w = _find_contained_sentence_indices(cand_s_toks, cum_s_toks, cum_w_toks)
        kept_s = [
            it for idx, it in enumerate(cand_s)
            if idx not in in_s and idx not in in_w and _sentence_digest(it[1][0]) not in cum_s_digs
        ]
        kept_w = [
            it for idx, it in enumerate(cand_w)
            if cand_w_toks[idx] not in cum_w_set
        ]
        tgt_s, tgt_w = quotas[part]
        rng.shuffle(kept_s)
        rng.shuffle(kept_w)
        clean_sents[part] = kept_s[:tgt_s]
        clean_wins[part] = kept_w[:tgt_w]
        scrub_stats[f"{part}_dropped_sent_in_src_sent"] = len(in_s)
        scrub_stats[f"{part}_dropped_sent_in_src_win"] = len(in_w)
        scrub_stats[f"{part}_kept_sent"] = len(clean_sents[part])
        scrub_stats[f"{part}_kept_win"] = len(clean_wins[part])
        if part == "val":
            va_s_toks_c = _tokenize_content_seqs([it[1][0] for it in clean_sents["val"]], tokenizer, cfg.sentence_max_length)
            va_w_toks_c = _tokenize_content_seqs([it[1][0] for it in clean_wins["val"]], tokenizer, cfg.window_max_length)
            cum_s_toks.extend(va_s_toks_c)
            cum_w_toks.extend(va_w_toks_c)
            cum_s_digs.update(_sentence_digest(it[1][0]) for it in clean_sents["val"])
            cum_w_set.update(va_w_toks_c)

    # Independent post-scrub zero-overlap verification pass (exact Astra Probe 5 audit!)
    va_pats = {it[1][1] for it in clean_sents["val"]} | {it[1][1] for it in clean_wins["val"]}
    te_pats = {it[1][1] for it in clean_sents["test"]} | {it[1][1] for it in clean_wins["test"]}
    va_s_toks_v = _tokenize_content_seqs([it[1][0] for it in clean_sents["val"]], tokenizer, cfg.sentence_max_length)
    te_s_toks_v = _tokenize_content_seqs([it[1][0] for it in clean_sents["test"]], tokenizer, cfg.sentence_max_length)
    va_w_toks_v = _tokenize_content_seqs([it[1][0] for it in clean_wins["val"]], tokenizer, cfg.window_max_length)
    te_w_toks_v = _tokenize_content_seqs([it[1][0] for it in clean_wins["test"]], tokenizer, cfg.window_max_length)

    va_in_s, va_in_w = _find_contained_sentence_indices(va_s_toks_v, tr_s_toks, tr_w_toks)
    te_in_s, te_in_w = _find_contained_sentence_indices(te_s_toks_v, tr_s_toks + va_s_toks_v, tr_w_toks + va_w_toks_v)
    overlap_audit = {
        "train_val_patient_overlap": len(tr_pats & va_pats),
        "train_test_patient_overlap": len(tr_pats & te_pats),
        "val_test_patient_overlap": len(va_pats & te_pats),
        "val_sent_in_train_sent": len(va_in_s),
        "val_sent_in_train_win": len(va_in_w),
        "test_sent_in_train_or_val_sent": len(te_in_s),
        "test_sent_in_train_or_val_win": len(te_in_w),
        "val_win_in_train_win": sum(1 for w in va_w_toks_v if w in tr_w_set),
        "test_win_in_train_or_val_win": sum(1 for w in te_w_toks_v if w in (tr_w_set | set(va_w_toks_v))),
    }
    overlap_audit["all_zero_verified"] = all(v == 0 for v in overlap_audit.values())
    if not overlap_audit["all_zero_verified"]:
        raise RuntimeError(f"Post-scrub overlap verification FAILED: {overlap_audit}")

    # Annotate sentences with clause-scoped purity & bidirectional negation flips and write shards
    shard_map: dict[str, list[str]] = {}
    counts_summary: dict[str, Any] = {}
    for part in ("train", "val", "test"):
        s_texts, s_ets, s_gh, s_rids, s_pur, s_flips = [], [], [], [], [], []
        pur_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        et_counts: dict[str, int] = defaultdict(int)
        n_flip = 0
        for etype, (txt, ghash, rid) in clean_sents[part]:
            _, pur = label_char_spans_assertions(txt)
            # Only generate bidirectional aff<->neg flip on verified PURE_AFF or PURE_NEG sentences!
            fl = flip_clinical_negation(txt) if pur in (PURITY_AFF, PURITY_NEG) else None
            if fl is not None:
                # Confirm the flip actually inverted into the opposite pure polarity
                _, fl_pur = label_char_spans_assertions(fl)
                if fl_pur != (1 - pur):
                    fl = None
            s_texts.append(txt)
            s_ets.append(etype)
            s_gh.append(ghash)
            s_rids.append(int(rid))
            s_pur.append(int(pur))
            s_flips.append(fl if fl is not None else "")
            pur_counts[pur] += 1
            et_counts[etype] += 1
            if fl is not None:
                n_flip += 1

        stbl = pa.table(
            {
                "text": pa.array(s_texts, type=pa.string()),
                "event_type": pa.array(s_ets, type=pa.string()),
                "patient_group_hash": pa.array(s_gh, type=pa.string()),
                "source_row_id": pa.array(s_rids, type=pa.int64()),
                "purity": pa.array(s_pur, type=pa.int8()),
                "flipped_text": pa.array(s_flips, type=pa.string()),
            }
        )
        shard_map[f"{part}_sentence_shards"] = _write_parquet_shards(stbl, cdir, f"{part}_sentences", 250_000)

        wtbl = pa.table(
            {
                "text": pa.array([it[1][0] for it in clean_wins[part]], type=pa.string()),
                "event_type": pa.array([it[0] for it in clean_wins[part]], type=pa.string()),
                "patient_group_hash": pa.array([it[1][1] for it in clean_wins[part]], type=pa.string()),
                "source_row_id": pa.array([int(it[1][2]) for it in clean_wins[part]], type=pa.int64()),
            }
        )
        shard_map[f"{part}_window_shards"] = _write_parquet_shards(wtbl, cdir, f"{part}_windows", 100_000)
        counts_summary[part] = {
            "n_sentences": len(s_texts),
            "n_windows": len(clean_wins[part]),
            "n_patients": len({*s_gh, *(it[1][1] for it in clean_wins[part])}),
            "n_flippable": n_flip,
            "purity_counts": {str(k): v for k, v in pur_counts.items()},
            "event_type_counts": dict(sorted(et_counts.items())),
        }

    # Compute shard SHA-256 hashes for full provenance
    shard_sha256: dict[str, str] = {}
    for sh_list in shard_map.values():
        for sh in sh_list:
            h = hashlib.sha256()
            with (cdir / sh).open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            shard_sha256[sh] = h.hexdigest()

    sig = hashlib.sha256(
        json.dumps({"v": CURATED_V2_FORMAT_VERSION, "shards": shard_sha256}, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]

    manifest = {
        "format_version": CURATED_V2_FORMAT_VERSION,
        "signature": sig,
        "source_parquet": cfg.parquet,
        "seed": cfg.seed,
        "sentence_max_length": cfg.sentence_max_length,
        "window_max_length": cfg.window_max_length,
        "notes_read": notes_read,
        "notes_kept": notes_kept,
        "counts": counts_summary,
        "scrub_stats": scrub_stats,
        "overlap_audit": overlap_audit,
        "shard_sha256": shard_sha256,
        **shard_map,
    }
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info(
        "Curated zero-overlap grouped corpus v2 at %s (sig=%s) in %.1fs | overlap_audit=%s",
        cdir, sig, time.time() - t0, overlap_audit,
    )
    return cdir


def load_partition_sentences(
    curated_dir: str | Path,
    partition: str,
) -> tuple[list[str], np.ndarray, list[str], dict[str, Any]]:
    cdir = Path(curated_dir)
    manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    texts: list[str] = []
    pur_chunks: list[np.ndarray] = []
    flips: list[str] = []
    for sh in manifest[f"{partition}_sentence_shards"]:
        tbl = pq.read_table(cdir / sh, columns=["text", "purity", "flipped_text"])
        texts.extend(tbl.column("text").to_pylist())
        pur_chunks.append(tbl.column("purity").to_numpy(zero_copy_only=False).astype(np.int8))
        flips.extend(tbl.column("flipped_text").to_pylist())
    return texts, np.concatenate(pur_chunks, axis=0), flips, manifest


def load_partition_windows(curated_dir: str | Path, partition: str) -> list[str]:
    cdir = Path(curated_dir)
    manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    out: list[str] = []
    for sh in manifest[f"{partition}_window_shards"]:
        out.extend(pq.read_table(cdir / sh, columns=["text"]).column("text").to_pylist())
    return out


# ---------------------------------------------------------------------------
# Stage 2: Strictly train-only pruned vocabulary builder
# ---------------------------------------------------------------------------


def build_pruned_vocab_v2(
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    curated_dir: str,
    out_path: str | Path,
    max_vocab: int = 6000,
    df_min: float = 5e-5,
    df_max: float = 0.25,
    batch_size: int = 16384,
) -> dict[str, Any]:
    """Build deterministic pruned vocab STRICTLY from curated_v2 ``train`` sentences ONLY."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True, use_fast=True)
    vocab = tokenizer.get_vocab()
    vocab_size = len(vocab)
    special_ids = set(int(x) for x in tokenizer.all_special_ids)

    eligible_mask = np.zeros(vocab_size, dtype=bool)
    id_to_tok: list[str] = [""] * vocab_size
    for tok, tid in vocab.items():
        if 0 <= tid < vocab_size:
            id_to_tok[tid] = tok
            if _is_eligible_vocab_token(tok, tid, special_ids):
                eligible_mask[tid] = True

    cdir = Path(curated_dir)
    manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    doc_counts = np.zeros(vocab_size, dtype=np.int64)
    etype_counts: dict[str, np.ndarray] = {}
    etype_docs: dict[str, int] = {}
    n_docs = 0
    t0 = time.time()

    # STRICTLY train_sentence_shards ONLY (zero val/test exposure!)
    for shard in manifest["train_sentence_shards"]:
        tbl = pq.read_table(cdir / shard, columns=["text", "event_type"])
        texts = tbl.column("text").to_pylist()
        etypes = tbl.column("event_type").to_pylist()
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            batch_et = etypes[start : start + batch_size]
            enc = tokenizer(
                batch,
                add_special_tokens=False,
                truncation=True,
                max_length=128,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            for ids, et in zip(enc["input_ids"], batch_et):
                et_arr = etype_counts.get(et)
                if et_arr is None:
                    et_arr = np.zeros(vocab_size, dtype=np.int64)
                    etype_counts[et] = et_arr
                    etype_docs[et] = 0
                etype_docs[et] += 1
                for tid in set(ids):
                    if 0 <= tid < vocab_size and eligible_mask[tid]:
                        doc_counts[tid] += 1
                        et_arr[tid] += 1
            n_docs += len(batch)

    dfs = doc_counts.astype(np.float64) / float(max(n_docs, 1))
    max_et_df = np.zeros(vocab_size, dtype=np.float64)
    for et, et_arr in etype_counts.items():
        et_df = et_arr.astype(np.float64) / float(max(etype_docs[et], 1))
        max_et_df = np.maximum(max_et_df, et_df)

    cands = [
        tid
        for tid in range(vocab_size)
        if eligible_mask[tid]
        and float(max_et_df[tid]) >= float(df_min)
        and float(dfs[tid]) <= float(df_max)
    ]
    cands.sort(key=lambda tid: (-round(float(max_et_df[tid]), 10), -int(doc_counts[tid]), id_to_tok[tid], tid))
    kept = cands[: int(max_vocab)]
    kept.sort(key=lambda tid: (id_to_tok[tid], tid))

    terms = [id_to_tok[tid] for tid in kept]
    sha_payload = "\n".join(f"{tid}:{tok}" for tid, tok in zip(kept, terms)).encode("utf-8")
    vocab_sha256 = hashlib.sha256(sha_payload).hexdigest()

    payload = {
        "version": 3,
        "train_only_fitted": True,
        "base_model": str(base_model),
        "corpus_signature": manifest.get("signature", ""),
        "n_docs": int(n_docs),
        "max_vocab": int(max_vocab),
        "df_min": float(df_min),
        "df_max": float(df_max),
        "vocab_size": int(len(kept)),
        "vocab_sha256": vocab_sha256,
        "vocab_token_ids": kept,
        "vocab_terms": terms,
        "doc_counts": [int(doc_counts[tid]) for tid in kept],
        "dfs": [round(float(dfs[tid]), 8) for tid in kept],
        "max_event_type_dfs": [round(float(max_et_df[tid]), 8) for tid in kept],
    }
    tmp_p = out_p.with_suffix(".tmp.json")
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, out_p)
    LOGGER.info(
        "Built train-only pruned vocab at %s: %d terms from %d train sentences in %.1fs (sha=%s)",
        out_p, len(kept), n_docs, time.time() - t0, vocab_sha256[:12],
    )
    return payload


# ---------------------------------------------------------------------------
# Stage 3: Strictly train-only centered google/embeddinggemma-biomed Teacher
# ---------------------------------------------------------------------------


def precompute_teacher_v2(
    *,
    curated_dir: str,
    work_dir: str,
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    prompt_name: str = DEFAULT_TEACHER_PROMPT_NAME,
    batch_size: int = 512,
    max_length: int = 128,
    overwrite: bool = False,
) -> Path:
    """Precompute train/val/test teacher embeddings with centering mean fitted STRICTLY on train."""
    from sentence_transformers import SentenceTransformer

    rank, world_size, _local_rank, dev = _init_dist()
    wdir = Path(work_dir)
    if _is_main(rank):
        wdir.mkdir(parents=True, exist_ok=True)
    _barrier(world_size)

    cdir = Path(curated_dir)
    manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    meta_json = wdir / "teacher_v2_meta.json"
    tr_npy = wdir / "teacher_train_fp16.npy"
    va_npy = wdir / "teacher_val_fp16.npy"
    te_npy = wdir / "teacher_test_fp16.npy"

    if (not overwrite) and meta_json.exists() and tr_npy.exists() and va_npy.exists() and te_npy.exists():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        if (
            meta.get("teacher_model") == teacher_model
            and meta.get("prompt_name") == prompt_name
            and meta.get("corpus_signature") == manifest.get("signature")
            and int(meta.get("max_length", -1)) == int(max_length)
            and meta.get("train_only_centered") is True
        ):
            if _is_main(rank):
                LOGGER.info("Reusing verified train-only centered teacher v2 cache at %s", wdir)
            return tr_npy

    if _is_main(rank):
        LOGGER.info("Loading text-only teacher %s on %s...", teacher_model, dev)
        teacher = SentenceTransformer(
            teacher_model,
            device=str(dev),
            model_kwargs={"dtype": torch.bfloat16},
            config_kwargs={"vision_config": None, "audio_config": None},
        )
    _barrier(world_size)
    if not _is_main(rank):
        teacher = SentenceTransformer(
            teacher_model,
            device=str(dev),
            model_kwargs={"dtype": torch.bfloat16},
            config_kwargs={"vision_config": None, "audio_config": None},
        )
    teacher.max_seq_length = int(max_length)
    teacher.eval()

    def _encode_list(texts: list[str], tag: str) -> np.ndarray:
        n_loc = len(texts)
        order = np.argsort(np.fromiter((len(s) for s in texts), dtype=np.int32, count=n_loc), kind="mergesort")
        s_texts = [texts[int(i)] for i in order]
        with torch.inference_mode():
            p0 = teacher.encode(s_texts[:2], prompt_name=prompt_name, batch_size=2, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        dim_l = int(p0.shape[1])
        out_arr = np.zeros((n_loc, dim_l), dtype=np.float16)
        super_c = max(batch_size * 16, 16384)
        t_s = time.time()
        with torch.inference_mode():
            for off in range(0, n_loc, super_c):
                hi = min(n_loc, off + super_c)
                embs = np.asarray(
                    teacher.encode(s_texts[off:hi], prompt_name=prompt_name, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False),
                    dtype=np.float32,
                )
                embs /= np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-12)
                out_arr[order[off:hi]] = embs.astype(np.float16)
                if _is_main(rank) and ((off // super_c) % 8 == 0 or hi == n_loc):
                    LOGGER.info("[rank 0] teacher %s %d/%d (%.1f%%) | %.0f sent/s", tag, hi, n_loc, 100.0 * hi / max(n_loc, 1), hi / max(time.time() - t_s, 1e-6))
        return out_arr

    # 1. Shard train across ranks
    tr_texts, _, _, _ = load_partition_sentences(cdir, "train")
    n_tr = len(tr_texts)
    chunk = (n_tr + world_size - 1) // world_size
    st, en = rank * chunk, min(n_tr, (rank + 1) * chunk)
    my_tr = tr_texts[st:en]
    del tr_texts
    t0 = time.time()
    shard_arr = _encode_list(my_tr, "train")
    shard_p = wdir / f"_teacher_tr_r{rank}.npy"
    np.save(shard_p, shard_arr)
    del shard_arr, my_tr
    _barrier(world_size)

    if _is_main(rank):
        # Compute exact corpus mean STRICTLY on train partition ONLY!
        dim = int(np.load(wdir / "_teacher_tr_r0.npy", mmap_mode="r").shape[1])
        mean_acc = np.zeros(dim, dtype=np.float64)
        cnt = 0
        for r in range(world_size):
            part = np.load(wdir / f"_teacher_tr_r{r}.npy", mmap_mode="r")
            for off in range(0, int(part.shape[0]), 65536):
                blk = np.asarray(part[off : off + 65536], dtype=np.float64)
                mean_acc += blk.sum(axis=0)
                cnt += int(blk.shape[0])
            del part
        assert cnt == n_tr
        mu_train = (mean_acc / float(n_tr)).astype(np.float32)
        np.save(wdir / "teacher_train_mean_f32.npy", mu_train)

        # Center train
        tmp_tr = wdir / "teacher_train_fp16.tmp.npy"
        mm = np.lib.format.open_memmap(tmp_tr, mode="w+", dtype=np.float16, shape=(n_tr, dim))
        cur = 0
        for r in range(world_size):
            sp = wdir / f"_teacher_tr_r{r}.npy"
            part = np.load(sp, mmap_mode="r")
            sz = int(part.shape[0])
            for off in range(0, sz, 65536):
                hi = min(sz, off + 65536)
                blk = np.asarray(part[off:hi], dtype=np.float32) - mu_train[None, :]
                blk /= np.maximum(np.linalg.norm(blk, axis=1, keepdims=True), 1e-12)
                mm[cur + off : cur + hi] = blk.astype(np.float16)
            cur += sz
            del part
            sp.unlink(missing_ok=True)
        mm.flush()
        del mm
        os.replace(tmp_tr, tr_npy)

        # Encode & center val and test using strictly frozen mu_train
        for pname, out_p in (("val", va_npy), ("test", te_npy)):
            ptexts, _, _, _ = load_partition_sentences(cdir, pname)
            raw_e = _encode_list(ptexts, pname).astype(np.float32)
            cen_e = raw_e - mu_train[None, :]
            cen_e /= np.maximum(np.linalg.norm(cen_e, axis=1, keepdims=True), 1e-12)
            np.save(out_p, cen_e.astype(np.float16))

        ver = np.load(tr_npy, mmap_mode="r")
        idx_s = np.linspace(0, n_tr - 1, num=min(2048, n_tr), dtype=np.int64)
        smp = np.asarray(ver[idx_s], dtype=np.float32)
        assert int(np.sum(~np.isfinite(smp))) == 0
        S_sub = smp[:512] @ smp[:512].T
        off_sub = S_sub[~np.eye(min(512, len(smp)), dtype=bool)]
        meta = {
            "teacher_model": teacher_model,
            "prompt_name": prompt_name,
            "max_length": int(max_length),
            "train_only_centered": True,
            "corpus_signature": manifest.get("signature", ""),
            "train_shape": [int(n_tr), int(dim)],
            "offdiag_mean": float(off_sub.mean()),
            "offdiag_std": float(off_sub.std()),
            "elapsed_s": round(time.time() - t0, 1),
        }
        meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        LOGGER.info("Saved train-only centered teacher v2 (offdiag=%.4f+/-%.4f, %.1fs)", meta["offdiag_mean"], meta["offdiag_std"], meta["elapsed_s"])

    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _barrier(world_size)
    return tr_npy


# ---------------------------------------------------------------------------
# Stage 4: Clause-Scoped 3-Channel Datasets, Collators & Compositional Losses
# ---------------------------------------------------------------------------


class _V2SentenceDataset(Dataset):
    def __init__(
        self,
        texts: Sequence[str],
        purities: np.ndarray,
        flips: Sequence[str],
        teacher_embs: np.ndarray,
    ) -> None:
        self.texts = texts
        self.purities = purities
        self.flips = flips
        self.teacher_embs = teacher_embs

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, int, str, np.ndarray]:
        return self.texts[idx], int(self.purities[idx]), self.flips[idx], np.asarray(self.teacher_embs[idx], dtype=np.float32)


class _V2WindowDataset(Dataset):
    def __init__(self, windows: Sequence[str]) -> None:
        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> str:
        return self.windows[idx]


def _encode_with_token_labels(
    texts: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    *,
    explicit_spans: Sequence[Sequence[tuple[int, int, int]]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tokenize texts and return (input_ids, attention_mask, special_tokens_mask, tok_assertion_labels)."""
    enc = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"]
    attn = enc["attention_mask"]
    spec = enc["special_tokens_mask"]
    offsets_batch = enc["offset_mapping"].tolist()
    spec_list = spec.tolist()
    attn_list = attn.tolist()

    bsz, seq_len = input_ids.shape
    tok_labels = torch.full((bsz, seq_len), -100, dtype=torch.long)

    for r in range(bsz):
        offs = [(int(a), int(b)) for a, b in offsets_batch[r]]
        cmask = [(a_v > 0 and s_v == 0) for a_v, s_v in zip(attn_list[r], spec_list[r])]
        if explicit_spans is not None:
            spans_r = explicit_spans[r]
            txt_r = texts[r]
            for ti, ((ts, te), is_c) in enumerate(zip(offs, cmask)):
                if not is_c or te <= ts:
                    continue
                sub_w = txt_r[ts:te].strip().lower()
                if sub_w in _NEUTRAL_SUBJECT_WORDS or sub_w in _PRE_NEG_SINGLE or sub_w in _PRE_UNC_SINGLE or sub_w in _AFF_REASSERT_WORDS or sub_w in _CONTRAST_TERMINATORS:
                    continue
                for ss, se, lab in spans_r:
                    if ts < se and te > ss:
                        tok_labels[r, ti] = int(lab)
                        break
        else:
            t_labs, _ = align_token_assertion_labels(texts[r], offs, cmask)
            tok_labels[r] = torch.tensor(t_labs, dtype=torch.long)
    return input_ids, attn, spec, tok_labels


def _make_v2_sentence_collator(
    tokenizer: PreTrainedTokenizerBase,
    cfg: ClinicalSpladeV2Config,
    *,
    is_train: bool,
):
    vocab_size = len(tokenizer)
    mask_id = int(tokenizer.mask_token_id)

    def collate(batch: list[tuple[str, int, str, np.ndarray]]) -> dict[str, Any]:
        seed_payload = f"{cfg.seed}|{int(is_train)}|{len(batch)}|{batch[0][0][:64]}".encode("utf-8", errors="replace")
        rng = random.Random(int.from_bytes(hashlib.sha256(seed_payload).digest()[:8], "big"))
        texts = [b[0] for b in batch]
        purities = torch.tensor([b[1] for b in batch], dtype=torch.long)
        teacher_embs = torch.from_numpy(np.stack([b[3] for b in batch], axis=0))

        input_ids, attn, spec, tok_labels = _encode_with_token_labels(
            texts, tokenizer, cfg.sentence_max_length
        )
        mlm_ids, mlm_labels = mask_tokens_bert(
            input_ids, attn, spec, vocab_size=vocab_size, mask_token_id=mask_id, mlm_probability=cfg.mlm_probability
        )

        # 1. Bidirectional aff <-> neg flips
        flip_idx: list[int] = []
        flip_texts: list[str] = []
        for i, b in enumerate(batch):
            if b[2] and b[1] in (PURITY_AFF, PURITY_NEG):
                flip_idx.append(i)
                flip_texts.append(b[2])

        out: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attn,
            "tok_labels": tok_labels,
            "mlm_input_ids": mlm_ids,
            "mlm_labels": mlm_labels,
            "purities": purities,
            "teacher_embs": teacher_embs,
            "flip_indices": torch.tensor(flip_idx, dtype=torch.long),
        }
        if flip_texts:
            f_ids, f_attn, _, f_tok_labs = _encode_with_token_labels(
                flip_texts, tokenizer, cfg.sentence_max_length
            )
            out["flip_input_ids"] = f_ids
            out["flip_attention_mask"] = f_attn
            out["flip_tok_labels"] = f_tok_labs

        # 2. Online aff -> unc flips (pure affirmed sentences -> explicit uncertain phrasing)
        pure_aff_idx = [i for i, b in enumerate(batch) if b[1] == PURITY_AFF and 8 <= len(b[0]) <= 160]
        pure_neg_idx = [i for i, b in enumerate(batch) if b[1] == PURITY_NEG and 8 <= len(b[0]) <= 160]
        pure_unc_idx = [i for i, b in enumerate(batch) if b[1] == PURITY_UNC and 8 <= len(b[0]) <= 160]

        unc_texts: list[str] = []
        n_unc_target = cfg.unc_flips_per_gpu if is_train else min(32, len(pure_aff_idx))
        if pure_aff_idx and n_unc_target > 0:
            rng.shuffle(pure_aff_idx)
            unc_src_idx: list[int] = []
            unc_spans: list[list[tuple[int, int, int]]] = []
            for idx_a in pure_aff_idx:
                if len(unc_src_idx) >= n_unc_target:
                    break
                res_u = make_uncertainty_flip(texts[idx_a], rng)
                if res_u is not None:
                    utxt, ust, uen = res_u
                    unc_src_idx.append(idx_a)
                    unc_texts.append(utxt)
                    unc_spans.append([(ust, uen, POLARITY_UNCERTAIN)])
            if unc_src_idx:
                u_ids, u_attn, _, u_tok_labs = _encode_with_token_labels(
                    unc_texts, tokenizer, cfg.sentence_max_length, explicit_spans=unc_spans
                )
                out["unc_src_indices"] = torch.tensor(unc_src_idx, dtype=torch.long)
                out["unc_input_ids"] = u_ids
                out["unc_attention_mask"] = u_attn
                out["unc_tok_labels"] = u_tok_labs

        # 3. Online Mixed-Polarity Multi-Clause Composition (real train sentences, exact labels + exact max!)
        # Pool indices 0..B-1 refer to batch sentences (z_full); indices B..B+U-1 refer to online unc_texts (zu_full).
        bsz_cur = len(batch)
        short_aff = [i for i in pure_aff_idx if len(texts[i]) <= 110]
        bare_aff = [i for i in short_aff if not _LEAD_PATIENT_RE.match(texts[i])]
        scoped_aff_pool = bare_aff if len(bare_aff) >= 4 else short_aff
        short_neg = [i for i in pure_neg_idx if len(texts[i]) <= 110]
        unc_pool: list[tuple[int, str]] = [
            (i, texts[i]) for i in pure_unc_idx if len(texts[i]) <= 110
        ] + [
            (bsz_cur + u_i, unc_texts[u_i]) for u_i in range(len(unc_texts)) if len(unc_texts[u_i]) <= 120
        ]
        n_mix_target = cfg.mix_pairs_per_gpu if is_train else 48
        if short_aff and short_neg and n_mix_target > 0:
            mix_texts: list[str] = []
            mix_spans: list[list[tuple[int, int, int]]] = []
            # Each component entry is (pool_idx, shift_pol): shift_pol == -1 uses z_pool[pool_idx] directly;
            # shift_pol in {0, 1, 2} shifts z_aff[pool_idx] cleanly into channel shift_pol (for scoped templates).
            mix_comp_entries: list[list[tuple[int, int]]] = []
            for _m_i in range(n_mix_target):
                u_avail = bool(unc_pool)
                r_draw = rng.random()
                if len(scoped_aff_pool) >= 2 and r_draw < 0.24:
                    # Clean template-scoped pair from TWO pure-affirmed sentences (Present/Absent, Positive/No, etc.)
                    a0, a1 = rng.sample(scoped_aff_pool, 2)
                    tgt_pol = POLARITY_UNCERTAIN if (r_draw < 0.05) else POLARITY_NEGATED
                    comp_txt, comp_sp = compose_scoped_pair_from_affirmed(texts[a0], texts[a1], tgt_pol, rng)
                    mix_texts.append(comp_txt)
                    mix_spans.append(comp_sp)
                    mix_comp_entries.append([(a0, POLARITY_AFFIRMED), (a1, tgt_pol)])
                    continue

                if u_avail and r_draw < 0.34:
                    # 3-way mix: aff + neg + unc
                    u_idx_p, u_txt_p = rng.choice(unc_pool)
                    a_idx_p = rng.choice(short_aff)
                    n_idx_p = rng.choice(short_neg)
                    picks = [
                        (a_idx_p, texts[a_idx_p], POLARITY_AFFIRMED),
                        (n_idx_p, texts[n_idx_p], POLARITY_NEGATED),
                        (u_idx_p, u_txt_p, POLARITY_UNCERTAIN),
                    ]
                elif u_avail and r_draw < 0.48:
                    u_idx_p, u_txt_p = rng.choice(unc_pool)
                    a_idx_p = rng.choice(short_aff)
                    picks = [
                        (a_idx_p, texts[a_idx_p], POLARITY_AFFIRMED),
                        (u_idx_p, u_txt_p, POLARITY_UNCERTAIN),
                    ]
                elif u_avail and r_draw < 0.58:
                    u_idx_p, u_txt_p = rng.choice(unc_pool)
                    n_idx_p = rng.choice(short_neg)
                    picks = [
                        (n_idx_p, texts[n_idx_p], POLARITY_NEGATED),
                        (u_idx_p, u_txt_p, POLARITY_UNCERTAIN),
                    ]
                else:
                    # Core 2-way aff + neg direct clause composition in randomized order
                    a_idx_p = rng.choice(short_aff)
                    n_idx_p = rng.choice(short_neg)
                    picks = [
                        (a_idx_p, texts[a_idx_p], POLARITY_AFFIRMED),
                        (n_idx_p, texts[n_idx_p], POLARITY_NEGATED),
                    ]
                rng.shuffle(picks)
                comp_txt, comp_sp = compose_mixed_clauses([(p_txt, p_lab) for _, p_txt, p_lab in picks], rng)
                mix_texts.append(comp_txt)
                mix_spans.append(comp_sp)
                mix_comp_entries.append([(p_i, -1) for p_i, _, _ in picks])

            mix_max_len = min(96, cfg.sentence_max_length + 32)
            m_ids, m_attn, _, m_tok_labs = _encode_with_token_labels(
                mix_texts, tokenizer, mix_max_len, explicit_spans=mix_spans
            )
            # Align compositional targets strictly to spans visible within mix_max_len (no truncated target leakage)
            enc_offs = tokenizer(
                mix_texts,
                padding=False,
                truncation=True,
                max_length=mix_max_len,
                return_offsets_mapping=True,
            )["offset_mapping"]
            # Pack component indices & optional channel-shift codes padded with -1 (max 3 components per composed example)
            comp_idx_t = torch.full((len(mix_texts), 3), -1, dtype=torch.long)
            comp_shift_t = torch.full((len(mix_texts), 3), -1, dtype=torch.long)
            for row_i, (entries, spans_r, offs_r) in enumerate(zip(mix_comp_entries, mix_spans, enc_offs)):
                vis_end = max((int(e) for _, e in offs_r), default=0)
                for c_i, ((v_i, s_pol), (ss, se, _)) in enumerate(zip(entries[:3], spans_r[:3])):
                    # Keep component only if its span is predominantly visible inside the encoded window
                    if vis_end >= se or (vis_end > ss and (vis_end - ss) >= 0.75 * max(se - ss, 1)):
                        comp_idx_t[row_i, c_i] = int(v_i)
                        comp_shift_t[row_i, c_i] = int(s_pol)
            out["mix_input_ids"] = m_ids
            out["mix_attention_mask"] = m_attn
            out["mix_tok_labels"] = m_tok_labs
            out["mix_comp_indices"] = comp_idx_t
            out["mix_comp_shifts"] = comp_shift_t

        return out

    return collate


def _token_assertion_ce(
    pol_logits_tok: torch.Tensor,
    tok_labels: torch.Tensor,
    class_weights: torch.Tensor,
) -> torch.Tensor:
    flat_logits = pol_logits_tok.reshape(-1, 3)
    flat_labels = tok_labels.reshape(-1)
    valid = flat_labels >= 0
    if not bool(valid.any().item()):
        return pol_logits_tok.new_tensor(0.0, dtype=torch.float32)
    return F.cross_entropy(flat_logits[valid], flat_labels[valid], weight=class_weights)


def compute_sentence_step_v2(
    ddp_model: nn.Module,
    batch: dict[str, Any],
    cfg: ClinicalSpladeV2Config,
    *,
    flops_weight: float,
    world_size: int,
    amp_dtype: torch.dtype,
    use_cuda: bool,
    class_weights: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Full 3-channel clause-scoped + compositional Clinical SPLADE v2 step."""
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    tok_labels = batch["tok_labels"]
    purities = batch["purities"]
    teacher_embs = F.normalize(batch["teacher_embs"].float(), p=2, dim=-1, eps=1e-6)
    bsz = int(input_ids.shape[0])

    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype != torch.float32):
        out = ddp_model(mode="encode", input_ids=input_ids, attention_mask=attention_mask)

    z_aff = out["z_aff"].float()
    z_neg = out["z_neg"].float()
    z_unc = out["z_unc"].float()
    z_full = out["z_full"].float()
    h_mean = out["h_mean"].float()
    z_norm = F.normalize(z_full, p=2, dim=-1, eps=1e-6)
    h_norm = F.normalize(h_mean, p=2, dim=-1, eps=1e-6)

    # 1. Polarity-masked teacher relational distillation (mask conflicting PURE polarities!)
    S_tea = teacher_embs @ teacher_embs.T
    S_tea_pos = F.relu(S_tea)
    S_stu = z_norm @ z_norm.T
    S_hid = h_norm @ h_norm.T

    eye = torch.eye(bsz, device=z_full.device, dtype=torch.bool)
    is_pure = purities < PURITY_MIXED_OR_AMBIG
    diff_pure_pol = is_pure.unsqueeze(1) & is_pure.unsqueeze(0) & (purities.unsqueeze(1) != purities.unsqueeze(0))
    pol_conflict = diff_pure_pol & (S_tea > cfg.polarity_mask_tea_thresh)
    valid_pair = (~eye) & (~pol_conflict)
    valid_f = valid_pair.float()
    denom_pairs = valid_f.sum().clamp_min(1.0)

    rel_loss = (((S_stu - S_tea_pos) ** 2) * valid_f).sum() / denom_pairs
    dense_aux_loss = (((S_hid - S_tea) ** 2) * valid_f).sum() / denom_pairs

    neg_inf = torch.tensor(-1e4, device=z_full.device, dtype=torch.float32)
    tea_logits = torch.where(valid_pair, S_tea / cfg.kl_temp, neg_inf)
    stu_logits = torch.where(valid_pair, S_stu / cfg.kl_temp, neg_inf)
    has_valid = valid_pair.any(dim=1)
    if bool(has_valid.any().item()):
        kl_loss = F.kl_div(F.log_softmax(stu_logits[has_valid], dim=-1), F.softmax(tea_logits[has_valid], dim=-1), reduction="batchmean")
    else:
        kl_loss = z_full.new_tensor(0.0)

    # 2. Scoped token-level assertion CE (NEVER broadcasts one sentence label onto mixed clauses!)
    pol_loss = _token_assertion_ce(out["pol_logits_tok"].float(), tok_labels, class_weights)

    # 3. Pure-sentence channel purity ONLY on verified single-polarity sentences (NEVER on mixed!)
    s_aff = z_aff.sum(dim=-1)
    s_neg = z_neg.sum(dim=-1)
    s_unc = z_unc.sum(dim=-1)
    s_tot = s_aff + s_neg + s_unc + 1e-4

    purity_terms: list[torch.Tensor] = []
    m_pa = purities == PURITY_AFF
    m_pn = purities == PURITY_NEG
    m_pu = purities == PURITY_UNC
    if bool(m_pa.any().item()):
        purity_terms.append(((s_neg[m_pa] + s_unc[m_pa]) / s_tot[m_pa]).mean())
    if bool(m_pn.any().item()):
        neg_leak = ((s_aff[m_pn] + s_unc[m_pn]) / s_tot[m_pn]).mean()
        purity_terms.append(neg_leak)
    else:
        neg_leak = z_full.new_tensor(0.0)
    if bool(m_pu.any().item()):
        purity_terms.append(((s_aff[m_pu] + s_neg[m_pu]) / s_tot[m_pu]).mean())
    pure_leak_loss = sum(purity_terms) / float(len(purity_terms)) if purity_terms else z_full.new_tensor(0.0)

    # 4. Bidirectional aff <-> neg flips
    flip_idx = batch["flip_indices"]
    neg_loss = z_full.new_tensor(0.0)
    swap_loss = 0.25 * pure_leak_loss
    neg_flip_cos = z_full.new_tensor(0.0)

    if flip_idx.numel() > 0 and "flip_input_ids" in batch:
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype != torch.float32):
            out_f = ddp_model(mode="encode", input_ids=batch["flip_input_ids"], attention_mask=batch["flip_attention_mask"])
        zf_aff = out_f["z_aff"].float()
        zf_neg = out_f["z_neg"].float()
        zf_full = out_f["z_full"].float()
        zf_norm = F.normalize(zf_full, p=2, dim=-1, eps=1e-6)

        cos_f = (z_norm[flip_idx] * zf_norm).sum(dim=-1)
        neg_flip_cos = cos_f.detach().mean()
        neg_loss = F.relu(cos_f - cfg.neg_margin).mean()
        pol_loss = 0.5 * (pol_loss + _token_assertion_ce(out_f["pol_logits_tok"].float(), batch["flip_tok_labels"], class_weights))

        orig_p = purities[flip_idx]
        is_oa = orig_p == PURITY_AFF
        is_on = orig_p == PURITY_NEG
        sw_t: list[torch.Tensor] = []
        if bool(is_oa.any().item()):
            a_o = F.normalize(z_aff[flip_idx][is_oa], p=2, dim=-1, eps=1e-6)
            n_f = F.normalize(zf_neg[is_oa], p=2, dim=-1, eps=1e-6)
            sw_t.append((1.0 - (a_o * n_f.detach()).sum(dim=-1)).mean())
            sw_t.append((1.0 - (n_f * a_o.detach()).sum(dim=-1)).mean())
        if bool(is_on.any().item()):
            n_o = F.normalize(z_neg[flip_idx][is_on], p=2, dim=-1, eps=1e-6)
            a_f = F.normalize(zf_aff[is_on], p=2, dim=-1, eps=1e-6)
            sw_t.append((1.0 - (n_o * a_f.detach()).sum(dim=-1)).mean())
            sw_t.append((1.0 - (a_f * n_o.detach()).sum(dim=-1)).mean())
        if sw_t:
            swap_loss = swap_loss + sum(sw_t) / float(len(sw_t))

    # 5. Online aff -> unc flips (explicit 3rd-channel uncertain alignment + repulsion!)
    unc_flip_loss = z_full.new_tensor(0.0)
    unc_flip_cos = z_full.new_tensor(0.0)
    zu_full_det: torch.Tensor | None = None
    if "unc_src_indices" in batch and batch["unc_src_indices"].numel() > 0:
        u_idx = batch["unc_src_indices"]
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype != torch.float32):
            out_u = ddp_model(mode="encode", input_ids=batch["unc_input_ids"], attention_mask=batch["unc_attention_mask"])
        zu_aff = out_u["z_aff"].float()
        zu_neg = out_u["z_neg"].float()
        zu_unc = out_u["z_unc"].float()
        zu_full = out_u["z_full"].float()
        zu_full_det = zu_full.detach()
        zu_norm = F.normalize(zu_full, p=2, dim=-1, eps=1e-6)

        cos_u = (z_norm[u_idx] * zu_norm).sum(dim=-1)
        unc_flip_cos = cos_u.detach().mean()
        rep_u = F.relu(cos_u - cfg.neg_margin).mean()
        a_src = F.normalize(z_aff[u_idx], p=2, dim=-1, eps=1e-6)
        u_tgt = F.normalize(zu_unc, p=2, dim=-1, eps=1e-6)
        sw_u = 0.5 * ((1.0 - (a_src * u_tgt.detach()).sum(dim=-1)).mean() + (1.0 - (u_tgt * a_src.detach()).sum(dim=-1)).mean())
        leak_u = ((zu_aff.sum(-1) + zu_neg.sum(-1)) / (zu_aff.sum(-1) + zu_neg.sum(-1) + zu_unc.sum(-1) + 1e-4)).mean()
        pol_u = _token_assertion_ce(out_u["pol_logits_tok"].float(), batch["unc_tok_labels"], class_weights)
        unc_flip_loss = rep_u + sw_u + 0.35 * leak_u + 0.5 * pol_u

    # 6. Online Mixed-Polarity Multi-Clause Composition (exact token scope + exact compositional max!)
    mix_comp_loss = z_full.new_tensor(0.0)
    mix_pol_loss = z_full.new_tensor(0.0)
    mix_cos = z_full.new_tensor(0.0)
    mix_tok_acc = z_full.new_tensor(0.0)
    if "mix_input_ids" in batch and batch["mix_input_ids"].shape[0] > 0:
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype != torch.float32):
            out_m = ddp_model(mode="encode", input_ids=batch["mix_input_ids"], attention_mask=batch["mix_attention_mask"])
        zm_full = out_m["z_full"].float()
        mix_pol_loss = _token_assertion_ce(out_m["pol_logits_tok"].float(), batch["mix_tok_labels"], class_weights)

        # Build detached exact compositional max target from constituent sentences (and online unc_texts)
        comp_idx = batch["mix_comp_indices"]  # (M, 3), -1 padded
        comp_shifts = batch.get("mix_comp_shifts")  # (M, 3), -1 = direct z_pool, 0/1/2 = shift z_aff into channel
        n_m = int(comp_idx.shape[0])
        dim_f = int(z_full.shape[1])
        v_p = int(z_aff.shape[1])
        z_aff_det = z_aff.detach()
        z_pool = torch.cat([z_full.detach(), zu_full_det], dim=0) if zu_full_det is not None else z_full.detach()
        z_tgt = torch.zeros((n_m, dim_f), device=z_full.device, dtype=torch.float32)
        for col_c in range(comp_idx.shape[1]):
            c_ids = comp_idx[:, col_c]
            has_c = c_ids >= 0
            if not bool(has_c.any().item()):
                continue
            if comp_shifts is None:
                z_tgt[has_c] = torch.maximum(z_tgt[has_c], z_pool[c_ids[has_c]])
            else:
                sh_c = comp_shifts[:, col_c]
                direct_m = has_c & (sh_c < 0)
                if bool(direct_m.any().item()):
                    z_tgt[direct_m] = torch.maximum(z_tgt[direct_m], z_pool[c_ids[direct_m]])
                for ch_i in range(3):
                    ch_m = has_c & (sh_c == ch_i)
                    if bool(ch_m.any().item()):
                        sl_lo = ch_i * v_p
                        sl_hi = sl_lo + v_p
                        z_tgt[ch_m, sl_lo:sl_hi] = torch.maximum(
                            z_tgt[ch_m, sl_lo:sl_hi], z_aff_det[c_ids[ch_m]]
                        )

        zm_n = F.normalize(zm_full, p=2, dim=-1, eps=1e-6)
        zt_n = F.normalize(z_tgt, p=2, dim=-1, eps=1e-6)
        cos_m = (zm_n * zt_n).sum(dim=-1)
        mix_cos = cos_m.detach().mean()
        active_u = (z_tgt > 1e-3) | (zm_full > 1e-3)
        mag_m = F.smooth_l1_loss(zm_full[active_u], z_tgt[active_u], beta=0.5) if bool(active_u.any().item()) else z_full.new_tensor(0.0)
        mix_comp_loss = 0.5 * (1.0 - cos_m).mean() + 0.5 * mag_m

        with torch.no_grad():
            fl_l = batch["mix_tok_labels"].reshape(-1)
            v_m = fl_l >= 0
            if bool(v_m.any().item()):
                preds_m = out_m["pol_logits_tok"].reshape(-1, 3)[v_m].argmax(dim=-1)
                mix_tok_acc = (preds_m == fl_l[v_m]).float().mean()

    # 7. Global-batch FLOPS sparsity + 15% MLM anchor
    flops_loss = _flops_global_loss(z_full, world_size)
    if cfg.lambda_mlm > 0.0:
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype != torch.float32):
            mlm_loss = ddp_model(
                mode="mlm",
                mlm_input_ids=batch["mlm_input_ids"],
                attention_mask=attention_mask,
                mlm_labels=batch["mlm_labels"],
            ).float()
    else:
        mlm_loss = z_full.new_tensor(0.0)

    total = (
        cfg.lambda_rel * rel_loss
        + cfg.lambda_kl * kl_loss
        + cfg.lambda_neg * neg_loss
        + cfg.lambda_swap * swap_loss
        + cfg.lambda_unc_flip * unc_flip_loss
        + cfg.lambda_pol * pol_loss
        + cfg.lambda_mix_comp * mix_comp_loss
        + cfg.lambda_mix_pol * mix_pol_loss
        + flops_weight * flops_loss
        + cfg.lambda_mlm * mlm_loss
        + cfg.lambda_dense * dense_aux_loss
    )

    with torch.no_grad():
        mean_l0 = (z_full > 1e-3).float().sum(dim=-1).mean()
        vocab_util = ((z_full > 1e-3).any(dim=0)).float().mean()

    return {
        "loss": total,
        "rel_loss": rel_loss.detach(),
        "kl_loss": kl_loss.detach(),
        "neg_loss": neg_loss.detach(),
        "swap_loss": swap_loss.detach(),
        "unc_flip_loss": unc_flip_loss.detach(),
        "pol_loss": pol_loss.detach(),
        "mix_comp_loss": mix_comp_loss.detach(),
        "mix_pol_loss": mix_pol_loss.detach(),
        "flops_loss": flops_loss.detach(),
        "mlm_loss": mlm_loss.detach(),
        "neg_flip_cos": neg_flip_cos.detach(),
        "unc_flip_cos": unc_flip_cos.detach(),
        "pure_neg_leak": neg_leak.detach(),
        "mix_cos": mix_cos.detach(),
        "mix_tok_acc": mix_tok_acc.detach(),
        "mean_l0": mean_l0.detach(),
        "vocab_util": vocab_util.detach(),
    }


@torch.no_grad()
def evaluate_partition_v2(
    raw_model: BiomedClinicalSpladeModel,
    sent_loader: DataLoader,
    win_loader: DataLoader,
    cfg: ClinicalSpladeV2Config,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_cuda: bool,
    class_weights: torch.Tensor,
    prefix: str = "val",
) -> dict[str, float]:
    raw_model.eval()
    acc: dict[str, float] = defaultdict(float)
    n_sb = 0
    active_any: torch.Tensor | None = None
    for batch in sent_loader:
        batch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        res = compute_sentence_step_v2(
            raw_model, batch, cfg, flops_weight=cfg.lambda_flops, world_size=1,
            amp_dtype=amp_dtype, use_cuda=use_cuda, class_weights=class_weights,
        )
        for k in ("rel_loss", "neg_flip_cos", "unc_flip_cos", "pure_neg_leak", "mix_cos", "mix_tok_acc", "mean_l0"):
            acc[k] += float(res[k].item())
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_cuda and amp_dtype != torch.float32):
            o = raw_model.encode_splade_tokens(batch["input_ids"], batch["attention_mask"])
        act_b = (o["z_full"].float() > 1e-3).any(dim=0)
        active_any = act_b if active_any is None else (active_any | act_b)
        n_sb += 1

    w_rec, w_cos, w_l0, n_wb = 0.0, 0.0, 0.0, 0
    for wb in win_loader:
        wb = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in wb.items()}
        rw = compute_window_step(raw_model, raw_model, wb, amp_dtype=amp_dtype, use_cuda=use_cuda)
        w_rec += float(rw["win_recall_at_50"].item())
        w_cos += float(rw["win_cos"].item())
        w_l0 += float(rw["win_mean_l0"].item())
        n_wb += 1

    raw_model.train()
    return {
        f"{prefix}_rel_mse": acc["rel_loss"] / max(n_sb, 1),
        f"{prefix}_neg_flip_cos": acc["neg_flip_cos"] / max(n_sb, 1),
        f"{prefix}_unc_flip_cos": acc["unc_flip_cos"] / max(n_sb, 1),
        f"{prefix}_pure_neg_leak": acc["pure_neg_leak"] / max(n_sb, 1),
        f"{prefix}_mix_cos": acc["mix_cos"] / max(n_sb, 1),
        f"{prefix}_mix_tok_acc": acc["mix_tok_acc"] / max(n_sb, 1),
        f"{prefix}_sent_mean_l0": acc["mean_l0"] / max(n_sb, 1),
        f"{prefix}_vocab_util": float(active_any.float().mean().item()) if active_any is not None else 0.0,
        f"{prefix}_win_recall_at_50": w_rec / max(n_wb, 1),
        f"{prefix}_win_cos": w_cos / max(n_wb, 1),
        f"{prefix}_win_mean_l0": w_l0 / max(n_wb, 1),
    }


def train_clinical_splade_v2(cfg: ClinicalSpladeV2Config) -> Path:
    rank, world_size, local_rank, device = _init_dist()
    use_cuda = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_cuda and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_cuda else torch.float32)
    )
    _seed_everything(cfg.seed + rank)

    wdir = Path(cfg.work_dir)
    odir = Path(cfg.output_dir)
    if _is_main(rank):
        wdir.mkdir(parents=True, exist_ok=True)
        odir.mkdir(parents=True, exist_ok=True)
    _barrier(world_size)

    vocab_path = wdir / "pruned_vocab.json"
    vocab_payload = json.loads(vocab_path.read_text(encoding="utf-8"))
    assert vocab_payload.get("train_only_fitted") is True, "pruned_vocab.json must be train-only fitted!"
    teacher_meta_path = wdir / "teacher_v2_meta.json"
    if not teacher_meta_path.exists():
        raise FileNotFoundError(f"Missing verified teacher metadata at {teacher_meta_path}")
    teacher_meta = json.loads(teacher_meta_path.read_text(encoding="utf-8"))
    assert teacher_meta.get("train_only_centered") is True, "teacher_v2_meta.json must be train-only centered!"

    tr_npy = wdir / "teacher_train_fp16.npy"
    va_npy = wdir / "teacher_val_fp16.npy"
    te_npy = wdir / "teacher_test_fp16.npy"

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, local_files_only=True, use_fast=True)
    tr_texts, tr_pur, tr_flips, manifest = load_partition_sentences(cfg.curated_dir, "train")
    va_texts, va_pur, va_flips, _ = load_partition_sentences(cfg.curated_dir, "val")
    te_texts, te_pur, te_flips, _ = load_partition_sentences(cfg.curated_dir, "test")
    assert manifest.get("overlap_audit", {}).get("all_zero_verified") is True, "Curated v2 must pass zero-overlap audit!"
    c_sig = str(manifest.get("signature", ""))
    if str(vocab_payload.get("corpus_signature", "")) != c_sig:
        raise ValueError(
            f"pruned_vocab.json corpus_signature={vocab_payload.get('corpus_signature')!r} != manifest {c_sig!r}"
        )
    if str(vocab_payload.get("base_model", "")) != str(cfg.base_model):
        raise ValueError(
            f"pruned_vocab.json base_model={vocab_payload.get('base_model')!r} != cfg.base_model {cfg.base_model!r}"
        )
    if str(teacher_meta.get("corpus_signature", "")) != c_sig:
        raise ValueError(
            f"teacher_v2_meta.json corpus_signature={teacher_meta.get('corpus_signature')!r} != manifest {c_sig!r}"
        )
    if str(teacher_meta.get("teacher_model", "")) != str(cfg.teacher_model):
        raise ValueError(
            f"teacher_v2_meta.json teacher_model={teacher_meta.get('teacher_model')!r} != cfg {cfg.teacher_model!r}"
        )

    tr_wins = load_partition_windows(cfg.curated_dir, "train")
    va_wins = load_partition_windows(cfg.curated_dir, "val")
    te_wins = load_partition_windows(cfg.curated_dir, "test")

    tr_tea = np.load(tr_npy)
    va_tea = np.load(va_npy)
    te_tea = np.load(te_npy)
    if tr_tea.shape[0] != len(tr_texts) or va_tea.shape[0] != len(va_texts) or te_tea.shape[0] != len(te_texts):
        raise ValueError(
            f"Teacher array row count mismatch: train={tr_tea.shape[0]}/{len(tr_texts)}, "
            f"val={va_tea.shape[0]}/{len(va_texts)}, test={te_tea.shape[0]}/{len(te_texts)}"
        )

    tr_sent_ds = _V2SentenceDataset(tr_texts, tr_pur, tr_flips, tr_tea)
    va_sent_ds = _V2SentenceDataset(va_texts, va_pur, va_flips, va_tea)
    te_sent_ds = _V2SentenceDataset(te_texts, te_pur, te_flips, te_tea)
    tr_win_ds = _V2WindowDataset(tr_wins)
    va_win_ds = _V2WindowDataset(va_wins)
    te_win_ds = _V2WindowDataset(te_wins)

    from .clinical_splade import _make_window_collator

    tr_sent_collate = _make_v2_sentence_collator(tokenizer, cfg, is_train=True)
    ev_sent_collate = _make_v2_sentence_collator(tokenizer, cfg, is_train=False)
    win_collate = _make_window_collator(
        tokenizer, cfg.window_max_length, cfg.sentence_max_length, cfg.max_sentences_per_window
    )

    tr_sent_sampler = (
        DistributedSampler(tr_sent_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=cfg.seed, drop_last=True)
        if world_size > 1
        else None
    )
    tr_win_sampler = (
        DistributedSampler(tr_win_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=cfg.seed + 17, drop_last=True)
        if world_size > 1
        else None
    )

    tr_sent_loader = DataLoader(
        tr_sent_ds, batch_size=cfg.per_gpu_batch_size, shuffle=(tr_sent_sampler is None),
        sampler=tr_sent_sampler, num_workers=cfg.num_workers, pin_memory=use_cuda,
        drop_last=True, collate_fn=tr_sent_collate, persistent_workers=cfg.num_workers > 0,
    )
    tr_win_loader = DataLoader(
        tr_win_ds, batch_size=cfg.per_gpu_window_batch_size, shuffle=(tr_win_sampler is None),
        sampler=tr_win_sampler, num_workers=max(1, cfg.num_workers // 2), pin_memory=use_cuda,
        drop_last=True, collate_fn=win_collate, persistent_workers=True,
    )
    va_sent_loader = DataLoader(
        va_sent_ds, batch_size=cfg.per_gpu_batch_size, shuffle=False, num_workers=2,
        pin_memory=use_cuda, drop_last=False, collate_fn=ev_sent_collate,
    )
    va_win_loader = DataLoader(
        va_win_ds, batch_size=cfg.per_gpu_window_batch_size, shuffle=False, num_workers=2,
        pin_memory=use_cuda, drop_last=False, collate_fn=win_collate,
    )
    te_sent_loader = DataLoader(
        te_sent_ds, batch_size=cfg.per_gpu_batch_size, shuffle=False, num_workers=2,
        pin_memory=use_cuda, drop_last=False, collate_fn=ev_sent_collate,
    )
    te_win_loader = DataLoader(
        te_win_ds, batch_size=cfg.per_gpu_window_batch_size, shuffle=False, num_workers=2,
        pin_memory=use_cuda, drop_last=False, collate_fn=win_collate,
    )

    raw_model = BiomedClinicalSpladeModel.from_pretrained_base(
        cfg.base_model, vocab_payload["vocab_token_ids"], tokenizer, local_files_only=True, n_channels=cfg.n_channels
    ).to(device)

    ddp_model: nn.Module = (
        DDP(raw_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        if world_size > 1
        else raw_model
    )

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    head_keys = ("polarity_head", "splade_bias")
    groups: list[dict[str, Any]] = [
        {"params": [], "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        {"params": [], "lr": cfg.lr, "weight_decay": 0.0},
        {"params": [], "lr": cfg.head_lr, "weight_decay": cfg.weight_decay},
        {"params": [], "lr": cfg.head_lr, "weight_decay": 0.0},
    ]
    for name, param in raw_model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = any(k in name for k in head_keys)
        is_nd = any(nd in name for nd in no_decay)
        groups[(2 if is_head else 0) + (1 if is_nd else 0)]["params"].append(param)
    groups = [g for g in groups if g["params"]]

    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    steps_per_epoch = len(tr_sent_loader)
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio))
    flops_warmup_steps = max(1, int(total_steps * cfg.flops_warmup_frac))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    class_weights = torch.tensor([1.0, 1.15, 2.2], dtype=torch.float32, device=device)

    metrics_path = odir / "metrics.jsonl"
    if _is_main(rank):
        LOGGER.info(
            "Starting Clinical SPLADE v2 DDP train: world=%d | epochs=%d | steps/ep=%d | total_steps=%d | "
            "V_p=%d x %d ch = %d | dtype=%s",
            world_size, cfg.epochs, steps_per_epoch, total_steps,
            vocab_payload["vocab_size"], cfg.n_channels, cfg.n_channels * int(vocab_payload["vocab_size"]), str(amp_dtype),
        )
        metrics_path.write_text("", encoding="utf-8")

    global_step = 0
    win_epoch = 0
    if tr_win_sampler is not None:
        tr_win_sampler.set_epoch(win_epoch)
    win_iter = iter(tr_win_loader)
    t_start = time.time()
    last_val: dict[str, float] = {}

    for epoch in range(cfg.epochs):
        if tr_sent_sampler is not None:
            tr_sent_sampler.set_epoch(epoch)
        ddp_model.train()

        for batch in tr_sent_loader:
            global_step += 1
            batch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            frac = min(1.0, float(global_step) / float(flops_warmup_steps))
            flops_w = cfg.lambda_flops * (frac * frac)

            optimizer.zero_grad(set_to_none=True)
            s_res = compute_sentence_step_v2(
                ddp_model, batch, cfg, flops_weight=flops_w, world_size=world_size,
                amp_dtype=amp_dtype, use_cuda=use_cuda, class_weights=class_weights,
            )
            loss = s_res["loss"]

            win_metrics: dict[str, float] = {}
            if cfg.window_every > 0 and (global_step % cfg.window_every == 0):
                try:
                    wbatch = next(win_iter)
                except StopIteration:
                    win_epoch += 1
                    if tr_win_sampler is not None:
                        tr_win_sampler.set_epoch(win_epoch)
                    win_iter = iter(tr_win_loader)
                    wbatch = next(win_iter)
                wbatch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in wbatch.items()}
                w_res = compute_window_step(ddp_model, raw_model, wbatch, amp_dtype=amp_dtype, use_cuda=use_cuda)
                loss = loss + cfg.lambda_win * w_res["win_loss"]
                win_metrics = {
                    "win_loss": float(w_res["win_loss"].detach().item()),
                    "win_recall_at_50": float(w_res["win_recall_at_50"].item()),
                    "win_mean_l0": float(w_res["win_mean_l0"].item()),
                }

            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            if _is_main(rank) and (global_step % cfg.log_every == 0 or global_step == 1 or global_step == total_steps):
                el = time.time() - t_start
                sps = global_step / max(el, 1e-6)
                eta_m = (total_steps - global_step) / max(sps, 1e-6) / 60.0
                rec = {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "lr": float(scheduler.get_last_lr()[0]),
                    "flops_w": float(flops_w),
                    "loss": float(loss.detach().item()),
                    "rel_loss": float(s_res["rel_loss"].item()),
                    "neg_cos": float(s_res["neg_flip_cos"].item()),
                    "unc_cos": float(s_res["unc_flip_cos"].item()),
                    "pure_leak": float(s_res["pure_neg_leak"].item()),
                    "mix_cos": float(s_res["mix_cos"].item()),
                    "mix_acc": float(s_res["mix_tok_acc"].item()),
                    "mlm_loss": float(s_res["mlm_loss"].item()),
                    "mean_l0": float(s_res["mean_l0"].item()),
                    "vocab_util": float(s_res["vocab_util"].item()),
                    "elapsed_s": round(el, 1),
                    **win_metrics,
                }
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                LOGGER.info(
                    "ep=%d step=%d/%d | loss=%.4f rel=%.4f neg_c=%.3f unc_c=%.3f leak=%.3f "
                    "mix_c=%.3f mix_acc=%.3f mlm=%.3f L0=%.1f util=%.3f | %.2f st/s ETA=%.1fm",
                    epoch + 1, global_step, total_steps, rec["loss"], rec["rel_loss"],
                    rec["neg_cos"], rec["unc_cos"], rec["pure_leak"], rec["mix_cos"], rec["mix_acc"],
                    rec["mlm_loss"], rec["mean_l0"], rec["vocab_util"], sps, eta_m,
                )

            if global_step % cfg.eval_every == 0 or global_step == total_steps:
                _barrier(world_size)
                if _is_main(rank):
                    last_val = evaluate_partition_v2(
                        raw_model, va_sent_loader, va_win_loader, cfg, device, amp_dtype, use_cuda, class_weights, prefix="val"
                    )
                    with metrics_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"step": global_step, "epoch": epoch + 1, **last_val}) + "\n")
                    LOGGER.info(
                        "[VAL step=%d] rel=%.5f neg_c=%.4f unc_c=%.4f leak=%.4f mix_c=%.4f mix_acc=%.4f "
                        "L0=%.1f util=%.3f win_rec=%.3f win_c=%.4f",
                        global_step, last_val["val_rel_mse"], last_val["val_neg_flip_cos"],
                        last_val["val_unc_flip_cos"], last_val["val_pure_neg_leak"],
                        last_val["val_mix_cos"], last_val["val_mix_tok_acc"],
                        last_val["val_sent_mean_l0"], last_val["val_vocab_util"],
                        last_val["val_win_recall_at_50"], last_val["val_win_cos"],
                    )
                _barrier(world_size)

        # Save end-of-epoch checkpoint on rank 0
        if _is_main(rank):
            test_eval: dict[str, float] = {}
            if epoch + 1 == cfg.epochs:
                test_eval = evaluate_partition_v2(
                    raw_model, te_sent_loader, te_win_loader, cfg, device, amp_dtype, use_cuda, class_weights, prefix="test"
                )
                LOGGER.info("[SEALED TEST] %s", {k: round(v, 4) for k, v in test_eval.items()})
            summary = {
                "version": 2,
                "completed_epochs": epoch + 1,
                "global_step": global_step,
                "elapsed_s": round(time.time() - t_start, 1),
                "corpus_signature": manifest.get("signature", ""),
                "overlap_audit": manifest.get("overlap_audit", {}),
                "last_val": last_val,
                "sealed_test": test_eval,
            }
            save_clinical_splade_checkpoint(raw_model, tokenizer, vocab_payload, cfg, odir, summary)
            LOGGER.info("Saved Clinical SPLADE v2 checkpoint after epoch %d to %s", epoch + 1, odir)
        _barrier(world_size)

    return odir


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Clinical SPLADE v2 (patient-disjoint, clause-scoped 3-channel)")
    sub = p.add_subparsers(dest="cmd", required=True)

    cg = sub.add_parser("curate-grouped", help="Curate strictly patient-disjoint train/val/test corpus")
    cg.add_argument("--parquet", default=DEFAULT_PARQUET)
    cg.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    cg.add_argument("--curated-dir", default=f"{DEFAULT_V2_WORK_DIR}/curated_v2")
    cg.add_argument("--train-sentences", type=int, default=1_200_000)
    cg.add_argument("--train-windows", type=int, default=160_000)
    cg.add_argument("--val-sentences", type=int, default=4_096)
    cg.add_argument("--val-windows", type=int, default=512)
    cg.add_argument("--test-sentences", type=int, default=4_096)
    cg.add_argument("--test-windows", type=int, default=512)
    cg.add_argument("--seed", type=int, default=42)
    cg.add_argument("--overwrite", action="store_true")

    bv = sub.add_parser("build-vocab", help="Build strictly train-only pruned BiomedBERT vocabulary")
    bv.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    bv.add_argument("--curated-dir", default=f"{DEFAULT_V2_WORK_DIR}/curated_v2")
    bv.add_argument("--work-dir", default=DEFAULT_V2_WORK_DIR)
    bv.add_argument("--max-vocab", type=int, default=6000)
    bv.add_argument("--df-min", type=float, default=5e-5)
    bv.add_argument("--df-max", type=float, default=0.25)

    pt = sub.add_parser("precompute-teacher", help="Precompute train-only centered embeddinggemma-biomed teacher")
    pt.add_argument("--curated-dir", default=f"{DEFAULT_V2_WORK_DIR}/curated_v2")
    pt.add_argument("--work-dir", default=DEFAULT_V2_WORK_DIR)
    pt.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    pt.add_argument("--prompt-name", default=DEFAULT_TEACHER_PROMPT_NAME)
    pt.add_argument("--batch-size", type=int, default=512)
    pt.add_argument("--max-length", type=int, default=128)
    pt.add_argument("--overwrite", action="store_true")

    tr = sub.add_parser("train", help="Train 3-channel clause-scoped Clinical SPLADE v2 (2x A6000 DDP)")
    tr.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    tr.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    tr.add_argument("--curated-dir", default=f"{DEFAULT_V2_WORK_DIR}/curated_v2")
    tr.add_argument("--work-dir", default=DEFAULT_V2_WORK_DIR)
    tr.add_argument("--output-dir", default=DEFAULT_V2_OUTPUT_DIR)
    tr.add_argument("--epochs", type=int, default=2)
    tr.add_argument("--per-gpu-batch-size", type=int, default=256)
    tr.add_argument("--per-gpu-window-batch-size", type=int, default=32)
    tr.add_argument("--lr", type=float, default=5e-5)
    tr.add_argument("--head-lr", type=float, default=2e-4)
    tr.add_argument("--lambda-flops", type=float, default=1.6e-2)
    tr.add_argument("--window-every", type=int, default=4)
    tr.add_argument("--log-every", type=int, default=50)
    tr.add_argument("--eval-every", type=int, default=500)
    tr.add_argument("--num-workers", type=int, default=4)
    tr.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    args = _build_parser().parse_args(argv)
    if args.cmd == "curate-grouped":
        cfg = ClinicalSpladeV2Config(
            parquet=args.parquet, base_model=args.base_model, curated_dir=args.curated_dir,
            train_sentences=args.train_sentences, train_windows=args.train_windows,
            val_sentences=args.val_sentences, val_windows=args.val_windows,
            test_sentences=args.test_sentences, test_windows=args.test_windows, seed=args.seed,
        )
        curate_grouped_corpus(cfg, overwrite=args.overwrite)
    elif args.cmd == "build-vocab":
        build_pruned_vocab_v2(
            base_model=args.base_model, curated_dir=args.curated_dir,
            out_path=Path(args.work_dir) / "pruned_vocab.json",
            max_vocab=args.max_vocab, df_min=args.df_min, df_max=args.df_max,
        )
    elif args.cmd == "precompute-teacher":
        precompute_teacher_v2(
            curated_dir=args.curated_dir, work_dir=args.work_dir,
            teacher_model=args.teacher_model, prompt_name=args.prompt_name,
            batch_size=args.batch_size, max_length=args.max_length, overwrite=args.overwrite,
        )
    elif args.cmd == "train":
        cfg = ClinicalSpladeV2Config(
            base_model=args.base_model, teacher_model=args.teacher_model,
            curated_dir=args.curated_dir, work_dir=args.work_dir, output_dir=args.output_dir,
            epochs=args.epochs, per_gpu_batch_size=args.per_gpu_batch_size,
            per_gpu_window_batch_size=args.per_gpu_window_batch_size, lr=args.lr, head_lr=args.head_lr,
            lambda_flops=args.lambda_flops, window_every=args.window_every,
            log_every=args.log_every, eval_every=args.eval_every, num_workers=args.num_workers, seed=args.seed,
        )
        train_clinical_splade_v2(cfg)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
