"""Assertion-word lexical-reuse & cross-site polarity transfer controls for swarm_bench_v1.

Standalone companion module to ``content_free_text_controls.py`` and
``tokenizer_surface_controls.py``, commissioned to address Astra ``6012fbcd`` audit §4.1
(Appendix #11) WITHOUT modifying any of the 11 locked files across the six permanently
retired manifests (``R1 v2``, ``R2 v2``, ``Power v2``, ``R3 v1``, ``R4 v1``, ``R5 v1``).

Why this module exists:
- Even when 4 clinical sites have 0% exact/4-gram overlap AND exact per-slot surface and
  multi-tokenizer subtoken-piece invariance (collapsing all 5 ``content_free_text_controls``
  and all 4 ``tokenizer_surface_controls`` to chance), reusing the same single-word assertion
  tokens across sites (e.g. ``"observed"``, ``"detected"``, ``"proven"`` vs ``"negative"``,
  ``"excluded"``, ``"resolved"`` paired with different prefixes) still lets a template-level
  unigram polarity key transfer across sites (AUROC 0.911-0.997 on retired ``R5 v1``).
- This module provides:
  1. ``evaluate_template_assertion_word_transfer``: Exact Astra ``6012fbcd`` §4.1 / Check 11
     template-level unambiguous assertion-unigram transfer probe (explicitly scoped as a
     template-level isolated-sentence lexical reuse diagnostic, NOT patient-level recognition
     or estimator cheating).
  2. ``audit_site_lexicon_assertion_disjointness``: All-pairs site-lexicon gate for future
     ``R6+`` benchmark curation enforcing zero shared unambiguous assertion-word families and
     near-chance cross-site assertion-unigram transfer across all ordered site pairs.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

_TOKEN_STRIP_CHARS = ".,;:!?()[]|\"'"
_WORD_SPLIT_RE = re.compile(r"\s+")


def _tokenize_assertion_sentence(text: str) -> list[str]:
    out: list[str] = []
    for raw in _WORD_SPLIT_RE.split(str(text).strip().lower()):
        tok = raw.strip(_TOKEN_STRIP_CHARS)
        if tok:
            out.append(tok)
    return out


def _unambiguous_polarity_tokens(
    sentences: Sequence[str],
    labels: Sequence[int] | np.ndarray,
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Return ``(pos_all, neg_all, pos_only, neg_only)`` lowercased unigram sets."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if len(sentences) != len(y):
        raise ValueError(f"Length mismatch: sentences={len(sentences)}, labels={len(y)}")
    pos_all: set[str] = set()
    neg_all: set[str] = set()
    for sent, yi in zip(sentences, y):
        toks = _tokenize_assertion_sentence(sent)
        if int(yi) > 0:
            pos_all.update(toks)
        else:
            neg_all.update(toks)
    return pos_all, neg_all, (pos_all - neg_all), (neg_all - pos_all)


def evaluate_template_assertion_word_transfer(
    source_sentences: Sequence[str],
    source_labels: Sequence[int] | np.ndarray,
    target_sentences: Sequence[str],
    target_labels: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Exact Astra ``6012fbcd`` §4.1 / Appendix #11 template-level assertion-unigram transfer probe.

    Learns strictly unambiguous source polarity tokens (``pos_only = pos - neg`` and
    ``neg_only = neg - pos``) from ``source_sentences`` and scores each isolated
    ``target_sentences`` item by ``sum((w in pos_only) - (w in neg_only))``.

    Scope note: This is a template-level isolated-sentence lexical reuse diagnostic. It does
    NOT measure patient-level concept localization or estimator cheating.
    """
    y_src = np.asarray(source_labels, dtype=np.int64).reshape(-1)
    y_tgt = np.asarray(target_labels, dtype=np.int64).reshape(-1)
    if len(source_sentences) != len(y_src):
        raise ValueError(f"Source length mismatch: {len(source_sentences)} vs {len(y_src)}")
    if len(target_sentences) != len(y_tgt):
        raise ValueError(f"Target length mismatch: {len(target_sentences)} vs {len(y_tgt)}")
    if len(np.unique(y_src)) < 2 or len(np.unique(y_tgt)) < 2:
        raise ValueError("Both source_labels and target_labels must contain both classes {0, 1}")

    _pos_src, _neg_src, pos_only, neg_only = _unambiguous_polarity_tokens(source_sentences, y_src)
    _pos_tgt, _neg_tgt, tgt_pos_only, tgt_neg_only = _unambiguous_polarity_tokens(target_sentences, y_tgt)

    tgt_tok_lists = [_tokenize_assertion_sentence(s) for s in target_sentences]
    scores = np.array(
        [sum((w in pos_only) - (w in neg_only) for w in toks) for toks in tgt_tok_lists],
        dtype=np.float64,
    )
    auroc = float(roc_auc_score(y_tgt, scores))
    acc_gt0 = float(np.mean((scores > 0.0) == (y_tgt > 0)))

    active_mask = y_tgt > 0
    nonactive_mask = ~active_mask
    n_active = int(np.sum(active_mask))
    n_nonactive = int(np.sum(nonactive_mask))
    active_pos_hits = sum(
        1 for is_act, toks in zip(active_mask, tgt_tok_lists) if is_act and bool(set(toks) & pos_only)
    )
    nonactive_pos_hits = sum(
        1 for is_act, toks in zip(active_mask, tgt_tok_lists) if (not is_act) and bool(set(toks) & pos_only)
    )
    active_neg_hits = sum(
        1 for is_act, toks in zip(active_mask, tgt_tok_lists) if is_act and bool(set(toks) & neg_only)
    )
    nonactive_neg_hits = sum(
        1 for is_act, toks in zip(active_mask, tgt_tok_lists) if (not is_act) and bool(set(toks) & neg_only)
    )

    return {
        "diagnostic_scope": (
            "template_level_isolated_sentence_lexical_reuse_diagnostic_"
            "not_patient_level_or_estimator_cheating"
        ),
        "n_source": int(len(source_sentences)),
        "n_target": int(len(target_sentences)),
        "n_target_active": n_active,
        "n_target_nonactive": n_nonactive,
        "source_pos_only_tokens": sorted(pos_only),
        "source_neg_only_tokens": sorted(neg_only),
        "shared_pos_only_tokens": sorted(pos_only & tgt_pos_only),
        "shared_neg_only_tokens": sorted(neg_only & tgt_neg_only),
        "transfer_auroc": auroc if math.isfinite(auroc) else 0.5,
        "transfer_accuracy_gt0": acc_gt0,
        "target_active_pos_token_hits": int(active_pos_hits),
        "target_nonactive_pos_token_hits": int(nonactive_pos_hits),
        "target_active_pos_hit_rate": float(active_pos_hits / max(n_active, 1)),
        "target_nonactive_pos_hit_rate": float(nonactive_pos_hits / max(n_nonactive, 1)),
        "target_active_neg_token_hits": int(active_neg_hits),
        "target_nonactive_neg_token_hits": int(nonactive_neg_hits),
    }


def _extract_site_concept_slots(site_obj: Any) -> Mapping[str, Sequence[Mapping[str, str]]]:
    if hasattr(site_obj, "concept_slots"):
        return site_obj.concept_slots
    if isinstance(site_obj, Mapping) and "concept_slots" in site_obj:
        return site_obj["concept_slots"]
    if isinstance(site_obj, Mapping):
        return site_obj
    raise TypeError(f"Unsupported site lexicon container type: {type(site_obj)!r}")


def _collect_labeled_sentences(
    concept_slots: Mapping[str, Sequence[Mapping[str, str]]],
    *,
    only_concept: str | None = None,
    active_state: str = "affirmed_active",
) -> tuple[list[str], list[int]]:
    sents: list[str] = []
    labels: list[int] = []
    for cname, slots in concept_slots.items():
        if only_concept is not None and cname != only_concept:
            continue
        for slot in slots:
            for st_name, txt in slot.items():
                sents.append(str(txt))
                labels.append(1 if st_name == active_state else 0)
    return sents, labels


def audit_site_lexicon_assertion_disjointness(
    site_lexicons: Mapping[str, Any],
    *,
    source_concept: str | None = None,
    active_state: str = "affirmed_active",
    max_transfer_auroc: float = 0.65,
    require_zero_shared_polarity_tokens: bool = True,
) -> dict[str, Any]:
    """Audit all ordered site pairs for cross-site assertion-word lexical reuse (``R6+`` pre-lock gate).

    For every ordered pair ``(src_site, dst_site)`` with ``src_site != dst_site``:
    - Evaluates ``evaluate_template_assertion_word_transfer`` from ``src_site`` (restricted to
      ``source_concept`` if given, else all concepts) to ALL concepts of ``dst_site``.
    - Passes iff every ordered pair satisfies ``transfer_auroc <= max_transfer_auroc`` (and,
      when ``require_zero_shared_polarity_tokens=True``, zero shared unambiguous positive-only
      or negative-only polarity tokens between source and destination sites).
    """
    site_tags = list(site_lexicons.keys())
    if len(site_tags) < 2:
        raise ValueError("audit_site_lexicon_assertion_disjointness requires at least 2 sites")

    slots_by_site = {tag: _extract_site_concept_slots(obj) for tag, obj in site_lexicons.items()}
    pair_results: dict[str, dict[str, Any]] = {}
    violations: list[str] = []
    worst_auroc = 0.5

    for src_tag in site_tags:
        s_src, y_src = _collect_labeled_sentences(
            slots_by_site[src_tag], only_concept=source_concept, active_state=active_state
        )
        for dst_tag in site_tags:
            if src_tag == dst_tag:
                continue
            s_dst, y_dst = _collect_labeled_sentences(
                slots_by_site[dst_tag], only_concept=None, active_state=active_state
            )
            rep = evaluate_template_assertion_word_transfer(s_src, y_src, s_dst, y_dst)
            key = f"{src_tag} -> {dst_tag}"
            pair_results[key] = rep
            auc = float(rep["transfer_auroc"])
            worst_auroc = max(worst_auroc, auc)
            if auc > float(max_transfer_auroc):
                violations.append(
                    f"{key}: transfer_auroc={auc:.4f} > max_transfer_auroc={float(max_transfer_auroc):.4f}"
                )
            if require_zero_shared_polarity_tokens:
                if rep["shared_pos_only_tokens"]:
                    violations.append(
                        f"{key}: shared_pos_only_tokens={rep['shared_pos_only_tokens']}"
                    )
                if rep["shared_neg_only_tokens"]:
                    violations.append(
                        f"{key}: shared_neg_only_tokens={rep['shared_neg_only_tokens']}"
                    )

    return {
        "passed": len(violations) == 0,
        "source_concept": source_concept,
        "active_state": active_state,
        "max_transfer_auroc_threshold": float(max_transfer_auroc),
        "require_zero_shared_polarity_tokens": bool(require_zero_shared_polarity_tokens),
        "n_sites": len(site_tags),
        "n_ordered_pairs": len(pair_results),
        "max_observed_transfer_auroc": float(worst_auroc),
        "violations": violations,
        "pairs": pair_results,
    }
