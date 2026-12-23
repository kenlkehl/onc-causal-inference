"""Frozen content-free surface-form text control baselines for swarm_bench_v1.

Implements the exact suite of content-free (wordless) surface-form controls from
Astra's ``8cbc0ed6`` audit (§5.1–§5.2, Probes 8 & 10):
1. ``sentence_len``: digit-free sentence length, word count, punctuation/case
   counts, exact-sentence multiplicity histogram, plus ``n_uniq`` and ``n_tot``.
2. ``sorted_word_lens``: histogram of ``tuple(sorted(map(len, s.split())))`` per
   digit-free sentence (Astra Probes 8 & 10).
3. ``pooled_word_lens``: pooled histogram of individual whitespace-delimited
   word lengths across all digit-free sentences (Astra §5.2).
4. ``max_word_len``: histogram of maximum word length per digit-free sentence
   (Astra §5.2).
5. ``combined_all_surface``: union of all four content-free feature families.

Designed to be reported alongside causal estimator metrics on ``dev`` cohorts (and
used as a hard anti-shortcut QA gate on unseen-phrasing transfer suites) so
repeated-template surface memorization is never conflated with clinical semantic
generalization.
"""
from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oci.swarm_pipeline.schema import FactualStudy, PatientHistory
from .schema import OracleTruth

CONTENT_FREE_CONTROL_FAMILIES: tuple[str, ...] = (
    "sentence_len",
    "sorted_word_lens",
    "pooled_word_lens",
    "max_word_len",
    "combined_all_surface",
)

_SENT_SPLIT_RE = re.compile(r"[.!?]+\s+|[.!?]+$")
_DIGIT_RE = re.compile(r"\d")


def _digit_free_sentences(history: PatientHistory) -> list[str]:
    out: list[str] = []
    for nt in history.notes:
        for raw_s in _SENT_SPLIT_RE.split(nt.text):
            st = raw_s.strip()
            if st and not _DIGIT_RE.search(st):
                out.append(st)
    return out


def extract_surface_control_features(
    history: PatientHistory,
    family: str,
) -> dict[str, float]:
    """Extract strictly content-free (wordless, digit-free) surface features for one patient."""
    sents = _digit_free_sentences(history)
    feats: dict[str, float] = {}

    if family in ("sentence_len", "combined_all_surface"):
        len_c: Counter[int] = Counter()
        wrd_c: Counter[int] = Counter()
        com_c: Counter[int] = Counter()
        hyp_c: Counter[int] = Counter()
        upp_c: Counter[int] = Counter()
        sent_c: Counter[str] = Counter()
        for st in sents:
            len_c[len(st)] += 1
            wrd_c[len(st.split())] += 1
            com_c[st.count(",")] += 1
            hyp_c[st.count("-")] += 1
            upp_c[sum(c.isupper() for c in st)] += 1
            sent_c[st] += 1
        mult_c = Counter(sent_c.values())
        for pfx, ctr in (
            ("SL_L", len_c),
            ("SL_W", wrd_c),
            ("SL_C", com_c),
            ("SL_H", hyp_c),
            ("SL_U", upp_c),
            ("SL_M", mult_c),
        ):
            for k, v in ctr.items():
                feats[f"{pfx}_{k}"] = float(v)
        feats["SL_n_uniq"] = float(len(sent_c))
        feats["SL_n_tot"] = float(sum(sent_c.values()))

    if family in ("sorted_word_lens", "combined_all_surface"):
        swl_c: Counter[tuple[int, ...]] = Counter()
        for st in sents:
            toks = st.split()
            if toks:
                swl_c[tuple(sorted(len(w) for w in toks))] += 1
        for k, v in swl_c.items():
            feats[f"SWL_{k}"] = float(v)

    if family in ("pooled_word_lens", "combined_all_surface"):
        pwl_c: Counter[int] = Counter()
        for st in sents:
            for w in st.split():
                pwl_c[len(w)] += 1
        for k, v in pwl_c.items():
            feats[f"PWL_{k}"] = float(v)

    if family in ("max_word_len", "combined_all_surface"):
        mwl_c: Counter[int] = Counter()
        for st in sents:
            toks = st.split()
            if toks:
                mwl_c[max(len(w) for w in toks)] += 1
        for k, v in mwl_c.items():
            feats[f"MWL_{k}"] = float(v)

    if family not in CONTENT_FREE_CONTROL_FAMILIES:
        raise ValueError(f"Unknown surface control family {family!r}; expected one of {CONTENT_FREE_CONTROL_FAMILIES}")
    if not feats:
        feats["__empty__"] = 0.0
    return feats


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return None
    r = float(np.corrcoef(a, b)[0, 1])
    return r if math.isfinite(r) else None


def evaluate_content_free_surface_controls(
    study: FactualStudy,
    truth: OracleTruth,
    *,
    families: Sequence[str] = CONTENT_FREE_CONTROL_FAMILIES,
    alpha: float = 5.0,
    concept_labels_ctx: Mapping[str, np.ndarray] | None = None,
    concept_labels_q: Mapping[str, np.ndarray] | None = None,
    include_note_presence_baseline: bool = False,
) -> dict[str, Any]:
    """Evaluate frozen content-free surface controls from ``histories_ctx -> histories_q``.

    Reports BOTH:
    - Oracle-target encoding diagnostics (``prop_r2``, ``cate_r2``, optional ``concept_auroc``)
    - Factual-only arm-difference T-learner control (``factual_cate_r2``, ``factual_cate_pearson``,
      ``factual_ate_pred``) matching Astra Probe 10.

    When ``include_note_presence_baseline=True`` (for partial-note cohorts with informative
    ``has_notes in {0, 1}``), also reports the incremental ``delta_prop_r2`` and ``delta_cate_r2``
    above a single binary ``has_notes`` indicator so pure missing-modality presence is cleanly
    separated from note surface-form leakage!
    """
    if study.histories_ctx is None or study.histories_q is None:
        raise ValueError("Content-free text controls require non-None histories_ctx and histories_q")

    prop_ctx = np.asarray(truth.metadata["true_prop_ctx"], dtype=np.float64)
    cate_ctx = np.asarray(truth.metadata["true_ite_ctx"], dtype=np.float64)
    prop_q = np.asarray(truth.prop_q, dtype=np.float64)
    cate_q = np.asarray(truth.cate_q, dtype=np.float64)
    has_nonnull_cate = float(np.std(cate_q)) > 1e-9 and float(np.std(cate_ctx)) > 1e-9

    # Factual target for Astra Probe 10 arm-wise Ridge difference
    a_ctx = np.asarray(study.A_ctx, dtype=np.int64)
    if study.outcome_type == "rmst" and study.event_time_ctx is not None and study.rmst_horizon is not None:
        y_fact = np.minimum(np.asarray(study.event_time_ctx, dtype=np.float64), float(study.rmst_horizon))
    else:
        y_fact = np.asarray(study.Y_ctx, dtype=np.float64)

    has_notes_ctx = np.array([1.0 if len(h.notes) > 0 else 0.0 for h in study.histories_ctx], dtype=np.float64)
    has_notes_q = np.array([1.0 if len(h.notes) > 0 else 0.0 for h in study.histories_q], dtype=np.float64)
    base_prop_r2: float | None = None
    base_cate_r2: float | None = None
    if include_note_presence_baseline:
        Xb_c = has_notes_ctx[:, None]
        Xb_q = has_notes_q[:, None]
        base_prop_r2 = float(r2_score(prop_q, Ridge(alpha=alpha, solver="lsqr").fit(Xb_c, prop_ctx).predict(Xb_q)))
        if has_nonnull_cate:
            base_cate_r2 = float(r2_score(cate_q, Ridge(alpha=alpha, solver="lsqr").fit(Xb_c, cate_ctx).predict(Xb_q)))

    results: dict[str, Any] = {}
    for fam in families:
        vec = DictVectorizer(sparse=True)
        d_ctx = [extract_surface_control_features(h, fam) for h in study.histories_ctx]
        d_q = [extract_surface_control_features(h, fam) for h in study.histories_q]
        if include_note_presence_baseline:
            for d, m in zip(d_ctx, has_notes_ctx):
                d["__has_notes__"] = float(m)
            for d, m in zip(d_q, has_notes_q):
                d["__has_notes__"] = float(m)
        Xc = vec.fit_transform(d_ctx)
        Xq = vec.transform(d_q)

        p_pred = Ridge(alpha=alpha, solver="lsqr").fit(Xc, prop_ctx).predict(Xq)
        p_r2 = float(r2_score(prop_q, p_pred))

        c_r2: float | None = None
        if has_nonnull_cate:
            t_pred = Ridge(alpha=alpha, solver="lsqr").fit(Xc, cate_ctx).predict(Xq)
            c_r2 = float(r2_score(cate_q, t_pred))

        # Factual arm-wise Ridge difference control (Astra Probe 10)
        m1 = a_ctx == 1
        m0 = a_ctx == 0
        f_cate_r2: float | None = None
        f_cate_r: float | None = None
        f_ate_pred: float | None = None
        if int(np.sum(m1)) >= 10 and int(np.sum(m0)) >= 10:
            y1_hat = Ridge(alpha=alpha, solver="lsqr").fit(Xc[m1], y_fact[m1]).predict(Xq)
            y0_hat = Ridge(alpha=alpha, solver="lsqr").fit(Xc[m0], y_fact[m0]).predict(Xq)
            tau_hat = y1_hat - y0_hat
            f_ate_pred = float(np.mean(tau_hat))
            if has_nonnull_cate:
                f_cate_r2 = float(r2_score(cate_q, tau_hat))
                f_cate_r = _safe_pearson(tau_hat, cate_q)

        # Optional concept-level AUROC readout (Astra Probe 8/9)
        concept_auroc: dict[str, float] = {}
        if concept_labels_ctx is not None and concept_labels_q is not None:
            for cname, yc in concept_labels_ctx.items():
                if cname not in concept_labels_q:
                    continue
                yc_i = np.asarray(yc, dtype=np.int64)
                yq_i = np.asarray(concept_labels_q[cname], dtype=np.int64)
                if len(np.unique(yc_i)) == 2 and len(np.unique(yq_i)) == 2:
                    clf = make_pipeline(
                        StandardScaler(with_mean=False),
                        LogisticRegression(C=1.0, max_iter=1000),
                    ).fit(Xc, yc_i)
                    probs = clf.predict_proba(Xq)[:, 1]
                    concept_auroc[cname] = float(roc_auc_score(yq_i, probs))

        entry: dict[str, Any] = {
            "n_features": int(Xc.shape[1]),
            "prop_r2": p_r2,
            "cate_r2": c_r2,
            "factual_cate_r2": f_cate_r2,
            "factual_cate_pearson": f_cate_r,
            "factual_ate_pred": f_ate_pred,
        }
        if include_note_presence_baseline and base_prop_r2 is not None:
            entry["has_notes_base_prop_r2"] = base_prop_r2
            entry["delta_prop_r2_above_has_notes"] = p_r2 - base_prop_r2
            if c_r2 is not None and base_cate_r2 is not None:
                entry["has_notes_base_cate_r2"] = base_cate_r2
                entry["delta_cate_r2_above_has_notes"] = c_r2 - base_cate_r2
        if concept_auroc:
            entry["concept_auroc"] = concept_auroc
        results[fam] = entry

    return {
        "study_id": study.study_id,
        "alpha": float(alpha),
        "include_note_presence_baseline": bool(include_note_presence_baseline),
        "families": results,
    }
