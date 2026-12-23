"""Tokenizer-level surface-form & within-site held-out template-family controls for swarm_bench_v1.

Companion module to ``content_free_text_controls.py`` (added to address Astra's ``0b017be1``
audit §4 / Check 7 WITHOUT modifying ``content_free_text_controls.py`` or altering ANY of the
five retired locked manifests ``R1 v2``, ``R2 v2``, ``Power v2``, ``R3 v1``, ``R4 v1``).

Why this module exists:
- Even when active and absent clinical phrases share IDENTICAL character-length multisets
  (``sorted_word_lens`` and ``ordered_word_lens`` both collapse to AUROC ~ 0.50), a clinical
  WordPiece/BPE tokenizer splits common vs rare same-length words into different numbers of
  subtoken pieces. Thus ``pieces_per_word`` and ``(word_len, pieces_per_word)`` alone — using
  strictly ``tokenizer.json`` with **zero model weights and zero token IDs** — can still
  fingerprint fixed within-site phrase banks (AUROC 0.898-0.977 on ``r4_01 dev`` familiar
  Site A, collapsing to 0.500 on unseen Site B).

Provides four strictly weight-free, token-ID-free diagnostic families:
1. ``ordered_word_lens``: histogram of ``tuple(len(w) for w in s.split())`` per digit-free sentence.
2. ``total_subtokens``: histogram of total subtoken count per digit-free sentence.
3. ``subtoken_pieces_per_word``: histogram of ``tuple(n_pieces(w) for w in s.split())`` per sentence.
4. ``word_len_and_subtoken_pieces``: histogram of ``tuple((len(w), n_pieces(w)) for w in s.split())``
   per sentence (Astra ``0b017be1`` Check 7 ``len_split``).

And three clean evaluators:
- ``evaluate_tokenizer_surface_controls``: across-site (``ctx -> q``) AND 5-fold within-ctx OOF
  (``ctx -> ctx``) oracle-target ``prop_r2``, ``cate_r2``, and ``concept_auroc``.
- ``evaluate_cross_draw_familiar_vs_unseen_tokenizer_probe``: trains on draw A ``ctx``, evaluates
  on fresh draw B familiar ``ctx`` vs unseen ``q`` (exact Astra Check 7 protocol).
- ``evaluate_heldout_template_family_tokenizer_probe``: evaluates GroupKFold held-out template
  families *within* a single site vs standard random-split CV (Astra §4).
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oci.swarm_pipeline.schema import FactualStudy, PatientHistory
from .content_free_text_controls import _digit_free_sentences
from .schema import OracleTruth

TOKENIZER_SURFACE_CONTROL_FAMILIES: tuple[str, ...] = (
    "ordered_word_lens",
    "total_subtokens",
    "subtoken_pieces_per_word",
    "word_len_and_subtoken_pieces",
)


def resolve_tokenizer_piece_counter(
    tokenizer_path: str | Path | None = None,
    *,
    piece_counter: Callable[[str], int] | None = None,
) -> tuple[Callable[[str], int], dict[str, Any]]:
    """Return a cached word -> subtoken-piece-count function (ZERO weights, ZERO token IDs)."""
    if piece_counter is not None:
        return piece_counter, {
            "tokenizer_source": "custom_callable",
            "tokenizer_sha256": None,
            "uses_model_weights": False,
            "uses_token_ids": False,
        }

    from tokenizers import Tokenizer

    if tokenizer_path is None:
        from oci.swarm_pipeline.neural_text import DEFAULT_CLINICAL_ENCODER_PATH

        tok_file = Path(DEFAULT_CLINICAL_ENCODER_PATH) / "tokenizer.json"
    else:
        p = Path(tokenizer_path)
        tok_file = p / "tokenizer.json" if p.is_dir() else p

    if not tok_file.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_file}")

    raw_bytes = tok_file.read_bytes()
    tok_sha = hashlib.sha256(raw_bytes).hexdigest()
    tok = Tokenizer.from_file(str(tok_file))

    @lru_cache(maxsize=None)
    def _count_pieces(word: str) -> int:
        return int(len(tok.encode(word, add_special_tokens=False).ids))

    return _count_pieces, {
        "tokenizer_source": str(tok_file),
        "tokenizer_sha256": tok_sha,
        "uses_model_weights": False,
        "uses_token_ids": False,
    }


def _sentence_tokenizer_pattern(
    sentence: str,
    family: str,
    piece_counter: Callable[[str], int],
) -> str:
    words = sentence.split()
    if not words:
        return "__empty__"
    lens = tuple(len(w) for w in words)
    if family == "ordered_word_lens":
        return f"OWL_{lens}"
    pieces = tuple(int(piece_counter(w)) for w in words)
    if family == "total_subtokens":
        return f"NTK_{sum(pieces)}"
    if family == "subtoken_pieces_per_word":
        return f"SPW_{pieces}"
    if family == "word_len_and_subtoken_pieces":
        return f"WLS_{tuple(zip(lens, pieces))}"
    raise ValueError(
        f"Unknown tokenizer surface family {family!r}; expected one of {TOKENIZER_SURFACE_CONTROL_FAMILIES}"
    )


def extract_tokenizer_surface_features(
    history: PatientHistory,
    family: str,
    piece_counter: Callable[[str], int],
) -> dict[str, float]:
    """Extract strictly weight-free, token-ID-free tokenizer surface features for one patient."""
    if family not in TOKENIZER_SURFACE_CONTROL_FAMILIES:
        raise ValueError(
            f"Unknown tokenizer surface family {family!r}; expected one of {TOKENIZER_SURFACE_CONTROL_FAMILIES}"
        )
    sents = _digit_free_sentences(history)
    counts: Counter[str] = Counter()
    for st in sents:
        pat = _sentence_tokenizer_pattern(st, family, piece_counter)
        counts[pat] += 1
    if not counts:
        return {"__empty__": 0.0}
    return {k: float(v) for k, v in counts.items()}


def _fit_binary_probe(X_tr: Any, y_tr: np.ndarray, *, standardize: bool = False) -> Any:
    if standardize:
        clf = make_pipeline(
            StandardScaler(with_mean=False),
            LogisticRegression(C=1.0, max_iter=2000),
        )
    else:
        clf = LogisticRegression(C=1.0, max_iter=2000)
    return clf.fit(X_tr, y_tr)


def _evaluate_within_ctx_oof_tokenizer(
    d_ctx: list[dict[str, float]],
    prop_ctx: np.ndarray,
    cate_ctx: np.ndarray,
    *,
    has_nonnull_cate: bool,
    alpha: float,
    n_cv_splits: int,
    concept_labels_ctx: Mapping[str, np.ndarray] | None,
    has_notes_ctx: np.ndarray,
    include_note_presence_baseline: bool,
    standardize_probes: bool,
) -> dict[str, Any]:
    n_ctx = len(d_ctx)
    k = min(int(n_cv_splits), max(2, n_ctx // 10))
    kf = KFold(n_splits=k, shuffle=True, random_state=0)
    p_oof = np.zeros(n_ctx, dtype=np.float64)
    t_oof = np.zeros(n_ctx, dtype=np.float64)
    p_base_oof = np.zeros(n_ctx, dtype=np.float64)
    t_base_oof = np.zeros(n_ctx, dtype=np.float64)
    Xb_all = has_notes_ctx[:, None]

    for tr_i, va_i in kf.split(np.arange(n_ctx)):
        vec_f = DictVectorizer(sparse=True)
        Xtr = vec_f.fit_transform([d_ctx[i] for i in tr_i])
        Xva = vec_f.transform([d_ctx[i] for i in va_i])
        p_oof[va_i] = Ridge(alpha=alpha, solver="lsqr").fit(Xtr, prop_ctx[tr_i]).predict(Xva)
        if has_nonnull_cate:
            t_oof[va_i] = Ridge(alpha=alpha, solver="lsqr").fit(Xtr, cate_ctx[tr_i]).predict(Xva)
        if include_note_presence_baseline:
            p_base_oof[va_i] = Ridge(alpha=alpha, solver="lsqr").fit(Xb_all[tr_i], prop_ctx[tr_i]).predict(Xb_all[va_i])
            if has_nonnull_cate:
                t_base_oof[va_i] = Ridge(alpha=alpha, solver="lsqr").fit(Xb_all[tr_i], cate_ctx[tr_i]).predict(Xb_all[va_i])

    out: dict[str, Any] = {
        "within_ctx_prop_r2": float(r2_score(prop_ctx, p_oof)),
        "within_ctx_cate_r2": float(r2_score(cate_ctx, t_oof)) if has_nonnull_cate else None,
    }
    if include_note_presence_baseline:
        bp = float(r2_score(prop_ctx, p_base_oof))
        out["within_ctx_has_notes_base_prop_r2"] = bp
        out["within_ctx_delta_prop_r2_above_has_notes"] = float(out["within_ctx_prop_r2"] - bp)
        if has_nonnull_cate and out["within_ctx_cate_r2"] is not None:
            bc = float(r2_score(cate_ctx, t_base_oof))
            out["within_ctx_has_notes_base_cate_r2"] = bc
            out["within_ctx_delta_cate_r2_above_has_notes"] = float(out["within_ctx_cate_r2"] - bc)

    if concept_labels_ctx is not None:
        within_auc: dict[str, float] = {}
        for cname, yc in concept_labels_ctx.items():
            yc_i = np.asarray(yc, dtype=np.int64)
            uniq, cnts = np.unique(yc_i, return_counts=True)
            if len(uniq) == 2 and int(np.min(cnts)) >= k:
                skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
                pr_oof = np.zeros(n_ctx, dtype=np.float64)
                for tr_i, va_i in skf.split(np.arange(n_ctx), yc_i):
                    vec_f = DictVectorizer(sparse=True)
                    Xtr = vec_f.fit_transform([d_ctx[i] for i in tr_i])
                    Xva = vec_f.transform([d_ctx[i] for i in va_i])
                    clf = _fit_binary_probe(Xtr, yc_i[tr_i], standardize=standardize_probes)
                    pr_oof[va_i] = clf.predict_proba(Xva)[:, 1]
                within_auc[cname] = float(roc_auc_score(yc_i, pr_oof))
        if within_auc:
            out["within_ctx_concept_auroc"] = within_auc
    return out


def evaluate_tokenizer_surface_controls(
    study: FactualStudy,
    truth: OracleTruth,
    *,
    families: Sequence[str] = TOKENIZER_SURFACE_CONTROL_FAMILIES,
    alpha: float = 5.0,
    concept_labels_ctx: Mapping[str, np.ndarray] | None = None,
    concept_labels_q: Mapping[str, np.ndarray] | None = None,
    include_note_presence_baseline: bool = False,
    include_within_ctx_oof: bool = True,
    n_cv_splits: int = 5,
    standardize_probes: bool = False,
    tokenizer_path: str | Path | None = None,
    piece_counter: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Evaluate weight-free, token-ID-free tokenizer surface controls across-site & within-ctx OOF."""
    if study.histories_ctx is None or study.histories_q is None:
        raise ValueError("Tokenizer surface controls require non-None histories_ctx and histories_q")

    counter_fn, tok_meta = resolve_tokenizer_piece_counter(tokenizer_path, piece_counter=piece_counter)

    prop_ctx = np.asarray(truth.metadata["true_prop_ctx"], dtype=np.float64)
    cate_ctx = np.asarray(truth.metadata["true_ite_ctx"], dtype=np.float64)
    prop_q = np.asarray(truth.prop_q, dtype=np.float64)
    cate_q = np.asarray(truth.cate_q, dtype=np.float64)
    has_nonnull_cate = float(np.std(cate_q)) > 1e-9 and float(np.std(cate_ctx)) > 1e-9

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
        d_ctx = [extract_tokenizer_surface_features(h, fam, counter_fn) for h in study.histories_ctx]
        d_q = [extract_tokenizer_surface_features(h, fam, counter_fn) for h in study.histories_q]
        if include_note_presence_baseline:
            for d, m in zip(d_ctx, has_notes_ctx):
                d["__has_notes__"] = float(m)
            for d, m in zip(d_q, has_notes_q):
                d["__has_notes__"] = float(m)

        vec = DictVectorizer(sparse=True)
        Xc = vec.fit_transform(d_ctx)
        Xq = vec.transform(d_q)

        p_r2 = float(r2_score(prop_q, Ridge(alpha=alpha, solver="lsqr").fit(Xc, prop_ctx).predict(Xq)))
        c_r2: float | None = None
        if has_nonnull_cate:
            c_r2 = float(r2_score(cate_q, Ridge(alpha=alpha, solver="lsqr").fit(Xc, cate_ctx).predict(Xq)))

        concept_auroc: dict[str, float] = {}
        if concept_labels_ctx is not None and concept_labels_q is not None:
            for cname, yc in concept_labels_ctx.items():
                if cname not in concept_labels_q:
                    continue
                yc_i = np.asarray(yc, dtype=np.int64)
                yq_i = np.asarray(concept_labels_q[cname], dtype=np.int64)
                if len(np.unique(yc_i)) == 2 and len(np.unique(yq_i)) == 2:
                    clf = _fit_binary_probe(Xc, yc_i, standardize=standardize_probes)
                    concept_auroc[cname] = float(roc_auc_score(yq_i, clf.predict_proba(Xq)[:, 1]))

        entry: dict[str, Any] = {
            "n_features": int(Xc.shape[1]),
            "prop_r2": p_r2,
            "cate_r2": c_r2,
        }
        if include_note_presence_baseline and base_prop_r2 is not None:
            entry["has_notes_base_prop_r2"] = base_prop_r2
            entry["delta_prop_r2_above_has_notes"] = float(p_r2 - base_prop_r2)
            if c_r2 is not None and base_cate_r2 is not None:
                entry["has_notes_base_cate_r2"] = base_cate_r2
                entry["delta_cate_r2_above_has_notes"] = float(c_r2 - base_cate_r2)
        if concept_auroc:
            entry["concept_auroc"] = concept_auroc

        if include_within_ctx_oof:
            entry.update(
                _evaluate_within_ctx_oof_tokenizer(
                    d_ctx,
                    prop_ctx,
                    cate_ctx,
                    has_nonnull_cate=has_nonnull_cate,
                    alpha=alpha,
                    n_cv_splits=n_cv_splits,
                    concept_labels_ctx=concept_labels_ctx,
                    has_notes_ctx=has_notes_ctx,
                    include_note_presence_baseline=include_note_presence_baseline,
                    standardize_probes=standardize_probes,
                )
            )
        results[fam] = entry

    return {
        "study_id": study.study_id,
        "outcome_type": study.outcome_type,
        "alpha": float(alpha),
        "include_note_presence_baseline": bool(include_note_presence_baseline),
        "include_within_ctx_oof": bool(include_within_ctx_oof),
        "tokenizer_provenance": tok_meta,
        "families": results,
    }


def evaluate_cross_draw_familiar_vs_unseen_tokenizer_probe(
    study_train: FactualStudy,
    truth_train: OracleTruth,
    study_eval: FactualStudy,
    truth_eval: OracleTruth,
    *,
    concept_names: Sequence[str],
    families: Sequence[str] = TOKENIZER_SURFACE_CONTROL_FAMILIES,
    alpha: float = 5.0,
    standardize_probes: bool = False,
    tokenizer_path: str | Path | None = None,
    piece_counter: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Exact Astra ``0b017be1`` Check 7 probe: train on draw A ``ctx``, test on draw B familiar ``ctx`` vs unseen ``q``."""
    if (
        study_train.histories_ctx is None
        or study_eval.histories_ctx is None
        or study_eval.histories_q is None
    ):
        raise ValueError("Cross-draw tokenizer probe requires non-None histories on train ctx and eval ctx/q")

    counter_fn, tok_meta = resolve_tokenizer_piece_counter(tokenizer_path, piece_counter=piece_counter)
    prop_tr = np.asarray(truth_train.metadata["true_prop_ctx"], dtype=np.float64)
    prop_fam = np.asarray(truth_eval.metadata["true_prop_ctx"], dtype=np.float64)
    prop_uns = np.asarray(truth_eval.prop_q, dtype=np.float64)

    families_out: dict[str, Any] = {}
    for fam in families:
        vec = DictVectorizer(sparse=True)
        X_tr = vec.fit_transform(
            [extract_tokenizer_surface_features(h, fam, counter_fn) for h in study_train.histories_ctx]
        )
        X_fam = vec.transform(
            [extract_tokenizer_surface_features(h, fam, counter_fn) for h in study_eval.histories_ctx]
        )
        X_uns = vec.transform(
            [extract_tokenizer_surface_features(h, fam, counter_fn) for h in study_eval.histories_q]
        )

        ridge_p = Ridge(alpha=alpha, solver="lsqr").fit(X_tr, prop_tr)
        p_r2_fam = float(r2_score(prop_fam, ridge_p.predict(X_fam)))
        p_r2_uns = float(r2_score(prop_uns, ridge_p.predict(X_uns)))

        concepts_out: dict[str, dict[str, float]] = {}
        for cname in concept_names:
            y_tr = np.asarray(truth_train.metadata[f"{cname}_ctx"], dtype=np.int64)
            y_fam = np.asarray(truth_eval.metadata[f"{cname}_ctx"], dtype=np.int64)
            y_uns = np.asarray(truth_eval.metadata[f"{cname}_q"], dtype=np.int64)
            clf = _fit_binary_probe(X_tr, y_tr, standardize=standardize_probes)
            auc_fam = float(roc_auc_score(y_fam, clf.predict_proba(X_fam)[:, 1]))
            auc_uns = float(roc_auc_score(y_uns, clf.predict_proba(X_uns)[:, 1]))
            concepts_out[cname] = {
                "familiar_auroc": auc_fam,
                "unseen_auroc": auc_uns,
                "delta_familiar_minus_unseen": float(auc_fam - auc_uns),
            }

        families_out[fam] = {
            "n_features": int(X_tr.shape[1]),
            "prop_r2_familiar": p_r2_fam,
            "prop_r2_unseen": p_r2_uns,
            "concepts": concepts_out,
        }

    return {
        "train_study_id": study_train.study_id,
        "eval_study_id": study_eval.study_id,
        "tokenizer_provenance": tok_meta,
        "families": families_out,
    }


def evaluate_heldout_template_family_tokenizer_probe(
    sentences: Sequence[str],
    labels: Sequence[int] | np.ndarray,
    template_group_ids: Sequence[Any] | np.ndarray,
    *,
    families: Sequence[str] = TOKENIZER_SURFACE_CONTROL_FAMILIES,
    n_splits: int | None = None,
    standardize_probes: bool = False,
    tokenizer_path: str | Path | None = None,
    piece_counter: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Within-site held-out template-family control (Astra ``0b017be1`` §4).

    Compares **StratifiedKFold** (shared template families across train/val within a site)
    against **GroupKFold** holding out entire template families (``template_group_ids``)
    *within* the same site. Exposes whether a tokenizer-surface shortcut comes purely from
    memorizing fixed phrase slots within a site vs systematic cross-template polarity bias.
    """
    y = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(template_group_ids)
    n = len(sentences)
    if len(y) != n or len(groups) != n:
        raise ValueError(
            f"Length mismatch: sentences={n}, labels={len(y)}, template_group_ids={len(groups)}"
        )
    uniq_groups = np.unique(groups)
    if len(uniq_groups) < 2:
        raise ValueError("Held-out template-family probe requires at least 2 distinct template_group_ids")
    k_grp = len(uniq_groups) if n_splits is None else min(int(n_splits), len(uniq_groups))
    uniq_y, cnt_y = np.unique(y, return_counts=True)
    if len(uniq_y) != 2:
        raise ValueError("Held-out template-family probe requires binary labels with both classes present")
    k_rand = min(k_grp, int(np.min(cnt_y)))
    if k_rand < 2:
        raise ValueError("Insufficient minority-class examples for StratifiedKFold comparison")

    counter_fn, tok_meta = resolve_tokenizer_piece_counter(tokenizer_path, piece_counter=piece_counter)
    gkf = GroupKFold(n_splits=k_grp)
    skf = StratifiedKFold(n_splits=k_rand, shuffle=True, random_state=0)

    out_fams: dict[str, Any] = {}
    for fam in families:
        feats = [{_sentence_tokenizer_pattern(s, fam, counter_fn): 1.0} for s in sentences]

        # 1. Shared-template within-site StratifiedKFold OOF
        p_shared = np.zeros(n, dtype=np.float64)
        for tr_i, va_i in skf.split(np.arange(n), y):
            vec = DictVectorizer(sparse=True)
            Xtr = vec.fit_transform([feats[i] for i in tr_i])
            Xva = vec.transform([feats[i] for i in va_i])
            clf = _fit_binary_probe(Xtr, y[tr_i], standardize=standardize_probes)
            p_shared[va_i] = clf.predict_proba(Xva)[:, 1]
        auc_shared = float(roc_auc_score(y, p_shared))

        # 2. Held-out template-family GroupKFold OOF (strictly zero template-family overlap!)
        p_held = np.zeros(n, dtype=np.float64)
        valid_mask = np.zeros(n, dtype=bool)
        for tr_i, va_i in gkf.split(np.arange(n), y, groups):
            if len(np.unique(y[tr_i])) < 2:
                continue
            vec = DictVectorizer(sparse=True)
            Xtr = vec.fit_transform([feats[i] for i in tr_i])
            Xva = vec.transform([feats[i] for i in va_i])
            clf = _fit_binary_probe(Xtr, y[tr_i], standardize=standardize_probes)
            p_held[va_i] = clf.predict_proba(Xva)[:, 1]
            valid_mask[va_i] = True
        auc_held = (
            float(roc_auc_score(y[valid_mask], p_held[valid_mask]))
            if np.any(valid_mask) and len(np.unique(y[valid_mask])) == 2
            else None
        )
        out_fams[fam] = {
            "shared_template_within_site_auroc": auc_shared,
            "heldout_template_family_within_site_auroc": auc_held,
            "memorization_gap": float(auc_shared - auc_held) if auc_held is not None else None,
        }

    return {
        "n_sentences": int(n),
        "n_template_groups": int(len(uniq_groups)),
        "n_group_splits": int(k_grp),
        "tokenizer_provenance": tok_meta,
        "families": out_fams,
    }
