"""Frozen content-free surface-form text control baselines for swarm_bench_v1.

Implements the exact suite of content-free (wordless) surface-form controls from
Astra's ``8cbc0ed6`` & ``4915faa0`` audits:
1. ``sentence_len``: digit-free sentence length, word count, punctuation/case
   counts, exact-sentence multiplicity histogram, plus ``n_uniq`` and ``n_tot``.
2. ``sorted_word_lens``: histogram of ``tuple(sorted(map(len, s.split())))`` per
   digit-free sentence (Astra Probes 8 & 10).
3. ``pooled_word_lens``: pooled histogram of individual whitespace-delimited
   word lengths across all digit-free sentences (Astra §5.2).
4. ``max_word_len``: histogram of maximum word length per digit-free sentence
   (Astra §5.2).
5. ``combined_all_surface``: union of all four content-free feature families.

Key statistical & audit safeguards (``F49-4``, Astra ``4915faa0`` §3.1–§3.3):
- Reports BOTH **across-site** (``histories_ctx -> histories_q``) AND **within-context
  out-of-fold** (5-fold CV ``histories_ctx -> histories_ctx``) surface predictability so
  within-site template memorization is never masked by zero cross-site transfer.
- For censored RMST studies (any pre-horizon right censoring ``(ev_i == 0) & (ev_t < H)``),
  **suppresses** naive observed-time ``factual_ate_pred`` / ``factual_cate_r2`` /
  ``factual_cate_pearson`` (sets them to ``None`` with
  ``factual_control_status="suppressed_censored_rmst"``) so follow-up truncation
  ``min(T, C, H)`` is NEVER misreported as an RMST contrast. Provides an explicitly labeled
  cross-fitted arm-marginal Kaplan-Meier IPCW baseline (``ipcw_arm_km_factual_*``) plus an
  explicitly opt-in ``oracle_g_ipcw_diagnostic`` ONLY when ``oracle_g_obs_ctx`` is passed.
- Provides a strictly ``dev``-only paired same-patient (Site A familiar vs Site B unseen)
  wording diagnostic helper for Round 3 studies (Astra §3.1–§3.2) without modifying any
  locked generator.
"""
from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Mapping, Sequence
from unittest.mock import patch

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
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
        raise ValueError(
            f"Unknown surface control family {family!r}; expected one of {CONTENT_FREE_CONTROL_FAMILIES}"
        )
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


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return None
    rho = float(spearmanr(a, b).statistic)
    return rho if math.isfinite(rho) else None


def _km_censor_survival_left(
    t_tr: np.ndarray,
    ev_tr: np.ndarray,
    t_eval: np.ndarray,
    horizon: float,
) -> np.ndarray:
    """Kaplan-Meier censoring survival ``G_hat(t_eval^-)`` under event-before-censoring tie order."""
    t_obs = np.minimum(np.asarray(t_tr, dtype=np.float64), float(horizon))
    ev_i = np.asarray(ev_tr, dtype=np.int64)
    c_ev = (ev_i == 0) & (t_obs < float(horizon) - 1e-12)
    c_times = np.unique(t_obs[c_ev])
    if len(c_times) == 0:
        return np.ones(len(t_eval), dtype=np.float64)

    surv = 1.0
    g_after = np.ones(len(c_times), dtype=np.float64)
    for idx, c in enumerate(c_times):
        # Event-before-censoring tie order: deaths at time c exit risk set prior to censoring at c.
        n_risk = int(np.sum((t_obs > c) | ((t_obs == c) & c_ev)))
        n_cens = int(np.sum((t_obs == c) & c_ev))
        if n_risk > 0:
            surv *= max(0.0, 1.0 - float(n_cens) / float(n_risk))
        g_after[idx] = surv

    # Left-limit G(t^-) uses strictly prior censoring jump times c < t.
    pos = np.searchsorted(c_times, np.asarray(t_eval, dtype=np.float64), side="left") - 1
    out = np.ones(len(t_eval), dtype=np.float64)
    valid = pos >= 0
    out[valid] = g_after[pos[valid]]
    return out


def _cross_fitted_arm_km_g_oof(
    a_ctx: np.ndarray,
    ev_t: np.ndarray,
    ev_i: np.ndarray,
    horizon: float,
    *,
    n_splits: int = 5,
) -> np.ndarray:
    """Arm-wise cross-fitted Kaplan-Meier censoring survival ``G_hat_a^{OOF}(min(T_i, H)^-)``."""
    t_eval = np.minimum(ev_t, float(horizon))
    complete = ((ev_i == 1) | (ev_t >= float(horizon) - 1e-12)).astype(np.int64)
    g_oof = np.ones(len(a_ctx), dtype=np.float64)
    for arm in (0, 1):
        idx_a = np.where(a_ctx == arm)[0]
        if len(idx_a) < 4:
            continue
        k = min(int(n_splits), len(idx_a))
        comp_a = complete[idx_a]
        counts = np.bincount(comp_a, minlength=2)
        if counts[0] >= k and counts[1] >= k:
            splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
            split_iter = splitter.split(idx_a, comp_a)
        else:
            splitter = KFold(n_splits=k, shuffle=True, random_state=0)
            split_iter = splitter.split(idx_a)
        for tr_loc, va_loc in split_iter:
            tr_idx = idx_a[tr_loc]
            va_idx = idx_a[va_loc]
            g_oof[va_idx] = _km_censor_survival_left(
                ev_t[tr_idx], ev_i[tr_idx], t_eval[va_idx], horizon
            )
    return g_oof


def _fit_ipcw_weighted_arm_ridge(
    Xc: Any,
    Xq: Any,
    a_ctx: np.ndarray,
    y_trunc: np.ndarray,
    complete_mask: np.ndarray,
    g_vals: np.ndarray,
    *,
    alpha: float,
    g_floor: float,
    has_nonnull_cate: bool,
    cate_q: np.ndarray,
) -> dict[str, Any]:
    """Fit arm-wise IPCW-weighted Ridge on complete cases and predict query contrasts."""
    g_clipped = np.clip(np.asarray(g_vals, dtype=np.float64), float(g_floor), 1.0)
    w_all = 1.0 / g_clipped
    m1 = (a_ctx == 1) & complete_mask
    m0 = (a_ctx == 0) & complete_mask
    ate_pred: float | None = None
    cate_r2: float | None = None
    cate_r: float | None = None
    if int(np.sum(m1)) >= 10 and int(np.sum(m0)) >= 10:
        y1_hat = Ridge(alpha=alpha, solver="lsqr").fit(Xc[m1], y_trunc[m1], sample_weight=w_all[m1]).predict(Xq)
        y0_hat = Ridge(alpha=alpha, solver="lsqr").fit(Xc[m0], y_trunc[m0], sample_weight=w_all[m0]).predict(Xq)
        tau_hat = y1_hat - y0_hat
        ate_pred = float(np.mean(tau_hat))
        if has_nonnull_cate:
            cate_r2 = float(r2_score(cate_q, tau_hat))
            cate_r = _safe_pearson(tau_hat, cate_q)
    return {
        "ate_pred": ate_pred,
        "cate_r2": cate_r2,
        "cate_pearson": cate_r,
        "g_floor": float(g_floor),
        "min_g_complete": float(np.min(g_vals[complete_mask])) if np.any(complete_mask) else None,
        "n_complete_arm0": int(np.sum(m0)),
        "n_complete_arm1": int(np.sum(m1)),
    }


def _evaluate_within_ctx_oof(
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
) -> dict[str, Any]:
    """5-fold out-of-fold within-context (``ctx -> ctx``) surface predictability (zero vocab leakage)."""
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
                    clf = make_pipeline(
                        StandardScaler(with_mean=False),
                        LogisticRegression(C=1.0, max_iter=1000),
                    ).fit(Xtr, yc_i[tr_i])
                    pr_oof[va_i] = clf.predict_proba(Xva)[:, 1]
                within_auc[cname] = float(roc_auc_score(yc_i, pr_oof))
        if within_auc:
            out["within_ctx_concept_auroc"] = within_auc
    return out


def evaluate_content_free_surface_controls(
    study: FactualStudy,
    truth: OracleTruth,
    *,
    families: Sequence[str] = CONTENT_FREE_CONTROL_FAMILIES,
    alpha: float = 5.0,
    concept_labels_ctx: Mapping[str, np.ndarray] | None = None,
    concept_labels_q: Mapping[str, np.ndarray] | None = None,
    include_note_presence_baseline: bool = False,
    include_within_ctx_oof: bool = True,
    n_cv_splits: int = 5,
    ipcw_g_floor: float = 0.05,
    oracle_g_obs_ctx: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate frozen content-free surface controls across-site (``ctx -> q``) & within-site (``ctx -> ctx`` OOF).

    Reports:
    - Across-site oracle-target encoding diagnostics (``prop_r2``, ``cate_r2``, ``concept_auroc``).
    - Within-context 5-fold OOF encoding diagnostics (``within_ctx_prop_r2``, ``within_ctx_cate_r2``,
      ``within_ctx_concept_auroc``) when ``include_within_ctx_oof=True`` (Astra §3.1).
    - Factual-only arm-difference Ridge control (``factual_ate_pred``, ``factual_cate_r2``,
      ``factual_cate_pearson``) for non-survival and uncensored RMST studies.
    - For censored RMST studies (any pre-horizon censoring ``(ev_i == 0) & (ev_t < H)``),
      **suppresses** naive observed-time ``factual_*`` fields (sets them to ``None``,
      ``factual_control_status="suppressed_censored_rmst"``) and provides an explicitly labeled
      cross-fitted arm-marginal Kaplan-Meier IPCW control (``ipcw_arm_km_factual_*``).
    - An explicitly opt-in ``oracle_g_ipcw_diagnostic`` ONLY when ``oracle_g_obs_ctx`` is passed.
    """
    if study.histories_ctx is None or study.histories_q is None:
        raise ValueError("Content-free text controls require non-None histories_ctx and histories_q")

    prop_ctx = np.asarray(truth.metadata["true_prop_ctx"], dtype=np.float64)
    cate_ctx = np.asarray(truth.metadata["true_ite_ctx"], dtype=np.float64)
    prop_q = np.asarray(truth.prop_q, dtype=np.float64)
    cate_q = np.asarray(truth.cate_q, dtype=np.float64)
    has_nonnull_cate = float(np.std(cate_q)) > 1e-9 and float(np.std(cate_ctx)) > 1e-9

    a_ctx = np.asarray(study.A_ctx, dtype=np.int64)
    is_rmst = study.outcome_type == "rmst"
    censor_rate_ctx: float = 0.0
    is_censored_rmst = False
    y_fact: np.ndarray
    complete_mask: np.ndarray | None = None
    g_km_oof: np.ndarray | None = None
    oracle_g_arr: np.ndarray | None = None

    if is_rmst:
        if study.event_time_ctx is None or study.event_indicator_ctx is None or study.rmst_horizon is None:
            raise ValueError("RMST surface controls require event_time_ctx, event_indicator_ctx, and rmst_horizon")
        ev_t = np.asarray(study.event_time_ctx, dtype=np.float64)
        ev_i = np.asarray(study.event_indicator_ctx, dtype=np.int64)
        H = float(study.rmst_horizon)
        cens_pre_h = (ev_i == 0) & (ev_t < H - 1e-12)
        censor_rate_ctx = float(np.mean(cens_pre_h))
        is_censored_rmst = bool(np.any(cens_pre_h))
        y_fact = np.minimum(ev_t, H)
        complete_mask = (ev_i == 1) | (ev_t >= H - 1e-12)
        if is_censored_rmst:
            factual_control_status = "suppressed_censored_rmst"
            g_km_oof = _cross_fitted_arm_km_g_oof(a_ctx, ev_t, ev_i, H, n_splits=n_cv_splits)
        else:
            factual_control_status = "uncensored_rmst_exact"
        if oracle_g_obs_ctx is not None:
            oracle_g_arr = np.asarray(oracle_g_obs_ctx, dtype=np.float64)
            if oracle_g_arr.shape != (len(a_ctx),):
                raise ValueError(
                    f"oracle_g_obs_ctx shape {oracle_g_arr.shape} does not match n_ctx={len(a_ctx)}"
                )
    else:
        factual_control_status = "factual_arm_ridge"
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

        # Factual arm-wise Ridge difference control — SUPPRESSED on censored RMST (Astra §3.3 / F49-4)!
        f_cate_r2: float | None = None
        f_cate_r: float | None = None
        f_ate_pred: float | None = None
        ipcw_km_block: dict[str, Any] | None = None
        oracle_g_block: dict[str, Any] | None = None

        if not is_censored_rmst:
            m1 = a_ctx == 1
            m0 = a_ctx == 0
            if int(np.sum(m1)) >= 10 and int(np.sum(m0)) >= 10:
                y1_hat = Ridge(alpha=alpha, solver="lsqr").fit(Xc[m1], y_fact[m1]).predict(Xq)
                y0_hat = Ridge(alpha=alpha, solver="lsqr").fit(Xc[m0], y_fact[m0]).predict(Xq)
                tau_hat = y1_hat - y0_hat
                f_ate_pred = float(np.mean(tau_hat))
                if has_nonnull_cate:
                    f_cate_r2 = float(r2_score(cate_q, tau_hat))
                    f_cate_r = _safe_pearson(tau_hat, cate_q)
        else:
            assert complete_mask is not None and g_km_oof is not None
            ipcw_km_block = _fit_ipcw_weighted_arm_ridge(
                Xc,
                Xq,
                a_ctx,
                y_fact,
                complete_mask,
                g_km_oof,
                alpha=alpha,
                g_floor=ipcw_g_floor,
                has_nonnull_cate=has_nonnull_cate,
                cate_q=cate_q,
            )

        if is_rmst and oracle_g_arr is not None:
            assert complete_mask is not None
            oracle_g_block = _fit_ipcw_weighted_arm_ridge(
                Xc,
                Xq,
                a_ctx,
                y_fact,
                complete_mask,
                oracle_g_arr,
                alpha=alpha,
                g_floor=ipcw_g_floor,
                has_nonnull_cate=has_nonnull_cate,
                cate_q=cate_q,
            )

        # Across-site concept-level AUROC readout (Astra Probe 8/9)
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
            "factual_control_status": factual_control_status,
            "factual_cate_r2": f_cate_r2,
            "factual_cate_pearson": f_cate_r,
            "factual_ate_pred": f_ate_pred,
        }
        if ipcw_km_block is not None:
            entry["ipcw_arm_km_assumption"] = "arm_marginal_km_ipcw_oof"
            entry["ipcw_arm_km_factual_ate_pred"] = ipcw_km_block["ate_pred"]
            entry["ipcw_arm_km_factual_cate_r2"] = ipcw_km_block["cate_r2"]
            entry["ipcw_arm_km_factual_cate_pearson"] = ipcw_km_block["cate_pearson"]
            entry["ipcw_arm_km_min_g_complete"] = ipcw_km_block["min_g_complete"]
            entry["ipcw_arm_km_g_floor"] = ipcw_km_block["g_floor"]
        if oracle_g_block is not None:
            entry["oracle_g_ipcw_diagnostic"] = {
                "note": "oracle_censoring_survival_diagnostic_only_not_factual_control",
                "factual_ate_pred": oracle_g_block["ate_pred"],
                "factual_cate_r2": oracle_g_block["cate_r2"],
                "factual_cate_pearson": oracle_g_block["cate_pearson"],
                "min_g_complete": oracle_g_block["min_g_complete"],
                "g_floor": oracle_g_block["g_floor"],
            }
        if include_note_presence_baseline and base_prop_r2 is not None:
            entry["has_notes_base_prop_r2"] = base_prop_r2
            entry["delta_prop_r2_above_has_notes"] = p_r2 - base_prop_r2
            if c_r2 is not None and base_cate_r2 is not None:
                entry["has_notes_base_cate_r2"] = base_cate_r2
                entry["delta_cate_r2_above_has_notes"] = c_r2 - base_cate_r2
        if concept_auroc:
            entry["concept_auroc"] = concept_auroc

        if include_within_ctx_oof:
            entry.update(
                _evaluate_within_ctx_oof(
                    d_ctx,
                    prop_ctx,
                    cate_ctx,
                    has_nonnull_cate=has_nonnull_cate,
                    alpha=alpha,
                    n_cv_splits=n_cv_splits,
                    concept_labels_ctx=concept_labels_ctx,
                    has_notes_ctx=has_notes_ctx,
                    include_note_presence_baseline=include_note_presence_baseline,
                )
            )

        results[fam] = entry

    return {
        "study_id": study.study_id,
        "outcome_type": study.outcome_type,
        "alpha": float(alpha),
        "factual_control_status": factual_control_status,
        "censor_rate_ctx": float(censor_rate_ctx),
        "include_note_presence_baseline": bool(include_note_presence_baseline),
        "include_within_ctx_oof": bool(include_within_ctx_oof),
        "families": results,
    }


def build_r3_dev_paired_wording_studies(
    law_id: str,
    draw_idx: int = 0,
    *,
    n_q: int | None = None,
    swap_arms: bool = False,
) -> dict[str, Any]:
    """Build paired same-patient ``R3 dev`` studies under familiar (Site A) vs unseen (Site B) query wording.

    Strictly restricted to ``split="dev"`` (never touches ``sealed_eval``) and leaves the locked
    Round 3 generator file 100% unmodified. Guarantees bit-exact identical context cohort,
    manual covariates, and exact query potential outcomes between the two renderings so
    estimators can isolate wording-shift mean offsets and rank shifts (Astra §3.1–§3.2).
    """
    from . import adversarial_healthcare_unseen_text_dgps as r3

    if law_id not in r3._R3_BUILDERS:
        raise ValueError(f"Unknown Round 3 law_id {law_id!r}; expected one of {r3.ADVERSARIAL_R3_LAW_IDS}")

    study_unseen, truth_unseen = r3.sample_adversarial_r3_draw_with_nq(
        law_id, "dev", draw_idx, n_q=n_q, swap_arms=swap_arms
    )
    lex_ctx, _lex_q = r3._get_r3_site_lexicons("dev")
    with patch.object(r3, "_get_r3_site_lexicons", return_value=(lex_ctx, lex_ctx)):
        familiar_law = r3._R3_BUILDERS[law_id]("dev", _swap_arms=swap_arms)
        study_familiar, truth_familiar = familiar_law.metadata["_sampler_with_nq"](draw_idx, n_q)

    # Strict same-patient pairing invariant checks
    if not np.array_equal(study_unseen.A_ctx, study_familiar.A_ctx):
        raise RuntimeError("Paired wording mismatch on A_ctx")
    if not np.array_equal(study_unseen.Y_ctx, study_familiar.Y_ctx):
        raise RuntimeError("Paired wording mismatch on Y_ctx")
    if study_unseen.X_manual_q is not None and not np.array_equal(
        study_unseen.X_manual_q, study_familiar.X_manual_q
    ):
        raise RuntimeError("Paired wording mismatch on X_manual_q")
    if study_unseen.histories_ctx != study_familiar.histories_ctx:
        raise RuntimeError("Paired wording mismatch on histories_ctx")
    for attr in ("prop_q", "mu0_q", "mu1_q", "cate_q"):
        if not np.array_equal(getattr(truth_unseen, attr), getattr(truth_familiar, attr)):
            raise RuntimeError(f"Paired wording mismatch on truth.{attr}")

    return {
        "law_id": law_id,
        "split": "dev",
        "draw_idx": int(draw_idx),
        "swap_arms": bool(swap_arms),
        "site_ctx": str(lex_ctx.site_tag),
        "site_q_familiar": str(lex_ctx.site_tag),
        "site_q_unseen": str(truth_unseen.metadata["site_q"]),
        "study_familiar": study_familiar,
        "study_unseen": study_unseen,
        "truth": truth_unseen,
    }


def summarize_paired_wording_shift(
    cate_familiar: np.ndarray,
    cate_unseen: np.ndarray,
    cate_true_q: np.ndarray,
    *,
    ate_familiar: float | None = None,
    ate_unseen: float | None = None,
) -> dict[str, Any]:
    """Summarize total/centered PEHE, signed query mean bias, and sign flips across paired renderings (Astra §3.1–§3.2)."""
    cf = np.asarray(cate_familiar, dtype=np.float64)
    cu = np.asarray(cate_unseen, dtype=np.float64)
    ct = np.asarray(cate_true_q, dtype=np.float64)
    if cf.shape != ct.shape or cu.shape != ct.shape:
        raise ValueError(f"Shape mismatch: familiar={cf.shape}, unseen={cu.shape}, true={ct.shape}")

    err_f = cf - ct
    err_u = cu - ct
    cerr_f = (cf - float(np.mean(cf))) - (ct - float(np.mean(ct)))
    cerr_u = (cu - float(np.mean(cu))) - (ct - float(np.mean(ct)))
    pehe_f = float(np.sqrt(np.mean(err_f**2)))
    pehe_u = float(np.sqrt(np.mean(err_u**2)))
    cpehe_f = float(np.sqrt(np.mean(cerr_f**2)))
    cpehe_u = float(np.sqrt(np.mean(cerr_u**2)))
    bias_f = float(np.mean(cf) - np.mean(ct))
    bias_u = float(np.mean(cu) - np.mean(ct))
    out: dict[str, Any] = {
        "n_q": int(len(ct)),
        "pehe_familiar": pehe_f,
        "pehe_unseen": pehe_u,
        "pehe_delta_unseen_minus_familiar": float(pehe_u - pehe_f),
        "centered_pehe_familiar": cpehe_f,
        "centered_pehe_unseen": cpehe_u,
        "query_cate_mean_bias_familiar": bias_f,
        "query_cate_mean_bias_unseen": bias_u,
        "mean_cate_shift_unseen_minus_familiar": float(np.mean(cu) - np.mean(cf)),
        "max_abs_cate_shift": float(np.max(np.abs(cu - cf))),
        "cate_sign_flip_rate": float(np.mean((cu > 0.0) != (cf > 0.0))),
        "cate_pearson_between_renderings": _safe_pearson(cf, cu),
        "cate_spearman_between_renderings": _safe_spearman(cf, cu),
    }
    if ate_familiar is not None and ate_unseen is not None:
        out["ate_familiar"] = float(ate_familiar)
        out["ate_unseen"] = float(ate_unseen)
        out["ate_diff_unseen_minus_familiar"] = float(ate_unseen - ate_familiar)
    return out
