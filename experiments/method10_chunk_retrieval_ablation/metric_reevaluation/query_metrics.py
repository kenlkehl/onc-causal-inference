"""Query-wise, modifier-specific retrieval metrics (pure functions, no file I/O).

Research plan section 1.2-1.4. Every bank is a set of K pseudo-queries, each a full
ranking of the same held-out eligible chunks (positions 0..n-1). Labels enter only
through ``bank_metrics``; ranking and null-bank construction never see them.

Rules fixed here:

- Ranking: descending raw cosine, ties by ascending global chunk id (as ``query_top_rows``).
- Budget B = min(50, n). E[k, m] = P@B_km / pi_m, pi_m = pooled held-out prevalence.
  A modifier with no held-out positive is excluded (E and AP NaN, weight 0) and the
  macro divisor is the number of evaluable modifiers.
- AP[k, m] over the full ranking: mean, over positives, of precision at the positive's rank.
- Matching: weights max(E - 1, 0), rounded to ``WEIGHT_RESOLUTION``; a maximum-weight
  one-to-one matching (scipy ``linear_sum_assignment`` as the optimum oracle). Among optimal
  matchings the assignment vector (modifier of query 0, 1, ...; unmatched coded after every
  modifier) is lexicographically smallest. Zero-weight pairs are never matched.
- Empty bank (K = 0, e.g. LASSO kept no query): zero hits. Matched macro enrichment 0,
  zero enriched modifiers, assigned macro AP 0; per-modifier best AP undefined (NaN).
"""

from __future__ import annotations

import hashlib
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment

BUDGET = 50
WEIGHT_RESOLUTION = 1e-9
BASE_SEED = 20261213
NULL_CODES = {"null_random_chunks": 1, "null_isotropic": 2, "null_train_centroids": 3}


# ----------------------------------------------------------------------------- rankings
def rank_orders(scores: np.ndarray, chunk_ids: np.ndarray) -> np.ndarray:
    """(n, K) scores -> (n, K) int32 positions, each column ordered by score desc, chunk id asc."""
    scores = np.asarray(scores)
    if scores.ndim == 1:
        scores = scores[:, None]
    out = np.empty(scores.shape, dtype=np.int32)
    for k in range(scores.shape[1]):
        out[:, k] = np.lexsort((chunk_ids, -scores[:, k]))
    return out


def pooled_order(scores: np.ndarray, chunk_ids: np.ndarray) -> np.ndarray:
    """All-query retrieval of the earlier study: R_ij = max_k cos(q_k, h_ij)."""
    return rank_orders(np.asarray(scores).max(axis=1), chunk_ids)[:, 0]


def cosine_scores(unit_chunks: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Raw cosine of unit-norm chunks with L2-normalized queries (float32, as the study)."""
    q = np.asarray(queries, dtype=np.float32).reshape(-1, unit_chunks.shape[1])
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    return unit_chunks @ q.T


def orders_digest(orders: np.ndarray, pooled: np.ndarray | None = None) -> str:
    digest = hashlib.sha256(np.ascontiguousarray(orders, dtype=np.int32).tobytes())
    if pooled is not None:
        digest.update(np.ascontiguousarray(pooled, dtype=np.int32).tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------- null banks
def null_rng(cohort: str, outer: int, null: str, draw: int) -> np.random.Generator:
    """Independent, reproducible stream per cohort x outer fold x null type x draw."""
    cohort_code = int.from_bytes(hashlib.sha256(cohort.encode()).digest()[:4], "little")
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED, cohort_code, int(outer), NULL_CODES[null],
                                                         int(draw)]))


def random_chunk_orders(rng: np.random.Generator, n: int, k: int = 5):
    """K independent uniform permutations (their first B entries are B chunks drawn uniformly
    without replacement) plus one more for the pooled list."""
    orders = np.stack([rng.permutation(n) for _ in range(k)], axis=1).astype(np.int32)
    return orders, rng.permutation(n).astype(np.int32)


def isotropic_directions(rng: np.random.Generator, dim: int, k: int = 5) -> np.ndarray:
    v = rng.standard_normal((k, dim))
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def centroid_choice(rng: np.random.Generator, pool_size: int, k: int = 5) -> np.ndarray:
    return np.sort(rng.choice(pool_size, size=k, replace=False))


# ------------------------------------------------------------------------------ metrics
def prevalence(labels: np.ndarray) -> np.ndarray:
    return np.asarray(labels, dtype=float).mean(axis=0)


def query_label_metrics(orders: np.ndarray, labels: np.ndarray, owner: np.ndarray, budget: int = BUDGET) -> dict:
    """Per query k and modifier m: hits in the top B, AP over the full ranking, and the
    patient-balanced top-B hits (each patient's best chunk only, best patients first)."""
    labels = np.asarray(labels, dtype=bool)
    n, m_count = labels.shape
    k_count = orders.shape[1]
    b = min(budget, n)
    pi = prevalence(labels)
    positives = labels.sum(axis=0)
    ranks = np.arange(1, n + 1, dtype=float)[:, None]
    hits = np.zeros((k_count, m_count))
    ap = np.full((k_count, m_count), np.nan)
    bal_hits = np.zeros((k_count, m_count))
    bal_b = np.zeros(k_count, dtype=int)
    for k in range(k_count):
        ranked = labels[orders[:, k]]
        hits[k] = ranked[:b].sum(axis=0)
        precision = np.cumsum(ranked, axis=0) / ranks
        with np.errstate(invalid="ignore", divide="ignore"):
            ap[k] = np.where(positives > 0, (precision * ranked).sum(axis=0) / positives, np.nan)
        _, first = np.unique(owner[orders[:, k]], return_index=True)
        best = orders[np.sort(first)[:b], k]
        bal_b[k] = len(best)
        bal_hits[k] = labels[best].sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        valid = pi > 0
        enrich = np.where(valid, (hits / b) / np.where(valid, pi, 1), np.nan)
        bal_enrich = np.where(valid, (bal_hits / np.maximum(bal_b, 1)[:, None]) / np.where(valid, pi, 1), np.nan)
    return {"budget": b, "hits": hits, "precision": hits / b, "enrichment": enrich, "ap": ap,
            "prevalence": pi, "positives": positives, "balanced_hits": bal_hits, "balanced_budget": bal_b,
            "balanced_enrichment": bal_enrich}


def _optimum(w: np.ndarray) -> int:
    if w.size == 0:
        return 0
    rows, cols = linear_sum_assignment(w.astype(float), maximize=True)
    return int(w[rows, cols].sum())


def match_queries(enrichment: np.ndarray) -> list[tuple[int, int]]:
    """One-to-one maximum-weight matching on max(E - 1, 0) with the lexicographic tie rule.

    Returns matched (query, modifier) pairs with positive weight, sorted by query.
    """
    e = np.asarray(enrichment, dtype=float)
    if e.size == 0:
        return []
    w = np.rint(np.where(np.isfinite(e), np.maximum(e - 1.0, 0.0), 0.0) / WEIGHT_RESOLUTION).astype(np.int64)
    k_count, m_count = w.shape
    remaining = _optimum(w)
    free_cols = list(range(m_count))
    pairs = []
    for k in range(k_count):
        later = list(range(k + 1, k_count))
        options = [m for m in free_cols if w[k, m] > 0] + [None]
        for m in options:
            cols = [c for c in free_cols if c != m]
            gain = int(w[k, m]) if m is not None else 0
            if gain + _optimum(w[np.ix_(later, cols)]) == remaining:
                if m is not None:
                    pairs.append((k, m))
                    free_cols.remove(m)
                remaining -= gain
                break
    return pairs


def bank_summary(enrichment: np.ndarray, ap: np.ndarray, balanced_enrichment: np.ndarray | None = None,
                 evaluable: np.ndarray | None = None) -> dict:
    """Matched macro enrichment, distinct enriched modifiers, assigned macro AP, oracle best AP.

    ``enrichment`` and ``ap`` are (K, M); K = 0 is the empty-bank policy (zero hits).
    """
    e = np.asarray(enrichment, dtype=float)
    a = np.asarray(ap, dtype=float)
    m_count = e.shape[1]
    evaluable = np.ones(m_count, dtype=bool) if evaluable is None else np.asarray(evaluable, dtype=bool)
    m_eval = int(evaluable.sum())
    pairs = match_queries(e) if e.shape[0] else []
    out = {
        "n_queries": int(e.shape[0]), "empty_bank": bool(e.shape[0] == 0), "n_modifiers_evaluable": m_eval,
        "pairs": pairs,
        "matched_macro_enrichment": float(sum(e[k, m] for k, m in pairs) / m_eval) if m_eval else np.nan,
        "n_enriched_modifiers": len(pairs),
        "assigned_macro_ap": float(sum(a[k, m] for k, m in pairs) / m_eval) if m_eval else np.nan,
    }
    with warnings.catch_warnings():  # all-NaN column = modifier without positives
        warnings.simplefilter("ignore", RuntimeWarning)
        best = np.nanmax(a, axis=0) if e.shape[0] else np.full(m_count, np.nan)
    out["oracle_best_ap"] = best
    out["oracle_macro_best_ap"] = float(np.nanmean(best[evaluable])) if e.shape[0] and m_eval else np.nan
    if balanced_enrichment is not None:
        be = np.asarray(balanced_enrichment, dtype=float)
        bpairs = match_queries(be) if be.shape[0] else []
        out["balanced_pairs"] = bpairs
        out["balanced_matched_macro_enrichment"] = (float(sum(be[k, m] for k, m in bpairs) / m_eval)
                                                    if m_eval else np.nan)
        out["balanced_n_enriched_modifiers"] = len(bpairs)
    return out


def dominant_modifiers(enrichment: np.ndarray) -> np.ndarray:
    """Per query, the modifier with the largest enrichment (first in modifier order on ties)."""
    e = np.where(np.isfinite(enrichment), enrichment, -np.inf)
    return e.argmax(axis=1) if e.shape[0] else np.zeros(0, dtype=int)


def top_overlap(orders: np.ndarray, budget: int = BUDGET) -> dict:
    """Mean pairwise Jaccard of the queries' top-B position sets and the size of their union."""
    sets = [set(orders[:budget, k].tolist()) for k in range(orders.shape[1])]
    jac = [len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:]]
    return {"mean_pairwise_top_jaccard": float(np.mean(jac)) if jac else np.nan,
            "union_top_chunks": len(set().union(*sets)) if sets else 0}


def pooled_metrics(order: np.ndarray | None, labels: np.ndarray, budget: int = BUDGET) -> dict:
    """Continuity with the earlier study: the pooled (max over queries) top-B list."""
    labels = np.asarray(labels, dtype=bool)
    pi = prevalence(labels)
    b = min(budget, len(labels))
    if order is None:  # empty bank: zero hits
        hits = np.zeros(labels.shape[1])
        any_hits = 0.0
    else:
        top = labels[order[:b]]
        hits = top.sum(axis=0)
        any_hits = float(top.any(axis=1).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        enrich = np.where(pi > 0, (hits / b) / np.where(pi > 0, pi, 1), np.nan)
    return {"pooled_P@50_any": any_hits / b, "pooled_enrichment": enrich,
            "pooled_macro_enrichment": float(np.nanmean(enrich)) if np.isfinite(enrich).any() else np.nan,
            "pooled_coverage": int((hits > 0).sum())}
