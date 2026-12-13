"""Focused tests for the query-wise metric re-evaluation (research plan section 1).

Run: PYTHONPATH=. .venv/bin/python -m pytest -q -p no:anyio experiments/method10_chunk_retrieval_ablation/metric_reevaluation
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import query_metrics as qm  # noqa: E402
import reevaluate as rv  # noqa: E402


# ----------------------------------------------------------------------------- matching
def brute_force(e: np.ndarray):
    """All partial one-to-one matchings over positive weights; max weight, then the
    lexicographically smallest assignment vector (unmatched coded as M)."""
    w = np.rint(np.maximum(e - 1, 0) / qm.WEIGHT_RESOLUTION).astype(np.int64)
    k_count, m_count = w.shape
    best = None
    for vector in itertools.product(range(m_count + 1), repeat=k_count):
        used = [m for m in vector if m < m_count]
        if len(used) != len(set(used)) or any(m < m_count and w[k, m] == 0 for k, m in enumerate(vector)):
            continue
        total = sum(int(w[k, m]) for k, m in enumerate(vector) if m < m_count)
        key = (-total, vector)
        if best is None or key < best:
            best = key
    return [(k, m) for k, m in enumerate(best[1]) if m < m_count]


def test_matching_ties_prefer_lexicographically_smallest_assignment():
    assert qm.match_queries(np.full((5, 5), 2.0)) == [(k, k) for k in range(5)]
    assert qm.match_queries(np.array([[1.5], [1.5], [1.5]])) == [(0, 0)]       # best-of-K (PD-L1)
    assert qm.match_queries(np.array([[2.0, 2.0], [2.0, 1.0]])) == [(0, 1), (1, 0)]  # optimum beats order
    assert qm.match_queries(np.array([[1.0, 1.0], [3.0, 1.0], [3.0, 1.0]])) == [(1, 0)]


def test_matching_rounds_float_noise_before_tie_breaking():
    e = np.array([[2.0 + 1e-12, 2.0], [2.0, 2.0 + 1e-12]])
    assert qm.match_queries(e) == [(0, 0), (1, 1)]
    e = np.array([[2.0, 2.0], [2.0, 2.0 + 1e-12]])  # without rounding (0,0),(1,1) would win anyway
    assert qm.match_queries(e) == [(0, 0), (1, 1)]
    e = np.array([[2.0, 2.0 + 1e-12], [2.0 + 1e-12, 2.0]])
    assert qm.match_queries(e) == [(0, 0), (1, 1)]  # 1e-12 is below the resolution: a tie


def test_non_enriched_pairs_are_unmatched():
    e = np.array([[1.0, 0.5], [0.9, 3.0]])
    assert qm.match_queries(e) == [(1, 1)]
    s = qm.bank_summary(e, np.array([[0.2, 0.1], [0.3, 0.6]]))
    assert s["n_enriched_modifiers"] == 1
    assert s["matched_macro_enrichment"] == pytest.approx(3.0 / 2)
    assert s["assigned_macro_ap"] == pytest.approx(0.6 / 2)
    np.testing.assert_allclose(s["oracle_best_ap"], [0.3, 0.6])
    assert qm.match_queries(np.full((3, 2), 0.7)) == []
    assert qm.bank_summary(np.full((3, 2), 1.0), np.full((3, 2), 0.5))["matched_macro_enrichment"] == 0


@pytest.mark.parametrize("seed", range(40))
def test_matching_agrees_with_brute_force(seed):
    rng = np.random.default_rng(seed)
    k, m = rng.integers(1, 5), rng.integers(1, 5)
    e = rng.choice([0.5, 1.0, 1.5, 2.0, 2.5], size=(k, m))  # coarse grid: many ties
    assert qm.match_queries(e) == brute_force(e)


# ------------------------------------------------------------------- enrichment and AP
def toy():
    chunk_ids = np.array([10, 11, 12, 13, 14, 15, 16, 17])
    owner = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    labels = np.array([[1, 0], [1, 0], [0, 1], [0, 0], [1, 1], [0, 0], [0, 0], [1, 0]], dtype=bool)
    scores = np.array([[0.9], [0.8], [0.7], [0.6], [0.5], [0.4], [0.3], [0.2]], dtype=np.float32)
    return chunk_ids, owner, labels, scores


def test_rank_orders_break_ties_by_chunk_id():
    order = qm.rank_orders(np.array([0.5, 0.9, 0.5, 0.9], dtype=np.float32), np.array([7, 9, 3, 2]))
    assert order[:, 0].tolist() == [3, 1, 2, 0]


def test_enrichment_and_ap_on_toy_data():
    chunk_ids, owner, labels, scores = toy()
    orders = qm.rank_orders(scores, chunk_ids)
    out = qm.query_label_metrics(orders, labels, owner, budget=3)
    np.testing.assert_allclose(out["prevalence"], [4 / 8, 2 / 8])
    np.testing.assert_allclose(out["hits"], [[2, 1]])
    np.testing.assert_allclose(out["enrichment"], [[(2 / 3) / (4 / 8), (1 / 3) / (2 / 8)]])
    # AP by hand: modifier 0 positives at ranks 1, 2, 5, 8; modifier 1 at ranks 3, 5.
    np.testing.assert_allclose(out["ap"][0, 0], np.mean([1 / 1, 2 / 2, 3 / 5, 4 / 8]))
    np.testing.assert_allclose(out["ap"][0, 1], np.mean([1 / 3, 2 / 5]))
    for j in range(2):  # no tied scores: identical to sklearn
        assert out["ap"][0, j] == pytest.approx(average_precision_score(labels[:, j], scores[:, 0]))
    # Patient-balanced: best chunks of patients 0, 1, 2 are chunks 10, 12, 14.
    np.testing.assert_allclose(out["balanced_hits"], [[2, 2]])
    np.testing.assert_allclose(out["balanced_enrichment"], [[(2 / 3) / (4 / 8), (2 / 3) / (2 / 8)]])


def test_budget_shrinks_to_list_length_and_zero_positive_modifier_is_excluded():
    chunk_ids, owner, labels, scores = toy()
    labels = np.column_stack([labels, np.zeros(8, dtype=bool)])
    out = qm.query_label_metrics(qm.rank_orders(scores, chunk_ids), labels, owner)  # B = 50 > n = 8
    assert out["budget"] == 8
    assert np.isnan(out["enrichment"][0, 2]) and np.isnan(out["ap"][0, 2])
    np.testing.assert_allclose(out["enrichment"][0, :2], [1.0, 1.0])  # whole list = prevalence
    s = qm.bank_summary(np.array([[3.0, 2.0, np.nan]]), np.array([[0.5, 0.4, np.nan]]),
                        evaluable=np.array([True, True, False]))
    assert s["n_modifiers_evaluable"] == 2 and s["matched_macro_enrichment"] == pytest.approx(3.0 / 2)


def test_pooled_list_is_max_over_queries():
    chunk_ids = np.arange(4)
    scores = np.array([[0.1, 0.9], [0.8, 0.0], [0.2, 0.3], [0.7, 0.75]], dtype=np.float32)
    assert qm.pooled_order(scores, chunk_ids).tolist() == [0, 1, 3, 2]


# ---------------------------------------------------------------------- empty bank
def test_empty_bank_scores_zero_hits_not_all_query():
    m = 3
    s = qm.bank_summary(np.zeros((0, m)), np.zeros((0, m)), np.zeros((0, m)))
    assert s["empty_bank"] and s["n_queries"] == 0
    assert s["matched_macro_enrichment"] == 0 and s["n_enriched_modifiers"] == 0 and s["assigned_macro_ap"] == 0
    assert s["balanced_matched_macro_enrichment"] == 0
    assert np.isnan(s["oracle_best_ap"]).all() and np.isnan(s["oracle_macro_best_ap"])
    chunk_ids, owner, labels, _ = toy()
    pooled = qm.pooled_metrics(None, labels)
    assert pooled["pooled_P@50_any"] == 0 and pooled["pooled_macro_enrichment"] == 0
    entry = {"orders": np.zeros((8, 0), np.int32), "pooled": None, "query_ids": np.zeros(0, int)}
    _, summary = rv.score_bank(entry, labels, owner)
    assert summary["matched_macro_enrichment"] == 0 and summary["pooled_P@50_any"] == 0
    assert summary["n_enriched_modifiers"] == 0 and summary["union_top_chunks"] == 0


# ---------------------------------------------------------------------- null seeding
def test_null_banks_are_seeded_and_independent():
    a = qm.random_chunk_orders(qm.null_rng("c", 1, "null_random_chunks", 0), 100)
    b = qm.random_chunk_orders(qm.null_rng("c", 1, "null_random_chunks", 0), 100)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    for other in (qm.null_rng("c", 1, "null_random_chunks", 1), qm.null_rng("c", 2, "null_random_chunks", 0),
                  qm.null_rng("d", 1, "null_random_chunks", 0), qm.null_rng("c", 1, "null_isotropic", 0)):
        assert not np.array_equal(qm.random_chunk_orders(other, 100)[0], a[0])
    orders, pooled = a
    for k in range(orders.shape[1]):  # permutations: top B drawn without replacement
        assert sorted(orders[:, k]) == list(range(100))
    assert sorted(pooled) == list(range(100))
    assert len({tuple(orders[:50, k]) for k in range(5)}) == 5  # independent between pseudo-queries
    d1 = qm.isotropic_directions(qm.null_rng("c", 1, "null_isotropic", 3), 4096)
    d2 = qm.isotropic_directions(qm.null_rng("c", 1, "null_isotropic", 3), 4096)
    np.testing.assert_array_equal(d1, d2)
    np.testing.assert_allclose(np.linalg.norm(d1, axis=1), 1.0, rtol=1e-6)
    choice = qm.centroid_choice(qm.null_rng("c", 1, "null_train_centroids", 0), 24)
    assert len(set(choice.tolist())) == 5 and list(choice) == sorted(choice) and choice.max() < 24
