"""Audit follow-up on invented support cells, isolated from nuisance estimation."""

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import FactualStudy
from tests.test_round7_repairs import _stub_propensities


@pytest.mark.parametrize("up", [True, False])
def test_jitter_does_not_erase_interior_followup(up):
    arm = np.repeat([0, 1], 30).astype(np.int8)
    col = np.tile([0.0, 1.0, 2.0], 20)
    q = col[:30].copy()
    q[q == 1] = np.nextafter(1.0, np.inf if up else -np.inf)
    info = u._check_conditional_rmst_support_and_bounds(
        col[:, None],
        arm,
        np.where((arm == 1) & (col == 1), 0.35, 1.0),
        np.zeros(60, dtype=np.int8),
        horizon=90.0,
        Z_q=q[:, None],
        v35_enhanced=True,
    )
    assert info["support_failed"]
    assert info["followup_unsupported_query_mask"] == (col[:30] == 1).tolist()


def test_exact_before_jitter_and_no_ambiguous_roundoff():
    one = 1.0
    mid = np.nextafter(one, 2.0)
    other = np.nextafter(mid, 2.0)
    x = np.array([one, other, 0.0, 1e-8, np.nan])
    c, q = u._direct_support_codes(x, np.r_[x, mid, 2e-9, 1.0 + 1e-7, 1e-20])
    assert len(np.unique(c)) == 5
    assert q.tolist() == c.tolist() + [-1, -1, -1, -1]


@pytest.mark.parametrize("sign", [1, -1])
def test_infinity_is_invalid_both_ways_even_if_context_skipped(sign):
    for col in (np.arange(2.0), np.ones(3), np.arange(6.0)):
        with pytest.raises(ValueError, match="Infinite"):
            u._direct_support_codes(col, np.array([sign * np.inf]))
    a = np.repeat([0, 1], 2).astype(np.int8)
    study = FactualStudy(
        "bad",
        "continuous",
        "tabular_only",
        a,
        1.0 * a,
        1,
        np.ones((4, 1)),
        np.array([[sign * np.inf]]),
    )
    with pytest.raises(ValueError, match="Infinite"):
        u.UnifiedCausalPipelineV35(n_fold_jobs=1).fit_predict(study)


def test_unordered_partition_rank_does_not_depend_on_row_order():
    x = np.tile(np.arange(3), 20)
    a = ((np.arange(60) % 4 == 1) | (x == 2)).astype(int)
    f = np.random.default_rng(114).permutation(len(x))
    assert u._support_partition_rank(x, a) == u._support_partition_rank(
        (x[f] + 1) % 3, 1 - a[f]
    )


def _highdim():
    # Two binary features have no marginal association with A, but their
    # joint cells are pure. Every decoy varies, independently of this pair.
    j = np.arange(512)
    a = ((j // 2 % 2) ^ (j % 2)).astype(np.int8)
    decoys = np.random.default_rng(234).integers(0, 2, (128, 38))
    x = np.column_stack(
        [np.repeat(decoys, 4, axis=0), 1 + j // 2 % 2, 1 + j % 2]
    ).astype(float)
    return x, a


@pytest.mark.parametrize("cols", [2, 40])
def test_pair_scan_missing_and_jitter(cols):
    x, a = _highdim()
    x = x[:, -cols:]
    # Missing is its own category. It cannot suppress testing the others.
    x[x[:, -2] == 1, -2] = np.nan
    q = x[:4].copy()
    q[:, -1] = np.nextafter(q[:, -1], np.inf)
    unknown = q[:1].copy()
    unknown[0, -1] = 1.1
    q = np.vstack([q, unknown])
    flagged, d = u._empty_pair_warnings(x, q, a, len(q))
    assert not d["too_many_columns"] and d["tested_cells"] == 2 * cols * (cols - 1)
    assert flagged.tolist() == [True] * 4 + [False]
    assert d["flagged_cells"] == 4
    for k in range(len(q)):
        single, _ = u._empty_pair_warnings(x[:, ::-1], q[k : k + 1, ::-1], 1 - a, 1)
        assert single[0] == flagged[k]


def test_assignment_xor_and_matched_control(monkeypatch):
    x, a = _highdim()

    def run(rows, treatment, q):
        folds = u._swap_symmetric_folds(treatment, 5, seed=17)
        _stub_propensities(
            monkeypatch, folds, np.full(len(rows), 0.5), len(q), [0.01] * 5
        )
        f = FactualStudy(
            "toy",
            "continuous",
            "tabular_only",
            treatment,
            np.cos(np.arange(len(rows))),
            len(q),
            rows,
            q,
        )
        p = u.UnifiedCausalPipelineV35(
            n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
        ).fit_predict(f, seed=0)
        p.validate(len(q), "continuous")
        return p.extra

    for k in range(2):
        perm = np.random.default_rng(k).permutation(len(a))
        y = x[:, ::-1] if k else x
        info = run(y[perm], 1 - a[perm] if k else a[perm], y[:4])
        assert info["point_estimate_withheld"]
        assert info["query_empty_pair_warning"] == [True] * 4
        assert info["observed_support"]["joint_screen_truncated"]
        assert info["observed_support"]["material_pair_cells"] == 4
    benign = run(x, np.random.default_rng(567).permutation(a), x[:4])
    assert not benign["point_estimate_withheld"]
    assert not any(benign["query_empty_pair_warning"])


def test_marginal_imbalance_is_not_evidence_for_each_crossed_pair():
    # Treatment depends on the first column only. Each crossed table yields
    # a tiny unstratified tail, but one parent already explains the result.
    x = np.column_stack([np.repeat([0, 1], 400), np.tile([0, 1], 400)])
    a = x[:, 0].astype(bool)
    extra = u._MaterialPairs()
    flag, diag = u._empty_pair_warnings(x, x[:3], a, 3, material=extra)
    assert diag["tested_cells"] == 4 and diag["flagged_cells"] == 0
    assert extra.count == 0 and extra.strongest is None
    assert not flag.any()


def test_material_evidence_ignores_query_and_counts_all_eligible_tables():
    x, a = _highdim()
    x = np.column_stack([x[:, -2:], np.arange(len(a)) % 32, np.arange(len(a)) % 3])
    # 2x2, twice 2x32, twice 2x3. The 32x3 table exceeds the cell budget.
    expected = 4 + 2 * 64 + 2 * 6
    m1, m2 = u._MaterialPairs(), u._MaterialPairs()
    _, d1 = u._empty_pair_warnings(x, None, a.astype(bool), 0, material=m1)
    q = np.full((10, x.shape[1]), -999)
    warn, d2 = u._empty_pair_warnings(x, q, a, len(q), material=m2)
    assert d1["tested_cells"] == expected
    assert d1 == d2 and m1 == m2 and m1.count >= 4
    assert not warn.any()
