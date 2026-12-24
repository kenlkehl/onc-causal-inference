"""Shared V3.5 support regressions prepared before Round 7 disclosure."""

from __future__ import annotations

import math

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import FactualStudy
from tests.test_round7_repairs import _stub_propensities


def _assignment(monkeypatch, x, flip=False):
    n = len(x)
    a = (np.arange(n) < n // 2).astype(np.int8)
    if flip:
        a = 1 - a
    study = FactualStudy(
        "toy",
        "continuous",
        "tabular_only",
        a,
        np.cos(np.arange(n)),
        3,
        x,
        x[[0, 30, 34]],
    )
    folds = u._swap_symmetric_folds(a, 5, seed=17)
    _stub_propensities(monkeypatch, folds, np.full(n, 0.5), 3, [0.01] * 5)
    est = u.UnifiedCausalPipelineV35(
        n_folds=5, n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
    )
    p = est.fit_predict(study, seed=0)
    p.validate(3, "continuous")
    return p.extra


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_assignment_cells(monkeypatch, flip, last, missing):
    i = np.arange(56)
    if missing:
        x = (i < 24).astype(float)[:, None]
        x[32:38] = np.nan
        if last:
            x = 1 - x
        total = 3
    else:
        nuisance = np.tile(
            (((np.arange(28)[:, None] + 1) * np.arange(1, 33)[None, :]) % 37) < 18,
            (2, 1),
        )
        x = np.column_stack([i < 24, nuisance]).astype(float)
        if last:
            x = x[:, ::-1].copy()
        total = 66
    e = _assignment(monkeypatch, x, flip)
    assert e["point_estimate_withheld"]
    assert e["abstention_reason"] == "treatment_positivity_violation"
    assert e["query_positivity_supported"] == [False, True, True]
    d = e["observed_support"]
    assert d["joint_screen_truncated"] == (not missing)
    assert d["n_1d_cells_tested"] == total
    (cell,) = d["discrete_zero_cells"]
    assert cell["source"] == "1d_lowcard_cell"
    assert cell["missing_arm"] == int(flip) and cell["n_cell"] == 24
    assert cell["col"] == (32 if last and not missing else 0)
    assert cell["p_bonf"] == total * 0.5**24


def _followup(x, when, flip, enhanced=True):
    i = np.arange(48)
    a = (i < 24).astype(np.int8)
    if flip:
        a = 1 - a
    return u._check_conditional_rmst_support_and_bounds(
        x,
        a,
        np.where(i < 10, when, 1.0),
        np.zeros(48, dtype=np.int8),
        horizon=1.0,
        Z_q=x[[0, 12, 10]],
        v35_enhanced=enhanced,
    )


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("when", [0.4, 0.97])
@pytest.mark.parametrize("kind", ["wide", "recode", "missing_only"])
def test_followup_cells(flip, when, kind):
    i = np.arange(48)
    flag = i % 24 < 10
    if kind == "wide":
        x = np.column_stack([flag] + [i % 2] * 64).astype(float)
        z = x[:, ::-1].copy()
    elif kind == "recode":
        x = flag.astype(float)[:, None]
        x[[10, 11, 34, 35]] = np.nan
        z = 1 - x
    else:
        x = np.where(flag[:, None], np.nan, 0.0)
        z = 1 - x
    for data in (x, z):
        d = _followup(data, when, flip)
        assert d["followup_unsupported_query_mask"] == [True, False, False]
        assert d["support_failed"] == (when == 0.4)
        if when == 0.4:
            assert d["abstention_reason"] == "insufficient_conditional_followup_support"
            (leaf,) = d["failed_leaves"]
            assert leaf["arm"] == 1 - int(flip)
            assert leaf["n_pop_stratum"] == 20 and leaf["n_cens_oof"] == 10
            assert leaf["trigger"] == "direct_risk_set_exhaustion"
            if kind == "wide":
                assert leaf["source"] == ("1d_col0" if data is x else "1d_col64")
                assert leaf["p_bonf_diag"] == pytest.approx(130 * (10 / 24) ** 10)
                assert leaf["p_cens_fisher_bonf_diag"] == pytest.approx(
                    130 / math.comb(24, 10)
                )
        else:
            assert not d["failed_leaves"]


def test_legacy_followup_gate_is_unchanged():
    i = np.arange(48)
    x = np.column_stack([i % 2] * 64 + [i % 24 < 10]).astype(float)
    assert not _followup(x, 0.4, False, enhanced=False)["support_failed"]


def test_codes_do_not_merge_missing_nearby_or_unseen_levels():
    x = np.array([0.0, 1e-8, 1.0, np.nan, 2.0])
    values = np.r_[x, 3.0, -1e-8]
    c, q = u._direct_support_codes(x, values)
    assert len(np.unique(c)) == 5
    np.testing.assert_array_equal(q[:5], c)
    assert not np.isin(q[-2:], c).any()
    _, q = u._direct_support_codes(x[:3], np.array([np.nan]))
    assert q.tolist() == [-1]
    assert u._direct_support_codes(np.arange(5), None) is None
    assert u._direct_support_codes(np.full(9, np.nan), None) is None
    with pytest.raises(ValueError, match="Infinite"):
        u._direct_support_codes(np.array([0.0, np.inf]), None)


def test_ranking_is_categorical_and_reduces_to_binary_correlation():
    rng = np.random.default_rng(2412)
    a = rng.integers(2, size=93, dtype=np.int8)
    for k in range(2, 6):
        code = rng.integers(k, size=len(a))
        rate = np.array([a[code == j].mean() for j in range(k)])
        key = u._support_partition_rank(code, a)
        assert -key[0] == round(float(rate[code].std() / a.std()), 7)
        if k == 2:
            assert -key[0] == round(abs(float(np.corrcoef(code, a)[0, 1])), 7)
        assert key == u._support_partition_rank(rng.permutation(k)[code], 1 - a)


def test_tied_joint_cutoff_independent_of_input_order(monkeypatch):
    front = np.arange(28) < 24
    rhs = np.arange(28)
    rng = np.random.default_rng(53299)
    cols = [np.r_[front, rhs >= 14], np.r_[front, rhs < 14]]
    for _ in range(31):
        cols.append(
            np.r_[front, np.isin(rhs, np.r_[0, rng.choice(27, 13, replace=False) + 1])]
        )
    x = np.column_stack(cols).astype(float)
    results = []
    for design in (x, np.roll(x, -1, axis=1), 1 - x[:, ::-1]):
        e = _assignment(monkeypatch, design)
        d = e["observed_support"]
        assert d["joint_screen_truncated"]
        results.append(
            (
                e["point_estimate_withheld"],
                d["n_joint_cells_tested"],
                e["query_positivity_supported"],
            )
        )
    assert results[0] == results[1] == results[2]
