"""A query may use a different numeric dtype from the support training data."""

from __future__ import annotations

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import FactualStudy
from tests.test_round7_repairs import _stub_propensities


@pytest.mark.parametrize("integer", [np.int64, np.uint64])
def test_float_query_matches_one_level(integer):
    lower = 2**53
    x = np.array([lower, lower + 1, lower + 2], dtype=integer)
    q = np.array([lower, lower + 2, np.nan, 2**54])
    codes, match = u._direct_support_codes(x, q)
    assert match.tolist() == [codes[0], codes[2], -1, -1]
    _, absent = u._direct_support_codes(x[1:], q[:1])
    assert absent.tolist() == [-1]


@pytest.mark.parametrize("integer", [np.int64, np.uint64])
def test_integer_query_cannot_round_to_context_float(integer):
    lower = 2**53
    x = np.array([lower, lower + 2, 0.5, np.nan])
    q = np.array([lower, lower + 1, lower + 2, 0], dtype=integer)
    codes, match = u._direct_support_codes(x, q)
    assert match.tolist() == [codes[0], -1, codes[1], -1]


def test_bounds_and_fractional_levels():
    x = np.array([-1.0, 3.0, 3.5, 2.0**64, np.nan])
    q = np.array([0, 3, 4, 2**64 - 1], dtype=np.uint64)
    codes, match = u._direct_support_codes(x, q)
    assert match.tolist() == [-1, codes[1], -1, -1]
    y = np.array([1, 2**55, 2**55 + 1], dtype=np.uint64)
    with np.errstate(all="raise"):
        _, match = u._direct_support_codes(
            y, np.array([1.0, np.inf, np.nan], dtype=np.float16)
        )
    assert match.tolist() == [0, -1, -1]


@pytest.mark.parametrize("affected_lower", [True, False])
def test_treatment_warning_tracks_exact_membership(monkeypatch, affected_lower):
    i = np.arange(56)
    a = (i < 28).astype(np.int8)
    x = (2**53 + ((i < 24) != affected_lower).astype(np.int64))[:, None]
    q = np.array([[2.0**53], [0.0]])
    s = FactualStudy("toy", "continuous", "tabular_only", a, np.cos(i), len(q), x, q)
    folds = u._swap_symmetric_folds(a, 5, seed=17)
    _stub_propensities(monkeypatch, folds, np.full(56, 0.5), len(q), [0.01] * 5)
    est = u.UnifiedCausalPipelineV35(
        n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
    )
    p = est.fit_predict(s, seed=0)
    assert p.extra["point_estimate_withheld"]
    assert p.extra["query_positivity_supported"] == [not affected_lower, True]


@pytest.mark.parametrize("affected_lower", [True, False])
def test_followup_warning_tracks_exact_membership(affected_lower):
    i = np.arange(48)
    x = (2**53 + ((i % 24 < 10) != affected_lower).astype(np.int64))[:, None]
    q = np.array([[2.0**53], [0.0]])
    data = u._check_conditional_rmst_support_and_bounds(
        x,
        (i < 24).astype(np.int8),
        np.where(i < 10, 0.4, 1.0),
        np.zeros(48, dtype=np.int8),
        horizon=1.0,
        Z_q=q,
        v35_enhanced=True,
    )
    assert data["support_failed"]
    assert data["followup_unsupported_query_mask"] == [affected_lower, False]


def test_dtype_pairs_against_integer_ratios():
    types = (
        np.bool_,
        np.int8,
        np.uint8,
        np.int16,
        np.uint16,
        np.int32,
        np.uint32,
        np.int64,
        np.uint64,
        np.float16,
        np.float32,
        np.float64,
        np.longdouble,
    )

    def levels(dtype):
        if dtype is np.bool_:
            return np.array([False, True])
        vals = [0, 1, -1, 2, -2, 3]
        vals.extend(
            2**power + delta
            for power in (8, 16, 24, 31, 32, 53, 60, 63, 64)
            for delta in (-1, 0, 1)
        )
        if np.dtype(dtype).kind == "f":
            vals.extend(
                [
                    -0.5,
                    0.005,
                    1.5,
                    -1.2444,
                    1.0000000001,
                    np.finfo(dtype).max,
                    -np.finfo(dtype).max,
                    np.nan,
                ]
            )
            with np.errstate(over="ignore"):
                x = np.array(vals, dtype=dtype)
            return np.unique(x[~np.isinf(x)])
        limits = np.iinfo(dtype)
        return np.unique(
            np.array(
                [limits.min, limits.max]
                + [v for v in vals if limits.min <= v <= limits.max],
                dtype=dtype,
            )
        )

    def exact(x):
        if np.isnan(x):
            return None
        if isinstance(x, np.floating):
            return x.as_integer_ratio()
        return int(x), 1

    for t in types:
        x = levels(t)
        for q in map(levels, types):
            for i in range(0, len(x), 4):
                small = x[max(0, i - 1 if len(x) - i == 1 else i) : i + 4]
                code, y = u._direct_support_codes(small, q)
                expect = {exact(v): c for v, c in zip(small, code)}
                assert y.tolist() == [expect.get(exact(v), -1) for v in q], (
                    small,
                    q,
                    y,
                    expect,
                )
