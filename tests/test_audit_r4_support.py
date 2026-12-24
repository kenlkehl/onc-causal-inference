"""Prespecified positivity, query localization and retirement regressions."""

from __future__ import annotations

import json

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import FactualStudy
from scripts.swarm import run_sealed_eval as sealed


def _study(a, q=40, x=None, xq=None):
    n = len(a)
    return FactualStudy(
        "partition",
        "continuous",
        "tabular_only",
        a.astype(np.int8),
        np.cos(np.arange(n)),
        q,
        np.zeros((n, 1)) if x is None else x,
        np.zeros((q, 1)) if xq is None else xq,
    )


def _model():
    return u.UnifiedCausalPipelineV35(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_text=False,
        use_neural_numeric=False,
        cf_trees=8,
    )


@pytest.mark.parametrize(
    "size,empty_cells,policy,withhold",
    [
        (9, 10, "abstain", True),
        (3, 5, "abstain", True),
        (3, 5, "warn_only", False),
        (3, 0, "abstain", False),
    ],
)
def test_small_cells_counted_once(size, empty_cells, policy, withhold):
    # Increase the number of strata in the second example. No single
    # unsupported stratum by itself meets the 2% population threshold.
    k = 40 if size == 9 else 60
    g = np.repeat(np.arange(k), size)
    a = np.arange(len(g)) % 2
    a[g < empty_cells] = g[g < empty_cells] % 2
    p = _model().fit_predict(
        _study(a, q=k),
        prespecified_strata_ctx=g,
        prespecified_strata_q=np.arange(k, dtype=float),
        prespecified_empty_arm_policy=policy,
    )
    d = p.extra["observed_support"]
    assert p.extra["abstained"] is withhold
    assert p.extra["unassessed_small_cell_warning"] is True
    assert d["prespecified_empty_arm_mass_ctx"] == pytest.approx(empty_cells / k)
    assert d["prespecified_small_cell_mass_ctx"] == 1
    assert d["observed_empty_arm_present"] == bool(empty_cells)
    assert d["n_prespecified_strata_tested"] == k
    assert (
        sum(
            r["source"] == "prespecified_stratum"
            for r in d["observed_empty_arm_strata"]
        )
        == empty_cells
    )
    np.testing.assert_array_equal(
        p.extra["query_positivity_supported"], np.arange(k) >= empty_cells
    )
    if withhold:
        assert p.extra["point_estimate_withheld"] and np.isnan(p.ate)


def test_strata_domains_fail_closed():
    a = np.arange(48) % 2
    g = np.arange(48) % 3
    q = np.array(["0", "1"])
    with pytest.raises(ValueError, match="incompatible"):
        _model().fit_predict(
            _study(a, q=2), prespecified_strata_ctx=g, prespecified_strata_q=q
        )
    with pytest.raises(ValueError, match="incompatible"):
        _model().fit_predict(
            _study(a, q=2), prespecified_strata_ctx=g, structural_exclusion_strata=["0"]
        )
    with pytest.raises(ValueError, match="incompatible"):
        u._check_conditional_rmst_support_and_bounds(
            None,
            a,
            np.ones(48),
            a,
            horizon=100.0,
            prespecified_strata=g,
            prespecified_strata_q=q,
        )
    with pytest.raises(ValueError, match="incompatible"):
        u._validate_prespecified_strata([1, "1"], 2, "strata")
    raw = np.array([b"left", b"right"], dtype=object)
    labels = u._validate_prespecified_strata(raw, 2, "strata")
    assert raw.tolist() == [b"left", b"right"] and labels.tolist() == ["left", "right"]


def test_pair_localization_symmetric_and_read_only():
    # Two opposing missing arms in an unordered 6 x 7 table. Neither
    # column identifies these cells alone.
    q = np.indices((6, 7)).reshape(2, -1).T.astype(float)
    x = np.repeat(q, 24, axis=0)
    a = np.arange(len(x)) % 2
    a[:24] = 1
    a[-24:] = 0
    mask, diag = u._empty_pair_warnings(x, q, a, len(q))
    assert diag == {"tested_cells": 42, "flagged_cells": 2, "too_many_columns": False}
    assert np.flatnonzero(mask).tolist() == [0, 41]
    rev, _ = u._empty_pair_warnings(x[:, ::-1], q[::-1, ::-1], 1 - a, len(q))
    np.testing.assert_array_equal(mask, rev[::-1])
    for j in (0, 12, 41):
        single, _ = u._empty_pair_warnings(x, q[j : j + 1], a, 1)
        assert single[0] == mask[j]
    benign, _ = u._empty_pair_warnings(x, q, np.arange(len(x)) % 2, len(q))
    assert not benign.any()
    rare, _ = u._empty_pair_warnings(x[::8], q, a[::8], len(q))
    assert not rare.any()


def test_tiny_explicit_exclusion_overrides_advisory_policy():
    g = np.repeat(np.arange(60), 3)
    a = np.arange(len(g)) % 2
    a[g == 17] = 0
    pred = _model().fit_predict(
        _study(a, q=2),
        prespecified_strata_ctx=g,
        prespecified_strata_q=[17, 18],
        prespecified_empty_arm_policy="warn_only",
        structural_exclusion_strata=[17],
    )
    assert pred.extra["point_estimate_withheld"]
    assert pred.extra["observed_support"][
        "prespecified_empty_arm_mass_ctx"
    ] == pytest.approx(1 / 60)
    np.testing.assert_array_equal(
        pred.extra["query_positivity_supported"], [False, True]
    )


def test_deeper_support_search_after_discrete_trigger(monkeypatch):
    # Track actual fits. The list of configured depths alone would pass even
    # with the earlier exit immediately after the first depth.
    depths = []
    original = u.DecisionTreeClassifier

    class TracedTree(original):
        def fit(self, *args, **kwargs):
            depths.append(self.max_depth)
            return super().fit(*args, **kwargs)

    monkeypatch.setattr(u, "DecisionTreeClassifier", TracedTree)
    rng = np.random.default_rng(76)
    group = np.repeat(np.arange(4), 48)
    x = np.column_stack([group == 0, rng.normal(size=len(group))])
    a = np.arange(len(group)) % 2
    a[group == 0] = 1
    p = _model().fit_predict(_study(a, 4, x, x[::48]))
    assert p.extra["abstained"]
    assert p.extra["observed_support"]["oof_tree_depths_tested"] == [2, 3, 4]
    assert depths == [2] * 10 + [3] * 10 + [4] * 10
    assert not p.extra["query_positivity_supported"][0]


@pytest.mark.parametrize(
    "forged", [{"suite": "adv_r6_sealed"}, {"records": [{"suite": "adv_r6_sealed"}]}]
)
def test_retired_status_overrides_active_claim(tmp_path, forged):
    shard = tmp_path / "forged.json"
    shard.write_text(json.dumps({"blind_sealed_status": "ACTIVE", **forged}))
    with pytest.raises(ValueError, match="retired"):
        sealed.merge_sealed_shards([shard], tmp_path / "merged.json")
