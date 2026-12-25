"""Independent hand-built RMST controls for the optional follow-up screen."""

from dataclasses import replace
from math import comb

import numpy as np
import pytest

from oci.swarm_pipeline import followup_support as fs
from oci.swarm_pipeline.schema import FactualStudy
from oci.swarm_pipeline.unified_v3 import _swap_symmetric_folds


def _screen(study):
    study.validate()
    return fs.screen_followup_support(
        study,
        study.A_ctx,
        study.event_time_ctx / study.rmst_horizon,
        study.event_indicator_ctx,
        folds=_swap_symmetric_folds(study.A_ctx, 5, 17),
    )


def _study(schedule="fixed"):
    i = np.arange(600)
    a = i % 2
    x = (i // 2) % 3
    lost = (a == 1) & (x == 1)
    t = np.ones(len(i))
    j = np.arange(lost.sum())
    if schedule == "continuous":
        t[lost] = 0.53 + 0.04 * j / len(j)
    elif schedule == "staggered":
        t[lost] = 0.5 + (j % 2) / 32
    else:
        t[lost] = 0.5
    return FactualStudy(
        "example",
        "rmst",
        "tabular_only",
        a,
        t,
        3,
        x[:, None].astype(float),
        np.arange(3, dtype=float)[:, None],
        event_indicator_ctx=np.zeros(len(i), dtype=np.int8),
        rmst_horizon=1.0,
    )


@pytest.mark.parametrize("schedule", ["fixed", "staggered", "continuous"])
def test_interior_category_relabel_and_swap(schedule):
    study = _study(schedule)
    level = np.array([7.0, 95.0, -25.0])
    first = _screen(study)
    second = _screen(
        replace(
            study,
            A_ctx=1 - study.A_ctx,
            X_manual_ctx=level[study.X_manual_ctx.astype(int)],
            X_manual_q=level[study.X_manual_q.astype(int)],
        )
    )
    for arm, result in ((1, first), (0, second)):
        (pair,) = result.hits
        hit, mask = pair
        np.testing.assert_array_equal(mask, study.X_manual_ctx[:, 0] == 1)
        assert hit["arm"] == arm and hit["n_withdrawn_by_landmark"] == 100
        assert hit["adjusted_timing_p"] < 0.05
        if schedule == "continuous":
            assert hit["timing_test"] == "continuous_shape_4_ks"
        else:
            assert hit["timing_test"] == "held_out_visit_enrichment"
            assert hit["n_visit_withdrawals"] == 100
            assert hit["visit_folds_required"] == 3
        assert result.warning.tolist() == [False, True, False]
        assert result.diagnostics["query_localized"] == result.warning.tolist()
        assert not any(result.diagnostics["query_ambiguous"])
    assert {**first.hits[0][0], "arm": 0} == second.hits[0][0]


def test_only_the_retained_landmark_localizes_queries():
    study = _study()
    t = study.event_time_ctx.copy()
    t[(study.A_ctx == 1) & (study.X_manual_ctx[:, 0] == 2)] = 0.8
    result = _screen(replace(study, Y_ctx=t, event_time_ctx=t))
    assert result.diagnostics["n_warning_landmarks"] >= 2
    assert len(result.hits) == 1
    assert result.hits[0][0]["landmark_fraction"] == 0.5
    assert result.warning.tolist() == [False, True, False]


def test_unknown_levels_are_ambiguous_and_query_batches_do_not_refit():
    study = _study()
    x = study.X_manual_ctx.copy()
    t = study.event_time_ctx.copy()
    x[np.arange(len(x)) // 6 % 4 == 0] = np.nan
    t[np.isnan(x[:, 0])] = 1.0
    queries = np.array([0, 1, 2, np.nan, -99.0])[:, None]
    study = replace(
        study, Y_ctx=t, event_time_ctx=t, X_manual_ctx=x, X_manual_q=queries, n_q=5
    )
    before = study.input_digest()
    base = _screen(study)
    assert study.input_digest() == before
    assert base.warning.tolist() == [False, True, False, False, True]
    assert base.diagnostics["query_localized"] == [False, True, False, False, False]
    assert base.diagnostics["query_ambiguous"] == [False] * 4 + [True]
    assert base.diagnostics["n_queries_unknown_manual_any_fold"] == 1
    for ids in ([4], [3, 1, 4, 4, 2, 0]):
        other = _screen(replace(study, X_manual_q=queries[ids], n_q=len(ids)))
        assert base.hits[0][0] == other.hits[0][0]
        np.testing.assert_array_equal(base.hits[0][1], other.hits[0][1])
        np.testing.assert_array_equal(base.warning[ids], other.warning)
        for key in ("query_ambiguous", "query_localized", "query_advisory"):
            np.testing.assert_array_equal(
                np.asarray(base.diagnostics[key])[ids], other.diagnostics[key]
            )


def test_missingness_itself_can_define_a_group():
    study = _study()
    ctx, query = study.X_manual_ctx.copy(), study.X_manual_q.copy()
    ctx[ctx == 1] = np.nan
    query[query == 1] = np.nan
    result = _screen(replace(study, X_manual_ctx=ctx, X_manual_q=query))
    assert len(result.hits) == 1
    assert result.warning.tolist() == [False, True, False]
    assert result.warning.tolist() == result.diagnostics["query_localized"]


def test_encoding_uses_only_training_and_is_independent_of_column_order():
    i = np.arange(81)
    x = np.column_stack((i % 5, i % 4, 1.7 * i)).astype(float)
    x[::4, 0] = np.nan
    train = i[:-1]
    z = fs._structured(x, train)
    assert z.shape == (len(x), 5 + 4 + 1 + 1)
    np.testing.assert_array_equal(fs._structured(x[:, [2, 0, 1]], train), z)
    x[-1] = [5.0, -1e20, np.nan]
    zz, missing = fs._manual_design(x, train)
    np.testing.assert_array_equal(zz[train], z[train])
    assert missing[-1].sum() == 10 and not missing[train].any()


def test_scheduled_visits_do_not_invoke_the_continuous_reference(monkeypatch):
    with pytest.raises(ValueError, match="untied"):
        fs._timing_p(np.array([0.4, 0.4]), 0.5)

    def invalid(*args):
        raise AssertionError("A tied calendar cannot be calibrated using continuous KS")

    monkeypatch.setattr(fs, "_timing_p", invalid)
    study = _study()
    assert len(_screen(study).hits) == 1
    # Three shared opportunities across both arms and all baseline groups.
    # One quarter of each group is observed to the horizon.
    t = np.array([0.25, 0.5, 0.75, 1.0])[np.arange(study.n_ctx) // 6 % 4]
    r = _screen(replace(study, Y_ctx=t, event_time_ctx=t))
    assert r.diagnostics["active"] and r.diagnostics["withdrawal_ties"]
    assert not r.hits and not r.warning.any()


def test_shared_calendar_after_different_earlier_attrition():
    # The small group has already lost 160/200. At the second visit
    # 36/40 and 360/400 withdraw, an identical 90% of both risk sets.
    i = np.arange(1200)
    a = i % 2
    group = (i // 2) % 3 == 1
    t = np.ones(len(i))
    t[group & (a == 1)] = np.repeat([0.2, 0.5, 1.0], [160, 36, 4])
    t[~group & (a == 1)] = np.repeat([0.5, 1.0], [360, 40])
    study = FactualStudy(
        "calendar",
        "rmst",
        "tabular_only",
        a,
        t,
        2,
        group[:, None].astype(float),
        np.array([[0.0], [1.0]]),
        event_indicator_ctx=np.zeros(len(i), dtype=np.int8),
        rmst_horizon=1.0,
    )
    result = _screen(study)
    best = result.diagnostics["best_by_arm"]["arm1"]
    assert best["n_visit_withdrawals"] == 36
    assert best["visit_impact_fraction"] == pytest.approx(0.03)
    assert best["censor_survival_at_landmark"] == pytest.approx(0.02)
    assert best["adjusted_timing_p"] > 0.05
    assert not result.hits and not result.warning.any()
    assert not any(result.diagnostics["query_advisory"])


@pytest.mark.parametrize("signal_folds", [2, 3, 5])
def test_held_out_exact_tail_pays_for_cutoffs_and_dependent_folds(signal_folds):
    # Two eligible cutoffs in each 30-person fold. In an informative fold
    # all ten losses occur in the ten highest-risk patients. Other folds
    # have no losses. All ten share the same visit time.
    study = _study()
    i = np.arange(study.n_ctx)
    scores = np.array([0.9, 0.6, 0.1])[i % 30 // 10]
    eligible = i < 150
    lost = eligible & (i % 30 < 10) & (i // 30 < signal_folds)
    data = fs._make_folds(study, (i // 30) % 5)
    p, tails = fs._visit_p(data, scores, 0.9, lost, eligible & ~lost)
    exact = 2 / comb(30, 10)
    assert tails == pytest.approx([exact] * signal_folds + [1.0] * (5 - signal_folds))
    assert p == pytest.approx(exact * 5 / 3 if signal_folds >= 3 else 1.0)
