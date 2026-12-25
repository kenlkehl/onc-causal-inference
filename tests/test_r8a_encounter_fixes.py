"""Regression and invariance tests for R8A-3 encounter feature and split fixes."""

from __future__ import annotations

import math
import pickle
from dataclasses import replace

import numpy as np
import pytest

from oci.swarm_pipeline.encounter_features import fit_encounter_features
from oci.swarm_pipeline.encounter_splits import EncounterSplits
from oci.swarm_pipeline.schema import PatientEncounter as Visit
from oci.swarm_pipeline.schema import PatientHistory as History
from oci.swarm_pipeline.schema import PatientNote


def _row(*visits: Visit) -> History:
    return History(encounters=visits)


# ---------------------------------------------------------------------------
# (a) R8A-3b: Partial-system missingness separation in default bag / sequence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ("bag", "sequence"))
def test_partial_system_missingness_distinct_from_complete_coding(mode):
    # 4/5 uncoded + 1 I10 vs 5/5 coded + 1 I10 vs 5/5 coded + 5 I10 vs 5/5 uncoded
    days = (-50, -40, -30, -20, -10)
    partial = _row(
        *(Visit(d, "clinic", None, ("99213",)) for d in days[:4]),
        Visit(days[4], "clinic", ("I10",), ("99213",)),
    )
    complete_one = _row(
        *(Visit(d, "clinic", (), ("99213",)) for d in days[:4]),
        Visit(days[4], "clinic", ("I10",), ("99213",)),
    )
    complete_five = _row(
        *(Visit(d, "clinic", ("I10",), ("99213",)) for d in days),
    )
    all_uncoded = _row(
        *(Visit(d, "clinic", None, ("99213",)) for d in days),
    )
    train = (partial, complete_one, complete_five, all_uncoded) * 4
    fit = fit_encounter_features(train, mode=mode)
    meta = fit.vocabulary_metadata()
    i10_slot = next(k for k, v in meta.items() if v == ("icd", "I10"))
    col_i10 = fit.names.index(f"encounter__bag__{i10_slot}")
    col_vdx = fit.names.index("encounter__bag__visit_diagnoses")

    raw = fit.support_values((partial, complete_one, complete_five, all_uncoded))
    # 4/5 uncoded + 1 I10 scales by 5/1 -> log1p(5.0); 5/5 coded + 1 I10 -> log1p(1.0)
    assert raw[0, col_i10] == pytest.approx(math.log1p(5.0), rel=0, abs=1e-15)
    assert raw[1, col_i10] == pytest.approx(math.log1p(1.0), rel=0, abs=1e-15)
    assert raw[2, col_i10] == pytest.approx(math.log1p(5.0), rel=0, abs=1e-15)
    assert np.isnan(raw[3, col_i10])

    # Visit-level diagnosis burden scales identically and stays bit-exact when complete.
    assert raw[0, col_vdx] == pytest.approx(math.log1p(5.0), rel=0, abs=1e-15)
    assert raw[1, col_vdx] == pytest.approx(math.log1p(1.0), rel=0, abs=1e-15)
    assert raw[2, col_vdx] == pytest.approx(math.log1p(5.0), rel=0, abs=1e-15)
    assert np.isnan(raw[3, col_vdx])

    # Transformed bag columns cleanly separate partial vs complete coding.
    bag_cols = [j for j, g in enumerate(fit.groups) if g == "bag"]
    z = fit.transform((partial, complete_one, all_uncoded))
    assert z[0, col_i10] > z[1, col_i10]
    assert np.any(z[0, bag_cols] != z[1, bag_cols])
    assert z[2, col_i10] == 0.0


def test_partial_system_missingness_scales_setting_cpt_and_icd3():
    days = (-40, -30, -20, -10)
    partial = _row(
        Visit(days[0], None, None, None),
        Visit(days[1], None, None, None),
        Visit(days[2], None, None, None),
        Visit(days[3], "ed", ("J84.1",), ("71046",)),
    )
    complete = _row(
        Visit(days[0], "clinic", (), ()),
        Visit(days[1], "clinic", (), ()),
        Visit(days[2], "clinic", (), ()),
        Visit(days[3], "ed", ("J84.1",), ("71046",)),
    )
    variant = _row(
        Visit(days[0], "clinic", ("J84.9",), ()),
        Visit(days[1], "clinic", (), ()),
        Visit(days[2], "clinic", (), ()),
        Visit(days[3], "clinic", (), ()),
    )
    fit = fit_encounter_features((partial, complete, variant) * 4, mode="bag")
    meta = fit.vocabulary_metadata()
    raw = fit.support_values((partial, complete))
    for target in (("setting", "ed"), ("icd", "J841"), ("cpt", "71046"), ("icd3", "J84")):
        slot = next(k for k, v in meta.items() if v == target)
        col = fit.names.index(f"encounter__bag__{slot}")
        assert raw[0, col] == pytest.approx(math.log1p(4.0), rel=0, abs=1e-15)
        assert raw[1, col] == pytest.approx(math.log1p(1.0), rel=0, abs=1e-15)


# ---------------------------------------------------------------------------
# (b) R8A-3e: Unseen query capture-state detection on EncounterSplits
# ---------------------------------------------------------------------------


def test_unseen_query_feed_mask_detects_ctx_missing_zero_query_missing_twenty():
    pop = _row(Visit(-5, "clinic", ("I10",), ("99213",)))
    ctx = (pop,) * 40
    query = (History(),) * 20
    splits = EncounterSplits("sequence", ctx, query, len(ctx), len(query))

    mask = splits.unseen_query_feed_mask()
    states = splits.unseen_query_feed_states()
    assert mask.shape == (20,)
    assert mask.dtype == np.bool_
    assert np.all(mask)
    assert states == {"missing": 20}

    # Exact 6-key report contract unchanged.
    rep = splits.report()
    assert set(rep) == {
        "context",
        "query",
        "mode",
        "diagnostic_widths",
        "folds",
        "inactive_reason",
    }

    # Read-only guarantee: mutating returned objects cannot affect internal state.
    mask[:] = False
    states["missing"] = 0
    assert np.all(splits.unseen_query_feed_mask())
    assert splits.unseen_query_feed_states() == {"missing": 20}


def test_unseen_query_feed_mask_mixed_states_and_none_histories():
    pop = _row(Visit(-5, "clinic", ("I10",), ("99213",)))
    emp = _row()
    mis = History()

    # Context has populated + empty, no missing -> flags only missing query rows.
    ctx = (pop,) * 15 + (emp,) * 5
    query = (pop, mis, emp, mis, pop, mis)
    splits = EncounterSplits("bag", ctx, query, len(ctx), len(query))
    np.testing.assert_array_equal(
        splits.unseen_query_feed_mask(),
        np.array([False, True, False, True, False, True], dtype=bool),
    )
    assert splits.unseen_query_feed_states() == {"missing": 3}

    # Context has only populated -> flags both missing and empty query rows.
    splits2 = EncounterSplits("presence", (pop,) * 20, query, 20, len(query))
    np.testing.assert_array_equal(
        splits2.unseen_query_feed_mask(),
        np.array([False, True, True, True, False, True], dtype=bool),
    )
    assert splits2.unseen_query_feed_states() == {"missing": 3, "empty": 1}

    # All three states present in context -> no query rows flagged.
    ctx_all = (pop,) * 10 + (emp,) * 5 + (mis,) * 5
    splits3 = EncounterSplits("sequence", ctx_all, query, len(ctx_all), len(query))
    assert not np.any(splits3.unseen_query_feed_mask())
    assert splits3.unseen_query_feed_states() == {}

    # query=None with n_q=7 treats all 7 query rows as missing.
    splits_none = EncounterSplits("sequence", (pop,) * 10, None, 10, 7)
    mask_none = splits_none.unseen_query_feed_mask()
    assert mask_none.shape == (7,) and mask_none.dtype == np.bool_ and np.all(mask_none)
    assert splits_none.unseen_query_feed_states() == {"missing": 7}

    # Works identically even when mode="off".
    splits_off = EncounterSplits("off", (pop,) * 10, (mis,) * 4, 10, 4)
    assert np.all(splits_off.unseen_query_feed_mask())
    assert splits_off.unseen_query_feed_states() == {"missing": 4}


# ---------------------------------------------------------------------------
# (c) R8A-3f: vocabulary_metadata() cross-fold code mapping
# ---------------------------------------------------------------------------


def test_vocabulary_metadata_cross_fold_mapping_and_immutability():
    fold0 = (
        *(_row(Visit(-5, "clinic", ("I10",), ("99213",))) for _ in range(12)),
        *(_row(Visit(-5, "clinic", ("E11.9",), ("99214",))) for _ in range(6)),
    )
    fold1 = (
        *(_row(Visit(-5, "clinic", ("E11.9",), ("99214",))) for _ in range(12)),
        *(_row(Visit(-5, "clinic", ("I10",), ("99213",))) for _ in range(6)),
    )
    m0 = fit_encounter_features(fold0, mode="sequence")
    m1 = fit_encounter_features(fold1, mode="sequence")

    meta0 = m0.vocabulary_metadata()
    meta1 = m1.vocabulary_metadata()
    assert list(meta0.items()) == [
        (f"{('setting', 'icd', 'cpt', 'icd3')[src]}_{j:02d}", (("setting", "icd", "cpt", "icd3")[src], code))
        for j, (src, code) in enumerate(m0._terms)
    ]
    # Names never leak raw codes; metadata reveals cross-fold slot swap.
    assert not any("I10" in name or "E119" in name for name in m0.names)
    icd_slots_0 = [(k, v) for k, v in meta0.items() if v[0] == "icd"]
    icd_slots_1 = [(k, v) for k, v in meta1.items() if v[0] == "icd"]
    assert icd_slots_0[0][1] == ("icd", "I10")
    assert icd_slots_1[0][1] == ("icd", "E119")

    # Mutating returned metadata does not mutate the map.
    meta0.clear()
    assert len(m0.vocabulary_metadata()) == len(m0._terms)

    # Inactive / presence maps return empty metadata.
    assert fit_encounter_features(fold0, mode="off").vocabulary_metadata() == {}
    assert fit_encounter_features(fold0, mode="presence").vocabulary_metadata() == {}


# ---------------------------------------------------------------------------
# (d) rich=True upgrades: rare codes, winter_policy, balance_training, lag,
#     pairwise recency ordering, observed-day continuity, and invariances
# ---------------------------------------------------------------------------


def test_rich_preserves_rare_6pct_c3490_behind_25_routine_icds():
    rng = np.random.default_rng(9001)
    n = 300
    routine_icds = [f"Z{i:02d}.0" for i in range(25)]
    routine_cpts = [f"992{i:02d}" for i in range(12)]
    settings = ("clinic", "ed", "inpatient", "lab")

    # Give the 25 routine ICDs smoothly graded prevalences from ~15% to ~65% plus
    # 3 low-prevalence routine codes at ~3% so the default cap=20 (6 ICD quota)
    # starves 6% C34.90, while rich=True (cap=64) preserves it cleanly.
    probs = np.linspace(0.65, 0.15, len(routine_icds))
    histories = []
    has_c3490 = np.zeros(n, dtype=bool)
    has_c3490[:18] = True  # exact 6.0% prevalence
    for i in range(n):
        dxs = [
            code for code, p in zip(routine_icds, probs, strict=True) if rng.random() < p
        ]
        if i < 9:
            dxs.append("Z90.0")  # 3.0%
        if 9 <= i < 18:
            dxs.append("Z91.0")  # 3.0%
        if has_c3490[i]:
            dxs.append("C34.90")
        procs = tuple(str(x) for x in rng.choice(routine_cpts, size=3, replace=False))
        histories.append(
            _row(
                Visit(-20, settings[i % len(settings)], tuple(dxs), procs),
                Visit(-5, settings[(i + 1) % len(settings)], tuple(dxs[:4]), procs[:2]),
            )
        )
    train = tuple(histories)

    default_fit = fit_encounter_features(train, mode="bag", rich=False)
    rich_fit = fit_encounter_features(train, mode="bag", rich=True)

    # Default cap=20 starves 6% C34.90 behind 25 routine ICDs; rich=True keeps it!
    assert len(default_fit._terms) <= 20
    assert ("icd", "C3490") not in default_fit.vocabulary_metadata().values()
    assert len(rich_fit._terms) > 20
    assert ("icd", "C3490") in rich_fit.vocabulary_metadata().values()

    slot = next(
        k for k, v in rich_fit.vocabulary_metadata().items() if v == ("icd", "C3490")
    )
    col = rich_fit.names.index(f"encounter__bag__{slot}")
    z = rich_fit.transform(train)[:, col]
    assert np.all(z[has_c3490] > 0.0)
    assert np.all(z[~has_c3490] < 0.0)

    # Even behind 50 routine ICDs + 30 routine CPTs (> 64 total), prevalence spread
    # keeps 6% C34.90 while a single prolific patient's solo code is still rejected.
    many_icds = [f"M{i:02d}.0" for i in range(50)]
    many_cpts = [f"800{i:02d}" for i in range(30)]
    crowded = []
    for i in range(n):
        dxs = [str(x) for x in rng.choice(many_icds, size=18, replace=False)]
        if has_c3490[i]:
            dxs.append("C34.90")
        procs = tuple(str(x) for x in rng.choice(many_cpts, size=10, replace=False))
        crowded.append(_row(Visit(-10, "clinic", tuple(dxs), procs)))
    prolific = _row(*(Visit(-d, "clinic", ("R99.9",), ("SOLO1",)) for d in range(1, 201)))
    crowded_fit = fit_encounter_features(tuple(crowded) + (prolific,), mode="bag", rich=True)
    assert len(crowded_fit._terms) <= 64
    assert ("icd", "C3490") in crowded_fit.vocabulary_metadata().values()
    assert ("cpt", "SOLO1") not in crowded_fit.vocabulary_metadata().values()
    assert ("icd", "R999") not in crowded_fit.vocabulary_metadata().values()


def test_rich_breaks_winter_policy_day_minus100_vs_minus80_collision():
    # Identical visit counts (4), distinct days (4), span (-200..-5), last (-5),
    # prior (-10), within_30d (2/4), bags, mean midranks, last age (-10) of X,
    # and adjacent overlap! Only the second-most-recent visit of X differs: -100 vs -80.
    pat_100 = _row(
        Visit(-200, "clinic", ("Y10",), ("99213",)),
        Visit(-100, "clinic", ("X10",), ("99213",)),
        Visit(-10, "clinic", ("X10",), ("99213",)),
        Visit(-5, "clinic", ("Z10",), ("99213",)),
    )
    pat_80 = _row(
        Visit(-200, "clinic", ("Y10",), ("99213",)),
        Visit(-80, "clinic", ("X10",), ("99213",)),
        Visit(-10, "clinic", ("X10",), ("99213",)),
        Visit(-5, "clinic", ("Z10",), ("99213",)),
    )
    train = (pat_100, pat_80) * 12

    default_fit = fit_encounter_features(train, mode="sequence", rich=False)
    assert default_fit.names == ()

    rich_fit = fit_encounter_features(train, mode="sequence", rich=True)
    meta = rich_fit.vocabulary_metadata()
    x_slot = next(k for k, v in meta.items() if v == ("icd", "X10"))
    col_w90 = rich_fit.names.index(f"encounter__sequence__w90_{x_slot}")
    col_age2 = rich_fit.names.index(f"encounter__sequence__age2_{x_slot}")

    raw = rich_fit.support_values((pat_100, pat_80))
    assert raw[0, col_w90] == pytest.approx(math.log1p(1.0), rel=0, abs=1e-15)
    assert raw[1, col_w90] == pytest.approx(math.log1p(2.0), rel=0, abs=1e-15)
    assert raw[0, col_age2] == pytest.approx(math.log1p(100.0), rel=0, abs=1e-15)
    assert raw[1, col_age2] == pytest.approx(math.log1p(80.0), rel=0, abs=1e-15)

    z = rich_fit.transform((pat_100, pat_80))
    assert z[0, col_w90] != z[1, col_w90]
    assert z[0, col_age2] != z[1, col_age2]


def test_rich_breaks_balance_training_within_visit_dx_proc_pairing_collision():
    # Part 1: Co-occurring within visit vs separated (+118d / -119d) with identical
    # per-code bags, per-day sets, and marginal timing on matched days.
    paired_same_visit = _row(
        Visit(-120, "clinic", ("M17",), ("97110",)),
        Visit(-120, "clinic", ("I10",), ("99213",)),
        Visit(-1, "clinic", ("I10",), ("99213",)),
    )
    separated_visits = _row(
        Visit(-120, "clinic", ("M17",), ("99213",)),
        Visit(-120, "clinic", ("I10",), ("97110",)),
        Visit(-1, "clinic", ("I10",), ("99213",)),
    )
    train1 = (paired_same_visit, separated_visits) * 12

    default_fit1 = fit_encounter_features(train1, mode="sequence", rich=False)
    assert default_fit1.names == ()

    rich_bag1 = fit_encounter_features(train1, mode="bag", rich=True)
    meta1 = rich_bag1.vocabulary_metadata()
    p_slot = next(k for k, v in meta1.items() if v == ("icd_cpt_pair", "M17|97110"))
    col_pair = rich_bag1.names.index(f"encounter__bag__{p_slot}")
    raw1 = rich_bag1.support_values((paired_same_visit, separated_visits))
    assert raw1[0, col_pair] == pytest.approx(math.log1p(1.0), rel=0, abs=1e-15)
    assert raw1[1, col_pair] == pytest.approx(0.0, rel=0, abs=1e-15)
    assert np.any(np.diff(rich_bag1.transform((paired_same_visit, separated_visits)), axis=0))

    # Part 2: Even when total pair counts match, pair recency breaks -120 vs -1 swap!
    early_pair = _row(
        Visit(-120, "clinic", ("M17",), ("97110",)),
        Visit(-120, "clinic", ("I10",), ("99213",)),
        Visit(-1, "clinic", ("M17",), ("99213",)),
        Visit(-1, "clinic", ("I10",), ("97110",)),
    )
    recent_pair = _row(
        Visit(-120, "clinic", ("M17",), ("99213",)),
        Visit(-120, "clinic", ("I10",), ("97110",)),
        Visit(-1, "clinic", ("M17",), ("97110",)),
        Visit(-1, "clinic", ("I10",), ("99213",)),
    )
    train2 = (early_pair, recent_pair) * 12
    assert fit_encounter_features(train2, mode="sequence", rich=False).names == ()
    assert fit_encounter_features(train2, mode="bag", rich=True).names == ()

    rich_seq2 = fit_encounter_features(train2, mode="sequence", rich=True)
    meta2 = rich_seq2.vocabulary_metadata()
    p_slot2 = next(k for k, v in meta2.items() if v == ("icd_cpt_pair", "M17|97110"))
    col_pair_age = rich_seq2.names.index(f"encounter__sequence__age_{p_slot2}")
    raw2 = rich_seq2.support_values((early_pair, recent_pair))
    assert raw2[0, col_pair_age] == pytest.approx(math.log1p(120.0), rel=0, abs=1e-15)
    assert raw2[1, col_pair_age] == pytest.approx(math.log1p(1.0), rel=0, abs=1e-15)


def test_rich_captures_available_day_reporting_lag_in_presence():
    no_lag = _row(
        Visit(-30, "clinic", ("I10",), ("99213",), available_day=None),
        Visit(-10, "clinic", ("I10",), ("99213",), available_day=-10.0),
    )
    short_lag = _row(
        Visit(-30, "clinic", ("I10",), ("99213",), available_day=-26.0),  # lag 4
        Visit(-10, "clinic", ("I10",), ("99213",), available_day=-10.0),  # lag 0
    )
    long_lag = _row(
        Visit(-30, "clinic", ("I10",), ("99213",), available_day=-16.0),  # lag 14
        Visit(-10, "clinic", ("I10",), ("99213",), available_day=0.0),  # lag 10
    )
    train = (no_lag, short_lag, long_lag) * 8

    # Default (rich=False) ignores available_day (backward contract).
    assert fit_encounter_features(train, mode="sequence", rich=False).names == ()

    # rich=True exposes all four lag features in the presence tier.
    fit = fit_encounter_features(train, mode="presence", rich=True)
    expected_names = (
        "encounter__presence__mean_lag",
        "encounter__presence__max_lag",
        "encounter__presence__frac_lag_gt_7d",
        "encounter__presence__any_lag_gt_0",
    )
    assert fit.names == expected_names
    raw = fit.support_values((no_lag, short_lag, long_lag))
    np.testing.assert_allclose(
        raw[0], [math.log1p(0.0), math.log1p(0.0), 0.0, 0.0], rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(
        raw[1], [math.log1p(2.0), math.log1p(4.0), 0.0, 1.0], rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(
        raw[2], [math.log1p(12.0), math.log1p(14.0), 1.0, 1.0], rtol=0, atol=1e-15
    )
    assert np.unique(fit.transform((no_lag, short_lag, long_lag)), axis=0).shape[0] == 3


def test_rich_pairwise_recency_ordering_indicators():
    a_after_b = _row(
        Visit(-40, "clinic", ("M17",), ("20610",)),
        Visit(-5, "clinic", ("M17",), ("97110",)),
    )
    b_after_a = _row(
        Visit(-40, "clinic", ("M17",), ("97110",)),
        Visit(-5, "clinic", ("M17",), ("20610",)),
    )
    same_day = _row(
        Visit(-20, "clinic", ("M17",), ("20610", "97110")),
    )
    missing_one = _row(
        Visit(-10, "clinic", ("M17",), ("97110",)),
    )
    train = (a_after_b, b_after_a, same_day, missing_one) * 8
    fit = fit_encounter_features(train, mode="sequence", rich=True)
    meta = fit.vocabulary_metadata()
    slot_20610 = next(k for k, v in meta.items() if v == ("cpt", "20610"))
    slot_97110 = next(k for k, v in meta.items() if v == ("cpt", "97110"))
    idx_20610 = int(slot_20610.split("_")[1])
    idx_97110 = int(slot_97110.split("_")[1])
    if idx_20610 < idx_97110:
        col = fit.names.index(f"encounter__sequence__after_{slot_20610}_{slot_97110}")
        expected = [0.0, 1.0, 0.5]
    else:
        col = fit.names.index(f"encounter__sequence__after_{slot_97110}_{slot_20610}")
        expected = [1.0, 0.0, 0.5]

    raw = fit.support_values((a_after_b, b_after_a, same_day, missing_one))[:, col]
    np.testing.assert_allclose(raw[:3], expected, rtol=0, atol=1e-15)
    assert np.isnan(raw[3])


def test_rich_observed_adjacent_bridges_uncoded_lab_visit_without_breaking_adjacent():
    same_bridged = _row(
        Visit(-10, "clinic", ("I10",), ("99213",)),
        Visit(-5, "lab", None, None),
        Visit(-1, "clinic", ("I10",), ("99213",)),
    )
    diff_bridged = _row(
        Visit(-10, "clinic", ("I10",), ("99213",)),
        Visit(-5, "lab", None, None),
        Visit(-1, "clinic", ("E11",), ("99214",)),
    )
    explicit_empty_middle = _row(
        Visit(-10, "clinic", ("I10",), ("99213",)),
        Visit(-5, "lab", (), ()),
        Visit(-1, "clinic", ("I10",), ("99213",)),
    )
    no_gap_same = _row(
        Visit(-10, "clinic", ("I10",), ("99213",)),
        Visit(-1, "clinic", ("I10",), ("99213",)),
    )
    no_gap_diff = _row(
        Visit(-10, "clinic", ("I10",), ("99213",)),
        Visit(-1, "clinic", ("E11",), ("99214",)),
    )
    train = (same_bridged, diff_bridged, explicit_empty_middle, no_gap_same, no_gap_diff) * 6
    fit = fit_encounter_features(train, mode="sequence", rich=True)

    col_adj_icd = fit.names.index("encounter__sequence__adjacent_icd")
    col_adj_cpt = fit.names.index("encounter__sequence__adjacent_cpt")
    col_obs_icd = fit.names.index("encounter__sequence__observed_adjacent_icd")
    col_obs_cpt = fit.names.index("encounter__sequence__observed_adjacent_cpt")

    raw = fit.support_values((same_bridged, diff_bridged, explicit_empty_middle))
    # Default adjacent_icd/cpt still NEVER bridge None visits.
    assert np.isnan(raw[0, col_adj_icd])
    assert np.isnan(raw[0, col_adj_cpt])
    assert np.isnan(raw[1, col_adj_icd])
    assert np.isnan(raw[1, col_adj_cpt])
    # observed_adjacent_icd/cpt cleanly bridges None visits and distinguishes 1.0 vs 0.0.
    assert raw[0, col_obs_icd] == pytest.approx(1.0, rel=0, abs=1e-15)
    assert raw[0, col_obs_cpt] == pytest.approx(1.0, rel=0, abs=1e-15)
    assert raw[1, col_obs_icd] == pytest.approx(0.0, rel=0, abs=1e-15)
    assert raw[1, col_obs_cpt] == pytest.approx(0.0, rel=0, abs=1e-15)
    # Explicitly observed empty () day resets continuity rather than being skipped.
    assert np.isnan(raw[2, col_obs_icd])
    assert np.isnan(raw[2, col_obs_cpt])


def test_rich_strict_invariances_prefixes_ties_batch_determinism_and_splits():
    rng = np.random.default_rng(7731)
    rows = []
    for i in range(180):
        if i % 19 == 0:
            rows.append(History())
            continue
        if i % 17 == 0:
            rows.append(_row())
            continue
        visits = []
        for day in (-150, -95, -20, -20, -4):
            lag = float(rng.choice((0, 0, 3, 12)))
            avail = None if lag == 0 else min(0.0, day + lag)
            setting = None if rng.random() < 0.15 else f"ward{rng.integers(4)}"
            icd = (
                None
                if rng.random() < 0.15
                else tuple(f"F{k:02d}.{k % 3}" for k in rng.integers(15, size=3))
            )
            cpt = (
                None
                if rng.random() < 0.15
                else tuple(f"{k:05d}" for k in rng.integers(12, size=3))
            )
            visits.append(Visit(day, setting, icd, cpt, available_day=avail))
        rows.append(_row(*visits))
    train = tuple(rows)

    # 1. Exact cumulative mode prefix nesting: off < presence < bag < sequence
    prior_names: tuple[str, ...] = ()
    prior_mat = np.zeros((len(train), 0))
    for mode in ("off", "presence", "bag", "sequence"):
        fit = fit_encounter_features(train, mode=mode, rich=True)
        assert fit.names[: len(prior_names)] == prior_names
        assert fit.groups[len(prior_names) :] == (mode,) * (
            len(fit.names) - len(prior_names)
        )
        assert len(set(fit.names)) == len(fit.names)
        mat = fit.transform(train)
        assert mat.dtype == np.float64 and mat.flags.c_contiguous
        assert np.all(np.isfinite(mat))
        if mat.size:
            assert np.max(np.abs(mat)) <= 6.0
        np.testing.assert_array_equal(mat[:, : len(prior_names)], prior_mat)
        prior_names, prior_mat = fit.names, mat

    full = fit_encounter_features(train, mode="sequence", rich=True)
    for group, limit in (("presence", 6.0), ("bag", 8.0), ("sequence", 8.0)):
        idx = np.array(full.groups) == group
        assert prior_mat[:, idx].var(axis=0).sum() <= limit + 1e-10

    # 2. Presence cannot read coded content even when rich=True.
    pfit = fit_encounter_features(train, mode="presence", rich=True)
    h1 = _row(Visit(-12, "alpha", ("A01.0",), ("10001",), available_day=-2.0))
    h2 = _row(Visit(-12, "omega", ("Z99.9", "K20.1"), ("99999",), available_day=-2.0))
    np.testing.assert_array_equal(pfit.transform((h1,)), pfit.transform((h2,)))

    # 3. Visit-order, tie-order, intra-visit code-order & duplication invariance.
    equivalent = tuple(
        h
        if not h.encounters
        else _row(
            *(
                replace(
                    v,
                    icd10cm=(
                        None
                        if v.icd10cm is None
                        else v.icd10cm[::-1] + v.icd10cm[:1]
                    ),
                    cpt=None if v.cpt is None else v.cpt[::-1] + v.cpt[:1],
                )
                for v in reversed(h.encounters)
            )
        )
        for h in train
    )
    for mode in ("presence", "bag", "sequence"):
        f_orig = fit_encounter_features(train, mode=mode, rich=True)
        f_equiv = fit_encounter_features(equivalent, mode=mode, rich=True)
        assert f_orig == f_equiv
        np.testing.assert_array_equal(
            f_orig.support_values(train), f_orig.support_values(equivalent)
        )
        np.testing.assert_array_equal(
            f_orig.transform(train), f_orig.transform(equivalent)
        )

    # 3b. bag columns (terms + within-visit pairs) with rich=True ignore visit-date
    #     permutations; when missingness doesn't vary by visit, the full bag map matches.
    no_avail = tuple(
        h
        if not h.encounters
        else _row(*(replace(v, available_day=None) for v in h.encounters))
        for h in train
    )
    permuted_dates = tuple(
        h
        if not h.encounters
        else _row(
            *(
                replace(v, day=other.day)
                for v, other in zip(h.encounters, reversed(h.encounters), strict=True)
            )
        )
        for h in no_avail
    )
    f_bag_na = fit_encounter_features(no_avail, mode="bag", rich=True)
    f_bag_pd = fit_encounter_features(permuted_dates, mode="bag", rich=True)
    assert f_bag_na._terms == f_bag_pd._terms
    assert f_bag_na._pairs == f_bag_pd._pairs
    bag_cols = [j for j, g in enumerate(f_bag_na.groups) if g == "bag"]
    assert [f_bag_na.names[j] for j in bag_cols] == [
        f_bag_pd.names[j] for j in range(len(f_bag_pd.names)) if f_bag_pd.groups[j] == "bag"
    ]
    np.testing.assert_array_equal(
        f_bag_na.transform(no_avail)[:, bag_cols],
        f_bag_na.transform(permuted_dates)[:, bag_cols],
    )
    complete_no_avail = tuple(
        _row(
            *(
                Visit(
                    day,
                    f"ward{rng.integers(4)}",
                    tuple(f"F{k:02d}.0" for k in rng.integers(12, size=3)),
                    tuple(f"{k:05d}" for k in rng.integers(10, size=3)),
                )
                for day in (-150, -95, -20, -20, -4)
            )
        )
        for _ in range(80)
    )
    complete_perm = tuple(
        _row(
            *(
                replace(v, day=other.day)
                for v, other in zip(h.encounters, reversed(h.encounters), strict=True)
            )
        )
        for h in complete_no_avail
    )
    f_cbag = fit_encounter_features(complete_no_avail, mode="bag", rich=True)
    assert f_cbag == fit_encounter_features(complete_perm, mode="bag", rich=True)
    np.testing.assert_array_equal(
        f_cbag.transform(complete_no_avail), f_cbag.transform(complete_perm)
    )
    f_seq_na = fit_encounter_features(no_avail, mode="sequence", rich=True)
    assert np.any(f_seq_na.transform(no_avail) != f_seq_na.transform(permuted_dates))

    # 4. Training row-order invariance & determinism & pickle round-trip.
    rev = fit_encounter_features(train[::-1], mode="sequence", rich=True)
    assert rev._terms == full._terms
    assert rev._pairs == full._pairs
    assert rev.vocabulary_metadata() == full.vocabulary_metadata()
    np.testing.assert_allclose(rev.transform(train), full.transform(train), rtol=0, atol=1e-12)

    saved = pickle.dumps(full)
    # 5. Query-batch independence & extreme timestamps with available_day=0.
    query = train[5]
    changed_notes = replace(query, notes=(PatientNote(-3, "progress", "unrelated"),))
    extreme = _row(
        Visit(-np.finfo(float).max, "new", ("Q10",), ("99999",), available_day=0.0),
        Visit(-np.finfo(float).max, "new", ("Q10",), ("99999",), available_day=0.0),
    )
    batch = (extreme,) * 15 + (changed_notes,) + train[:20] + (query,)
    out = full.transform(batch)
    assert out.dtype == np.float64 and out.flags.c_contiguous
    assert np.all(np.isfinite(out)) and np.max(np.abs(out)) <= 6.0
    np.testing.assert_array_equal(out[15], full.transform((query,))[0])
    np.testing.assert_array_equal(out[-1], out[15])
    assert full.transform(()).shape == (0, len(full.names))
    assert pickle.dumps(full) == saved

    # 6. EncounterSplits propagates rich & max_terms through outer and nested folds
    #    and never leaks query histories into fitted maps.
    ctx, q_rows = train[:140], train[140:]
    splits = EncounterSplits(
        "sequence", ctx, q_rows, len(ctx), len(q_rows), rich=True, max_terms=32
    )
    splits.prepare_diagnostics()
    assert splits.diagnostics is not None
    assert any("__w90_" in name for name in splits.diagnostics[0].names)
    tr = np.arange(100)
    va = np.arange(100, 140)
    views, local = splits.outer(0, tr, va)
    assert views is not None and local is not None
    inner_tr, inner_va = local.pair(np.arange(70), np.arange(70, 100))
    assert inner_tr.values.shape[0] == 70 and inner_va.values.shape[0] == 30
    assert any("__w90_" in name for name in inner_tr.names)

    # Replacing every query patient with novel codes cannot change any context/fold view.
    novel_q = (_row(Visit(-1, "mars", ("Q99.9",), ("99998",), available_day=0.0)),) * len(q_rows)
    splits_alt = EncounterSplits(
        "sequence", ctx, novel_q, len(ctx), len(novel_q), rich=True, max_terms=32
    )
    splits_alt.prepare_diagnostics()
    assert splits_alt.diagnostics is not None
    np.testing.assert_array_equal(
        splits_alt.diagnostics[0].values, splits.diagnostics[0].values
    )
    views_alt, local_alt = splits_alt.outer(0, tr, va)
    assert views_alt is not None and local_alt is not None
    np.testing.assert_array_equal(views_alt[0].values, views[0].values)
    np.testing.assert_array_equal(views_alt[1].values, views[1].values)
    inner_tr_alt, inner_va_alt = local_alt.pair(np.arange(70), np.arange(70, 100))
    np.testing.assert_array_equal(inner_tr_alt.values, inner_tr.values)
    np.testing.assert_array_equal(inner_va_alt.values, inner_va.values)
    # Exact 6-key report contract preserved.
    assert set(splits.report()) == {
        "context",
        "query",
        "mode",
        "diagnostic_widths",
        "folds",
        "inactive_reason",
    }

    # 7. Argument validation on fit_encounter_features and EncounterSplits.
    for bad_rich in ("yes", 1, None):
        with pytest.raises(ValueError, match="rich"):
            fit_encounter_features(train, mode="bag", rich=bad_rich)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="rich"):
            EncounterSplits("bag", ctx, q_rows, len(ctx), len(q_rows), rich=bad_rich)  # type: ignore[arg-type]
    for bad_cap in (0, -5, True, 12.5):
        with pytest.raises(ValueError, match="max_terms"):
            fit_encounter_features(train, mode="bag", max_terms=bad_cap)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="max_terms"):
            EncounterSplits("bag", ctx, q_rows, len(ctx), len(q_rows), max_terms=bad_cap)  # type: ignore[arg-type]
