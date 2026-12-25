"""Invariants of the fold-local encounter map on invented records."""

import pickle
from dataclasses import replace

import numpy as np
import pytest

from oci.swarm_pipeline.encounter_features import (
    ENCOUNTER_MODES,
    fit_encounter_features,
)
from oci.swarm_pipeline.schema import PatientEncounter as Visit
from oci.swarm_pipeline.schema import PatientHistory as History
from oci.swarm_pipeline.schema import PatientNote


def _row(*visits):
    return History(encounters=visits)


def _records():
    return (
        History(),
        _row(),
        _row(Visit(-3)),
        _row(Visit(-3, "bay", (), ())),
        _row(Visit(-8, "desk", ("F12.0",), ()), Visit(-2, "bay", ("W",), ("005",))),
        _row(Visit(-8, "bay", ("W",), ("005",)), Visit(-2, "desk", ("F12.5",), ())),
        _row(
            Visit(-10, "desk", None, ("72",)),
            Visit(-40, None, ("F12.0", "W"), ()),
            Visit(-10, "hall", ("F12.5",), None),
        ),
    )


@pytest.mark.parametrize("mode", sorted(ENCOUNTER_MODES))
def test_all_feeds_missing_in_training_never_activates(mode):
    for train in ((), (History(),) * 4):
        fitted = fit_encounter_features(train, mode=mode)
        assert fitted.names == fitted.groups == ()
        assert fitted.transform(_records()).shape == (len(_records()), 0)
        assert fitted.support_values(_records()).shape == (len(_records()), 0)
    assert fit_encounter_features(_records(), mode="off").names == ()
    with pytest.raises(ValueError, match="encounter mode"):
        fit_encounter_features(_records(), mode="unspecified")


def test_absent_empty_and_partial_availability_are_distinct():
    missing = Visit(-8)
    empty = Visit(-8, None, (), ())
    rows = (
        History(),
        _row(),
        _row(missing),
        _row(empty),
        _row(replace(missing, cpt=())),
        _row(replace(missing, icd10cm=())),
        _row(replace(empty, setting="bay")),
        _row(empty, replace(missing, day=-1)),
        _row(missing, replace(empty, day=-1)),
    )
    fit = fit_encounter_features(rows, mode="presence")
    assert np.unique(fit.transform(rows), axis=0).shape[0] == len(rows)
    # When no visit has an observed system, its content is neutral. An
    # explicitly observed empty list is a known zero in the count channel.
    train = (History(), _row(missing), _row(empty), _row(Visit(-5, icd10cm=("X",))))
    fit = fit_encounter_features(train, mode="sequence")
    col = fit.names.index("encounter__bag__diagnoses")
    raw = fit.support_values(train)
    assert raw.shape == (len(train), len(fit.names))
    np.testing.assert_array_equal(raw[:2, col], np.nan)
    assert raw[2, col] == 0 < raw[3, col]
    actual = fit.transform(train)[:, col]
    np.testing.assert_array_equal(actual[:2], 0.0)
    assert actual[2] < 0 < actual[3]


def test_mode_prefixes_match_exactly_and_presence_cannot_read_coded_content():
    train = _records() * 23
    q = (History(), _row(Visit(-2, "abc", ("A.1",), ("3",))), _row())
    prior = ()
    previous = np.zeros((len(train + q), 0))
    for mode in ("off", "presence", "bag", "sequence"):
        fit = fit_encounter_features(train, mode=mode)
        assert fit.names[: len(prior)] == prior
        assert fit.groups[len(prior) :] == (mode,) * (len(fit.names) - len(prior))
        assert len(set(fit.names)) == len(fit.names)
        actual = fit.transform(train + q)
        if mode != "off":
            assert actual.shape[1] > previous.shape[1]
        np.testing.assert_array_equal(actual[:, : len(prior)], previous)
        prior, previous = fit.names, actual
    alternate = _row(Visit(-2, "different", ("G", "H", "I"), ("4", "6")))
    presence = fit_encounter_features(train, mode="presence")
    np.testing.assert_array_equal(
        presence.transform((q[1],)), presence.transform((alternate,))
    )


@pytest.mark.parametrize("source", ("setting", "icd10cm", "cpt"))
def test_order_adds_information_after_identical_bag_and_last_dates(source):
    def history(tokens):
        def visit(t, token):
            return Visit(t, **{source: token if source == "setting" else (token,)})

        return _row(
            *(
                visit(t, x)
                for t, x in zip(range(-10 * len(tokens), 0, 10), tokens, strict=True)
            )
        )

    # Match counts, last dates and adjacent overlap. Only order differs.
    rows = (history("BAAABBBA"), history("BBBAAABA"))
    for mode in ("presence", "bag"):
        assert not fit_encounter_features(rows, mode=mode).names
    seq = fit_encounter_features(rows, mode="sequence")
    assert seq.names and all("__order_" in name for name in seq.names)
    assert not any("__age_" in name for name in seq.names)
    assert np.any(np.diff(seq.transform(rows), axis=0))

    # Both terms have the same average ordinal position. Latest age differs.
    rows = (history("ABBA"), history("BAAB"))
    seq = fit_encounter_features(rows, mode="sequence")
    assert any("__age_" in name for name in seq.names)
    assert not any("__order_" in name for name in seq.names)


def test_no_tie_order_no_intra_visit_multiplicity_but_separate_visits_count():
    a = Visit(-1, "bay", ("h10.07", "K91", "H1007"), ("07", "08", "07"))
    b = Visit(-1, "desk", ("J",), ())
    c = Visit(-3, None, ("H1008",), None)
    original = _row(a, b, c)
    revised = _row(
        c,
        b,
        replace(a, icd10cm=("k91", "H1007"), cpt=("08", "07"), available_day=0),
    )
    more = _row(a, a, c)
    train = _records() + (original, more) * 4
    for mode in ("presence", "bag", "sequence"):
        fit = fit_encounter_features(train, mode=mode)
        assert fit == fit_encounter_features(
            _records() + (revised, more) * 4, mode=mode
        )
        rows = fit.transform((original, revised, more))
        np.testing.assert_array_equal(rows[0], rows[1])
        if mode != "presence":
            mask = np.array(
                [name.startswith("encounter__bag__icd_") for name in fit.names]
            )
            assert np.any(rows[0, mask] != rows[2, mask])
    same_day = (_row(a, b), _row(b, a), _row(a, a), _row(b, b))
    fit = fit_encounter_features(same_day, mode="sequence")
    assert "sequence" not in fit.groups


def test_systems_leading_zeros_and_training_only_categories():
    train = (
        _row(Visit(-1, icd10cm=("013",), cpt=("13",))),
        _row(Visit(-1, icd10cm=("13",), cpt=("013",))),
        _row(Visit(-1, icd10cm=("013",), cpt=("013",))),
        _row(Visit(-1, icd10cm=("J84.5",))),
        _row(Visit(-1, icd10cm=("J84.7",))),
    )
    fit = fit_encounter_features(train, mode="bag")
    assert np.unique(fit.transform(train[:3]), axis=0).shape[0] == 3
    # Unseen exact descendants can share a supported diagnosis prefix.
    unseen = (_row(Visit(-1, icd10cm=("j84.8",))), _row(Visit(-1, icd10cm=("NEW",))))
    cols = np.array(["__icd3_" in name for name in fit.names])
    assert np.any(np.diff(fit.transform(unseen)[:, cols], axis=0))


def test_frozen_map_never_uses_other_rows_or_non_encounter_inputs():
    train = _records() * 30
    fit = fit_encounter_features(train, mode="sequence")
    saved = pickle.dumps(fit)
    query = train[-1]
    changed = replace(query, notes=(PatientNote(-2, "demo", "unrelated"),))
    distraction = _row(Visit(-np.finfo(float).max, "new", ("Q",), ("N",)))
    batch = (distraction,) * 39 + (changed,) + train + (query,)
    multi = fit.transform(batch)
    assert multi.dtype == np.float64 and multi.flags.c_contiguous
    assert np.all(np.isfinite(multi)) and np.max(np.abs(multi)) <= 6.0
    assert fit.transform(()).shape == (0, len(fit.names))
    np.testing.assert_array_equal(multi[39], fit.transform((query,))[0])
    np.testing.assert_array_equal(multi[-1], multi[39])
    np.testing.assert_array_equal(multi[40:-1], fit.transform(train))
    assert pickle.dumps(fit) == saved
    assert fit == fit_encounter_features(train, mode="sequence")


def test_vocabulary_is_bounded_and_a_single_patient_cannot_buy_support():
    rows = tuple(
        _row(
            Visit(
                -2,
                f"bay{i % 8}",
                (f"G{i % 10}",),
                tuple(f"code{i}x{j}" for j in range(50)),
            ),
            Visit(-1, f"bay{i % 5}", (f"F{i % 8}",), (f"X{i % 11}",)),
        )
        for i in range(600)
    )
    prolific = _row(*(Visit(-i, cpt=("solo",)) for i in range(1_000)))
    fit = fit_encounter_features(rows + (prolific,), mode="sequence")
    assert len(fit.names) <= 92
    assert len(fit._terms) <= 20
    assert not any(t.startswith("CODE") or t == "SOLO" for _, t in fit._terms)


def test_partial_history_position_and_intraday_order():
    def history(missing):
        return _row(
            *(Visit(i - 4, "room", None if i == missing else (), ()) for i in range(4))
        )

    rows = (history(0), history(1))
    fit = fit_encounter_features(rows, mode="presence")
    # Same count of missing and empty fields, same latest state.
    assert fit.names
    assert all("__position_" in name for name in fit.names)
    assert np.any(np.diff(fit.transform(rows), axis=0))


def test_adjacent_day_overlap_sees_identical_mean_rank_count_and_last_age():
    def history(pattern):
        return _row(*(Visit(i - 6, icd10cm=(x,)) for i, x in enumerate(pattern)))

    rows = (history("ABBAAB"), history("BAABAB"))
    fit = fit_encounter_features(rows, mode="sequence")
    assert fit.names == ("encounter__sequence__adjacent_icd",)
    np.testing.assert_allclose(fit.support_values(rows)[:, 0], [0.4, 0.2])
    # Never bridge a day whose content was unavailable.
    missing = _row(Visit(-3, icd10cm=("A",)), Visit(-2), Visit(-1, icd10cm=("A",)))
    assert np.isnan(fit.support_values((missing,))[0, 0])


def test_cumulative_order_is_present_after_prevalence_screen_and_variance_cap():
    rng = np.random.default_rng(3807)
    rows = tuple(
        _row(
            *(
                Visit(
                    -int(rng.integers(400)),
                    None if rng.random() < 0.3 else f"ward{rng.integers(6)}",
                    None if rng.random() < 0.2 else (f"F{rng.integers(40):02d}",),
                    () if rng.random() < 0.2 else (f"P{rng.integers(20)}",),
                )
                for _ in range(int(rng.integers(3, 9)))
            )
        )
        for _ in range(256)
    )
    full = fit_encounter_features(rows, mode="sequence")
    assert len(full._terms) == 16
    matrix = full.transform(rows)
    reverse = fit_encounter_features(rows[::-1], mode="sequence")
    assert reverse._terms == full._terms
    np.testing.assert_allclose(reverse.transform(rows), matrix, rtol=0, atol=1e-12)
    for group, limit in (("presence", 6), ("bag", 8), ("sequence", 8)):
        smaller = fit_encounter_features(rows, mode=group)
        np.testing.assert_array_equal(
            smaller.transform(rows), matrix[:, : len(smaller.names)]
        )
        idx = np.array(full.groups) == group
        assert matrix[:, idx].var(axis=0).sum() <= limit + 1e-10


def test_prevalence_selection_and_bag_ignore_record_order_and_billing_position():
    rng = np.random.default_rng(315)
    train = tuple(
        _row(
            *(
                Visit(
                    day,
                    f"ward{rng.integers(4)}",
                    tuple(f"F{k:02d}.0" for k in rng.integers(40, size=4)),
                    tuple(f"{k:03d}" for k in rng.integers(30, size=5)),
                )
                for day in (-25, -15, -15, -1)
            )
        )
        for _ in range(160)
    )
    equivalent = tuple(
        _row(
            *(
                replace(
                    v,
                    icd10cm=v.icd10cm[::-1] + v.icd10cm[:1],
                    cpt=v.cpt[1:] + v.cpt[:1],
                )
                for v in reversed(h.encounters)
            )
        )
        for h in train
    )
    permuted_dates = tuple(
        _row(
            *(
                replace(v, day=other.day)
                for v, other in zip(h.encounters, reversed(h.encounters), strict=True)
            )
        )
        for h in train
    )
    for mode in ("presence", "bag", "sequence"):
        fit = fit_encounter_features(train, mode=mode)
        assert fit == fit_encounter_features(equivalent, mode=mode)
        np.testing.assert_array_equal(
            fit.support_values(train), fit.support_values(equivalent)
        )
        if mode == "sequence":
            assert np.any(fit.transform(train) != fit.transform(permuted_dates))
        else:
            assert fit == fit_encounter_features(permuted_dates, mode=mode)
            np.testing.assert_array_equal(
                fit.transform(train), fit.transform(permuted_dates)
            )
