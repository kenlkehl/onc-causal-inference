import numpy as np
import pandas as pd
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab import writer_eval as test
from scripts.estimator_lab import writer_populations as population


def test_unseen_styles_and_balanced_history_sizes():
    who = np.array(["gemma"] * 129 + ["nemotron"] * 152)
    readers = [population.matched(who, name, 654) for name in population.SOURCES]
    first, second, mixed = readers
    assert not len(np.intersect1d(first, second))
    assert len(first) == len(second) == len(mixed) == 128
    assert np.all(who[first] == "gemma") and np.all(who[second] == "nemotron")
    assert np.sum(who[mixed] == "gemma") == 64
    assert set(mixed).issubset(set(first) | set(second))
    for ids in readers:
        assert len(ids) == len(np.unique(ids))


def test_aligned_labels_and_queried_people():
    who = np.array(["gemma", "nemotron"] * 100)
    by = test.strata(who, n=150, c=52, q=20)
    ix = by["nemotron"][0]
    q = np.r_[by["gemma"][1], by["nemotron"][1]]
    rows = np.arange(200)[:, None]
    a = np.arange(150) // 3 % 2
    y = np.arange(150) + 3.0
    ex = Study(rows[:150], a, y, rows[150:], "rmst", np.arange(150) % 2, 180.0)
    other = test.context(ex, ix, q)
    np.testing.assert_array_equal(other.y, y[ix])
    np.testing.assert_array_equal(other.event, ex.event[ix])
    np.testing.assert_array_equal(other.query[:, 0], q + 150)
    with pytest.raises(ValueError):
        test.strata(who, n=150, c=52, q=26)


def test_comparison_is_paired_and_exposes_both_shifts():
    from itertools import product

    readers = ("recorded", "means", *population.SOURCES)
    triples = product(population.WRITERS, population.WRITERS, readers, range(3), range(5))
    rows = [
        {
            "query": q,
            "context": c,
            "reader": r,
            "index": 1,
            "ot": t,
            "law": l,
            "dvar": t,
            "cvar": l,
            "tvar": 0,
            "group": "indirect",
        }
        for q, c, r, t, l in triples
    ]
    frame = pd.DataFrame(rows)
    result = test.analyze(frame)
    assert len(result) == 300
    assert np.array_equal(result.trained == "context", frame.context == frame.reader)
    assert (result["shift"] == "same").sum() == 150
    with pytest.raises(ValueError):
        test.analyze(frame.iloc[1:])
    frame.loc[0, "dvar"] = 9
    with pytest.raises(ValueError):
        test.analyze(frame)
