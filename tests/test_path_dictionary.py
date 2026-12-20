from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from oci.representation_lab import path_dictionary as tree
from oci.representation_lab.random_curves import Curve
from oci.trajectory_learning.observations import Records


def test_tree_dynamic_program_matches_brute_force():
    rng = np.random.default_rng(557)
    nodes = tree.hierarchy(rng.dirichlet(np.ones(5), 7))
    values = rng.normal(0.3, 1, len(nodes))
    valid = []
    for r in range(5):
        for mask in combinations(range(len(nodes)), r):
            leaves = [k for j in mask for k in nodes[j].leaves]
            if len(set(leaves)) == len(leaves):
                valid.append((sum(values[j] for j in mask), mask))
    answer, taken = tree.best_cut(nodes, values, 4)
    assert answer == pytest.approx(max(valid)[0])
    assert set(taken) == set(max(valid)[1])
    assert tree.best_cut(nodes, -np.ones(len(values)), 4) == (0.0, ())
    with pytest.raises(ValueError):
        tree.hierarchy(np.ones((3, 4)))


def test_rank_one_prediction_drops_the_entire_date():
    obs = Records.from_series(
        [{"x": [(-8, 4), (-5, 5), (-2, 8), (-5, 13)]}, {"x": [(-1, 4)]}]
    )
    r, t, x, index = tree.dated(obs.row, obs.day, obs.value)
    np.testing.assert_allclose(x[index], [4, 9, 8, 9, 4])
    curve = Curve(
        np.arange(-10, 0),
        5.0,
        2.0,
        np.array([0.35, 0.2, -0.3]),
        np.diag([2.0, 0.6, 0.1]),
        0.2,
    )
    estimated = tree.leave_day(curve, r, t, x, 2)
    design = tree.grid_features(curve.grid, t)
    for j in range(len(x)):
        use = (np.arange(len(x)) != j) & (r == r[j])
        d = design[use]
        pri = np.linalg.inv(curve.covariance)
        y = (x[use] - curve.center) / curve.scale
        beta = np.linalg.solve(
            pri + d.T @ d / curve.variance, pri @ curve.mean + d.T @ y / curve.variance
        )
        assert estimated[j] == pytest.approx(
            curve.center + curve.scale * (design[j] @ beta)
        )


def test_compression_held_patients_and_aliases():
    rng = np.random.default_rng(234)
    n = 180
    series = []
    for a, b in rng.normal(size=(n, 2)):
        series.append(
            {
                "A": [(-14, 5 + a), (-8, 5 + a), (-2, 5 + a)],
                "B": [(-13, 5 + a), (-7, 5 + a), (-1, 5 + a)],
                "C": [(-i, 34 + b) for i in range(1, 9)],
                "D": [(-i, 80.0) for i in range(1, 9)],
            }
        )
    records = Records.from_series(series)
    p = np.array(
        [[0.8, 0.1, 0.1], [0.79, 0.10, 0.11], [0.01, 0.9, 0.09], [0.01, 0.01, 0.98]]
    )
    values, owner, summary = tree.compress(records, p, 150, 2)
    assert owner[0] == owner[1] >= 0 and owner[2] >= 0 and owner[2] != owner[0]
    assert summary["gain"] > summary["leaves_only"]
    y = records.value.copy()
    y[records.row > 160] += 200
    z, new, diag = tree.compress(replace(records, value=y), p, 150, 2)
    np.testing.assert_array_equal(new, owner)
    np.testing.assert_allclose(z[:161], values[:161], equal_nan=True)
    assert summary == diag
    ix = rng.permutation(len(y))
    shuffled = Records(
        n,
        records.keys,
        records.row[ix],
        records.channel[ix],
        records.day[ix],
        records.value[ix],
    )
    fixed, new, diag = tree.compress(shuffled, p, 150, 2)
    np.testing.assert_allclose(values, fixed, equal_nan=True)
    assert summary == diag
