import numpy as np
import pytest

from oci.note_learning.records import Histories
from scripts.estimator_lab import pooled_input as inp
from scripts.estimator_lab import pooled_studies as simulation


def test_join_preserves_note_order_and_row_identity():
    a = Histories(
        np.array([2, 3, 5, 8]), np.array([0, 2, 3, 4]), np.array([-4, -5, -2]), np.array([0, 1, 3])
    )
    b = Histories(np.array([2, 8]), np.array([0, 2]), np.array([-1]), np.array([0, 1]))
    c = inp.combine([a, b])
    d = c.subset([2, 0, 1])
    np.testing.assert_array_equal(d.tokens, [2, 8, 2, 3, 5, 8])
    np.testing.assert_array_equal(d.patient, [0, 1, 2, 4])
    np.testing.assert_array_equal(d.ptr, [0, 2, 4, 5, 6])
    np.testing.assert_array_equal(d.dates, [-1, -4, -5, -2])
    specs = [(str(i), np.arange(4608) + 10000 * i) for i in range(6)]
    order = inp.partition(specs)
    assert len(np.unique(order)) == inp.LARGE + inp.Q
    assert np.all(order[: inp.LARGE] % 10000 < 4096)
    assert np.all(order[inp.LARGE :] % 10000 >= 4096)


def test_identical_mechanism_on_both_training_sizes():
    rng = np.random.default_rng(531)
    table = rng.normal(size=(654, 44))
    fx = {"notes": rng.normal(size=(654, 25)), "second": rng.normal(size=(654, 52))}
    cases = list(simulation.cases(3, table, fx, 270, 592))
    assert len(cases) == 120
    for i in range(0, len(cases), 4):
        u, b, c, d = cases[i : i + 4]
        for k in [b, c, d]:
            np.testing.assert_array_equal(k.target, u.target)
            np.testing.assert_array_equal(k.study.y[:270], u.study.y)
            np.testing.assert_array_equal(k.study.a[:270], u.study.a)
            if u.study.event is not None:
                np.testing.assert_array_equal(k.study.event[:270], u.study.event)
        diff = u.target[:, 1] - u.target[:, 0]
        if u.labels["degree"] == -1:
            np.testing.assert_allclose(diff, 0)
        elif u.labels["degree"] == 0:
            assert diff.std() < 1.0e-12 and abs(diff.mean()) > 0
        else:
            assert diff.std() > 0
        np.testing.assert_array_equal(c.study.query, u.study.query)
        np.testing.assert_array_equal(d.study.query, b.study.query)


@pytest.mark.parametrize("endpoint", ["binary", "continuous", "rmst"])
def test_conditional_mean_formula(endpoint):
    rng = np.random.default_rng(473)
    a = rng.binomial(1, 0.4, size=100000)
    mean = np.tile([0.29, 0.65], (len(a), 1))
    target, y, event, _, unit = simulation.response(mean, a, endpoint, rng)
    for side in (0, 1):
        sel = a == side
        if event is None:
            assert abs(np.mean(y[sel]) - target[0, side]) < 0.012 * unit
        else:
            from oci.estimator_lab.pseudo import working_response
            from oci.estimator_lab.study import Study

            s = Study(mean, a, y, mean[:2], "rmst", event, unit)
            v, support = working_response(s)
            assert all(support)
            assert abs(v[sel].mean() * unit - target[0, side]) < 0.012 * unit
