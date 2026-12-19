from dataclasses import replace

import numpy as np
import pytest

from oci.representation_lab import number_order as order
from oci.representation_lab.pairing import Tagged
from oci.trajectory_learning.observations import Records


def demo():
    # Includes a class with two entries on one date and a signed measurement.
    return Records(
        3,
        ("a", "b"),
        np.array([0, 1, 0, 1, 1, 2, 0, 0, 2]),
        np.array([0, 0, 0, 0, 1, 0, 1, 1, 0]),
        np.array([-4, -5, -9, -4, -2, -9, -3, -3, -7]),
        np.array([4.0, 8.0, 1.0, 2.0, -4.0, 1.0, 3.0, 7.0, 9.0]),
    )


def test_dated_intervention_and_no_interpatient_exchange():
    m = demo()
    context = np.array([True, True, False])
    changed, meta = order.changed(m, context, min_support=2)
    np.testing.assert_array_equal(changed["reverse"], [1, 2, 4, 8, -4, 9, 3, 7, 1])
    np.testing.assert_array_equal(changed["flat"], [2.5, 5, 2.5, 5, -4, 5, 3, 7, 5])
    assert meta["multiday"] == 3
    for j in range(m.n):
        i = (m.row == j) & (m.channel == 0)
        np.testing.assert_allclose(np.prod(changed["relative"][i]), 8)
        a, b = changed["relative"][i]
        c, d = m.value[i]
        np.testing.assert_allclose(a / b, c / d)
    missing = m.channel == 1
    np.testing.assert_array_equal(changed["relative"][missing], m.value[missing])
    mod = m.value.copy()
    mod[~context[m.row]] *= 10
    again, _ = order.changed(replace(m, value=mod), context, min_support=2)
    np.testing.assert_array_equal(
        again["relative"][context[m.row]], changed["relative"][context[m.row]]
    )


def test_no_untagged_values_changed():
    r = demo()
    amounts = np.repeat(r.value, 2).astype(np.float32)
    tags = Tagged(r, np.ones(len(r.row)), np.arange(0, len(amounts), 2))
    before = amounts.copy()
    values, _ = order.interventions(amounts, tags, np.full(3, True))
    for v in values.values():
        np.testing.assert_array_equal(v[1::2], before[1::2])
    np.testing.assert_array_equal(amounts, before)
    with pytest.raises(ValueError):
        order.interventions(amounts + 1, tags, np.full(3, True))
    with pytest.raises(ValueError):
        order.interventions(
            amounts, replace(tags, index=tags.index[::-1]), np.full(3, True)
        )


def test_empty_tag_set_is_identity():
    ix = np.array([], int)
    m = Records(4, ("a",), ix, ix, ix, ix.astype(float))
    vals = np.array([2.0, 7.0, 93.0])
    out, _ = order.interventions(vals, Tagged(m, np.array([]), ix), np.full(4, True))
    for x in out.values():
        np.testing.assert_array_equal(x, vals)
