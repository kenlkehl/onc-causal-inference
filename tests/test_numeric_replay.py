import numpy as np
import pytest

from oci.trajectory_learning.observations import Records
from scripts.estimator_lab import numeric_replay as r


def test_align_notes():
    rows = np.array([3, 8, 1])
    order = r.positions(rows, [8, 1, 3])
    assert rows[order].tolist() == [8, 1, 3]
    for bad in ([8, 1], [8, 2, 1], [3, 3, 1]):
        with pytest.raises(ValueError):
            r.positions(rows, bad)
        with pytest.raises(ValueError):
            r.positions(bad, rows)


def test_measurements_with_ties():
    data = [{"b": [(-3, 0), (-3, 4)], "a": [(-1, 55)]}, {}, {"b": [(-1, 1)]}]
    assert r.unpack(Records.from_series(data)) == data


def test_check_availability():
    v = np.zeros((2, 288))
    u = v.copy()
    v[1, 180] = 2.0
    rows = r.agreement(u, v)
    assert rows[2]["channel"] == "numbers" and rows[2]["largest"] == 2
    assert rows[1]["rms"] == 0 and rows[3]["rms"] == 0
    u[0, 0] = np.nan
    with pytest.raises(ValueError):
        r.agreement(u, v)
    v[0, 0] = np.nan
    assert r.agreement(u, v)[0]["rms"] == 0


def test_paired_errors():
    a = np.zeros((2, 2))
    b = np.array([[1, 3], [5, 3]])
    res = r.compare(a, b, a, 2.0)
    assert res["change_arm"] == res["runtime_arm"] == 2.75
    assert res["change_cate"] == 1
    assert res["change_ate"] == res["reference_arm"] == 0.0
    with pytest.raises(ValueError):
        r.compare(a, b[:1], a, 1.0)
