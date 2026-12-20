import numpy as np
import pytest

from oci.representation_lab import irregular_basis as fp
from oci.trajectory_learning.observations import Records


def test_exact_integrals_and_energy():
    r = np.array([2, 2, 2, 3, 5, 5, 5, 5])
    t = np.array([-4.0, -3.0, 0.0, -3.0, -10.0, -3.0, -2.0, 0.0])
    y = np.array([1.0, 4.0, 7.0, -10.0, 2.0, -1.0, 6.0, 0.0])
    i, x, e, n = fp.grid(r, t, y, 4, "both")
    np.testing.assert_array_equal(i, [2, 3, 5])
    np.testing.assert_array_equal(n, [3, 1, 4])
    np.testing.assert_allclose(x[0], [1, 3, 5, 7, 2.5, 4, 5.5, 7])
    np.testing.assert_allclose(x[1], -10)
    np.testing.assert_allclose(x[2, :4], [2, -1, 6, 0])
    np.testing.assert_allclose(e, [3, np.nan, np.sqrt(94 / 3)])
    for length in (2, 5, 9, 17, 25, 256):
        _, z, _, _ = fp.grid(r, t, y, length, "both")
        np.testing.assert_allclose(z[:, :length].mean(1), [4, -10, 1.75])
        np.testing.assert_allclose(z[:, length:].mean(1), x[:, 4:].mean(1))


def rows():
    rng = np.random.default_rng(4213)
    return [
        {
            key: list(
                zip(
                    np.arange(-8, 0),
                    rng.normal(size=8) + a + np.arange(8) * b,
                    strict=True,
                )
            )
            for key, a, b in (
                ("A", rng.normal(), rng.normal()),
                ("B", rng.normal(), rng.normal()),
            )
        }
        for _ in range(90)
    ]


@pytest.mark.parametrize("clock", ["both", "calendar", "visit"])
def test_context_fit_independent_of_new_measurements(clock):
    people = rows()
    old = Records.from_series(people[:60])
    new = Records.from_series(
        [{"B": list(reversed(r["B"])), "A": r["A"]} for r in people[60:]]
    )
    all_rows = Records.from_series(people + [{"C": [(-4, 500), (-1, 300)]}, {}])
    a = fp.Basis.fit(old, 60, clock=clock)
    b = fp.Basis.fit(all_rows, 60, clock=clock)
    assert [x.key for x in a.modes] == ["A", "B"]
    for k, m in zip(a.modes, b.modes, strict=True):
        np.testing.assert_array_equal(k.axes, m.axes)
        np.testing.assert_array_equal(k.mean, m.mean)
    out = b.transform(all_rows, rank=6, counts=True)
    assert out.shape == (92, 16)
    np.testing.assert_allclose(out[:60], a.transform(old, rank=6, counts=True))
    np.testing.assert_allclose(out[60:90], a.transform(new, rank=6, counts=True))
    assert np.isnan(out[-2:]).all()
    one = Records.from_series([people[67]])
    np.testing.assert_allclose(a.transform(one), b.transform(new)[7:8])
    np.testing.assert_allclose(a.transform(one), out[67:68, [0, 1, 2, 6, 8, 9, 10, 14]])
    np.testing.assert_allclose(out[:90, 7], np.log(9))


def test_same_day_replay_and_short_histories():
    people = rows()
    old = Records.from_series(people)
    model = fp.Basis.fit(old, 90)
    obs = Records.from_series(
        [{"A": [(-1, 2), (-1, -10000)]}, {"B": [(-9, 7), (-8, 3)]}]
    )
    z = model.transform(obs, np.array([0.99, 0.80, 0.81, 0.87]))
    a = Records.from_series([{"A": [(-1, 2)]}])
    np.testing.assert_allclose(z[:1], model.transform(a))
    assert np.isfinite(z[0, :3]).all() and np.isnan(z[0, 3:]).all()
    assert np.isnan(z[1, :4]).all() and np.isfinite(z[1, 4:]).all()
    b = Records.from_series([{}])
    assert np.isnan(model.transform(b)).all()
    for kw in ({"clock": "bad"}, {"size": 0}, {"limit": 0}, {"minimum": 0}):
        with pytest.raises(ValueError):
            fp.Basis.fit(old, 90, **kw)
    with pytest.raises(ValueError):
        model.transform(old, rank=9)
    with pytest.raises(ValueError):
        fp.Basis.fit(obs, 2)
