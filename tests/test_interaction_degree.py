from itertools import product

import numpy as np
import pytest

from scripts.estimator_lab import interaction_degree as audit


def corners(d):
    return np.array(list(product([-1.0, 1.0], repeat=d)))


def polynomial(d):
    states = corners(d)
    a = np.repeat(states, len(states), axis=0)
    b = np.tile(states, (len(states), 1))
    return np.stack([np.where((j >> np.arange(d)) & 1, b, a) for j in range(2**d)])


def test_exact_functional_order_for_mixed_degrees():
    x, y, z = np.moveaxis(polynomial(3), 2, 0)
    f = 5 + 2 * x + 3 * y * z + 4 * x * y * z
    g = audit.parts(f[:, :, None])
    np.testing.assert_allclose(g.mean(1).ravel(), [4.0, 9.0, 16.0])
    info = audit.quantities(g[:, :, 0])
    assert info["variance"] == 29
    assert info["fraction_3"] == pytest.approx(16 / 29)
    assert np.isnan(audit.quantities(g[:, :, 0] * 0)["fraction_3"])
    rng = np.random.default_rng(117)
    cube = rng.normal(size=(16, 400, 3))
    total = audit.parts(cube).sum(0)
    np.testing.assert_allclose(total, 0.5 * ((cube - cube[::-1]) ** 2).mean(0))
    with pytest.raises(ValueError):
        audit.parts(cube[:11])


def test_full_color_probability_and_formula():
    assert audit.full_probability(3) == 0.0
    assert audit.full_probability(4) == pytest.approx(3 / 32)
    assert 0.8 < audit.full_probability(12) < 1
    bits = np.arange(16)[:, None]
    colors = np.array(list(product(range(4), repeat=4)))
    a = polynomial(4)
    # For each assignment of columns to blocks, map the 16 corners of
    # the block cube to the corresponding corners of the four-variable cube.
    signal = a.prod(2)
    fourth = []
    for row in colors:
        index = (((bits >> row) & 1) * (2 ** np.arange(4))).sum(1)
        val = signal[index]
        contrast = np.array([(-1) ** j.bit_count() for j in range(16)]) @ val
        fourth.append(np.mean(contrast**2) / 16)
    assert np.mean(fourth) == pytest.approx(audit.full_probability(4))
    # The affine sum has no interaction. Bounding a sum can induce one.
    f = a.sum(2)
    np.testing.assert_allclose(audit.parts(f[:, :, None])[-1], 0)
    assert audit.parts(np.clip(f + 0.7, -1.0, 1.0)[:, :, None])[-1].mean() > 0.01


def test_domain_resampling_and_unseen_combinations():
    rng = np.random.default_rng(262)
    data = np.repeat(np.arange(200, dtype=float)[:, None], 78, axis=1)
    grouped = audit.cube(data, 123, rng, audit.CLINICAL)
    assert grouped.shape == (8, 123, 78)
    np.testing.assert_array_equal(grouped[:, :, 0], grouped[:, :, 39])
    np.testing.assert_array_equal(grouped[0, :, 40:], grouped[1, :, 40:])
    assert (grouped[0, :, 0] != grouped[1, :, 0]).any()
    with pytest.raises(ValueError):
        audit.cube(data, 12, rng, "mistake")
    u = rng.random((225, 78))
    for law in ("triple", "rare", "boundary", "many", "link", "common"):
        res = list(audit.evaluate(u, 200, 1, 0, law, 100, 6, audit.RANDOM))
        assert len(res) == 9
        if law in audit.SIMPLE:
            assert (
                max(k["higher_lower"] for k in res if k["channel"] == "effect")
                < 1.0e-16
            )
        if law == "common":
            assert np.isnan(
                [k["fraction_2"] for k in res if k["channel"] == "effect"]
            ).all()
