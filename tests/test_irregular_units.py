"""What coherent changes in units should preserve, and what they cannot fix."""

import numpy as np

from oci.representation_lab.irregular_basis import Basis
from oci.trajectory_learning.observations import Records


def test_coherent_affine_value_and_elapsed_time_units():
    rng = np.random.default_rng(366)
    n = 240
    k = 3
    row = np.repeat(np.arange(n), k * 12)
    channel = np.tile(np.repeat(np.arange(k), 12), n)
    day = -rng.integers(0, 720, len(row)).astype(float)
    y = rng.normal(size=len(row)) + np.repeat(rng.normal(size=n * k), 12)
    obs = Records(n, ("x", "z", "a"), row, channel, day, y)
    scale = np.array([0.23, 32.0, 12.5])[channel]
    offset = np.array([18.0, 0.0, -75.0])[channel]
    shifted = Records(n, obs.keys, row, channel, day / 7, scale * y + offset)
    a = Basis.fit(obs, 180).transform(obs, rank=6, counts=True)
    b = Basis.fit(shifted, 180).transform(shifted, rank=6, counts=True)
    np.testing.assert_allclose(a, b, rtol=1.0e-7, atol=1.0e-8)
    # If a new site alone switches units, context-only normalization cannot
    # identify that scale conversion from individual values.
    other = Records(
        n, obs.keys, row, channel, day, np.where(row < 180, y, scale * y + offset)
    )
    c = Basis.fit(other, 180).transform(other, rank=6, counts=True)
    np.testing.assert_array_equal(a[:180], c[:180])
    assert np.abs(a[180:] - c[180:]).mean() > 0.5
