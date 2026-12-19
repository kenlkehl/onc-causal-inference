"""Ensure research probes train on observed values in the designated rows only."""

import numpy as np
import pytest

from scripts.estimator_lab.writer_retention import reconstruction


def test_held_projection():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(512, 4))
    names = ["primary", "twice", "rare", "constant"]
    raw = np.column_stack((x[:, 0], 2 * x[:, 0], x[:, 3], x[:, 2] * 0))
    raw[::3, :2] = np.nan
    raw[401:, 2] = np.nan
    c = np.arange(320)
    q = np.arange(320, 512)
    refs = list(reconstruction(x, raw, names, c, q))
    assert [r["name"] for r in refs] == names[:2]
    assert min(r["many"] for r in refs) > 0.999
    changed = raw.copy()
    changed[q, 0] = -changed[q, 0]
    alternate = list(reconstruction(x, changed, names, c, q))
    assert alternate[0]["one"] < 0
    assert alternate[1]["one"] == pytest.approx(refs[1]["one"])
    with pytest.raises(ValueError):
        list(reconstruction(x, raw, names, c, c))
    with pytest.raises(ValueError):
        list(reconstruction(x, raw, names, c, np.r_[q, -1]))
