from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab import space_transfer as panel
from scripts.estimator_lab.development import Example


def test_store_restore_factual_and_scoring(tmp_path):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(65, 4))
    s = Study(x[:40], np.arange(40) % 2, rng.normal(size=40), x[40:], "continuous")

    def small(d, device):
        assert not hasattr(d, "target") and isinstance(d, Study)
        assert not np.array_equal(d.query, s.query)
        return {"narrow": d.query[:, :2], "curved": d.query[:, 2:]}

    out = panel.compute(s, "cpu", fit=small)
    loc = tmp_path / "entry.json"
    key = (1, 0, "example")
    panel.store(loc, key, "frozen", out)
    with pytest.raises(ValueError):
        panel.read(loc, (2, 1, "example"), "frozen")
    values = panel.read(loc, key, "frozen")
    np.testing.assert_array_equal(values["narrow"], s.query[:, :2])
    np.testing.assert_array_equal(values["curved"], s.query[:, 2:])
    obs = SimpleNamespace(target=rng.normal(size=(25, 2)), unit=2.0)
    reference = np.zeros((25, 2))
    cases = []
    for loc, sub in zip(
        panel.base.SPLITS, (slice(None, 9), slice(9, None)), strict=True
    ):
        ex = Example(replace(s, query=s.query[sub]), obs.target[sub], obs.unit, {})
        cases.append(
            {"origin": loc, "method": "x", **panel.metrics.score(reference[sub], ex)}
        )
    split = SimpleNamespace(internal=9)
    rows = panel.paired(cases, split, s, "x", obs, values)
    assert len(rows) == 6
    with_half = panel.paired(cases, split, s, "x", obs, values, reference)
    assert len(with_half) == 10
    with pytest.raises(AssertionError):
        panel.paired(cases, split, s, "x", obs, values, reference + 2)
