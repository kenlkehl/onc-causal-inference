import json

import numpy as np
import pytest

from scripts.estimator_lab import pooled_replay as panel


def test_align_rows_and_no_cohort_specific_values(tmp_path):
    rng = np.random.default_rng(9)
    groups = [("a", np.arange(5)), ("b", np.arange(5, 11))]
    expected = rng.permutation(11)
    for key, rows in groups:
        for directory, cols in [
            ("recorded", {"view_shared": 80, "view_series": 64}),
            ("width15/pfn/values", {"view_pfn": 80}),
            ("width15/masked/values", {"view_masked": 80}),
        ]:
            folder = tmp_path / directory / "develop"
            folder.mkdir(parents=True, exist_ok=True)
            features = {k: np.tile(rows[:, None], (1, w)) for k, w in cols.items()}
            identity = json.dumps({"map": directory})
            np.savez(
                folder / (key + ".npz"),
                identity=identity,
                group="develop",
                rows=rows,
                **features,
            )
    values, source = panel.read(tmp_path, groups, expected)
    assert len(source) == 6
    assert tuple(values) == panel.OPTIONS
    for v in values.values():
        np.testing.assert_array_equal(v, np.tile(expected[:, None], (1, v.shape[1])))
    with pytest.raises(ValueError):
        panel.read(tmp_path, groups, np.r_[expected, 0])
    with pytest.raises(ValueError):
        panel.read(tmp_path, groups, np.r_[expected, 12])


def test_nested_context_and_validation_order():
    x = np.random.default_rng(30).normal(size=(1000, 35))
    views = {"probe": x[:, :12]}
    for i in [0, 1]:
        data = list(panel.pooled_studies.cases(i, x, views, 200, 700))
        assert len(data) == 60
        for a, b in zip(data[::2], data[1::2], strict=True):
            np.testing.assert_array_equal(a.study.x, b.study.x[:200])
            np.testing.assert_array_equal(a.study.a, b.study.a[:200])
            np.testing.assert_array_equal(a.study.y, b.study.y[:200])
            np.testing.assert_array_equal(a.study.query, b.study.query)
            np.testing.assert_array_equal(a.target, b.target)
            record = dict(
                scale=b.labels["scale"],
                **panel.metrics.score(np.zeros_like(b.target), b),
            )
            panel.same(a, record)
            with pytest.raises(AssertionError):
                panel.same(a, {**record, "tvar": record["tvar"] + 0.2})
