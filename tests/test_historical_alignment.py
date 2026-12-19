"""Channel and patient identifiers are for joining dated data only."""

import numpy as np
import pytest

from oci.representation_lab import cross_records
from oci.trajectory_learning.observations import Records
from scripts.estimator_lab.reader_features import assembled, save


def trial(shift=0, renamed=False):
    rng = np.random.default_rng(318)
    streams = []
    dates = []
    for k in range(2):
        batch = []
        time = []
        counts = []
        for i in range(150):
            n = int(rng.integers(1, 8))
            d = np.sort(-rng.integers(1, 300, size=n).astype(float))
            time.extend(d)
            counts.append(n)
            x = rng.normal(0, 1, size=n) + k
            y = rng.random(size=n) > 0.5
            if i >= 120:
                x += shift
            series = {
                "c" if renamed else "a": list(zip(d, x, strict=True)),
                "h" if renamed else "b": list(zip(d, y.astype(float), strict=True)),
            }
            if i >= 120:
                series["held only"] = [(-1.0, float(i))]
            batch.append(series)
        streams.append(Records.from_series(batch))
        dates.append(cross_records.cadence(np.r_[0, np.cumsum(counts)], np.array(time)))
    idx = np.r_[0:120, 150:270]
    task = cross_records.build(streams, dates, idx, min_people=2, count=8)
    return task, idx


def test_targets_use_only_anonymous_training_channels():
    baseline, idx = trial()
    shift, _ = trial(400.0)
    renamed, _ = trial(renamed=True)
    assert all(k != "held only" for k, _ in baseline.tasks)
    assert baseline.tasks == shift.tasks
    assert baseline.data.shape == (300, 8)
    np.testing.assert_allclose(baseline.data[idx], shift.data[idx])
    np.testing.assert_allclose(baseline.data, renamed.data)
    assert not np.allclose(baseline.data[120:150], shift.data[120:150])
    with pytest.raises(ValueError):
        cross_records.cadence(np.array([0, 1]), np.array([1.0]))


def test_independent_measurements_discount_redundant_channels():
    rng = np.random.default_rng(167)
    x = rng.normal(size=(200, 2))
    z = np.column_stack((x, x[:, 1], x[:, 1] + x[:, 0], x[:, 1] * 0.5))
    selected = cross_records.independent(z, np.arange(150), 5)
    assert len(selected) == 2
    assert np.linalg.matrix_rank(z[:, selected]) == 2


def test_cached_fusion_alignment(tmp_path):
    rng = np.random.default_rng(123)
    words = rng.normal(size=(12, 144))
    values = rng.normal(size=(12, 64))
    x = assembled(words, values)
    np.testing.assert_array_equal(
        words, np.column_stack((x["view_shared"], x["view_local"]))
    )
    dest = tmp_path / "matrix.npz"
    rows = np.arange(12)
    save(dest, {"id": 12}, rows, "develop", x)
    save(dest, {"id": 12}, rows, "develop", x)
    with pytest.raises(ValueError):
        save(dest, {"id": 14}, rows, "develop", x)
    with pytest.raises(AssertionError):
        save(dest, {"id": 12}, rows[::-1], "develop", x)
    with pytest.raises(ValueError):
        assembled(words, values[:, 1:])
