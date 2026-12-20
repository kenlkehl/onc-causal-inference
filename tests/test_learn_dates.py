import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oci.representation_lab import hidden_dates as dates
from oci.representation_lab import streams
from scripts.estimator_lab import learn_dates as driver


def test_patient_selection_is_by_person_with_no_overlapping_partitions():
    groups = [(str(i), np.arange(i * 100, (i + 1) * 100)) for i in range(3)]
    shuffled = np.random.default_rng(6).permutation(300)
    a, b = driver.patient_indices(groups, shuffled)
    assert (len(a), len(b)) == (255, 30) and not np.intersect1d(a, b).size
    train, val = driver.patient_indices(groups, shuffled[::2])
    np.testing.assert_array_equal(shuffled[a[a % 2 == 0]], shuffled[::2][train])
    np.testing.assert_array_equal(shuffled[b[b % 2 == 0]], shuffled[::2][val])
    np.testing.assert_array_equal(driver.subset(np.arange(30), 2, 8), np.r_[0:8, 16:24])
    with pytest.raises(ValueError):
        driver.patient_indices(groups, np.r_[0, 0, 12])
    with pytest.raises(ValueError):
        driver.patient_indices(groups, np.r_[0, 1, 301])


def test_schedule_and_masking_passes_only_the_shown_data():
    r = np.random.default_rng(56)
    n = 12
    data = SimpleNamespace(
        patient=streams.stops(np.full(n, 5)),
        rows=np.arange(n),
        days=np.tile([-9, -5, -4, -4, 0], n).astype(float),
        values=r.normal(size=n * 5).astype(np.float32),
        chunks=np.ones((n * 5, 384), np.float16),
        anchors=np.ones((n * 5, 384), np.float16),
        chunk_ptr=np.arange(n * 5 + 1),
        mention_ptr=np.arange(n * 5 + 1),
    )
    times = dates.Dates.identify(data)
    targets = r.normal(size=(len(times.clock), 4)).astype(np.float32)
    args = SimpleNamespace(batch=8, device="cpu", bf16=False)
    expected = times.split(data.rows, np.random.default_rng(6))[0][0]

    class Inspect(torch.nn.Module):
        def forward(self, x):
            self.seen = x
            return torch.zeros(len(x.lengths), 3, 4)

    net = Inspect()
    outputs = driver.step(
        args, net, data, times, targets, data.rows, np.random.default_rng(6)
    )
    np.testing.assert_array_equal(
        net.seen.days, data.days[dates.members(times.note, expected)[0]]
    )
    assert outputs.shape == (4,)
    a = driver.assess(args, net, data, times, targets, data.rows)
    b = driver.assess(args, net, data, times, targets, data.rows)
    assert a == b and a["people"] == n
    assert a["zero"] == a["shuffle"] == a["reader"]
    assert a["occurrence"] == pytest.approx(np.log(2))
    o = np.arange(19)
    np.testing.assert_array_equal(np.concatenate(list(driver.part_indices(o, 6))), o)
    assert min(map(len, driver.part_indices(o, 6))) >= 2


def test_held_task_files_are_bound_to_the_context(tmp_path):
    path = tmp_path / "jobs.npz"
    spec = {"days": 5}
    kwargs = {
        "targets": np.zeros((5, dates.SLOTS)),
        "keys": np.arange(dates.SLOTS),
        "quantiles": np.zeros((dates.SLOTS, 256)),
        "meta": json.dumps(spec),
    }
    np.savez(path, **kwargs)
    y, _ = driver.read_targets(path, spec)
    assert len(y) == 5
    with pytest.raises(ValueError):
        driver.read_targets(path, {"days": 6})
    np.savez(path, **kwargs, treatment=np.ones(5))
    with pytest.raises(ValueError):
        driver.read_targets(path, spec)
    kwargs["quantiles"][0, -1] = -5.0
    np.savez(path, **kwargs)
    with pytest.raises(ValueError):
        driver.read_targets(path, spec)
