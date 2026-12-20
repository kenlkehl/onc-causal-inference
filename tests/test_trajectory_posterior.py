import time

import numpy as np
import pytest
import torch

from oci.representation_lab import pairing
from oci.representation_lab import trajectory_posterior as tp
from oci.trajectory_learning.observations import Records
from scripts.estimator_lab import trajectory_fit as fitting
from scripts.estimator_lab import trajectory_mentions as cache
from scripts.estimator_lab.confirm_models import digest


def records():
    rng = np.random.default_rng(414)
    return Records.from_series(
        [
            {
                key: [(-2 * j, float(rng.normal())) for j in range(1, 10 + i % 4)]
                for key in ("alpha", "beta", "gamma")
            }
            for i in range(16)
        ]
    )


def test_new_query_cannot_change_previous_paths():
    original = records()
    ref = tp.prepare(original, 12)
    # The extra patient has readings in a new channel and extreme values.
    appended = Records(
        original.n + 1,
        (*original.keys, "rare"),
        np.r_[original.row, [16] * 8],
        np.r_[original.channel, [0] * 4 + [3] * 4],
        np.r_[original.day, [-1, -3, -5, -7] * 2],
        np.r_[original.value, np.arange(8) * 1e10],
    )
    extra = tp.prepare(appended, 12)
    assert ref.keys == extra.keys
    np.testing.assert_allclose(ref.inputs, extra.inputs[:-1], atol=1.0e-7)
    np.testing.assert_array_equal(ref.percentiles, extra.percentiles[:-1])
    net = tp.Reader(hidden=8)
    a, b = tp.predict(net, ref), tp.predict(net, extra)
    for key in a:
        np.testing.assert_allclose(a[key], b[key][:-1], atol=2.0e-6)


def test_calendar_mask_is_shared_across_measurements():
    original = records()
    missing = fitting.thin(original, 10)
    assert 0 < len(missing.row) < len(original.row)
    assert (np.bincount(missing.row) % 3 == 0).all()
    for row, day in set(zip(missing.row, missing.day, strict=True)):
        assert np.sum((missing.day == day) & (missing.row == row)) == 3
    other = fitting.thin(original, 10)
    np.testing.assert_array_equal(other.value, missing.value)


def test_dimensions_invariant_to_multiplicative_units():
    old = records()
    scaled = Records(
        old.n,
        old.keys,
        old.row[::-1],
        old.channel[::-1],
        old.day[::-1] * 10,
        old.value[::-1] * 100 + 300.0,
    )
    a = tp.prepare(old, 12)
    b = tp.prepare(scaled, 12)
    np.testing.assert_allclose(a.inputs, b.inputs, atol=1e-6)
    np.testing.assert_array_equal(a.percentiles, b.percentiles)
    assert a.plugin.shape == (16, 3, 8)
    assert np.all(np.abs(a.plugin) <= 1.0)


def test_missing_channels_are_not_measurements():
    r = records()
    data = tp.prepare(r, 10, keys=("beta", "unrecorded"))
    assert np.isfinite(data.percentiles[:, 0]).all()
    assert np.isnan(data.percentiles[:, 1]).all()
    assert np.all(data.inputs[:, 1] == 0.0)
    y = torch.tensor(data.percentiles)
    logits = torch.zeros((*y.shape, tp.BINS), requires_grad=True)
    loss, kept = tp.score(logits, y)
    assert kept == 16 * tp.WIDTH
    loss.backward()
    assert torch.count_nonzero(logits.grad[:, 1]) == 0
    assert torch.isfinite(loss)


def test_certain_and_uncertain_predictions():
    net = tp.Reader(8)
    for p in net.parameters():
        torch.nn.init.zeros_(p)
    data = tp.prepare(records(), 10)
    z = tp.predict(net, data)
    assert np.allclose(z["soft"], 0.0)
    assert np.allclose(z["rank"], 0.0)
    with torch.no_grad():
        net.net[-1].bias[:: tp.BINS] = 35
    z = tp.predict(net, data)
    np.testing.assert_allclose(z["soft"], -1.0)
    np.testing.assert_allclose(z["hard"], -1.0)
    np.testing.assert_allclose(z["rank"], -0.875)


def test_slices_and_known_dates():
    data = Records.from_series([{"z": [(-1, 22.0), (-1, 43.0)]}, {"z": [(-7, 640.0)]}])
    marked = pairing.Tagged(data, np.array([0.9, 0.8, 0.95]), np.arange(3))
    expected = np.array([200, 101])
    out = cache.pack(marked, expected[::-1], expected)
    np.testing.assert_array_equal(out.value, [640, 22])
    np.testing.assert_array_equal(out.row, [0, 1])
    with pytest.raises(ValueError):
        cache.pack(marked, expected, np.array([101, 105]))
    ix = np.arange(200)
    np.testing.assert_array_equal(cache.selected(ix, 2), np.r_[0:64, 128:192])


def test_monitor_and_recover_historical_epoch(tmp_path):
    cfg = {
        "hidden": 12,
        "epochs": 2,
        "seed": 11,
        "batch": 32,
        "code": {
            p.name: digest(p)
            for p in (fitting.Path(tp.__file__), fitting.Path(fitting.__file__))
        },
    }
    data = tp.prepare(records(), 10)
    x = torch.tensor(data.inputs.reshape(-1, tp.INPUT))
    y = torch.tensor(data.percentiles.reshape(-1, tp.WIDTH))
    out = tmp_path / "model.pt"
    expected = fitting.fit((x, y), (x, y), cfg, out, time.monotonic())
    (tmp_path / "complete").write_text(digest(out))
    net, info = fitting.load(tmp_path)
    assert fitting.evaluate(net, (x, y), 32) == pytest.approx(expected) and info == cfg
    (tmp_path / "complete").write_text("wrong")
    with pytest.raises(ValueError, match="incomplete"):
        fitting.load(tmp_path)
