"""Direct checks of time alignment, chance correction and clean evaluation boundaries."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oci.representation_lab import window_evidence as evidence
from oci.trajectory_learning.observations import Records


def test_expected_score_and_informative_cases():
    q = torch.tensor([0.2, 0.5, 0.9], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([0.2, 0.8, 1.0], dtype=torch.float64)
    p = torch.tensor([0.5, 0.5, 0.9], dtype=torch.float64)
    y = p + (1 - p) * b
    loss = evidence.objective(q[None], y[None], b[None])
    loss.backward()
    torch.testing.assert_close(q.grad, 2 * (q - p) * (1 - b))
    assert q.grad[-1] == 0
    with pytest.raises(ValueError, match="aligned"):
        evidence.objective(q, y, b)


def test_chance_visits_and_alignment():
    # Four visits out of order, near the two ends of a seven-day window.
    records = Records.from_series(
        [
            {"k": [(-10, 102), (-7, 150), (-40, 97)], "u": [(-3, 101), (-3, 100)]},
            {"k": [(-3, 100), (-6, 180)], "u": [(-10, 4)]},
            {"k": [(-2, 999)]},
        ]
    )
    keys = ("k", "u", "extra")
    cdf = evidence.cdf(records, np.array([True, True, False]), keys)
    np.testing.assert_array_equal(cdf[0], [97, 100, 102, 150, 180])
    assert 999 not in cdf[0]
    rows = np.array([1, 0, 2, 0])
    days = np.array([-3, -3, -10, -7.0])
    v = np.array([100, 100, 101, 95])
    exact, hit, b = evidence.aligned(
        rows, days, v, records, keys, cdf, evidence.Window()
    )
    np.testing.assert_equal(exact, [[1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]])
    np.testing.assert_equal(hit, [[1, 0, 0], [1, 1, 0], [0, 0, 0], [0, 0, 0]])
    np.testing.assert_allclose(
        b[:2], [[1 - 0.6**2, 2 / 3, 0], [1 - 0.6**2, 1 - (1 / 3) ** 2, 0]]
    )
    assert not b[2:].any()


def test_compare_direct_on_irregular_records():
    g = np.random.default_rng(43)
    for _ in range(8):
        n = 12
        days = -g.integers(0, 18, 90)
        row = g.integers(0, n, size=90)
        channel = g.integers(0, 3, size=90)
        amount = g.integers(-40, 21, 90) / 10
        obs = Records(n, ("x", "y", "z"), row, channel, days, amount)
        keys = ("z", "none", "y")
        dist = evidence.cdf(obs, np.arange(n) % 2 == 0, keys)
        ix = g.integers(0, len(row), 60)
        value = amount[ix].copy()
        value[::2] += 0.01
        window = evidence.Window(days=5, tolerance=0.1)
        exact, hit, b = evidence.aligned(
            row[ix], days[ix], value, obs, keys, dist, window
        )
        for t, i in enumerate(ix):
            low = value[t] - 0.1 * max(1, abs(value[t]))
            high = value[t] + 0.1 * max(1, abs(value[t]))
            for k, key in enumerate(keys):
                valid = (row == row[i]) & (np.array(obs.keys)[channel] == key)
                near = valid & (abs(days - days[i]) <= 5)
                assert exact[t, k] == np.any(
                    valid & (days == days[i]) & (amount == value[t])
                )
                assert hit[t, k] == np.any(near & (amount >= low) & (amount <= high))
                freq = (
                    np.mean((dist[k] >= low) & (dist[k] <= high))
                    if len(dist[k])
                    else 0.0
                )
                assert b[t, k] == pytest.approx(1 - (1 - freq) ** near.sum(), abs=1e-7)


def test_matching_in_a_new_patient_order():
    source = Records.from_series([{"x": [(-9, 25)]}, None, {"x": [(-2, 3)]}])
    keys = ("x",)
    cdf = evidence.cdf(source, np.ones(3, bool), keys)
    store = SimpleNamespace(
        rows=np.array([4, 7]),
        mention_ptr=np.array([0, 1, 3]),
        patient=np.arange(3),
        values=np.array([3.0, 25.0, 30.0]),
        days=np.array([-2.0, -9.0]),
    )
    exact, hit, _ = evidence.paired(
        store, source, np.array([7, 6, 4]), keys, cdf, evidence.Window()
    )
    assert exact[:, 0].tolist() == hit[:, 0].tolist() == [1, 1, 0]
    for ids in ([7, 6, 5], [7, 7, 4]):
        with pytest.raises(ValueError, match="patient"):
            evidence.paired(store, source, np.array(ids), keys, cdf, evidence.Window())
    with pytest.raises(ValueError):
        evidence.Window(tolerance=np.nan)
    with pytest.raises(ValueError):
        evidence.Window(days=-0.001)


def test_intervention_preindex_and_label_support():
    from scripts.estimator_lab import window_training as fit

    rng = np.random.default_rng(579)
    n = 2048
    t = -rng.integers(0, 120, n)
    x = rng.normal(size=n) * np.exp(rng.uniform(-3, 6, n))
    ref = Records(n, ("a",), np.arange(n), np.zeros(n, int), t, x)
    record = fit.alter(ref, rng)
    assert 0.70 * n < len(record.row) < 0.80 * n
    delta = record.day - t[record.row]
    error = np.abs(record.value - x[record.row]) / np.maximum(1, np.abs(x[record.row]))
    assert delta.min() == -7 and delta.max() == 0 and error.max() < 0.02
    np.testing.assert_array_equal(ref.day, t)
    np.testing.assert_array_equal(ref.value, x)
    with pytest.raises(ValueError):
        fit.Noise(missing=1)


def test_training_consistent_with_its_corrupted_split(tmp_path):
    from time import monotonic

    from scripts.estimator_lab import window_training as fit
    from scripts.estimator_lab.match_read import load

    state = torch.Generator().manual_seed(1)
    x = torch.randn(48, 384, generator=state)
    ex = torch.zeros(48, 3)
    labels = torch.arange(len(x)) % 3
    hit = torch.nn.functional.one_hot(labels).float()
    split = torch.as_tensor([1] * 36 + [2] * 12)
    panel = x, split, ex, hit, 0.2 * hit
    opts = SimpleNamespace(output=tmp_path, seed=719, epochs=2, batch=16)
    names = ("a", "b", "c")
    for method in evidence.METHODS:
        fit.fit_one(opts, method, names, panel, {"train": "foo"}, monotonic())
        path = tmp_path / method / "tagger.pt"
        net, info = load(path, "cpu")
        assert tuple(net.channels) == names and info["method"] == method
        with pytest.raises(ValueError, match="different"):
            fit.fit_one(opts, method, names, panel, {"train": "different"}, monotonic())


def test_rare_evidence_threshold_and_empty_channel_fallback():
    from scripts.estimator_lab import window_inputs as w

    class Source(torch.nn.Module):
        channels = ("b", "a")

        def __init__(self):
            super().__init__()
            self.constant = torch.nn.Parameter(torch.tensor([7.0, 0.0, 2.0]))

        def forward(self, x):
            return self.constant.expand(len(x), -1)

    store = SimpleNamespace(
        rows=np.array([4, 7, 1]),
        mention_ptr=np.array([0, 1, 3, 3]),
        patient=np.arange(4),
        values=np.array([3.0, 25.0, 30.0]),
        days=np.array([-2.0, -9.0, -4.0]),
        anchors=np.zeros((3, 384), dtype="float32"),
    )
    net = Source().eval()
    people = np.array([4, 1, 7])
    assert w.nonnull(net, store, 0.002).records.channel.tolist() == [1, 1, 1]
    base = np.arange(9, dtype=float).reshape(3, 3)
    x, cut, counts = w.apply(
        base, store, people, {"sparse": (net, 0.002), "exact": (net, 0.5)}, 2
    )
    np.testing.assert_equal(x["exact"], base)
    assert counts["sparse"]["status"] == "insufficient_repeats"
    raw = Records.from_series([{"a": [(-2, 3)]}, None, {"a": [(-9, 25)]}])
    check = w.audit(cut, store.rows, raw, people)
    assert check["sparse"] == {"correct": 2, "reported": 3, "eligible": 2}
    assert check["exact"] == {"correct": 0, "reported": 0, "eligible": 2}


def test_additions_preserve_reader_and_support():
    import pandas as pd

    from scripts.estimator_lab import window_assess as wa

    base = np.arange(30.0).reshape(6, 5)
    base[0, 1] = np.nan
    z = np.column_stack([base, np.arange(24).reshape(6, 4)])
    info = {"columns": 4, "channels": 1}
    wa.validate(z, base, info)
    wa.validate(base, base, {"columns": 0, "channels": 0})
    with pytest.raises(ValueError):
        wa.validate(z[::-1], base, info)
    z[:, 8] = np.nan
    with pytest.raises(ValueError):
        wa.validate(z, base, info)
    table = wa.event_metrics(
        pd.DataFrame({"reported": [0, 5], "eligible": [7, 6], "correct": [0, 4]})
    )
    assert np.isnan(table.precision.iloc[0]) and table.recall.iloc[0] == 0
    assert table.precision.iloc[1] == 0.80 and table.recall.iloc[1] == pytest.approx(
        4 / 6
    )
