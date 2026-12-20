from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oci.representation_lab import hidden_dates as h
from oci.representation_lab.streams import stops


def demo():
    # Two notes on the same day, two people whose adjoining dates match.
    days = np.array([-8, -5, -5, -2, -2, -2, -1, 0, -9, -5, -2])
    count = len(days)
    return SimpleNamespace(
        patient=np.array([0, 4, 8, 11]),
        days=days,
        rows=np.arange(3),
        mention_ptr=stops(np.full(count, 3)),
        chunk_ptr=stops(np.ones(count, dtype=int)),
        chunks=np.tile(np.arange(count, dtype=np.float16)[:, None], (1, 384)),
        anchors=np.tile(
            np.repeat(np.arange(count), 3).astype(np.float16)[:, None], (1, 384)
        ),
        values=np.arange(3 * count, dtype=np.float32),
    )


def test_visibility_excludes_day_entirely():
    d = demo()
    x = h.Dates.identify(d)
    np.testing.assert_array_equal(x.person, [0, 3, 6, 9])
    np.testing.assert_array_equal(x.clock, [-8, -5, -2, -2, -1, 0, -9, -5, -2])
    ix = np.array([2, 0, 1])
    for j in range(10):
        shown, hidden = x.split(ix, np.random.default_rng(j))
        assert set(shown[0]) | set(hidden[0]) == set(range(9))
        assert not set(shown[0]) & set(hidden[0])
        assert set(shown[1]) == set(hidden[1]) == set(range(3))
        batch = x.pack(d, shown, "cpu")
        np.testing.assert_array_equal(
            np.repeat(ix, batch.lengths),
            np.searchsorted(d.patient[1:], batch.chunks[:, 0].numpy(), side="right"),
        )
        torch.testing.assert_close(
            batch.chunks[batch.mention_note, 0], batch.anchors[:, 0]
        )
        notes = h.members(x.note, hidden[0])[0]
        assert not np.isin(batch.chunks[:, 0].numpy(), notes).any()
        # Delete every target note's accessible information, including
        # the actual numeric values. The inputs must still be identical.
        import copy

        dirty = copy.deepcopy(d)
        ids, _ = h.members(d.mention_ptr, notes)
        dirty.chunks[notes] = np.nan
        dirty.days = dirty.days.astype(float)
        dirty.days[notes] = np.nan
        dirty.values[ids] = np.nan
        dirty.anchors[ids] = np.nan
        alt = x.pack(dirty, shown, "cpu")
        for k in vars(batch):
            np.testing.assert_array_equal(getattr(batch, k), getattr(alt, k))
    with pytest.raises(ValueError):
        x.split(np.array([0, 0]), np.random.default_rng(4))


def test_time_bounds_and_partial_days():
    d = demo()
    d.days[0:4] = -5
    with pytest.raises(ValueError):
        h.Dates.identify(d).split(np.arange(3), np.random.default_rng(32))
    d.days[-1] = 2
    with pytest.raises(ValueError):
        h.Dates.identify(d)
    with pytest.raises(ValueError):
        h.time_coordinate(d.days)
    np.testing.assert_allclose(
        h.time_coordinate(np.array([-1.0e6, -120, 0])), [-1, 0, 1]
    )


def test_learn_uses_training_charts_and_never_labels_evaluation():
    d = demo()
    dates = h.Dates.identify(d)
    code = np.arange(len(d.values)) % 3
    train = np.arange(2)
    scale = h.Scale.learn(d, dates, code, train, slots=3)
    block = scale.targets(d, dates, code)
    assert block.shape == (9, 3) and np.isfinite(block).all()
    d.values[24:] *= -10
    repeat = h.Scale.learn(d, dates, code, train, slots=3)
    np.testing.assert_allclose(repeat.quantiles, scale.quantiles)
    np.testing.assert_array_equal(repeat.keys, scale.keys)
    changed = repeat.targets(d, dates, code)
    np.testing.assert_allclose(block[:6], changed[:6])
    assert not np.allclose(block[6:], changed[6:])
    code[-2:] = 2
    y = scale.targets(d, dates, code)
    assert np.isnan(y[-1, 1])
    with pytest.raises(ValueError):
        h.Scale.learn(d, dates, code, train, slots=4)
    with pytest.raises(ValueError):
        h.Scale.learn(d, dates, code, np.array([0, 0]), slots=1)


def test_equal_people_equal_weight_on_observed_days_and_gradient():
    prediction = torch.zeros(3, 3, 2, requires_grad=True)
    row = torch.tensor([0, 1, 1, 2])
    t = torch.tensor([1.0, 0.0, 1.0, 1.0])
    missing = float("nan")
    y = torch.tensor([[2.0, missing], [1.0, missing], [1.0, 1.0], [missing, missing]])
    costs = h.holdout(prediction, row, t, y)
    np.testing.assert_allclose(costs.detach().numpy(), [5.0, 2.0, 3 * np.log(2), 3.0])
    h.loss(costs).backward()
    np.testing.assert_allclose(prediction.grad[:, 0, 0], [-2, -2 / 3, 0])
    np.testing.assert_allclose(prediction.grad[:, 1, 0], [-2, -1 / 3, 0])
    assert prediction.grad[2, 2].min() > 0
    assert prediction.grad.isfinite().all()
    with pytest.raises(ValueError):
        h.holdout(prediction, row, t, y[:3])


def test_separate_trends_match_normal_equations():
    d = demo()
    dates = h.Dates.identify(d)
    obs = np.column_stack([dates.clock, np.arange(len(dates.clock))]).astype(float)
    obs[0, 1] = obs[1, 0] = np.nan
    ix = np.array([2, 0])
    est = h.separate(dates, obs, ix)
    for i, index in enumerate(ix):
        times = slice(*dates.person[index : index + 2])
        x = np.column_stack([np.ones(3), h.time_coordinate(dates.clock[times])])
        for k, z in enumerate(obs[times].T):
            mask = np.isfinite(z)
            q = x[mask]
            np.testing.assert_allclose(
                est[i, :, k],
                np.linalg.solve(q.T @ q + 2 * np.eye(2), q.T @ z[mask]),
                atol=1.0e-7,
            )


def test_decoding_shape():
    net = h.DateReader("pfn", 3).eval()
    assert net.predictions(torch.ones(7, 128)).shape == (7, 3, 3)
    with pytest.raises(ValueError):
        h.DateReader("other")
