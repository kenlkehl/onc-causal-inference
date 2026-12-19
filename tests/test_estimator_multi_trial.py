import numpy as np
import pytest
import torch

from oci.note_learning.records import Histories
from oci.note_learning.response import (
    HistoryEncoder,
    Multitask,
    Shape,
    labels,
    moments,
    objective,
)
from scripts.estimator_lab.chart_trials import create


def test_randomized_targets_in_expectation():
    # Last pair of rows enumerates the two possible coin flips.
    ref = np.array([0, 1])
    a = np.array([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=np.uint8)
    y = np.array([[1.0, -2.0], [5.0, 2.0], [2.0, 0.0], [4.0, 2.0]])
    targets = labels(a, y, ref)
    np.testing.assert_allclose(targets[2:].mean(0), [[0.0, 0.5], [1.0, 1.0]])
    pred = torch.tensor([[[0.1, 0.4], [0.7, 1.5]]]).repeat(2, 1, 1)
    cost, _ = objective(pred, torch.as_tensor(targets[2:]))
    truth = torch.tensor([[[0.0, 0.5], [1.0, 1.0]]]).repeat(2, 1, 1)
    ideal, _ = objective(pred, truth)
    torch.testing.assert_close(cost, ideal)
    a[0, 1] = 2
    with pytest.raises(ValueError):
        labels(a, y, ref)


def test_only_one_factual_outcome_per_patient_per_study():
    x = np.random.default_rng(4191).normal(size=(800, 12))
    x[:20, 3] = np.nan
    a, y = create(x, tasks=39)
    assert a.shape == y.shape == (800, 39)
    assert a.mean(0).min() > 0.41 and a.mean(0).max() < 0.59
    assert np.isfinite(y).all()
    # Changing array width leaves existing tasks alone.
    a2, y2 = create(x, tasks=40)
    np.testing.assert_array_equal(a, a2[:, :39])
    np.testing.assert_allclose(y, y2[:, :39])
    assert np.isin(y, [0, 1]).all(0).any()
    assert (y.std(0) > 100).any()


def test_temporal_input_uses_all_occurrences_and_has_no_query_effect():
    data = Histories(
        np.asarray([2, 2, 3, 2, 4, 3, 2, 5], np.uint16),
        np.asarray([0, 2, 3, 6, 8]),
        np.array([-9.0, -2.0, 0.0, -1.0]),
        np.array([0, 2, 3, 4]),
    )
    x = moments(data, 6)
    assert x[0, 1, 2] == pytest.approx(np.log(10), abs=1.0e-3)
    assert x[0, 0, 2] == pytest.approx(np.log(3), abs=1.0e-3)
    assert x[1, 1, 2] == 0.0
    mod = Multitask(Shape(6, width=8, hidden=12), 7)
    mod.patient.normalize(torch.as_tensor(x[:2]))
    out = mod(torch.as_tensor(x[:2]))
    assert out.shape == (2, 2, 7)
    with pytest.raises(ValueError):
        mod.patient.predict(x)
    mod.eval()
    query = mod.patient.predict(x[2:])
    x[0:2] *= 15
    np.testing.assert_allclose(mod.patient.predict(x)[2:], query, atol=1.0e-6)
    restored = HistoryEncoder(mod.patient.config)
    restored.load_state_dict(mod.patient.state_dict())
    np.testing.assert_allclose(restored.eval().predict(x)[2:], query, atol=1.0e-6)
    with pytest.raises(ValueError):
        moments(data, 4)
