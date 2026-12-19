from dataclasses import replace

import numpy as np
import pytest

from oci.trajectory_learning.observations import Records
from scripts.estimator_lab import path_inputs, path_panel, reader_eval, reader_trials
from scripts.estimator_lab import path_study as process


def sample():
    rng = np.random.default_rng(71072)
    owner, channel, date = np.indices((320, 12, 10)).reshape(3, -1)
    value = rng.normal(size=len(date)) + 0.6 * rng.normal(size=320)[owner]
    return Records(
        320, tuple(str(j) for j in range(12)), owner, channel, date - 10, value
    )


def test_raw_summaries():
    vals = np.array([0, 0, 10, 6, 0, 0, 6, 0, 1, 2, 3, 4, 5], float)
    rows = np.repeat(np.arange(2), [7, 6])
    dates = np.array([-6, -5, -4, -3, -2, -1, -3, -6, -5, -4, -3, -2, -1])
    f = process.summaries(rows, dates, vals, 3)
    np.testing.assert_allclose(f[:2], [[0, 0, 8, 4], [4.5, 4, 0, 1]])
    assert np.isnan(f[-1]).all()
    k = np.arange(len(vals))[::-1]
    np.testing.assert_allclose(f, process.summaries(rows[k], dates[k], vals[k], 3))


def test_no_query_in_first_stage():
    data = sample()
    path = process.Paths.collect(data, 240)
    x = data.value.copy()
    x[data.row > 250] *= 999
    moved = process.Paths.collect(replace(data, value=x), 240)
    assert path.z.shape == (320, 12, 4)
    np.testing.assert_allclose(path.z[:251], moved.z[:251])
    for law in process.LAWS:
        s = process.mechanism(path, 2, law)
        a = process.mechanism(moved, 2, law)
        np.testing.assert_allclose(s.policy, a.policy)
        np.testing.assert_allclose(s.risk[:251], a.risk[:251])
        np.testing.assert_allclose(s.signal[:251], a.signal[:251])
        assert (0.035 < s.policy).all() and (s.policy < 0.965).all()
        for ot in reader_trials.ENDPOINTS:
            y = reader_trials.observe(s, ot, "observed")
            b = reader_trials.observe(s, ot, "random")
            h = reader_trials.observe(a, ot, "observed")
            np.testing.assert_array_equal(y.target, b.target)
            np.testing.assert_array_equal(y.treatment, h.treatment)
            np.testing.assert_allclose(y.response, h.response)
            if ot == "rmst":
                np.testing.assert_allclose(y.event, h.event)
            if law == "common":
                assert y.description["variation"] < 1.0e-12
            else:
                assert y.description["variation"] > 0


def test_context_interface_and_heldout_decoding():
    observations = sample()
    path = process.Paths.collect(observations, 240)
    s = process.mechanism(path, 1, "bend")
    case = reader_trials.observe(s, "binary", "observed")
    x = path.z.reshape(320, -1)
    assert np.min(path_panel.component_probe(x, path.z, 240)) > 0.95
    # Use a short context for this unit test. Trial membership stays fixed.
    from unittest.mock import patch

    with patch.object(reader_eval, "CONTEXT", 240):
        a = reader_eval.observed(x, case, "binary")
        b = reader_eval.observed(x, replace(case, target=case.target[::-1]), "binary")
    for k in ("a", "x", "y", "query"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    assert not hasattr(a, "target")


def test_replay_alignment():
    source = np.array([12, 6, 3, 99, 5])
    wanted = np.array([5, 99, 6, 3, 12])
    order = path_inputs.invert(source, wanted)
    np.testing.assert_array_equal(wanted[order], source)
    with pytest.raises(ValueError):
        path_inputs.invert(source, source % 1)
