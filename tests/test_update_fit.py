"""Study partition isolation and training checks for conditional combinations."""

import numpy as np
import pytest
import torch

from oci.representation_lab import patient_update as model
from scripts.estimator_lab import update_fit as fitting


def example(seed=19):
    rng = np.random.default_rng(seed)
    s, n = 57, 71
    st = rng.normal(size=(s, model.CONTEXT))
    st[:, 120:] = 1.0 / 14
    st[:, :3] = -1
    st[np.arange(s), np.arange(s) % 3] = 1
    base = rng.normal(size=(s, n, 2)) * 0.2
    dev = rng.normal(size=(s, n, 2, 14)) * 0.1
    assigned = rng.integers(0, 2, (s, n))
    signal = dev[:, :, 0, 0] + (assigned - 0.5) * dev[:, :, 1, 1]
    return model.tensor(
        {
            "stats": st,
            "base": base,
            "assigned": assigned,
            "dev": dev,
            "bounded": np.arange(s) % 3 != 1,
            "residual": signal,
        },
        "cpu",
    )


def test_assignment_is_by_experiment_and_stable():
    x = np.arange(512)
    tr, val, test = fitting.splits(x)
    assert min(len(tr), len(val), len(test)) > 20
    some = x[::2]
    assert set(some[fitting.splits(some)[2]]) == set(test) & set(some)
    assert sorted(np.r_[tr, val, test].tolist()) == x.tolist()
    with pytest.raises(ValueError):
        fitting.splits(np.array([-1, 4]))
    with pytest.raises(ValueError):
        fitting.splits(np.array([4, 4]))


@pytest.mark.parametrize("method", fitting.FITS)
def test_training_and_validation_use_none_of_the_independent_observations(
    tmp_path, method
):
    data = example()
    ids, va, excluded = np.arange(36), np.arange(36, 44), np.arange(44, 57)
    net, epoch, trace = fitting.train(data, ids, va, method, 31, epochs=6)
    assert epoch > 0 and len(trace) == 6
    cols = fitting.columns(data)
    pred = net(**cols)
    data["residual"][excluded] *= 1.0e4
    data["assigned"][excluded] = 1.0 - data["assigned"][excluded]
    repeat, e, values = fitting.train(data, ids, va, method, 31, epochs=6)
    assert e == epoch and values == trace
    torch.testing.assert_close(pred, repeat(**cols))
    fitting.store(tmp_path, "experiment", method, 31, net, epoch, trace)
    copy, time = fitting.load_one(tmp_path, "experiment", method, 31)
    assert time == epoch
    torch.testing.assert_close(pred, copy(**cols))
    with pytest.raises(ValueError):
        fitting.load_one(tmp_path, "different", method, 31)
    with pytest.raises(ValueError):
        fitting.train(data, ids, np.array([1, 44]), method, 31)


def test_grouped_paired_excess_has_correct_arm_weights_and_endpoint_classes():
    x = example()
    groups = fitting.classes(x["stats"], x["bounded"])
    np.testing.assert_array_equal(groups, np.arange(len(groups)) % 3)
    with pytest.raises(ValueError):
        fitting.classes(x["stats"], ~x["bounded"])
    base = np.zeros((len(groups), 4))
    individual = np.ones_like(base)
    outcomes = fitting.summarize({"study": base, "individual": individual}, groups)
    pick = next(
        k
        for k in outcomes
        if k["method"] == "individual_vs_study" and k["outcomes"] == "binary"
    )
    assert pick["arm"] == 1.25
    assert pick["personalization"] == 0.0
    assert pick["objective"] == 4.0
    assert pick["average_se"] == 0.0
