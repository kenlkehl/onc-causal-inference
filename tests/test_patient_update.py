"""Factual losses, ordering invariance and treatment symmetry."""

from itertools import product

import numpy as np
import pytest
import torch

from oci.estimator_lab import adaptive, network
from oci.estimator_lab.experts import Predictions
from oci.estimator_lab.study import Study
from oci.representation_lab import patient_update as model


def data(rng):
    study = Study(
        rng.normal(size=(16, 4)),
        np.arange(16) % 2,
        rng.integers(2, size=16),
        rng.normal(size=(9, 4)),
        "binary",
    )
    bank = Predictions(
        rng.normal(size=120),
        rng.random((9, 2, 14)),
        rng.random((6, 2, 14)),
        (True, True),
        (4, 6, 4),
    )
    reference = {"center": np.zeros(120), "sd": np.ones(120), "names": adaptive.NAMES}
    return study, bank, reference


def combo():
    return np.random.default_rng(876).dirichlet(np.ones(14), 4)


@pytest.mark.parametrize("variant", model.CONFIGS)
def test_inference_is_local_and_starts_from_the_frozen_estimator(variant, monkeypatch):
    study, bank, m = data(np.random.default_rng(442))
    monkeypatch.setattr(network, "channel_weights", lambda *args: combo())
    x = model.encode(study, bank, m)
    update = model.Update(variant).eval()
    expected = network.combine(study, bank, combo())
    np.testing.assert_allclose(model.predict(x, [update]), expected, atol=2e-7)
    # A nontrivial update should also be symmetric and independent of other
    # patients. Arm symmetry concerns the combination given the same stats.
    torch.manual_seed(384)
    with torch.no_grad():
        update.output.weight.normal_()
        update.output.bias.normal_()
    tensors = model.tensor(
        {k: np.asarray(v)[None] for k, v in x.arrays().items()}, "cpu"
    )
    expected = update(**tensors).detach()
    np.testing.assert_allclose(
        model.predict(x, [update]), 0.5 + 0.4 * expected[0].numpy(), atol=1e-6
    )
    assert abs(expected).max() <= model.LIMIT
    stats, bounds = tensors["stats"], tensors["bounded"]
    dev, base = tensors["dev"], tensors["base"]
    torch.testing.assert_close(
        update(stats, dev[:, :1], base[:, :1], bounds), expected[:, :1]
    )
    torch.testing.assert_close(
        update(stats, dev.flip(1), base.flip(1), bounds), expected.flip(1)
    )
    reverse = dev.clone()
    reverse[:, :, 1] *= -1
    torch.testing.assert_close(
        update(stats, reverse, base.flip(-1), bounds), expected.flip(-1)
    )
    torch.testing.assert_close(update(stats, -dev, -base, bounds), -expected)
    constant = torch.zeros_like(dev)
    torch.testing.assert_close(update(stats, constant, base, bounds), base)
    with pytest.raises(ValueError):
        model.predict(x, [update.train()])


def test_random_arm_excess_equals_unavailable_joint_loss_in_expectation():
    r = np.random.default_rng(552)
    truth = r.random((4, 2))
    base = r.random((4, 2))
    alt = r.random((4, 2))

    def losses(p):
        e = p - truth
        err = np.column_stack([e.mean(1), e[:, 1] - e[:, 0]])
        return np.r_[(err**2).mean(0), err.mean(0) ** 2]

    exact = losses(alt) - losses(base)
    values = []
    info = model.Encoded(None, None, base, False, 2.0, 0.3)
    for assignments in product((0, 1), repeat=4):
        a = np.array(assignments)
        y = truth[np.arange(4), a] * 0.3 + 2.0
        r = model.one_observation(info, a, y)
        output = model.excess(*(torch.as_tensor(j[None]) for j in (alt, base, a, r)))
        values.append(output[0].numpy())
    np.testing.assert_allclose(np.mean(values, 0), exact, atol=1.0e-12)
    with pytest.raises(ValueError):
        model.one_observation(info, a, np.column_stack((y, y)))
    with pytest.raises(ValueError):
        model.one_observation(info, a + 1, y)


def test_patient_gate_changes_only_when_enabled():
    torch.manual_seed(69)
    stats = torch.rand(1, model.CONTEXT)
    stats[:, 120:] = 1.0 / 14
    data = torch.rand(1, 2, 2, 14)
    data[:, 1] = data[:, 0]
    bounds = torch.tensor([False])
    # Same candidate differences, different baseline risk.
    risk = torch.tensor([[[0.1, 0.1], [2.0, 2.0]]])
    for k in model.CONFIGS:
        m = model.Update(k).eval()
        with torch.no_grad():
            m.output.weight.normal_()
        shift = m(stats, data, risk, bounds) - risk
        changes = torch.allclose(shift[0, 0], shift[0, 1], rtol=1e-5, atol=1e-6)
        assert changes == (k == "study")
