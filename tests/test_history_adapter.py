from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oci.note_learning import full_text
from oci.note_learning.directions import Projection
from oci.representation_lab import coarsening as net
from oci.representation_lab.each_visit import Visits
from scripts.estimator_lab.history_adapter import combine


def example(n=24):
    rng = np.random.default_rng(723)
    split = np.r_[0, rng.integers(1, 9, size=n).cumsum()]
    return Visits(
        rng.normal(size=(split[-1], 96)),
        -rng.uniform(0, 365, split[-1]),
        np.ones(split[-1], dtype=int),
        split,
    )


def teacher():
    torch.manual_seed(1292)
    s = full_text.FullReader(full_text.Architecture(40)).eval()
    basis = Projection(np.zeros(128), np.eye(128, 80), np.eye(80), np.ones(80))
    return net.Fixed(SimpleNamespace(sequence=s, basis=basis, device="cpu")).eval()


def test_random_observation_and_dates():
    data = example()
    for name in net.SCHEMES:
        selected = net.draw(
            data.patients, data.dates, np.random.default_rng(40), mode=name
        )
        assert selected.dtype == bool
        if name == "full":
            assert selected.all()
        elif name == "window":
            assert (data.dates[selected] >= -300).all()
        elif name == "delay":
            assert (data.dates[selected] < -3).all()
        else:
            assert selected.any() and not selected.all()
    with pytest.raises(ValueError):
        net.draw(data.patients, -data.dates, np.random.default_rng(80))


def test_visits_invisible_to_student_and_reference():
    data = example()
    reference = teacher()
    rng = np.random.default_rng(3371)
    keep = rng.random(len(data.dates)) < 0.45
    keep[: data.patients[1]] = False
    selected = data.select(keep)
    packed = net.Panel(data, "cpu")
    cropped = net.Panel(selected, "cpu")
    networks = {k: net.Adapter(k).eval() for k in net.ARCH}
    for obj in networks.values():
        torch.nn.init.normal_(obj.fit[-1].weight, std=0.1)
    rows = rng.permutation(data.n)
    a = net.encode(packed, reference, networks, rows=rows, selected=keep, batch=5)
    b = net.encode(cropped, reference, networks, batch=4)
    # Each of the inputs below was discarded. Alter its content and date.
    data.features[~keep] = 1e5
    data.dates[~keep] = -1e5
    perturbed = net.encode(
        net.Panel(data, "cpu"), reference, networks, selected=keep, batch=11
    )
    for k, v in b.items():
        assert np.isnan(v[0]).all() and np.isfinite(v).any()
        np.testing.assert_allclose(v[rows], a[k], atol=5.0e-6, rtol=5.0e-6)
        np.testing.assert_allclose(v, perturbed[k], atol=5.0e-6, rtol=5.0e-6)
    assert all(not x.requires_grad for x in reference.parameters())


def test_correction_starts_at_identity_and_keeps_frozen_parameters():
    x = combine([example(10), example(4)])
    assert x.n == 14
    base = teacher()
    _, data = net.Panel(x, "cpu").batch(np.arange(len(x.patients) - 1))
    old = base(data)
    for name in net.ARCH:
        learner = net.Adapter(name)
        proposal = learner(data, old)
        torch.testing.assert_close(old, proposal)
        target = torch.randn_like(proposal)
        model = torch.optim.AdamW(learner.parameters(), lr=0.001)
        for _ in range(3):
            model.zero_grad()
            loss = (learner(data, old) - target).square().mean()
            loss.backward()
            model.step()
        assert all(v.grad is None for v in base.parameters())
        assert not torch.allclose(learner(data, old), old)
        assert loss.item() < (old - target).square().mean().item()
