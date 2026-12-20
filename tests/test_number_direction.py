"""Check the response to an isolated change in an individual amount."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from oci.representation_lab import number_direction as nd
from oci.representation_lab.readers import Config, PFNReader
from oci.representation_lab.streams import Batch


def example():
    torch.manual_seed(831)
    net = PFNReader(Config("pfn", width=16)).eval().requires_grad_(False)
    b = Batch(
        np.array([1, 3, 1]),
        np.array([-2, -4, -3, -1, -33], float),
        torch.randn(9, 384),
        torch.tensor([0, 0, 1, 1, 2, 3, 3, 4, 4]),
        torch.randn(6, 384),
        torch.tensor([0.5, 18.0, 0.0, -8.0, 2.1, 15.0]),
        torch.tensor([0, 0, 1, 1, 3, 4]),
    )
    return net, b


def test_gradients_correct_for_each_patient_including_zero_and_repeated_amounts():
    net, b = example()
    h, g = nd.sensitivities(net, b)
    torch.testing.assert_close(net(b), h, atol=1e-5, rtol=1e-5)
    assert g.patient.tolist() == [0, 0, 1, 1, 2]
    assert g.note.tolist() == [0, 0, 1, 3, 4]
    assert g.start.tolist() == [0, 1, 3, 4, 5]
    assert not h.requires_grad and not g.delta.requires_grad
    with torch.no_grad():
        for j, (owner, ix) in enumerate(zip(g.patient, g.start, strict=True)):
            # Centered difference on the exact amount scale.
            v = b.values[ix].item()
            eps = 0.0025

            def changed(sign, ix=ix, eps=eps, v=v):
                u = b.values.clone()
                u[ix] = u[ix] + sign * eps * (1 + abs(v))
                return net(replace(b, values=u))

            target = (changed(1) - changed(-1)) / (2 * eps)
            torch.testing.assert_close(
                g.delta[j], target[owner], atol=0.0012, rtol=0.02
            )
            assert not torch.count_nonzero(target[torch.arange(3) != owner])
    assert not b.values.requires_grad
    _, batched = nd.sensitivities(net, b, block=5)
    torch.testing.assert_close(batched.delta, g.delta, atol=1e-5, rtol=1e-5)


def test_zero_omissions_and_prohibited_modes():
    net, b = example()
    empty = replace(
        b, anchors=b.anchors[:0], values=b.values[:0], mention_note=b.mention_note[:0]
    )
    for package in (
        empty,
        replace(b, values=b.values * 0),
        replace(b, values=b.values * 0 + 1.0e12),
    ):
        x, g = nd.sensitivities(net, package)
        assert g.delta.shape == (0, 16) and x.shape == (3, 16)
    with pytest.raises(ValueError):
        nd.sensitivities(net, b, block=0)
    with pytest.raises(ValueError):
        nd.sensitivities(net.train(), b)
    with pytest.raises(ValueError):
        nd.sensitivities(PFNReader(Config("masked", width=16)).eval(), b)


def test_disjoint_queries_match_all_at_once():
    from oci.representation_lab.streams import Store, stops
    from scripts.estimator_lab.value_derivatives import align, response, subset

    net, b = example()

    def ptr(ix):
        return stops(np.bincount(ix.numpy(), minlength=5))

    c = np.array([2, 5, 2])
    st = Store(
        np.arange(3),
        np.stack((c, c), axis=1),
        stops(b.lengths),
        b.days,
        b.chunks.numpy(),
        ptr(b.chunk_note),
        b.anchors.numpy(),
        b.values.numpy(),
        np.arange(6) / 5,
        np.arange(6),
        ptr(b.mention_note),
    )
    st.validate()
    take = subset(st, [2, 0])
    assert take.keys.tolist() == [5, 0, 1]
    base = np.eye(16)
    m = {"fixed": base}
    full, count, kept = response(net, st, np.arange(3), m, "cpu", 4)
    small, _, _ = response(net, take, np.arange(2), m, "cpu", 4)
    assert count == 6 and kept == 5
    np.testing.assert_allclose(
        full["fixed"][[4, 0, 1]], small["fixed"], atol=1e-5, rtol=1e-5
    )
    rot = np.linalg.qr(np.random.default_rng(715).normal(size=(16, 16)))[0]
    assert align(rot, base) < 0.5
    assert align(rot, rot.T @ np.diag(np.arange(1, 17))) == pytest.approx(1.0)
