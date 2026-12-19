"""Verify representation boundaries with tiny synthetic examples."""

import numpy as np
import pytest
import torch

from oci.estimator_lab.encoder import NoteEncoder
from scripts.estimator_lab.pretrain import FactualLoss, batches, halves, objective, pack
from scripts.estimator_lab.training_histories import task


def example():
    rng = np.random.default_rng(9232)
    t = np.arange(-42, 0).astype(np.float32)
    e = rng.normal(size=(len(t), 5)).astype(np.float16)
    return (e, t, np.array([0, 2, 14, 33, 42]))


def test_pack_no_cross_patient():
    e, t, p = example()
    rows = np.array([1, 0, 3])
    x, d, v = pack((e, t, p), rows, 6, np.random.default_rng(21))
    for j, i in enumerate(rows):
        all_days = t[p[i] : p[i + 1]]
        out = d[j, v[j]].numpy()
        assert set(out) <= set(all_days) and len(set(out)) == min(6, len(all_days))
        np.testing.assert_array_equal(e[(out + 42).astype(int)], x[j, v[j]].numpy())
    a, b = halves(v)
    assert torch.equal(a | b, v) and not (a & b).any() and a.any(1).all() and b.any(1).all()
    y = np.repeat([1, 2, 3], 15)
    for batch in batches(y, 6, np.random.default_rng(9982)):
        assert len(set(y[batch])) == 1


def test_padding_order_patient_isolation(tmp_path):
    model = NoteEncoder(5, 16, 8).eval()
    src = example()
    x, d, v = pack(src, np.arange(4), None, None)
    a = model.encode(x, d, v)
    x[~v] = float("nan")
    d[~v] = 999
    torch.testing.assert_close(a, model.encode(x.flip(1), d.flip(1), v.flip(1)))
    y, t, use = pack(src, np.array([0]), None, None)
    torch.testing.assert_close(a[:1], model.encode(y, t, use))
    model.save(tmp_path / "model.pt")
    restored = NoteEncoder.load(tmp_path / "model.pt")
    torch.testing.assert_close(a, restored.encode(x, d, v))
    for test in [float("nan"), 1.0]:
        d[0, 0] = test
        with pytest.raises(ValueError):
            model.encode(x, d, v)
    with pytest.raises(ValueError):
        model.encode(y, t, ~use)
    with pytest.raises(ValueError):
        model.train().encode(y, t, use)


def test_fact_only_training():
    rng = np.random.default_rng(72722)
    x = rng.normal(size=(128, 20))
    a, y = task(x, rng)
    assert a.dtype == bool and y.dtype == bool and a.shape == y.shape == (128,)
    net = FactualLoss(4, 1)
    z = torch.randn(128, 4, requires_grad=True)
    obs = torch.tensor(np.stack([a, y], 1), dtype=z.dtype).unsqueeze(2)
    factual = net(z, obs)
    shared, _ = objective(z, z.clone())
    (factual + shared).backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
