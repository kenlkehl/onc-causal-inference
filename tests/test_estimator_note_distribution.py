import numpy as np
import pytest
import torch

from oci.note_learning.distribution import Axes, Distribution
from oci.note_learning.events import EventStore, Observations


def fixture(seed=321):
    rng = np.random.default_rng(seed)
    ptr = np.r_[0, np.cumsum(rng.integers(2, 15, size=58))]
    x = rng.normal(size=(ptr[-1], 14)).astype(np.float32)
    age = -rng.exponential(125, size=ptr[-1])
    return x, age, ptr


def data(x, age, ptr):
    return EventStore(Observations(x, age, ptr), "cpu")


def test_context_isolation_and_seed():
    x, age, ptr = fixture()
    n = 49
    a = data(x.copy(), age.copy(), ptr)
    x[ptr[n + 1] :] *= -900
    age[ptr[n + 1] :] *= 10
    b = data(x, age, ptr)
    initial = torch.get_rng_state()
    d = Distribution.fit(a, n, rank=9, k=6, sample=200)
    e = Distribution.fit(b, n, rank=9, k=6, sample=200)
    for key in ("center", "basis", "prototypes", "clock", "scale"):
        torch.testing.assert_close(getattr(d, key), getattr(e, key))
    l = d.transform(a, batch=6)
    r = e.transform(b, batch=1)
    for u, v in zip(l, r, strict=True):
        torch.testing.assert_close(u[: n + 1], v[: n + 1], atol=1e-5, rtol=1e-5)
        assert u.isfinite().all()
    h = torch.cat(l, 1)
    g = torch.cat(r, 1)
    orient = Axes.fit(h[:n], rank=12)
    z = orient.apply(h)
    torch.testing.assert_close(z[: n + 1], orient.apply(g[: n + 1]), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(z, Axes.fit(h[:n], rank=12).apply(h))
    torch.testing.assert_close(torch.get_rng_state(), initial)


def test_prototypes_match_direct_residual():
    x, age, ptr = fixture()
    a = data(x, age, ptr)
    d = Distribution.fit(a, 47, k=3, rank=5)
    avg, res, trend, tempo = d.transform(a)
    j = 34
    sl = slice(ptr[j], ptr[j + 1])
    v = (a.X[sl] - d.center) @ d.basis
    t = (torch.log1p(-a.days[sl]) - d.clock) / d.scale
    label = torch.cdist(v, d.prototypes).argmin(1)
    torch.testing.assert_close(avg[j], a.X[sl].mean(0))
    for idx, c in enumerate(d.prototypes):
        mask = label == idx
        size = int(mask.sum())
        z = v[mask] - c
        torch.testing.assert_close(res[j].view(3, 5)[idx], z.sum(0) / max(1, size) ** 0.5)
        torch.testing.assert_close(
            trend[j].view(3, 5)[idx], (z * t[mask, None]).sum(0) / max(1, size) ** 0.5
        )
        assert float(tempo[j].view(3, 3)[idx, 0]) == pytest.approx(np.log1p(size))


def test_invalid_sample():
    x, age, ptr = fixture()
    a = data(x, age, ptr)
    with pytest.raises(ValueError):
        Distribution.fit(a, 1, k=15)
    with pytest.raises(ValueError):
        Axes.fit(torch.ones(57, 8), 6)
    with pytest.raises(ValueError):
        Distribution.fit(a, 10).transform(a, batch=0)
