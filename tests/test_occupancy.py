import pytest
import torch

from oci.representation_lab import occupancy as op


def test_identification():
    p = torch.tensor([0.0, 0.001, 0.35, 0.78], dtype=torch.float64)
    mu = torch.tensor([0.25, 0.2, 0.7, 0.87], dtype=torch.float64)
    f0 = (1.0 - p) * torch.exp(-(mu - p))
    v = mu - p**2
    got = op.separation(mu, f0, v, 800, discount=0.0)
    torch.testing.assert_close(got, p, atol=3.0e-8, rtol=3.0e-8)
    x = torch.arange(4.0)
    q = op.posterior(x, torch.full_like(x, 0.25), torch.ones_like(x) * 0.5)
    torch.testing.assert_close(q, torch.tensor([0.0, 0.4, 4.0 / 7.0, 2.0 / 3.0]))


def test_poisson_mixture_and_bernoulli():
    z = torch.tensor([0.65])
    p = op.separation(torch.tensor([0.55]), z, torch.tensor([0.8]), 2048, discount=0.0)
    assert p.item() == 0.0
    rng = torch.Generator().manual_seed(27733)
    n = 1200
    x = torch.randint(2, (n, 5), generator=rng).float()
    rest = torch.poisson(torch.ones(n, 28) * 0.44, generator=rng)
    raw = torch.log1p(torch.cat([rest, x], dim=1)).half()
    chosen = op.fit(raw[:1000], rank=5)
    assert set(chosen.selected.tolist()) == set(range(28, 33))
    held = chosen.transform(raw[1000:])
    torch.testing.assert_close(held[:1], chosen.transform(raw[1000:1001]))
    smaller = op.fit(raw[:1000], rank=4, mask=x[:1000, :1])
    assert set(smaller.selected.tolist()) == set(range(29, 33))
    no_discount = op.fit(raw[:1000], rank=5, discount=0.0)
    torch.testing.assert_close(
        no_discount.transform(raw)[..., 0], x[:, no_discount.selected[0] - 28]
    )
    with pytest.raises(ValueError):
        smaller.transform(raw[:1, :1])
    with pytest.raises(ValueError):
        op.fit(-raw)
