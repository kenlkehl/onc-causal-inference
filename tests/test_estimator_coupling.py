from dataclasses import replace

import numpy as np
import pytest
import torch

from oci.estimator_lab.study import Study
from oci.learned_study import coupling, evidence, network, search


def toy(k=23):
    rng = np.random.default_rng(k)
    x = rng.normal(size=(295, 5))
    x = np.column_stack([x, x[:, 1], np.zeros(len(x))])
    a = rng.choice([0.0, 1.0], size=240, p=[0.31, 0.69])
    y = x[:240, 1] * 0.8 + (a - 0.5) * x[:240, 2] * x[:240, 0] * 1.35 + rng.normal(0, 0.4, len(a))
    return Study(x[:240], a, y, x[240:], "continuous")


def test_working_information_and_conditional_leave_out():
    rng = torch.Generator().manual_seed(76)
    # Fit a reference problem directly in stacked arm space.
    x = torch.randn(180, 7, dtype=torch.float64, generator=rng)
    x[:, 1] = x[:, 0]
    x[:80, 4] = 0.0
    y = torch.randn(180, dtype=x.dtype, generator=rng)
    arm = (torch.arange(180) >= 80).to(x.dtype)
    c = evidence.moments(x, arm, y, torch.zeros(7, 2))
    d = c["gram"].diagonal(dim1=-2, dim2=-1).clamp_min(0.07)
    k, a, s = coupling.system(*(t[None] for t in (c["n"], c["variance"], d, c["gram"], c["rhs"])))
    z = x - c["mean"][arm.long()]
    z = torch.cat([z, z * (arm[:, None] - 0.5)], dim=1) / s
    w = c["variance"][arm.long()].rsqrt()
    z = z * w[:, None]
    r = (y - c["level"][arm.long()]) * w
    torch.testing.assert_close(k[0], z.T @ z)
    torch.testing.assert_close(a[0], z.T @ r)
    logits = torch.linspace(-6.0, 4.0, 14, dtype=x.dtype)[None]
    m, u, j = coupling.solve(k, a, logits)
    direct = k[0] + torch.diag((-logits[0]).exp())
    torch.testing.assert_close(m[0], torch.linalg.solve(direct, a[0]))
    torch.testing.assert_close(coupling.solve(k, a, logits, conditional=False)[0], m)
    for i in range(14):
        ix = torch.arange(14) != i
        vv = z[:, ix] * logits[0, ix].exp() @ z[:, ix].T + torch.eye(180, dtype=x.dtype)
        component = torch.linalg.solve(vv, z[:, i])
        torch.testing.assert_close(u[0, i], component @ r)
        torch.testing.assert_close(j[0, i], component @ z[:, i])


def test_dependent_duplicate_and_masked_terms():
    x = toy()
    m = coupling.Joint(coupling.Architecture(steps=4, width=19, refine=False))
    y = m.predict(x)
    assert np.std(y[:, 1] - y[:, 0]) > 0.12
    flipped = m.predict(replace(x, a=1 - x.a))
    np.testing.assert_allclose(y, flipped[:, ::-1], atol=8e-5)
    np.testing.assert_allclose(y[21:23], m.predict(replace(x, query=x.query[21:23])), atol=2e-5)
    np.testing.assert_allclose(8 * y - 138, m.predict(replace(x, y=8 * x.y - 138)), atol=1e-4)
    demo = evidence.prepare(x, budget=search.Budget(8, 5, 21, 35))
    current = {k: v[None] for k, v in demo.context.items()}
    h, b = m(current)
    assert (b[0, :, current["tags"][0, :, 0] < 0] == 0).all()
    index = torch.arange(b.size(2)).flip(0)
    for name in ("rhs", "robust", "mean", "fourth"):
        current[name] = current[name][..., index]
    current["tags"] = current["tags"][:, index]
    current["gram"] = current["gram"][:, :, index][:, :, :, index]
    h2, b2 = m(current)
    torch.testing.assert_close(h2, h, atol=3.0e-5, rtol=1.0e-4)
    torch.testing.assert_close(b2, b[:, :, index], atol=3.0e-5, rtol=1.0e-4)


@pytest.mark.parametrize("truncate", [True, False])
def test_gradients_and_prediction_reload(truncate, tmp_path):
    x = toy(83)
    obs = evidence.prepare(x, refine=True, budget=search.Budget(8, 12, 21, 35))
    c = {k: v[None] for k, v in obs.context.items()}
    model = coupling.Joint(coupling.Architecture(width=12, truncate=truncate))
    h, b = model(c)
    loss = obs.apply(h[0], b[0]).square().mean()
    loss.backward()
    for p in model.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.norm() > 0
    model.save(tmp_path / "study.pt", source={})
    check = network.load(tmp_path / "study.pt")
    torch.testing.assert_close(check.respond(obs), model.respond(obs))
    assert check.config == model.config
