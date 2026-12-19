import numpy as np
import torch

from oci.estimator_lab.study import Study
from oci.learned_study import evidence, network, posterior, rescreen


def test_analytic_update_including_null_and_rank_one():
    v, ids = posterior.components()
    v = v.double()
    v[:, 2] = torch.maximum(
        torch.minimum(v[:, 2], (v[:, 0] * v[:, 1]).sqrt()), -(v[:, 0] * v[:, 1]).sqrt()
    )
    g = torch.Generator().manual_seed(3547)
    precision = torch.rand(1, 2, 3, dtype=torch.float64, generator=g) * 50
    log_weight = torch.randn(1, 3, len(ids), dtype=torch.float64, generator=g)
    score = torch.randn(1, 2, 3, dtype=torch.float64, generator=g) * 6
    post = posterior.coefficients(v, precision, log_weight)
    actual, nonzero = posterior.update(post, score)
    total = 1.0
    expected = torch.zeros_like(actual)
    eye = torch.eye(2, dtype=v.dtype)
    for j in range(3):
        for k, (l, r, c, log_prior) in enumerate(v):
            prior = torch.tensor([[l, c], [c, r]], dtype=v.dtype)
            a = eye + prior @ torch.diag(precision[0, :, j])
            mean = torch.linalg.solve(a, prior @ score[0, :, j])
            odds = (
                torch.exp(log_prior + log_weight[0, j, k] + 0.5 * (mean @ score[0, :, j]))
                / torch.linalg.det(a).sqrt()
            )
            total += odds
            expected[0, :, j] += odds * mean
    torch.testing.assert_close(actual, expected / total)
    torch.testing.assert_close(nonzero[0], 1 - 1 / total)


def dataset():
    rng = np.random.default_rng(7020)
    x = rng.normal(size=(250, 9))
    a = (x[:, 1] * x[:, 2] + rng.normal(size=250) > 0).astype(float)
    y = 0.2 * x[:, 1] + a * x[:, 2] * x[:, 3] + rng.normal(size=250)
    return Study(x, a, y, rng.normal(size=(11, 9)), "continuous")


def test_nuisance_variables_exclude_out_of_fold_labels():
    g = torch.Generator().manual_seed(415)
    x = torch.randn(120, 9, generator=g)
    m = x.new_empty((120, 0))
    labels = torch.randn(120, 2, generator=g)
    fit, test = torch.arange(90), torch.arange(90, 120)
    before = rescreen.nuisance(x, m, labels, fit, test, cells=512)
    labels[90:] *= 300
    after = rescreen.nuisance(x, m, labels, fit, test, cells=512)
    torch.testing.assert_close(before, after)
    torch.testing.assert_close(
        after[2], rescreen.nuisance(x, m, labels, fit, test[2:3], cells=512)[0]
    )


def test_component_gradients_and_symmetry(tmp_path):
    from dataclasses import replace

    s = dataset()
    m = posterior.Components(posterior.Architecture(5, 2, 16, True))
    fit = evidence.prepare(s, refine=True)
    c = {k: v[None] for k, v in fit.context.items()}
    b, w = m(c)
    (b.square().sum() + w.square().sum()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    y = m.predict(s)
    np.testing.assert_allclose(y, m.predict(replace(s, a=1 - s.a))[:, ::-1], atol=2e-5)
    np.testing.assert_allclose(y[:1], m.predict(replace(s, query=s.query[:1])), atol=2e-5)
    m.save(tmp_path / "p.pt", source={})
    saved = network.load(tmp_path / "p.pt")
    np.testing.assert_allclose(saved.predict(s), y, atol=1.0e-5)


def test_component_mask():
    s = dataset()
    m = posterior.Components(posterior.Architecture(3, 2, 8))
    null = Study(np.ones_like(s.x), s.a, np.ones_like(s.y), s.query, "binary")
    out = m.predict(null)
    np.testing.assert_allclose(out, 1.0)
