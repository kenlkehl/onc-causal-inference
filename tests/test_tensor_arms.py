import numpy as np
import pytest
import torch

from oci.estimator_lab import joint, sparse
from oci.estimator_lab.candidates import Library
from oci.representation_lab import tensor_arms as arms


def library(x):
    p = x.shape[1]
    mass = np.arange(1, p + 1).astype(float)
    mass /= mass.sum()
    return Library(x, mass, None, None, None, ())


@pytest.mark.parametrize("common", [True, False])
def test_different_prior_shapes(common):
    gen = np.random.default_rng(123)
    weights, cov = sparse.patterns(1.7, 0.63, common)
    prior = np.full(18, 1 / 18)
    info = gen.uniform(0, 100, (18, 2))
    ref = sparse.posterior_stats(info, prior, 1.7, 0.63, common)
    got = arms.covariance(
        *[torch.as_tensor(z) for z in (info, np.log(prior), np.log(weights), cov)]
    )
    for x, y in zip(ref, got, strict=True):
        np.testing.assert_allclose(y.numpy(), x, rtol=1.0e-11, atol=1.0e-12)
    score = gen.normal(size=(18, 2)) * 12.0
    b, _ = sparse.update(ref, score, 0.9)
    a = arms.update(got, torch.from_numpy(score), 0.9)
    np.testing.assert_allclose(a.numpy(), b, rtol=1.0e-11, atol=1.0e-12)


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize(
    "cfg",
    [
        joint.Options(),
        joint.Options(nonlinear=True, effect_odds=0.0, sweeps=3),
        joint.Options(nonlinear=True, effect_odds=0.055, temper=1.15, effects=9),
        joint.Options(
            nonlinear=True, effect_scale=1.0, effect_odds=1.0, effects=12, sweeps=5
        ),
        joint.Options(prior_precision=0.0, effect_odds=0.65, effects=12),
    ],
)
@pytest.mark.parametrize("kind", ["continuous", "binary", "small", "constant"])
def test_factual_fits(device, cfg, kind):
    gen = np.random.default_rng(1953)
    n = 320 if kind != "small" else 30
    x = gen.standard_normal((n + 55, 67))
    x[:, 0] = 1.0
    x[:, 1] = x[:, 5]
    x[:, 2] = np.sign(x[:, 2])
    t = (gen.random(n) < 0.35).astype(float)
    y = gen.standard_normal(n) + x[:n, 4] * 0.6 + 0.85 * t * x[:n, 2] * x[:n, 3]
    if kind in ("binary", "small"):
        y = (y > 0.5).astype(float)
    if kind == "constant":
        y = np.zeros(n) + 0.45
    lib = library(x)
    expected = joint.mean_prediction(lib, t, y, cfg)
    actual = arms.mean_prediction(lib, t, y, cfg, device=device)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-8, atol=1.0e-10)


def test_boundary_conditions():
    values = np.empty((124, 0))
    lib = library(values)
    t = np.arange(100) % 2
    y = t * 0.2 - 0.6
    np.testing.assert_array_equal(
        arms.mean_prediction(lib, t, y, device="cpu"), joint.mean_prediction(lib, t, y)
    )
    with pytest.raises(ValueError):
        arms.mean_prediction(lib, 0 * t, y, device="cpu")
