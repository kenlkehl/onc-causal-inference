from itertools import combinations
from math import comb

import numpy as np
import pytest

from oci.representation_lab import contrast, guided


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_terms_sum_and_uniform_search_agree_with_original(degree):
    rng = np.random.default_rng(73613)
    n = 65
    x = rng.normal(size=(n + 18, 8))
    s = rng.normal(size=n)
    w = rng.uniform(0.1, 1.0, n)
    q = rng.uniform(size=x.shape[1])
    q /= q.sum()
    normal = sum(np.prod(q[list(k)]) for k in combinations(range(len(q)), degree))
    assert guided.symmetric(q, degree) == pytest.approx(normal)
    result = guided.integrate(x, s, w, q, degree, block=2, fp64=True)
    ref = contrast.scan(x, s, w, degree, block=3, fp64=True)
    base = result["uniform"]
    assert ref.log_evidence == pytest.approx(base.evidence, abs=1.0e-10)
    np.testing.assert_allclose(ref.value, base.delta[n:], atol=1.0e-10)
    assert base.size == result["guided"].size == comb(8, degree)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_nonuniform_averaging_matches_explicit_products(degree):
    rng = np.random.default_rng(317)
    n = 71
    z = rng.normal(size=(90, 6))
    s = rng.normal(size=n)
    w = rng.uniform(0.2, 1.0, n)
    q = np.array([0.2, 0.2, 0.3, 0.15, 0.1, 0.05])
    fit = guided.integrate(z, s, w, q, degree, block=5, fp64=True)["guided"]
    s = s - w * (s.sum() / w.sum())
    g = np.asarray([1.5, 4.0, 10.0]) ** 2 * n / 4096.0
    noise = s @ s / w.sum()
    norm = 0.0
    den = 0.0
    mean = np.zeros(len(z))
    for chosen in combinations(range(z.shape[1]), degree):
        ix = list(chosen)
        h = np.prod(z[:, ix], axis=1)
        h = h - (h[:n] @ w) / w.sum()
        info = w @ h[:n] ** 2
        var = max(0.65 * noise * info, (s * s) @ (h[:n] ** 2))
        projected = h[:n] @ s
        prior = np.prod(q[ix])
        for tau in g:
            norm += prior
            if info > 0.025 * w.sum():
                ratio = tau / (1.0 + tau)
                weight = (
                    prior
                    * np.exp(0.5 * ratio * projected**2 / var)
                    / np.sqrt(1.0 + tau)
                )
                den += weight
                mean += weight * ratio * (projected / info) * h
            else:
                den += prior
    np.testing.assert_allclose(fit.delta, mean / den, atol=1.0e-11)
    assert fit.evidence == pytest.approx(np.log(den / norm), abs=1.0e-11)


def test_null_scores_neutral_even_with_concentrated_prior():
    n = 24
    x = np.ones((n + 4, 6))
    q = np.r_[0.9, np.full(5, 0.02)]
    for s in (np.zeros(n), np.arange(n, dtype=float)):
        fit = guided.integrate(x, s, np.ones(n), q, 3, block=3, fp64=True)
        for result in fit.values():
            np.testing.assert_allclose(result.delta, 0.0, atol=1.0e-12)
            assert abs(result.evidence) < 1.0e-10


def test_prior_keeps_every_dimension_and_ignores_treatment_coding():
    rng = np.random.default_rng(384)
    x = rng.normal(size=(300, 14))
    t = (x[:, 1] > 0.0).astype(int)
    u = x[:, 2] + rng.normal(size=len(t))
    q = guided.main_prior(x, t, u)
    assert q.min() >= 0.25 / 14 - 1.0e-10 and q.sum() == pytest.approx(1.0)
    assert q[1] > 0.2 and q[2] > 0.2
    np.testing.assert_allclose(q, guided.main_prior(x, 1 - t, -u), atol=1.0e-9)
    with pytest.raises(ValueError):
        guided.main_prior(x, t[:-1], u)


def test_no_query_coupling_under_changes_in_other_measurements():
    rng = np.random.default_rng(56)
    n = 51
    x = rng.normal(size=(n + 12, 8))
    changed = x.copy()
    changed[n + 1 :] = 1.0e9
    s = rng.uniform(size=n)
    w = rng.uniform(size=n)
    q = np.ones(8) / 8.0
    for (tag, a), (second, b) in zip(
        guided.transformations(x, n), guided.transformations(changed, n), strict=True
    ):
        assert tag == second
        np.testing.assert_array_equal(a[: n + 1], b[: n + 1])
        first = guided.integrate(a, s, w, q, 2, fp64=True)["guided"]
        other = guided.integrate(b, s, w, q, 2, fp64=True)["guided"]
        np.testing.assert_allclose(
            first.delta[: n + 1], other.delta[: n + 1], atol=1.0e-12
        )
        assert first.evidence == other.evidence


@pytest.mark.parametrize("bound", [None, 1.0, 365.0])
def test_fixed_calibration_on_anchors_and_bounded_clipping(bound):
    rng = np.random.default_rng(742)
    ref = rng.uniform(size=(64, 2)) * (bound or 1.0)
    change = rng.normal(size=len(ref)) * (bound or 1.0) * 3.0
    out = guided.recenter(ref, change, 36, upper=bound)
    np.testing.assert_allclose(out[:36].mean(0), ref[:36].mean(0), atol=1.0e-9)
    if bound is not None:
        assert out.min() >= 0.0 and out.max() <= bound
    altered = guided.recenter(ref[:37], change[:37], 36, upper=bound)
    np.testing.assert_allclose(altered, out[:37], atol=1.0e-9)


def test_complete_factual_pipeline_and_stability_of_baseline():
    from dataclasses import replace
    from pathlib import Path

    from oci.estimator_lab import network
    from oci.estimator_lab.study import Study

    path = (
        Path(__file__).resolve().parents[1]
        / "research_models/learned_history_large/regression.npz"
    )
    model = network.load(path)
    rng = np.random.default_rng(61473)
    x = rng.normal(size=(506, 7))
    a = rng.integers(2, size=len(x))
    score = x[:, 2] * x[:, 3] * x[:, 5]
    y = (a - 0.5) * score + rng.normal(size=len(x))
    study = Study(x, a, y, rng.normal(size=(12, 7)), "continuous")
    batch, evidence = guided.predict(study, model)
    reference = network.predict(study, model)
    np.testing.assert_allclose(
        batch["locked"],
        np.column_stack([reference["mu0"], reference["mu1"]]),
        atol=1.0e-8,
    )
    assert np.isfinite(list(evidence.values())).all()
    single, other = guided.predict(replace(study, query=study.query[:1]), model)
    for k, v in batch.items():
        assert np.isfinite(v).all()
        np.testing.assert_allclose(v[:1], single[k], atol=2.0e-6)
    assert evidence["mixture_mass"] == pytest.approx(other["mixture_mass"], abs=1.0e-6)
