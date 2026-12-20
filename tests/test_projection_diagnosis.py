"""The nuisance diagnostic replays real fitting operations on factual data."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from oci.estimator_lab.study import Study
from oci.representation_lab import residual_projection as projection
from scripts.estimator_lab import projection_diagnosis as diag


def test_nuisance_replay_matches_production_folds(monkeypatch):
    rng = np.random.default_rng(146)
    n = 580
    x = rng.normal(size=(n + 20, 9))
    p = 0.5 + 0.29 * np.sign(x[:n, 2] * x[:n, 4])
    a = (rng.random(n) < p).astype(float)
    m = 0.5 - 0.3 * np.sign(x[:n, 2] * x[:n, 4])
    y = (rng.random(n) < m).astype(float)
    s = Study(x[:n], a, y, x[n:], "binary")
    monkeypatch.setattr(
        projection, "treatment_forecast", lambda t, model: np.zeros((len(t.query), 2))
    )
    held, response, _ = projection.crossfit(s, None)
    estimates = projection.contrast_fit(held, a, response)
    pa, ma, c = diag.terms(s.x, s.a, s.y)
    np.testing.assert_allclose(pa, held.p, atol=1e-10)
    np.testing.assert_allclose(ma, held.m, atol=1e-10)
    assert c == pytest.approx(estimates["fixed"].offset, abs=1e-10)
    parts = diag.decompose(a, y, pa, ma, c, p, m)
    assert c == pytest.approx(parts["shared"] + parts["noise"])
    assert abs(parts["shared"]) > 0.01
    with pytest.raises(AssertionError):
        diag.decompose(a, y, pa, ma, c + 0.1, p, m)


def test_zero_product_if_one_nuisance_is_exact():
    p = np.array([0.8, 0.4, 0.7, 0.1, 0.6])
    m = np.array([0.1, 0.3, 0.45, 0.8, 0.15])
    a = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    y = 1 - a
    for u, v in ((p + 0.03, m), (p, m - 0.08)):
        h = 1 / (u * (1 - u))
        w = h * (a - u)
        estimate = (w @ (y - v)) / (w @ (a - u))
        result = diag.decompose(a, y, u, v, estimate, p, m)
        assert result["shared"] == 0
        assert result["noise"] == pytest.approx(estimate)


def test_summary_rejects_duplicates():
    d = pd.DataFrame(
        product(
            range(diag.population.SITES), ("table", "rotation"), ("observed", "random")
        ),
        columns=["site", "view", "policy"],
    )
    d["family"] = d["site"].map(lambda i: diag.population.FAMILIES[i % 4])
    d["n"] = d["site"].map(lambda i: diag.population.CONTEXT[(i // 4) % 2])
    for k in [
        "hybrid",
        "project",
        "fixed",
        "raw",
        "shared",
        "assignment",
        "response",
        "noise",
    ]:
        d[k] = 0.05
    d["shared"] = 0.05
    d["noise"] = 0.0
    d["assignment"] = -d["response"]
    d["propensity_mse"] = 0.0036
    d["risk_mse"] = 0.01
    summary = diag.summarize(d)
    assert len(summary) == 16
    np.testing.assert_allclose(summary.shared, 5.0)
    np.testing.assert_allclose(summary.propensity, 6.0)
    with pytest.raises(ValueError, match="incomplete"):
        diag.summarize(pd.concat([d.iloc[1:], d.iloc[1:2]]))
