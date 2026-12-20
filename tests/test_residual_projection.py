from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from oci.representation_lab import residual_projection as learner


@pytest.mark.parametrize("seed", range(6))
def test_weighted_simplex_against_direct_optimization(seed):
    rng = np.random.default_rng(9817 + seed)
    z = rng.normal(size=(300, 2))
    if seed == 1:
        z[:, 1] = z[:, 0]
    if seed == 2:
        z *= 0
    r = rng.normal(size=300)
    h = np.exp(0.3 * rng.normal(size=300))
    y = (2 + z @ rng.normal(size=2)) * r + rng.normal(size=300)
    fit = learner.triangle(z, y, multiplier=r, importance=h)
    assert fit.weight.min() >= 0 and fit.weight.sum() < 1 + 1.0e-12

    def loss(b):
        return np.mean(h * (y - r * (b[0] + z @ b[1:])) ** 2)

    ref = minimize(
        loss,
        np.zeros(3),
        method="SLSQP",
        bounds=[(None, None), (0, 1), (0, 1)],
        constraints={"type": "ineq", "fun": lambda b: 1 - b[1:].sum()},
        tol=1.0e-12,
    )
    assert ref.success
    assert loss(np.r_[fit.offset, fit.weight]) == pytest.approx(ref.fun, abs=1.0e-8)


def toy():
    rng = np.random.default_rng(5)
    z = np.linspace(-1, 1, 7)
    p = np.repeat(np.arange(2.0, 9.0) / 10.0, 10)
    a = np.concatenate([(np.arange(10) < k).astype(float) for k in range(2, 9)])
    x = np.repeat(z, 10)
    hybrid = np.column_stack([x, x + np.sin(x * 4)])
    trees = np.column_stack([x**2, 2 * x**2])
    m = x - 2.0 * np.sin(10.0 * x) + rng.normal(size=7).repeat(10)
    return learner.Forecast(p, m, hybrid, trees), a


def test_oracle_propensity_targets_population_even_with_wrong_response_model():
    # Ten patients per group, with the exact specified treatment probability.
    oof, a = toy()
    z = oof.contrasts()
    effect = 0.6 + z @ np.array([0.15, 0.35])
    y = a * effect + 3.0 * np.cos(z[:, 0])
    fits = learner.contrast_fit(oof, a, y)
    np.testing.assert_allclose(fits["project"].apply(z), effect, atol=1.0e-12)
    assert fits["fixed"].offset == pytest.approx(effect.mean(), abs=1.0e-12)
    overlap = learner.contrast_fit(oof, a, y, overlap=True)
    assert overlap["fixed"].offset == pytest.approx(
        np.average(effect, weights=oof.p * (1 - oof.p))
    )
    assert abs(overlap["fixed"].offset - effect.mean()) > 0.01


def test_zero_effect_recovered_with_correct_prognosis_and_no_assignment_information():
    oof, a = toy()
    wrong = replace(oof, p=np.full_like(a, 0.57))
    forecasts, info = learner.apply(
        wrong, a, wrong.m, [wrong], wrong.hybrid, bounded=False
    )
    assert set(forecasts) == set(learner.METHODS)
    assert info["scale"] == pytest.approx(0.0)
    np.testing.assert_allclose(
        forecasts["project"], np.column_stack([wrong.m, wrong.m]), atol=1.0e-10
    )


def test_swapping_treatment_inverts_forecasts_and_preserves_mixture():
    oof, a = toy()

    def flip(x):
        return replace(x, p=1 - x.p, hybrid=x.hybrid[:, ::-1], trees=x.trees[:, ::-1])

    y = oof.m + a**2 + 0.35 * oof.trees[:, 0] * a
    direct, _ = learner.apply(oof, a, y, [oof], oof.hybrid, bounded=False)
    q = flip(oof)
    inverse, _ = learner.apply(q, 1 - a, y, [q], q.hybrid, bounded=False)
    for k in direct:
        np.testing.assert_allclose(inverse[k][:, ::-1], direct[k], atol=1.0e-10)
    m = oof.marginal()
    predicted = m[:, 0] + learner.mean_fit(oof, y).apply(m[:, 1:] - m[:, :1])
    for k in ("fixed", "project", "overlap", "scale", "shift"):
        np.testing.assert_allclose(
            (direct[k] * np.column_stack([1 - oof.p, oof.p])).sum(1),
            predicted,
            atol=1.0e-10,
        )


def study(ot):
    rng = np.random.default_rng(1176)
    x = rng.normal(size=(180, 6))
    a = (x[:, 0] + rng.normal(size=len(x)) > 0).astype(float)
    y = 0.5 * x[:, 2] + rng.normal(size=len(x)) + 0.4 * x[:, 4] * a
    query = x[:8] + 0.5
    if ot == "rmst":
        t = rng.exponential(525.0, size=len(x))
        censor = rng.exponential(1100.0, size=len(x))
        return Study(
            x, a, np.minimum(t, censor), query, ot, (t < censor).astype(float), 365.0
        )
    if ot == "binary":
        y = (y > 0).astype(float)
    x[::9, 0] = np.nan
    return Study(x, a, y, query, ot)


def test_held_patients_are_excluded_from_base_fits():
    s = study("continuous")
    train, held = np.arange(50, 180), np.arange(50)
    changed = replace(
        s, a=np.r_[1 - s.a[held], s.a[train]], y=np.r_[s.y[held] + 90.0, s.y[train]]
    )
    parts = [learner.fold_inputs(v, train, held) for v in (s, changed)]
    for k in ("x", "a", "query", "y"):
        np.testing.assert_array_equal(getattr(parts[0], k), getattr(parts[1], k))
    assert not np.array_equal(
        learner.outcomes(s, train, held), learner.outcomes(changed, train, held)
    )


def test_rmst_uses_other_patients_for_followup_model():
    s = study("rmst")
    train, held = np.arange(30, 180), np.arange(30)
    base = learner.outcomes(s, train, held)
    changed = s.y.copy()
    changed[0] *= 0.1
    new = learner.outcomes(replace(s, y=changed), train, held)
    np.testing.assert_allclose(base[1:], new[1:], atol=1.0e-12)
    complete = replace(s, event=np.ones(s.n))
    np.testing.assert_allclose(
        learner.outcomes(complete, train, held), complete.y[held] / 365.0
    )
    scaled = replace(s, y=s.y * 10, horizon=3650.0)
    np.testing.assert_allclose(learner.outcomes(scaled, train, held), base, atol=1.0e-9)


@pytest.mark.parametrize("ot", ("binary", "continuous", "rmst"))
def test_units_valid_and_new_patients_do_not_affect_each_other(ot):
    s = study(ot)
    model = network.load(Path("research_models/learned_history_large/regression.npz"))
    forecasts, info = learner.predict(s, model)
    few, _ = learner.predict(replace(s, query=s.query[:2]), model)
    assert set(forecasts) == set(learner.METHODS)
    for name, m in forecasts.items():
        assert m.shape == (8, 2)
        assert np.isfinite(m).all()
        if ot != "continuous":
            assert m.min() >= 0 and m.max() <= s.unit
        np.testing.assert_allclose(few[name], m[:2], atol=2.0e-7)
    assert all(0 <= v <= 1 + 1.0e-10 for v in info.values())
    if ot == "rmst":
        assert forecasts["project"].max() > 2
