from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from oci.estimator_lab import network as ens
from oci.estimator_lab.experts import Predictions as Bank
from oci.estimator_lab.study import Study
from oci.learned_study import composition as c
from oci.learned_study import evidence, mixture, search
from oci.learned_study import levels as m
from scripts.estimator_lab import fit_composition as fit


def test_randomized_losses_exactly_average_to_full_data():
    # Test complete individual potential responses, one observed in any draw.
    rng = np.random.default_rng(441)
    p = 4
    z = rng.normal(size=(p, 2, 2, 3))
    z[:, :, 0] = z[0, :, 0]
    arms = rng.uniform(size=(p, 2))
    a = m.one(3, 0)
    w = 0.2 * m.one(3, 1) + 0.8 * c.swap(3)
    w[1] *= 0.6
    center, scale = 0.75, 0.45
    diffs = []
    study = SimpleNamespace(outcome="binary", unit=1.0)
    for row in product([0, 1], repeat=p):
        group = np.array(row, dtype=np.uint8)
        y = arms[np.arange(p), group]
        # Deliberately use clipped control variates with unbounded fitted values.
        g, h = m.moments(z, group.astype(float), y, center=center, scale=scale, upper=1.0)
        diffs.append(c.loss(g[None], h[None], w, reference=a)[0])
        gs, hs = c.statistics(z, study, group, y)
        np.testing.assert_allclose(
            c.loss(gs[None], hs[None], w, reference=a)[0] * 0.4**2, diffs[-1] * scale**2
        )

    def errors(weights):
        residual = m.means(z, weights) - arms
        diff = np.stack([residual.mean(1), residual[:, 1] - residual[:, 0]])
        return np.column_stack([(diff**2).mean(1), diff.mean(1) ** 2]) / scale**2

    np.testing.assert_allclose(np.mean(diffs, 0), errors(w) - errors(a), atol=2e-12)


def test_neural_components_match_both_arms():
    rng = np.random.default_rng(211)
    x = rng.normal(size=(192, 8))
    study = Study(
        x[:171], rng.binomial(1, 0.4, 171), rng.normal(33.0, 4.0, 171), x[171:], "continuous"
    )
    net = mixture.Paired(mixture.Architecture(width=12)).eval()
    obs = evidence.prepare(study, refine=True, budget=search.Budget(10, 18, 28, 56))
    np.testing.assert_allclose(
        m.means(m.neural(obs, net)[..., None], m.one(1, 0)), net.respond(obs).numpy(), rtol=2.0e-6
    )


def test_reference_components_match_clipped_and_unclipped(monkeypatch):
    rng = np.random.default_rng(24)
    weights = rng.dirichlet(np.ones(3), size=4)
    monkeypatch.setattr(ens, "channel_weights", lambda *args: weights)
    bank = SimpleNamespace(
        output=rng.normal(size=(19, 2, 3)),
        anchors=rng.normal(size=(33, 2, 3)),
        support=(True, True),
        features=None,
    )
    bank.design = lambda: Bank.design(bank)
    z = m.ensemble(bank, None)[..., None]
    for t in ("binary", "continuous", "rmst"):
        s = SimpleNamespace(outcome=t, unit=1.0 if t == "binary" else 2.0)
        out = m.means(z, m.one(1, 0), upper=None if t == "continuous" else s.unit)
        np.testing.assert_allclose(out, ens.combine(s, bank, weights))


def test_quadratic_solver_and_constraints():
    for midpoint in [True, False]:
        r = np.array([-0.3, 0.2, 0.3, -0.4, 0.5, 0.9])
        x = c.solve(np.eye(6), r, midpoint=midpoint, penalty=0.0)
        np.testing.assert_allclose(
            x[0], [0.0, 0.45, 0.55] if midpoint else [0.0, 0.2, 0.3], atol=1e-6
        )
        np.testing.assert_allclose(x[1], [0.0, 0.3, 0.7], atol=1e-6)
        np.testing.assert_allclose(
            c.solve(np.zeros((6, 6)), np.zeros(6), midpoint=midpoint),
            [[1, 0, 0], [1, 0, 0]],
            atol=1e-6,
        )
    with pytest.raises(ValueError):
        c.solve(-np.eye(6), r, midpoint=False)
    with pytest.raises(ValueError):
        m.means(np.zeros((3, 2, 2, 2)), m.one(2, 0) * 0.7)


def test_fit_does_not_learn_from_reserved_outcomes():
    n = 36
    rng = np.random.default_rng(690)
    meta = pd.DataFrame(
        {
            "index": np.arange(n),
            "held": np.arange(n) % 4 == 0,
            "endpoint": ["binary", "rmst", "continuous"] * (n // 3),
            "support": True,
        }
    )
    term = rng.normal(size=(n, 2, 2, 6, 6))
    gram = term @ term.swapaxes(-1, -2)
    rhs = rng.normal(size=(n, 2, 2, 6))
    w, loss = fit.analyze(meta, gram, rhs)
    rhs[meta.held] *= -100.0
    new, other = fit.analyze(meta, gram, rhs)
    assert w == new
    assert not loss.equals(other)
    assert not loss[loss.method == "ensemble"].patient.any()
    assert len(loss) == 5 * n
