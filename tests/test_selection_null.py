from types import SimpleNamespace

import numpy as np
import pytest

from scripts.estimator_lab import selection_null as audit


def test_contributions_can_be_negative_and_add_to_variance():
    rng = np.random.default_rng(730)
    q = rng.normal(size=24)
    centered = np.zeros((len(q), len(audit.adaptive.NAMES)))
    centered[:, 1] = q - q.mean()
    centered[:, 2] = -centered[:, 1]
    weights = np.zeros((4, centered.shape[1]))
    weights[3, 1:3] = [0.8, 0.2]
    arms = np.column_stack([np.zeros(len(q)), q * 0.6 + 9])
    rows = audit.components(arms, weights, centered, 2)
    assert rows[2]["contribution"] < 0
    assert sum(x["contribution"] for x in rows) == pytest.approx(np.var(q * 0.3))
    with pytest.raises(ArithmeticError):
        audit.components(arms, weights, centered * 2, 2)


def test_group_means_explain_exactly_the_between_component():
    x = np.array([1.0, 1.0, 2.0, 4.0, 11.0])
    g = np.arange(5) < 2
    s = audit.partition(x, g)
    assert s["variance"] == pytest.approx(s["between"] + np.var(x[~g]) * 0.6)
    assert s["location"] + s["variance"] == pytest.approx(
        0.4 * s["inside"] + 0.6 * s["outside"]
    )
    with pytest.raises(ValueError):
        audit.partition(x, np.zeros_like(g))


def test_residual_product_agrees_with_exact_frequency_under_null():
    # Each stratum has the exact specified rate. Both arms have the same outcome.
    a = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    y = np.array([1.5] * 4 + [2.0] * 4)
    p = np.array([0.25] * 4 + [0.75] * 4)
    member = np.arange(8) < 4
    s = SimpleNamespace(a=a, y=y, n=len(y))
    e = np.full(8, 0.6)
    m = np.full(8, 3.0)
    rows = audit.leakage(
        s, y, p, 2, {"none": (e, m), "one": (p, m), "other": (e, y)}, member
    )
    assert len(rows) == 9
    for row in rows:
        assert row["actual_square"] == pytest.approx(row["expected_square"])
        if row["nuisance"] == "none":
            assert row["expected_square"] > 0
        else:
            assert row["expected_square"] == 0
    assert rows[1]["expected_square"] == pytest.approx(
        ((0.25 - 0.6) * (1.5 - 3) / 2 / (0.25 * 0.75 + (0.25 - 0.6) ** 2)) ** 2
    )
