from dataclasses import replace

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from oci.representation_lab import history_mixture as mix
from oci.representation_lab.each_visit import Visits
from oci.representation_lab.partial_history import Bridge
from scripts.estimator_lab import calibration_bank as bank
from scripts.estimator_lab import history_sensitivity as design


def test_copies_and_new_charts_are_separate():
    rng = np.random.default_rng(7830)
    x = rng.normal(size=(150, 10))
    c = rng.normal(size=(24, 10))
    s = Study(x, rng.integers(0, 2, len(x)), rng.integers(0, 2, len(x)), c, "binary")
    records = {
        k: c if k == "full" else c + rng.normal(size=c.shape) for k in bank.MODES
    }

    def predict(study, model):
        assert len(study.x) == 150 and len(study.query) == 24 * len(bank.MODES)
        return study.query[:, :2]

    actual = bank.forecast(s, records, None, predict=predict)
    for k, y in records.items():
        np.testing.assert_array_equal(actual[k], y[:, :2])
    with pytest.raises(ValueError):
        bank.forecast(replace(s, query=c + 37), records, None, predict=predict)


def test_no_hidden_dates_or_contents():
    z = Visits(
        np.zeros((8, 5)), np.arange(-8, 0), np.arange(30, 38), np.array([0, 0, 3, 6, 8])
    )
    visible = np.arange(8) % 3 == 1
    x = mix.summaries(z.select(visible))
    hidden = replace(
        z,
        features=z.features + 12,
        dates=np.where(visible, z.dates, -3000),
        lengths=np.where(visible, z.lengths, 7200),
    )
    np.testing.assert_array_equal(x, mix.summaries(hidden.select(visible)))
    np.testing.assert_array_equal(x[0], np.zeros(x.shape[1]))
    assert np.isfinite(x).all()
    rng = np.random.default_rng(361)
    gate = mix.Gate.fit([rng.normal(i, size=(100, 9)) for i in range(4)])
    p = gate.probabilities(x)
    np.testing.assert_allclose(p.sum(1), np.ones(4))
    np.testing.assert_allclose(p[1:2], gate.probabilities(x[1:2]))


def test_mixture_probabilities_and_excluded_scenario():
    rng = np.random.default_rng(4424)
    c = {k: rng.normal(size=(100, 14)) for k in bank.MODES}
    q = {k: rng.normal(size=(9, 14)) for k in bank.MODES}
    teacher = {k: v[:, 2:4] * 0.03 + 0.5 for k, v in c.items()}
    new = {k: v[:, 2:4] * 0.03 + 0.5 for k, v in q.items()}
    p = {k: rng.dirichlet(np.ones(4), 9) for k in bank.MODES}
    actual = design.projections(c, teacher, q, new, p)
    check = p["short"][:, 0:1] * new["short"]
    for j, k in enumerate(design.KNOWN[1:], 1):
        f = Bridge.fit(c[k], teacher["full"], teacher[k])
        check += (
            p["short"][:, j : j + 1] * f.apply(q["short"], new["short"])["projected"]
        )
    np.testing.assert_allclose(actual["short"], check)
    c["short"][:] = 101
    teacher["short"][:] = 121
    q["full"][:] *= 71
    again = design.projections(c, teacher, q, new, p)
    np.testing.assert_allclose(again["short"], actual["short"])
    p["short"][:] = 0
    with pytest.raises(ValueError):
        design.projections(c, teacher, q, new, p)


def test_patient_order_for_mixed_score():
    ix = np.arange(12) % len(design.KNOWN)
    q = {
        k: np.column_stack((np.arange(12), np.full(12, j)))
        for j, k in enumerate(design.KNOWN)
    }
    out = design.choose(q, ix)
    np.testing.assert_array_equal(out[:, 1], ix)
    np.testing.assert_array_equal(out[:, 0], np.arange(12))
    with pytest.raises(ValueError):
        design.choose(q, ix - 1)
