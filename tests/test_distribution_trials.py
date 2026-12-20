from types import SimpleNamespace

import numpy as np
import pytest

from scripts.estimator_lab import distribution_comparison as trial
from scripts.estimator_lab import distribution_inputs, lagged_transfer


def trial_example():
    case = SimpleNamespace(
        treatment=np.tile([0, 1], 40),
        response=np.arange(80) % 3,
        unit=1.0,
        event=None,
        horizon=None,
        target=np.arange(20).reshape(10, 2) / 22.0,
        description={"ot": "continuous"},
    )
    data = {
        name: np.arange(90 * 2, dtype=float).reshape(90, 2) + k
        for k, name in enumerate(distribution_inputs.FEATURES)
    }
    return data, case


def test_no_reference_or_outcome_access_and_scoring():
    x, case = trial_example()
    received = []

    def assign(s, m):
        assert not hasattr(s, "target") and not hasattr(s, "description")
        np.testing.assert_array_equal(s.a, case.treatment)
        np.testing.assert_array_equal(s.y, case.response)
        key = list(x)[len(received)]
        np.testing.assert_array_equal(s.x, x[key][:80])
        assert not np.array_equal(s.query, x[key][80:])
        received.append(s.query.copy())
        return s.query / 164.0

    rows = trial.measure(x, 80, 4, case, object(), estimator=assign)
    assert len(rows) == 8 and len(received) == 4
    for r in rows:
        view = x[r["method"]]
        h = slice(4, None) if r["origin"] == "external" else slice(None, 4)
        err = view[80:, 0][h] / 164.0 - case.target[h, 0]
        assert r["cmse"] == pytest.approx(np.mean(err**2))


def test_matched_population_and_same_patient_roles():
    data, case = trial_example()
    model = object()

    def estimator(s, m):
        return s.query / 180.0

    base = {k: next(iter(data.values())) for k in lagged_transfer.METHODS}
    views = {**data, **{k: base[k] for k in trial.REFERENCES}}
    original = lagged_transfer.assess(base, 80, 4, "continuous", case, model, estimator)
    rows = trial.measure(views, 80, 4, case, model, estimator)
    spec = {"supported": True}
    block = {"meta": spec, "rows": rows}
    chosen, d = trial.check(block, spec, original, True)
    assert d < 1.0e-14 and len(chosen) == 8
    assert trial.check(
        {"meta": {"supported": False}, "rows": []}, {"supported": False}, [], True
    ) == ([], 0.0)
    with pytest.raises(ValueError):
        trial.check(block, spec, original, False)
    with pytest.raises(ValueError):
        trial.check(block, {"supported": True, "changed": 1}, original, True)
    rows[-1]["dmse"] += 0.05
    with pytest.raises(ValueError):
        trial.check(block, spec, original, True)
    rows[0]["tvar"] += 0.02
    with pytest.raises(ValueError):
        trial.check(block, spec, original, True)
