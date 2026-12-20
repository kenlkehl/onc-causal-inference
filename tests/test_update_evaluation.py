"""The scoring pass checks each unmodified forecast before reuse."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from oci.representation_lab import patient_update as u
from scripts.estimator_lab import update_evaluation as ev


def example():
    y = np.array([[0.1, 0.8], [0.4, 0.4]])
    study = SimpleNamespace(query=np.ones((2, 4)), outcome="binary", unit=1.0)
    return SimpleNamespace(study=study, target=y, unit=1.0)


def test_reference_and_matching(monkeypatch):
    ex = example()
    reference = np.array([[0.3, 0.8], [0.2, 0.7]])
    z = u.Encoded(None, None, reference, False, 0.0, 1.0)
    monkeypatch.setattr(u, "encode", lambda *args: z)
    monkeypatch.setattr(u, "predict", lambda v, nets: v.base * 0.5)
    estimators = {k: [SimpleNamespace(kind=k)] * 3 for k in ev.update_fit.FITS}
    forecasts = ev.forecasts(ex.study, None, None, estimators)
    np.testing.assert_allclose(forecasts["half"], reference * 0.75)
    archived = ev.metrics.score(reference, ex)
    reports = ev.assess(ex, forecasts, archived)
    assert reports["reference"] == archived
    archived["cmse"] += 0.1
    with pytest.raises(AssertionError):
        ev.assess(ex, forecasts, archived)
    estimators["study"].pop()
    with pytest.raises(ValueError):
        ev.forecasts(ex.study, None, None, estimators)


def test_panels_with_different_repeat_counts_receive_equal_weight():
    data = []
    for panel, n in (("alpha", 2), ("beta", 5)):
        e = example()
        for j in range(n):
            for method in ev.METHODS:
                err = 0.05 if panel == "alpha" else 0.15
                pred = e.target + np.array([0.0, err])
                data.append(
                    {
                        "panel": panel,
                        "case": j,
                        "method": method,
                        "ot": "binary",
                        "n": 1800,
                        "block": 0,
                        "constant": False,
                        **ev.metrics.score(pred, e),
                    }
                )
    df = pd.DataFrame(data)
    rows = ev.comparisons(df)
    assert len(rows["omit"]) == 2 * len(ev.METHODS)
    assert (rows["constant"].panels == 2).all()
    np.testing.assert_allclose(rows["sample"].cate, np.sqrt(125))
    with pytest.raises(ValueError):
        ev.comparisons(df.iloc[:-1])
    with pytest.raises(ValueError):
        ev.comparisons(pd.concat((df, df)))
    df.loc[1, "ot"] = "continuous"
    with pytest.raises(ValueError):
        ev.comparisons(df)
