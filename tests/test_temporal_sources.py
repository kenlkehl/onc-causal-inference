from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab import temporal_sources as study


def test_comparisons_require_identical_observations_and_expected_support():
    old = {"cohort": "one", "frozen": "experiment", "study": "A", "supported": True}
    observations = {"risk": 0.51}
    record = {"spec": old, "details": observations, "scores": {"reader": {"mse": 0.2}}}
    assert study.checked(record, old, observations, ["reader"]) == record["scores"]
    for k, v in (("study", "B"), ("supported", False), ("frozen", "other")):
        with pytest.raises(ValueError):
            study.checked(record, {**old, k: v}, observations, ["reader"])
    with pytest.raises(ValueError):
        study.checked(record, old, {}, ["reader"])
    with pytest.raises(ValueError):
        study.checked(record, old, observations, ["reader", "alt"])
    record["scores"]["reader"]["mse"] = np.nan
    with pytest.raises(ValueError):
        study.checked(record, old, observations, ["reader"])
    assert not set(study.READINGS).intersection(study.amount_assess.VIEWS)
    assert not set(study.READINGS).intersection(study.path_panel.VIEWS)
    assert len(set(study.SCENARIOS)) == 42


def test_replay_joins_paired_readers_and_scores_both_arms():
    q = np.array([[0.7, 0.6], [0.7, 0.81], [0.8, 0.88]])
    ex = SimpleNamespace(
        study=SimpleNamespace(query=np.ones((len(q), 4)), outcome="binary", unit=1.0),
        target=q,
        unit=1.0,
    )
    rows = []
    for i in ("one", "two"):
        for j, k in enumerate(study.READINGS):
            e = study.metrics.score(q + 0.01 * j, ex)
            rows.append(
                {
                    "method": k,
                    "cohort": i,
                    "ot": "binary",
                    "law": "level",
                    "family": "single",
                    "policy": "random",
                    "size": "large",
                    **e,
                }
            )
    df = pd.DataFrame(rows)
    outcome = dict(study.comparisons(df))
    assert len(outcome["omit"]) == 2 * len(study.READINGS)
    overall = outcome["overall"].set_index("method")
    np.testing.assert_allclose(overall.cate, 0.0, atol=1.0e-9)
    np.testing.assert_allclose(
        overall.loc[list(study.READINGS), "arm"], np.arange(len(study.READINGS))
    )
    with pytest.raises(ValueError):
        dict(study.comparisons(df.iloc[1:]))
    with pytest.raises(ValueError):
        dict(study.comparisons(pd.concat([df, df])))
