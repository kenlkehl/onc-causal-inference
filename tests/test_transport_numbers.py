from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.estimator_lab import transport_eval as original
from scripts.estimator_lab import transport_numbers as numbers
from scripts.estimator_lab import transport_replay as replay
from scripts.estimator_lab import transport_trial as trial


def test_transport_disjoint_and_same_encoding(tmp_path):
    meta = {
        "block": 64,
        "codec": 1,
        "encoder": 2,
        "vocab": 3,
        "code": 4,
        "group": "transport",
        "notes": 5,
        "tokens": 6,
    }
    sources = {"base": {**meta, "group": "auxiliary"}}
    rows = np.array([1, 3, 4])
    numbers.check_spec(meta, sources, [2, 5], rows)
    with pytest.raises(ValueError, match="overlap"):
        numbers.check_spec(meta, sources, [2, 4], rows)
    with pytest.raises(ValueError, match="changed"):
        numbers.check_spec({**meta, "encoder": 8}, sources, [2, 5], rows)
    path = tmp_path / "test.npz"
    np.savez(path, rows=rows, **{k: np.ones((3, 80)) for k in numbers.INPUTS})
    numbers.arrays(path, rows)
    with pytest.raises(AssertionError):
        numbers.arrays(path, rows[::-1])
    np.savez(
        path,
        rows=rows,
        outcome=np.zeros(3),
        **{k: np.ones((3, 80)) for k in numbers.INPUTS},
    )
    with pytest.raises(ValueError, match="unexpected"):
        numbers.arrays(path, rows)


@pytest.mark.parametrize("ot", ["binary", "continuous", "rmst"])
def test_replay_matches_original_scores_and_never_reads_oracle(ot):
    rng = np.random.default_rng(1877)
    x = rng.normal(size=(310, 70))
    n, internal = 230, 35
    dataset = trial.observe(trial.make(x, n, 7, "step3"), n, 7, ot, True)
    other = replace(dataset, target=np.zeros_like(dataset.target), labels={})
    split = SimpleNamespace(n=n, internal=internal)
    new = {k: x[:, :20] for k in numbers.INPUTS}
    old = {"large": x[:, :20], "numeric": x[:, 20:40]}
    inputs = replay.matrices(old, new)
    assert inputs["series_amounts"].shape[1] == 60

    def fixed(s, _):
        assert not hasattr(s, "target") and not hasattr(s, "labels")
        return 0.5 * (1 + np.tanh(s.query[:, :2])) * s.unit

    predictions = {
        k: replay.forecast(v, n, dataset, ot, None, estimator=fixed)
        for k, v in inputs.items()
    }
    for key, v in inputs.items():
        check = replay.forecast(v, n, other, ot, None, estimator=fixed)
        np.testing.assert_array_equal(check, predictions[key])
    ref = original.evaluate(
        dataset,
        ot,
        {k: x for k in original.CONDITIONS},
        n,
        internal,
        None,
        estimator=fixed,
    )
    scores = replay.paired(dataset, ot, x, split, predictions, ref)
    assert len(scores) == len(original.SPLITS) * (
        len(replay.METHODS) + len(replay.REFERENCES)
    )
    for row in scores:
        if row["method"] in replay.METHODS:
            comparison = next(
                v
                for v in ref
                if v["origin"] == row["origin"] and v["method"] == "large"
            )
            assert row == {**comparison, "method": row["method"]}
    with pytest.raises(AssertionError):
        replay.paired(other, ot, x, split, predictions, ref)
