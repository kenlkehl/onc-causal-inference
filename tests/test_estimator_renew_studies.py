from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab.renew_studies import REPEATS, estimate, renew


@dataclass(frozen=True)
class Spec:
    seed: int
    parameters: str


def test_new_repetition_within_specification():
    a = Spec(14, "a")
    b = Spec(14, "b")
    seq = [renew(a, i) for i in range(REPEATS)]
    assert len(set(seq)) == REPEATS
    assert {s.parameters for s in seq} == {"a"}
    assert a not in seq
    assert all(renew(a, i).seed == renew(b, i).seed for i in range(REPEATS))
    with pytest.raises(ValueError):
        renew(a, REPEATS)


def test_paired_aggregation_requires_same_observations():
    rows = []
    for k in range(REPEATS):
        for i in range(2):
            for method, err in [("locked", 0.04), ("blend", 0.01)]:
                rows.append(
                    {
                        "rep": k,
                        "index": i,
                        "method": method,
                        "source": str((k, i)),
                        "ot": "binary",
                        "dmse": err,
                        "dave": err / 4,
                        "cmse": err,
                        "tmse": err,
                        "ccalsq": err,
                        "tcalsq": err,
                        "dvar": 0.08,
                        "dcmse": err,
                    }
                )
    df = pd.DataFrame(rows)
    scores = list(estimate(df))
    np.testing.assert_allclose([s["change"] for s in scores], [-10, -5, -10, -10, 37.5])
    assert all(s["improved"] == REPEATS for s in scores)
    with pytest.raises(ValueError):
        list(estimate(df.iloc[:-1]))
