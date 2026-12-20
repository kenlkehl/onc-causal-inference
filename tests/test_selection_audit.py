import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab import selection_audit as audit


def test_shift_reverses_sign_under_exchange_and_constant_treatment():
    x = np.array([[0.1, 0.2], [0.5, 0.8]])
    strong = np.array([0.2, 0.8])
    shift = audit.expected_shift(x, strong)
    assert shift == pytest.approx({"c": -0.12, "t": 0.18, "d": 0.30})
    assert audit.expected_shift(x, np.array([0.8, 0.8])) == pytest.approx(
        {"c": 0.0, "t": 0.0, "d": 0.0}
    )
    assert audit.expected_shift(x[:, ::-1], 1 - strong) == pytest.approx(
        {"c": 0.18, "t": -0.12, "d": -0.30}
    )
    with pytest.raises(ValueError):
        audit.expected_shift(x, np.array([0.0, 1.0]))


def dataset():
    raw = []
    truth = []
    for j, d in enumerate((0.06, -0.06, 0.18, -0.18)):
        ref = {"cohort": "x", "law": "test", "repeat": j, "ot": "binary"}
        truth.append({**ref, "c": -d / 2, "t": d / 2, "d": d, "center": 0.0, "sd": 0.0})
        for p in ("random", "observed"):
            bias = 0.01 + (0.4 * d if p == "observed" else 0.0)
            raw.append(
                {
                    **ref,
                    "cbias": -bias / 2,
                    "tbias": bias / 2,
                    "dbias": bias,
                    "dmse": bias**2,
                    "dcmse": 0.0,
                    "supported": True,
                    "policy": p,
                    "oracle": str(j),
                    "censor": "none",
                    "method": "frozen",
                    "ate": 0.0,
                    "variation": 0.0,
                }
            )
    return truth, pd.DataFrame(raw)


def test_direction_measures_error_missed_by_signed_average():
    ref, labels = dataset()
    paired = audit.paired(ref, labels)
    summary = audit.summary(paired).iloc[0]
    assert summary.pairs == 4
    assert summary.cate_random == pytest.approx(1.0)
    assert summary.dresidual == pytest.approx(0.4)
    assert summary.cresidual == pytest.approx(0.4)
    assert summary.tresidual == pytest.approx(0.4)
    assert summary.dactual == pytest.approx(0.4 * summary.dexpected)
    assert summary.dpre == pytest.approx(0.0)
    assert summary.dpost - summary.dpre == pytest.approx(summary.dresidual)


def test_unmatched_and_mismatched_outcomes_rejected():
    ref, labels = dataset()
    with pytest.raises(ValueError):
        audit.paired(ref, labels.iloc[:-1])
    labels.loc[0, "oracle"] = "unrelated"
    with pytest.raises(ValueError):
        audit.paired(ref, labels)
    ref, labels = dataset()
    labels.loc[0, "ate"] = -0.025
    with pytest.raises(ValueError):
        audit.paired(ref, labels)
