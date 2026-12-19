import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab import dose, span_check


def test_span_distinguishes_low_amplitude_from_wrong_direction():
    v = np.array([1, -1, 1, -1.0])
    w = np.array([1, 1, -1, -1.0])
    h = np.column_stack([w, 2 * w + 3, np.zeros(4)])
    assert span_check.span_energy(v, h)[1] == 1
    assert span_check.span_energy(v, h)[0] == pytest.approx(0.0)
    u = span_check.diagnose(v, np.column_stack([h, v + 6]), 0.1 * v + 10)
    assert u["aligned"] == pytest.approx(1.0)
    assert u["dcmse"] == pytest.approx(0.81)
    assert u["rank"] == 2
    row = span_check.summarize(pd.DataFrame([{**u, "ot": "binary", "k": 1}]), ["ot", "k"]).iloc[0]
    assert row["scalar"] == pytest.approx(100)
    assert row["gain"] == pytest.approx(19)
    with pytest.raises(ValueError):
        span_check.span_energy(v, h[:-1])


@pytest.mark.parametrize("idx", [0, 1, 2])
def test_matched_dose(idx):
    cases = list(dose.studies(idx, widths=(8, 16), sizes=(1280, 1600), q=48))
    df = pd.DataFrame([s.labels for s in cases])
    f = dose.equalize(df)
    assert len(f) == 3 * 2 * 2 * 2
    assert not f.duplicated(["n", "p", "law", "policy"]).any()
    for ex in cases:
        y = ex.study.y
        label = ex.labels
        for old in cases:
            if label["law"] != old.labels["law"]:
                continue
            np.testing.assert_array_equal(ex.target, old.target)
            if label["p"] == old.labels["p"]:
                np.testing.assert_array_equal(ex.study.query, old.study.query)
                n = min(ex.study.n, old.study.n)
                np.testing.assert_array_equal(ex.study.x[:n], old.study.x[:n])
            if label["policy"] == old.labels["policy"]:
                n = min(len(y), old.study.n)
                np.testing.assert_array_equal(y[:n], old.study.y[:n])
                np.testing.assert_array_equal(ex.study.a[:n], old.study.a[:n])
