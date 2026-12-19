import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab.development_choice import compare
from scripts.estimator_lab.shrink import compare as compare_shrinkage


def test_ratios_compare_same_population_and_weight_outcomes_equally():
    f = pd.DataFrame(
        [
            {
                "panel": a,
                "ot": "binary",
                "method": m,
                "cate": v * 2,
                "avg": v,
                "cerr": v * 3,
                "terr": v * 4,
                "cal": v * 5,
            }
            for a, m, v in [
                ("group", "full", 0.25),
                ("group", "intermediate", 1.0),
                ("rest", "intermediate", 7.0),
                ("rest", "full", 14.0),
            ]
        ]
    )
    values, out = compare(f)
    assert list(values["index"]) == pytest.approx([0.25, 1.0, 1.0, 2.0])
    assert out.loc["full", "index"] == pytest.approx(0.5**0.5)
    assert out.loc["full", "worst_index"] == pytest.approx(2.0)
    assert out.loc["intermediate", "index"] == pytest.approx(1.0)
    f.loc[1, "avg"] = 0.0
    with pytest.raises(ValueError):
        compare(f)


def test_shrinkage_reports_the_integer_size_of_the_smaller_arm():
    n = np.full(5, 277)
    counts = np.array([124, 125, 126, 152, 153])
    info = np.column_stack([n * 0, n, n * 0, n * 0, counts / n])
    result = compare_shrinkage(
        np.zeros((5, 120)),
        info,
        np.zeros((5, 4, 14)),
        np.zeros((5, 2, 2, 28, 28)),
        np.zeros((5, 2, 2, 28)),
        [0.0, 1.0],
    )
    assert result["limited"]["n"] == 2
    assert result["ample"]["n"] == 3
