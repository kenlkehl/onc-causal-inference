"""Source categories are for post-evaluation scoring only."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab.transport_sources import classify, residual, standardized


def test_source_order_and_query_separation():
    names = ["pro_a", "has_pro_modality"] + ["other_" + str(i) for i in range(68)]
    data = pd.DataFrame(
        [
            {
                "origin": "external",
                "assignment": "randomized",
                "common": "[0]",
                "modifiers": "[5,1]",
            },
            {
                "origin": "external",
                "assignment": "selected",
                "common": "[11]",
                "modifiers": "[]",
            },
            {
                "origin": "internal",
                "assignment": "selected",
                "common": "[0]",
                "modifiers": "[0]",
            },
        ]
    )
    f = classify(data, names)
    assert f.report_common.tolist() == [True, False]
    assert f.report_modifiers.tolist() == [True, False]
    data.loc[1, "modifiers"] = json.dumps([len(names)])
    with pytest.raises(ValueError):
        classify(data, names)


def test_residual_differences_are_paired_and_signed():
    rows = []
    for family, sign, bias in [("a", -1, 0.04), ("b", 1, 0.01), ("c", 1, 0.01)]:
        for assignment in ("selected", "randomized"):
            rows.append(
                {
                    "family": family,
                    "law": "x",
                    "rep": 0,
                    "ot": "binary",
                    "method": "text",
                    "sign": sign,
                    "report_common": True,
                    "assignment": assignment,
                    "dbias": 0.4 + (sign * bias if assignment == "selected" else 0),
                }
            )
    t = pd.DataFrame(rows).sample(frac=1, random_state=42)
    result = residual(t).iloc[0]
    assert result.pairs == 3
    assert [result.aligned, result.low, result.high] == pytest.approx([2, 1, 2.5])
    with pytest.raises(ValueError):
        residual(t.iloc[1:])


def test_standardization_uses_reference_frequencies_and_pooled_moments():
    rows = []
    for reported, frequencies in ((True, (1, 3)), (False, (2, 1))):
        for law, count, mse in zip(
            ("step1", "surface3"), frequencies, (0.0, 1.0), strict=True
        ):
            rows.extend(
                [
                    {
                        "report_modifiers": reported,
                        "ot": "continuous",
                        "method": "text",
                        "law": law,
                        "order": int(law[-1]),
                        "dmse": mse,
                        "dave": mse * 0.5,
                        "dcmse": mse * 0.5,
                        "dvar": 1.0,
                        "cmse": mse,
                        "tmse": 0.0,
                    }
                ]
                * count
            )
    data = pd.DataFrame(rows)
    result = standardized(data)
    np.testing.assert_allclose(result.cate, np.sqrt(0.75))
    np.testing.assert_allclose(result.avg, np.sqrt(0.375))
    np.testing.assert_allclose(result.gain, 62.5)
    np.testing.assert_allclose(result.arm, np.sqrt(0.375))
    with pytest.raises(ValueError):
        standardized(data.iloc[:-1])
