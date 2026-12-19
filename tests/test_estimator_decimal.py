import pytest

from scripts.estimator_lab.chart_decimals import numeric_terms
from scripts.estimator_lab.residual_notes import phrases, scrub


def test_exact_numeric_removal_and_ordinary_terms():
    old = [{"definition": "1 = One state. 0 = Other state."}]
    assert numeric_terms(old) == (phrases(old), False)
    values = old + [{"definition": "1 = Tumor thickness is 2.1 mm. 0 = Tumor thickness is 0.8 mm."}]
    terms, is_numeric = numeric_terms(values)
    assert is_numeric
    assert terms[-2:] == ("tumor thickness is 2.1 mm", "tumor thickness is 0.8 mm")
    cleaned, log = scrub(
        [
            {
                "text": "Original. Tumor thickness is 2.1 mm. Tumor thickness is 2.0 mm. Tumor thickness is 0.8 mm. Final.",
                "day_from_index": -8,
            }
        ],
        terms,
    )
    assert log[2] == 2
    assert cleaned == [
        {"text": "Original.\nTumor thickness is 2.0 mm.\nFinal.", "day_from_index": -8}
    ]


def test_decimal_exception_rejects_extra_sentences():
    with pytest.raises(ValueError):
        numeric_terms([{"definition": "1 = Tumor. Thickness is 2.1 mm. 0 = Other state."}])
