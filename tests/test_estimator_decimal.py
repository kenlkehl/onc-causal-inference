import json

import numpy as np
import pytest

from scripts.estimator_lab import chart_decimals, chart_sequences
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


def test_matching_histories_use_supplement_and_restore_original_order(tmp_path, monkeypatch):
    key = "melanoma_q03"
    rows = np.array([1, 0])
    monkeypatch.setattr(chart_sequences, "records", lambda root, i: (key, rows))
    (tmp_path / key).mkdir()
    (tmp_path / key / "cohort.json").write_text(
        json.dumps(
            {
                "disease_features": [
                    {"definition": "1 = Tumor thickness is 2.1 mm. 0 = Tumor thickness is 0.8 mm."}
                ]
            }
        )
    )
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "patient_ids.json").write_text('["a","b"]')
    entries = [
        (i, [{"day_from_index": -1, "text": f"First phrase {i}. Tumor thickness is 2.1 mm."}])
        for i in (0, 1)
    ]
    monkeypatch.setattr(chart_decimals, "read_records", lambda *args: iter(entries))
    group, ids, histories = chart_sequences.masked_source(tmp_path, tmp_path, tmp_path, 3)
    assert group == key
    np.testing.assert_array_equal(ids, rows)
    assert [h[0]["text"] for h in histories] == ["First phrase 1.", "First phrase 0."]


def test_decimal_exception_rejects_extra_sentences():
    with pytest.raises(ValueError):
        numeric_terms([{"definition": "1 = Tumor. Thickness is 2.1 mm. 0 = Other state."}])
