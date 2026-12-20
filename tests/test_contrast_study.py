from copy import deepcopy

import pytest

from scripts.estimator_lab import contrast_study as pipeline


def data():
    labels = {"site": "other", "ot": "binary"}
    scores = {
        "cvar": 0.10,
        "tvar": 0.05,
        "dvar": 0.02,
        "dmse": 0.09,
        "local_total": 0.11,
        "others_total": 0.07,
        "local_n": 1,
        "others_n": 1,
    }
    ref = {"features": "saved", "scores": {"reference": scores}}
    prev = {
        "labels": labels,
        "result": {"query": 2, "estimates": {"text": ref}, "condition": "content"},
    }
    entry = {
        "features": "saved",
        "mass": [0.2, 0.1, 0.4, 0.3],
        "estimates": {k: scores.copy() for k in pipeline.contrast_search.METHODS},
    }
    out = {
        "views": {"text": entry},
        "labels": labels.copy(),
        "condition": "content",
        "protocol": "test",
    }
    return out, prev


def test_report_refuses_unmatched_studies():
    original, previous = data()
    pipeline.check(original, previous, "test")
    for k in ["protocol", "condition", "labels", "views"]:
        changed = deepcopy(original)
        changed[k] = {}
        with pytest.raises(ValueError):
            pipeline.check(changed, previous, "test")
    for k in ["features", "mass", "estimates"]:
        changed = deepcopy(original)
        changed["views"]["text"][k] = [0]
        with pytest.raises(ValueError):
            pipeline.check(changed, previous, "test")


def test_mismatched_control_and_unbalanced_subgroups():
    original, previous = data()
    for method, k in [("hybrid", "dvar"), ("products", "local_n"), ("fixed", "dmse")]:
        altered = deepcopy(original)
        altered["views"]["text"]["estimates"][method][k] += 1
        with pytest.raises(ValueError):
            pipeline.check(altered, previous, "test")
    entry = original["views"]["text"]["estimates"]["hybrid"]
    entry["local_total"] += 0.1
    entry["dmse"] += 0.05
    with pytest.raises(AssertionError):
        pipeline.check(original, previous, "test")
