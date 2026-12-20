from copy import deepcopy

import pytest

from oci.estimator_lab import adaptive, adjustment, joint
from scripts.estimator_lab.device_subgroups import agreement, isolated_solver


def test_scope(monkeypatch):
    # The runner uses a fresh interpreter. Unit tests may have a background
    # reporting thread, so simulate the dedicated worker thread count here.
    monkeypatch.setattr(
        "scripts.estimator_lab.device_subgroups.active_count", lambda: 1
    )
    with pytest.raises(ValueError, match="stop"), isolated_solver("cpu"):
        assert adaptive.mean_prediction is adjustment.mean_prediction
        assert adaptive.mean_prediction is not joint.mean_prediction
        with pytest.raises(RuntimeError, match="already"), isolated_solver("cpu"):
            pass
        raise ValueError("stop")
    assert adaptive.mean_prediction is joint.mean_prediction
    assert adjustment.mean_prediction is joint.mean_prediction
    monkeypatch.setattr(
        "scripts.estimator_lab.device_subgroups.active_count", lambda: 2
    )
    with pytest.raises(RuntimeError, match="dedicated"), isolated_solver("cpu"):
        pass


def test_only_match_same_study_inputs():
    old = {
        "header": {"labels": {"law": "constant"}, "case": "exact", "protocol": "a"},
        "fits": [
            {
                "meta": {"n": 12},
                "reports": [
                    {
                        "view": "table",
                        "features": "abc",
                        "scores": {"main": {"dmse": 0.5, "other": 0.02}},
                    }
                ],
            }
        ],
    }
    new = deepcopy(old)
    new["header"]["protocol"] = "b"
    forecast = new["fits"][0]["reports"][0]
    forecast["scores"]["main"]["dmse"] += 0.000003
    assert agreement(old, new)[0]["maximum"] == pytest.approx(0.000003)
    forecast["features"] = "different"
    with pytest.raises(ValueError, match="representations"):
        agreement(old, new)
