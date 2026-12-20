import json

import numpy as np
import pandas as pd
import pytest

from oci.representation_lab import trajectory_posterior as tp
from scripts.estimator_lab import trajectory_calibration as cal
from scripts.estimator_lab import trajectory_project as project
from scripts.estimator_lab import trajectory_studies as study


def predictions(percentile):
    score = 2.0 * percentile - 1
    return {
        "hard": np.where(score >= 0, 1.0, -1.0),
        "soft": score,
        "plugin": score,
        "rank": score,
    }


def test_shared_directions():
    x = np.array(
        [[-0.2, 0.6, 0.2], [-0.4, -0.6, 0.8], [0.4, 0.8, 0.5], [0.8, -0.1, -0.9]]
    )
    control = cal.constant_direction(x, 3)
    np.testing.assert_allclose(
        control,
        [[-0.3, 0.7, 0.5], [-0.3, -0.6, 0.5], [0.4, 0.7, 0.5], [0.4, -0.6, -0.5]],
    )
    y = x.copy()
    y[3] *= 0.25
    np.testing.assert_allclose(cal.constant_direction(y, 3), control)
    with pytest.raises(ValueError):
        cal.constant_direction(y, 4)


def test_different_measurements_and_perfect_recovery():
    rng = np.random.default_rng(31)
    keys = ("a", "b", "c", "d")
    for order in (1, 2, 3):
        which = cal.triplets(keys, order, 77)
        assert all(len(np.unique(idx // tp.WIDTH)) == order for idx in which)
        np.testing.assert_array_equal(which, cal.triplets(keys, order, 77))
    obs = rng.integers(0, 2, size=(20, len(keys), tp.WIDTH)).astype(float)
    values = predictions(obs)
    result = []
    for site in cal.DEVELOP:
        for item, bins in cal.compare(site, "full", keys, values, obs, 15):
            assert item["loss"] == 0
            if item["degree"] > 0:
                assert item["gap_squared"] == 0
                assert sum(x["cases"] for x in bins) == item["cases"]
            result.append(item)
    out = cal.summarize(pd.DataFrame(result))
    assert (out.gain == 100).all()
    with pytest.raises(ValueError, match="missing cohort"):
        cal.summarize(pd.DataFrame(result[:-1]))


def test_altered_direction_fails():
    out = predictions(np.ones((12, 4, tp.WIDTH)))
    out["hard"][0, 0, 0] *= -1
    with pytest.raises(ValueError, match="directions"):
        project.verify(out, out["soft"].shape)


def test_products_of_uncertain_signs():
    # Two patients and three anonymous measurements.
    x = np.array([[[0.5], [-0.9], [-0.1]], [[0.0], [0.8], [-0.7]]])
    y = cal.crossing(x, np.array([[0, 1], [1, 2]]))
    np.testing.assert_allclose(y, [[-0.45, 0.09], [0.0, -0.56]])
    y = cal.crossing(x, np.array([[0, 1, 2]]))
    np.testing.assert_allclose(y, [[0.045], [0.0]])


def test_old_checks_apply_to_the_same_study(tmp_path):
    site = cal.DEVELOP[0]
    path = "control.json"
    trial = {"cohort": site, "frozen": "new", "study": "id", "supported": True}
    details = {"law": "level"}
    for kind, readers, sub in [
        ("original", {"means", *study.path_panel.VIEWS}, "pathway/studies"),
        ("benchmark", study.seq.METHODS, "sequence/forecast"),
    ]:
        folder = tmp_path / sub / site
        folder.mkdir(parents=True)
        (folder / path).write_text(
            json.dumps(
                {
                    "spec": {**trial, "frozen": kind},
                    "details": details,
                    "scores": {r: {"mse": 0.2} for r in readers},
                }
            )
        )
    spec = {"original": "original", "benchmark": "benchmark"}
    args = study.SimpleNamespace(work=tmp_path)
    old = study.previous(args, spec, site, path, trial, details)
    assert set(old) == {"curves", "notes_wide"}
    with pytest.raises(ValueError, match="differ"):
        study.previous(args, spec, site, path, {**trial, "study": "different"}, details)
