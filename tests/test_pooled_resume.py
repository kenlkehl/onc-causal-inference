"""Check that the expensive paired comparison can recover from interruption."""

import json

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab import metrics, pooled_resume
from scripts.estimator_lab.development import Example


def test_restart_and_refuse_mismatches(tmp_path):
    rng = np.random.default_rng(643)
    cases = []
    for i in range(3):
        s = Study(
            rng.normal(size=(90, 12)),
            np.arange(90) % 2,
            rng.normal(size=90),
            rng.normal(size=(7, 12)),
            "continuous",
        )
        cases.append(Example(s, rng.normal(size=(7, 2)), 1.0, {"id": i}))
    baseline = [{"id": i, "sha": metrics.fingerprint(ex)} for i, ex in enumerate(cases)]
    used = []

    def compute(s):
        assert isinstance(s, Study)
        used.append(s)
        if len(used) == 2:
            raise InterruptedError
        return s.query[:, :2]

    def execute(version="v1", expected=baseline):
        pooled_resume.part(
            tmp_path, {"frozen": version}, 5, expected, lambda: iter(cases), compute
        )

    with pytest.raises(InterruptedError):
        execute()
    result = tmp_path / "ensemble" / "5.json"
    assert not result.exists()
    assert (tmp_path / "checkpoints" / "5" / "0.json").exists()
    execute()
    execute()
    assert len(used) == 4
    data = json.loads(result.read_text())
    assert data["version"] == "v1"
    for row, ex in zip(data["cases"], cases, strict=True):
        assert row == {
            **ex.labels,
            "sha": metrics.fingerprint(ex),
            **metrics.score(ex.study.query[:, :2], ex),
        }
    with pytest.raises(ValueError, match="different code"):
        execute("v2")
    with pytest.raises(ValueError, match="unmatched"):
        execute(expected=baseline[::-1])
