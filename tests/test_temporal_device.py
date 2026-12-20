import json
from types import SimpleNamespace

import pytest

from scripts.estimator_lab import temporal_device as run


def test_separate_numerical_controls(tmp_path):
    a = SimpleNamespace(out=tmp_path, frozen="unit")
    for i, key in enumerate(run.study.DEVELOP):
        checks = [
            {
                "cohort": key,
                "law": law,
                "ot": ot,
                "policy": policy,
                "method": m,
                "largest": 1.0e-13,
            }
            for m, (law, ot, policy) in run.controls(i)
        ]
        target = tmp_path / "forecasts" / key / "numerics.json"
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(json.dumps({"hash": a.frozen, "checks": checks}))
    groups = run.compare(a)
    assert len(groups) == len(run.study.READINGS)
    assert set(groups.method) == set(run.study.READINGS)
    assert set(zip(groups.ot, groups.policy)) == {
        (ot, p) for _, ot, p in run.study.SCENARIOS
    }
    for value in [1.0, -1.0e-5]:
        checks[0]["largest"] = value
        target.write_text(json.dumps({"hash": a.frozen, "checks": checks}))
        with pytest.raises(ValueError, match="inconsistent"):
            run.compare(a)
