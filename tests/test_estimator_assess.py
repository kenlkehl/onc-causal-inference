"""Check units, cluster resampling and pairing without loading reserved studies."""

import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab import assess, confirm, external, metrics


def test_score_checks():
    ex = next(external.studies(-2, small=True, q=48))
    scores = metrics.score(np.tile([[0.1, 0.2]], (48, 1)), ex)
    assess.validate(scores)
    for k in ("cmse", "dave", "tcalsq", "dbias"):
        with pytest.raises(ValueError):
            assess.validate({**scores, k: 2.0})
    with pytest.raises(ValueError):
        assess.validate({**scores, "ccov": float("nan")})
    a, b = assess.expected("external", "study", -2), assess.expected("chart", "study", -1)
    assert len(a) == 30 and len(b) == 48 * len(confirm.VIEWS)


def test_paired_summary_resamples_people_together():
    rows = []
    for j in range(3):
        for k in range(1 + j):
            err = 0.01 * (j + 1)
            row = {
                "block": j,
                "law": str(k),
                "ot": "binary",
                "obs": 0,
                "view": "table",
                "sha": str((j, k)),
                "dmse": err**2,
                "dave": (err / 2) ** 2,
                "cmse": 2.0 * err**2,
                "tmse": err**2,
                "ccalsq": err**2,
                "tcalsq": err**2,
                "dcmse": 0.75 * err**2,
                "dvar": 0.001,
                "dpvar": 0.005,
                "dbias": err / 2,
            }
            rows.append(row)
    left = pd.DataFrame(rows)
    right = left.copy()
    for k in ("dmse", "dave", "cmse", "tmse", "dcmse", "ccalsq", "tcalsq"):
        right[k] *= 4.0
    result = assess.paired(left, right.iloc[::-1], draws=1000)
    assert result["index"] == result["index_lo"] == result["index_hi"] == 0.5
    assert result["pairs"] == 6 and result["populations"] == 3
    assert np.isclose(result["cate_delta"], -np.sqrt((1 + 2 * 4 + 3 * 9) / 6))
    assert np.isclose(result["cate_delta_lo"], -3.0)
    assert np.isclose(result["cate_delta_hi"], -1.0)
    one = assess.paired(left, right[:1])
    assert one["pairs"] == 1 and "cate_delta_lo" not in one
    right["sha"] = "changed"
    with pytest.raises(ValueError):
        assess.paired(left, right)
    right["view"] = "text"
    assert assess.paired(left, right, views=True)["index"] == 0.5
    with pytest.raises(ValueError):
        assess.paired(left, right, views=False)


def test_different_designs_never_pooled():
    a, b = [{"ot": name} for name in ("binary", "continuous")]
    with pytest.raises(ValueError):
        assess.paired(pd.DataFrame([a]), pd.DataFrame([b]))


def test_complete_plan_audit_on_synthetic_scores(tmp_path, monkeypatch):
    """Emulate files from separate programs with a mismatched method check."""
    import json

    monkeypatch.setattr(confirm, "expected_blocks", lambda family, program: [-1, -2])
    ex = next(external.studies(-2, small=True, q=64))
    stats = metrics.score(np.tile([[0.34, 0.51]], (64, 1)), ex)

    def write(d, program, i, wrong=False):
        n, p, kind, _obs, dist = external.setup(i)
        with (d / f"block_{i}.jsonl").open("w") as f:
            for j, idx in enumerate(sorted(assess.expected("external", program, i))):
                info = dict(zip(assess.ID, idx, strict=True))
                info.update(n=n, p=p, kind=kind, distort=int(dist))
                omit = info["ot"] == "rmst" and info["law"] == "null" and program == "study"
                scores = {} if omit else {k: stats for k in assess.METHODS[program]}
                r = {
                    "labels": info,
                    "scores": scores,
                    "experiment": "demo",
                    "sha": str((i, j, wrong)),
                    "scored": bool(scores),
                    "seconds": 1.0,
                    "warnings": {},
                }
                f.write(json.dumps(r) + "\n")

    for program in assess.METHODS:
        d = tmp_path / "external" / program
        d.mkdir(parents=True)
        for i in (-1, -2):
            write(d, program, i)
    rows, log = assess.load(tmp_path, "external", "demo")
    assert len(rows) == 60 * 12 - 4 * 6 and log.scored.sum() == 236
    differences = assess.compare(rows, "external", draws=16)
    np.testing.assert_allclose(differences["index"], 1.0)
    assert min(differences["pairs"]) == 8
    write(tmp_path / "external" / "classical", "classical", -2, True)
    with pytest.raises(ValueError, match="different input"):
        assess.load(tmp_path, "external", "demo")
