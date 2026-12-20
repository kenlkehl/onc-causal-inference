import copy

import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab import blind_outcomes, blind_summary, group_design


def test_balanced_cells():
    for i in range(group_design.SITES):
        rows = list(blind_outcomes.labels(i))
        assert len(rows) == 36
        assert len({(m["law"], m["ot"], m["policy"]) for m in rows}) == 36
        assert {m["law"] for m in rows} == set(blind_outcomes.SUBSET)


def test_corrupt_reference_is_rejected():
    original = {"law": "two"}
    stats = {
        "proportion": 0.1,
        "inside": 9.0,
        "outside": 1.0,
        "dmse": 1.8,
        "gap": 0.5,
        "dvar": 0.5,
        "cvar": 0.4,
        "tvar": 0.3,
    }
    ref = {
        "header": {"labels": original, "case": "a"},
        "fits": [
            {
                "meta": {"supported": True, "n": 16384},
                "reports": [{"scores": {"reference": stats}}],
            }
        ],
    }
    data = {
        "labels": original,
        "protocol": "p",
        "draw": "a",
        "stats": {k: stats for k in ["dense", "check", "guarded"]},
    }
    blind_outcomes.group_check(ref, data, original, "p")
    for update in [{"proportion": 0.2}, {"tvar": 0.0}, {"inside": 1.6}]:
        altered = copy.deepcopy(data)
        altered["stats"]["check"] = {**stats, **update}
        with pytest.raises(ValueError):
            blind_outcomes.group_check(ref, altered, original, "p")
    with pytest.raises(ValueError):
        blind_outcomes.group_check(ref, data, original, "changed")


def test_score_summary_uses_scale_for_the_endpoint(monkeypatch):
    monkeypatch.setattr(
        blind_summary.metrics,
        "metrics",
        lambda x, scale: {"cate": scale * np.sqrt(x.dmse)},
    )
    df = pd.DataFrame(
        [
            {
                "ot": ot,
                "method": "one",
                "inside": 4.0,
                "outside": 1.0,
                "dmse": 1.3,
                "proportion": 0.1,
                "separated": 0.5,
            }
            for ot in ["continuous", "binary"]
        ]
    )
    scores = blind_summary.combined(df, []).set_index("ot")
    assert scores.loc["continuous", "inside"] == 2.0
    assert scores.loc["binary", "inside"] == 200.0
    assert scores.loc["binary", "fraction"] == 0.5
    bad = pd.concat([df, df.assign(inside=np.nan)])
    with pytest.raises(ValueError):
        blind_summary.combined(bad, [])
