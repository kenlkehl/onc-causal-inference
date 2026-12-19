import itertools
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.estimator_lab.trial_check import analyze, evaluate


def test_sharp_endpoints_for_all_assignment_weighted_scores():
    # Unequal assignment probabilities and predictions on both sides of
    # the alternatives force all relevant weight signs to be exercised.
    p = np.array([0.3, 0.66, 0.8, 0.22, 0.48, 0.19])
    pred = np.array([[3.0, 2.0], [3.0, 8.0], [2.0, 6.0], [5.0, 7.0], [4.0, 3.0], [8.0, 1.0]])
    other = np.array([[5.0, 4.0], [5.0, 8.0], [3.0, 5.0], [3.0, 1.0], [7.0, 3.0], [1.0, 6.0]])
    y = np.array([4.0, 5.0, 6.0, 7.0, 3.0, 12.0])
    e = np.array([0, 0, 1, 0, 0, 0])
    a = np.array([0, 1, 1, 0, 1, 0])
    args = {"endpoint": "rmst", "horizon": 10.0, "reference": other, "bins": 3}
    bands = evaluate(pred, a, y, p, event=e, censoring_bounds=True, **args)
    assert bands["incomplete"] == 4
    complete = []
    for highest in itertools.product([0, 1], repeat=4):
        t = y.copy()
        index = [0, 1, 3, 4]
        t[index] = np.where(highest, 10.0, t[index])
        complete.append(evaluate(pred, a, t, p, event=np.ones_like(e), **args))

    def verify(g, value):
        low, high = g["completion"]
        assert low == pytest.approx(min(value))
        assert high == pytest.approx(max(value))
        lo, hi = g["simultaneous95"]
        assert lo <= low <= high <= hi

    for metric in ["mu0", "mu1", "effect"]:
        p0 = bands[metric]
        verify(p0["mean"], [d[metric]["observed_mean"] for d in complete])
        for k in ["error", "gain_over_constant", "gain_over_reference", "slope"]:
            verify(p0[k], [d[metric][k]["estimate"] for d in complete])
        for j, group in enumerate(p0["groups"]):
            verify(group["error"], [d[metric]["groups"][j]["error"]["estimate"] for d in complete])


def test_no_incompleteness_and_no_predicted_heterogeneity():
    x = np.full((4, 2), 3.0)
    a = np.arange(4) % 2
    q = np.full(4, 0.5)
    z = evaluate(
        x,
        a,
        [8.0, 2.0, 7.0, 6.0],
        q,
        endpoint="rmst",
        horizon=6.0,
        event=[0, 1, 0, 0],
        censoring_bounds=True,
    )
    assert z["incomplete"] == 0
    assert z["effect"]["slope"] is None
    assert z["effect"]["gain_over_constant"]["simultaneous95"] == [0.0, 0.0]
    assert z["mu1"]["mean"]["completion"] == [4.0, 4.0]
    assert z["mu0"]["mean"]["completion"] == [6.0, 6.0]
    assert z["effect"]["mean"]["completion"] == [-2.0, -2.0]
    with pytest.raises(ValueError, match="require RMST"):
        evaluate(x, a, np.zeros(4), q, endpoint="continuous", censoring_bounds=True)


def test_range_cli_without_complete_records(tmp_path):
    opts = SimpleNamespace(
        reference=None,
        bins=4,
        out=tmp_path / "result",
        outcomes=tmp_path / "seen",
        predictions=tmp_path / "pred",
        censoring_bounds=True,
    )
    opts.predictions.write_text(
        json.dumps(
            {
                "endpoint": "rmst",
                "horizon": 30.0,
                "patients": [{"id": str(i), "mu0": 12.0, "mu1": 15.0} for i in range(8)],
            }
        )
    )
    rows = [
        {"id": str(i), "treatment": i % 2, "y": 10.0, "probability": 0.5, "event": i % 2}
        for i in range(8)
    ]
    opts.outcomes.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    analyze(opts)
    s = json.loads(opts.out.read_text())
    assert s["mode"] == "unrestricted_censoring"
    assert s["effect"]["mean"]["completion"] == [-20.0, 0.0]
    assert s["incomplete"] == 4
    assert opts.out.stat().st_mode & 0o077 == 0
