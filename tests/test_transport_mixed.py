from dataclasses import replace

import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab import crossover_summary as summary
from scripts.estimator_lab import transport_mixed as panel
from scripts.estimator_lab.reader_trials import Draw


def data():
    g = np.random.default_rng(3431)
    n = 420
    samples = 520

    def z(k):
        return g.normal(size=(samples, k))

    raw = {"large": z(10), "numeric": z(3)}
    new = {"pfn": z(7), "text": z(8), "recorded": z(12)}
    views = panel.designs(n, raw, new)
    obs = Draw(
        g.integers(0, 2, n),
        g.normal(size=n),
        None,
        None,
        g.normal(size=(100, 2)),
        1.0,
        {"policy": "random", "ot": "continuous", "repeat": 0, "law": "static"},
    )
    return n, views, obs


def test_no_oracle_assignment_or_destination_labels():
    n, views, obs = data()
    received = []

    def estimate(s, model):
        assert isinstance(s, Study)
        assert len(s.x) == n and len(s.query) == 100 and model is None
        np.testing.assert_array_equal(s.y, obs.response)
        np.testing.assert_array_equal(s.a, obs.treatment)
        received.append(np.vstack((s.x, s.query)))
        return s.query[:, :2]

    first = panel.evaluate(views, n, 40, obs, "continuous", None, estimator=estimate)
    altered = replace(obs, target=obs.target + 8, description={}, unit=4.0)
    second = panel.evaluate(
        views, n, 60, altered, "continuous", None, estimator=estimate
    )
    assert [x.shape[1] for x in received] == [17, 25, 20, 32] * 2
    assert not np.array_equal(received[0][n:], views["text"].base[n:])
    assert first["weights"] == second["weights"]
    for x, y in zip(received[:4], received[4:], strict=True):
        np.testing.assert_array_equal(x, y)
    entry = first["rows"][1]
    p = views["text"].base[n : n + 40, 0]
    assert entry["cmse"] == pytest.approx(np.mean((p - obs.target[:40, 0]) ** 2))
    info = {**obs.description, "sample": "abc"}
    case = {**first, "details": obs.description, "info": info}
    summary.validate(case, info)
    with pytest.raises(ValueError):
        summary.validate({**case, "rows": case["rows"][:-1]}, info)
    case["rows"][0]["dvar"] += 1.0
    with pytest.raises(ValueError):
        summary.validate(case, info)


def test_forecast_archive_has_no_targets(tmp_path):
    n, views, obs = data()
    saved = {}
    path = tmp_path / "condition.json"
    result = panel.evaluate(
        views,
        n,
        40,
        obs,
        "continuous",
        None,
        estimator=lambda s, m: s.query[:, :2],
        retain=saved,
    )
    info = {**obs.description, "sample": "sample"}
    result.update(
        info=info, details=obs.description, forecasts=panel.save_forecasts(path, saved)
    )
    summary.validate(result, info, file=path)
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
        assert set(f.files) == set(summary.METHODS)
        for m in f.files:
            assert f[m].shape == obs.target.shape
    with path.with_suffix(".npz").open("ab") as f:
        f.write(b"xx")
    with pytest.raises(ValueError, match="different forecasts"):
        summary.validate(result, info, file=path)


def test_no_horizon_support():
    n, views, obs = data()
    case = replace(obs, response=np.full(n, 3.0), event=np.zeros(n), horizon=10.0)
    result = panel.evaluate(
        views, n, 40, case, "rmst", None, estimator=lambda *args: pytest.fail()
    )
    assert result == {"supported": False, "rows": [], "weights": {}}
