import numpy as np
import pytest

from oci.estimator_lab.study import Study
from oci.representation_lab import (
    random_curves,
    trajectory_posterior,
    visit_percentiles,
)
from oci.trajectory_learning.observations import Records
from scripts.estimator_lab import percentile_inputs
from scripts.estimator_lab import percentile_transfer as run


def histories():
    rng = np.random.default_rng(318)
    return [
        {
            "x": [(-float(j), rng.normal()) for j in range(1, 6 + i % 3)],
            "y": [(-float(j), rng.normal()) for j in range(1, 5 + i % 4)],
        }
        for i in range(15)
    ]


def test_reference_is_context_only():
    items = histories()
    n = 11
    x, keys = visit_percentiles.features(Records.from_series(items), n)
    for j in range(n, len(items)):
        y, names = visit_percentiles.features(
            Records.from_series(items[:n] + items[j : j + 1]), n
        )
        assert names == keys
        np.testing.assert_allclose(y, np.vstack((x[:n], x[j])), atol=1e-7)
    ext = [{}, {"other": [(-k, 1e7 * k) for k in range(1, 12)]}, {"x": [(-1, 0.42)]}]
    y, names = visit_percentiles.features(Records.from_series(items + ext), n)
    assert names == keys == ("x", "y")
    np.testing.assert_array_equal(x, y[: len(items)])
    np.testing.assert_array_equal(y[-3:-1], 0)
    assert np.isfinite(y[-1]).all()


def test_follow_same_date_rule_and_reader():
    samples = histories()
    samples[1]["x"].extend([(-1.0, 103), (-1.0, 107)])
    obs = Records.from_series(samples)
    weight = np.where(obs.value >= 100, 1.0, 0.9)
    cleaned = random_curves.by_day(obs, weight)
    assert 105 in cleaned.value
    expected = trajectory_posterior.prepare(cleaned, 10)
    reference, keys = random_curves.features(obs, 10, weight)
    x = percentile_inputs.reprocess(obs, 10, reference, weight)
    assert expected.keys == keys
    np.testing.assert_array_equal(x, expected.plugin.reshape(obs.n, -1))
    with pytest.raises(AssertionError):
        percentile_inputs.reprocess(obs, 10, reference + 1, weight)


def test_empty_or_bad_inputs():
    records = Records.from_series([{"s": [(-2, 1)]}] * 12)
    with pytest.raises(ValueError, match="not enough repeated"):
        visit_percentiles.features(records, 8)
    with pytest.raises(ValueError, match="probability"):
        visit_percentiles.features(records, 8, np.arange(12))


def test_prediction_contract_and_query_reversal():
    x = np.arange(28.0).reshape(14, 2)
    study = Study(x[:10], np.tile([1, 0], 5), np.arange(10), x[10:], "continuous")
    perm = np.array([3, 2, 0, 1])

    def check(s, model):
        assert not hasattr(s, "target") and model == 1
        np.testing.assert_array_equal(s.y, study.y)
        np.testing.assert_array_equal(s.query, study.query[perm])
        return s.query

    pred = run.forecast(study, {k: x for k in run.NEW}, perm, 1, estimator=check)
    run.validate(pred, {"supported": True, "control": False}, 4)
    np.testing.assert_array_equal(pred[run.NEW[0]], x[10:])
    with pytest.raises(ValueError, match="permutation"):
        run.forecast(study, {}, np.zeros(4), 1, estimator=check)
    with pytest.raises(ValueError, match="incomplete"):
        run.validate(pred, {"supported": True, "control": True}, 4)
    with pytest.raises(ValueError, match="incomplete"):
        run.validate(pred, {"supported": False, "control": False}, 4)


def test_reject_misaligned_reference_and_score_blend():
    from dataclasses import replace
    from types import SimpleNamespace

    from scripts.estimator_lab import metrics, percentile_report
    from scripts.estimator_lab.development import Example

    g = np.random.default_rng(173)
    x = g.normal(size=(18, 4))
    study = Study(x[:10], np.tile([0, 1], 5), g.normal(size=10), x[10:], "continuous")
    case = SimpleNamespace(target=g.normal(size=(8, 2)), unit=1.0)
    base = {kind: g.normal(size=(8, 2)) for kind in run.KINDS}
    predictions = {k: g.normal(size=(8, 2)) for k in (*run.NEW, *run.CONTROL)}
    rows = []
    for label, ix in (("internal", slice(None, 3)), ("external", slice(3, None))):
        ref = Example(replace(study, query=study.query[ix]), case.target[ix], 1.0, {})
        for kind in run.KINDS:
            raw = base[kind]
            curve = predictions[kind + "_curve"]
            for method, pred in (
                ("base", raw),
                ("curve", curve),
                ("half", (raw + curve) / 2),
            ):
                rows.append(
                    {
                        "origin": label,
                        "method": kind + "_" + method,
                        **metrics.score(pred[ix], ref),
                    }
                )
    result, gap = percentile_report.compare(
        rows, predictions, base, case, study, 3, True
    )
    assert len(result) == 20 and gap == 0.0
    got = next(
        r
        for r in result
        if r["origin"] == "external" and r["method"] == "text_rankhalf"
    )
    expected = ((base["text"] + predictions["text_rank"]) / 2 - case.target)[3:]
    assert got["tmse"] == pytest.approx(np.mean(expected[:, 1] ** 2))
    rows[0]["dave"] += 0.01
    with pytest.raises(ValueError, match="replay"):
        percentile_report.compare(rows, predictions, base, case, study, 3, True)
