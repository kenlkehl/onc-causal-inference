from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from oci.estimator_lab.study import Study
from oci.note_learning import inference
from oci.trajectory_learning import inference as trajectories
from oci.trajectory_learning.observations import Records
from scripts.estimator_lab import transport_eval as run
from scripts.estimator_lab import transport_features as features
from scripts.estimator_lab import transport_records as records
from scripts.estimator_lab import transport_trial as trial
from scripts.estimator_lab.confirm_models import digest

ROOT = Path(__file__).resolve().parents[1] / "research_models"


def test_independent_cohort_and_no_repeat():
    y = [("a", np.arange(5)), ("b", np.arange(5, 10)), ("c", np.arange(10, 13))]
    left = records.partition("d", y, 9, internal=2)
    right = records.partition("d", y[::-1], 9, internal=2)
    assert left.destination == "c" and left.n == 8 and left.q == 3
    np.testing.assert_array_equal(left.rows, right.rows)
    np.testing.assert_array_equal(np.sort(left.rows[10:]), [10, 11, 12])
    with pytest.raises(ValueError):
        records.partition("d", [*y, ("other", y[0][1])], 9, internal=2)


def test_batched_records_equivalent_to_packaged_readers():
    torch.set_num_threads(1)
    for tag, path in features.NAMES.items():
        assert digest(ROOT / path / "model.json") == features.SHA[tag]
    assert run.projection(ROOT).is_file()
    reader = trajectories.load(ROOT / features.NAMES["numeric"])
    a, b = reader.scale.keys[:2]
    group = [{a: [(-30, 5), (-3, 4)], b: [(-2, 1)]}, None, {b: [(-1, 4)]}, {"unknown": [(-1, 1)]}]
    order = np.array([3, 2, 0, 1])
    stacked = records.combine_numeric(
        [Records.from_series(group[:2]), Records.from_series(group[2:])], order
    )
    packed = features.encode_numeric(reader, stacked)
    z, info = reader.read([group[i] for i in order])
    assert info["missing"] == 2
    np.testing.assert_allclose(packed, z, atol=1e-6, equal_nan=True)
    with pytest.raises(ValueError):
        records.combine_numeric([stacked], np.array([1, 1, 2, 3]))


def test_large_text_reader_alignment_and_batch_independence():
    torch.set_num_threads(1)
    reader = inference.load(ROOT / features.NAMES["large"]).reader
    assert len(reader.basis.singular) == 80
    items = [
        [{"text": f"Example observation {j % 4} at point {i}.", "day_from_index": -5 - j}]
        for j in range(26)
        for i in range(3)
    ]
    docs = reader.encode(items)
    one = reader.shared(docs.subset(np.array([14])))
    np.testing.assert_allclose(reader.shared(docs)[14:15], one, atol=1.0e-4)
    compact = inference.load(ROOT / features.NAMES["compact"]).reader
    x, _ = reader.fit_context(docs)
    y, _ = compact.fit_context(docs)
    assert x.local is not None and y.local is not None
    np.testing.assert_allclose(x.transform(docs)[:, 80:], y.transform(docs)[:, 64:], atol=5.0e-6)


def test_grid_including_a_pure_third_order_component():
    rng = np.random.default_rng(9234)
    z = rng.uniform(0.0, 1.0, size=(300, 3))
    a = np.array([0.0, 0.43, 1.0])
    b = np.stack(np.meshgrid(a, a, a, indexing="ij"), axis=-1)

    def f(x):
        u, v, w = x.T if x.ndim == 2 else np.moveaxis(x, -1, 0)
        return u * v * w + 0.12 * u - 0.24 * v * w

    np.testing.assert_allclose(trial.interpolate(z, np.tile(a, (3, 1)), f(b)), f(z), atol=1.0e-14)


def table():
    rng = np.random.default_rng(1032)
    return np.column_stack([rng.normal(size=(592, 40)), rng.integers(0, 2, size=(592, 30))])


@pytest.mark.parametrize("name", trial.LAWS)
def test_no_query_influence_and_paired_arms(name):
    x = table()
    y = x.copy()
    y[512:] = np.nan
    d = trial.make(x, 512, 7, name)
    e = trial.make(y, 512, 7, name)
    assert d.labels == e.labels
    np.testing.assert_array_equal(d.means[:512], e.means[:512])
    np.testing.assert_array_equal(d.probability[:512], e.probability[:512])
    assert 0.04 <= d.means.min() and d.means.max() <= 0.96
    assert 0.055 <= d.probability.min() and d.probability.max() <= 0.945
    if name in ("zero", "constant"):
        assert d.labels["effects"] < 1.0e-12
    else:
        assert d.labels["order"] == int(name[-1])
        assert d.labels["effects"] >= 0.28 * 0.05
    for ot in trial.ENDPOINTS:
        a = trial.observe(d, 512, 7, ot, False)
        b = trial.observe(d, 512, 7, ot, True)
        c = trial.observe(e, 512, 7, ot, True)
        assert a.target.shape == (80, 2)
        np.testing.assert_array_equal(a.target, b.target)
        common = a.a == b.a
        assert common.any() and not common.all()
        np.testing.assert_array_equal(a.y[common], b.y[common])
        np.testing.assert_array_equal(b.y, c.y)
        if ot == "rmst":
            np.testing.assert_array_equal(a.event[common], b.event[common])


def test_exact_rmst_despite_different_survival_shapes():
    m = np.array([[0.14, 0.14], [0.44, 0.44], [0.84, 0.84]])
    k = np.array([0.22, 0.76])
    t = trial.survival(
        np.broadcast_to(m, (100000, *m.shape)),
        k,
        np.array([6.0, 18.0]),
        np.random.default_rng(123989),
    )
    np.testing.assert_allclose(np.minimum(t, 1).mean(axis=0), m, atol=0.004)
    assert np.all((t[:, :, 1] > 1).mean(axis=0) > (t[:, :, 0] > 1).mean(axis=0))


def test_scoring_cannot_change_features_predictions_or_fit():
    rng = np.random.default_rng(62132)
    d = trial.make(table(), 512, 9, "step3")
    obs = trial.observe(d, 512, 9, "binary", True)
    inputs = {tag: rng.normal(size=(592, 4)) for tag in run.CONDITIONS}
    seen = []

    def estimator(s, model):
        assert type(s) is Study
        assert {v.name for v in fields(s)} == {
            "x",
            "query",
            "a",
            "y",
            "outcome",
            "event",
            "horizon",
            "embedded",
        }
        assert len(s.a) == 512 and len(s.query) == 80
        idx = len(seen) % len(run.CONDITIONS)
        np.testing.assert_array_equal(inputs[run.CONDITIONS[idx]][:512], s.x)
        assert not np.array_equal(inputs[run.CONDITIONS[idx]][512:], s.query)
        seen.append(s)
        return 0.5 + 0.25 * np.tanh(s.query[:, :2])

    def compare(o):
        return run.evaluate(o, "binary", inputs, 512, 17, None, estimator=estimator)

    results = compare(obs)
    changed = compare(replace(obs, target=1 - obs.target))
    assert len(results) == len(run.METHODS) * 2 and results != changed
    for k in range(len(run.CONDITIONS)):
        a, b = seen[k], seen[k + len(run.CONDITIONS)]
        for v in fields(a):
            np.testing.assert_array_equal(getattr(a, v.name), getattr(b, v.name))
        row = next(
            v for v in results if v["method"] == run.CONDITIONS[k] and v["origin"] == "external"
        )
        u = 0.5 + 0.25 * np.tanh(inputs[run.CONDITIONS[k]][512 + 17 :, :2])
        assert row["cmse"] == pytest.approx(np.mean((u[:, 0] - obs.target[17:, 0]) ** 2))
