from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from oci.estimator_lab import adaptive, network
from oci.estimator_lab.study import Study
from scripts.estimator_lab import reader_outputs, reader_weights, shape_blend


def fitted():
    return network.load(
        Path(__file__).resolve().parents[1]
        / "research_models/learned_history_large/regression.npz"
    )


@pytest.mark.parametrize("upper", [None, 1.0, 731.0])
def test_means_bounds_and_opposite_arms(upper):
    rng = np.random.default_rng(587318)
    left = rng.beta(0.7, 0.8, (256, 2)) * (upper or 1.0)
    right = rng.beta(0.15, 1.5, (256, 2)) * (upper or 1.0)
    anchors = 148
    a = shape_blend.blend(left, right, anchors, upper=upper)
    b = shape_blend.blend(left[:, ::-1], right[:, ::-1], anchors, upper=upper)
    change = right.copy()
    change[anchors + 1 :] = 0.0
    c = shape_blend.blend(left, change, anchors, upper=upper)
    for method, values in a.items():
        if upper is not None:
            assert values.min() >= 0.0 and values.max() <= upper
        np.testing.assert_allclose(values, b[method][:, ::-1], atol=1e-10)
        np.testing.assert_array_equal(values[anchors], c[method][anchors])
        if "shifted" in method:
            np.testing.assert_allclose(
                values[:anchors].mean(0), left[:anchors].mean(0), atol=1.0e-9
            )
    np.testing.assert_array_equal(a["groups"], right)
    np.testing.assert_array_equal(a["groups_half"], (left + right) / 2.0)
    if upper is None:
        np.testing.assert_allclose(
            a["groups_shifted"], right + (left - right)[:anchors].mean(0)
        )
    with pytest.raises(ValueError):
        shape_blend.blend(left, right, len(left), upper=upper)


@pytest.mark.parametrize("ot", ["binary", "continuous", "rmst"])
def test_group_rule_only_uses_anchors_and_single_query(ot):
    rng = np.random.default_rng(917686)
    n = 518
    x = rng.normal(size=(n, 7))
    x[::9, 4] = np.nan
    a = rng.integers(0, 2, n)
    y = rng.normal(size=n) + x[:, 0] + a * x[:, 1] * x[:, 2]
    q = rng.normal(size=(8, 7))
    ev = h = None
    if ot == "rmst":
        ev = (rng.random(n) < 0.65).astype(float)
        h = 623.0
        y = h * rng.random(n) * 2.0
    if ot == "binary":
        y = (y > 0.0).astype(float)
    study = Study(x, a, y, q, ot, ev, h)
    model = fitted()
    old = reader_weights.predict(study, {"reference": model})
    new = reader_weights.predict(study, {"reference": model}, group_device="cpu")
    assert set(new) == set(old) | set(shape_blend.NAMES)
    for k, v in old.items():
        np.testing.assert_array_equal(v, new[k])
    indiv = replace(study, query=q[:1])
    bank = adaptive.candidates(indiv)
    out = shape_blend.predict(indiv, bank, model, old["reference"][:1], device="cpu")
    for k, v in out.items():
        np.testing.assert_allclose(v, new[k][:1], rtol=1.0e-7, atol=1.0e-7)
        if ot != "continuous":
            assert new[k].min() >= 0.0 and new[k].max() <= study.unit
    if ot == "rmst":
        scaled = replace(study, y=y * 2.0, horizon=h * 2.0)
        paired = reader_weights.predict(
            scaled, {"reference": model}, group_device="cpu"
        )
        for k in out:
            np.testing.assert_allclose(
                2.0 * new[k], paired[k], rtol=1.0e-6, atol=1.0e-6
            )


def test_archive_immutability_and_dimensions(tmp_path):
    file = tmp_path / "score.json"
    a = {"reference": np.arange(28.0).reshape(14, 2), "another": np.ones((14, 2))}
    name = "matched"
    sha = reader_outputs.save(file, name, a, 14)
    reader_outputs.verify(file, {name: {}}, {name: sha})
    result = reader_outputs.read(file, name, sha, 14, set(a))
    for k, v in a.items():
        np.testing.assert_array_equal(result[k], v)
    with pytest.raises(ValueError):
        reader_outputs.name_for(file, "../fake")
    with pytest.raises(ValueError):
        reader_outputs.read(file, name, sha, 13, set(a))
    with pytest.raises(ValueError):
        reader_outputs.read(file, name, sha, 14, {"reference"})
    path = reader_outputs.name_for(file, name)
    path.write_bytes(path.read_bytes()[:-15])
    with pytest.raises(ValueError):
        reader_outputs.verify(file, {name: {}}, {name: sha})
    with pytest.raises(ValueError):
        reader_outputs.verify(file, {name: {}}, {})
    with pytest.raises(ValueError):
        reader_outputs.save(file, "foo", {"wrong": np.full((14, 2), np.nan)}, 14)


def test_factual_study_to_checked_files_and_resume(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from scripts.estimator_lab import reader_eval as project
    from scripts.estimator_lab import reader_summary as aggregate
    from scripts.estimator_lab import reader_trials as trials

    n = 176
    part = tmp_path / "train"
    part.mkdir()
    table = np.random.default_rng(112980).normal(size=(215, 78))
    np.save(part / "documented.fp64.npy", table)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"documented_columns": list(project.BASIC)})
    )
    monkeypatch.setattr(project, "CONTEXT", n)
    monkeypatch.setattr(trials, "REPEATS", 1)
    monkeypatch.setattr(trials, "ENDPOINTS", ("binary",))
    monkeypatch.setattr(trials, "LAWS", ("zero",))
    series = {k: table[:, :5].copy() for k in project.REQUIRED}
    monkeypatch.setattr(
        project,
        "feature_sets",
        lambda *a: {
            k: table[:, :5] for k in (*project.REQUIRED, *project.BASELINES[:-1])
        },
    )
    p = (
        Path(__file__).resolve().parents[1]
        / "research_models/learned_history_large/regression.npz"
    )
    model = fitted()
    opts = SimpleNamespace(
        frozen="unit",
        out=tmp_path / "results",
        root=tmp_path,
        indices=[0],
        repeats=[0],
        model=p,
        retain_predictions=True,
        secondary_models={"reference": model},
    )
    methods = ["reference", "equal", "unshrunk", *model["names"], *shape_blend.NAMES]
    secondary = {
        "group_comparison": {"device": "cpu"},
        "readers": ["large"],
        "methods": methods,
    }
    protocol = {
        "plan": {"methods": project.REQUIRED},
        "groups": ["toy"],
        "forecasts": True,
        "secondary": secondary,
    }
    reports = [("toy", np.arange(len(table)), series)]
    project.run(opts, reports, secondary)
    files = list(opts.out.rglob("*.npz"))
    assert len(files) == 14
    pth = project.path_for(opts, 0, 0, "zero", "random", "binary")
    payload = json.loads(pth.read_text())
    values = reader_outputs.read(
        pth, "large", payload["forecasts"]["large"], 39, methods
    )
    assert set(values) == set(methods)
    # Interruptions can reuse only the same validated outputs.
    monkeypatch.setattr(
        reader_weights, "predict", lambda *a, **kw: pytest.fail("unexpected refit")
    )
    project.run(opts, reports, secondary)
    _, df = aggregate.score_frame(opts, protocol, project.path_for)
    assert len(df) == 14
    from scripts.estimator_lab import reader_diagnostics as diag

    frame, curve = diag.collect(diag.records(opts, dict(protocol, n=n), reports))
    assert len(frame) == 20
    overall = diag.summarize(frame)
    assert len(overall) == 10
    assert (
        curve.query("reader=='large' and method=='reference' and set=='all'").shape[0]
        == 30
    )
    assert abs(overall["headroom"]).max() < 1.0e-10
    files[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed forecast"):
        project.run(opts, reports, secondary)
    with pytest.raises(ValueError, match="changed forecast"):
        aggregate.score_frame(opts, protocol, project.path_for)


def test_choice_regret_ranking_and_linear_diagnostics():
    from scripts.estimator_lab import reader_diagnostics as diag
    from scripts.estimator_lab.metrics import calibration

    t = np.array([3.0, 2.0, -3.0, -4.0, 0.0])
    perfect = diag.decisions(t, t)
    assert perfect["regret"] == pytest.approx(0.0)
    wrong = diag.decisions(-t, t)
    assert wrong["regret"] == pytest.approx(np.abs(t).mean())
    tied = diag.decisions(np.zeros_like(t), t)
    assert tied["regret"] == pytest.approx(0.5 * np.abs(t).mean())
    assert tied["improvement"] < 0.0

    def stats(x):
        return {"d" + k: v for k, v in calibration(x, t).items()}

    report = diag.effects(stats((t - t.mean()) * 0.5 + t.mean() + 2.0))
    assert report["slope"] == pytest.approx(2.0)
    assert report["gain"] == pytest.approx(75.0)
    assert report["linear_gap"] == pytest.approx(25.0)
    assert report["posthoc_rmse"] == pytest.approx(2.0)
    assert diag.effects(stats(-t))["linear_ceiling"] == pytest.approx(0.0)
    report = diag.effects(stats(np.zeros_like(t)))
    assert report["linear_ceiling"] == pytest.approx(0.0) and np.isnan(report["slope"])
