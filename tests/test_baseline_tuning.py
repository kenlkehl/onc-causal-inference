"""Tests for the baseline propensity clip and the validation tuning script."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from oci.evaluation.cate_baselines import (
    PROPENSITY_CLIP,
    AIPWConstant,
    DRLearner,
    RLearner,
    build_baselines,
    load_baseline_spec,
)
from oci.evaluation.heldout_data import CohortSpec

REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("tune_cate_baselines", REPO / "scripts" / "tune_cate_baselines.py")
tune = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tune)


def _cohort(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    e = 1.0 / (1.0 + np.exp(-2.5 * X[:, 0]))
    t = rng.binomial(1, e).astype(float)
    p = 1.0 / (1.0 + np.exp(-(0.5 * X[:, 0] + 0.8 * t * X[:, 1])))
    return X, t, rng.binomial(1, p).astype(float)


@pytest.mark.parametrize("cls", [AIPWConstant, RLearner, DRLearner])
def test_default_propensity_clip_is_the_legacy_clip(cls):
    X, t, y = _cohort()
    enet = {"cv_folds": 3, "regularization_grid_size": 5, "max_iter": 500, "tolerance": 1e-3}
    kwargs = {"nuisance_params": enet}
    if cls is not AIPWConstant:
        kwargs["final_params"] = {"l1_ratio": [1.0], "n_alphas": 5, "cv": 3}
    default = cls(**kwargs).fit(X, t, y, seed=3).predict(X[:50])["cate"]
    explicit = cls(**kwargs, propensity_clip=list(PROPENSITY_CLIP)).fit(X, t, y, seed=3).predict(X[:50])["cate"]
    wider = cls(**kwargs, propensity_clip=[0.2, 0.8]).fit(X, t, y, seed=3).predict(X[:50])["cate"]
    assert np.array_equal(default, explicit)
    assert not np.allclose(default, wider)


def test_invalid_propensity_clip_is_refused():
    X, t, y = _cohort(n=120)
    with pytest.raises(ValueError, match="propensity_clip"):
        AIPWConstant(propensity_clip=[0.6, 0.9]).fit(X, t, y)


V1_GRID = REPO / "benchmarks" / "baseline_tuning_v1.json"


@pytest.mark.parametrize("path", [V1_GRID, tune.DEFAULT_GRID], ids=["v1", "v2"])
def test_every_grid_candidate_builds(path):
    grid, digest = tune.load_grid(path)
    assert len(digest) == 64
    for rows in tune.expand_candidates(grid).values():
        for row in rows:
            built = build_baselines({"learners": grid["blocks"], "baselines": [row["entry"]]})
            assert built[0].name == row["entry"]["name"]


def _without_forest_jobs(resolved: str) -> str:
    """A resolved entry without the causal forest's n_jobs (operational; the v2 forest is serial)."""

    entry = json.loads(resolved)
    if isinstance(entry.get("forest_params"), dict):
        entry["forest_params"] = {k: v for k, v in entry["forest_params"].items() if k != "n_jobs"}
    return json.dumps(entry, sort_keys=True)


def test_v2_grid_starts_every_baseline_from_a_v1_candidate():
    v1, _ = tune.load_grid(V1_GRID)
    v2, _ = tune.load_grid(tune.DEFAULT_GRID)
    v1_options = {name: {_without_forest_jobs(tune.resolved_entry(r["entry"], v1["blocks"])) for r in rows}
                  for name, rows in tune.expand_candidates(v1).items()}
    v2_candidates = tune.expand_candidates(v2)
    assert set(v2_candidates) == set(v1_options)
    for name, rows in v2_candidates.items():
        assert tune.resolved_entry(rows[0]["entry"], v2["blocks"]) in v1_options[name]
        for row in rows:
            assert "n_jobs" not in (json.loads(tune.resolved_entry(row["entry"], v2["blocks"]))
                                    .get("forest_params") or {})
    suites = tune.grid_suites(v2)
    assert set(suites) == {"text_stream", "explicit_multimodal"}
    assert suites["explicit_multimodal"]["name_suffix"] == "_explicit" and suites["text_stream"]["name_suffix"] == ""


def test_tuning_subset_ignores_draws_after_the_schedule():
    grid, _ = tune.load_grid(tune.DEFAULT_GRID)
    scheduled = [_spec(c, f"d{d:02d}", n) for c in ("x_01", "x_02") for d in range(12) for n in (100, 800)]
    extra = [_spec(c, "d12", n) for c in ("x_01", "x_02") for n in (100, 800)]
    assert tune.tuning_specs(scheduled + extra, grid) == tune.tuning_specs(scheduled, grid)
    assert all(s.dgp != "d12" for s in tune.tuning_specs(scheduled + extra, grid))


def test_feature_comparison_treats_missing_values_as_equal(tmp_path):
    arrays = {"X_ctx": np.array([[1.0, np.nan]]), "X_q": np.array([[np.nan, 2.0]]),
              "t_ctx": np.array([1.0]), "y_ctx": np.array([0.0]), "seed": np.int64(3)}
    np.savez(tmp_path / "a.npz", **arrays)
    np.savez(tmp_path / "b.npz", **arrays)
    np.savez(tmp_path / "c.npz", **{**arrays, "seed": np.int64(4)})
    assert tune._same_features(tmp_path / "a.npz", tmp_path / "b.npz")
    assert not tune._same_features(tmp_path / "a.npz", tmp_path / "c.npz")


def test_grid_candidates_are_declared_in_order():
    grid, digest = tune.load_grid(V1_GRID)
    assert len(digest) == 64
    candidates = tune.expand_candidates(grid)
    assert len(candidates["r_learner_hgb"]) == 18
    first = candidates["r_learner_hgb"][0]["entry"]
    assert first["nuisance_params"] == "hgb_classifier"
    assert first["final_params"] == "hgb_final"
    assert first["propensity_clip"] == [0.02, 0.98]
    assert candidates["arm_mean"] == [{"label": "default", "entry": {"type": "arm_mean", "name": "arm_mean"}}]


def test_bundled_settings_are_grid_candidates():
    grid, _ = tune.load_grid(tune.DEFAULT_GRID)
    candidates = tune.expand_candidates(grid)
    spec, _ = load_baseline_spec()

    def resolved(entry, blocks):
        entry = dict(entry)
        if entry["type"] in ("aipw_constant", "r_learner", "dr_learner"):
            entry.setdefault("propensity_clip", list(PROPENSITY_CLIP))
        for key in ("nuisance_params", "final_params", "forest_params"):
            if isinstance(entry.get(key), str):
                entry[key] = blocks[entry[key]]
        return json.dumps(entry, sort_keys=True)

    assert {e["name"] for e in spec["baselines"]} == set(candidates)
    for entry in spec["baselines"]:
        options = {resolved(row["entry"], grid["blocks"]) for row in candidates[entry["name"]]}
        assert resolved(entry, spec["learners"]) in options


def _spec(corpus, dgp, n, arm="validation"):
    return CohortSpec(arm=arm, generator="notes_only", corpus=corpus, dgp=dgp, n_ctx=n,
                      context_ids=("a",), query_ids=("b",))


@pytest.mark.parametrize("path", [V1_GRID, tune.DEFAULT_GRID], ids=["v1", "v2"])
def test_tuning_subset_is_stable_and_covers_every_size(path):
    grid, _ = tune.load_grid(path)
    specs = [_spec(c, f"d{d:02d}", n) for c in ("x_01", "x_02") for d in range(12) for n in (100, 200, 400, 800)]
    subset = tune.tuning_specs(specs, grid)
    assert len(subset) == 2 * 3 * 4
    assert tune.tuning_specs(list(reversed(specs)), grid) == [s for s in reversed(specs) if s in subset]
    for corpus in ("x_01", "x_02"):
        dgps = {s.dgp for s in subset if s.corpus == corpus}
        assert len(dgps) == 3
        assert {s.n_ctx for s in subset if s.corpus == corpus} == {100, 200, 400, 800}
    with pytest.raises(SystemExit):
        tune.tuning_specs([_spec("x_01", "d00", 100)], grid)


def test_truths_refuse_other_arms(tmp_path):
    with pytest.raises(SystemExit, match="validation"):
        tune.load_validation_truths(tmp_path, [_spec("x_01", "d00", 100, arm="test_iid")])


def test_archived_v1_grid_is_refused_cleanly_and_selected_settings_are_tuned():
    v1, _ = tune.load_grid(V1_GRID)
    with pytest.raises(SystemExit, match="archived"):
        tune._featurizer_entry(v1)
    v2, sha = tune.load_grid(tune.DEFAULT_GRID)
    entries = [dict(tune.expand_candidates(v2)["causal_forest"][0]["entry"], name="causal_forest_explicit")]
    selected = tune._selected_spec(v2, entries, sha, "benchmarks/baseline_tuning_v2.json", "explicit_multimodal")
    from oci.evaluation import sealed

    assert selected["status"] == tune.TUNED_STATUS == sealed.TUNED_SETTINGS_STATUS
    assert [b.name for b in build_baselines(selected)] == ["causal_forest_explicit"]


@pytest.mark.parametrize("donor", [None, "context_preprocessor_v1"])
def test_reuse_refuses_predictions_made_under_other_preprocessing(tmp_path, donor):
    from oci.evaluation.cate_baselines import PREPROCESSING_VERSION

    assert PREPROCESSING_VERSION == "context_preprocessor_v2"
    report = {"schema_version": "oci_baseline_tuning_report_v2", "grid": "benchmarks/baseline_tuning_v2.json"}
    if donor is not None:
        report["preprocessing"] = donor
    (tmp_path / "report.json").write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="cannot be reused"):
        tune._reuse_index(tmp_path)
