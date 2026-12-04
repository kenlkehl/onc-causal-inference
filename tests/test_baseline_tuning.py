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


def test_grid_candidates_are_declared_in_order():
    grid, digest = tune.load_grid(tune.DEFAULT_GRID)
    assert len(digest) == 64
    candidates = tune.expand_candidates(grid)
    assert len(candidates["r_learner_hgb"]) == 18
    first = candidates["r_learner_hgb"][0]["entry"]
    assert first["nuisance_params"] == "hgb_classifier"
    assert first["final_params"] == "hgb_final"
    assert first["propensity_clip"] == [0.02, 0.98]
    assert candidates["arm_mean"] == [{"label": "default", "entry": {"type": "arm_mean", "name": "arm_mean"}}]
    for rows in candidates.values():
        for row in rows:
            built = build_baselines({"learners": grid["blocks"], "baselines": [row["entry"]]})
            assert built[0].name == row["entry"]["name"]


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


def test_tuning_subset_is_stable_and_covers_every_size():
    grid, _ = tune.load_grid(tune.DEFAULT_GRID)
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
