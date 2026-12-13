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


# ---------------------------------------------------------------------------
# The prior rounds' tuning grid (raw-X tabular suite, text-stream and explicit heldout suites)

ROUNDS_GRID = REPO / "benchmarks" / "prior_rounds" / "baseline_tuning_rounds_2026-12-11.json"


def _resolved_setting(entry, blocks):
    entry = dict(entry)
    if entry["type"] in ("aipw_constant", "r_learner", "dr_learner"):
        entry.setdefault("propensity_clip", list(PROPENSITY_CLIP))
    for key in ("nuisance_params", "final_params", "forest_params"):
        if isinstance(entry.get(key), str):
            entry[key] = blocks[entry[key]]
    return json.dumps(entry, sort_keys=True)


def test_rounds_grid_declares_the_scored_context_sizes_and_every_baseline_can_split():
    from heldout_bench.registry import ARMS
    from oci.rounds.methods import ROUND_FEATURE_PRESET

    grid, digest = tune.load_grid(ROUNDS_GRID)
    assert len(digest) == 64 and grid["selection_requires_splits"] is True
    suites = tune.grid_suites(grid)
    assert set(suites) == {"raw_x", "text_stream", "explicit_multimodal"}
    program = json.loads((REPO / "benchmarks" / "prior_rounds" / "program.json").read_text())
    assert suites["raw_x"]["source"] == "tabular" and suites["raw_x"]["name_suffix"] == "_raw_x"
    assert suites["raw_x"]["feasible_context_sizes"] == program["tabular"]["n_ctx_grid"]
    assert grid["tabular_source"]["split"] == "val"
    assert 0 < grid["tabular_source"]["draws_per_spec"] < program["draws_per_spec"]
    # The heldout suites declare every cohort size scored on the heldout arms (each corpus's grid
    # sizes below its pool, plus the whole pool).
    scored = sorted({n for arm in ("validation", "test_iid", "test_shift")
                     for corpus in ARMS[arm].pool_sizes() for n in ARMS[arm].cohort_sizes(corpus)})
    for name in ("text_stream", "explicit_multimodal"):
        assert suites[name]["source"] == "heldout" and suites[name]["feasible_context_sizes"] == scored
    assert suites["explicit_multimodal"]["featurizer"]["kwargs"] == {"feature_preset": ROUND_FEATURE_PRESET}
    # The heldout suites keep the single run's tuning cohorts (same salt and schedule).
    v2, _ = tune.load_grid(tune.DEFAULT_GRID)
    assert all(grid[k] == v2[k] for k in ("salt", "draws_per_corpus", "scheduled_draws", "cells", "criterion"))
    for suite, block in suites.items():
        sizes = block["feasible_context_sizes"]
        for baseline, rows in tune.suite_candidates(grid, block).items():
            for row in rows:
                built = build_baselines({"learners": grid["blocks"], "baselines": [row["entry"]]})
                assert built[0].name == baseline
            feasible = [r for r in rows if not tune.candidate_infeasible(r["entry"], grid["blocks"], sizes)]
            assert feasible, (suite, baseline)
            first = rows[0]["entry"]
            if first.get("final") == "hgb" or first["type"] == "causal_forest":
                # Row-scaled leaves (the boosting final stage's included) are among the feasible candidates.
                key = "forest_params" if first["type"] == "causal_forest" else "final_params"
                scaled = [r for r in feasible if isinstance(grid["blocks"][r["entry"][key]]["min_samples_leaf"], dict)]
                assert scaled, (suite, baseline)


def test_rounds_settings_files_are_candidates_of_their_suites():
    from oci.rounds import methods

    grid, _ = tune.load_grid(ROUNDS_GRID)
    suites = tune.grid_suites(grid)
    referenced = {e["spec"] for e in methods.HELDOUT_BASELINES}
    referenced.add("benchmarks/prior_rounds/baseline_hparams_raw_x.json")
    assert {b["settings_file"] for b in suites.values()} == referenced
    for block in suites.values():
        settings = json.loads((REPO / block["settings_file"]).read_text())
        assert settings["status"] in ("interim_untuned", tune.TUNED_STATUS)
        rows_by = tune.suite_candidates(grid, block)
        suffix = block["name_suffix"]
        assert [b["name"] for b in settings["baselines"]] == [n + suffix for n in rows_by]
        for entry in settings["baselines"]:
            base = entry["name"][: len(entry["name"]) - len(suffix)]
            options = {_resolved_setting(dict(r["entry"], name=entry["name"]), grid["blocks"]) for r in rows_by[base]}
            assert _resolved_setting(entry, settings["learners"]) in options, entry["name"]
        if settings["status"] == "interim_untuned":  # before tuning, the settings are each suite's first candidates
            for entry in settings["baselines"]:
                first = rows_by[entry["name"][: len(entry["name"]) - len(suffix)]][0]["entry"]
                assert (_resolved_setting(entry, settings["learners"])
                        == _resolved_setting(dict(first, name=entry["name"]), grid["blocks"]))


def test_rounds_heldout_settings_start_from_the_single_runs_values():
    for shared, rounds_file in (("baseline_hparams.json", "baseline_hparams_text_stream.json"),
                                ("baseline_hparams_explicit.json", "baseline_hparams_explicit.json")):
        a = json.loads((REPO / "benchmarks" / shared).read_text())
        b = json.loads((REPO / "benchmarks" / "prior_rounds" / rounds_file).read_text())
        if b["status"] == "interim_untuned":
            assert (a["learners"], a["baselines"]) == (b["learners"], b["baselines"])


def test_tuning_run_refuses_suites_of_two_sources(tmp_path):
    with pytest.raises(SystemExit, match="separate runs"):
        tune.main(["run", "--grid", str(ROUNDS_GRID), "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit, match="exactly one of --round"):
        tune.main(["run", "--grid", str(ROUNDS_GRID), "--suites", "raw_x", "--out", str(tmp_path / "out")])


def _tabular_val_split(split_dir: Path, *, split: str = "val", draws: int = 3) -> None:
    import causal_programs as cp
    from oci.rounds import heldout, state
    from oci.rounds.tabular import generate_tabular

    records = []
    for p in (2, 3):
        roles = ["confounder", "modifier"] + ["noise"] * (p - 2)
        spec = {"schema": "causal_program_v1", "kind": "tabular", "cell": "primary",
                "columns": [{"name": f"x{i}", "type": "continuous_gaussian", "role": r} for i, r in enumerate(roles)],
                "treatment": {"op": "col", "name": "x0"}, "outcome": {"op": "col", "name": "x0"},
                "effect": {"op": "col", "name": "x1"}, "link": "logit",
                "targets": {"treat_rate": 0.45, "control_risk": 0.4, "regime": "benefit", "effect_size": 0.5}}
        records.append({"spec_sha256": cp.program_sha256(spec), "kind": "tabular", "tag": "interaction",
                        "dl_bucket": "x", "p": heldout.feature_count(cp.canonicalize(spec)), "p_bucket": "p",
                        "spec": spec, "plugins": False})
    settings = {"query_rows": 30, "context_pool": 120, "n_ctx_grid": [40, 120], "min_arm_rows": 2}
    generate_tabular(records, input_dir=split_dir / "tabular", oracle_dir=split_dir / "tabular_oracle",
                     entropy="e" * 64, round_number=1, split=split, draws=draws, settings=settings, sealed=False,
                     load_plugins=lambda record: state.plugins_loaded([]))


def test_tabular_tuning_subset_takes_the_declared_draws_of_every_spec(tmp_path):
    from oci.rounds.tabular import TabularCohortReader

    _tabular_val_split(tmp_path / "val")
    grid, _ = tune.load_grid(ROUNDS_GRID)
    specs = TabularCohortReader(tmp_path / "val" / "tabular").cohorts()
    subset = tune.tabular_tuning_specs(specs, grid)
    assert tune.tabular_tuning_specs(list(reversed(specs)), grid) == [s for s in reversed(specs) if s in subset]
    per_spec = {}
    for s in subset:
        per_spec.setdefault(s.spec_sha256, set()).add(s.draw)
    assert len(per_spec) == 2 and all(len(d) == grid["tabular_source"]["draws_per_spec"] for d in per_spec.values())
    assert {s.n_ctx for s in subset} == {s.n_ctx for s in specs}


def test_tabular_tuning_refuses_a_split_other_than_val(tmp_path):
    _tabular_val_split(tmp_path / "test", split="test", draws=1)
    grid, _ = tune.load_grid(ROUNDS_GRID)
    with pytest.raises(SystemExit, match="tune only on 'val'"):
        tune._tabular_specs(tmp_path / "test", grid)
    (tmp_path / "SEALED").write_text("sealed\n")
    with pytest.raises(Exception, match="SEALED|sealed"):
        tune._tabular_specs(tmp_path / "test", grid)


def test_tabular_tuning_run_selects_only_candidates_that_can_split(tmp_path):
    import os
    import subprocess
    import sys

    split_dir = tmp_path / "round_01" / "val"
    _tabular_val_split(split_dir)
    rounds_grid, _ = tune.load_grid(ROUNDS_GRID)
    grid = {k: rounds_grid[k] for k in ("schema_version", "rule", "arm", "salt", "draws_per_corpus",
                                        "scheduled_draws", "cells", "criterion", "tie_tolerance",
                                        "selection_requires_splits", "tabular_source")}
    raw_x = dict(rounds_grid["suites"]["raw_x"], baselines=["arm_mean", "causal_forest"], candidates={},
                 feasible_context_sizes=[40, 120])
    grid["suites"] = {"raw_x": raw_x}
    grid["blocks"] = {"leaf25": {"n_estimators": 24, "min_samples_leaf": 25},
                      "leaf_sqrt": {"n_estimators": 24, "min_samples_leaf": {"coef": 0.35, "power": 0.5, "min": 3}}}
    grid["candidates"] = {"arm_mean": {"type": "arm_mean"},
                          "causal_forest": {"type": "causal_forest",
                                            "axes": {"forest_params": ["leaf25", "leaf_sqrt"]}}}
    grid_path = tmp_path / "grid.json"
    grid_path.write_text(json.dumps(grid))
    out = tmp_path / "out"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "tune_cate_baselines.py"), "run", "--grid", str(grid_path),
         "--suites", "raw_x", "--round", "1", "--rounds-root", str(tmp_path), "--out", str(out), "--jobs", "2",
         "--n-boot", "20"], capture_output=True, text=True, env=env, timeout=600)
    assert result.returncode == 0, result.stderr[-3000:]
    report = json.loads((out / "report.json").read_text())
    assert report["source"] == "tabular" and len(report["predictions_sha256"]) == 64
    assert len({c.rsplit("/", 1)[0] for c in report["tuning_cohorts"]}) == 4  # 2 specs x 2 draws
    forest = report["suites"]["raw_x"]["baselines"]["causal_forest_raw_x"]
    first, second = forest["candidates"]
    assert first["infeasible_splits"] == ["forest:n40", "forest:n120"] and not first["eligible"]
    assert second["infeasible_splits"] == [] and second["eligible"] and forest["selected_index"] == 1
    selected = json.loads((out / "baseline_hparams_selected_raw_x.json").read_text())
    assert selected["status"] == tune.TUNED_STATUS
    assert "Installed as benchmarks/prior_rounds/baseline_hparams_raw_x_round_01.json" in selected["rule"]
    assert [b.name for b in build_baselines(selected)] == ["arm_mean_raw_x", "causal_forest_raw_x"]
    assert "cannot split: forest:n40, forest:n120" in (out / "report.md").read_text()
    # The provenance record ties the selected file to the suite, the grid, the report, and the val split
    # (from the reader), without cohort identifiers; the run prints where to install both files.
    import hashlib

    from oci.rounds import provenance

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    record = json.loads((out / "baseline_provenance_raw_x.json").read_text())
    assert record["schema_version"] == provenance.PROVENANCE_SCHEMA
    assert (record["suite"], record["source"], record["settings_file"]) == (
        "raw_x", "tabular", "benchmarks/prior_rounds/baseline_hparams_raw_x_round_01.json")
    assert record["settings_sha256"] == sha(out / "baseline_hparams_selected_raw_x.json")
    assert record["report_sha256"] == sha(out / "report.json")
    assert (record["grid"], record["grid_sha256"]) == (report["grid"], report["grid_sha256"]) == (
        str(grid_path), sha(grid_path))
    assert (record["round"], record["split"]) == (1, "val")
    assert record["manifest_sha256"] == report["manifest_sha256"] == {"tabular_val": sha(split_dir / "tabular" /
                                                                                         "manifest.json")}
    assert report["tuning_inputs"]["manifest_sha256"] == record["manifest_sha256"]
    text = json.dumps(record)
    assert not any(cohort in text for cohort in report["tuning_cohorts"])
    assert not any(cohort.split("/")[3] in text for cohort in report["tuning_cohorts"])  # nor spec-hash prefixes
    assert (f"cp {out / 'baseline_hparams_selected_raw_x.json'} "
            "benchmarks/prior_rounds/baseline_hparams_raw_x_round_01.json") in result.stdout
    assert (f"cp {out / 'baseline_provenance_raw_x.json'} "
            "benchmarks/prior_rounds/baseline_provenance/raw_x_round_01.json") in result.stdout
