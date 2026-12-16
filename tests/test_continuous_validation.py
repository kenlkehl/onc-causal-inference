"""Unsealed continuous endpoints and matched proportional-hazards controls."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest

import causal_programs as cp
from causal_programs import continuous
from oci.evaluation import continuous_validation as cv, rmst_validation as rv
from oci.rounds import config, heldout, state
from oci.rounds.tabular import TabularCohortReader, TabularPFNRawMethod, load_tabular_truths


@pytest.mark.parametrize("noise", continuous.NOISE)
def test_standardized_noise_has_mean_zero_and_unit_variance(noise):
    rng = np.random.default_rng(327)
    n = 250_000
    p = np.tile(np.repeat([-1., 1.], n // 4), 2)
    a = np.repeat([0, 1], n // 2)
    params = dict(noise=noise, noise_sd=2., variance="arm_and_prognosis")
    sd = continuous.noise_sd(params, p, a)
    assert len(np.unique(sd)) == 4
    z = (continuous.sample_outcome(2., -4., a, p, params, rng) - np.where(a, -4., 2.)) / sd
    for cell in np.unique(sd):
        assert np.mean(z[sd == cell]) == pytest.approx(0., abs=.025)
        assert np.std(z[sd == cell]) == pytest.approx(1., abs=.05)


def test_continuous_design_and_patient_level_invariance():
    base = dict(t=np.arange(120) % 2, meta={"outcome_type": "binary"},
                true_y0=np.linspace(.02, .78, 120), true_y1=np.linspace(.95, .1, 120))
    cfg = json.loads(continuous.DEFAULT_DESIGN.read_text())
    grid = continuous.designs(cfg, tabular=True)
    assert grid == continuous.designs(cfg, tabular=True)
    assert len(grid) == 27
    assert Counter((d["noise"], d["variance"]) for d in grid) == {
        (noise, var): 3 for noise in continuous.NOISE for var in continuous.VARIANCE
    }
    assert {d["effect"] for d in grid} == set(continuous.EFFECTS)
    for start in range(0, len(grid), 3):
        assert {d["noise"] for d in grid[start:start+3]} == set(continuous.NOISE)
    small = {k: v[:5] if k != "meta" else v for k, v in base.items()}
    for d in grid:
        a = continuous.simulate_study(base, np.random.default_rng(2), design=d)
        b = continuous.simulate_study(small, np.random.default_rng(2), design=d)
        for name in ("true_ite", "true_y0", "true_y1"):
            np.testing.assert_array_equal(a[name][:5], b[name])
        np.testing.assert_allclose(a["true_ite"], a["true_y1"] - a["true_y0"])
        assert a["meta"]["is_null_hte"] == (d["effect"] in ("zero", "constant"))
        assert bool(np.all(a["true_ite"] == 0)) == (d["effect"] == "zero")
    with pytest.raises(ValueError, match="Incompatible"):
        continuous.designs(dict(cfg, noise=["gaussian"]))


def test_converted_continuous_effect_metadata_and_structural_roles():
    source = dict(t=np.arange(120) % 2, roles=np.arange(6), true_y0=np.linspace(.02, .78, 120),
                  true_y1=np.linspace(.95, .1, 120),
                  meta={"regime": "benefit", "baseline_roles": [0, 1, 2, 3, 0, 1]})

    def convert(effect):
        return continuous.simulate_study(source, np.random.default_rng(2), design={
            "effect": effect, "variance": "constant", "noise": "gaussian"})

    for effect in ("zero", "constant"):
        np.testing.assert_array_equal(convert(effect)["roles"], [0, 1, 2, 3, 0, 1])
    np.testing.assert_array_equal(convert("threshold")["roles"], [0, 1, 4, 5, 0, 1])
    for effect in ("source", "interaction"):
        np.testing.assert_array_equal(convert(effect)["roles"], [0, 1, 4, 5, 4, 5])
    source["true_y1"] = source["true_y0"].copy()
    source["meta"]["regime"] = "null"
    out = convert("source")
    law = out["meta"]["continuous"]
    assert law["requested_effect"] == "source" and law["effect"] == "zero"
    assert out["meta"]["is_null_hte"] and out["meta"]["n_mod"] == out["meta"]["n_dual"] == 0
    np.testing.assert_array_equal(out["roles"], [0, 1, 2, 3, 0, 1])
    np.testing.assert_array_equal(source["roles"], np.arange(6))


@pytest.fixture
def val_env(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    grammar = cp.Grammar.from_json(root / "causal_programs/examples/multi_outcome_grammar.json")
    rng = np.random.default_rng(154)
    prog = next(p for p in (cp.sample_program(grammar, rng) for _ in range(100))
                if p["cell"] == "primary" and cp.schema.link_outcome_type(p["link"]) == "binary")
    records = [dict(spec=prog, spec_sha256=cp.program_sha256(prog), p=len(prog["columns"]),
                    tag="binary_source", dl_bucket="simple", p_bucket="small", plugins=[], kind="tabular")]
    monkeypatch.setattr(heldout, "_closed", lambda env, r: r == 1)
    monkeypatch.setattr(state, "spec_records", lambda env, r, stage: records if stage == "val" else [])
    monkeypatch.setattr(state, "plugin_dirs_for", lambda *args: [])
    settings = dict(context_pool=180, query_rows=32, min_arm_rows=4, n_ctx_grid=[160])
    monkeypatch.setattr(config, "load_program", lambda p: (dict(draws_per_spec=3, tabular=settings), "hash"))
    return config.RoundsEnv()


def _truth(root, reader, specs):
    reader.freeze()
    return load_tabular_truths(root / "tabular_oracle", specs, frozen_digest="x", verified_digest="x", reader=reader)


@pytest.mark.parametrize("wrapped", [False, True])
def test_validation_checks_nested_model_and_baseline_assets(tmp_path, wrapped):
    from types import SimpleNamespace

    from oci.evaluation import outcome_validation as runner
    from oci.evaluation.sealed_fm_methods import backbone_sha256
    from oci.evaluation.sealed_methods import BaselineSuite

    directory = tmp_path / "encoder"
    directory.mkdir()
    weights = directory / "model.safetensors"
    specification = tmp_path / "baselines.json"
    checkpoint = tmp_path / "net.pt"
    for p in (weights, specification, checkpoint):
        p.write_bytes(b"{}")
    feature = SimpleNamespace(backbone_path=directory,
                              identity=lambda: dict(backbone_sha256=backbone_sha256(directory)))
    method = BaselineSuite("test", feature, str(specification), {"baselines": []}, runner._sha(specification))
    if wrapped:
        # A wrapper may put its own checkpoint alongside the wrapped identity.
        base = method
        identity = dict(base=base.identity(), checkpoint=str(checkpoint),
                        checkpoint_sha256=runner._sha(checkpoint))
        method = SimpleNamespace(base=base, identity=lambda: identity)
    assets = runner._method_assets(method, {"name": "test", "spec": str(specification)})
    frozen = SimpleNamespace(identities={"test": method.identity()})
    record = json.loads(json.dumps(dict(input_files={}, method_assets={"test": assets})))
    assert len(assets) == 2 + int(wrapped)

    def verify():
        runner._verify_finished_assets(frozen, record, None, {})

    verify()
    for path, label in ((weights, "backbone"), (specification, "spec"), (checkpoint, "checkpoint")):
        if label == "checkpoint" and not wrapped:
            continue
        path.write_bytes(b"[]")  # same byte count, different digest
        with pytest.raises(ValueError, match=f"{label} changed"):
            verify()
        path.write_bytes(b"{}")
    record["method_assets"]["test"].pop()
    with pytest.raises(ValueError, match="incomplete validation assets"):
        verify()


def test_continuous_tabular_export_and_score(tmp_path, val_env, monkeypatch):
    from oci.tabular_pfn.model import SparseTabularCausalPFN
    from oci.tabular_pfn.prior import PriorConfig
    from oci.tabular_pfn.training import save_tabular_checkpoint
    from tests.test_multi_outcome_and_hints import _small_multi_cfg

    root = tmp_path / "val"
    cv.generate_validation(root, env=val_env)
    reader = TabularCohortReader(root / "tabular")
    specs = reader.cohorts()
    assert len(specs) == 3
    model = SparseTabularCausalPFN(_small_multi_cfg(enable_rmst=True))
    save_tabular_checkpoint(root / "checkpoint.pt", model, None, 1, {},
                            PriorConfig(survival_estimand="rmst", continuous_outcome_prob=.25))
    pfn = TabularPFNRawMethod("pfn", str(root), device="cpu", deterministic=False)
    for spec in specs:
        x = reader.inputs(spec)
        assert x.outcome_type == "continuous" and x.event_ctx is None and x.role_hints is None
        assert x.spec.horizon_days is None and np.unique(x.y_ctx).size > 2
        pred, = pfn.predict(x)
        assert np.isfinite(pred.cate).all() and np.std(x.y_ctx) > 0
        np.testing.assert_allclose(pred.cate, pred.mu1 - pred.mu0, atol=3e-5)
    dest = tmp_path / "scores"
    from oci.evaluation import outcome_validation as runner
    calls = []

    def interrupted(reader, methods, *args, **kwargs):
        if calls:
            raise RuntimeError("simulated interruption")
        calls.append(methods[0].name)
        return runner_predict(reader, methods, *args, **kwargs)

    runner_predict = runner.predict_methods
    with monkeypatch.context() as patch:
        patch.setattr(runner, "predict_methods", interrupted)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            cv.score_validation("tabular", root, dest, references_only=True, n_boot=10)
        assert not (dest / "frozen.json").exists() and not (dest / "cohorts.jsonl").exists()
        with pytest.raises(ValueError, match="same validation"):
            cv.score_validation("tabular", root, dest, references_only=True, n_boot=11, resume=True)
    first_freeze = dest / "predictions" / calls[0] / "frozen.json"
    timestamp = first_freeze.stat().st_mtime_ns
    result = cv.score_validation("tabular", root, dest, references_only=True, n_boot=10, resume=True)
    assert first_freeze.stat().st_mtime_ns == timestamp
    with pytest.raises(FileExistsError):
        cv.score_validation("tabular", root, dest, references_only=True, n_boot=10)
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            pytest.fail("completed run loaded a model or cohort again")
        patch.setattr(runner, "load_tabular_truths", fail)
        patch.setattr(runner, "build_method", fail)
        patch.setattr(TabularCohortReader, "inputs", fail)
        assert cv.score_validation("tabular", root, dest, references_only=True, n_boot=10, resume=True) == result
    design = root / "design.json"
    original = design.read_bytes()
    design.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="same validation"):
        cv.score_validation("tabular", root, dest, references_only=True, n_boot=10, resume=True)
    design.write_bytes(original)
    assert set(result) == {"all", *continuous.NOISE}
    assert set(result["all"]) == {"boosting_t", "ridge_t", "ridge_r", "arm_mean", "reference:zero"}
    for section in result.values():
        assert list(section)[:3] == ["boosting_t", "ridge_r", "reference:zero"]
    diag = json.loads((dest / "diagnostics.json").read_text())
    comparisons = diag["comparisons"]
    assert comparisons["primary_comparator"] == "boosting_t"
    assert comparisons["reported_references"] == ["boosting_t", "ridge_r", "reference:zero"]
    for name, diff in comparisons["method_minus_reference"]["arm_mean"].items():
        assert diff["mean"] == pytest.approx(
            diag["all"]["arm_mean"]["mean_cate_nrmse"] - diag["all"][name]["mean_cate_nrmse"]
        )
    assert diag["all"]["reference:zero"]["mean_nrmse_minus_zero"] == 0
    assert diag["all"]["arm_mean"]["median_calibration_slope"] is None
    assert diag["all"]["ridge_t"]["draws"] == 3 and diag["all"]["ridge_t"]["clusters"] == 1
    entries = [json.loads(row) for row in (dest / "cohorts.jsonl").read_text().splitlines()]
    for r in entries:
        assert r["noise"] in continuous.NOISE and r["variance"] in continuous.VARIANCE
        assert "horizon_days" not in r and r["outcome_type"] == "continuous"
        assert r["cate_nrmse"] == pytest.approx(r["cate_rmse"] / r["outcome_scale"])
        assert r["method"] != "arm_mean" or r["calibration_slope"] is None
    bundle = _truth(root, reader, specs)
    for spec in specs:
        truth = bundle.truths[spec.cohort_id]
        np.testing.assert_allclose(truth.true_y1 - truth.true_y0, truth.true_ite)
        with np.load(root / "tabular" / spec.file) as z:
            assert set(z.files) == {"X_pool", "t_pool", "y_pool", "X_query"}
            assert truth.outcome_scale == pytest.approx(z["y_pool"].std(dtype=np.float64))
    with pytest.raises(ValueError, match="rmst-only"):
        rv.score_validation("tabular", root, tmp_path / "rmst", references_only=True)
    data = root / "tabular" / specs[0].file
    old = data.read_bytes()
    data.write_bytes(b"0" + old[1:])
    with pytest.raises(ValueError, match="input changed"):
        cv.score_validation("tabular", root, dest, references_only=True, n_boot=10, resume=True)
    data.write_bytes(old)
    (dest / "diagnostics.json").unlink()
    with pytest.raises(ValueError, match="report or dependency missing"):
        cv.score_validation("tabular", root, dest, references_only=True, n_boot=10, resume=True)
    (dest / "diagnostics.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="report changed"):
        cv.score_validation("tabular", root, dest, references_only=True, n_boot=10, resume=True)
    with pytest.raises(ValueError, match="assigned"):
        cv.generate_validation(tmp_path / "next", round_number=2, env=val_env)


def test_rmst_ph_matched_controls(tmp_path, val_env):
    root = tmp_path / "paired"
    cfg = continuous.DEFAULT_DESIGN.with_name("rmst_paired_validation.json")
    # One assigned program with three planned draws needs three extra pairs
    # to cover this small 3 x 2 x 1 cycle.
    small = tmp_path / "small_design.json"
    small.write_text(json.dumps(dict(json.loads(cfg.read_text()), censoring=["differential"])))
    rv.generate_validation(root, env=val_env, config_path=small)
    reader = TabularCohortReader(root / "tabular")
    specs = sorted(reader.cohorts(), key=lambda s: s.draw)
    assert len(specs) == 12
    for a, b in zip(specs[::2], specs[1::2], strict=True):
        x, z = reader.inputs(a), reader.inputs(b)
        assert x.spec.horizon_days == z.spec.horizon_days
        for name in ("X_ctx", "X_q", "t_ctx"):
            np.testing.assert_array_equal(getattr(x, name), getattr(z, name))
        controls = x.t_ctx == 0
        np.testing.assert_array_equal(x.y_ctx[controls], z.y_ctx[controls])
        np.testing.assert_array_equal(x.event_ctx[controls], z.event_ctx[controls])
        assert np.all(x.y_ctx <= z.y_ctx)
    bundle = _truth(root, reader, specs)
    for a, b in zip(specs[::2], specs[1::2], strict=True):
        zero, uniform = [bundle.truths[s.cohort_id] for s in (a, b)]
        np.testing.assert_array_equal(zero.true_y0, uniform.true_y0)
        assert np.all(zero.true_ite == 0)
        assert np.all(uniform.true_ite > 0) and np.std(uniform.true_ite) > 0
        p, q = [bundle.metadata[s.dgp_key]["rmst"] for s in (a, b)]
        assert p["controlled_log_hr"] == 0 and q["controlled_log_hr"] == -.5
        assert p["pair"] == q["pair"] and p["pattern"] == q["pattern"]
        assert p["effect_structure"] == "zero" and q["effect_structure"] == "homogeneous"
    output = tmp_path / "scores"
    cells = {(s.horizon_days, bundle.metadata[s.dgp_key]["rmst"]["pattern"]) for s in specs}
    assert len(cells) == 6
    result = rv.score_validation("tabular", root, output, references_only=True, n_boot=5)
    assert all(set(group) == {"0.0", "-0.5"} for group in result.values())
    report = json.loads((output / "diagnostics.json").read_text())
    paired = report["paired_contrasts"]
    zero = paired["all"]["reference:zero"]
    assert zero["pairs"] == zero["matched_cohorts"] == 6 and zero["clusters"] == 1
    assert zero["mean_predicted_delta_ate_days"] == 0
    assert zero["mean_true_delta_ate_days"] > 0
    assert zero["bias_days"] == pytest.approx(-zero["mean_true_delta_ate_days"])
    assert report["all"]["unadjusted_km"]["collapsed_cohorts"] == 6
    rows = [json.loads(line) for line in (output / "cohorts.jsonl").read_text().splitlines()]
    for contrast in paired["contrasts"]:
        group = [r for r in rows if r["method"] == contrast["method"] and r["pair"] == contrast["pair"]
                 and r["estimand"] == "true_ite"]
        null, active = sorted(group, key=lambda r: r["controlled_log_hr"], reverse=True)
        assert contrast["predicted_delta_ate_days"] == pytest.approx(active["pred_mean"] - null["pred_mean"])
        assert contrast["true_delta_ate_days"] == pytest.approx(active["true_ate"] - null["true_ate"])
    diag = report["controlled_log_hr"]
    assert diag["0.0"]["unadjusted_km"]["null_heterogeneity_cohorts"] == 6
    assert diag["0.0"]["reference:zero"]["mean_cate_rmse_days"] == 0
    assert diag["-0.5"]["reference:zero"]["mean_cate_rmse_days"] > 0
    assert diag["-0.5"]["reference:zero"]["null_heterogeneity_cohorts"] == 0


def test_continuous_writer_free_pilot(tmp_path, monkeypatch):
    import pandas as pd
    from heldout_bench import registry, validation_outcomes
    from heldout_bench.mechanisms import Draw
    from heldout_bench.continuous import relabel
    from heldout_bench.export import arm_paths, finalize_arm, verify_arm
    from oci.evaluation.heldout_data import HeldoutInputReader, load_truths
    from tests.test_heldout_bench_e2e import _generate

    monkeypatch.setitem(registry.ARMS, "pilot", registry.ArmConfig(
        "pilot", ("cll",), 1, 40, query_size=10, pool_size=24, context_sizes=(12, 24)))
    src, dst = tmp_path / "source", tmp_path / "dest"
    paths = arm_paths("pilot", src)
    _generate("pilot", "longitudinal", paths, registry.entropy_for("pilot"), paths.request_cache)
    finalize_arm(paths)
    initial = (paths.input_dir / "manifest.json").read_bytes()
    def stop(*args, **kwargs):
        raise RuntimeError("simulated interruption")

    with monkeypatch.context() as patch:
        patch.setattr(validation_outcomes, "_write_draw", stop)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            relabel(src, dst, arm="pilot", n_simulated=500)
        assert not list((dst / "pilot").rglob("corpus.json"))
        assert not (dst / "pilot" / "manifest.json").exists()
        with pytest.raises(RuntimeError, match="projection size"):
            relabel(src, dst, arm="pilot", n_simulated=501, resume=True)
    result = relabel(src, dst, arm="pilot", n_simulated=500, resume=True)
    with monkeypatch.context() as patch:
        patch.setattr(validation_outcomes, "_write_draw", stop)
        assert result == relabel(src, dst, arm="pilot", n_simulated=500, resume=True)
        with pytest.raises(RuntimeError, match="fresh"):
            relabel(src, dst, arm="pilot", n_simulated=500)

    assert result["cohorts"] and initial == (paths.input_dir / "manifest.json").read_bytes()
    new = arm_paths("pilot", dst)
    verify_arm(new)
    assert not new.request_cache.exists()
    assert (dst / "design.json").read_bytes() == continuous.DEFAULT_DESIGN.read_bytes()
    for entry in json.loads(initial)["corpora"]:
        keys = (entry["generator"], entry["corpus"])
        old, cur = paths.corpus_input(*keys), new.corpus_input(*keys)
        assert json.loads((cur / "corpus.json").read_text())["relabel_writer_calls"] == 0
        assert "continuous response" in json.loads((cur / "context.json").read_text())["outcome"]
        oracle = new.corpus_oracle(*keys)
        saved = json.loads((oracle / "d00.json").read_text())
        scale = float(np.std(pd.read_parquet(cur / "labels/d00.parquet")["outcome"].to_numpy()))
        assert saved["outcome_scale"] == pytest.approx(scale)
        for key in ("outcome_params", "achieved"):
            assert saved[key]["outcome_scale"] == saved["outcome_scale"]
            assert saved[key]["population_outcome_sd"] > 0
        table = pd.read_parquet(oracle / "world.parquet").drop(columns="is_query")
        index = next(i for i, _, name in registry.ARMS["pilot"].corpora() if name == keys[1])
        rng = registry.rng(registry.entropy_for("pilot"), "pilot", keys[0], index, "labels", 0)
        replay = Draw.from_json(saved).sample(table, rng)
        stored = pd.read_parquet(oracle / "d00.parquet")
        for name in ("treatment", "outcome", "true_ite"):
            np.testing.assert_array_equal(stored[name], replay[name])
        assert (cur / "patients.parquet").read_bytes() == (old / "patients.parquet").read_bytes()
        assert json.loads((cur / "episodes.json").read_text())["query_ids"] == json.loads(
            (old / "episodes.json").read_text())["query_ids"]
    reader = HeldoutInputReader(dst, ["pilot"])
    specs = reader.cohorts()
    for spec in specs:
        inputs = reader.inputs(spec)
        assert spec.outcome_type == "continuous" and spec.horizon_days is None
        assert "continuous response" in inputs.question["outcome"]
        assert inputs.event_ctx is None and inputs.role_hint_spec is None
        assert inputs.tabular_cols and np.isfinite(inputs.y_ctx).all()
    dest = tmp_path / "scores"
    features = tmp_path / "cache"
    for overlap in (tmp_path, dst, dst / "cache", dest, dest / "cache"):
        with pytest.raises(ValueError, match="separate feature cache"):
            cv.score_validation("multimodal", dst, dest, references_only=True, n_boot=10,
                                arm="pilot", feature_cache=overlap)
    report = cv.score_validation("multimodal", dst, dest, references_only=True, n_boot=10,
                                 arm="pilot", feature_cache=features)
    assert len(list((features / "cohorts").glob("*.npz"))) == len(specs)
    assert set(report["all"]) == {"boosting_t", "ridge_t", "ridge_r", "arm_mean", "reference:zero"}
    assert list(report["all"])[:3] == ["boosting_t", "ridge_r", "reference:zero"]
    reader.freeze()
    bundle = load_truths(dst, specs, frozen_digest="x", verified_digest="x", reader=reader)
    for spec in specs:
        params = bundle.metadata[spec.dgp_key]["outcome_params"]
        assert params["noise"] in continuous.NOISE and params["variance"] in continuous.VARIANCE
        t = bundle.truths[spec.cohort_id]
        np.testing.assert_allclose(t.true_y1 - t.true_y0, t.true_ite)
    with pytest.raises(RuntimeError, match="unsealed"):
        relabel(src, tmp_path / "blocked", arm="test_iid")
    (oracle / "d00.json").write_bytes(b"{}")
    with pytest.raises(RuntimeError, match="Damaged"):
        relabel(src, dst, arm="pilot", n_simulated=500, resume=True)
    (src / "SEALED").touch()
    with pytest.raises(RuntimeError, match="unsealed"):
        relabel(src, tmp_path / "blocked", arm="pilot")
