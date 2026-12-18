import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from causal_programs import rmst
from oci.tabular_pfn.model import SparseTabularCausalPFN
from oci.tabular_pfn.outcomes import normalize_rmst_followup, rmst_working_time
from oci.tabular_pfn.prior import DGP_FAMILIES, PriorConfig, sample_tabular_study
from oci.tabular_pfn.presets import get_preset, cli_defaults
from tests.test_multi_outcome_and_hints import _small_multi_cfg


@pytest.mark.parametrize("pattern", rmst.PATTERNS)
def test_areas_and_event_draws_agree(pattern):
    rng = np.random.default_rng(74)
    p = rmst.draw_parameters(rng, horizon=365, pattern=pattern, held_out=True)
    # Independent integration of the survival function in physical days.
    def survival(s):
        if pattern == "weibull":
            return np.exp(-np.exp(-.4) * (s / p["scale_days"])**p["shape"])
        c = p["change_day"]
        a = min(s, c) * np.exp(-.4 * p["early"])
        b = max(0, s-c) * np.exp(-.4 * p["late"]) * p["drift"]
        return np.exp(-(a+b) / p["scale_days"])
    truth = quad(survival, 0, 365, points=[p["change_day"]])[0]
    mu = rmst.arm_mean(0., -.4, p)
    assert mu == pytest.approx(truth, abs=1e-5)
    times = rmst.event_times(0., -.4, p, rng.exponential(size=150000))
    assert np.minimum(times, 365).mean() == pytest.approx(mu, abs=1.5)
    areas = [rmst.arm_mean(0., -.4, dict(p, horizon_days=h)) for h in range(100, 801, 100)]
    assert np.all(np.diff(areas) >= 0.) and np.all(np.diff(areas, 2) <= 1e-7)


def test_observation_never_changes_oracle():
    base = sample_tabular_study(83, 300, num_features=35)
    rng = np.random.default_rng(7)
    p = rmst.draw_parameters(rng, horizon=365)
    outcomes = []
    for mode in rmst.CENSORING:
        out = rmst.simulate_study(base, np.random.default_rng(43), params=dict(p, censoring=mode))
        assert np.all(out["y"] <= 365)
        if outcomes:
            for key in ("true_y0", "true_y1", "true_ite"):
                np.testing.assert_array_equal(out[key], outcomes[0][key])
        outcomes.append(out)
    assert (outcomes[-1]["y"] < outcomes[0]["y"]).any()
    null = rmst.simulate_study(dict(base, true_y1=base["true_y0"]), rng)
    assert null["meta"]["is_null_hte"] and not null["true_ite"].any()


def test_followup_ties_and_units():
    u, d = rmst.observe([10, 20, 30, 35], [10, 13, 45, 37], 30)
    np.testing.assert_array_equal(u, [10, 13, 30, 30])
    np.testing.assert_array_equal(d, [1, 0, 1, 0])
    a = normalize_rmst_followup([10, 13, 30, 35], [1, 0, 1, 1], 30)
    b = normalize_rmst_followup([20, 26, 60, 70], [1, 0, 1, 1], 60)
    np.testing.assert_allclose(a, b)
    with pytest.raises(ValueError):
        normalize_rmst_followup([1], [0], None)
    # A censored subject at t=.25 has conditional expected time .75.
    y = rmst_working_time(torch.zeros(4), torch.tensor([.25, .25, .5, 1.]), torch.tensor([1, 0, 1, 0]))
    torch.testing.assert_close(y, torch.tensor([.25, .75, .5, 1.]))


def test_multi_outcome_presets_match_initialization_and_benchmark_paths():
    from oci.longitudinal.multimodal_pfn_presets import get_preset as get_mm_preset

    tabular = get_preset("SparseTabularCausalPFN")
    multimodal = get_mm_preset("MultimodalTabularPFN")
    prior = tabular["prior"]
    assert prior["continuous_outcome_prob"] == prior["survival_outcome_prob"] == 0.25
    assert prior["survival_estimand"] == "rmst"
    assert tabular["model"]["enable_multi_outcome"] and tabular["model"]["enable_rmst"]
    assert multimodal["train"]["tabular_init_dir"] == f"artifacts/{tabular['name']}"
    for source, presets in (("tabular", [tabular]), ("multimodal", [tabular, multimodal])):
        path = Path(__file__).resolve().parents[1] / "benchmarks" / f"rmst_{source}_methods.json"
        cfg = json.loads(path.read_text())
        assert cfg["primary_comparator"] == "cox_rmst_t"
        methods = cfg["methods"]
        actual = {m["name"]: m["kwargs"]["run_dir"] for m in methods if m.get("role") != "baseline"}
        assert actual == {preset["name"]: f"artifacts/{preset['name']}" for preset in presets}


def test_rmst_preset_forward_backward_and_checkpoint_guard():
    preset = get_preset("SparseTabularCausalPFN")
    assert cli_defaults(preset, command="train")["survival_estimand"] == "rmst"
    prior = PriorConfig(survival_outcome_prob=1., survival_estimand="rmst")
    st = sample_tabular_study(12, 122, num_features=24, prior=prior)
    assert st["meta"]["outcome_type"] == "rmst" and np.max(st["time"]) <= 1
    tc = lambda key: torch.from_numpy(st[key][:100])
    tq = lambda key: torch.from_numpy(st[key][100:])
    args = (tc("X"), tc("t"), tc("y"), tq("X"))
    kw = dict(outcome_type="rmst", event_ctx=tc("event"), M_ctx=tc("M"), M_q=tq("M"))
    with pytest.raises(ValueError, match="RMST checkpoint"):
        SparseTabularCausalPFN(_small_multi_cfg())(*args, **kw)
    model = SparseTabularCausalPFN(_small_multi_cfg(enable_rmst=True))
    logits, prop, scale, mem = model(*args, **kw)
    means = model.risks(logits, scale)
    assert (means >= 0).all() and (means <= 1).all()
    assert mem.last_ard_tau is not None and torch.isfinite(mem.last_ard_tau).all()
    assert mem.rmst_support is not None and mem.rmst_support.shape == (4,)
    target = torch.stack((tq("true_y0"), tq("true_y1")), dim=1)
    loss, _ = model.loss_components(
        logits, prop, scale, target, tq("true_propensity"), ard_tau=mem.last_ard_tau
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert model.survival_token_proj.weight.grad.abs().sum() > 0
    assert model.rmst_token_proj.weight.grad.abs().sum() > 0
    assert model.rmst_cal_proj.weight.grad.abs().sum() > 0


def test_tabular_export_and_prediction_in_days(tmp_path, monkeypatch):
    import causal_programs as cp
    from causal_programs.rmst import DEFAULT_DESIGN, designs
    from oci.evaluation.rmst import RMSTReference
    from oci.rounds.tabular import load_tabular_truths, TabularCohortReader, TabularPFNRawMethod
    from oci.evaluation.rmst_validation import generate_validation
    from oci.rounds import config, heldout, state
    from oci.tabular_pfn.training import save_tabular_checkpoint

    repo = Path(__file__).resolve().parents[1]
    grammar = cp.Grammar.from_json(repo / "causal_programs/examples/multi_outcome_grammar.json")
    rng = np.random.default_rng(154)
    for _ in range(100):
        prog = cp.sample_program(grammar, rng)
        if prog["cell"] == "primary" and cp.schema.link_outcome_type(prog["link"]) == "binary":
            break
    records = [dict(spec=prog, spec_sha256=cp.program_sha256(prog), p=len(prog["columns"]),
                    tag="binary_source", dl_bucket="simple", p_bucket="small", plugins=[])]
    grid = designs(json.loads(DEFAULT_DESIGN.read_text()))
    assert len(grid) == len({tuple(d.values()) for d in grid}) == 75
    assert {d["horizon"] for d in grid[:3]} == set(rmst.HORIZONS)
    records[0]["kind"] = "tabular"
    monkeypatch.setattr(heldout, "_closed", lambda env, r: r == 1)
    monkeypatch.setattr(state, "spec_records", lambda env, r, stage: records if stage == "val" else [])
    monkeypatch.setattr(state, "plugin_dirs_for", lambda *args: [])
    settings = dict(context_pool=180, query_rows=32, min_arm_rows=4, n_ctx_grid=[160])
    monkeypatch.setattr(config, "load_program", lambda p: (dict(draws_per_spec=3, tabular=settings), "hash"))
    tmp_path = tmp_path / "generated"
    inp, oracle = tmp_path / "tabular", tmp_path / "tabular_oracle"
    generate_validation(tmp_path, env=config.RoundsEnv())
    reader = TabularCohortReader(inp)
    specs = reader.cohorts()
    assert len(specs) == 3
    model = SparseTabularCausalPFN(_small_multi_cfg(enable_rmst=True))
    save_tabular_checkpoint(tmp_path / "checkpoint.pt", model, None, 1, {}, PriorConfig(survival_outcome_prob=.25, survival_estimand="rmst"))
    method = TabularPFNRawMethod("pfn", str(tmp_path), device="cpu", deterministic=False)
    for spec in specs:
        inputs = reader.inputs(spec)
        assert spec.horizon_days in rmst.HORIZONS
        assert inputs.event_ctx is not None and inputs.y_ctx.max() <= spec.horizon_days
        for comp in (method, RMSTReference("km"), RMSTReference("exp", adjusted=True), RMSTReference("cox", model="cox")):
            pred, = comp.predict(inputs)
            assert np.isfinite(pred.cate).all() and pred.ate is None
            assert 1 < pred.mu0.mean() <= spec.horizon_days
    from oci.evaluation.rmst_validation import score_validation

    report = score_validation("tabular", tmp_path, tmp_path / "scores", references_only=True, n_boot=20)
    assert report and all(set(r) == {"cox_rmst_t", "exponential_t", "unadjusted_km", "reference:zero"} for r in report.values())
    frozen_meta = json.loads((tmp_path / "scores/frozen.json").read_text())
    assert frozen_meta["eval_code_sha256"] and frozen_meta["method_code_sha256"] and frozen_meta["design_sha256"]
    row = json.loads((tmp_path / "scores/cohorts.jsonl").read_text().splitlines()[0])
    assert row["censoring"] in rmst.CENSORING and row["event_pattern"] in rmst.PATTERNS
    assert row["at_risk_0"] >= 0 and row["at_risk_1"] >= 0
    reader.freeze()
    oracle = load_tabular_truths(oracle, specs, frozen_digest="x", verified_digest="x", reader=reader)
    for spec in specs:
        t = oracle.truths[spec.cohort_id]
        assert t.outcome_type == "rmst" and t.outcome_scale == spec.horizon_days
        np.testing.assert_allclose(t.true_y1 - t.true_y0, t.true_ite)


def test_writer_free_relabel(tmp_path, monkeypatch):
    from heldout_bench import registry
    from heldout_bench.export import arm_paths, finalize_arm
    from heldout_bench.rmst import relabel
    from oci.evaluation.heldout_data import HeldoutInputReader, load_truths
    from oci.evaluation.rmst import RMSTReference
    from tests.test_heldout_bench_e2e import _generate

    monkeypatch.setitem(registry.ARMS, "pilot", registry.ArmConfig(
        "pilot", ("cll",), 1, 40, query_size=10, pool_size=24, context_sizes=(12, 24)))
    src, dst = tmp_path / "source", tmp_path / "dest"
    paths = arm_paths("pilot", src)
    _generate("pilot", "longitudinal", paths, registry.entropy_for("pilot"), paths.request_cache)
    finalize_arm(paths)
    source_bytes = (paths.input_dir / "manifest.json").read_bytes()
    result = relabel(src, dst, arm="pilot", n_simulated=500)
    assert result["cohorts"] and source_bytes == (paths.input_dir / "manifest.json").read_bytes()
    assert not (dst / "cache").exists()
    with pytest.raises(RuntimeError, match="unsealed"):
        relabel(src, tmp_path / "forbidden", arm="test_iid")
    (src / "SEALED").touch()
    with pytest.raises(RuntimeError, match="unsealed"):
        relabel(src, tmp_path / "forbidden", arm="pilot")
    reader = HeldoutInputReader(dst, ["pilot"])
    specs = reader.cohorts()
    source = json.loads((paths.corpus_input("longitudinal", "cll_01") / "context.json").read_bytes())
    question = reader.question("pilot", "longitudinal", "cll_01")
    assert "horizon" in question["outcome"] and "within" in source["outcome"]
    assert {**question, "outcome": source["outcome"]} == source
    for spec in specs:
        inputs = reader.inputs(spec)
        assert inputs.outcome_type == "rmst" and spec.horizon_days in rmst.HORIZONS
        assert f"day {spec.horizon_days:g}" in inputs.question["outcome"]
        assert inputs.y_ctx.max() <= spec.horizon_days
        assert inputs.event_ctx is not None and inputs.role_hint_spec is None
        pred, = RMSTReference("km").predict(inputs)
        assert np.isfinite(pred.cate).all()
    from oci.evaluation.rmst_validation import score_validation

    report = score_validation("multimodal", dst, tmp_path / "scores", references_only=True, n_boot=20, arm="pilot")
    assert report and all(set(r) == {"cox_rmst_t", "exponential_t", "unadjusted_km", "reference:zero"} for r in report.values())
    row = json.loads((tmp_path / "scores/cohorts.jsonl").read_text().splitlines()[0])
    assert row["censoring"] in rmst.CENSORING and row["event_pattern"] in rmst.PATTERNS
    assert row["at_risk_0"] >= 0 and row["at_risk_1"] >= 0
    reader.freeze()
    bundle = load_truths(dst, specs, frozen_digest="rmst", verified_digest="rmst", reader=reader)
    for spec in specs:
        t = bundle.truths[spec.cohort_id]
        assert t.outcome_scale == spec.horizon_days
        np.testing.assert_allclose(t.true_y1 - t.true_y0, t.true_ite)


def test_tabular_cli_horizon_and_model_guard(tmp_path):
    from dataclasses import asdict
    from oci.tabular_pfn.training import load_tabular_run
    from oci.evaluation.sealed_fm_methods import load_tabular_pfn

    import pyarrow as pa
    import pyarrow.parquet as pq
    from oci.tabular_pfn.cli import predict_tabular

    rng = np.random.default_rng(345)
    ctx = tmp_path / "context.parquet"
    query = tmp_path / "queries.parquet"
    data = {f"x{j}": rng.normal(size=96) for j in range(16)}
    pq.write_table(pa.table(dict(data, treatment_indicator=np.arange(96) % 2,
                                 event_time=rng.uniform(2., 550., 96),
                                 event_indicator=rng.binomial(1, .65, 96))), ctx)
    pq.write_table(pa.table({col: val[:7] for col, val in data.items()}), query)
    model = SparseTabularCausalPFN(_small_multi_cfg(enable_rmst=True))
    path = tmp_path / "pred.parquet"
    saved = {
        "model": asdict(model.cfg),
        "weights": model.state_dict(),
        "prior": {"survival_outcome_prob": 0.25, "survival_estimand": "rmst"},
    }
    torch.save(saved, tmp_path / "checkpoint.pt")
    model, _ = load_tabular_run(tmp_path)
    evaluation_head, _, _ = load_tabular_pfn(tmp_path, "final", "cpu")
    for restored in (model, evaluation_head):
        for alias in ("survival", "time_to_event", "time-to-event", "tte", "cox"):
            with pytest.raises(ValueError, match="--outcome-type rmst.*--horizon-days"):
                predict_tabular(restored, ctx, query, path, outcome_type=alias)
            assert not path.exists()
    with pytest.raises(ValueError, match="horizon"):
        predict_tabular(model, ctx, query, path, outcome_type="rmst")
    predict_tabular(model, ctx, query, path, outcome_type="rmst", horizon_days=365.)
    frame = pq.read_table(path).to_pandas()
    assert (frame.horizon_days == 365).all()
    assert (frame[["rmst_control_sd_days", "rmst_treated_sd_days"]] > 0.).all().all()
    assert frame.rmst_control_days.between(1., 365).all()
    np.testing.assert_allclose(frame.rmst_difference_days, frame.rmst_treated_days - frame.rmst_control_days)


def test_checkpoint_uses_recorded_estimand_even_with_both_embeddings(tmp_path):
    from dataclasses import asdict
    from oci.tabular_pfn.training import load_tabular_run

    model = SparseTabularCausalPFN(_small_multi_cfg(enable_rmst=True))
    saved = {"model": asdict(model.cfg), "weights": model.state_dict()}
    # Legacy weight files do not identify a trained estimand.
    torch.save(saved, tmp_path / "checkpoint.pt")
    legacy, _ = load_tabular_run(tmp_path)
    legacy.check_outcome_type("survival")
    legacy.check_outcome_type("rmst")
    saved["prior"] = {"survival_outcome_prob": 0.25, "survival_estimand": "log_hr"}
    torch.save(saved, tmp_path / "best_checkpoint.pt")
    loaded, _ = load_tabular_run(tmp_path, prefer_best=True)
    for name in ("binary", "continuous", "survival"):
        loaded.check_outcome_type(name)
    with pytest.raises(ValueError, match="trained for log hazard ratios"):
        loaded.check_outcome_type("rmst")


def test_multimodal_checkpoint_rejects_untrained_log_hr_on_both_paths(tmp_path, monkeypatch):
    from oci.longitudinal import multimodal_pfn as mm
    from oci.longitudinal import multimodal_predict as predict
    from tests.test_multi_outcome_and_hints import _make_mm_checkpoint

    run, model, _ = _make_mm_checkpoint(tmp_path, rmst=True)
    prior = PriorConfig(survival_outcome_prob=0.25, survival_estimand="rmst")
    mm.save_multimodal_pfn_checkpoint(run / "checkpoint.pt", model, None, None, 5, {}, prior)
    restored, _ = mm.load_multimodal_pfn_run(run)
    x, z = torch.randn(20, 4), torch.randn(20, 4)
    arm, time = torch.arange(20) % 2, torch.ones(20)
    args = {"outcome_type": "tte", "event_ctx": torch.ones_like(time)}
    with pytest.raises(ValueError, match="trained for RMST"):
        restored.tabular_head.condition(x, arm, time, **args)
    with pytest.raises(ValueError, match="trained for RMST"):
        restored._condition_and_query_hybrid(x, z, arm, time, x[:2], z[:2], **args)
    restored.tabular_head.check_outcome_type("rmst")
    monkeypatch.setattr(predict, "_read_inputs", lambda *a, **kw: pytest.fail("premature Parquet read"))
    monkeypatch.setattr(mm, "_load_frozen_backbone", lambda *a: pytest.fail("premature backbone load"))
    with pytest.raises(ValueError, match="trained for RMST"):
        predict.predict_multimodal(
            run, "context", "queries", tmp_path / "out", device="cpu", outcome_type="tte",
        )


def test_stream_b_notes_only_excludes_hidden_events_from_censoring():
    from oci.longitudinal.multimodal_pfn import (
        _record_censor_score,
        _stream_b_visibility,
    )

    rows = [{"notes": [{}], "labs": [{}] * i} for i in range(6)]
    for prob in (0., .4, 1.):
        notes_only, feeds = _stream_b_visibility("multimodal", {}, prob, 17, 10, 4)
        assert notes_only == (np.random.default_rng([17, 10, 4, 104729]).random() < prob)
        score = _record_censor_score(rows, 4, feeds)
        if notes_only:
            np.testing.assert_array_equal(score, np.zeros(len(rows)))
        else:
            assert score[:4].std() == pytest.approx(1)
    prov = {"notes_only": False, "active_modalities": ["labs"]}
    assert _stream_b_visibility("multimodal_presence", prov, 1., 17, 10, 4) == (False, ["labs"])


def test_rmst_conditional_working_time_with_correct_ph_score_and_no_events():
    from oci.tabular_pfn.outcomes import rmst_conditional_working_time, rmst_support_summary

    rng = np.random.default_rng(2026)
    n = 50000
    x = rng.normal(size=n)
    # Strong confounding + covariate-dependent censoring on a null-HTE RMST study
    e = 1.0 / (1.0 + np.exp(-1.1 * x))
    t = (rng.random(n) < e).astype(np.float64)
    # Fix the event and censoring distributions independently of the sampled patients.
    params = rmst.draw_parameters(np.random.default_rng(901), horizon=365., pattern="weibull",
                                  censoring="covariate", held_out=True)
    params.update(scale_days=365., censor_scale_days=365., shape=1.2, censor_arm=.6)
    eta = 1.1 * x
    true_m0 = rmst.arm_mean(eta, 0.0, params) / 365.0
    u_days, d = rmst.sample_followup(eta, np.zeros(n), t, params, rng, censor_score=x)
    u = u_days / 365.0

    y_km = rmst_working_time(torch.from_numpy(t), torch.from_numpy(u), torch.from_numpy(d)).numpy()
    y_cond = rmst_conditional_working_time(
        torch.from_numpy(t), torch.from_numpy(u), torch.from_numpy(d), torch.from_numpy(eta)
    ).numpy()
    # The supplied true PH score is an ideal case. Here arm-marginal KM is biased.
    assert np.all(y_cond >= u - 1e-5) and np.all(y_cond <= 1.0 + 1e-5)
    bias_cond = max(abs(float(np.mean(y_cond[t == a] - true_m0[t == a]))) for a in (0, 1))
    bias_km = max(abs(float(np.mean(y_km[t == a] - true_m0[t == a]))) for a in (0, 1))
    assert bias_cond < 0.015 and bias_cond < 0.5 * bias_km
    # Even within early-censored rows, conditional imputation tracks risk far better than KM.
    cens = (d == 0) & (u < 1.0 - 1e-6)
    assert np.mean((y_cond[cens] - true_m0[cens]) ** 2) < 0.7 * np.mean((y_km[cens] - true_m0[cens]) ** 2)
    # Pooled KM option is treatment-agnostic
    y_pool = rmst_working_time(
        torch.from_numpy(t), torch.from_numpy(u), torch.from_numpy(d), pooled=True
    ).numpy()
    y_pool_swapped = rmst_working_time(
        torch.from_numpy(1.0 - t), torch.from_numpy(u), torch.from_numpy(d), pooled=True
    ).numpy()
    np.testing.assert_allclose(y_pool, y_pool_swapped)
    # Zero-event safety & support summary
    y_zero = rmst_conditional_working_time(
        torch.tensor([0.0, 0.0, 1.0, 1.0]),
        torch.tensor([0.2, 0.8, 0.3, 1.0]),
        torch.zeros(4),
        torch.tensor([-0.5, 0.5, -0.5, 0.5]),
    )
    assert torch.isfinite(y_zero).all() and (y_zero <= 1.0 + 1e-6).all()
    supp = rmst_support_summary(torch.from_numpy(t), torch.from_numpy(u), torch.from_numpy(d))
    assert supp.shape == (4,) and torch.isfinite(supp).all() and (supp >= 0).all() and (supp <= 1).all()


def test_misspecified_shared_risk_score_can_bias_subgroup_working_times():
    from oci.tabular_pfn.outcomes import rmst_conditional_working_time

    rng = np.random.default_rng(2026)
    n = 100_000
    x = rng.choice([-1., 1.], n)
    t = (rng.random(n) < .5).astype(float)
    p = rmst.draw_parameters(np.random.default_rng(901), horizon=365., pattern="delayed",
                             censoring="covariate", held_out=True)
    p.update(scale_days=365., censor_scale_days=200., change_day=90., drift=1., censor_arm=.6)
    eta, effect = np.zeros(n), 1.5 * x
    u, d = rmst.sample_followup(eta, effect, t, p, rng, censor_score=x)
    y = 365 * rmst_conditional_working_time(*map(torch.from_numpy, (t, u / 365., d, eta))).numpy()
    truth_treated = rmst.arm_mean(eta, effect, p)
    subgroup = (t == 1) & (x == 1.)
    assert np.mean(u[subgroup] >= 365.) < .01
    # A common score that is correct for controls misses the delayed interaction.
    assert np.mean((y - truth_treated)[subgroup]) > 60.


def test_rmst_roles_recomputation_null_preservation_and_survival_conversion():
    rng = np.random.default_rng(101)
    # The source flag describes a constant link-scale effect. Explicit zero draws stay zero.
    base_null = sample_tabular_study(5, 200, num_features=20, prior=PriorConfig(null_hte_prob=1.0))
    assert base_null["meta"]["is_null_hte"] is True
    p = rmst.draw_parameters(rng, pattern="exponential", horizon=365)
    out_null = rmst.simulate_study(base_null, rng, normalized=True, params=dict(p, homogeneous_log_hr=0.))
    assert out_null["meta"]["is_null_hte"] is True
    np.testing.assert_array_equal(out_null["true_ite"], 0.0)
    assert not np.isin(out_null["roles"], [4, 5]).any()

    # A common hazard ratio allows different numbers of days gained.
    assert out_null["meta"]["rmst"]["effect_structure"] == "zero"
    out_hr = rmst.simulate_study(base_null, rng, params=dict(p, homogeneous_log_hr=-.5))
    assert out_hr["meta"]["rmst"]["effect_structure"] == "homogeneous"
    assert out_hr["meta"]["is_null_hte"] is False
    assert out_hr["meta"]["ite_sd_days"] == pytest.approx(out_hr["true_ite"].std())
    assert out_hr["true_ite"].min() > 0
    assert out_hr["true_ite"].std() > .1
    np.testing.assert_array_equal(out_hr["roles"], base_null["roles"])
    # A change in the absolute benefit does not activate a structural modifier.
    base_nonnull = sample_tabular_study(6, 200, num_features=20, prior=PriorConfig(null_hte_prob=0.0))
    assert base_nonnull["meta"]["is_null_hte"] is False
    out_nn = rmst.simulate_study(base_nonnull, rng, normalized=True)
    assert out_nn["meta"]["is_null_hte"] is False
    np.testing.assert_array_equal(out_nn["roles"], base_nonnull["roles"])

    # Native survival (Cox) study converts cleanly to RMST
    base_surv = sample_tabular_study(
        7, 200, num_features=20, prior=PriorConfig(survival_outcome_prob=1.0, survival_estimand="log_hr")
    )
    assert base_surv["meta"]["outcome_type"] == "survival"
    out_from_surv = rmst.simulate_study(base_surv, rng, normalized=True)
    assert out_from_surv["meta"]["outcome_type"] == "rmst"
    assert np.isfinite(out_from_surv["true_ite"]).all() and (out_from_surv["y"] <= 1.0).all()


def test_rmst_comparators_consistent_on_exponential_and_non_ph():
    from oci.evaluation.rmst import RMSTReference
    from oci.rounds.tabular import TabularCohortSpec, TabularInputs

    rng = np.random.default_rng(77)
    n_ctx, n_q, p = 3000, 300, 6
    h = 365.0
    X = rng.normal(size=(n_ctx + n_q, p))
    e = 1.0 / (1.0 + np.exp(-0.7 * X[:, 0] + 0.5 * X[:, 1]))
    t = (rng.random(n_ctx + n_q) < e).astype(np.float64)
    eta = 0.8 * X[:, 0] - 0.6 * X[:, 1] + 0.4 * X[:, 2]
    tau = -0.35 - 0.55 * X[:, 3]

    spec = TabularCohortSpec(
        split="val", spec_sha256="a" * 64, draw="d00", n_ctx=n_ctx, start=0, stop=n_ctx,
        p=p, file="f.npz", query_ids=tuple(f"q{i}" for i in range(n_q)),
        outcome_type="rmst", horizon_days=h,
    )
    # 1. Exponential + covariate-dependent censoring: both exponential_t and cox_rmst_t are accurate
    p_exp = rmst.draw_parameters(rng, horizon=h, pattern="exponential", censoring="covariate", held_out=True)
    m0 = rmst.arm_mean(eta, 0.0, p_exp)
    m1 = rmst.arm_mean(eta, tau, p_exp)
    u, d = rmst.sample_followup(eta, tau, t, p_exp, rng, censor_score=eta)
    inputs_exp = TabularInputs(spec, X[:n_ctx], t[:n_ctx], u[:n_ctx], X[n_ctx:], "rmst", d[:n_ctx])
    true_ite_q = (m1 - m0)[n_ctx:]
    pred_km, = RMSTReference("km", model="km").predict(inputs_exp)
    pred_exp, = RMSTReference("exp", model="exponential").predict(inputs_exp)
    pred_cox, = RMSTReference("cox", model="cox").predict(inputs_exp)
    rmse_km = float(np.sqrt(np.mean((pred_km.cate - true_ite_q) ** 2)))
    rmse_exp = float(np.sqrt(np.mean((pred_exp.cate - true_ite_q) ** 2)))
    rmse_cox = float(np.sqrt(np.mean((pred_cox.cate - true_ite_q) ** 2)))
    assert rmse_exp < 0.45 * rmse_km
    assert rmse_cox < 0.45 * rmse_km

    # 2. Non-PH crossing/delayed pattern + covariate censoring: cox_rmst_t beats unadjusted_km cleanly
    p_cross = rmst.draw_parameters(rng, horizon=h, pattern="crossing", censoring="covariate", held_out=True)
    m0_c = rmst.arm_mean(eta, 0.0, p_cross)
    m1_c = rmst.arm_mean(eta, tau, p_cross)
    u_c, d_c = rmst.sample_followup(eta, tau, t, p_cross, rng, censor_score=eta)
    inputs_c = TabularInputs(spec, X[:n_ctx], t[:n_ctx], u_c[:n_ctx], X[n_ctx:], "rmst", d_c[:n_ctx])
    true_ite_c = (m1_c - m0_c)[n_ctx:]
    pred_km_c, = RMSTReference("km", model="km").predict(inputs_c)
    pred_cox_c, = RMSTReference("cox", model="cox").predict(inputs_c)
    assert float(np.sqrt(np.mean((pred_cox_c.cate - true_ite_c) ** 2))) < 0.65 * float(
        np.sqrt(np.mean((pred_km_c.cate - true_ite_c) ** 2))
    )


def test_non_dyadic_horizon_float64_and_generator_rotation(tmp_path):
    from causal_programs.rmst import DEFAULT_DESIGN, designs
    from oci.evaluation.rmst import RMSTReference
    from oci.rounds.tabular import TabularCohortReader, generate_tabular

    # Non-dyadic horizon 180.1 must survive float64 export, reader, and normalize_rmst_followup
    u_norm, d_norm = normalize_rmst_followup([1e-12, 180.1], [1, 0], 180.1)
    assert u_norm[0] > 0.0 and u_norm[1] == pytest.approx(1.0)
    # Factorial rotation across derived multimodal generators
    cfg = json.loads(DEFAULT_DESIGN.read_text())
    g0 = designs(cfg, index=0, generator_code=0)
    g1 = designs(cfg, index=0, generator_code=1)
    assert len(g0) == len(g1) == 75
    assert g0 != g1

    # Non-dyadic horizon through generate_tabular + TabularCohortReader + RMSTReference
    import causal_programs as cp
    repo = Path(__file__).resolve().parents[1]
    grammar = cp.Grammar.from_json(repo / "causal_programs/examples/multi_outcome_grammar.json")
    rng = np.random.default_rng(154)
    for _ in range(100):
        prog = cp.sample_program(grammar, rng)
        if prog["cell"] == "primary" and cp.schema.link_outcome_type(prog["link"]) == "binary":
            break
    rec = [dict(spec=prog, spec_sha256=cp.program_sha256(prog), p=len(prog["columns"]),
                tag="bin", dl_bucket="simple", p_bucket="small", plugins=[])]
    generate_tabular(
        rec,
        input_dir=tmp_path / "tab",
        oracle_dir=tmp_path / "oracle",
        entropy="non-dyadic-test",
        round_number=1,
        split="val",
        draws=1,
        settings=dict(context_pool=120, query_rows=16, min_arm_rows=4, n_ctx_grid=[100]),
        sealed=False,
        rmst_designs=[dict(horizon=180.1, pattern="weibull", censoring="complete")],
    )
    reader = TabularCohortReader(tmp_path / "tab")
    spec, = reader.cohorts()
    assert spec.horizon_days == pytest.approx(180.1)
    inputs = reader.inputs(spec)
    assert inputs.y_ctx.max() <= 180.1
    pred, = RMSTReference("cox", model="cox").predict(inputs)
    assert np.isfinite(pred.cate).all()


def test_warm_start_upgrades_3row_outcome_embed_to_4row():
    from oci.longitudinal.multimodal_pfn import _load_init_state
    from oci.tabular_pfn.model import ZERO_INIT_TABULAR_PREFIXES
    from oci.tabular_pfn.training import load_warm_start_weights

    src = SparseTabularCausalPFN(_small_multi_cfg(enable_rmst=False))
    with torch.no_grad():
        src.outcome_type_embed.weight.copy_(torch.arange(src.outcome_type_embed.weight.numel()).reshape_as(
            src.outcome_type_embed.weight).float() * 0.01)
        src.col_outcome_type_embed.weight.copy_(torch.arange(src.col_outcome_type_embed.weight.numel()).reshape_as(
            src.col_outcome_type_embed.weight).float() * 0.02)
    dst1 = SparseTabularCausalPFN(_small_multi_cfg(enable_rmst=True))
    load_warm_start_weights(dst1, src.state_dict())
    torch.testing.assert_close(dst1.outcome_type_embed.weight[:3], src.outcome_type_embed.weight)
    assert float(dst1.outcome_type_embed.weight[3].detach().abs().max()) == 0.0
    torch.testing.assert_close(dst1.col_outcome_type_embed.weight[:3], src.col_outcome_type_embed.weight)
    assert float(dst1.col_outcome_type_embed.weight[3].detach().abs().max()) == 0.0

    dst2 = SparseTabularCausalPFN(_small_multi_cfg(enable_rmst=True))
    _load_init_state(dst2, src.state_dict(), "tabular head", "test", allow_missing_prefixes=ZERO_INIT_TABULAR_PREFIXES)
    torch.testing.assert_close(dst2.outcome_type_embed.weight[:3], src.outcome_type_embed.weight)
    assert float(dst2.outcome_type_embed.weight[3].detach().abs().max()) == 0.0


def test_equity_stratum_null_draw_scales_with_rmst_horizon():
    from oci.evaluation.cate_metrics import CohortPrediction, CohortTruth
    from oci.evaluation.heldout_data import CohortSpec, OracleBundle
    from oci.evaluation.sealed import score_frozen

    spec = CohortSpec("validation", "longitudinal", "c0", "d0", 20, tuple(f"c{i}" for i in range(20)),
                      tuple(f"q{i}" for i in range(10)), outcome_type="rmst", horizon_days=365.0)
    # Noise-level floating point jitter (~1e-4 days) on a 365-day horizon is <= NULL_TOL * 365
    true_ite = np.array([0.0, 1e-4, 0.0, 1e-4, 0.0, 1e-4, 0.0, 1e-4, 0.0, 1e-4])
    truth = CohortTruth(cohort_id=spec.cohort_id, true_ite=true_ite, outcome_type="rmst", outcome_scale=365.0)
    pred = CohortPrediction(cohort_id=spec.cohort_id, method="m", cate=np.linspace(0.0, 2.0, 10))
    bundle = OracleBundle(
        truths={spec.cohort_id: truth},
        identified={},
        overlap={},
        metadata={spec.dgp_key: {"cell": "primary"}},
        hashes={},
        equity_strata={"equity_ses_low": {spec.cohort_id: np.array([True] * 5 + [False] * 5)}},
    )

    class _FrozenStub:
        predictions = [pred]

    rows = score_frozen(_FrozenStub(), [spec], bundle)
    eq_rows = [r for r in rows if r["estimand"] == "equity_ses_low" and r["method"] == "m"]
    assert len(eq_rows) == 1 and eq_rows[0]["null_draw"] is True and eq_rows[0]["false_het_sd"] is not None


@pytest.mark.parametrize("log_hr", [0., -.5])
def test_rmst_controlled_effect_recovers_overlapping_baseline_roles(log_hr):
    import causal_programs as cp
    from tests.test_causal_programs import col, program

    cols = [{"name": name, "role": role, "type": "continuous_gaussian"}
            for name, role in zip(("a", "b", "c", "d"), ("dual", "dual", "modifier", "dual"))]
    def add(*keys):
        return {"op": "wsum", "terms": [{"w": 1., "e": col(k)} for k in keys]}

    spec = program(cols, add("b", "d"), add("a", "b"), add("a", "b", "c", "d"), hte_ratio=1.)
    source = cp.simulate(spec, 300, 42)
    rng = np.random.default_rng(101)
    params = rmst.draw_parameters(rng, pattern="exponential", horizon=365)
    got = rmst.simulate_study(source, rng, params=dict(params, controlled_log_hr=log_hr))
    assert dict(zip(got["meta"]["column_names"], got["roles"])) == dict(a=2, b=3, c=0, d=1)
    assert got["meta"]["n_mod"] == got["meta"]["n_dual"] == 0
    assert got["meta"]["is_null_hte"] == (log_hr == 0.)


@pytest.mark.parametrize("kind", ["binary", "continuous", "rmst"])
def test_randomized_training_roles_have_no_assignment_predictors(kind):
    opts = dict(rct_prob=1., null_hte_prob=0., continuous_outcome_prob=float(kind == "continuous"),
                survival_outcome_prob=float(kind == "rmst"), survival_estimand="rmst")
    source = sample_tabular_study(19, 500, num_features=50, family="sparse_oci", prior=PriorConfig(**opts))
    assert np.ptp(source["true_propensity"]) == 0
    assert not np.isin(source["roles"], [1, 3, 5]).any()
    assert 4 in source["roles"]


def test_secondary_treatment_coefficient_ignores_rd_clipping():
    import causal_programs as cp
    from tests.test_causal_programs import basic_program
    from oci.tabular_pfn.prior import convert_study_outcome

    prog = basic_program(link="rd", regime="harm", effect_size=.5, hte_ratio=1., outcome_strength=3.)
    study = cp.simulate(prog, 500, 4, include_conversion_effect=True)
    j = study["meta"]["column_names"].index("mut")
    same_mod = study["X"][:, j] == 1.
    assert np.ptp(study["true_ite"][same_mod]) > .05
    assert np.ptp(study["_conversion_effect"][same_mod]) == 0.
    cont = convert_study_outcome(study, "continuous", np.random.default_rng(5))
    assert np.ptp(cont["true_ite"][same_mod]) < 1e-5
    np.testing.assert_array_equal(study["roles"], cont["roles"])


def test_censor_score_standardizes_clinical_scales_and_supports_independent_reference():
    from oci.longitudinal.multimodal_pfn import _record_censor_score

    rng = np.random.default_rng(2026)
    x = rng.normal([65., 250.], [10., 40.], size=(5000, 2))
    scores = rmst.observed_censor_score(x)
    assert abs(scores.mean()) < .03 and scores.std() > .3
    ref = x[:2000]
    one = rmst.observed_censor_score(x[2000:2001], reference=ref)
    np.testing.assert_array_equal(one, rmst.observed_censor_score(x[2000:], reference=ref)[:1])
    rows = [dict(notes=[], labs=[{}] * n) for n in (1, 8, 20, 50)]
    assert _record_censor_score(rows).std() > .3
    assert _record_censor_score([{}])[0] == 0.


def test_utilization_censoring_uses_one_scale_and_context_only():
    from oci.longitudinal.multimodal_pfn import _record_censor_score

    rows = [dict(notes=[{}] * i, pros=[{}] * (5 - i), labs=[{}] * (500 * (i == 0)))
            for i in range(5)]
    for modalities, sign in ((["notes"], 1), (["notes", "labs"], 1), (["pros"], -1)):
        values = _record_censor_score(rows, 4, modalities)
        np.testing.assert_allclose(values[:4].mean(), 0, atol=1e-12)
        np.testing.assert_allclose(values[:4].std(), 1)
        assert (sign * np.diff(values) > 0).all()
        assert np.tanh(values[:4]).std() > .5
        # Appending an extreme query cannot change the scale or selected modality.
        extra = [dict(notes=[{}] * 10000, pros=[])]
        np.testing.assert_array_equal(values, _record_censor_score(rows + extra, 4, modalities)[:-1])

    constant = [dict(r, notes=[]) for r in rows]
    np.testing.assert_array_equal(_record_censor_score(constant, 4, ["notes"]), np.zeros(5))
    np.testing.assert_array_equal(_record_censor_score(constant, 4, ["notes", "pros"]),
                                  _record_censor_score(rows, 4, ["pros"]))


def test_rmst_full_support_transform_and_legacy_grid():
    from oci.longitudinal.model import ArmScale

    t = torch.arange(4000) % 2
    y = t.float()
    scale = ArmScale.from_context(t, y, outcome_type="rmst", rmst_full_support=True)
    legacy = ArmScale.from_context(t, y, outcome_type="rmst")
    assert get_preset("SparseTabularCausalPFN")["model"]["rmst_full_support"]
    torch.testing.assert_close(scale.rate, legacy.rate)
    grid = torch.linspace(-6., 6., 61)
    values = scale.bin_values(grid)
    assert torch.all(values[:, 0] < .001) and torch.all(values[:, -1] > .999)
    assert torch.all(values.diff(dim=1) > 0.)
    assert legacy.bin_values(grid)[1, 0] > .70
    central = grid.abs() <= 4.
    torch.testing.assert_close(values[:, central], legacy.bin_values(grid)[..., central])
    targets = torch.tensor([[.001, .001], [.15, .85], [.999, .999]])
    offsets = scale.to_grid_offsets(targets)
    assert torch.all(offsets.abs() < 6.)
    for j in range(2):
        torch.testing.assert_close(scale.bin_values(offsets[:, j])[j], targets[:, j])


def test_censoring_requires_a_recorded_score_and_ignores_missing_values():
    rng = np.random.default_rng(8)
    p = rmst.draw_parameters(rng, censoring="covariate")
    with pytest.raises(ValueError, match="observed score"):
        rmst.sample_followup(np.ones(2), np.zeros(2), np.ones(2), p, rng)
    x = np.array([[1., 2., 3.], [4., 5., 6.]])
    mask = np.array([[0, 1, 0], [0, 0, 0]])
    ref = np.array([[2., 3., 2.], [7., 9., 10.]])
    score = rmst.observed_censor_score(x, mask, [0, 3, 2], reference=ref)
    x[:, 0] = 19.
    x[0, 1] = -4.
    np.testing.assert_array_equal(score, rmst.observed_censor_score(x, mask, [0, 3, 2], reference=ref))
    x[1, 1] = -1.
    assert score[1] != rmst.observed_censor_score(x, mask, [0, 3, 2], reference=ref)[1]


@pytest.mark.parametrize("family", DGP_FAMILIES)
def test_legacy_generators_restore_baseline_after_controlled_effect(family):
    prior = PriorConfig(null_hte_prob=0., fragmented_dup_prob=1., mnar_prob=1., missing_study_prob=1.)
    restored = False
    for seed in range(556, 576):
        source = sample_tabular_study(seed, 90, num_features=82, prior=prior, family=family)
        original = source["roles"]
        base = np.asarray(source["meta"]["baseline_roles"])
        assert base.shape == original.shape == (source["X"].shape[1],)
        np.testing.assert_equal(base[original < 4], original[original < 4])
        assert np.isin(base[original == 4], [0, 2]).all()
        assert np.isin(base[original == 5], [1, 3]).all()
        rng = np.random.default_rng(seed)
        params = dict(rmst.draw_parameters(rng, pattern="exponential"), controlled_log_hr=-.45)
        result = rmst.simulate_study(source, rng, params=params)
        np.testing.assert_array_equal(result["roles"], base)
        restored |= bool(((original == 4) & (base == 2)).any())
    assert restored


def test_constant_or_missing_baseline_does_not_shift_censoring():
    x = np.column_stack([np.full(6, 713.), np.full(6, np.nan), np.full(6, -8.)])
    x[0, 1] = 9.
    np.testing.assert_array_equal(rmst.observed_censor_score(x), np.zeros(len(x)))
    np.testing.assert_array_equal(rmst.observed_censor_score(x + 1., reference=x), np.zeros(len(x)))


def test_late_censoring_does_not_lose_tail_or_include_horizon_jump():
    from oci.tabular_pfn.outcomes import rmst_conditional_working_time

    # The last survivor has tiny marginal S(u), but no hazard increments after u.
    u = torch.tensor([.2] * 100 + [.8])
    d = torch.tensor([1.] * 100 + [0.])
    eta = torch.tensor([-6.] * 100 + [6.])
    y = rmst_conditional_working_time(torch.zeros_like(d), u, d, eta)
    assert y[-1] == 1.
    torch.testing.assert_close(y[:-1], u[:-1])
    for grid in (1, 64):
        y = rmst_conditional_working_time(
            torch.zeros(2), torch.tensor([.45, 1.]), torch.tensor([0., 1.]), torch.zeros(2), n_grid=grid
        )
        torch.testing.assert_close(y, torch.ones(2))


def test_rmst_integral_does_not_switch_at_64_distinct_observations():
    from oci.tabular_pfn.outcomes import rmst_conditional_working_time

    for unique in (60, 80):
        u = torch.linspace(.01, .99, unique, dtype=torch.float64)[torch.arange(95) % unique]
        d = (torch.arange(95) % 2).double()
        args = torch.zeros_like(d), u, d, torch.sin(3 * u)
        torch.testing.assert_close(rmst_conditional_working_time(*args),
                                   rmst_conditional_working_time(*args, n_grid=500),
                                   atol=1e-14, rtol=1e-14)


def test_cox_likelihood_respects_ties_and_large_score_shifts():
    from scipy.special import logsumexp
    from oci.evaluation.rmst import _cox_breslow_negloglik
    u = np.array([.3, .1, .8, .1, .1])
    d = np.array([1., 1., 0., 1., 0.])
    z = np.array([-24., .1, -33., 23., -2.])
    expected = sum(logsumexp(z[u >= u[i]]) - z[i] for i in np.flatnonzero(d))
    for shift in (0., -1000., 1000.):
        val = _cox_breslow_negloglik(z[:, None] + shift, u, d, np.ones(1))
        assert val == pytest.approx(expected, abs=1e-9)
