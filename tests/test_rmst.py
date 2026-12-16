import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.integrate import quad

from causal_programs import rmst
from oci.tabular_pfn.model import SparseTabularCausalPFN
from oci.tabular_pfn.outcomes import normalize_rmst_followup, rmst_working_time
from oci.tabular_pfn.prior import PriorConfig, sample_tabular_study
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

    tabular = get_preset("SparseTabularCausalPFN_binary_continuous_rmst_v1")
    multimodal = get_mm_preset("MultimodalTabularPFN_binary_continuous_rmst_v1")
    prior = tabular["prior"]
    assert prior["continuous_outcome_prob"] == prior["survival_outcome_prob"] == 0.25
    assert prior["survival_estimand"] == "rmst"
    assert tabular["model"]["enable_multi_outcome"] and tabular["model"]["enable_rmst"]
    assert multimodal["train"]["tabular_init_dir"] == f"artifacts/{tabular['name']}"
    for source, presets in (("tabular", [tabular]), ("multimodal", [tabular, multimodal])):
        path = Path(__file__).resolve().parents[1] / "benchmarks" / f"rmst_{source}_methods_v1.json"
        methods = json.loads(path.read_text())["methods"]
        actual = {m["name"]: m["kwargs"]["run_dir"] for m in methods if m.get("role") != "baseline"}
        assert actual == {preset["name"]: f"artifacts/{preset['name']}" for preset in presets}


def test_rmst_preset_forward_backward_and_checkpoint_guard():
    preset = get_preset("SparseTabularCausalPFN_binary_continuous_rmst_v1")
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
    assert (means >= 0).all() and (means <= 1).all() and mem.last_ard_tau is None
    target = torch.stack((tq("true_y0"), tq("true_y1")), dim=1)
    loss, _ = model.loss_components(logits, prop, scale, target, tq("true_propensity"))
    loss.backward()
    assert torch.isfinite(loss) and model.survival_token_proj.weight.grad.abs().sum() > 0


def test_tabular_export_and_prediction_in_days(tmp_path, monkeypatch):
    import causal_programs as cp
    from heldout_bench.rmst import DEFAULT_DESIGN, designs
    from oci.evaluation.rmst import RMSTReference
    from oci.rounds.tabular import load_tabular_truths, TabularCohortReader, TabularPFNRawMethod
    from oci.evaluation.rmst_validation import generate_validation
    from oci.rounds import config, heldout, state
    from oci.tabular_pfn.training import save_tabular_checkpoint

    grammar = cp.Grammar.from_json(Path("causal_programs/examples/multi_outcome_grammar.json"))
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
    save_tabular_checkpoint(tmp_path / "checkpoint.pt", model, None, 1, {}, PriorConfig(survival_estimand="rmst"))
    method = TabularPFNRawMethod("pfn", str(tmp_path), device="cpu", deterministic=False)
    for spec in specs:
        inputs = reader.inputs(spec)
        assert spec.horizon_days in rmst.HORIZONS
        assert inputs.event_ctx is not None and inputs.y_ctx.max() <= spec.horizon_days
        for model in (method, RMSTReference("km"), RMSTReference("exp", adjusted=True)):
            pred, = model.predict(inputs)
            assert np.isfinite(pred.cate).all() and pred.ate is None
            assert 1 < pred.mu0.mean() <= spec.horizon_days
    from oci.evaluation.rmst_validation import score_validation

    report = score_validation("tabular", tmp_path, tmp_path / "scores", references_only=True, n_boot=20)
    assert report and all(set(r) == {"exponential_t", "unadjusted_km"} for r in report.values())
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
    for spec in specs:
        inputs = reader.inputs(spec)
        assert inputs.outcome_type == "rmst" and spec.horizon_days in rmst.HORIZONS
        assert inputs.y_ctx.max() <= spec.horizon_days
        assert inputs.event_ctx is not None and inputs.role_hint_spec is None
        pred, = RMSTReference("km").predict(inputs)
        assert np.isfinite(pred.cate).all()
    from oci.evaluation.rmst_validation import score_validation

    report = score_validation("multimodal", dst, tmp_path / "scores", references_only=True, n_boot=20, arm="pilot")
    assert report and all(set(r) == {"exponential_t", "unadjusted_km"} for r in report.values())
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
    with pytest.raises(ValueError, match="horizon"):
        predict_tabular(model, ctx, query, path, outcome_type="rmst")
    predict_tabular(model, ctx, query, path, outcome_type="rmst", horizon_days=365.)
    frame = pq.read_table(path).to_pandas()
    assert (frame.horizon_days == 365).all()
    assert frame.rmst_control_days.between(1., 365).all()
    np.testing.assert_allclose(frame.rmst_difference_days, frame.rmst_treated_days - frame.rmst_control_days)
