"""Regression cases for the unified prior, record profiles and optional teacher."""

import json
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from causal_programs import unified as gen, rmst
from oci.rounds import cli, state, unified, profile
from oci.rounds.config import RoundsError
from oci.tabular_pfn import intervals, policy_feedback, teaching, unified_challenge
from oci.tabular_pfn.presets import get_preset, preset_sha256
from oci.tabular_pfn.prior import PriorConfig, convert_study_outcome
from oci.tabular_pfn.program_prior import load_library
from oci.tabular_pfn.unified_prior import sample_unified_study, generator_hashes
from tests.test_rounds import rounds, tabular_spec, record_spec  # noqa: F401

PRIOR = PriorConfig(**get_preset("SparseTabularCausalPFN")["prior"])
LIB = load_library(PRIOR.library_path)


def test_rare_context_and_symmetric_feasibility():
    original = gen._effect

    def opposite(*args):
        c, d = original(*args)
        return -c, -d

    for n, high in [(80, 0.12), (8000, 0.0011)]:
        tails = dict(
            LIB.raw["rate_tails"],
            propensity_probability=1.0,
            binary_baseline_probability=1.0,
            minority_range=[0.001, high],
        )
        lib = gen.UnifiedPrior.parse(
            dict(LIB.raw, rate_tails=tails, binary_magnitude=[0.005, 0.90]),
            LIB.path,
            "edge",
        )
        for i in range(6):
            x = np.random.default_rng(i).standard_normal((n + 128, 5))
            m = gen.draw_mechanism(
                lib, i, x, n_ctx=n, effect=("constant", "reversal", "varying")[i % 3]
            )
            for link in ["rd", "rr"]:
                a = gen.render(m, "binary", binary_scale=link)
                with patch.object(gen, "_effect", opposite):
                    b = gen.render(m, "binary", binary_scale=link)
                for key, count in [("true_y0", 4), ("true_propensity", 8)]:
                    frac = np.mean(a[key][:n].astype(float))
                    assert count / n - 1e-7 <= min(frac, 1.0 - frac) <= high + 1e-7
                for epi in [a, b]:
                    assert np.all((epi["true_y1"] > 0) & (epi["true_y1"] < 1))
                np.testing.assert_allclose(a["true_ite"], -b["true_ite"], atol=1e-7)


def test_premeasurement_support_and_proxies():
    lib = gen.UnifiedPrior.parse(
        dict(LIB.raw, proxy_probability=1.0, missing_probability=1.0),
        LIB.path,
        "masked",
    )
    checks = proxies = 0
    for seed in range(500):
        e = sample_unified_study(
            seed, 208, n_ctx=80, library=lib, prior=PRIOR, num_features=96
        )
        m = e["meta"]
        assert np.all(np.isfinite(e["X"][:80]).sum(0) >= 2)
        active = set()
        for key, cols in m["support"].items():
            for j in cols:
                assert m["permutation_sensitivity"][key][str(j)] > 1e-6
                active.add(j)
                checks += 1
        assert active == set(np.flatnonzero(e["roles"]))
        for (proxy, parent), corr in zip(
            m.get("proxy_parents", []), m.get("proxy_correlations", []), strict=True
        ):
            assert parent in active and proxy not in active and corr > 0.3
            proxies += 1
    assert checks > 500 and proxies > 200


def test_converted_survival_metadata_and_floating_point_horizon():
    for seed in range(30):
        e = sample_unified_study(
            seed,
            208,
            n_ctx=80,
            library=LIB,
            prior=PriorConfig(),
            num_features=64,
            include_conversion_effect=True,
        )
        with patch.object(
            rmst, "observed_censor_score", wraps=rmst.observed_censor_score
        ) as spy:
            s = convert_study_outcome(e, "rmst", np.random.default_rng(3))
        assert spy.called
        for key in ("support", "permutation_sensitivity"):
            assert s["meta"][key] == e["meta"][key]
        assert "risk_margin" not in s["meta"] and "effect_multiplier" not in s["meta"]
        assert s["meta"]["is_null_hte"] == s["meta"]["is_constant_cate"]
    y = rmst.followup_fraction(np.array([365.0 - 1e-7, 365.0]), np.zeros(2), 365.0)
    assert y[0] < 1.0 and y[1] == 1.0


def test_unified_preset_hash_and_promotion():
    preset = get_preset("SparseTabularCausalPFN")
    a = preset_sha256(preset)
    assert a == preset_sha256(get_preset("SparseTabularCausalPFN_unified"))
    preset["prior"]["collider_prob"] = 0.777
    assert a == preset_sha256(preset)
    preset["prior"]["role_hint_prob"] = 0.777
    assert a != preset_sha256(preset)
    assert "program_prior.py" in generator_hashes()
    cells = {
        f"{e}/p{w}": {
            tag: dict(cate_rmse=v, arm_rmse=v, false_heterogeneity_sd=v)
            for tag, v in [("reference", 1.0), ("candidate", 0.95)]
        }
        for e in ("binary", "continuous", "rmst")
        for w in (8, 32, 512, 2000)
    }
    check = unified_challenge.promotion_checks
    assert not check(cells, full_scale=False)["eligible"]
    assert check(cells, full_scale=True)["eligible"]
    for key in ("false_heterogeneity_sd", "arm_rmse"):
        cells["rmst/p2000"]["candidate"][key] = 1.02
        assert not check(cells, full_scale=True)["eligible"]
        cells["rmst/p2000"]["candidate"][key] = 0.95
    cells["rmst/p2000"]["candidate"]["cate_rmse"] = 1.02
    assert not check(cells, full_scale=True)["eligible"]
    for seed in range(25):
        panel = list(unified_challenge.clinical_studies(seed, 128, 32, widths=(8, 32)))
        assert len(panel) == 24
        for a, b in zip(panel[::2], panel[1::2]):
            for key in ("t", "y", "true_y0", "true_ite"):
                np.testing.assert_array_equal(a[key], b[key])


def test_all_feedback_blocks_and_midwindow_restore(tmp_path):
    cfg = teaching.TeachingConfig.load(teaching.DEFAULT_CONFIG)
    assert {policy_feedback.panel_context(cfg, i) for i in range(cfg.panel_blocks)} == {
        80,
        384,
        1000,
        5000,
        20000,
    }
    for endpoint in ("binary", "continuous", "rmst"):
        masks = set()
        widths = set()
        for i in range(cfg.panel_blocks):
            for case in range(0, 8, 2):
                a, b = (
                    policy_feedback.feedback_study(
                        cfg, i * cfg.probe_every + 1, endpoint, j
                    )
                    for j in [case, case + 1]
                )
                missing = np.isnan(a["x"]).any()
                masks.add((missing, a["randomized"]))
                widths.add(b["x"].shape[1])
                assert (
                    a["x"].shape[0]
                    == policy_feedback.panel_context(cfg, i) + cfg.queries
                )
                assert np.isnan(b["x"]).any() == missing
                np.testing.assert_array_equal(a["means"], b["means"])
        assert len(masks) == 4 and cfg.max_width in widths

    class Local:
        primary = False

        def metrics(self, device, counts, extra):
            return counts

    def teacher(saved=None):
        return teaching.Teacher(cfg, LIB, PRIOR, Local(), "cpu", tmp_path, saved)

    tr = teacher()
    tr.losses = lambda *args: {"initial": np.array([1.0, 2.0])}
    for step in range(1, cfg.probe_every + 1):
        episode = sample_unified_study(step, 90, n_ctx=80, library=LIB, prior=PRIOR)
        episode["meta"]["anchor_replay"] = False
        window = tr.before(None, step, [episode])
        if step == 11:
            tr = teacher(json.loads(json.dumps(tr.state)))
    assert window["before"] == {"initial": [1.0, 2.0]}
    assert (
        sum(sum(c["effects"].values()) for c in window["actions"].values())
        == cfg.probe_every
    )


def test_rmst_resampled_support():
    ci = intervals.BootstrapCI(200, 0.9, seed=9)
    t = np.tile([0, 1], 10)
    y = np.where(t, 100.0, 10.0)
    y[0] = 100.0
    out = intervals.paired_intervals(
        t,
        np.array([[60.0, 70.0]]),
        lambda i: np.array([[50.0, 60.0]]) + i.mean(),
        ci,
        outcome="rmst",
        days=[100.0],
        at_risk=intervals.arm_support(t, y, 100.0),
        followup=y,
    )
    assert np.isnan(out["rmst_control_days_ci_lower"]).all()
    assert np.isnan(out["rmst_difference_days_ci_lower"]).all()
    assert np.isfinite(out["rmst_treated_days_ci_lower"]).all()


def test_unified_library_profile_and_novelty(rounds):
    env = rounds.env
    env.library_path(1).write_bytes(LIB.path.read_bytes())
    cli.library_check(env, 1, quantile_samples=12, small_p_draws=3)
    program, _ = cli.load_program(env.program_path)
    program["novelty"]["quantile_samples"] = 12
    limits = state.compute_thresholds(LIB, program, LIB.sha256)
    for spec, kind in [(tabular_spec(10), "tabular"), (record_spec(), "record")]:
        assert np.isfinite(unified.score(spec, limits, kind, 10).bits)
    settings = replace(
        profile.ProfileSettings(),
        mixture_draws=8,
        effective_draws=2,
        stream_b_episodes=4,
        stream_b_max_patients=80,
    )
    result = unified.profile(LIB, "round_01", settings, 1, None, skip={"stream_c"})
    assert result["stream_b"]["episodes"] == 4
    assert result["stream_b"]["inert"] == 0
    assert unified.check_profile(result, LIB) == ["missing or inactive rich profile"]
    unified.save(result, rounds.tmp)
    with pytest.raises(RoundsError, match="matched-report"):
        unified.optimize(rounds.tmp, [], LIB.sha256)


def test_matched_decision_rechecks_panel_and_rejects_tampering(tmp_path):
    # Exercise a complete decision with artificial measurements on a tiny fixture.
    from oci.rounds.config import sha256_file

    runs = {
        "reference": dict(
            prior="control", checkpoint="ref", step=45000, all_steps_cuda=True
        ),
        "candidate": dict(
            prior=LIB.sha256,
            checkpoint="new",
            step=45000,
            all_steps_cuda=True,
            generator_sha256=generator_hashes(),
        ),
    }
    for run in runs.values():
        run.update(
            training_seed=42,
            training_sha256="matched",
            model_sha256=unified_challenge._fingerprint(
                get_preset("SparseTabularCausalPFN")["model"]
            ),
            generator_sha256=generator_hashes(),
        )

    def scores(v):
        return dict(
            cate_mse=v,
            arm_mse=v,
            null_sd=0.1,
            constant_mse=1.0,
            zero_mse=1.0,
            predicted_gap=0.1,
            true_gap=0.1,
            rank_correct=None,
        )

    summary = {}
    rows = []
    for e in ["binary", "continuous", "rmst"]:
        for width in [8, 32, 512, 2000]:
            start = len(rows)
            for seed in range(25):
                for law, randomized in policy_feedback.CASES:
                    rows.append(
                        dict(
                            endpoint=e,
                            width=width,
                            seed=seed,
                            law=law,
                            randomized=randomized,
                            reference=scores(1.0),
                            candidate=scores(0.25),
                        )
                    )
            group = rows[start:]
            summary[f"{e}/p{width}"] = {
                **{tag: unified_challenge._summary(group, tag) for tag in runs},
                **unified_challenge._paired(group, 0),
            }
    panel = dict(
        schema="clinical_panel_v1",
        code_sha256=sha256_file(unified_challenge.__file__),
        seed=0,
        blocks=25,
        context=1000,
        query=128,
        rows=rows,
        runs=runs,
        summary=summary,
        promotion={"eligible": True},
    )
    path = tmp_path / "measurements.json"
    path.write_text(json.dumps(panel))
    decision = unified.optimize(tmp_path, [path], "control")
    assert decision["winner"] == LIB.sha256
    assert decision == unified.optimize(tmp_path, [], "control", verify=True)
    runs["candidate"]["training_seed"] = 7
    path.write_text(json.dumps(panel))
    with pytest.raises(RoundsError, match="training seed"):
        unified.optimize(tmp_path, [], "control", verify=True)
    runs["candidate"]["training_seed"] = 42
    rows[0]["candidate"]["cate_mse"] = 49.0
    path.write_text(json.dumps(panel))
    with pytest.raises(RoundsError, match="inconsistent panel"):
        unified.optimize(tmp_path, [], "control", verify=True)


def test_unified_registration_enforces_frozen_engine(rounds, monkeypatch):
    import torch
    from oci.rounds import methods
    from oci.rounds.cli import SealedLog
    from tests.test_rounds import tiny_tabular_run

    env = rounds.env
    env.library_path(1).write_bytes(LIB.path.read_bytes())
    with pytest.raises(RoundsError, match="missing unified profile"):
        cli.library_freeze(env, 1, SealedLog(sealed=True))

    # Simulate an approved profile and decision in the temporary ledger.
    monkeypatch.setattr(cli, "profile_readiness", lambda *a: [])
    folder = cli.candidates_dir(env, 1)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "unified_decision.json").write_text("{}")
    entry = cli.library_freeze(env, 1, SealedLog(sealed=True))
    assert entry["unified_identity"]["engine"] == generator_hashes()
    with state.library_grammar(env, 1) as (lib, sha):
        assert lib.sha256 == sha == LIB.sha256
    path = tiny_tabular_run(rounds.tmp / "tab", prior_library_sha256=LIB.sha256)
    with pytest.raises(RoundsError, match="fixed unified engine"):
        methods.register(env, 1, tabular=path)
    ckpt = path / "checkpoint.pt"
    saved = torch.load(ckpt, weights_only=False)
    saved["settings"]["unified_generator_sha256"] = generator_hashes()
    torch.save(saved, ckpt)
    methods.register(env, 1, tabular=path)


def test_sparse_randomized_and_clinical_measurements():
    raw = {
        **LIB.raw,
        "proxy_probability": 1.0,
        "missing_probability": 1.0,
        "randomized_probability": 0.0,
        "flat_baseline_probability": 0.0,
        "needle_probability": 0.0,
        "pool_size": [5, 6],
        "clinical": {
            k: float(
                k
                in {
                    "collider",
                    "unknown",
                    "presence",
                    "heavy",
                    "fragment",
                    "similarity",
                }
            )
            for k in LIB.raw["clinical"]
        },
    }
    lib = gen.UnifiedPrior.parse(raw, LIB.path, "test")
    for seed in range(20):
        ep = sample_unified_study(
            seed, 350, library=lib, prior=PRIOR, num_features=80, n_ctx=200
        )
        m = ep["meta"]
        assert m["collider_parents"] and m["collider"]
        assert m["presence"][0] in m["support"]["t"]
        assert m["severity_parent"] in m["support"]["y"]
        assert m["unknown"][0] in m["support"]["y"]
        proxy = [c for c, _ in m["proxy_parents"]]
        copies = m["fragment"] + m["similarity"] + proxy
        assert (ep["role_targets"][copies] == -1).all() and (
            ep["roles"][copies] == 0
        ).all()
        assert (
            ep["M"][:, copies + m["presence"] + m["unknown"] + m["collider"]].mean(0)
            > 0.20
        ).all()
        assert not sample_unified_study(
            seed, 128, library=lib, prior=PRIOR, num_features=2
        )["meta"]["collider_parents"]
    raw["needle_probability"] = 1.0
    raw["clinical"]["collider"] = 0.0
    lib = gen.UnifiedPrior.parse(raw, LIB.path, "needle")
    n = 0
    for seed in range(48):
        ep = sample_unified_study(seed, 128, library=lib, prior=PRIOR, num_features=80)
        if not ep["meta"]["support"]["t"]:
            n += 1
            m = ep["meta"]
            assert m["randomized"] and not m["randomized_draw"]
            assert (
                m["assignment_strength"] == 0
                and m["signals"]["propensity"]["floor"] == 0
            )
    assert n > 0


def test_large_offset_context_and_record_conversion():
    import pandas as pd
    from oci.tabular_pfn.preprocessing import TabularPreprocessor

    x = 1e12 + np.arange(10)
    pre = TabularPreprocessor().fit(pd.DataFrame({"x": x}), ["x"])
    data, mask = pre.transform(pd.DataFrame({"x": np.r_[x, 1e12 + 12, np.nan]}))
    np.testing.assert_allclose(data[:-1, 0], np.r_[x, 1e12 + 12] - x.mean())
    assert mask[-1, 0]
    for seed in range(20):
        record = gen.record_study(
            LIB, {"x": x}, np.random.default_rng(seed), defer=True
        )
        assert not record["_unified"].meta["collider_parents"]
        out = convert_study_outcome(record, "rmst", np.random.default_rng(seed))
        assert np.isfinite(out["y"]).all() and out["event"].shape == (10,)


def test_live_complexity_and_profile_errors(rounds):
    limits = {"rule": unified.RULE, "families": list(LIB.raw["operators"])}
    spec = tabular_spec(10)

    def score():
        return unified.score(spec, limits, "tabular", len(spec["columns"]))

    first = score()
    assert first.bits > 0 and not first.out_of_support
    spec["columns"] = tabular_spec(4096)["columns"]
    assert score() == first
    x = spec["treatment"]
    dead = {
        "op": "mul",
        "args": [
            {"op": "const", "value": 0.0},
            {"op": "abs", "arg": {"op": "col", "name": "x3"}},
        ],
    }
    spec["treatment"] = {"op": "add", "args": [x, dead]}
    assert score() == first
    spec["treatment"] = {"op": "tanh", "arg": x}
    assert score().bits > first.bits
    spec["treatment"] = {"op": "abs", "arg": x}
    assert score().out_of_support
    for key in ("treatment", "outcome", "effect"):
        spec[key] = {"op": "wsum", "terms": [{"w": w, "e": x} for w in (1.0, -1.0)]}
    assert score() == unified.Novelty(0.0)
    assert unified.check_profile({"schema": "oci_library_profile_v2"}, LIB)
    env = rounds.env
    env.library_path(1).write_bytes(LIB.path.read_bytes())
    folder = cli.profile_dir(env, 1)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "round_01.json").write_text("{")
    assert cli.profile_readiness(env, 1, env.library_path(1), LIB.sha256)


def test_feedback_distribution_and_job_cost():
    cfg = replace(
        teaching.TeachingConfig.load(teaching.DEFAULT_CONFIG), max_width=64, context=128
    )
    found_binary = False
    for block in range(32):
        step = block * cfg.probe_every + 1
        study = policy_feedback.feedback_study(cfg, step, "rmst", 1)
        x = study["x"]
        if block % 4 == 2:
            assert np.all(x[np.isfinite(x)] % 1 == 0)
        if block % 4 == 3:
            assert np.nanmin(x) >= -1.0
        if study["binary_cut"] is not None:
            found_binary = True
            assert (np.isnan(x) | (abs(x) == 1)).all(axis=0).sum() >= 2
        assert np.ptp(study["t"][: policy_feedback.panel_context(cfg, block)]) > 0
    assert found_binary
    jobs = [(ep, c) for ep in ("binary", "continuous", "rmst") for c in range(8)]
    ranks = policy_feedback._job_ranks(cfg, 0, jobs, 2)
    assert set(ranks[1::2]) == {0, 1}


def test_control_recipe_and_rare_anchors():
    from oci.tabular_pfn.presets import cli_defaults
    from oci.tabular_pfn.model import checkpoint_format_version, TabularModelConfig

    preset = get_preset("SparseTabularCausalPFN_round01_control")
    flags = cli_defaults(preset, command="train")
    assert flags["max_features"] == 3500 and flags["presence_modality_blocks"]
    assert preset["model"] == get_preset("SparseTabularCausalPFN")["model"]
    assert (
        flags["survival_estimand"] == "rmst" and flags["survival_outcome_prob"] == 0.25
    )
    assert checkpoint_format_version(TabularModelConfig(rare_rate_anchors=True)) == 2


def test_measurements_excluded_from_role_and_screen_losses():
    import torch
    from oci.tabular_pfn.model import SparseTabularCausalPFN
    from tests.test_multi_outcome_and_hints import _small_multi_cfg

    model = SparseTabularCausalPFN(_small_multi_cfg(role_loss_weight=0.5))
    x = torch.randn(40, 5)
    out, prop, scale, _ = model(
        x[:32], torch.arange(32).float() % 2, torch.rand(32).round(), x[32:]
    )
    heads = [torch.zeros(*shape, requires_grad=True) for shape in ((5, 6), (5,), (5,))]
    loss, _ = model.loss_components(
        out,
        prop,
        scale,
        torch.rand(8, 2),
        torch.rand(8),
        role_logits=heads[0],
        nuis_screen_logits=heads[1],
        mod_screen_logits=heads[2],
        true_roles=torch.tensor([0, 3, -1, 4, -1]),
    )
    for grad in torch.autograd.grad(loss, heads):
        assert grad[[2, 4]].abs().sum() == 0 and grad[[0, 1, 3]].abs().sum() > 0


def test_fallback_on_cancelling_columns():
    z = np.column_stack([np.tile([-1.0, 1.0], 20), np.tile([1.0, -1.0], 20)])
    with (
        patch.object(gen, "_term", return_value=lambda a: a.sum(axis=1)),
        patch.object(gen.UnifiedPrior, "choose", return_value="product"),
    ):
        y, ops, sensitivity = gen._function(z, [0, 1], LIB, np.random.default_rng(0))
    assert y.std() > 0.1 and ops == ["linear"] and min(sensitivity.values()) > 1e-6
