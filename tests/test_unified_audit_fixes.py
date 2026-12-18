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
        f"{e}/p{w}": {"reference": {"cate_rmse": 1.0}, "candidate": {"cate_rmse": 0.95}}
        for e in ("binary", "continuous", "rmst")
        for w in (8, 32, 512, 2000)
    }
    check = unified_challenge.promotion_checks
    assert not check(cells, full_scale=False)["eligible"]
    assert check(cells, full_scale=True)["eligible"]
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
    summary = {}
    rows = []
    for e in ["binary", "continuous", "rmst"]:
        for width in [8, 32, 512, 2000]:
            summary[f"{e}/p{width}"] = dict(
                reference={"cate_rmse": 1.0}, candidate={"cate_rmse": 0.5}
            )
            for seed in range(25):
                for law, randomized in policy_feedback.CASES:
                    rows.append(
                        dict(
                            endpoint=e,
                            width=width,
                            seed=seed,
                            law=law,
                            randomized=randomized,
                            reference={"cate_mse": 1.0},
                            candidate={"cate_mse": 0.25},
                        )
                    )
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
