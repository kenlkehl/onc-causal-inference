"""Contracts for stochastic study selection, sparse draws and online PFN training."""

import hashlib
import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from oci.tabular_pfn.cli import main
from oci.tabular_pfn.policy_feedback import CASES, feedback_study, study_scores
from oci.tabular_pfn.presets import get_preset
from oci.tabular_pfn.prior import PriorConfig, sample_tabular_study
from oci.tabular_pfn.program_prior import library_small_p_fractions, load_library
from oci.tabular_pfn.teaching import (
    DEFAULT_CONFIG,
    TeachingConfig,
    choices,
    improve,
    panel_reward,
    policy_payload,
    probabilities,
    reward,
)
from oci.tabular_pfn.training import run_tabular_training
from oci.tabular_pfn.unified_prior import sample_unified_study
from tests.test_multi_outcome_and_hints import _small_multi_cfg

PRIOR = PriorConfig(**get_preset("SparseTabularCausalPFN")["prior"])
LIB = load_library(PRIOR.library_path)
CONFIG = TeachingConfig.load(DEFAULT_CONFIG)


def test_default_and_explicit_replay(tmp_path):
    assert sample_tabular_study(781, 80)["meta"]["family"] == "unified"
    assert library_small_p_fractions(LIB, PRIOR, n=8)["source_fractions"] == {
        "unified": 1.0
    }
    with pytest.raises(SystemExit):
        main(
            [
                "train",
                "--family-weights",
                "1,0,0,0,0,0,0,0",
                "--steps",
                "1",
                "--run-dir",
                str(tmp_path),
            ]
        )
    assert not (tmp_path / "train_args.json").exists()


@pytest.mark.parametrize("endpoint", ["binary", "continuous", "rmst"])
def test_needle_preserves_table_and_records_conditional_actions(endpoint):
    prior = replace(
        PRIOR,
        continuous_outcome_prob=float(endpoint == "continuous"),
        survival_outcome_prob=float(endpoint == "rmst"),
    )
    old = load_library("benchmarks/prior_rounds/library/unified_v1.json")
    # The parent of a proxy depends on the structural roles. Disable proxies
    # for the paired X check and test their parents in test_unified_audit_fixes.
    old = policy_payload(dict(old.raw, proxy_probability=0.0))
    v2 = load_library("benchmarks/prior_rounds/library/unified_v2.json")
    on = policy_payload(dict(v2.raw, needle_probability=1.0, proxy_probability=0.0))
    off = policy_payload(dict(v2.raw, needle_probability=0.0, proxy_probability=0.0))

    def draw(seed, w, lib, extra=0):
        return sample_unified_study(
            seed, 64, library=lib, prior=prior, num_features=w, extra_features=extra
        )

    for seed in range(10):
        wide, regular, legacy = [draw(seed, 20, lib) for lib in (on, off, old)]
        for k in ("X", "M"):
            np.testing.assert_array_equal(wide[k], regular[k])
        for k in ("X", "M", "t", "y", "true_ite", "roles"):
            np.testing.assert_array_equal(regular[k], legacy[k])
        meta = wide["meta"]
        assert meta["needle"] and meta["needle_eligible"]
        assert meta["structural_columns"] == np.count_nonzero(wide["roles"]) <= 2
        scores = choices(meta)
        assert scores["needle_probability"] == "on"
        assert ("binary_scales" in scores) == (endpoint == "binary")
        assert ("censoring" in scores) == (endpoint == "rmst")
        assert ("rmst_patterns" in scores) == (endpoint == "rmst")
        assert choices(regular["meta"])["needle_probability"] == "off"
        small = draw(seed, 19, on, 100)
        assert "needle_probability" not in choices(small["meta"])
        np.testing.assert_array_equal(
            small["true_ite"], draw(seed, 19, off)["true_ite"]
        )


def test_invalid_settings_and_boundaries():
    for patch in (
        {"needle_probability": -1},
        {"needle_min_width": 1},
        {"needle_probability": 1.1},
    ):
        with pytest.raises(ValueError):
            policy_payload({**LIB.raw, **patch})
    for patch in (
        {"round_steps": 3},
        {"min_visits": 0},
        {"hard_fraction": 1.1},
        {"anchor_fraction": 0.0},
        {"replay_probability": 1.0},
        {"panel_blocks": 7},
        {"queries": 2},
        {"max_width": 1},
        {"learning_rate": float("nan")},
    ):
        with pytest.raises(ValueError):
            replace(CONFIG, **patch)


def test_adversary_is_frozen_and_requires_progress():
    before = np.array([[0.1, 0.9], [0.3, 0.3], [0.0, 0.0]])
    after = before.copy()
    after[0, 1] = 0.45
    after[1, 0] = 0.6
    gains, weights = reward(before, after, 0.5)
    np.testing.assert_allclose(weights.sum(1), 1.0)
    assert weights[0, 1] > weights[0, 0] >= 0.25
    assert gains[0] > 0 > gains[1] and gains[2] == 0
    unchanged, w2 = reward(before, before, 0.5)
    np.testing.assert_array_equal(unchanged, 0)
    np.testing.assert_array_equal(weights, w2)
    for endpoint in ("binary", "continuous", "rmst"):
        a, b = (feedback_study(CONFIG, 410, endpoint) for _ in range(2))
        for k in ("x", "means", "y", "event", "t"):
            np.testing.assert_array_equal(a[k], b[k])
        again = feedback_study(
            CONFIG, 410 + CONFIG.panel_blocks * CONFIG.probe_every, endpoint
        )
        np.testing.assert_array_equal(a["x"], again["x"])
        assert not np.array_equal(
            a["x"], feedback_study(CONFIG, 410 + CONFIG.probe_every, endpoint)["x"]
        )
        if endpoint != "continuous":
            assert (a["means"] >= 0).all() and (a["means"] <= 1).all()


@pytest.mark.parametrize("endpoint", ["binary", "continuous", "rmst"])
def test_matched_panel_balance_and_realized_contrasts(endpoint):
    cfg = replace(CONFIG, context=48, queries=16, max_width=48, panel_blocks=8)
    for block in range(cfg.panel_blocks):
        step = (block + 1) * cfg.probe_every
        randomized = []
        for i in range(0, len(CASES), 2):
            law, _ = CASES[i]
            base, wide = [feedback_study(cfg, step, endpoint, j) for j in (i, i + 1)]
            assert wide["x"].shape[1] > base["x"].shape[1]
            for x in base["x"].T:
                assert any(np.array_equal(x, c, equal_nan=True) for c in wide["x"].T)
            for key in ("t", "y", "event", "means", "kind", "propensity"):
                np.testing.assert_array_equal(base[key], wide[key])
            p = base["propensity"][cfg.context :]
            randomized.append(base["randomized"])
            assert (p.std() < 1e-8) == base["randomized"]
            a, b = base["means"][cfg.context :].T
            assert a.std() >= 0.015
            if endpoint != "continuous":
                assert (base["means"] >= 0).all() and (base["means"] <= 1).all()
            tau = b - a
            if law == "zero":
                np.testing.assert_array_equal(tau, 0.0)
            elif law == "constant":
                assert tau.std() < 1e-8 and abs(tau.mean()) > 0.01
            else:
                assert tau.std() >= 0.01
                if law == "reversal":
                    assert tau.min() < 0 < tau.max()
        assert sum(randomized[:2]) == sum(randomized[2:]) == 1


def test_study_gain_is_centered_and_rewards_correct_differences():
    mu = np.array([[0.2, 0.4], [0.8, 0.6]])
    p = np.array([0.2, 0.8])
    flat = np.array([[0.2, 0.2], [0.8, 0.8]])
    good = study_scores(mu, mu, p, p)
    assert good["gain_vs_constant"] == pytest.approx(0.04)
    assert study_scores(flat, mu, p, p)["gain_vs_constant"] == pytest.approx(0.0)
    assert study_scores(mu, flat, p, p)["gain_vs_constant"] == pytest.approx(-0.04)
    assert study_scores(mu[:, ::-1], mu, p, p)["gain_vs_constant"] < 0
    wrong_mean = study_scores(mu + [0.0, 0.1], mu, p, p)
    assert wrong_mean["gain_vs_constant"] == pytest.approx(good["gain_vs_constant"])
    assert wrong_mean["mean_effect_mse"] == pytest.approx(0.01)
    collapsed = study_scores(np.full_like(mu, 0.5), mu, np.full_like(p, 0.5), p)
    assert collapsed["propensity_mse"] > 0 and collapsed["baseline_mse"] > 0


def test_separate_teacher_credit_and_frozen_weights():
    before = {
        key: np.full((3, len(CASES)), 0.02)
        for key in (
            "baseline_mse",
            "propensity_mse",
            "mean_effect_mse",
            "centered_cate_mse",
            "predicted_variance",
            "true_variance",
        )
    }
    before["true_variance"][:, :4] = 0.0
    after = {k: v.copy() for k, v in before.items()}
    after["centered_cate_mse"][0, 4:] *= 0.5
    after["predicted_variance"][0, :4] *= 2.0
    after["propensity_mse"][1] *= 0.5
    components, weights = panel_reward(before, after, 0.5)
    assert components["heterogeneity"][0] > 0 > components["false_heterogeneity"][0]
    assert components["propensity"][1] > 0
    np.testing.assert_array_equal(components["baseline"], 0.0)
    np.testing.assert_array_equal(components["mean_effect"], 0.0)
    np.testing.assert_array_equal(weights["heterogeneity"][:, :4], 0.0)
    np.testing.assert_array_equal(weights["false_heterogeneity"][:, 4:], 0.0)
    for weight in weights.values():
        np.testing.assert_allclose(weight.sum(1), 1.0)
    after["true_variance"][:] = 0.0
    with pytest.raises(ValueError, match="targets changed"):
        panel_reward(before, after, 0.5)


def test_reinforce_assigns_credit_and_respects_kl_visits_and_floors():
    raw = LIB.raw
    observations = []
    for i in range(100):
        counts = {k: dict.fromkeys(p, 0) for k, p in probabilities(raw).items()}
        is_needle = i % 4 == 0
        counts["needle_probability"]["on" if is_needle else "off"] += 1
        empty = {k: dict.fromkeys(p, 0) for k, p in probabilities(raw).items()}
        observations.append(
            dict(
                counts=counts,
                block=i % 32,
                endpoint_counts={"binary": counts, "rmst": empty},
                endpoint_rewards={
                    "binary": 0.5 if is_needle else -0.5,
                    "rmst": (-1.0) ** i,
                },
            )
        )
    assert improve(raw, raw, observations[:20], CONFIG)[0] == raw
    increased, report = improve(raw, raw, observations, CONFIG)
    assert 0 < report["kl"] <= CONFIG.kl_limit
    assert increased["needle_probability"] > raw["needle_probability"]
    assert {k for k in raw if raw[k] != increased[k]} == {"needle_probability"}
    for o in observations:
        o["endpoint_rewards"]["binary"] += 0.25
        o["endpoint_rewards"]["rmst"] *= -1
    # Adding an endpoint intercept cancels in LOO. A reward with no actions
    # cannot change the gradient of an unrelated endpoint.
    assert improve(raw, raw, observations, CONFIG)[0] == increased
    info = report["axes"]["needle_probability"]
    p = np.array(list(probabilities(raw)["needle_probability"].values()))
    natural = p * np.asarray(info["direction"])
    grad = np.asarray(info["gradient"])
    np.testing.assert_allclose(natural / natural[1], grad / grad[1])
    for o in observations:
        o["endpoint_rewards"]["binary"] *= -1
    current = raw
    for _ in range(10):
        current, report = improve(current, raw, observations, CONFIG)
        assert report["kl"] <= CONFIG.kl_limit
        policy_payload(current)
    assert (
        CONFIG.anchor_fraction * raw["needle_probability"]
        <= current["needle_probability"]
        < raw["needle_probability"]
    )
    floor = {
        **raw,
        "needle_probability": CONFIG.anchor_fraction * raw["needle_probability"],
    }
    for o in observations:
        o["endpoint_rewards"]["binary"] *= -1
        o["counts"]["randomized_probability"].update(o["counts"]["needle_probability"])
    tight = replace(CONFIG, learning_rate=4.0, kl_limit=1e-4)
    moved, info = improve(floor, raw, observations, tight)
    assert moved["needle_probability"] > floor["needle_probability"]
    assert moved["randomized_probability"] > floor["randomized_probability"]
    assert 0 < info["step_size"] < tight.learning_rate
    kl = 0.0
    for k, prob in probabilities(moved).items():
        for label, v in prob.items():
            if v:
                kl += v * np.log(v / probabilities(floor)[k][label])
    assert kl == pytest.approx(info["kl"])
    assert kl <= tight.kl_limit
    frozen = policy_payload({**raw, "needle_probability": 0.0}).raw
    for o in observations:
        o["counts"]["randomized_probability"] = dict(off=0, on=0)
    assert improve(frozen, frozen, observations, CONFIG)[0] == frozen


@pytest.mark.parametrize("probe_every", [1, 2])
def test_adaptive_resume_prefetch_and_snapshot(tmp_path, probe_every):
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps({**LIB.raw, "widths": [[20, 32, 1.0]]}))
    cfg = _small_multi_cfg(
        study_layers=1,
        bins=17,
        enable_rmst=True,
        rmst_full_support=True,
        ridge_precision="mixed",
        attention_precision="fp32_eval",
    )
    args = {
        "steps": 6,
        "device": "cpu",
        "cfg": cfg,
        "prior": replace(PRIOR, library_path=str(path)),
        "min_context_size": 48,
        "context_size": 64,
        "query_size": 12,
        "grad_accum_steps": 4,
        "save_every": 0,
        "eval_every": 0,
        "warmup_steps": 1,
    }
    policy = asdict(
        replace(
            CONFIG,
            round_steps=3 * probe_every,
            probe_every=probe_every,
            context=90,
            queries=12,
            max_width=12,
            panel_blocks=8,
            min_signal=0.0,
            min_visits=1,
        )
    )
    run = tmp_path / "resumed"
    run_tabular_training(
        run_dir=run,
        outer_loop=policy,
        stop_at_step=(2 if probe_every == 1 else 1),
        **args,
    )
    with pytest.raises(ValueError, match="policy settings"):
        run_tabular_training(
            run_dir=run, outer_loop={**policy, "seed": 88}, resume=True, **args
        )
    run_tabular_training(run_dir=run, resume=True, num_workers=1, **args)
    full = tmp_path / "full"
    run_tabular_training(run_dir=full, outer_loop=policy, **args)

    def checkpoint(p):
        return torch.load(p / "checkpoint.pt", map_location="cpu", weights_only=False)

    a, b = map(checkpoint, (run, full))
    state = a["settings"]["teacher"]
    assert state == b["settings"]["teacher"]
    assert state["config"]["context"] == args["context_size"]
    assert state["rounds"] == 2 // probe_every and not state["observations"]
    for k, v in a["weights"].items():
        torch.testing.assert_close(v, b["weights"][k], rtol=0, atol=0)
    teach = run / "teaching"
    assert json.loads((teach / "current.json").read_text()) == state["current"]
    last = (
        path
        if state["rounds"] == 1
        else teach / f"prior_{state['rounds'] - 1:03d}.json"
    )
    assert json.loads((teach / "trained_prior.json").read_text()) == json.loads(
        last.read_text()
    )
    rows = [json.loads(r) for r in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["teacher_round"] for r in rows] == [
        i // (3 * probe_every) for i in range(6)
    ]
    for row in rows:
        assert len(row["study_norm_gain_vs_constant"]) == 4
        assert row["norm_gain_vs_constant"] == pytest.approx(
            np.mean(list(row["study_norm_gain_vs_constant"].values()))
        )
        assert ("teacher/rmst/padded_gain_vs_constant" in row) == (
            row["step"] % probe_every == 0
        )
    assert 0 < sum(r["n_anchor_replay"] for r in rows) < 24
    for i in range(1, state["rounds"] + 1):
        log = json.loads((teach / f"update_{i:03d}.json").read_text())
        for obs in log["observations"]:
            scores = obs["after"]
            assert np.shape(scores["gain_vs_constant"]) == (3, 8)
            np.testing.assert_allclose(
                scores["gain_vs_constant"],
                np.subtract(scores["constant_mse"], scores["cate_mse"]),
            )
            assert obs["reward"] == pytest.approx(
                np.mean(list(obs["component_rewards"].values()))
            )
            row = rows[obs["step"] - 1]
            assert row["training_prior_sha256"] == policy_payload(log["prior"]).sha256
            assert sum(obs["counts"]["effects"].values()) == sum(
                4 - r["n_anchor_replay"]
                for r in rows[obs["window_start"] - 1 : obs["step"]]
            )
            assert row["n_needle_eligible"] == 4
    assert (
        rows[-1]["training_prior_sha256"]
        == hashlib.sha256((teach / "trained_prior.json").read_bytes()).hexdigest()
    )
