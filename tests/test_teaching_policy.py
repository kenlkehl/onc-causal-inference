"""Contracts for stochastic study selection, sparse draws and online PFN training."""

import hashlib
import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from oci.tabular_pfn.cli import main
from oci.tabular_pfn.policy_feedback import feedback_study
from oci.tabular_pfn.presets import get_preset
from oci.tabular_pfn.prior import PriorConfig, sample_tabular_study
from oci.tabular_pfn.program_prior import library_small_p_fractions, load_library
from oci.tabular_pfn.teaching import (
    DEFAULT_CONFIG,
    TeachingConfig,
    choices,
    improve,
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
    on = policy_payload({**LIB.raw, "needle_probability": 1.0})
    off = policy_payload({**LIB.raw, "needle_probability": 0.0})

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
        assert not np.array_equal(a["x"], feedback_study(CONFIG, 411, endpoint)["x"])
        if endpoint != "continuous":
            assert (a["means"] >= 0).all() and (a["means"] <= 1).all()


def test_reinforce_assigns_credit_and_respects_kl_visits_and_floors():
    raw = LIB.raw
    observations = []
    for i in range(100):
        counts = {k: dict.fromkeys(p, 0) for k, p in probabilities(raw).items()}
        is_needle = i % 4 == 0
        counts["needle_probability"]["on" if is_needle else "off"] += 1
        observations.append({"counts": counts, "advantage": 0.5 if is_needle else -0.5})
    assert improve(raw, raw, observations[:20], CONFIG)[0] == raw
    increased, report = improve(raw, raw, observations, CONFIG)
    assert 0 < report["kl"] <= CONFIG.kl_limit
    assert increased["needle_probability"] > raw["needle_probability"]
    assert {k for k in raw if raw[k] != increased[k]} == {"needle_probability"}
    for o in observations:
        o["advantage"] *= -1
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
    frozen = policy_payload({**raw, "needle_probability": 0.0}).raw
    assert improve(frozen, frozen, observations, CONFIG)[0] == frozen


def test_adaptive_resume_prefetch_and_snapshot(tmp_path):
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
            round_steps=3,
            probe_every=1,
            context=48,
            queries=12,
            max_width=12,
            cases_per_endpoint=2,
            min_signal=0.0,
            min_visits=1,
        )
    )
    run = tmp_path / "resumed"
    run_tabular_training(run_dir=run, outer_loop=policy, stop_at_step=2, **args)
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
    assert state["rounds"] == 2 and not state["observations"]
    for k, v in a["weights"].items():
        torch.testing.assert_close(v, b["weights"][k], rtol=0, atol=0)
    teach = run / "teaching"
    assert json.loads((teach / "current.json").read_text()) == state["current"]
    assert (teach / "trained_prior.json").read_bytes() == (
        teach / "prior_001.json"
    ).read_bytes()
    rows = [json.loads(r) for r in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["teacher_round"] for r in rows] == [0] * 3 + [1] * 3
    assert 0 < sum(r["n_anchor_replay"] for r in rows) < 24
    for i in (1, 2):
        log = json.loads((teach / f"update_{i:03d}.json").read_text())
        for obs in log["observations"]:
            row = rows[obs["step"] - 1]
            assert row["training_prior_sha256"] == policy_payload(log["prior"]).sha256
            assert sum(obs["counts"]["effects"].values()) == 4 - row["n_anchor_replay"]
            assert row["n_needle_eligible"] == 4
    assert (
        rows[-1]["training_prior_sha256"]
        == hashlib.sha256((teach / "trained_prior.json").read_bytes()).hexdigest()
    )
