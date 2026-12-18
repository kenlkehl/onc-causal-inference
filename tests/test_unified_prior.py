"""The unified generator's statistical and training contracts."""

import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from causal_programs.unified import UnifiedPrior, binary_arms, draw_mechanism, render
from oci.tabular_pfn.presets import get_preset
from oci.tabular_pfn.prior import (
    PriorConfig,
    convert_study_outcome,
    sample_tabular_study,
)
from oci.tabular_pfn.program_prior import (
    LibraryError,
    load_library,
    sample_library_program,
    sample_small_p_monitor_study,
)
from oci.tabular_pfn.unified_audit import profile
from oci.tabular_pfn.unified_challenge import matched_studies
from oci.tabular_pfn.unified_prior import sample_unified_study

PRIOR = PriorConfig(**get_preset("SparseTabularCausalPFN_unified")["prior"])
LIB = load_library(PRIOR.library_path)
BINARY = replace(PRIOR, continuous_outcome_prob=0.0, survival_outcome_prob=0.0)
CONTINUOUS = replace(BINARY, continuous_outcome_prob=1.0)
RMST = replace(BINARY, survival_outcome_prob=1.0)


def _tail_prior(**changes):
    config = {**LIB.raw["rate_tails"], **changes}
    return UnifiedPrior.parse({**LIB.raw, "rate_tails": config}, LIB.path, "test")


@pytest.mark.parametrize(
    "bad",
    [
        {"minority_range": [0, 0.12]},
        {"minority_range": [0.1, 0.05]},
        {"minority_range": [0.1, 0.5]},
        {"min_expected_arm": 0},
        {"binary_baseline_probability": 1.1},
        {"propensity_probability": -0.1},
        {"unknown": 1},
    ],
)
def test_invalid_rate_tails(bad):
    with pytest.raises(ValueError, match="rate_tails"):
        _tail_prior(**bad)


def test_rate_tails_independent_and_legacy_replay():
    old = load_library(LIB.path.with_name("unified_v2.json"))
    x = np.random.default_rng(18).normal(size=(512, 8))
    # Isolate the change in rate tails. The v4 manifest also changes the clinical population.
    v3 = load_library(LIB.path.with_name("unified_v3.json"))
    def tail(**overrides):
        return UnifiedPrior.parse({**v3.raw, "rate_tails": {**v3.raw["rate_tails"], **overrides}}, v3.path, "test")
    disabled = tail(propensity_probability=0, binary_baseline_probability=0)
    assignment = tail(propensity_probability=1, binary_baseline_probability=0)
    outcomes = tail(propensity_probability=0, binary_baseline_probability=1)
    for seed in range(10):
        ref, same, tx, risk = [
            render(draw_mechanism(lib, seed, x), "binary")
            for lib in (old, disabled, assignment, outcomes)
        ]
        for key in ("t", "y", "true_propensity", "true_y0", "true_y1", "true_ite"):
            np.testing.assert_array_equal(same[key], ref[key])
        for key in ("true_y0", "true_y1", "true_ite"):
            np.testing.assert_array_equal(tx[key], ref[key])
        for key in ("t", "true_propensity"):
            np.testing.assert_array_equal(risk[key], ref[key])
        assert "propensity_band" not in ref["meta"]
        assert "binary_baseline_band" not in ref["meta"]


def test_tail_targets_survive_retries_and_do_not_select_on_labels():
    both = _tail_prior(propensity_probability=1, binary_baseline_probability=1)
    x = np.random.default_rng(17).normal(size=(1024, 5))
    pairs = set()
    retries = Counter()
    for seed in range(48):
        m = draw_mechanism(both, seed, x)
        e = render(m, "binary")
        info = e["meta"]
        pairs.add((info["propensity_band"], info["binary_baseline_band"]))
        for key, band, target in (
            ("true_propensity", "propensity_band", "target_prevalence"),
            ("true_y0", "binary_baseline_band", "target_baseline_risk"),
        ):
            rate = info[target]
            assert 0.01 <= min(rate, 1 - rate) <= 0.12
            assert info[band] == ("low" if rate < 0.5 else "high")
            assert np.mean(e[key]) == pytest.approx(rate, abs=2e-7)
        assert np.all((e["true_y1"] > 0) & (e["true_y1"] < 1))
        for axis, signal in info["signals"].items():
            retries[axis] += signal["attempts"] > 1
            assert signal["missed"] == (signal["value"] < signal["floor"])
        # The treatment labels follow the original independent Bernoulli draw.
        u = np.random.default_rng([seed, 18]).random(len(x))
        np.testing.assert_array_equal(m.t, u < m.propensity)
        if info["randomized"]:
            assert np.ptp(m.propensity) == 0
    assert len(pairs) == 4
    assert retries["baseline"] and retries["propensity"]


def test_small_sample_tail_budget_and_audit():
    forced = _tail_prior(propensity_probability=1)
    for n in (48, 128):
        m = draw_mechanism(forced, 27, np.arange(n)[:, None])
        if n == 48:
            assert m.meta["propensity_band"] == "size_limited"
            assert 0.12 <= m.propensity.mean() <= 0.88
        else:
            assert min(m.propensity.sum(), (1 - m.propensity).sum()) >= 8
    audit = profile(BINARY, studies=40, patients=256, seed=42, single_draws=0)
    for key in ("treatment", "binary_untreated"):
        rates = audit["rates"][key]
        assert rates["patients"]["total"] == 40 * 256
        assert sum(rates["draws"].values()) == 40
        assert rates["draws"]["low"] > 0 and rates["draws"]["high"] > 0
    assert audit["rates"]["observed_smaller_arm"]["empty"] == 0


def test_schema_and_provenance(tmp_path):
    path = tmp_path / "candidate.json"
    for mutation in (
        {"grammar": {}},
        {"strengths": {"weak": 1.0}},
        {"max_attempts": 0},
        {"support_mean": 0},
        {"binary_margin": [0.01, 0.8]},
        {"widths": [[1, 10, 0.4], [10, 40, 0.6]]},
    ):
        path.write_text(json.dumps({**LIB.raw, **mutation}))
        with pytest.raises(LibraryError):
            load_library(path, use_cache=False)
    with pytest.raises(LibraryError, match="record_sampler"):
        sample_library_program(LIB, np.random.default_rng())
    episode = sample_small_p_monitor_study(91, 200, library=LIB, prior=RMST)
    assert episode["meta"]["p"] <= 5 and episode["meta"]["monitor"] == "small_p"
    assert (
        episode["meta"]["outcome_type"] == "rmst"
        and episode["meta"]["library_sha256"] == LIB.sha256
    )


@pytest.mark.parametrize("prior", [BINARY, CONTINUOUS, RMST])
def test_distractor_perturbations_are_actually_paired(prior):
    for seed in range(12):
        base = sample_tabular_study(seed, 128, prior=prior, num_features=2)
        wide = sample_unified_study(
            seed, 128, prior=prior, library=LIB, num_features=2, extra_features=150
        )
        for key in ("true_y0", "true_y1", "true_ite", "true_propensity", "y", "t"):
            np.testing.assert_array_equal(base[key], wide[key])
        if prior == RMST:
            np.testing.assert_array_equal(base["event"], wide["event"])
            assert 0 <= base["y"].min() <= base["y"].max() <= 1
        assert (wide["roles"] > 0).sum() == (base["roles"] > 0).sum()
        np.testing.assert_array_equal(np.isnan(wide["X"]), wide["M"])
        for group in ("t", "y", "tau"):
            np.testing.assert_array_equal(
                wide["X"][:, wide["meta"]["support"][group]],
                base["X"][:, base["meta"]["support"][group]],
            )
        json.dumps(wide["meta"], allow_nan=False)


def test_constant_binary_links_and_impossible_effects():
    p0 = np.array([0.2, 0.6])
    for scale in ("rd", "rr", "odds"):
        p1 = binary_arms(p0, 0.0, 0.1, scale)
        np.testing.assert_allclose((p1 - p0).mean(), 0.1, atol=1e-8)
        if scale == "rd":
            np.testing.assert_allclose(p1 - p0, 0.1)
        elif scale == "rr":
            np.testing.assert_allclose(p1 - p0, [0.05, 0.15])
        else:
            ratio = p1 / (1 - p1) / (p0 / (1 - p0))
            np.testing.assert_allclose(ratio[0], ratio[1])
    with pytest.raises(ValueError, match="infeasible"):
        binary_arms(p0, 0.0, 0.45, "rd")
    with pytest.raises(ValueError, match="infeasible"):
        binary_arms(p0, 0.0, 0.35, "rr")


def test_structural_roles_and_nulls_across_outcomes():
    x = np.tile([[0.0], [1.0]], (100, 1))
    for seed in range(24):
        controls = {}
        for effect in ("zero", "constant", "varying", "reversal"):
            m = draw_mechanism(LIB, seed, x, effect=effect)
            assert (m.roles[0] in (4, 5)) == (effect in ("varying", "reversal"))
            for outcome in ("binary", "continuous", "rmst"):
                e = render(m, outcome, censor_score=x[:, 0])
                assert np.isfinite(e["y"]).all()
                np.testing.assert_allclose(
                    e["true_ite"], e["true_y1"] - e["true_y0"], atol=1e-5
                )
                if effect == "zero":
                    assert not e["true_ite"].any()
                    controls[outcome] = e
                for key in ("t", "true_y0", "true_propensity"):
                    np.testing.assert_array_equal(controls[outcome][key], e[key])
                if effect == "reversal" and outcome != "rmst":
                    assert e["true_ite"].min() < 0 < e["true_ite"].max()
                if effect == "varying" and outcome != "rmst":
                    assert not e["meta"]["sign_change"] and e["meta"]["effect_sd"] > 0
                if outcome == "rmst" and effect == "constant":
                    assert e["meta"]["rmst"]["effect_structure"] == "homogeneous"
                if (
                    outcome == "binary"
                    and effect == "constant"
                    and not m.meta["flat_baseline"]
                    and e["meta"]["treatment_scale"] == "rr"
                ):
                    assert (
                        e["meta"]["structural_constant"] and e["meta"]["effect_sd"] > 0
                    )


def test_oracle_signal_guards_and_shortcut_regression():
    cells = Counter()
    values = []
    for seed in range(420):
        e = sample_tabular_study(seed, 160, num_features=1, prior=BINARY)
        m = e["meta"]
        for axis, metric in m["signals"].items():
            assert 1 <= metric["attempts"] <= LIB.raw["max_attempts"]
            assert metric["missed"] == (metric["value"] < metric["floor"])
            vector = e[
                {
                    "propensity": "true_propensity",
                    "baseline": "true_y0",
                    "effect": "true_ite",
                }[axis]
            ]
            expected = (
                abs(vector.mean())
                if metric["metric"] == "absolute_mean"
                else vector.std()
            )
            np.testing.assert_allclose(expected, metric["value"], atol=1e-6)
            cells[axis, metric["band"]] += 1
            cells["misses"] += metric["missed"]
            cells["retries"] += metric["attempts"] > 1
        if not m["structural_constant"]:
            values.append(m["effect_sd"])
        other = sample_tabular_study(seed, 160, num_features=30, prior=BINARY)
        for key in (
            "requested_structure",
            "treatment_scale",
            "missingness",
            "target_prevalence",
        ):
            assert m[key] == other["meta"][key]
    assert all(
        cells[axis, b] > 10
        for axis in ("baseline", "propensity", "effect")
        for b in ("weak", "regular", "strong", "exempt")
    )
    assert cells["retries"] > cells["misses"] > 0
    assert np.median(values) > 0.02
    report = profile(PRIOR, studies=30, patients=128, seed=73001, single_draws=600)
    json.dumps(report, allow_nan=False)
    probe = report["single_nonzero"]
    assert probe["distinct_pairs"] > 30 and probe["largest_repeat"] < 6
    assert set(probe["contrast_direction"]) == {"higher", "lower", "similar"}


def test_record_worker_uses_native_scores_with_no_oracle_in_patient_rows():
    from oci.longitudinal.multimodal_pfn import _mixed_episode_worker
    from oci.longitudinal.multimodal_pfn_presets import get_preset as mm_preset

    cfg = mm_preset("MultimodalTabularPFN_unified")["train"]
    assert (
        cfg["prior_library"] == PRIOR.library_path
        and cfg["stream_b_library_prob"] == 1.0
    )
    _, rows, prov = _mixed_episode_worker(
        (
            "multimodal_presence",
            None,
            9,
            3,
            48,
            1,
            None,
            False,
            (str(LIB.path), LIB.sha256),
            1.0,
            True,
            1.0,
        )
    )
    assert prov["presence_role_mode"] == "unified" and "library_fallback" not in prov
    assert not any("_unified" in row for row in rows)
    t = np.array([r["treatment_indicator"] for r in rows])
    for endpoint in ("continuous", "rmst"):
        score = np.arange(len(rows), dtype=float)
        native = render(prov["_unified"], endpoint, censor_score=score)
        e = convert_study_outcome(
            {"t": t, "_unified": prov["_unified"]},
            endpoint,
            np.random.default_rng(9),
            censor_score=score,
        )
        for k in ("t", "true_y0", "true_y1", "y"):
            np.testing.assert_array_equal(e[k], native[k])
        with pytest.raises(ValueError, match="treatment draw"):
            convert_study_outcome(
                {"t": 1 - t, "_unified": prov["_unified"]},
                endpoint,
                np.random.default_rng(1),
            )


@pytest.mark.parametrize("sign", [-1, 1])
def test_independent_matched_challenge(sign):
    seen = {}
    for s in matched_studies(5, 100, 40, sign=sign):
        np.testing.assert_allclose(
            s["true_ite"].mean(), 0.0 if s["law"] == "zero" else 0.1 * sign, atol=1e-9
        )
        if s["law"] == "reversal":
            assert s["true_ite"].min() < 0 < s["true_ite"].max()
        key = s["law"], s["endpoint"]
        if key in seen:
            for name in ("true_y0", "t", "y", "true_ite"):
                np.testing.assert_array_equal(seen[key][name], s[name])
        seen[key] = s
    assert len(seen) == 17


def test_unified_training_handoff_and_resume(tmp_path, monkeypatch):
    import torch

    from oci.longitudinal.multimodal_pfn import train_multimodal_pfn
    from oci.tabular_pfn import unified_prior
    from oci.tabular_pfn.training import run_tabular_training
    from tests.test_multi_outcome_and_hints import _small_multi_cfg
    from tests.test_multimodal_programs import _common_kwargs, _tiny_setup

    backbone, _ = _tiny_setup(tmp_path)
    run = tmp_path / "tab"
    cfg = _small_multi_cfg(
        study_layers=1,
        bins=17,
        enable_rmst=True,
        rmst_full_support=True,
        ridge_precision="mixed",
        attention_precision="fp32_eval",
    )
    args = {
        "run_dir": run,
        "steps": 2,
        "device": "cpu",
        "cfg": cfg,
        "prior": RMST,
        "min_context_size": 60,
        "context_size": 80,
        "query_size": 16,
        "grad_accum_steps": 2,
        "save_every": 1,
        "eval_every": 0,
    }
    run_tabular_training(**args, stop_at_step=1)
    run_tabular_training(**args, resume=True)
    checkpoint = torch.load(
        run / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    assert (
        checkpoint["settings"]["unified_generator_sha256"]
        == unified_prior.generator_hashes()
    )
    rows = [json.loads(r) for r in (run / "metrics.jsonl").read_text().splitlines()]
    assert all(r["n_rmst"] == 2 and "n_signal_effect_missed" in r for r in rows)
    mm_args = _common_kwargs(
        tmp_path / "mm",
        run,
        backbone,
        multimodal_prob=0.5,
        stream_b_library_prob=1.0,
        stream_b_tabular_prob=1.0,
        use_informative_presence_stream=True,
        prior_library=LIB.path,
    )
    train_multimodal_pfn(**mm_args)
    mm = torch.load(
        tmp_path / "mm" / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    assert (
        mm["settings"]["unified_generator_sha256"]
        == checkpoint["settings"]["unified_generator_sha256"]
    )
    monkeypatch.setattr(
        unified_prior, "generator_hashes", lambda: {"unified.py": "changed"}
    )
    with pytest.raises(ValueError, match="generator code changed"):
        run_tabular_training(**{**args, "steps": 3}, resume=True)
