"""``library optimize`` (:mod:`oci.rounds.optimizer`) and its trusted side in :mod:`oci.rounds.cli`.

Libraries are built from the bundled default grammar and example program, never from a round's
library. The unit tests drive the pipeline with a fake profiler whose measures are functions of
grammar parameters (coverage mode, a supported weakness, overlapping tags, an inconclusive
weakness, no change, a failing control); the end-to-end tests export a bundle from a fake
repository, run the worker as a subprocess with the real profiler at tiny settings, check that
the decision does not depend on the job count, verify the run (and its tampered copies), and
freeze the proposal with the profile audit mocked.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

import causal_programs as cp
from oci.evaluation.sealed import SealedLog
from oci.rounds import cli, state
from oci.rounds import optimizer as opt
from oci.rounds import profile as pr
from oci.rounds import report as reports
from oci.rounds.config import RoundsEnv, RoundsError

REPO = Path(__file__).resolve().parents[1]
POLICY = json.loads((REPO / pr.POLICY_PATH).read_text())
BUCKETS = [[1, 1], [2, 2], [3, 5], [6, 10], [11, 30], [31, 100], [101, None]]
DOCUMENTED = ["age", "ecog", "ldh", "ses_barrier_score"]
COMPARATOR = "causal_forest_raw_x"
MODEL = "stcpfn_r01"
SUMMARY_SHA = "ab" * 32


# ---------------------------------------------------------------------------
# Fixture builders


def default_grammar() -> dict:
    return json.loads(cp.DEFAULT_GRAMMAR_PATH.read_text())


def example_program(tag: str, **targets) -> dict:
    prog = json.loads((cp.EXAMPLES_DIR / "one_confounder_one_modifier.json").read_text())
    prog["targets"].update(targets)
    prog["meta"] = {"tag": tag}
    return prog


def record_program(tag: str = "interaction", columns=("ecog", "ldh", "ses_barrier_score"),
                   regime: str = "crossover") -> dict:
    t, y, e = columns
    requires = sorted(set(columns))
    return {"schema": "causal_program_v1", "kind": "record", "cell": "primary",
            "requires": [{"name": r, "heavy_tailed": True} if r == "ldh" else r for r in requires],
            "treatment": {"op": "col", "name": t}, "outcome": {"op": "col", "name": y},
            "effect": {"op": "col", "name": e}, "link": "logit",
            "targets": {"treat_rate": 0.4, "control_risk": 0.3, "regime": regime, "effect_size": 0.3},
            "meta": {"tag": tag}}


def previous_library(*, named_weight: float = 0.2, legacy_weight: float = 0.3, stream_c: dict | None = None) -> dict:
    grammar = default_grammar()
    grammar["macros"].append({"name": "named_fixture_program", "weight": named_weight,
                              "program": example_program("few-variables")})
    grammar["macros"].append({"name": "legacy:sparse_oci", "weight": legacy_weight})
    raw = {"schema": "prior_library_v1", "round": 1, "name": "fixture", "grammar": grammar,
           "small_p": {"p_le_5": 0.1, "p_le_10": 0.2}, "stream_b": {"library_prob": 0.5}}
    if stream_c is not None:
        raw["stream_c"] = stream_c
    return raw


def unit_policy(**optimizer_over) -> dict:
    """The bundled policy with one coverage target the fake measures can move and one guardrail."""

    policy = copy.deepcopy(POLICY)
    policy["targets"] = {"grammar.ge4_inputs": {"band": [0.3, 0.45], "tolerance": 0.05}}
    policy["guardrails"] = {"cost.mean_nodes": {"max_ratio": 2.0}}
    for key, value in optimizer_over.items():
        policy["optimizer"][key] = value
    return policy


def settings_list(n: int, *, sets: int = 2) -> list[dict]:
    base = replace(pr.ProfileSettings(), grammar_draws=n)
    names = ["exploration"] + [f"confirmation:{k}" for k in range(1, sets + 1)]
    return [pr._jsonable(asdict(base.with_policy(POLICY, seed_set=name))) for name in names]


def feedback_entry(tag: str, *, kind: str = "forest_rmse", source: str = "tabular", model: str = MODEL,
                   lo: float = 0.01, hi: float = 0.05, programs: int = 8, prefix: str | None = "tag") -> dict:
    comparison = COMPARATOR if kind == "forest_rmse" else "stcpfn_r00"
    return {"source": source, "model": model, "group_prefix": prefix, "group_value": tag if prefix else None,
            "kind": kind, "comparison": comparison, "mean": (lo + hi) / 2, "program_ci_low": lo,
            "program_ci_high": hi, "independent_programs": programs,
            "too_small": programs < reports.MIN_FEEDBACK_PROGRAMS}


def feedback(entries, round_number: int = 1) -> dict:
    return reports.validate_feedback({"schema": reports.FEEDBACK_SCHEMA, "round": round_number, "split": "test",
                                      "summary_sha256": SUMMARY_SHA, "entries": list(entries)})


def fake_cache(tmp: Path, columns=DOCUMENTED) -> Path:
    cache = tmp / "rich_cache"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "manifest.json").write_text(json.dumps({"documented_columns": list(columns)}))
    return cache


def tabular_preset() -> dict:
    return {"name": "SparseTabularCausalPFN_programs_round02", "kind": "round", "definitive": True,
            "intended": "SparseTabularCausalPFN_programs_round02", "sha256": "0" * 64, "prior": {},
            "run": {"min_context_size": 80, "context_size": 300, "query_size": 16}}


def write_plugin(directory: Path, stem: str) -> tuple[Path, str]:
    directory.mkdir(parents=True, exist_ok=True)
    source = ("from causal_programs.expr import OpSpec\n"
              "OPS_EXTRA = {'cubed': OpSpec('cubed', 1, (), lambda z: z ** 3, 'cube')}\n")
    (directory / f"{stem}.py").write_text(source)
    return directory, f"plugin.{stem}.cubed"


def plugin_program(op: str, tag: str = "threshold-rule") -> dict:
    prog = example_program(tag, control_risk=0.2)
    prog["outcome"] = {"op": op, "arg": prog["outcome"]}
    return prog


def folded_entry(spec: dict, *, kind: str | None = None, tag: str | None = None, split: str = "test",
                 plugin_ops=(), sha: str | None = None) -> dict:
    return {"spec_sha256": sha or cp.program_sha256(spec), "split": split, "kind": kind or spec["kind"],
            "tag": tag or spec["meta"]["tag"], "dl_bucket": "dl_low", "p_bucket": "p_2",
            "plugin_ops": list(plugin_ops)}


def make_bundle(tmp: Path, *, previous: dict | None = None, policy: dict | None = None, entries=(),
                folded=(), specs: dict | None = None, plugins=(), probes=None, rich_prob: float = 0.3,
                settings: list | None = None, cache_columns=DOCUMENTED, name: str = "bundle") -> opt.Bundle:
    """An input bundle written with :func:`oci.rounds.optimizer.write_bundle` and loaded back."""

    previous = previous if previous is not None else previous_library()
    policy = policy if policy is not None else unit_policy()
    prev_bytes = json.dumps(previous).encode()
    index = json.dumps({"round": 1, "specs": list(folded)}, indent=1, sort_keys=True).encode()
    cache = fake_cache(tmp / f"{name}_cache", cache_columns)
    mm = {"name": "MultimodalTabularPFN_programs_round01", "kind": "fallback", "definitive": False,
          "intended": "MultimodalTabularPFN_programs_round02", "sha256": "1" * 64, "rich_prob": rich_prob,
          "rich_cache_dir": str(cache)}
    rich = ({"manifest_sha256": hashlib.sha256((cache / "manifest.json").read_bytes()).hexdigest(),
             "documented_columns": list(cache_columns)} if rich_prob > 0 else None)
    out = tmp / name
    opt.write_bundle(out, round_number=2, previous_bytes=prev_bytes,
                     previous_frozen_sha256=hashlib.sha256(prev_bytes).hexdigest(),
                     previous_path="benchmarks/prior_rounds/library/round_01.json",
                     policy_bytes=json.dumps(policy, indent=1).encode(), feedback=feedback(entries),
                     folded_index_bytes=index,
                     folded_specs={k: json.dumps(v).encode() for k, v in (specs or {}).items()},
                     folded_ledger_sha256=hashlib.sha256(index).hexdigest(), plugins=list(plugins), probes=probes,
                     presets={"tabular": tabular_preset(), "multimodal": mm}, rich_cache=rich, p_buckets=BUCKETS,
                     settings=settings or settings_list(20000))
    return opt.load_bundle(out)


# ---------------------------------------------------------------------------
# The fake profiler


def fake_measures(grammar: dict) -> dict[str, float]:
    weights = {r["name"]: float(r["weight"]) for r in grammar["regimes"]}
    complex_share = weights["complex"] / sum(weights.values())
    ops = grammar["base"]["expressions"]["op_alpha"]
    inter = sum(float(ops[k]) for k in ("mul", "min", "max", "ratio")) / sum(float(v) for v in ops.values())
    return {"ge4_inputs": 0.1 + 0.5 * complex_share, "interaction_op": 0.1 + 0.6 * inter, "one_input": 0.3,
            "substantial_crossover": 0.1}


def top_level(raw: dict) -> dict[str, float]:
    macros = raw["grammar"].get("macros") or []
    g = float(raw["grammar"].get("grammar_weight", 1.0))
    named = sum(float(m["weight"]) for m in macros if "program" in m)
    legacy = sum(float(m["weight"]) for m in macros if "program" not in m)
    total = g + named + legacy
    return {"grammar": g / total, "named": named / total, "legacy": legacy / total}


class FakeProfiler:
    """Profiles whose shares are :func:`fake_measures` of the library's grammar at the settings'
    draw count (``tweak(stage, label, raw, measures)`` may change them)."""

    def __init__(self, tweak=None):
        self.tweak = tweak
        self.calls: list[tuple[str, str]] = []
        self.locks: list = []

    def profile(self, stage, label, raw, settings, skip):
        self.calls.append((stage, label))
        n = int(settings.grammar_draws)
        m = fake_measures(raw["grammar"])
        if self.tweak is not None:
            m = self.tweak(stage, label, raw, m)

        def share(value):
            return pr.share(round(value * n), n)

        return {"grammar": {"headline": {"ge4_inputs": share(m["ge4_inputs"]), "one_input": share(m["one_input"]),
                                         "substantial_crossover": share(m["substantial_crossover"])},
                            "events": {"interaction_op": share(m["interaction_op"])},
                            "effective": {"headline": {}}, "structure": {"nodes_mean": 10.0}},
                "library": {"top_level": top_level(raw)}, "multimodal_preset": {"rich_prob": 0.0},
                "skipped": sorted(skip)}

    def lock(self, finalists):
        self.locks.append(("finalists", finalists["lock_sha256"]))

    def lock_set(self, k, finalists):
        self.locks.append((k, finalists["lock_sha256"]))


def run_fake(b: opt.Bundle, tweak=None) -> tuple[dict, FakeProfiler]:
    prof = FakeProfiler(tweak)
    result = opt.run_pipeline(b, prof)
    return result, prof


# ---------------------------------------------------------------------------
# Policy and grammar parameters


def test_bundled_policy_optimizer_block_validates():
    policy, sha = pr.load_policy(REPO / pr.POLICY_PATH)
    assert policy["optimizer"]["applies_from_round"] == 2 and len(sha) == 64
    events = {e for e in pr.tag_event_map(policy).values() if e}
    assert set(policy["optimizer"]["event_specs"]) == events
    space = opt.parameter_space(default_grammar(), policy, list(policy["optimizer"]["parameter_groups"]))
    assert space["parameters"] and not [a for a in space["absent"] if a["path"].startswith("base.")]


@pytest.mark.parametrize("mutate,match", [
    (lambda o, p: o.update(extra=1), "unknown"),
    (lambda o, p: o["search"].update(factors=[0.8, 2.5]), "factors"),
    (lambda o, p: o["search"].update(factors=[1.0]), "factor of 1"),
    (lambda o, p: o["event_specs"].pop("events.threshold"), "event"),
    (lambda o, p: o["parameter_groups"]["link"].append({"path": "base.roles.modifier.c", "kind": "beta"}), "beta"),
    (lambda o, p: o["parameter_groups"]["link"].append({"path": "base.link.logit", "kind": "weight"}), "listed with kinds"),
    (lambda o, p: o["confirmation"].update(seed_sets=1), "seed_sets"),
    (lambda o, p: p["replay"]["split"].update(exact_replay=0.4), "sum to 1"),
    (lambda o, p: p["replay"].update(variants_per_program=3), "variants_per_program"),
    (lambda o, p: p["replay"].update(record_program_prob=0.5), "record_program_prob"),
    (lambda o, p: p["replay"].update(total_mass=1.0), "below 1"),
    (lambda o, p: o["parameter_groups"]["link"].append({"path": "base.roles.modifier.a", "kind": "beta",
                                                        "hold_fixed": ["b"]}), "probability-vector"),
    (lambda o, p: o["parameter_groups"]["effect_regime"][0].update(hold_fixed=["crossover"]), "own entry"),
    (lambda o, p: o["parameter_groups"]["effect_regime"][0].update(hold_fixed=["null", "null"]), "distinct"),
    (lambda o, p: o["parameter_groups"]["link"].append({"path": "base.effect_regime.crossover",
                                                        "kind": "probability"}), "different hold_fixed"),
    (lambda o, p: o["event_specs"]["events.threshold"].update(functional_direction="same"),
     "without a functional"),
    (lambda o, p: o["event_specs"]["events.threshold"].update(functional="effective.any_ge4"), "'same' or 'opposite'"),
    (lambda o, p: o["confirmation"].update(event_rule="per_set_newcombe"), "pooled_newcombe"),
    (lambda o, p: p["seeds"]["confirmation"][1].update(seed=p["seeds"]["confirmation"][0]["seed"]),
     "pairwise distinct"),
    (lambda o, p: p["seeds"]["confirmation"][2].update(mixture_seed=p["seeds"]["exploration"]["mixture_seed"]),
     "pairwise distinct"),
    (lambda o, p: o["probes"].update(tolerances={"cate_rmse": {"min": 0.5, "max": 0.1}}), "min exceeds max"),
])
def test_optimizer_block_rejects_bad_fields(mutate, match):
    policy = copy.deepcopy(POLICY)
    mutate(policy["optimizer"], policy)
    with pytest.raises(pr.ProfileError, match=match):
        pr.validate_optimizer(policy)


def test_parameter_changes_renormalize_probabilities_and_respect_bounds():
    grammar = default_grammar()
    policy = unit_policy()
    space = opt.parameter_space(grammar, policy, ["effect_regime", "regime_weights", "heavy_tail", "effect_roles"])
    by_path = {p["path"]: p for p in space["parameters"]}
    new, records = opt.apply_changes(grammar, by_path, [("base.effect_regime.crossover", 1.25)],
                                     policy["optimizer"]["bounds"])
    regime = new["base"]["effect_regime"]
    assert abs(sum(regime.values()) - 1.0) < 1e-5 and regime["crossover"] > grammar["base"]["effect_regime"]["crossover"]
    assert records[0]["path"] == "base.effect_regime.crossover" and records[0]["factor"] == pytest.approx(1.25)
    # Regime weights scale one regime; overrides of other regimes are untouched.
    new, _ = opt.apply_changes(grammar, by_path, [("regimes.complex.weight", 1.25)], policy["optimizer"]["bounds"])
    assert opt.effective_value(new, "regimes.complex.weight") == pytest.approx(0.25)
    assert opt.effective_value(new, "regimes.medium.roles.modifier.b") == 2.0
    # A beta parameter set in a regime override changes only that regime.
    new, _ = opt.apply_changes(grammar, by_path, [("regimes.medium.roles.modifier.b", 0.8)],
                               policy["optimizer"]["bounds"])
    assert opt.effective_value(new, "regimes.medium.roles.modifier.b") == pytest.approx(1.6)
    assert opt.effective_value(new, "base.roles.modifier.b") == 1.5
    # A regime without its own value gets an override; the others keep inheriting the base.
    new, _ = opt.apply_changes(grammar, by_path, [("regimes.simple.roles.modifier.b", 0.8)],
                               policy["optimizer"]["bounds"])
    assert new["regimes"][0]["roles"] == {"modifier": {"b": pytest.approx(1.2)}}
    assert opt.effective_value(new, "regimes.simple.roles.modifier.a") == 3.0
    assert opt.effective_value(new, "base.roles.modifier.b") == 1.5
    with pytest.raises(Exception, match="bound"):
        opt.apply_changes(grammar, by_path, [("regimes.simple.roles.modifier.b", 2.5)], policy["optimizer"]["bounds"])


def test_factors_apply_to_round_one_values_and_never_compound():
    grammar = default_grammar()
    policy = unit_policy()
    groups = policy["optimizer"]["parameter_groups"]
    groups["effect_roles"].append({"path": "base.roles.modifier.b", "kind": "beta"})
    groups["link"].append({"path": "regimes.medium.link.cloglog", "kind": "probability"})
    space = opt.parameter_space(grammar, policy, ["interaction_ops", "effect_roles", "link"])
    by_path = {p["path"]: p for p in space["parameters"]}
    bounds = policy["optimizer"]["bounds"]
    # A base scalar and an inheriting regime's value both scale round N-1's value.
    new, records = opt.apply_changes(grammar, by_path, [("base.roles.modifier.b", 1.25),
                                                        ("regimes.simple.roles.modifier.b", 1.25)], bounds)
    assert opt.effective_value(new, "regimes.simple.roles.modifier.b") == pytest.approx(1.875)
    assert [r["value"] for r in records] == [pytest.approx(1.875), pytest.approx(1.875)]
    mul_base, mul_medium = "base.expressions.op_alpha.mul", "regimes.medium.expressions.op_alpha.mul"
    new, _ = opt.apply_changes(grammar, by_path, [(mul_base, 1.25), (mul_medium, 1.25)], bounds)
    assert opt.effective_value(new, mul_medium) == pytest.approx(opt.effective_value(new, mul_base)) == 0.625
    # The same for a probability vector the medium regime inherits from the base.
    new, _ = opt.apply_changes(grammar, by_path, [("base.link.cloglog", 1.25), ("regimes.medium.link.cloglog", 1.25)],
                               bounds)
    assert opt.effective_value(new, "regimes.medium.link") == pytest.approx(new["base"]["link"])
    # Entries of one vector are applied together and renormalized once: the order does not matter and
    # each record holds the final value.
    pair = [("base.link.cloglog", 1.25), ("base.link.probit", 0.8)]
    one, rec_one = opt.apply_changes(grammar, by_path, pair, bounds)
    two, rec_two = opt.apply_changes(grammar, by_path, pair[::-1], bounds)
    assert one == two
    final, before = one["base"]["link"], grammar["base"]["link"]
    assert {r["path"]: r["value"] for r in rec_one} == {r["path"]: r["value"] for r in rec_two} == {
        "base.link.cloglog": final["cloglog"], "base.link.probit": final["probit"]}
    assert rec_one[0]["effective_factor"] == pytest.approx(final["cloglog"] / before["cloglog"])
    assert rec_one[0]["renormalized"] == ["base.link.logit", "base.link.rd"]
    assert abs(sum(final.values()) - 1.0) < 1e-5


def test_crossover_proposals_hold_the_null_share_fixed():
    grammar = default_grammar()
    space = opt.parameter_space(grammar, POLICY, ["effect_regime"])
    by_path = {p["path"]: p for p in space["parameters"]}
    assert by_path["base.effect_regime.crossover"]["hold_fixed"] == ["null"]
    before = grammar["base"]["effect_regime"]
    for factor in (1.25, 1.5625, 0.8):
        new, (record,) = opt.apply_changes(grammar, by_path, [("base.effect_regime.crossover", factor)],
                                           POLICY["optimizer"]["bounds"])
        vec = new["base"]["effect_regime"]
        assert vec["null"] == before["null"] and abs(sum(vec.values()) - 1.0) < 1e-5
        assert (vec["crossover"] > before["crossover"]) == (factor > 1)
        assert record["held_fixed"] == ["base.effect_regime.null"]
        assert record["renormalized"] == ["base.effect_regime.benefit", "base.effect_regime.harm"]


def test_change_size_treats_reciprocal_factors_alike_and_ties_rank_by_score():
    assert opt.change_size([("a", 0.8)]) == opt.change_size([("a", 1.25)])
    assert opt.change_size([("a", 0.8), ("b", 1.25)]) == opt.change_size([("a", 1.25), ("b", 1.25)])
    items = [{"label": "down", "score": 1.2, "size": opt.change_size([("a", 0.8)]), "content_sha256": "0"},
             {"label": "up", "score": 1.0, "size": opt.change_size([("a", 1.25)]), "content_sha256": "f"}]
    assert [i["label"] for i in opt.tie_order(items, "score", 0.25)] == ["up", "down"]


def test_policy_paths_are_live_in_the_round_one_library_and_shadowed_changes_are_no_proposals():
    lib = json.loads((REPO / "benchmarks" / "prior_rounds" / "library" / "round_01.json").read_text())
    g = lib["grammar"]
    space = opt.parameter_space(g, POLICY, list(POLICY["optimizer"]["parameter_groups"]))
    assert space["parameters"] and not [a for a in space["absent"] if a["reason"] == "shadowed in every regime"]
    # Every regime of round 1 overrides the roles, so the base roles are never read.
    assert opt.shadowed(g, "base.roles.modifier.b") and opt.shadowed(g, "base.roles.confounder.b")
    assert not opt.shadowed(default_grammar(), "base.roles.modifier.b")  # its simple regime inherits them
    assert not opt.shadowed(g, "regimes.medium.roles.modifier.b")
    changed = copy.deepcopy(lib)
    changed["grammar"]["base"]["roles"]["modifier"]["b"] *= 1.25
    assert opt.library_content_sha256(changed) != opt.library_content_sha256(lib)
    assert opt.sampling_sha256(changed) == opt.sampling_sha256(lib)
    live = copy.deepcopy(lib)
    opt.set_value(live["grammar"], "regimes.simple.roles.modifier.b",
                  1.25 * opt.effective_value(g, "regimes.simple.roles.modifier.b"))
    assert opt.sampling_sha256(live) != opt.sampling_sha256(lib)
    # A policy group naming a shadowed base path reports it instead of searching it.
    policy = copy.deepcopy(POLICY)
    policy["optimizer"]["parameter_groups"]["effect_roles"].append({"path": "base.roles.modifier.b", "kind": "beta"})
    space = opt.parameter_space(g, policy, ["effect_roles"])
    assert {"path": "base.roles.modifier.b", "kind": "beta", "groups": ["effect_roles"],
            "reason": "shadowed in every regime"} in space["absent"]


def test_screening_keeps_the_layers_a_searched_goal_needs():
    assert opt.screen_skip(["grammar.ge4_inputs", "events.interaction_op"]) == opt.SCREEN_SKIP
    assert opt.screen_skip(["mixture.p_le_5"]) == ("realized", "stream_b", "stream_c")
    assert opt.screen_skip(["realized.n300.overlap_any"]) == ("stream_b", "stream_c")
    assert opt.screen_skip(["stream_c.bound_rate"]) == ("mixture", "realized", "stream_b")


def test_required_gain_lets_a_step_that_fully_reaches_its_goal_qualify():
    policy = unit_policy()
    steps = opt.step_labels(policy)
    smallest = min(steps, key=lambda item: item[1])
    goals = {"steps": {label: {"grammar.ge4_inputs": {"goal": 0.2 + step, "baseline": 0.2, "tolerance": 0.05,
                                                      "direction": "increase"}} for label, step in steps}}
    # Reaching the smallest step's goal is worth step / tolerance (0.02 / 0.05 = 0.4 < min_gain 0.5).
    assert opt.required_gain(goals, policy, "coverage", ["grammar.ge4_inputs"]) == pytest.approx(
        min(policy["optimizer"]["objective"]["min_gain"], 0.5 * smallest[1] / 0.05))
    # A goal capped at the band boundary counts only its capped move.
    capped = copy.deepcopy(goals)
    capped["steps"][smallest[0]]["grammar.ge4_inputs"]["goal"] = 0.205
    assert opt.required_gain(capped, policy, "coverage", ["grammar.ge4_inputs"]) == pytest.approx(0.05)
    # Measures the search cannot move do not lower it.
    assert opt.required_gain(capped, policy, "coverage", []) == policy["optimizer"]["objective"]["min_gain"]


def test_confirmation_pools_event_draws_and_averages_the_gain():
    event = {"event": "events.interaction_op", "direction": "increase"}

    def row(kc, kk, n, gain, reasons=()):
        return {"reasons": list(reasons), "gain": gain,
                "events": {event["event"]: {"candidate": {"k": kc, "n": n}, "control": {"k": kk, "n": n}}}}

    # Each set alone is too small for a Newcombe interval to exclude zero; pooled, it does.
    small = [row(60, 45, 200, 0.6) for _ in range(3)]
    alone = pr.supported_change(pr.share(60, 200), pr.share(45, 200), "increase")
    assert not alone["supported"]
    result = opt.confirm(small, "feedback", [event], 0.4)
    assert result["qualifies"] and result["events"][event["event"]]["supported"]
    assert result["events"][event["event"]]["candidate"]["n"] == 600
    # The mean gain must reach the required gain; every set's own checks still apply.
    assert "gain_below_required" in opt.confirm([row(60, 45, 200, 0.2)] * 3, "feedback", [event], 0.4)["reasons"]
    failing = [*small[:2], row(60, 45, 200, 0.6, reasons=["event_not_improved:events.interaction_op"])]
    assert opt.confirm(failing, "feedback", [event], 0.4)["reasons"] == [
        "set_3:event_not_improved:events.interaction_op"]
    assert opt.confirm([row(46, 45, 200, 0.6)] * 3, "feedback", [event], 0.4)["reasons"] == [
        "event_not_supported:events.interaction_op"]


# ---------------------------------------------------------------------------
# Replay


def test_replay_control_keeps_grammar_and_legacy_and_sets_the_named_mass(tmp_path):
    grammar_before = default_grammar()
    tab_a = example_program("interaction", treat_rate=0.5)
    tab_b = example_program("interaction", treat_rate=0.6)
    tab_c = example_program("threshold-rule", control_risk=0.4)
    duplicate = example_program("few-variables")  # the previous library's named program
    rec = record_program()
    undocumented = record_program(columns=("ecog", "ldh", "column_nobody_documents"))
    folded = [folded_entry(p) for p in (tab_a, tab_b, tab_c, duplicate, rec, undocumented)]
    specs = {e["spec_sha256"]: p for e, p in zip(folded, (tab_a, tab_b, tab_c, duplicate, rec, undocumented))}
    b = make_bundle(tmp_path, folded=folded, specs=specs)
    replay = opt.build_replay(b)
    lib = replay["library"]
    by_sha = {r["spec_sha256"]: r for r in replay["dispositions"]}
    assert by_sha[cp.program_sha256(duplicate)]["disposition"] == "excluded_with_reason"
    assert "duplicate" in by_sha[cp.program_sha256(duplicate)]["reason"]
    assert by_sha[cp.program_sha256(rec)]["disposition"] == "stream_c_record_program"
    deferred = by_sha[cp.program_sha256(undocumented)]
    assert deferred["disposition"] == "deferred_stream_c" and deferred["columns"] == ["column_nobody_documents"]
    assert replay["counts"]["replayed_named"] == 3
    # Grammar (apart from the named macros) and legacy weights are round N-1's.
    base_grammar = {k: v for k, v in lib["grammar"].items() if k != "macros"}
    assert base_grammar == {k: v for k, v in grammar_before.items() if k != "macros"}
    legacy = [m for m in lib["grammar"]["macros"] if "program" not in m]
    assert legacy == [{"name": "legacy:sparse_oci", "weight": 0.3}]
    # The named group's top-level probability is replay.total_mass.
    assert top_level(lib)["named"] == pytest.approx(POLICY["replay"]["total_mass"])
    named = {m["name"]: m for m in lib["grammar"]["macros"] if "program" in m}
    assert not any(m["program"]["kind"] == "record" for m in named.values())
    total = sum(m["weight"] for m in named.values())
    parts = {"original_named": 0.0, "exact_replay": 0.0, "fresh_variants": 0.0}
    family: dict[tuple[str, str], float] = {}
    for m in named.values():
        part = opt._part_of(m["program"])
        parts[part] += m["weight"] / total
        family[(part, m["program"]["meta"]["tag"])] = family.get((part, m["program"]["meta"]["tag"]), 0.0) + \
            m["weight"] / total
    assert parts == pytest.approx(POLICY["replay"]["split"])
    # Within a part, each tag family gets an equal share (two interaction replays share one).
    assert family[("exact_replay", "interaction")] == pytest.approx(family[("exact_replay", "threshold-rule")])
    # Record programs only in stream_c, at record_program_prob.
    sc = lib["stream_c"]
    assert sc["record_program_prob"] == POLICY["replay"]["record_program_prob"]
    assert {e["program"]["kind"] for e in sc["record_programs"]} == {"record"}
    assert sum(e["weight"] for e in sc["record_programs"]) == pytest.approx(1.0)
    # Exact replays and variants carry provenance; variants have new hashes.
    for m in named.values():
        prov = m["program"]["meta"].get("provenance")
        if m["name"].startswith("replay_"):
            assert prov["transform"] == "exact" and cp.program_sha256(m["program"]) == prov["source_sha256"]
        if m["name"].startswith("variant_"):
            assert prov["transform"] in POLICY["replay"]["variant_transforms"] and isinstance(prov["seed"], int)
            assert cp.program_sha256(m["program"]) != prov["source_sha256"]
    # The control is a valid training library and deterministic.
    assert opt.build_replay(make_bundle(tmp_path, folded=folded, specs=specs, name="again"))["library"] == lib
    assert lib["round"] == 2 and lib["name"] == "programs_round02"


def test_replay_excludes_mismatched_hashes_missing_specs_and_unsafe_plugins(tmp_path):
    good = example_program("interaction", treat_rate=0.5)
    other = example_program("interaction", treat_rate=0.55)
    missing = example_program("interaction", treat_rate=0.65)
    plugin_dir, op = write_plugin(tmp_path / "burned" / "plugins" / "p1", "opt_unit_ops_a")
    cp.load_plugins(plugin_dir)
    with_plugin = plugin_program(op)
    undeclared = plugin_program(op, tag="nonmonotone-modifier")
    undeclared["targets"]["treat_rate"] = 0.3
    tampered_dir, op_b = write_plugin(tmp_path / "burned" / "plugins" / "p2", "opt_unit_ops_b")
    cp.load_plugins(tampered_dir)
    tampered = plugin_program(op_b, tag="interaction")
    folded = [folded_entry(good), folded_entry(other, sha="f" * 64), folded_entry(missing),
              folded_entry(with_plugin, plugin_ops=[op]), folded_entry(undeclared, plugin_ops=[op]),
              folded_entry(tampered, plugin_ops=[op_b])]
    specs = {folded[0]["spec_sha256"]: good, "f" * 64: other, folded[3]["spec_sha256"]: with_plugin,
             folded[4]["spec_sha256"]: undeclared, folded[5]["spec_sha256"]: tampered}
    plugins = [{"canonical_dir": "../burned/round_01/plugins/" + folded[3]["spec_sha256"], "source_dir": plugin_dir,
                "source": "folded", "spec_sha256": folded[3]["spec_sha256"]},
               {"canonical_dir": "../burned/round_01/plugins/" + folded[5]["spec_sha256"],
                "source_dir": tampered_dir, "source": "folded", "spec_sha256": folded[5]["spec_sha256"]}]
    b = make_bundle(tmp_path, folded=folded, specs=specs, plugins=plugins)
    # A plugin file changed after the export: its hash no longer matches.
    bundle_copy = next(p for p in b.plugins if p["spec_sha256"] == folded[5]["spec_sha256"])["bundle_dir"]
    (bundle_copy / "opt_unit_ops_b.py").write_text("OPS_EXTRA = {}\n")
    b = opt.load_bundle(b.root)
    opt.register_plugins(b)
    replay = opt.build_replay(b)
    by_sha = {r["spec_sha256"]: r for r in replay["dispositions"]}
    assert by_sha[folded[0]["spec_sha256"]]["disposition"] == "replayed_named"
    assert "differs" in by_sha["f" * 64]["reason"]
    assert "missing" in by_sha[folded[2]["spec_sha256"]]["reason"]
    assert by_sha[folded[3]["spec_sha256"]]["disposition"] == "replayed_named"
    assert "undeclared plugin" in by_sha[folded[4]["spec_sha256"]]["reason"]
    assert by_sha[folded[5]["spec_sha256"]]["reason"] == "plugin hash mismatch"
    assert len(replay["dispositions"]) == len(folded)
    assert {e["dir"] for e in replay["library"]["plugins"]} == {plugins[0]["canonical_dir"]}


def test_unsupported_variants_are_flagged_never_invented(tmp_path):
    null_spec = example_program("null-effect", regime="null", treat_rate=0.45)
    policy = unit_policy()
    policy["replay"]["variants_per_program"] = 2
    folded = [folded_entry(null_spec)]
    b = make_bundle(tmp_path, folded=folded, specs={folded[0]["spec_sha256"]: null_spec}, policy=policy)
    replay = opt.build_replay(b)
    row = replay["dispositions"][0]
    assert row["disposition"] == "replayed_named" and len(row["variants"]) == 1
    assert row["variants"][0]["transform"] == "target_grid_step"
    assert replay["unsupported_variants"][0]["missing"] == 1
    assert "no sign to swap" in replay["unsupported_variants"][0]["tried"][0]["reason"]


def test_inactive_stream_c_defers_record_specs(tmp_path):
    rec = record_program()
    folded = [folded_entry(rec)]
    b = make_bundle(tmp_path, folded=folded, specs={folded[0]["spec_sha256"]: rec}, rich_prob=0.0)
    replay = opt.build_replay(b)
    assert replay["dispositions"][0]["disposition"] == "deferred_stream_c"
    assert "inactive" in replay["dispositions"][0]["reason"]
    assert replay["record"]["programs"] == 0


def _plugin_dir(directory: Path, stem: str, body: str) -> tuple[Path, str]:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{stem}.py").write_text("from causal_programs.expr import OpSpec\n"
                                          f"OPS_EXTRA = {{'cubed': OpSpec('cubed', 1, (), lambda z: {body}, 'cube')}}\n")
    return directory, f"plugin.{stem}.cubed"


def _sha_with(directory: Path, program: dict) -> str:
    """A plugin program's canonical hash (its operators registered only while hashing)."""

    ops = cp.load_plugins(directory)
    try:
        return cp.program_sha256(program)
    finally:
        cp.unload_plugins(ops)


def test_folded_plugins_load_one_spec_at_a_time_and_are_released(tmp_path):
    from causal_programs.expr import OPS

    dir_a, op = _plugin_dir(tmp_path / "burned" / "plugins" / "a", "opt_scope_ops", "z ** 3")
    dir_b, op_b = _plugin_dir(tmp_path / "burned" / "plugins" / "b", "opt_scope_ops", "z * z * z")  # same name
    assert op == op_b and op not in OPS
    first = plugin_program(op)
    second = plugin_program(op, tag="interaction")
    second["targets"]["treat_rate"] = 0.6
    sha_a, sha_b = _sha_with(dir_a, first), _sha_with(dir_b, second)
    assert sha_a != sha_b
    # A spec that uses another folded spec's operator without declaring a plugin, hashed after spec A
    # (folded specs are checked in hash order) so that the operator is registered when it is checked.
    stray, sha_stray = None, ""
    for rate in (0.31, 0.32, 0.33, 0.34, 0.35, 0.36, 0.37, 0.38):
        stray = plugin_program(op, tag="nonmonotone-modifier")
        stray["targets"]["treat_rate"] = rate
        sha_stray = _sha_with(dir_a, stray)
        if sha_stray > sha_a:
            break
    assert sha_stray > sha_a
    folded = [folded_entry(first, plugin_ops=[op], sha=sha_a), folded_entry(second, plugin_ops=[op], sha=sha_b),
              folded_entry(stray, sha=sha_stray)]
    specs = {sha_a: first, sha_b: second, sha_stray: stray}
    plugins = [{"canonical_dir": "../burned/round_01/plugins/" + sha, "source_dir": d, "source": "folded",
                "spec_sha256": sha} for sha, d in ((sha_a, dir_a), (sha_b, dir_b))]
    b = make_bundle(tmp_path, folded=folded, specs=specs, plugins=plugins)
    opt.register_plugins(b)
    assert op not in OPS  # folded plugins are not registered up front
    try:
        replay = opt.build_replay(b)
    finally:
        opt.release_plugins(b)
    assert op not in OPS and b.held_ops == []
    by_sha = {r["spec_sha256"]: r for r in replay["dispositions"]}
    loaded, collided = (sha_a, sha_b) if sha_a < sha_b else (sha_b, sha_a)
    assert by_sha[loaded]["disposition"] == "replayed_named"
    assert by_sha[collided]["disposition"] == "excluded_with_reason"
    assert "collides" in by_sha[collided]["reason"]
    assert by_sha[sha_stray]["disposition"] == "excluded_with_reason"
    assert "outside its own plugin directory" in by_sha[sha_stray]["reason"]  # checked after `loaded`
    assert [e["dir"] for e in replay["library"]["plugins"]] == ["../burned/round_01/plugins/" + loaded]
    # The whole pipeline leaves the registry as it found it.
    run_fake(opt.load_bundle(b.root))
    assert op not in OPS


def test_carried_record_programs_are_checked_and_an_inactive_stream_c_is_kept(tmp_path):
    kept = record_program()
    dropped = record_program(columns=("ecog", "ldh", "column_dropped_from_cache"))
    secondary = record_program(tag="threshold-rule", regime="benefit")
    secondary["cell"] = "secondary_positivity"
    stream_c = {"record_program_prob": 0.4,
                "record_programs": [{"name": "kept_rec", "weight": 0.5, "program": kept},
                                    {"name": "dropped_rec", "weight": 0.5, "program": dropped}]}
    folded = [folded_entry(secondary)]
    specs = {folded[0]["spec_sha256"]: secondary}
    b = make_bundle(tmp_path, previous=previous_library(stream_c=stream_c), folded=folded, specs=specs)
    replay = opt.build_replay(b)
    carried = {r["name"]: r for r in replay["record"]["carried"]}
    assert carried["kept_rec"]["disposition"] == "carried"
    assert carried["dropped_rec"]["disposition"] == "deferred_stream_c"
    assert carried["dropped_rec"]["columns"] == ["column_dropped_from_cache"]
    assert [e["name"] for e in replay["library"]["stream_c"]["record_programs"]] == ["kept_rec"]
    row = replay["dispositions"][0]
    assert row["disposition"] == "excluded_with_reason" and row["reason"] == "not a primary-cell program"
    # With Stream C inactive the previous section is carried unchanged.
    b = make_bundle(tmp_path, previous=previous_library(stream_c=stream_c), rich_prob=0.0, name="inactive")
    replay = opt.build_replay(b)
    assert replay["library"]["stream_c"] == stream_c
    assert replay["record"]["record_program_prob"] == 0.4


# ---------------------------------------------------------------------------
# Weaknesses


def test_signal_selection_keeps_sources_apart_and_explains_every_signal(tmp_path):
    entries = [
        feedback_entry("interaction", lo=0.02),                                  # selected
        feedback_entry("interaction", model="stcpfn_alt_r01", lo=0.01),            # same event, weaker
        feedback_entry("interaction", source="heldout", model="mmpfn_r01", lo=0.05),  # records-only
        feedback_entry("crossover", lo=0.03),                                    # selected (overlapping groups)
        feedback_entry("threshold-rule", lo=-0.01),                              # interval spans zero
        feedback_entry("rare-subgroup", lo=0.04),                                # unmeasured event
        feedback_entry("made-up-family", lo=0.04),                               # unmapped
        feedback_entry("informative-missingness", programs=3),                   # too few programs
        feedback_entry("interaction", kind="G1", lo=-0.05, hi=-0.01),            # regression
        feedback_entry("all", prefix=None),                                      # source aggregate
    ]
    b = make_bundle(tmp_path, entries=entries)
    metrics = {"events.interaction_op": 0.2, "grammar.substantial_crossover": 0.1, "events.threshold": 0.2,
               "events.missing_read": 0.1}
    sel = opt.select_signals(b, metrics, lambda groups: True)
    assert sel["mode"] == "feedback"
    assert [(s["event"], s["tag"]) for s in sel["selected"]] == [("grammar.substantial_crossover", "crossover"),
                                                                 ("events.interaction_op", "interaction")]
    assert all(s.get("reason") for s in sel["signals"])
    reasons = " | ".join(s["reason"] for s in sel["signals"])
    for phrase in ("duplicate event", "records-only", "includes zero", "unmeasured event", "unmapped tag",
                   "fewer than 5 independent programs", "regression", "source-level aggregate"):
        assert phrase in reasons
    assert len(sel["regressions"]) == 1
    items = {r["item"] for r in sel["review"]}
    assert {"records_only_weakness", "unmeasured_event", "unmapped_tag", "checkpoint_regression",
            "probes_missing"} <= items


def test_already_common_and_unsearchable_events_are_flagged(tmp_path):
    b = make_bundle(tmp_path, entries=[feedback_entry("interaction"), feedback_entry("null-effect", lo=0.02)])
    sel = opt.select_signals(b, {"events.interaction_op": 0.7, "grammar.intended_null": 0.1}, lambda g: True)
    assert sel["mode"] == "coverage" and not sel["selected"]
    items = {r["item"] for r in sel["review"]}
    assert {"already_common_event", "no_parameter_group"} <= items


def test_probe_failures_rank_first_and_missing_tolerances_are_flagged(tmp_path):
    probes = {"schema": pr.PROBE_SCHEMA, "round": 1, "protocol": {"simulator": "fixture"},
              "results": [{"source": "tabular", "model": MODEL, "tag": "crossover", "metric": "cate_rmse",
                           "value": v, "simulator": "fixture", "seed": s} for s, v in ((1, 0.4), (3, 0.5))]}
    b = make_bundle(tmp_path, entries=[feedback_entry("interaction", lo=0.05)], probes=probes)
    sel = opt.select_signals(b, {"events.interaction_op": 0.2, "grammar.substantial_crossover": 0.1}, lambda g: True)
    assert {r["item"] for r in sel["review"]} >= {"missing_probe_tolerances"}
    assert [s["event"] for s in sel["selected"]] == ["events.interaction_op"]
    policy = unit_policy(probes={"schema": pr.PROBE_SCHEMA, "tolerances": {"cate_rmse": {"max": 0.3}}})
    b = make_bundle(tmp_path, entries=[feedback_entry("interaction", lo=0.05)], probes=probes, policy=policy,
                    name="with_tolerances")
    sel = opt.select_signals(b, {"events.interaction_op": 0.2, "grammar.substantial_crossover": 0.1}, lambda g: True)
    assert [s["event"] for s in sel["selected"]] == ["grammar.substantial_crossover", "events.interaction_op"]
    with pytest.raises(opt.OptimizerInputError, match="exactly the keys"):
        opt.validate_probes({**probes, "cohorts": []})
    # Results from different simulators are separate signals, never one pooled mean.
    mixed = copy.deepcopy(probes)
    mixed["results"][1]["simulator"] = "other_fixture"
    b = make_bundle(tmp_path, entries=[feedback_entry("interaction", lo=0.05)], probes=mixed, policy=policy,
                    name="two_simulators")
    sel = opt.select_signals(b, {"events.interaction_op": 0.2, "grammar.substantial_crossover": 0.1}, lambda g: True)
    probe_signals = [s for s in sel["signals"] if s["kind"] == "probe"]
    assert sorted(s["simulator"] for s in probe_signals) == ["fixture", "other_fixture"]
    assert all(s["seeds"] == 1 for s in probe_signals)


# ---------------------------------------------------------------------------
# The pipeline with the fake profiler


def test_coverage_round_moves_a_missed_target_toward_its_band(tmp_path):
    b = make_bundle(tmp_path)
    result, prof = run_fake(b)
    d = result["decision"]
    assert d["mode"] == "coverage" and d["outcome"] == "adopt_candidate"
    assert d["freeze_ready"] and not d["freeze_blockers"]
    changed = {c["path"] for c in d["winner"]["changes"]}
    assert changed and changed <= {p["path"] for p in d["parameter_space"]["parameters"]}
    win = fake_measures(result["library"]["grammar"])["ge4_inputs"]
    assert win > fake_measures(b.previous["grammar"])["ge4_inputs"]
    # Finalists are locked before any confirmation profile, each set's lock before its profiles.
    first_conf = next(i for i, (stage, _) in enumerate(prof.calls) if stage.startswith("confirmation_"))
    assert prof.locks[0][0] == "finalists" and prof.locks[1][0] == 1
    assert all(stage in ("exploration", "screening") for stage, _ in prof.calls[:first_conf])
    assert d["lock"]["lock_sha256"] == opt.sha256_obj({k: v for k, v in d["lock"].items() if k != "lock_sha256"})
    for c in d["confirmation"]:
        assert c["finalists"][d["winner"]["label"]]["qualifies"]
    # Deterministic: the same bundle gives the same decision bytes.
    again, _ = run_fake(opt.load_bundle(b.root))
    assert opt.decision_bytes(again["decision"]) == opt.decision_bytes(d)


class MixtureProfiler(FakeProfiler):
    """A fake profiler whose profiles carry the mixture layer unless it is skipped."""

    def profile(self, stage, label, raw, settings, skip):
        out = super().profile(stage, label, raw, settings, skip)
        if "mixture" not in skip:
            out["mixture"] = {"p": {"p_le_5": pr.share(100, 1000), "p_le_10": pr.share(200, 1000)}}
        self.skips = getattr(self, "skips", []) + [(stage, tuple(skip))]
        return out


def test_coverage_screening_ranks_on_the_goals_a_screening_profile_has(tmp_path):
    policy = unit_policy()
    policy["targets"]["mixture.p_le_5"] = {"band": [0.3, 0.5], "tolerance": 0.05}  # missed, no parameter group
    b = make_bundle(tmp_path, policy=policy)
    prof = MixtureProfiler()
    d = opt.run_pipeline(b, prof)["decision"]
    assert d["mode"] == "coverage" and d["outcome"] == "adopt_candidate"
    assert d["search"]["screen_skip"] == list(opt.SCREEN_SKIP)
    assert d["search"]["unscreened_goals"] == ["mixture.p_le_5"]
    assert all(skip == opt.SCREEN_SKIP for stage, skip in prof.skips if stage == "screening")
    assert fake_measures(opt.run_pipeline(opt.load_bundle(b.root), MixtureProfiler())["library"]["grammar"])[
        "ge4_inputs"] > fake_measures(b.previous["grammar"])["ge4_inputs"]


def test_supported_weakness_is_adopted_with_newcombe_support(tmp_path):
    b = make_bundle(tmp_path, entries=[feedback_entry("interaction", lo=0.02)])
    result, _ = run_fake(b)
    d = result["decision"]
    assert d["mode"] == "feedback" and d["outcome"] == "adopt_candidate"
    assert [s["event"] for s in d["selected"]] == ["events.interaction_op"]
    goal = d["goals"]["common"]["events.interaction_op"]
    assert goal["goal"] == pytest.approx(goal["baseline"] + 0.05)
    for c in d["confirmation"]:
        row = c["finalists"][d["winner"]["label"]]
        assert row["qualifies"] and row["gain"] > 0 and row["events"]["events.interaction_op"]["diff"] > 0
    pooled = d["confirmation_pooled"][d["winner"]["label"]]
    assert pooled["qualifies"] and pooled["events"]["events.interaction_op"]["supported"]
    assert pooled["mean_gain"] >= d["required_gain"] == pooled["required_gain"]
    assert d["required_gain"] <= POLICY["optimizer"]["objective"]["min_gain"]
    assert {c["path"] for c in d["winner"]["changes"]} <= {p["path"] for p in d["parameter_space"]["parameters"]}


def test_two_overlapping_tags_share_one_search(tmp_path):
    def tweak(stage, label, raw, m):
        ops = raw["grammar"]["base"]["expressions"]["op_alpha"]
        return {**m, "substantial_crossover": 0.1 + 0.1 * float(ops["mul"])}

    b = make_bundle(tmp_path, entries=[feedback_entry("interaction", lo=0.02), feedback_entry("crossover", lo=0.03)])
    result, _ = run_fake(b, tweak)
    d = result["decision"]
    assert {s["event"] for s in d["selected"]} == {"events.interaction_op", "grammar.substantial_crossover"}
    groups = {g for p in d["parameter_space"]["parameters"] for g in p["groups"]}
    assert {"interaction_ops", "effect_roles", "effect_regime"} <= groups
    assert set(d["goals"]["common"]) == {"events.interaction_op", "grammar.substantial_crossover"}


def test_inconclusive_weakness_keeps_the_control(tmp_path):
    b = make_bundle(tmp_path, entries=[feedback_entry("interaction", lo=0.02)], settings=settings_list(200))
    result, _ = run_fake(b)
    d = result["decision"]
    assert d["mode"] == "feedback" and d["outcome"] == "keep_control"
    assert d["winner"]["label"] == opt.CONTROL and d["winner"]["changes"] == []
    assert {"item": "inconclusive_event", "event": "events.interaction_op"} in d["review"]
    assert opt.library_content_sha256(result["library"]) == d["control"]["library_sha256"]


def test_no_change_round_keeps_the_control_without_a_search(tmp_path):
    policy = unit_policy()
    policy["targets"] = {"grammar.ge4_inputs": {"band": [0.1, 0.45], "tolerance": 0.05}}
    b = make_bundle(tmp_path, policy=policy, entries=[feedback_entry("interaction", lo=-0.02)])
    result, prof = run_fake(b)
    d = result["decision"]
    assert d["mode"] == "coverage" and d["outcome"] == "keep_control"
    assert d["search"] == {"performed": False, "reason": "every standing target is inside its band"}
    assert not any(stage.startswith("confirmation_") for stage, _ in prof.calls)


def test_a_control_that_fails_a_guardrail_stops_the_run(tmp_path):
    b = make_bundle(tmp_path, previous=previous_library(named_weight=2.0))
    result, prof = run_fake(b)
    d = result["decision"]
    assert d["outcome"] == "review_required" and not d["freeze_ready"]
    assert d["review"][0]["item"] == "replay_guardrail_failure"
    assert prof.calls == [("exploration", opt.BASELINE), ("exploration", opt.CONTROL)]


def test_tie_order_prefers_the_smaller_change_then_the_hash():
    items = [{"label": "a", "score": 1.0, "size": 0.5, "content_sha256": "b"},
             {"label": "b", "score": 1.1, "size": 0.1, "content_sha256": "c"},
             {"label": "c", "score": 1.1, "size": 0.1, "content_sha256": "a"},
             {"label": "d", "score": 3.0, "size": 0.0, "content_sha256": "0"}]
    assert [i["label"] for i in opt.tie_order(items, "score", 0.25)] == ["c", "b", "a", "d"]


# ---------------------------------------------------------------------------
# Feedback export


def test_feedback_export_holds_only_allowlisted_test_fields():
    methods = {"round": 1, "comparators": {"tabular": COMPARATOR},
               "methods": [{"name": MODEL, "source": "tabular", "fm": "sparse", "round": 1, "role": "model"},
                           {"name": "stcpfn_r00", "source": "tabular", "fm": "sparse", "round": 0, "role": "model"}]}
    diff = {"mean": 0.02, "program_ci_low": 0.01, "program_ci_high": 0.03, "independent_programs": 3,
            "programs": 3, "program_clusters": 40, "cohorts": ["r01/t/abc"]}
    summary = {"paired_differences": {"tabular": {f"forest_rmse:{MODEL}-{COMPARATOR}": diff},
                                      "tabular:tag:interaction": {f"forest_rmse:{MODEL}-{COMPARATOR}": diff,
                                                                  f"G1:{MODEL}-stcpfn_r00": diff},
                                      "tabular:tier:x": {f"forest_rmse:{MODEL}-{COMPARATOR}": diff}},
               "val_only": {"anything": 1}}
    data = reports.feedback_json(1, summary, methods)
    assert data["split"] == "test" and len(data["entries"]) == 3
    for entry in data["entries"]:
        assert set(entry) == set(reports.FEEDBACK_ENTRY_KEYS)
        # A program counts once whatever its draws, worlds, and contexts: 3 programs are too few.
        assert entry["too_small"] is True and entry["independent_programs"] == 3
    text = json.dumps(data)
    assert "r01/t/abc" not in text and "program_clusters" not in text and "tier" not in text
    # Only round N's test summary: never a validation or reserve summary, or another round's.
    labelled = reports.feedback_json(1, {**summary, "label": "prior_round_01_test"}, methods)
    assert labelled["entries"] == data["entries"]
    for label, extra, match in (("prior_round_01_val", {}, "test summary only"),
                                ("prior_reserve_round_01", {}, "test summary only"),
                                ("prior_round_02_test", {}, "not round 1"),
                                ("prior_round_01_test", {"round": 2}, "not round 1")):
        with pytest.raises(reports.FeedbackError, match=match):
            reports.feedback_json(1, {**summary, "label": label, **extra}, methods)


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d.update(split="val"), "test split"),
    (lambda d: d.update(extra=1), "exactly the keys"),
    (lambda d: d["entries"][0].update(cohort="r01/x"), "exactly the keys"),
    (lambda d: d["entries"][0].update(too_small=True), "too_small"),
    (lambda d: d["entries"][0].update(program_ci_low=0.9), "ordered"),
    (lambda d: d["entries"][0].update(model="has spaces and / slashes"), "identifier"),
    (lambda d: d["entries"].append(dict(d["entries"][0])), "repeats"),
    (lambda d: d["entries"][0].update(group_prefix="tier"), "group_prefix"),
])
def test_feedback_validator_is_strict(mutate, match):
    data = json.loads(json.dumps(feedback([feedback_entry("interaction")])))
    mutate(data)
    with pytest.raises(reports.FeedbackError, match=match):
        reports.validate_feedback(data)


# ---------------------------------------------------------------------------
# The worker boundary


def test_worker_module_never_imports_the_ledger_sealed_or_evaluation_modules():
    tree = ast.parse(opt.MODULE_PATH.read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported |= {f"{node.module}.{a.name}" for a in node.names}
    banned = set(opt.FORBIDDEN_MODULES) | {"oci.rounds.cli", "oci.rounds.barriers", "oci.rounds.methods"}
    assert not imported & banned
    code = ("import sys, oci.rounds.optimizer as o\n"
            "o.main(['verify', '--bundle', sys.argv[1], '--out', sys.argv[1]])\n"
            "print('LOADED=' + ','.join(sorted(m for m in sys.modules if m in o.FORBIDDEN_MODULES)))\n")
    env = {k: v for k, v in os.environ.items() if k not in opt.SCRUBBED_ENV}
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), *filter(None, [os.environ.get("PYTHONPATH")])])
    out = subprocess.run([sys.executable, "-c", code, str(REPO / "no_such_bundle")], env=env,
                         capture_output=True, text=True, timeout=300, check=False)
    assert "LOADED=\n" in out.stdout and "inputs: no inputs.json" in out.stdout


@pytest.mark.parametrize("var", opt.SCRUBBED_ENV)
def test_worker_refuses_to_start_with_the_sealed_root_or_workspace_set(var, tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in opt.SCRUBBED_ENV}
    env[var] = str(tmp_path / "x")
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), *filter(None, [os.environ.get("PYTHONPATH")])])
    out = subprocess.run([sys.executable, "-m", "oci.rounds.optimizer", "run", "--bundle", str(tmp_path),
                          "--out", str(tmp_path / "out")], env=env, capture_output=True, text=True, timeout=300,
                         check=False)
    assert out.returncode == 2 and f"refuses to start with {var}" in out.stderr
    assert not (tmp_path / "out").exists()


def test_trusted_side_scrubs_the_worker_environment(monkeypatch):
    monkeypatch.setenv("OCI_HELDOUT_ORACLE_ROOT", "/sealed")
    monkeypatch.setenv("OCI_ROUNDS_WORKSPACE", "/workspace")
    child = cli._worker_env()
    assert not set(opt.SCRUBBED_ENV) & set(child)
    assert child["PYTHONPATH"].split(os.pathsep)[0] == str(cli.CODE_ROOT)


def test_bundle_tampering_and_staleness_are_input_errors(tmp_path):
    b = make_bundle(tmp_path)
    (b.root / "policy.json").write_text((b.root / "policy.json").read_text() + " ")
    with pytest.raises(opt.OptimizerInputError, match="policy.json does not match"):
        opt.load_bundle(b.root)
    b = make_bundle(tmp_path, name="stale")
    inputs = json.loads((b.root / "inputs.json").read_text())
    inputs["code"]["optimizer_sha256"] = "0" * 64
    (b.root / "inputs.json").write_text(json.dumps(inputs))
    with pytest.raises(opt.OptimizerInputError, match="stale inputs"):
        opt.load_bundle(b.root)
    b = make_bundle(tmp_path, name="cache")
    (tmp_path / "cache_cache" / "rich_cache" / "manifest.json").write_text("{}")
    with pytest.raises(opt.OptimizerInputError, match="rich cache"):
        opt.load_bundle(b.root)


def test_override_records_are_checked():
    good = {"schema": opt.OVERRIDE_SCHEMA, "library_sha256": "a" * 64, "reason": "new family", "decided_by": "user"}
    assert opt.check_override(good, "a" * 64) == []
    assert opt.check_override(good, "b" * 64) == ["override names another library"]
    assert opt.check_override({**good, "reason": " "}, "a" * 64) == ["override reason must be a non-empty string"]
    assert "exactly the keys" in opt.check_override({**good, "extra": 1}, "a" * 64)[0]


# ---------------------------------------------------------------------------
# End to end: export, subprocess worker, verify, freeze


E2E_SETTINGS = replace(pr.ProfileSettings(), grammar_draws=60, rows=100, effective_draws=6, mixture_draws=8,
                       realized_draws=4, context_sizes=(80,), stream_b_episodes=0, stream_b_max_patients=60,
                       stream_c_episodes=2, stream_c_effective_episodes=1, stream_c_max_patients=200)


def e2e_policy() -> dict:
    policy = copy.deepcopy(POLICY)
    policy["targets"] = {"grammar.one_input": {"min": 0.6, "tolerance": 0.05}}
    policy["guardrails"] = {"cost.mean_nodes": {"max_ratio": 2.0}}
    policy["optimizer"]["search"].update(max_proposals_per_step=8, shortlist=1, joint_top=2)
    return policy


def e2e_settings(policy) -> list[dict]:
    return [pr._jsonable(asdict(E2E_SETTINGS.with_policy(policy, seed_set=name)))
            for name in ("exploration", "confirmation:1", "confirmation:2")]


def build_round_one(tmp: Path, rich_cache: Path) -> tuple[RoundsEnv, dict]:
    """A fake repository with round 1 frozen, unsealed, and folded, its test feedback exported."""

    repo = tmp / "repo"
    sealed_root = tmp / "sealed"
    sealed_root.mkdir(parents=True)
    (sealed_root / "SEALED").write_text("sealed\n")
    program = json.loads((REPO / "benchmarks" / "prior_rounds" / "program.json").read_text())
    program["novelty"] = dict(program["novelty"], quantile_samples=100)
    (repo / "benchmarks" / "prior_rounds").mkdir(parents=True)
    (repo / "benchmarks" / "prior_rounds" / "program.json").write_text(json.dumps(program, indent=1))
    policy = e2e_policy()
    (repo / pr.POLICY_PATH).write_text(json.dumps(policy, indent=1))
    env = RoundsEnv(repo_root=repo, sealed_root=sealed_root, heldout_input_root=tmp / "heldout",
                    git=lambda: {"commit": "c0ffee", "dirty": False}, tracked=lambda path: True)
    lib1 = env.library_path(1)
    lib1.parent.mkdir(parents=True)
    lib1.write_text(json.dumps(previous_library(), indent=1))
    state.log_event(env, "library_frozen", 1, library_sha256=hashlib.sha256(lib1.read_bytes()).hexdigest())
    state.log_event(env, "test_unsealed", 1, run_kind="prior_round_01_test")
    # The folded specs: a tabular replay, a duplicate, a record program, an undocumented one, a plugin spec.
    burned = env.burned_dir / "round_01"
    tab = example_program("interaction", treat_rate=0.5)
    duplicate = example_program("few-variables")
    rec = record_program()
    undocumented = record_program(columns=("ecog", "ldh", "column_nobody_documents"))
    entries, specs = [], {}
    for spec in (tab, duplicate, rec, undocumented):
        entry = folded_entry(spec)
        entries.append(entry)
        specs[entry["spec_sha256"]] = spec
    stage = tmp / "plugin_stage"
    _, op = write_plugin(stage, "opt_e2e_ops")
    cp.load_plugins(stage)
    plugged = plugin_program(op)
    entry = folded_entry(plugged, plugin_ops=[op])
    entries.append(entry)
    specs[entry["spec_sha256"]] = plugged
    shutil.copytree(stage, burned / "plugins" / entry["spec_sha256"])
    (burned / "specs").mkdir(parents=True)
    for sha, spec in specs.items():
        (burned / "specs" / f"{sha}.json").write_text(json.dumps(spec, indent=1, sort_keys=True) + "\n")
    index = (json.dumps({"round": 1, "specs": entries}, indent=1, sort_keys=True) + "\n").encode()
    (burned / "index.json").write_bytes(index)
    state.log_event(env, "folded", 1, specs=len(entries), index_sha256=hashlib.sha256(index).hexdigest())
    # The unsealed test summary and the typed feedback export.
    diff = {"mean": 0.02, "program_ci_low": -0.01, "program_ci_high": 0.05, "independent_programs": 3}
    summary = {"paired_differences": {"tabular:tag:interaction": {f"forest_rmse:{MODEL}-{COMPARATOR}": diff}}}
    report_path = env.split_dir(1, "test") / "unsealed" / "report.json"
    report_path.parent.mkdir(parents=True)
    report_path.write_text(json.dumps({"summary": summary}))
    methods = {"round": 1, "comparators": {"tabular": COMPARATOR},
               "methods": [{"name": MODEL, "source": "tabular", "fm": "sparse", "round": 1, "role": "model"}]}
    fb = cli.feedback_json_path(env, 1)
    fb.parent.mkdir(parents=True)
    fb.write_text(json.dumps(reports.feedback_json(1, summary, methods), indent=1, sort_keys=True) + "\n")
    return env, {"methods": methods, "policy": policy, "specs": specs, "entries": entries, "rich_cache": rich_cache}


def patch_presets(mp: pytest.MonkeyPatch, rich_cache: Path, policy: dict, methods: dict) -> None:
    from oci.longitudinal import multimodal_pfn_presets as mm_presets
    from oci.rounds import evaluation
    from oci.tabular_pfn import presets as tabular_presets

    mm_name = "MultimodalTabularPFN_programs_round01"
    preset = json.loads(json.dumps(mm_presets.PRESETS[mm_name]))
    preset["train"].update(rich_cache_dir=str(rich_cache), rich_min_context=40, rich_max_context=300,
                           rich_query_size=16)
    mp.setitem(mm_presets.PRESETS, mm_name, preset)
    mp.setitem(tabular_presets.PRESETS, "SparseTabularCausalPFN_programs_round02",
               tabular_presets.PRESETS["SparseTabularCausalPFN_programs_round01"])
    mp.setattr(pr, "standard_settings", lambda pol: e2e_settings(policy))
    mp.setattr(evaluation, "load_round_methods", lambda env, n: (methods, "0" * 64))


def _run(env, *args) -> int:
    return cli.main(["library", "optimize", "--round", "2", *args], env=env)


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    """Round 1 done in a fake repository and one `library optimize --round 2` run (the worker a
    subprocess with the real profiler)."""

    from tests import test_rounds_profile as trp

    tmp = tmp_path_factory.mktemp("optimize_e2e")
    cache = trp.write_rich_cache(tmp / "cache")
    env, info = build_round_one(tmp, cache)
    with pytest.MonkeyPatch.context() as mp:
        patch_presets(mp, cache, info["policy"], info["methods"])
        assert _run(env) == 0
        yield env, info, mp


def test_library_optimize_end_to_end(e2e, capsys):
    env, _info, _ = e2e
    folder = cli.candidates_dir(env, 2)
    decision = json.loads((folder / "decision.json").read_text())
    assert decision["mode"] == "coverage" and decision["outcome"] in ("adopt_candidate", "keep_control")
    counts = decision["replay"]["counts"]
    assert counts == {"replayed_named": 2, "tabular_analogue": 0, "stream_c_record_program": 1,
                      "deferred_stream_c": 1, "excluded_with_reason": 1}
    proposal = json.loads((folder / "proposal" / "round_02.json").read_text())
    assert opt.library_content_sha256(proposal) == decision["winner"]["library_sha256"]
    assert proposal["plugins"][0]["dir"].startswith("../burned/round_01/plugins/")
    patch = (folder / "proposal" / "round_02.patch").read_text()
    assert patch.startswith("diff --git a/benchmarks/prior_rounds/library/round_02.json")
    assert (folder / "finalists.json").is_file() == ("lock" in decision)
    assert (folder / "runtime.json").is_file() and "runtime" not in decision
    assert not env.library_path(2).exists()  # never writes the canonical library
    # The decision does not depend on the job count.
    first = (folder / "decision.json").read_bytes()
    capsys.readouterr()
    assert _run(env, "--fresh", "--jobs", "2") == 0
    out = capsys.readouterr().out
    assert (folder / "decision.json").read_bytes() == first
    assert json.loads((folder / "runtime.json").read_text())["jobs"] == 2
    assert "optimize decision_sha256=" in out and "optimize inputs round=2" in out
    # The console shows aggregates, hashes, and paths only: no tags, parameter paths, or columns.
    for secret in ("interaction", "few-variables", "base.", "regimes.", "column_nobody_documents", "ecog"):
        assert secret not in out
    # A rerun on current inputs reuses every profile.
    assert _run(env) == 0
    assert json.loads((folder / "runtime.json").read_text())["profiles_computed"] == 0
    assert (folder / "decision.json").read_bytes() == first
    capsys.readouterr()
    # --verify recomputes the decision read-only.
    before = sorted((p, p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file())
    assert _run(env, "--verify") == 0
    assert "optimize verify ok problems=0" in capsys.readouterr().out
    assert sorted((p, p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()) == before


def _expect_verify_failure(env, capsys, phrase):
    assert _run(env, "--verify") == 2
    captured = capsys.readouterr()
    assert phrase in captured.out, captured.out
    assert "does not verify" in captured.err


def test_verify_catches_tampering_substitution_missing_profiles_and_stale_inputs(e2e, capsys):
    env, _info, _ = e2e
    folder = cli.candidates_dir(env, 2)
    decision_path = folder / "decision.json"
    original = decision_path.read_bytes()
    try:
        data = json.loads(original)
        data["control"]["objective"]["total"] = 123.0  # a tampered score
        decision_path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        _expect_verify_failure(env, capsys, "decision.json differs")
    finally:
        decision_path.write_bytes(original)
    proposal = folder / "proposal" / "round_02.json"
    text = proposal.read_text()
    try:
        swapped = json.loads(text)
        swapped["grammar"]["regimes"][0]["weight"] = 0.9  # a substituted winner
        proposal.write_text(json.dumps(swapped, indent=2) + "\n")
        _expect_verify_failure(env, capsys, "proposal library differs")
    finally:
        proposal.write_text(text)
    victim = folder / "confirmation_2" / "control.json"
    saved = victim.read_bytes()
    try:
        victim.unlink()
        _expect_verify_failure(env, capsys, "missing profile confirmation_2/control")
    finally:
        victim.write_bytes(saved)
    policy_path = env.repo_root / pr.POLICY_PATH
    policy_text = policy_path.read_text()
    try:
        policy_path.write_text(policy_text + "\n")
        _expect_verify_failure(env, capsys, "the input bundle is stale")
        # And a plain rerun refuses stale inputs without --fresh.
        assert _run(env) == 2
        assert "rerun with --fresh" in capsys.readouterr().err
    finally:
        policy_path.write_text(policy_text)
    # Validation and reserve results never enter the inputs.
    val = env.split_dir(1, "val") / "results.json"
    val.parent.mkdir(parents=True, exist_ok=True)
    val.write_text(json.dumps({"summary": {"paired_differences": {"tabular:tag:crossover": {}}}}))
    assert cli._stale_inputs(env, 2, folder / "inputs") == []
    assert _run(env, "--verify") == 0
    capsys.readouterr()


def test_verify_checks_each_profile_round_and_rich_cache(e2e, capsys):
    env, _info, _ = e2e
    folder = cli.candidates_dir(env, 2)
    victim = folder / "confirmation_1" / "control.json"
    saved = victim.read_bytes()
    assert (json.loads(saved).get("stream_c") or {}).get("cache", {}).get("source") == "multimodal_preset"
    mutations = [(lambda d: d.update(round=3), "round"),
                 (lambda d: d["stream_c"]["cache"].update(manifest_sha256="0" * 64), "stream_c_cache")]
    for mutate, problem in mutations:
        try:
            data = json.loads(saved)
            mutate(data)
            victim.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
            assert _run(env, "--verify") == 2
            out = capsys.readouterr().out
            line = next(x for x in out.splitlines() if "confirmation_1/control does not match its inputs" in x)
            assert problem in line.split("(", 1)[1].rstrip(")").split(","), line
        finally:
            victim.write_bytes(saved)
    assert _run(env, "--verify") == 0
    capsys.readouterr()


def test_verify_reports_a_malformed_saved_decision_or_library(e2e, capsys, tmp_path):
    env, _info, _ = e2e
    folder = cli.candidates_dir(env, 2)
    inputs = folder / "inputs"
    decision = folder / "decision.json"
    saved = decision.read_bytes()
    try:
        decision.write_text("{not json")
        problems = opt.verify(inputs, folder)
        assert problems and all(isinstance(p, str) for p in problems)
    finally:
        decision.write_bytes(saved)
    for rel, phrase in (("finalists.json", "finalists.json is missing, unreadable"),
                        ("confirmation_1/lock.json", "confirmation_1/lock.json is missing, unreadable")):
        target = folder / rel
        if not target.is_file():
            continue  # a run that locked no finalists
        raw, stat_before = target.read_bytes(), target.stat()
        try:
            target.write_text("{not json")
            assert any(phrase in p for p in opt.verify(inputs, folder))
        finally:
            target.write_bytes(raw)
            os.utime(target, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))
    bad = tmp_path / "round_02.json"
    bad.write_text("[1, 2]")
    assert "the committed library is malformed" in opt.verify(inputs, folder, library=bad)
    assert opt.verify(inputs, folder) == []


def test_export_refuses_missing_or_stale_state(e2e, tmp_path):
    env, _info, _ = e2e
    fb = cli.feedback_json_path(env, 1)
    text = fb.read_text()
    try:
        fb.unlink()
        with pytest.raises(RoundsError, match="report --audience designer"):
            cli.export_optimizer_inputs(env, 2, tmp_path / "a")
        data = json.loads(text)
        data["entries"][0]["mean"] = 0.5
        fb.write_text(json.dumps(data))
        with pytest.raises(RoundsError, match="stale"):
            cli.export_optimizer_inputs(env, 2, tmp_path / "b")
    finally:
        fb.write_text(text)
    index = env.burned_dir / "round_01" / "index.json"
    raw = index.read_bytes()
    try:
        index.write_bytes(raw + b" ")
        with pytest.raises(RoundsError, match="differs from the folded index"):
            cli.export_optimizer_inputs(env, 2, tmp_path / "c")
    finally:
        index.write_bytes(raw)
    with pytest.raises(RoundsError, match="starts at round 2"):
        cli.export_optimizer_inputs(env, 1, tmp_path / "d")
    with pytest.raises(RoundsError, match="round_02 library is not frozen"):
        cli.export_optimizer_inputs(env, 3, tmp_path / "e")


def test_freeze_needs_the_verified_decision_or_an_override(e2e, capsys):
    env, _info, _mp = e2e
    folder = cli.candidates_dir(env, 2)
    lib2 = env.library_path(2)
    sha = None
    with pytest.MonkeyPatch.context() as local:
        # The profile audit is test_rounds_profile's; here only the optimizer gate is real.
        local.setattr(cli, "profile_readiness", lambda e, n, path, s: cli.optimizer_readiness(e, n, path, s))
        try:
            lib2.write_text((folder / "proposal" / "round_02.json").read_text())
            sha = hashlib.sha256(lib2.read_bytes()).hexdigest()
            assert cli.optimizer_readiness(env, 2, lib2, sha) == []
            # Another library needs an override naming it.
            other = json.loads(lib2.read_text())
            other["grammar"]["regimes"][1]["weight"] = 0.31
            lib2.write_text(json.dumps(other, indent=2) + "\n")
            other_sha = hashlib.sha256(lib2.read_bytes()).hexdigest()
            problems = cli.optimizer_readiness(env, 2, lib2, other_sha)
            assert any("differs from the decision's winner" in p for p in problems)
            override = folder / "override.json"
            override.write_text(json.dumps({"schema": opt.OVERRIDE_SCHEMA, "library_sha256": sha,
                                            "reason": "fixture", "decided_by": "test"}))
            assert cli.optimizer_readiness(env, 2, lib2, other_sha) == [("optimizer override: override names "
                                                                          "another library")]
            override.unlink()
            lib2.write_text((folder / "proposal" / "round_02.json").read_text())
            entry = cli.library_freeze(env, 2, SealedLog(sealed=True))
            assert entry["optimizer"] == "decision"
            assert entry["optimizer_sha256"] == hashlib.sha256((folder / "decision.json").read_bytes()).hexdigest()
            frozen = state.last_event(env, "library_frozen", 1)
            assert "optimizer" not in frozen  # earlier rounds unchanged
            # Round 2 is frozen: optimize refuses to run again, and the frozen run still verifies.
            assert _run(env) == 2
            assert "already frozen" in capsys.readouterr().err
            assert _run(env, "--verify") == 0
            assert "optimize verify ok problems=0" in capsys.readouterr().out
            assert cli.optimizer_verification(env, 2, lib2) == []
        finally:
            capsys.readouterr()


def test_confirmation_combines_reach_and_accepts_a_perfect_improvement():
    policy = unit_policy()
    step = min(opt.step_labels(policy), key=lambda x: x[1])[0]
    goals = {"steps": {step: {k: {"baseline": 0, "goal": v, "tolerance": 1}
                              for k, v in [("near", 0.01), ("far", 0.67)]}}}
    needed = opt.required_gain(goals, policy, "coverage", ["near", "far"])
    assert needed == pytest.approx(0.34)
    rows = [{"gain": 0.08, "reasons": [], "objective": 0.0, "control_objective": 0.08} for _ in range(3)]
    assert opt.confirm(rows, "coverage", [], needed)["qualifies"]
    rows[0]["reasons"].append("guardrail")
    assert not opt.confirm(rows, "coverage", [], needed)["qualifies"]
