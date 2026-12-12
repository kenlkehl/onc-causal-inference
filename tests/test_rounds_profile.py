"""The library profiler (``oci.rounds.profile``, ``python -m oci.rounds library profile``).

Fixtures follow ``docs/pfn_prior_rounds_plan.md`` (section 6): repeated inputs, two equations
reading different single inputs, inactive branches, exact cancellation, an empty crossover
pool, deliberate nulls, constant logit shifts, padding, binding failures, and stale audit
hashes. Libraries are built from the bundled default grammar, never from a round's library.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

import causal_programs as cp
from causal_programs.covariates import generate_columns, uses_log1p
from causal_programs.expr import OPS
from oci.rounds import cli
from oci.rounds import profile as pr
from oci.rounds.config import RoundsEnv
from oci.tabular_pfn.program_prior import LibraryError, load_library

REPO = Path(__file__).resolve().parents[1]
BUCKETS = [[1, 1], [2, 2], [3, 5], [6, 10], [11, 30], [31, 100], [101, None]]
TINY = pr.ProfileSettings(grammar_draws=30, rows=120, effective_draws=8, mixture_draws=16, realized_draws=6,
                          context_sizes=(80,), stream_b_episodes=1, stream_b_max_patients=60)


def col(name: str, **kw) -> dict:
    return {"op": "col", "name": name, **kw}


def gauss(name: str, role: str) -> dict:
    return {"name": name, "type": "continuous_gaussian", "role": role}


def program(columns, treatment, outcome, effect, *, regime="benefit", link="logit", cell="primary") -> dict:
    return cp.canonicalize({
        "schema": "causal_program_v1", "kind": "tabular", "cell": cell, "columns": columns,
        "factors": {"factors": 0}, "treatment": treatment, "outcome": outcome, "effect": effect, "link": link,
        "targets": {"treat_rate": 0.4, "control_risk": 0.3, "regime": regime, "effect_size": 0.5}})


def measure(prog: dict, n: int = 500) -> tuple[dict, dict]:
    s = pr.ProfileSettings()
    study = cp.simulate(prog, n, np.random.default_rng(1))
    rec = pr.draw_record(prog, study, s, source="grammar", complexity="simple")
    rec["_bias_thr"] = s.bias_threshold
    mech = pr.mechanism_sensitivity(prog, n, np.random.default_rng(2), s, permute=True)
    rec["mechanism"] = mech
    return rec, mech


def default_grammar() -> dict:
    return json.loads(cp.DEFAULT_GRAMMAR_PATH.read_text())


def write_library(path: Path, *, padding: dict | None = None, named: bool = True, legacy: bool = True,
                  round_number: int = 1) -> Path:
    grammar = default_grammar()
    if named:
        prog = json.loads((cp.EXAMPLES_DIR / "one_confounder_one_modifier.json").read_text())
        prog["meta"] = {"tag": "few-variables"}
        grammar["macros"].append({"name": "named_fixture_program", "weight": 0.2, "program": prog})
    if legacy:
        grammar["macros"].append({"name": "legacy:sparse_oci", "weight": 0.3})
    raw = {"schema": "prior_library_v1", "round": round_number, "name": "fixture", "grammar": grammar,
           "small_p": {"p_le_5": 0.1, "p_le_10": 0.2}, "stream_b": {"library_prob": 0.5}}
    if padding is not None:
        raw["padding"] = padding
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw))
    return path


# ---------------------------------------------------------------------------
# Structure and effective inputs


def test_repeated_inputs_count_once_and_are_flagged():
    prog = program([gauss("x", "confounder"), gauss("m", "modifier")],
                   {"op": "add", "args": [col("x"), col("x")]}, col("x"), col("m"))
    rec, mech = measure(prog)
    assert rec["reads"]["treatment"] == 1 and rec["repeated"]["treatment"] == 1
    assert rec["union"] == 2 and rec["ty_overlap"] == 1
    assert mech["eff_t"] == 1 and mech["eff_conf"] == 1 and mech["replay_ok"]


def test_two_equations_reading_different_single_inputs_are_not_confounding():
    prog = program([gauss("x", "confounder"), gauss("z", "confounder"), gauss("m", "modifier")],
                   col("x"), col("z"), col("m"))
    rec, mech = measure(prog)
    assert rec["reads"] == {"treatment": 1, "outcome": 1, "effect": 1}
    assert rec["ty_overlap"] == 0 and not rec["same_bare_column"] and not rec["same_single_input"]
    assert (mech["eff_t"], mech["eff_y"], mech["eff_conf"], mech["eff_any"]) == (1, 1, 0, 3)
    same = program([gauss("x", "confounder"), gauss("m", "modifier")], col("x"), col("x"), col("m"))
    rec_same, mech_same = measure(same)
    assert rec_same["same_bare_column"] and mech_same["eff_conf"] == 1


def test_an_inactive_branch_reads_inputs_that_never_matter():
    binary = {"name": "b", "type": "binary", "role": "confounder", "prevalence": 0.3}
    # A binary column never exceeds its own 99th percentile, so only the else branch runs.
    branch = {"op": "if", "cond": {"op": "gt", "arg": col("b"), "q": 0.99}, "then": col("z"), "else": col("x")}
    prog = program([binary, gauss("x", "confounder"), gauss("z", "confounder"), gauss("m", "modifier")],
                   branch, col("x"), col("m"))
    rec, mech = measure(prog)
    assert rec["reads"]["treatment"] == 3
    assert mech["if_nodes"] == 1 and mech["if_inactive"] == 1
    assert mech["eff_t"] == 1 and mech["read_inert"] == 2 and mech["read_zero"] == 2
    assert mech["unread_changed"] == 0


def test_exact_cancellation_reads_a_column_with_no_effect():
    cancel = {"op": "wsum", "terms": [{"w": 1.0, "e": col("p")}, {"w": -1.0, "e": col("p")}]}
    prog = program([gauss("i", "instrument"), gauss("p", "prognostic"), gauss("m", "modifier")],
                   col("i"), cancel, col("m"))
    rec, mech = measure(prog)
    assert rec["reads"]["outcome"] == 1 and rec["repeated"]["outcome"] == 1
    assert mech["eff_y"] == 0 and mech["read_zero"] == 1 and mech["read_inert"] == 1


def test_an_empty_crossover_pool_gives_zero_effects():
    prog = program([gauss("x", "confounder")], col("x"), col("x"), {"op": "const", "value": 0.0},
                   regime="crossover")
    rec, mech = measure(prog)
    assert rec["empty_pool"]["effect"] and rec["effect_status"] == "pool_empty"
    assert rec["d_class"] == "zero" and mech["effect_flat"] and mech["eff_d"] == 0
    head = pr.headline([rec])
    assert head["zero_among_crossover"]["share"] == 1.0 and head["substantial_crossover"]["share"] == 0.0


def test_deliberate_nulls_are_forced_null():
    prog = program([gauss("x", "confounder"), gauss("m", "modifier")], col("x"), col("x"), col("m"),
                   regime="null")
    rec, _ = measure(prog)
    assert rec["effect_status"] == "forced_null" and rec["d_class"] == "zero"
    assert pr.headline([rec])["intended_null"]["share"] == 1.0


def test_a_constant_logit_shift_still_varies_the_risk_difference():
    prog = program([gauss("x", "confounder")], col("x"), col("x"), {"op": "const", "value": 0.0})
    rec, mech = measure(prog)
    assert rec["effect_status"] == "pool_empty" and mech["effect_flat"]
    assert rec["d_class"] == "one_sign" and rec["sd_d"] > 1e-3
    assert pr.headline([rec])["d_varies_effect_flat"]["share"] == 1.0
    # D moves through baseline risk, not the effect expression: a total-RD input, not an effect input.
    assert mech["eff_d"] == 0 and mech["eff_rd"] == 1


def test_baseline_risk_curvature_never_makes_an_outcome_input_an_effect_input():
    strong = {"op": "wsum", "terms": [{"w": 1.0, "e": col("x")}, {"w": 1.0, "e": col("z")}]}
    prog = cp.canonicalize({
        "schema": "causal_program_v1", "kind": "tabular", "cell": "primary",
        "columns": [gauss("x", "confounder"), gauss("z", "confounder")], "factors": {"factors": 0},
        "treatment": strong, "outcome": strong, "effect": {"op": "const", "value": 0.0}, "link": "logit",
        "targets": {"treat_rate": 0.4, "control_risk": 0.3, "regime": "benefit", "effect_size": 0.6,
                    "outcome_strength": 1.5}})
    rec, mech = measure(prog, n=1000)
    assert mech["eff_d"] == 0 and mech["eff_rd"] == 2 and mech["eff_conf"] == 2
    for v in mech["variables"]:
        assert v["rms"]["s_effect"] == 0.0 and v["rms"]["effect_path"] == 0.0
        assert v["rms"]["effect"] > pr.ProfileSettings().tol_effect  # curvature, reported separately
    summary = pr.effective_summary([rec])
    assert summary["headline"]["d_ge1"]["share"] == 0.0 and summary["headline"]["rd_ge2"]["share"] == 1.0
    assert summary["fewer_effective_than_read"]["effect"]["share"] == 0.0
    assert set(summary["rms_read"]) == set(pr.RMS_KEYS) >= {"s_treatment", "s_outcome", "s_effect"}


@pytest.mark.parametrize("link", ["logit", "rd"])
def test_effect_inputs_move_the_effect_score_and_the_risk_difference_through_it(link):
    # m modifies the effect; x is a confounder whose total-RD change comes from baseline risk.
    prog = program([gauss("x", "confounder"), gauss("m", "modifier")], col("x"), col("x"), col("m"),
                   regime="crossover", link=link)
    _, mech = measure(prog)
    by_role = {v["role"]: v for v in mech["variables"]}
    assert by_role["modifier"]["eff_d"] and not by_role["confounder"]["eff_d"]
    assert by_role["confounder"]["eff_rd"] and mech["eff_d"] == 1 and mech["eff_rd"] == 2
    # A dual input read by the outcome and the effect counts through the effect equation.
    dual = program([gauss("c", "confounder"), gauss("d", "dual")], col("c"), col("d"), col("d"),
                   regime="crossover", link=link)
    _, mech = measure(dual)
    assert [v["eff_d"] for v in mech["variables"]] == [False, True]
    # An effect expression whose risk-difference change stays below tolerance is not an effect input.
    tiny = program([gauss("x", "confounder"), gauss("m", "modifier")], col("x"), col("x"), col("m"))
    tiny["targets"].update(effect_size=0.05, hte_ratio=0.05)
    _, mech = measure(cp.canonicalize(tiny))
    m = next(v for v in mech["variables"] if v["role"] == "modifier")
    assert m["rms"]["s_effect"] > pr.ProfileSettings().tol_score and not m["eff_d"]


def test_structure_keys_rename_consistently_and_drop_parameters():
    a = program([gauss("x", "confounder"), gauss("m", "modifier")],
                {"op": "hinge_pos", "arg": col("x"), "q": 0.3}, col("x"), col("m"))
    b = program([gauss("age", "confounder"), gauss("egfr", "modifier")],
                {"op": "hinge_pos", "arg": col("age"), "q": 0.7}, col("age"), col("egfr"))
    c = program([gauss("x", "confounder"), gauss("z", "confounder"), gauss("m", "modifier")],
                {"op": "hinge_pos", "arg": col("x"), "q": 0.3}, col("z"), col("m"))
    assert pr.structure_key(a) == pr.structure_key(b) != pr.structure_key(c)
    assert cp.program_sha256(a) != cp.program_sha256(b)


# ---------------------------------------------------------------------------
# Equivalence with causal_programs


def test_frozen_evaluator_reproduces_simulate_and_evaluate():
    grammar = cp.Grammar.from_json(default_grammar())
    rng = np.random.default_rng(3)
    for i in range(60):
        prog = cp.sample_program(grammar, rng)
        study = cp.simulate(prog, 200, np.random.default_rng(i))
        gen = generate_columns(prog["columns"], prog["factors"], 200, np.random.default_rng(i))
        cols = dict(gen.observed)
        leaves = pr.leaf_arrays(prog, cols, {c["name"] for c in prog["columns"] if uses_log1p(c)})
        base = pr.record_mechanism(prog, leaves, 200)
        dtype = study["true_propensity"].dtype
        for key, name in (("e", "true_propensity"), ("p0", "true_y0"), ("p1", "true_y1")):
            assert np.array_equal(base["out"][key].astype(dtype), study[name]), (i, key)
        replay = pr.replay_mechanism(prog, leaves, 200, base)
        for key in ("e", "p0", "p1"):
            assert np.array_equal(replay["out"][key], base["out"][key])
        assert pr.mechanism_sensitivity(prog, 200, np.random.default_rng(i), pr.ProfileSettings(),
                                        permute=False)["replay_ok"]


def test_every_builtin_operator_is_classified():
    builtin = {name for name in OPS if not name.startswith("plugin.")}
    assert builtin == set(pr.FROZEN_OPS) | set(pr.STATELESS_OPS)
    assert not set(pr.FROZEN_OPS) & set(pr.STATELESS_OPS)


def test_regime_aware_sampling_matches_the_library_samplers(tmp_path):
    library = load_library(write_library(tmp_path / "lib.json"), use_cache=False)
    grammar = library.grammar
    for seed in range(40):
        a, b = np.random.default_rng(seed), np.random.default_rng(seed)
        regime, prog = pr.sample_program_with_regime(grammar, b)
        assert regime in {r.name for r in grammar.regimes}
        assert prog == cp.sample_program(grammar, a) and a.random() == b.random()
        a, b = np.random.default_rng(seed), np.random.default_rng(seed)
        kind, obj, _ = pr.sample_with_regime(grammar, b)
        assert (kind, obj) == cp.sample(grammar, a) and a.random() == b.random()


def test_profiling_leaves_training_draws_unchanged(tmp_path):
    from oci.tabular_pfn.program_prior import sample_library_study

    path = write_library(tmp_path / "lib.json")
    prior = pr._prior_config(pr.tabular_preset(1)["prior"], str(path))
    library = load_library(path, use_cache=False)
    before = [sample_library_study(s, 60, library=library, prior=prior)["true_ite"] for s in range(4)]
    pr.profile_grammar(library.grammar, replace(TINY, grammar_draws=5, effective_draws=2), BUCKETS)
    after = [sample_library_study(s, 60, library=library, prior=prior)["true_ite"] for s in range(4)]
    assert all(np.array_equal(x, y) for x, y in zip(before, after))


# ---------------------------------------------------------------------------
# Training mixture and Stream B


def test_padding_follows_the_library_policy(tmp_path):
    preset = pr.tabular_preset(1)
    s = replace(TINY, mixture_draws=24)
    none = pr.profile_mixture(str(write_library(tmp_path / "none.json", padding={"none_prob": 1.0}, legacy=False)),
                              preset, s, BUCKETS, realized=False)
    always = pr.profile_mixture(str(write_library(tmp_path / "all.json", padding={"none_prob": 0.0}, legacy=False)),
                                preset, s, BUCKETS, realized=False)
    assert none["p"]["by_source"]["grammar"]["padded"]["share"] == 0.0
    assert always["p"]["by_source"]["grammar"]["padded"]["share"] == 1.0
    assert none["p"]["replication_mismatches"] == always["p"]["replication_mismatches"] == 0


def test_mixture_realized_layer_separates_sources(tmp_path):
    out = pr.profile_mixture(str(write_library(tmp_path / "lib.json")), pr.tabular_preset(1),
                             replace(TINY, realized_draws=20), BUCKETS)
    block = out["realized"]["n_ctx=80"]
    assert block["n_total"] == 80 + pr.tabular_preset(1)["run"]["query_size"]
    assert sum(b["n"] for b in block["by_source"].values()) == block["all"]["n"] == 20
    assert block["programs"]["n"] == sum(b["n"] for k, b in block["by_source"].items() if k != "legacy")
    assert block["replication_mismatches"] == 0


def test_binding_failures_fall_back_after_every_attempt():
    latent = program([{"name": "u", "type": "continuous_gaussian", "role": "latent"}, gauss("x", "confounder")],
                     col("u"), col("x"), {"op": "const", "value": 0.0}, cell="secondary_latent")
    example = json.loads((cp.EXAMPLES_DIR / "one_confounder_one_modifier.json").read_text())
    s = pr.ProfileSettings()
    failed = pr.stream_b_episode(lambda rng: latent, None, None, 11, 1, 60, s)
    assert (failed["attempts"], failed["bound"], failed["fallback"]) == (8, False, True)
    bound = pr.stream_b_episode(lambda rng: example, None, None, 11, 1, 60, s,
                                named_label=lambda prog: "anchor" if prog == example else None)
    assert (bound["attempts"], bound["bound"], bound["fallback"]) == (1, True, False)
    summary = pr.stream_b_summary([failed, bound], library_prob=0.5)
    assert summary["bound"]["k"] == 1 and summary["draws"] == 9 and summary["draw_bound"]["k"] == 1
    assert summary["draw_bound_by_source"]["grammar"]["k"] == 0
    assert summary["draw_bound_by_source"]["named"]["k"] == 1
    assert summary["training_library_share"] == pytest.approx(0.25)


def test_stream_b_sources_follow_the_library_draw_not_the_canonical_hash(tmp_path):
    library = load_library(write_library(tmp_path / "lib.json"), use_cache=False)
    named = library.named_programs["named_fixture_program"]
    # A grammar draw with the named program's mechanism under other column names: same canonical hash.
    mapping = {c["name"]: f"g_{c['name']}" for c in named["columns"]}
    text = json.dumps(named)
    for old, new in mapping.items():
        text = text.replace(f'"{old}"', f'"{new}"')
    renamed = json.loads(text)
    renamed.pop("meta", None)
    assert cp.program_sha256(renamed) == cp.program_sha256(named) and renamed != named
    s = pr.ProfileSettings()
    as_named = pr.stream_b_episode(lambda rng: named, None, None, 11, 1, 60, s, named_label=library.named_label)
    as_grammar = pr.stream_b_episode(lambda rng: renamed, None, None, 11, 1, 60, s, named_label=library.named_label)
    assert [d["source"] for d in as_named["draws"]] == ["named"]
    assert [d["source"] for d in as_grammar["draws"]] == ["grammar"]


def test_stream_b_training_share_uses_the_probability_training_uses(tmp_path):
    lib = load_library(write_library(tmp_path / "lib.json"), use_cache=False)  # stream_b.library_prob 0.5
    raw = json.loads((tmp_path / "lib.json").read_text())
    raw["stream_b"] = {"library_prob": 0.2}
    (tmp_path / "lib02.json").write_text(json.dumps(raw))
    lib02 = load_library(tmp_path / "lib02.json", use_cache=False)
    del raw["stream_b"]
    (tmp_path / "none.json").write_text(json.dumps(raw))
    none = load_library(tmp_path / "none.json", use_cache=False)
    own = pr.multimodal_preset(1)
    assert own["kind"] == "round" and pr.stream_b_library_prob(own, lib02) == (own["stream_b_library_prob"],
                                                                               "multimodal_preset")
    fallback = pr.multimodal_preset(99)
    assert fallback["kind"] == "fallback"
    # scripts/train_programs_round.sh: the library's stream_b.library_prob, else 0.5.
    assert pr.stream_b_library_prob(fallback, lib02) == (0.2, "library")
    assert pr.stream_b_library_prob(fallback, lib) == (0.5, "library")
    assert pr.stream_b_library_prob(fallback, none) == (0.5, "default")
    prof = pr.profile_library(tmp_path / "lib02.json", round_number=99, label="x",
                              settings=replace(TINY, grammar_draws=4, effective_draws=1), p_buckets=BUCKETS,
                              skip=("mixture",))
    sb = prof["stream_b"]
    assert sb["library_prob"] == 0.2 and sb["library_prob_source"] == "library"
    assert sb["training_library_share"] == pytest.approx(0.2 * sb["bound"]["k"] / sb["episodes"])


def test_the_stream_b_recorder_does_not_change_the_episode():
    from synthetic_data.longitudinal import sample_informative_presence_episode

    example = json.loads((cp.EXAMPLES_DIR / "one_confounder_one_modifier.json").read_text())

    def sampler(rng):
        rng.random()
        return example

    kwargs = {"paraphrase_bank": None, "micro_step": 1, "held_out": False, "library_prob": 1.0}
    plain, plain_prov = sample_informative_presence_episode(None, 5, 1, 40, library=sampler, **kwargs)
    recorder = pr.RecordingSampler(sampler)
    recorded, recorded_prov = sample_informative_presence_episode(None, 5, 1, 40, library=recorder, **kwargs)
    assert recorder.drawn and plain_prov == recorded_prov
    for key in ("true_treatment_prob", "true_y0", "true_y1"):
        assert [r[key] for r in plain] == [r[key] for r in recorded]


# ---------------------------------------------------------------------------
# Whole profiles, staleness, policy, and comparison


@pytest.fixture(scope="module")
def tiny_profile(tmp_path_factory):
    path = write_library(tmp_path_factory.mktemp("lib") / "lib.json")
    prof = pr.profile_library(path, round_number=1, label="fixture", settings=TINY, p_buckets=BUCKETS)
    return path, prof


def test_profile_records_identity_and_settings(tiny_profile):
    path, prof = tiny_profile
    assert prof["schema"] == pr.PROFILE_SCHEMA
    assert prof["library"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert prof["preset"]["name"] == "SparseTabularCausalPFN_programs_round01" and prof["preset"]["definitive"]
    assert prof["code"]["source_sha256"] == pr.source_sha256(pr.source_hashes())
    assert prof["settings"]["grammar_draws"] == 30 and prof["grammar"]["n"] == 30
    assert prof["grammar"]["mechanism"]["replay_mismatches"] == 0
    assert prof["named"] and prof["stream_b"]["episodes"] == 1
    assert set(prof["runtime_s"]) >= {"grammar", "named", "mixture", "stream_b", "total"}
    assert pr.profile_status(prof, path, round_number=1) == []


def test_fallback_presets_are_labelled_not_definitive():
    later = pr.tabular_preset(99)
    assert later["kind"] == "fallback" and not later["definitive"]
    assert later["intended"] == "SparseTabularCausalPFN_programs_round99"


def test_stale_audit_hashes_are_reported(tiny_profile, tmp_path):
    path, prof = tiny_profile
    copy = tmp_path / "lib.json"
    copy.write_bytes(path.read_bytes())
    assert pr.profile_status(prof, copy) == []
    copy.write_bytes(path.read_bytes() + b"\n")
    assert pr.profile_status(prof, copy) == ["library_sha256"]
    copy.write_bytes(path.read_bytes())
    moved = json.loads(json.dumps(prof))
    moved["code"]["source_sha256"] = "0" * 64
    moved["preset"]["sha256"] = "0" * 64
    assert pr.profile_status(moved, copy, round_number=1) == ["preset", "source_sha256"]
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / "ops.py").write_text("OPS_EXTRA = {}\n")
    moved = json.loads(json.dumps(prof))
    moved["library"]["plugins"] = [{"dir": "plugins", "sha256": {
        "ops.py": hashlib.sha256(b"OPS_EXTRA = {}\n").hexdigest()}}]
    assert pr.profile_status(moved, copy) == []
    (plugin_dir / "ops.py").write_text("OPS_EXTRA = {'x': None}\n")
    assert pr.profile_status(moved, copy) == ["plugin:plugins/ops.py"]


def test_policy_metrics_resolve_and_policy_overrides_definitions(tiny_profile):
    _, prof = tiny_profile
    policy, sha = pr.load_policy(REPO / pr.POLICY_PATH)
    assert policy["schema_version"] == pr.POLICY_SCHEMA and len(sha) == 64
    metrics = pr.flat_metrics(prof)
    names = set(policy["targets"]) | set(policy["guardrails"])
    names |= {spec["functional"] for spec in policy["targets"].values() if "functional" in spec}
    names |= {v for k, v in policy["tag_events"].items() if k != "notes" and v}
    assert names <= set(metrics), sorted(names - set(metrics))
    program = json.loads((REPO / "benchmarks" / "prior_rounds" / "program.json").read_text())
    assert set(program["tag_vocabulary"]) == set(policy["tag_events"]) - {"notes"}
    s = pr.ProfileSettings().with_policy(policy)
    assert (s.crossover_threshold, s.crossover_min_share, s.bias_threshold) == (0.01, 0.05, 0.01)
    assert (s.seed, s.mixture_seed, s.realized_seed) == (81256, 0, 817165200)
    first = pr.ProfileSettings().with_policy(policy, seed_set="confirmation:1")
    assert first.seed == policy["seeds"]["confirmation"][0]["seed"] != s.seed
    with pytest.raises(pr.ProfileError):
        pr.ProfileSettings().with_policy(policy, seed_set="confirmation:9")
    with pytest.raises(pr.ProfileError):
        pr.ProfileSettings().with_policy(None, seed_set="confirmation:1")


def test_targets_guardrails_and_ranking():
    policy = {"targets": {"a": {"band": [0.2, 0.3], "tolerance": 0.05, "functional": "fa", "direction": "same"},
                          "b": {"min": 0.1, "tolerance": 0.02}},
              "guardrails": {"g": {"max_decrease": 0.05}}, "max_top_level_mass_moved": 0.05}
    base = {"a": 0.05, "b": 0.12, "fa": 0.3, "g": 0.5, "library.top_level.grammar": 0.4,
            "library.top_level.legacy": 0.5, "library.top_level.named": 0.1}
    good = dict(base, a=0.25, fa=0.35)
    no_gain = dict(base, a=0.25, fa=0.25)
    broke = dict(base, a=0.25, fa=0.35, g=0.40)
    moved = dict(good, **{"library.top_level.grammar": 0.5, "library.top_level.legacy": 0.4})
    partial = dict(base, a=0.15, fa=0.31)
    ev = {lab: pr.evaluate_targets(m, policy, base) for lab, m in
          (("good", good), ("no_gain", no_gain), ("broke", broke), ("moved", moved), ("partial", partial))}
    assert ev["good"]["sum_scaled_distance"] == pytest.approx(0.0) and ev["good"]["complete"]
    assert ev["partial"]["sum_scaled_distance"] == pytest.approx(1.0)
    assert ev["no_gain"]["functional_ok"] is False and ev["good"]["functional_ok"] is True
    assert ev["broke"]["guardrails_ok"] is False
    assert pr.top_level_mass_moved(moved, base) == pytest.approx(0.1)
    ranking = pr.rank_candidates(ev)
    assert ranking["order"] == ["good", "partial"]
    assert set(ranking["rejected"]) == {"no_gain", "broke", "moved"}
    assert pr.evaluate_targets(base, None)["targets"] == []


def _functional(ev: dict, metric: str) -> dict:
    return next(f for f in ev["functional"] if f["metric"] == metric)


def test_functional_counterparts_follow_the_direction_of_the_target_change():
    policy = {"targets": {
        "ge4": {"band": [0.20, 0.35], "tolerance": 0.05, "functional": "any4", "direction": "same"},
        "zero_x": {"max": 0.35, "tolerance": 0.05, "functional": "subst_x", "direction": "opposite"}}}
    base = {"ge4": 0.42, "any4": 0.30, "zero_x": 0.47, "subst_x": 0.16}
    # Entering the two-sided band from above lowers ge4, so its functional counterpart must fall.
    down = pr.evaluate_targets(dict(base, ge4=0.30, any4=0.25), policy, base)
    up = pr.evaluate_targets(dict(base, ge4=0.30, any4=0.35), policy, base)
    assert _functional(down, "ge4")["expected_sign"] == -1 and _functional(down, "ge4")["ok"] is True
    assert _functional(up, "ge4")["ok"] is False
    # Entering a ceiling from above: fewer zero-effect crossovers, more substantial ones.
    better = pr.evaluate_targets(dict(base, zero_x=0.30, subst_x=0.20), policy, base)
    worse = pr.evaluate_targets(dict(base, zero_x=0.30, subst_x=0.10), policy, base)
    assert _functional(better, "zero_x")["expected_sign"] == 1 and _functional(better, "zero_x")["ok"] is True
    assert _functional(worse, "zero_x")["ok"] is False
    # Moving away from a band asks nothing of the counterpart.
    away = pr.evaluate_targets(dict(base, ge4=0.50, any4=0.10), policy, base)
    assert _functional(away, "ge4")["toward_band"] is False and _functional(away, "ge4")["ok"] is None


def test_zero_functional_gain_fails_without_slack():
    spec = {"min": 0.1, "tolerance": 0.03, "functional": "d2", "direction": "same"}
    base = {"e2": 0.03, "d2": 0.25}
    flat = dict(base, e2=0.08)
    assert _functional(pr.evaluate_targets(flat, {"targets": {"e2": spec}}, base), "e2")["ok"] is False
    slack = {"targets": {"e2": dict(spec, functional_slack=0.01)}}
    assert _functional(pr.evaluate_targets(flat, slack, base), "e2")["ok"] is True
    assert _functional(pr.evaluate_targets(dict(flat, d2=0.23), slack, base), "e2")["ok"] is False


def test_missing_measures_make_a_candidate_incomplete_and_rejected():
    policy = {"targets": {"a": {"min": 0.1, "tolerance": 0.05, "functional": "fa", "direction": "same"},
                          "m": {"band": [0.1, 0.2], "tolerance": 0.02}},
              "guardrails": {"g": {"max_decrease": 0.05}}}
    base = {"a": 0.05, "fa": 0.2, "m": 0.15, "g": 0.5}
    skipped_layer = {"a": 0.05, "fa": 0.2, "g": 0.5}  # m (a mixture measure) absent
    no_guard = dict(base, g=None)
    no_counterpart = {"a": 0.12, "m": 0.15, "g": 0.5}
    ev = {lab: pr.evaluate_targets(m, policy, base) for lab, m in
          (("skipped", skipped_layer), ("no_guard", no_guard), ("no_counterpart", no_counterpart))}
    assert ev["skipped"]["sum_scaled_distance"] is None and ev["skipped"]["missing"] == ["m"]
    assert ev["no_guard"]["missing"] == ["guardrail:g"] and ev["no_guard"]["complete"] is False
    assert ev["no_counterpart"]["missing"] == ["functional:fa"]
    ranking = pr.rank_candidates(ev)
    assert ranking["order"] == []
    assert ranking["rejected"] == {"skipped": ["incomplete:m"], "no_guard": ["incomplete:guardrail:g"],
                                   "no_counterpart": ["incomplete:functional:fa"]}
    # Without a baseline (a single profile), guardrails are not applicable, not missing.
    assert pr.evaluate_targets(base, policy, None)["missing"] == []


def test_policy_counterparts_need_a_direction(tmp_path):
    policy = json.loads((REPO / pr.POLICY_PATH).read_text())
    assert {k: v["direction"] for k, v in policy["targets"].items() if "functional" in v} == {
        "grammar.ge4_inputs": "same", "grammar.effect_ge2": "same", "grammar.zero_among_crossover": "opposite"}
    del policy["targets"]["grammar.ge4_inputs"]["direction"]
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    with pytest.raises(pr.ProfileError, match="direction"):
        pr.load_policy(path)
    policy["targets"]["grammar.ge4_inputs"]["direction"] = "up"
    path.write_text(json.dumps(policy))
    with pytest.raises(pr.ProfileError, match="direction"):
        pr.load_policy(path)


def test_comparison_refuses_unequal_draws(tiny_profile):
    _, prof = tiny_profile
    other = json.loads(json.dumps(prof))
    other["label"] = "other"
    result = pr.compare(prof, [other], None)
    assert all(row["candidates"]["other"]["value"] == row["baseline"] for row in result["rows"])
    assert result["settings"] == prof["settings"] and result["skipped"] == []
    assert result["preset"]["name"] == prof["preset"]["name"]
    other["settings"]["grammar_draws"] = 31
    with pytest.raises(pr.ProfileError, match="grammar_draws"):
        pr.compare(prof, [other], None)


@pytest.mark.parametrize("change, match", [
    (lambda p: p["settings"].update(tol_effect=0.01), "tol_effect"),
    (lambda p: p.update(skipped=["stream_b"]), "skip different layers"),
    (lambda p: p["preset"].update(sha256="0" * 64), "training presets"),
    (lambda p: p["preset"]["run"].update(min_context_size=999), "training presets"),
    (lambda p: p["multimodal_preset"].update(name="other"), "multimodal presets"),
    (lambda p: p["code"].update(source_sha256="0" * 64), "source_sha256"),
])
def test_comparison_refuses_different_layers_presets_definitions_or_code(tiny_profile, change, match):
    _, prof = tiny_profile
    other = json.loads(json.dumps(prof))
    other["label"] = "other"
    change(other)
    with pytest.raises(pr.ProfileError, match=match):
        pr.compare(prof, [other], None)


def test_markdown_and_json_round_trip(tiny_profile, tmp_path):
    _, prof = tiny_profile
    json_path, md_path = pr.save_profile(prof, tmp_path)
    saved = json.loads(json_path.read_text())
    assert saved["library"]["sha256"] == prof["library"]["sha256"]
    text = md_path.read_text()
    assert "## Grammar draws" in text and "## Repetition" in text and "## Stream B" in text


# ---------------------------------------------------------------------------
# Command line


def _fake_repo(tmp_path: Path) -> RoundsEnv:
    repo = tmp_path / "repo"
    (repo / "benchmarks" / "prior_rounds").mkdir(parents=True)
    (repo / "benchmarks" / "prior_rounds" / "program.json").write_text(
        (REPO / "benchmarks" / "prior_rounds" / "program.json").read_text())
    (repo / "benchmarks" / "prior_rounds" / "update_policy.json").write_text((REPO / pr.POLICY_PATH).read_text())
    write_library(repo / "benchmarks" / "prior_rounds" / "library" / "round_01.json")
    return RoundsEnv(repo_root=repo, heldout_input_root=tmp_path / "heldout")


FLAGS = ["--grammar-draws", "20", "--rows", "100", "--effective-draws", "4", "--mixture-draws", "8",
         "--realized-draws", "4", "--context-sizes", "80", "--skip", "stream_b"]


READY_FLAGS = ["--grammar-draws", "20", "--rows", "100", "--effective-draws", "4", "--mixture-draws", "8",
               "--realized-draws", "4", "--context-sizes", "80", "--stream-b-episodes", "1",
               "--stream-b-max-patients", "60"]
READY_SETTINGS = replace(pr.ProfileSettings(), grammar_draws=20, rows=100, effective_draws=4, mixture_draws=8,
                         realized_draws=4, context_sizes=(80,), stream_b_episodes=1, stream_b_max_patients=60)
#: A reduced policy whose measures a 20-draw profile always has (the gate logic, not the bands, is tested).
READY_POLICY = {
    "targets": {"grammar.ge4_inputs": {"band": [0.2, 0.35], "tolerance": 0.05, "functional": "effective.any_ge4",
                                       "direction": "same"},
                "mixture.p_le_10": {"band": [0.23, 0.37], "tolerance": 0.02}},
    "guardrails": {"grammar.intended_null": {"max_abs_change": 0.02}, "stream_b.bound_rate": {"max_decrease": 0.05},
                   "cost.mean_nodes": {"max_ratio": 2.0}},
    "max_top_level_mass_moved": 0.05,
}


@pytest.fixture
def round_two(tmp_path, monkeypatch):
    """A fake repository with round 1's library, a round-2 library, a round-2 tabular preset, a
    reduced policy, and the tiny profile settings standing in for the policy's standard ones."""

    from oci.tabular_pfn import presets as tabular_presets

    env = _fake_repo(tmp_path)
    policy = json.loads((REPO / pr.POLICY_PATH).read_text())
    policy.update(READY_POLICY)
    policy_path = env.repo_root / pr.POLICY_PATH
    policy_path.write_text(json.dumps(policy, indent=1))
    monkeypatch.setitem(tabular_presets.PRESETS, "SparseTabularCausalPFN_programs_round02",
                        tabular_presets.PRESETS["SparseTabularCausalPFN_programs_round01"])
    monkeypatch.setattr(pr, "standard_settings",
                        lambda pol: [pr._jsonable(asdict(READY_SETTINGS.with_policy(pol)))])
    base = env.repo_root / "benchmarks" / "prior_rounds" / "library" / "round_01.json"
    lib = write_library(env.repo_root / "benchmarks" / "prior_rounds" / "library" / "round_02.json",
                        padding={"none_prob": 1.0}, round_number=2)
    return env, base, lib, policy_path


def _readiness(env, lib) -> list[str]:
    return cli.profile_readiness(env, 2, lib, hashlib.sha256(lib.read_bytes()).hexdigest())


def test_freeze_readiness_needs_a_current_profile_and_a_comparison_against_the_frozen_library(round_two, capsys):
    from oci.rounds import state

    env, base, lib, _ = round_two
    assert _readiness(env, lib) == ["profile missing", "comparison missing"]
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", *READY_FLAGS], env=env) == 0
    assert "definitive=yes" in capsys.readouterr().out
    # Round 1 is not frozen in the ledger, so the comparison's baseline is not the frozen library.
    assert _readiness(env, lib) == ["comparison baseline is not the frozen round_01 library"]
    state.log_event(env, "library_frozen", 1, library_sha256=hashlib.sha256(base.read_bytes()).hexdigest())
    assert _readiness(env, lib) == []
    # A library changed after its profile is stale and missing from the comparison.
    original = lib.read_text()
    lib.write_text(original + "\n")
    assert _readiness(env, lib) == ["profile stale (library_sha256)", "comparison does not include this library"]
    lib.write_text(original)
    assert _readiness(env, lib) == []


def test_freeze_readiness_refuses_skipped_layers_fallback_presets_and_other_settings(round_two, capsys,
                                                                                     monkeypatch):
    from oci.rounds import state
    from oci.tabular_pfn import presets as tabular_presets

    env, base, lib, _ = round_two
    state.log_event(env, "library_frozen", 1, library_sha256=hashlib.sha256(base.read_bytes()).hexdigest())
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", *READY_FLAGS, "--skip", "stream_b"],
                    env=env) == 0
    found = _readiness(env, lib)
    assert "profile incomplete (skipped:stream_b)" in found and "comparison skipped layers" in found
    # A skipped layer leaves the stream_b guardrail without a value: the candidate cannot win.
    comparison = json.loads((env.repo_root / pr.PROFILE_DIR / "round_02" / "comparison.json").read_text())
    assert comparison["ranking"]["order"] == []
    assert comparison["ranking"]["rejected"]["round_02"] == ["incomplete:guardrail:stream_b.bound_rate"]
    assert "comparison rejects this library (round_02: incomplete:guardrail:stream_b.bound_rate)" in found
    # Other draw counts than the policy's standard settings.
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", *READY_FLAGS[:-2],
                     "--stream-b-max-patients", "50"], env=env) == 0
    found = _readiness(env, lib)
    assert "profile incomplete (settings:stream_b_max_patients)" in found
    assert "comparison settings are not the update policy's standard settings" in found
    # Without the round's own tabular preset the profile is a fallback, not a definitive audit.
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", *READY_FLAGS], env=env) == 0
    assert _readiness(env, lib) == []
    monkeypatch.delitem(tabular_presets.PRESETS, "SparseTabularCausalPFN_programs_round02")
    assert "profile stale (preset)" in _readiness(env, lib)
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", *READY_FLAGS], env=env) == 0
    capsys.readouterr()
    found = _readiness(env, lib)
    assert "profile incomplete (preset_not_definitive:SparseTabularCausalPFN_programs_round01)" in found
    assert "comparison preset is not the profile's definitive preset" in found


def test_freeze_readiness_pins_the_update_policy(round_two, capsys):
    from oci.rounds import state

    env, base, lib, policy_path = round_two
    state.log_event(env, "library_frozen", 1, library_sha256=hashlib.sha256(base.read_bytes()).hexdigest())
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", *READY_FLAGS], env=env) == 0
    assert _readiness(env, lib) == []
    original = policy_path.read_text()
    policy_path.write_text(original + "\n")
    assert _readiness(env, lib) == ["profile stale (policy_sha256)",
                                    "comparison was not ranked under the current update policy"]
    # A policy under which the comparison rejects the library (a guardrail it fails).
    policy = json.loads(original)
    policy["guardrails"]["cost.mean_nodes"] = {"max_ratio": 0.5}
    policy_path.write_text(json.dumps(policy))
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", *READY_FLAGS], env=env) == 0
    capsys.readouterr()
    assert _readiness(env, lib) == ["comparison rejects this library (round_02: guardrail:cost.mean_nodes)"]
    policy_path.unlink()
    assert "update policy missing (benchmarks/prior_rounds/update_policy.json)" in _readiness(env, lib)


def test_against_keeps_an_explicit_candidate_that_is_the_previous_library(tmp_path, capsys, monkeypatch):
    env = _fake_repo(tmp_path)
    previous = env.repo_root / "benchmarks" / "prior_rounds" / "library" / "round_01.json"
    draft = write_library(tmp_path / "drafts" / "draft.json", padding={"none_prob": 1.0}, round_number=2)
    calls = []
    real = pr.profile_library
    monkeypatch.setattr(pr, "profile_library", lambda *a, **kw: calls.append(kw["label"]) or real(*a, **kw))
    folder = env.repo_root / pr.PROFILE_DIR / "round_02"
    # The policy's profile command: unchanged=round N-1's own file among the candidates.
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", "--library", f"unchanged={previous}",
                     "--library", f"cand={draft}", *FLAGS], env=env) == 0
    out = capsys.readouterr().out
    assert calls == ["baseline_round_01", "cand"]  # unchanged reuses the baseline's computation
    comparison = json.loads((folder / "comparison.json").read_text())
    assert [c["label"] for c in comparison["candidates"]] == ["unchanged", "cand"]
    ranking = comparison["ranking"]
    assert "unchanged" in ranking["order"] + list(ranking["rejected"])
    assert comparison["policy"]["unchanged"]["change_from_baseline"] == 0.0
    assert (folder / "unchanged.json").is_file() and "compare unchanged vs baseline_round_01" in out
    assert json.loads((folder / "unchanged.json").read_text())["label"] == "unchanged"
    # The designer's first command: the previous library alone as unchanged still writes a comparison.
    (folder / "comparison.json").unlink()
    assert cli.main(["library", "profile", "--round", "2", "--library", f"unchanged={previous}", "--against", "1",
                     *FLAGS], env=env) == 0
    capsys.readouterr()
    comparison = json.loads((folder / "comparison.json").read_text())
    assert [c["label"] for c in comparison["candidates"]] == ["unchanged"]
    # The baseline label is reserved.
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", "--library",
                     f"baseline_round_01={draft}", *FLAGS], env=env) == 2
    assert "reserved" in capsys.readouterr().err


def test_cli_profile_writes_private_files_and_prints_aggregates_only(tmp_path, capsys):
    env = _fake_repo(tmp_path)
    draft = write_library(tmp_path / "drafts" / "draft.json", padding={"none_prob": 1.0}, round_number=2)
    assert cli.main(["library", "profile", "--round", "2", "--library", f"cand={draft}", "--against", "1",
                     *FLAGS], env=env) == 0
    out = capsys.readouterr().out
    folder = env.repo_root / pr.PROFILE_DIR / "round_02"
    for name in ("baseline_round_01.json", "baseline_round_01.md", "cand.json", "cand.md", "comparison.json",
                 "comparison.md"):
        assert (folder / name).is_file(), name
    assert "definitive=NO (fallback)" in out and "compare cand vs baseline_round_01" in out
    assert "compare order=" in out and "reused=no" in out
    # No structures, program names, or column names reach the console.
    assert not re.search(r"\bc\d+[A-Z]", out) and "named_fixture_program" not in out
    assert "ecog" not in out and "egfr" not in out and "wsum(" not in out
    comparison = json.loads((folder / "comparison.json").read_text())
    assert comparison["baseline"]["label"] == "baseline_round_01" and comparison["ranking"] is not None
    assert cli.main(["library", "profile", "--round", "2", "--library", f"cand={draft}", "--against", "1",
                     *FLAGS], env=env) == 0
    assert capsys.readouterr().out.count("reused=yes") == 2


def test_library_check_reports_the_profile_status(tmp_path, capsys):
    env = _fake_repo(tmp_path)
    assert cli.main(["library", "profile", "--round", "1", *FLAGS], env=env) == 0
    capsys.readouterr()
    assert cli.main(["library", "check", "--round", "1", "--quantile-samples", "200", "--small-p-draws", "0"],
                    env=env) == 0
    assert "status=current" in capsys.readouterr().out
    library = env.library_path(1)
    library.write_text(library.read_text() + "\n")
    assert cli.main(["library", "check", "--round", "1", "--quantile-samples", "200", "--small-p-draws", "0"],
                    env=env) == 0
    out = capsys.readouterr().out
    assert "status=stale" in out and "library_sha256" in out


def test_cli_profile_refuses_a_missing_policy_file(tmp_path, capsys):
    env = _fake_repo(tmp_path)
    assert cli.main(["library", "profile", "--round", "1", "--policy", str(tmp_path / "none.json"), *FLAGS],
                    env=env) == 2
    assert "no update policy file" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Record specs


def test_record_named_programs_are_deferred_to_stream_c(tmp_path):
    grammar = default_grammar()
    record = {"schema": "causal_program_v1", "kind": "record", "cell": "primary", "requires": ["a", "b"],
              "treatment": col("a"), "outcome": col("b"), "effect": col("a"), "link": "logit",
              "targets": {"treat_rate": 0.5, "control_risk": 0.3, "regime": "harm", "effect_size": 0.4},
              "meta": {"tag": "interaction"}}
    grammar["macros"].append({"name": "burned_record_spec", "weight": 0.1, "program": record})
    raw = {"schema": "prior_library_v1", "round": 2, "name": "record", "grammar": grammar,
           "small_p": {"p_le_5": 0.1, "p_le_10": 0.2}}
    path = tmp_path / "lib.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(LibraryError, match="Stream C"):
        load_library(path, use_cache=False)
    with pytest.raises(pr.ProfileError, match="Stream C"):
        pr.profile_library(path, round_number=2, label="x", settings=TINY, p_buckets=BUCKETS)
