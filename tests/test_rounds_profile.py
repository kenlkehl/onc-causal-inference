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
from functools import partial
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
                          context_sizes=(80,), stream_b_episodes=1, stream_b_max_patients=60, stream_c_episodes=8,
                          stream_c_effective_episodes=4, stream_c_max_patients=200)
#: A tiny rich cache's cohorts: (question id, cancer, patients).
RICH_COHORTS = (("lung_q01", "lung", 400), ("lung_q02", "lung", 400), ("breast_q01", "breast", 500))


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
                  round_number: int = 1, stream_c: dict | None = None) -> Path:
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
    if stream_c is not None:
        raw["stream_c"] = stream_c
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw))
    return path


def record_program(treatment="ecog", outcome="ldh", effect="ses_barrier_score", *, regime="crossover",
                   tag="fixture_record") -> dict:
    """A Stream-C record program over documented columns (``ldh`` read on the log1p scale)."""

    requires = sorted({treatment, outcome, effect})
    return {"schema": "causal_program_v1", "kind": "record", "cell": "primary",
            "requires": [{"name": r, "heavy_tailed": True} if r == "ldh" else r for r in requires],
            "treatment": col(treatment), "outcome": col(outcome), "effect": col(effect), "link": "logit",
            "targets": {"treat_rate": 0.4, "control_risk": 0.3, "regime": regime, "effect_size": 0.3},
            "meta": {"tag": tag}}


def write_rich_cache(root: Path, cohorts=RICH_COHORTS, seed: int = 5) -> Path:
    """A minimal rich cache (``rich_records_cache_v1`` layout, one one-unit note per patient) whose
    documented table holds random values of each contract column's type; only the documented
    table and cohort structure matter to Stream C's mechanisms."""

    from oci.longitudinal import rich_cache as rc

    rng = np.random.default_rng(seed)
    names = rc.documented_column_names()
    specs = rc.documented_column_specs()
    n = sum(m for _, _, m in cohorts)
    doc = np.empty((n, len(names)))
    for j, name in enumerate(names):
        kind = specs[name]["type"]
        if kind == "binary":
            values = (rng.random(n) < 0.3).astype(float)
        elif kind == "ordinal":
            values = rng.integers(0, 4, n).astype(float)
        elif kind == "count":
            values = rng.poisson(2.0, n).astype(float)
        elif specs[name]["heavy_tailed"]:
            values = rng.lognormal(3.0, 1.0, n)
        else:
            values = rng.normal(size=n)
        values[rng.random(n) < 0.1] = np.nan
        doc[:, j] = values
    sp = root / "train"
    sp.mkdir(parents=True)
    hidden, one = 4, np.arange(n + 1, dtype=np.int64)
    arrays = {
        "sent_embs.fp16.npy": np.zeros((n, hidden), np.float16), "sent_note_local.int16.npy": np.zeros(n, np.int16),
        "sent_offsets.int64.npy": one, "sent_text_key.uint64.npy": np.arange(n, dtype=np.uint64),
        "note_embs.fp16.npy": np.zeros((n, hidden), np.float16),
        "note_days.fp32.npy": -np.ones(n, np.float32), "note_timeline_parts.int32.npy": np.zeros((n, 3), np.int32),
        "note_offsets.int64.npy": one, "num_embs.fp16.npy": np.zeros((0, hidden), np.float16),
        "num_vals.fp32.npy": np.zeros(0, np.float32), "num_pos.fp16.npy": np.zeros(0, np.float16),
        "num_note_local.int16.npy": np.zeros(0, np.int16), "num_offsets.int64.npy": np.zeros(n + 1, np.int64),
        "num_anchor_key.uint64.npy": np.zeros(0, np.uint64),
        "struct_rows.uint8.npy": np.frombuffer(b"{}" * n, dtype=np.uint8),
        "struct_row_offsets.int64.npy": 2 * np.arange(n + 1, dtype=np.int64),
        "lex_note_indptr.int64.npy": np.zeros(n + 1, np.int64), "lex_note_indices.int32.npy": np.zeros(0, np.int32),
        "lex_note_counts.uint16.npy": np.zeros(0, np.uint16), "xm_offsets.int64.npy": np.zeros(n + 1, np.int64),
        "xm_kind.int8.npy": np.zeros(0, np.int8), "xm_day.fp32.npy": np.zeros(0, np.float32),
        "xm_setting.int8.npy": np.zeros(0, np.int8), "x_struct.fp32.npy": np.zeros((n, 2), np.float32),
        "x_presence.fp32.npy": np.zeros((n, 2), np.float32), "documented.fp64.npy": doc,
        "unit_counts.int32.npy": np.ones((n, 2), np.int32), "last_note_gap.fp32.npy": np.ones(n, np.float32),
        "cohort_index.int32.npy": np.repeat(np.arange(len(cohorts)), [m for _, _, m in cohorts]).astype(np.int32),
    }
    for name, arr in arrays.items():
        np.save(sp / name, arr)
    (sp / "patient_ids.json").write_text(json.dumps([f"{q}:{i}" for q, _, m in cohorts for i in range(m)]))
    (sp / "lexical_vocab.json").write_text("[]")
    manifest = {"format": rc.RICH_CACHE_FORMAT, "documented_columns": names, "disease_slots": rc.DISEASE_SLOTS,
                "note_chunk_tokens": 64,
                "cohorts": [{"cohort": q, "cancer": k, "split": "train", "patients": m, "disease_features": []}
                            for q, k, m in cohorts],
                "splits": {"train": {"patients": n, "cohorts": len(cohorts)}}}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return root


@pytest.fixture(scope="module")
def rich_cache(tmp_path_factory):
    return write_rich_cache(tmp_path_factory.mktemp("rich") / "cache")


def small_mm(**over) -> dict:
    """Round 1's multimodal preset with Stream C context sizes that fit single cohorts of the tiny cache."""

    return {**pr.multimodal_preset(1), "rich_min_context": 40, "rich_max_context": 300, "rich_query_size": 16,
            **over}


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


def test_multi_outcome_profile_separates_units_and_binary_policy(tmp_path):
    lib = str(write_library(tmp_path / "lib.json"))
    preset = pr.tabular_preset(1, explicit="SparseTabularCausalPFN")
    block = pr.profile_mixture(lib, preset, replace(TINY, realized_draws=32), BUCKETS)["realized"]["n_ctx=80"]
    counts = block["by_outcome"]
    assert set(counts) == {"binary", "continuous", "rmst"}
    assert counts["binary"]["n"] == block["observed_binary"] < block["draws"]
    assert block["observed_binary"] + block["replayed_binary"] == block["all"]["n"] == 32
    assert sum(row["n"] for row in counts.values()) == 32
    assert counts["continuous"]["unit"] == "context SD"
    assert counts["rmst"]["unit"] == "days"
    assert sum(row["n"] for row in counts["rmst"]["by_effect_structure"].values()) == counts["rmst"]["n"]
    assert sum(row["n"] for row in counts["rmst"]["by_hazard_effect"].values()) == counts["rmst"]["n"]
    preset["prior"].update(continuous_outcome_prob=0., survival_outcome_prob=1.)
    block = pr.profile_mixture(lib, preset, replace(TINY, realized_draws=3), BUCKETS)["realized"]["n_ctx=80"]
    assert block["all"]["n"] == 0 and block["by_outcome"]["rmst"]["n"] == 3
    example = {"meta": {"outcome_type": "continuous"}, "y": np.array([0., 2., 1e9]),
               "true_ite": np.array([1., 3., 2.])}
    assert pr._endpoint_draw(example, 2)["mean_effect"] == 2.
    example["meta"] = {"outcome_type": "rmst", "horizon_days": 180., "scale": "fraction_of_horizon",
                       "ite_sd_days": 9., "rmst": {"effect_structure": "homogeneous", "early": 1., "late": 1.}}
    example["true_ite"] = np.array([.1, .2])
    days = pr._endpoint_draw(example, 2)
    assert days["ite_sd"] == 9. and days["mean_effect"] == pytest.approx(27.) and not days["exact_zero"]
    assert days["hazard_effect"] == "common constant HR"
    example["meta"]["rmst"]["early"] = 0.
    assert pr._endpoint_draw(example, 2)["hazard_effect"] == "common time-varying HR"


def test_stream_b_profile_applies_tabular_sampling_and_names_binary_scope(tmp_path):
    path = str(write_library(tmp_path / "lib.json"))
    mm = pr.multimodal_preset(1, explicit="MultimodalTabularPFN")
    assert mm["stream_b_tabular_prob"] == .60
    for prob in (0., 1.):
        result = pr.profile_stream_b(path, dict(mm, stream_b_tabular_prob=prob, paraphrase_bank=None),
                                     replace(TINY, stream_b_episodes=2, stream_b_max_patients=60), library_prob=1.)
        assert result["profile_scope"] == "binary_source_mechanisms"
        assert result["extra_tabular"]["share"] == prob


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
                              skip=("mixture", "stream_c"))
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
# Stream C


def _stream_c_library(path: Path, prob: float, *programs: dict) -> Path:
    entries = [{"name": f"rec{k}", "weight": 1.0, "program": prog} for k, prog in enumerate(programs)]
    return write_library(path, stream_c={"record_program_prob": prob, "record_programs": entries})


def _stream_c(path: Path, cache: Path, mm: dict, s: pr.ProfileSettings = TINY) -> dict:
    return pr.profile_stream_c(str(path), load_library(path, use_cache=False), mm, s, cache_dir=cache,
                               cache_source="override")


def test_stream_c_context_sizes_are_drawn_as_training_draws_them():
    from oci.longitudinal.multimodal_pfn import _sample_log_uniform_int

    mm = pr.multimodal_preset(1)
    for s in (TINY, replace(TINY, stream_c_max_patients=0), replace(TINY, seed=7, stream_c_episodes=20)):
        hi = min(mm["rich_max_context"], s.stream_c_max_patients or mm["rich_max_context"])
        sizes = pr.stream_c_sizes(mm, s)
        assert len(sizes) == s.stream_c_episodes and all(seed % 2 == 0 for seed, _ in sizes)
        assert [n for _, n in sizes] == [
            _sample_log_uniform_int(np.random.default_rng([s.seed, k + 1, 7927]), mm["rich_min_context"], hi)
            for k in range(s.stream_c_episodes)]
        assert len({seed for seed, _ in sizes}) == len(sizes)


def test_stream_c_profiles_unified_without_bound_program(rich_cache):
    from oci.tabular_pfn.prior import UNIFIED_LIBRARY

    lib = load_library(UNIFIED_LIBRARY)
    result = _stream_c(lib.path, rich_cache, small_mm(rich_prob=0.25),
                       replace(TINY, stream_c_episodes=8))
    assert result["status"] == "measured"
    assert result["source"]["unified"]["k"] == result["bound"]["k"] > 0
    assert result["effective"]["inert"] == 0 and result["effective"]["checks"] > 0


def test_stream_c_counts_binding_and_record_fallbacks(rich_cache, tmp_path):
    from oci.longitudinal.rich_cache import RichRecordsEpisodeStore

    # A record program reading a disease slot can read an episode only when every patient is from one
    # cohort; elsewhere the record path falls back to a bound tabular program.
    lib = _stream_c_library(tmp_path / "lib.json", 1.0, record_program(effect="disease_0"))
    mm = small_mm(rich_prob=0.25)
    sc = _stream_c(lib, rich_cache, mm, replace(TINY, stream_c_episodes=12, stream_c_effective_episodes=0))
    n, bound, one = sc["episodes"], sc["bound"]["k"], sc["one_cohort"]["k"]
    assert sc["status"] == "measured" and n == 12 and bound == n and 0 < one < n
    assert sc["record_path"]["k"] == n and sc["record_fallback"]["k"] == n - one
    assert sc["kind"]["record"]["k"] == one and sc["kind"]["tabular_bound"]["k"] == n - one
    assert sc["failures"] == {"record_unreadable": n - one} and sc["skipped"]["k"] == 0
    assert sc["training_share"] == pytest.approx(0.25)
    assert sc["effective"]["n"] == 0 and sc["split_patients"] == 1300 and sc["split_cohorts"] == 3
    assert sum(sc["scope"][k]["k"] for k in pr.STREAM_C_SCOPES) == n
    assert "a tabular program bound" in "\n".join(pr._stream_c_markdown(sc))
    # Each episode as stream_c_episode records it, against the store's own selection.
    store = RichRecordsEpisodeStore(rich_cache)
    library = load_library(lib, use_cache=False)
    for seed, n_ctx in pr.stream_c_sizes(mm, replace(TINY, stream_c_episodes=12)):
        rec = pr.stream_c_episode(store, seed, n_ctx, 16, TINY, sampler=None, record_programs=list(
            library.stream_c["record_programs"]), record_program_prob=1.0, within_cohort_prob=0.65)
        sel, scope = store.select_patients(store.episode_rngs(seed)[0], n_ctx, 16, 0.65)
        assert rec["n_patients"] == len(sel) and rec["scope"] == scope.split(":")[0]
        one_cohort = len(np.unique(store.cohort_index[sel])) == 1
        assert rec["one_cohort"] == one_cohort and rec["use_record"]
        assert rec["record_fallback"] == (not one_cohort)
        if one_cohort:
            assert rec["bound"] and rec["kind"] == "record"


def test_stream_c_thins_notes_at_the_presets_note_presence_probability(rich_cache, tmp_path):
    lib = _stream_c_library(tmp_path / "lib.json", 0.0, record_program())
    assert pr.MULTIMODAL_DEFAULTS["rich_note_presence_prob"] == 0.35
    for prob, expect in ((0.0, "none"), (1.0, "all")):
        sc = _stream_c(lib, rich_cache, small_mm(rich_note_presence_prob=prob, rich_capture_prob=0.0))
        assert sc["context"]["note_presence_prob"] == prob
        assert sc["thinned"]["k"] == (0 if expect == "none" else sc["episodes"])
        assert sc["captured"]["k"] == 0
    sc = _stream_c(lib, rich_cache, small_mm(rich_note_presence_prob=0.0, rich_capture_prob=1.0,
                                             rich_longitudinal_prob=1., rich_notes_only_prob=0.))
    assert sc["context"]["capture_prob"] == 1 and sc["captured"]["k"] == sc["episodes"]
    mm = pr.multimodal_preset(1, explicit="MultimodalTabularPFN")
    assert mm["kind"] == "explicit" and not mm["definitive"]
    assert mm["rich_longitudinal_documented_prob"] == mm["rich_longitudinal_prob"] == mm["rich_notes_only_prob"] == .25
    assert mm["rich_cache_dir"] == "artifacts/rich_records_cache_mixed_rmst"
    fused = small_mm(rich_note_presence_prob=0., rich_capture_prob=1., rich_longitudinal_prob=0.,
                     rich_notes_only_prob=0., rich_longitudinal_documented_prob=1.)
    sc = _stream_c(lib, rich_cache, fused)
    assert sc["context"]["longitudinal_documented_prob"] == 1
    assert sc["captured"]["k"] == sc["episodes"]


def test_stream_c_record_share_follows_the_library_probability(rich_cache, tmp_path):
    mm = small_mm()
    sizes = pr.stream_c_sizes(mm, TINY)
    for prob in (0.0, 0.5, 1.0):
        lib = _stream_c_library(tmp_path / f"lib{prob}.json", prob, record_program())
        sc = _stream_c(lib, rich_cache, mm)
        expected = sum(np.random.default_rng([seed, 4513]).random() < prob for seed, _ in sizes)
        assert sc["record_path"]["k"] == expected and sc["record_program_prob"] == prob
        assert sc["kind"]["record"]["k"] == sc["bound_by_path"]["record"]["k"] == expected
        assert sc["source"]["record"]["k"] == expected
        assert sc["source"]["grammar"]["k"] + sc["source"]["named"]["k"] == sc["kind"]["tabular_bound"]["k"]
        assert pr.flat_metrics({"stream_c": sc})["stream_c.record_share"] == sc["kind"]["record"]["share"]
    plain = _stream_c(write_library(tmp_path / "plain.json"), rich_cache, mm)
    assert plain["record_programs"] == 0 and plain["record_path"]["k"] == 0 and plain["kind"]["record"]["k"] == 0


def test_stream_c_effective_inputs_replay_record_and_bound_programs(rich_cache, tmp_path):
    from oci.longitudinal.rich_cache import RichRecordsEpisodeStore
    from oci.tabular_pfn.program_prior import (
        library_record_programs,
        sample_library_program,
    )

    lib = _stream_c_library(tmp_path / "lib.json", 0.5, record_program())
    s = replace(TINY, stream_c_episodes=10, stream_c_effective_episodes=10)
    sc = _stream_c(lib, rich_cache, small_mm(), s)
    eff = sc["effective"]
    assert eff["n"] == sc["bound"]["k"] == 10
    assert eff["replay_mismatches"] == 0 and eff["episode_mismatches"] == 0
    rec, tab = eff["by_kind"]["record"], eff["by_kind"]["tabular_bound"]
    assert rec["n"] > 0 and tab["n"] > 0 and rec["n"] + tab["n"] == 10
    # Treatment reads ecog, the effect reads ses_barrier_score, and nothing feeds both equations.
    assert rec["t_ge1"]["share"] == 1.0 and rec["d_ge1"]["share"] == 1.0 and rec["conf_ge2"]["k"] == 0
    assert set(eff["headline"]) >= set(pr.STREAM_C_EFFECTIVE_BY_KIND)
    flat = pr.flat_metrics({"stream_c": sc})
    assert flat["stream_c.effective.d_ge1"] == eff["headline"]["d_ge1"]["share"]
    # One record-bound episode in detail: variables are the requires columns, and the recorded
    # propensity and risks are the episode's own (a perturbed risk is a mismatch).
    store = RichRecordsEpisodeStore(rich_cache)
    library = load_library(lib, use_cache=False)
    programs = library_record_programs(library)
    seed, n_ctx = pr.stream_c_sizes(small_mm(), s)[0]
    ep = pr.stream_c_episode(store, seed, n_ctx, 16, s, sampler=partial(sample_library_program, library),
                             record_programs=programs, record_program_prob=1.0, within_cohort_prob=0.65,
                             effective_rng=np.random.default_rng(3))
    mech = ep["mechanism"]
    assert ep["kind"] == "record" and mech["replay_ok"] and mech["episode_ok"] is True
    assert [v["read_slots"] for v in mech["variables"]] == [["treatment"], ["outcome"], ["effect"]]
    assert [(v["eff_t"], v["eff_d"]) for v in mech["variables"]] == [(True, False), (False, False), (False, True)]
    drawn = store.episode_mechanism(seed, n_ctx, 16, record_programs=programs, record_program_prob=1.0)
    sel, dgp = drawn["sel"], drawn["dgp"]
    index = {name: j for j, name in enumerate(store.documented_columns)}
    table = {name: store.documented[sel, index[name]] for name in ("ecog", "ldh", "ses_barrier_score")}
    program = cp.canonicalize(dgp["bound_program"])
    bad = dict(dgp, p0=dgp["p0"] + 1e-9)
    assert pr.record_mechanism_sensitivity(program, table, len(sel), np.random.default_rng(3), s,
                                           outcomes=dgp)["episode_ok"] is True
    assert pr.record_mechanism_sensitivity(program, table, len(sel), np.random.default_rng(3), s,
                                           outcomes=bad)["episode_ok"] is False


def test_a_missing_or_unusable_rich_cache_is_a_missing_layer(rich_cache, tmp_path):
    lib = write_library(tmp_path / "lib.json")
    mm = small_mm()
    no_dir = pr.profile_stream_c(str(lib), load_library(lib, use_cache=False), mm, TINY, cache_dir=None,
                                 cache_source="multimodal_preset")
    assert (no_dir["status"], no_dir["missing_reason"], no_dir["episodes"]) == ("missing", "no_rich_cache_dir", 0)
    assert pr.stream_c_cache_dir({"rich_cache_dir": None}) == (None, "multimodal_preset")
    assert _stream_c(lib, tmp_path / "absent", mm)["missing_reason"] == "no_cache_manifest"
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "manifest.json").write_text(json.dumps({"format": "other"}))
    gone = _stream_c(lib, broken, mm)
    assert gone["missing_reason"] == "cache_unreadable" and gone["error"] == "ValueError"
    assert gone["cache"]["manifest_sha256"] == hashlib.sha256((broken / "manifest.json").read_bytes()).hexdigest()
    # Stage-3 training refuses record programs that read columns the cache does not document.
    odd = _stream_c_library(tmp_path / "odd.json", 0.5, record_program(effect="hnscc_p16"))
    refused = _stream_c(odd, rich_cache, mm)
    assert refused["missing_reason"] == "record_programs_read_undocumented_columns"
    assert refused["record_programs_unreadable"] == 1
    for layer in (no_dir, gone, refused):
        assert pr.flat_metrics({"stream_c": layer}).get("stream_c.bound_rate") is None
        assert pr._stream_c_markdown(layer)[0].startswith("## Stream C: not measured")
        assert "status=missing" in pr._stream_c_console(layer)[0]


def test_preset_and_override_rich_caches_resolve_like_training(tmp_path):
    mm = pr.multimodal_preset(1)
    preset_dir = (pr.REPO_ROOT / mm["rich_cache_dir"]).resolve()
    assert pr.stream_c_cache_dir(mm) == (preset_dir, "multimodal_preset")
    assert pr.stream_c_cache_dir(mm, preset_dir) == (preset_dir, "multimodal_preset")
    assert pr.stream_c_cache_dir(mm, tmp_path) == (tmp_path.resolve(), "override")
    assert pr.stream_c_cache_dir(dict(mm, rich_cache_dir=str(tmp_path)), tmp_path) == (tmp_path.resolve(),
                                                                                        "multimodal_preset")


# ---------------------------------------------------------------------------
# Whole profiles, staleness, policy, and comparison


@pytest.fixture(scope="module")
def tiny_profile(tmp_path_factory, rich_cache):
    path = write_library(tmp_path_factory.mktemp("lib") / "lib.json")
    prof = pr.profile_library(path, round_number=1, label="fixture", settings=TINY, p_buckets=BUCKETS,
                              rich_cache_dir=rich_cache)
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
    assert prof["stream_c"]["episodes"] == 8 and prof["stream_c"]["status"] == "measured"
    assert prof["stream_c"]["cache"]["source"] == "override"
    assert set(prof["runtime_s"]) >= {"grammar", "named", "mixture", "stream_b", "stream_c", "total"}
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
    assert "## Stream C (episodes = 8" in text and "Effective inputs on bound Stream C draws" in text


def _without_stream_c(prof: dict, reason: str = "no_cache_manifest") -> dict:
    out = json.loads(json.dumps(prof))
    sc = out["stream_c"]
    out["stream_c"] = {"cache": dict(sc["cache"], manifest_sha256=None), "rich_prob": sc["rich_prob"],
                       "status": "missing", "missing_reason": reason, "episodes": 0}
    return out


def _stream_c_tokens(problems: list[str]) -> list[str]:
    return [p for p in problems if "stream_c" in p and not p.startswith("settings:")]


def test_stream_c_is_required_for_a_freeze_audit_only_when_the_preset_trains_on_it(tiny_profile, tmp_path):
    _, prof = tiny_profile
    policy, _ = pr.load_policy(REPO / pr.POLICY_PATH)
    assert prof["multimodal_preset"]["rich_prob"] > 0 and pr.stream_c_required(prof)
    measured = pr.audit_problems(prof, policy)
    assert "stream_c_cache_override" in measured and not any(p.startswith("layers_missing") for p in measured)
    on_preset = json.loads(json.dumps(prof))
    on_preset["stream_c"]["cache"]["source"] = "multimodal_preset"
    assert _stream_c_tokens(pr.audit_problems(on_preset, policy)) == []
    missing = pr.audit_problems(_without_stream_c(prof), policy)
    assert "layers_missing:stream_c" in missing and "stream_c_missing:no_cache_manifest" in missing
    absent = json.loads(json.dumps(prof))
    del absent["stream_c"]
    assert "stream_c_missing:not_measured" in pr.audit_problems(absent, policy)
    skipped = dict(_without_stream_c(prof), skipped=["stream_c"])
    assert _stream_c_tokens(pr.audit_problems(skipped, policy)) == ["skipped:stream_c"]
    for case in (_without_stream_c(prof), absent):
        case["multimodal_preset"]["rich_prob"] = 0.0
        assert not pr.stream_c_required(case)
        assert _stream_c_tokens(pr.audit_problems(case, policy)) == []
    # The rest of a profile is measured when the cache is missing.
    lib = write_library(tmp_path / "lib.json")
    rest = pr.profile_library(lib, round_number=1, label="x", settings=replace(TINY, grammar_draws=4,
                              effective_draws=1), p_buckets=BUCKETS, skip=("mixture", "stream_b"),
                              rich_cache_dir=tmp_path / "absent")
    assert rest["grammar"]["n"] == 4 and rest["stream_c"]["missing_reason"] == "no_cache_manifest"
    assert "stream_c" in rest["runtime_s"] and "stream_c" not in rest["skipped"]
    assert "## Stream C: not measured (no_cache_manifest)" in pr.profile_markdown(rest)


def test_a_changed_rich_cache_makes_a_profile_stale(tiny_profile, rich_cache, tmp_path):
    path, prof = tiny_profile
    moved = json.loads(json.dumps(prof))
    copy = tmp_path / "cache"
    copy.mkdir()
    (copy / "manifest.json").write_bytes((rich_cache / "manifest.json").read_bytes())
    moved["stream_c"]["cache"]["dir"] = str(copy)
    assert pr.profile_status(moved, path, round_number=1) == []
    (copy / "manifest.json").write_bytes((rich_cache / "manifest.json").read_bytes() + b"\n")
    assert pr.profile_status(moved, path, round_number=1) == ["rich_cache"]
    (copy / "manifest.json").unlink()
    assert pr.profile_status(moved, path, round_number=1) == ["rich_cache"]
    # A profile whose cache was missing is stale once the cache appears.
    missing = _without_stream_c(prof)
    missing["stream_c"]["cache"]["dir"] = str(copy)
    assert pr.profile_status(missing, path, round_number=1) == []
    (copy / "manifest.json").write_bytes((rich_cache / "manifest.json").read_bytes())
    assert pr.profile_status(missing, path, round_number=1) == ["rich_cache"]
    # A rich_cache.py change is a code change.
    assert "oci/longitudinal/rich_cache.py" in pr.SOURCE_FILES


def test_profile_hash_covers_stream_data_imports():
    """Include lazy and relative imports in the practice and record generators."""
    import ast
    from importlib.util import resolve_name

    hashed = set(pr.SOURCE_FILES)
    assert "missing" not in pr.source_hashes().values()
    required = {
        "synthetic_data/longitudinal_history.py", "synthetic_data/rich_records/contract.py",
        "synthetic_data/rich_records/documented.py", "synthetic_data/rich_records/vocab.py",
        "oci/longitudinal/rich_cache_io.py", "oci/longitudinal/rich_cache_vocab.py",
    }
    assert required <= hashed
    # The profiler simulates records and binds mechanisms. It does not call
    # the LLM renderers or build neural/lexical feature matrices.
    stream_sources = required | {
        "oci/rounds/profile.py", "synthetic_data/longitudinal.py", "oci/longitudinal/rich_cache.py",
        "oci/longitudinal/record_capture.py", "oci/longitudinal/captured_documented.py",
    }
    outside_profile = {
        "synthetic_data.config", "synthetic_data.designed_history", "synthetic_data.dgp_terms",
        "synthetic_data.generator", "synthetic_data.llm_client", "synthetic_data.prompts",
        "synthetic_data.reequation", "synthetic_data.saved_dgp", "oci.longitudinal.mmai_v23",
        "oci.longitudinal.multimodal_pfn", "oci.longitudinal.note_numbers",
    }
    for rel in sorted(stream_sources):
        package = ".".join(Path(rel).parent.parts)
        for node in ast.walk(ast.parse((pr.REPO_ROOT / rel).read_text())):
            if isinstance(node, ast.ImportFrom):
                base = resolve_name("." * node.level + (node.module or ""), package)
                names = [base, *(f"{base}.{a.name}" for a in node.names)]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                continue
            for name in names:
                path = name.replace(".", "/") + ".py"
                if name not in outside_profile and (pr.REPO_ROOT / path).is_file():
                    assert path in hashed, (rel, name)


def test_comparisons_refuse_profiles_on_different_rich_caches(tiny_profile):
    _, prof = tiny_profile
    other = json.loads(json.dumps(prof))
    other["label"] = "other"
    result = pr.compare(prof, [other], None)
    assert result["rich_cache_manifest_sha256"] == prof["stream_c"]["cache"]["manifest_sha256"]
    rows = {row["metric"]: row for row in result["rows"]}
    assert rows["stream_c.bound"]["baseline"] == prof["stream_c"]["bound"]
    assert rows["stream_c.effective.d_ge1"]["baseline"] == prof["stream_c"]["effective"]["headline"]["d_ge1"]
    for changed in (dict(other["stream_c"]["cache"], manifest_sha256="0" * 64), None):
        if changed is None:
            other = _without_stream_c(other)
        else:
            other["stream_c"]["cache"] = changed
        with pytest.raises(pr.ProfileError, match="different rich caches"):
            pr.compare(prof, [other], None)
    stale = dict(result, rich_cache_manifest_sha256="0" * 64)
    found = pr.comparison_problems(stale, library_sha256=prof["library"]["sha256"], profile=prof, policy=None,
                                   policy_sha256=None)
    assert "comparison rich cache differs from the profile's" in found
    found = pr.comparison_problems(result, library_sha256=prof["library"]["sha256"], profile=prof, policy=None,
                                   policy_sha256=None)
    assert "comparison rich cache differs from the profile's" not in found


def test_the_stream_c_guardrail_rejects_a_lower_binding_rate_and_a_missing_layer(tiny_profile):
    _, prof = tiny_profile
    policy = json.loads((REPO / pr.POLICY_PATH).read_text())
    names = list(policy["guardrails"])
    assert names[names.index("stream_b.bound_rate") + 1] == "stream_c.bound_rate"
    spec = policy["guardrails"]["stream_c.bound_rate"]
    assert spec["max_decrease"] == 0.05 and spec["requires_layer"] == "stream_c"
    assert "rich_prob > 0" in spec["note"]
    only = {"guardrails": {"stream_c.bound_rate": policy["guardrails"]["stream_c.bound_rate"]}}
    base = pr.flat_metrics(prof)
    rate = base["stream_c.bound_rate"]
    assert rate == prof["stream_c"]["bound"]["share"]
    ev = {label: pr.evaluate_targets(dict(base, **{"stream_c.bound_rate": value}), only, base)
          for label, value in (("down6", rate - 0.06), ("down4", rate - 0.04), ("missing", None))}
    assert ev["down6"]["guardrails_ok"] is False and ev["down4"]["guardrails_ok"] is True
    assert ev["missing"]["missing"] == ["guardrail:stream_c.bound_rate"]
    no_layer = pr.flat_metrics(_without_stream_c(prof))
    assert "stream_c.bound_rate" not in no_layer
    ev["no_layer"] = pr.evaluate_targets(no_layer, only, base)
    ranking = pr.rank_candidates(ev)
    assert ranking["order"] == ["down4"]
    assert ranking["rejected"]["missing"] == ranking["rejected"]["no_layer"] == [
        "incomplete:guardrail:stream_c.bound_rate"]
    assert ranking["rejected"]["down6"] == ["guardrail:stream_c.bound_rate"]
    # Where training never draws Stream C the guardrail does not apply: no value is needed and
    # a lower rate is not a failure.
    assert pr.stream_c_required(prof) and pr.inapplicable_layers(prof) == ()
    off = dict(json.loads(json.dumps(prof)))
    off["multimodal_preset"] = dict(off["multimodal_preset"], rich_prob=0.0)
    assert pr.inapplicable_layers(off) == ("stream_c",)
    for label, metrics in (("no_layer", no_layer), ("down6", dict(base, **{"stream_c.bound_rate": rate - 0.06}))):
        res = pr.evaluate_targets(metrics, only, base, inapplicable_layers=pr.inapplicable_layers(off))
        assert res["missing"] == [] and res["guardrails_ok"] is None, label
        assert res["guardrails"][0]["not_applicable"] is True and res["guardrails"][0]["ok"] is None


def test_an_old_profile_without_stream_c_loads_renders_and_compares(tiny_profile, tmp_path):
    path, prof = tiny_profile
    old = json.loads(json.dumps(prof))
    del old["stream_c"], old["runtime_s"]["stream_c"]
    for key in ("stream_c_episodes", "stream_c_effective_episodes", "stream_c_max_patients"):
        del old["settings"][key]
    for key in [k for k in old["multimodal_preset"] if k.startswith("rich_")]:
        del old["multimodal_preset"][key]
    json_path, md_path = pr.save_profile(old, tmp_path)
    loaded = json.loads(json_path.read_text())
    assert pr.ProfileSettings.from_dict(loaded["settings"]).stream_c_episodes == pr.ProfileSettings().stream_c_episodes
    assert "Stream C" not in md_path.read_text() and pr.console_lines(loaded)
    assert not any(k.startswith("stream_c.") for k in pr.flat_metrics(loaded))
    assert pr.profile_status(loaded, path) == []
    policy, _ = pr.load_policy(REPO / pr.POLICY_PATH)
    assert not pr.stream_c_required(loaded)
    assert _stream_c_tokens(pr.audit_problems(loaded, policy)) == []
    other = dict(json.loads(json.dumps(loaded)), label="other")
    result = pr.compare(loaded, [other], policy)
    assert result["rich_cache_manifest_sha256"] is None
    assert {row["metric"]: row["baseline"] for row in result["rows"]}["stream_c.bound"] is None
    # Its preset records no Stream C, so the Stream C guardrail does not apply to the comparison.
    assert result["policy"]["other"]["missing"] == []
    md = pr.comparison_markdown(result)
    assert "stream_c.bound" in md and "| stream_c.bound_rate | - | - | max_decrease 0.05 | not applicable |" in md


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
         "--realized-draws", "4", "--context-sizes", "80", "--skip", "stream_b", "--skip", "stream_c"]


READY_FLAGS = ["--grammar-draws", "20", "--rows", "100", "--effective-draws", "4", "--mixture-draws", "8",
               "--realized-draws", "4", "--context-sizes", "80", "--stream-c-episodes", "4",
               "--stream-c-effective-episodes", "2", "--stream-c-max-patients", "200", "--stream-b-episodes", "1",
               "--stream-b-max-patients", "60"]
READY_SETTINGS = replace(pr.ProfileSettings(), grammar_draws=20, rows=100, effective_draws=4, mixture_draws=8,
                         realized_draws=4, context_sizes=(80,), stream_b_episodes=1, stream_b_max_patients=60,
                         stream_c_episodes=4, stream_c_effective_episodes=2, stream_c_max_patients=200)
#: A reduced policy whose measures a 20-draw profile always has (the gate logic, not the bands, is tested).
READY_POLICY = {
    "targets": {"grammar.ge4_inputs": {"band": [0.2, 0.35], "tolerance": 0.05, "functional": "effective.any_ge4",
                                       "direction": "same"},
                "mixture.p_le_10": {"band": [0.23, 0.37], "tolerance": 0.02}},
    "guardrails": {"grammar.intended_null": {"max_abs_change": 0.02}, "stream_b.bound_rate": {"max_decrease": 0.05},
                   "stream_c.bound_rate": {"max_decrease": 0.05}, "cost.mean_nodes": {"max_ratio": 2.0}},
    "max_top_level_mass_moved": 0.05,
}


@pytest.fixture
def round_two(tmp_path, monkeypatch, rich_cache):
    """A fake repository with round 1's library, a round-2 library, a round-2 tabular preset, a
    reduced policy, the tiny profile settings standing in for the policy's standard ones, and a
    copy of the tiny rich cache as the multimodal preset's cache."""

    import shutil

    from oci.longitudinal import multimodal_pfn_presets as mm_presets
    from oci.tabular_pfn import presets as tabular_presets

    env = _fake_repo(tmp_path)
    cache = shutil.copytree(rich_cache, tmp_path / "rich_cache")
    mm_name = "MultimodalTabularPFN_programs_round01"
    preset = json.loads(json.dumps(mm_presets.PRESETS[mm_name]))
    preset["train"]["rich_cache_dir"] = str(cache)
    monkeypatch.setitem(mm_presets.PRESETS, mm_name, preset)
    policy = json.loads((REPO / pr.POLICY_PATH).read_text())
    policy.update(READY_POLICY)
    # The profile audit alone (the optimizer gate: test_rounds_optimizer and the test below).
    policy.pop("optimizer")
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


def test_freeze_readiness_adds_the_optimizer_gate_from_its_first_round(round_two, capsys):
    from oci.rounds import state

    env, base, lib, policy_path = round_two
    state.log_event(env, "library_frozen", 1, library_sha256=hashlib.sha256(base.read_bytes()).hexdigest())
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", *READY_FLAGS], env=env) == 0
    capsys.readouterr()
    assert _readiness(env, lib) == []
    policy = json.loads(policy_path.read_text())
    policy["optimizer"] = json.loads((REPO / pr.POLICY_PATH).read_text())["optimizer"]
    policy["optimizer"]["applies_from_round"] = 3
    policy_path.write_text(json.dumps(policy, indent=1))
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", *READY_FLAGS], env=env) == 0
    capsys.readouterr()
    assert _readiness(env, lib) == []  # round 2 precedes the optimizer's first round
    policy["optimizer"]["applies_from_round"] = 2
    policy_path.write_text(json.dumps(policy, indent=1))
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", *READY_FLAGS], env=env) == 0
    capsys.readouterr()
    assert _readiness(env, lib) == [("optimizer decision missing (run `python -m oci.rounds library optimize "
                                     "--round 2`)")]
    # An override naming the library stands in for the decision.
    folder = cli.candidates_dir(env, 2)
    folder.mkdir(parents=True)
    sha = hashlib.sha256(lib.read_bytes()).hexdigest()
    (folder / "override.json").write_text(json.dumps({"schema": "oci_prior_optimizer_override_v1",
                                                      "library_sha256": sha, "reason": "a new family",
                                                      "decided_by": "user"}))
    assert _readiness(env, lib) == []


def test_objective_counts_a_target_that_is_also_an_event_once_and_needs_every_measure():
    policy = json.loads((REPO / pr.POLICY_PATH).read_text())
    policy["targets"] = {"grammar.one_input": {"min": 0.15, "tolerance": 0.03},
                         "grammar.ge4_inputs": {"band": [0.2, 0.35], "tolerance": 0.05}}
    metrics = {"grammar.one_input": 0.09, "grammar.ge4_inputs": 0.45}
    plain = pr.objective_score(metrics, policy)
    assert plain["standing"] == pytest.approx(0.06 / 0.03 + 0.1 / 0.05) and plain["total"] == plain["standing"]
    goals = {"grammar.one_input": {"goal": 0.14, "direction": "increase", "tolerance": 0.02}}
    with_event = pr.objective_score(metrics, policy, goals)
    assert with_event["standing_terms"] == {"grammar.ge4_inputs": pytest.approx(2.0)}
    assert with_event["events"] == {"grammar.one_input": pytest.approx(0.05 / 0.02)}
    assert with_event["total"] == pytest.approx(2.0 + 2.5)
    assert pr.objective_score({"grammar.one_input": 0.2}, policy)["total"] is None
    assert pr.supported_change(pr.share(600, 1000), pr.share(500, 1000), "increase")["supported"]
    assert not pr.supported_change(pr.share(52, 100), pr.share(50, 100), "increase")["supported"]
    assert not pr.supported_change(pr.share(600, 1000), pr.share(500, 1000), "decrease")["supported"]


def test_freeze_readiness_needs_stream_c_on_the_presets_rich_cache(round_two, capsys, monkeypatch, tmp_path):
    import shutil

    from oci.longitudinal import multimodal_pfn_presets as mm_presets
    from oci.rounds import state

    env, base, lib, _ = round_two
    state.log_event(env, "library_frozen", 1, library_sha256=hashlib.sha256(base.read_bytes()).hexdigest())
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", *READY_FLAGS], env=env) == 0
    out = capsys.readouterr().out
    cache = Path(mm_presets.PRESETS["MultimodalTabularPFN_programs_round01"]["train"]["rich_cache_dir"])
    sha = hashlib.sha256((cache / "manifest.json").read_bytes()).hexdigest()
    assert f"stream_c cache_sha256={sha[:16]} source=multimodal_preset" in out and "stream_c effective n=" in out
    assert _readiness(env, lib) == []
    folder = env.repo_root / pr.PROFILE_DIR / "round_02"
    assert json.loads((folder / "comparison.json").read_text())["rich_cache_manifest_sha256"] == sha
    # A changed cache makes the profile stale.
    manifest = (cache / "manifest.json").read_bytes()
    (cache / "manifest.json").write_bytes(manifest + b"\n")
    assert "profile stale (rich_cache)" in _readiness(env, lib)
    (cache / "manifest.json").write_bytes(manifest)
    assert _readiness(env, lib) == []
    # Another cache (--rich-cache-dir) is not a freeze audit, even with the same contents.
    other = shutil.copytree(cache, tmp_path / "other_cache")
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", *READY_FLAGS, "--rich-cache-dir",
                     str(other)], env=env) == 0
    assert "source=override" in capsys.readouterr().out
    assert "profile incomplete (stream_c_cache_override)" in _readiness(env, lib)
    # Without the preset's cache, the layer is missing and the comparison cannot rank the library.
    preset = json.loads(json.dumps(mm_presets.PRESETS["MultimodalTabularPFN_programs_round01"]))
    preset["train"]["rich_cache_dir"] = str(tmp_path / "absent")
    monkeypatch.setitem(mm_presets.PRESETS, "MultimodalTabularPFN_programs_round01", preset)
    assert cli.main(["library", "profile", "--round", "2", "--against", "1", *READY_FLAGS], env=env) == 0
    assert "status=missing reason=no_cache_manifest" in capsys.readouterr().out
    found = _readiness(env, lib)
    assert "profile incomplete (layers_missing:stream_c; stream_c_missing:no_cache_manifest)" in found
    assert "comparison rejects this library (round_02: incomplete:guardrail:stream_c.bound_rate)" in found


def test_cli_stream_c_prints_aggregates_and_hashes_only_and_reuses_on_one_cache(tmp_path, capsys, rich_cache):
    import shutil

    env = _fake_repo(tmp_path)
    _stream_c_library(env.library_path(1), 0.5, record_program(), record_program("frailty_count", "ldh", "disease_0"))
    flags = [*FLAGS[:-2], "--stream-c-episodes", "6", "--stream-c-effective-episodes", "3",
             "--stream-c-max-patients", "200"]
    assert cli.main(["library", "profile", "--round", "1", "--rich-cache-dir", str(rich_cache), *flags], env=env) == 0
    out = capsys.readouterr().out
    assert "stream_c cache_sha256=" in out and "source=override" in out and "episodes=6" in out
    assert "reused=no" in out
    for name in ("ecog", "ldh", "ses_barrier", "frailty", "disease_", "fixture_record", "rec0", "rec1", "wsum("):
        assert name not in out, name
    assert not re.search(r"\bc\d+[A-Z]", out)
    saved = json.loads((env.repo_root / pr.PROFILE_DIR / "round_01" / "round_01.json").read_text())
    assert saved["stream_c"]["episodes"] == 6 and saved["settings"]["stream_c_episodes"] == 6
    assert cli.main(["library", "profile", "--round", "1", "--rich-cache-dir", str(rich_cache), *flags], env=env) == 0
    assert "reused=yes" in capsys.readouterr().out
    other = shutil.copytree(rich_cache, tmp_path / "other")
    assert cli.main(["library", "profile", "--round", "1", "--rich-cache-dir", str(other), *flags], env=env) == 0
    assert "reused=no" in capsys.readouterr().out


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


def test_stream_b_profile_uses_training_context_cap_before_adding_queries():
    mm = pr.multimodal_preset(1)
    assert mm["simulated_max_context"] == 5000
    sizes = pr.stream_b_sizes(mm, pr.ProfileSettings(stream_b_episodes=1000))
    assert 4500 < max(sizes) - mm["query_size"] <= 5000
