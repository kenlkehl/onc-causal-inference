"""End-to-end tests of the prior rounds (``python -m oci.rounds``) in temporary roots.

Every test builds its own repository root (program file, library, raw-X baseline
settings), sealed root (with a ``SEALED`` marker), and heldout_bench stand-in; nothing
reads the real sealed root.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import causal_programs as cp
from oci.evaluation import sealed
from oci.evaluation.heldout_data import PROGRAM_DRAW_PATTERN, is_program_draw
from oci.rounds import cli, evaluation, heldout, methods, prereg, state
from oci.rounds.config import KINDS, RoundsEnv, RoundsError, load_program

REPO = Path(__file__).resolve().parents[1]
_FLOATS = sealed._FLOAT_TEXT

SCHEMA_JSON = {
    "schema": "heldout_bench_program_columns_v1",
    "arms": ["pilot", "validation", "test_iid", "test_shift"],
    "outcome": "binary",
    "contexts": ["cll"],
    "generators": {
        "notes_only": {"columns": [{"name": n, "requires_entry": n} for n in ("ecog", "albumin", "ldh", "age")],
                       "context_columns": True, "description": "notes"},
        "pros_only": {"columns": [{"name": "pro_count_180", "requires_entry": "pro_count_180"}],
                      "context_columns": False, "description": "PROs"},
    },
    "context_columns": {"cll": [{"name": "cll.ighv", "requires_entry": "cll.ighv", "context": "cll"}]},
}


def col(name):
    return {"op": "col", "name": name}


def tabular_spec(p: int, *, treat_rate: float = 0.42, control_risk: float = 0.7) -> dict:
    """A tabular program with P = p (control_risk outside the grammar grid's range, so out of support)."""

    roles = ["confounder", "modifier"] + ["noise"] * (p - 2)
    columns = [{"name": f"x{i}", "type": "continuous_gaussian", "role": role} for i, role in enumerate(roles)]
    return {"schema": "causal_program_v1", "kind": "tabular", "cell": "primary", "columns": columns,
            "treatment": col("x0"), "outcome": col("x0"), "effect": col("x1"), "link": "logit",
            "targets": {"treat_rate": treat_rate, "control_risk": control_risk, "regime": "benefit",
                        "effect_size": 0.5}}


def record_spec(*, simple: bool = False) -> dict:
    if simple:
        t = o = e = col("ecog")
        requires = ["ecog"]
    else:
        requires = ["ecog", "albumin", "ldh"]
        t = {"op": "wsum", "terms": [{"w": 1.0, "e": {"op": "tanh", "arg": col("ecog")}},
                                     {"w": -0.5, "e": {"op": "hinge_pos", "q": 0.5, "arg": col("albumin")}}]}
        o = {"op": "add", "args": [{"op": "tanh", "arg": col("ldh")},
                                   {"op": "mul", "args": [col("ecog"), col("albumin")]}]}
        e = {"op": "mul", "args": [{"op": "hinge_pos", "q": 0.5, "arg": col("ldh")}, col("ecog")]}
    return {"schema": "causal_program_v1", "kind": "record", "cell": "primary", "requires": requires,
            "treatment": t, "outcome": o, "effect": e, "link": "logit",
            "targets": {"treat_rate": 0.3, "control_risk": 0.2, "regime": "benefit", "effect_size": 0.5}}


def write_program(repo: Path, **over) -> dict:
    program = json.loads((REPO / "benchmarks" / "prior_rounds" / "program.json").read_text())
    program.update(
        targets={"tabular": 4, "tabular_small_p_min": 2, "small_p_max": 5, "record": 1},
        reserve_targets={"tabular": 2, "tabular_small_p_min": 1, "record": 0},
        submission_cap_multiplier=2, draws_per_spec=1, n_boot=40, feedback_n_boot=40,
        tabular={"query_rows": 24, "context_pool": 120, "n_ctx_grid": [40, 120], "min_arm_rows": 3},
    )
    program["novelty"] = dict(program["novelty"], quantile_samples=100)
    # No designed reserve draws unless a test asks for them (the stand-in bench renders no corpora).
    program["corpus_pools"] = dict(program["corpus_pools"], reserve=dict(program["corpus_pools"]["reserve"],
                                                                          standard_arms=[]))
    program.update(over)
    path = repo / "benchmarks" / "prior_rounds" / "program.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(program, indent=1))
    return program


def write_library(repo: Path, round_number: int = 1) -> Path:
    grammar = json.loads(cp.DEFAULT_GRAMMAR_PATH.read_text())
    library = {"schema": "prior_library_v1", "round": round_number, "name": f"test_round{round_number:02d}",
               "grammar": grammar, "small_p": {"p_le_5": 0.1, "p_le_10": 0.2}}
    path = repo / "benchmarks" / "prior_rounds" / "library" / f"round_{round_number:02d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(library))
    return path


def write_raw_x_settings(repo: Path) -> Path:
    spec = json.loads((REPO / "benchmarks" / "prior_rounds" / "baseline_hparams_raw_x.json").read_text())
    spec["learners"] = {"forest_small": {"n_estimators": 24, "min_samples_leaf": 5}}
    spec["baselines"] = [{"type": "arm_mean", "name": "arm_mean_raw_x"},
                         {"type": "causal_forest", "name": "causal_forest_raw_x", "forest_params": "forest_small"}]
    path = repo / "benchmarks" / "prior_rounds" / "baseline_hparams_raw_x.json"
    path.write_text(json.dumps(spec))
    return path


def tiny_tabular_run(path: Path, seed: int = 0, *, small_p_fixes: bool = False) -> Path:
    import torch

    from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig

    cfg = TabularModelConfig(col_dim=16, study_width=16, study_layers=1, col_attn_layers=1, heads=2, bins=33,
                             top_k_nuis=8, top_k_cate=8, attn_slots=4, ridge_grid_size=3,
                             small_p_fixes=small_p_fixes)
    torch.manual_seed(seed)
    model = SparseTabularCausalPFN(cfg)
    path.mkdir(parents=True, exist_ok=True)
    torch.save({"model": dataclasses.asdict(cfg), "weights": model.state_dict(), "step": 0}, path / "checkpoint.pt")
    return path


class FakeBench:
    """heldout_bench stand-in: answers ``schema --json`` and records ``add-draws`` calls.

    ``add-draws`` renders no corpus: it writes an empty arm manifest, a coverage record in
    which every staged program is ``degenerate`` (compatible, no usable draw) or, with
    ``coverage = "incompatible"``, has no compatible corpus, and the summary line."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.staged: list[dict] = []
        self.schema = SCHEMA_JSON
        self.coverage = "degenerate"

    def __call__(self, args, cwd):
        self.calls.append(list(args))
        if args[:2] == ["schema", "--json"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps(self.schema), stderr="")
        if args[0] == "add-draws":
            specs = Path(args[args.index("--specs") + 1])
            staged = [json.loads(p.read_text()) for p in sorted(specs.glob("*.json"))]
            self.staged.extend(staged)
            arm = args[args.index("--arm") + 1]
            manifest = Path(args[args.index("--input-root") + 1]) / arm / "manifest.json"
            if not manifest.is_file():
                manifest.parent.mkdir(parents=True, exist_ok=True)
                manifest.write_text(json.dumps({"schema_version": "heldout_bench_export_v1", "arm": arm,
                                                "corpora": [], "files": {}}))
            k = int(args[args.index("--draws-per-spec") + 1])
            compatible = 0 if self.coverage == "incompatible" else 1
            programs = {cp.program_sha256(spec): {"compatible_corpora": compatible, "draws_added": 0,
                                                  "draws_present": 0, "draws_degenerate": compatible * k,
                                                  "cohorts_added": 0} for spec in staged}
            coverage = Path(args[args.index("--coverage") + 1])
            coverage.parent.mkdir(parents=True, exist_ok=True)
            coverage.write_text(json.dumps({"schema": "oci_program_draw_coverage_v1", "programs": programs}))
            summary = {"programs": len(programs), "programs_unused": len(programs) * (1 - compatible),
                       "programs_degenerate": len(programs) * compatible, "draws_added": 0, "cohorts_added": 0,
                       "corpora": compatible}
            return SimpleNamespace(returncode=0, stdout=json.dumps(summary) + "\n", stderr="")
        return SimpleNamespace(returncode=2, stdout="", stderr="unknown")


@pytest.fixture
def rounds(tmp_path):
    repo = tmp_path / "repo"
    sealed_root = tmp_path / "sealed"
    sealed_root.mkdir()
    (sealed_root / "SEALED").write_text("sealed\n")
    write_program(repo)
    write_library(repo)
    write_raw_x_settings(repo)
    git = {"commit": "c0ffee", "dirty": False}
    bench = FakeBench()
    env = RoundsEnv(repo_root=repo, sealed_root=sealed_root, heldout_input_root=tmp_path / "heldout",
                    git=lambda: dict(git), tracked=lambda path: True, heldout_bench=bench)
    return SimpleNamespace(env=env, repo=repo, sealed_root=sealed_root, tmp=tmp_path, git=git, bench=bench)


def _submit(env, round_number, spec, *, kind=None, tag="interaction", tmp: Path, name: str):
    path = tmp / "challenger" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec))
    result = heldout.submit(env, round_number, kind=kind or spec["kind"], tag=tag, file=path)
    return result, path


def _freeze(r, round_number=1):
    log = sealed.SealedLog(sealed=True)
    return cli.library_freeze(r.env, round_number, log)


# ---------------------------------------------------------------------------
# Units


def test_program_file_validates_and_bundled_raw_x_settings_reference_the_comparator():
    program, sha = load_program(REPO / "benchmarks" / "prior_rounds" / "program.json")
    assert len(sha) == 64 and program["targets"]["small_p_max"] == 5
    raw = json.loads((REPO / "benchmarks" / "prior_rounds" / "baseline_hparams_raw_x.json").read_text())
    assert methods.COMPARATORS["tabular"] in {b["name"] for b in raw["baselines"]}


def test_program_draw_names_and_sources():
    assert is_program_draw("r01_0123456789ab_d00")
    assert is_program_draw("reserve_0123456789ab_d12")
    assert is_program_draw("r01v_0123456789ab_d01") and PROGRAM_DRAW_PATTERN.match("x0123456789ab_d01")
    assert not is_program_draw("d0") and not is_program_draw("V1_draw03")
    assert is_program_draw("d0", "program") and not is_program_draw("d0", "designed")


def test_documented_columns_come_from_generators_and_contexts(rounds):
    names = heldout.documented_union(rounds.env)
    assert names == {"ecog", "albumin", "ldh", "age", "pro_count_180", "cll.ighv"}


def test_split_assignment_is_keyed_stratified_and_deterministic():
    pool = ([{"spec_sha256": f"{i:064x}", "kind": "tabular", "p": 2} for i in range(5)]
            + [{"spec_sha256": f"{i + 50:064x}", "kind": "tabular", "p": 9} for i in range(5)]
            + [{"spec_sha256": f"{i + 90:064x}", "kind": "record", "p": 3} for i in range(5)])
    a = heldout.assign_splits(pool, "secret", 1, 0.4, 5)
    assert a == heldout.assign_splits(list(reversed(pool)), "secret", 1, 0.4, 5)
    assert len(a["val"]) == 6 and len(a["test"]) == 9  # 2 of 5 per stratum
    assert sorted(a["val"] + a["test"]) == sorted(r["spec_sha256"] for r in pool)
    for lo, hi in ((0, 5), (50, 55), (90, 95)):
        assert sum(int(s, 16) in range(lo, hi) for s in a["val"]) == 2
    assert heldout.assign_splits(pool, "other", 1, 0.4, 5) != a or heldout.assign_splits(pool, "x", 2, 0.4, 5) != a


def test_submission_cap_and_closed_slots(rounds):
    env = rounds.env
    write_program(rounds.repo, targets={"tabular": 1, "tabular_small_p_min": 1, "small_p_max": 5, "record": 0},
                  submission_cap_multiplier=1)
    with pytest.raises(RoundsError, match="not frozen"):
        _submit(env, 1, tabular_spec(2), tmp=rounds.tmp, name="early")
    _freeze(rounds)
    example = json.loads((cp.EXAMPLES_DIR / "one_confounder_one_modifier.json").read_text())
    result, path = _submit(env, 1, example, tmp=rounds.tmp, name="simple")
    assert not result["accepted"] and result["reason"] == "low_description_length" and path.exists()
    assert result["remaining"] == 0
    with pytest.raises(RoundsError, match="cap is reached"):
        _submit(env, 1, tabular_spec(2), tmp=rounds.tmp, name="over")
    with pytest.raises(RoundsError, match="tag"):
        _submit(env, 1, tabular_spec(2), tag="not-a-tag", tmp=rounds.tmp, name="badtag")
    assert len(heldout.submissions(env, 1, "tabular")) == 1


def test_record_novelty_takes_out_of_support_and_documented_level_counts(rounds):
    env = rounds.env
    program = write_program(rounds.repo, targets={"tabular": 0, "tabular_small_p_min": 0, "small_p_max": 5,
                                                  "record": 3})
    schema = json.loads(json.dumps(SCHEMA_JSON))
    schema["generators"]["notes_only"]["columns"].append(
        {"name": "site", "requires_entry": "site", "levels": ["a", "b", "c", "d"]})
    rounds.bench.schema = schema
    _freeze(rounds)

    def site_spec(level, treat_rate=0.3):
        spec = record_spec()
        spec["requires"] = ["ecog", "albumin", "ldh", "site"]
        spec["effect"] = {"op": "mul", "args": [{"op": "col", "name": "site", "level": level}, col("ecog")]}
        spec["targets"] = dict(spec["targets"], treat_rate=treat_rate)
        return spec

    with pytest.raises(RoundsError, match="documented level count"):
        _submit(env, 1, site_spec(4), kind="record", tmp=rounds.tmp, name="beyond")
    assert heldout.submissions(env, 1, "record") == []
    result, _ = _submit(env, 1, site_spec(1), kind="record", tmp=rounds.tmp, name="site")
    with state.library_grammar(env, 1) as (grammar, _):
        expected = cp.mechanism_description_length(heldout.pruned_record_program(site_spec(1)), grammar,
                                                   column_levels={"site": 4})
    assert math.isclose(result["bits"], expected.bits, rel_tol=1e-12)
    assert program["novelty"]["accept_out_of_support"]["record"] is True
    oos, _ = _submit(env, 1, site_spec(2, treat_rate=0.9), kind="record", tmp=rounds.tmp, name="oos")
    assert oos["accepted"] and oos["reason"] == "out_of_support" and oos["bits"] is None
    program["novelty"]["accept_out_of_support"]["record"] = False
    env.program_path.write_text(json.dumps(program))
    refused, path = _submit(env, 1, site_spec(3, treat_rate=0.9), kind="record", tmp=rounds.tmp, name="refused")
    assert not refused["accepted"] and refused["reason"] == "out_of_support_refused" and path.exists()


def test_reset_discards_a_pool_and_restarts_its_cap(rounds, capsys):
    env, tmp = rounds.env, rounds.tmp
    log = sealed.SealedLog(sealed=True)
    _freeze(rounds)
    reserve_specs = [tabular_spec(p, treat_rate=0.43) for p in (2, 7)]
    for i, spec in enumerate(reserve_specs):
        assert _submit(env, None, spec, tmp=tmp, name=f"reserve{i}")[0]["accepted"]
    heldout.close(env, None, log)
    heldout.generate(env, None, "reserve", log, parts=("tabular",))
    round_specs = [tabular_spec(p) for p in (2, 3, 7, 8)]
    for i, spec in enumerate(round_specs):
        assert _submit(env, 1, spec, tmp=tmp, name=f"tab{i}")[0]["accepted"]
    heldout.close(env, 1, log, allow_short=True)
    heldout.generate(env, 1, "val", log, parts=("tabular",))
    assert env.split_dir(1, "val").is_dir() and env.split_dir(None, "reserve").is_dir()
    program, _ = heldout.load_program(env.program_path)
    full = heldout.remaining(env, 1, program)

    with pytest.raises(RoundsError, match="--confirm-reset"):
        heldout.reset(env, 1, log)
    entry = heldout.reset(env, 1, log, confirm=True)
    assert entry["discarded"] == "reset_01" and entry["specs"] == 4 and entry["submissions"] == 4
    assert not env.split_dir(1, "val").exists() and state.spec_records(env, 1, "val") == []
    assert (env.sealed_round(1) / "discarded" / "reset_01" / "visible" / "val").is_dir()
    assert (env.sealed_round(1) / "discarded" / "reset_01" / "completeness" / "val.json").is_file()
    assert (env.sealed_round(1) / "novelty.json").is_file()
    assert heldout.submissions(env, 1, "tabular") == [] and not heldout._closed(env, 1)
    assert heldout.remaining(env, 1, program)["tabular"] > full["tabular"]
    assert len(state.events(env, "heldout_submitted", 1, )) == 0
    assert sum(e.get("event") == "heldout_submitted" for e in state.ledger(env)) == 4  # kept as written
    # The reserve is untouched; the discarded specs no longer count as known.
    assert heldout._closed(env, None) and len(state.spec_records(env, None, "closed")) == 2
    again, _ = _submit(env, 1, round_specs[0], tmp=tmp, name="again")
    assert again["accepted"] and again["entry"]["index"] == 1

    entry = heldout.reset(env, None, log, confirm=True)
    assert entry["discarded"] == "reset_01" and entry["closed"] and entry["generated"] == 1
    assert not env.split_dir(None, "reserve").exists() and not heldout._closed(env, None)
    assert heldout.submissions(env, None, "tabular") == []
    with pytest.raises(RoundsError, match="nothing to reset"):
        heldout.reset(env, None, log, confirm=True)
    capsys.readouterr()
    cli.status(env, log)
    out = capsys.readouterr().out
    assert "resets=1" in out

    # Scored, sealed, or heldout-generated pools are kept.
    state.log_event(env, "val_scored", 1, results_sha256="0" * 64)
    with pytest.raises(RoundsError, match="val_scored"):
        heldout.reset(env, 1, log, confirm=True)
    state.log_event(env, "reserve_generated", None, split="reserve", parts=["heldout"])
    assert _submit(env, None, reserve_specs[0], tmp=tmp, name="reserve_again")[0]["accepted"]
    with pytest.raises(RoundsError, match="heldout part is generated"):
        heldout.reset(env, None, log, confirm=True)


def test_open_slots_never_exceed_the_tabular_total(rounds):
    """Larger-P slots close once the tabular total is reached, even below the larger-P cap."""

    env = rounds.env
    _freeze(rounds)
    for p in (2, 3, 4):  # three small-P specs fill one slot beyond the small-P minimum of 2
        assert _submit(env, 1, tabular_spec(p), tmp=rounds.tmp, name=f"small{p}")[0]["accepted"]
    program, _ = heldout.load_program(env.program_path)
    assert heldout.open_slots(env, 1, program) == {"record": 1, "tabular_large": 1, "tabular_small": 1}
    assert _submit(env, 1, tabular_spec(7), tmp=rounds.tmp, name="large7")[0]["accepted"]
    assert heldout.open_slots(env, 1, program) == {"record": 1, "tabular_large": 0, "tabular_small": 0}
    with pytest.raises(RoundsError, match="no open tabular_large slots"):
        _submit(env, 1, tabular_spec(8), tmp=rounds.tmp, name="large8")
    assert sum(r["kind"] == "tabular" for r in state.spec_records(env, 1, "pool")) == 4


def test_library_freeze_needs_a_clean_committed_tree_and_logs_hashes(rounds, capsys):
    rounds.git["dirty"] = True
    with pytest.raises(RoundsError, match="not clean"):
        _freeze(rounds)
    rounds.git["dirty"] = False
    rounds.env.tracked = lambda path: False
    with pytest.raises(RoundsError, match="not committed"):
        _freeze(rounds)
    rounds.env.tracked = lambda path: True
    entry = _freeze(rounds)
    assert entry["library_sha256"] == cp_sha(rounds.env.library_path(1))
    assert (rounds.sealed_root / "prior_rounds" / "round_01" / "novelty.json").is_file()
    assert (rounds.sealed_root / "prior_rounds" / "SEALED").is_file()
    out = capsys.readouterr().out
    assert "library frozen" in out and not _FLOATS.search(out)
    with pytest.raises(RoundsError, match="already frozen"):
        _freeze(rounds)
    write_library(rounds.repo, 2)
    with pytest.raises(RoundsError, match="fold round_01"):
        _freeze(rounds, 2)
    # A frozen library that changes is refused at submission.
    path = rounds.env.library_path(1)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(RoundsError, match="changed after it was frozen"):
        _submit(rounds.env, 1, tabular_spec(2), tmp=rounds.tmp, name="changed")


def test_cli_submit_kinds_are_the_program_kinds():
    assert KINDS == ("tabular", "record")
    parser = cli.build_parser()
    for kind in KINDS:
        args = parser.parse_args(["heldout", "submit", "--round", "1", "--kind", kind, "--tag", "t", "f.json"])
        assert args.kind == kind
    for retired in ("table", "multimodal"):
        with pytest.raises(SystemExit):
            parser.parse_args(["heldout", "submit", "--round", "1", "--kind", retired, "--tag", "t", "f.json"])


def cp_sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cli_status_and_remaining_print_counts_and_hashes_only(rounds, capsys):
    _freeze(rounds)
    assert cli.main(["status"], env=rounds.env) == 0
    assert cli.main(["heldout", "remaining", "--round", "1"], env=rounds.env) == 0
    out = capsys.readouterr().out
    assert "round_01" in out and "reserve" in out and "tabular_submissions=8" in out
    assert "record_submissions=" in out and "record_submitted=" in out and "table_" not in out
    assert not _FLOATS.search(out)
    assert cli.main(["unseal", "--reserve"], env=rounds.env) == 2
    assert "confirm-reserve-unseal" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# One round end to end


def test_round_end_to_end(rounds, capsys, monkeypatch):
    env, tmp = rounds.env, rounds.tmp
    _freeze(rounds)

    # Reserve: authored once (here before round 1's pre-registration, so round 1 pins it).
    for p in (2, 7):
        assert _submit(env, None, tabular_spec(p, treat_rate=0.43), tmp=tmp, name=f"reserve{p}")[0]["accepted"]
    heldout.close(env, None, sealed.SealedLog(sealed=True))
    heldout.generate(env, None, "reserve", sealed.SealedLog(sealed=True))

    # Submissions: four out-of-support tabular specs (two small P), one record spec; a copy of
    # a reserve spec is a duplicate.
    dup, dup_path = _submit(env, 1, tabular_spec(2, treat_rate=0.43), tmp=tmp, name="dup")
    assert not dup["accepted"] and dup["reason"] == "duplicate" and dup_path.exists()
    accepted = []
    for i, p in enumerate((2, 3, 7, 8)):
        result, path = _submit(env, 1, tabular_spec(p), tmp=tmp, name=f"tab{i}")
        assert result["accepted"] and result["reason"] == "out_of_support" and not path.exists()
        accepted.append(result["spec_sha256"])
    out = capsys.readouterr().out
    assert out.count("submission accepted") == 6 and "out_of_support" in out
    with pytest.raises(RoundsError, match="no open tabular_small slots"):
        _submit(env, 1, tabular_spec(4), tmp=tmp, name="full")
    low, _ = _submit(env, 1, record_spec(simple=True), tmp=tmp, name="record_simple")
    assert not low["accepted"] and low["reason"] == "low_description_length"
    rec, _ = _submit(env, 1, record_spec(), kind="record", tag="threshold-rule", tmp=tmp, name="record")
    assert rec["accepted"] and rec["reason"] == "description_length"
    bad = record_spec()
    bad["requires"] = ["ecog", "true_ite_secret"]
    bad["treatment"] = col("true_ite_secret")
    with pytest.raises(RoundsError):
        _submit(env, 1, bad, kind="record", tmp=tmp, name="undocumented")
    entries = state.events(env, "heldout_submitted", 1)
    assert [e["accepted"] for e in entries] == [False, True, True, True, True, False, True]
    assert all(set(e) >= {"spec_sha256", "accepted", "reason", "dl_bucket", "p_bucket", "tag"} for e in entries)

    # Close: keyed val/test split.
    with pytest.raises(RoundsError, match="close the submissions"):
        heldout.generate(env, 1, "val", sealed.SealedLog(sealed=True))
    closed = heldout.close(env, 1, sealed.SealedLog(sealed=True))
    assert closed["counts"] == {"val": {"tabular": 2, "record": 0}, "test": {"tabular": 2, "record": 1}}
    with pytest.raises(RoundsError, match="closed"):
        _submit(env, 1, tabular_spec(4), tmp=tmp, name="late")

    # Generate: tabular cohorts (visible val oracles, sealed test oracles) and record draws.
    heldout.generate(env, 1, "val", sealed.SealedLog(sealed=True))
    heldout.generate(env, 1, "test", sealed.SealedLog(sealed=True), parts=("tabular",))
    assert not [c for c in rounds.bench.calls if c[0] == "add-draws"]
    heldout.generate(env, 1, "test", sealed.SealedLog(sealed=True), parts=("heldout",))
    with pytest.raises(RoundsError, match="already generated"):
        heldout.generate(env, 1, "test", sealed.SealedLog(sealed=True))
    add = [c for c in rounds.bench.calls if c[0] == "add-draws"]
    assert len(add) == 1 and add[0][add[0].index("--arm") + 1] == "test_iid"
    assert add[0][add[0].index("--prefix") + 1] == "r01_"
    assert add[0][add[0].index("--sealed-root") + 1] == str(rounds.sealed_root.resolve())
    assert rounds.bench.staged[0]["meta"]["tag"] == "threshold-rule"
    assert cp.program_sha256(rounds.bench.staged[0]) == rec["spec_sha256"]
    val_dir = env.split_dir(1, "val")
    metas = [json.loads(p.read_text()) for p in (val_dir / "tabular_oracle").rglob("*.json")
             if p.name != "manifest.json"]
    assert metas and all(set(m) <= {"kind", "spec_sha256", "draw", "tag", "dl_bucket", "p", "p_bucket", "cell"}
                         and m["cell"] == "primary" for m in metas)
    assert not (env.split_dir(1, "test") / "tabular_oracle").exists()
    assert (env.split_dir(1, "test") / "SEALED").is_file()
    assert any((rounds.sealed_root / "prior_rounds" / "round_01" / "oracle" / "tabular").rglob("*.npz"))
    for path in (val_dir / "tabular").rglob("*"):
        if path.is_file() and path.name != "manifest.json":
            assert "true_ite" not in path.read_bytes().decode("latin-1")

    # Register, then score val visibly.
    run1 = tiny_tabular_run(tmp / "runs" / "tabular_r01")
    methods.register(env, 1, tabular=run1, heldout_methods=[], log=sealed.SealedLog(sealed=True))
    spec, _ = evaluation.load_round_methods(env, 1)
    assert {e["name"] for e in spec["methods"]} == {"tabular_pfn_raw_x_r01", "baselines_raw_x"}
    evaluation.evaluate_val(env, 1, sealed.SealedLog(sealed=False), n_boot=40)
    out = capsys.readouterr().out
    assert "E1:tabular_pfn_raw_x_r01" in out and "E2:tabular_pfn_raw_x_r01" in out
    assert "note: baseline settings not tuned on validation data" in out  # interim settings score val
    results = json.loads((val_dir / "results.json").read_text())
    assert {r["method"] for r in results["records"]} >= {"tabular_pfn_raw_x_r01", "causal_forest_raw_x"}
    scored = [r for r in results["records"] if "dgp_spec_sha256" in r]
    assert scored and {r["dgp_cell"] for r in scored} == {"primary"}  # the oracle metadata's cell
    with pytest.raises(RoundsError, match="registration is fixed"):
        methods.register(env, 1, tabular=run1, heldout_methods=[])

    # Sealed test needs a committed pre-registration, then the heldout_bench freeze.
    with pytest.raises(RoundsError, match="pre-registration"):
        evaluation.seal_run(env, 1, "test")
    # The pre-registration needs baseline settings tuned on validation data.
    raw_x_path = rounds.repo / "benchmarks" / "prior_rounds" / "baseline_hparams_raw_x.json"
    interim = raw_x_path.read_text()
    with pytest.raises(RoundsError, match="baseline_hparams_raw_x.json has status 'interim_untuned'"):
        prereg.write_prereg(env, 1, sealed.SealedLog(sealed=True))
    assert not env.preregistration_path(1).exists()
    tuned = json.dumps(dict(json.loads(interim), status="validation_tuned"))
    raw_x_path.write_text(tuned)
    prereg.write_prereg(env, 1, sealed.SealedLog(sealed=True))
    capsys.readouterr()
    assert cli.main(["seal-run", "--round", "1", "--split", "test"], env=env) == 2
    err = capsys.readouterr().err
    assert "heldout_bench.cli freeze" in err and "predicting" not in err
    freeze = rounds.repo / "heldout_bench" / "FREEZE.json"
    freeze.parent.mkdir(parents=True)
    freeze.write_text(json.dumps({"spec_sha256": "0" * 64, "code_sha256": "1" * 64}))
    assert cli.main(["seal-run", "--round", "1", "--split", "test"], env=env) == 2
    assert "FREEZE.json" in capsys.readouterr().err  # Part B written before the freeze
    path = prereg.write_prereg(env, 1, sealed.SealedLog(sealed=True))
    block = prereg.read_part_b(path)
    assert block["reserve"] is not None and "heldout_bench/FREEZE.json" in block["file_sha256"]
    assert set(block["checkpoint_sha256"]) == {"tabular_pfn_raw_x_r01"}
    assert block["completeness"]["test"]["tabular_specs"] == 2 and block["completeness"]["test"]["record_specs"] == 1
    assert block["completeness"]["reserve"]["tabular_specs"] == 2
    raw_x = block["baseline_settings"]["files"]["benchmarks/prior_rounds/baseline_hparams_raw_x.json"]
    assert raw_x["status"] == "validation_tuned" and "causal_forest_raw_x:forest:n40" in raw_x["infeasible_splits"]
    assert block["baseline_settings"]["context_sizes"] == {"tabular": [40, 120]}
    assert block["primary_interval"] == "program_level"
    assert "Baseline settings with tree stages that cannot split" in path.read_text()
    assert "Primary inference for every endpoint" in path.read_text()
    assert not any(sha in path.read_text() for sha in accepted)  # spec sets are digests
    capsys.readouterr()
    rounds.git["dirty"] = True
    assert cli.main(["seal-run", "--round", "1", "--split", "test"], env=env) == 2
    assert "not clean" in capsys.readouterr().err
    rounds.git["dirty"] = False
    with monkeypatch.context() as patch:  # a split whose completeness no longer matches Part B is refused
        complete = heldout.split_completeness
        patch.setattr(heldout, "split_completeness",
                      lambda *a, **k: dict(complete(*a, **k), counts={"tabular_specs": 99}))
        assert cli.main(["seal-run", "--round", "1", "--split", "test"], env=env) == 2
        assert "completeness differs from Part B" in capsys.readouterr().err
    # Settings no longer tuned: seal-run refuses before predicting, for the test split and the reserve.
    raw_x_path.write_text(interim)
    for split in ("test", "reserve"):
        assert cli.main(["seal-run", "--round", "1", "--split", split], env=env) == 2
        err = capsys.readouterr().err
        assert "status 'interim_untuned'" in err and "predicting" not in err
    with monkeypatch.context() as patch:  # the sealed evaluator's protocol check refuses them too
        patch.setattr(prereg, "require_tuned_baseline_settings", lambda *a, **k: None)
        untuned_path = prereg.write_prereg(env, 1, sealed.SealedLog(sealed=True))
        methods_spec, methods_sha = evaluation.load_round_methods(env, 1)
        n_boot = heldout.load_program(env.program_path)[0]["n_boot"]
        ctx = evaluation._context(env, methods_spec, methods_sha, preregistration=untuned_path, n_boot=n_boot)
        with pytest.raises(sealed.SealedRunError, match="baseline settings must have status 'validation_tuned'"):
            prereg.verify_round_preregistration(env, 1, "test", ctx, {}, n_boot=n_boot)
    raw_x_path.write_text(tuned)
    path = prereg.write_prereg(env, 1, sealed.SealedLog(sealed=True))
    text = path.read_text()
    path.write_text(text.replace('"primary_interval": "program_level"', '"primary_interval": "cluster"'))
    assert cli.main(["seal-run", "--round", "1", "--split", "test"], env=env) == 2
    assert "primary interval 'cluster'" in capsys.readouterr().err
    path.write_text(text)
    capsys.readouterr()
    assert cli.main(["seal-run", "--round", "1", "--split", "test"], env=env) == 0
    assert cli.main(["seal-run", "--round", "1", "--split", "reserve"], env=env) == 0
    captured = capsys.readouterr()
    assert not _FLOATS.search(captured.out) and not _FLOATS.search(captured.err)
    assert "sealed tier=round_test" in captured.out and "sealed tier=round_reserve" in captured.out
    assert prereg.UNRESOLVED_NOTE in captured.out
    assert cli.main(["seal-run", "--round", "1", "--split", "test"], env=env) == 2
    assert "already sealed" in capsys.readouterr().err
    with pytest.raises(RoundsError, match="fixed"):
        prereg.write_prereg(env, 1)
    sealed_entries = [e for e in state.ledger(env) if e["event"] in ("test_sealed", "reserve_sealed")]
    assert [e["run_kind"] for e in sealed_entries] == ["prior_round_01_test", "prior_reserve_round_01"]
    assert all(e["round"] == 1 and e["library_sha256"] == block["library_sha256"] for e in sealed_entries)
    for entry in state.ledger(env):
        sealed.assert_float_free(entry)

    # Fold and the next library wait for the unseal; unseal refusals.
    with pytest.raises(RoundsError, match="unseal round_01"):
        evaluation.fold(env, 1, sealed.SealedLog(sealed=True))
    with pytest.raises(sealed.SealedRunError, match="exactly one"):
        evaluation.unseal_round(env, 2)
    with pytest.raises(RoundsError, match="confirm-reserve-unseal"):
        evaluation.unseal_reserve(env, confirm=False)
    original = path.read_text()
    path.write_text(original + "\nedited\n")
    with pytest.raises(sealed.SealedRunError, match="differs from the one sealed"):
        evaluation.unseal_round(env, 1)
    path.write_text(original)
    with pytest.raises(RoundsError, match="waits for round_01"):
        cli.report(env, "designer", 1)
    evaluation.unseal_round(env, 1)
    out = capsys.readouterr().out
    assert "E1:tabular_pfn_raw_x_r01" in out
    unsealed_text = (env.split_dir(1, "test") / "unsealed" / "report.md").read_text()
    assert "Primary: program-level 95% CI" in unsealed_text and "conditional on the split's programs" in unsealed_text
    assert evaluation.unsealed(env, 1)

    # Reports: the user's progress table; aggregate feedback for the designer and challenger.
    cli.report(env, "user", None)
    out = capsys.readouterr().out
    assert "Prior rounds progress" in out and "Reserve: sealed (1 runs)" in out
    designer = cli.report(env, "designer", 1)
    challenger = cli.report(env, "challenger", None)
    for feedback in (designer, challenger):
        text = feedback.read_text()
        assert "tabular:tag:" in text and not re.search(r"\b[0-9a-f]{12,}\b", text)
        assert "/r01/" not in text and '"op"' not in text  # no cohort identifiers or spec contents
    assert "## Submissions" in challenger.read_text() and "## Submissions" not in designer.read_text()

    # Fold copies the round's specs into the burned set; the next library may then be frozen.
    result = evaluation.fold(env, 1, sealed.SealedLog(sealed=True))
    assert result["specs"] == 5
    index = json.loads((env.burned_dir / "round_01" / "index.json").read_text())
    assert {s["split"] for s in index["specs"]} == {"val", "test"}
    assert len(list((env.burned_dir / "round_01" / "specs").glob("*.json"))) == 5
    with pytest.raises(RoundsError, match="already exists"):
        evaluation.fold(env, 1, sealed.SealedLog(sealed=True))
    write_library(rounds.repo, 2)
    _freeze(rounds, 2)
    # A burned spec is a duplicate in round 2.
    again, _ = _submit(env, 2, tabular_spec(3), tmp=tmp, name="burned")
    assert not again["accepted"] and again["reason"] == "duplicate"

    # The reserve is unsealed only on request, with a warning.
    evaluation.unseal_reserve(env, confirm=True)
    out = capsys.readouterr().out
    assert "WARNING" in out and "Reserve trajectory" in out
    assert state.events(env, "reserve_unsealed", None)


def test_round_two_test_generation_waits_for_round_one_seals(rounds):
    env = rounds.env
    state.log_event(env, "prereg_written", 1, part_b_sha256="0" * 64, preregistration_sha256="1" * 64,
                    reserve=True, freeze_recorded=True)
    with pytest.raises(RoundsError, match="seal round_01's test split"):
        heldout._require_previous_sealed(env, 1)
    state.log_event(env, "test_sealed", 1)
    with pytest.raises(RoundsError, match="reserve run"):
        heldout._require_previous_sealed(env, 1)
    state.log_event(env, "reserve_sealed", 1)
    heldout._require_previous_sealed(env, 1)


def _generate_one(tmp_path: Path, spec: dict, *, n_query: int = 16) -> list:
    from oci.rounds.tabular import TabularCohortReader, generate_tabular

    canonical = cp.canonicalize(spec)
    record = {"spec_sha256": cp.program_sha256(spec), "kind": "tabular", "tag": "interaction", "dl_bucket": "x",
              "p": heldout.feature_count(canonical), "p_bucket": "p", "spec": spec, "plugins": False}
    settings = {"query_rows": n_query, "context_pool": 40, "n_ctx_grid": [20, 40], "min_arm_rows": 2}

    def no_plugins(record):
        return state.plugins_loaded([])

    generate_tabular([record], input_dir=tmp_path / "in" / "tabular", oracle_dir=tmp_path / "oracle",
                     entropy="e" * 64, round_number=1, split="val", draws=1, settings=settings, sealed=False,
                     load_plugins=no_plugins)
    reader = TabularCohortReader(tmp_path / "in" / "tabular")
    return [(spec, reader.inputs(spec)) for spec in reader.cohorts()]


def test_tabular_pfn_raw_method_uses_masks(tmp_path):
    from oci.rounds.tabular import tabular_pfn_raw

    spec = tabular_spec(3)
    spec["columns"][2]["missing"] = {"mechanism": "mcar", "rate": 0.3}
    cohorts = _generate_one(tmp_path, spec)
    assert [c.n_ctx for c, _ in cohorts] == [20, 40]
    inputs = cohorts[0][1]
    assert inputs.M_ctx.shape == inputs.X_ctx.shape and inputs.M_ctx.any()
    assert np.array_equal(inputs.M_ctx.astype(bool), np.isnan(inputs.X_ctx))
    method = tabular_pfn_raw(name="tab", run_dir=str(tiny_tabular_run(tmp_path / "run")), crossfit_folds=2)
    (prediction,) = method.predict(inputs)
    assert prediction.cate.shape == (16,) and np.isfinite(prediction.cate).all()
    assert method.identity()["checkpoint_sha256"] == cp_sha(tmp_path / "run" / "checkpoint.pt")


def test_small_p_model_scores_a_one_column_cohort_end_to_end(tmp_path):
    """A small_p_fixes checkpoint on a P = 1 tabular cohort, through the raw-X method and the
    sealed scorer (predict, freeze, truth after the freeze, score)."""

    from oci.rounds.tabular import (
        TabularCohortReader,
        load_tabular_truths,
        tabular_pfn_raw,
    )

    spec = {"schema": "causal_program_v1", "kind": "tabular", "cell": "primary",
            "columns": [{"name": "x0", "type": "binary", "role": "dual", "prevalence": 0.4}],
            "treatment": col("x0"), "outcome": col("x0"), "effect": col("x0"), "link": "logit",
            "targets": {"treat_rate": 0.4, "control_risk": 0.25, "regime": "benefit", "effect_size": 0.6}}
    cohorts = _generate_one(tmp_path, spec)
    assert cohorts and all(inputs.X_ctx.shape[1] == 1 for _, inputs in cohorts)
    run = tiny_tabular_run(tmp_path / "run_small_p", small_p_fixes=True)
    method = tabular_pfn_raw(name="tab_small_p", run_dir=str(run), crossfit_folds=2)
    assert method.identity()["model_config"]["small_p_fixes"] is True
    reader = TabularCohortReader(tmp_path / "in" / "tabular")
    store = tmp_path / "store"
    sealed.predict_methods(reader, [method], store, sealed.SealedLog(sealed=True))
    specs = reader.cohorts()
    frozen = sealed.FrozenRun.load(store, ["tab_small_p"], specs)
    reader.freeze()
    bundle = load_tabular_truths(tmp_path / "oracle", specs, frozen_digest=frozen.digest,
                                 verified_digest=frozen.digest, reader=reader)
    records = sealed.score_frozen(frozen, specs, bundle)
    assert {r["n_ctx"] for r in records} == {20, 40}
    assert all(np.isfinite(r["cate_rmse"]) for r in records)


def test_sealed_rounds_modules_are_hashed_with_the_method_code():
    for name in evaluation.ROUNDS_CODE_FILES:
        assert (REPO / name).is_file(), name
    assert "oci/rounds/prereg.py" in evaluation.RoundRunKind.method_code_files
    assert sealed.DEFAULT_RUN_KIND.sealed_tiers == frozenset({"test"})
    assert evaluation.RoundRunKind.sealed_tiers == frozenset({"round_test", "round_reserve"})


# ---------------------------------------------------------------------------
# Report slices, the in-prior gap, and the reserve trajectory


def _report_records():
    from oci.evaluation.cate_metrics import (
        CohortPrediction,
        CohortTruth,
        cohort_metrics,
    )

    rng = np.random.default_rng(0)
    out, i = [], 0
    designs = (("notes_only", "test_iid", "program", None), ("longitudinal", "test_iid", "designed", "E1"),
               ("longitudinal", "test_shift", "designed", "P1_burst"))
    for gen, arm, draw, mech in designs:
        for n_ctx in (200, 800):
            for estimand, cell in (("true_ite", "primary"), ("true_ite", "mnar"), ("equity_ses_low", "primary")):
                i += 1
                true = rng.normal(size=40)
                for method, noise in (("fm_r01", 0.5), ("fm_r00", 0.8), ("causal_forest_explicit", 1.0)):
                    pred = CohortPrediction(f"c{i}", method, true + noise * rng.normal(size=40), corpus_id=f"w{i % 4}")
                    record = cohort_metrics(pred, CohortTruth(f"c{i}", true))
                    record.update(generator=gen, arm=arm, n_ctx=n_ctx, estimand=estimand, dgp_cell=cell,
                                  dgp_mechanism=mech, dgp_tag="interaction",
                                  dgp_draw_source="program" if draw == "program" else None)
                    out.append(record)
    return out


def test_round_summary_slices_and_matched_in_prior_gap(tmp_path):
    from oci.rounds import report

    runs = {}
    for name, size in (("fm_r01", 800), ("fm_r00", 5000)):
        run = tmp_path / name
        run.mkdir()
        (run / "metrics.jsonl").write_text(json.dumps({"step": 10, "eval_cate_rmse": 0.3}) + "\n")
        (run / "train_args.json").write_text(json.dumps({"args": {"eval_context_size": size}}))
        runs[name] = run
    spec = {"round": 1, "comparators": {"heldout": "causal_forest_explicit"},
            "methods": [{"name": "fm_r01", "source": "heldout", "fm": "mm", "round": 1,
                         "kwargs": {"run_dir": str(runs["fm_r01"])}},
                        {"name": "fm_r00", "source": "heldout", "fm": "mm", "round": 0,
                         "kwargs": {"run_dir": str(runs["fm_r00"])}}]}
    summary = report.summarize_round(_report_records(), spec, n_boot=20, repo_root=tmp_path)
    groups = summary["groups"]
    for key in ("heldout:gen:notes_only", "heldout:gen:longitudinal", "heldout:arm:test_iid",
                "heldout:arm:test_shift", "heldout:draw:program", "heldout:draw:designed", "heldout:mech:E1",
                "heldout:mech:P1_burst", "heldout:cell:mnar", "heldout:equity:equity_ses_low", "heldout:n:800"):
        assert key in groups, key
    assert groups["heldout"]["fm_r01"]["cohorts"] == 6  # primary cells only
    assert groups["heldout:cell:mnar"]["fm_r01"]["cohorts"] == 6
    gap = summary["in_prior_gap"]
    assert set(gap) == {"fm_r01"} and gap["fm_r01"]["n_ctx"] == 800
    assert gap["fm_r01"]["heldout_cate_rmse"] == groups["heldout:n:800"]["fm_r01"]["cate_rmse"]["mean"]
    text = report.markdown_round(summary, title="t")
    assert "P differs between the two" in text and "heldout:equity:equity_ses_low" in text
    feedback = report.feedback_markdown(1, [("val", summary)], spec, audience="challenger")
    assert "heldout:n:800" in feedback and "heldout:tag:interaction" in feedback
    for hidden in ("gen:", "arm:", "draw:", "mech:", "cell:", "equity:", "In-prior"):
        assert hidden not in feedback
    assert "In-prior" in report.feedback_markdown(1, [("val", summary)], spec, audience="designer")


def test_reserve_trajectory_lists_each_method_once():
    from oci.rounds import report

    def summary(methods):
        return {"groups": {"heldout": {m: {"cohorts": 3, "pooled_het_skill": {"mean": 0.1}, "cate_rmse": {"mean": 1.0}}
                                       for m in methods}}}

    text = report.reserve_trajectory([(1, summary(["fm_r01", "causal_forest_explicit"])),
                                      (2, summary(["fm_r02", "fm_r01", "causal_forest_explicit"]))])
    rows = [line for line in text.splitlines() if line.startswith(("| 1 ", "| 2 "))]
    assert [r.split(" | ")[2] for r in rows] == ["fm_r01", "causal_forest_explicit", "fm_r02"]


def test_round_reports_make_the_program_level_interval_primary():
    from oci.rounds import report

    endpoint = {"mean": 0.1, "cohorts": 4, "clusters": 4, "ci_low": 0.01, "ci_high": 0.19, "p_value": 0.02,
                "p_holm": 0.04, "program_clusters": 2, "program_ci_low": -0.31, "program_ci_high": 0.52,
                "program_p_value": 0.3, "program_p_holm": 0.6}
    summary = {"primary_interval": report.PRIMARY_INTERVAL, "endpoints": {"heldout": {"E1:fm_r01": endpoint}},
               "groups": {"heldout": {"fm_r01": {"cohorts": 4, "pooled_het_skill": endpoint, "cate_rmse": endpoint}}}}
    assert report.PRIMARY_INTERVAL == "program_level"
    text = report.markdown_round(summary, title="t")
    header = next(line for line in text.splitlines() if line.startswith("| Endpoint"))
    assert header.index("Primary: program-level 95% CI") < header.index("Secondary: cluster 95% CI")
    assert "conditional on the split's programs" in header and "Primary inference" in text
    row = next(line for line in text.splitlines() if line.startswith("| E1:fm_r01"))
    assert row.index("[-0.3100, 0.5200]") < row.index("[0.0100, 0.1900]")
    assert "Breakdown tables (secondary, unadjusted)" in text
    progress = report.progress_markdown([(1, "test", summary)])
    row = next(line for line in progress.splitlines() if "E1:fm_r01" in line)
    assert "0.1000 [-0.3100, 0.5200] | 0.6000 | [0.0100, 0.1900] | 0.0400" in row
    trajectory = report.reserve_trajectory([(1, summary)])
    assert "program-level 95% CI" in trajectory and "[-0.3100, 0.5200]" in trajectory
    assert "[0.0100, 0.1900]" not in trajectory


def test_untuned_baseline_settings_are_listed_for_every_referenced_file(rounds):
    env = rounds.env
    raw_x = write_raw_x_settings(rounds.repo)
    other = rounds.repo / "benchmarks" / "prior_rounds" / "baseline_hparams_text_stream.json"
    other.write_text(json.dumps(dict(json.loads(raw_x.read_text()), status="validation_tuned")))
    spec = {"methods": [
        {"name": "baselines_raw_x", "kind": "baselines", "source": "tabular",
         "spec": "benchmarks/prior_rounds/baseline_hparams_raw_x.json"},
        {"name": "baselines_text_stream", "kind": "baselines", "source": "heldout",
         "spec": "benchmarks/prior_rounds/baseline_hparams_text_stream.json"},
        {"name": "baselines_gone", "kind": "baselines", "source": "heldout",
         "spec": "benchmarks/prior_rounds/missing.json"}]}
    lines = prereg.untuned_baseline_settings(env, spec)
    assert lines == [
        "baselines_raw_x: benchmarks/prior_rounds/baseline_hparams_raw_x.json has status 'interim_untuned'",
        "baselines_gone: benchmarks/prior_rounds/missing.json does not exist"]
    with pytest.raises(RoundsError, match="a sealed test run needs baseline settings with status 'validation_tuned'"):
        prereg.require_tuned_baseline_settings(env, spec, "a sealed test run")
    raw_x.write_text(json.dumps(dict(json.loads(raw_x.read_text()), status="validation_tuned")))
    prereg.require_tuned_baseline_settings(env, {"methods": spec["methods"][:2]}, "a pre-registration")
    assert prereg.TUNING_GRID in prereg.tuning_hint() and (REPO / prereg.TUNING_GRID).is_file()


def test_round_baselines_use_the_rounds_own_settings_files():
    paths = [e["spec"] for e in methods.HELDOUT_BASELINES]
    assert paths == ["benchmarks/prior_rounds/baseline_hparams_text_stream.json",
                     "benchmarks/prior_rounds/baseline_hparams_explicit.json"]
    for rel in paths:
        settings = json.loads((REPO / rel).read_text())
        assert settings["schema_version"] == "oci_cate_baselines_v1" and settings["status"]


def test_round_summary_records_the_primary_interval_and_both_holm_families():
    from oci.rounds import report

    spec = {"round": 1, "comparators": {"heldout": "causal_forest_explicit"},
            "methods": [{"name": "fm_r01", "kind": "python", "source": "heldout", "role": "model", "round": 1}]}
    summary = report.summarize_round(_report_records(), spec, n_boot=20)
    assert summary["primary_interval"] == "program_level"
    tests = summary["endpoints"]["heldout"]
    assert tests and all({"program_p_holm", "p_holm", "program_ci_low", "ci_low"} <= set(v) for v in tests.values())


# ---------------------------------------------------------------------------
# Primary cell only


def secondary_spec(kind: str, cell: str) -> dict:
    """An otherwise eligible spec of a secondary cell (a latent confounder, or unclipped propensities)."""

    spec = tabular_spec(3) if kind == "tabular" else record_spec()
    spec["cell"] = cell
    if cell == "secondary_latent" and kind == "tabular":
        spec["columns"].append({"name": "u", "type": "continuous_gaussian", "role": "latent"})
        spec["treatment"] = {"op": "add", "args": [col("x0"), col("u")]}
        spec["outcome"] = {"op": "add", "args": [col("x0"), col("u")]}
    return spec


@pytest.mark.parametrize("reserve", [False, True])
def test_secondary_cells_are_refused_without_counting(rounds, reserve):
    env, scope = rounds.env, (None if reserve else 1)
    _freeze(rounds)
    program, _ = heldout.load_program(env.program_path)
    before = (heldout.remaining(env, scope, program), heldout.open_slots(env, scope, program))
    observed = sorted(heldout.documented_union(env))
    for kind in ("tabular", "record"):
        for cell in ("secondary_latent", "secondary_positivity"):
            spec = secondary_spec(kind, cell)
            cp.validate(spec, observed_columns=observed if kind == "record" else None)  # valid but for its cell
            with pytest.raises(RoundsError, match="primary-cell programs only"):
                _submit(env, scope, spec, tmp=rounds.tmp, name=f"{kind}_{cell}")
    assert (heldout.remaining(env, scope, program), heldout.open_slots(env, scope, program)) == before
    assert heldout.submissions(env, scope, "tabular") == heldout.submissions(env, scope, "record") == []
    assert state.events(env, heldout.SUBMIT_EVENT[reserve], scope) == []
    # An otherwise eligible out-of-support primary program is accepted.
    result, _ = _submit(env, scope, tabular_spec(3), tmp=rounds.tmp, name="primary")
    assert result["accepted"] and result["reason"] == "out_of_support"


def test_tabular_cohorts_carry_the_primary_cell_and_refuse_other_cells(tmp_path):
    from oci.rounds.tabular import TabularDataError, load_tabular_truths

    with pytest.raises(TabularDataError, match="not a primary-cell program"):
        _generate_one(tmp_path / "latent", secondary_spec("tabular", "secondary_latent"))
    specs = [spec for spec, _ in _generate_one(tmp_path, tabular_spec(3))]
    frozen = SimpleNamespace(frozen=True)

    def truths():
        return load_tabular_truths(tmp_path / "oracle", specs, frozen_digest="f", verified_digest="f", reader=frozen)

    assert {m["cell"] for m in truths().metadata.values()} == {"primary"}
    (meta_path,) = (tmp_path / "oracle").rglob("*.json")
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({k: v for k, v in meta.items() if k != "cell"}))
    with pytest.raises(TabularDataError, match="no valid cell"):
        truths()
    meta_path.write_text(json.dumps(dict(meta, cell="tertiary")))
    with pytest.raises(TabularDataError, match="no valid cell"):
        truths()


# ---------------------------------------------------------------------------
# Drawable record programs and split completeness


def test_record_types_covering_counts_generators_and_arm_contexts():
    schema = json.loads(json.dumps(SCHEMA_JSON))
    schema["arms"] = {"validation": {"contexts": ["cll"]}, "test_iid": {"contexts": ["hnscc"]}}
    arms = ["validation", "test_iid"]
    assert heldout.record_types_covering(schema, {"ecog", "albumin"}, arms) == {"validation": 1, "test_iid": 1}
    assert heldout.record_types_covering(schema, {"ecog", "cll.ighv"}, arms) == {"validation": 1, "test_iid": 0}
    assert heldout.record_types_covering(schema, {"ecog", "pro_count_180"}, arms) == {"validation": 0, "test_iid": 0}
    assert heldout.record_types_covering(schema, {"pro_count_180"}, arms) == {"validation": 1, "test_iid": 1}
    # A schema without an arms mapping counts every documented context.
    assert heldout.record_types_covering(SCHEMA_JSON, {"ecog", "cll.ighv"}, ["test_iid"]) == {"test_iid": 1}


def _with_column(spec: dict, old: str, new: str) -> dict:
    return json.loads(json.dumps(spec).replace(f'"{old}"', f'"{new}"'))


def test_record_spec_no_record_type_can_draw_is_refused_without_counting(rounds):
    env = rounds.env
    _freeze(rounds)
    # ecog is documented by notes_only and pro_count_180 by pros_only, but no record type has both.
    split = _with_column(record_spec(), "ldh", "pro_count_180")
    with pytest.raises(RoundsError, match="documents every required column together"):
        _submit(env, 1, split, kind="record", tmp=rounds.tmp, name="split_columns")
    with pytest.raises(RoundsError, match="documents every required column together"):
        _submit(env, None, split, kind="record", tmp=rounds.tmp, name="split_columns_reserve")
    assert heldout.submissions(env, 1, "record") == [] and state.events(env, "heldout_submitted", 1) == []
    program, _ = heldout.load_program(env.program_path)
    assert heldout.open_slots(env, 1, program)["record"] == 1
    # A context column with the note columns is documented together by notes_only in the cll context.
    spec = _with_column(record_spec(), "ldh", "cll.ighv")
    spec["targets"]["treat_rate"] = 0.9
    result, _ = _submit(env, 1, spec, kind="record", tmp=rounds.tmp, name="context_column")
    assert result["accepted"] and result["reason"] == "out_of_support"


def _record_variant(*, treat_rate: float) -> dict:
    spec = record_spec()
    spec["targets"] = dict(spec["targets"], treat_rate=treat_rate)
    return spec


def test_mixed_split_is_complete_only_when_every_part_accounts_for_its_specs(rounds, capsys):
    env, tmp = rounds.env, rounds.tmp
    write_program(rounds.repo, targets={"tabular": 4, "tabular_small_p_min": 2, "small_p_max": 5, "record": 2})
    _freeze(rounds)
    for i, p in enumerate((2, 3, 7, 8)):
        assert _submit(env, 1, tabular_spec(p), tmp=tmp, name=f"tab{i}")[0]["accepted"]
    for i, rate in enumerate((0.3, 0.9)):
        assert _submit(env, 1, _record_variant(treat_rate=rate), tmp=tmp, name=f"rec{i}")[0]["accepted"]
    log = sealed.SealedLog(sealed=True)
    assert heldout.close(env, 1, log)["counts"]["val"] == {"tabular": 2, "record": 1}
    spec_hashes = [r["spec_sha256"] for r in state.spec_records(env, 1, "val")]
    capsys.readouterr()

    # The tabular part alone leaves the record spec unaccounted for; evaluate refuses before predicting.
    summary = heldout.generate(env, 1, "val", log, parts=("tabular",))
    assert summary["complete"] is False
    assert "incomplete: the heldout part is not generated (1 record specs)" in capsys.readouterr().out
    methods.register(env, 1, tabular=tiny_tabular_run(tmp / "runs" / "tab"), heldout_methods=[], log=log)
    with pytest.raises(RoundsError, match="the val split is incomplete"):
        evaluation.evaluate_val(env, 1, sealed.SealedLog(sealed=False), n_boot=40)
    assert not (env.split_dir(1, "val") / "results.json").exists() and not state.events(env, "val_scored", 1)

    # A record program with no compatible corpus keeps the split incomplete, so the heldout part may run again.
    rounds.bench.coverage = "incompatible"
    summary = heldout.generate(env, 1, "val", log, parts=("heldout",))
    assert summary["complete"] is False and summary["heldout_programs_unused"] == 1
    report = heldout.split_completeness(env, 1, "val")
    assert report["counts"]["record_specs_incompatible"] == 1
    assert any("no compatible validation corpus" in problem for problem in report["problems"])
    add = [c for c in rounds.bench.calls if c[0] == "add-draws"]
    assert add[-1][add[-1].index("--coverage") + 1] == str(heldout.coverage_path(env, 1, "val"))
    rounds.bench.coverage = "degenerate"
    assert heldout.generate(env, 1, "val", log, parts=("heldout",))["complete"] is True
    report = heldout.require_complete(env, 1, "val")
    assert report["expected_parts"] == ["tabular", "heldout"]
    assert report["counts"]["record_specs_degenerate"] == 1 and report["counts"]["tabular_draws"] == 2
    with pytest.raises(RoundsError, match="already generated"):
        heldout.generate(env, 1, "val", log, parts=("heldout",))
    # Spec identities stay in the sealed diagnostics; the console shows counts and file hashes only.
    path = heldout.completeness_path(env, 1, "val")
    assert path.resolve().is_relative_to(rounds.sealed_root.resolve())
    assert len(json.loads(path.read_text())["diagnostics"]["record_degenerate"]) == 1
    out = capsys.readouterr().out
    assert "complete=True" in out and not any(sha in out for sha in spec_hashes)

    # Once a pre-registration pins the test split, its program draws are fixed.
    rounds.bench.coverage = "incompatible"
    assert heldout.generate(env, 1, "test", log)["complete"] is False
    state.log_event(env, "prereg_written", 1, part_b_sha256="0" * 64, preregistration_sha256="1" * 64,
                    reserve=False, freeze_recorded=False)
    rounds.bench.coverage = "degenerate"
    with pytest.raises(RoundsError, match="pinned by a pre-registration"):
        heldout.generate(env, 1, "test", log, parts=("heldout",))


def test_tabular_completeness_accounts_for_skipped_contexts_and_detects_changes(rounds):
    env, tmp = rounds.env, rounds.tmp
    # No 40-row context can hold 21 rows in each arm, so every draw skips it; a 5% treatment rate leaves a
    # spec with no usable context at all. The small-P specs (one of which goes to val) have the low rate.
    write_program(rounds.repo, targets={"tabular": 4, "tabular_small_p_min": 2, "small_p_max": 5, "record": 0},
                  tabular={"query_rows": 24, "context_pool": 120, "n_ctx_grid": [40, 120], "min_arm_rows": 21})
    _freeze(rounds)
    for i, (p, rate) in enumerate(((2, 0.05), (3, 0.05), (7, 0.42), (8, 0.42))):
        assert _submit(env, 1, tabular_spec(p, treat_rate=rate), tmp=tmp, name=f"tab{i}")[0]["accepted"]
    log = sealed.SealedLog(sealed=True)
    heldout.close(env, 1, log)
    assert heldout.generate(env, 1, "val", log)["complete"] is True
    report = heldout.require_complete(env, 1, "val")
    assert report["expected_parts"] == ["tabular"]  # a single-source split
    counts = report["counts"]
    assert counts["tabular_draws"] == 2 and counts["tabular_cohorts"] == 1
    assert counts["tabular_contexts_skipped"] == 3 and counts["tabular_specs_without_cohorts"] == 1

    manifest = env.split_dir(1, "val") / "tabular" / "manifest.json"
    original = manifest.read_bytes()
    edited = json.loads(original)
    edited["draws"] = edited["draws"][:1]
    manifest.write_text(json.dumps(edited))
    problems = heldout.split_completeness(env, 1, "val")["problems"]
    assert any("differs from the one its generation recorded" in p for p in problems)
    assert any("1 tabular specs have no draws" in p for p in problems)
    assert any("skipped contexts do not add up" in p for p in problems)
    with pytest.raises(RoundsError, match="the val split is incomplete"):
        heldout.require_complete(env, 1, "val")
    manifest.unlink()
    assert any("manifest is missing" in p for p in heldout.split_completeness(env, 1, "val")["problems"])
    manifest.write_bytes(original)
    assert heldout.split_completeness(env, 1, "val")["complete"]
