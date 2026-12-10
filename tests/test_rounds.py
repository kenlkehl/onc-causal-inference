"""End-to-end tests of the prior rounds (``python -m oci.rounds``) in temporary roots.

Every test builds its own repository root (program file, library, raw-X baseline
settings), sealed root (with a ``SEALED`` marker), and heldout_bench stand-in; nothing
reads the real sealed root.
"""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import causal_programs as cp
from oci.evaluation import sealed
from oci.evaluation.heldout_data import PROGRAM_DRAW_PATTERN, is_program_draw
from oci.rounds import cli, evaluation, heldout, methods, prereg, state
from oci.rounds.config import RoundsEnv, RoundsError, load_program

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


def tabular_spec(p: int, *, treat_rate: float = 0.42) -> dict:
    """A tabular program with P = p (off the grammar's treat_rate grid, so out of support)."""

    roles = ["confounder", "modifier"] + ["noise"] * (p - 2)
    columns = [{"name": f"x{i}", "type": "continuous_gaussian", "role": role} for i, role in enumerate(roles)]
    return {"schema": "causal_program_v1", "kind": "tabular", "cell": "primary", "columns": columns,
            "treatment": col("x0"), "outcome": col("x0"), "effect": col("x1"), "link": "logit",
            "targets": {"treat_rate": treat_rate, "control_risk": 0.2, "regime": "benefit", "effect_size": 0.5}}


def table_spec(*, simple: bool = False) -> dict:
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
    return {"schema": "causal_program_v1", "kind": "table", "cell": "primary", "requires": requires,
            "treatment": t, "outcome": o, "effect": e, "link": "logit",
            "targets": {"treat_rate": 0.3, "control_risk": 0.2, "regime": "benefit", "effect_size": 0.5}}


def write_program(repo: Path, **over) -> dict:
    program = json.loads((REPO / "benchmarks" / "prior_rounds" / "program.json").read_text())
    program.update(
        targets={"tabular": 4, "tabular_small_p_min": 2, "small_p_max": 5, "table": 1},
        reserve_targets={"tabular": 2, "tabular_small_p_min": 1, "table": 0},
        submission_cap_multiplier=2, draws_per_spec=1, n_boot=40, feedback_n_boot=40,
        tabular={"query_rows": 24, "context_pool": 120, "n_ctx_grid": [40, 120], "min_arm_rows": 3},
    )
    program["novelty"] = dict(program["novelty"], quantile_samples=100)
    program.update(over)
    path = repo / "benchmarks" / "prior_rounds" / "program.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(program, indent=1))
    return program


def write_library(repo: Path, round_number: int = 1) -> Path:
    grammar = json.loads(cp.DEFAULT_GRAMMAR_PATH.read_text())
    library = {"schema": "prior_library_v1", "round": round_number, "name": f"test_round{round_number:02d}",
               "grammar": grammar}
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
    """heldout_bench stand-in: answers ``schema --json`` and records ``add-draws`` calls."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.staged: list[dict] = []

    def __call__(self, args, cwd):
        self.calls.append(list(args))
        if args[:2] == ["schema", "--json"]:
            return SimpleNamespace(returncode=0, stdout=json.dumps(SCHEMA_JSON), stderr="")
        if args[0] == "add-draws":
            specs = Path(args[args.index("--specs") + 1])
            self.staged.extend(json.loads(p.read_text()) for p in sorted(specs.glob("*.json")))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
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
            + [{"spec_sha256": f"{i + 90:064x}", "kind": "table", "p": 3} for i in range(5)])
    a = heldout.assign_splits(pool, "secret", 1, 0.4, 5)
    assert a == heldout.assign_splits(list(reversed(pool)), "secret", 1, 0.4, 5)
    assert len(a["val"]) == 6 and len(a["test"]) == 9  # 2 of 5 per stratum
    assert sorted(a["val"] + a["test"]) == sorted(r["spec_sha256"] for r in pool)
    for lo, hi in ((0, 5), (50, 55), (90, 95)):
        assert sum(int(s, 16) in range(lo, hi) for s in a["val"]) == 2
    assert heldout.assign_splits(pool, "other", 1, 0.4, 5) != a or heldout.assign_splits(pool, "x", 2, 0.4, 5) != a


def test_submission_cap_and_closed_slots(rounds):
    env = rounds.env
    write_program(rounds.repo, targets={"tabular": 1, "tabular_small_p_min": 1, "small_p_max": 5, "table": 0},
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


def test_open_slots_never_exceed_the_tabular_total(rounds):
    """Larger-P slots close once the tabular total is reached, even below the larger-P cap."""

    env = rounds.env
    _freeze(rounds)
    for p in (2, 3, 4):  # three small-P specs fill one slot beyond the small-P minimum of 2
        assert _submit(env, 1, tabular_spec(p), tmp=rounds.tmp, name=f"small{p}")[0]["accepted"]
    program, _ = heldout.load_program(env.program_path)
    assert heldout.open_slots(env, 1, program) == {"table": 1, "tabular_large": 1, "tabular_small": 1}
    assert _submit(env, 1, tabular_spec(7), tmp=rounds.tmp, name="large7")[0]["accepted"]
    assert heldout.open_slots(env, 1, program) == {"table": 1, "tabular_large": 0, "tabular_small": 0}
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


def cp_sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cli_status_and_remaining_print_counts_and_hashes_only(rounds, capsys):
    _freeze(rounds)
    assert cli.main(["status"], env=rounds.env) == 0
    assert cli.main(["heldout", "remaining", "--round", "1"], env=rounds.env) == 0
    out = capsys.readouterr().out
    assert "round_01" in out and "reserve" in out and "tabular_submissions=8" in out
    assert not _FLOATS.search(out)
    assert cli.main(["unseal", "--reserve"], env=rounds.env) == 2
    assert "confirm-reserve-unseal" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# One round end to end


def test_round_end_to_end(rounds, capsys):
    env, tmp = rounds.env, rounds.tmp
    _freeze(rounds)

    # Reserve: authored once (here before round 1's pre-registration, so round 1 pins it).
    for p in (2, 7):
        assert _submit(env, None, tabular_spec(p, treat_rate=0.43), tmp=tmp, name=f"reserve{p}")[0]["accepted"]
    heldout.close(env, None, sealed.SealedLog(sealed=True))
    heldout.generate(env, None, "reserve", sealed.SealedLog(sealed=True))

    # Submissions: four out-of-support tabular specs (two small P), one table spec; a copy of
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
    low, _ = _submit(env, 1, table_spec(simple=True), tmp=tmp, name="table_simple")
    assert not low["accepted"] and low["reason"] == "low_description_length"
    table, _ = _submit(env, 1, table_spec(), kind="table", tag="threshold-rule", tmp=tmp, name="table")
    assert table["accepted"] and table["reason"] == "description_length"
    bad = table_spec()
    bad["requires"] = ["ecog", "true_ite_secret"]
    bad["treatment"] = col("true_ite_secret")
    with pytest.raises(RoundsError):
        _submit(env, 1, bad, kind="table", tmp=tmp, name="undocumented")
    entries = state.events(env, "heldout_submitted", 1)
    assert [e["accepted"] for e in entries] == [False, True, True, True, True, False, True]
    assert all(set(e) >= {"spec_sha256", "accepted", "reason", "dl_bucket", "p_bucket", "tag"} for e in entries)

    # Close: keyed val/test split.
    with pytest.raises(RoundsError, match="close the submissions"):
        heldout.generate(env, 1, "val", sealed.SealedLog(sealed=True))
    closed = heldout.close(env, 1, sealed.SealedLog(sealed=True))
    assert closed["counts"] == {"val": {"tabular": 2, "table": 0}, "test": {"tabular": 2, "table": 1}}
    with pytest.raises(RoundsError, match="closed"):
        _submit(env, 1, tabular_spec(4), tmp=tmp, name="late")

    # Generate: tabular cohorts (visible val oracles, sealed test oracles) and table draws.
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
    assert cp.program_sha256(rounds.bench.staged[0]) == table["spec_sha256"]
    val_dir = env.split_dir(1, "val")
    metas = [json.loads(p.read_text()) for p in (val_dir / "tabular_oracle").rglob("*.json")
             if p.name != "manifest.json"]
    assert metas and all(set(m) <= {"kind", "spec_sha256", "draw", "tag", "dl_bucket", "p", "p_bucket"} for m in metas)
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
    results = json.loads((val_dir / "results.json").read_text())
    assert {r["method"] for r in results["records"]} >= {"tabular_pfn_raw_x_r01", "causal_forest_raw_x"}
    with pytest.raises(RoundsError, match="registration is fixed"):
        methods.register(env, 1, tabular=run1, heldout_methods=[])

    # Sealed test needs a committed pre-registration, then the heldout_bench freeze.
    with pytest.raises(RoundsError, match="pre-registration"):
        evaluation.seal_run(env, 1, "test")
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
    assert not any(sha in path.read_text() for sha in accepted)  # spec sets are digests
    capsys.readouterr()
    rounds.git["dirty"] = True
    assert cli.main(["seal-run", "--round", "1", "--split", "test"], env=env) == 2
    assert "not clean" in capsys.readouterr().err
    rounds.git["dirty"] = False
    assert cli.main(["seal-run", "--round", "1", "--split", "test"], env=env) == 0
    assert cli.main(["seal-run", "--round", "1", "--split", "reserve"], env=env) == 0
    captured = capsys.readouterr()
    assert not _FLOATS.search(captured.out) and not _FLOATS.search(captured.err)
    assert "sealed tier=round_test" in captured.out and "sealed tier=round_reserve" in captured.out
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
    assert (env.split_dir(1, "test") / "unsealed" / "report.md").is_file()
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
