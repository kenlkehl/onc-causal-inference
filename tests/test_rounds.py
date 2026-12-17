"""End-to-end tests of the prior rounds (``python -m oci.rounds``) in temporary roots.

Every test builds its own repository root (program file, library, raw-X baseline
settings), sealed root (with a ``SEALED`` marker), and heldout_bench stand-in; nothing
reads the real sealed root.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import causal_programs as cp
from oci.evaluation import sealed
from oci.evaluation.heldout_data import PROGRAM_DRAW_PATTERN, is_program_draw
from oci.rounds import cli, evaluation, heldout, methods, prereg, provenance, state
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


def install_tuning_grid(repo: Path) -> Path:
    """A copy of the approved rounds tuning grid in a test repository."""

    path = repo / provenance.TUNING_GRID
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO / provenance.TUNING_GRID, path)
    return path


def install_provenance(env: RoundsEnv, suite: str, source: str, settings_rel: str, *, round_number: int | None = None,
                       inputs: dict | None = None, **over) -> Path:
    """Install a provenance record as ``scripts/tune_cate_baselines.py`` writes it, from the readers of now
    (``round_number``: the val split a tabular suite tuned on); ``over`` replaces record fields."""

    from oci.evaluation.heldout_data import HeldoutInputReader
    from oci.rounds.tabular import TabularCohortReader

    if inputs is None:
        reader = (TabularCohortReader(env.split_dir(round_number, "val") / "tabular") if source == "tabular"
                  else HeldoutInputReader(env.heldout_root, ["validation"]))
        grid = json.loads((env.repo_root / provenance.TUNING_GRID).read_text())
        inputs = provenance.reader_inputs(source, reader, grid.get("scheduled_draws"))
    grid = (env.repo_root / provenance.TUNING_GRID).read_bytes()
    record = provenance.build_record(suite=suite, source=source, settings_file=settings_rel,
                                     settings_bytes=(env.repo_root / settings_rel).read_bytes(),
                                     grid=provenance.TUNING_GRID, grid_sha256=hashlib.sha256(grid).hexdigest(),
                                     report_sha256="0" * 64, preprocessing="context_preprocessor_v2", inputs=inputs)
    record.update(over)
    path = env.repo_root / provenance.installed_relpath(suite, source, record.get("round") or round_number)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, sort_keys=True))
    return path


def tiny_tabular_run(path: Path, seed: int = 0, *, small_p_fixes: bool = False,
                     prior_library_sha256: str | None = None) -> Path:
    """A small final checkpoint; ``prior_library_sha256`` is recorded in its settings as training does."""

    import torch

    from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig

    cfg = TabularModelConfig(col_dim=16, study_width=16, study_layers=1, col_attn_layers=1, heads=2, bins=33,
                             top_k_nuis=8, top_k_cate=8, attn_slots=4, ridge_grid_size=3,
                             small_p_fixes=small_p_fixes)
    torch.manual_seed(seed)
    model = SparseTabularCausalPFN(cfg)
    path.mkdir(parents=True, exist_ok=True)
    saved = {"model": dataclasses.asdict(cfg), "weights": model.state_dict(), "step": 0}
    if prior_library_sha256 is not None:
        saved["settings"] = {"prior_library_sha256": prior_library_sha256}
    torch.save(saved, path / "checkpoint.pt")
    return path


def round_run(env: RoundsEnv, path: Path, round_number: int = 1, **kwargs) -> Path:
    """A tiny tabular run trained, as its settings record, on round N's frozen library."""

    return tiny_tabular_run(path, prior_library_sha256=state.frozen_library(env, round_number)["library_sha256"],
                            **kwargs)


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
            corpora = len(json.loads(manifest.read_text())["corpora"])
            coverage.write_text(json.dumps({"schema": "oci_program_draw_coverage_v1", "arm": arm,
                                            "prefix": args[args.index("--prefix") + 1], "draws_per_spec": k,
                                            "corpora": corpora, "programs": programs}))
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
    install_tuning_grid(repo)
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


def test_library_grammar_loads_only_the_plugins_its_library_declares(rounds):
    from causal_programs.expr import OPS

    env = rounds.env
    # Two burned rounds define plugin.shared.cube with different bytes; neither is promoted.
    for n, power in ((1, 3), (2, 5)):
        burned = env.burned_dir / f"round_{n:02d}" / "plugins" / f"spec{n}"
        burned.mkdir(parents=True)
        (burned / "shared.py").write_text(
            "from causal_programs.expr import OpSpec\n"
            f"OPS_EXTRA = {{'cube': OpSpec('cube', 1, (), lambda z: z ** {power}, 'cube')}}\n")
    with state.library_grammar(env, 1, frozen=False):
        assert "plugin.shared.cube" not in OPS
    # A library that promotes one of them registers it, hash-checked, while its grammar is used.
    path = env.library_path(1)
    library = json.loads(path.read_text())
    plugin = env.burned_dir / "round_02" / "plugins" / "spec2"
    rel = os.path.relpath(plugin, path.parent)
    digest = hashlib.sha256((plugin / "shared.py").read_bytes()).hexdigest()
    library["plugins"] = [{"dir": rel, "sha256": {"shared.py": digest}}]
    path.write_text(json.dumps(library))
    with state.library_grammar(env, 1, frozen=False):
        assert OPS["plugin.shared.cube"].fn(np.asarray([2.0]))[0] == 32.0
    assert "plugin.shared.cube" not in OPS
    library["plugins"] = [{"dir": rel, "sha256": {"shared.py": "0" * 64}}]
    path.write_text(json.dumps(library))
    with pytest.raises(RoundsError, match="shared.py does not have its listed SHA-256"), \
            state.library_grammar(env, 1, frozen=False):
        pass
    (plugin / "extra.py").write_text("OPS_EXTRA = {}\n")
    library["plugins"] = [{"dir": rel, "sha256": {"shared.py": digest}}]
    path.write_text(json.dumps(library))
    with pytest.raises(RoundsError, match="differ from the listed files"), \
            state.library_grammar(env, 1, frozen=False):
        pass


def test_record_novelty_takes_out_of_support_and_documented_level_counts(rounds):
    env = rounds.env
    program = write_program(rounds.repo, targets={"tabular": 0, "tabular_small_p_min": 0, "small_p_max": 5,
                                                  "record": 3})
    schema = json.loads(json.dumps(SCHEMA_JSON))
    schema["generators"]["notes_only"]["columns"] += [
        {"name": "site", "requires_entry": "site", "type": "categorical", "levels": ["a", "b", "c", "d"]},
        {"name": "grade", "requires_entry": "grade", "type": "ordinal", "levels": ["1", "2", "3"]}]
    rounds.bench.schema = schema
    _freeze(rounds)

    def site_spec(level, treat_rate=0.3, name="site"):
        spec = record_spec()
        spec["requires"] = ["ecog", "albumin", "ldh", name]
        leaf = {"op": "col", "name": name} if level is None else {"op": "col", "name": name, "level": level}
        spec["effect"] = {"op": "mul", "args": [leaf, col("ecog")]}
        spec["targets"] = dict(spec["targets"], treat_rate=treat_rate)
        return spec

    with pytest.raises(RoundsError, match="documented level count"):
        _submit(env, 1, site_spec(4), kind="record", tmp=rounds.tmp, name="beyond")
    # Only documented categorical columns are read by level, and only by level.
    for name in ("grade", "age"):
        with pytest.raises(RoundsError, match=rf"level reads of \['{name}'\], which are not documented categorical"):
            _submit(env, 1, site_spec(1, name=name), kind="record", tmp=rounds.tmp, name=f"level_{name}")
    with pytest.raises(RoundsError, match=r"the categorical columns \['site'\] are read by value"):
        _submit(env, 1, site_spec(None), kind="record", tmp=rounds.tmp, name="by_value")
    assert heldout.submissions(env, 1, "record") == []
    assert heldout.documented_categoricals(schema) == {"site": 4}
    assert heldout.value_reads(site_spec(None)) == {"ecog", "albumin", "ldh", "site"}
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
    with pytest.raises(RoundsError, match="freeze the round_01 library before reserve submissions"):
        _submit(env, None, tabular_spec(2, treat_rate=0.43), tmp=tmp, name="before_freeze")
    assert state.events(env, "reserve_submitted", None) == []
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
    policy = rounds.env.repo_root / "benchmarks" / "prior_rounds" / "update_policy.json"
    assert "update_policy_sha256" in entry
    assert entry["update_policy_sha256"] == (cp_sha(policy) if policy.is_file() else None)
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


def test_library_reset_discards_an_unused_freeze_so_a_revised_library_can_be_frozen(rounds, capsys):
    env, tmp = rounds.env, rounds.tmp
    log = sealed.SealedLog(sealed=True)
    with pytest.raises(RoundsError, match="not frozen"):
        cli.library_reset(env, 1, log, confirm=True)
    first = _freeze(rounds)
    novelty = env.sealed_round(1) / "novelty.json"
    old_novelty = novelty.read_bytes()
    with pytest.raises(RoundsError, match="--confirm-reset"):
        cli.library_reset(env, 1, log)

    # An undiscarded pool blocks the reset, in the round and in the reserve (scored under this grammar).
    assert _submit(env, 1, tabular_spec(2), tmp=tmp, name="tab")[0]["accepted"]
    with pytest.raises(RoundsError, match="heldout_submitted"):
        cli.library_reset(env, 1, log, confirm=True)
    heldout.reset(env, 1, log, confirm=True)
    assert _submit(env, None, tabular_spec(7, treat_rate=0.43), tmp=tmp, name="res")[0]["accepted"]
    with pytest.raises(RoundsError, match="reserve's novelty"):
        cli.library_reset(env, 1, log, confirm=True)
    heldout.reset(env, None, log, confirm=True)

    entry = cli.library_reset(env, 1, log, confirm=True)
    assert entry["discarded"] == "library_reset_01" and entry["moved"] == ["novelty.json"]
    assert (entry["library_sha256"], entry["grammar_sha256"]) == (first["library_sha256"], first["grammar_sha256"])
    assert not novelty.exists()
    assert (env.sealed_round(1) / "discarded" / "library_reset_01" / "novelty.json").read_bytes() == old_novelty
    assert state.last_event(env, "library_frozen", 1) is None and state.latest_frozen_round(env) is None
    assert sum(e.get("event") == "library_frozen" for e in state.ledger(env)) == 1  # kept as written
    with pytest.raises(RoundsError, match="not frozen"):
        _submit(env, 1, tabular_spec(2), tmp=tmp, name="unfrozen")
    with pytest.raises(RoundsError, match="not frozen"):
        cli.library_reset(env, 1, log, confirm=True)

    # A revised library freezes in its place, with thresholds computed for its grammar.
    path = env.library_path(1)
    library = json.loads(path.read_text())
    library["grammar"]["regimes"][0]["weight"], library["grammar"]["regimes"][1]["weight"] = 0.4, 0.4
    path.write_text(json.dumps(library))
    second = _freeze(rounds)
    assert second["library_sha256"] != first["library_sha256"]
    assert second["grammar_sha256"] != first["grammar_sha256"]
    assert novelty.is_file() and json.loads(novelty.read_text())["grammar"] == second["library_sha256"]
    assert state.frozen_library(env, 1)["library_sha256"] == second["library_sha256"]
    capsys.readouterr()
    cli.status(env, log)
    out = capsys.readouterr().out
    assert "library_resets=1" in out and second["library_sha256"][:16] in out and not _FLOATS.search(out)
    assert _submit(env, 1, tabular_spec(2), tmp=tmp, name="after")[0]["accepted"]

    # Anything trained, scored, or frozen later keeps the freeze.
    heldout.reset(env, 1, log, confirm=True)
    state.log_event(env, "checkpoints_registered", 1, methods_sha256="0" * 64)
    with pytest.raises(RoundsError, match="can no longer be reset .*checkpoints_registered"):
        cli.library_reset(env, 1, log, confirm=True)
    state.log_event(env, "library_frozen", 2, library_sha256="1" * 64)
    with pytest.raises(RoundsError, match="later library is frozen .*round_02"):
        cli.library_reset(env, 1, log, confirm=True)
    assert state.frozen_library(env, 1)["library_sha256"] == second["library_sha256"]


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

    # Register (only checkpoints trained on the frozen round library), then score val visibly.
    frozen_sha = state.frozen_library(env, 1)["library_sha256"]
    for stray, problem in ((tiny_tabular_run(tmp / "runs" / "no_library"), "no prior library"),
                           (tiny_tabular_run(tmp / "runs" / "other_library", prior_library_sha256="f" * 64),
                            "prior library ffffffffffffffff")):
        with pytest.raises(RoundsError, match=f"tabular checkpoint .* was trained on {problem}, not the frozen"):
            methods.register(env, 1, tabular=stray, heldout_methods=[])
    run1 = round_run(env, tmp / "runs" / "tabular_r01")
    with pytest.raises(RoundsError, match="multimodal checkpoint .* trained on prior library ffff"):
        methods.register(env, 1, tabular=run1, multimodal=tmp / "runs" / "other_library", heldout_methods=[])
    assert not env.methods_path(1).exists() and not state.events(env, "checkpoints_registered", 1)
    methods.register(env, 1, tabular=run1, heldout_methods=[], log=sealed.SealedLog(sealed=True))
    assert state.last_event(env, "checkpoints_registered", 1)["library_matches"] is True
    assert state.last_event(env, "checkpoints_registered", 1)["tabular"]["prior_library_sha256"] == frozen_sha
    spec, _ = evaluation.load_round_methods(env, 1)
    assert {e["name"] for e in spec["methods"]} == {"tabular_pfn_raw_x_r01", "baselines_raw_x"}
    evaluation.evaluate_val(env, 1, sealed.SealedLog(sealed=False), n_boot=40)
    out = capsys.readouterr().out
    assert "E1:tabular_pfn_raw_x_r01" in out and "E2:tabular_pfn_raw_x_r01" in out
    assert "note: baseline settings not tuned on validation data" in out  # interim settings score val
    assert ("baseline_hparams_raw_x_round_01.json does not exist; baselines_raw_x scores the visible val split "
            "with the interim benchmarks/prior_rounds/baseline_hparams_raw_x.json") in out
    assert spec["methods"][-1]["spec"] == "benchmarks/prior_rounds/baseline_hparams_raw_x_round_01.json"
    results = json.loads((val_dir / "results.json").read_text())
    assert {r["method"] for r in results["records"]} >= {"tabular_pfn_raw_x_r01", "causal_forest_raw_x"}
    scored = [r for r in results["records"] if "dgp_spec_sha256" in r]
    assert scored and {r["dgp_cell"] for r in scored} == {"primary"}  # the oracle metadata's cell
    with pytest.raises(RoundsError, match="registration is fixed"):
        methods.register(env, 1, tabular=run1, heldout_methods=[])

    # Sealed test needs a committed pre-registration, then the heldout_bench freeze.
    with pytest.raises(RoundsError, match="pre-registration"):
        evaluation.seal_run(env, 1, "test")
    # The pre-registration needs round 1's own raw-X settings, tuned on validation data.
    interim = (rounds.repo / "benchmarks" / "prior_rounds" / "baseline_hparams_raw_x.json").read_text()
    raw_x_rel = "benchmarks/prior_rounds/baseline_hparams_raw_x_round_01.json"
    raw_x_path = rounds.repo / raw_x_rel
    with pytest.raises(RoundsError, match="baselines_raw_x: benchmarks/prior_rounds/baseline_hparams_raw_x_round_01"
                                          r"\.json does not exist"):
        prereg.write_prereg(env, 1, sealed.SealedLog(sealed=True))
    raw_x_path.write_text(interim)
    with pytest.raises(RoundsError, match="baseline_hparams_raw_x_round_01.json has status 'interim_untuned'"):
        prereg.write_prereg(env, 1, sealed.SealedLog(sealed=True))
    assert not env.preregistration_path(1).exists()
    tuned = json.dumps(dict(json.loads(interim), status="validation_tuned"))
    raw_x_path.write_text(tuned)
    # ... and an installed provenance record tying them to this round's val split.
    with pytest.raises(RoundsError, match="no provenance record benchmarks/prior_rounds/baseline_provenance/"
                                          "raw_x_round_01.json"):
        prereg.write_prereg(env, 1, sealed.SealedLog(sealed=True))
    provenance_path = install_provenance(env, "raw_x", "tabular", raw_x_rel, round_number=1)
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
    raw_x = block["baseline_settings"]["files"][raw_x_rel]
    assert raw_x["status"] == "validation_tuned" and "causal_forest_raw_x:forest:n40" in raw_x["infeasible_splits"]
    assert block["baseline_settings"]["context_sizes"] == {"tabular": [40, 120]}
    assert block["primary_interval"] == "program_level"
    pinned = block["baseline_provenance"]
    assert pinned["grid"] == provenance.TUNING_GRID and set(pinned["files"]) == {raw_x_rel}
    raw_x_provenance = pinned["files"][raw_x_rel]
    assert raw_x_provenance["suite"] == "raw_x" and raw_x_provenance["round"] == 1
    assert raw_x_provenance["provenance"] == "benchmarks/prior_rounds/baseline_provenance/raw_x_round_01.json"
    assert raw_x_provenance["settings_sha256"] == block["file_sha256"][raw_x_rel]
    assert raw_x_provenance["preprocessing"] == "context_preprocessor_v2"
    assert raw_x_provenance["featurizer"] == {"kind": "python", "factory": "oci.rounds.tabular:raw_featurizer",
                                              "kwargs": {}}
    assert "Part B `baseline_provenance`" in path.read_text() and "are exploratory" in path.read_text()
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
        patch.setattr(provenance, "evidence", lambda *a, **k: {"files": {}})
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
    with monkeypatch.context() as patch:  # a registration without library_matches=True is refused
        last = state.last_event

        def tampered(env_, event, round_number):
            entry = last(env_, event, round_number)
            return dict(entry, library_matches=False) if event == "checkpoints_registered" and entry else entry

        patch.setattr(state, "last_event", tampered)
        with pytest.raises(RoundsError, match="does not record checkpoints trained on the frozen round library"):
            prereg.write_prereg(env, 1, sealed.SealedLog(sealed=True))
        assert cli.main(["seal-run", "--round", "1", "--split", "test"], env=env) == 2
        err = capsys.readouterr().err
        assert "trained on the frozen round library" in err and "predicting" not in err
    assert path.read_text() == text
    # A provenance record replaced after the pre-registration (still valid on its own) differs from Part B.
    original_provenance = provenance_path.read_text()
    install_provenance(env, "raw_x", "tabular", raw_x_rel, round_number=1, report_sha256="1" * 64)
    assert cli.main(["seal-run", "--round", "1", "--split", "test"], env=env) == 2
    err = capsys.readouterr().err
    assert "tuning provenance differs from Part B" in err and raw_x_rel in err
    provenance_path.write_text(original_provenance)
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
    # The designer report also writes the typed test feedback `library optimize` reads.
    from oci.rounds import report as reports

    typed = json.loads(cli.feedback_json_path(env, 1).read_text())
    assert reports.validate_feedback(typed) == typed and typed["split"] == "test" and typed["entries"]
    assert all(set(e) == set(reports.FEEDBACK_ENTRY_KEYS) for e in typed["entries"])
    flat = json.dumps(typed).replace(typed["summary_sha256"], "")
    strings = [v for e in typed["entries"] for v in e.values() if isinstance(v, str)]  # hashes would be strings
    assert not any(re.search(r"[0-9a-f]{12,}", s) for s in strings) and "/r01/" not in flat and '"op"' not in flat
    test_summary = json.loads((env.split_dir(1, "test") / "unsealed" / "report.json").read_text())["summary"]
    assert typed["summary_sha256"] == reports.summary_sha256(test_summary)
    assert not cli.feedback_json_path(env, 1).with_name("round_01_challenger_feedback.json").exists()

    # Fold copies the round's specs into the burned set; the next library may then be frozen.
    result = evaluation.fold(env, 1, sealed.SealedLog(sealed=True))
    assert result["specs"] == 5
    index = json.loads((env.burned_dir / "round_01" / "index.json").read_text())
    assert {s["split"] for s in index["specs"]} == {"val", "test"}
    assert len(list((env.burned_dir / "round_01" / "specs").glob("*.json"))) == 5
    with pytest.raises(RoundsError, match="already exists"):
        evaluation.fold(env, 1, sealed.SealedLog(sealed=True))
    write_library(rounds.repo, 2)
    # Round 2's freeze needs its audit (a current profile and a comparison against round 1).
    with pytest.raises(RoundsError, match="not audited: .*profile missing; comparison missing"):
        _freeze(rounds, 2)
    monkeypatch.setattr(cli, "profile_readiness", lambda *a, **k: [])  # the audit itself: test_rounds_profile
    entry = _freeze(rounds, 2)
    # Without an update policy the optimizer does not govern the round (its gate: test_rounds_optimizer).
    assert "optimizer" not in entry and "optimizer" not in state.last_event(env, "library_frozen", 1)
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


@pytest.mark.parametrize("metrics, expected", [
    ({"eval_by_outcome/binary/cate_rmse": 0.13, "eval_by_outcome/rmst/cate_rmse": 0.04}, 0.13),
    ({"eval_by_outcome_type": {"binary": {"cate_rmse": 0.18}, "continuous": {"cate_rmse": 9}}}, 0.18),
    ({"eval_by_outcome_type": {"rmst": {"cate_rmse": 0.04}}}, None),
    ({"eval_by_outcome/continuous/cate_rmse": 5}, None),
    ({"eval_by_outcome/binary/cate_rmse": float("nan")}, None),
])
def test_round_gap_matches_only_binary_outcomes(tmp_path, metrics, expected):
    from oci.rounds import report

    latest = {"step": 10, "eval_cate_rmse": 5.1, "eval_norm_cate_rmse": 0.24, **metrics}
    (tmp_path / "metrics.jsonl").write_text(json.dumps({"eval_cate_rmse": 0.5}) + "\n" + json.dumps(latest))
    (tmp_path / "train_args.json").write_text(json.dumps({"run": {"eval_context_size": 800}}))
    spec = {"round": 1, "methods": [{"name": "fm_r01", "source": "heldout", "fm": "mm", "round": 1,
                                    "kwargs": {"run_dir": str(tmp_path)}}]}
    rows = [dict(_report_records()[0], cohort_id=str(i), n_ctx=800, cate_rmse=v, outcome_type=kind)
            for i, (v, kind) in enumerate([(0.1, "binary"), (0.7, "binary"), (8.0, "continuous")])]
    gap = report.summarize_round(rows, spec, n_boot=5, repo_root=tmp_path)["in_prior_gap"]
    if expected is None:
        assert not gap
    else:
        assert gap["fm_r01"]["in_prior_cate_rmse"] == expected
        assert gap["fm_r01"]["gap"] == pytest.approx(0.5 - expected)
        assert gap["fm_r01"]["cohorts"] == 2 and gap["fm_r01"]["clusters"] == 1


@pytest.mark.parametrize("part", ["prior", "run", "args"])
@pytest.mark.parametrize("key", ["continuous_outcome_prob", "survival_outcome_prob"])
def test_legacy_mixed_log_has_no_pooled_binary_gap(tmp_path, part, key):
    from oci.rounds import report

    settings = {"run": {"eval_context_size": 5000}}
    settings.setdefault(part, {})[key] = .25
    (tmp_path / "train_args.json").write_text(json.dumps(settings))
    (tmp_path / "metrics.jsonl").write_text(json.dumps({"step": 10, "eval_cate_rmse": 8.3}))
    spec = {"methods": [{"name": "mixed", "kwargs": {"run_dir": str(tmp_path)}}]}
    stats = report._in_prior(spec, tmp_path)["mixed"]
    assert stats["eval_context_size"] == 5000 and stats["binary_eval_cate_rmse"] is None


def test_monitor_uses_custom_multimodal_prior_only_after_resolution(tmp_path):
    from oci.longitudinal.multimodal_pfn import _record_effective_prior
    from oci.rounds import report
    from oci.tabular_pfn.prior import PriorConfig

    path = tmp_path / "train_args.json"
    original = {"preset": "custom", "args": {"eval_context_size": 83}}
    path.write_text(json.dumps(original))
    assert report._monitor_settings(tmp_path) == (83, False)
    prior = PriorConfig(continuous_outcome_prob=.25, survival_outcome_prob=.5, survival_estimand="rmst")
    _record_effective_prior(tmp_path, prior, 83, resumed=False, cli_record=original)
    assert report._monitor_settings(tmp_path) == (83, False)
    saved = json.loads(path.read_text())
    assert saved["prior"]["survival_outcome_prob"] == .5
    assert saved["args"] == original["args"] and saved["preset"] == "custom"
    _record_effective_prior(tmp_path, prior, 83)
    with pytest.raises(ValueError, match="effective training prior"):
        _record_effective_prior(tmp_path, PriorConfig(), 83)


def test_multimodal_effective_prior_allows_only_identical_relocated_library(tmp_path):
    from oci.longitudinal.multimodal_pfn import _record_effective_prior
    from oci.tabular_pfn.prior import PriorConfig

    original = PriorConfig(library_path="/original/library.json")
    moved = PriorConfig(library_path="/another/mount/library.json")
    _record_effective_prior(tmp_path, original, 800, library_sha="a" * 64)
    record = tmp_path / "train_args.json"
    initial = record.read_bytes()
    _record_effective_prior(tmp_path, moved, 800, library_sha="a" * 64)
    assert record.read_bytes() == initial
    for changed in ("b" * 64, None):
        with pytest.raises(ValueError, match="effective training prior"):
            _record_effective_prior(tmp_path, moved, 800, library_sha=changed)


def test_round_summary_slices_and_matched_in_prior_gap(tmp_path):
    from oci.rounds import report

    runs = {}
    for name, size in (("fm_r01", 800), ("fm_r00", 5000)):
        run = tmp_path / name
        run.mkdir()
        (run / "metrics.jsonl").write_text(json.dumps({"step": 10, "eval_cate_rmse": 0.3}) + "\n")
        (run / "train_args.json").write_text(json.dumps({
            "args": {"eval_context_size": size},
            "prior": {"continuous_outcome_prob": 0, "survival_outcome_prob": 0},
        }))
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
    extra = [dict(_report_records()[1], cohort_id=f"size{i}", n_ctx=n, cate_rmse=v)
             for i, (n, v) in enumerate(((5000, 0.1), (2780, 5.0), (5370, 8.0)))]
    exact = report.summarize_round(extra, spec, n_boot=20, repo_root=tmp_path)
    assert exact["in_prior_gap"]["fm_r00"]["heldout_cate_rmse"] == 0.1
    assert set(gap) == {"fm_r01"} and gap["fm_r01"]["n_ctx"] == 800
    errors = [r["cate_rmse"] for r in _report_records() if r["method"] == "fm_r01" and r["n_ctx"] == 800
              and report.is_primary(r)]
    assert gap["fm_r01"]["heldout_cate_rmse"] == pytest.approx(math.sqrt(np.mean(np.square(errors))))
    text = report.markdown_round(summary, title="t")
    assert "binary risk differences" in text and "heldout:equity:equity_ses_low" in text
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
    # Every registered baseline suite uses the featurizer its grid suite tunes on (prereg checks it too).
    grid = json.loads((REPO / provenance.TUNING_GRID).read_text())
    suites = provenance.grid_settings_suites(grid)
    for entry in methods.HELDOUT_BASELINES:
        suite, _ = suites[entry["spec"]]
        assert provenance.normalized_featurizer(entry["featurizer"]) == \
            provenance.normalized_featurizer(grid["suites"][suite]["featurizer"])


def test_round_summary_records_the_primary_interval_and_both_holm_families():
    from oci.rounds import report

    spec = {"round": 1, "comparators": {"heldout": "causal_forest_explicit"},
            "methods": [{"name": "fm_r01", "kind": "python", "source": "heldout", "role": "model", "round": 1}]}
    summary = report.summarize_round(_report_records(), spec, n_boot=20)
    assert summary["primary_interval"] == "program_level"
    tests = summary["endpoints"]["heldout"]
    assert tests and all({"program_p_holm", "p_holm", "program_ci_low", "ci_low"} <= set(v) for v in tests.values())


# ---------------------------------------------------------------------------
# Designer feedback: exploratory paired differences on shared cohorts


def _hex(i: int) -> str:
    return hashlib.sha256(f"program{i}".encode()).hexdigest()


def _paired_records(*, forest_noise: float = 1.0, pfn_noise: float = 0.2, seed: int = 7) -> list[dict]:
    """Tabular cohorts of 6 specs (2 draws, 2 context sizes each) and heldout cohorts of 3 record programs
    on 3 patient worlds each. Every method's error is its noise times one shared draw per cohort, so the
    sign of each paired difference is the same on every cohort."""

    from oci.evaluation.cate_metrics import (
        CohortPrediction,
        CohortTruth,
        cohort_metrics,
    )

    rng = np.random.default_rng(seed)
    out = []

    def add(cohort, corpus, dgp, methods, labels):
        true, error = rng.normal(size=30), rng.normal(size=30)
        for method, noise in methods:
            pred = CohortPrediction(cohort, method, true + noise * error, corpus_id=corpus, dgp_id=dgp)
            record = cohort_metrics(pred, CohortTruth(cohort, true))
            record.update(estimand="true_ite", dgp_cell="primary", **labels)
            out.append(record)

    tabular = (("pfn_r02", pfn_noise), ("pfn_r01", 0.6), ("causal_forest_raw_x", forest_noise))
    for spec in range(6):
        for draw in range(2):
            for n_ctx in (40, 120):
                add(f"tabular/val/s{spec}/d{draw}/n{n_ctx}", f"s{spec}", f"s{spec}/d{draw}", tabular,
                    {"generator": "tabular", "n_ctx": n_ctx, "dgp_tag": "interaction" if spec < 3 else "threshold-rule",
                     "dgp_dl_bucket": "dl_mid", "dgp_p_bucket": "p_le_5"})
    records = (("mm_r02", pfn_noise), ("mm_r01", 0.6), ("causal_forest_explicit", forest_noise))
    for program in range(3):
        for world in range(3):
            for n_ctx in (200, 800):
                corpus = f"validation/longitudinal/w{world}"
                dgp = f"{corpus}/r02_{_hex(program)[:12]}_d00"
                add(f"{dgp}/n{n_ctx}", corpus, dgp, records,
                    {"generator": "longitudinal", "n_ctx": n_ctx, "dgp_draw_source": "program",
                     "dgp_program_sha256": _hex(program), "dgp_tag": "interaction"})
    return out


def _paired_spec(round_number: int = 2) -> dict:
    entries = [{"name": "baselines_raw_x", "kind": "baselines", "source": "tabular", "role": "baseline"}]
    for fm, source, prefix in (("tabular_pfn", "tabular", "pfn"), ("mm", "heldout", "mm")):
        for r in ([2, 1] if round_number == 2 else [1]):
            entries.append({"name": f"{prefix}_r{r:02d}", "kind": "python", "source": source, "role": "model",
                            "fm": fm, "round": r})
    return {"round": round_number, "comparators": dict(methods.COMPARATORS), "methods": entries}


def test_paired_differences_signs_programs_and_progress():
    from oci.rounds import report

    spec = _paired_spec()
    weak = report.summarize_round(_paired_records(forest_noise=1.0), spec, n_boot=200, label="prior_round_02_test")
    strong = report.summarize_round(_paired_records(forest_noise=0.05), spec, n_boot=200, label="prior_round_02_test")
    paired = weak["paired_differences"]
    assert {"tabular", "tabular:tag:interaction", "tabular:dl:dl_mid", "tabular:p:p_le_5", "tabular:n:40",
            "heldout", "heldout:tag:interaction", "heldout:n:200"} <= set(paired)
    assert not any(k.split(":")[1] in ("gen", "arm", "draw", "mech", "cell", "equity")
                   for k in paired if k.count(":") == 2)
    # Paired interval signs: a forest worse on every cohort gives a negative difference, a better one a positive.
    forest = "forest_rmse:pfn_r02-causal_forest_raw_x"
    assert paired["tabular"][forest]["mean"] < 0 and paired["tabular"][forest]["program_ci_high"] < 0
    stronger = strong["paired_differences"]["tabular"][forest]
    assert stronger["mean"] > 0 and stronger["program_ci_low"] > 0
    g1, g2 = paired["tabular"]["G1:pfn_r02-pfn_r01"], paired["tabular"]["G2:pfn_r02-pfn_r01"]
    assert g1["mean"] > 0 and g1["program_ci_low"] > 0 and g2["mean"] < 0 and g2["program_ci_high"] < 0
    # The source group's G1 and G2 are the pre-registered endpoints' estimates and intervals.
    endpoint = weak["endpoints"]["tabular"]["G2:pfn_r02-pfn_r01"]
    assert (g2["mean"], g2["program_ci_low"]) == (endpoint["mean"], endpoint["program_ci_low"])
    # A stronger forest with identical PFN predictions leaves G1 and G2 unchanged.
    for group, diffs in paired.items():
        for key in diffs:
            if key.startswith(("G1:", "G2:")):
                assert strong["paired_differences"][group][key] == diffs[key], (group, key)
    # Independent programs: specs and record programs once each, whatever their draws, worlds, and sizes.
    assert paired["tabular"][forest]["independent_programs"] == 6 and not paired["tabular"][forest]["too_small"]
    assert paired["tabular:n:40"][forest]["independent_programs"] == 6
    small = paired["tabular:tag:interaction"][forest]
    assert small["independent_programs"] == 3 and small["too_small"] and small["cohorts"] == 12
    held = paired["heldout"]["forest_rmse:mm_r02-causal_forest_explicit"]
    assert held["cohorts"] == 18 and held["programs"] == 3 and held["independent_programs"] == 3
    assert held["too_small"] and held["program_ci_low"] is not None
    # The reserve's summary carries none.
    assert "paired_differences" not in report.summarize_round(_paired_records(), spec, n_boot=50,
                                                              paired_differences=False)


def _feedback_sections(text: str) -> dict[str, str]:
    return {part.split("\n", 1)[0]: part for part in text.split("\n## ")[1:]}


def test_designer_feedback_separates_the_update_input_from_validation():
    from oci.rounds import report

    spec = _paired_spec()
    test = report.summarize_round(_paired_records(seed=11), spec, n_boot=100, label="prior_round_02_test")
    texts = []
    for pfn_noise in (0.2, 0.9):  # validation scores change, the test split does not
        val = report.summarize_round(_paired_records(pfn_noise=pfn_noise), spec, n_boot=100,
                                     label="prior_round_02_val")
        reserve = dict(test, label="prior_reserve_round_02")
        texts.append(report.feedback_markdown(2, [("val", val), ("test (unsealed)", test), ("reserve", reserve)],
                                              spec, audience="designer"))
    first, second = (_feedback_sections(t) for t in texts)
    assert set(first) == {"val", "test (unsealed)"}  # the reserve is never shown
    assert first["val"] != second["val"] and first["test (unsealed)"] == second["test (unsealed)"]
    assert report.UPDATE_INPUT_NOTE in first["test (unsealed)"] and report.VALIDATION_NOTE in first["val"]
    assert report.UPDATE_INPUT_NOTE not in first["val"]
    table = first["test (unsealed)"]
    assert "### Paired differences (exploratory)" in table and "| heldout | forest_rmse:mm_r02-causal_forest_explicit" in table
    row = next(line for line in table.splitlines() if line.startswith("| tabular:tag:interaction | forest_rmse:"))
    assert "too small to weigh" in row
    row = next(line for line in table.splitlines() if line.startswith("| tabular | forest_rmse:"))
    assert "too small" not in row and "| 24 | 6 |" in row
    assert "no previous checkpoint" not in table.lower() and "| tabular | G1:pfn_r02-pfn_r01 |" in table
    assert not re.search(r"\b[0-9a-f]{12,}\b", texts[0])  # no program hashes or cohort identifiers
    # The challenger's feedback is unchanged: no labels, paired differences, or reserve.
    challenger = report.feedback_markdown(2, [("val", val), ("test (unsealed)", test)], spec, audience="challenger")
    for absent in ("Paired differences", "update rule", "forest_rmse", "G1:", "exploratory"):
        assert absent not in challenger


def test_round_one_feedback_has_no_progress_comparison():
    from oci.rounds import report

    spec = _paired_spec(round_number=1)
    rows = [r for r in _paired_records() if not r["method"].endswith("_r02")]
    summary = report.summarize_round(rows, spec, n_boot=50, label="prior_round_01_test")
    assert all(not k.startswith(("G1:", "G2:")) for diffs in summary["paired_differences"].values() for k in diffs)
    assert "forest_rmse:pfn_r01-causal_forest_raw_x" in summary["paired_differences"]["tabular"]
    text = report.feedback_markdown(1, [("test (unsealed)", summary)], spec, audience="designer")
    assert "Round 1 has no previous checkpoint, so there is no progress comparison" in text
    legacy = {k: v for k, v in summary.items() if k != "paired_differences"}
    assert "Not computed for this split" in report.feedback_markdown(1, [("test (unsealed)", legacy)], spec)


# ---------------------------------------------------------------------------
# Provenance of the tuned baseline settings


HELDOUT_SETTINGS = {"text_stream": "benchmarks/prior_rounds/baseline_hparams_text_stream.json",
                    "explicit_multimodal": "benchmarks/prior_rounds/baseline_hparams_explicit.json"}
RAW_X_SETTINGS = "benchmarks/prior_rounds/baseline_hparams_raw_x.json"  # the interim file the grid names


def raw_x_settings(round_number: int) -> str:
    return f"benchmarks/prior_rounds/baseline_hparams_raw_x_round_{round_number:02d}.json"


def write_validation_arm(root: Path, *, program_draw: bool = False, supplement_draw: bool = False,
                         designed_label: bytes = b"labels-d00") -> str:
    """A minimal heldout_bench validation export (one corpus, one scheduled designed draw; optionally one
    program draw as add-draws appends it, and one designed supplement draw after the grid's 12 scheduled
    draws); returns the manifest's SHA-256."""

    arm = root / "validation"
    base = arm / "longitudinal" / "v01"
    (base / "labels").mkdir(parents=True, exist_ok=True)
    draws = [{"dgp": "d00", "cohorts": [{"n_ctx": 2, "context_ids": ["p1", "p2"]}]}]
    (base / "labels" / "d00.parquet").write_bytes(designed_label)
    program = "r02_0123456789ab_d00"
    if program_draw:
        draws.append({"dgp": program, "draw_source": "program", "cohorts": [{"n_ctx": 2, "context_ids": ["p3", "p4"]}]})
        (base / "labels" / f"{program}.parquet").write_bytes(b"labels-program")
    elif (base / "labels" / f"{program}.parquet").exists():
        (base / "labels" / f"{program}.parquet").unlink()
    if supplement_draw:
        draws.append({"dgp": "d12", "cohorts": [{"n_ctx": 2, "context_ids": ["p5", "p6"]}]})
        (base / "labels" / "d12.parquet").write_bytes(b"labels-d12")
    elif (base / "labels" / "d12.parquet").exists():
        (base / "labels" / "d12.parquet").unlink()
    (base / "episodes.json").write_text(json.dumps({"generator": "longitudinal", "corpus": "v01",
                                                    "query_ids": ["q1", "q2"], "draws": draws}))
    (base / "corpus.json").write_text(json.dumps({"generator": "longitudinal", "corpus": "v01", "draws": len(draws)}))
    (base / "patients.parquet").write_bytes(b"patients")
    (base / "context.json").write_text("{}")
    files = {str(path.relative_to(arm)): {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                          "bytes": path.stat().st_size}
             for path in sorted(arm.rglob("*")) if path.is_file() and path.name != "manifest.json"}
    manifest = {"schema_version": "heldout_bench_export_v1", "arm": "validation",
                "corpora": [{"generator": "longitudinal", "corpus": "v01"}], "files": files}
    (arm / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))
    return hashlib.sha256((arm / "manifest.json").read_bytes()).hexdigest()


def write_val_tabular(env: RoundsEnv, round_number: int, treat_rate: float) -> None:
    from oci.rounds.tabular import generate_tabular

    spec = tabular_spec(3, treat_rate=treat_rate)
    record = {"spec_sha256": cp.program_sha256(spec), "kind": "tabular", "tag": "interaction", "dl_bucket": "x",
              "p": heldout.feature_count(cp.canonicalize(spec)), "p_bucket": "p", "spec": spec, "plugins": False}
    split = env.split_dir(round_number, "val")
    generate_tabular([record], input_dir=split / "tabular", oracle_dir=split / "tabular_oracle", entropy="e" * 64,
                     round_number=round_number, split="val", draws=1,
                     settings={"query_rows": 16, "context_pool": 40, "n_ctx_grid": [20, 40], "min_arm_rows": 2},
                     sealed=False, load_plugins=lambda record: state.plugins_loaded([]))


@pytest.fixture
def tuned(tmp_path):
    """A repository with tuned rounds settings files (round 1's and round 2's raw-X files and the heldout
    suites'), round 1's and round 2's val tabular splits, and the validation arm; ``spec(N)`` is round N's
    methods spec."""

    repo = tmp_path / "repo"
    install_tuning_grid(repo)
    sources = {raw_x_settings(1): RAW_X_SETTINGS, raw_x_settings(2): RAW_X_SETTINGS,
               **{rel: rel for rel in HELDOUT_SETTINGS.values()}}
    for rel, source in sources.items():
        settings = json.loads((REPO / source).read_text())
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(settings, status="validation_tuned"), indent=2))
    env = RoundsEnv(repo_root=repo, heldout_input_root=tmp_path / "heldout")
    write_validation_arm(env.heldout_root)
    write_val_tabular(env, 1, 0.42)
    write_val_tabular(env, 2, 0.37)
    def spec(round_number: int, raw_x: str | None = None) -> dict:
        return {"methods": [{"name": "baselines_raw_x", "kind": "baselines", "source": "tabular",
                             "spec": raw_x or raw_x_settings(round_number),
                             "featurizer": {"kind": "python", "factory": "oci.rounds.tabular:raw_featurizer"}},
                            *[dict(e) for e in methods.HELDOUT_BASELINES]]}

    return SimpleNamespace(env=env, repo=repo, spec=spec)


def test_provenance_ties_raw_x_settings_to_this_rounds_val_split(tuned):
    env, spec = tuned.env, tuned.spec
    one, two = raw_x_settings(1), raw_x_settings(2)
    assert provenance.suite_settings_file(RAW_X_SETTINGS, "tabular", 1) == one
    assert provenance.suite_settings_file(HELDOUT_SETTINGS["text_stream"], "heldout", 1) == \
        HELDOUT_SETTINGS["text_stream"]
    for suite, rel in HELDOUT_SETTINGS.items():
        install_provenance(env, suite, "heldout", rel)
    round_one = install_provenance(env, "raw_x", "tabular", one, round_number=1)
    block = provenance.evidence(env, 1, spec(1))
    assert set(block["files"]) == {one, *HELDOUT_SETTINGS.values()}
    assert block["grid"] == provenance.TUNING_GRID and block["files"][one]["round"] == 1
    assert not re.search(r"tabular/val/r0|/n\d+\b", json.dumps(block) + round_one.read_text())  # no cohort ids
    # Neither the interim file nor another round's file is a round's tuned raw-X settings.
    for other in (RAW_X_SETTINGS, two):
        with pytest.raises(RoundsError, match=f"no suite of .* selects {other} for round_01"):
            provenance.evidence(env, 1, spec(1, raw_x=other))
    # Round 2 refuses round 1's raw-X evidence: missing, or copied to round 2's path.
    with pytest.raises(RoundsError, match="no provenance record .*raw_x_round_02.json"):
        provenance.evidence(env, 2, spec(2))
    stale = env.repo_root / provenance.installed_relpath("raw_x", "tabular", 2)
    shutil.copyfile(round_one, stale)
    with pytest.raises(RoundsError, match="names settings_file .*round_01.json.*records round 1.*another val "
                                          "tabular manifest"):
        provenance.evidence(env, 2, spec(2))
    # A fresh round-2 tuning with identical winners (a file of the same content) is accepted.
    install_provenance(env, "raw_x", "tabular", two, round_number=2)
    block2 = provenance.evidence(env, 2, spec(2))
    assert block2["files"][two]["settings_sha256"] == block["files"][one]["settings_sha256"]
    assert block2["files"][two]["manifest_sha256"] != block["files"][one]["manifest_sha256"]
    # Round 2's tuning never replaces the file round 1 pinned.
    assert provenance.evidence(env, 1, spec(1)) == block
    # A record of round 2 whose manifest is not round 2's val manifest is refused.
    install_provenance(env, "raw_x", "tabular", two, round_number=2,
                       manifest_sha256={"tabular_val": "0" * 64})
    with pytest.raises(RoundsError, match="another val tabular manifest than round_02's"):
        provenance.evidence(env, 2, spec(2))


def test_provenance_pins_preprocessing_and_featurizer(tuned):
    env, spec = tuned.env, tuned.spec
    for suite, rel in HELDOUT_SETTINGS.items():
        install_provenance(env, suite, "heldout", rel)
    install_provenance(env, "raw_x", "tabular", raw_x_settings(1), round_number=1)
    block = provenance.evidence(env, 1, spec(1))
    explicit = block["files"][HELDOUT_SETTINGS["explicit_multimodal"]]
    assert explicit["preprocessing"] == "context_preprocessor_v2"
    grid = json.loads((env.repo_root / provenance.TUNING_GRID).read_text())
    assert explicit["featurizer"] == provenance.normalized_featurizer(grid["suites"]["explicit_multimodal"]["featurizer"])
    # A methods entry on other explicit features than the suite was tuned on is refused.
    changed = spec(1)
    entry = next(e for e in changed["methods"] if e["name"] == "baselines_explicit_multimodal")
    entry["featurizer"] = dict(entry["featurizer"], kwargs={"feature_preset": "multimodal_presence_2026-12-09"})
    with pytest.raises(RoundsError, match="baselines_explicit_multimodal uses featurizer .*multimodal_presence_2026"
                                          "-12-09.*not the explicit_multimodal suite's"):
        provenance.evidence(env, 1, changed)
    # A record of a tuning under other baseline preprocessing is refused.
    install_provenance(env, "text_stream", "heldout", HELDOUT_SETTINGS["text_stream"],
                       preprocessing="context_preprocessor_v1")
    with pytest.raises(RoundsError, match="tuned with baseline preprocessing 'context_preprocessor_v1', not "
                                          "context_preprocessor_v2"):
        provenance.evidence(env, 1, spec(1))


def test_provenance_refuses_a_changed_grid_and_substituted_settings(tuned):
    env, repo = tuned.env, tuned.repo
    spec, raw_x = tuned.spec(1), raw_x_settings(1)
    for suite, rel in HELDOUT_SETTINGS.items():
        install_provenance(env, suite, "heldout", rel)
    install_provenance(env, "raw_x", "tabular", raw_x, round_number=1)
    provenance.evidence(env, 1, spec)
    grid = repo / provenance.TUNING_GRID
    original = grid.read_bytes()
    grid.write_bytes(original + b"\n")
    with pytest.raises(RoundsError, match="changed after the tuning"):
        provenance.evidence(env, 1, spec)
    grid.write_bytes(original)
    install_provenance(env, "raw_x", "tabular", raw_x, round_number=1, grid="benchmarks/other_grid.json")
    with pytest.raises(RoundsError, match="tuned with grid 'benchmarks/other_grid.json'"):
        provenance.evidence(env, 1, spec)
    install_provenance(env, "raw_x", "tabular", raw_x, round_number=1)
    settings = repo / raw_x
    substituted = json.loads(settings.read_text())
    substituted["baselines"] = substituted["baselines"][:1]
    settings.write_text(json.dumps(substituted))
    with pytest.raises(RoundsError, match="baseline_hparams_raw_x_round_01.json is not the file the tuning selected"):
        provenance.evidence(env, 1, spec)
    record_path = install_provenance(env, "raw_x", "tabular", raw_x, round_number=1)
    record_path.write_text(json.dumps(dict(json.loads(record_path.read_text()), suite="text_stream")))
    with pytest.raises(RoundsError, match="names suite 'text_stream', not 'raw_x'"):
        provenance.evidence(env, 1, spec)


def test_heldout_suite_provenance_survives_program_draws_but_not_changed_designed_draws(tuned):
    env, spec = tuned.env, tuned.spec(2)
    install_provenance(env, "raw_x", "tabular", raw_x_settings(2), round_number=2)
    for suite, rel in HELDOUT_SETTINGS.items():
        install_provenance(env, suite, "heldout", rel)
    before = write_validation_arm(env.heldout_root)
    block = provenance.evidence(env, 2, spec)
    # Round 2's val record-program draws (and a supplement draw after the schedule) re-finalize the arm
    # manifest; the scheduled designed draws are unchanged.
    after = write_validation_arm(env.heldout_root, program_draw=True, supplement_draw=True)
    assert after != before
    assert provenance.evidence(env, 2, spec) == block  # one-time tuning stays valid
    write_validation_arm(env.heldout_root, program_draw=True, designed_label=b"relabelled")
    with pytest.raises(RoundsError, match="baseline_provenance/text_stream.json was tuned on other designed draws"):
        provenance.evidence(env, 2, spec)
    write_validation_arm(env.heldout_root)
    (env.repo_root / provenance.installed_relpath("explicit_multimodal", "heldout", None)).unlink()
    with pytest.raises(RoundsError, match="baseline_hparams_explicit.json has no provenance record"):
        provenance.evidence(env, 2, spec)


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
    methods.register(env, 1, tabular=round_run(env, tmp / "runs" / "tab"), heldout_methods=[], log=log)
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
    assert report["counts"]["record_coverage_stale"] == 0 and report["counts"]["record_specs_inconsistent"] == 0
    with pytest.raises(RoundsError, match="already generated"):
        heldout.generate(env, 1, "val", log, parts=("heldout",))
    # The coverage record must exist, match the arm, and account for every draw of every compatible corpus;
    # otherwise the split is incomplete and the heldout part may run again.
    coverage_file = heldout.coverage_path(env, 1, "val")
    good = json.loads(coverage_file.read_text())
    sha = next(iter(good["programs"]))
    for edit, message in (
            (lambda c: c["programs"][sha].update(draws_degenerate=c["draws_per_spec"] + 1),
             "do not add up to their coverage record"),
            (lambda c: c["programs"][sha].update(draws_degenerate=0, draws_added=c["draws_per_spec"]),
             "do not add up to their coverage record"),  # draws it reports added are not on the arm
            (lambda c: c.update(corpora=3), "does not match the validation arm's corpora"),
            (lambda c: c.update(draws_per_spec=c["draws_per_spec"] + 1),
             "does not match the validation arm's draws_per_spec"),
            (lambda c: c["programs"].clear(), "1 record specs are not in the program coverage record"),
            (None, "the program coverage record of the validation arm is missing")):
        if edit is None:
            coverage_file.unlink()
        else:
            changed = json.loads(json.dumps(good))
            edit(changed)
            coverage_file.write_text(json.dumps(changed))
        report = heldout.split_completeness(env, 1, "val")
        assert not report["complete"] and any(message in problem for problem in report["problems"]), message
        assert heldout.coverage_stale(env, 1, "val") is (edit is None or "add up" in message or "match" in message)
    coverage_file.write_text(json.dumps(dict(good, corpora=3)))
    assert heldout.generate(env, 1, "val", log, parts=("heldout",))["complete"] is True  # runs add-draws again
    assert json.loads(coverage_file.read_text()) == good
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


def test_context_size_buckets_pool_corpus_sizes_between_grid_sizes():
    from oci.rounds.report import N_CTX_BUCKET_EDGES, annotate, n_ctx_bucket

    program = json.loads((Path(__file__).resolve().parents[1] / "benchmarks/prior_rounds/program.json").read_text())
    assert set(program["tabular"]["n_ctx_grid"]) <= set(N_CTX_BUCKET_EDGES)
    assert [n_ctx_bucket(n) for n in (20, 50, 99, 800, 1999, 2466, 5000, 9999, 13157, 20000)] == [
        20, 50, 99, 800, 2000, 5000, 5000, 10000, 20000, 20000]
    assert n_ctx_bucket(None) is None
    (row,) = annotate([{"generator": "longitudinal", "n_ctx": 7022}])
    assert row["n_bucket"] == 10000 and row["n_ctx"] == 7022


@pytest.mark.parametrize("count", [8, 12])
def test_context_buckets_give_each_world_one_vote(count):
    from heldout_bench.registry import (
        CONTEXT_SIZES,
        POOL_RANGE,
        cohort_sizes_for_pool,
        geometric_pool_sizes,
    )
    from oci.rounds.report import n_ctx_bucket

    top = 0
    for pool in geometric_pool_sizes(count, *POOL_RANGE):
        sizes = cohort_sizes_for_pool(CONTEXT_SIZES, pool)
        buckets = {n_ctx_bucket(n) for n in sizes}
        assert len(buckets) == len(sizes)
        top += 20000 in buckets
    assert top >= 3
