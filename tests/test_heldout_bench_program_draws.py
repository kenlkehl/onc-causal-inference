"""Program draws: the documented-column schema and ``add-draws`` over fake-writer arms."""

from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import causal_programs
from heldout_bench import cli as bench_cli
from heldout_bench import registry
from heldout_bench.contexts import CONTEXTS
from heldout_bench.export import (
    ExportError,
    arm_paths,
    derive_partial_modality_corpora,
    finalize_arm,
    generate_corpus,
    verify_arm,
)
from heldout_bench.modalities import (
    LONGITUDINAL_FEATURES,
    PRESENCE_FEATURES,
    PRO_ONLY_FEATURES,
    sample_longitudinal,
    sample_notes_only,
)
from heldout_bench.program_draws import (
    ORACLE_COLUMNS,
    add_program_draws,
    draw_name,
    program_rng,
)
from heldout_bench.program_schema import (
    COLUMN_TYPES,
    all_documented_names,
    documented_columns,
    documented_records,
    generator_columns,
    schema_json,
    schema_markdown,
)
from heldout_bench.schema import LABEL_COLUMNS
from heldout_bench.transport import FakeChatClient, echo_note
from heldout_bench.world import MNAR_VARIABLES

WRITER = {"model": "fake-echo", "served": ["fake-echo"], "family": "fake"}
SMALL_ARMS = {
    "pilot": registry.ArmConfig("pilot", ("cll",), 1, 40, query_size=10, pool_size=24, context_sizes=(12, 24)),
    "test_iid": registry.ArmConfig("test_iid", ("hnscc",), 1, 40, query_size=10, pool_size=24,
                                   context_sizes=(12, 24)),
}
P = "primary"
SHORT_SCHEDULES = {
    ("pilot", "notes_only"): [("V1", P), ("E1", P)],
    ("pilot", "longitudinal"): [("V1", P), ("L1", P)],
    ("pilot", "longitudinal_no_pros"): [("V1", P), ("P3_cross", P)],
    ("pilot", "pros_only"): [("P2_pro_only", P)] * 2,
    ("test_iid", "notes_only"): [("V1", P), ("E2", P)],
    ("test_iid", "longitudinal"): [("V1", P), ("L1", P)],
}
FLOAT = re.compile(r"\d\.\d|NaN|Infinity")  # JSON floats (hex hashes contain no dots)


def _program(requires, treatment, outcome, effect, *, tag, regime="benefit", cell="primary"):
    targets = {"treat_rate": 0.45, "control_risk": 0.3, "regime": regime}
    if regime != "null":
        targets.update({"effect_size": 0.8, "hte_ratio": 0.5})
    return {"schema": "causal_program_v1", "kind": "record", "cell": cell, "requires": requires,
            "treatment": treatment, "outcome": outcome, "effect": effect, "link": "logit", "targets": targets,
            "meta": {"tag": tag, "author": "test"}}


def col(name):
    return {"op": "col", "name": name}


SPEC_CORE = _program(
    ["ecog", "albumin", {"name": "ldh", "heavy_tailed": True}],
    {"op": "wsum", "terms": [{"w": 1.0, "e": col("ecog")}, {"w": -0.5, "e": col("albumin")}]},
    {"op": "add", "args": [col("ecog"), col("ldh")]},
    {"op": "hinge_pos", "q": 0.5, "arg": col("ldh")},
    tag="core_labs")
SPEC_PRO = _program(
    ["pro_dropoff_60d", "has_pro_modality", {"name": "pro_count_180", "heavy_tailed": True}],
    col("pro_dropoff_60d"), col("pro_count_180"),
    {"op": "mul", "args": [col("has_pro_modality"), col("pro_dropoff_60d")]},
    tag="pro_presence", regime="crossover")
SPEC_CLL = _program(
    ["age", "cll.ighv", "cll.rai_stage"],
    col("age"), col("cll.rai_stage"), col("cll.ighv"), tag="cll_ighv", regime="harm")
SPEC_EXTRA = _program(
    ["frailty_count", "ses_barrier_score"],
    col("ses_barrier_score"), col("frailty_count"), {"op": "step", "q": 0.6, "arg": col("frailty_count")},
    tag="frailty_ses")


def _write_specs(directory: Path, specs: dict[str, dict]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name, spec in specs.items():
        (directory / f"{name}.json").write_text(json.dumps(spec), encoding="utf-8")
    return directory


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and "cache" not in p.relative_to(root).parts}


def _generate(arm, generator, paths, entropy):
    index, context, corpus = registry.ARMS[arm].corpora()[0]
    client = FakeChatClient(echo_note, model="fake-echo", cache_dir=paths.request_cache)
    return generate_corpus(arm, generator, index, context, corpus, entropy=entropy, client=client, writer=WRITER,
                           paths=paths, n_simulated=1500)


@pytest.fixture(scope="module")
def small_registry():
    with pytest.MonkeyPatch.context() as mp:
        arms = dict(registry.ARMS)
        arms.update(SMALL_ARMS)
        mp.setattr(registry, "ARMS", arms)
        real = registry.draw_schedule
        mp.setattr(registry, "draw_schedule",
                   lambda arm, generator: list(SHORT_SCHEDULES.get((arm, generator)) or real(arm, generator)))
        yield arms


@pytest.fixture(scope="module")
def built(small_registry, tmp_path_factory):
    """A pilot arm (all four generators) and a test_iid arm (longitudinal and its derived notes_only) rendered
    with the fake writer."""

    root = tmp_path_factory.mktemp("program_draws")
    pilot = arm_paths("pilot", root / "inputs")
    entropy = registry.entropy_for("pilot")
    for generator in registry.RENDERED_GENERATORS:
        _generate("pilot", generator, pilot, entropy)
    index, context, corpus = registry.ARMS["pilot"].corpora()[0]
    derive_partial_modality_corpora("pilot", index, context, corpus, entropy=entropy, paths=pilot, n_simulated=1500)
    finalize_arm(pilot)
    sealed_root = root / "sealed"
    sealed_root.mkdir()
    (sealed_root / "SEALED").write_text("sealed\n")
    test = arm_paths("test_iid", root / "inputs", sealed_root)
    test_entropy = registry.entropy_for("test_iid", sealed_root, create=True)
    _generate("test_iid", "longitudinal", test, test_entropy)
    index, context, corpus = registry.ARMS["test_iid"].corpora()[0]
    derive_partial_modality_corpora("test_iid", index, context, corpus, entropy=test_entropy, paths=test,
                                  n_simulated=1500, derived_generators=("notes_only",))
    finalize_arm(test)
    return root


@pytest.fixture
def arms(built, tmp_path):
    """A private copy of the rendered arms."""

    shutil.copytree(built, tmp_path / "root")
    return tmp_path / "root"


def _run(capsys, *argv) -> tuple[int, list[dict], str]:
    capsys.readouterr()
    code = bench_cli.main(list(argv))
    out = capsys.readouterr().out
    return code, [json.loads(line) for line in out.splitlines() if line.strip()], out


def _add(capsys, root, specs_dir, *extra, arm="pilot", prefix="r01v_"):
    argv = ["add-draws", "--arm", arm, "--specs", str(specs_dir), "--prefix", prefix,
            "--input-root", str(root / "inputs"), *extra]
    return _run(capsys, *argv)


# ---------------------------------------------------------------------------
# Schema


def test_schema_covers_documented_columns_and_excludes_latents(capsys):
    hidden_prefixes = ("latent_", "doc_", "documented_", "true_", "oracle_")
    hidden = {*MNAR_VARIABLES, "patient_index", "is_query", "patient_id", "frailty_index"}
    for generator in registry.GENERATORS:
        names = [c.name for c in generator_columns(generator)]
        assert len(names) == len(set(names))
        assert not [n for n in names if n.startswith(hidden_prefixes) or n in hidden], generator
        assert {c.type for c in generator_columns(generator)} <= set(COLUMN_TYPES)
    notes = {c.name for c in generator_columns("notes_only")}
    longitudinal = {c.name for c in generator_columns("longitudinal")}
    no_pros = {c.name for c in generator_columns("longitudinal_no_pros")}
    pros = {c.name for c in generator_columns("pros_only")}
    assert {"age", "ecog", "crcl", "insurance_tier", "ses_barrier_score", "note_count_180",
            "note_burst_14d"} <= notes
    assert not notes & (set(LONGITUDINAL_FEATURES) | set(PRESENCE_FEATURES) | set(PRO_ONLY_FEATURES)) - {
        "note_count_180", "note_burst_14d"}
    assert pros == set(PRO_ONLY_FEATURES)
    assert notes | set(LONGITUDINAL_FEATURES) | set(PRESENCE_FEATURES) | set(PRO_ONLY_FEATURES) == longitudinal
    assert no_pros == {n for n in longitudinal if not n.startswith("pro_") and n != "has_pro_modality"}
    by_name = {c.name: c for c in generator_columns("longitudinal")}
    assert by_name["ed_visits_90"].heavy_tailed and by_name["days_since_discharge"].heavy_tailed
    assert by_name["ldh"].heavy_tailed and not by_name["age"].heavy_tailed
    assert by_name["insurance_tier"].type == "ordinal"
    # Context columns are namespaced and absent from pros_only.
    assert {c.name for c in documented_columns("pros_only", "hnscc")} == pros
    hnscc = {c.name: c for c in documented_columns("notes_only", "hnscc")}
    assert hnscc["hnscc.p16"].type == "binary" and hnscc["hnscc.t_stage"].type == "ordinal"
    assert hnscc["hnscc.primary_site"].type == "categorical"
    assert "cll.ighv" in all_documented_names() and "latent_frailty" not in all_documented_names()

    data = schema_json()
    assert data["schema"] == "heldout_bench_program_columns_v3"
    assert set(data["generators"]) == set(registry.GENERATORS)
    assert {c["name"] for c in data["generators"]["pros_only"]["columns"]} == pros
    assert set(data["context_columns"]) == set(CONTEXTS)
    assert data["contexts"]["hnscc"]["arms"] == ["validation", "test_iid"]
    entries = [c["requires_entry"] for c in data["generators"]["notes_only"]["columns"]]
    assert {"name": "ldh", "heavy_tailed": True} in entries and "age" in entries

    markdown = schema_markdown()
    for name in all_documented_names():
        assert f"`{name}`" in markdown, name
    for word in ("latent", "P1_burst", "secondary_mnar", "V1", "mechanism class", "pack_years"):
        assert word not in markdown, word
    only = schema_markdown("pros_only")
    assert "`pro_dropoff_60d`" in only and "`age`" not in only and "Disease-feature" not in only

    assert bench_cli.main(["schema", "--json", "--generator", "notes_only"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert set(printed["generators"]) == {"notes_only"}
    assert bench_cli.main(["schema"]) == 0
    assert capsys.readouterr().out.startswith("# Documented columns")


def test_documented_records_encode_sampled_worlds():
    for key, context in CONTEXTS.items():
        notes = sample_notes_only(context, 40, np.random.default_rng(5)).table
        records = documented_records(notes, "notes_only", key)
        assert list(records.columns) == [c.name for c in documented_columns("notes_only", key)]
        assert records.notna().all().all() and all(records[c].dtype == np.float64 for c in records.columns)
        assert set(np.unique(records["insurance_tier"])) <= {0.0, 1.0, 2.0}
    world = sample_longitudinal(CONTEXTS["cll"], 40, np.random.default_rng(6)).table
    allowed_nan = {"days_since_discharge", "pro_fatigue", "pro_pain_mean", "pro_dyspnea_mean", "pro_appetite_mean"}
    for generator in ("longitudinal", "longitudinal_no_pros", "pros_only"):
        records = documented_records(world, generator, "cll")
        assert {c for c in records.columns if records[c].isna().any()} <= allowed_nan
        assert set(np.unique(records.get("cll.ighv", pd.Series([0.0])))) <= {0.0, 1.0}


# ---------------------------------------------------------------------------
# add-draws


def test_add_draws_writes_labels_oracles_and_episodes(arms, tmp_path, capsys):
    specs = _write_specs(tmp_path / "specs", {"core": SPEC_CORE, "pro": SPEC_PRO, "cll": SPEC_CLL})
    shutil.copy(causal_programs.EXAMPLES_DIR / "one_confounder_one_modifier.json", specs / "tabular.json")
    code, lines, out = _add(capsys, arms, specs)
    assert code == 0
    summary = lines[-1]
    assert summary["spec_files"] == 4 and summary["specs_not_record"] == 1 and summary["programs"] == 3
    assert summary["corpora"] == 4 and summary["compatible_pairs"] == 8 and summary["programs_unused"] == 0
    # 16 draws x 2 context sizes; pilot contexts (20 and 40 patients) without both outcome values in
    # each arm are dropped, and a draw left with no usable cohort is degenerate.
    assert summary["draws_added"] + summary["draws_degenerate"] == 16 and summary["draws_added"] >= 12
    # Usability is random on 20- and 40-patient contexts; most cohorts are usable.
    assert summary["cohorts_added"] + summary["cohorts_unusable"] == 32 and summary["cohorts_added"] >= 20
    cohorts_added = summary["cohorts_added"]
    assert summary["manifest_rewritten"] is True
    # Counts and hashes only: no floats, no spec contents.
    assert not FLOAT.search(out)
    for line in lines:
        assert all(isinstance(v, (int, bool, str)) for v in line.values())
    for leaked in ("albumin", "core_labs", "hinge_pos", "pro_presence", "cll.ighv"):
        assert leaked not in out

    paths = arm_paths("pilot", arms / "inputs")
    shas = {name: causal_programs.program_sha256(spec) for name, spec in
            (("core", SPEC_CORE), ("pro", SPEC_PRO), ("cll", SPEC_CLL))}
    expected = {"notes_only": {"core", "cll"}, "longitudinal": {"core", "pro", "cll"},
                "longitudinal_no_pros": {"core", "cll"}, "pros_only": {"pro"}}
    for generator, names in expected.items():
        base = paths.corpus_input(generator, "cll_01")
        episodes = json.loads((base / "episodes.json").read_text())
        query = set(episodes["query_ids"])
        program = [d for d in episodes["draws"] if d.get("draw_source") == "program"]
        # Every expected draw except degenerate ones (no usable context) is present.
        expected_draws = {draw_name("r01v_", shas[n], k) for n in names for k in range(2)}
        assert {d["dgp"] for d in program} <= expected_draws and len(program) >= len(expected_draws) - 2
        assert [d["dgp"] for d in episodes["draws"][:2]] == ["d00", "d01"]  # scheduled draws untouched
        summary = json.loads((base / "corpus.json").read_text())
        assert summary["program_draws"] == len(program) and summary["draws"] == len(episodes["draws"])
        oracle_dir = paths.corpus_oracle(generator, "cll_01")
        world = pd.read_parquet(oracle_dir / "world.parquet")
        pool = sorted(set(world["patient_id"]) - query)
        for draw in program:
            sizes = [c["n_ctx"] for c in draw["cohorts"]]
            assert sizes in ([12, 24], [12], [24])  # unusable contexts are dropped
            ids = [set(c["context_ids"]) for c in draw["cohorts"]]
            assert all(i <= set(pool) and not i & query for i in ids)
            if sizes == [12, 24]:
                assert ids[0] <= ids[1] == set(pool)
            labels = pd.read_parquet(base / "labels" / f"{draw['dgp']}.parquet")
            assert tuple(labels.columns) == LABEL_COLUMNS and sorted(labels["patient_id"]) == pool
            assert set(np.unique(labels["treatment"])) == {0, 1} and labels["outcome"].isin([0, 1]).all()
            oracle = pd.read_parquet(oracle_dir / f"{draw['dgp']}.parquet")
            assert tuple(oracle.columns) == ORACLE_COLUMNS and len(oracle) == len(world)
            assert np.array_equal(oracle["true_ite_identified"], oracle["true_ite"])
            assert oracle["true_in_overlap"].all()
            assert np.allclose(oracle["true_ite"], oracle["true_y1"] - oracle["true_y0"])
            assert oracle["true_prop"].between(0.03, 0.97).all()
            merged = labels.merge(oracle, on="patient_id", suffixes=("", "_oracle"))
            assert (merged["treatment"] == merged["treatment_oracle"]).all()
            assert (merged["outcome"] == merged["outcome_oracle"]).all()
            meta = json.loads((oracle_dir / f"{draw['dgp']}.json").read_text())
            assert meta["mechanism"] == "program" and meta["draw_source"] == "program" and meta["cell"] == "primary"
            assert meta["program_sha256"] in shas.values() and meta["dgp"] == draw["dgp"]
            assert "requires" not in meta and "treatment" not in meta  # never the spec
            if meta["program_sha256"] == shas["core"]:
                assert meta["tag"] == "core_labs" and oracle["true_ite"].mean() < 0  # benefit
            if meta["program_sha256"] == shas["cll"]:
                assert oracle["true_ite"].mean() > 0  # harm
    assert verify_arm(paths)["cohorts"] == 4 * 2 * 2 + cohorts_added


def test_reader_loads_program_cohorts_after_freeze(arms, tmp_path, capsys):
    from oci.evaluation.heldout_data import HeldoutInputReader, load_truths
    from oci.evaluation.sealed_report import mechanism_family

    specs = _write_specs(tmp_path / "specs", {"core": SPEC_CORE, "pro": SPEC_PRO})
    code, lines, _ = _add(capsys, arms, specs)
    assert code == 0
    added = lines[-1]["cohorts_added"]
    # Program draws are excluded unless their prefix is requested.
    assert not any(s.dgp.startswith("r01v_") for s in HeldoutInputReader(arms / "inputs", ["pilot"]).cohorts())
    reader = HeldoutInputReader(arms / "inputs", ["pilot"], include_prefixes=("r01v_",))
    cohorts = reader.cohorts()
    program = [s for s in cohorts if s.dgp.startswith("r01v_")]
    # (core on 3 corpora + pro on 2) x 2 draws x 2 sizes, less the unusable contexts
    assert len(program) == added and added + lines[-1]["cohorts_unusable"] == 5 * 2 * 2
    for spec in program:
        inputs = reader.inputs(spec)
        assert len(inputs.query) == 10 and inputs.n_ctx == spec.n_ctx
        assert set(np.unique(inputs.t_ctx)) == {0.0, 1.0}
        for arm in (0.0, 1.0):  # both outcome values in each arm
            assert set(np.unique(inputs.y_ctx[inputs.t_ctx == arm])) == {0.0, 1.0}
        if spec.generator in ("longitudinal_no_pros", "pros_only"):
            assert spec.cluster_key == "pilot/longitudinal/cll_01"
    reader.freeze()
    bundle = load_truths(arms / "inputs", cohorts, frozen_digest="x", verified_digest="x", reader=reader)
    for spec in program:
        truth = bundle.truths[spec.cohort_id]
        assert len(truth.true_ite) == 10 and np.isfinite(truth.true_ite).all()
        assert spec.cohort_id not in bundle.identified and spec.cohort_id not in bundle.overlap
        meta = bundle.metadata[spec.dgp_key]
        assert meta["mechanism"] == "program" and mechanism_family(meta["mechanism"]) is None
    assert any(spec.cohort_id in masks for masks in bundle.equity_strata.values() for spec in program)


def test_test_arm_oracles_stay_under_the_sealed_root(arms, tmp_path, capsys):
    from oci.evaluation.heldout_data import HeldoutInputReader, load_truths
    from oci.evaluation.tiers import TierViolation

    specs = _write_specs(tmp_path / "specs", {"core": SPEC_CORE, "cll": SPEC_CLL, "pro": SPEC_PRO})
    sealed_root = arms / "sealed"
    # Refused without the sealed root (and with a root lacking the SEALED marker).
    assert _add(capsys, arms, specs, arm="test_iid", prefix="r01t_")[0] == 2
    bare = tmp_path / "bare"
    bare.mkdir()
    assert _add(capsys, arms, specs, "--oracle-root", str(bare), arm="test_iid", prefix="r01t_")[0] == 2
    code, lines, out = _add(capsys, arms, specs, "--oracle-root", str(sealed_root), "--draws-per-spec", "8",
                            arm="test_iid", prefix="r01t_")
    assert code == 0 and not FLOAT.search(out)
    summary = lines[-1]
    # The core program fits the hnscc longitudinal corpus and its derived notes_only corpus; the PRO program
    # fits only the longitudinal one; the cll program fits neither.
    assert summary["corpora"] == 2 and summary["compatible_pairs"] == 3 and summary["programs_unused"] == 1
    assert summary["draws_added"] + summary["draws_degenerate"] == 3 * 8 and summary["draws_added"] >= 1
    n_draws, n_cohorts = summary["draws_added"], summary["cohorts_added"]
    inputs = arms / "inputs" / "test_iid"
    assert (inputs / "SEALED").is_file()
    assert not list(inputs.rglob("oracle")) and not list(inputs.rglob("r01t_*.json"))
    assert len(list(inputs.rglob("labels/r01t_*.parquet"))) == n_draws
    oracle_dirs = [sealed_root / "heldout_2026-12-09" / "test_iid" / generator / "hnscc_01" / "oracle"
                   for generator in ("notes_only", "longitudinal")]
    assert sum(len(list(d.glob("r01t_*.parquet"))) for d in oracle_dirs) == n_draws
    assert sum(len(list(d.glob("r01t_*.json"))) for d in oracle_dirs) == n_draws
    with pytest.raises(TierViolation):
        HeldoutInputReader(arms / "inputs", ["test_iid"])
    reader = HeldoutInputReader(arms / "inputs", ["test_iid"], allow_sealed=True, include_prefixes=("r01t_",))
    cohorts = reader.cohorts()
    assert sum(s.dgp.startswith("r01t_") for s in cohorts) == n_cohorts
    reader.freeze()
    bundle = load_truths(sealed_root / "heldout_2026-12-09", cohorts, frozen_digest="x", verified_digest="x",
                         reader=reader, allow_sealed=True)
    assert all(np.isfinite(bundle.truths[s.cohort_id].true_ite).all() for s in cohorts)


def test_add_draws_is_idempotent_and_adds_only_new_specs(arms, tmp_path, capsys):
    specs = _write_specs(tmp_path / "specs", {"core": SPEC_CORE, "pro": SPEC_PRO})
    code, lines, _ = _add(capsys, arms, specs)
    assert code == 0
    first_added = lines[-1]["draws_added"]
    assert first_added + lines[-1]["draws_degenerate"] == 10
    first = _snapshot(arms)
    code, lines, _ = _add(capsys, arms, specs)
    assert code == 0 and lines[-1]["draws_added"] == 0 and lines[-1]["draws_present"] == first_added
    assert lines[-1]["manifest_rewritten"] is False
    assert _snapshot(arms) == first
    # A renamed copy of a spec with a different tag is the same program (same canonical hash).
    renamed = copy.deepcopy(SPEC_CORE)
    renamed["meta"] = {"tag": "renamed"}
    _write_specs(specs, {"core_copy": renamed, "extra": SPEC_EXTRA})
    code, lines, _ = _add(capsys, arms, specs)
    assert code == 0 and lines[-1]["specs_duplicate"] == 1 and lines[-1]["programs"] == 3
    assert lines[-1]["draws_present"] == first_added
    assert lines[-1]["draws_added"] + lines[-1]["draws_degenerate"] - (10 - first_added) == 3 * 2
    after = _snapshot(arms)
    changed = {name for name in first if after.get(name) != first[name]}
    assert all(name.endswith(("episodes.json", "corpus.json", "manifest.json")) for name in changed), changed
    added = set(after) - set(first)
    extra_sha = causal_programs.program_sha256(SPEC_EXTRA)[:12]
    assert added and all(f"r01v_{extra_sha}_d0" in name for name in added), added
    assert verify_arm(arm_paths("pilot", arms / "inputs"))


def test_seeds_are_deterministic_and_keyed(built, tmp_path, capsys):
    specs = _write_specs(tmp_path / "specs", {"core": SPEC_CORE})
    for name in ("a", "b"):
        shutil.copytree(built, tmp_path / name)
        assert _add(capsys, tmp_path / name, specs)[0] == 0
    sha = causal_programs.program_sha256(SPEC_CORE)
    labels_dir = Path("inputs/pilot")

    def written(root: Path, prefix: str) -> list[Path]:
        # Degenerate draws (no usable cohort in a small pilot corpus) write no labels.
        return sorted((root / labels_dir).glob(f"*/*/labels/{prefix}{sha[:12]}_d*.parquet"))

    first = written(tmp_path / "a", "r01v_")
    assert first and [p.relative_to(tmp_path / "a") for p in first] == [
        p.relative_to(tmp_path / "b") for p in written(tmp_path / "b", "r01v_")]
    assert _snapshot(tmp_path / "a") == _snapshot(tmp_path / "b")
    # Another prefix gives other names and other labels; so does another draw index.
    assert _add(capsys, tmp_path / "a", specs, prefix="r02v_")[0] == 0
    other = written(tmp_path / "a", "r02v_")
    assert other
    for path in other:
        twin = path.with_name(path.name.replace("r02v_", "r01v_"))
        if twin.is_file():
            assert not pd.read_parquet(path)["treatment"].equals(pd.read_parquet(twin)["treatment"])
    assert any(path.with_name(path.name.replace("r02v_", "r01v_")).is_file() for path in other)
    pairs = [(p, p.with_name(p.name.replace("_d00", "_d01"))) for p in first if p.name.endswith("_d00.parquet")]
    pairs = [(a, b) for a, b in pairs if b.is_file()]
    assert pairs
    for d0, d1 in pairs:
        assert not pd.read_parquet(d0)["treatment"].equals(pd.read_parquet(d1)["treatment"])
    # Every seed component changes the stream.
    args = {"entropy": 7, "arm": "pilot", "generator": "notes_only", "corpus_index": 0, "purpose": "program_labels",
            "prefix": "r01v_", "sha256": sha, "draw": 0}
    ref = program_rng(**args).random(4)
    assert np.array_equal(ref, program_rng(**args).random(4))
    for key, value in (("entropy", 8), ("arm", "validation"), ("generator", "longitudinal"), ("corpus_index", 1),
                       ("purpose", "program_context"), ("prefix", "r02v_"), ("sha256", "0" * 64), ("draw", 1)):
        assert not np.array_equal(ref, program_rng(**{**args, key: value}).random(4)), key


def test_refusals(arms, tmp_path, capsys):
    before = _snapshot(arms)
    latent = _program(["latent_frailty", "age"], col("age"), col("age"), col("latent_frailty"), tag="bad")
    secondary = _program(["age", "ecog"], col("age"), col("ecog"), col("ecog"), tag="sec",
                         cell="secondary_latent")
    broken = copy.deepcopy(SPEC_CORE)
    broken["treatment"] = {"op": "no_such_op", "arg": col("ecog")}
    for name, spec in (("latent", latent), ("secondary", secondary), ("broken", broken)):
        specs = _write_specs(tmp_path / name, {"core": SPEC_CORE, name: spec})
        code, _, out = _add(capsys, arms, specs)
        assert code == 2 and out == "", name
    (tmp_path / "notjson").mkdir()
    (tmp_path / "notjson" / "x.json").write_text("{not json")
    assert _add(capsys, arms, tmp_path / "notjson")[0] == 2
    good = _write_specs(tmp_path / "good", {"core": SPEC_CORE})
    assert _add(capsys, arms, good, prefix="../x")[0] == 2
    assert _add(capsys, arms, good, prefix="")[0] == 2
    assert _add(capsys, arms, good, arm="validation")[0] == 2  # no rendered corpora
    assert _add(capsys, arms, good, "--generators", "notes_only,bogus")[0] == 2
    assert _snapshot(arms) == before
    # An empty arm root is refused too.
    empty = tmp_path / "empty"
    with pytest.raises(ExportError):
        add_program_draws("pilot", specs_dir=good, prefix="r01v_", input_root=empty)


def test_generators_filter_and_plugins(arms, tmp_path, capsys):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "cubes.py").write_text(
        "print('noisy plugin output 1.5')\n"
        "from causal_programs.expr import OpSpec\n"
        "OPS_EXTRA = {'cube': OpSpec('cube', 1, (), lambda z: z ** 3, 'cube of the argument')}\n")
    spec = _program(["ecog", "albumin"], col("ecog"), col("albumin"),
                    {"op": "plugin.cubes.cube", "arg": col("albumin")}, tag="plugin_spec")
    specs = _write_specs(tmp_path / "specs", {"plug": spec})
    assert _add(capsys, arms, specs)[0] == 2  # the plugin op is unknown without --plugins
    code, lines, out = _add(capsys, arms, specs, "--plugins", str(plugins), "--generators", "notes_only")
    assert code == 0 and "noisy" not in out and not FLOAT.search(out)
    assert lines[-1]["corpora"] == 1 and lines[-1]["plugin_ops"] == 1
    assert lines[-1]["draws_added"] + lines[-1]["draws_degenerate"] == 2 and lines[-1]["draws_added"] >= 1
    assert "plugin.cubes.cube" not in causal_programs.OPS  # unloaded afterwards


def test_add_draws_coverage_record_accounts_for_every_program(arms, tmp_path, capsys):
    """``--coverage`` records each program's compatible corpora and draws, so a program with no
    compatible corpus (an hnscc column on the cll pilot) cannot disappear silently."""

    spec_hnscc = _program(["age", "hnscc.p16"], col("age"), col("hnscc.p16"), col("hnscc.p16"), tag="hnscc_p16")
    specs = _write_specs(tmp_path / "specs", {"core": SPEC_CORE, "pro": SPEC_PRO, "hnscc": spec_hnscc})
    coverage = tmp_path / "coverage" / "val.json"
    code, lines, out = _add(capsys, arms, specs, "--coverage", str(coverage))
    assert code == 0
    summary = lines[-1]
    record = json.loads(coverage.read_text())
    assert record["schema"] == "oci_program_draw_coverage_v1" and record["prefix"] == "r01v_"
    shas = {name: causal_programs.program_sha256(spec)
            for name, spec in (("core", SPEC_CORE), ("pro", SPEC_PRO), ("hnscc", spec_hnscc))}
    programs = record["programs"]
    assert set(programs) == set(shas.values())
    assert programs[shas["hnscc"]] == {"compatible_corpora": 0, "draws_added": 0, "draws_present": 0,
                                       "draws_degenerate": 0, "cohorts_added": 0}
    assert programs[shas["core"]]["compatible_corpora"] == 3 and programs[shas["pro"]]["compatible_corpora"] == 2
    assert summary["programs_unused"] == 1
    assert summary["programs_degenerate"] == sum(
        1 for p in programs.values() if p["compatible_corpora"] and not p["draws_added"] and not p["draws_present"])
    for key in ("draws_added", "draws_present", "draws_degenerate", "cohorts_added"):
        assert sum(p[key] for p in programs.values()) == summary[key]
    for p in programs.values():
        assert p["draws_added"] + p["draws_present"] + p["draws_degenerate"] == 2 * p["compatible_corpora"]
    assert shas["core"] not in out  # program hashes stay in the coverage file
    # A second run finds every usable draw present; the record says so.
    code, lines, _ = _add(capsys, arms, specs, "--coverage", str(coverage))
    again = json.loads(coverage.read_text())["programs"]
    assert code == 0 and lines[-1]["draws_added"] == 0
    for sha, p in programs.items():
        assert again[sha]["draws_present"] == p["draws_added"] + p["draws_present"]
