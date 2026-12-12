"""Prior rounds on heldout_bench corpora: program draws (``add-draws``) and the readers.

The arms are the small fake-writer arms of ``tests/test_heldout_bench_program_draws.py``
(module fixtures ``small_registry`` and ``built``); heldout_bench runs in process so the
small registry applies. Nothing reads the real sealed root.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from heldout_bench import cli as bench_cli
from oci.evaluation import sealed
from oci.evaluation.cate_metrics import CohortPrediction
from oci.evaluation.heldout_data import HeldoutInputReader
from oci.rounds import evaluation, heldout, methods, state
from oci.rounds.config import RoundsEnv
from tests.test_heldout_bench_program_draws import (  # noqa: F401 (module fixtures)
    SPEC_CORE,
    SPEC_PRO,
    _write_specs,
    built,
    small_registry,
)
from tests.test_rounds import (
    tabular_spec,
    tiny_tabular_run,
    write_library,
    write_program,
    write_raw_x_settings,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def in_process_bench(args, cwd=None):
    out = io.StringIO()
    with redirect_stdout(out):
        code = bench_cli.main(list(args))
    return SimpleNamespace(returncode=code, stdout=out.getvalue(), stderr="")


class ConstantMethod:
    """A stand-in heldout method: a constant CATE on every query row."""

    def __init__(self, name: str, value: float = 0.0, checkpoint: bool = False) -> None:
        self.name, self.value, self.checkpoint = name, float(value), checkpoint

    def identity(self):
        out = {"kind": "constant", "value": str(self.value)}
        if self.checkpoint:
            out["checkpoint_sha256"] = hashlib.sha256(self.name.encode()).hexdigest()
        return out

    def predict(self, inputs):
        n = len(inputs.query)
        cate = np.full(n, self.value) + 0.001 * np.arange(n)
        return [CohortPrediction(cohort_id=inputs.spec.cohort_id, method=self.name, cate=cate,
                                 mu0=np.full(n, 0.3), mu1=0.3 + cate)]


def make_constant(name: str, **kwargs) -> ConstantMethod:
    return ConstantMethod(name, **kwargs)


@pytest.fixture
def arms(built, tmp_path):  # noqa: F811 (the imported module fixture)
    shutil.copytree(built, tmp_path / "root")
    return tmp_path / "root"


def _ids(reader) -> list[str]:
    return [spec.cohort_id for spec in reader.cohorts()]


def test_single_run_cohort_list_is_unchanged_by_program_draws(arms, tmp_path):
    """sealed_2026-12-09 (and the baseline tuning reader) score designed draws only."""

    inputs = arms / "inputs"
    manifest = inputs / "pilot" / "manifest.json"
    paths = sealed.RunPaths(tier="pilot", run_kind="pilot_check", input_root=inputs, oracle_data=inputs,
                            store=tmp_path / "store", results=tmp_path / "results.json", sealed_root=None)
    before = _ids(HeldoutInputReader(inputs, ["pilot"]))
    before_kind = _ids(sealed.DEFAULT_RUN_KIND.reader(paths))
    manifest_before = _sha(manifest)
    specs = _write_specs(tmp_path / "specs", {"core": SPEC_CORE, "pro": SPEC_PRO})
    args = ["add-draws", "--arm", "pilot", "--specs", str(specs), "--prefix", "r01_", "--input-root", str(inputs)]
    assert in_process_bench(args).returncode == 0
    assert _sha(manifest) != manifest_before  # add-draws re-finalizes the arm manifest
    assert _ids(HeldoutInputReader(inputs, ["pilot"])) == before
    assert _ids(sealed.DEFAULT_RUN_KIND.reader(paths)) == before_kind == before
    with_round = HeldoutInputReader(inputs, ["pilot"], include_prefixes=("r01_",))
    program = [spec for spec in with_round.cohorts() if spec.dgp.startswith("r01_")]
    assert program and set(before) < set(_ids(with_round))
    assert set(_ids(with_round)) == set(before) | {spec.cohort_id for spec in program}
    only = HeldoutInputReader(inputs, ["pilot"], include_prefixes=("r01_",), include_standard=False)
    assert set(_ids(only)) == {spec.cohort_id for spec in program}
    assert _ids(HeldoutInputReader(inputs, ["pilot"], include_prefixes=("r02_",))) == before


def test_designed_inputs_digest_ignores_program_draws_but_not_designed_inputs(arms, tmp_path):
    """The heldout suites' tuning provenance stays valid when a round adds program draws to the arm."""

    from oci.rounds import provenance

    inputs = arms / "inputs"
    manifest = inputs / "pilot" / "manifest.json"
    before = provenance.designed_inputs_sha256(HeldoutInputReader(inputs, ["pilot"]))
    manifest_before = _sha(manifest)
    specs = _write_specs(tmp_path / "specs", {"core": SPEC_CORE, "pro": SPEC_PRO})
    for prefix in ("r01_", "r02_"):
        args = ["add-draws", "--arm", "pilot", "--specs", str(specs), "--prefix", prefix, "--input-root", str(inputs)]
        assert in_process_bench(args).returncode == 0
    assert _sha(manifest) != manifest_before
    with_draws = HeldoutInputReader(inputs, ["pilot"], include_prefixes=("r01_", "r02_"))
    assert any(spec.dgp.startswith("r02_") for spec in with_draws.cohorts())
    assert provenance.designed_inputs_sha256(HeldoutInputReader(inputs, ["pilot"])) == before
    assert provenance.designed_inputs_sha256(with_draws) == before  # program draws are left out either way
    # A designed draw's labels (re-finalized into the manifest) change it.
    reader = HeldoutInputReader(inputs, ["pilot"])
    spec = reader.cohorts()[0]
    labels = inputs / "pilot" / spec.generator / spec.corpus / "labels" / f"{spec.dgp}.parquet"
    frame = reader.labels(spec).reset_index()
    frame["outcome"] = 1.0 - frame["outcome"]
    frame.to_parquet(labels, index=False)
    data = json.loads(manifest.read_text())
    rel = str(labels.relative_to(inputs / "pilot"))
    data["files"][rel] = {"sha256": _sha(labels), "bytes": labels.stat().st_size}
    manifest.write_text(json.dumps(data))
    assert provenance.designed_inputs_sha256(HeldoutInputReader(inputs, ["pilot"])) != before


def test_round_val_scores_program_draws_on_a_heldout_arm(arms, tmp_path, capsys):
    repo = tmp_path / "repo"
    sealed_root = tmp_path / "sealed"
    sealed_root.mkdir()
    (sealed_root / "SEALED").write_text("sealed\n")
    program = write_program(repo, targets={"tabular": 0, "tabular_small_p_min": 0, "small_p_max": 5, "record": 2})
    program["novelty"]["dl_quantile"] = 5
    program["novelty"]["dl_buckets"] = [5, 50, 95]
    program["corpus_pools"]["val"]["arm"] = "pilot"
    (repo / "benchmarks" / "prior_rounds" / "program.json").write_text(json.dumps(program))
    write_library(repo)
    write_raw_x_settings(repo)
    env = RoundsEnv(repo_root=repo, sealed_root=sealed_root, heldout_input_root=arms / "inputs",
                    git=lambda: {"commit": "c0ffee", "dirty": False}, tracked=lambda path: True,
                    heldout_bench=in_process_bench)
    from oci.rounds import cli

    cli.library_freeze(env, 1, sealed.SealedLog(sealed=True))
    for name, spec, tag in (("core", SPEC_CORE, "interaction"), ("pro", SPEC_PRO, "presence-cadence")):
        path = tmp_path / "challenger" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        clean = {k: v for k, v in spec.items() if k != "meta"}
        path.write_text(json.dumps(clean))
        assert heldout.submit(env, 1, kind="record", tag=tag, file=path)["accepted"]
    heldout.close(env, 1, sealed.SealedLog(sealed=True))
    heldout.generate(env, 1, "val", sealed.SealedLog(sealed=True))
    generated = state.last_event(env, "heldout_generated", 1)
    assert generated["heldout_arm"] == "pilot" and generated["heldout_prefix"] == "r01_"
    assert set(generated["heldout_manifest_sha256"]) == {"pilot"}
    val_specs = state.spec_records(env, 1, "val")
    assert len(val_specs) == 1
    assert heldout.require_complete(env, 1, "val")["counts"]["record_specs_covered"] == 1

    model = {"name": "sparse_tabular_causal_pfn_r01", "kind": "python", "source": "heldout", "role": "model",
             "fm": "sparse_tabular_causal_pfn", "round": 1, "checkpoint_sha256": hashlib.sha256(b"m").hexdigest(),
             "factory": "tests.test_rounds_heldout:make_constant", "kwargs": {"value": 0.02, "checkpoint": True}}
    comparator = {"name": "causal_forest_explicit", "kind": "python", "source": "heldout", "role": "baseline",
                  "factory": "tests.test_rounds_heldout:make_constant", "kwargs": {"value": 0.0}}
    methods.register(env, 1, tabular=tiny_tabular_run(tmp_path / "runs" / "tab"), tabular_methods=[],
                     heldout_methods=[model, comparator])
    kind = evaluation.make_kind(env, 1, "val")
    parts = kind.sources()
    assert list(parts) == ["heldout"]
    assert all(spec.dgp.startswith("r01_") for spec in parts["heldout"].cohorts())
    evaluation.evaluate_val(env, 1, sealed.SealedLog(sealed=False), n_boot=30)
    results = json.loads((env.split_dir(1, "val") / "results.json").read_text())
    tag = val_specs[0]["tag"]
    records = [r for r in results["records"] if r.get("estimand") == "true_ite"]
    assert records and all(r["dgp_draw_source"] == "program" for r in records)
    assert {r["dgp_program_sha256"] for r in records} == {val_specs[0]["spec_sha256"]}
    assert {r["dgp_tag"] for r in records} == {tag}
    summary = results["summary"]
    assert f"heldout:tag:{tag}" in summary["groups"]
    assert "E2:sparse_tabular_causal_pfn_r01" in summary["endpoints"]["heldout"]


def test_reserve_record_program_needs_its_own_draws_beside_the_standard_arms(arms, tmp_path, capsys):
    """A mixed reserve: the designed draws of its standard arm never stand in for an assigned record program."""

    repo = tmp_path / "repo"
    sealed_root = tmp_path / "sealed"
    sealed_root.mkdir()
    (sealed_root / "SEALED").write_text("sealed\n")
    program = write_program(repo, reserve_targets={"tabular": 1, "tabular_small_p_min": 1, "record": 1})
    program["novelty"]["dl_quantile"] = 5
    program["novelty"]["dl_buckets"] = [5, 50, 95]
    program["corpus_pools"]["reserve"] = {"arm": "pilot", "standard_arms": ["pilot"]}
    (repo / "benchmarks" / "prior_rounds" / "program.json").write_text(json.dumps(program))
    write_library(repo)
    write_raw_x_settings(repo)
    env = RoundsEnv(repo_root=repo, sealed_root=sealed_root, heldout_input_root=arms / "inputs",
                    git=lambda: {"commit": "c0ffee", "dirty": False}, tracked=lambda path: True,
                    heldout_bench=in_process_bench)
    from oci.rounds import cli

    log = sealed.SealedLog(sealed=True)
    cli.library_freeze(env, 1, log)
    for name, spec, kind in (("core", {k: v for k, v in SPEC_CORE.items() if k != "meta"}, "record"),
                             ("tab", tabular_spec(2, treat_rate=0.43), "tabular")):
        path = tmp_path / "author" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(spec))
        assert heldout.submit(env, None, kind=kind, tag="interaction", file=path)["accepted"]
    heldout.close(env, None, log)

    assert heldout.generate(env, None, "reserve", log, parts=("tabular",))["complete"] is False
    report = heldout.split_completeness(env, None, "reserve")
    assert report["expected_parts"] == ["tabular", "heldout"]
    assert report["counts"]["standard_cohorts_pilot"] > 0 and report["counts"]["tabular_draws"] == 1
    assert report["problems"] == ["the heldout part is not generated (1 record specs)"]

    assert heldout.generate(env, None, "reserve", log, parts=("heldout",))["complete"] is True
    counts = heldout.require_complete(env, None, "reserve")["counts"]
    assert counts["record_specs_covered"] + counts["record_specs_degenerate"] == 1
    assert counts["record_specs_incompatible"] == counts["record_specs_missing"] == 0
    assert counts["record_specs_covered"] == 0 or counts["program_cohorts"] > 0
