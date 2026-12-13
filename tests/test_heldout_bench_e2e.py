"""End to end: heldout_bench export with a fake writer -> HeldoutInputReader -> sealed evaluator."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from heldout_bench import cli as bench_cli
from heldout_bench import export, registry
from heldout_bench.export import (
    ExportError,
    arm_paths,
    derive_partial_modality_corpora,
    finalize_arm,
    generate_corpus,
    verify_arm,
)
from heldout_bench.transport import FakeChatClient, echo_note
from oci.evaluation import sealed
from oci.evaluation.cate_metrics import CohortPrediction
from oci.evaluation.heldout_data import HeldoutInputReader, INPUT_COLUMNS
from oci.evaluation.tiers import TierViolation

WRITER = {"model": "fake-echo", "served": ["fake-echo"], "family": "fake"}


class ArmMeanMethod:
    """Constant CATE = treated minus control outcome rate of the context."""

    def __init__(self, name: str):
        self.name = name

    def identity(self):
        return {"kind": "arm_mean_test", "format_version": 1}

    def predict(self, inputs):
        t, y = inputs.t_ctx, inputs.y_ctx
        mu1, mu0 = y[t == 1].mean(), y[t == 0].mean()
        n = len(inputs.query)
        return [CohortPrediction(cohort_id=inputs.spec.cohort_id, method=self.name, cate=np.full(n, mu1 - mu0),
                                 mu0=np.full(n, mu0), mu1=np.full(n, mu1))]


def make_arm_mean(name: str) -> ArmMeanMethod:
    return ArmMeanMethod(name)


@pytest.fixture
def small_arms(monkeypatch):
    arms = dict(registry.ARMS)
    arms["pilot"] = registry.ArmConfig("pilot", ("cll",), 1, 40, query_size=10, pool_size=24,
                                       context_sizes=(12, 24))
    arms["test_iid"] = registry.ArmConfig("test_iid", ("hnscc",), 1, 40, query_size=10, pool_size=24,
                                          context_sizes=(12, 24))
    monkeypatch.setattr(registry, "ARMS", arms)
    return arms


def _generate(arm, generator, paths, entropy, cache):
    index, context, corpus = registry.ARMS[arm].corpora()[0]
    client = FakeChatClient(echo_note, model="fake-echo", cache_dir=cache)
    return generate_corpus(arm, generator, index, context, corpus, entropy=entropy, client=client, writer=WRITER,
                           paths=paths, n_simulated=4000)


def test_pilot_export_reader_and_sealed_evaluator(small_arms, tmp_path, capsys):
    paths = arm_paths("pilot", tmp_path / "inputs")
    entropy = registry.entropy_for("pilot")
    for generator in registry.RENDERED_GENERATORS:
        summary = _generate("pilot", generator, paths, entropy, paths.request_cache)
        assert summary["patients_kept"] >= 34 and summary["draws"] == 4
    index, context, corpus = registry.ARMS["pilot"].corpora()[0]
    derived = derive_partial_modality_corpora("pilot", index, context, corpus, entropy=entropy, paths=paths,
                                              n_simulated=4000)
    assert [d["generator"] for d in derived] == ["notes_only", "longitudinal_no_pros", "pros_only"]
    assert all(d["derived_from"] == "longitudinal/cll_01" for d in derived)
    with pytest.raises(ExportError, match="derived"):
        _generate("pilot", "notes_only", paths, entropy, paths.request_cache)
    manifest = finalize_arm(paths)
    assert not any("oracle" in name for name in manifest["files"])
    assert verify_arm(paths)["cohorts"] == 4 * 4 * 2
    # The report covers the rendered corpus only, with its word summary.
    capsys.readouterr()
    assert bench_cli.main(["report", "--arm", "pilot", "--input-root", str(tmp_path / "inputs")]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert [line["corpus"] for line in lines] == ["longitudinal/cll_01"]
    assert lines[0]["words_per_kept_patient"]["median"] > 0 and 0 < lines[0]["llm_word_share"] < 1
    assert "telephone" in lines[0]["words_by_note_type"] or "portal" in lines[0]["words_by_note_type"]

    reader = HeldoutInputReader(tmp_path / "inputs", ["pilot"])
    specs = reader.cohorts()
    assert len(specs) == 32
    for spec in specs:
        inputs = reader.inputs(spec)
        assert set(inputs.patients.columns) <= set(INPUT_COLUMNS)
        assert len(inputs.query) == 10 and inputs.n_ctx == spec.n_ctx
        assert set(np.unique(inputs.t_ctx)) == {0.0, 1.0}
        frame = inputs.patients
        if spec.generator == "pros_only":
            assert (frame["clinical_text"] == "").all()
            assert all(len(v) == 0 for v in frame["labs"])
            assert all(len(v) == 0 for v in frame["notes"])
        else:
            assert frame["clinical_text"].str.contains(r"\[Day -\d+\]").all()
        if spec.generator in ("longitudinal", "longitudinal_no_pros"):
            assert all(len(v) > 0 for v in frame["labs"])
        else:
            assert all(len(v) == 0 for v in frame["labs"])
        if spec.generator == "longitudinal_no_pros":
            assert all(len(v) == 0 for v in frame["pros"])
    # notes_only carries the longitudinal corpus's notes and no structured modality.
    notes = pq.read_table(paths.corpus_input("notes_only", "cll_01") / "patients.parquet").to_pylist()
    full = {r["patient_id"]: r for r in
            pq.read_table(paths.corpus_input("longitudinal", "cll_01") / "patients.parquet").to_pylist()}
    for row in notes:
        assert row["clinical_text"] == full[row["patient_id"]]["clinical_text"]
        assert row["notes"] == full[row["patient_id"]]["notes"]
        assert not any(row[k] for k in ("labs", "encounters", "vitals", "pros"))
    # Rerunning a finished corpus is a no-op; the same request cache gives identical files.
    before = (paths.corpus_input("notes_only", "cll_01") / "patients.parquet").read_bytes()
    _generate("pilot", "longitudinal", paths, entropy, paths.request_cache)
    derive_partial_modality_corpora("pilot", index, context, corpus, entropy=entropy, paths=paths, n_simulated=4000)
    assert (paths.corpus_input("notes_only", "cll_01") / "patients.parquet").read_bytes() == before

    methods = tmp_path / "methods.json"
    methods.write_text(json.dumps({
        "schema_version": sealed.METHODS_SCHEMA, "primary_comparator": "arm_mean",
        "methods": [{"name": "arm_mean", "kind": "python", "factory": "tests.test_heldout_bench_e2e:make_arm_mean",
                     "role": "baseline"}],
    }))
    code = sealed.main(["run", "--tier", "pilot", "--run-kind", "dry", "--methods", str(methods),
                        "--input-root", str(tmp_path / "inputs"), "--out", str(tmp_path / "eval"),
                        "--n-boot", "50"])
    assert code == 0
    results = json.loads((tmp_path / "eval" / "results.json").read_text())
    assert results

    target = paths.corpus_input("longitudinal", "cll_01") / "patients.parquet"
    target.write_bytes(target.read_bytes() + b"x")
    with pytest.raises(ExportError):
        verify_arm(paths)


def test_test_arm_keeps_oracle_and_cache_under_the_sealed_root(small_arms, tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    sealed_root = tmp_path / "sealed"
    sealed_root.mkdir()
    with pytest.raises(ExportError):
        arm_paths("test_iid", inputs, sealed_root)
    (sealed_root / "SEALED").write_text("x")
    paths = arm_paths("test_iid", inputs, sealed_root)
    assert sealed_root.resolve() in paths.oracle_dir.parents and sealed_root.resolve() in paths.cache_dir.parents
    entropy = registry.entropy_for("test_iid", paths.sealed_root, create=True)
    summary = _generate("test_iid", "longitudinal", paths, entropy, paths.request_cache)
    assert summary["draws"] == len(registry.draw_schedule("test_iid", "longitudinal"))
    finalize_arm(paths)
    assert (inputs / "test_iid" / "SEALED").is_file()
    assert not list((inputs / "test_iid").rglob("oracle"))
    assert list(paths.oracle_dir.rglob("d00.parquet")) and list(paths.request_cache.rglob("*.json"))
    oracle = pd.read_parquet(next(paths.oracle_dir.rglob("d00.parquet")))
    assert {"true_ite", "true_ite_identified", "true_in_overlap", "true_prop"} <= set(oracle.columns)
    with pytest.raises(TierViolation):
        HeldoutInputReader(inputs, ["test_iid"])
    assert HeldoutInputReader(inputs, ["test_iid"], allow_sealed=True).cohorts()

    # The CLI refuses the fake writer for test arms and for the default root, and test
    # generation without a matching freeze record.
    monkeypatch.setattr(export, "FREEZE_PATH", tmp_path / "FREEZE.json")
    base = ["generate", "--arm", "test_iid", "--sealed-root", str(sealed_root), "--input-root", str(inputs),
            "--fake-writer", "--quiet"]
    assert bench_cli.main(base) == 2
    assert bench_cli.main(["generate", "--arm", "pilot", "--fake-writer", "--quiet"]) == 2
    with pytest.raises(ExportError):
        export.verify_freeze()
    record = export.write_freeze()
    assert export.verify_freeze() == record
    monkeypatch.setattr(export, "code_tree_sha256", lambda: "0" * 64)
    with pytest.raises(ExportError):
        export.verify_freeze()


def test_supplement_draws_append_without_touching_scheduled_draws(small_arms, tmp_path, monkeypatch):
    def snapshot(root):
        out = {}
        for path in sorted(root.rglob("*")):
            if path.is_file() and "cache" not in path.parts:
                out[str(path.relative_to(root))] = path.read_bytes()
        return out

    paths = arm_paths("pilot", tmp_path / "inputs")
    entropy = registry.entropy_for("pilot")
    cache = tmp_path / "cache"
    index, context, corpus = registry.ARMS["pilot"].corpora()[0]
    for generator in registry.RENDERED_GENERATORS:
        _generate("pilot", generator, paths, entropy, cache)
    derive_partial_modality_corpora("pilot", index, context, corpus, entropy=entropy, paths=paths, n_simulated=1500,
                                  derived_generators=("notes_only",))
    before = snapshot(tmp_path / "inputs")
    monkeypatch.setattr(registry, "SUPPLEMENT_DRAWS", {
        ("pilot", "notes_only"): (("V", "secondary_positivity"),),
        ("pilot", "longitudinal"): (("V", "secondary_mnar"),),
    })
    args = ["supplement", "--arm", "pilot", "--input-root", str(tmp_path / "inputs"), "--n-simulated", "1500"]
    assert bench_cli.main(args) == 0
    after = snapshot(tmp_path / "inputs")
    changed = {name for name in before if after.get(name) != before[name]}
    assert all(name.endswith(("episodes.json", "corpus.json")) for name in changed), changed
    added = sorted(set(after) - set(before))
    assert added and all("/d04." in name or "/d04.parquet" in name for name in added), added
    for generator, cell in (("notes_only", "secondary_positivity"), ("longitudinal", "secondary_mnar")):
        episodes = json.loads((paths.corpus_input(generator, "cll_01") / "episodes.json").read_text())
        assert [d["dgp"] for d in episodes["draws"]] == ["d00", "d01", "d02", "d03", "d04"]
        meta = json.loads((paths.corpus_oracle(generator, "cll_01") / "d04.json").read_text())
        assert meta["cell"] == cell
    oracle = pd.read_parquet(paths.corpus_oracle("notes_only", "cll_01") / "d04.parquet")
    assert not oracle["true_in_overlap"].all()
    oracle = pd.read_parquet(paths.corpus_oracle("longitudinal", "cll_01") / "d04.parquet")
    assert not np.array_equal(oracle["true_ite_identified"], oracle["true_ite"])
    # Rerunning is a no-op, and a corpus generated with the supplement from the start agrees.
    assert bench_cli.main(args) == 0
    assert snapshot(tmp_path / "inputs") == after
    fresh = arm_paths("pilot", tmp_path / "fresh")
    for generator in registry.RENDERED_GENERATORS:
        client = FakeChatClient(echo_note, model="fake-echo", cache_dir=cache)
        generate_corpus("pilot", generator, index, context, corpus, entropy=entropy, client=client,
                        writer=WRITER, paths=fresh, n_simulated=1500)
    derive_partial_modality_corpora("pilot", index, context, corpus, entropy=entropy, paths=fresh, n_simulated=1500,
                                  derived_generators=("notes_only",))
    def data(files):  # corpus.json also counts request-cache hits, which differ by run
        return {name: value for name, value in files.items() if not name.endswith("corpus.json")}

    assert data(snapshot(tmp_path / "fresh")) == data(after)
    finalize_arm(paths)
    assert verify_arm(paths)["cohorts"] == 2 * 5 * 2


def test_corpora_of_different_sizes_round_trip_through_the_manifest_and_reader(monkeypatch, tmp_path, capsys):
    arms = dict(registry.ARMS)
    arms["pilot"] = registry.ArmConfig("pilot", ("cll",), 2, 40, query_size=6, context_sizes=(8, 12, 20),
                                       pool_range=(16, 30))
    monkeypatch.setattr(registry, "ARMS", arms)
    cfg = registry.ARMS["pilot"]
    assert sorted(cfg.pool_sizes().values()) == [16, 30]
    paths = arm_paths("pilot", tmp_path / "inputs")
    entropy = registry.entropy_for("pilot")
    client = FakeChatClient(echo_note, model="fake-echo", cache_dir=paths.request_cache)
    for index, context, corpus in cfg.corpora():
        summary = generate_corpus("pilot", "longitudinal", index, context, corpus, entropy=entropy, client=client,
                                  writer=WRITER, paths=paths, n_simulated=4000)
        assert summary["pool"] == cfg.pool_size_of(corpus) and summary["query"] == 6
        assert summary["cohort_sizes"] == list(cfg.cohort_sizes(corpus))
    manifest = finalize_arm(paths)
    by_corpus = {entry["corpus"]: entry for entry in manifest["corpora"]}
    for corpus, pool in cfg.pool_sizes().items():
        assert by_corpus[corpus]["pool"] == pool and by_corpus[corpus]["cohort_sizes"] == list(cfg.cohort_sizes(corpus))
    verify_arm(paths)

    reader = HeldoutInputReader(tmp_path / "inputs", ["pilot"])
    sizes = reader.corpus_sizes()
    specs = reader.cohorts()
    for spec in specs:
        declared = sizes[("pilot", spec.generator, spec.corpus)]
        assert spec.n_ctx in declared["cohort_sizes"] and len(spec.query_ids) == declared["query"]
    pools = {spec.corpus: max(s.n_ctx for s in specs if s.corpus == spec.corpus) for spec in specs}
    assert pools == cfg.pool_sizes()
    # A cohort whose size the manifest does not declare is refused.
    small = next(corpus for corpus, pool in cfg.pool_sizes().items() if pool == 16)
    tampered = {**manifest, "corpora": [{**e, "cohort_sizes": [8, 12]} if e["corpus"] == small else e
                                        for e in manifest["corpora"]]}
    (paths.input_dir / "manifest.json").write_text(json.dumps(tampered))
    with pytest.raises(Exception, match="not one of the corpus's cohort sizes"):
        HeldoutInputReader(tmp_path / "inputs", ["pilot"]).cohorts()

    capsys.readouterr()
    assert bench_cli.main(["layout", "--arm", "pilot"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert [line["pool"] for line in lines[:-1]] == [cfg.pool_size_of(c) for _, _, c in cfg.corpora()]
    assert lines[-1]["kept_patients_needed"] == 16 + 30 + 2 * 6
