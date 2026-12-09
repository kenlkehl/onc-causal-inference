"""Tests for the sealed evaluator (oci/evaluation/sealed.py) and the heldout export reader."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from oci.evaluation import sealed
from oci.evaluation.cate_metrics import CohortPrediction
from oci.evaluation.heldout_data import (
    EXPORT_SCHEMA,
    HeldoutDataError,
    HeldoutInputReader,
    load_truths,
)
from oci.evaluation.tiers import SEALED_MARKER, TierRegistry

_FLOATS = sealed._FLOAT_TEXT


# ---------------------------------------------------------------------------
# A tiny synthetic export


def _features(text: str) -> list[float]:
    return [float(part.split("=")[1]) for part in text.split(";")]


class FakeMethod:
    """Reads two numbers from the note text; predicts CATE = slope * x1."""

    def __init__(self, name: str, slope: float = 0.1, format_version: int = 1) -> None:
        self.name = name
        self.slope = slope
        self.format_version = format_version

    def identity(self):
        return {"kind": "fake", "slope": str(self.slope), "format_version": self.format_version,
                "checkpoint_sha256": hashlib.sha256(self.name.encode()).hexdigest()}

    def predict(self, inputs):
        X = np.array([_features(t) for t in inputs.query["clinical_text"]])
        cate = self.slope * X[:, 1]
        return [CohortPrediction(cohort_id=inputs.spec.cohort_id, method=self.name, cate=cate,
                                 mu0=np.full(len(cate), 0.3), mu1=0.3 + cate)]


def make_fake_method(name: str, slope: float = 0.1, format_version: int = 1) -> FakeMethod:
    return FakeMethod(name, slope, format_version)


class FakeFeaturizer:
    """Reads ``a`` and ``b`` back from the fake export's text."""

    def identity(self):
        return {"kind": "fake_featurizer"}

    def featurize(self, inputs):
        X = np.asarray([[float(part.split("=")[1]) for part in text.split(";")]
                        for text in inputs.patients["clinical_text"]])
        return X[: inputs.n_ctx], X[inputs.n_ctx:], None, None


def make_fake_featurizer() -> FakeFeaturizer:
    return FakeFeaturizer()


def _write(path: Path, data: bytes, files: dict, rel: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    files[rel] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def _parquet(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def write_export(root: Path, oracle_root: Path, arm: str, *, corpora: int = 3, draws: int = 2,
                 n_pool: int = 80, n_query: int = 30, sizes=(40, 80), sealed_arm: bool = False,
                 seed: int = 0, cells=None) -> None:
    """A fake export; ``cells`` names each draw's cell (MNAR draws get a different
    identified ITE, positivity draws rows outside overlap)."""

    rng = np.random.default_rng(seed)
    files: dict = {}
    listing = []
    arm_dir = root / arm
    if sealed_arm:
        arm_dir.mkdir(parents=True, exist_ok=True)
        (arm_dir / SEALED_MARKER).write_text("sealed\n")
    for c in range(corpora):
        gen = "notes_only" if c % 2 == 0 else "longitudinal"
        corpus = f"c{c:02d}"
        listing.append({"generator": gen, "corpus": corpus})
        n = n_pool + n_query
        ids = [f"p{c}_{i:04d}" for i in range(n)]
        X = rng.normal(size=(n, 2))
        text = [f"a={x0:.4f};b={x1:.4f}" for x0, x1 in X]
        base = f"{gen}/{corpus}"
        _write(arm_dir / base / "patients.parquet",
               _parquet(pd.DataFrame({"patient_id": ids, "clinical_text": text})), files,
               f"{base}/patients.parquet")
        _write(arm_dir / base / "context.json", json.dumps({"cancer": "test"}).encode(), files,
               f"{base}/context.json")
        query = ids[n_pool:]
        pool = ids[:n_pool]
        draw_list = []
        for d in range(draws):
            dgp = f"d{d}"
            order = rng.permutation(n_pool)
            cohorts = [{"n_ctx": s, "context_ids": [pool[i] for i in order[:s]]} for s in sizes]
            draw_list.append({"dgp": dgp, "cohorts": cohorts})
            slope = 0.0 if d == 1 else 0.1
            ite = slope * X[:, 1]
            prop = 1 / (1 + np.exp(-0.5 * X[:, 0]))
            y0 = 1 / (1 + np.exp(-(-0.5 + 0.4 * X[:, 0])))
            y1 = np.clip(y0 + ite, 0.01, 0.99)
            t = rng.binomial(1, prop)
            y = rng.binomial(1, np.where(t == 1, y1, y0))
            t[:2], t[2:4] = 0, 1  # both arms in every context
            labels = pd.DataFrame({"patient_id": pool, "treatment": t[:n_pool].astype(float),
                                   "outcome": y[:n_pool].astype(float)})
            _write(arm_dir / base / "labels" / f"{dgp}.parquet", _parquet(labels), files,
                   f"{base}/labels/{dgp}.parquet")
            oracle_dir = oracle_root / arm / base / "oracle"
            oracle_dir.mkdir(parents=True, exist_ok=True)
            cell = cells[d] if cells else None
            oracle = pd.DataFrame({"patient_id": ids, "true_ite": y1 - y0, "true_y0": y0,
                                   "true_y1": y1, "true_prop": prop})
            if cells:
                shift = 0.02 * X[:, 0] if cell == "secondary_mnar" else 0.0
                oracle["true_ite_identified"] = y1 - y0 + shift
                oracle["true_in_overlap"] = (X[:, 0] < 0.8) if cell == "secondary_positivity" else True
            oracle.to_parquet(oracle_dir / f"{dgp}.parquet", index=False)
            meta = {"mechanism": "V1" if d == 0 else "S1", **({"cell": cell} if cell else {})}
            (oracle_dir / f"{dgp}.json").write_text(json.dumps(meta))
        _write(arm_dir / base / "episodes.json",
               json.dumps({"generator": gen, "corpus": corpus, "query_ids": query,
                           "draws": draw_list}).encode(), files, f"{base}/episodes.json")
    manifest = {"schema_version": EXPORT_SCHEMA, "arm": arm, "files": files, "corpora": listing}
    (arm_dir / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))


def _methods_file(path: Path, methods) -> Path:
    spec = {
        "schema_version": sealed.METHODS_SCHEMA,
        "primary_comparator": "flat",
        "methods": [
            {"name": name, "kind": "python", "factory": "tests.test_sealed_eval:make_fake_method",
             "kwargs": {"slope": slope, **({"format_version": fv} if fv else {})},
             "role": role, **({"lineage": lineage} if lineage else {})}
            for name, slope, role, lineage, fv in methods
        ],
    }
    path.write_text(json.dumps(spec))
    return path


# ---------------------------------------------------------------------------
# Output discipline


def test_sealed_log_rejects_floats_but_allows_counts_and_hashes():
    stream = io.StringIO()
    log = sealed.SealedLog(sealed=True, stream=stream)
    log.emit("frozen", predictions=12, digest="1e5" + "a" * 61, run_kind="run1")
    for bad in ({"value": 0.5}, {"value": np.float32(1)}, {"text": "rmse 0.31"},
                {"text": "1e-05"}, {"text": "nan"}):
        with pytest.raises(sealed.SealedOutputError):
            log.emit("x", **bad)
    with pytest.raises(sealed.SealedOutputError):
        log.emit("het_skill 0.12")
    with pytest.raises(sealed.SealedOutputError):
        log.block("| method | 0.1 |")
    assert "predictions=12" in stream.getvalue()
    sealed.SealedLog(sealed=False, stream=stream).emit("value", x=0.5)


def test_prediction_round_trip_preserves_digest(tmp_path):
    pred = CohortPrediction(cohort_id="c", method="m", cate=np.array([0.1, 0.2]),
                            mu0=np.array([0.3, 0.4]), mu1=np.array([0.4, 0.6]),
                            ate=0.123456789, ate_lo=0.0, ate_hi=0.3, corpus_id="k", dgp_id="d")
    sealed.save_predictions(tmp_path / "x.npz", [pred])
    (loaded,) = sealed.load_predictions(tmp_path / "x.npz")
    assert loaded.digest() == pred.digest()
    assert loaded.corpus_id == "k" and loaded.prop is None


# ---------------------------------------------------------------------------
# Reader guards


def test_reader_rejects_oracle_columns_query_labels_and_tampering(tmp_path):
    write_export(tmp_path, tmp_path, "validation")
    reader = HeldoutInputReader(tmp_path, ["validation"])
    specs = reader.cohorts()
    assert len(specs) == 3 * 2 * 2
    inputs = reader.inputs(specs[0])
    assert list(inputs.patients.columns) == ["patient_id", "clinical_text"]
    assert inputs.query.shape[0] == 30 and inputs.context.shape[0] == specs[0].n_ctx

    corpus_dir = tmp_path / "validation" / specs[0].generator / specs[0].corpus
    manifest_path = tmp_path / "validation" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())

    def rewrite(rel, frame):
        data = _parquet(frame)
        (tmp_path / "validation" / rel).write_bytes(data)
        manifest["files"][rel]["sha256"] = hashlib.sha256(data).hexdigest()
        manifest_path.write_text(json.dumps(manifest))

    rel = f"{specs[0].generator}/{specs[0].corpus}/patients.parquet"
    original = pd.read_parquet(corpus_dir / "patients.parquet")
    rewrite(rel, original.assign(true_ite=0.0))
    with pytest.raises(HeldoutDataError, match="oracle-like"):
        HeldoutInputReader(tmp_path, ["validation"]).inputs(specs[0])
    rewrite(rel, original)

    labels_rel = f"{specs[0].generator}/{specs[0].corpus}/labels/{specs[0].dgp}.parquet"
    labels = pd.read_parquet(tmp_path / "validation" / labels_rel)
    extra = pd.DataFrame({"patient_id": [specs[0].query_ids[0]], "treatment": [1.0], "outcome": [0.0]})
    rewrite(labels_rel, pd.concat([labels, extra]))
    with pytest.raises(HeldoutDataError, match="query rows"):
        HeldoutInputReader(tmp_path, ["validation"]).inputs(specs[0])
    rewrite(labels_rel, labels)

    (corpus_dir / "context.json").write_text('{"cancer": "changed"}')
    with pytest.raises(HeldoutDataError, match="manifest hash"):
        HeldoutInputReader(tmp_path, ["validation"]).inputs(specs[0])


def test_sealed_arm_inputs_need_the_sealed_evaluator(tmp_path):
    write_export(tmp_path, tmp_path / "oracle", "test_iid", sealed_arm=True)
    from oci.evaluation.tiers import TierViolation

    with pytest.raises(TierViolation):
        HeldoutInputReader(tmp_path, ["test_iid"])
    assert HeldoutInputReader(tmp_path, ["test_iid"], allow_sealed=True).cohorts()


def test_oracle_is_unreadable_before_freezing(tmp_path):
    write_export(tmp_path, tmp_path, "validation")
    reader = HeldoutInputReader(tmp_path, ["validation"])
    specs = reader.cohorts()
    with pytest.raises(RuntimeError, match="freeze the input reader"):
        load_truths(tmp_path, specs, frozen_digest="a", verified_digest="a", reader=reader)
    reader.freeze()
    with pytest.raises(RuntimeError, match="no longer match"):
        load_truths(tmp_path, specs, frozen_digest="a", verified_digest="b", reader=reader)
    with pytest.raises(RuntimeError, match="input reads are closed"):
        reader.inputs(specs[0])
    bundle = load_truths(tmp_path, specs, frozen_digest="a", verified_digest="a", reader=reader)
    truth = bundle.truths[specs[0].cohort_id]
    assert truth.true_ite.shape == (30,)
    assert bundle.metadata[specs[0].dgp_key]["mechanism"] in {"V1", "S1"}


# ---------------------------------------------------------------------------
# Validation tier end to end


def test_validation_run_end_to_end_via_cli(tmp_path, capsys):
    export = tmp_path / "export"
    write_export(export, export, "validation")
    methods = _methods_file(tmp_path / "methods.json",
                            [("good", 0.1, "model", None, None), ("flat", 0.0, "baseline", None, None)])
    out = tmp_path / "out"
    code = sealed.main(["run", "--tier", "validation", "--run-kind", "dev", "--methods", str(methods),
                        "--input-root", str(export), "--out", str(out), "--n-boot", "50"])
    assert code == 0
    printed = capsys.readouterr().out
    assert "Primary endpoints: validation" in printed and "het_skill" in printed
    results = json.loads((out / "results.json").read_text())
    methods_seen = {r["method"] for r in results["records"]}
    assert {"good", "flat", "reference:zero", "reference:oracle_constant_ate"} <= methods_seen
    good = [r for r in results["records"] if r["method"] == "good" and not r["null_cohort"]]
    assert good and all(r["het_skill"] > 0.9 for r in good)
    assert {r["n_ctx"] for r in good} == {40, 80}
    assert all(r["dgp_mechanism"] in {"V1", "S1"} for r in results["records"])
    primary = results["summary"]["primary"]["validation"]
    assert "P2:good" in primary and "P4:good" in primary
    assert primary["P4:good"]["method_b"] == "reference:zero" and primary["P4:good"]["cohorts"] > 0
    # A second seal re-verifies the frozen predictions and rescores.
    sealed.main(["seal", "--tier", "validation", "--run-kind", "dev", "--methods", str(methods),
                 "--input-root", str(export), "--out", str(out), "--n-boot", "50"])


def test_secondary_cells_are_scored_and_reported_apart_from_primary(tmp_path, capsys):
    export = tmp_path / "export"
    write_export(export, export, "validation", draws=3,
                 cells=("primary", "secondary_mnar", "secondary_positivity"))
    methods = _methods_file(tmp_path / "methods.json",
                            [("good", 0.1, "model", None, None), ("flat", 0.0, "baseline", None, None)])
    out = tmp_path / "out"
    assert sealed.main(["run", "--tier", "validation", "--run-kind", "dev", "--methods", str(methods),
                        "--input-root", str(export), "--out", str(out), "--n-boot", "50"]) == 0
    capsys.readouterr()
    results = json.loads((out / "results.json").read_text())
    good = [r for r in results["records"] if r["method"] == "good"]
    by_estimand: dict = {}
    for r in good:
        by_estimand.setdefault(r["estimand"], []).append(r)
    assert set(by_estimand) == {"true_ite", "identified", "in_overlap", "outside_overlap"}
    # The identified ITE is scored only where it differs from the true ITE.
    assert {r["dgp_cell"] for r in by_estimand["identified"]} == {"secondary_mnar"}
    for estimand in ("in_overlap", "outside_overlap"):
        assert {r["dgp_cell"] for r in by_estimand[estimand]} == {"secondary_positivity"}
        assert all(r.get("ate_covered") is None for r in by_estimand[estimand])
    rows = {(r["cohort_id"], r["estimand"]): r["n"] for r in by_estimand["in_overlap"] + by_estimand["outside_overlap"]}
    for r in by_estimand["true_ite"]:
        if r["dgp_cell"] == "secondary_positivity":
            assert rows[(r["cohort_id"], "in_overlap")] + rows[(r["cohort_id"], "outside_overlap")] == r["n"]
    # Primary tables and endpoints hold primary cells only: 3 corpora x 1 draw x 2 sizes.
    groups = results["summary"]["groups"]
    assert groups["validation"]["good"]["cohorts"] == 6
    assert results["summary"]["primary"]["validation"]["P4:good"]["cohorts"] == 6
    for key in ("validation:secondary_mnar", "validation:secondary_positivity",
                "identified:validation:secondary_mnar", "in_overlap:validation:secondary_positivity",
                "outside_overlap:validation:secondary_positivity"):
        assert groups[key]["good"]["cohorts"] == 6, key
    keys = list(groups)
    assert keys.index("validation:secondary_mnar") > keys.index("validation/notes_only")


def test_frozen_predictions_detect_tampering(tmp_path):
    write_export(tmp_path, tmp_path, "validation", corpora=1)
    reader = HeldoutInputReader(tmp_path, ["validation"])
    store = tmp_path / "store"
    log = sealed.SealedLog(sealed=False, stream=io.StringIO())
    sealed.predict_methods(reader, [FakeMethod("good")], store, log)
    specs = reader.cohorts()
    frozen = sealed.FrozenRun.load(store, ["good"], specs)
    assert len(frozen.predictions) == len(specs)
    path = sealed._cohort_file(store / "good", specs[0])
    pred = sealed.load_predictions(path)[0]
    sealed.save_predictions(path, [CohortPrediction(cohort_id=pred.cohort_id, method="good",
                                                     cate=pred.cate + 1e-9)])
    with pytest.raises(sealed.SealedRunError, match="changed after freezing"):
        sealed.FrozenRun.load(store, ["good"], specs)
    with pytest.raises(sealed.SealedRunError, match="different method identity"):
        sealed.predict_methods(reader, [FakeMethod("good", slope=0.2)], store, log)


def test_parallel_prediction_matches_serial(tmp_path):
    write_export(tmp_path, tmp_path, "validation", corpora=2, draws=1)
    methods = _methods_file(tmp_path / "methods.json", [("good", 0.1, "model", None, None)])
    spec, _ = sealed.load_methods_file(methods)
    log = sealed.SealedLog(sealed=False, stream=io.StringIO())
    entries = {e["name"]: e for e in spec["methods"]}
    serial = sealed.predict_methods(HeldoutInputReader(tmp_path, ["validation"]),
                                    sealed.build_methods(spec), tmp_path / "s", log)
    parallel = sealed.predict_methods(HeldoutInputReader(tmp_path, ["validation"]),
                                      sealed.build_methods(spec), tmp_path / "p", log,
                                      entries=entries, jobs=2)
    assert serial["good"]["digest"] == parallel["good"]["digest"]


def test_method_code_hash_covers_every_module_the_methods_load():
    import subprocess
    import sys

    repo = Path(sealed.REPO_ROOT)
    code = ("import json, sys\n"
            "import oci.evaluation.sealed, oci.evaluation.sealed_methods, oci.evaluation.sealed_fm_methods\n"
            "import oci.evaluation.sealed_ceiling, oci.evaluation.sealed_featurizers, oci.evaluation.cate_baselines\n"
            "import oci.longitudinal.option_b, oci.tabular_pfn.model, oci.models.causal_forest_head\n"
            "print(json.dumps([getattr(m, '__file__', None) for m in list(sys.modules.values())]))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=repo)
    loaded = set()
    for name in json.loads(out.stdout.strip().splitlines()[-1]):
        if not name or not name.endswith(".py") or name.endswith("__init__.py"):
            continue
        path = Path(name).resolve()
        if path.is_relative_to(repo / "oci"):
            loaded.add(str(path.relative_to(repo)))
    hashed = set(sealed.METHOD_CODE_FILES) | {f"oci/evaluation/{name}" for name in sealed.EVAL_CODE_FILES}
    assert loaded and loaded <= hashed, sorted(loaded - hashed)
    assert all((repo / name).is_file() for name in sealed.METHOD_CODE_FILES)


def test_parallel_baseline_suite_matches_serial(tmp_path):
    write_export(tmp_path, tmp_path, "validation", corpora=2, draws=1)
    settings = tmp_path / "baselines.json"
    settings.write_text(json.dumps({
        "learners": {"hgb": {"max_iter": 20, "learning_rate": 0.1,
                             "min_samples_leaf": {"coef": 0.5, "power": 0.5, "min": 3}}},
        "baselines": [{"type": "arm_mean", "name": "arm_mean"},
                      {"type": "t_learner", "nuisance": "hgb", "name": "t_hgb", "nuisance_params": "hgb"}],
    }))
    methods = tmp_path / "methods.json"
    methods.write_text(json.dumps({
        "schema_version": sealed.METHODS_SCHEMA,
        "methods": [{"name": "baselines", "kind": "baselines", "spec": str(settings),
                     "featurizer": {"kind": "python", "factory": "tests.test_sealed_eval:make_fake_featurizer"}}],
    }))
    spec, _ = sealed.load_methods_file(methods)
    log = sealed.SealedLog(sealed=False, stream=io.StringIO())
    serial = sealed.predict_methods(HeldoutInputReader(tmp_path, ["validation"]),
                                    sealed.build_methods(spec), tmp_path / "s", log)
    parallel = sealed.predict_methods(HeldoutInputReader(tmp_path, ["validation"]),
                                      sealed.build_methods(spec), tmp_path / "p", log,
                                      entries={e["name"]: e for e in spec["methods"]}, jobs=2)
    assert serial["baselines"]["predictions"] == parallel["baselines"]["predictions"] > 0
    assert serial["baselines"]["digest"] == parallel["baselines"]["digest"]


# ---------------------------------------------------------------------------
# Test tier: hashes only, ledger, unseal


@pytest.fixture
def sealed_setup(tmp_path, monkeypatch):
    export = tmp_path / "export"
    root = tmp_path / "sealed_root"
    root.mkdir()
    (root / SEALED_MARKER).write_text("sealed\n")
    for i, arm in enumerate(("test_iid", "test_shift")):
        write_export(export, root / sealed.ORACLE_DATA_DIR, arm, sealed_arm=True, seed=10 + i)
    prereg = tmp_path / "prereg.md"
    prereg.write_text("pre-registration\n")
    ledger = tmp_path / "ledger.jsonl"
    state = {"dirty": False}

    def context(methods_path):
        spec, sha = sealed.load_methods_file(methods_path)
        return sealed.SealContext(
            methods_spec=spec, methods_sha256=sha, registry=TierRegistry.load(),
            preregistration=prereg, ledger=ledger,
            git=lambda: {"commit": "f" * 40, "dirty": state["dirty"]},
            tracked=lambda path: True,
        )

    return {"export": export, "root": root, "ledger": ledger, "context": context,
            "state": state, "tmp": tmp_path, "prereg": prereg}


def _sealed_run(setup, run_kind, methods, capsys):
    methods_path = _methods_file(setup["tmp"] / f"methods_{run_kind}.json", methods)
    paths = sealed.resolve_paths("test", run_kind, input_root=setup["export"],
                                 sealed_root=setup["root"])
    stream = io.StringIO()
    log = sealed.SealedLog(sealed=True, stream=stream)
    reader = HeldoutInputReader(paths.input_root, ("test_iid", "test_shift"), allow_sealed=True)
    spec, _ = sealed.load_methods_file(methods_path)
    sealed.predict_methods(reader, sealed.build_methods(spec), paths.store, log)
    ctx = setup["context"](methods_path)
    sealed.seal(paths, reader, [e["name"] for e in spec["methods"]], ctx, log, n_boot=50)
    captured = capsys.readouterr()
    for text in (stream.getvalue(), captured.out, captured.err):
        assert not _FLOATS.search(text), text
    return paths, stream.getvalue()


RUN1 = [("good", 0.1, "model", "fake_model", 1), ("flat", 0.0, "baseline", None, None)]
RUN2 = [("good", 0.1, "model", None, 1), ("better", 0.1, "model", "fake_model", 2),
        ("flat", 0.0, "baseline", None, None)]


def test_test_tier_prints_hashes_only_logs_and_unseals(sealed_setup, capsys):
    setup = sealed_setup
    with pytest.raises(sealed.SealedRunError, match="run1 must be sealed before run2"):
        _sealed_run(setup, "run2", RUN2, capsys)
    paths, out = _sealed_run(setup, "run1", RUN1, capsys)
    assert "sealed tier=test run_kind=run1" in out
    assert paths.results.is_file() and setup["root"] in paths.results.parents
    entries = sealed.read_ledger(setup["ledger"])
    assert len(entries) == 1 and entries[0]["run_kind"] == "run1"
    sealed.assert_float_free(entries[0])
    assert entries[0]["sealed_results_sha256"] == hashlib.sha256(paths.results.read_bytes()).hexdigest()
    with pytest.raises(sealed.SealedRunError, match="already sealed"):
        _sealed_run(setup, "run1", RUN1, capsys)
    with pytest.raises(sealed.SealedRunError, match="exactly one sealed run2"):
        sealed.unseal(setup["root"], setup["ledger"], sealed.SealedLog(sealed=False))

    _sealed_run(setup, "run2", RUN2, capsys)
    report = sealed.unseal(setup["root"], setup["ledger"], sealed.SealedLog(sealed=False), n_boot=50)
    text = report.read_text()
    assert "P3:fake_model:cate_rmse" in text and "P1:run2:better" in text
    assert "P4:run1:good" in text and "P4:run2:better" in text
    assert "| good | yes |" in text  # re-predicted run-1 method is deterministic
    # Run 2's re-prediction of a run-1 model is a determinism check, not a second test.
    assert "P1:run2:good" not in text and "P4:run2:good" not in text
    assert capsys.readouterr().out.strip()
    assert sealed.read_ledger(setup["ledger"])[-1]["event"] == "unseal"


def test_unseal_refuses_mismatched_protocol_hashes(sealed_setup, capsys):
    setup = sealed_setup
    _sealed_run(setup, "run1", RUN1, capsys)
    setup["prereg"].write_text("edited pre-registration\n")
    _sealed_run(setup, "run2", RUN2, capsys)
    with pytest.raises(sealed.SealedRunError, match="preregistration_sha256"):
        sealed.unseal(setup["root"], setup["ledger"], sealed.SealedLog(sealed=False))


def test_unseal_refuses_altered_results(sealed_setup, capsys):
    setup = sealed_setup
    paths, _ = _sealed_run(setup, "run1", RUN1, capsys)
    _sealed_run(setup, "run2", RUN2, capsys)
    paths.results.write_bytes(paths.results.read_bytes() + b" ")
    with pytest.raises(sealed.SealedRunError, match="does not match its ledger hash"):
        sealed.unseal(setup["root"], setup["ledger"], sealed.SealedLog(sealed=False))


def test_test_tier_preflight_guards(sealed_setup, capsys, tmp_path):
    setup = sealed_setup
    setup["state"]["dirty"] = True
    with pytest.raises(sealed.SealedRunError, match="not clean"):
        _sealed_run(setup, "run1", RUN1, capsys)
    setup["state"]["dirty"] = False
    with pytest.raises(sealed.SealedRunError, match="legacy"):
        _sealed_run(setup, "run1", [("new", 0.1, "model", None, 2)], capsys)
    assert not sealed.read_ledger(setup["ledger"])

    with pytest.raises(sealed.SealedRunError, match="outside the repository"):
        sealed.resolve_paths("test", "run1", sealed_root=sealed.REPO_ROOT / "artifacts")
    bare = tmp_path / "bare"
    bare.mkdir()
    with pytest.raises(sealed.SealedRunError, match="SEALED"):
        sealed.resolve_paths("test", "run1", sealed_root=bare)
    with pytest.raises(sealed.SealedRunError, match="run kinds"):
        sealed.resolve_paths("test", "dev", sealed_root=setup["root"])
