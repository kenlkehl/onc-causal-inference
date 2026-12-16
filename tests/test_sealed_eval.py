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
                 seed: int = 0, cells=None, derive: bool = False, freeze=None) -> None:
    """A fake export; ``cells`` names each draw's cell (MNAR draws get a different
    identified ITE, positivity draws rows outside overlap).

    Every corpus has an oracle ``world.parquet`` with ``ses_barrier_score``.
    Every parent corpus is ``longitudinal``. With ``derive``, even corpora also
    get a ``notes_only`` corpus and odd ones ``longitudinal_no_pros`` and
    ``pros_only`` corpora over the same patients and query rows (their own
    draws), and every corpus a ``corpus.json`` (``derived_from`` for the derived
    ones). ``freeze`` is stored in the manifest as the heldout_bench freeze record.
    """

    rng = np.random.default_rng(seed)
    files: dict = {}
    listing = []
    arm_dir = root / arm
    if sealed_arm:
        arm_dir.mkdir(parents=True, exist_ok=True)
        (arm_dir / SEALED_MARKER).write_text("sealed\n")
    for c in range(corpora):
        parent_gen = "longitudinal"
        corpus = f"c{c:02d}"
        n = n_pool + n_query
        ids = [f"p{c}_{i:04d}" for i in range(n)]
        X = rng.normal(size=(n, 2))
        ses = rng.integers(0, 4, size=n)
        text = [f"a={x0:.4f};b={x1:.4f}" for x0, x1 in X]
        query = ids[n_pool:]
        pool = ids[:n_pool]
        generators = [parent_gen]
        if derive:
            generators += ["notes_only"] if c % 2 == 0 else ["longitudinal_no_pros", "pros_only"]
        for gen in generators:
            listing.append({"generator": gen, "corpus": corpus})
            base = f"{gen}/{corpus}"
            _write(arm_dir / base / "patients.parquet",
                   _parquet(pd.DataFrame({"patient_id": ids, "clinical_text": text})), files,
                   f"{base}/patients.parquet")
            _write(arm_dir / base / "context.json", json.dumps({"cancer": "test"}).encode(), files,
                   f"{base}/context.json")
            if derive:
                summary = {"generator": gen, "corpus": corpus,
                           **({"derived_from": f"{parent_gen}/{corpus}"} if gen != parent_gen else {})}
                _write(arm_dir / base / "corpus.json", json.dumps(summary).encode(), files, f"{base}/corpus.json")
            oracle_dir = oracle_root / arm / base / "oracle"
            oracle_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"patient_id": ids, "ses_barrier_score": ses}).to_parquet(
                oracle_dir / "world.parquet", index=False)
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
    manifest = {"schema_version": EXPORT_SCHEMA, "arm": arm, "files": files, "corpora": listing,
                **({"freeze": freeze} if freeze is not None else {})}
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
    log.emit("frozen", predictions=12, digest="1e5" + "a" * 61, run_kind="sealed_2026-12-09")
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
    assert set(by_estimand) == {"true_ite", "identified", "in_overlap", "outside_overlap",
                                "equity_ses_low", "equity_ses_high"}
    # Equity strata partition the query rows of primary cells only.
    for estimand in ("equity_ses_low", "equity_ses_high"):
        assert {r["dgp_cell"] for r in by_estimand[estimand]} == {"primary"}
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
    assert keys.index("validation:secondary_mnar") > keys.index("validation/longitudinal")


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


@pytest.mark.parametrize("mutate", ["hash", "identity", "method", "missing_sidecar"])
def test_frozen_identity_checked_before_skipping_predictions(tmp_path, mutate):
    write_export(tmp_path, tmp_path, "validation", corpora=1)
    reader = HeldoutInputReader(tmp_path, ["validation"])
    store = tmp_path / "store"
    log = sealed.SealedLog(sealed=False, stream=io.StringIO())
    sealed.predict_methods(reader, [FakeMethod("good")], store, log)
    frozen = store / "good" / "frozen.json"
    record = json.loads(frozen.read_text())
    method = FakeMethod("good")
    if mutate == "hash":
        record["identity_sha256"] = "0" * 64
    elif mutate == "identity":
        record["identity"]["injected"] = True
    elif mutate == "method":
        record["method"] = "other"
    else:
        (store / "good" / "identity.json").unlink()
        method = FakeMethod("good", slope=0.2)
    frozen.write_text(json.dumps(record))
    with pytest.raises(sealed.SealedRunError, match="frozen method identity"):
        sealed.predict_methods(reader, [method], store, log)
    if mutate != "missing_sidecar":
        with pytest.raises(sealed.SealedRunError, match="frozen method identity"):
            sealed.FrozenRun.load(store, ["good"], reader.cohorts())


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
            "import oci.longitudinal.multimodal_pfn, oci.tabular_pfn.model, oci.models.causal_forest_head\n"
            "# Imported inside functions of the modules above:\n"
            "import oci.inference.stage2_diagnostics, oci.longitudinal.mmai_v23, oci.longitudinal.multimodal_pfn_presets\n"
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


FREEZE = {"code_sha256": "c" * 64, "commit": "f" * 40, "created_utc": "frozen", "spec_sha256": "d" * 64}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_preregistration(path: Path, part_b: dict) -> Path:
    path.write_text(
        "# Pre-registration\n\n## Part A: design\n\nFixed text.\n\n"
        "## Part B: Frozen hashes\n\n```json\n" + json.dumps(part_b, indent=2) + "\n```\n\n"
        "## Deviation log\n\n| Date | Deviation | Reason |\n|---|---|---|\n"
    )
    return path


@pytest.fixture
def sealed_setup(tmp_path, monkeypatch):
    export = tmp_path / "export"
    root = tmp_path / "sealed_root"
    root.mkdir()
    (root / SEALED_MARKER).write_text("sealed\n")
    repo = tmp_path / "repo"
    (repo / "heldout_bench").mkdir(parents=True)
    freeze_bytes = (json.dumps(FREEZE, indent=2, sort_keys=True) + "\n").encode()
    (repo / "heldout_bench" / "FREEZE.json").write_bytes(freeze_bytes)
    write_export(export, export, "validation", corpora=1, draws=1, seed=9)
    for i, arm in enumerate(("test_iid", "test_shift")):
        write_export(export, root / sealed.ORACLE_DATA_DIR, arm, sealed_arm=True, seed=10 + i, freeze=FREEZE)
    part_b = {
        "schema_version": sealed.PART_B_SCHEMA,
        "checkpoint_sha256": {name: _sha(name.encode()) for name in ("good", "flat")},
        "file_sha256": {sealed.FREEZE_FILE: _sha(freeze_bytes)},
        "arm_manifest_sha256": {"validation": _sha((export / "validation" / "manifest.json").read_bytes())},
    }
    prereg = write_preregistration(tmp_path / "prereg.md", part_b)
    ledger = tmp_path / "ledger.jsonl"
    state = {"dirty": False}

    def context(methods_path):
        spec, sha = sealed.load_methods_file(methods_path)
        return sealed.SealContext(
            methods_spec=spec, methods_sha256=sha, registry=TierRegistry.load(),
            preregistration=prereg, ledger=ledger,
            git=lambda: {"commit": "f" * 40, "dirty": state["dirty"]},
            tracked=lambda path: True, repo_root=repo, required_n_boot=50,
        )

    return {"export": export, "root": root, "ledger": ledger, "context": context,
            "state": state, "tmp": tmp_path, "prereg": prereg, "repo": repo, "part_b": part_b}


def _sealed_run(setup, run_kind, methods, capsys, *, n_boot=50):
    methods_path = _methods_file(setup["tmp"] / f"methods_{run_kind}.json", methods)
    paths = sealed.resolve_paths("test", run_kind, input_root=setup["export"],
                                 sealed_root=setup["root"])
    stream = io.StringIO()
    log = sealed.SealedLog(sealed=True, stream=stream)
    reader = HeldoutInputReader(paths.input_root, ("test_iid", "test_shift"), allow_sealed=True)
    spec, _ = sealed.load_methods_file(methods_path)
    sealed.predict_methods(reader, sealed.build_methods(spec), paths.store, log)
    ctx = setup["context"](methods_path)
    sealed.seal(paths, reader, [e["name"] for e in spec["methods"]], ctx, log, n_boot=n_boot)
    captured = capsys.readouterr()
    for text in (stream.getvalue(), captured.out, captured.err):
        assert not _FLOATS.search(text), text
    return paths, stream.getvalue()


SEALED_METHODS = [
    ("good", 0.1, "model", None, 2),
    ("flat", 0.0, "baseline", None, None),
]


def test_test_tier_prints_hashes_only_logs_and_unseals(sealed_setup, capsys):
    setup = sealed_setup
    with pytest.raises(sealed.SealedRunError, match="exactly one sealed"):
        sealed.unseal(setup["root"], setup["ledger"], sealed.SealedLog(sealed=False))

    paths, out = _sealed_run(setup, "sealed_2026-12-09", SEALED_METHODS, capsys)
    assert "sealed tier=test run_kind=sealed_2026-12-09" in out
    assert paths.results.is_file() and setup["root"] in paths.results.parents
    entries = sealed.read_ledger(setup["ledger"])
    assert len(entries) == 1 and entries[0]["run_kind"] == "sealed_2026-12-09"
    sealed.assert_float_free(entries[0])
    assert entries[0]["sealed_results_sha256"] == hashlib.sha256(paths.results.read_bytes()).hexdigest()
    assert entries[0]["n_boot"] == 50 and json.loads(paths.results.read_text())["n_boot"] == 50
    assert entries[0]["part_b_sha256"] == sealed._sha256_json(setup["part_b"])
    assert Path(entries[0]["preregistration_path"]) == setup["prereg"].resolve()
    # World tables are oracle files too: their hashes enter the recorded oracle hashes.
    oracle_hashes = json.loads(paths.results.read_text())["oracle_hashes"]
    assert any(key.endswith("oracle/world.parquet") for key in oracle_hashes)
    with pytest.raises(sealed.SealedRunError, match="already sealed"):
        _sealed_run(setup, "sealed_2026-12-09", SEALED_METHODS, capsys)

    report = sealed.unseal(setup["root"], setup["ledger"], sealed.SealedLog(sealed=False), n_boot=50)
    text = report.read_text()
    assert "P1:good" in text and "P2:good" in text and "P4:good" in text
    assert capsys.readouterr().out.strip()
    assert sealed.read_ledger(setup["ledger"])[-1]["event"] == "unseal"


def test_unseal_refuses_mismatched_protocol_hashes(sealed_setup, capsys):
    setup = sealed_setup
    _sealed_run(setup, "sealed_2026-12-09", SEALED_METHODS, capsys)
    original = setup["prereg"].read_bytes()
    setup["prereg"].write_bytes(original + b"| 2026-12-10 | edited after sealing | none |\n")
    with pytest.raises(sealed.SealedRunError, match="preregistration_sha256"):
        sealed.unseal(setup["root"], setup["ledger"], sealed.SealedLog(sealed=False))
    other = setup["tmp"] / "other.md"
    other.write_bytes(original)
    setup["prereg"].unlink()
    with pytest.raises(sealed.SealedRunError, match="missing"):
        sealed.unseal(setup["root"], setup["ledger"], sealed.SealedLog(sealed=False))
    # The recorded n_boot is reused, and a different one is refused.
    with pytest.raises(sealed.SealedRunError, match="n_boot=50"):
        sealed.unseal(setup["root"], setup["ledger"], sealed.SealedLog(sealed=False), n_boot=51,
                      preregistration=other)
    assert not any(e["event"] == "unseal" for e in sealed.read_ledger(setup["ledger"]))
    report = sealed.unseal(setup["root"], setup["ledger"], sealed.SealedLog(sealed=False), preregistration=other)
    assert report.is_file()
    assert sealed.read_ledger(setup["ledger"])[-1]["n_boot"] == 50


def test_unseal_refuses_altered_results(sealed_setup, capsys):
    setup = sealed_setup
    paths, _ = _sealed_run(setup, "sealed_2026-12-09", SEALED_METHODS, capsys)
    paths.results.write_bytes(paths.results.read_bytes() + b" ")
    with pytest.raises(sealed.SealedRunError, match="does not match its ledger hash"):
        sealed.unseal(setup["root"], setup["ledger"], sealed.SealedLog(sealed=False))


def test_test_tier_preflight_guards(sealed_setup, capsys, tmp_path):
    setup = sealed_setup
    setup["state"]["dirty"] = True
    with pytest.raises(sealed.SealedRunError, match="not clean"):
        _sealed_run(setup, "sealed_2026-12-09", SEALED_METHODS, capsys)
    setup["state"]["dirty"] = False
    with pytest.raises(sealed.SealedRunError, match="pre-registered n_boot=50"):
        _sealed_run(setup, "sealed_2026-12-09", SEALED_METHODS, capsys, n_boot=40)
    write_preregistration(setup["prereg"], {**setup["part_b"], "checkpoint_sha256": {"good": "pending",
                                                                                   "flat": "pending"}})
    with pytest.raises(sealed.SealedRunError, match="incomplete"):
        _sealed_run(setup, "sealed_2026-12-09", SEALED_METHODS, capsys)
    assert not sealed.read_ledger(setup["ledger"])

    with pytest.raises(sealed.SealedRunError, match="outside the repository"):
        sealed.resolve_paths("test", "sealed_2026-12-09", sealed_root=sealed.REPO_ROOT / "artifacts")
    bare = tmp_path / "bare"
    bare.mkdir()
    with pytest.raises(sealed.SealedRunError, match="SEALED"):
        sealed.resolve_paths("test", "sealed_2026-12-09", sealed_root=bare)
    with pytest.raises(sealed.SealedRunError, match="run kinds"):
        sealed.resolve_paths("test", "dev", sealed_root=setup["root"])


# ---------------------------------------------------------------------------
# Pre-registration Part B


def _part_b_case(tmp_path):
    """A tiny repository, export, methods spec, and identities for verify_part_b."""

    repo = tmp_path / "repo"
    (repo / "heldout_bench").mkdir(parents=True)
    (repo / "benchmarks").mkdir()
    freeze_bytes = json.dumps(FREEZE).encode()
    (repo / "heldout_bench" / "FREEZE.json").write_bytes(freeze_bytes)
    settings = {"schema_version": "oci_cate_baselines_v1", "status": sealed.TUNED_SETTINGS_STATUS,
                "learners": {}, "baselines": [{"type": "arm_mean", "name": "arm_mean"}]}
    settings_path = repo / "benchmarks" / "settings.json"
    settings_path.write_text(json.dumps(settings))
    export = tmp_path / "export"
    (export / "validation").mkdir(parents=True)
    (export / "validation" / "manifest.json").write_text('{"arm": "validation"}')
    methods_spec = {"methods": [{"name": "suite", "kind": "baselines", "spec": "benchmarks/settings.json"},
                                {"name": "model", "kind": "python"}]}
    identities = {"suite": {"kind": "baselines"}, "model": {"checkpoint_sha256": "a" * 64}}
    block = {
        "schema_version": sealed.PART_B_SCHEMA,
        "checkpoint_sha256": {"model": "a" * 64},
        "file_sha256": {"benchmarks/settings.json": _sha(settings_path.read_bytes()),
                        sealed.FREEZE_FILE: _sha(freeze_bytes)},
        "arm_manifest_sha256": {"validation": _sha((export / "validation" / "manifest.json").read_bytes())},
    }
    kwargs = {"identities": identities, "methods_spec": methods_spec, "input_root": export,
              "arm_manifests": {"test_iid": {"freeze": FREEZE}}, "repo_root": repo}
    return block, kwargs, repo, settings_path, export


def test_part_b_must_be_complete_and_match_the_files_used(tmp_path):
    block, kwargs, repo, settings_path, export = _part_b_case(tmp_path)
    verified = sealed.verify_part_b(block, **kwargs)
    assert verified["part_b_sha256"] == sealed._sha256_json(block)

    def refused(match, changed_block=None, **changes):
        with pytest.raises(sealed.SealedRunError, match=match):
            sealed.verify_part_b(changed_block or block, **{**kwargs, **changes})

    refused("incomplete", {**block, "file_sha256": {**block["file_sha256"], sealed.FREEZE_FILE: "pending"}})
    refused("checkpoint SHA-256 differs", {**block, "checkpoint_sha256": {"model": "b" * 64}})
    refused("records checkpoints for", identities={**kwargs["identities"], "other": {"checkpoint_sha256": "c" * 64}})
    refused("does not record", {**block, "file_sha256": {sealed.FREEZE_FILE: block["file_sha256"][sealed.FREEZE_FILE]}})
    refused("not generated under", arm_manifests={"test_iid": {"freeze": {**FREEZE, "commit": "0" * 40}}})
    refused("not generated under", arm_manifests={"test_shift": {}})
    refused("not under", {**block, "arm_manifest_sha256": {"test_iid": "e" * 64}})

    (export / "validation" / "manifest.json").write_text('{"arm": "validation", "edited": true}')
    refused("validation manifest differs")
    block["arm_manifest_sha256"]["validation"] = _sha((export / "validation" / "manifest.json").read_bytes())

    (repo / "heldout_bench" / "FREEZE.json").write_text(json.dumps({**FREEZE, "spec_sha256": "0" * 64}))
    refused("FREEZE.json differs")
    (repo / "heldout_bench" / "FREEZE.json").write_text(json.dumps(FREEZE))
    block["file_sha256"][sealed.FREEZE_FILE] = _sha(json.dumps(FREEZE).encode())

    interim = {**json.loads(settings_path.read_text()), "status": "interim_untuned"}
    settings_path.write_text(json.dumps(interim))
    refused("settings.json differs")
    block["file_sha256"]["benchmarks/settings.json"] = _sha(settings_path.read_bytes())
    refused("interim_untuned")


def test_part_b_parsing(tmp_path):
    block = {"schema_version": sealed.PART_B_SCHEMA, "checkpoint_sha256": {"m": "pending"},
             "file_sha256": {"f": "pending"}, "arm_manifest_sha256": {"validation": "pending"}}
    text = write_preregistration(tmp_path / "p.md", block).read_text()
    assert sealed.parse_part_b(text) == block
    with pytest.raises(sealed.SealedRunError, match="no '## Part B'"):
        sealed.parse_part_b(text.replace("## Part B", "## Part C"))
    with pytest.raises(sealed.SealedRunError, match="exactly one"):
        sealed.parse_part_b(text.replace(sealed.PART_B_SCHEMA, "other"))
    # A block outside Part B does not count.
    moved = text.replace("## Part B: Frozen hashes", "## Part B: Frozen hashes\n\n## Elsewhere")
    with pytest.raises(sealed.SealedRunError, match="exactly one"):
        sealed.parse_part_b(moved)
    with pytest.raises(sealed.SealedRunError, match="no file_sha256"):
        sealed.parse_part_b(text.replace('"file_sha256": {\n    "f": "pending"\n  }', '"file_sha256": {}'))


def test_committed_preregistration_part_b_covers_the_sealed_methods():
    block = sealed.parse_part_b(sealed.DEFAULT_PREREGISTRATION.read_text(encoding="utf-8"))
    spec, _ = sealed.load_methods_file(sealed.REPO_ROOT / "benchmarks" / "sealed_methods_2026-12-09.json")
    models = {e["name"] for e in spec["methods"] if e["kind"] == "python"}
    assert set(block["checkpoint_sha256"]) == models
    settings = {e["spec"] for e in spec["methods"] if e.get("spec")}
    assert settings | {sealed.FREEZE_FILE} == set(block["file_sha256"])
    assert set(block["arm_manifest_sha256"]) == {"validation"}


def test_bundled_baseline_settings_are_interim_and_match_the_tuning_grid():
    grid = json.loads((sealed.REPO_ROOT / "benchmarks" / "baseline_tuning_v2.json").read_text())
    for name, suite in (("baseline_hparams.json", "text_stream"),
                        ("baseline_hparams_explicit.json", "explicit_multimodal")):
        settings = json.loads((sealed.REPO_ROOT / "benchmarks" / name).read_text())
        assert settings["status"] == "interim_untuned" != sealed.TUNED_SETTINGS_STATUS
        block = grid["suites"][suite]
        wanted = [b + block["name_suffix"] for b in (block.get("baselines") or grid["candidates"])]
        assert [b["name"] for b in settings["baselines"]] == wanted
        used = {b[k] for b in settings["baselines"] for k in ("nuisance_params", "final_params", "forest_params")
                if isinstance(b.get(k), str)}
        assert used == set(settings["learners"])


# ---------------------------------------------------------------------------
# Bootstrap clusters and equity strata


def test_generators_over_one_world_form_one_cluster(tmp_path, capsys):
    export = tmp_path / "export"
    write_export(export, export, "validation", corpora=2, draws=2, derive=True)
    reader = HeldoutInputReader(export, ["validation"])
    specs = reader.cohorts()
    world = {s.generator: s.cluster_key for s in specs if s.corpus == "c01"}
    assert set(world) == {"longitudinal", "longitudinal_no_pros", "pros_only"}
    assert set(world.values()) == {"validation/longitudinal/c01"}
    notes = {s.generator: s.cluster_key for s in specs if s.corpus == "c00"}
    assert notes == {"longitudinal": "validation/longitudinal/c00", "notes_only": "validation/longitudinal/c00"}

    methods = _methods_file(tmp_path / "methods.json",
                            [("good", 0.1, "model", None, None), ("flat", 0.0, "baseline", None, None)])
    out = tmp_path / "out"
    assert sealed.main(["run", "--tier", "validation", "--run-kind", "dev", "--methods", str(methods),
                        "--input-root", str(export), "--out", str(out), "--n-boot", "50"]) == 0
    capsys.readouterr()
    results = json.loads((out / "results.json").read_text())
    clusters = {r["corpus_id"] for r in results["records"]}
    assert clusters == {"validation/longitudinal/c00", "validation/longitudinal/c01"}
    groups = results["summary"]["groups"]
    # 2 worlds; 2 generators x 2 draws over the first, 3 generators x 2 draws over the second.
    assert groups["validation"]["good"]["clusters"] == 2 and groups["validation"]["good"]["draws"] == 10
    assert groups["validation/longitudinal"]["good"]["clusters"] == 2
    for generator in ("notes_only", "longitudinal_no_pros", "pros_only"):
        assert groups[f"validation/{generator}"]["good"]["clusters"] == 1
    p2 = results["summary"]["primary"]["validation"]["P2:good"]
    assert p2["clusters"] == 2

    # A derived corpus must name its parent.
    summary_rel = "pros_only/c01/corpus.json"
    manifest_path = export / "validation" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    data = json.dumps({"generator": "pros_only", "corpus": "c01"}).encode()
    (export / "validation" / summary_rel).write_bytes(data)
    manifest["files"][summary_rel]["sha256"] = _sha(data)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(HeldoutDataError, match="no derived_from"):
        HeldoutInputReader(export, ["validation"]).cohorts()


def test_missing_ses_score_fails_loudly(tmp_path):
    write_export(tmp_path, tmp_path, "validation", corpora=1, draws=1)
    reader = HeldoutInputReader(tmp_path, ["validation"])
    specs = reader.cohorts()
    reader.freeze()
    bundle = load_truths(tmp_path, specs, frozen_digest="a", verified_digest="a", reader=reader)
    assert set(bundle.equity_strata) == {"equity_ses_low", "equity_ses_high"}
    world = tmp_path / "validation" / specs[0].generator / specs[0].corpus / "oracle" / "world.parquet"
    assert str(world.relative_to(tmp_path)) in bundle.hashes
    pd.read_parquet(world).drop(columns=["ses_barrier_score"]).to_parquet(world, index=False)
    with pytest.raises(HeldoutDataError, match="ses_barrier_score"):
        load_truths(tmp_path, specs, frozen_digest="a", verified_digest="a", reader=reader)
    world.unlink()
    with pytest.raises(HeldoutDataError, match="no oracle world.parquet"):
        load_truths(tmp_path, specs, frozen_digest="a", verified_digest="a", reader=reader)
    # Generators without documented SES items may lack the table.
    assert load_truths(tmp_path, specs, frozen_digest="a", verified_digest="a", reader=reader,
                       ses_generators=()).equity_strata == {}


def test_stratum_false_het_sd_only_on_null_draws():
    from oci.evaluation.cate_metrics import CohortTruth
    from oci.evaluation.heldout_data import CohortSpec, OracleBundle

    ses = np.array([0, 0, 0, 2, 2, 3, 1, 0])
    query = tuple(f"q{i}" for i in range(len(ses)))
    specs, truths, preds, metadata = [], {}, [], {}
    for dgp, ite in (("d0", np.where(ses >= 2, 0.2, 0.0)), ("d1", np.zeros(len(ses)))):
        spec = CohortSpec(arm="validation", generator="longitudinal", corpus="c", dgp=dgp, n_ctx=2,
                          context_ids=("a", "b"), query_ids=query)
        specs.append(spec)
        truths[spec.cohort_id] = CohortTruth(cohort_id=spec.cohort_id, true_ite=ite)
        metadata[spec.dgp_key] = {"cell": "primary"}
        preds.append(CohortPrediction(cohort_id=spec.cohort_id, method="m",
                                      cate=np.linspace(-0.1, 0.1, len(ses)), corpus_id=spec.corpus_key,
                                      dgp_id=spec.dgp_key))
    strata = {"equity_ses_low": {s.cohort_id: ses == 0 for s in specs},
              "equity_ses_high": {s.cohort_id: ses >= 2 for s in specs}}
    bundle = OracleBundle(truths=truths, identified={}, metadata=metadata, hashes={}, equity_strata=strata)
    frozen = sealed.FrozenRun(predictions=preds, method_digests={}, identities={}, digest="x")
    records = [r for r in sealed.score_frozen(frozen, specs, bundle)
               if r["method"] == "m" and r["estimand"].startswith("equity_")]
    assert len(records) == 4
    for record in records:
        null = record["dgp_id"].endswith("/d1")
        assert record["null_draw"] is null
        # Within each stratum the d0 effect is constant, but d0 is not a null draw.
        assert record["null_cohort"] is True
        assert (record["false_het_sd"] is not None) is null


#: Stage 2 modules the methods load only for ``best_linear_predictor``
#: (``pfn_inference``); their function-level imports serve Stage 2 reports and are
#: not followed (their module-level imports are).
_LAZY_IMPORTS_NOT_FOLLOWED = frozenset({"oci/inference/stage2_diagnostics.py", "oci/inference/stage2_sensitivity.py"})


def test_method_code_hash_covers_lazily_imported_modules():
    """Every oci module a hashed file imports, at module level or inside a function, is hashed."""

    import ast

    repo = Path(sealed.REPO_ROOT)
    hashed = set(sealed.METHOD_CODE_FILES) | {f"oci/evaluation/{name}" for name in sealed.EVAL_CODE_FILES}
    pfn_inference = (repo / "oci/evaluation/pfn_inference.py").read_text(encoding="utf-8")
    assert "from oci.inference.stage2_diagnostics import best_linear_predictor\n" in pfn_inference

    def module_file(name: str) -> str | None:
        parts = name.split(".")
        for candidate in (repo.joinpath(*parts).with_suffix(".py"), repo.joinpath(*parts, "__init__.py")):
            if candidate.is_file():
                return str(candidate.relative_to(repo))
        return None

    missing: dict[str, str] = {}
    for rel in sorted(hashed):
        tree = ast.parse((repo / rel).read_text(encoding="utf-8"))
        package = ".".join(Path(rel).with_suffix("").parts[:-1])
        nodes = tree.body if rel in _LAZY_IMPORTS_NOT_FOLLOWED else list(ast.walk(tree))
        for node in nodes:
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = ".".join(package.split(".")[: len(package.split(".")) - node.level + 1] + ([base] if base else []))
                names = [base] + [f"{base}.{alias.name}" for alias in node.names]
            for name in names:
                if not name.startswith("oci."):
                    continue
                path = module_file(name)
                if path and not path.endswith("__init__.py") and path not in hashed:
                    missing[path] = rel
    assert not missing, missing
    assert "oci/longitudinal/mmai_v23.py" in hashed


def test_text_stream_tfidf_is_left_out_only_for_tokenless_context():
    from oci.evaluation.heldout_data import CohortInputs, CohortSpec
    from oci.evaluation.sealed_featurizers import TextStreamFeaturizer

    def inputs(texts, n_ctx):
        ids = tuple(f"p{i}" for i in range(len(texts)))
        spec = CohortSpec(arm="validation", generator="notes_only", corpus="c", dgp="d", n_ctx=n_ctx,
                          context_ids=ids[:n_ctx], query_ids=ids[n_ctx:])
        frame = pd.DataFrame({"patient_id": list(ids), "clinical_text": texts})
        t = np.array([0.0, 1.0] * (n_ctx // 2))
        return CohortInputs(spec=spec, patients=frame, t_ctx=t, y_ctx=t)

    featurizer = TextStreamFeaturizer(structured=False)
    # No token at all in the context (single characters): no TF-IDF block, no error.
    X_ctx, _, _, _ = featurizer.featurize(inputs(["a ;", "b", "", "c", "x y"], 4))
    assert X_ctx.shape == (4, 1) and not X_ctx.any()
    # Ordinary notes get the block.
    words = ["patient stable today", "patient fatigue today", "stable fatigue noted", "patient noted", "today"]
    assert featurizer.featurize(inputs(words, 4))[0].shape[1] >= 1
    # Every term pruned (each appears once, min_df 2): an explicit error, not a silent drop.
    unique = [f"token{chr(97 + i)}{chr(97 + i)}" for i in range(24)]
    with pytest.raises(ValueError, match="no terms remain"):
        featurizer.featurize(inputs(unique, 20))


def test_context_size_buckets_pool_large_cohorts_across_corpora():
    from oci.evaluation.sealed_report import _group_keys, _sort_key, context_size_label

    assert [context_size_label(n) for n in (40, 100, 800, 801, 2000, 2470, 5000, 7020, 10000, 16220, 20000, 25000)] \
        == ["n40", "n100", "n800", "n801-2000", "n801-2000", "n2001-5000", "n2001-5000", "n5001-10000",
            "n5001-10000", "n10001-20000", "n10001-20000", "n20001+"]
    keys = _group_keys({"arm": "test_iid", "generator": "notes_only", "n_ctx": 16220, "dgp_mechanism": "V1"})
    assert keys == ["test_iid", "test_iid/notes_only", "test_iid/notes_only/n10001-20000",
                    "test_iid:size:n10001-20000", "test_iid:mech:V"]
    ordered = sorted(["test_iid:size:n10001-20000", "test_iid:size:n100", "test_iid:size:n2001-5000",
                      "test_iid/notes_only/n10001-20000", "test_iid/notes_only/n800", "test_iid"], key=_sort_key)
    assert ordered == ["test_iid", "test_iid/notes_only/n800", "test_iid/notes_only/n10001-20000",
                       "test_iid:size:n100", "test_iid:size:n2001-5000", "test_iid:size:n10001-20000"]
