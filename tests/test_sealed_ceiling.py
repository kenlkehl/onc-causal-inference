"""Tests for the oracle-covariate ceiling (oci/evaluation/sealed_ceiling.py, `sealed ceiling`)."""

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
from oci.evaluation.heldout_data import HeldoutDataError, HeldoutInputReader
from oci.evaluation.sealed_ceiling import (
    CEILING_RUN_KINDS,
    OracleCovariateFeaturizer,
    OracleCovariateReader,
    covariate_matrix,
    documented_frame,
    method_pairs,
    methods_covariates,
)
from tests.test_sealed_eval import _methods_file, write_export


def add_world(root: Path, oracle_root: Path, arm: str) -> None:
    """A world table per corpus whose column ``b`` is the second number in the note text."""

    manifest = json.loads((root / arm / "manifest.json").read_text())
    for entry in manifest["corpora"]:
        base = f"{entry['generator']}/{entry['corpus']}"
        patients = pd.read_parquet(root / arm / base / "patients.parquet")
        values = np.array([[float(p.split("=")[1]) for p in t.split(";")] for t in patients["clinical_text"]])
        n = len(patients)
        world = pd.DataFrame({
            "patient_id": patients["patient_id"], "patient_index": np.arange(n),
            "latent_frailty": values[:, 0], "doc_b": np.ones(n, dtype=bool),
            "a": values[:, 0], "b": values[:, 1], "flag": values[:, 0] > 0,
            "stage": np.where(values[:, 1] > 0, "II", "I"), "is_query": np.zeros(n, dtype=bool),
            "ses_barrier_score": np.arange(n) % 4,
        })
        out = oracle_root / arm / base / "oracle"
        out.mkdir(parents=True, exist_ok=True)
        world.to_parquet(out / "world.parquet", index=False)


class FakeCeilingMethod:
    """Predicts CATE = slope * b from the true covariates."""

    def __init__(self, name: str, slope: float = 0.1) -> None:
        self.name, self.slope = name, slope
        self.featurizer = OracleCovariateFeaturizer()

    def identity(self):
        return {"kind": "fake_ceiling", "slope": str(self.slope), "format_version": 1,
                "checkpoint_sha256": hashlib.sha256(self.name.encode()).hexdigest()}

    def predict(self, inputs):
        _, X_q, _, _ = self.featurizer.featurize(inputs)
        _, _, names = covariate_matrix(inputs.covariates, inputs.n_ctx)
        cate = self.slope * X_q[:, names.index("b")]
        return [CohortPrediction(cohort_id=inputs.spec.cohort_id, method=self.name, cate=cate,
                                 mu0=np.full(len(cate), 0.3), mu1=0.3 + cate)]


def make_fake_ceiling_method(name: str, slope: float = 0.1) -> FakeCeilingMethod:
    return FakeCeilingMethod(name, slope)


def _ceiling_methods(path: Path, entries) -> Path:
    spec = {"schema_version": sealed.METHODS_SCHEMA, "primary_comparator": "flat", "methods": [
        {"name": name, "kind": "python", "factory": "tests.test_sealed_ceiling:make_fake_ceiling_method",
         "kwargs": {"slope": slope}, "role": role, **({"compare_to": target} if target else {})}
        for name, slope, role, target in entries
    ]}
    path.write_text(json.dumps(spec))
    return path


def test_covariate_matrix_encodes_with_context_rows_only():
    frame = pd.DataFrame({
        "patient_id": ["a", "b", "c", "d"], "patient_index": [0, 1, 2, 3], "is_query": [0, 0, 0, 1],
        "latent_frailty": [1.0, 2.0, 3.0, 4.0], "doc_x": [True, False, True, True],
        "x": [1.0, np.nan, 3.0, np.nan], "flag": [True, False, True, False],
        "stage": ["I", "II", "I", "III"], "constant": [5.0, 5.0, 5.0, 9.0],
    })
    X_ctx, X_q, names = covariate_matrix(frame, 3)
    assert names == ["x", "x:missing", "flag", "stage=I", "stage=II"]
    assert X_ctx.tolist() == [[1.0, 0.0, 1.0, 1.0, 0.0], [2.0, 1.0, 0.0, 0.0, 1.0], [3.0, 0.0, 1.0, 1.0, 0.0]]
    # The query row's missing value takes the context median; its unseen level is all zeros.
    assert X_q.tolist() == [[2.0, 1.0, 0.0, 0.0, 0.0]]


def test_documented_covariates_mask_undocumented_values_and_drop_derived_ones():
    frame = pd.DataFrame({
        "patient_id": ["a", "b", "c", "d"], "patient_index": [0, 1, 2, 3], "is_query": [0, 0, 0, 1],
        "latent_frailty": [1.0, 2.0, 3.0, 4.0], "pack_years": [10, 30, 5, 40],
        "doc_pack_years": [True, False, True, False], "creatinine": [0.8, 1.1, 1.4, 0.9],
        "crcl": [90.0, 70.0, 50.0, 80.0], "ecog_band": [0, 1, 0, 2], "crcl_slope_180": [0.1, 0.2, 0.3, 0.4],
        "stage": ["I", "II", "I", "III"], "triage_call_count_90": [0, 2, 1, 0],
    })
    documented = documented_frame(frame)
    # Note-contact counts are documented by the notes themselves and stay in the documented ceiling.
    assert list(documented.columns) == ["pack_years", "creatinine", "stage", "triage_call_count_90"]
    documented = documented.drop(columns=["triage_call_count_90"])
    assert documented["pack_years"].tolist()[0] == 10.0 and np.isnan(documented["pack_years"][1])
    X_ctx, X_q, names = covariate_matrix(documented, 3)
    assert names == ["pack_years", "pack_years:missing", "creatinine", "stage=I", "stage=II"]
    assert X_q.tolist() == [[7.5, 1.0, 0.9, 0.0, 0.0]]
    identity = OracleCovariateFeaturizer("documented").identity()
    assert identity["kind"] == "documented_covariates_v3"
    assert "triage_call_count_90" in identity["note_contact_columns"]
    assert "triage_call_count_90" not in identity["mechanism_modality_summaries"]
    assert OracleCovariateFeaturizer().identity()["kind"] == "oracle_covariates_v2"
    with pytest.raises(ValueError, match="covariates"):
        OracleCovariateFeaturizer("raw")


def test_ceiling_methods_file_uses_one_kind_of_covariates():
    entry = {"name": "pfn", "kind": "python", "factory": "f", "kwargs": {"covariates": "documented"}}
    suite = {"name": "baselines", "kind": "baselines",
             "featurizer": {"kind": "python", "factory": "g", "kwargs": {"covariates": "documented"}}}
    assert methods_covariates({"covariates": "documented", "methods": [entry, suite]}) == "documented"
    assert methods_covariates({"methods": [{"name": "x", "kind": "python", "factory": "f"}]}) == "engineered"
    with pytest.raises(ValueError, match="does not use"):
        methods_covariates({"methods": [entry]})


def test_featurizer_refuses_ordinary_inputs_and_reader_closes(tmp_path):
    write_export(tmp_path, tmp_path, "validation", corpora=1, draws=1)
    add_world(tmp_path, tmp_path, "validation")
    spec = HeldoutInputReader(tmp_path, ["validation"]).cohorts()[0]
    with pytest.raises(HeldoutDataError, match="ceiling command"):
        OracleCovariateFeaturizer().featurize(HeldoutInputReader(tmp_path, ["validation"]).inputs(spec))
    reader = OracleCovariateReader(tmp_path, ["validation"], oracle_root=tmp_path)
    inputs = reader.inputs(spec)
    assert inputs.covariates["patient_id"].tolist() == inputs.patients["patient_id"].tolist()
    X_ctx, X_q, _, _ = OracleCovariateFeaturizer().featurize(inputs)
    assert X_ctx.shape[0] == inputs.n_ctx and X_q.shape[0] == len(spec.query_ids)
    assert len(reader.covariate_hashes) == 1
    reader.freeze()
    reader._covariates.clear()
    with pytest.raises(RuntimeError, match="closed"):
        reader.covariates(spec.arm, spec.generator, spec.corpus)


def test_ceiling_cli_scores_and_compares_with_the_ordinary_run(tmp_path, capsys):
    export = tmp_path / "export"
    write_export(export, export, "validation")
    add_world(export, export, "validation")
    notes_methods = _methods_file(tmp_path / "notes.json",
                                  [("good", 0.1, "model", None, None), ("flat", 0.0, "baseline", None, None)])
    notes_out = tmp_path / "notes_run"
    sealed.main(["run", "--tier", "validation", "--run-kind", "dev", "--methods", str(notes_methods),
                 "--input-root", str(export), "--out", str(notes_out), "--n-boot", "50"])
    ceiling_methods = _ceiling_methods(tmp_path / "ceiling.json", [
        ("good_head", 0.1, "model", "good"), ("flat", 0.0, "baseline", None)])
    out = tmp_path / "ceiling"
    code = sealed.main(["ceiling", "--tier", "validation", "--methods", str(ceiling_methods),
                        "--input-root", str(export), "--out", str(out), "--n-boot", "50",
                        "--jobs", "2", "--compare", str(notes_out / "results.json")])
    assert code == 0
    results = json.loads((out / "results.json").read_text())
    assert results["run_kind"] == CEILING_RUN_KINDS["engineered"]
    assert len(results["covariate_hashes"]) == 3
    assert method_pairs(results, json.loads((notes_out / "results.json").read_text())) == [
        ("flat", "flat"), ("good_head", "good")]
    comparison = json.loads((out / "comparison_dev.json").read_text())
    overall = comparison["groups"]["validation"]["good_head|good|cate_rmse"]
    # The note text holds the same numbers to four decimals, so the two runs nearly agree.
    assert abs(overall["mean"]) < 1e-3 and overall["cohorts"] == 12
    assert "good_head / good" in (out / "comparison_dev.md").read_text()
    # Ordinary prediction cannot use the oracle-covariate methods.
    with pytest.raises(HeldoutDataError, match="ceiling command"):
        sealed.main(["predict", "--tier", "validation", "--run-kind", "misuse", "--methods",
                     str(ceiling_methods),
                     "--input-root", str(export), "--out", str(tmp_path / "misuse")])


def test_test_tier_ceiling_waits_for_unseal(tmp_path):
    root = tmp_path / "sealed_root"
    root.mkdir()
    (root / "SEALED").write_text("sealed\n")
    ledger = tmp_path / "ledger.jsonl"
    with pytest.raises(sealed.SealedRunError, match="only after unseal"):
        sealed.ceiling_paths("test", sealed_root=root, ledger=ledger)
    sealed.append_ledger(ledger, {"event": "unseal", "tier": "test"})
    paths = sealed.ceiling_paths("test", sealed_root=root, ledger=ledger)
    assert not paths.sealed
    assert paths.store == root.resolve() / "unsealed" / CEILING_RUN_KINDS["engineered"] / "predictions"
    documented = sealed.ceiling_paths("test", sealed_root=root, ledger=ledger, covariates="documented")
    assert documented.store == root.resolve() / "unsealed" / CEILING_RUN_KINDS["documented"] / "predictions"
    with pytest.raises(sealed.SealedRunError, match="under the sealed root"):
        sealed.ceiling_paths("test", sealed_root=root, ledger=ledger, out=tmp_path / "x")


def test_ceiling_comparison_groups_keep_secondary_cells_apart():
    from oci.evaluation.sealed_ceiling import _group_order, _groups

    records = [{"arm": "validation", "generator": "notes_only", "n_ctx": n, "dgp_cell": cell}
               for cell in ("primary", "secondary_mnar", None) for n in (100, 800)]
    groups = _groups(records)
    assert len(groups["validation"]) == 4  # primary and cell-less records only
    assert len(groups["validation/n100"]) == 2 and len(groups["validation:secondary_mnar"]) == 2
    assert not any(key.startswith("validation:") and "/" in key for key in groups)
    order = sorted(groups, key=_group_order)
    assert order[0] == "validation" and order[-1] == "validation:secondary_mnar"
