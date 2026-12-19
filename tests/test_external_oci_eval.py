"""Blinding, schema, and end-to-end smoke tests for Tier 3 external OCI cohort evaluation."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from benchmarks.swarm_bench_v1.baselines import get_baseline
from benchmarks.swarm_bench_v1.runner import format_markdown_report
from benchmarks.swarm_bench_v1.schema import CausalPrediction, FactualStudy
from scripts.swarm import eval_external_oci_cohorts as ext


def test_blinding_path_guard_and_manifest_existence() -> None:
    for forbidden in (
        Path("/data1/ken/pcori_dev/fm_heldout/validation"),
        Path("/tmp/foo/test_iid/bar"),
        Path("/tmp/foo/test_shift/bar"),
        Path("/tmp/tier2_locked.py"),
        Path("/tmp/tier2b_locked.py"),
    ):
        with pytest.raises(RuntimeError, match="Blinding violation"):
            ext.assert_safe_visible_path(forbidden)

    specs = ext.get_external_cohort_specs("standard")
    assert len(specs) == 16
    sources = {s.source for s in specs}
    assert sources == {
        "llm_eval",
        "llm_complex",
        "example_multimodal",
        "heldout_val",
        "continuous_val",
    }
    outcomes = {s.outcome_type for s in specs}
    assert outcomes == {"binary", "continuous"}
    modalities = {s.modality for s in specs}
    assert modalities == {"longitudinal_text_only", "multimodal", "tabular_only"}
    for s in specs:
        ext.assert_safe_visible_path(s.path)
        assert s.path.exists(), f"Missing visible external OCI path for {s.study_id}: {s.path}"

    rmst_specs = ext.get_external_cohort_specs("rmst_external")
    assert len(rmst_specs) == 6
    assert {s.source for s in rmst_specs} == {"rmst_val"}
    assert {s.outcome_type for s in rmst_specs} == {"rmst"}
    assert {float(s.extra["horizon_days"]) for s in rmst_specs} == {180.0, 365.0, 730.0}
    for s in rmst_specs:
        ext.assert_safe_visible_path(s.path)
        assert (s.path / "tabular" / s.extra["program"] / f"{s.extra['draw']}.npz").exists()

    combined = ext.get_external_cohort_specs("standard_plus_rmst")
    assert len(combined) == 22
    assert [s.study_id for s in combined[:16]] == [s.study_id for s in specs]
    assert [s.study_id for s in combined[16:]] == [s.study_id for s in rmst_specs]


def test_stage1_factual_loader_never_reads_oracle_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Stage 1 column projection never touches true_*/oracle_* columns or oracle/ dirs."""
    real_read_table = pq.read_table
    requested_calls: list[tuple[Path, list[str] | None]] = []

    def guarded_read_table(source, *args, **kwargs):
        p = Path(source)
        assert "oracle" not in [part.lower() for part in p.parts], f"Oracle file opened in Stage 1: {p}"
        cols = kwargs.get("columns")
        if cols is not None:
            for c in cols:
                low = str(c).lower()
                assert not low.startswith(("true_", "oracle_", "latent_", "ground_truth")), (
                    f"Oracle column {c!r} read in Stage 1 from {p}"
                )
        requested_calls.append((p, None if cols is None else list(cols)))
        return real_read_table(source, *args, **kwargs)

    monkeypatch.setattr(pq, "read_table", guarded_read_table)

    # Test fast sources: llm_eval, llm_complex, example_multimodal, continuous_val
    specs_by_id = {s.study_id: s for s in ext.get_external_cohort_specs("standard")}
    for sid in (
        "oci_llm_cervix_q04_v029",
        "oci_complex_epistatic_bladder",
        "oci_mm_nsclc_1c1m",
        "oci_cont_hetero_pos",
    ):
        study = ext.load_factual_study(specs_by_id[sid])
        study.validate()
        for forbidden_attr in ("mu0_q", "mu1_q", "cate_q", "prop_q", "ate_pop", "regime"):
            assert not hasattr(study, forbidden_attr)
        assert len(study.input_digest()) == 64

    assert len(requested_calls) == 3  # continuous_val reads .npz, not parquet
    for _, cols in requested_calls:
        assert cols is not None and len(cols) > 0


def test_stage2_oracle_loaded_strictly_after_prediction_freeze(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify load_oracle_truth is called ONLY after every estimator's fit_predict finishes."""
    events: list[str] = []
    real_load_oracle = ext.load_oracle_truth

    def traced_oracle(spec):
        events.append(f"oracle:{spec.study_id}")
        return real_load_oracle(spec)

    monkeypatch.setattr(ext, "load_oracle_truth", traced_oracle)

    class SpyEstimator:
        name = "spy_arm_mean"

        def __init__(self) -> None:
            self._inner = get_baseline("arm_mean")

        def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
            events.append(f"predict:{study.study_id}")
            return self._inner.fit_predict(study, seed=seed)

    suite = ext.evaluate_external_oci_suite(
        [SpyEstimator()],
        profile="standard",
        cohort_ids=["oci_llm_cervix_q04_v029", "oci_cont_hetero_pos"],
        seed=0,
    )
    assert events == [
        "predict:oci_llm_cervix_q04_v029",
        "predict:oci_cont_hetero_pos",
        "oracle:oci_llm_cervix_q04_v029",
        "oracle:oci_cont_hetero_pos",
    ]
    assert suite["n_studies"] == 2


def test_smoke_arm_mean_and_crossfit_dr_ridge_across_modalities() -> None:
    """End-to-end CPU smoke test across longitudinal LLM, multimodal NSCLC, and continuous OCI."""
    cohort_ids = [
        "oci_llm_cervix_q04_v029",
        "oci_mm_nsclc_1c1m",
        "oci_cont_hetero_pos",
    ]
    suite = ext.evaluate_external_oci_suite(
        [get_baseline("arm_mean"), get_baseline("crossfit_dr_ridge")],
        profile="standard",
        cohort_ids=cohort_ids,
        seed=0,
    )
    assert suite["n_studies"] == 3
    assert set(suite["results"].keys()) == {"arm_mean", "crossfit_dr_ridge"}

    for method in ("arm_mean", "crossfit_dr_ridge"):
        mres = suite["results"][method]
        assert len(mres["combined_predictions_sha256"]) == 64
        assert len(mres["per_study"]) == 3
        ov = mres["summary"][method]["overall"]
        assert math.isfinite(ov["ate_eif_efficiency_ratio"])
        assert math.isfinite(ov["pooled_het_skill"])
        assert math.isfinite(ov["binary_excess_brier_mean"])
        assert math.isfinite(ov["continuous_r2_ratio_mean"])
        assert math.isfinite(ov["arm_ece_mean_norm"])
        assert ov["coherence_arm_cate_max"] < 1e-12
        md = format_markdown_report(mres)
        assert method in md

    # Cross-fitted DR ridge should outperform unadjusted arm_mean on binary arm calibration/Brier
    am_brier = suite["results"]["arm_mean"]["summary"]["arm_mean"]["overall"]["binary_excess_brier_mean"]
    dr_brier = suite["results"]["crossfit_dr_ridge"]["summary"]["crossfit_dr_ridge"]["overall"][
        "binary_excess_brier_mean"
    ]
    assert dr_brier < am_brier

    tbl = ext.format_comparison_table(suite)
    assert "arm_mean" in tbl and "crossfit_dr_ridge" in tbl


def test_rmst_external_blinding_and_end_to_end_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Stage 1 never touches tabular_oracle/ for RMST and baselines score cleanly."""
    real_np_load = np.load
    stage = {"in_stage1": True}

    def guarded_np_load(file, *args, **kwargs):
        if stage["in_stage1"]:
            assert "tabular_oracle" not in str(file), f"Oracle npz opened in Stage 1: {file}"
        return real_np_load(file, *args, **kwargs)

    monkeypatch.setattr(np, "load", guarded_np_load)

    rmst_specs = ext.get_external_cohort_specs("rmst_external")
    for s in rmst_specs:
        study = ext.load_factual_study(s)
        study.validate()
        assert study.outcome_type == "rmst"
        assert study.rmst_horizon == float(s.extra["horizon_days"])
        assert study.event_time_ctx is not None and float(study.event_time_ctx.min()) >= 0.0
        assert study.event_indicator_ctx is not None and set(
            np.unique(study.event_indicator_ctx)
        ).issubset({0, 1})

    stage["in_stage1"] = False
    suite = ext.evaluate_external_oci_suite(
        [get_baseline("arm_mean"), get_baseline("crossfit_dr_ridge")],
        profile="rmst_external",
        seed=0,
    )
    assert suite["n_studies"] == 6
    for method in ("arm_mean", "crossfit_dr_ridge"):
        mres = suite["results"][method]
        assert len(mres["combined_predictions_sha256"]) == 64
        ov = mres["summary"][method]["overall"]
        assert math.isfinite(ov["ate_eif_efficiency_ratio"])
        assert math.isfinite(ov["rmst_r2_ratio_mean"])
        assert math.isfinite(ov["null_false_het_sd_norm_rms"])
        assert ov["coherence_arm_cate_max"] < 1e-11
        md = format_markdown_report(mres)
        assert "Arms (RMST)" in md

    am_r2 = suite["results"]["arm_mean"]["summary"]["arm_mean"]["overall"]["rmst_r2_ratio_mean"]
    dr_r2 = suite["results"]["crossfit_dr_ridge"]["summary"]["crossfit_dr_ridge"]["overall"][
        "rmst_r2_ratio_mean"
    ]
    assert dr_r2 > am_r2 + 0.3
    tbl = ext.format_comparison_table(suite)
    assert "RMST R²" in tbl


def test_gpu_device_and_estimator_kwarg_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    ext._configure_gpu_device(None)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    ext._configure_gpu_device("1")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    ext._configure_gpu_device("cpu")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""

    est = ext._load_estimator_from_spec(
        "benchmarks.swarm_bench_v1.baselines:CrossFitDRRidgeBaseline?n_folds=3&_name=dr_3fold"
    )
    assert est.n_folds == 3
    assert est.name == "dr_3fold"

    with pytest.raises(ValueError, match="Duplicate estimator name"):
        ext.evaluate_external_oci_suite(
            [get_baseline("arm_mean"), get_baseline("arm_mean")],
            profile="rmst_external",
            cohort_ids=["oci_rmst_null_cov_730"],
        )

