"""SparseTabularCausalPFN at very small P: the ``small_p_fixes`` model switch, the small-P
preprocessing options, cross-fitted inference at P = 1-2, warm starts, and a short CPU
training on the round-1 library restricted to small programs.

``small_p_fixes=False`` (the default) must reproduce the legacy model bit for bit
(``tests/fixtures/tabular_pfn_legacy_golden.pt``).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.nn import functional as F

from oci.evaluation.pfn_inference import (
    crossfit_pfn_nuisances,
    pfn_aipw_ate,
    tabular_pfn_predictor,
)
from oci.tabular_pfn.model import (
    SparseTabularCausalPFN,
    TabularModelConfig,
    _column_sufficient_stats,
    _standardize_context,
    calibrate_role_probabilities,
    checkpoint_format_version,
)
from oci.tabular_pfn.preprocessing import TabularPreprocessor
from oci.tabular_pfn.presets import get_preset
from oci.tabular_pfn.prior import PriorConfig
from oci.tabular_pfn.training import (
    file_sha256,
    load_warm_start_weights,
    run_tabular_training,
    save_tabular_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]
ROUND01 = ROOT / "benchmarks" / "prior_rounds" / "library" / "round_01.json"
GOLDEN = ROOT / "tests" / "fixtures" / "tabular_pfn_legacy_golden.pt"
ROUND01_MODEL = get_preset("SparseTabularCausalPFN_programs_round01")["model"]
#: The round-1 preset's model config (every switch: v3/v4/v5 bases, exact LOO, X^2 and small-P
#: fixes) at a CPU-test width.
SMALL = {
    **ROUND01_MODEL,
    "col_dim": 32, "study_width": 32, "study_layers": 2, "col_attn_layers": 1, "heads": 4, "bins": 17,
    "top_k_nuis": 24, "top_k_cate": 16, "attn_slots": 12, "pair_top_k": 8, "epi_pair_k": 10,
    "ridge_grid_size": 5,
}
KINDS = ("continuous", "nan30", "binary", "binary_nan", "categorical", "constant_with_missing")


@pytest.fixture(scope="module", autouse=True)
def _threads():
    torch.set_num_threads(1)


def _table(p: int, kind: str, n: int, seed: int = 0):
    rng = np.random.default_rng(seed + 31 * p + KINDS.index(kind))
    X = rng.standard_normal((n, p)).astype(np.float32)
    if kind == "nan30":
        X[rng.random(X.shape) < 0.3] = np.nan
    elif kind == "binary":
        X = (X > 0.3).astype(np.float32)
    elif kind == "binary_nan":
        X = (X > 0.3).astype(np.float32)
        X[rng.random(X.shape) < 0.3] = np.nan
    elif kind == "categorical":
        level = rng.integers(0, 3, size=n)
        X[:, 0] = (level == 1).astype(np.float32)
        if p >= 2:
            X[:, 1] = (level == 2).astype(np.float32)
    elif kind == "constant_with_missing":
        X[:, 0] = 1.0
        X[rng.random(n) < 0.4, 0] = np.nan
    M = np.isnan(X).astype(np.float32)
    lin = np.nan_to_num(X[:, 0]) - 0.5 * np.isnan(X[:, 0])
    t = (rng.random(n) < 1.0 / (1.0 + np.exp(-0.8 * lin))).astype(np.float32)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-(0.6 * lin - 0.8 - 0.5 * t)))).astype(np.float32)
    return X, M, t, y


def _run_case(model: SparseTabularCausalPFN, X, M, t, y, n_ctx: int):
    tt = torch.from_numpy
    with torch.inference_mode():
        mem, scale = model.condition(tt(X[:n_ctx]), tt(t[:n_ctx]), tt(y[:n_ctx]), M_ctx=tt(M[:n_ctx]))
        logits, prop = model.query(tt(X[n_ctx:]), mem, scale, M_q=tt(M[n_ctx:]))
        mean, sd = model.risk_stats(logits, scale)
        report = model.column_role_report(mem)
    return mem, logits, prop, mean, sd, report


@pytest.fixture(scope="module")
def small_model():
    torch.manual_seed(3)
    return SparseTabularCausalPFN(TabularModelConfig(**SMALL)).eval()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("p", [1, 2, 3, 5, 20])
def test_round01_model_is_finite_at_small_p(small_model, p, kind):
    X, M, t, y = _table(p, kind, 150)
    mem, logits, prop, mean, sd, report = _run_case(small_model, X, M, t, y, 120)
    for value in (logits, prop, mean, sd):
        assert torch.isfinite(value).all()
    assert len(report) == p
    for row in report:
        assert all(np.isfinite(v) for v in row.values() if isinstance(v, float))
    assert mem.active_col is not None and bool(mem.active_col.all())  # every column takes part


def test_round01_full_size_model_is_finite_on_a_single_presence_only_column():
    torch.manual_seed(0)
    model = SparseTabularCausalPFN(TabularModelConfig(**ROUND01_MODEL)).eval()
    X, M, t, y = _table(1, "constant_with_missing", 140)
    mem, logits, prop, mean, sd, report = _run_case(model, X, M, t, y, 110)
    assert all(torch.isfinite(v).all() for v in (logits, prop, mean, sd))
    assert bool(mem.active_col[0]) and not bool(mem.valid_col[0]) and len(report) == 1


@pytest.mark.parametrize("p", [1, 2])
def test_crossfitted_aipw_runs_at_p_1_and_2(small_model, p):
    X, M, t, y = _table(p, "nan30", 160)
    nuis = crossfit_pfn_nuisances(tabular_pfn_predictor(small_model), X, t, y, M=M, folds=3, seed=0)
    for key in ("mu0", "mu1", "prop", "cate"):
        assert nuis[key].shape == (160,) and np.isfinite(nuis[key]).all()
    ate = pfn_aipw_ate(t, y, nuis)
    assert np.isfinite(ate["ate"]) and np.isfinite(ate["ate_stderr"])


# --- the small_p_fixes switch -------------------------------------------------------------------

def test_small_p_fixes_default_off_and_format():
    assert TabularModelConfig().small_p_fixes is False
    assert TabularModelConfig().small_p_em_min_features == 8
    legacy = {k: v for k, v in SMALL.items() if k not in ("loo_mode", "zero_x2_binary", "small_p_fixes")}
    assert checkpoint_format_version(TabularModelConfig(**legacy)) == 1
    assert checkpoint_format_version(TabularModelConfig(**{**legacy, "small_p_fixes": True})) == 2
    with pytest.raises(ValueError):
        TabularModelConfig(small_p_em_min_features=-1)


def _golden_model(golden, **overrides):
    model = SparseTabularCausalPFN(TabularModelConfig(**{**golden["config"], **overrides})).eval()
    model.load_state_dict(golden["state_dict"])
    return model


def _golden_outputs(model, case):
    with torch.inference_mode():
        ol, pl, sc, _ = model(case["Xc"], case["tc"], case["yc"], case["Xq"], M_ctx=case["Mc"], M_q=case["Mq"])
        mean, sd = model.risk_stats(ol, sc)
    return {"outcome_logits": ol, "prop_logits": pl, "mean": mean, "sd": sd}


def test_small_p_fixes_off_is_bit_identical_and_on_changes_the_model():
    golden = torch.load(GOLDEN, weights_only=False)
    off = _golden_model(golden, small_p_fixes=False)
    on = _golden_model(golden, small_p_fixes=True)
    for name, case in golden["cases"].items():
        out = _golden_outputs(off, case)
        for key, expected in golden["outputs"][name].items():
            assert torch.equal(out[key], expected), (name, key)
        fixed = _golden_outputs(on, case)
        assert all(torch.isfinite(v).all() for v in fixed.values())
    wide = golden["cases"]["wide"]
    assert not torch.equal(_golden_outputs(on, wide)["outcome_logits"], golden["outputs"]["wide"]["outcome_logits"])


def test_mean_top3_corr_averages_over_the_other_columns_only():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(200)
    X = torch.tensor(np.stack([a, a + 0.5 * rng.standard_normal(200)], axis=1), dtype=torch.float32)
    t = torch.tensor((rng.random(200) < 0.5).astype(np.float32))
    y = torch.tensor((rng.random(200) < 0.3).astype(np.float32))
    X_s, X2_s, M_s, *_, valid = _standardize_context(X)
    legacy, _ = _column_sufficient_stats(X_s, X2_s, M_s, t, y, valid)
    fixed, _ = _column_sufficient_stats(X_s, X2_s, M_s, t, y, valid, small_p_fixes=True, value_valid=valid)
    corr = abs(float(np.corrcoef(X[:, 0], X[:, 1])[0, 1]))
    assert float(fixed[0, 23]) == pytest.approx(corr, abs=1e-4)  # mean_top3_corr
    assert float(legacy[0, 23]) == pytest.approx(corr / 2.0, abs=1e-4)  # self-zero averaged in
    one, _ = _column_sufficient_stats(X_s[:, :1], X2_s[:, :1], M_s[:, :1], t, y, valid[:1], small_p_fixes=True)
    assert float(one[0, 23]) == 0.0


def test_presence_only_columns_keep_their_missingness_channel(small_model):
    X, M, t, y = _table(3, "constant_with_missing", 150)
    mem, *_ = _run_case(small_model, X, M, t, y, 120)
    assert not bool(mem.valid_col[0]) and bool(mem.active_col[0])
    v_q, _, _, _, M_c, *_ = small_model._query_solver_stats(torch.from_numpy(X[120:]),
                                                                torch.from_numpy(M[120:]), mem)
    assert float(M_c[:, 0].abs().sum()) > 0 and float(v_q[:, 0].abs().sum()) == 0.0
    legacy = SparseTabularCausalPFN(TabularModelConfig(**{**SMALL, "small_p_fixes": False})).eval()
    legacy.load_state_dict(small_model.state_dict())
    mem_l, *_ = _run_case(legacy, X, M, t, y, 120)
    assert mem_l.active_col is None and mem_l.xsat_valid is None
    assert int(mem_l.nuis_idx.numel()) == 3 and not bool(mem_l.valid_col[0])


def test_saturating_channel_is_zeroed_on_two_valued_columns(small_model):
    X, M, t, y = _table(4, "binary", 150)
    X[:, 3] = np.random.default_rng(5).standard_normal(150).astype(np.float32)
    mem, *_ = _run_case(small_model, X, M, t, y, 120)
    assert mem.xsat_valid.tolist() == [False, False, False, True]
    _, _, _, X_sat, _, *_ = small_model._query_solver_stats(torch.from_numpy(X[120:]), torch.from_numpy(M[120:]), mem)
    assert float(X_sat[:, :3].abs().sum()) == 0.0 and float(X_sat[:, 3].abs().sum()) > 0


def test_role_calibration_is_skipped_below_the_threshold(small_model):
    X, M, t, y = _table(3, "continuous", 150)
    mem, *_ = _run_case(small_model, X, M, t, y, 120)
    report = small_model.column_role_report(mem, calibrated=True)
    raw = F.softmax(mem.role_logits.float(), dim=-1).numpy()
    by_name = {r["feature"]: r for r in report}
    for j in range(3):
        assert by_name[f"x_{j}"]["p_noise"] == pytest.approx(float(raw[j, 0]), abs=1e-6)
    logits = np.random.default_rng(0).standard_normal((5, 6))
    probs, pi, c_null = calibrate_role_probabilities(logits, min_features=8)
    assert np.allclose(probs, np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)) and c_null == 1.0
    assert pi == pytest.approx(float((1 - probs[:, 0]).mean()))
    em, _, _ = calibrate_role_probabilities(logits)
    assert not np.allclose(em, probs)


# --- preprocessing ------------------------------------------------------------------------------

def _pa_table(cols: dict) -> pa.Table:
    return pa.table(cols)


def test_presence_only_columns_become_presence_indicators():
    vals = [1.0, None, 1.0, 1.0, None, 1.0, None, 1.0]
    tbl = _pa_table({"lab_drawn": vals})
    with pytest.raises(ValueError, match="No non-constant"):
        TabularPreprocessor().fit(tbl, ["lab_drawn"])
    pre = TabularPreprocessor(keep_presence_only_columns=True)
    X, M = pre.fit_transform(tbl, ["lab_drawn"])
    assert pre.feature_names == ["lab_drawn__present"]
    assert X[:, 0].tolist() == [1.0 if v is not None else 0.0 for v in vals] and not M.any()
    # A strictly constant, fully observed column is still dropped.
    tbl2 = _pa_table({"lab_drawn": vals, "flag": [1.0] * 8, "age": [float(i) for i in range(8)]})
    pre2 = TabularPreprocessor(keep_presence_only_columns=True).fit(tbl2, ["lab_drawn", "flag", "age"])
    assert pre2.feature_names == ["lab_drawn__present", "age"]


def test_two_level_categoricals_keep_one_indicator():
    sex = ["F", "M", "F", "F", "M", "F", "M", "F", "F"]
    tbl = _pa_table({"sex": sex, "stage": ["I", "II", "III", "I", "II", "III", "I", "II", "III"]})
    default = TabularPreprocessor().fit(tbl, ["sex", "stage"])
    assert default.feature_names == ["sex==F", "sex==M", "stage==I", "stage==II", "stage==III"]
    pre = TabularPreprocessor(drop_reference_level=True)
    X, _ = pre.fit_transform(tbl, ["sex", "stage"])
    assert pre.feature_names == ["sex==M", "stage==I", "stage==II", "stage==III"]
    assert X[:, 0].tolist() == [1.0 if s == "M" else 0.0 for s in sex]


def test_preprocessor_options_follow_the_model_config():
    on = TabularPreprocessor.for_model_config(TabularModelConfig(**SMALL))
    off = TabularPreprocessor.for_model_config(TabularModelConfig())
    assert on.keep_presence_only_columns and on.drop_reference_level
    assert not off.keep_presence_only_columns and not off.drop_reference_level


def test_predict_uses_the_small_p_preprocessing_for_small_p_checkpoints(small_model, tmp_path):
    from oci.tabular_pfn.cli import predict_tabular

    rng = np.random.default_rng(2)
    n = 120
    drawn = rng.random(n) < 0.6
    t = (rng.random(n) < np.where(drawn, 0.6, 0.3)).astype(int)
    y = (rng.random(n) < 0.3).astype(int)
    tbl = pa.table({"patient_id": list(range(n)), "treatment_indicator": t, "outcome_indicator": y,
                    "lab_drawn": [1.0 if d else None for d in drawn]})
    path = tmp_path / "cohort.parquet"
    pq.write_table(tbl, path)
    rows = predict_tabular(small_model, path, None, tmp_path / "pred.parquet", cv_folds=3)
    out = pq.read_table(tmp_path / "pred.parquet")
    assert rows == n and np.isfinite(np.asarray(out["risk_difference"])).all()
    legacy = SparseTabularCausalPFN(TabularModelConfig(**{**SMALL, "small_p_fixes": False})).eval()
    with pytest.raises(ValueError, match="No non-constant"):
        predict_tabular(legacy, path, None, tmp_path / "pred2.parquet", cv_folds=3)


# --- warm starts --------------------------------------------------------------------------------

TINY = {"col_dim": 16, "study_width": 16, "heads": 2, "study_layers": 1, "col_attn_layers": 1, "bins": 9,
        "top_k_nuis": 8, "top_k_cate": 8, "attn_slots": 4}


def test_warm_start_keeps_the_run_config_and_records_the_source(tmp_path):
    src_cfg = TabularModelConfig(**TINY)
    torch.manual_seed(1)
    src_model = SparseTabularCausalPFN(src_cfg)
    src = tmp_path / "src"
    save_tabular_checkpoint(src / "checkpoint.pt", src_model, None, 7, {}, PriorConfig())
    run = tmp_path / "run"
    new_cfg = TabularModelConfig(**{**TINY, "small_p_fixes": True, "loo_mode": "exact", "zero_x2_binary": True})
    run_tabular_training(run, 1, "cpu", cfg=new_cfg, prior=PriorConfig(min_features=6, max_features=12),
                         min_context_size=40, context_size=60, query_size=16, grad_accum_steps=1, lr=0.0,
                         warmup_steps=0, save_every=1, eval_every=0, seed=5, init_from=src)
    saved = torch.load(run / "checkpoint.pt", weights_only=False)
    assert saved["model"] == asdict(new_cfg)
    assert saved["settings"]["init_from_sha256"] == file_sha256(src / "checkpoint.pt")
    assert saved["settings"]["init_from_step"] == 7
    for key, value in src_model.state_dict().items():
        assert torch.equal(saved["weights"][key], value), key  # lr = 0: weights are the source's
    wide = SparseTabularCausalPFN(TabularModelConfig(**{**TINY, "col_dim": 32, "study_width": 32}))
    with pytest.raises(ValueError, match="shape-compatible"):
        load_warm_start_weights(wide, src_model.state_dict())


def test_train_args_record_the_warm_start_checkpoint(monkeypatch, tmp_path):
    from oci.tabular_pfn import cli

    src = tmp_path / "src"
    save_tabular_checkpoint(src / "checkpoint.pt", SparseTabularCausalPFN(TabularModelConfig(**TINY)), None, 3, {},
                            PriorConfig())
    monkeypatch.setattr(cli, "run_tabular_training", lambda *a, **k: None)
    cli.main(["train", "--run-dir", str(tmp_path / "run"), "--steps", "5", "--device", "cpu",
              "--init-from", str(src), "--col-dim", "16", "--study-width", "16", "--heads", "2"])
    record = json.loads((tmp_path / "run" / "train_args.json").read_text())
    assert record["init_from"] == {"path": str(src / "checkpoint.pt"),
                                   "sha256": file_sha256(src / "checkpoint.pt"), "step": 3}


# --- a short training on small programs ---------------------------------------------------------

def _small_library(tmp_path: Path) -> Path:
    raw = json.loads(ROUND01.read_text())
    raw["grammar"]["macros"] = [m for m in raw["grammar"]["macros"] if "program" in m]
    raw["grammar"]["regimes"] = [r for r in raw["grammar"]["regimes"] if r["name"] == "simple"]
    raw["padding"]["none_prob"] = 1.0
    path = tmp_path / "small_p_library.json"
    path.write_text(json.dumps(raw))
    return path


def test_short_cpu_training_on_small_programs_reduces_the_loss(tmp_path):
    lib = _small_library(tmp_path)
    cfg = TabularModelConfig(**SMALL)
    prior = replace(PriorConfig(), library_path=str(lib))
    run = tmp_path / "run"
    run_tabular_training(run, 200, "cpu", cfg=cfg, prior=prior, min_context_size=60, context_size=160,
                         query_size=32, grad_accum_steps=2, lr=1e-3, warmup_steps=20, save_every=0,
                         eval_every=0, seed=1)
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 200 and max(r["mean_p"] for r in rows) <= 25
    loss = np.array([r["loss"] for r in rows])
    assert np.isfinite(loss).all()
    assert loss[-50:].mean() < loss[:50].mean()


def test_training_evaluation_logs_family_p_bucket_and_small_p_monitor_metrics(tmp_path, monkeypatch):
    from oci.tabular_pfn import training

    monkeypatch.setattr(training, "SMALL_P_MONITOR_STUDIES", 4)
    lib = tmp_path / "lib.json"
    shutil.copy(ROUND01, lib)
    cfg = TabularModelConfig(**TINY)
    prior = replace(PriorConfig(min_features=20, max_features=40), library_path=str(lib))
    run = tmp_path / "run"
    run_tabular_training(run, 1, "cpu", cfg=cfg, prior=prior, min_context_size=40, context_size=60,
                         query_size=16, grad_accum_steps=1, save_every=0, eval_every=1, eval_studies=6,
                         eval_context_size=60, eval_num_features=None, seed=2)
    (row,) = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert any(k.startswith("eval_by_family/") and k.endswith("/cate_rmse") for k in row)
    assert any(k.startswith("eval_by_p/") for k in row)
    assert np.isfinite(row["eval_smallp_cate_rmse"]) and "eval_smallp_by_p/p_le_5/cate_rmse" in row
    assert all(isinstance(v, (int, float)) for k, v in row.items() if k.startswith("eval_") and not k.endswith("_study_diagnostics"))
    assert len(row["eval_study_diagnostics"]) == 6
