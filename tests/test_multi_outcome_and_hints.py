"""Comprehensive tests for multi-outcome (binary, continuous, Cox survival),
loss-component magnitude balance, user-designated confounder/modifier hints,
and pre-structured tabular covariate fusion into MultimodalTabularPFN.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import causal_programs as cp
from oci.evaluation import pfn_inference as inf
from oci.evaluation import sealed_fm_methods as fm
from oci.evaluation.heldout_data import CohortInputs, CohortSpec
from oci.longitudinal import multimodal_pfn as mm
from oci.longitudinal.multimodal_pfn_presets import get_preset as get_mm_preset
from oci.longitudinal.multimodal_predict import _read_inputs, predict_multimodal
from oci.tabular_pfn.cli import main as tabular_main
from oci.tabular_pfn.cli import predict_tabular
from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig
from oci.tabular_pfn.outcomes import (
    RoleHintSpec,
    breslow_baseline_curve,
    breslow_cumulative_hazard,
    build_role_hints_array,
    format_monitor_cate,
    format_prediction_columns,
    merge_role_hint_specs,
    normalize_outcome_type,
    parse_role_hints_json,
    predict_survival_at_horizons,
    training_monitor_metrics,
    validate_context_outcome,
)
from oci.tabular_pfn.presets import get_preset as get_tab_preset
from oci.tabular_pfn.prior import PriorConfig, sample_tabular_study
from oci.tabular_pfn.training import (
    flatten_eval_metrics,
    load_warm_start_weights,
    parameter_group_name,
    probe_gradient_balance,
    run_tabular_training,
    save_tabular_checkpoint,
)
from tests.test_multimodal_pfn import _make_tiny_bert, _tiny_v4_config
from tests.test_sealed_fm_methods import _inputs, _rows, _small_dims


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _small_multi_cfg(**overrides) -> TabularModelConfig:
    base = dict(
        col_dim=32,
        study_width=32,
        study_layers=2,
        col_attn_layers=1,
        heads=4,
        bins=33,
        top_k_nuis=12,
        top_k_cate=10,
        attn_slots=6,
        ridge_grid_size=3,
        decouple_rlearner_propensity=True,
        use_v3_solver_basis=True,
        use_v4_interactions=True,
        use_v5_epistasis=True,
        pair_top_k=6,
        epi_pair_k=4,
        loo_mode="exact",
        small_p_fixes=True,
        zero_x2_binary=True,
        enable_multi_outcome=True,
        enable_role_hints=True,
        cate_loss_normalize=True,
        cate_loss_type="rmse_mse",
        cate_loss_weight=3.0,
        ard_cate_loss_weight=0.75,
    )
    base.update(overrides)
    return TabularModelConfig(**base)


def _simulate_survival_cohort(
    n_ctx: int = 240,
    n_q: int = 64,
    p: int = 24,
    *,
    seed: int = 123,
    time_scale: float = 1.0,
    censor_dep: float = 0.4,
):
    """Weibull PH cohort with heterogeneous log-HR and covariate-dependent right censoring."""
    rng = np.random.default_rng(seed)
    n = n_ctx + n_q
    X = rng.standard_normal((n, p)).astype(np.float32)
    e = 1.0 / (1.0 + np.exp(-(0.55 * X[:, 0] - 0.35 * X[:, 1])))
    t = (rng.random(n) < e).astype(np.float32)

    eta0 = 0.65 * X[:, 0] - 0.40 * X[:, 2]
    tau = -0.60 + 0.85 * X[:, 1]
    eta1 = eta0 + tau
    eta_obs = np.where(t > 0.5, eta1, eta0)

    shape = 1.35
    u_ev = rng.uniform(1e-6, 1.0 - 1e-6, size=n)
    t_event = time_scale * ((-np.log(u_ev)) * np.exp(-eta_obs)) ** (1.0 / shape)
    # Covariate-dependent independent censoring: C _|_ T_event | X, A
    u_c = rng.uniform(1e-6, 1.0 - 1e-6, size=n)
    c_lin = censor_dep * (0.6 * X[:, 0] + 0.4 * X[:, 3])
    t_cens = time_scale * 1.45 * ((-np.log(u_c)) * np.exp(-c_lin)) ** (1.0 / shape)

    time = np.minimum(t_event, t_cens).astype(np.float32)
    event = (t_event <= t_cens).astype(np.float32)
    return {
        "X_ctx": X[:n_ctx],
        "X_q": X[n_ctx:],
        "t_ctx": t[:n_ctx],
        "time_ctx": time[:n_ctx],
        "event_ctx": event[:n_ctx],
        "eta0_q": eta0[n_ctx:].astype(np.float32),
        "eta1_q": eta1[n_ctx:].astype(np.float32),
        "tau_q": tau[n_ctx:].astype(np.float32),
        "e_q": e[n_ctx:].astype(np.float32),
    }


def _make_mm_checkpoint(tmp_path: Path, *, multi_outcome: bool = True, rmst: bool = False):
    bert, tok, bpath = _make_tiny_bert(tmp_path)
    tab = SparseTabularCausalPFN(
        _small_multi_cfg(
            study_layers=2,
            bins=17,
            enable_multi_outcome=multi_outcome,
            enable_rmst=rmst,
            enable_role_hints=multi_outcome,
        )
    )
    with torch.no_grad():
        tab.attn_residual_scale.fill_(0.5)
        tab.prop_residual_scale.fill_(0.5)
    mcfg = mm.MultimodalPFNConfig(
        learned_temporal_dim=4,
        event_width=32,
        event_layers=1,
        event_heads=4,
        temporal_chunk_size=10,
        enable_note_numeric_stream=True,
        enable_text_adapter=True,
        note_chunk_pooling=True,
        note_type_embedding=True,
        enable_presence_features=True,
        cross_modal_clock_dim=4,
    )
    fcfg = _small_dims(mm.EXPLICIT_FEATURE_PRESETS["multimodal_presence_chunks64_rich_2026-12-11"])
    model = mm.MultimodalTabularPFN(bert, tok, tab, mcfg, fcfg, backbone_path=str(bpath)).eval()
    run_dir = tmp_path / "mm_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    mm.save_multimodal_pfn_checkpoint(
        run_dir / "checkpoint.pt", model, None, None, 5, {},
        PriorConfig(continuous_outcome_prob=.25, survival_outcome_prob=.25,
                    survival_estimand="rmst" if rmst else "log_hr") if multi_outcome else PriorConfig(),
    )
    return run_dir, model, bpath


# ---------------------------------------------------------------------------
# 1. Core outcome math, Cox Breslow utilities, & role-hint parsing
# ---------------------------------------------------------------------------


def test_outcome_normalization_and_validation():
    assert normalize_outcome_type("binary") == "binary"
    assert normalize_outcome_type("continuous") == "continuous"
    for alias in ("survival", "time_to_event", "time-to-event", "tte", "cox"):
        assert normalize_outcome_type(alias) == "survival"
    with pytest.raises(ValueError, match="Unsupported outcome_type"):
        normalize_outcome_type("multinomial")

    t2 = np.array([0, 1])
    t3 = np.array([0, 1, 0])
    t4 = np.array([0, 1, 0, 1])
    validate_context_outcome(t4, np.array([0, 1, 0, 1]), outcome_type="binary")
    with pytest.raises(ValueError, match="binary"):
        validate_context_outcome(t3, np.array([0, 2, 1]), outcome_type="binary")

    validate_context_outcome(t3, np.array([-10.5, 0.0, 42.3]), outcome_type="continuous")
    with pytest.raises(ValueError, match="finite"):
        validate_context_outcome(t2, np.array([1.0, np.nan]), outcome_type="continuous")

    validate_context_outcome(
        t3, np.array([1.5, 3.0, 2.0]), outcome_type="survival", event=np.array([1, 0, 1])
    )
    with pytest.raises(ValueError, match="event"):
        validate_context_outcome(t2, np.array([1.5, 3.0]), outcome_type="survival", event=None)
    with pytest.raises(ValueError, match="strictly positive"):
        validate_context_outcome(
            t2, np.array([0.0, 3.0]), outcome_type="survival", event=np.array([1, 0])
        )
    with pytest.raises(ValueError, match="at least one observed event"):
        validate_context_outcome(
            t2, np.array([1.0, 3.0]), outcome_type="survival", event=np.array([0, 0])
        )


def test_breslow_martingale_exactness_ties_and_time_unit_invariance():
    # Include deliberate tied event times and censored observations
    time = torch.tensor([1.0, 2.0, 2.0, 2.0, 4.5, 4.5, 7.0, 10.0], dtype=torch.float32)
    event = torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=torch.float32)
    eta = torch.tensor([-0.6, 0.4, -0.2, 0.9, 0.1, -0.5, 0.3, 0.7], dtype=torch.float32)

    H0 = breslow_cumulative_hazard(time, event, eta)
    expected = H0 * torch.exp(eta.double()).float()
    # Exact martingale sum zero identity under Breslow baseline hazard
    assert abs(float((event - expected).sum().item())) < 1e-5

    # Exact time-unit scaling invariance (days vs years)
    H0_scaled = breslow_cumulative_hazard(time * 365.25, event, eta)
    torch.testing.assert_close(H0_scaled, H0, atol=1e-6, rtol=1e-6)

    # Survival curves are monotone in horizon and decreasing in log-hazard
    t_grid, H_grid = breslow_baseline_curve(time.numpy(), event.numpy(), eta.numpy())
    assert np.all(np.diff(H_grid) >= -1e-12)
    surv = predict_survival_at_horizons(
        t_grid, H_grid, np.array([-1.0, 0.0, 1.0]), horizons=[1.0, 3.0, 6.0]
    )
    assert surv.shape == (3, 3)
    assert np.all(np.diff(surv, axis=1) <= 1e-9)  # decreasing in horizon
    assert np.all(np.diff(surv, axis=0) <= 1e-9)  # higher log-hazard -> lower survival


def test_role_hint_parsing_expansion_and_oracle_rejection(tmp_path):
    spec_path = tmp_path / "features.json"
    spec_path.write_text(
        json.dumps(
            {
                "confounders": ["age", "stage"],
                "modifiers": ["biomarker", "stage"],
            }
        ),
        encoding="utf-8",
    )
    parsed = parse_role_hints_json(spec_path)
    assert parsed.confounder_cols == ("age", "stage")
    assert parsed.modifier_cols == ("biomarker", "stage")

    # List-of-dicts OCI format also supported
    list_spec = parse_role_hints_json(
        [
            {"name": "age", "role": "confounder"},
            {"name": "biomarker", "role": "effect_modifier"},
            {"name": "stage", "role": "both"},
        ]
    )
    assert list_spec.confounder_cols == ("age", "stage")
    assert list_spec.modifier_cols == ("biomarker", "stage")

    merged = merge_role_hint_specs(
        confounder_cols=["ecog,age"],
        modifier_cols=["pd_l1"],
        features_json=spec_path,
    )
    # Parent-to-child one-hot propagation: "stage" expands to stage=II, stage=III
    feat_names = ["age", "stage=II", "stage=III", "biomarker=pos", "ecog", "noise_col"]
    sources = ["age", "stage", "stage", "biomarker", "ecog", "noise_col"]
    arr = build_role_hints_array(feat_names, merged, source_columns=sources, strict=False)
    assert arr is not None and arr.shape == (6, 2)
    assert list(arr[:, 0]) == [1.0, 1.0, 1.0, 0.0, 1.0, 0.0]
    assert list(arr[:, 1]) == [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]

    # Oracle-prefixed names are strictly rejected
    with pytest.raises(ValueError, match="Oracle-prefixed"):
        merge_role_hint_specs(confounder_cols=["true_y0"])
    with pytest.raises(ValueError, match="Oracle-prefixed"):
        merge_role_hint_specs(modifier_cols=["oracle_cate"])


# ---------------------------------------------------------------------------
# 2. causal_programs continuous (identity) & Cox survival (cox) links
# ---------------------------------------------------------------------------


def test_causal_programs_continuous_and_survival_links_and_grammar():
    cols = [
        {"name": "x0", "type": "continuous_gaussian", "role": "confounder"},
        {"name": "x1", "type": "continuous_gaussian", "role": "modifier"},
    ]
    prog_cont = {
        "schema": "causal_program_v1",
        "kind": "tabular",
        "cell": "primary",
        "columns": cols,
        "treatment": {"op": "col", "name": "x0"},
        "outcome": {"op": "col", "name": "x0"},
        "effect": {"op": "col", "name": "x1"},
        "link": "identity",
        "targets": {
            "treat_rate": 0.5,
            "regime": "benefit",
            "effect_size": 0.6,
            "control_mean": 50.0,
            "noise_sd": 1.0,
        },
    }
    sim_c = cp.simulate(prog_cont, 300, 11)
    assert sim_c["meta"]["outcome_type"] == "continuous"
    assert np.isfinite(sim_c["y"]).all()
    assert abs(float(sim_c["true_y0"].mean()) - 50.0) < 2.0
    np.testing.assert_allclose(sim_c["true_ite"], sim_c["true_y1"] - sim_c["true_y0"], atol=1e-5)

    prog_surv = {
        "schema": "causal_program_v1",
        "kind": "tabular",
        "cell": "primary",
        "columns": cols,
        "treatment": {"op": "col", "name": "x0"},
        "outcome": {"op": "col", "name": "x0"},
        "effect": {"op": "col", "name": "x1"},
        "link": "cox",
        "targets": {
            "treat_rate": 0.5,
            "regime": "benefit",
            "effect_size": 0.6,
            "event_rate": 0.65,
            "weibull_shape": 1.3,
            "censor_dependence": 0.35,
        },
    }
    sim_s = cp.simulate(prog_surv, 600, 17)
    assert sim_s["meta"]["outcome_type"] == "survival"
    assert (sim_s["y"] > 0).all()
    assert np.isin(sim_s["event"], [0.0, 1.0]).all()
    assert 0.50 <= float(sim_s["event"].mean()) <= 0.80

    # simulate_on_records works for survival record programs
    rec_surv = {
        "schema": "causal_program_v1",
        "kind": "record",
        "cell": "primary",
        "requires": ["x0", "x1"],
        "treatment": {"op": "col", "name": "x0"},
        "outcome": {"op": "col", "name": "x0"},
        "effect": {"op": "col", "name": "x1"},
        "link": "cox",
        "targets": {
            "treat_rate": 0.5,
            "regime": "benefit",
            "effect_size": 0.5,
            "event_rate": 0.6,
            "weibull_shape": 1.2,
            "censor_dependence": 0.2,
        },
    }
    rng = np.random.default_rng(5)
    recs = {"x0": rng.standard_normal(200), "x1": rng.standard_normal(200)}
    rs = cp.simulate_on_records(rec_surv, recs, 19)
    assert rs["meta"]["outcome_type"] == "survival"
    assert (rs["y"] > 0).all() and rs["event"].sum() > 20

    # Grammar extended with identity & cox links samples and scores exact DL finitely
    manifest = json.loads(cp.DEFAULT_GRAMMAR_PATH.read_text(encoding="utf-8"))
    manifest["base"]["link"] = {"logit": 0.2, "identity": 0.4, "cox": 0.4}
    manifest["base"]["targets"]["control_mean"] = {"grid": [-10.0, 0.0, 10.0]}
    manifest["base"]["targets"]["noise_sd"] = {"grid": [0.5, 1.0, 2.0]}
    manifest["base"]["targets"]["event_rate"] = {"grid": [0.4, 0.6, 0.8]}
    manifest["base"]["targets"]["weibull_shape"] = {"grid": [0.8, 1.0, 1.5]}
    manifest["base"]["targets"]["censor_dependence"] = {"grid": [0.0, 0.3]}
    for reg in manifest["regimes"]:
        reg.pop("link", None)
    g = cp.Grammar(manifest)
    seen = set()
    for s in range(25):
        pr = cp.sample_program(g, np.random.default_rng(1000 + s))
        seen.add(pr["link"])
        dl = cp.description_length(pr, g)
        assert not dl.out_of_support and dl.bits is not None and np.isfinite(dl.bits)
        out = cp.simulate(pr, 60, 2000 + s)
        assert np.isfinite(out["y"]).all()
    assert "identity" in seen and "cox" in seen

    # Binary program canonicalization & SHA-256 unchanged
    p_bin = json.loads((cp.EXAMPLES_DIR / "one_confounder_one_modifier.json").read_text())
    assert len(cp.program_sha256(p_bin)) == 64


# ---------------------------------------------------------------------------
# 3. SparseTabularCausalPFN: continuous invariance, Cox survival, loss balance, role hints
# ---------------------------------------------------------------------------


def test_continuous_exact_affine_invariance_and_signal_recovery():
    torch.manual_seed(7)
    model = SparseTabularCausalPFN(_small_multi_cfg()).eval()
    rng = np.random.default_rng(31)
    n_ctx, n_q, p = 200, 48, 20
    X = rng.standard_normal((n_ctx + n_q, p)).astype(np.float32)
    e = 1.0 / (1.0 + np.exp(-(0.5 * X[:, 0])))
    t = (rng.random(n_ctx + n_q) < e).astype(np.float32)
    y0 = 2.0 * X[:, 0] - 1.2 * X[:, 2]
    tau = 1.5 + 1.8 * X[:, 1]
    y = (y0 + t * tau + rng.normal(0.0, 0.5, size=n_ctx + n_q)).astype(np.float32)

    X_c, X_q = torch.from_numpy(X[:n_ctx]), torch.from_numpy(X[n_ctx:])
    t_c, y_c = torch.from_numpy(t[:n_ctx]), torch.from_numpy(y[:n_ctx])

    with torch.inference_mode():
        ol1, pl1, sc1, _ = model(X_c, t_c, y_c, X_q, outcome_type="continuous")
        m1, sd1 = model.risk_stats(ol1, sc1)

        # Affine transform Y -> 75 * Y - 240
        a, b = 75.0, -240.0
        ol2, pl2, sc2, _ = model(X_c, t_c, a * y_c + b, X_q, outcome_type="continuous")
        m2, sd2 = model.risk_stats(ol2, sc2)

    torch.testing.assert_close(ol2, ol1, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(pl2, pl1, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(m2, a * m1 + b, atol=2e-2, rtol=5e-4)
    torch.testing.assert_close(sd2, abs(a) * sd1, atol=2e-2, rtol=5e-4)

    # Zero-shot solver head recovers heterogeneous continuous CATE correlation cleanly
    pred_cate = (m1[:, 1] - m1[:, 0]).numpy()
    corr = float(np.corrcoef(pred_cate, tau[n_ctx:])[0, 1])
    assert corr > 0.65


def test_survival_time_unit_invariance_cox_recovery_and_inference():
    torch.manual_seed(13)
    model = SparseTabularCausalPFN(_small_multi_cfg()).eval()
    # Use p=8 <= top_k_cate=10 so untrained random screening never drops the true modifier col 1
    coh = _simulate_survival_cohort(n_ctx=260, n_q=64, p=8, seed=77, time_scale=1.0)

    X_c = torch.from_numpy(coh["X_ctx"])
    X_q = torch.from_numpy(coh["X_q"])
    t_c = torch.from_numpy(coh["t_ctx"])
    y_c = torch.from_numpy(coh["time_ctx"])
    ev_c = torch.from_numpy(coh["event_ctx"])

    with torch.inference_mode():
        ol1, pl1, sc1, _ = model(X_c, t_c, y_c, X_q, outcome_type="survival", event_ctx=ev_c)
        m1, sd1 = model.risk_stats(ol1, sc1)

        # Exact time-unit scaling invariance (years -> days)
        ol2, pl2, sc2, _ = model(
            X_c, t_c, y_c * 365.25, X_q, outcome_type="survival", event_ctx=ev_c
        )
        m2, sd2 = model.risk_stats(ol2, sc2)

    torch.testing.assert_close(ol2, ol1, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(m2, m1, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sd2, sd1, atol=1e-5, rtol=1e-5)

    # Zero-shot Cox Robinson R-learner recovers sign & heterogeneity of log-HR even untrained
    pred_log_hr = (m1[:, 1] - m1[:, 0]).numpy()
    corr = float(np.corrcoef(pred_log_hr, coh["tau_q"])[0, 1])
    assert corr > 0.35
    assert float(pred_log_hr.mean()) < 0.0  # true mean log-HR ~ -0.60

    # Streaming vs dense parity on survival + role hints
    hints = np.zeros((coh["X_ctx"].shape[1], 2), dtype=np.float32)
    hints[0, 0] = 1.0
    hints[1, 1] = 1.0
    with torch.inference_mode():
        mem_d, sc_d = model.condition(
            X_c, t_c, y_c, outcome_type="survival", event_ctx=ev_c, role_hints=hints
        )
        ol_d, pl_d = model.query(X_q, mem_d, sc_d)
        mem_s, sc_s = model.condition(
            X_c, t_c, y_c, outcome_type="survival", event_ctx=ev_c,
            role_hints=hints, inference_batch_size=16,
        )
        ol_s, pl_s = model.query(X_q, mem_s, sc_s)
    torch.testing.assert_close(ol_s, ol_d, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(pl_s, pl_d, atol=2e-5, rtol=2e-5)

    # A log HR prediction does not license AIPW intervals or a BLP test on censored times.
    pred_fn = inf.tabular_pfn_predictor(model, "cpu", outcome_type="survival", role_hints=hints)
    cpred, details = inf.pfn_cohort_prediction(
        pred_fn,
        coh["X_ctx"],
        coh["t_ctx"],
        coh["time_ctx"],
        coh["X_q"],
        cohort_id="surv_0",
        method="tab_surv",
        crossfit_folds=3,
        seed=42,
        outcome_type="survival",
        event_ctx=coh["event_ctx"],
    )
    assert cpred.ate is None and cpred.ate_lo is None and cpred.ate_hi is None
    assert np.isfinite(cpred.cate).all() and cpred.cate.mean() < 0
    assert details == {"estimand": "conditional_log_hazard_ratio", "inference": "prediction_only"}


def test_binary_checkpoint_warns_about_nonbinary_predictions():
    model = SparseTabularCausalPFN(_small_multi_cfg(enable_multi_outcome=False)).eval()
    rng = np.random.default_rng(31)
    with torch.inference_mode(), pytest.warns(UserWarning, match="multi-outcome conditioning disabled"):
        model.condition(
            torch.tensor(rng.normal(size=(50, 20)), dtype=torch.float32),
            (torch.arange(50) % 2).float(),
            torch.tensor(rng.normal(size=50), dtype=torch.float32),
            outcome_type="continuous",
        )


def test_loss_balance_across_outcomes_and_propensity_grad_isolation():
    # Legacy binary setup leaves CATE < 5% of total loss
    torch.manual_seed(11)
    m_leg = SparseTabularCausalPFN(
        _small_multi_cfg(
            enable_multi_outcome=False,
            enable_role_hints=False,
            cate_loss_normalize=False,
            cate_loss_type="mse",
            cate_loss_weight=2.0,
            ard_cate_loss_weight=0.0,
        )
    )
    st_bin = sample_tabular_study(42, 240, num_features=40, prior=PriorConfig())
    n_ctx = 180
    ol, pl, sc, mem = m_leg(
        torch.from_numpy(st_bin["X"][:n_ctx]),
        torch.from_numpy(st_bin["t"][:n_ctx]),
        torch.from_numpy(st_bin["y"][:n_ctx]),
        torch.from_numpy(st_bin["X"][n_ctx:]),
        M_ctx=torch.from_numpy(st_bin["M"][:n_ctx]),
        M_q=torch.from_numpy(st_bin["M"][n_ctx:]),
    )
    oracle = torch.stack(
        [torch.from_numpy(st_bin["true_y0"][n_ctx:]), torch.from_numpy(st_bin["true_y1"][n_ctx:])],
        dim=1,
    )
    _, parts_leg = m_leg.loss_components(
        ol, pl, sc, oracle, torch.from_numpy(st_bin["true_propensity"][n_ctx:]),
        true_roles=torch.from_numpy(st_bin["roles"]), role_logits=mem.role_logits,
    )
    assert float(parts_leg["cate_loss_share"]) < 0.05

    # Flagship multi-outcome preset weights bring CATE share into balanced range across outcome types
    preset = get_tab_preset("SparseTabularCausalPFN")
    cw = float(preset["model"]["cate_loss_weight"])
    aw = float(preset["model"]["ard_cate_loss_weight"])
    torch.manual_seed(11)
    m_multi = SparseTabularCausalPFN(_small_multi_cfg(cate_loss_weight=cw, ard_cate_loss_weight=aw))
    m_multi.train()

    for otype, pc in [
        ("binary", PriorConfig(null_hte_prob=0.0)),
        ("continuous", PriorConfig(continuous_outcome_prob=1.0, null_hte_prob=0.0)),
        ("survival", PriorConfig(survival_outcome_prob=1.0, null_hte_prob=0.0)),
    ]:
        shares = []
        for s_i in range(4):
            st = sample_tabular_study(100 + s_i, 240, num_features=40, prior=pc)
            ev_ctx = torch.from_numpy(st["event"][:n_ctx]) if otype == "survival" else None
            rh = np.zeros((40, 2), dtype=np.float32)
            rh[0, 0] = 1.0
            rh[1, 1] = 1.0
            m_multi.zero_grad()
            ol, pl, sc, mem = m_multi(
                torch.from_numpy(st["X"][:n_ctx]),
                torch.from_numpy(st["t"][:n_ctx]),
                torch.from_numpy(st["y"][:n_ctx]),
                torch.from_numpy(st["X"][n_ctx:]),
                M_ctx=torch.from_numpy(st["M"][:n_ctx]),
                M_q=torch.from_numpy(st["M"][n_ctx:]),
                outcome_type=otype,
                event_ctx=ev_ctx,
                role_hints=rh,
            )
            t0, t1 = st["true_y0"][n_ctx:], st["true_y1"][n_ctx:]
            if otype == "survival":
                c0 = float(0.5 * (st["true_y0"][:n_ctx] + st["true_y1"][:n_ctx]).mean())
                t0, t1 = t0 - c0, t1 - c0
            orc = torch.stack([torch.from_numpy(t0), torch.from_numpy(t1)], dim=1).float()
            tot, parts = m_multi.loss_components(
                ol, pl, sc, orc, torch.from_numpy(st["true_propensity"][n_ctx:]).float(),
                true_roles=torch.from_numpy(st["roles"]),
                role_logits=mem.role_logits,
                nuis_screen_logits=mem.nuis_screen_logits,
                mod_screen_logits=mem.mod_screen_logits,
                ard_tau=mem.last_ard_tau,
            )
            assert mem.last_ard_tau is not None
            shares.append(float(parts["cate_loss_share"]))
            tot.backward()
            for name, param in m_multi.named_parameters():
                if param.grad is not None:
                    assert torch.isfinite(param.grad).all(), name
        mean_share = float(np.mean(shares))
        assert 0.03 <= mean_share <= 0.45, (otype, mean_share, shares)

    # Decoupled R-learner propensity isolation: prop_loss alone must not flow to rlearner_prop_gate_head
    m_multi.zero_grad()
    st = sample_tabular_study(55, 160, num_features=30, prior=PriorConfig(survival_outcome_prob=1.0))
    ol, pl, sc, mem = m_multi(
        torch.from_numpy(st["X"][:120]),
        torch.from_numpy(st["t"][:120]),
        torch.from_numpy(st["y"][:120]),
        torch.from_numpy(st["X"][120:]),
        outcome_type="survival",
        event_ctx=torch.from_numpy(st["event"][:120]),
    )
    prop_only = torch.nn.functional.binary_cross_entropy_with_logits(
        pl, torch.from_numpy(st["true_propensity"][120:]).float()
    )
    prop_only.backward()
    assert m_multi.log_lam_er.grad is None or float(m_multi.log_lam_er.grad.abs().max().item()) == 0.0
    assert m_multi.log_lam_tau.grad is None or float(m_multi.log_lam_tau.grad.abs().max().item()) == 0.0


def test_gradient_balance_probe_and_astra_calibrated_weights():
    # Parameter group mapping aligns with Astra's step-15,000 probe groups + opt-in modules
    assert parameter_group_name("study_layers.0.ff.0.weight") == "study_encoder"
    assert parameter_group_name("outcome_type_embed.weight") == "study_encoder"
    assert parameter_group_name("survival_token_proj.weight") == "study_encoder"
    assert parameter_group_name("col_in.0.weight") == "column_encoder"
    assert parameter_group_name("hint_col_proj.weight") == "column_encoder"
    assert parameter_group_name("head.1.weight") == "outcome_readout"
    assert parameter_group_name("role_head.weight") == "screen_and_role"
    assert parameter_group_name("propensity_head.1.weight") == "propensity_readout"
    assert parameter_group_name("cate_gate_head.weight") == "gates_and_solvers"
    assert parameter_group_name("hint_gate_bias.weight") == "gates_and_solvers"

    preset = get_tab_preset("SparseTabularCausalPFN")
    assert preset["model"]["cate_loss_weight"] == 0.85
    assert preset["model"]["ard_cate_loss_weight"] == 0.35
    assert preset["run"]["grad_probe_studies"] == 6

    torch.manual_seed(17)
    m_leg = SparseTabularCausalPFN(
        _small_multi_cfg(
            enable_multi_outcome=False,
            enable_role_hints=False,
            cate_loss_normalize=False,
            cate_loss_type="mse",
            cate_loss_weight=2.0,
            ard_cate_loss_weight=0.0,
        )
    ).eval()
    gp_leg = probe_gradient_balance(
        m_leg, studies=3, context_size=120, query_size=32, num_features=24, prior=PriorConfig(), seed=701
    )
    assert not m_leg.training
    assert all(p.grad is None for p in m_leg.parameters())

    torch.manual_seed(17)
    m_cal = SparseTabularCausalPFN(
        _small_multi_cfg(
            cate_loss_weight=float(preset["model"]["cate_loss_weight"]),
            ard_cate_loss_weight=float(preset["model"]["ard_cate_loss_weight"]),
        )
    ).eval()
    # Attached weighted loss terms sum identically to total loss
    st = sample_tabular_study(31, 152, num_features=24, prior=PriorConfig(survival_outcome_prob=1.0))
    m_cal.train()
    ol, pl, sc, mem = m_cal(
        torch.from_numpy(st["X"][:120]),
        torch.from_numpy(st["t"][:120]),
        torch.from_numpy(st["y"][:120]),
        torch.from_numpy(st["X"][120:]),
        outcome_type="survival",
        event_ctx=torch.from_numpy(st["event"][:120]),
    )
    c0 = float(0.5 * (st["true_y0"][:120] + st["true_y1"][:120]).mean())
    orc = torch.stack(
        [torch.from_numpy(st["true_y0"][120:] - c0), torch.from_numpy(st["true_y1"][120:] - c0)],
        dim=1,
    ).float()
    tot, parts = m_cal.loss_components(
        ol,
        pl,
        sc,
        orc,
        torch.from_numpy(st["true_propensity"][120:]).float(),
        role_logits=mem.role_logits,
        nuis_screen_logits=mem.nuis_screen_logits,
        mod_screen_logits=mem.mod_screen_logits,
        true_roles=torch.from_numpy(st["roles"]).long(),
        ard_tau=mem.last_ard_tau,
        return_attached=True,
    )
    att_sum = sum(parts["attached"].values())
    torch.testing.assert_close(att_sum, tot, atol=1e-6, rtol=1e-6)
    m_cal.eval()

    gp_cal = probe_gradient_balance(
        m_cal,
        studies=6,
        context_size=120,
        query_size=32,
        num_features=24,
        prior=PriorConfig(continuous_outcome_prob=0.25, survival_outcome_prob=0.25, role_hint_prob=0.5),
        seed=701,
    )
    assert not m_cal.training
    assert all(p.grad is None for p in m_cal.parameters())
    assert set(gp_cal["by_outcome_type"]) == {"binary", "continuous", "survival"}
    assert gp_cal["by_group"]["gates_and_solvers"]["norm_ard_cate"] > 0.0
    assert gp_cal["ratio_cate_total_to_outcome"] > gp_leg["ratio_cate_total_to_outcome"]
    for ot in ("binary", "continuous", "survival"):
        assert np.isfinite(gp_cal["by_outcome_type"][ot]["ratio_cate_total_to_outcome"])
        assert gp_cal["by_outcome_type"][ot]["ratio_cate_total_to_outcome"] > 0.05


def test_role_hints_guaranteed_screening_and_legacy_warm_start(tmp_path):
    torch.manual_seed(21)
    # P=60 >> top_k_nuis=12, top_k_cate=10; legacy checkpoint without enable_role_hints
    legacy_cfg = _small_multi_cfg(
        enable_multi_outcome=False, enable_role_hints=False, top_k_nuis=10, top_k_cate=8
    )
    m_legacy = SparseTabularCausalPFN(legacy_cfg).eval()
    rng = np.random.default_rng(9)
    X_c = torch.from_numpy(rng.standard_normal((120, 60)).astype(np.float32))
    X_q = torch.from_numpy(rng.standard_normal((24, 60)).astype(np.float32))
    t_c = torch.from_numpy(rng.integers(0, 2, size=120).astype(np.float32))
    y_c = torch.from_numpy(rng.integers(0, 2, size=120).astype(np.float32))

    hints = np.zeros((60, 2), dtype=np.float32)
    hints[[47, 53], 0] = 1.0  # confounders
    hints[[51, 58], 1] = 1.0  # modifiers
    with torch.inference_mode():
        ignored, _ = m_legacy.condition(X_c, t_c, y_c, role_hints=hints)
        plain, _ = m_legacy.condition(X_c, t_c, y_c)
        assert ignored.role_hints is None
        torch.testing.assert_close(ignored.nuis_idx, plain.nuis_idx)
        torch.testing.assert_close(ignored.cate_idx, plain.cate_idx)
    enabled = SparseTabularCausalPFN(replace(legacy_cfg, enable_role_hints=True)).eval()
    with torch.inference_mode():
        mem, sc = enabled.condition(X_c, t_c, y_c, role_hints=hints)
    nuis_set = set(mem.nuis_idx.tolist())
    cate_set = set(mem.cate_idx.tolist())
    assert {47, 53}.issubset(nuis_set)
    assert {51, 58}.issubset(cate_set)

    report = {r["feature"]: r for r in enabled.column_role_report(mem)}
    assert report["x_47"]["hinted_confounder"] is True and report["x_47"]["hinted_modifier"] is False
    assert report["x_51"]["hinted_modifier"] is True and report["x_51"]["hinted_confounder"] is False

    # Warm-starting an enable_multi_outcome + enable_role_hints model from a legacy binary checkpoint
    # must succeed cleanly and match legacy binary predictions bit-for-bit at step 0!
    ckpt_path = tmp_path / "legacy_ckpt.pt"
    save_tabular_checkpoint(ckpt_path, m_legacy, None, 100, {}, PriorConfig())
    m_new = SparseTabularCausalPFN(
        replace(legacy_cfg, enable_multi_outcome=True, enable_role_hints=True)
    ).eval()
    saved_leg = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    load_warm_start_weights(m_new, saved_leg["weights"])
    assert float(m_new.outcome_type_embed.weight.abs().max().item()) == 0.0
    assert float(m_new.hint_col_proj.weight.abs().max().item()) == 0.0
    with torch.inference_mode():
        ol_leg, pl_leg, _, _ = m_legacy(X_c, t_c, y_c, X_q)
        ol_new, pl_new, _, _ = m_new(X_c, t_c, y_c, X_q)
    torch.testing.assert_close(ol_new, ol_leg, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(pl_new, pl_leg, atol=1e-6, rtol=1e-6)


def test_tabular_cli_predict_continuous_survival_and_role_hints(tmp_path):
    torch.manual_seed(3)
    model = SparseTabularCausalPFN(_small_multi_cfg()).eval()
    run_dir = tmp_path / "tab_run"
    run_dir.mkdir()
    save_tabular_checkpoint(
        run_dir / "checkpoint.pt", model, None, 5, {},
        PriorConfig(continuous_outcome_prob=.25, survival_outcome_prob=.25),
    )

    coh = _simulate_survival_cohort(n_ctx=120, n_q=30, p=8, seed=99)
    ctx_df = pd.DataFrame(coh["X_ctx"], columns=[f"f{i}" for i in range(8)])
    ctx_df["patient_id"] = [f"c_{i}" for i in range(120)]
    ctx_df["stage"] = np.where(coh["X_ctx"][:, 0] > 0, "III", "II")
    ctx_df["treatment_indicator"] = coh["t_ctx"].astype(int)
    ctx_df["event_time"] = coh["time_ctx"]
    ctx_df["event_indicator"] = coh["event_ctx"].astype(int)

    ctx_cont_df = ctx_df.drop(columns=["event_time", "event_indicator"]).copy()
    ctx_cont_df["cont_y"] = (
        25.0 + 4.0 * coh["X_ctx"][:, 0] + coh["t_ctx"] * (2.0 + 3.0 * coh["X_ctx"][:, 1])
    )

    q_df = pd.DataFrame(coh["X_q"], columns=[f"f{i}" for i in range(8)])
    q_df["patient_id"] = [f"q_{i}" for i in range(30)]
    q_df["stage"] = np.where(coh["X_q"][:, 0] > 0, "III", "II")

    ctx_pq, ctx_cont_pq, q_pq = (
        tmp_path / "ctx.parquet",
        tmp_path / "ctx_cont.parquet",
        tmp_path / "q.parquet",
    )
    ctx_df.to_parquet(ctx_pq, index=False)
    ctx_cont_df.to_parquet(ctx_cont_pq, index=False)
    q_df.to_parquet(q_pq, index=False)
    hints_json = tmp_path / "hints.json"
    hints_json.write_text(json.dumps({"confounders": ["stage"], "modifiers": ["f1"]}), encoding="utf-8")

    # 1. Survival CLI predict with hints + role report
    out_surv = tmp_path / "pred_surv.parquet"
    role_json = tmp_path / "roles_surv.json"
    tabular_main([
        "predict", "--run-dir", str(run_dir), "--context", str(ctx_pq), "--queries", str(q_pq),
        "--output", str(out_surv), "--device", "cpu",
        "--outcome-type", "time_to_event", "--time-col", "event_time", "--event-col", "event_indicator",
        "--confounder-cols", "f0", "--features-json", str(hints_json),
        "--role-report", str(role_json),
    ])
    tbl_s = pq.read_table(out_surv)
    assert set(tbl_s.column_names) >= {
        "patient_id", "log_hazard_control", "log_hazard_treated",
        "log_hazard_ratio", "hazard_ratio", "propensity_score", "outside_overlap",
    }
    assert len(tbl_s) == 30
    assert np.all(tbl_s["hazard_ratio"].to_numpy() > 0)
    roles_data = {r["feature"]: r for r in json.loads(role_json.read_text())}
    assert roles_data["f0"]["hinted_confounder"] is True
    assert roles_data["f1"]["hinted_modifier"] is True
    assert any(k.startswith("stage=") and v["hinted_confounder"] for k, v in roles_data.items())

    # 2. Continuous CV predict
    out_cont = tmp_path / "pred_cont_cv.parquet"
    n_pred = predict_tabular(
        model, ctx_cont_pq, None, out_cont,
        outcome_type="continuous", outcome_col="cont_y",
        feature_cols=["f0", "f1", "f2", "stage"],
        confounder_cols=["f0"], modifier_cols=["f1"],
        cv_folds=3,
    )
    tbl_c = pq.read_table(out_cont)
    assert n_pred == 120 and len(tbl_c) == 120
    assert {"outcome_control", "outcome_treated", "treatment_effect"}.issubset(set(tbl_c.column_names))


# ---------------------------------------------------------------------------
# 4. Multimodal PFN + Pre-structured Tabular Covariates + Multi-Outcome + Hints
# ---------------------------------------------------------------------------


def test_multimodal_forward_with_prestructured_tabular_multi_outcome_and_hints(tmp_path):
    _, model, _ = _make_mm_checkpoint(tmp_path, multi_outcome=True)
    model.train()
    rows = _rows(19, 36)
    ctx_rows, q_rows = rows[:28], rows[28:]

    rng = np.random.default_rng(42)
    extra_c = rng.standard_normal((28, 5)).astype(np.float32)
    extra_q = rng.standard_normal((8, 5)).astype(np.float32)
    extra_c[0, 1] = np.nan
    extra_q[2, 1] = np.nan
    extra_mc = np.isnan(extra_c).astype(np.float32)
    extra_mq = np.isnan(extra_q).astype(np.float32)

    t_c = torch.from_numpy(rng.integers(0, 2, size=28).astype(np.float32))
    t_c[:2] = torch.tensor([0.0, 1.0])
    # Continuous outcome driven strongly by pre-structured tabular columns 0 & 1
    y_cont = torch.from_numpy(
        (30.0 + 5.0 * np.nan_to_num(extra_c[:, 0]) + t_c.numpy() * (3.0 + 4.0 * np.nan_to_num(extra_c[:, 2]))).astype(np.float32)
    )
    # Survival outcome
    time_c = torch.from_numpy(rng.uniform(0.5, 10.0, size=28).astype(np.float32))
    ev_c = torch.from_numpy((rng.random(28) < 0.7).astype(np.float32))
    if ev_c.sum() == 0:
        ev_c[0] = 1.0

    # Check both continuous & survival forward + backward through BOTH temporal_encoder and tabular_head
    for otype, y_in, ev_in in [
        ("continuous", y_cont, None),
        ("survival", time_c, ev_c),
    ]:
        model.zero_grad()
        ol, pl, sc, mem = model(
            ctx_rows, q_rows,
            extra_tabular_ctx=extra_c,
            extra_tabular_q=extra_q,
            extra_tabular_M_ctx=extra_mc,
            extra_tabular_M_q=extra_mq,
            t_ctx=t_c,
            y_ctx=y_in,
            outcome_type=otype,
            event_ctx=ev_in,
        )
        assert ol.shape == (8, 2, model.tabular_head.cfg.bins)
        assert pl.shape == (8,)
        assert torch.isfinite(ol).all() and torch.isfinite(pl).all()
        mean, sd = model.risk_stats(ol, sc)
        assert torch.isfinite(mean).all() and torch.isfinite(sd).all()
        (ol.square().mean() + pl.square().mean()).backward()
        temp_grads = [
            p.grad for p in model.temporal_encoder.parameters() if p.grad is not None
        ]
        assert temp_grads and all(torch.isfinite(g).all() for g in temp_grads)


@pytest.mark.parametrize("outcome_type", ["binary", "continuous", "survival", "rmst"])
def test_predict_multimodal_parquet_with_prestructured_tabular_hints_and_streaming(
    tmp_path, outcome_type, monkeypatch
):
    run_dir, _, _ = _make_mm_checkpoint(tmp_path, multi_outcome=True, rmst=outcome_type == "rmst")
    monkeypatch.setattr(fm, "enable_determinism", dict)

    rows = _rows(11, 36)
    rng = np.random.default_rng(2026)
    age = rng.normal(65.0, 9.0, size=36)
    biomarker = rng.normal(0.0, 1.0, size=36)
    stage = np.where(rng.random(36) < 0.5, "III", "IV")
    t_arr = rng.integers(0, 2, size=36, dtype=np.int64)
    # Guarantee both arms present in context
    t_arr[:4] = [0, 1, 0, 1]

    if outcome_type == "binary":
        logits_y = 0.7 * (age - 65.0) / 9.0 + t_arr * (0.6 + 1.0 * biomarker)
        y_arr = (rng.random(36) < (1.0 / (1.0 + np.exp(-logits_y)))).astype(np.int64)
        y_arr[:4] = [0, 1, 1, 0]
        ev_arr = None
    elif outcome_type == "continuous":
        y_arr = 100.0 + 12.0 * (age - 65.0) / 9.0 + t_arr * (8.0 + 15.0 * biomarker) + rng.normal(0, 1.5, 36)
        ev_arr = None
    else:
        eta = 0.6 * (age - 65.0) / 9.0 + t_arr * (-0.5 + 0.9 * biomarker)
        y_arr = np.maximum(0.1, (-np.log(rng.uniform(0.05, 0.95, 36))) * np.exp(-eta))
        ev_arr = (rng.random(36) < 0.75).astype(np.int64)
        ev_arr[:4] = [1, 1, 0, 1]

    ctx_recs, q_recs = [], []
    for i, r in enumerate(rows):
        rec = {
            "patient_id": f"pt_{i:03d}",
            "notes": r["notes"],
            "vitals": [{"day_from_index": -2, "weight_kg": 75.0 + 0.3 * i}],
            "baseline_age": None if i in (3, 30) else float(age[i]),
            "biomarker_score": float(biomarker[i]),
            "clinical_stage": str(stage[i]),
        }
        if i < 28:
            rec["treatment_indicator"] = int(t_arr[i])
            if outcome_type in ("survival", "rmst"):
                rec["event_time"] = float(y_arr[i])
                rec["event_indicator"] = int(ev_arr[i])
            else:
                rec["outcome_indicator"] = int(y_arr[i]) if outcome_type == "binary" else float(y_arr[i])
            ctx_recs.append(rec)
        else:
            q_recs.append(rec)

    ctx_pq = tmp_path / f"ctx_{outcome_type}.parquet"
    q_pq = tmp_path / f"q_{outcome_type}.parquet"
    out_dense = tmp_path / f"out_{outcome_type}_dense.parquet"
    out_stream = tmp_path / f"out_{outcome_type}_stream.parquet"
    hints_json = tmp_path / f"hints_{outcome_type}.json"
    hints_json.write_text(
        json.dumps({"confounders": ["clinical_stage"], "modifiers": ["biomarker_score"]}),
        encoding="utf-8",
    )

    pq.write_table(pa.Table.from_pylist(ctx_recs), ctx_pq)
    pq.write_table(pa.Table.from_pylist(q_recs), q_pq)

    # Notice: clinical_stage and biomarker_score are auto-included from hints_json even if
    # only baseline_age is listed in --tabular-cols!
    common_args = [
        "predict", "--run-dir", str(run_dir), "--context", str(ctx_pq), "--queries", str(q_pq),
        "--device", "cpu", "--outcome-type", outcome_type,
        "--tabular-cols", "baseline_age",
        "--confounder-cols", "baseline_age",
        "--features-json", str(hints_json),
    ]
    if outcome_type == "rmst":
        common_args += ["--horizon-days", "2"]
    mm.main([*common_args, "--output", str(out_dense)])
    mm.main([*common_args, "--low-memory", "--batch-size", "4", "--output", str(out_stream)])

    t_dense = pq.read_table(out_dense)
    t_stream = pq.read_table(out_stream)
    assert t_dense["patient_id"].to_pylist() == [r["patient_id"] for r in q_recs]
    assert t_dense.column_names == t_stream.column_names

    if outcome_type == "binary":
        expected_cols = ["risk_control", "risk_treated", "risk_difference", "propensity_score"]
    elif outcome_type == "continuous":
        expected_cols = ["outcome_control", "outcome_treated", "treatment_effect", "propensity_score"]
        # Verify pre-structured tabular covariates actually drive predictions (differs from multimodal-only)
        out_notab = tmp_path / "out_continuous_notab.parquet"
        mm.main([
            "predict", "--run-dir", str(run_dir), "--context", str(ctx_pq), "--queries", str(q_pq),
            "--device", "cpu", "--outcome-type", "continuous", "--output", str(out_notab),
        ])
        t_notab = pq.read_table(out_notab)
        assert float(
            np.abs(t_dense["treatment_effect"].to_numpy() - t_notab["treatment_effect"].to_numpy()).max()
        ) > 1e-3
    elif outcome_type == "rmst":
        expected_cols = ["rmst_control_days", "rmst_treated_days", "rmst_difference_days", "horizon_days"]
        assert np.all(t_dense["horizon_days"].to_numpy() == 2)
        assert np.all(t_dense["rmst_control_days"].to_numpy() <= 2)
    else:
        expected_cols = [
            "log_hazard_control", "log_hazard_treated",
            "log_hazard_ratio", "hazard_ratio", "propensity_score",
        ]
        assert np.all(t_dense["hazard_ratio"].to_numpy() > 0)

    for col in expected_cols:
        assert col in t_dense.column_names
        np.testing.assert_allclose(t_stream[col].to_numpy(), t_dense[col].to_numpy(), atol=5e-5)


def test_predict_multimodal_validation_errors(tmp_path):
    ctx = tmp_path / "c.parquet"
    q = tmp_path / "q.parquet"
    pq.write_table(
        pa.table({
            "patient_id": ["a", "b"],
            "notes": [[], []],
            "age": [60.0, 70.0],
            "treatment_indicator": [0, 1],
            "event_time": [0.0, 2.0],
            "event_indicator": [1, 0],
        }),
        ctx,
    )
    pq.write_table(pa.table({"patient_id": ["c"], "notes": [[]]}), q)

    with pytest.raises(ValueError, match="Query Parquet missing tabular column"):
        _read_inputs(ctx, q, True, outcome_type="survival", tabular_cols=["age"])

    with pytest.raises(ValueError, match="Oracle-prefixed"):
        _read_inputs(ctx, q, True, outcome_type="survival", tabular_cols=["true_cate"])

    # Add age to query, now non-positive time must fail
    pq.write_table(pa.table({"patient_id": ["c"], "notes": [[]], "age": [65.0]}), q)
    with pytest.raises(ValueError, match="strictly positive"):
        _read_inputs(ctx, q, True, outcome_type="survival", tabular_cols=["age"])


# ---------------------------------------------------------------------------
# 5. Stage-2 & Stage-3 Multi-Outcome Training Smoke Tests + Preset Checks
# ---------------------------------------------------------------------------


def test_monitor_distinguishes_constant_truth_from_collapsed_predictions():
    def rec(kind, truth, pred, scale=1., horizon=None):
        return dict(outcome_type=kind, outcome_scale=scale, horizon_days=horizon,
                    pred_ite=np.asarray(pred) * scale, true_ite=np.asarray(truth) * scale,
                    arm_mean_err=-np.asarray(truth) * scale)

    records = [
        rec("rmst", [0.1, 0.1], [-0.1, 0.1], horizon=180),
        rec("rmst", [-0.1, 0.1], [0., 0.], horizon=365),
        rec("rmst", [-0.1, 0.1], [-0.1, 0.1], horizon=365),
        rec("continuous", [0., 0.0001], [-1., 1.], scale=1000.),
        rec("binary", [-0.2, 0.2], [0., 0.]),
    ]
    m = training_monitor_metrics(records)
    rmst = m["by_outcome_type"]["rmst"]
    assert rmst["varying_effect_studies"] == 2 and rmst["constant_effect_studies"] == 1
    assert rmst["collapsed_studies"] == 1
    assert rmst["within_study_cate_pearson"] == pytest.approx(0.5)
    assert rmst["pooled_het_skill"] == pytest.approx(0.5)
    assert rmst["false_het_sd_days"] == pytest.approx(18.)
    null = m["by_rmst_horizon_days"]["180"]
    assert null["varying_effect_studies"] == 0
    assert null["within_study_cate_pearson"] is None
    assert null["pooled_het_skill"] is None
    assert m["by_rmst_horizon_days"]["365"]["false_het_sd_days"] is None
    assert m["by_outcome_type"]["continuous"]["within_study_cate_pearson"] is None
    flat = flatten_eval_metrics(m)
    assert flat["eval_by_outcome/continuous/varying_effect_studies"] == 0
    assert "eval_by_outcome/continuous/within_study_cate_pearson" not in flat
    assert flat["eval_by_outcome/binary/within_study_cate_pearson"] == 0.
    assert flat["eval_by_rmst_horizon_days/180/false_het_sd_days"] == pytest.approx(18.)


def test_rank_monitors_include_collapse_and_ignore_constant_truth():
    from oci.longitudinal.training import _aggregate_eval
    from oci.tabular_pfn.outcomes import format_monitor_correlation

    def row(truth, pred, scale):
        t, p = np.asarray(truth) * scale, np.asarray(pred) * scale
        return dict(pred_ite=p, true_ite=t, arm_err=p-t, arm_mean_err=-t, ridge_err=None,
                    prop_err=None, outcome_type="continuous", outcome_scale=scale)

    flat = row([0., .0001], [-1., 1.], 1000.)
    collapsed = row([-.5, .5], [0., .0000001], 1000.)
    perfect = row([-.5, .5], [-.5, .5], .05)
    assert _aggregate_eval([flat])["mean_within_study_cate_pearson"] is None
    assert format_monitor_correlation(None) == "n/a"
    assert _aggregate_eval([flat, collapsed, perfect])["mean_within_study_cate_pearson"] == pytest.approx(.5)
    metrics = training_monitor_metrics([flat, collapsed, perfect])
    assert metrics["measured_within_r"] == pytest.approx(.5)
    assert metrics["by_outcome_type"]["continuous"]["norm_false_het_sd"] == pytest.approx(1.)


def test_selection_macro_weighting_and_legacy_resume():
    from oci.tabular_pfn.outcomes import SELECTION_METRIC, checkpoint_score
    from oci.tabular_pfn.training import parameter_group_name

    def row(kind, n, truth, pred):
        t = np.full(n, truth)
        return dict(outcome_type=kind, outcome_scale=1., horizon_days=365,
                    true_ite=t, pred_ite=np.full(n, pred), arm_mean_err=-t)

    rows = [row("binary", 2, .1, .1), row("binary", 200, .1, 0.),
            row("continuous", 1000, .7, 0.), row("rmst", 3, .2, .2)]
    got = training_monitor_metrics(rows)
    expected = (np.sqrt(.5) + 1 + 0) / 3
    assert checkpoint_score(got, SELECTION_METRIC) == pytest.approx(expected)
    assert checkpoint_score(dict(got, cate_rmse=20.), None) == got["norm_cate_rmse"]
    assert checkpoint_score({"cate_rmse": .2}, None) == .2
    assert got["by_outcome_type"]["binary"]["false_het_sd"] == 0.
    null = training_monitor_metrics([row("rmst", 20, 0., .1)])
    assert null["by_outcome_type"]["rmst"]["relative_cate_rmse"] is None
    assert null["macro_relative_cate_rmse"] == pytest.approx(.1)
    assert parameter_group_name("rmst_token_proj.weight") == "study_encoder"
    assert parameter_group_name("rmst_cal_proj.bias") == "outcome_readout"


def test_monitor_normalizes_comparators_and_uses_each_rmst_horizon():
    def rec(kind, scale=1., horizon=None):
        return dict(outcome_type=kind, outcome_scale=scale, horizon_days=horizon,
                    pred_ite=np.array([0., 0.4]) * scale, true_ite=np.array([0.1, 0.3]) * scale,
                    arm_mean_err=np.array([0.2, 0.]) * scale)

    binary = training_monitor_metrics([rec("binary")])
    assert binary["by_outcome_type"]["binary"]["within_study_cate_pearson"] == pytest.approx(1.)
    metrics = training_monitor_metrics([rec("binary"), rec("continuous", 100.),
                                        rec("rmst", horizon=180), rec("rmst", horizon=730)])
    assert metrics["norm_cate_rmse"] == pytest.approx(0.1)
    assert metrics["norm_zero_cate_rmse"] == pytest.approx(np.sqrt(0.05))
    assert metrics["norm_arm_mean_cate_rmse"] == pytest.approx(np.sqrt(0.02))
    assert metrics["norm_ate_rmse"] == pytest.approx(0.)
    assert metrics["by_outcome_type"]["continuous"]["cate_rmse"] == pytest.approx(10.)
    rmst = metrics["by_outcome_type"]["rmst"]
    assert rmst["cate_rmse_days"] == pytest.approx(np.sqrt((18**2 + 73**2) / 2))
    assert rmst["mean_true_ite_sd_days"] == pytest.approx(45.5)
    assert rmst["mean_pred_ite_sd_days"] == pytest.approx(91.)
    assert metrics["by_rmst_horizon_days"]["180"]["cate_rmse_days"] == pytest.approx(18.)
    assert metrics["by_rmst_horizon_days"]["730"]["cate_rmse_days"] == pytest.approx(73.)
    text = format_monitor_cate(dict(metrics, cate_rmse=8.5), "long_")
    assert "long_norm_cate=0.1000" in text and "rmst_rmse_days=" in text
    assert "8.5000" not in text
    with pytest.raises(ValueError, match="horizon_days"):
        training_monitor_metrics([rec("rmst")])


@pytest.mark.parametrize("rmst_only", [False, True])
def test_presets_and_stage2_stage3_multi_outcome_training_smoke(tmp_path, rmst_only):
    # Both flagship presets resolve cleanly
    tab_preset = get_tab_preset("SparseTabularCausalPFN")
    assert tab_preset["model"]["enable_multi_outcome"] is True
    assert tab_preset["model"]["enable_rmst"] is True
    assert tab_preset["model"]["enable_role_hints"] is True
    assert tab_preset["model"]["cate_loss_normalize"] is True
    assert tab_preset["prior"]["continuous_outcome_prob"] > 0.0
    assert tab_preset["prior"]["survival_outcome_prob"] > 0.0
    assert tab_preset["prior"]["survival_estimand"] == "rmst"
    assert tab_preset["prior"]["role_hint_prob"] > 0.0

    mm_preset = get_mm_preset("MultimodalTabularPFN")
    assert mm_preset["train"]["tabular_init_dir"] == "artifacts/SparseTabularCausalPFN"

    # Stage-2 2-step smoke test with binary + continuous + survival + role hints
    s2_dir = tmp_path / "stage2"
    cfg = _small_multi_cfg(study_layers=1, bins=17, enable_rmst=rmst_only)
    prior = PriorConfig(
        min_features=12,
        max_features=20,
        continuous_outcome_prob=0.0 if rmst_only else 0.33,
        survival_outcome_prob=1.0 if rmst_only else 0.33,
        survival_estimand="rmst" if rmst_only else "log_hr",
        role_hint_prob=0.50,
    )
    s2_res = run_tabular_training(
        run_dir=s2_dir,
        steps=2,
        device="cpu",
        cfg=cfg,
        prior=prior,
        min_context_size=60,
        context_size=80,
        query_size=16,
        grad_accum_steps=3,
        eval_every=2,
        eval_studies=3,
        eval_context_size=80,
        eval_num_features=16,
        grad_probe_studies=3,
        save_every=2,
        num_workers=0,
        seed=7,
        resume=False,
    )
    assert (s2_dir / "checkpoint.pt").is_file()
    log_lines = [
        json.loads(line)
        for line in (s2_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for row in log_lines:
        assert sum(row["n_" + k] for k in ("binary", "continuous", "rmst", "survival")) == 3
        if rmst_only:
            assert sum(row["n_rmst_" + k] for k in ("zero", "homogeneous", "heterogeneous")) == 3
            assert row["mean_rmst_ite_sd_days"] >= 0.
    assert log_lines and "cate_loss_share" in log_lines[-1]
    assert np.isfinite(log_lines[-1]["cate_loss_share"])
    assert any(k.startswith("eval_by_outcome/") for k in log_lines[-1])
    assert np.isfinite(log_lines[-1]["eval_norm_arm_mean_cate_rmse"])
    assert np.isfinite(log_lines[-1]["eval_norm_screened_ridge_r_cate_rmse"])
    assert np.isfinite(log_lines[-1]["eval_norm_dense_ridge_r_cate_rmse"])
    if rmst_only:
        assert log_lines[-1]["eval_by_outcome/rmst/cate_rmse_days"] >= 0
        assert sum(v for k, v in log_lines[-1].items()
                   if k.startswith("eval_by_rmst_horizon_days/") and k.endswith("/studies")) == 3
    assert "eval_grad/ratio_cate_to_outcome" in log_lines[-1]
    assert "eval_grad/ratio_cate_total_to_outcome" in log_lines[-1]
    assert "eval_grad/gates_and_solvers/ratio_cate_total_to_outcome" in log_lines[-1]
    assert any(k.startswith("eval_grad/by_outcome/") for k in log_lines[-1])

    # Stage-3 1-step smoke test inheriting multi-outcome head & prior from Stage-2 checkpoint
    _, _, bpath = _make_tiny_bert(tmp_path)
    s3_dir = tmp_path / "stage3"
    mcfg = mm.MultimodalPFNConfig(
        learned_temporal_dim=4,
        event_width=32,
        event_layers=1,
        event_heads=4,
        temporal_chunk_size=16,
        enable_note_numeric_stream=False,
        enable_text_adapter=False,
        enable_presence_features=False,
    )
    fcfg = _small_dims(mm.EXPLICIT_FEATURE_PRESETS["sent_256_num_128_tfidf_192"])
    s3_res = mm.train_multimodal_pfn(
        run_dir=s3_dir,
        tabular_init_dir=s2_dir,
        backbone_path=bpath,
        model_cfg=mcfg,
        feature_cfg=fcfg,
        steps=1,
        grad_accum_steps=2,
        multimodal_prob=0.5,
        min_context_size=32,
        context_size=40,
        query_size=8,
        tabular_min_context=40,
        tabular_max_context=50,
        tabular_query_size=8,
        tabular_min_features=12,
        tabular_max_features=18,
        tabular_freeze_steps=0,
        eval_every=10,
        eval_studies=0,
        tabular_eval_studies=0,
        eval_step_zero=False,
        save_every=1,
        num_workers=0,
        device="cpu",
        precision="fp32",
        seed=13,
        resume=False,
    )
    assert (s3_dir / "checkpoint.pt").is_file()
    s3_logs = [
        json.loads(line)
        for line in (s3_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any("cate_loss_share" in r for r in s3_logs)
