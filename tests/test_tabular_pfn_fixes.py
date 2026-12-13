"""Pre-registered SparseTabularCausalPFN fixes (exact LOO ridge, X^2 mask on binary columns).

``tests/fixtures/tabular_pfn_legacy_golden.pt`` was written by ``write_golden()``
with the model code as it stood before the fixes. Under the legacy settings
(the defaults) the model must reproduce those outputs bit for bit, so legacy
(format 1) checkpoints keep their behaviour.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from oci.tabular_pfn.model import (
    SparseTabularCausalPFN,
    TabularModelConfig,
    _fit_ard_loo_cv_ridge,
)
from oci.tabular_pfn.prior import PriorConfig, sample_tabular_study

GOLDEN = Path(__file__).parent / "fixtures" / "tabular_pfn_legacy_golden.pt"
SMALL_V5 = {
    "col_dim": 32, "study_width": 32, "study_layers": 2, "col_attn_layers": 2, "heads": 4, "bins": 17,
    "top_k_nuis": 24, "top_k_cate": 16, "attn_slots": 12, "pair_top_k": 8, "epi_pair_k": 10,
    "ridge_grid_size": 5, "decouple_rlearner_propensity": True, "use_v3_solver_basis": True,
    "use_v4_interactions": True, "use_v5_epistasis": True,
}


def _case(seed: int, n_ctx: int, n_q: int, p: int) -> dict[str, torch.Tensor]:
    ep = sample_tabular_study(seed, n_total=n_ctx + n_q, num_features=p,
                              prior=PriorConfig(null_hte_prob=0.0, missing_study_prob=1.0),
                              family="universal_nonparametric")
    rng = np.random.default_rng(seed)
    binary = rng.integers(0, 2, size=(n_ctx + n_q, 6)).astype(np.float32)
    X = np.concatenate([ep["X"].astype(np.float32), binary], axis=1)
    M = np.concatenate([ep["M"].astype(np.float32), np.zeros_like(binary)], axis=1)
    t, y = ep["t"].astype(np.float32), ep["y"].astype(np.float32)
    return {
        "Xc": torch.from_numpy(X[:n_ctx]), "Mc": torch.from_numpy(M[:n_ctx]),
        "tc": torch.from_numpy(t[:n_ctx]), "yc": torch.from_numpy(y[:n_ctx]),
        "Xq": torch.from_numpy(X[n_ctx:]), "Mq": torch.from_numpy(M[n_ctx:]),
    }


def _run(model: SparseTabularCausalPFN, case: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    with torch.inference_mode():
        ol, pl, sc, _ = model(case["Xc"], case["tc"], case["yc"], case["Xq"], M_ctx=case["Mc"], M_q=case["Mq"])
        mean, sd = model.risk_stats(ol, sc)
    return {"outcome_logits": ol.clone(), "prop_logits": pl.clone(), "mean": mean.clone(), "sd": sd.clone()}


def _loo_case(seed: int, n: int, d: int):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n, d, generator=g)
    A[:, 0] = 1.0
    y = torch.randn(n, generator=g)
    lambdas = torch.tensor([0.05, 0.3, 2.0, 12.0, 80.0])
    return A, y, lambdas


def write_golden(path: Path = GOLDEN) -> None:
    """Run once, before the fixes, to record the legacy outputs."""

    torch.set_num_threads(1)
    torch.manual_seed(55)
    model = SparseTabularCausalPFN(TabularModelConfig(**SMALL_V5)).eval()
    cases = {"wide": _case(9301, 24, 8, 60), "tall": _case(9302, 120, 10, 40)}
    loo = {}
    for name, (n, d) in {"loo_wide": (20, 40), "loo_tall": (60, 12)}.items():
        A, y, lam = _loo_case(len(name) * 7 + n, n, d)
        fit, y_loo = _fit_ard_loo_cv_ridge(A, y, lam, 4.0)
        loo[name] = {"A": A, "y": y, "lambdas": lam, "y_loo": y_loo, "weights": fit.weights, "alpha": fit.alpha}
    torch.save({
        "config": SMALL_V5,
        "state_dict": model.state_dict(),
        "cases": cases,
        "outputs": {name: _run(model, case) for name, case in cases.items()},
        "loo": loo,
    }, path)


@pytest.fixture(scope="module")
def golden():
    torch.set_num_threads(1)
    return torch.load(GOLDEN, weights_only=False)


def _model(golden, **overrides) -> SparseTabularCausalPFN:
    model = SparseTabularCausalPFN(TabularModelConfig(**{**golden["config"], **overrides})).eval()
    model.load_state_dict(golden["state_dict"])
    return model


def test_legacy_settings_reproduce_the_golden_outputs_bit_for_bit(golden):
    model = _model(golden)
    for name, case in golden["cases"].items():
        out = _run(model, case)
        for key, expected in golden["outputs"][name].items():
            assert torch.equal(out[key], expected), (name, key)
    for case in golden["loo"].values():
        fit, y_loo = _fit_ard_loo_cv_ridge(case["A"], case["y"], case["lambdas"], 4.0)
        assert torch.equal(y_loo, case["y_loo"]) and torch.equal(fit.weights, case["weights"])


def _brute_force_loo(A: torch.Tensor, y: torch.Tensor, lambdas: torch.Tensor, intercept_reg: float) -> torch.Tensor:
    A, y = A.double(), y.double()
    n, d = A.shape
    out = torch.empty(len(lambdas), n, dtype=torch.float64)
    for k, lam in enumerate(lambdas.double()):
        pen = torch.full((d,), float(lam), dtype=torch.float64)
        pen[0] = intercept_reg
        for i in range(n):
            keep = torch.arange(n) != i
            Ai, yi = A[keep], y[keep]
            w = torch.linalg.solve(Ai.T @ Ai + torch.diag(pen), Ai.T @ yi)
            out[k, i] = y[i] - A[i] @ w
    return out


@pytest.mark.parametrize("n,d", [(18, 40), (40, 40), (60, 12)])
def test_exact_loo_equals_brute_force_refits(n, d):
    from oci.tabular_pfn.model import _exact_loo_residuals

    A, y, lam = _loo_case(n + d, n, d)
    resid, h = _exact_loo_residuals(A, y, lam, 1e-4)
    assert torch.allclose(resid, _brute_force_loo(A, y, lam, 1e-4), atol=1e-7, rtol=1e-7)
    assert bool(((h > 0) & (h < 1)).all())


def test_exact_loo_masks_high_leverage_penalties_and_matches_legacy_when_leverage_is_low(golden):
    wide = golden["loo"]["loo_wide"]
    fit, _ = _fit_ard_loo_cv_ridge(wide["A"], wide["y"], wide["lambdas"], 4.0, loo_mode="exact", max_leverage=0.9)
    from oci.tabular_pfn.model import _exact_loo_residuals

    _, h = _exact_loo_residuals(wide["A"], wide["y"], wide["lambdas"], 1e-4)
    high = h.amax(dim=1) > 0.9
    assert bool(high.any()) and bool((~high).any())
    assert torch.all(fit.alpha[high] == 0) and torch.isclose(fit.alpha.sum(), torch.tensor(1.0))
    # With large penalties no leverage reaches the legacy clamp, so the two modes agree.
    A, y, _ = _loo_case(3, 200, 8)
    lam = torch.tensor([20.0, 50.0, 100.0])
    _, legacy = _fit_ard_loo_cv_ridge(A, y, lam, 4.0)
    _, exact = _fit_ard_loo_cv_ridge(A, y, lam, 4.0, loo_mode="exact", max_leverage=0.98)
    assert torch.allclose(legacy, exact, atol=1e-4)


def test_x2_mask_is_context_only_and_zeroes_binary_and_constant_columns():
    from oci.tabular_pfn.model import _x2_valid_columns

    X = torch.tensor([[0.0, 1.0, 5.0, 0.2], [1.0, 1.0, 5.0, 0.7], [1.0, 1.0, float("nan"), 0.9], [0.0, 1.0, 3.0, 0.1]])
    valid = torch.tensor([True, False, True, True])
    assert _x2_valid_columns(X, valid).tolist() == [False, False, False, True]


def test_fixed_settings_change_the_model_and_train(golden):
    case = golden["cases"]["wide"]
    model = _model(golden, loo_mode="exact", zero_x2_binary=True)
    mem, _ = model.condition(case["Xc"], case["tc"], case["yc"], M_ctx=case["Mc"])
    assert mem.x2_valid is not None and not bool(mem.x2_valid[-6:].any())  # the six binary columns
    out = _run(model, case)
    assert not torch.equal(out["outcome_logits"], golden["outputs"]["wide"]["outcome_logits"])
    assert all(torch.isfinite(v).all() for v in out.values())
    model.train()
    ol, pl, _sc, _ = model(case["Xc"], case["tc"], case["yc"], case["Xq"], M_ctx=case["Mc"], M_q=case["Mq"])
    (ol.float().mean() + pl.float().mean()).backward()
    assert model.log_lam_m.grad is not None and torch.isfinite(model.log_lam_m.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_format1_configs_load_with_legacy_defaults():
    saved = {k: v for k, v in asdict(TabularModelConfig(**SMALL_V5)).items()
             if k not in ("loo_mode", "loo_max_leverage", "zero_x2_binary")}
    cfg = TabularModelConfig(**saved)
    assert (cfg.loo_mode, cfg.zero_x2_binary) == ("clamp_legacy", False)
    fixed = TabularModelConfig(**{**SMALL_V5, "loo_mode": "exact", "zero_x2_binary": True})
    assert TabularModelConfig(**asdict(fixed)) == fixed
    with pytest.raises(ValueError):
        TabularModelConfig(loo_mode="approximate")


# --- presets and the train/resume CLI -------------------------------------------------------------

def _capture_training(monkeypatch) -> list[dict]:
    from oci.tabular_pfn import cli

    calls: list[dict] = []
    monkeypatch.setattr(cli, "run_tabular_training", lambda run_dir, steps, device, **kw: calls.append(
        {"run_dir": run_dir, "steps": steps, **kw}))
    return calls


def test_production_preset_and_launcher_settings(monkeypatch, tmp_path):
    from oci.tabular_pfn.cli import main

    calls = _capture_training(monkeypatch)
    main(["train", "--run-dir", str(tmp_path / "preset"), "--preset", "SparseTabularCausalPFN_2026-12-09",
          "--device", "cpu"])
    (preset,) = calls
    assert preset["cfg"].loo_mode == "exact" and preset["cfg"].zero_x2_binary is True
    assert len(preset["prior"].family_weights) == 8 and preset["prior"].family_weights[-1] == pytest.approx(0.14)
    assert preset["steps"] == 45_000 and preset["seed"] == 42
    record = json.loads((tmp_path / "preset" / "train_args.json").read_text())
    assert record["preset"] == "SparseTabularCausalPFN_2026-12-09" and record["differences_from_preset"] == {}
    assert len(record["tabular_pfn_sources_sha256"]) == 64

    launcher = (Path(__file__).resolve().parents[1] / "scripts" / "train_sparse_tabular_causal_pfn_2026-12-09.sh").read_text()
    assert "SparseTabularCausalPFN_2026-12-09" in launcher and "--preset" in launcher


def test_fixed_preset_differs_only_in_the_preregistered_fields(monkeypatch, tmp_path):
    from oci.tabular_pfn.cli import main

    calls = _capture_training(monkeypatch)
    for name in ("SparseTabularCausalPFN_2026-11-29", "SparseTabularCausalPFN_2026-12-08"):
        main(["train", "--run-dir", str(tmp_path / name), "--preset", name, "--device", "cpu"])
    legacy, fixed = (asdict(c["cfg"]) for c in calls)
    assert {k for k in legacy if legacy[k] != fixed[k]} == {"loo_mode", "zero_x2_binary"}
    assert (fixed["loo_mode"], fixed["loo_max_leverage"], fixed["zero_x2_binary"]) == ("exact", 0.98, True)
    assert calls[0]["prior"] == calls[1]["prior"] and calls[0]["seed"] == calls[1]["seed"] == 42


def test_preset_flags_can_be_overridden_and_the_override_is_recorded(monkeypatch, tmp_path):
    from oci.tabular_pfn.cli import main

    calls = _capture_training(monkeypatch)
    main(["train", "--run-dir", str(tmp_path), "--preset", "SparseTabularCausalPFN_2026-12-09", "--device", "cpu",
          "--loo-mode", "clamp_legacy", "--no-zero-x2-binary", "--steps", "10",
          "--eval-large-context-size", "1200", "--eval-large-studies", "2"])
    assert (calls[0]["cfg"].loo_mode, calls[0]["cfg"].zero_x2_binary, calls[0]["steps"]) == ("clamp_legacy", False, 10)
    diffs = json.loads((tmp_path / "train_args.json").read_text())["differences_from_preset"]
    assert diffs.pop("run.eval_large_context_size") == {"preset": None, "used": 1200}
    assert diffs.pop("run.eval_large_studies") == {"preset": None, "used": 2}
    assert set(diffs) == {"model.loo_mode", "model.zero_x2_binary", "run.steps"}


def test_resume_must_keep_the_recorded_preset_and_settings(monkeypatch, tmp_path):
    from oci.tabular_pfn.cli import main

    calls = _capture_training(monkeypatch)
    main(["train", "--run-dir", str(tmp_path), "--preset", "SparseTabularCausalPFN_2026-12-09", "--device", "cpu"])
    main(["resume", "--run-dir", str(tmp_path), "--preset", "SparseTabularCausalPFN_2026-12-09", "--device", "cpu"])
    assert calls[-1]["lr"] == 2.5e-4 and calls[-1]["steps"] == 45_000 and calls[-1]["resume"]
    with pytest.raises(SystemExit, match="lr"):
        main(["resume", "--run-dir", str(tmp_path), "--preset", "SparseTabularCausalPFN_2026-12-09", "--device", "cpu",
              "--lr", "1e-3"])
    with pytest.raises(SystemExit, match="preset"):
        main(["resume", "--run-dir", str(tmp_path), "--steps", "45000", "--device", "cpu"])
    with pytest.raises(SystemExit):
        main(["train", "--run-dir", str(tmp_path / "x"), "--device", "cpu"])  # --steps needed without a preset


def test_checkpoints_with_a_fix_are_format_2(tmp_path):
    from oci.tabular_pfn.model import checkpoint_format_version
    from oci.tabular_pfn.training import save_tabular_checkpoint

    assert checkpoint_format_version(TabularModelConfig(**SMALL_V5)) == 1
    for fix in ({"loo_mode": "exact"}, {"zero_x2_binary": True}):
        model = SparseTabularCausalPFN(TabularModelConfig(**{**SMALL_V5, **fix}))
        save_tabular_checkpoint(tmp_path / "c.pt", model, None, 1, {}, PriorConfig())
        assert torch.load(tmp_path / "c.pt", weights_only=False)["format_version"] == 2
