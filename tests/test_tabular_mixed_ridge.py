"""Regression tests for the mixed-precision format-2 ridge path.

Set OCI_RIDGE_STRESS=cpu or cuda to run the 4k and 20k backward cases too.
"""
from __future__ import annotations

import dataclasses
import math
import os
from unittest.mock import patch

import numpy as np
import pytest
import torch

from oci.longitudinal.model import _predict_ridge
from oci.tabular_pfn import model as tabular
from oci.tabular_pfn import ridge
from oci.tabular_pfn.presets import get_preset, preset_sha256


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _inputs(n, d, mode="plain", device="cpu"):
    gen = torch.Generator().manual_seed(8000 + n + d)
    a = torch.randn(n, d, generator=gen)
    a[:, 0] = 1
    y = torch.randn(n, generator=gen)
    grid = torch.tensor([0.05, 0.5, 2.0, 8.0, 32.0, 128.0, 512.0, 2048.0, 8192.0])
    groups = None
    if mode in ("duplicate", "near"):
        k = min(d // 4, 100)
        a[:, -k:] = a[:, 1:k + 1] + (0.0 if mode == "duplicate" else 1e-4) * a[:, -k:]
    elif mode == "sparse":
        a[:, 1:] *= torch.rand(d - 1, generator=gen) ** 4
        a[:, 1::7] = 0
    elif mode == "boundary":
        a[0, 3] = 90
    elif mode == "bootstrap":
        rows = torch.randint(n, (n,), generator=gen)
        a, y = a[rows], y[rows]
        groups = tabular._PatientGroups.from_rows(rows.numpy(), n, device)
        assert groups is not None
    elif mode == "rank_one":
        a[:, 1:] = a[:, 1:2].clone() + 2e-4 * a[:, 1:]
    else:
        assert mode == "plain"
    return a.to(device), y.to(device), grid.to(device), groups


def _run(a, y, grid, groups, *, mixed):
    dtype = torch.float32 if mixed else torch.float64
    x, b, l = (v.to(dtype).detach().requires_grad_() for v in (a, y, grid))
    fit, loo = tabular._fit_ard_loo_cv_ridge(
        x, b, l, 4.0, loo_mode="exact", max_leverage=0.98,
        ridge_precision="mixed" if mixed else "original", patient_groups=groups,
    )
    # Exercise the query factor as well as the cross-validated estimates.
    vals = (fit.weights, fit.alpha, loo, *_predict_ridge(fit, x[:7]))
    rng = torch.Generator().manual_seed(87901)
    loss = sum(
        (v.double() * torch.randn(v.shape, generator=rng).to(v.device)).sum()
        / math.sqrt(v.numel())
        for v in vals
    )
    grads = torch.autograd.grad(loss, (x, b, l))
    assert all(bool(torch.isfinite(v).all()) for v in (*vals, *grads))
    return tuple(v.detach().double() for v in (*vals, *grads))


def _check_parity(n, d, mode, device="cpu"):
    a, y, grid, groups = _inputs(n, d, mode, device)
    reference = _run(a, y, grid, groups, mixed=False)
    result = _run(a, y, grid, groups, mixed=True)
    for v, ref in zip(result[:5], reference[:5], strict=True):
        torch.testing.assert_close(v, ref, atol=3e-5, rtol=5e-5)
    for grad, ref in zip(result[5:], reference[5:], strict=True):
        # Absolute error for a vanishing derivative, otherwise relative L2.
        assert (grad - ref).norm() < 5e-6 + 3e-4 * ref.norm()
    if groups is not None:
        i, w = groups.first, groups.sqrt_count.float()
        a, y = a[i] * w[:, None], y[i] * w
    with torch.no_grad():
        expected, h_ref = tabular._exact_loo_residuals(a, y, grid, 1e-4)
        _, _, resid, h = ridge.factors(a, y, grid, 1e-4, 0.98)
    torch.testing.assert_close(h, h_ref, rtol=1e-5, atol=3e-6)
    torch.testing.assert_close(resid, expected, rtol=1e-4, atol=3e-5)
    assert torch.equal(h.amax(1) <= 0.98, h_ref.amax(1) <= 0.98)


@pytest.mark.parametrize("n,d,mode", [
    (80, 160, "plain"), (120, 120, "near"), (520, 500, "boundary"),
    (1040, 240, "duplicate"), (1040, 240, "near"), (840, 96, "sparse"),
    (160, 160, "bootstrap"), (1200, 120, "bootstrap"), (2500, 120, "rank_one"),
])
def test_forward_leverage_query_and_gradients(n, d, mode):
    _check_parity(n, d, mode)


@pytest.mark.skipif(not os.environ.get("OCI_RIDGE_STRESS"), reason="large ridge stress suite")
@pytest.mark.parametrize("n", [4000, 20000])
@pytest.mark.parametrize("mode", ["plain", "duplicate", "near", "sparse", "boundary", "bootstrap"])
def test_large_ridge(n, mode):
    _check_parity(n, 500, mode, os.environ["OCI_RIDGE_STRESS"])


def test_rechecks_only_penalties_close_to_interpolation():
    a, y, grid, _ = _inputs(520, 500)
    _, exact = tabular._exact_loo_residuals(a, y, grid, 1e-4)
    close = exact.amax(1) > 0.96
    assert close.any() and not close.all()
    assert (exact.amax(1) > 0.98).any() and (exact.amax(1) < 0.98).any()
    with patch.object(ridge, "_full_leverage", wraps=ridge._full_leverage) as check:
        _, _, _, h = ridge.factors(a, y, grid, 1e-4, 0.98)
    assert check.call_count == 1
    assert check.call_args.args[1].shape[0] == int(close.sum())
    torch.testing.assert_close(h[close], exact[close], atol=1e-12, rtol=0)
    assert torch.equal(h.amax(1) <= 0.98, exact.amax(1) <= 0.98)


def test_flat_retained_grid_with_excluded_interpolation_outlier():
    gen = torch.Generator().manual_seed(11)
    n, d = 2500, 120
    u = torch.randn(n, 1, generator=gen)
    a = torch.cat((torch.ones_like(u), 2 * u + 1e-3 * torch.randn(n, d - 1, generator=gen)), 1)
    a[0, 1] += 25
    y = torch.randn(n, generator=gen)
    y -= y.mean()
    y -= u[:, 0] * ((u[:, 0] @ y) / u[:, 0].square().sum())
    y[0] = 5
    grid = torch.tensor([0.05, 1000, 2000, 4000, 8000, 12000, 20000, 30000, 50000])
    residual, ref = tabular._exact_loo_residuals(a, y, grid, 1e-4)
    keep = ref.amax(1) <= 0.98
    mse = residual.square().mean(1)
    assert not keep[0] and keep[1:].all()
    assert mse.std(unbiased=False) > 1e-3 * mse.mean()
    assert mse[keep].std(unbiased=False) < 1e-3 * mse[keep].mean()
    # A projected leverage rounded to 1 must not poison the guard either.
    project = ridge._project

    def rounded(*args):
        h = project(*args)
        h[0, 0] = 1
        return h

    for fn in (project, rounded):
        with patch.object(ridge, "_project", fn):
            _, _, _, h = ridge.factors(a, y, grid, 1e-4, 0.98)
            fit, _ = tabular._fit_ard_loo_cv_ridge(
                a, y, grid, 4.0, loo_mode="exact", max_leverage=0.98, ridge_precision="mixed"
            )
        torch.testing.assert_close(h, ref, atol=1e-12, rtol=0)
        # Reference uses double throughout CV, including the reduction. The
        # original float32 path rounds LOPO residuals before standardization.
        expected = torch.zeros_like(mse)
        expected[keep] = (-4 * (mse[keep] - mse[keep].min()) / mse[keep].std(unbiased=False)).softmax(0)
        torch.testing.assert_close(fit.alpha.double(), expected, atol=1e-6, rtol=0)


def test_nonfinite_projection_discards_entire_backward_graph():
    a, y, grid, _ = _inputs(120, 31)
    a.requires_grad_()
    y.requires_grad_()

    def overflow(x, inv):
        bad = (x[0, 0] * float("inf")).square()
        return torch.cat((bad.expand(1, len(x)), ridge._tile(x, inv[1:].float().contiguous()).double()))

    with patch.object(ridge, "_project", overflow):
        got = ridge.factors(a, y, grid, 1e-4, 0.98)
    ref = ridge._full(a, y, grid, 1e-4)
    for x, r in zip(got, ref, strict=True):
        torch.testing.assert_close(x, r, atol=0, rtol=0)
    def gradients(result):
        return torch.autograd.grad(sum(t.square().mean() for t in result), (a, y))

    for actual, expected in zip(gradients(got), gradients(ref), strict=True):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_wide_query_keeps_well_scaled_float32_solve_and_guards_small_pivots():
    a, y, grid, _ = _inputs(80, 160)
    for scale, expect_double in [(0.01, False), (1.0, True)]:
        x = a.clone()
        x[:, 1:] *= scale
        chol, _, _, _ = ridge.factors(x, y, grid, 1e-4, 0.98)
        assert chol.dtype == (torch.float64 if expect_double else torch.float32)


def test_custom_leverage_cutoff_and_all_excluded():
    a, y, grid, _ = _inputs(160, 23)
    _, exact = tabular._exact_loo_residuals(a, y, grid, 1e-4)
    cutoff = float(exact[2].max())
    for limit in (cutoff - 1e-11, cutoff + 1e-11, 1e-8):
        _, _, _, h = ridge.factors(a, y, grid, 1e-4, limit)
        assert torch.equal(h.amax(1) <= limit, exact.amax(1) <= limit)
        fit, _ = tabular._fit_ard_loo_cv_ridge(
            a, y, grid, 4.0, loo_mode="exact", max_leverage=limit, ridge_precision="mixed"
        )
        active = exact.amax(1) <= limit
        if not active.any():
            active.fill_(True)
        assert torch.equal(fit.alpha > 0, active)


@pytest.mark.parametrize("weighted", [True, False])
def test_dual_matches_independent_high_accuracy_deletions(weighted):
    # Avoid a large offset in the comparison too. Evaluate each fit against
    # the original, rectangular least-squares problem with explicit penalties.
    a, y, grid, _ = _inputs(80, 96)
    a, y, grid = a.double(), y.double(), grid[:3].double()
    if weighted:
        root = torch.arange(80).remainder(4).double().add(1).sqrt()
        a, y = a * root[:, None], y * root
    e, h = ridge._dual(a, y, grid, 1e-4)
    for k, lam in enumerate(grid):
        penalty = lam.repeat(a.size(1))
        penalty[0] = 1e-4
        aug = torch.cat((a, torch.diag(penalty.sqrt())))
        target = torch.cat((y, y.new_zeros(a.size(1))))
        basis = torch.linalg.qr(aug, mode="reduced").Q
        torch.testing.assert_close(h[k], basis[:len(a)].square().sum(1), atol=1e-12, rtol=0)
        for i in (0, 23, 79):
            keep = torch.arange(len(aug)) != i
            w = torch.linalg.lstsq(aug[keep], target[keep], driver="gels").solution
            torch.testing.assert_close(e[k, i], y[i] - a[i] @ w, atol=1e-12, rtol=0)


def test_grouped_leave_one_patient_out_is_not_row_deletion():
    rows = np.array([7, 1, 4, 1, 3, 1, 3, 4, 0, 6, 2])
    a, y, grid, _ = _inputs(8, 3)
    a, y, grid = a[rows], y[rows], grid[:4]
    groups = tabular._PatientGroups.from_rows(rows, len(rows), a.device)
    result, fitted = tabular._fit_ard_loo_cv_ridge(
        a, y, grid, 4.0, loo_mode="exact", ridge_precision="mixed", patient_groups=groups,
    )
    expected = []
    for lam in grid:
        penalty = torch.diag(torch.tensor([1e-4, lam, lam], dtype=torch.float64))
        forecasts = []
        for i, pid in enumerate(rows):
            keep = rows != pid
            x = a[keep].double()
            w = torch.linalg.solve(x.T @ x + penalty, x.T @ y[keep].double())
            forecasts.append(a[i].double() @ w)
        expected.append(torch.stack(forecasts))
    expected = torch.stack(expected)
    mse = (y - expected).square().mean(1)
    alpha = (-4 * (mse - mse.min()) / mse.std(unbiased=False)).softmax(0)
    torch.testing.assert_close(result.alpha, alpha.float(), atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(fitted, (alpha @ expected).float(), atol=3e-6, rtol=1e-5)


def test_guarded_retry_rebuilds_design_and_response():
    a, y, grid, _ = _inputs(132, 17)
    a[:, -1] = a[:, 1]
    # Simulate failure in the rounded Gram and corrupt the associated RHS.
    # The reference must come entirely from the original design.
    g = torch.full((17, 17), -1.0, dtype=torch.double)
    invalid = torch.ones(17, dtype=torch.double) * 100
    with patch.object(ridge, "_gram", return_value=(g, invalid)):
        actual = ridge.factors(a, y, grid, 1e-4, 0.98)
    for got, expected in zip(actual, ridge._full(a, y, grid, 1e-4), strict=True):
        torch.testing.assert_close(got, expected, atol=0, rtol=0)


@pytest.mark.parametrize("idx", [0, 1, 2])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_design_response_or_grid_raises(idx, value):
    inputs = _inputs(80, 13)[:3]
    inputs[idx][0] = value
    with pytest.raises(torch.linalg.LinAlgError):
        ridge.factors(*inputs, 1e-4, 0.98)


def test_double_failure_propagates():
    a, y, grid, _ = _inputs(80, 13)
    with patch.object(ridge, "_ieee_matmul", return_value=False), patch.object(
        torch.linalg, "cholesky", side_effect=torch.linalg.LinAlgError("unrecoverable")
    ):
        with pytest.raises(torch.linalg.LinAlgError, match="unrecoverable"):
            ridge.factors(a, y, grid, 1e-4, 0.98)


def test_autocast_tf32_and_process_settings(monkeypatch):
    a, y, grid, _ = _inputs(248, 28)
    before = torch.get_float32_matmul_precision()
    with torch.autocast("cpu", torch.bfloat16):
        vals = ridge.factors(a, y, grid, 1e-4, 0.98)
    ref = ridge.factors(a, y, grid, 1e-4, 0.98)
    for actual, expected in zip(vals, ref, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
    assert not ridge._ieee_matmul(torch.device("cuda"))
    with patch.object(torch, "get_float32_matmul_precision", return_value="high"):
        with patch.object(ridge, "_gram", side_effect=AssertionError("unsafe FP32")):
            e, h = ridge.factors(a, y, grid, 1e-4, 0.98)[2:]
        r, v = tabular._exact_loo_residuals(a, y, grid, 1e-4)
        torch.testing.assert_close(e, r, atol=1e-12, rtol=0)
        torch.testing.assert_close(h, v, atol=1e-12, rtol=0)
    assert torch.get_float32_matmul_precision() == before


def _tiny(**kwargs):
    return tabular.TabularModelConfig(
        col_dim=32, study_width=32, study_layers=2, heads=4, col_attn_layers=1,
        bins=17, attn_slots=8, top_k_nuis=16, top_k_cate=8, ridge_grid_size=4,
        loo_mode="exact", **kwargs
    )


def test_legacy_checkpoints_and_nondefault_recipe_identity():
    cfg = _tiny()
    state = dataclasses.asdict(cfg)
    for k in ("ridge_precision", "attention_precision"):
        del state[k]
    saved = {"model": state, "weights": tabular.SparseTabularCausalPFN(cfg).state_dict()}
    net = tabular.SparseTabularCausalPFN.from_checkpoint(saved, "cpu")
    assert net.cfg == cfg
    with pytest.warns(UserWarning, match="arithmetic"):
        net.set_inference_precision(ridge_precision="mixed", attention_precision="fp32")
    assert net._loo_kwargs()["ridge_precision"] == "mixed"
    assert not net._use_bf16(torch.device("cuda"))
    assert saved["model"] == state and "ridge_precision" not in state
    assert tabular.checkpoint_format_version(net.cfg) == 2
    default = get_preset("SparseTabularCausalPFN")
    old = get_preset("SparseTabularCausalPFN")
    for key, setting in (("ridge_precision", "original"), ("attention_precision", "fp32")):
        del old["model"][key]
        changed = get_preset("SparseTabularCausalPFN")
        changed["model"][key] = setting
        assert preset_sha256(default) != preset_sha256(changed)
    assert preset_sha256(default) != preset_sha256(old)
    old["model"].update(ridge_precision="original", attention_precision="auto")
    assert preset_sha256(default) != preset_sha256(old)
    with pytest.raises(ValueError, match="exact"):
        tabular.TabularModelConfig(ridge_precision="mixed")
    with pytest.raises(ValueError, match="attention_precision"):
        _tiny(attention_precision="invalid")
    with pytest.raises(ValueError, match="ridge_precision"):
        _tiny(ridge_precision="invalid")


@pytest.mark.parametrize("early_stop", [False, True])
def test_section_events_stop_at_end_of_checkpointed_forward(early_stop):
    from scripts.benchmark_tabular_ridge import _sections

    net = tabular.SparseTabularCausalPFN(_tiny()).train()
    x = torch.randn(41, 9, 32, requires_grad=True)
    with patch.object(torch.cuda, "Event") as event:
        with torch.utils.checkpoint.set_checkpoint_early_stop(early_stop), _sections() as events:
            memories = net._context_attention(x, checkpoint_layers=True)
        before = {k: list(v) for k, v in events.items()}
        assert {k: len(v) for k, v in before.items()} == {"slot": 2, "sample": 1}
        calls = event.call_count
        assert memories[-1].shape == (1,41,32)
        assert memories[-1].untyped_storage().nbytes() == memories[-1].numel()*memories[-1].element_size()
        sum(m.square().mean() for m in memories).backward()
        assert x.grad is not None
        assert event.call_count == calls and events == before


def test_fp32_attention_blocking_respects_axes_and_gradient():
    torch.manual_seed(125)
    net = tabular.SparseTabularCausalPFN(_tiny(attention_precision="fp32")).train()
    context = torch.randn(41, 9, 32, requires_grad=True)
    probe = torch.randn(10, 41, 32)
    state = (context, *net.study_layers.parameters())

    def run(tiled):
        cap = 41 * 2 * 32 if tiled else 10**6
        with patch.object(tabular, "_ATTENTION_TILE", cap):
            v = torch.cat(net._context_attention(context, checkpoint_layers=tiled))
            gradients = torch.autograd.grad((v * probe).sum(), state, allow_unused=True)
        return v.detach(), gradients

    reference, ref_grad = run(False)
    test, grad = run(True)
    torch.testing.assert_close(test, reference, atol=4e-6, rtol=1e-5)
    for x, y in zip(grad, ref_grad, strict=True):
        if y is None:
            assert x is None
        else:
            torch.testing.assert_close(x, y, atol=5e-5, rtol=1e-4)


@pytest.mark.parametrize(
    "patients,cap,joint",
    [(3, 2624, True), (3, 2500, False), (12, 2624, False), (50, 12000, False)],
)
def test_fp32_bounded_queries_preserve_treatment_and_propensity_gradients(patients, cap, joint):
    from types import SimpleNamespace

    torch.manual_seed(7112)
    net = tabular.SparseTabularCausalPFN(_tiny(attention_precision="fp32")).train()
    context = torch.randn(41, 9, 32, requires_grad=True)
    slots = torch.randn(patients, 8, 32, requires_grad=True)
    scale = tabular.ArmScale.from_context(torch.arange(41) % 2, (torch.arange(41) // 3) % 2)
    probe = torch.randn(patients, 35)
    state = (context, slots, *net.study_layers.parameters(), *net.outcome_token.parameters())
    # 3 x 3 x 8 x 32 features fit in 2500 elements until the outcome slot
    # is counted. The 50-patient case tiles queries even when the context fits.
    def reference(q, memories, **kwargs):
        for layer, memory in zip(net.study_layers, memories, strict=True):
            q = layer.slot_mix(q)
            q = layer.sample_mix(q[:, -len(memory):], memory)
        return q[:, -1].float()

    def run(tiled):
        cap_used = cap if tiled else 10**6
        with patch.object(tabular, "_ATTENTION_TILE", cap_used):
            mem = SimpleNamespace(
                host_context=None,
                attn_memories=net._context_attention(context, checkpoint_layers=False),
            )
        first, last = net.study_layers
        with (
            patch.object(tabular, "_ATTENTION_TILE", cap_used),
            patch.object(net, "_build_patient_slots", return_value=slots),
            patch.object(net, "_attend_queries", wraps=net._attend_queries if tiled else reference) as attend,
            patch.object(first, "slot_mix", wraps=first.slot_mix) as slots_0,
            patch.object(last, "slot_mix", wraps=last.slot_mix) as slots_1,
            patch.object(first, "sample_mix", wraps=first.sample_mix) as samples_0,
            patch.object(last, "sample_mix", wraps=last.sample_mix) as samples_1,
            patch.object(tabular, "checkpoint", wraps=tabular.checkpoint) as recompute,
        ):
            y, prop = net._query_attention(slots, None, None, mem, None, None, scale)
            v = torch.cat((y.flatten(1), prop[:, None]), dim=1)
            assert attend.call_count == (1 if tiled and joint else 2)
            assert recompute.called == (tiled and torch.is_grad_enabled())
            for mix in (slots_0, slots_1):
                assert sum(len(c.args[0]) for c in mix.call_args_list) == 3 * patients
                assert all(c.args[0].numel() <= cap_used for c in mix.call_args_list)
                assert all(c.args[0].shape[1] == 9 for c in mix.call_args_list)
            for mix in (samples_0, samples_1):
                assert mix.called
                for call in mix.call_args_list:
                    q, keys = call.args
                    assert max(q.numel(), keys.numel()) <= cap_used
                    assert keys.shape[1] == len(context)
                    if tiled and mix is samples_1:
                        assert q.shape[1] == keys.shape[0] == 1
            if not torch.is_grad_enabled():
                return v
            return v.detach(), torch.autograd.grad((v * probe).sum(), state)

    ref, ref_grad = run(False)
    got, gradients = run(True)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=4e-6)
    for actual, expected in zip(gradients, ref_grad, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=5e-5)
    with torch.inference_mode():
        net.eval()
        torch.testing.assert_close(run(True), run(False), rtol=1e-5, atol=4e-6)


def test_continuous_readout_large_offset_retains_small_spread_and_gradient():
    torch.manual_seed(619)
    net = tabular.SparseTabularCausalPFN(_tiny())
    t = torch.arange(64) % 2
    y = (torch.arange(64) % 7 - 3) * 0.015625 + 32768.
    scale = tabular.ArmScale.from_context(t, y, outcome_type="continuous")
    logits = torch.randn(20, 2, len(net.centers), requires_grad=True)
    mean, sd = net.risk_stats(logits, scale)
    weights = logits.double().softmax(-1)
    grid = scale.center.double()[:, None] + scale.grid_scale.double() * net.centers.double()
    ref = (grid * weights).sum(-1)
    ref_sd = ((grid - ref[..., None]).square() * weights).sum(-1).sqrt()
    torch.testing.assert_close(mean, ref.float(), rtol=0, atol=0)
    torch.testing.assert_close(sd, ref_sd.float(), rtol=1e-6, atol=1e-8)
    actual_grad, = torch.autograd.grad((mean + sd).sum(), logits)
    ref_grad, = torch.autograd.grad((ref + ref_sd).sum(), logits)
    torch.testing.assert_close(actual_grad, ref_grad, rtol=1e-5, atol=1e-8)


def test_fp32_bounds_math_scores_even_when_queries_and_keys_fit_separately():
    torch.manual_seed(3112)
    net = tabular.SparseTabularCausalPFN(_tiny(attention_precision="fp32"))
    layer = net.study_layers[0]
    context = torch.randn(50, 4, 32, requires_grad=True)
    queries = torch.randn(9, 4, 32, requires_grad=True)
    probe = torch.randn(9, 32)

    def run():
        memory = net._context_attention(context, checkpoint_layers=False)
        out = net._attend_queries(queries, memory)
        return out.detach(), torch.autograd.grad((out * probe).sum(), (context, queries))

    ref, ref_grad = run()
    with (
        patch.object(tabular, "_SCORE_TILE", 3 * 4 * 50 * 4),
        patch.object(layer, "sample_mix", wraps=layer.sample_mix) as mix,
    ):
        result, grad = run()
        # Both context self-attention and the query pass should be bounded,
        # including any recomputations in backward.
        calls = mix.call_args_list
        assert [len(call.args[0]) for call in calls[:20]] == [3] * 16 + [2, 3, 3, 3]
        assert all(len(call.args[0]) <= 3 and call.args[1].shape == (4, 50, 32) for call in calls)
    torch.testing.assert_close(result, ref, rtol=1e-5, atol=4e-6)
    for actual, expected in zip(grad, ref_grad, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=5e-6)


def test_fp32_eval_selects_attention_math_and_workspace_together():
    net = tabular.SparseTabularCausalPFN(_tiny(attention_precision="fp32_eval"))
    tensor = torch.zeros((1, 2, 3))
    device = torch.device("cuda")
    with (
        patch.object(tabular, "_ATTENTION_TILE", 1),
        patch.object(torch.cuda, "is_bf16_supported", return_value=True),
    ):
        for _ in range(2):
            net.train()
            assert net._use_bf16(device)
            assert not net._tile_attention(tensor)
            with torch.inference_mode():
                assert not net._use_bf16(device)
                assert net._tile_attention(tensor)
            assert net._use_bf16(device)
            net.eval()
            assert not net._use_bf16(device)
            assert net._tile_attention(tensor)
        net.train()
        assert not net._use_bf16(torch.device("cpu"))
        with patch.object(torch.cuda, "is_bf16_supported", return_value=False):
            assert not net._use_bf16(device)


@pytest.mark.parametrize("attention", ["fp32", "fp32_eval"])
def test_fork_preserves_optimizer_history_and_resume(tmp_path, attention):
    import json

    from oci.tabular_pfn.prior import PriorConfig
    from oci.tabular_pfn.training import file_sha256, load_tabular_run, run_tabular_training
    from scripts.fork_tabular_precision import fork

    source, dest = tmp_path / "origin", tmp_path / "continuation"
    cfg = _tiny()
    prior = PriorConfig(
        min_features=18, max_features=22, family_weights=(1, 0, 0, 0, 0, 0, 0, 0)
    )
    train = dict(steps=4, device="cpu", min_context_size=80, context_size=84,
                 query_size=12, grad_accum_steps=2, eval_every=0, seed=42)
    run_tabular_training(source, **train, cfg=cfg, prior=prior, stop_at_step=2)
    old = torch.load(source / "checkpoint.pt", map_location="cpu", weights_only=False)
    (source / "train_args.json").write_text(json.dumps({
        "model": dataclasses.asdict(cfg), "prior": dataclasses.asdict(prior),
        "run": {**old["settings"], **train},
    }))
    original = file_sha256(source / "checkpoint.pt")
    options = dict(ridge_precision="mixed", attention_precision=attention)
    info = fork(source, dest, **options)
    assert info["source_sha256"]["checkpoint.pt"] == original
    assert info["after_step"] == 2 and info["new"] == options
    with pytest.raises(FileExistsError):
        fork(source, dest, **options)
    ck = torch.load(dest / "checkpoint.pt", map_location="cpu", weights_only=False)
    torch.testing.assert_close(ck["weights"], old["weights"], atol=0, rtol=0)
    torch.testing.assert_close(ck["optimizer"], old["optimizer"], atol=0, rtol=0)
    with patch.object(ridge, "factors", wraps=ridge.factors) as solves:
        run_tabular_training(dest, **train, resume=True, stop_at_step=3)
        assert solves.called
    continued = torch.load(dest / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert continued["step"] == 3
    assert continued["settings"]["precision_changes"] == [info]
    assert continued["model"]["attention_precision"] == attention
    net, _ = load_tabular_run(dest)
    assert not net.training and net._fp32_attention()
    assert net.cfg.ridge_precision == "mixed"
    assert net.train()._fp32_attention() == (attention == "fp32")
    assert max(s["step"] for s in continued["optimizer"]["state"].values()) == 3
    assert (dest / "metrics.jsonl").read_bytes().startswith((source / "metrics.jsonl").read_bytes())
    assert file_sha256(source / "checkpoint.pt") == original
    with (source / "metrics.jsonl").open("ab") as stream:
        stream.write(b'{"step": 3}\n')
    with pytest.raises(ValueError, match="one metric row"):
        fork(source, tmp_path / "bad", **options)
    assert not (tmp_path / "bad").exists()


def test_precision_fork_checks_schedule_best_and_legacy_library(tmp_path):
    import json

    from oci.tabular_pfn.presets import RUN_KEYS
    from scripts.fork_tabular_precision import fork

    source, dest = tmp_path / "source", tmp_path / "dest"
    source.mkdir()
    model = tabular.SparseTabularCausalPFN(_tiny())
    run = {k: i + 10 for i, k in enumerate(RUN_KEYS)}
    sha = "ab" * 32
    state = {
        "format_version": 2, "step": 2, "settings": {**run, "prior_library_sha256": sha},
        "prior": {"library_path": "immutable.json"}, "model": dataclasses.asdict(model.cfg),
        "weights": model.state_dict(), "optimizer": {"state": {1: {}}},
    }
    record = {"prior": state["prior"], "model": state["model"], "run": run, "prior_library_sha256": sha}
    options = {"ridge_precision": "mixed", "attention_precision": "fp32_eval"}
    torch.save(state, source / "checkpoint.pt")
    (source / "metrics.jsonl").write_text('{"step":1}\n{"step":2}\n')
    args = source / "train_args.json"
    for key in RUN_KEYS:
        args.write_text(json.dumps(dict(record, run={**run, key: run[key] + 1})))
        with pytest.raises(ValueError, match=key):
            fork(source, dest, **options)
        assert not dest.exists()
    args.write_text(json.dumps(dict(record, prior_library_sha256=None)))
    with pytest.raises(ValueError, match="consistent"):
        fork(source, dest, **options)
    args.write_text(json.dumps(record))
    torch.save(dict(state, prior_library_sha256="ff" * 32), source / "checkpoint.pt")
    with pytest.raises(ValueError, match="consistent"):
        fork(source, dest, **options)
    torch.save(state, source / "checkpoint.pt")
    best = source / "best_checkpoint.pt"
    for invalid in (0, 1.5, 3, None):
        torch.save(dict(state, step=invalid), best)
        with pytest.raises(ValueError, match="best_checkpoint.pt step"):
            fork(source, dest, **options)
        assert not dest.exists()
    torch.save(dict(state, step=1), best)
    fork(source, dest, **options)
    assert (dest / best.name).read_bytes() == best.read_bytes()
