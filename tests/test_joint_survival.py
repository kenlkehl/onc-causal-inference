"""Gradient routing, label isolation and pairing for the mixed-endpoint experiment."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from oci.tabular_pfn.distributed import TrainingGroup
from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig
from oci.tabular_pfn.presets import get_preset
from oci.tabular_pfn.prior import PriorConfig
from oci.tabular_pfn.survival_curve import ENDS, CurveHead, encode_study
from scripts.evaluate_joint_survival import MONITORS
from scripts.joint_survival import (
    ARMS,
    BATCH,
    QUERY,
    JointPFN,
    generate,
    linked_features,
    linked_inputs,
    schedule,
    signature,
    study_loss,
    time_inputs,
)
from scripts.summarize_joint_survival import comparisons, relative_rmse
from scripts.train_joint_survival import local_tasks, rates


@pytest.fixture(scope="module")
def tiny():
    cfg = TabularModelConfig(
        **{
            **get_preset("SparseTabularCausalPFN")["model"],
            "col_dim": 32,
            "study_width": 32,
            "study_layers": 1,
            "col_attn_layers": 1,
            "heads": 4,
            "bins": 17,
            "top_k_nuis": 24,
            "top_k_cate": 16,
            "attn_slots": 12,
            "pair_top_k": 8,
            "epi_pair_k": 10,
            "ridge_grid_size": 5,
        }
    )
    num_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(777)
        yield SparseTabularCausalPFN(cfg)
    torch.set_num_threads(num_threads)


@pytest.fixture(scope="module")
def prior():
    return asdict(PriorConfig(**get_preset("SparseTabularCausalPFN")["prior"]))


def test_schedule_and_rank_ownership():
    draws = []
    for rep in [0, 1]:
        for j in [1, 201, 400]:
            tasks = schedule(j, rep)
            assert Counter(k for k, *_ in tasks) == {
                "binary": 6,
                "continuous": 3,
                "rmst": 3,
            }
            assert tasks == schedule(j, rep)
            ids = [
                i
                for rank in range(8)
                for i in local_tasks(tasks, TrainingGroup(rank, 8))
            ]
            assert sorted(ids) == list(range(BATCH))
            draws.extend(t[1] for t in tasks)
    assert len(set(draws)) == len(draws) and all(v % 2 == 0 for v in draws)
    monitors = [i for subset in MONITORS.values() for i in subset]
    assert len(set(monitors)) == len(monitors)
    for block in (range(64, 112), range(128, 253), range(400, 450)):
        assert not set(monitors).intersection(block)


def test_endpoint_generation_and_observable_boundary(prior):
    for kind in ("binary", "continuous", "rmst"):
        task = (kind, 126000022, 240, 32)
        ep = generate(task, prior)
        assert signature(ep) == signature(generate(task, prior))
        assert ep["meta"].get("outcome_type", "binary") == kind
    h = ep["meta"]["horizon_days"]
    assert np.all(ep["days"] <= h)
    np.testing.assert_allclose(ep["days"] / h, ep["y"], rtol=1e-6)
    assert ep["means"].shape == (QUERY, 2, len(ENDS))
    assert np.all(ep["means"] <= np.asarray(ENDS) + 1e-6)
    assert np.all(np.diff(ep["survival"], axis=-1) <= 1e-12)
    a = linked_inputs(time_inputs(ep, 240))
    for name in ("means", "survival", "event", "days", "t", "y"):
        ep[name][-QUERY:] = 0
    b = linked_inputs(time_inputs(ep, 240))
    for old, new in zip(a[1:], b[1:], strict=True):
        np.testing.assert_array_equal(old, new)
    assert np.array_equal(a[0].treatment, b[0].treatment)


def test_unfrozen_and_frozen_inputs_match_and_flip(tiny, prior):
    ep = generate(("rmst", 126000022, 240, 32), prior)
    raw = time_inputs(ep, 240)
    tiny.eval()
    z = linked_features(tiny, linked_inputs(raw))
    np.testing.assert_allclose(z.detach().numpy(), encode_study(tiny, raw), atol=1e-6)
    reverse = linked_features(
        tiny, linked_inputs(replace(raw, treatment=1 - raw.treatment))
    )
    torch.testing.assert_close(z.flip(1), reverse, atol=1e-5, rtol=1e-5)
    assert z[..., 21:].requires_grad


def _net(tiny, mode):
    head = None if mode == "scalar" else CurveHead(direct=mode == "direct", width=16)
    return JointPFN(tiny, mode, head).train()


def _gradients(model):
    return {
        name: param.grad.detach().clone()
        for name, param in model.named_parameters()
        if param.grad is not None
    }


@pytest.mark.parametrize("mode", ARMS)
def test_survival_gradient_reaches_shared_weights(mode, tiny, prior):
    model = _net(tiny, mode)
    ep = generate(("rmst", 126000022, 240, 32), prior)
    model.zero_grad(set_to_none=True)
    loss, _ = study_loss(model, ep)
    loss.backward()
    grads = _gradients(model)
    assert all(torch.isfinite(g).all() for g in grads.values())
    assert any(
        k.startswith("backbone.study_layers.") and g.abs().sum() > 0
        for k, g in grads.items()
    )
    if mode != "scalar":
        assert any(
            k.startswith("head.") and g.abs().sum() > 0 for k, g in grads.items()
        )


@pytest.mark.parametrize("kind", ["binary", "continuous"])
def test_scalar_gradients_start_identical_and_bypass_temporal_head(kind, tiny, prior):
    ep = generate((kind, 126000022, 160, 8), prior)
    ref = None
    for mode in ARMS:
        model = _net(tiny, mode)
        model.zero_grad(set_to_none=True)
        loss, _ = study_loss(model, ep)
        loss.backward()
        grads = _gradients(model)
        assert not any(k.startswith("head.") for k in grads)
        if ref is not None:
            torch.testing.assert_close(grads, ref)
        ref = grads


def test_long_context_recomputation_has_same_gradient(tiny, prior):
    ep = generate(("rmst", 126000022, 1401, 8), prior)
    model = _net(tiny, "curve")
    model.zero_grad(set_to_none=True)
    study_loss(model, ep)[0].backward()
    expected = _gradients(model)
    model.zero_grad(set_to_none=True)

    def full(fn, x, **kw):
        return fn(x)

    with patch("scripts.joint_survival.checkpoint", full):
        study_loss(model, ep)[0].backward()
    torch.testing.assert_close(_gradients(model), expected)


def test_bootstrap_uses_studies_and_never_ensembles():
    # Opposite model errors on the same study must not cancel.
    rows = []
    for d in [1.0, 2.0, 3.0]:
        z = np.zeros((2, 2))
        item = {"truth": z}
        for mode in ARMS:
            for j in range(2):
                item[mode + str(j)] = (
                    z if mode != "curve" else np.array([[0.0, d], [0.0, d]]) * (-1) ** j
                )
        rows.append(item)
    score = comparisons(rows, [0, 1])
    point, lo, hi = score["curve_minus"]["direct"]["cate"]
    assert score["n"] == 3
    assert point == pytest.approx(np.sqrt(14 / 3))
    assert lo == 1 and hi == 3


def test_relative_intervals_pair_the_same_studies():
    err = np.arange(1.0, 9.0).reshape(2, 2, 2)
    assert relative_rmse(err, err * 2) == [-50.0, -50.0, -50.0]
    assert relative_rmse(err, err * 0.0) is None
    with pytest.raises(ValueError):
        relative_rmse(err, err[1:])


def test_learning_rate_tracks_the_original_step():
    settings = {"warmup_steps": 800, "lr": 0.00025, "steps": 45000}
    lr, head = rates(settings, 1000, 1, 0.0001, 10)
    assert 0.000249 < lr < 0.00025 and head == 0.0001
