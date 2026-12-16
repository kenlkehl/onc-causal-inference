"""Regression tests for causal time ordering, study matching and gradient budgets."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from causal_programs import rmst
from oci.tabular_pfn.native_survival import (
    MODES,
    CURVE_MODES,
    NativeSurvivalPFN,
    observed_bins,
    risk_sets,
)
from oci.tabular_pfn.survival_curve import ENDS, CurveInputs, LANDMARK_IDX
from scripts.joint_survival import BATCH, generate, time_inputs
from scripts.native_survival_objective import accumulate, objectives, supported_indices
from scripts.survival_curve_challenges import cases
from scripts.survival_curve_data import limit_context
from scripts.train_joint_survival import head_groups, head_digest, rates
from tests.test_joint_survival import prior, tiny  # noqa: F401


def _net(backbone, mode):
    torch.manual_seed(903)
    net = NativeSurvivalPFN(backbone, mode)
    net.zero_grad(set_to_none=True)
    return net


@pytest.fixture(scope="module")
def survival(prior):  # noqa: F811
    return generate(("rmst", 126000022, 240, 32), prior)


def test_weighted_risk_sets_and_right_endpoints():
    days = torch.tensor([10.0, 75.0, 30.0, 60.0, 1825.0, 48.0])
    arm = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    event = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    bins = observed_bins(arm, days, event)
    # Only day 48 is an interior dropout. Ends at 30, 60, 1825 are not.
    assert bins[..., 3].sum() == 1
    assert bins[5, 1, 1, 3] == 1
    assert bins[4, 1, :, 0].sum() == len(ENDS)
    assert bins[..., 2].sum() == 2
    w = torch.tensor([[0.1, 0.2, 0.3, 0.4, 1.0, 4.0]])
    out = risk_sets(bins, w)
    torch.testing.assert_close(out, risk_sets(bins, w * 142))
    torch.testing.assert_close(
        out[0, 0, :3, 0], torch.tensor([1 / 0.30, 0.36 / 0.2, 1.0])
    )
    torch.testing.assert_close(out[0, 0, 2, 1], torch.tensor(15 / 365))
    assert not out[0, 0, 3:].any()
    assert out[0, 0, 2, 2] == pytest.approx(1.0)


def test_structural_zero_stays_zero():
    law = {"homogeneous_log_hr": -0.8}
    null = {"is_null_hte": True}
    np.testing.assert_array_equal(rmst.structural_effect(np.zeros(8), null, law), 0.0)
    np.testing.assert_array_equal(rmst.structural_effect(np.ones(8), null, law), -0.8)


@pytest.mark.parametrize("mode", MODES)
@torch.inference_mode()
def test_one_pass_complete_arm_symmetry_and_future_blinding(mode, tiny, survival):  # noqa: F811
    net = _net(tiny, mode).eval()
    data = time_inputs(survival, 240)
    with (
        patch.object(tiny, "condition", wraps=tiny.condition) as condition,
        patch(
            "oci.tabular_pfn.model.rmst_conditional_working_time",
            side_effect=AssertionError,
        ),
    ):
        full = net(data).prediction
        assert (
            condition.call_count == 1
            and condition.call_args.kwargs["outcome_type"] == "rmst"
        )
    swapped = net(replace(data, treatment=1.0 - data.treatment)).prediction
    torch.testing.assert_close(swapped, full.flip(1), rtol=0, atol=0)
    for h in (30, 180, 365):
        limited = net(limit_context(data, h)).prediction
        k = ENDS.index(h) + 1
        torch.testing.assert_close(limited[..., :k], full[..., :k], rtol=0, atol=0)
    perm = np.random.default_rng(12).permutation(len(data.query))[:5]
    sub = net(
        replace(data, query=data.query[perm], query_missing=data.query_missing[perm])
    )
    torch.testing.assert_close(sub.prediction, full[perm], rtol=2e-5, atol=1e-4)


@torch.inference_mode()
def test_balanced_identical_prefix_and_arbitrary_curve_landmarks(tiny):  # noqa: F811
    c = CurveInputs(
        np.tile([[0.0], [1.0]], (8, 1)),
        np.repeat([0.0, 1.0], 8),
        np.r_[np.linspace(90, 130, 8), np.linspace(400, 580, 8)],
        np.ones(16),
        np.array([[0.0], [1.0]]),
    )
    net = _net(tiny, CURVE_MODES[0]).eval()
    days = [4.0, 103.5, 180.0, 365.0, 1825.0]
    v = net.predict_curve(c, days)
    u = net.predict_curve(replace(c, treatment=1 - c.treatment), days)
    torch.testing.assert_close(u.days_gained, -v.days_gained)
    torch.testing.assert_close(u.survival_difference, -v.survival_difference)
    assert (v.at_risk[:, -1] == 0).all()
    with pytest.raises(ValueError, match="do not identify"):
        _net(tiny, MODES[1]).predict_curve(c)


def test_same_initialization_and_backbone_budget(tiny, survival):  # noqa: F811
    ids = set()
    auxiliaries = []
    for mode in MODES:
        net = _net(tiny, mode).train()
        ids.add(head_digest(net.head))
        _, stats = accumulate(net, survival)
        norm = torch.stack(
            [p.grad.norm() for p in tiny.parameters() if p.grad is not None]
        ).norm()
        assert float(norm) * BATCH == pytest.approx(4.0, abs=1e-5)
        assert stats["nll_grad_fraction"] == pytest.approx(
            0.2 if mode == MODES[-1] else 0.0
        )
        assert stats["supervised_horizons"] == (
            1 if mode == MODES[0] else stats["supported_horizons"]
        )
        aux = [stats[k] for k in ("aux_propensity", "aux_role", "aux_ard")]
        assert min(aux) > 0
        auxiliaries.append(aux)
        assert torch.isfinite(net.head.sequence.weight_ih_l0.grad).all()
        assert net.head.similarity[1].weight.grad.abs().sum() > 0
        for name in ("rmst_token_proj", "rmst_cal_proj", "survival_token_proj"):
            assert getattr(tiny, name).weight.grad.abs().sum() > 0
    assert len(ids) == 1 and all(v == auxiliaries[0] for v in auxiliaries)


@pytest.mark.parametrize("mode", MODES)
def test_unsupported_future_targets_do_not_contribute(mode, tiny, survival):  # noqa: F811
    net = _net(tiny, mode).train()
    n = 240
    ep = dict(survival, days=survival["days"].copy(), event=survival["event"].copy())
    # Only one arm continues beyond 180 even though the nominal cutoff is longer.
    censored = (ep["t"][:n] == 1) & (ep["days"][:n] > 180)
    ep["days"][:n][censored] = 180
    ep["event"][:n][censored] = 0
    assert supported_indices(ep, n) == ([LANDMARK_IDX[0]], True)
    base = objectives(net, ep)
    altered = dict(
        ep, means=ep["means"].copy(), survival=np.full_like(ep["survival"], np.nan)
    )
    altered["means"][..., ENDS.index(180) + 1 :] = np.nan
    obs = objectives(net, altered)
    for a, b in zip(base[:3], obs[:3]):
        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)
    ep["days"][:n] = np.minimum(ep["days"][:n], 10)
    ep["means"] = np.full_like(ep["means"], np.nan)
    assert supported_indices(ep, n) == ([], False)
    value, metrics = accumulate(net, ep)
    assert value == metrics["nll"] == metrics["aux_ard"] == 0.0
    assert metrics["survival_grad"] == pytest.approx(4.0)


def test_schedule_and_weight_decay(tiny):  # noqa: F811
    settings = {"warmup_steps": 5, "lr": 0.01, "steps": 125}
    lr1, h1 = rates(settings, 25, 1, 0.002, 100)
    lr2, h2 = rates(settings, 25, 10, 0.002, 100)
    lr3, h3 = rates(settings, 25, 100, 0.002, 100)
    assert lr1 > lr2 > lr3 == pytest.approx(0.0005)
    assert (
        h1 == pytest.approx(0.0002)
        and h2 == pytest.approx(0.002)
        and h3 == pytest.approx(h1)
    )
    head = _net(tiny, MODES[0]).head
    wd = {
        id(p): g["weight_decay"] for g in head_groups(head, 0.02) for p in g["params"]
    }
    for name, param in head.named_parameters():
        assert wd[id(param)] == (0.02 if param.ndim > 1 else 0.0), name


def test_timing_control_has_identical_early_inputs_at_every_cutoff():
    data = [c for c in cases("timing", 0) if c.meta["pattern"] == "equal_year_one"]
    assert [c.meta["cutoff"] for c in data] == [180, 365, 730, 1825]
    for c in data:
        limited = limit_context(c.data, 180)
        for key in ("x", "query", "treatment", "days", "event"):
            np.testing.assert_array_equal(
                getattr(limited, key), getattr(data[0].data, key)
            )


def test_timing_replay_keeps_each_profiles_day_180_prediction_fixed(tiny):  # noqa: F811
    from scripts.check_survival_timing import check

    predictions, truth = check(_net(tiny, "curve_rmst_only").eval(), n=2)
    assert predictions.shape == (2, 4, 2)
    np.testing.assert_allclose(truth, -10.184, atol=.002)
    np.testing.assert_array_equal(predictions, np.repeat(predictions[:, :1], 4, axis=1))


def test_randomization_only_changes_assignment_and_observations():
    from scripts.survival_curve_challenges import library_cases

    for observational, trial in zip(
        library_cases(4), library_cases(4, randomized=True), strict=True
    ):
        assert not observational.meta["randomized"] and trial.meta["randomized"]
        np.testing.assert_array_equal(observational.data.x, trial.data.x)
        np.testing.assert_array_equal(observational.data.query, trial.data.query)
        assert not np.array_equal(observational.data.treatment, trial.data.treatment)
        np.testing.assert_array_equal(observational.means, trial.means)
        np.testing.assert_array_equal(observational.survival, trial.survival)


def test_full_panel_source_slots_remain_disjoint():
    from scripts.evaluate_joint_survival import MONITORS

    indices = [i for group in MONITORS.values() for i in group]
    assert len(indices) == len(set(indices))
    assert min(indices) == 0 and max(indices) < 512 and len(MONITORS["large"]) == 48
    assert not set(indices).intersection(
        [*range(64, 112), *range(128, 253), *range(400, 450)]
    )


def test_legacy_masked_head_preserves_early_inputs_and_suppresses_future_labels(
    tiny, survival
):  # noqa: F811
    from oci.tabular_pfn.survival_curve import (
        CurveHead,
        encode_study,
        curve_values,
        curve_losses,
    )

    data = time_inputs(survival, 240)
    tiny.eval()
    x = encode_study(tiny, data)
    capped = encode_study(tiny, limit_context(data, 180))
    np.testing.assert_allclose(x[..., :6, :], capped[..., :6, :], atol=1.0e-6)
    net = CurveHead(width=16)
    pred = net(torch.from_numpy(x))
    truncated = net(torch.from_numpy(capped))
    torch.testing.assert_close(pred[..., :6], truncated[..., :6])
    s, m = curve_values(torch.ones_like(pred))
    support = (torch.tensor(ENDS) <= 180).expand(len(m), -1)
    batch = [torch.as_tensor(survival[k][240:]) for k in ("t", "days", "event")]
    base = curve_losses(pred, *batch, s, m, support=support)
    s[..., 6:] = m[..., 6:] = float("nan")
    after = curve_losses(pred, *batch, s, m, support=support)
    torch.testing.assert_close(after, base)
    sum(after.values()).backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())


def test_external_local_counts_use_current_support():
    from oci.tabular_pfn.survival_curve import _summaries, _arm_features

    w = np.array([[1.0, 0.0, 0.0, 0.0]])
    days = np.array([[1.0, 0.0], [30.0, 10.0], [30.0, 30.0], [30.0, 30.0]])
    deaths = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    terms = (days, deaths, np.zeros_like(days), np.array([30.0, 30.0]))
    a = _summaries(w, *terms)
    np.testing.assert_allclose(_summaries(w * 0.001, *terms), a)
    assert a[0, 0, 3] * 4 == pytest.approx(np.log(2.0))
    assert a[0, 1, 0] == a[0, 1, 3] == 0.0
    x = np.arange(4.0).reshape(-1, 1)
    q = np.array([[1.0]])
    score = _arm_features(x, q, *terms)
    x[0] = 100.0
    # A patient who already failed cannot alter either local ridge coefficient.
    np.testing.assert_allclose(
        score[:, 1, [14, 16]], _arm_features(x, q, *terms)[:, 1, [14, 16]]
    )


def test_loader_rejects_direct_or_mismatched_implementation(tmp_path, tiny):  # noqa: F811
    from scripts.predict_survival_curves import load_curve_model
    from scripts.train_joint_survival import SCHEMA

    ck = tmp_path / "experiment.pt"
    cfg = {"schema": SCHEMA, "ends": list(ENDS), "files": {}}
    torch.save({"config": cfg, "mode": MODES[0]}, ck)
    with pytest.raises(ValueError, match="Direct"):
        load_curve_model(ck, "cpu")
    torch.save({"config": cfg, "mode": MODES[-1]}, ck)
    with pytest.raises(ValueError, match="Incompatible prediction code"):
        load_curve_model(ck, "cpu")
