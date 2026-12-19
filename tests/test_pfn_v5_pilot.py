"""Small deterministic checks of the isolated v5 pilot."""

import numpy as np
import pytest
import torch

from oci.longitudinal.model import ArmScale, _sinh_grid
from scripts.evaluate_pfn_v5_pilot import controls
from scripts.pfn_v5_pilot import PilotPFN, mean_matched_logits


class Dummy(PilotPFN):
    def __init__(self):
        torch.nn.Module.__init__(self)
        self.register_buffer("centers", _sinh_grid(129))
        self.cate_pair_gate_head = torch.nn.Linear(4, 1)
        torch.nn.init.constant_(self.cate_pair_gate_head.weight, 0.0)
        torch.nn.init.constant_(self.cate_pair_gate_head.bias, -12.0)


@pytest.mark.parametrize("kind", ["binary", "continuous", "rmst"])
def test_preserve_arm_mean_before_attention(kind):
    model = Dummy()
    rate = (
        torch.tensor([0.02, 0.86])
        if kind != "continuous"
        else torch.tensor([4.0, 21.0])
    )
    scale = ArmScale(
        rate,
        torch.ones(2),
        torch.ones(2),
        outcome_type=kind,
        grid_scale=torch.tensor(4.0) if kind == "continuous" else None,
        rmst_full_support=(kind == "rmst"),
    )
    delta = torch.tensor([[-0.5, 0.7], [0.2, -0.2], [3.0, -4.5], [4.25, -3.0]])
    width = torch.tensor(
        [[0.2, 1.0], [0.9, 1.5], [0.35, 0.4], [1.0, 1.0]], requires_grad=True
    )
    shift = torch.full_like(delta, 0.01, requires_grad=True)
    center = delta + shift
    expected = (
        -0.5 * ((model.centers - center[:, :, None]) / width[:, :, None]).square()
    )
    assert torch.equal(model._arm_histogram(delta, shift, width, scale), expected)
    model.variant = "mean"
    log = model._arm_histogram(delta, shift, width, scale)
    mean = model.risk_stats(log, scale)[0]
    torch.testing.assert_close(
        scale.to_grid_offsets(mean), center, rtol=1e-4, atol=1e-4
    )
    mean.sum().backward()
    assert torch.isfinite(shift.grad).all() and (shift.grad > 0).all()
    assert width.grad.abs().max() < 1.0e-4


def test_tilt_derivative_and_boundary_saturation():
    grid = torch.linspace(-6.0, 6.0, 129, dtype=torch.float64)
    values = grid.sigmoid()
    target = torch.tensor([0.16, 0.82], dtype=grid.dtype, requires_grad=True)
    logits = (-0.5 * grid.square()).expand(2, -1)

    def statistic(t):
        return (
            mean_matched_logits(logits, grid, values, t).softmax(-1) * grid.square()
        ).sum()

    g = torch.autograd.grad(statistic(target), target)[0]
    eps = 0.001
    fd = torch.stack(
        [
            (statistic(target + d) - statistic(target - d)) / (2 * eps)
            for d in torch.eye(2, dtype=grid.dtype) * eps
        ]
    )
    torch.testing.assert_close(g, fd, atol=0.01, rtol=0.01)
    outside = mean_matched_logits(logits, grid, values, target.new_tensor([-1.0, 2.0]))
    torch.testing.assert_close(
        (outside.softmax(-1) * values).sum(-1),
        values[[0, -1]] + target.new_tensor([1.0e-4, -1.0e-4]),
        atol=2.0e-5,
        rtol=0.0,
    )


def test_evidence_gate_responds_to_signed_scores_and_width():
    model = Dummy()
    x = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]]
    )
    torch.testing.assert_close(model._pair_multiplier(x, 3), torch.full((3,), 0.001))
    model.variant = "gate"
    narrow = model._pair_multiplier(x, 3)
    wide = model._pair_multiplier(x, 500)
    assert wide[0] < 0.002 and wide[1] < 0.02 and narrow[1] > 0.99
    assert wide[1] == wide[2] and narrow[1] == narrow[2]


def test_pilot_controls_are_paired():
    c = list(controls(712000, n=1024, width=12))
    assert len(c) == 18
    for endpoint in ["binary", "rmst", "continuous"]:
        group = [data for meta, data in c if meta["ot"] == endpoint]
        for x, t, y, event, base, effect, unit in group:
            np.testing.assert_array_equal(x, group[0][0])
            np.testing.assert_array_equal(base, group[0][4])
            assert (event is None) == (endpoint != "rmst")
        np.testing.assert_array_equal(group[0][1], group[2][1])
        np.testing.assert_array_equal(group[0][5], group[-2][5])
        assert not group[2][5].any()
