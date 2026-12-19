"""Recover only the directions that repeat across independent trial panels."""

import pytest
import torch

from oci.learned_axes.parallel import canonical, corr, groups, paired_targets, separate


def test_views_keep_two_observations_of_one_task_together():
    z = torch.arange(8 * 2 * 6).reshape(8, 2, 6).double()
    left, right = separate(z)
    torch.testing.assert_close(left[:, :3], z[:, 0, :3])
    torch.testing.assert_close(left[:, 3:], z[:, 1, :3] * 0.5)
    torch.testing.assert_close(right[:, :3], z[:, 0, 3:])
    torch.testing.assert_close(right[:, 3:], z[:, 1, 3:] * 0.5)
    with pytest.raises(ValueError):
        separate(z[:, :, :5])


def test_canonical_metric_and_out_of_sample_recovery():
    torch.manual_seed(956)
    x = torch.randn(1300, 1, dtype=torch.float64)
    z = x @ torch.randn(1, 6, dtype=x.dtype) + 0.5 * torch.randn(1300, 6, dtype=x.dtype)
    y = x @ torch.randn(1, 10, dtype=x.dtype) + 0.5 * torch.randn(1300, 10, dtype=x.dtype)
    a, b = z[:800], y[:800]
    p = canonical(a, b, count=4, penalty=0.2)
    for view, mat in ((a, p.left), (b, p.right)):
        g = view.T @ view / len(view) + 0.2 * torch.eye(view.size(1), dtype=x.dtype)
        torch.testing.assert_close(mat.T @ g @ mat, torch.eye(4, dtype=x.dtype))
    torch.testing.assert_close((a @ p.left).T @ (b @ p.right) / len(a), torch.diag(p.strength))
    torch.testing.assert_close(p.apply(a, b).square().mean(0), torch.ones(4, dtype=x.dtype))
    held = p.apply(z[800:], y[800:])
    assert corr(held[:, :1], x[800:]).abs().item() > 0.95
    with pytest.raises(ValueError):
        canonical(a, b, count=7)
    with pytest.raises(ValueError):
        canonical(a, b, count=1, penalty=0.0)


def test_new_patient_responses_do_not_affect_training_scores():
    torch.manual_seed(431)
    z = torch.randn(98, 2, 24)
    i = torch.arange(len(z)) % 3
    fit = torch.arange(60)
    first, _, _, proj = paired_targets(z, i, fit, count=8)
    z[65:] *= 100
    second, _, _, new = paired_targets(z, i, fit, count=8)
    torch.testing.assert_close(first[:65], second[:65])
    torch.testing.assert_close(new.left, proj.left)
    torch.testing.assert_close(new.right, proj.right)
    with pytest.raises(ValueError):
        groups(z[:, 0], i, fit[:2])
