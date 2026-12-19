import numpy as np
import pytest
import torch

from oci.note_learning.similarity import Similarity, SimilarityConfig, Statistics
from oci.note_learning.transfer import change, penalties, predict_held, score
from scripts.estimator_lab.fit_similarity import Group
from scripts.estimator_lab.fit_transfer import episode


def test_differentiable_kernel_predictor_matches_separate_feature_ridges():
    torch.manual_seed(170)
    x = torch.randn(19, 8, dtype=torch.float64)
    x[:, 2] = x[:, 0]
    y = torch.randn(19, 6, dtype=torch.float64)
    q = torch.randn(7, 8, dtype=torch.float64)
    raw = torch.tensor([-1.0, 1.0], dtype=torch.float64)
    actual = predict_held(x, y, q, raw)
    a = x - x.mean(0)
    b = q - x.mean(0)
    energy = a.square().sum() / len(a)
    expected = []
    for block, ridge in zip((y - y.mean(0)).chunk(2, 1), penalties(raw), strict=True):
        beta = torch.linalg.solve(
            a.T @ a + ridge * torch.eye(8, dtype=x.dtype) * energy, a.T @ block
        )
        expected.append(b @ beta)
    torch.testing.assert_close(actual, torch.cat(expected, 1), atol=1.0e-8, rtol=1.0e-8)
    shifted = predict_held(3 * x + 4, y + 1, 3 * q + 4, raw)
    torch.testing.assert_close(shifted, actual)
    assert predict_held(x * 0, y, q, raw).abs().max() == 0
    with pytest.raises(ValueError):
        predict_held(x, y, q, raw[:1])


def test_gradient_flows_through_context_and_held_covariates():
    torch.manual_seed(905)
    x = torch.randn(9, 4, dtype=torch.float64, requires_grad=True)
    task = torch.randn(9, 6, dtype=torch.float64)
    raw = torch.tensor([1.0, 3.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x, r: score(x, task, r, 3), (x, raw))
    score(x, task, raw, 3).sum().backward()
    for p in (x.grad[:6], x.grad[6:], raw.grad):
        assert torch.isfinite(p).all() and p.abs().sum() > 0
    assert change(torch.ones_like(task), task).abs().max() == 0
    with pytest.raises(ValueError):
        score(x, task, raw, 0)


def test_neural_measurements_update_from_the_task_loss():
    torch.manual_seed(19)
    words = torch.rand(16, 21, 2)
    words[torch.rand(16, 21) < 0.7] = 0
    parts = torch.randint(2, 9, (21, 2))
    stats = Statistics.fit(words, parts)
    group = Group(stats.apply(words), stats.profile, parts, stats.active, torch.randn(16, 12))
    model = Similarity(SimilarityConfig(10, identity=True))
    values = episode(group, model, torch.ones(2), torch.arange(16), 5)
    values.sum().backward()
    for p in (model.block[0].weight, model.tokens.weight):
        assert np.isfinite(p.grad.detach().numpy()).all() and p.grad.norm() > 0


def test_leave_out_predictions_agree_with_brute_force_and_ignore_own_response():
    from oci.note_learning.transfer import leave_out, leave_score

    torch.manual_seed(514)
    x = torch.randn(13, 6, dtype=torch.double)
    x[:, 1] = x[:, 4]
    y = torch.randn(13, 12, dtype=torch.double)
    raw = torch.tensor([0.4, 3.1], dtype=torch.double)
    got = leave_out(x, y, raw)
    energy = (x - x.mean(0)).square().sum() / len(x)
    for i in range(len(x)):
        keep = torch.arange(len(x)) != i
        a = x[keep] - x[keep].mean(0)
        b = x[i] - x[keep].mean(0)
        other = y[keep]
        want = []
        for values, penalty in zip(other.chunk(2, 1), penalties(raw), strict=True):
            w = torch.linalg.solve(
                a.T @ a + torch.eye(6, dtype=x.dtype) * penalty * energy,
                a.T @ (values - values.mean(0)),
            )
            want.append(values.mean(0) + b @ w)
        torch.testing.assert_close(got[i], torch.cat(want), rtol=1e-9, atol=1e-9)
        perturb = y.clone()
        perturb[i] += 10000.0
        torch.testing.assert_close(got[i], leave_out(x, perturb, raw)[i], rtol=0, atol=0)
    torch.testing.assert_close(leave_score(x * 0.0, y, raw), torch.zeros(2, dtype=torch.double))
    torch.testing.assert_close(leave_score(x + 5, y + 7, raw), leave_score(x, y, raw))
    with pytest.raises(ValueError):
        leave_out(x[:2], y[:2], raw)


def test_leave_out_gradient_is_valid():
    from oci.note_learning.transfer import leave_score

    x = torch.randn(6, 3, dtype=torch.double, requires_grad=True)
    y = torch.randn(6, 4, dtype=torch.double)
    raw = torch.tensor([-0.1, 2.7], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x, p: leave_score(x, y, p), (x, raw))
