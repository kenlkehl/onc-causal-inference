import pytest
import torch

from oci.note_learning.similarity import Statistics, centered
from oci.note_learning.utility import (
    WIDTH,
    Utility,
    loadings,
    outcome_moments,
    structural_profile,
)


def test_signal_targets_equal_explicit_projected_kernel_alignment():
    torch.manual_seed(285)
    n = 17
    x = torch.randn(n, 5, 3, dtype=torch.double)
    w = torch.randn(n, 48, dtype=torch.double)
    h = torch.randn(n, 4, dtype=torch.double)
    h[:, 2] = h[:, 1]
    h = h - h.mean(0)
    u = h / (h.square().mean(0) + 1.0e-4).sqrt()
    z = x.reshape(n, -1)
    residual = z - u @ torch.linalg.solve(
        u.T @ u + torch.eye(4, dtype=torch.double) * 0.08 * n, u.T @ z
    )
    for shared, features in [(None, x), (h, residual.reshape(n, -1, 3))]:
        got = outcome_moments(x, w, shared, chunk=2)
        for t, block in enumerate(w.chunk(2, dim=1)):
            g = centered(block @ block.T) / block.shape[1]
            for j in range(x.shape[1]):
                part = features[:, j, :]
                check = part.T @ g @ part / (n * (n - 3))
                torch.testing.assert_close(got[j, t], check)
        torch.testing.assert_close(got, outcome_moments(x, w + 100.0, shared))
    with pytest.raises(ValueError):
        outcome_moments(x, w[:-1], h)


def test_profiles_use_no_tokens_or_labels_and_follow_permutations():
    torch.manual_seed(5191)
    raw = torch.rand(34, 95, 2)
    raw[raw[:, :, 0] < 0.5] = 0.0
    raw[:, 1] = raw[:, 2]
    raw[:, 4] = 0.0
    ids = torch.arange(95)[:, None]
    stats = Statistics.fit(raw, ids, torch.rand(95, 2))
    z = stats.apply(raw)
    prof = structural_profile(z, stats, chunk=13)
    assert prof.shape == (95, WIDTH) and torch.isfinite(prof).all()
    cols = torch.randperm(95)
    assert torch.isfinite(prof).all()
    from dataclasses import replace

    permuted = replace(stats, profile=stats.profile[cols], active=stats.active[cols])
    actual = structural_profile(z[torch.randperm(34)][:, cols], permuted, chunk=9)
    torch.testing.assert_close(actual, prof[cols])
    model = Utility().eval()
    table = model(prof)
    torch.testing.assert_close(table, table.transpose(2, 3))
    assert table.shape == (95, 2, 3, 3)
    with pytest.raises(ValueError):
        structural_profile(z[:2], stats)


def test_certified_best_unit_direction_and_relative_strength():
    m = torch.zeros(5, 2, 3, 3)
    active = torch.tensor([True, True, False, True, True])
    m[0, 0, 0, 0] = 0.2
    m[1, 0, 1, 1] = 0.4
    m[1, 1, 2, 2] = 0.3
    m[2, 0, 1, 1] = 0.9
    m[3, 0] = -torch.eye(3)
    m[4, 0, :2, :2] = 0.5
    w = loadings(m, active, effect=2.0)
    torch.testing.assert_close(w.square().sum(1), torch.tensor([0.2, 0.6, 0, 0, 1.0]) / 1.8)
    assert w[1, 2].abs() > 0.5
    torch.testing.assert_close(w[4, 0], w[4, 1])
    with pytest.raises(ValueError):
        loadings(m * 0, active)


def test_all_pair_deletions_match_recomputed_two_response_fit():
    from itertools import combinations

    from oci.note_learning.utility import pair_moments

    torch.manual_seed(598)
    n = 15
    x = torch.randn(n, 8, 3, dtype=torch.double)
    h = torch.randn(n, 6, dtype=torch.double)
    h[:, 3] = h[:, 5]
    h[:, 2] = 2.0
    w = torch.randn(n, 22, dtype=torch.double)
    got = pair_moments(x, w, h, chunk=2)
    xi = torch.cat([x.reshape(n, -1), w], dim=1)
    z = h - h.mean(0)
    z = z / (z.square().mean(0) + 1.0e-4).sqrt()
    expect = torch.zeros_like(got)
    for i, j in combinations(range(n), 2):
        indices = torch.tensor([i, j])
        take = torch.ones(n, dtype=torch.bool)
        take[indices] = False
        yt = xi[take]
        ytmean = yt.mean(0)
        m = z[take].mean(0)
        train = z[take] - m
        coef = torch.linalg.solve(
            train.T @ train + torch.eye(6, dtype=torch.double) * 0.08 * n, train.T @ (yt - ytmean)
        )
        held = xi[indices] - (ytmean + (z[indices] - m) @ coef)
        x0, x1 = held[:, :24].reshape(2, 8, 3)
        responses = held[:, 24:].reshape(2, 2, -1)
        for t in range(2):
            prod = (responses[0, t] * responses[1, t]).mean()
            expect[:, t] += prod * (
                x0[:, :, None] * x1[:, None, :] + x1[:, :, None] * x0[:, None, :]
            )
    torch.testing.assert_close(got, expect / (n * (n - 1)), rtol=1.0e-8, atol=1.0e-10)
    torch.testing.assert_close(pair_moments(x + 2.0, w - 1.0, h), got)
    order = torch.randperm(n)
    torch.testing.assert_close(pair_moments(x[order], w[order], h[order]), got)
