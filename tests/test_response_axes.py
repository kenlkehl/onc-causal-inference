"""Small analytic experiments for recovering multi-task coordinates."""

import numpy as np
import pytest
import torch

from oci.representation_lab import response_axes as ax


def test_responses_split_by_study_and_unseen_people():
    a = np.array([[0, 1], [1, 0], [1, 1], [0, 1]], dtype=np.uint8)
    y = np.arange(8, dtype=float).reshape(4, -1)
    ref = np.array([1, 0, 0, 1], bool)
    labels = ax.responses(a, y, ref)
    np.testing.assert_array_equal(labels[:, ::2], y - y[ref].mean(0))
    np.testing.assert_array_equal(
        labels[:, 1::2], (y - y[ref].mean(0)) * (2 * a.astype(float) - 1)
    )
    a[2, 1] = 2
    with pytest.raises(ValueError):
        ax.responses(a, y, ref)
    site = np.tile([0, 1, 2], 17)
    ix = ax.halves(site, 67)
    assert np.array_equal(ix, ax.halves(site, 67))
    np.testing.assert_array_equal(np.bincount(site[ix]), [8, 8, 8])


def _data(seed=41092, n=901, d=6):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, dtype=torch.float64, generator=gen)
    y = torch.randn(n, 18, dtype=torch.float64, generator=gen)
    sites = np.arange(n) % 5
    return (
        x,
        y,
        sites,
        torch.linalg.qr(torch.randn(d, d, dtype=x.dtype, generator=gen)).Q,
    )


def test_second_moment_ignores_site_constants_and_first_order_nuisance():
    x, y, site, r = _data()
    idx = torch.as_tensor(site[:, None])
    a = ax.moments(x, y, site, block=173)
    b = ax.moments(x + idx, y + 2 * idx, site)
    torch.testing.assert_close(a.slope, b.slope)
    torch.testing.assert_close(a.second, b.second)
    c = ax.moments(x @ r, y, site, block=41)
    torch.testing.assert_close(c.slope, a.rotated(r).slope)
    torch.testing.assert_close(c.second, a.rotated(r).second)
    x = ax.remove_means(ax.clip_norm(ax.remove_means(x, site)), site)
    # Supply an exactly linear outcome in bounded, centered coordinates.
    x = x * 0.5
    result = ax.moments(x, x @ r + idx, site)
    assert result.second.abs().max() < 1.0e-11
    assert result.slope.abs().max() > 0.1


def test_gaussian_diagonal_scaling_and_orthogonal_invariance():
    x, y, site, r = _data()
    a = ax.moments(x, y, site)
    captured = ax.objective(a, a, r, level=0, pairs=1.0)
    expected = (a.slope.square().sum() + 0.5 * a.second.square().sum()) / y.shape[1]
    torch.testing.assert_close(captured, expected)
    one = torch.ones(1, 1, 1, dtype=torch.double) * 2.0**0.5
    diag = ax.Moments(torch.zeros(1, 1, dtype=one.dtype), one)
    r = torch.ones(1, 1, dtype=one.dtype)
    assert ax.objective(diag, diag, r, level=0.25, pairs=1.0).item() == pytest.approx(
        1 - 0.25**2
    )
    with pytest.raises(ValueError):
        ax.rotate(a, a, r)


def test_true_pair_without_main_effect_can_orient_hidden_axes():
    # Independent auxiliary tasks have pair-only signal on different coordinates.
    x, y, site, r = _data(n=14000, d=5)
    u, v = torch.triu_indices(5, 5, offset=1)
    y = x[:, u] * x[:, v]
    z = x @ r
    a, b = (ax.moments(z[s], y[s], site[s]) for s in (slice(7000), slice(7000, None)))
    initial = torch.eye(5, dtype=torch.float64)
    learned, trace = ax.diagonalize(a, b, initial, steps=55)
    assert len(trace) > 2 and min(np.diff(trace)) >= 0.0
    assert min((r @ learned).abs().max(0).values) > 0.96
    torch.testing.assert_close(learned.T @ learned, initial)
    # Empty the slopes. In this case a first-order objective gives no orientation.
    only = ax.Moments(torch.zeros_like(a.slope), a.second)
    fitted, _ = ax.rotate(only, only, initial, pairs=0.0)
    torch.testing.assert_close(fitted, initial)


def test_predictive_audit_holds_out_patients_and_trial_columns():
    x, y, site, _ = _data(n=2400)
    y[:, :2] = x[:, :2]
    y[:, 2] = x[:, 0] * x[:, 1]
    y[:, 3] = x[:, 2] * x[:, 3]
    tr, va = np.arange(1600), np.arange(1600, 2400)
    matrix, init = ax.subspace(x[tr].numpy(), y[tr, 4:], site[tr], 4)
    assert matrix.shape == (6, 4)
    np.testing.assert_allclose(init.T @ init, np.eye(4), atol=1.0e-10)
    report = ax.predictive_audit(x, y[:, :4], site, tr, va, level=0.12)
    assert report["joint_contrast"] > report["main_contrast"] + 0.3
    with pytest.raises(ValueError):
        ax.predictive_audit(x, y[:, :4], site, tr, va - 1)
    z = x.clone()
    z[0, 0] = np.nan
    with pytest.raises(ValueError):
        ax.moments(z, y, site)
