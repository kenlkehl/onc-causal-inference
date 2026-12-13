"""Ridge numerics for large, collinear solver designs."""

import pytest
import torch

from oci.longitudinal.model import _predict_ridge
from oci.tabular_pfn.model import _fit_ard_loo_cv_ridge


@pytest.mark.parametrize("mode", ["exact", "clamp_legacy"])
def test_ridge_rebuilds_collapsed_gram_in_double_and_preserves_gradients(mode):
    # The two identical columns have squared norm 2**20, where a 0.05
    # penalty rounds away in fp32. This produces an actual singular system.
    x = torch.tensor([128., -128.]).repeat(32)
    a = torch.stack((torch.ones_like(x), x, x, torch.arange(64.) / 64), dim=1).requires_grad_()
    y = torch.linspace(-1, 1, 64).requires_grad_()
    lam = torch.tensor([0.05, 2., 5.], requires_grad=True)
    assert (a.T @ a)[1, 1] + lam[0] == (a.T @ a)[1, 1]
    with pytest.raises(torch.linalg.LinAlgError):
        torch.linalg.cholesky(a.T @ a + torch.diag(torch.tensor([1e-4, 0.05, 0.05, 0.05])))

    fit, loo = _fit_ard_loo_cv_ridge(a, y, lam, 4., loo_mode=mode)
    ref, ref_loo = _fit_ard_loo_cv_ridge(a.double(), y.double(), lam.double(), 4., loo_mode=mode)
    for value, expected in [(fit.weights, ref.weights), (fit.chol, ref.chol),
                            (fit.alpha, ref.alpha), (loo, ref_loo)]:
        torch.testing.assert_close(value, expected.float())
    pred, leverage = _predict_ridge(fit, a[:8])
    (loo.square().mean() + pred.square().mean() + leverage.mean()).backward()
    for tensor in (a, y, lam):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()


def test_ridge_does_not_hide_invalid_designs():
    a = torch.eye(3)
    a[1, 1] = float("nan")
    with pytest.raises(torch.linalg.LinAlgError):
        _fit_ard_loo_cv_ridge(a, torch.ones(3), torch.ones(2), 4.)
