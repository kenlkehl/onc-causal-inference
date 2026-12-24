"""Fit/predict agreement of V3.5 Breslow hazard features on artificial rows."""

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as v3


@pytest.mark.parametrize("time_basis", [False, True])
@pytest.mark.parametrize("censor", [False, True])
def test_breslow_preserves_training_clip(time_basis, censor):
    # A single rare indicator is about 20 training SDs from its mean.
    model = v3._ExactTimeRMSTArmModel
    z = np.zeros((400, 1))
    z[0] = -1.0 if censor else 1.0
    t = np.where(np.arange(400) < 100, 0.25, 1.0)
    event = np.zeros(400, dtype=int) if censor else (t < 1).astype(int)
    grid = np.array([0.25])
    risk = model._event_counts_and_risk_compact(t, event, grid, is_censor=censor, include_zero=True)
    phi = v3._smooth_time_basis_v33(grid) if time_basis else None
    lam, old = model._fit_breslow_beta_compact(z, *risk, phi, 3.0)
    lam_new, fit = model._fit_breslow_beta_compact(z, *risk, phi, 3.0, preserve_clipping=True)
    assert isinstance(old, np.ndarray)
    assert isinstance(fit, v3._ClippedBreslowCoefficients)
    np.testing.assert_array_equal(lam, lam_new)

    # Independent reconstruction in raw feature coordinates. Add both
    # extrapolation directions, with no change to the training transformation.
    x = np.vstack([z, [[1e6], [-1e6]]])
    bounds = z.mean() + np.array([-8.0, 8.0]) * z.std()
    x_fit = np.clip(x, *bounds)
    matrix = np.column_stack([np.ones(len(x)), x_fit])
    basis = np.column_stack([np.ones(1), phi]) if time_basis else np.ones((1, 1))
    eta = np.clip(matrix @ old @ basis.T, -8.0, 8.0)
    expected = np.clip(1.0 - np.exp(-lam * np.exp(eta)), 0.0, 1.0 - 1e-6)
    actual = model._pred_breslow_h(x, grid, lam_new, fit, time_basis)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(-np.log1p(-actual[:400]).sum(), 100.0, rtol=1e-12)
    legacy = model._pred_breslow_h(x, grid, lam, old, time_basis)
    assert abs(legacy[0, 0] - actual[0, 0]) > 0.3
    np.testing.assert_allclose(actual[1:400], legacy[1:400], atol=1e-14)
    np.testing.assert_allclose(model._pred_breslow_h(x[:1], grid, lam_new, fit, time_basis), actual[:1])
    checkpoints = model._eval_breslow_at_checkpoints_chunked(
        x, grid, lam_new, fit, time_basis, grid, max_chunk_elems=20,
    )
    rowwise = model._eval_breslow_at_row_times(
        x, grid, lam_new, fit, time_basis, np.full(len(x), grid[0]), max_chunk_elems=20,
    )
    np.testing.assert_allclose(checkpoints, 1.0 - expected)
    np.testing.assert_allclose(rowwise, checkpoints[:, 0])


def test_breslow_constant_fallback():
    model = v3._ExactTimeRMSTArmModel
    z = np.ones((6, 2))
    t = np.r_[0.5, np.ones(5)]
    grid = np.array([0.5])
    risk = model._event_counts_and_risk_compact(t, (t < 1).astype(int), grid, is_censor=False)
    for clip in (True, False):
        lam, fit = model._fit_breslow_beta_compact(z, *risk, None, 3.0, preserve_clipping=clip)
        np.testing.assert_allclose(model._pred_breslow_h(z, grid, lam, fit, False), 1.0 / 6.0)


@pytest.mark.parametrize("enhanced", [False, True])
def test_cox_paths_use_matching_splits_and_preserve_reversal(monkeypatch, enhanced):
    i = np.arange(192)
    a = i % 2
    x = np.column_stack([i == 0, np.sin(0.3 * i), np.cos(0.271 * i)])
    bf = v3._BlockBundle({"manual": x}, {"manual": ["x", "y", "z"]}, ("manual",))
    event = (i // 2 % 3 == 0).astype(int)
    t = np.select([event == 1, i // 2 % 3 == 1], [0.25, 0.5], default=1.0)

    # Exercise every Cox branch independently of fitted mixture weights.
    cls = v3._ExactTimeRMSTArmModel
    monkeypatch.setattr(cls, "_fit_lgb_discrete_hazard", staticmethod(lambda *args, **kw: None))
    monkeypatch.setattr(
        v3, "_solve_simplex_mixture_nll", lambda L, **kw: np.full(L.shape[1], 1 / L.shape[1]),
    )
    original = cls._fit_breslow_beta_compact
    records = set()

    def trace(z, *args, **kw):
        lam, coef = original(z, *args, **kw)
        assert isinstance(coef, v3._ClippedBreslowCoefficients if enhanced else np.ndarray)
        if enhanced:
            np.testing.assert_allclose(coef.center, z.mean(axis=0, keepdims=True))
            np.testing.assert_allclose(coef.scale, np.maximum((z - coef.center).std(axis=0, keepdims=True), 1e-8))
        records.add(len(z))
        return lam, coef

    monkeypatch.setattr(cls, "_fit_breslow_beta_compact", staticmethod(trace))

    def predict(assignment):
        fits = v3._fit_rmst_arm_pair_v34(
            bf, assignment, t, event, None, max_times=256, seed=0, v35_enhanced=enhanced,
        )
        result = []
        for fit in fits:
            for bundle in (fit.ev_bundle, fit.ce_bundle):
                assert all(bundle[key] is not None for key in ("c_ph", "c_nph", "c_inter"))
            assert fit.ce_bundle["pooled_model"].has_cox
            mu, y, _ = fit.predict_mu_and_pseudo(bf, t, event)
            assert np.isfinite(mu).all() and np.isfinite(y).all()
            result.append((mu, y))
        return result

    forward = predict(a)
    assert records == {48, 96, 192}
    if enhanced:
        np.testing.assert_allclose(forward, predict(1 - a)[::-1], atol=1e-12, rtol=0)
