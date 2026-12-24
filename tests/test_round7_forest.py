"""Check the actual signed forest fits at V3.5's default tree budget."""

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as u


@pytest.mark.parametrize("refit", [False, True])
def test_signed_forests_at_default_budget_run_and_reverse(refit, monkeypatch):
    n = 216
    rng = np.random.default_rng(7719)
    x = rng.normal(size=(n + 47, 5))
    a = rng.integers(0, 2, n).astype(float)
    w = a - 0.5
    y = w * (2.0 * np.sign(x[:n, 0]) + 0.2 * x[:n, 1]) + rng.normal(scale=0.1, size=n)
    nt = 25 if not refit else 50

    def bundle(data):
        return u._BlockBundle(
            {"manual": data},
            {"manual": [f"x{j}" for j in range(data.shape[1])]},
            ("manual",),
        )

    tr, va, q = map(bundle, (x[:n], x[n : n + 29], x[n + 29 :]))
    genuine = u.CausalForest
    settings = []

    def capture(**kw):
        settings.append((kw["n_estimators"], kw["honest"], kw["inference"]))
        return genuine(**kw)

    monkeypatch.setattr(u, "CausalForest", capture)

    def run(swapped):
        fallbacks = []
        sign = -1 if swapped else 1
        out = u._fit_cate_experts_set(
            tr,
            va,
            q,
            1.0 - a if swapped else a,
            y,
            np.full(n, 0.5),
            np.full(29, 0.5),
            np.full(18, 0.5),
            np.zeros(n),
            np.zeros(n),
            np.zeros(29),
            np.zeros(29),
            np.zeros(18),
            np.zeros(18),
            sign * w,
            y,
            np.ones(n),
            sign * 4 * w * y,
            None,
            outcome_type="continuous",
            mode="full",
            is_refit=refit,
            cf_trees=u.UnifiedCausalPipelineV35().cf_trees,
            seed=11,
            fallbacks=fallbacks,
            stage_label="toy",
            v33_deep=True,
            v35_enhanced=True,
        )
        assert not [f for f in fallbacks if f.get("candidate") == "causal_forest"]
        return out["causal_forest"]

    left = run(False)
    right = run(True)
    assert settings == [(nt, True, False)] * 4
    for expected, b, c in zip((29, 18), left, right, strict=True):
        assert b.shape == (expected,)
        assert np.isfinite(b).all() and b.std() > 0.0
        np.testing.assert_allclose(b, -c, atol=1e-12)
