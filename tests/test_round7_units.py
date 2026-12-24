"""Guard against continuous outcome units changing reported evidence in V3.5."""

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import FactualStudy


def _interval(mult=1.0, offset=0.0, *, ot="continuous", flat=False, relative=True):
    a = np.tile([0.0, 1.0, 0.0, 1.0], 25)
    y0 = np.zeros(100) if flat else np.tile([-1.0, -1.0, 1.0, 1.0], 25)
    y = y0 + 0.5 * a if ot == "continuous" else 0.5 * y0 + 0.5
    base = np.full(100, offset)
    return u._honest_tmle_ate_and_ci(
        a,
        mult * y + offset,
        np.full(100, 0.5),
        base,
        base + mult * 0.5,
        np.arange(100) // 20,
        outcome_type=ot,
        eta_clip=0.01,
        alpha0_oof=np.full(100, 2.0),
        alpha1_oof=np.full(100, 2.0),
        relative_continuous=relative,
        use_newcombe_wilson_floor=True,
        use_rmst_boundary_floor=True,
    )


@pytest.mark.parametrize("scale", [1e-6, 2.0**-46, 1024.0, -4.0])
def test_influence_and_critical_value_are_invariant_to_units(scale):
    original = _interval()
    new = _interval(scale, 7.0 * scale)
    assert original["ate_se_raw"] == pytest.approx(2.0 / np.sqrt(99))
    assert original["nu_eff"] == pytest.approx(98.0)
    assert new["nu_eff"] == pytest.approx(98.0)
    assert not new["zero_influence_warning"]
    assert new["ate"] / scale == pytest.approx(original["ate"])
    for k in ("ate_se_raw", "se_eif_raw", "se_fold_raw"):
        assert new[k] / abs(scale) == pytest.approx(original[k])
    ci = sorted([new["ci_low"] / scale, new["ci_high"] / scale])
    np.testing.assert_allclose(
        ci, [original["ci_low"], original["ci_high"]], atol=1e-12
    )


def test_degenerate_influence_has_no_empirical_spread_and_is_flagged():
    d = _interval(flat=True)
    assert d["zero_influence_warning"] and d["sparse_outcome_warning"]
    assert d["ate_se_raw"] == 0
    assert d["ci_low"] == d["ci_high"] == 0.5


@pytest.mark.parametrize("ot", ["binary", "rmst"])
def test_bounded_boundary_corrections_do_not_change(ot):
    old = _interval(ot=ot, relative=False)
    new = _interval(ot=ot, relative=True)
    for k in old:
        np.testing.assert_equal(old[k], new[k])


@pytest.mark.parametrize("mult", [1.0, 2.0**-22, 2.0**-34, -16.0])
@pytest.mark.parametrize("perfect", [True, False])
@pytest.mark.parametrize("swap", [True, False])
def test_small_units_neither_hide_arm_harm_nor_disqualify_real_variation(
    mult, perfect, swap
):
    x = np.tile([-1.0, 1.0, -1.0, 1.0], 100)
    a = np.tile([0.0, 0.0, 1.0, 1.0], 100)
    z = np.zeros(400)
    offset = 2 * mult
    if perfect:
        y = x * (a - 0.5)
        pair = (-0.5 * x, 0.5 * x)
    else:
        y = x * (0.1 + 0.9 * a)
        pair = (-0.1 * x, 0.6 * x)
    flat = (z, z + offset)
    varied = (mult * pair[0], mult * pair[1] + offset)
    rule = {0.0: flat[::-1] if swap else flat, 1.0: varied[::-1] if swap else varied}
    alpha, d = u._select_deployed_rule_oof(
        (0.0, 1.0),
        rule,
        1 - a if swap else a,
        mult * y + offset * a,
        outcome_type="continuous",
        z_margin=1.67,
        require_candidate_accepted=True,
        e_oof=z + 0.5,
        require_orthogonal_rloss=True,
        unweighted_orth_rloss=True,
        orth_rloss_z_ratio=0.5,
        arms_ok_z=1.0,
        oof_folds=np.arange(400) // 80,
        relative_continuous=True,
    )
    score = d["alpha_scores"]["1.0"]
    assert alpha == float(perfect)
    assert bool(score["arms_ok"]) == perfect
    np.testing.assert_allclose(
        score["mean_diff"] / (mult**2), -0.25 if perfect else -0.405
    )


def test_end_to_end_gate_and_interval_hold_under_small_units():
    n, nq = 200, 22
    rng = np.random.default_rng(12345)
    x = rng.normal(size=(n + nq, 5))
    a = rng.binomial(1, 0.5, n)
    y = (
        rng.normal(scale=0.25, size=n)
        + (a - 0.5) * (1.75 * x[:n, 1] + 0.5)
        + 0.8 * x[:n, 0]
    )

    def fit(scale):
        study = FactualStudy(
            "units", "continuous", "tabular_only", a, scale * y, nq, x[:n], x[n:]
        )
        return u.UnifiedCausalPipelineV35(
            n_fold_jobs=1,
            n_folds=3,
            use_neural_numeric=False,
            use_neural_text=False,
        ).fit_predict(study, seed=0)

    ref = fit(1.0)
    assert ref.extra["selected_alpha"] > 0 and not ref.extra["zero_influence_warning"]
    for scale in (2.0**-34, 2.0**-64):
        p = fit(scale)
        assert ref.extra["selected_alpha"] == p.extra["selected_alpha"]
        for key in ("ate", "ate_se", "ate_ci_low", "ate_ci_high", "cate", "mu0", "mu1"):
            np.testing.assert_allclose(
                getattr(p, key) / scale, getattr(ref, key), atol=1e-9
            )
        assert p.extra["nu_eff"] == pytest.approx(ref.extra["nu_eff"])


def test_reflected_projection_retains_valid_small_contrasts():
    scale = 2.0**-64
    x = scale * np.linspace(-1.0, 1.0, 20)
    z = np.zeros_like(x)
    m0, m1, d = u.project_midpoint_preserving_arms(
        -x, x, -x[:2], x[:2], 0.0, 0.0, is_bounded=False, relative_continuous=True
    )
    np.testing.assert_allclose(d / scale, 2 * x[:2] / scale, atol=1.0e-12)
    np.testing.assert_allclose((m0 + m1) / scale, z[:2], atol=1.0e-12)
    flat = u.project_midpoint_preserving_arms(
        z, z, -x[:2], x[:2], 0.0, 0.0, is_bounded=False, relative_continuous=True
    )[2]
    np.testing.assert_array_equal(flat, z[:2])
