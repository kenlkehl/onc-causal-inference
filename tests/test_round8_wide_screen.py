"""Invented data checks for split-local manual screening."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit

from oci.swarm_pipeline import wide_screen
from oci.swarm_pipeline.wide_screen import WideScreen, select_columns


def _mixed(n=450, p=104, seed=91823):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, p))
    a = rng.binomial(1, expit(0.90 * x[:, 34] - 0.36 * x[:, 17]))
    t = 0.67 * x[:, 17] - 0.80 * x[:, 46]
    y = 1.6 * x[:, 34] - 1.0 * x[:, 11] + (a - 0.5) * t + rng.normal(size=n)
    return x, a, y


def test_mixed_modifiers_and_controls():
    x, a, y = _mixed()
    saved = [v.copy() for v in (x, a, y)]
    mask, reason = select_columns(x, a, y)
    assert mask.shape == (x.shape[1],) and mask.dtype == bool
    assert reason == "reduced"
    assert mask[[34, 11, 17, 46]].all() and mask.sum() < 20
    for before, after in zip(saved, (x, a, y), strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("width", [104, 419])
def test_orientation_assignment_and_permutations(width):
    x, a, y = _mixed(p=width)
    # A tied signal and a constant should survive canonicalization correctly.
    x[:, 3] = -2.0 * x[:, 34]
    x[:, 19] = 0.1
    keep, reason = select_columns(x, a, y)
    assert reason == "reduced" and keep[3] == keep[34] and not keep[19]
    rng = np.random.default_rng(752665)
    rows = rng.permutation(len(x))
    cols = rng.permutation(width)
    factors = rng.choice([-1, 1], width) * np.exp(rng.uniform(-19, 19, width))
    changed = (x + rng.normal(size=width)) * factors
    for assignment, response in ((1 - a, y), (a, 17 - 4 * y + 13 * a)):
        actual, why = select_columns(
            changed[rows][:, cols], assignment[rows], response[rows]
        )
        np.testing.assert_array_equal(actual, keep[cols])
        assert why == reason


def test_products_and_quadratic_terms_without_main_effects():
    rng = np.random.default_rng(52224)
    x = rng.normal(size=(812, 94))
    a = rng.binomial(1, expit(1.7 * np.sign(x[:, 17] * x[:, 61])))
    t = 1.25 * x[:, 30] * x[:, 81] + 0.75 * (x[:, 9] ** 2 - 1)
    y = (a - 0.5) * t + rng.normal(size=len(x))
    mask, reason = select_columns(x, a, y)
    assert reason == "reduced"
    assert mask[[17, 61, 30, 81, 9]].all()


def test_shared_suppressor_pair_under_a_null_effect():
    rng = np.random.default_rng(552033)
    x = rng.normal(size=(272, 89))
    u = x[:, 18].copy()
    x[:, 18] = -x[:, 63] + 0.12 * u
    a = rng.binomial(1, expit(-1.0 * u))
    y = x[:, 31] + 0.8 * u + rng.normal(size=len(x))
    mask, reason = select_columns(x, a, y)
    assert reason == "reduced" and mask[[31, 18, 63]].all()


def test_no_access_to_other_rows_or_feature_names():
    x, a, y = _mixed()
    inside = np.flatnonzero(np.arange(len(y)) % 4 != 2)
    outside = np.setdiff1d(np.arange(len(y)), inside)
    parent = WideScreen(x, ("baseline",) * x.shape[1], a, y, x)
    parent.outer()
    xx, aa, yy = x.copy(), a.copy(), y.copy()
    xx[outside, 3] = 1e6
    aa[outside] = 1 - a[outside]
    yy[outside] = 1e6
    changed = WideScreen(xx, tuple(map(str, range(x.shape[1]))), aa, yy, xx)
    local, _, _, expected = parent.pair(inside, outside)
    np.testing.assert_array_equal(
        select_columns(local, a[inside], y[inside])[0], expected
    )
    for fit in (parent, changed):
        z, _, _, mask = fit.pair(inside, outside)
        np.testing.assert_array_equal(mask, expected)
        np.testing.assert_array_equal(z, local)
        np.testing.assert_array_equal(fit.pair(inside, outside[:3])[3], expected)
        with pytest.raises(ValueError):
            fit.pair(inside, inside[:3])


def test_inner_held_values_cannot_train_imputation_or_change_indicators():
    from oci.swarm_pipeline.featurizer_v2 import _MultivariateMARManualScaler

    rng = np.random.default_rng(73400)
    n, p = 180, 64
    x = rng.normal(size=(n, p))
    a = np.arange(n) % 2
    y = x[:, 1] + 0.7 * x[:, 0] + rng.normal(size=n) * 1.5
    rows = np.arange(120)
    x[rows, 0] = np.nan
    observed = []
    for j in (1, 2):
        z = x.copy()
        z[120:, 0] = z[120:, j]
        if j == 2:
            z[120:, 4] = np.nan
        outer, _ = _MultivariateMARManualScaler().fit_transform(z)
        names = tuple(map(str, range(outer.shape[1])))
        screen = WideScreen(outer, names, a, y, z)
        train, ev, local, keep = screen.pair(rows, np.arange(120, 180))
        assert len(local) == train.shape[1] == ev.shape[1]
        observed.append((train, local, keep))
    for a, b in zip(*observed, strict=True):
        np.testing.assert_array_equal(a, b)


def test_bypass_and_degenerate_inputs():
    x, a, y = _mixed()
    for z, arm, response, expected in (
        (x[:, :30], a, y, "narrow"),
        (x[:15], a[:15], y[:15], "small"),
        (x, np.zeros(len(a)), y, "small"),
        (np.zeros_like(x), a, y, "weak"),
    ):
        mask, reason = select_columns(z, arm, response)
        assert reason == expected and mask.all()


def test_full_when_signal_is_diffuse():
    rng = np.random.default_rng(473255)
    x = rng.normal(size=(512, 84))
    a = rng.binomial(1, 0.45, size=len(x))
    y = x[:, :64].sum(axis=1) + rng.normal(size=len(x))
    mask, reason = select_columns(x, a, y)
    assert reason == "diffuse" and mask.all()


def test_unstable_pilot_preserves_columns(monkeypatch):
    def fail(x, a):
        raise ArithmeticError("forced test failure")

    monkeypatch.setattr(wide_screen, "_fit_logistic", fail)
    mask, reason = select_columns(*_mixed())
    assert mask.all() and reason == "unstable"


def test_joint_score_combines_moderate_evidence():
    # At this width neither squared score alone clears the single-channel
    # penalty. Two concurrent moderate signals clear the combined penalty.
    s = np.array([[7.5, 0.0, 0.0], [7.5, 0.0, 7.5], [0.0, 0.0, 15.0]])
    np.testing.assert_array_equal(wide_screen._joint(s, 192), [False, True, True])


def test_diffuse_check_sees_shared_weak_structure():
    z = np.zeros((100, 3))
    z[:, :2] = 0.9
    assert wide_screen._diffuse(z, 100)
    z[::2, 1] *= -1
    assert not wide_screen._diffuse(z, 100)


def test_square_scan_beyond_pair_budget():
    rng = np.random.default_rng(340869)
    n, p = 448, 552
    x = rng.normal(size=(n, p))
    # Every magnitude occurs with both signs in both arms. Its linear
    # assignment, prognostic and contrast scores are all zero.
    u = rng.normal(size=n // 4)
    x[:, 515] = np.tile(np.column_stack((u, -u)).ravel(), 2)
    a = np.repeat((0, 1), n // 2)
    y = (a - 0.5) * (x[:, 515] ** 2 - 1)
    mask, reason = select_columns(x, a, y)
    assert reason == "reduced" and mask[515]
    mask, reason = select_columns(np.zeros_like(x), a, y)
    assert reason == "weak" and mask.all()


def test_binary_inputs_and_independent_orientation_changes():
    rng = np.random.default_rng(265917)
    x = rng.binomial(1, rng.uniform(0.08, 0.8, 133), size=(560, 133))
    a = rng.binomial(1, expit(2.5 * x[:, 30] - 0.95))
    y = rng.binomial(1, expit(2.6 * x[:, 40] - 1.0))
    keep, reason = select_columns(x, a, y)
    assert reason == "reduced" and keep[[30, 40]].all()
    changed = x.copy()
    changed[:, ::2] = 1 - changed[:, ::2]
    mask, why = select_columns(changed, 1 - a, 1 - y)
    np.testing.assert_array_equal(mask, keep)
    assert reason == why


def test_minority_arm_with_constant_outcomes():
    rng = np.random.default_rng(804334)
    x = rng.normal(size=(75, 92))
    a = np.ones(len(x), dtype=int)
    a[:4] = 0
    y = a * rng.normal(size=len(x))
    actual, reason = select_columns(x, a, y)
    flipped, why = select_columns(x, 1 - a, y)
    assert actual.any() and reason == why
    np.testing.assert_array_equal(actual, flipped)


def test_constants_do_not_multiply_the_search_space():
    x, a, y = _mixed()
    augmented = np.column_stack((x, np.broadcast_to(np.arange(500), (len(x), 500))))
    mask, reason = select_columns(augmented, a, y)
    np.testing.assert_array_equal(mask[: x.shape[1]], select_columns(x, a, y)[0])
    assert reason == "reduced" and not mask[x.shape[1] :].any()
    small = np.column_stack((x[:, :8], np.zeros((len(x), 90))))
    keep, reason = select_columns(small, a, y)
    assert reason == "reduced" and keep[:8].all() and not keep[8:].any()
