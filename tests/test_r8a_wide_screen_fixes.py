"""Regression and invariance tests for R8A-2 fixes in oci.swarm_pipeline.wide_screen."""

from __future__ import annotations

import ast
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

from benchmarks.swarm_bench_v1.anti_cheating import _make_probe_study
from oci.swarm_pipeline import wide_screen
from oci.swarm_pipeline.wide_screen import (
    _channels,
    _diffuse,
    _gram_frob_sq,
    _parents,
    _pilot,
    _unit,
    select_columns,
)


def _block_correlated_noise(
    rng: np.random.Generator, n: int, n_blocks: int, block_size: int, rho: float
) -> np.ndarray:
    blocks = []
    s_c = math.sqrt(rho)
    s_i = math.sqrt(1.0 - rho)
    for _ in range(n_blocks):
        common = rng.standard_normal((n, 1))
        indiv = rng.standard_normal((n, block_size))
        blocks.append(s_c * common + s_i * indiv)
    return np.hstack(blocks)


def _sparse_with_correlated_panel(
    seed: int, n: int, n_blocks: int, block_size: int, rho: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_sig = rng.standard_normal((n, 4))
    x_noise = _block_correlated_noise(rng, n, n_blocks, block_size, rho)
    x = np.hstack((x_sig, x_noise))
    a = rng.binomial(1, expit(0.95 * x_sig[:, 0] - 0.65 * x_sig[:, 1]))
    y = (
        1.5 * x_sig[:, 0]
        - 1.1 * x_sig[:, 2]
        + (a - 0.5) * (0.9 * x_sig[:, 3])
        + rng.normal(size=n)
    )
    return x, a, y


def test_no_np_empty_in_wide_screen_and_parents_budget_returns_zeros():
    src_path = Path(wide_screen.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "empty":
            raise AssertionError(f"Found forbidden np.empty at line {node.lineno}")

    # Trigger the quadratic budget overflow branch inside _parents directly.
    rng = np.random.default_rng(202612)
    n, p = 80, 48
    x = rng.standard_normal((n, p))
    x[:, :12] = x[:, :1]
    x = _unit(x)
    y = x[:, 0] ** 2 - 1.0
    v = np.column_stack((_unit(rng.standard_normal(n)), _unit(y), np.zeros(n)))
    v /= np.maximum(np.linalg.norm(v, axis=0), 1.0)
    linear = x.T @ v
    keep, extra = _parents(x, v, linear, np.zeros(p, dtype=bool))
    assert keep.all()
    assert extra.shape == (n, 0)
    assert np.isfinite(extra).all()


def test_gram_frob_sq_matches_explicit_both_shapes_and_is_invariant():
    rng = np.random.default_rng(7711)
    for n, m in ((120, 40), (40, 120)):
        x = _unit(rng.standard_normal((n, m)))
        expected = float(np.sum(((x.T @ x) / n) ** 2))
        actual = _gram_frob_sq(x)
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
        rows = rng.permutation(n)
        cols = rng.permutation(m)
        signs = rng.choice([-1.0, 1.0], size=m)
        xp = x[rows][:, cols] * signs
        assert _gram_frob_sq(xp) == pytest.approx(actual, rel=1e-12, abs=1e-12)
    assert _gram_frob_sq(np.zeros((20, 0))) == 0.0


def test_diffuse_correlated_ehr_noise_panels_do_not_false_abort():
    regimes = [
        ("4x50_rho040", 500, 4, 50, 0.40, 1000),
        ("20x10_rho050", 500, 20, 10, 0.50, 2000),
        ("18x12_rho0514_r8like", 500, 18, 12, 0.514, 3000),
        ("wide_m_gt_n_rho045", 260, 20, 16, 0.45, 4000),
    ]
    total_trials = 0
    total_diffuse = 0
    for label, n, nb, bs, rho, base_seed in regimes:
        aborts = 0
        for draw in range(10):
            x, a, y = _sparse_with_correlated_panel(base_seed + draw, n, nb, bs, rho)
            mask, reason = select_columns(x, a, y)
            total_trials += 1
            if reason == "diffuse":
                aborts += 1
                total_diffuse += 1
            else:
                assert reason == "reduced", f"{label} draw {draw}: unexpected {reason}"
                assert mask[[0, 2]].all(), f"{label} draw {draw}: dropped strong signal"
                assert mask.sum() < 25
        assert aborts <= 1, f"{label}: too many false diffuse aborts ({aborts}/10)"
    assert total_diffuse / total_trials <= 0.05


def test_diffuse_still_catches_genuine_diffuse_signal_all_shapes():
    # Default backward-compatible _diffuse(remaining, p) behavior + explicit frob_sq.
    z = np.zeros((100, 3))
    z[:, :2] = 0.9
    assert _diffuse(z, 100)
    assert _diffuse(z, 100, frob_sq=100.0)
    assert not _diffuse(z, 100, frob_sq=2000.0)
    assert not _diffuse(np.zeros((0, 3)), 100, frob_sq=0.0)

    # Genuine diffuse signal: y = x[:, :64].sum(axis=1) + noise, both m < n and m > n.
    for n, p, rho in ((512, 84, 0.0), (300, 400, 0.0), (512, 200, 0.50)):
        for draw in range(10):
            rng = np.random.default_rng(473255 + draw * 19 + p)
            if rho > 0.0:
                x = _block_correlated_noise(rng, n, p // 10, 10, rho)
            else:
                x = rng.standard_normal((n, p))
            a = rng.binomial(1, 0.45, size=n)
            y = x[:, :64].sum(axis=1) + rng.normal(size=n)
            mask, reason = select_columns(x, a, y)
            assert reason == "diffuse" and mask.all()


def test_imbalanced_treatment_prognostic_orthogonality_in_channels():
    # Confounded imbalanced propensity averaging p ~ 0.10 with nonlinear prognostic
    # misspecification (2*(X0^2 - 1) + 1.5*X0*X1) and a true linear modifier X4.
    prog_scores_new = []
    prog_scores_old = []
    signed_new = []
    signed_old = []
    raw_corr_new = []
    raw_corr_old = []
    mod_scores = []
    for draw in range(25):
        rng = np.random.default_rng(88100 + draw)
        n, p = 1000, 60
        x_raw = rng.standard_normal((n, p))
        e_true = expit(-2.4 + 0.9 * x_raw[:, 0] - 0.7 * x_raw[:, 1])
        a = rng.binomial(1, e_true).astype(float)
        f_nl = 2.0 * (x_raw[:, 0] ** 2 - 1.0) + 1.5 * x_raw[:, 0] * x_raw[:, 1]
        y = (
            1.5 * x_raw[:, 0]
            - 1.0 * x_raw[:, 1]
            + f_nl
            + (a - e_true) * (1.2 * x_raw[:, 4])
            + rng.normal(size=n)
        )
        x = _unit(np.clip(_unit(x_raw), -5.0, 5.0))
        resp = y.copy()
        for arm in (0, 1):
            resp[a == arm] -= resp[a == arm].mean()
        resp = _unit(np.clip(_unit(resp), -5.0, 5.0))
        w, r = _pilot(x[:, :2], a, resp)
        v = _channels(w, r, a)
        # 2-arg and 3-arg calls must be identical.
        np.testing.assert_array_equal(v, _channels(w, r))
        # Compare directly against uncentered (a - 0.5) * r baseline.
        v_old = np.column_stack((w, r, (a - 0.5) * r))
        v_old -= v_old.mean(axis=0)
        for j in range(3):
            prev = v_old[:, :j]
            v_old[:, j] -= prev @ (prev.T @ v_old[:, j])
            v_old[:, j] /= np.linalg.norm(v_old[:, j])
        prog_feat = x[:, 0] * x[:, 1]
        prog_feat = (prog_feat - prog_feat.mean()) / prog_feat.std()
        sgn_new = 1.0 if float((w * r) @ v[:, 2]) >= 0.0 else -1.0
        sgn_old = 1.0 if float(((a - 0.5) * r) @ v_old[:, 2]) >= 0.0 else -1.0
        z_new = float(prog_feat @ (sgn_new * v[:, 2]))
        z_old = float(prog_feat @ (sgn_old * v_old[:, 2]))
        signed_new.append(z_new)
        signed_old.append(z_old)
        prog_scores_new.append(z_new * z_new)
        prog_scores_old.append(z_old * z_old)
        raw_corr_new.append(abs(float(np.corrcoef(w * r, f_nl)[0, 1])))
        raw_corr_old.append(abs(float(np.corrcoef((a - 0.5) * r, f_nl)[0, 1])))
        mod_scores.append(float((x[:, 4] @ v[:, 2]) ** 2))
    assert float(np.mean(raw_corr_old)) > 0.50
    assert float(np.mean(raw_corr_new)) < 0.12
    assert abs(float(np.mean(signed_old))) > 1.8
    assert abs(float(np.mean(signed_new))) < 0.8
    assert float(np.mean(prog_scores_new)) < 0.5 * float(np.mean(prog_scores_old))
    assert float(np.mean(mod_scores)) > 10.0


def test_imbalanced_treatment_exact_invariances():
    rng = np.random.default_rng(60123)
    n, p = 520, 110
    x = rng.standard_normal((n, p))
    a = rng.binomial(1, expit(-2.3 + 0.9 * x[:, 12] - 0.7 * x[:, 27]))
    assert 0.06 <= a.mean() <= 0.16
    t = 1.1 * x[:, 33] - 0.9 * x[:, 44]
    y = 1.6 * x[:, 12] - 1.2 * x[:, 5] + (a - 0.5) * t + rng.normal(size=n)
    keep, reason = select_columns(x, a, y)
    assert reason == "reduced"
    assert keep[[12, 27, 5, 33, 44]].all()

    rows = rng.permutation(n)
    cols = rng.permutation(p)
    factors = rng.choice([-1.0, 1.0], p) * np.exp(rng.uniform(-19, 19, p))
    changed = (x + rng.normal(size=p)) * factors
    for assign, resp in ((1 - a, y), (a, 17.0 - 4.0 * y + 13.0 * a), (1 - a, 17.0 - 4.0 * y + 13.0 * a)):
        actual, why = select_columns(changed[rows][:, cols], assign[rows], resp[rows])
        np.testing.assert_array_equal(actual, keep[cols])
        assert why == reason


def test_direct_call_nan_preservation_and_invariances():
    rng = np.random.default_rng(51515)
    n, p = 460, 108
    x = rng.standard_normal((n, p))
    a = rng.binomial(1, expit(0.95 * x[:, 0] - 0.65 * x[:, 1]))
    y = 1.6 * x[:, 0] - 1.1 * x[:, 2] + (a - 0.5) * (0.95 * x[:, 3]) + rng.normal(size=n)

    # Single NaN in signal col 0, moderate NaNs in signal col 3 & noise cols,
    # plus an all-NaN col, a single-finite col, and an inf entry.
    x_nan = x.copy()
    x_nan[7, 0] = np.nan
    x_nan[rng.choice(n, size=35, replace=False), 3] = np.nan
    x_nan[rng.choice(n, size=25, replace=False), 20] = np.nan
    x_nan[:, 50] = np.nan
    x_nan[:, 51] = np.nan
    x_nan[0, 51] = 3.14
    x_nan[12, 52] = np.inf
    saved = x_nan.copy()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mask, reason = select_columns(x_nan, a, y)
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
    np.testing.assert_array_equal(x_nan, saved)
    assert reason == "reduced"
    assert mask[[0, 1, 2, 3]].all()
    assert not mask[50] and not mask[51]
    assert mask.sum() < 20

    # Exact invariance with NaNs under permutations, sign/scale flips, A<->1-A, affine Y.
    rows = rng.permutation(n)
    cols = rng.permutation(p)
    # Keep finite col 52 finite for scaling test (avoid inf * -1 = -inf changing nothing; test NaN cols).
    x_clean_nan = x_nan.copy()
    x_clean_nan[12, 52] = np.nan
    keep_nan, reason_nan = select_columns(x_clean_nan, a, y)
    factors = rng.choice([-1.0, 1.0], p) * 10.0 ** rng.uniform(-50, 50, p)
    scaled = x_clean_nan * factors
    for assign, resp in ((1 - a, y), (a, 17.0 - 4.0 * y + 13.0 * a)):
        got, why = select_columns(scaled[rows][:, cols], assign[rows], resp[rows])
        np.testing.assert_array_equal(got, keep_nan[cols])
        assert why == reason_nan

    # Narrow-after-dropping-constants branch preserves varying columns containing NaNs.
    x_few = np.zeros((n, 90))
    x_few[:, :6] = x[:, :6]
    x_few[3, 0] = np.nan
    x_few[:, 10] = np.nan
    keep_few, why_few = select_columns(x_few, a, y)
    assert why_few == "reduced"
    assert keep_few[:6].all() and not keep_few[6:].any()


def test_probe6_five_fold_stability_and_sparse_recovery():
    total_folds = 0
    diffuse_folds = 0
    oscillating_seeds = 0
    col2_kept = 0
    core_kept = 0
    retained_counts = []
    for s in range(5):
        study_clean, _ = _make_probe_study(
            seed=61 + s,
            outcome_type="continuous",
            n_ctx=600,
            n_q=300,
            p=8,
            prop_strength=0.9,
            cate_sd=0.55,
        )
        assert study_clean.X_manual_ctx is not None
        rng_n = np.random.default_rng(6100 + s)
        x_noisy = np.hstack(
            (study_clean.X_manual_ctx, rng_n.standard_normal((study_clean.n_ctx, 200)))
        )
        a = study_clean.A_ctx
        y = study_clean.Y_ctx
        folds = np.array_split(np.random.default_rng(1000 + s).permutation(len(a)), 5)
        reasons = set()
        for k in range(5):
            tr = np.concatenate([folds[j] for j in range(5) if j != k])
            mask, reason = select_columns(x_noisy[tr], a[tr], y[tr])
            total_folds += 1
            reasons.add(reason)
            if reason == "diffuse":
                diffuse_folds += 1
            else:
                assert reason == "reduced"
                core_kept += int(mask[[0, 1, 3]].all())
                col2_kept += int(mask[2])
                retained_counts.append(int(mask.sum()))
        if len(reasons) > 1:
            oscillating_seeds += 1

    assert diffuse_folds == 0, f"Expected 0 false diffuse folds, got {diffuse_folds}/{total_folds}"
    assert oscillating_seeds == 0
    assert core_kept == total_folds
    assert col2_kept >= total_folds - 1
    assert float(np.mean(retained_counts)) < 12.0
