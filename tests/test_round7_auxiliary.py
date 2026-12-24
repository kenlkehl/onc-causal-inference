"""Mechanical checks for the V3.5 auxiliary nuisance fits on synthetic rows."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from oci.swarm_pipeline import round3_components as r3
from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import PatientHistory, PatientNote


def _job(k=3, outcome="continuous", *, n=120, phrase=False):
    rng = np.random.default_rng(347)
    x = rng.normal(size=(n + 7, 3))
    a = rng.permutation(np.arange(n) % 2).astype(np.int8)
    y = 1.7 * x[:n, 0] + (a - 0.5) * x[:n, 1] + rng.normal(size=n)
    if outcome == "binary":
        y = (y > 0.2).astype(float)
    if outcome == "rmst":
        y = np.clip(0.5 + 0.15 * y, 0.01, 1.0)

    def bundle(z):
        return u._BlockBundle({"manual": z}, {"manual": ["x", "y", "z"]}, ("manual",))

    def phrases(z):
        hs = tuple(
            PatientHistory(
                notes=(PatientNote(-2, "record", "east" if v > 0 else "west"),)
            )
            for v in z[:, 1]
        )
        return u.prepare_phrase_inputs(hs, z)

    blocks = (x[:n], x[n:-2], x[-2:])
    return {
        "fold_k": 0,
        "bf_tr": bundle(blocks[0]),
        "bf_va": bundle(blocks[1]),
        "bf_q": bundle(blocks[2]),
        "A_tr_int": a,
        "Y_tr_raw": y,
        "t_tr_norm": y if outcome == "rmst" else None,
        "ev_tr": np.ones_like(a) if outcome == "rmst" else None,
        "outcome_type": outcome,
        "in_folds_override": u._swap_symmetric_folds(a, k, 101),
        "seed": 0,
        "v33_deep": True,
        "v34_hardened": True,
        "v35_enhanced": True,
        "mode": "full",
        "alpha_grid": (0.0, 1.0),
        "rmst_n_bins": 10,
        "cf_trees": 1,
        "phrase_data": tuple(map(phrases, blocks)) if phrase else None,
        "sparse_data": blocks if phrase else None,
        "use_sparse_effect": phrase,
        "use_sparse_prior": phrase,
    }


def _perturb(job, rows, channel):
    if channel == "a":
        a = job["A_tr_int"].copy()
        a[rows] = 1 - a[rows]
        return dict(job, A_tr_int=a)
    y = job["Y_tr_raw"].copy()
    y[rows] = y[rows] + 12 if job["outcome_type"] == "continuous" else 1.0 - y[rows]
    return dict(job, Y_tr_raw=y, t_tr_norm=y if job["outcome_type"] == "rmst" else None)


def _bases(train, validation, query, target, *args, **kw):
    # Deliberately distinct, label-dependent columns. tanh makes the arm fit
    # sensitive to a scale estimated on the wrong rows.
    binary = kw.get("is_binary", True)
    z = train.blocks["manual"][:, 0]
    center = target.mean()
    slope = np.tanh(np.mean((target - center) * z))

    def pred(b, mult):
        if b is None:
            return None
        p = center + mult * slope * b.blocks["manual"][:, 0]
        return np.clip(p, 0.001, 0.999) if binary else p

    return {str(m): (pred(validation, m), pred(query, m)) for m in (0.0, 0.8)}


def _survival(train, a, t, events, *args, **kw):
    class Model:
        def __init__(self, arm):
            self.mean = np.mean(t[a == arm])

        def predict_mu_and_pseudo(self, b, tt=None, events=None):
            return np.full(b.n_rows, self.mean), tt, None

    return Model(0), Model(1)


def _trace(job, splits, *, real_riesz=False, midpoint=False, propensity=_bases):
    """Exercise the actual stack, Platt, targeting and nested data flow."""
    index = {v: i for i, v in enumerate(job["bf_tr"].blocks["manual"][:, 0])}
    seen = {"platt": [], "tan": [], "riesz": []}
    fold_fn, platt_fn = u._swap_symmetric_folds, u._fit_inner_platt_gate
    tan_fn, riesz_fn = r3._fit_tan_temp_anti_shrink, u.fit_calibrated_riesz_sl_arm
    midpoint_fn = u._fit_pooled_midpoint_inside_tr
    recal_fn = u._fit_inner_cv_monotone_recalibrator

    def fixed(a, k, seed):
        # Condition on the *same* partitions when changing treatment labels.
        key = (len(a), k, seed)
        if key not in splits:
            splits[key] = fold_fn(a, k, seed)
        return splits[key]

    def platt(p, a, f, eta, **kw):
        seen["platt"].append((p.copy(), kw.get("calibration")))
        return platt_fn(p, a, f, eta, **kw)

    def tan(train, held, a, **kw):
        pred = tan_fn(train, held, a, **kw)
        seen["tan"].append((train, held, a, kw["eta_clip"], pred))
        return pred

    def riesz(x, val, *args, **kw):
        if real_riesz:
            result = riesz_fn(x, val, *args, **kw)
        else:
            result = (np.ones(len(val)), np.ones(len(x)), {}, float(len(x)))
        seen["riesz"].append((kw["sub_calibration"], result[1]))
        return result

    def cate(train, validation, query, a, y, e, ev, eq, m0, m1, v0, v1, *rest, **kw):
        def rows(b):
            return np.array([index[v] for v in b.blocks["manual"][:, 0]])

        def column(b):
            return b.blocks["manual"][:, 0]

        if not kw["is_refit"]:
            src = rows(train)
            loc, sc = (0.0, 1.0)
            if job["outcome_type"] == "continuous":
                loc, sc = u._robust_continuous_scale(job["Y_tr_raw"][src])
            np.testing.assert_allclose(sc * y + loc, job["Y_tr_raw"][src], atol=1e-12)
            seen[kw["stage_label"]] = (
                src,
                rows(validation),
                np.column_stack((e, sc * m0 + loc, sc * m1 + loc)),
                np.column_stack((ev, sc * v0 + loc, sc * v1 + loc)),
            )
            if job["phrase_data"] is not None:
                assert kw["sparse_view"] is not None
        return {"probe": (column(validation), None if query is None else column(query))}

    class Stop(Exception):
        pass

    def recalibrate(x, y, folds, **kw):
        model, diag = recal_fn(x, y, folds, **kw)
        seen["midpoint"] = (x.copy(), kw["calibration_folds"], diag)
        return model, diag

    def capture_midpoint(*args, **kw):
        if midpoint:
            # Exercise the real nested midpoint fits and all calibration maps.
            # Stop before projection and any outer estimate.
            midpoint_fn(*args, **kw)
        raise Stop

    with (
        patch.multiple(
            u,
            _swap_symmetric_folds=fixed,
            _fit_propensity_models_set=propensity,
            _fit_arm_outcome_models_set=_bases,
            _fit_pooled_s_outcome_candidates=lambda *a, **k: ({}, {}),
            _fit_rmst_arm_pair_v34=_survival,
            _fit_inner_platt_gate=platt,
            fit_calibrated_riesz_sl_arm=riesz,
            _fit_cate_experts_set=cate,
        ),
        patch.object(r3, "_fit_tan_temp_anti_shrink", tan),
        patch.object(u, "_fit_pooled_midpoint_inside_tr", capture_midpoint),
        patch.object(u, "_fit_inner_cv_monotone_recalibrator", recalibrate),
        pytest.raises(Stop),
    ):
        u._fit_outer_fold_universe(**job)
    return seen


@pytest.mark.parametrize("k", [2, 3, 5])
@pytest.mark.parametrize("outcome", ["continuous", "binary", "rmst"])
def test_auxiliary_halves_exclude_their_own_labels(k, outcome):
    job = _job(k, outcome, phrase=(outcome == "continuous"))
    splits = {}
    base = _trace(job, splits)
    h, m, aux, held = base["fold0_in0_cate"]
    # The regular held-out fit and its calibration must still exclude all of m.
    other = _trace(_perturb(_perturb(job, m, "a"), m, "y"), splits)
    np.testing.assert_array_equal(other["fold0_in0_cate"][2], aux)
    np.testing.assert_array_equal(other["fold0_in0_cate"][3], held)
    p, cal = base["platt"][-1]
    q, changed = other["platt"][-1]
    np.testing.assert_array_equal(p[m], q[m])
    np.testing.assert_array_equal(cal.training[0], changed.training[0])
    np.testing.assert_array_equal(cal.training[0], aux[:, 0])
    # Probe both directions, including the actual source-only refit on s_va.
    for j in (0, 1):
        key = f"fold0_in0_sub{j}_cate"
        train, scored, local, pred = base[key]
        ii = np.isin(h, scored)
        assert set(train) == set(h[~ii])
        for channel in ("y", "a"):
            other = _trace(_perturb(job, scored, channel), splits)
            updated = other["fold0_in0_cate"][2]
            np.testing.assert_allclose(updated[ii], aux[ii], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(other[key][2], local)
            np.testing.assert_array_equal(other[key][3], pred)
            if channel == "y":
                assert np.max(np.abs(updated[~ii, 1:] - aux[~ii, 1:])) > 1e-4


@pytest.mark.parametrize("k", [2, 3, 5])
def test_deepest_residuals_use_their_own_source_scale_and_weights(k):
    job, splits = _job(k), {}
    base = _trace(job, splits)
    key = "fold0_in0_sub0_cate"
    train, _, nuisance, _ = base[key]
    seed = 541 + 13 + (11 * job["in_folds_override"][train[0]] if k == 3 else 0)
    leaf = splits[len(train), 2, seed] == 0
    for channel in ("a", "y"):
        other = _trace(_perturb(job, train[leaf], channel), splits)
        np.testing.assert_allclose(
            other[key][2][leaf], nuisance[leaf], rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("k", [2, 3, 5])
def test_riesz_subfold_anchors_exclude_the_scored_rows(k):
    job, splits = _job(k), {}
    base = _trace(job, splits, real_riesz=True)
    _, scored, _, _ = base["fold0_in0_sub0_cate"]
    other = _trace(_perturb(job, scored, "a"), splits, real_riesz=True)
    # k outer cross-validation calls and one refit precede the first nested
    # temperature fit. Compare inputs and outputs before penalty selection.
    for before, after in zip(base["tan"][k + 1], other["tan"][k + 1], strict=True):
        np.testing.assert_array_equal(before, after)
    assert len(base["tan"][k + 1][1]) == len(scored)
    for arm in (0, 1):
        cal = base["riesz"][arm][0][0]
        g = np.unique(cal.folds)[0]
        anchor = base["fold0_in0_sub0_cate"][2][:, 0]
        np.testing.assert_array_equal(
            cal.training[g], anchor if arm == 0 else 1.0 - anchor
        )
    m = np.flatnonzero(job["in_folds_override"] == 0)
    altered = _trace(_perturb(job, m, "a"), splits, real_riesz=True)
    for arm in (0, 1):
        np.testing.assert_array_equal(
            base["riesz"][arm][1][m], altered["riesz"][arm][1][m]
        )


def test_tiny_training_complement_excludes_the_scored_half():
    job, splits = _job(2, n=20), {}
    before = _trace(job, splits)
    h, _, aux, _ = before["fold0_in0_cate"]
    group = splits[len(h), 2, 419] == 0
    rows = h[group]
    changed = _perturb(_perturb(job, rows, "y"), rows, "a")
    after = _trace(changed, splits)
    np.testing.assert_allclose(
        after["fold0_in0_cate"][2][group], aux[group], atol=1e-12
    )
    np.testing.assert_array_equal(
        u._auxiliary_partition(np.zeros(2, dtype=int)), [0, 1]
    )


@pytest.mark.parametrize("k", [2, 3, 5])
@pytest.mark.parametrize("outcome", ["continuous", "rmst"])
def test_single_arm_source_cannot_break_the_opposite_fit(k, outcome):
    job, splits = _job(k, outcome), {}
    before = _trace(job, splits)
    h, _, aux, _ = before["fold0_in0_cate"]
    scored = before["fold0_in0_sub0_cate"][1]
    ii = np.isin(h, scored)
    a = job["A_tr_int"].copy()
    a[scored] = 0
    after = _trace(dict(job, A_tr_int=a), splits)["fold0_in0_cate"][2]
    assert np.all(np.isfinite(after))
    np.testing.assert_array_equal(after[ii], aux[ii])


def test_riesz_candidate_clips_do_not_use_validation_prevalence():
    # m=0, scored group 1, source group 2. Both containing samples change
    # their adaptive clipping thresholds. The source remains 6/120 treated.
    job, splits = _job(n=360), {}
    job["in_folds_override"] = np.repeat(np.arange(3), 120)
    balance = r3._fit_tan_anchored_bal
    solve = r3.solve_tan_cal_simplex

    def extreme(train, validation, query, target, *args, **kw):
        def column(b):
            return (
                None
                if b is None
                else np.where(b.blocks["manual"][:, 0] > 0, 0.999, 0.001)
            )

        return {"edge": (column(validation), column(query))}

    def run(count):
        a = np.zeros(360, dtype=np.int8)
        a[:20] = a[120 : 120 + count] = a[240:246] = 1
        columns, stacks = [], []

        def capture(z, zv, train, hold, t, **kw):
            p = balance(z, zv, train, hold, t, **kw)
            if len(train) == len(hold) == 120:
                columns.append((train, hold, kw["eta_clip"], p))
            return p

        def stack(mat, t, **kw):
            stacks.append(mat[:, 0])
            return solve(mat, t, **kw)

        with (
            patch.object(r3, "_fit_tan_anchored_bal", capture),
            patch.object(r3, "solve_tan_cal_simplex", stack),
        ):
            out = _trace(
                dict(job, A_tr_int=a), splits, real_riesz=True, propensity=extreme
            )
        assert u._auxiliary_clip(a) > 0.005 and u._auxiliary_clip(a[120:]) > 0.005
        assert out["tan"][4][3] == pytest.approx(0.005)
        assert np.max(np.abs(out["tan"][4][1])) == pytest.approx(np.log(199))
        # First nested fit for group 1. Include all three penalties for each basis.
        return [out["tan"][4], *columns[:6], (stacks[1][:120],)]

    low, high = run(10), run(80)
    assert len(low) == len(high) == 8
    for before, after in zip(low, high, strict=True):
        for x, y in zip(before, after, strict=True):
            np.testing.assert_array_equal(x, y)


def test_platt_uses_complement_predictions_and_training_clip():
    f = np.arange(80) % 2
    a = (np.arange(len(f)) % 4 > 1).astype(float)
    p = np.linspace(0.001, 0.999, len(a))
    cal = r3.CalibrationFolds(f, {0: p[::2], 1: p[1::2]}, {0: 0.008, 1: 0.012})

    def run(pred, eta):
        with (
            patch.object(u, "_fit_platt_params", wraps=u._fit_platt_params) as params,
            patch.object(u, "_logloss", wraps=u._logloss) as loss,
        ):
            u._fit_inner_platt_gate(pred, a, f, eta, calibration=cal)
        z, label = params.call_args_list[0].args
        np.testing.assert_array_equal(z, u.logit(cal.training[0]))
        np.testing.assert_array_equal(label, a[f == 1])
        return [call.args[1][f == 0] for call in loss.call_args_list]

    original = run(p, 0.005)
    changed = run(np.where(f == 0, p, 1.0 - p), 0.015)
    assert len(original) == 2
    np.testing.assert_array_equal(original, changed)
    assert original[1][0] == 0.008


def test_arm_reversal_and_affine_units():
    job, splits = _job(3, phrase=True), {}
    base = _trace(job, splits)
    swap = _trace(dict(job, A_tr_int=1 - job["A_tr_int"]), splits)
    scale = _trace(dict(job, Y_tr_raw=7.0 - 2.5 * job["Y_tr_raw"]), splits)
    for key in ("fold0_in0_cate", "fold0_in0_sub0_cate"):
        p = base[key][2]
        q = swap[key][2]
        r = scale[key][2]
        np.testing.assert_allclose(q[:, 0], 1.0 - p[:, 0], atol=1e-12)
        np.testing.assert_allclose(q[:, 1:], p[:, [2, 1]], atol=1e-12)
        np.testing.assert_allclose(r[:, 0], p[:, 0], atol=1e-12)
        np.testing.assert_allclose(r[:, 1:], 7.0 - 2.5 * p[:, 1:], atol=1e-11)


@pytest.mark.parametrize("k", [2, 3])
def test_v34_retains_legacy_stacking(k):
    job = dict(_job(k), v35_enhanced=False)
    with patch.object(u, "CalibrationFolds", side_effect=AssertionError):
        result = _trace(job, {})
    assert all(cal is None for _, cal in result["platt"])
    assert not result["riesz"]


@pytest.mark.parametrize("k", [2, 3, 5])
def test_midpoint_map_candidates_use_local_training_and_common_target(k):
    job = dict(_job(k), continuous_midpoint_recal=True, nonneg_linear_recal=True)
    splits = {}
    x, cv, diag = _trace(job, splits, midpoint=True)["midpoint"]
    folds = job["in_folds_override"]
    a, y = job["A_tr_int"], job["Y_tr_raw"]
    loc, scale = u._robust_continuous_scale(y)
    assert set(diag["cv_mse"]) == {"identity", "linear", "isotonic"}
    err = []
    for m, data in cv.items():
        train, held = folds != m, folds == m
        # All rows in one split use the same training-only contrast.
        tau = ((y[train] - data.train_y) / (a[train] - 0.5))[0]
        np.testing.assert_allclose(
            data.train_y, y[train] - (a[train] - 0.5) * tau, atol=1e-12
        )
        np.testing.assert_allclose(
            data.held_y, y[held] - (a[held] - 0.5) * tau, atol=1e-12
        )
        np.testing.assert_allclose(data.held_x, x[held] * scale + loc, atol=1e-12)
        err.extend((data.held_y - data.held_x) / scale)
    assert diag["cv_mse"]["identity"] == pytest.approx(np.mean(np.square(err)))

    held = np.flatnonzero(folds == 0)
    changed = _perturb(_perturb(job, held, "a"), held, "y")
    _, after, _ = _trace(changed, splits, midpoint=True)["midpoint"]
    for name in ("train_x", "train_y", "held_x"):
        np.testing.assert_array_equal(getattr(cv[0], name), getattr(after[0], name))
    assert not np.array_equal(cv[0].held_y, after[0].held_y)
    assert cv[0].output_scale != after[0].output_scale


def test_midpoint_map_selection_uses_comparable_units():
    # Changing local working units cannot change which calibration wins.
    x = np.linspace(-1.0, 1.0, 90)
    y = 2.0 * x - 0.5
    folds = np.arange(len(x)) % 3
    cv = {}
    for k in range(3):
        tr, va = folds != k, folds == k
        cv[k] = u._MidpointCalibrationFold(x[tr], y[tr], x[va], y[va], 1.0)
    # Deliberately perturb the separate data for the full-training refit.
    # The fold comparisons must still see the specified calibration pairs.
    model, diag = u._fit_inner_cv_monotone_recalibrator(
        x, 3.0 * x + 1.0, folds, calibration_folds=cv
    )
    assert diag["chosen"] == "linear"
    assert diag["cv_mse"]["linear"] < 1e-26
    assert diag["cv_mse"]["identity"] == pytest.approx(np.mean((y - x) ** 2))
    np.testing.assert_allclose(model(x), 3.0 * x + 1.0, atol=1e-12)


@pytest.mark.parametrize("k", [2, 3])
def test_wide_auxiliary_propensity_screen_ignores_constant_treatment_shift(k):
    # The high-dimensional screen reserves prognostic slots for multiple
    # blocks. Use real small propensity heads and isolate their Riesz inputs.
    job, splits = _job(k), {}
    rng = np.random.default_rng(347)
    for key in ("bf_tr", "bf_va", "bf_q"):
        x = job[key].blocks["manual"]
        wide = np.column_stack((x, rng.normal(size=(len(x), 87))))
        blocks = {"manual": wide[:, :45], "text_num_neural": wide[:, 45:]}
        names = {b: [f"{b}_{j}" for j in range(45)] for b in blocks}
        job[key] = u._BlockBundle(blocks, names, tuple(blocks))

    real_propensity = u._fit_propensity_models_set

    def propensity(*args, **kwargs):
        if kwargs["mode"] == "small":
            return real_propensity(*args, **kwargs)
        return _bases(*args, **kwargs)

    shifted = dict(job, Y_tr_raw=job["Y_tr_raw"] + 2.25 * job["A_tr_int"])
    before = _trace(job, splits, propensity=propensity)
    after = _trace(shifted, splits, propensity=propensity)
    for m, calibration in before["riesz"][0][0].items():
        other = after["riesz"][0][0][m]
        for s, p in calibration.training.items():
            np.testing.assert_array_equal(p, other.training[s])
        key = f"fold0_in{m}_cate"
        np.testing.assert_array_equal(before[key][2][:, 0], after[key][2][:, 0])
