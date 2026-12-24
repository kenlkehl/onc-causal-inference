"""Independent component checks using constructed arrays and no benchmark input."""

import argparse
import json
from types import SimpleNamespace

import numpy as np

from oci.swarm_pipeline import unified_v3 as v3
from scripts.swarm.round7_score import _drift, endpoint


def rmst_fit_check():
    """Small CPU end-to-end smoke check without text, encoders or benchmark data."""
    i = np.arange(180)
    a = i % 2
    x = np.column_stack([i == 0, np.sin(i * 0.59), np.cos(i * 0.19)])
    t = np.select([i // 2 % 3 == 0, i // 2 % 3 == 1], [0.25, 0.5], default=1.0)
    ev = (t == 0.25).astype(int)

    def predict(assignment, horizon):
        fixture = v3.FactualStudy(
            "toy",
            "rmst",
            "tabular_only",
            assignment,
            horizon * t,
            n_q=8,
            X_manual_ctx=x,
            X_manual_q=x[:8],
            event_indicator_ctx=ev,
            rmst_horizon=horizon,
        )
        estimator = v3.UnifiedCausalPipelineV35(
            use_neural_text=False,
            use_neural_numeric=False,
            n_folds=5,
            n_fold_jobs=1,
            neural_device="cpu",
        )
        p = estimator.fit_predict(fixture)
        p.validate(8, "rmst", horizon=horizon)
        assert not p.extra["abstained"], p.extra["abstention_reason"]
        return p

    forward = predict(a, 1.0)
    reverse = predict(1 - a, 8.0)
    units = (forward.ate, forward.ate_ci_low, forward.ate_ci_high, forward.ate_se)
    back = (-reverse.ate, -reverse.ate_ci_high, -reverse.ate_ci_low, reverse.ate_se)
    error = np.max(np.abs(np.asarray(units) - np.asarray(back) / 8.0))
    query_error = np.max(
        np.abs(
            np.asarray([forward.mu0, forward.mu1, forward.cate])
            - np.asarray([reverse.mu1, reverse.mu0, -reverse.cate]) / 8.0
        )
    )
    assert max(error, query_error) <= 1e-8
    return {
        "ate": forward.ate,
        "se": forward.ate_se,
        "selected_alpha": forward.extra["selected_alpha"],
        "max_ate_interval_error": float(error),
        "max_query_error": float(query_error),
    }


def target(a, y, m0, m1, e, w0, w1, folds, kind):
    return v3._honest_tmle_ate_and_ci(
        a,
        y,
        e,
        m0,
        m1,
        folds,
        outcome_type=kind,
        eta_clip=0.01,
        post_clip_residual=True,
        use_newcombe_wilson_floor=True,
        t_norm_ctx=np.clip(y, 0, 1),
        ev_ctx=(y < 1).astype(int),
        use_rmst_boundary_floor=True,
        alpha0_oof=w0,
        alpha1_oof=w1,
        # Preserve the historical continuous-interval illustration.
        v35_enhanced=kind == "rmst",
    )


def target_checks():
    i = np.arange(211)
    a = (i % 9 == 1).astype(float)
    folds = v3._swap_symmetric_folds(a, 5, seed=17)
    e = 0.5 + 0.49 * np.sin(i)
    w0, w1 = 1 / (1 - e), 1 / e
    m0, m1 = 0.4 + 0.25 * np.cos(i), 0.6 + 0.3 * np.sin(i)
    checks = {}
    for kind, y in (
        ("continuous", np.sin(0.2 * i) + 0.1 * a),
        ("binary", (i % 4 == 0).astype(float)),
        ("rmst", 0.5 + 0.4 * np.sin(i)),
    ):
        r = target(a, y, m0, m1, e, w0, w1, folds, kind)
        flip = target(1 - a, y, m1, m0, 1 - e, w1, w0, folds, kind)
        lhs = [
            r["ate"],
            r["ate_se_raw"],
            r["ci_low"],
            r["ci_high"],
            r["psi0"],
            r["psi1"],
        ]
        rhs = [
            -flip["ate"],
            flip["ate_se_raw"],
            -flip["ci_high"],
            -flip["ci_low"],
            flip["psi1"],
            flip["psi0"],
        ]
        np.testing.assert_allclose(lhs, rhs, atol=1e-12, rtol=0)
        np.testing.assert_allclose(r["phi_i"].mean(), r["ate"], atol=1e-11, rtol=0)
        assert not r["tmle_boundary_hit"] and r["tmle_score_residual"] < 1e-11
        assert r["max_ipw_weight"] == 50.0
        checks[kind] = {
            "swap_error": float(np.max(np.abs(np.subtract(lhs, rhs)))),
            "score": r["tmle_score_residual"],
        }
    y = np.where(a, 1.2, 0.4)
    b = target(a, y, m0, m1, e, w0, w1, folds, "rmst")
    assert b["tmle_boundary_infeasible"] and 0 <= b["psi1"] <= 1
    checks["infeasible_rmst"] = {"score": b["tmle_score_residual"], "psi1": b["psi1"]}
    return checks


def continuous_units():
    a = np.tile([0.0, 1.0, 0.0, 1.0], 25)
    e = np.full_like(a, 0.5)
    y = np.tile([-1.0, -1.0, 1.0, 1.0], 25) + 0.5 * a
    result = {}
    for scale in (1.0, 1e-6):
        r = target(
            a,
            scale * y,
            0 * e,
            scale * e,
            e,
            1 / e,
            1 / e,
            np.arange(100) // 20,
            "continuous",
        )
        fields = ("ate", "ate_se_raw", "se_eif_raw", "ci_low", "ci_high")
        result[str(scale)] = {k: r[k] / scale for k in fields} | {"df": r["nu_eff"]}
    return result


def weight_mass():
    i = np.arange(400)
    a, e = (i < 20).astype(float), np.full(400, 0.05)
    y = a * (i % 2 * 2 - 1)
    result = {}
    for w in (5, 10, 20, 40):
        r = target(
            a, y, 0 * e, 0 * e, e, 1 / (1 - e), w + 0 * e, i // 2 % 5, "continuous"
        )
        assert r["ate"] == 0 and r["riesz_ess_arm1_within"] == 20.0
        result[str(w)] = {
            "se": r["ate_se_raw"],
            "imbalance": r["riesz_balance_residual_arm1"],
        }
    return result


def rare_outcome():
    i = np.arange(400)
    a, e = i % 2, np.full(400, 0.5)
    result = {}
    for count in (1, 199):
        y = (i // 2 < count).astype(float)
        for kind in ("binary", "rmst"):
            r = target(a, y, e, e, e, 1 / e, 1 / e, i // 80, kind)
            result[f"{kind}_{count}"] = {
                "se": r["ate_se_raw"],
                "warning": r["sparse_outcome_warning"],
            }
    return result


def tied_rmst():
    # Independent 3-by-3 event and censoring table. At .25 the event is first.
    t, c = np.repeat([0.25, 0.5, 1.0], 3), np.tile([0.25, 0.75, 1.0], 3)
    seen = np.minimum(t, c)
    event = ((t <= c) & (t < 1)).astype(int)
    mass = np.outer([0.2, 0.3, 0.5], [0.25, 0.25, 0.5]).ravel()
    model = v3._ExactTimeRMSTArmModel(v34_exact_rmst=True)
    model.ev_grid, model.ce_grid = np.array([0.25, 0.5]), np.array([0.25, 0.75])
    means = []
    for h in ([0.2, 0.375], [0.65, 0.85]):
        for g in ([0.25, 1 / 3], [0.6, 0.6]):
            model.ev_bundle = {"mode": "km", "km": np.array(h)}
            model.ce_bundle = {"mode": "km", "km": np.array(g)}
            _, y, rate = model._predict_mu_and_pseudo_chunk(
                np.zeros((9, 1)), seen, event
            )
            assert rate == 0 and y.max() > 1
            means.append(float(mass @ y))
    np.testing.assert_allclose(means[:3], mass @ t, rtol=0, atol=1e-14)
    return dict(
        zip(("both", "event_only", "censor_only", "neither"), means, strict=True)
    )


def empirical_bounds():
    # Enumerate every endpoint of the missing potential outcomes.
    from itertools import product

    a = np.array([0, 0, 1, 1])
    t = np.array([2.0, 13.0, 4.0, 5.0])
    for kind, y, h in (("binary", np.array([1, 0, 0, 1]), 1.0), ("rmst", t, 10.0)):
        surv = (
            {"event_indicator_ctx": np.array([0, 1, 1, 0]), "rmst_horizon": h}
            if kind == "rmst"
            else {}
        )
        possible = []
        for choices in product((0, 1), repeat=6):
            factual = np.minimum(y, h)
            if surv:
                factual[[0, 3]] = np.where(choices[4:], h, factual[[0, 3]])
            missing = h * np.asarray(choices[:4])
            possible.append(float(np.mean((2 * a - 1) * (factual - missing))))
        for assignment, sign in ((a, 1), (1 - a, -1)):
            s = v3.FactualStudy(
                "toy",
                kind,
                "tabular_only",
                assignment,
                y,
                n_q=1,
                X_manual_ctx=np.zeros((4, 1)),
                X_manual_q=np.zeros((1, 1)),
                **surv,
            )
            bound = v3._assignment_support_bounds(s)["manski_ate_bound"]
            np.testing.assert_allclose(
                bound, sorted([sign * min(possible), sign * max(possible)])
            )
    return "verified"


def drift_table(offset):
    i = np.arange(32)
    q, e = np.full(32, 0.3), np.full(32, 0.4)
    m = np.full(32, offset)
    s = SimpleNamespace(
        A_ctx=i % 2, Y_ctx=m + 1.0, n_ctx=len(i), outcome_type="continuous"
    )
    t = SimpleNamespace(
        ate_pop=0.0,
        outcome_scale=1.0,
        metadata={
            "true_y0_ctx": m,
            "true_y1_ctx": m,
            "true_prop_ctx": e,
        },
    )
    p = SimpleNamespace(
        ate=0.0,
        extra={
            "_oof_audit_arrays": {
                "mu0_oof": m,
                "mu1_oof": m,
                "e_oof": q,
                "alpha0_oof": 1 / (1 - q),
                "alpha1_oof": 1 / q,
            }
        },
    )
    return _drift(s, p, t)


def diagnostic_checks():
    out = drift_table(0.0)
    np.testing.assert_allclose(out["pre_aipw"], 20 / 21)
    np.testing.assert_allclose(out["outcome_residual"], -out["targeting_difference"])
    translated = drift_table(1e8)["pre_aipw"]
    np.testing.assert_allclose(translated, out["pre_aipw"], rtol=1e-14)
    i = np.arange(64)
    z = np.sin(1.231 * i)[:, None]
    mmd = [
        v3._compute_full_adjustment_balance_diagnostics(
            z,
            ["x"],
            arm,
            np.full(64, 0.5),
            max_mmd_n=32,
        )["balance_rbf_mmd2_z"]
        for arm in (i % 2, 1 - i % 2)
    ]
    paired = [
        v3._compute_full_adjustment_balance_diagnostics(
            z,
            ["x"],
            arm,
            np.full(64, 0.5),
            max_mmd_n=32,
            symmetric_cap=True,
        )["balance_rbf_mmd2_z"]
        for arm in (i % 2, 1 - i % 2)
    ]
    np.testing.assert_allclose(paired[0], paired[1], atol=1e-12)
    return {
        "pre_aipw": out["pre_aipw"],
        "after_offset": translated,
        "previous_mmd_z": mmd,
        "mmd_z": paired,
    }


def aggregation():
    records = [
        {
            "group": "toy",
            "law": k,
            "comparable": True,
            "reference_loss": 1.0,
            "candidate_loss": 1.0 + d,
            "delta_loss": d,
        }
        for k, deltas in (("a", [-0.2, 0.2]), ("b", [-0.3, 0.3, 0.3]))
        for d in deltas
    ]
    summary = endpoint(records, {"toy"}, "loss")
    np.testing.assert_allclose(summary["delta"], 0.05)
    np.testing.assert_allclose(summary["conditional_mcse"], np.sqrt(0.08) / 2)
    records[0]["comparable"] = False
    partial = endpoint(records, {"toy"}, "loss")
    assert not partial["complete"] and partial["conditional_mcse"] is None
    np.testing.assert_allclose(partial["delta"], 0.15)
    return "verified"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fit",
        action="store_true",
        help="Also run the slower artificial tabular RMST example",
    )
    include_fit = parser.parse_args().fit
    checks = [
        target_checks,
        continuous_units,
        weight_mass,
        rare_outcome,
        tied_rmst,
        empirical_bounds,
        diagnostic_checks,
        aggregation,
    ]
    if include_fit:
        checks.append(rmst_fit_check)
    print(json.dumps({fn.__name__: fn() for fn in checks}, indent=2, allow_nan=False))
