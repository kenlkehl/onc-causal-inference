"""Focused tests for R8A-5 cross-modal interaction balancing in fit_calibrated_riesz_sl_arm."""
from __future__ import annotations

from functools import partial
from itertools import product

import numpy as np
import pytest
from scipy.special import expit

from oci.swarm_pipeline.encounter_splits import NestedEncounters
from oci.swarm_pipeline.round3_components import (
    CalibrationFolds,
    SentenceSetSplit,
    _build_cross_modal_riesz_blocks,
    fit_calibrated_riesz_sl_arm,
)
from oci.swarm_pipeline.schema import PatientEncounter, PatientHistory
from oci.swarm_pipeline.unified_v3 import (
    _canonical_col_keys,
    _honest_tmle_ate_and_ci,
    _marginal_relevance_scores,
    _solve_simplex_slsqp,
)

_CK_FN = partial(_canonical_col_keys, sign_canonicalize=True)


def _astra_history(sign: int) -> PatientHistory:
    settings = "DDCDCDD" if sign > 0 else "DCDDDCD"
    visits = tuple(
        PatientEncounter(day, setting)
        for day, setting in zip((-70, -45, -35, -29, -20, -5, -1), settings, strict=True)
    )
    return PatientHistory(encounters=visits)


def _run_astra_probe_design(
    *,
    copy_text: bool,
    distract: bool,
    oracle: bool,
    include_cross: bool,
) -> dict[str, float]:
    outer, inner, x, t, draw = np.array(
        list(product(range(5), range(3), (-1, 1), (-1, 1), range(4)))
    ).T
    s = x * t
    a = (draw < 2 + s).astype(np.float64)
    blank = np.zeros(len(s), dtype=np.float64)
    histories = tuple(_astra_history(int(v)) for v in x)
    view = NestedEncounters(histories, "sequence")
    sentences = SentenceSetSplit(
        np.eye(2), tuple((int(v > 0),) for v in t), ((),) * len(s), len(s), 2, True
    )
    noise = np.random.default_rng(4501).standard_normal((len(s), 32))
    e = 0.5 + (0.25 * s if oracle else blank)

    def pair(rows: np.ndarray, hold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        src, tgt = view.pair(rows, hold)
        left, right = [src.values], [tgt.values]
        if copy_text:
            left.append(t[rows, None].astype(np.float64))
            right.append(t[hold, None].astype(np.float64))
        if distract:
            left.append(noise[rows])
            right.append(noise[hold])
        return np.hstack(left), np.hstack(right)

    alpha = np.full((2, len(a)), np.nan, dtype=np.float64)
    w_cross_list: list[float] = []
    for k in np.unique(outer):
        tr, va = np.flatnonzero(outer != k), np.flatnonzero(outer == k)
        train, test = pair(tr, va)
        for arm, p in enumerate((1.0 - e, e)):
            al_va, _, w_dict, _ = fit_calibrated_riesz_sl_arm(
                train,
                test,
                p[tr],
                p[va],
                (a[tr] == arm).astype(np.float64),
                inner[tr],
                eta_clip=0.015,
                solve_simplex_fn=_solve_simplex_slsqp,
                marg_scores_fn=_marginal_relevance_scores,
                canonical_keys_fn=_CK_FN,
                sent_tr=sentences.slice_rows(tr),
                sent_va=sentences.slice_rows(va),
                feature_pair=lambda rows, hold, tr=tr: pair(tr[rows], tr[hold]),
                ind_va=(a[va] == arm).astype(np.float64),
                include_cross_modal_interactions=include_cross,
            )
            alpha[arm, va] = al_va
            w_cross_list.append(w_dict.get("riesz_cal_cross", 0.0))

    assert np.all(np.isfinite(alpha))
    res = _honest_tmle_ate_and_ci(
        a,
        s.astype(np.float64),
        e,
        blank,
        blank,
        outer,
        outcome_type="continuous",
        eta_clip=0.015,
        alpha0_oof=alpha[0],
        alpha1_oof=alpha[1],
        relative_continuous=True,
        v35_enhanced=True,
    )
    h = alpha * np.stack((1.0 - a, a))
    w = h / h.sum(axis=1, keepdims=True)
    gaps = (w - 1.0 / len(a)) @ np.column_stack((x, t, s))
    mass = float(np.max(np.abs(h.mean(axis=1) - 1.0)))
    mains = float(np.max(np.abs(gaps[:, :2])))
    point = float(gaps[1, 2] - gaps[0, 2])
    ess0 = float((h[0].sum() ** 2) / np.sum(h[0] ** 2))
    ess1 = float((h[1].sum() ** 2) / np.sum(h[1] ** 2))
    np.testing.assert_allclose(res["ate"], point, atol=1e-12)
    return {
        "mass": mass,
        "mains": mains,
        "point": point,
        "ess_min": min(ess0, ess1),
        "w_cross_mean": float(np.mean(w_cross_list)),
    }


def test_astra_balance_probe_clean_and_noisy_cross_modal_null() -> None:
    """Astra balance.md invented null: S = X*T with zero marginal scores, clean and +32 noise."""
    clean_base = _run_astra_probe_design(copy_text=False, distract=False, oracle=False, include_cross=False)
    clean_cross = _run_astra_probe_design(copy_text=False, distract=False, oracle=False, include_cross=True)
    assert abs(clean_base["point"] - 1.0) < 1e-6
    assert abs(clean_cross["point"]) < 0.10
    assert clean_cross["mass"] < 0.01
    assert clean_cross["mains"] < 0.01
    assert clean_cross["ess_min"] >= 80.0
    assert clean_cross["w_cross_mean"] > 0.50

    noisy_sent_base = _run_astra_probe_design(copy_text=False, distract=True, oracle=False, include_cross=False)
    noisy_sent_cross = _run_astra_probe_design(copy_text=False, distract=True, oracle=False, include_cross=True)
    assert abs(noisy_sent_base["point"] - 1.0) < 0.05
    assert abs(noisy_sent_cross["point"]) < 0.25
    assert noisy_sent_cross["mass"] < 0.05
    assert noisy_sent_cross["ess_min"] >= 80.0
    assert noisy_sent_cross["w_cross_mean"] > 0.50

    noisy_compact_base = _run_astra_probe_design(copy_text=True, distract=True, oracle=False, include_cross=False)
    noisy_compact_cross = _run_astra_probe_design(copy_text=True, distract=True, oracle=False, include_cross=True)
    assert abs(noisy_compact_base["point"] - 1.0) < 0.05
    assert abs(noisy_compact_cross["point"]) < 0.25
    assert noisy_compact_cross["ess_min"] >= 80.0

    # Oracle anchor remains well-behaved without degrading bias or ESS
    oracle_base = _run_astra_probe_design(copy_text=True, distract=True, oracle=True, include_cross=False)
    oracle_cross = _run_astra_probe_design(copy_text=True, distract=True, oracle=True, include_cross=True)
    assert abs(oracle_cross["point"]) < 0.08
    assert oracle_cross["ess_min"] >= 0.90 * oracle_base["ess_min"]


def _make_daily_function_data(
    seed: int,
    *,
    scenario: str,
    n: int = 450,
    n_noise_struct: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, SentenceSetSplit, np.ndarray]:
    rng = np.random.default_rng(seed)
    outer = np.arange(n, dtype=np.int64) % 5
    inner = (np.arange(n, dtype=np.int64) // 5) % 3
    o_bin = (rng.random(n) < 0.45).astype(np.float64)
    z_cont = rng.normal(size=n)
    n_note = (rng.random(n) < expit(-0.5 + 0.6 * o_bin - 0.3 * z_cont)).astype(np.float64)
    x_noise = rng.normal(size=(n, n_noise_struct))
    X = np.column_stack([o_bin, z_cont, x_noise])

    d_emb = 8
    embeds = np.eye(d_emb, dtype=np.float64)
    pat_all = []
    for i in range(n):
        sents = [0 if n_note[i] > 0.5 else 1]
        extra = rng.choice(np.arange(2, d_emb), size=2, replace=False)
        sents.extend(int(c) for c in extra)
        pat_all.append(tuple(sorted(set(sents))))
    sent = SentenceSetSplit(embeds, tuple(pat_all), ((),) * n, n, d_emb, True)

    if scenario == "daily_fn_shrunk":
        logit_e = 0.6 * (o_bin - 0.45) + 0.5 * z_cont + 0.6 * (n_note - 0.4) + 1.4 * (n_note * z_cont)
        a = (rng.random(n) < expit(logit_e)).astype(np.float64)
        mu = 0.7 * o_bin + 0.8 * z_cont + 0.7 * n_note + 1.4 * (n_note * z_cont)
        q = 0.7 * o_bin + 0.8 * z_cont + 0.7 * n_note + 0.34 * 1.4 * (n_note * z_cont)
        e_anc = expit(0.55 * (o_bin - 0.45) + 0.45 * z_cont + 0.55 * (n_note - 0.4) + 0.05 * 1.4 * (n_note * z_cont))
    elif scenario == "daily_fn_flat":
        logit_e = 0.6 * (o_bin - 0.45) + 0.5 * z_cont + 0.6 * (n_note - 0.4) + 1.4 * (n_note * z_cont)
        a = (rng.random(n) < expit(logit_e)).astype(np.float64)
        mu = 0.7 * o_bin + 0.8 * z_cont + 0.7 * n_note + 1.4 * (n_note * z_cont)
        q = 0.7 * o_bin + 0.8 * z_cont + 0.7 * n_note + 0.34 * 1.4 * (n_note * z_cont)
        e_anc = np.full(n, 0.5, dtype=np.float64)
    elif scenario == "pure_additive":
        a = (rng.random(n) < expit(0.7 * (o_bin - 0.45) + 0.6 * z_cont + 0.7 * (n_note - 0.4))).astype(np.float64)
        mu = 0.8 * o_bin + 0.8 * z_cont + 0.8 * n_note
        q = 0.5 * mu
        e_anc = expit(0.4 * (o_bin - 0.45) + 0.35 * z_cont + 0.4 * (n_note - 0.4))
    elif scenario == "pure_noise":
        a = (rng.random(n) < 0.5).astype(np.float64)
        mu = 1.0 * (n_note * z_cont)
        q = np.zeros(n, dtype=np.float64)
        e_anc = np.full(n, 0.5, dtype=np.float64)
    else:
        raise ValueError(scenario)

    return X, a, e_anc, mu, q, outer, inner, sent, n_note * z_cont


def _eval_cross_modal_scenario(scenario: str, seeds: tuple[int, ...]) -> tuple[dict[str, float], dict[str, float]]:
    base_metrics: list[tuple[float, float, float]] = []
    new_metrics: list[tuple[float, float, float, float]] = []

    for seed in seeds:
        X, a, e_anc, mu, q, outer, inner, sent, nz = _make_daily_function_data(seed, scenario=scenario)
        n = len(a)
        al_base = np.full((2, n), np.nan, dtype=np.float64)
        al_new = np.full((2, n), np.nan, dtype=np.float64)
        w_cross_vals: list[float] = []
        for k in np.unique(outer):
            tr, va = np.flatnonzero(outer != k), np.flatnonzero(outer == k)
            for arm, p in enumerate((1.0 - e_anc, e_anc)):
                ab, *_ = fit_calibrated_riesz_sl_arm(
                    X[tr],
                    X[va],
                    p[tr],
                    p[va],
                    (a[tr] == arm).astype(np.float64),
                    inner[tr],
                    eta_clip=0.015,
                    solve_simplex_fn=_solve_simplex_slsqp,
                    marg_scores_fn=_marginal_relevance_scores,
                    canonical_keys_fn=_CK_FN,
                    sent_tr=sent.slice_rows(tr),
                    sent_va=sent.slice_rows(va),
                    ind_va=(a[va] == arm).astype(np.float64),
                    include_cross_modal_interactions=False,
                )
                an, _, wn_dict, _ = fit_calibrated_riesz_sl_arm(
                    X[tr],
                    X[va],
                    p[tr],
                    p[va],
                    (a[tr] == arm).astype(np.float64),
                    inner[tr],
                    eta_clip=0.015,
                    solve_simplex_fn=_solve_simplex_slsqp,
                    marg_scores_fn=_marginal_relevance_scores,
                    canonical_keys_fn=_CK_FN,
                    sent_tr=sent.slice_rows(tr),
                    sent_va=sent.slice_rows(va),
                    ind_va=(a[va] == arm).astype(np.float64),
                    include_cross_modal_interactions=True,
                )
                al_base[arm, va] = ab
                al_new[arm, va] = an
                w_cross_vals.append(wn_dict["riesz_cal_cross"])

        def _summ(al: np.ndarray) -> tuple[float, float, float]:
            h = al * np.stack((1.0 - a, a))
            w = h / h.sum(axis=1, keepdims=True)
            bias = abs(float((w[1] - w[0]) @ (mu - q)))
            nz_gap = abs(float((w[1] - w[0]) @ nz))
            ess0 = float((h[0].sum() ** 2) / np.sum(h[0] ** 2))
            ess1 = float((h[1].sum() ** 2) / np.sum(h[1] ** 2))
            return bias, nz_gap, min(ess0, ess1)

        base_metrics.append(_summ(al_base))
        b_n, g_n, e_n = _summ(al_new)
        new_metrics.append((b_n, g_n, e_n, float(np.mean(w_cross_vals))))

    mb = np.mean(base_metrics, axis=0)
    mn = np.mean(new_metrics, axis=0)
    return (
        {"abs_bias": float(mb[0]), "abs_nz_gap": float(mb[1]), "ess_min": float(mb[2])},
        {"abs_bias": float(mn[0]), "abs_nz_gap": float(mn[1]), "ess_min": float(mn[2]), "w_cross": float(mn[3])},
    )


def test_daily_function_like_cross_modal_null_reduces_bias_without_ess_collapse() -> None:
    """Synthetic (O, N, Z, N*Z) continuous null: reduces residual N*Z bias while keeping healthy ESS."""
    b_shr, n_shr = _eval_cross_modal_scenario("daily_fn_shrunk", seeds=(2026, 2027, 2028))
    assert n_shr["abs_bias"] < 0.78 * b_shr["abs_bias"]
    assert n_shr["abs_nz_gap"] < 0.78 * b_shr["abs_nz_gap"]
    assert n_shr["ess_min"] >= 0.75 * b_shr["ess_min"]
    assert n_shr["w_cross"] > 0.25

    b_flt, n_flt = _eval_cross_modal_scenario("daily_fn_flat", seeds=(2026, 2027, 2028))
    assert n_flt["abs_bias"] < 0.78 * b_flt["abs_bias"]
    assert n_flt["abs_nz_gap"] < 0.78 * b_flt["abs_nz_gap"]
    assert n_flt["ess_min"] >= 0.75 * b_flt["ess_min"]
    assert n_flt["w_cross"] > 0.25


def test_pure_additive_and_pure_noise_controls_preserve_ess_and_null_error() -> None:
    """Controls with zero cross-modal confounding must not degrade ESS or inflate null bias."""
    b_add, n_add = _eval_cross_modal_scenario("pure_additive", seeds=(2026, 2027, 2028))
    assert n_add["abs_bias"] <= b_add["abs_bias"] + 0.02
    assert n_add["ess_min"] >= 0.95 * b_add["ess_min"]
    assert n_add["w_cross"] < 0.20

    b_noi, n_noi = _eval_cross_modal_scenario("pure_noise", seeds=(2026, 2027, 2028))
    assert n_noi["abs_bias"] <= b_noi["abs_bias"] + 0.02
    assert n_noi["ess_min"] >= 0.95 * b_noi["ess_min"]
    assert n_noi["w_cross"] < 0.20


def _make_invariance_fixture(seed: int = 8501, n_tr: int = 180, n_va: int = 36) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, SentenceSetSplit, SentenceSetSplit
]:
    rng = np.random.default_rng(seed)
    n = n_tr + n_va
    x0 = rng.choice([-1.0, 1.0], size=n)
    x1 = rng.normal(size=n)
    x_noise = rng.normal(size=(n, 16))
    X = np.column_stack([x0, x1, x_noise])
    t_sign = rng.choice([-1, 1], size=n)
    embeds = np.eye(4, dtype=np.float64)
    pat_all = tuple(
        (0, 2) if (t_sign[i] > 0 and i % 3 == 0)
        else (0,) if t_sign[i] > 0
        else (1, 3) if i % 4 == 0
        else (1,)
        for i in range(n)
    )
    sent_all = SentenceSetSplit(embeds, pat_all, ((),) * n, n, 4, True)
    e_true = np.clip(expit(0.4 * x1 + 1.1 * x0 * t_sign), 0.1, 0.9)
    e_anc = np.clip(expit(0.35 * x1), 0.1, 0.9)
    a = (rng.random(n) < e_true).astype(np.float64)
    return (
        X[:n_tr],
        X[n_tr:],
        e_anc[:n_tr],
        e_anc[n_tr:],
        a[:n_tr],
        a[n_tr:],
        sent_all.slice_rows(np.arange(n_tr)),
        sent_all.slice_rows(np.arange(n_tr, n)),
    )


@pytest.mark.parametrize("m_in", [2, 3, 5])
def test_strict_inner_fold_isolation_with_cross_modal_enabled(m_in: int) -> None:
    """Exact 0.000e+00 inner-fold holdout isolation (Check 10 verbatim) across M_in in {2, 3, 5}."""
    X_tr, X_va, e_tr, e_va, A_tr, A_va, s_tr, s_va = _make_invariance_fixture(seed=8500 + m_in)
    in_f = np.arange(len(A_tr), dtype=np.int64) % m_in
    e_mj = {m: (np.where(in_f != m)[0], e_tr[in_f != m]) for m in range(m_in)}
    eta_mj = {m: 0.02 + 0.001 * m for m in range(m_in)}

    sub_cal: dict[int, CalibrationFolds] = {}
    for m in range(m_in):
        itr = np.where(in_f != m)[0]
        sf = np.arange(len(itr), dtype=np.int64) % 2
        sub_cal[m] = CalibrationFolds(
            folds=sf,
            training={k: e_tr[itr][sf != k] for k in (0, 1)},
            clip={k: 0.02 + 0.0005 * k for k in (0, 1)},
        )

    _, al_in_base, w_base, _ = fit_calibrated_riesz_sl_arm(
        X_tr,
        X_va,
        e_tr,
        e_va,
        A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va,
        e_arm_mj_by_fold=e_mj,
        eta_clip_by_fold=eta_mj,
        sub_calibration=sub_cal,
        ind_va=A_va,
        include_cross_modal_interactions=True,
    )
    assert w_base["riesz_cal_cross"] > 0.0

    # Flip held-out inner fold 0 treatment AND change full-tr eta_clip & fold-0 anchor
    A_flip = A_tr.copy()
    A_flip[in_f == 0] = 1.0 - A_flip[in_f == 0]
    _, al_in_flip, _, _ = fit_calibrated_riesz_sl_arm(
        X_tr,
        X_va,
        e_tr,
        e_va,
        A_flip,
        in_f,
        eta_clip=0.05,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va,
        e_arm_mj_by_fold=e_mj,
        eta_clip_by_fold=eta_mj,
        sub_calibration=sub_cal,
        ind_va=A_va,
        include_cross_modal_interactions=True,
    )
    max_diff = float(np.max(np.abs(al_in_base[in_f == 0] - al_in_flip[in_f == 0])))
    assert max_diff == 0.0


def test_mirror_symmetry_query_independence_column_permutation_and_default_parity() -> None:
    """Verify A <-> 1-A mirror symmetry, eval batch independence, col-perm invariance, and False parity."""
    X_tr, X_va, e_tr, e_va, A_tr, A_va, s_tr, s_va = _make_invariance_fixture(seed=8511)
    in_f = np.arange(len(A_tr), dtype=np.int64) % 3
    e_mj_1 = {m: (np.where(in_f != m)[0], e_tr[in_f != m]) for m in (0, 1, 2)}
    e_mj_0 = {m: (np.where(in_f != m)[0], 1.0 - e_tr[in_f != m]) for m in (0, 1, 2)}

    # 1. Exact default False bit-exact parity vs omitted argument
    al_va_om, al_in_om, w_om, ess_om = fit_calibrated_riesz_sl_arm(
        X_tr,
        X_va,
        e_tr,
        e_va,
        A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va,
        e_arm_mj_by_fold=e_mj_1,
        ind_va=A_va,
    )
    al_va_f, al_in_f, w_f, ess_f = fit_calibrated_riesz_sl_arm(
        X_tr,
        X_va,
        e_tr,
        e_va,
        A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va,
        e_arm_mj_by_fold=e_mj_1,
        ind_va=A_va,
        include_cross_modal_interactions=False,
    )
    assert set(w_om.keys()) == {"riesz_sl_inv", "riesz_cal_temp", "riesz_cal_lin", "riesz_cal_rkhs"}
    assert w_om == w_f and ess_om == ess_f
    np.testing.assert_array_equal(al_va_om, al_va_f)
    np.testing.assert_array_equal(al_in_om, al_in_f)

    # 2. Exact A <-> 1-A mirror symmetry: alpha0(A, e) == alpha1(1 - A, 1 - e)
    al0_orig_va, al0_orig_in, w0_orig, ess0_orig = fit_calibrated_riesz_sl_arm(
        X_tr,
        X_va,
        1.0 - e_tr,
        1.0 - e_va,
        1.0 - A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va,
        e_arm_mj_by_fold=e_mj_0,
        ind_va=1.0 - A_va,
        include_cross_modal_interactions=True,
    )
    # Swapped dataset: A' = 1 - A, e' = 1 - e -> arm 1 uses (e', A')
    al1_swap_va, al1_swap_in, w1_swap, ess1_swap = fit_calibrated_riesz_sl_arm(
        X_tr,
        X_va,
        1.0 - e_tr,
        1.0 - e_va,
        1.0 - A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va,
        e_arm_mj_by_fold=e_mj_0,
        ind_va=1.0 - A_va,
        include_cross_modal_interactions=True,
    )
    # Double-complement check (1 - (1 - x) roundoff resilience)
    al1_orig_va, al1_orig_in, w1_orig, ess1_orig = fit_calibrated_riesz_sl_arm(
        X_tr,
        X_va,
        e_tr,
        e_va,
        A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va,
        e_arm_mj_by_fold=e_mj_1,
        ind_va=A_va,
        include_cross_modal_interactions=True,
    )
    al0_swap_va, al0_swap_in, w0_swap, ess0_swap = fit_calibrated_riesz_sl_arm(
        X_tr,
        X_va,
        1.0 - (1.0 - e_tr),
        1.0 - (1.0 - e_va),
        1.0 - (1.0 - A_tr),
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va,
        e_arm_mj_by_fold={m: (idx, 1.0 - arr) for m, (idx, arr) in e_mj_0.items()},
        ind_va=1.0 - (1.0 - A_va),
        include_cross_modal_interactions=True,
    )
    assert w1_orig["riesz_cal_cross"] > 0.0 and w0_orig["riesz_cal_cross"] > 0.0
    np.testing.assert_allclose(al0_orig_va, al1_swap_va, atol=1e-12, rtol=0)
    np.testing.assert_allclose(al0_orig_in, al1_swap_in, atol=1e-12, rtol=0)
    np.testing.assert_allclose(al1_orig_va, al0_swap_va, atol=1e-10, rtol=0)
    np.testing.assert_allclose(al1_orig_in, al0_swap_in, atol=1e-10, rtol=0)
    assert abs(ess0_orig - ess1_swap) < 1e-12
    assert abs(ess1_orig - ess0_swap) < 1e-10
    for k_w in w1_orig:
        assert abs(w1_orig[k_w] - w0_swap[k_w]) < 1e-10

    # 3. Exact 0.000e+00 query/eval batch independence
    idx_q = np.array([3], dtype=np.int64)
    al_single, _, _, _ = fit_calibrated_riesz_sl_arm(
        X_tr,
        X_va[idx_q],
        e_tr,
        e_va[idx_q],
        A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va.slice_rows(idx_q),
        e_arm_mj_by_fold=e_mj_1,
        include_cross_modal_interactions=True,
    )
    assert float(np.max(np.abs(al_single - al1_orig_va[idx_q]))) == 0.0

    # 4. Exact column-permutation invariance:
    #    (a) Bit-exact 0.0 on _build_cross_modal_riesz_blocks (both with canonical_keys_fn and None fallback)
    from oci.swarm_pipeline.round3_components import fit_transform_sentence_set_blocks

    st_t, [st_v], _ = fit_transform_sentence_set_blocks(s_tr, [s_va], max_rank_all=16, max_rank_novel=0)
    perm_c = np.random.default_rng(77).permutation(X_tr.shape[1])
    for ck in (_CK_FN, None):
        r1 = _build_cross_modal_riesz_blocks(
            X_tr, X_va, st_t, st_v, A_tr, e_tr=e_tr, marg_scores_fn=_marginal_relevance_scores, canonical_keys_fn=ck
        )
        r2 = _build_cross_modal_riesz_blocks(
            X_tr[:, perm_c], X_va[:, perm_c], st_t, st_v, A_tr, e_tr=e_tr,
            marg_scores_fn=_marginal_relevance_scores, canonical_keys_fn=ck,
        )
        assert r1[2] > 0 and r1[2] == r2[2] and r1[5] == r2[5]
        for arr_a, arr_b in zip((r1[0], r1[1], r1[3], r1[4]), (r2[0], r2[1], r2[3], r2[4]), strict=True):
            np.testing.assert_array_equal(arr_a, arr_b)

    #    (b) End-to-end fit_calibrated_riesz_sl_arm: exact 0.0 for p > 24 (where _standardize_and_build_rkhs
    #        also canonicalizes Z_lin) and < 1e-6 for p <= 24 (L-BFGS-B ftol on unpermuted Z_lin).
    rng_p = np.random.default_rng(123)
    X_tr30 = np.hstack([X_tr, rng_p.normal(size=(len(X_tr), 12))])
    X_va30 = np.hstack([X_va, rng_p.normal(size=(len(X_va), 12))])
    perm_30 = rng_p.permutation(X_tr30.shape[1])
    al30_a_va, al30_a_in, w30_a, _ = fit_calibrated_riesz_sl_arm(
        X_tr30,
        X_va30,
        e_tr,
        e_va,
        A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va,
        e_arm_mj_by_fold=e_mj_1,
        include_cross_modal_interactions=True,
    )
    al30_b_va, al30_b_in, w30_b, _ = fit_calibrated_riesz_sl_arm(
        X_tr30[:, perm_30],
        X_va30[:, perm_30],
        e_tr,
        e_va,
        A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va,
        e_arm_mj_by_fold=e_mj_1,
        include_cross_modal_interactions=True,
    )
    np.testing.assert_array_equal(al30_a_va, al30_b_va)
    np.testing.assert_array_equal(al30_a_in, al30_b_in)
    assert w30_a == w30_b

    al_a_va, al_a_in, w_a, _ = fit_calibrated_riesz_sl_arm(
        X_tr,
        X_va,
        e_tr,
        e_va,
        A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va,
        e_arm_mj_by_fold=e_mj_1,
        include_cross_modal_interactions=True,
    )
    al_b_va, al_b_in, w_b, _ = fit_calibrated_riesz_sl_arm(
        X_tr[:, perm_c],
        X_va[:, perm_c],
        e_tr,
        e_va,
        A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va,
        e_arm_mj_by_fold=e_mj_1,
        include_cross_modal_interactions=True,
    )
    np.testing.assert_allclose(al_a_va, al_b_va, atol=1e-9, rtol=0)
    np.testing.assert_allclose(al_a_in, al_b_in, atol=1e-6, rtol=0)
    for k_w in w_a:
        assert abs(w_a[k_w] - w_b[k_w]) < 1e-6


def test_training_row_permutation_and_edge_cases() -> None:
    """Row-order stability, orthogonalization against asymmetric binary main effects, and edge safety."""
    X_tr, X_va, e_tr, e_va, A_tr, A_va, s_tr, s_va = _make_invariance_fixture(seed=8522)
    in_f = np.arange(len(A_tr), dtype=np.int64) % 3
    perm_r = np.random.default_rng(91).permutation(len(A_tr))
    e_mj = {m: (np.where(in_f != m)[0], e_tr[in_f != m]) for m in (0, 1, 2)}
    in_f_p = in_f[perm_r]
    e_mj_p = {m: (np.where(in_f_p != m)[0], e_tr[perm_r][in_f_p != m]) for m in (0, 1, 2)}

    al_va_1, al_in_1, w_1, _ = fit_calibrated_riesz_sl_arm(
        X_tr,
        X_va,
        e_tr,
        e_va,
        A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va,
        e_arm_mj_by_fold=e_mj,
        include_cross_modal_interactions=True,
    )
    al_va_2, al_in_2, w_2, _ = fit_calibrated_riesz_sl_arm(
        X_tr[perm_r],
        X_va,
        e_tr[perm_r],
        e_va,
        A_tr[perm_r],
        in_f_p,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr.slice_rows(perm_r),
        sent_va=s_va,
        e_arm_mj_by_fold=e_mj_p,
        include_cross_modal_interactions=True,
    )
    np.testing.assert_allclose(al_va_1, al_va_2, atol=1e-7, rtol=0)
    np.testing.assert_allclose(al_in_1[perm_r], al_in_2, atol=1e-7, rtol=0)
    for k_w in w_1:
        assert abs(w_1[k_w] - w_2[k_w]) < 1e-6

    # Asymmetric binary main effect duplicated across structured & sentence axes must NOT fake an interaction
    rng = np.random.default_rng(8523)
    n_b = 200
    n_bin = (rng.random(n_b) < 0.25).astype(np.float64)
    a_bin = (rng.random(n_b) < np.where(n_bin > 0.5, 0.85, 0.15)).astype(np.float64)
    st_bin = (n_bin - np.mean(n_bin))[:, None]
    _, _, n_foc, _, _, n_brd = _build_cross_modal_riesz_blocks(
        n_bin[:, None],
        n_bin[:10, None],
        st_bin,
        st_bin[:10],
        a_bin,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
    )
    assert n_foc == 0 and n_brd == 0

    # Non-finite values, extreme 1e±300 / 1e-200 scaling (zero RuntimeWarning!), empty eval, small-n, and inactive/None sent
    import warnings

    X_bad = X_tr.copy()
    X_bad[0, 0] = np.nan
    X_bad[1, 1] = np.inf
    X_bad[2, 2] = -np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        al_bad, al_bad_in, w_bad, _ = fit_calibrated_riesz_sl_arm(
            X_bad,
            X_va,
            e_tr,
            e_va,
            A_tr,
            in_f,
            eta_clip=0.02,
            solve_simplex_fn=_solve_simplex_slsqp,
            marg_scores_fn=_marginal_relevance_scores,
            canonical_keys_fn=_CK_FN,
            sent_tr=s_tr,
            sent_va=s_va,
            include_cross_modal_interactions=True,
        )
    assert np.all(np.isfinite(al_bad)) and np.all(np.isfinite(al_bad_in))
    assert abs(sum(w_bad.values()) - 1.0) < 1e-9

    # Extreme 1e+300 and 1e-200 column scaling in _build_cross_modal_riesz_blocks: scale-invariant & zero RuntimeWarning
    from oci.swarm_pipeline.round3_components import fit_transform_sentence_set_blocks

    st_tr_e, [st_va_e], _ = fit_transform_sentence_set_blocks(s_tr, [s_va], max_rank_all=16, max_rank_novel=0)
    scales = np.ones(X_tr.shape[1], dtype=np.float64)
    scales[0] = 1e300
    scales[1] = 1e-200
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r_ref = _build_cross_modal_riesz_blocks(
            X_tr, X_va, st_tr_e, st_va_e, A_tr, e_tr=e_tr,
            marg_scores_fn=_marginal_relevance_scores, canonical_keys_fn=_CK_FN,
        )
        r_ext = _build_cross_modal_riesz_blocks(
            X_tr * scales[None, :], X_va * scales[None, :], st_tr_e, st_va_e, A_tr, e_tr=e_tr,
            marg_scores_fn=_marginal_relevance_scores, canonical_keys_fn=_CK_FN,
        )
    assert r_ref[2] > 0 and r_ref[2] == r_ext[2] and r_ref[5] == r_ext[5]
    for arr_a, arr_b in zip((r_ref[0], r_ref[1], r_ref[3], r_ref[4]), (r_ext[0], r_ext[1], r_ext[3], r_ext[4]), strict=True):
        np.testing.assert_allclose(arr_a, arr_b, atol=1e-12, rtol=0)

    # Small-n fallback returns consistent 5-key dict with riesz_sl_inv == 1.0
    al_sm, _, w_sm, _ = fit_calibrated_riesz_sl_arm(
        X_tr[:30],
        X_va[:5],
        e_tr[:30],
        e_va[:5],
        A_tr[:30],
        in_f[:30],
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr.slice_rows(np.arange(30)),
        sent_va=s_va.slice_rows(np.arange(5)),
        include_cross_modal_interactions=True,
    )
    assert w_sm["riesz_sl_inv"] == 1.0 and w_sm["riesz_cal_cross"] == 0.0
    assert np.all(np.isfinite(al_sm))

    # Inactive / None sent_tr matches include_cross_modal_interactions=False bit-exact
    al_ns_f, al_ns_in_f, _, _ = fit_calibrated_riesz_sl_arm(
        X_tr,
        X_va,
        e_tr,
        e_va,
        A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=None,
        sent_va=None,
        include_cross_modal_interactions=False,
    )
    al_ns_t, al_ns_in_t, w_ns_t, _ = fit_calibrated_riesz_sl_arm(
        X_tr,
        X_va,
        e_tr,
        e_va,
        A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=None,
        sent_va=None,
        include_cross_modal_interactions=True,
    )
    assert w_ns_t["riesz_cal_cross"] == 0.0
    np.testing.assert_array_equal(al_ns_f, al_ns_t)
    np.testing.assert_array_equal(al_ns_in_f, al_ns_in_t)

    # Empty X_va (0 eval rows) and empty X_tr (0 columns) do not crash
    al_ev0, _, _, _ = fit_calibrated_riesz_sl_arm(
        X_tr,
        X_va[:0],
        e_tr,
        e_va[:0],
        A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va.slice_rows(np.zeros(0, dtype=np.int64)),
        include_cross_modal_interactions=True,
    )
    assert al_ev0.shape == (0,)
    al_p0, _, w_p0, _ = fit_calibrated_riesz_sl_arm(
        X_tr[:, :0],
        X_va[:, :0],
        e_tr,
        e_va,
        A_tr,
        in_f,
        eta_clip=0.02,
        solve_simplex_fn=_solve_simplex_slsqp,
        marg_scores_fn=_marginal_relevance_scores,
        canonical_keys_fn=_CK_FN,
        sent_tr=s_tr,
        sent_va=s_va,
        include_cross_modal_interactions=True,
    )
    assert np.all(np.isfinite(al_p0)) and w_p0["riesz_cal_cross"] == 0.0


def test_y_affine_and_treatment_shift_invariance_with_cross_modal_weights() -> None:
    """Cross-modal Riesz weights are strictly (X, A)-only -> exact Y -> aY+b and Y -> Y+cA equivariance."""
    X, a, e_anc, mu, _, outer, inner, sent, _ = _make_daily_function_data(2029, scenario="daily_fn_shrunk", n=300)
    n = len(a)
    alpha = np.full((2, n), np.nan, dtype=np.float64)
    for k in np.unique(outer):
        tr, va = np.flatnonzero(outer != k), np.flatnonzero(outer == k)
        for arm, p in enumerate((1.0 - e_anc, e_anc)):
            alpha[arm, va], *_ = fit_calibrated_riesz_sl_arm(
                X[tr],
                X[va],
                p[tr],
                p[va],
                (a[tr] == arm).astype(np.float64),
                inner[tr],
                eta_clip=0.015,
                solve_simplex_fn=_solve_simplex_slsqp,
                marg_scores_fn=_marginal_relevance_scores,
                canonical_keys_fn=_CK_FN,
                sent_tr=sent.slice_rows(tr),
                sent_va=sent.slice_rows(va),
                include_cross_modal_interactions=True,
            )
    rng = np.random.default_rng(8530)
    y0 = mu + rng.normal(scale=0.5, size=n)
    q0 = np.zeros(n, dtype=np.float64)
    r_base = _honest_tmle_ate_and_ci(
        a, y0, e_anc, q0, q0, outer, outcome_type="continuous", eta_clip=0.015,
        alpha0_oof=alpha[0], alpha1_oof=alpha[1], relative_continuous=True, v35_enhanced=True,
    )
    r_aff = _honest_tmle_ate_and_ci(
        a, 3.5 * y0 - 7.0, e_anc, q0, q0, outer, outcome_type="continuous", eta_clip=0.015,
        alpha0_oof=alpha[0], alpha1_oof=alpha[1], relative_continuous=True, v35_enhanced=True,
    )
    r_sh = _honest_tmle_ate_and_ci(
        a, y0 + 2.25 * a, e_anc, q0, q0, outer, outcome_type="continuous", eta_clip=0.015,
        alpha0_oof=alpha[0], alpha1_oof=alpha[1], relative_continuous=True, v35_enhanced=True,
    )
    np.testing.assert_allclose(r_aff["ate"], 3.5 * r_base["ate"], atol=1e-11)
    np.testing.assert_allclose(r_sh["ate"], r_base["ate"] + 2.25, atol=1e-11)
