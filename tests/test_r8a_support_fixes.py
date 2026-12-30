"""Regression and invariance tests for R8A-1 and R8A-4 support fixes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from oci.swarm_pipeline import followup_support as fs
from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import FactualStudy, PatientEncounter, PatientHistory


# ---------------------------------------------------------------------------
# R8A-1: Calibrated auto-discovered 1d_lowcard RMST follow-up support
# ---------------------------------------------------------------------------


def test_r8a1_mcar_g25_30_pure_noise_binary_columns_zero_fp_and_zero_qflags():
    """MCAR RMST with G(H)=0.25 and 30 pure-noise binary columns: 0/20 FP and 0 query flags."""
    H = 365.0
    n = 400
    n_q = 40
    a = np.tile([0, 1], n // 2).astype(np.int8)
    lam_c = float(-np.log(0.25))

    for p_col in (0.15, 0.08):
        n_fail = 0
        n_qflags = 0
        for sd in range(20):
            rng = np.random.default_rng(2000 + int(p_col * 1000) + sd)
            X = (rng.random((n, 30)) < p_col).astype(np.float64)
            Xq = (rng.random((n_q, 30)) < p_col).astype(np.float64)
            T = rng.exponential(scale=2.0, size=n)
            C = rng.exponential(scale=1.0 / lam_c, size=n)
            t = np.minimum(np.minimum(T, C), 1.0)
            ev = ((T <= C) & (T < 1.0)).astype(np.int8)
            d = u._check_conditional_rmst_support_and_bounds(
                X, a, t, ev, horizon=H, seed=sd, Z_q=Xq, v35_enhanced=True
            )
            if d["support_failed"]:
                n_fail += 1
            n_qflags += int(d["n_followup_unsupported_queries"])
        assert n_fail == 0, f"False withholdings ({n_fail}/20) at p_col={p_col}"
        assert n_qflags == 0, f"False query flags ({n_qflags}) at p_col={p_col}"


def test_r8a1_lethal_mortality_after_early_censoring_not_falsely_withheld():
    """Auto-discovered 1d stratum with early censoring followed by 100% mortality (g_l > 0.08) -> 0 FP."""
    H = 365.0
    n = 400
    a = np.tile([0, 1], n // 2).astype(np.int8)
    j = np.arange(n) // 2
    grp = (j < 40).astype(np.float64)  # 40 per arm (20% of population)
    t = np.ones(n, dtype=np.float64)
    ev = np.zeros(n, dtype=np.int8)
    # In arm 1, grp==1: 12 early dropouts at 0.40H, then ALL 28 survivors die at 0.85H.
    # n_risk_l == 0, n_ef_l == 12, S_KM(0.85H) == 0, G_KM(H-) = 28/40 = 0.70 >= 0.08!
    c_mask = (a == 1) & (j < 12)
    d_mask = (a == 1) & (j >= 12) & (j < 40)
    t[c_mask] = 0.40
    ev[c_mask] = 0
    t[d_mask] = 0.85
    ev[d_mask] = 1
    d = u._check_conditional_rmst_support_and_bounds(
        grp[:, None],
        a,
        t,
        ev,
        horizon=H,
        seed=0,
        Z_q=np.array([[0.0], [1.0]]),
        v35_enhanced=True,
    )
    assert not d["support_failed"]
    assert d["n_followup_unsupported_queries"] == 0


def test_r8a1_true_exhaustion_recalled_and_swap_symmetric():
    """True auto-discovered 1d follow-up exhaustion still fails cleanly with swap symmetry."""
    H = 100.0
    n = 200
    a = np.tile([0, 1], n // 2).astype(np.int8)
    grp = ((np.arange(n) // 2) < 15).astype(np.float64)  # 15% of population
    t = np.where((a == 1) & (grp == 1.0), 0.45, 1.0)
    ev = np.zeros(n, dtype=np.int8)
    Xq = np.array([[0.0], [1.0]])

    d0 = u._check_conditional_rmst_support_and_bounds(
        grp[:, None], a, t, ev, horizon=H, seed=0, Z_q=Xq, v35_enhanced=True
    )
    d1 = u._check_conditional_rmst_support_and_bounds(
        grp[:, None], (1 - a).astype(np.int8), t, ev, horizon=H, seed=0, Z_q=Xq, v35_enhanced=True
    )
    assert d0["support_failed"] and d1["support_failed"]
    assert d0["followup_unsupported_query_mask"] == [False, True]
    assert d1["followup_unsupported_query_mask"] == [False, True]
    assert d0["max_supported_horizon_by_arm"]["arm1"] == pytest.approx(45.0)
    assert d1["max_supported_horizon_by_arm"]["arm0"] == pytest.approx(45.0)


def test_r8a1_union_auto_discovered_strata_withhold_and_flag_queries():
    """Two disjoint auto-discovered strata (<1.5%H each, >=1.5%H union) withhold and flag queries."""
    H = 100.0
    n = 400
    a = np.tile([0, 1], n // 2).astype(np.int8)
    j = np.arange(n) // 2
    # Stratum 1: j in [0, 12) (6% pop, censored at 0.80H -> 1.2%H impact < 1.5%H)
    # Stratum 2: j in [12, 24) (6% pop, censored at 0.80H -> 1.2%H impact < 1.5%H)
    # Union impact = 2.4%H >= 1.5%H!
    s = np.where(j < 12, 1.0, np.where(j < 24, 2.0, 0.0))
    t = np.where((a == 1) & (s > 0), 0.80, 1.0)
    ev = np.zeros(n, dtype=np.int8)
    Xq = np.array([[0.0], [1.0], [2.0]])
    d = u._check_conditional_rmst_support_and_bounds(
        s[:, None], a, t, ev, horizon=H, seed=0, Z_q=Xq, v35_enhanced=True
    )
    assert d["support_failed"]
    assert d["followup_unsupported_query_mask"] == [False, True, True]
    assert any(fl["trigger"] == "union_target_population_impact" for fl in d["failed_leaves"])


# ---------------------------------------------------------------------------
# R8A-4a: _direct_support_codes zero-level float jitter tolerance
# ---------------------------------------------------------------------------


def test_r8a4a_direct_support_codes_zero_jitter_and_boundary():
    """1-ULP & affine round-trip jitter on 0.0 achieves 100% recall while preserving 1e-8 / 1e-20."""
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    eps = np.finfo(np.float64).eps
    affine = (((x + 0.1) * 0.3) - 0.03) / 0.3
    jittered_zero = np.array([0.0, eps / 2.0, -eps / 2.0, eps, -eps, 2.0 * eps, -2.0 * eps, 4.0 * eps])
    codes, q_affine = u._direct_support_codes(x, affine)
    assert q_affine.tolist() == codes.tolist()
    _, q_zero = u._direct_support_codes(x, jittered_zero)
    assert q_zero.tolist() == [0] * len(jittered_zero)

    # Beyond 4*eps around zero is still rejected
    _, q_far = u._direct_support_codes(x, np.array([1e-12, 1e-14, 10.0 * eps, -10.0 * eps]))
    assert q_far.tolist() == [-1, -1, -1, -1]

    # Critical boundary preservation: levels={0.0, 1e-8, 1.0, nan}, query 1e-20 -> -1
    x_small = np.array([0.0, 1e-8, 1.0, np.nan], dtype=np.float64)
    _, q_small = u._direct_support_codes(x_small, np.array([1e-20, -1e-20, 2e-9, 1e-24, -1e-24]))
    assert q_small.tolist() == [-1, -1, -1, 0, 0]

    # Only finite level is 0.0 (plus NaN): no nonzero separation -> no tolerance around 0.0
    x_only0 = np.array([0.0, np.nan], dtype=np.float64)
    _, q_only0 = u._direct_support_codes(x_only0, np.array([0.0, np.nan, 1e-16, -1e-16]))
    assert q_only0.tolist() == [0, 1, -1, -1]

    # Distinct tiny levels near 0.0 are NEVER merged
    x_close = np.array([0.0, 1e-16, 1.0], dtype=np.float64)
    c_close, q_close = u._direct_support_codes(x_close, np.array([0.0, 1e-16, 5e-17]))
    assert len(np.unique(c_close)) == 3
    assert q_close.tolist() == [0, 1, -1]

    # Extreme values stay clean under np.errstate(all="raise")
    with np.errstate(all="raise"):
        _, q_i64 = u._direct_support_codes(
            np.array([np.iinfo(np.int64).min, 0], dtype=np.int64),
            np.array([0.0, 1e-16, 1.0], dtype=np.float64),
        )
        assert q_i64.tolist() == [1, 1, -1]
        _, q_tiny = u._direct_support_codes(
            np.array([0.0, 1e-308], dtype=np.float64),
            np.array([0.0, 1e-308, 1e-300], dtype=np.float64),
        )
        assert q_tiny.tolist() == [0, 1, -1]


def test_r8a4a_rmst_followup_localizes_jittered_zero_level():
    """End-to-end conditional RMST check localizes 1-ULP jittered level 0.0 queries at 100% recall."""
    arm = np.repeat([0, 1], 30).astype(np.int8)
    col = np.tile([0.0, 1.0, 2.0], 20)
    q = col[:30].copy()
    q[q == 0.0] = 1.11e-16
    info = u._check_conditional_rmst_support_and_bounds(
        col[:, None],
        arm,
        np.where((arm == 1) & (col == 0.0), 0.35, 1.0),
        np.zeros(60, dtype=np.int8),
        horizon=90.0,
        Z_q=q[:, None],
        v35_enhanced=True,
    )
    assert info["support_failed"]
    assert info["followup_unsupported_query_mask"] == (col[:30] == 0.0).tolist()


# ---------------------------------------------------------------------------
# R8A-4b: followup_support._manual_design jitter, no np.empty, encounter_mode
# ---------------------------------------------------------------------------


def test_r8a4b_manual_design_jitter_and_no_np_empty():
    """Affine round-trip and 1-ULP jitter in _manual_design yield 0 false unknown_manual flags."""
    src = Path(fs.__file__).read_text(encoding="utf-8")
    assert "np.empty(" not in src

    # Empty/constant design returns zeros cleanly
    z0, u0 = fs._manual_design(np.ones((6, 2)), np.arange(4))
    assert z0.shape == (6, 0) and u0.shape == (6, 0) and u0.dtype == bool

    # {0.0, 1.0, 2.0} and {7.0, 95.0, -25.0} under affine round-trip + 1-ULP jitter on 0.0
    train_vals = np.column_stack(
        [
            np.tile([0.0, 1.0, 2.0], 20),
            np.tile([7.0, 95.0, -25.0], 20),
            np.tile([0.0, 1.0], 30),
        ]
    )
    q_exact = np.array(
        [
            [0.0, 7.0, 0.0],
            [1.0, 95.0, 1.0],
            [2.0, -25.0, 0.0],
            [0.0, -25.0, 1.0],
        ],
        dtype=np.float64,
    )
    q_affine = (((q_exact + 0.1) * 0.3) - 0.03) / 0.3
    q_affine[0, 0] = 1.11e-16
    q_affine[3, 0] = -1.11e-16
    q_affine[0, 2] = 2.22e-16

    train = np.arange(len(train_vals))
    z_ref, u_ref = fs._manual_design(np.vstack([train_vals, q_exact]), train)
    z_jit, u_jit = fs._manual_design(np.vstack([train_vals, q_affine]), train)
    assert not u_jit.any()
    np.testing.assert_allclose(z_jit, z_ref, atol=0.0, rtol=0.0)

    # Genuinely unseen levels, 1e-20 vs 1e-8 boundary, and ambiguous midpoints stay unknown
    one = 1.0
    mid = np.nextafter(one, 2.0)
    other = np.nextafter(mid, 2.0)
    x_edge = np.tile([one, other, 0.0, 1e-8], 10)[:, None]
    q_edge = np.array([[mid], [1e-20], [2e-9], [1.0 + 1e-7], [99.0]])
    _, u_edge = fs._manual_design(np.vstack([x_edge, q_edge]), np.arange(len(x_edge)))
    assert not u_edge[: len(x_edge)].any()
    assert u_edge[len(x_edge) :].all()


def _encounter_history(has_code: bool, *, coded: bool = True) -> PatientHistory:
    codes = ("Z99.1", "I10") if has_code else ("I10",)
    return PatientHistory(
        encounters=(
            PatientEncounter(-45.0, "clinic", codes if coded else None, ("99213",)),
            PatientEncounter(-10.0, "clinic", codes if coded else None, ("99213",)),
        )
    )


def _encounter_rmst_study(*, wall: bool = True, seed: int = 0) -> FactualStudy:
    rng = np.random.default_rng(seed)
    n = 480
    j = np.arange(n)
    a = (j % 2).astype(np.int8)
    has_wall_code = (j // 2) % 3 == 1  # 1/3 of cohort has encounter code Z99.1
    if wall:
        lost = (a == 1) & has_wall_code
        t = np.where(lost, 0.5, 1.0)
        ev = np.zeros(n, dtype=np.int8)
    else:
        # Identifiable sparse follow-up: smooth exponential censoring with G(H) >= 0.25 everywhere
        T = rng.exponential(scale=1.8, size=n)
        rate_c = np.where((a == 1) & has_wall_code, 1.1, 0.4)
        C = rng.exponential(scale=1.0 / rate_c, size=n)
        t = np.minimum(np.minimum(T, C), 1.0)
        ev = ((T <= C) & (T < 1.0)).astype(np.int8)

    h_ctx = tuple(_encounter_history(bool(flag)) for flag in has_wall_code)
    h_q = (
        _encounter_history(False),
        _encounter_history(True),
        PatientHistory(encounters=None),  # unseen missing feed state
        PatientHistory(encounters=()),  # unseen empty feed state
        _encounter_history(False, coded=False),  # unseen missing ICD channel
    )
    return FactualStudy(
        "enc_rmst",
        "rmst",
        "multimodal",
        a,
        t,
        len(h_q),
        X_manual_ctx=None,
        X_manual_q=None,
        histories_ctx=h_ctx,
        histories_q=h_q,
        event_indicator_ctx=ev,
        event_time_ctx=t,
        rmst_horizon=1.0,
    )


def test_r8a4b_followup_support_encounter_wall_detection_unseen_feed_and_invariances(monkeypatch):
    """followup_support with encounter_mode='bag' detects encounter wall, brackets unseen feeds, and preserves invariances."""
    s = _encounter_rmst_study(wall=True, seed=0)
    folds = u._swap_symmetric_folds(s.A_ctx, 5, seed=17)

    # Off mode sees no features -> inactive
    res_off = fs.screen_followup_support(
        s, s.A_ctx, s.event_time_ctx, s.event_indicator_ctx, folds=folds, encounter_mode="off"
    )
    assert not res_off.hits
    assert res_off.diagnostics["fallback_reason"] == "no_varying_manual_or_phrase_features"

    # Bag mode fits strictly on f.train per fold (verify zero valid/query contact!)
    ctx_ids = {id(h): idx for idx, h in enumerate(s.histories_ctx)}
    seen_train_sets: list[frozenset[int]] = []
    orig_fit = fs.fit_encounter_features

    def _spy_fit(train_h, *, mode):
        seen_train_sets.append(frozenset(ctx_ids[id(h)] for h in train_h))
        return orig_fit(train_h, mode=mode)

    monkeypatch.setattr(fs, "fit_encounter_features", _spy_fit)
    res_bag = fs.screen_followup_support(
        s, s.A_ctx, s.event_time_ctx, s.event_indicator_ctx, folds=folds, encounter_mode="bag"
    )
    monkeypatch.undo()

    assert len(seen_train_sets) == 5
    for k, train_set in enumerate(seen_train_sets):
        expected = frozenset(np.flatnonzero(folds != k).tolist())
        assert train_set == expected

    # Detects the encounter-driven wall on arm 1 and localizes/brackets queries accurately!
    assert len(res_bag.hits) == 1
    hit, mask = res_bag.hits[0]
    assert hit["arm"] == 1
    assert hit["adjusted_timing_p"] < 0.05
    expected_group = (np.arange(s.n_ctx) // 2) % 3 == 1
    np.testing.assert_array_equal(mask, expected_group)
    # q0: coded non-wall -> False
    # q1: coded wall -> True (localized)
    # q2: unseen missing feed -> True (ambiguous)
    # q3: unseen empty feed -> True (ambiguous)
    # q4: unseen missing ICD channel -> True (ambiguous)
    assert res_bag.warning.tolist() == [False, True, True, True, True]
    assert res_bag.diagnostics["query_localized"] == [False, True, False, False, False]
    assert res_bag.diagnostics["query_ambiguous"] == [False, False, True, True, True]
    assert res_bag.diagnostics["n_queries_unknown_encounter_any_fold"] == 3

    # Query-batch independence: singleton queries match batched queries identically
    for qi in range(s.n_q):
        s_one = replace(s, n_q=1, histories_q=(s.histories_q[qi],))
        r_one = fs.screen_followup_support(
            s_one, s.A_ctx, s.event_time_ctx, s.event_indicator_ctx, folds=folds, encounter_mode="bag"
        )
        assert r_one.hits[0][0] == hit
        assert r_one.warning.tolist() == [res_bag.warning[qi]]
        assert r_one.diagnostics["query_localized"] == [res_bag.diagnostics["query_localized"][qi]]
        assert r_one.diagnostics["query_ambiguous"] == [res_bag.diagnostics["query_ambiguous"][qi]]

    # Treatment-swap symmetry: A <-> 1 - A mirrors arm with identical p-value & warnings
    a_swap = (1 - s.A_ctx).astype(np.int8)
    folds_swap = u._swap_symmetric_folds(a_swap, 5, seed=17)
    res_swap = fs.screen_followup_support(
        replace(s, A_ctx=a_swap),
        a_swap,
        s.event_time_ctx,
        s.event_indicator_ctx,
        folds=folds_swap,
        encounter_mode="bag",
    )
    assert len(res_swap.hits) == 1
    assert {**res_swap.hits[0][0], "arm": 1} == hit
    np.testing.assert_array_equal(res_swap.hits[0][1], mask)
    np.testing.assert_array_equal(res_swap.warning, res_bag.warning)
    assert res_swap.diagnostics["query_localized"] == res_bag.diagnostics["query_localized"]
    assert res_swap.diagnostics["query_ambiguous"] == res_bag.diagnostics["query_ambiguous"]


def test_r8a4b_followup_support_seen_missing_feed_not_marked_unknown():
    """When missing encounter feeds occur in training, missing-feed queries are NOT falsely marked unknown."""
    s = _encounter_rmst_study(wall=True, seed=1)
    h_ctx = list(s.histories_ctx)
    t = s.event_time_ctx.copy()
    # Make every 12th patient have missing encounter feed (observed in all 5 folds) and survive to H
    for i in range(0, len(h_ctx), 12):
        h_ctx[i] = PatientHistory(encounters=None)
        t[i] = 1.0
    s_seen = replace(
        s,
        histories_ctx=tuple(h_ctx),
        Y_ctx=t,
        event_time_ctx=t,
        histories_q=(
            _encounter_history(False),
            _encounter_history(True),
            PatientHistory(encounters=None),
            _encounter_history(False, coded=False),
        ),
        n_q=4,
    )
    folds = u._swap_symmetric_folds(s_seen.A_ctx, 5, seed=17)
    res = fs.screen_followup_support(
        s_seen, s_seen.A_ctx, s_seen.event_time_ctx, s_seen.event_indicator_ctx, folds=folds, encounter_mode="bag"
    )
    assert len(res.hits) == 1
    assert res.diagnostics["n_queries_unknown_encounter_any_fold"] == 1
    assert res.warning.tolist() == [False, True, False, True]
    assert res.diagnostics["query_localized"] == [False, True, False, False]
    assert res.diagnostics["query_ambiguous"] == [False, False, False, True]


def test_r8a4b_followup_support_encounter_sparse_followup_zero_fp():
    """Identifiable sparse encounter-associated follow-up produces 0/8 false positives in bag mode."""
    n_fp = 0
    for sd in range(8):
        s = _encounter_rmst_study(wall=False, seed=300 + sd)
        folds = u._swap_symmetric_folds(s.A_ctx, 5, seed=17)
        res = fs.screen_followup_support(
            s, s.A_ctx, s.event_time_ctx, s.event_indicator_ctx, folds=folds, encounter_mode="bag"
        )
        assert res.diagnostics["active"]
        if res.hits or res.warning.any():
            n_fp += 1
    assert n_fp == 0, f"False positives on identifiable sparse encounter follow-up: {n_fp}/8"


def test_r8a4b_pipeline_end_to_end_wiring_and_defaults():
    """Pipeline defaults unchanged; use_followup_support + encounter_mode='bag' wires cleanly and preserves 6-key schema."""
    import json

    default_est = u.UnifiedCausalPipelineV35.v35_base()
    assert default_est.encounter_mode == "off"
    assert default_est.encounter_rich_features is False
    assert default_est.use_wide_screen is False
    assert default_est.use_followup_support is False
    assert default_est.use_cross_modal_riesz is False

    s = _encounter_rmst_study(wall=True, seed=0)
    est = u.UnifiedCausalPipelineV35.v35_base(
        n_folds=5,
        n_fold_jobs=1,
        use_neural_text=False,
        use_neural_numeric=False,
        encounter_mode="bag",
        use_followup_support=True,
        cf_trees=8,
    )
    pred = est.fit_predict(s, seed=0)
    pred.validate(s.n_q, "rmst", horizon=1.0)
    assert pred.extra["point_estimate_withheld"]
    assert pred.extra["abstention_reason"] == "insufficient_conditional_followup_support"
    assert set(pred.extra["encounters"].keys()) == {
        "context",
        "query",
        "mode",
        "diagnostic_widths",
        "folds",
        "inactive_reason",
    }
    assert "unseen_encounter_feed_query_mask" not in pred.extra["encounters"]
    assert pred.extra["unseen_encounter_feed_query_mask"] == [False, False, True, True, False]
    json.dumps(pred.extra, allow_nan=False)
    fu = pred.extra["followup_support"]
    assert fu["encounter_mode"] == "bag"
    assert fu["n_hits"] == 1
    assert pred.extra["followup_unsupported_query_mask"] == [False, True, True, True, True]


def test_r8a_optin_plumbing_hooks_rich_encounters_unseen_mask_and_cross_modal_riesz():
    """Verify #700 opt-in hooks (encounter_rich_features, use_cross_modal_riesz, unseen_encounter_feed_query_mask)."""
    import json
    from oci.swarm_pipeline.neural_text import FrozenClinicalNoteEmbedder
    from oci.swarm_pipeline.schema import PatientNote

    rng = np.random.default_rng(700)
    n, n_q = 120, 8
    X = rng.normal(size=(n + n_q, 3))
    sign = (X[:, 0] > 0.0).astype(int)
    text_flag = (np.arange(n + n_q) % 2 == 0).astype(int)
    # Cross-modal confounding on sign * text_flag plus reporting-lag signal on available_day
    a = (rng.random(n) < 0.5 + 0.25 * (2 * sign[:n] - 1) * (2 * text_flag[:n] - 1)).astype(np.int8)
    y = (2 * sign[:n] - 1) * (2 * text_flag[:n] - 1) + 0.3 * a + rng.normal(0.0, 0.4, n)

    def _mk_hist(i: int, *, missing_feed: bool = False) -> PatientHistory:
        note = PatientNote(-5.0, "clinic", "acute flare noted." if text_flag[i] else "routine checkup stable.")
        if missing_feed:
            return PatientHistory(notes=(note,), encounters=None)
        avail = -2.0 if sign[i] else -10.0
        return PatientHistory(
            notes=(note,),
            encounters=(PatientEncounter(-10.0, "clinic", ("I10",), ("99213",), avail),),
        )

    h_ctx = tuple(_mk_hist(i) for i in range(n))
    h_q = tuple(_mk_hist(n + i, missing_feed=(i == 0)) for i in range(n_q))
    st = FactualStudy("hooks_probe", "continuous", "multimodal", a, y, n_q, X[:n], X[n:], histories_ctx=h_ctx, histories_q=h_q)

    def _toy_enc(texts):
        out = np.zeros((len(texts), 4), dtype=np.float32)
        for idx, txt in enumerate(texts):
            low = str(txt).lower()
            out[idx, 0] = 1.0 if "acute flare" in low else 0.0
            out[idx, 1] = 1.0 if "routine" in low else 0.0
            out[idx, 2] = 0.25
        return out

    emb = FrozenClinicalNoteEmbedder(
        model_name_or_path="toy", encode_fn=_toy_enc, encode_fn_id="toy_r8a_hooks", use_global_cache=False
    )

    # 1. Default encounter_mode="off" + use_cross_modal_riesz=False: no unseen mask, no riesz_cal_cross
    p_off = u.UnifiedCausalPipelineV35(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_text=True,
        note_embedder=emb,
        use_neural_numeric=False,
        encounter_mode="off",
        cf_trees=8,
    ).fit_predict(st, seed=0)
    p_off.validate(n_q, "continuous")
    assert "unseen_encounter_feed_query_mask" not in p_off.extra
    assert "riesz_cal_cross" not in p_off.extra["riesz_weights_arm0"]
    assert "riesz_cal_cross" not in p_off.extra["riesz_weights_arm1"]

    # 2. encounter_mode="presence" with rich=False vs rich=True: rich unlocks reporting-lag features
    p_plain = u.UnifiedCausalPipelineV35(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_text=False,
        use_neural_numeric=False,
        encounter_mode="presence",
        encounter_rich_features=False,
        cf_trees=8,
    ).fit_predict(st, seed=0)
    p_rich = u.UnifiedCausalPipelineV35(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_text=False,
        use_neural_numeric=False,
        encounter_mode="presence",
        encounter_rich_features=True,
        cf_trees=8,
    ).fit_predict(st, seed=0)
    for pred in (p_plain, p_rich):
        assert set(pred.extra["encounters"].keys()) == {
            "context",
            "query",
            "mode",
            "diagnostic_widths",
            "folds",
            "inactive_reason",
        }
        assert pred.extra["unseen_encounter_feed_query_mask"] == [True] + [False] * (n_q - 1)
        json.dumps(pred.extra, allow_nan=False)
    # Plain presence ignores available_day -> 0 varying presence features; rich presence captures lag!
    assert p_plain.extra["encounters"]["diagnostic_widths"]["presence"] == 0
    assert p_rich.extra["encounters"]["diagnostic_widths"]["presence"] > 0

    # 3. use_cross_modal_riesz=True activates riesz_cal_cross in Riesz SuperLearner weights
    p_cross = u.UnifiedCausalPipelineV35(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_text=True,
        note_embedder=emb,
        use_neural_numeric=False,
        encounter_mode="off",
        use_cross_modal_riesz=True,
        cf_trees=8,
    ).fit_predict(st, seed=0)
    p_cross.validate(n_q, "continuous")
    assert "riesz_cal_cross" in p_cross.extra["riesz_weights_arm0"]
    assert "riesz_cal_cross" in p_cross.extra["riesz_weights_arm1"]

