"""Synthetic checks for the opt-in conditional RMST timing screen."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit

from oci.swarm_pipeline import followup_support as fs
from oci.swarm_pipeline import unified_v3 as uv
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote


def _history(word):
    return PatientHistory(notes=(PatientNote(-2, "visit", word),))


def _joint_fixture():
    n = 400
    j = np.arange(n)
    a = j % 2
    x = (j // 2) % 2
    phrase = (j // 4) % 2
    words = ("rose. lily.", "oak. elm.", "unfamiliar.")
    lost = (a == 1) & (x == 1) & (phrase == 1)
    t = np.where(lost, 0.5, 1.0)
    return FactualStudy(
        "study",
        "rmst",
        "multimodal",
        a,
        t,
        6,
        x[:, None].astype(float),
        np.array([0, 0, 1, 1, 0, 1], float)[:, None],
        histories_ctx=tuple(_history(words[i]) for i in phrase),
        histories_q=tuple(_history(words[i]) for i in (0, 1, 0, 1, 2, 2)),
        event_indicator_ctx=np.zeros(n, dtype=np.int8),
        rmst_horizon=1.0,
    )


def _control(kind, seed, n=800):
    """Independent synthetic controls and abrupt changes, with no benchmark imports."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 5))
    z = x[:, 0] > 0
    a = rng.binomial(1, 0.08 + 0.84 * expit(2.5 * x[:, 1] - 1.2 * x[:, 2]))
    arm_group = z & (a == 1)
    event_rate = np.exp(-1.3 + 0.4 * x[:, 2] + 0.7 * z)
    death = rng.exponential(1 / event_rate)
    hazard = np.where(arm_group, 2.3, 0.25)
    shape = np.where(z, 4.0, 1.0)
    if kind == "mortality":
        death[arm_group] = rng.uniform(0.05, 0.45, arm_group.sum())
    elif kind == "mixture":
        # A noisy mixture of censoring rates and shapes across patients.
        hazard = np.where(arm_group, 4.0, 0.1) * np.exp(rng.normal(0, 0.6, n))
        shape = rng.uniform(0.6, 4, n)
    elif kind == "steep":
        shape[arm_group] = 40.0
        hazard[arm_group] = 2.3
    c = (rng.exponential(size=n) / hazard) ** (1.0 / shape)
    if kind in ("supported_spike", "sparse_spike", "abrupt", "accelerating"):
        retained = {
            "supported_spike": 0.25,
            "sparse_spike": 0.05,
            "abrupt": 0.0,
            "accelerating": 0.05,
        }[kind]
        affected = arm_group & (rng.random(n) >= retained)
        c[affected] = 0.65 + rng.uniform(-0.02, 0.02, affected.sum())
        if kind == "accelerating":
            c[affected] = 0.62 * rng.exponential(size=affected.sum()) ** (1.0 / 20.0)
        c[arm_group & ~affected] = 2.0
    t = np.minimum(death, c)
    return FactualStudy(
        "study",
        "rmst",
        "tabular_only",
        a,
        t,
        200,
        x,
        rng.normal(size=(200, 5)),
        event_indicator_ctx=(death <= c).astype(np.int8),
        rmst_horizon=1.0,
    )


def _screen(study):
    study.validate()
    return fs.screen_followup_support(
        study,
        study.A_ctx,
        study.event_time_ctx / study.rmst_horizon,
        study.event_indicator_ctx,
        folds=uv._swap_symmetric_folds(study.A_ctx, 5, 17),
    )


def test_conditional_one_sided_timing_and_score_ties():
    assert fs._timing_p(np.array([0.7]), 1.0) == pytest.approx(1 - 0.7**4)
    early = np.arange(1, 51) / 100
    late = np.linspace(0.97, 0.99, 50)
    assert fs._timing_p(early, 1.0) > 0.9
    assert fs._timing_p(late, 1.0) * fs._MULTIPLICITY < 0.05
    assert fs._timing_p(early, 1.0) == pytest.approx(fs._timing_p(365 * early, 365))
    withdrawn = np.arange(20) < 16
    p = np.full(20, 0.9)
    # The first 16 rows are pure only if a tie is split by row order.
    assert fs._core(p, withdrawn, ~withdrawn) is None


def test_joint_trigger_unknown_notes_and_query_isolation():
    s = _joint_fixture()
    digest = s.input_digest()
    result = _screen(s)
    assert s.input_digest() == digest
    assert result.hits and result.diagnostics["withdrawal_ties"]
    assert result.diagnostics["family_size"] == 2 * len(fs._LANDMARKS)
    assert all(h["arm"] == 1 for h, _ in result.hits)
    np.testing.assert_array_equal(
        result.warning, [False, False, False, True, False, True]
    )
    assert result.diagnostics["query_ambiguous"] == [False] * 5 + [True]
    singleton = replace(
        s,
        n_q=1,
        X_manual_q=s.X_manual_q[-1:],
        histories_q=s.histories_q[-1:],
    )
    single = _screen(singleton)
    assert single.warning.tolist() == [True]
    assert single.diagnostics["query_ambiguous"] == [True]
    assert [hit for hit, _ in result.hits] == [hit for hit, _ in single.hits]


def test_swap_scale_coding_and_post_horizon_invariance():
    s = _joint_fixture()
    r = _screen(s)
    t = np.where(s.Y_ctx == 1, 2.0, s.Y_ctx) * 365
    changed = replace(
        s,
        A_ctx=1 - s.A_ctx,
        Y_ctx=t,
        event_time_ctx=t,
        rmst_horizon=365,
        event_indicator_ctx=(t > 365).astype(np.int8),
        X_manual_ctx=4.0 - 8.0 * s.X_manual_ctx,
        X_manual_q=4.0 - 8.0 * s.X_manual_q,
    )
    other = _screen(changed)
    assert len(other.hits) == len(r.hits) > 0
    np.testing.assert_array_equal(other.warning, r.warning)
    for (hit, mask), (ref, rows) in zip(other.hits, r.hits):
        np.testing.assert_array_equal(mask, rows)
        assert hit["arm"] == 1 - ref["arm"]
        assert hit["adjusted_timing_p"] == pytest.approx(ref["adjusted_timing_p"])
        assert hit["t_supported_eff"] == pytest.approx(365 * ref["t_supported_eff"])


@pytest.mark.parametrize("kind", ["smooth", "mixture", "mortality", "supported_spike"])
def test_supported_controls(kind):
    r = _screen(_control(kind, seed=0))
    assert r.diagnostics["active"]
    assert not r.hits
    assert not r.warning.any()


def test_withdrawal_screen_is_opt_in_and_preserves_bound_for_every_row():
    assert not uv.UnifiedCausalPipelineV35().use_followup_support
    s = _joint_fixture()
    screen = _screen(s)
    baseline = uv._check_conditional_rmst_support_and_bounds(
        None,
        s.A_ctx,
        s.Y_ctx,
        s.event_indicator_ctx,
        horizon=1,
        Z_q=np.zeros((s.n_q, 0)),
    )
    assert not baseline["support_failed"]
    assert "followup_support" not in baseline
    result = uv._check_conditional_rmst_support_and_bounds(
        None,
        s.A_ctx,
        s.Y_ctx,
        s.event_indicator_ctx,
        horizon=1,
        Z_q=np.zeros((s.n_q, 0)),
        followup_screen=screen,
    )
    assert result["conditional_failed"]
    assert result["followup_unsupported_query_mask"] == screen.warning.tolist()
    assert result["followup_support"]["query_ambiguous"] == [False] * 5 + [True]
    assert result["max_supported_horizon_by_arm"] == {"arm0": 1.0, "arm1": 0.5}
    # Multiple landmarks can see the same truncation. Count each patient's
    # missing restricted time at most once in the population diagnostic.
    assert result["union_pop_unid_rmst_impact_by_arm"]["arm1"] == pytest.approx(0.125)
    b = result["identification_bounds"]
    assert b["method"] == "assumption_free_manski_rmst"
    assert b["manski_ate_bound"] == pytest.approx([-0.5625, 0.5])


def test_no_withdrawals_or_no_covariates():
    s = _joint_fixture()
    resolved = replace(s, event_indicator_ctx=np.ones(s.n_ctx, dtype=np.int8))
    assert _screen(resolved).diagnostics["fallback_reason"] == "too_few_withdrawals"
    constant = replace(
        s,
        histories_ctx=None,
        histories_q=None,
        modality="tabular_only",
        X_manual_ctx=np.zeros_like(s.X_manual_ctx),
        X_manual_q=np.zeros_like(s.X_manual_q),
    )
    diag = _screen(constant).diagnostics
    assert diag["fallback_reason"] == "no_varying_manual_or_phrase_features"


def test_mortality_can_exhaust_risk_after_a_real_censoring_spike():
    j = np.arange(400)
    a = j % 2
    x = (j // 2) % 2
    group = (a == 1) & (x == 1)
    died = group & (j >= 80)
    # Twenty withdrawals at the landmark, then 80 observed deaths before the
    # next landmark. No one remains, but most left because of death.
    t = np.where(died, 0.53, np.where(group, 0.5, 1.0))
    s = FactualStudy(
        "study",
        "rmst",
        "tabular_only",
        a,
        t,
        2,
        x[:, None],
        np.array([[0], [1]]),
        event_indicator_ctx=died,
        rmst_horizon=1.0,
    )
    r = _screen(s)
    best = r.diagnostics["best_by_arm"]["arm1"]
    assert best["n_at_risk_after_landmark"] == 0
    assert best["adjusted_timing_p"] < 0.05
    assert best["censor_survival_at_landmark"] == pytest.approx(0.8)
    assert not r.hits and not r.warning.any()


def test_nonconvergence_skips_the_whole_candidate(monkeypatch):
    def fail(*args):
        raise fs._Nonconvergence()

    monkeypatch.setattr(fs, "_ridge", fail)
    r = _screen(_joint_fixture())
    assert not r.hits and not r.warning.any()
    assert not r.diagnostics["active"]
    assert r.diagnostics["n_solver_failures"] > 0
    assert r.diagnostics["fallback_reason"] == "skipped_nonconverged_arm_landmarks"


def test_observed_tail_keeps_an_advisory_only():
    s = _joint_fixture()
    t = s.Y_ctx.copy()
    t[np.flatnonzero(t < 1.0)[0]] = 1.0
    s = replace(s, Y_ctx=t, event_time_ctx=t)
    screen = _screen(s)
    peak = screen.diagnostics["strongest_warning_by_arm"]["arm1"]
    assert peak["interior_n_resolved_after_landmark"] == 1
    assert not peak["withhold"]
    assert not screen.hits and not screen.warning.any()
    assert screen.diagnostics["query_advisory"] == [
        False,
        False,
        False,
        True,
        False,
        True,
    ]
    assert screen.diagnostics["n_advisory_queries"] == 2
    assert screen.diagnostics["n_warning_queries"] == 0
    d = uv._check_conditional_rmst_support_and_bounds(
        None,
        s.A_ctx,
        t,
        s.event_indicator_ctx,
        horizon=1.0,
        Z_q=np.zeros((s.n_q, 0)),
        followup_screen=screen,
    )
    assert not d["support_failed"]
    assert d["followup_unsupported_query_mask"] == screen.warning.tolist()
    assert (
        d["followup_support"]["query_advisory"] == screen.diagnostics["query_advisory"]
    )


def test_held_out_status_cannot_change_own_fold_scores():
    s = _joint_fixture()
    folds = uv._swap_symmetric_folds(s.A_ctx, 5, 17)
    data = fs._make_folds(s, folds)
    withdrawn = (s.A_ctx == 1) & (s.Y_ctx < 1.0)
    observed = (s.A_ctx == 1) & ~withdrawn
    before, _, _ = fs._scores(data, withdrawn, observed)
    hold = folds == 0
    after, _, _ = fs._scores(
        data, np.where(hold, observed, withdrawn), np.where(hold, withdrawn, observed)
    )
    np.testing.assert_array_equal(before[hold], after[hold])
    assert not np.array_equal(before[~hold], after[~hold])


def test_column_permutation_and_missingness_are_training_only():
    # A training column can vary by presence even when all values are zero.
    x = np.array([[0, 10], [np.nan, 20], [0, 30], [0, 40]], dtype=float)
    tr = np.arange(3)
    z = fs._structured(x, tr)
    assert z.shape == (4, 2)
    assert z[0, 1] != z[1, 1]
    np.testing.assert_allclose(fs._structured(x[:, ::-1], tr), z)
    x[-1] = [-2e6, np.nan]
    np.testing.assert_array_equal(fs._structured(x, tr)[tr], z[tr])


@pytest.mark.parametrize("swap", [False, True])
def test_unrelated_topic_cannot_resolve_missing_followup_axis(swap):
    s = _joint_fixture()
    side = ("blue. cyan.", "red. pink.")
    ctx = tuple(
        _history(h.notes[0].text + " " + side[(j // 8) % 2])
        for j, h in enumerate(s.histories_ctx)
    )
    s = replace(s, histories_ctx=ctx, A_ctx=1 - s.A_ctx if swap else s.A_ctx)
    original = _screen(s)
    # Missing the topic associated with withdrawal, but recording either
    # value of an unrelated topic. Include an unaffected manual stratum.
    extra = tuple(_history("unfamiliar. " + side[i]) for i in (0, 1, 0))
    mixed = replace(
        s,
        histories_q=s.histories_q + extra,
        n_q=s.n_q + len(extra),
        X_manual_q=np.vstack((s.X_manual_q, [[1.0], [1.0], [0.0]])),
    )
    r = _screen(mixed)
    assert r.diagnostics["phrase_axes_per_fold"] == [2] * 5
    assert r.warning[-3:].tolist() == [True, True, False]
    assert r.diagnostics["query_ambiguous"][-3:] == [True, True, False]
    assert r.diagnostics["n_queries_unfamiliar_any_fold"] == 2
    assert r.diagnostics["n_queries_partial_axes_any_fold"] == 7
    np.testing.assert_array_equal(r.warning[: s.n_q], original.warning)
    assert (
        r.diagnostics["query_ambiguous"][: s.n_q]
        == original.diagnostics["query_ambiguous"]
    )
    # Query-only uncertainty cannot alter a training decision or the bound.
    assert len(r.hits) == len(original.hits) == 1
    assert r.hits[0][0] == original.hits[0][0]
    assert r.hits[0][0]["arm"] == int(not swap)
    np.testing.assert_array_equal(r.hits[0][1], original.hits[0][1])
    for name in ("best_by_arm", "strongest_warning_by_arm", "n_timing_tests"):
        assert r.diagnostics[name] == original.diagnostics[name]
    check = uv._check_conditional_rmst_support_and_bounds(
        None,
        mixed.A_ctx,
        mixed.Y_ctx,
        mixed.event_indicator_ctx,
        horizon=1.0,
        Z_q=np.zeros((mixed.n_q, 0)),
        followup_screen=r,
    )
    assert check["followup_unsupported_query_mask"] == r.warning.tolist()
    bounds = [-0.5, 0.5625] if swap else [-0.5625, 0.5]
    assert check["identification_bounds"]["manski_ate_bound"] == pytest.approx(bounds)
    for indices in ([6], [8, 7, 7, 6, 0]):
        sub = _screen(
            replace(
                mixed,
                n_q=len(indices),
                histories_q=tuple(mixed.histories_q[i] for i in indices),
                X_manual_q=mixed.X_manual_q[indices],
            )
        )
        np.testing.assert_array_equal(sub.warning, r.warning[indices])
        np.testing.assert_array_equal(
            sub.diagnostics["query_ambiguous"],
            np.asarray(r.diagnostics["query_ambiguous"])[indices],
        )


def test_partial_query_holds_observed_axes_and_ranges_missing_sum(monkeypatch):
    s = _joint_fixture()
    s = replace(s, n_q=3, histories_q=s.histories_q[:3], X_manual_q=np.ones((3, 1)))

    def factors(train, evaluation, *, return_known, axis_known):
        assert return_known and axis_known
        # Two missing contributions cancel on every training row. Summing
        # their marginal extrema would produce an artificial spread.
        tr = np.tile([[3.0, 1.0, -1.0], [-3.0, -1.0, 1.0]], (len(train) // 2, 1))
        ev = np.tile([0.5, 1.0, -1.0], (len(evaluation), 1))
        known = np.ones_like(ev, dtype=bool)
        known[: -s.n_q, 1] = False
        known[-3, 1:] = False
        known[-2, 2] = False
        # A nonzero score from centering on an unobserved axis must not
        # contribute to a query. Keep the existing context representation.
        ev[~known] = 2.0
        return tr, ev, np.ones_like(tr, dtype=bool), known

    monkeypatch.setattr(fs, "fit_sentence_factors", factors)
    b = np.array([0.25, 2.0, 1.0, 1.0, 1.0])
    monkeypatch.setattr(fs, "_ridge", lambda x, y: b)
    data = fs._make_folds(s, np.arange(s.n_ctx) % 2)
    for fold in data:
        np.testing.assert_array_equal(fold.x_valid[:, -2], 2.0)
    withdrawn = s.Y_ctx < 1.0
    _, lo, hi = fs._scores(data, withdrawn, ~withdrawn)
    np.testing.assert_allclose(lo, expit([2.75, 2.75, 2.75]), rtol=0, atol=1e-10)
    np.testing.assert_allclose(hi, expit([2.75, 4.75, 2.75]), rtol=0, atol=1e-10)
