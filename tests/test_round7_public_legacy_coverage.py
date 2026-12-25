"""Public V3.5 regressions separated from tests that also load historical suites.

The December 21, F49-2, F49-3 and A0B-3 numerical examples retain their
original public inputs. D22-3 and the paired end-to-end follow-up checks use
new hand-built examples. The artifact and archive tests exercise the current
APIs only. No historical harness, generator or archived code is imported.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.special import expit

from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.neural_numeric import (
    canonicalize_note_units_text,
    parse_patient_numeric_mentions,
)
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote
from scripts.swarm import round7_factual as factual


def _tabular(folds=3):
    return u.UnifiedCausalPipelineV35(
        n_folds=folds,
        n_fold_jobs=1,
        neural_device="cpu",
        use_neural_text=False,
        use_neural_numeric=False,
        use_neural_mil=False,
    )


def _rmst(name, x, a, t, events, *, horizon=1.0, n_q=16):
    return FactualStudy(
        name,
        "rmst",
        "tabular_only",
        a,
        t,
        n_q,
        x,
        x[:n_q],
        event_time_ctx=t,
        event_indicator_ctx=events,
        rmst_horizon=horizon,
    )


@pytest.mark.parametrize("remaining", [6, 7, 10])
def test_risk_set_exhaustion_and_strict_json(remaining):
    """December 21 §7.1. Other strata still have survivors at the horizon."""
    a = np.tile([0, 1], 200)
    pair = np.arange(400) // 2
    group = pair < 100
    early = pair < 60
    censored = (a == 1) & group & ~early
    late = pair < 200 - remaining
    t = np.select([early, censored, group, late], [0.10, 0.20, 0.35, 0.99], 1.0)
    events = (group & ~censored) | (~group & late)
    study = _rmst("risk", group[:, None].astype(float), a, t, events)
    pred = _tabular(5).fit_predict(study, seed=0)
    pred.validate(16, "rmst", horizon=1.0)
    assert pred.extra["abstained"] is True
    json.dumps(pred.extra, allow_nan=False)


def _empty_arm(n, k, query):
    group = np.arange(n) < k
    a = np.where(group, 1, np.arange(n) % 2)
    y = group.astype(float)
    return FactualStudy(
        "positivity",
        "continuous",
        "tabular_only",
        a,
        y,
        len(query),
        y[:, None],
        np.asarray(query, dtype=float)[:, None],
    )


@pytest.mark.parametrize(("n", "k"), [(400, 14), (1000, 29)])
def test_positivity_cliff_uses_context_only(n, k):
    """December 21 §7.2. Removing every unsupported query cannot restore support."""
    est = _tabular(5)
    pred = est.fit_predict(_empty_arm(n, k, np.arange(16) < k), seed=0)
    pred.validate(16, "continuous")
    assert pred.extra["abstained"] is True
    assert pred.extra["overlap_ate_estimate"] is not None
    json.dumps(pred.extra, allow_nan=False)
    alone = est.fit_predict(_empty_arm(n, k, [0]), seed=0)
    assert alone.extra["abstained"] is True


@pytest.mark.parametrize("k", [12, 9])
def test_positivity_query_batch_invariance(k):
    """December 21 QA-1. A fixed supported query alone or with nine others."""
    est = _tabular()
    one = est.fit_predict(_empty_arm(1000, k, [0]), seed=0)
    ten = est.fit_predict(_empty_arm(1000, k, [0] + [1] * 9), seed=0)
    assert one.extra["abstained"] == ten.extra["abstained"]
    if not one.extra["abstained"]:
        assert one.ate == ten.ate
        assert abs(one.cate[0] - ten.cate[0]) < 1e-12


def test_exact_cell_sensitivity_bounds_do_not_depend_on_scale():
    """December 21 §7.3. Half the population has 0.01 unresolved time."""
    x = ((np.arange(1600)[:, None] // 100 >> np.arange(4)) & 1).astype(float)
    high = x.sum(axis=1) % 2 == 1
    a = np.arange(len(x)) % 100 < np.where(high, 55, 45)
    t = np.where(high, 0.99, 0.10)
    est = _tabular(5)
    bounds = []
    for scale in (1.0, 1e-7):
        study = _rmst("scale", x * scale, a, t, ~high)
        pred = est.fit_predict(study, seed=0)
        info = pred.extra["identification_bounds"]
        interval = info["exact_cell_standardized_sensitivity_bound"]
        assert interval is not None
        bounds.append(interval)
    np.testing.assert_allclose(bounds[0], [-0.005, 0.005], atol=1e-9, rtol=0)
    np.testing.assert_allclose(bounds[0], bounds[1], atol=1e-9, rtol=0)


def test_exact_post_horizon_invariance():
    """December 21 #214. Capping follow-up cannot alter the restricted outcome."""
    rng = np.random.default_rng(77)
    x = rng.normal(size=(160, 3))
    a = np.tile([0, 1], 80)
    t = np.clip(rng.exponential(scale=400.0, size=160), 5.0, 900.0)
    events = rng.random(160) < 0.75
    assert np.any(events & (t > 365.0))
    raw = _rmst("raw", x, a, t, events, horizon=365.0, n_q=12)
    capped = _rmst(
        "capped",
        x,
        a,
        np.minimum(t, 365.0),
        events & (t <= 365.0),
        horizon=365.0,
        n_q=12,
    )
    est = _tabular()
    left, right = (est.fit_predict(s, seed=0) for s in (raw, capped))
    assert left.ate == right.ate
    assert np.max(np.abs(left.cate - right.cate)) == 0.0


def test_slash_expansion_preserves_clinical_dates():
    """December 21 §7.4 and QA-2. Dates and paired measurements share slashes."""

    def mentions(text):
        history = PatientHistory(notes=(PatientNote(-1.0, "clinic", text),))
        return parse_patient_numeric_mentions(history)

    for raw in (
        "CT chest/abdomen/pelvis 03/20/2025",
        "CT chest/abdomen/pelvis 03/20/25",
        "CT chest/abdomen/pelvis dated 03/20/25",
        "CT chest/abdomen 3/20",
        "follow-up 3/20/2025",
        "return for f/u 3/20",
        "History of n/v 3/10",
        "MRI brain/spine 11/20",
        "MRI head/neck 11/20/25",
    ):
        assert canonicalize_note_units_text(raw) == raw
        assert mentions(raw) == [], raw
    assert canonicalize_note_units_text("AST/ALT 20/55 U/L") == "AST 20 U/L, ALT 55 U/L"
    assert canonicalize_note_units_text("Neutrophils/lymphocytes 22/32%") == (
        "Neutrophils 22 %, lymphocytes 32 %"
    )
    assert len(mentions(canonicalize_note_units_text("BP 120/80 mmHg"))) == 2


def _followup_example(*, limited, notes):
    """Paired arms and two equal groups. One fifth have early events.

    At the day-80 visit, one group loses all treated survivors in one
    version and only one quarter of treated survivors in the other.
    """
    a = np.tile([0, 1], 80)
    pair = np.arange(len(a)) // 2
    group = pair % 2 == 0
    within = pair // 2
    event = within % 5 == 0
    withdraw = group & (a == 1) & ~event
    if not limited:
        withdraw &= within % 4 == 0
    t = np.select([event, withdraw], [25.0, 80.0], 100.0)
    s = _rmst("followup", group[:, None].astype(float), a, t, event, horizon=100.0)
    if not notes:
        return s
    histories = tuple(
        PatientHistory(notes=(PatientNote(-4.0, "exam", text),))
        for text in np.where(group, "Routine exam. Count 18.", "Brief exam. Count 12.")
    )
    return replace(
        s,
        modality="multimodal",
        histories_ctx=histories,
        histories_q=histories[: s.n_q],
    )


def _neural(mil, mode):
    return u.UnifiedCausalPipelineV35(
        n_folds=5,
        n_fold_jobs=1,
        neural_device="cpu",
        use_neural_text=True,
        use_neural_numeric=True,
        use_neural_mil=mil,
        mil_mode="tier1_frozen",
        mil_integration_mode=mode,
    )


@pytest.mark.parametrize(
    ("mil", "mode", "replaces_text"),
    [
        (False, "superlearner", False),
        (True, "superlearner", False),
        (True, "superlearner_repr", False),
        (True, "concat_legacy", True),
    ],
)
def test_estimator_mil_text_policy(mil, mode, replaces_text):
    """D22-6. Check V3.5 routing directly, independent of the old report builder."""
    est = _neural(mil, mode)
    assert est.use_neural_mil is mil
    assert est.mil_integration_mode == mode
    assert est.mil_replace_note_embedder is replaces_text
    study = _followup_example(limited=True, notes=True)
    resolution = est._resolve_note_embedder_with_provenance(study)
    assert (resolution.fallback_reason == "replaced_by_neural_mil") is replaces_text
    if replaces_text:
        assert resolution.active is False


def test_encoder_invariant_rmst_support_and_worst_stratum():
    """D22-3. Capture the real gate on the two encoder paths before nuisance fits."""
    gate = u._check_conditional_rmst_support_and_bounds

    class Captured(Exception):
        pass

    def check(study, est):
        def capture(z, *args, **kwargs):
            decision = gate(z, *args, **kwargs)
            raise Captured(z.copy(), kwargs["block_slices"], decision)

        with (
            patch.object(u, "_check_conditional_rmst_support_and_bounds", capture),
            pytest.raises(Captured) as exc,
        ):
            est.fit_predict(study, seed=0)
        return exc.value.args

    limited = _followup_example(limited=True, notes=True)
    x, blocks, d = check(limited, _neural(False, "superlearner"))
    xm, mil_blocks, dm = check(limited, _neural(True, "concat_legacy"))
    assert x.shape == xm.shape and np.array_equal(x, xm)
    assert blocks == mil_blocks
    for decision in (d, dm):
        assert decision["support_failed"] is True
        assert decision["worst_observed_stratum"] is not None
    _, _, ok = check(_followup_example(limited=False, notes=True), _tabular())
    assert ok["support_failed"] is False
    assert ok["worst_observed_stratum"] is not None


@pytest.mark.parametrize("cutoff", [0.76, 0.85])
@pytest.mark.parametrize("many_survivors", [True, False])
def test_late_followup_materiality_under_arm_reversal(cutoff, many_survivors):
    """F49-2. Test both event rates at both late administrative cutoffs."""
    rng = np.random.default_rng(4920 + int(cutoff * 100) + int(not many_survivors))
    n = 600
    x = rng.normal(size=(n, 6))
    a = (rng.random(n) < 0.5).astype(np.int8)
    limited = (a == 1) & (x[:, 0] > 0.25)
    event = rng.exponential(scale=2.2 if many_survivors else 0.75, size=n)
    censor = np.where(
        limited,
        rng.uniform(0.15, cutoff, n),
        np.where(rng.random(n) < 0.25, rng.uniform(0.15, 0.98, n), 2.0),
    )
    observed = np.minimum(np.minimum(event, censor), 1.0)
    events = ((event <= censor) & (event < 1.0)).astype(np.int8)
    for arm in (a, 1 - a):
        d = u._check_conditional_rmst_support_and_bounds(
            x, arm, observed, events, horizon=365.0, seed=0
        )
        assert d["support_failed"] is True
        assert isinstance(d["max_supported_horizon_by_arm"], dict)


def test_small_followup_complement():
    """F49-2. Keep the public small-complement regression example."""
    x = np.random.default_rng(4929).normal(size=(120, 4))
    a = (np.arange(120) % 2).astype(np.int8)
    t = np.where((a == 1) & (x[:, 0] > -0.8), 0.5, 0.99)
    d = u._check_conditional_rmst_support_and_bounds(
        x, a, t, np.zeros_like(a), horizon=365.0, seed=0
    )
    assert isinstance(d, dict) and "max_supported_horizon_by_arm" in d


def test_followup_horizons_on_withholding_and_supported_control():
    """F49-2 and F49-3. Check both decisions and propagation of arm horizons."""
    est = _tabular()
    limited = est.fit_predict(_followup_example(limited=True, notes=False), seed=0)
    assert limited.extra["abstained"] is True
    assert (
        limited.extra["abstention_reason"]
        == "insufficient_conditional_followup_support"
    )
    horizons = limited.extra["max_supported_horizon_by_arm"]
    assert isinstance(horizons, dict)
    assert (
        horizons
        == limited.extra["conditional_support_diag"]["max_supported_horizon_by_arm"]
    )
    assert horizons == pytest.approx({"arm0": 100.0, "arm1": 80.0})
    supported = est.fit_predict(_followup_example(limited=False, notes=False), seed=0)
    assert supported.extra["abstained"] is False


def test_followup_timing_reference_needs_ten_outside_withdrawals():
    """F49-2. Make the small reference set explicit, with seven withdrawals."""
    a = np.tile([0, 1], 60).astype(np.int8)
    pair = np.arange(len(a)) // 2
    group = pair < 30
    t = np.select(
        [group & (a == 1), ~group & (a == 1) & (pair < 37)], [0.50, 0.91], 1.0
    )
    d = u._check_conditional_rmst_support_and_bounds(
        group[:, None].astype(float), a, t, np.zeros_like(a), horizon=365.0, seed=0
    )
    worst = d["worst_observed_stratum"]
    assert worst["arm"] == 1
    assert worst["n_cens_oof"] == 30
    assert worst["p_wall_bonf_diag"] is None


def test_non_mil_two_inner_folds_stage_six_isolation():
    """F49-3 #516. Alter only the nested validation outcomes before refitting."""
    rng = np.random.default_rng(516)
    n, nq = 64, 8
    x = rng.normal(size=(n + nq, 6))
    a = (np.arange(n) % 2).astype(np.int8)
    y = (rng.uniform(size=n) < expit(0.5 * x[:n, 0] + 0.3 * a)).astype(float)
    study = FactualStudy("small", "binary", "tabular_only", a, y, nq, x[:n], x[n:])

    train = np.flatnonzero(u._swap_symmetric_folds(a, 5, seed=17) != 0)
    inner_train = train[u._swap_symmetric_folds(a[train], 2, seed=101) != 0]
    # Round 7 aligns stages five and six to the outcome fit partition.
    # The historical separate seed 547 no longer denotes these holds.
    subfold = u._auxiliary_partition(
        u._swap_symmetric_folds(a[inner_train], 2, seed=419)
    )
    held = subfold == 0

    class Captured(Exception):
        pass

    # Capture raw named predictions before the simplex fit. The final
    # prediction alone would hide a leak into a zero-weight candidate.
    solve = u._solve_simplex_mse_core

    def capture(*args, **kwargs):
        frame = sys._getframe(1).f_locals
        if "mj_oof" in frame and frame.get("mi") == 0:
            np.testing.assert_array_equal(train[frame["itr"]], inner_train)
            np.testing.assert_array_equal(frame["sf_m"], subfold)
            raise Captured({k: v[held].copy() for k, v in frame["mj_oof"].items()})
        return solve(*args, **kwargs)

    def first_fold(jobs, **kwargs):
        u._fit_outer_fold_universe(**jobs[0])
        pytest.fail("Stage six did not reach the first nested simplex fit")

    def run(s):
        with (
            patch.object(u, "_solve_simplex_mse_core", capture),
            patch.object(u, "_execute_outer_fold_universes", first_fold),
            pytest.raises(Captured) as exc,
        ):
            _tabular(5).fit_predict(s, seed=0)
        return exc.value.args[0]

    altered = y.copy()
    altered[inner_train[held]] = 1.0 - altered[inner_train[held]]
    original = run(study)
    changed = run(replace(study, Y_ctx=altered))
    assert original and original.keys() == changed.keys()
    for key, left in original.items():
        right = changed[key]
        assert np.max(np.abs(left - right)) == 0.0, key
        centered = (left - left.mean()) - (right - right.mean())
        assert np.max(np.abs(centered)) == 0.0, key


def _binary_example():
    rng = np.random.default_rng(707)
    x = rng.normal(size=(120, 4))
    a = (rng.random(104) < 0.5).astype(np.int8)
    y = (rng.random(104) < 0.5).astype(float)
    return FactualStudy("binary", "binary", "tabular_only", a, y, 16, x[:104], x[104:])


def test_eligible_stacks_and_empty_rmst_arm_stacks():
    """A0B-3. Keep eligible candidates even if they receive zero weight."""
    study = _binary_example()
    binary = _tabular().fit_predict(study, seed=0)
    assert len(binary.extra["prop_weights"]) >= 7
    assert len(binary.extra["outcome_arm0_weights"]) >= 10
    assert len(binary.extra["outcome_arm1_weights"]) >= 10
    assert len(binary.extra["cate_weights"]) >= 10
    assert abs(sum(binary.extra["prop_weights"].values()) - 1.0) < 1e-6

    # Keep the legacy direct estimator call with separate event times.
    event = study.Y_ctx > 0.5
    survival = replace(
        study,
        outcome_type="rmst",
        Y_ctx=np.full(study.n_ctx, 365.0),
        event_time_ctx=np.where(event, 200.0, 365.0),
        event_indicator_ctx=event,
        rmst_horizon=365.0,
    )
    rmst = _tabular().fit_predict(survival, seed=0)
    assert rmst.extra["outcome_arm0_weights"] == {}
    assert rmst.extra["outcome_arm1_weights"] == {}


def test_fitted_prediction_roundtrip_and_diagnostics(tmp_path):
    """A0B-6 and A60-4 analogues for the current factual file format."""
    study = factual.stripped(_binary_example())
    est = u.UnifiedCausalPipelineV35(**factual.SETTINGS["reference"])
    pred = est.fit_predict(study, seed=factual.SEED)
    path = tmp_path / "fitted.npz"
    factual.write_prediction(path, study, "reference", pred, 0.0)
    loaded, _ = factual.read_prediction(path, study, "reference")
    assert loaded.digest(study.study_id, "reference") == pred.digest(
        study.study_id, "reference"
    )
    assert loaded.extra["riesz_ess_arm0"] == pred.extra["riesz_ess_arm0"]
    expected = {"e_oof", "alpha0_oof", "alpha1_oof", "mu0_oof", "mu1_oof"}
    oof = loaded.extra["_oof_audit_arrays"]
    assert oof.keys() == expected
    for name in expected:
        assert oof[name].shape == (study.n_ctx,)
        np.testing.assert_array_equal(oof[name], pred.extra["_oof_audit_arrays"][name])

    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    q = arrays["propensity_q"]
    q[0] = 0.25 if q[0] != 0.25 else 0.75
    changed = tmp_path / "changed.npz"
    np.savez_compressed(changed, **arrays)
    with pytest.raises(ValueError, match="Changed prediction"):
        factual.read_prediction(changed, study, "reference")


def test_current_verifier_rejects_uncommitted_source_tree(tmp_path):
    """Exercise only the live archive byte check, never the archived verifier."""
    from docs.swarm.round4 import integrity
    from scripts.swarm import round4_trial as trial

    for subdir in ("oci", "benchmarks", "scripts", "tests", "docs/swarm/round4"):
        (tmp_path / subdir).mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("[tool.example]\n")
    (tmp_path / "scripts" / "example.py").write_text("raise AssertionError\n")
    evidence = trial.ROOT / "docs/swarm/round4"
    with pytest.raises(ValueError, match="Archive differs"):
        trial.score(
            evidence, integrity.SEAL, integrity.FROZEN, verify=True, archive=tmp_path
        )
