"""Small public negative tests for the one-use driver and scoring contract."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from benchmarks.swarm_bench_v1.schema import OracleTruth
from oci.swarm_pipeline.schema import (
    CausalPrediction,
    FactualStudy,
    PatientHistory,
    PatientNote,
)
from scripts.swarm import round7_evidence as ev
from scripts.swarm import round7_factual as f
from scripts.swarm import round7_score as sc
from scripts.swarm import round7_trial as tr


def study(survival=False):
    h = PatientHistory(
        notes=(PatientNote(-1.0, "memo", "Three observations."),),
        labs={"sodium": ((-2.0, 2.5),)},
    )
    s = FactualStudy(
        "private",
        "rmst" if survival else "binary",
        "multimodal",
        np.arange(800) % 2,
        (np.arange(800) % 3 == 0).astype(float),
        200,
        np.arange(800)[:, None].astype(float),
        np.arange(200)[:, None].astype(float),
        ("private_column",),
        (h,) * 800,
        (h,) * 200,
    )
    if survival:
        s = replace(s, event_ctx=1 - s.A_ctx, horizon=2.0)
    return s


def truth(s, group="powered"):
    u = np.zeros(s.n_q, dtype=bool)
    if group == "structural":
        u[:20] = True
    z = np.zeros(s.n_q)
    null = group == "null"
    mu0 = z + 0.25
    mu1 = mu0 if null else 0.5 + 0.2 * (np.arange(s.n_q) % 2)
    return OracleTruth(
        s.study_id,
        "fixture",
        group,
        s.outcome_type,
        s.modality,
        s.n_ctx,
        s.n_q,
        mu0,
        mu1,
        mu1 - mu0,
        np.where(u, 0.0, 0.5),
        z + 0.2,
        z + 0.2,
        0 if null else 0.25,
        float(np.mean(mu1 - mu0)),
        1.0,
        1 / np.sqrt(s.n_ctx),
        1.0,
        s.n_ctx,
        outcome_scale=2.0,
        is_null_cate=null,
        is_exact_zero_effect=null,
        metadata={
            "law_id": "fiction",
            "family_id": "shared",
            "split": "sealed_eval",
            "identifiable": group != "structural",
            "evaluation_group": group,
            "z_robinson_1d_ref": 5.0,
            "unsupported_q_mask": u,
            "manski_ate_bounds": [-0.25, 0.6],
            "structural_positivity_violation": bool(u.any()),
            "structural_followup_violation": False,
        },
    )


def prediction(s, ate=0.3, *, held=False):
    extra = {
        "abstained": held,
        "point_estimate_withheld": held,
        "selected_alpha": 0.0,
        "query_positivity_supported": [True] * s.n_q,
        "neural_text_active": True,
        "neural_device_used": "cpu",
        "neural_weights_sha256": "frozen",
        "neural_model_path": "model",
        "neural_fallback_reason": None,
        "neural_numeric_active": False,
        "neural_numeric_fallback_reason": "no_numeric_mentions_in_notes",
        "numeric_preparation": {
            "active": False,
            "device": None,
            "path": None,
            "weights": None,
            "reason": "no_numeric_mentions_in_notes",
        },
    }
    if held:
        extra.update(
            abstention_reason="gap",
            manski_ate_bound=[-0.1, 0.5],
            identification_bounds={"manski_ate_bound": [-0.1, 0.5]},
            neural_numeric_fallback_reason="abstained_gap",
        )
        nan = float("nan")
        return CausalPrediction(
            *[np.full(s.n_q, nan) for _ in range(3)], nan, nan, nan, nan, extra=extra
        )
    extra["_oof_audit_arrays"] = {k: np.full(s.n_ctx, 0.5) for k in f.OOF}
    b = np.full(s.n_q, 0.28)
    return CausalPrediction(
        b,
        b + ate,
        np.full(s.n_q, ate),
        ate,
        0.066,
        ate - 0.1,
        ate + 0.1,
        propensity_q=np.full(s.n_q, 0.53),
        extra=extra,
    )


def _change(path, fn):
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    fn(arrays)
    np.savez_compressed(path, **arrays)


@pytest.mark.parametrize("survival", [False, True])
def test_worker_payload_roundtrip_and_anonymity(tmp_path, survival):
    s = study(survival)
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    key = f.export_input(s, a)
    assert key != s.input_digest()
    loaded = f.load_input(a)
    assert loaded.input_digest() == key
    assert loaded.study_id == "study" and loaded.manual_feature_names == ("column_0",)
    with pytest.raises(FileExistsError):
        f.export_input(s, a)
    assert f.export_input(s, b) == key and f.sha(a) == f.sha(b)
    _change(a, lambda z: z.update(hidden=np.array([1])))
    with pytest.raises(ValueError, match="factual fields"):
        f.load_input(a)


@pytest.mark.parametrize(
    "field", ["event_ctx", "horizon", "Y_ctx", "nested", "id", "post", "manual"]
)
def test_disallow_shadow_or_post_index_data(tmp_path, field):
    s = study(True)
    path = tmp_path / "x.npz"
    f.export_input(s, path)

    def edit(z):
        d = json.loads(z["description"].item())
        if field == "event_ctx":
            z["event_ctx"] = 1 - z["event_ctx"]
        elif field == "Y_ctx":
            z["Y_ctx"] = 1 + z["Y_ctx"]
        elif field == "horizon":
            d["horizon"] = 123.0
        elif field == "nested":
            d["histories_q"][0]["truth"] = 1
        elif field == "post":
            d["histories_q"][0]["labs"]["sodium"][0][0] = 2
        elif field == "id":
            d["study_id"] = "case"
        elif field == "manual":
            d["manual_feature_names"] = ["unmasked"]
        z["description"] = f.canonical(d)

    _change(path, edit)
    with pytest.raises(ValueError):
        f.load_input(path)


def test_strict_target_and_denominator_binding():
    s = study()
    t = truth(s)
    info = tr.validate_case(s, t, "fiction", 0)
    assert info["key"] == f.stripped(s).input_digest()
    for wrong in [
        replace(t, cate_q=t.cate_q + 0.1),
        replace(t, ate_query=0),
        replace(t, outcome_scale=0),
        replace(t, prop_q=t.prop_q + 2),
        replace(t, n_q=7),
        replace(t, metadata={**t.metadata, "z_robinson_1d_ref": 3.95}),
    ]:
        with pytest.raises(ValueError):
            tr.validate_case(s, wrong, "fiction", 0)


@pytest.mark.parametrize("held", [False, True])
def test_whole_byte_prediction_lock_and_activations(tmp_path, held):
    s = f.stripped(study())
    path = tmp_path / "p.npz"
    p = prediction(s, held=held)
    f.write_prediction(path, s, "candidate", p, 10.0)
    q, t = f.read_prediction(path, s, "candidate")
    assert t == 10 and p.digest("study", "candidate") == q.digest("study", "candidate")
    model = {"text": "frozen", "path": "model"}
    ev.activation_check(s, p, model)
    with pytest.raises(ValueError):
        ev.activation_check(s, p, {**model, "text": "changed"})
    with pytest.raises(ValueError):
        f.read_prediction(path, s, "reference")
    with pytest.raises(ValueError):
        f.read_prediction(path, replace(s, A_ctx=1 - s.A_ctx), "candidate")
    with pytest.raises(FileExistsError):
        f.write_prediction(path, s, "candidate", p, 10.0)
    original = f.sha(path)

    def edit(z):
        if held:
            md = json.loads(z["meta"].item())
            md["extra"]["selected_alpha"] = 1.0
            z["meta"] = f.canonical(md)
        else:
            z["mu1_oof"][0] += 0.01

    _change(path, edit)
    q2, _ = f.read_prediction(path, s, "candidate")
    assert q2.digest("study", "candidate") == q.digest("study", "candidate")
    assert f.sha(path) != original


def test_no_finite_abstention_counted_as_withheld():
    s = study()
    p = prediction(s)
    p.extra.update(abstained=True)
    t = truth(s, "structural")
    info = tr.validate_case(s, t, "fiction", 0)
    row = sc.cell(info, s, t, "reference", p)
    assert row["advisory"] and row["released"] and row["fn"] == 20
    p.extra["point_estimate_withheld"] = True
    with pytest.raises(ValueError):
        f.validate_prediction(s, p)
    p = prediction(s, held=True)
    h = sc.cell(info, s, t, "candidate", p)
    assert (
        h["withheld"]
        and h["bound_covers_truth"]
        and not h["contains_range"]
        and "hit" not in h
    )


def test_correct_population_and_conditional_targets():
    s = study()
    t = truth(s)
    info = tr.validate_case(s, t, "fiction", 0)
    r = sc.cell(info, s, t, "reference", prediction(s))
    assert r["abs_ate"] == pytest.approx(0.05)
    assert r["scaled_abs_ate"] == pytest.approx(0.025)
    assert r["query_mean_error"] == pytest.approx(-0.05)
    assert r["centered_pehe"] == pytest.approx(0.1)
    assert r["scaled_pehe"] == pytest.approx(np.hypot(0.1, 0.05) / 2)
    assert r["spearman"] is r["pearson"] is None
    assert r["scaled_gain_vs_flat"] == 0
    assert r["hit"]


def test_comparison_cannot_gain_from_nonrelease_or_new_false_claims():
    s = study()
    rows = []
    pairs = []
    for group in ("powered", "null", "structural", "control"):
        if group == "control":
            s = replace(
                s, modality="tabular_only", histories_ctx=None, histories_q=None
            )
        t = truth(s, group)
        info = {**tr.validate_case(s, t, "fiction", 0), "law": group}
        a = prediction(
            s, ate=(0 if group == "null" else 0.15), held=(group == "structural")
        )
        b = prediction(
            s, ate=(0.2 if group == "null" else 0.25), held=(group == "powered")
        )
        if group == "null":
            b.extra["selected_alpha"] = 1.0
        if group == "structural":
            a.extra["query_positivity_supported"][:15] = [False] * 15
            b.extra["followup_unsupported_query_mask"] = [True] * 10 + [False] * 190
        row, d = sc.paired(info, s, t, {"reference": a, "candidate": b})
        rows.extend(row)
        pairs.append(d)
    dec = sc.decision(rows, pairs, {"candidate": {"all_passed": True}})
    assert dec["changes"]["new_null_open"] == dec["changes"]["lost_hit"] == 1
    assert (
        dec["changes"]["new_support_release"] == dec["changes"]["new_suppression"] == 1
    )
    assert dec["changes"]["new_misses"] == 5
    assert dec["endpoints"]["adjustment"]["paired"] == 1
    assert not dec["endpoints"]["adjustment"]["complete"]
    assert dec["endpoints"]["heterogeneity"]["delta"] is None
    assert not dec["provisional_switch"]


def test_mcse_equal_law_means_and_partial_denominators():
    pairs = []
    for law, changes in (("a", [-1, 0, 1]), ("b", [1, 3])):
        for d in changes:
            pairs.append(
                {
                    "law": law,
                    "group": "powered",
                    "comparable": True,
                    "reference_test": 1,
                    "candidate_test": 1 + d,
                    "delta_test": d,
                }
            )
    pairs.append({"law": "b", "group": "powered", "comparable": False})
    m = sc.endpoint(pairs, {"powered"}, "test")
    assert m["reference"] == 1 and m["candidate"] == 2 and m["delta"] == 1
    assert m["conditional_mcse"] == pytest.approx(np.sqrt(1 / 3 + 1) / 2)
    assert m["paired"] == 5 and m["eligible"] == 6 and not m["complete"]


def test_warnings_need_the_correct_mechanism_and_count_projections_per_fold():
    s = study()
    t = truth(s, "structural")
    info = tr.validate_case(s, t, "fiction", 0)
    p = prediction(s)
    p.extra.update(
        followup_unsupported_query_mask=[True] * 15 + [False] * 185,
        followup_support={"active": False, "fallback_reason": "too_few_withdrawals"},
        phrase_adjustment=[
            {
                "transfer_enabled": True,
                "transported_validation": n,
                "transported_query": 11,
            }
            for n in [5, 7]
        ],
        cate_weights={"sparse_prior_r": 0.4},
    )
    p.extra["query_positivity_supported"][:8] = [False] * 8
    r = sc.cell(info, s, t, "candidate", p)
    assert r["gap"] == "assignment"
    assert r["tp"] == 15 and r["fn"] == 5
    assert r["correct_cause_tp"] == 8 and r["wrong_cause_only"] == 7
    assert r["transport_validation"] == 12 and r["transport_query"] == 22
    assert r["sparse_prior"] == 0.4
    assert not r["followup_screen"]
    assert r["followup_fallback"] == "too_few_withdrawals"
    t.metadata.update(
        structural_positivity_violation=False, structural_followup_violation=True
    )
    r = sc.cell(info, s, t, "candidate", p)
    assert r["gap"] == "followup"
    assert r["correct_cause_tp"] == 15 and r["wrong_cause_only"] == 0


def test_rmst_payload_permits_restricted_or_full_observations_without_mixing(tmp_path):
    s = study(True)
    times = np.linspace(0.1, 4.0, s.n_ctx)
    restricted = np.minimum(times, s.rmst_horizon)
    for j, y in enumerate((times, restricted)):
        original = replace(s, Y_ctx=y, event_time_ctx=times)
        path = tmp_path / f"{j}.npz"
        f.export_input(original, path)
        loaded = f.load_input(path)
        np.testing.assert_array_equal(loaded.Y_ctx, y)
        np.testing.assert_array_equal(loaded.event_time_ctx, times)
    mixed = restricted.copy()
    mixed[-1] = times[-1]
    with pytest.raises(ValueError, match="survival aliases"):
        f.stripped(replace(s, Y_ctx=mixed, event_time_ctx=times))


def test_reject_heterogeneous_zero_bad_reference_and_missing_modalities():
    s = study()
    t = truth(s)
    with pytest.raises(ValueError, match="heterogeneous target"):
        tr.validate_case(s, replace(t, is_exact_zero_effect=True), "fiction", 0)
    with pytest.raises(ValueError, match="multimodal inputs"):
        tr.validate_case(
            replace(s, histories_ctx=None, histories_q=None), t, "fiction", 0
        )
    for k in ("true_prop_ctx", "true_y0_ctx", "true_y1_ctx"):
        t.metadata[k] = np.ones((s.n_ctx, 1))
    p = prediction(s)
    with pytest.raises(ValueError, match="context reference"):
        tr.validate_case(s, t, "fiction", 0)
    with pytest.raises(ValueError, match="OOF reference"):
        sc._oof(p, t)


def test_reject_within_law_target_changes_despite_balanced_aggregate_counts():
    s = study()
    t = truth(s, "structural")
    h = study(True)
    p = truth(h, "structural")
    p.metadata.update(
        structural_followup_violation=True, structural_positivity_violation=False
    )
    c = truth(s, "null")
    v = truth(s)
    population = [
        ({"law": "X", "group": "structural"}, s, t),
        ({"law": "C", "group": "structural"}, h, p),
        ({"law": "T", "group": "control"}, s, c),
        ({"law": "S", "group": "control"}, replace(s, outcome_type="continuous"), v),
    ]
    tr.validate_population(population)
    for other in (replace(c, outcome_scale=3.0), replace(c, ate_pop=0.4), v):
        with pytest.raises(ValueError, match="between draws"):
            tr.validate_population([*population, (population[2][0], s, other)])
    with pytest.raises(ValueError, match="between draws"):
        tr.validate_population([*population, (population[0][0], h, p)])


def test_truth_fingerprint_rechecked_in_final_scorer(monkeypatch):
    s = study()
    t = truth(s)
    info = tr.validate_case(s, t, "fiction", 0)
    p = dict.fromkeys(f.METHODS, prediction(s))
    monkeypatch.setattr(tr, "validate_roster", lambda _: None)
    items = [(info, f.stripped(s), t, p)]
    sc._validate_pairs(items)
    t.metadata["unsupported_q_mask"][0] = True
    with pytest.raises(ValueError, match="Truth pairing"):
        sc._validate_pairs(items)


@pytest.mark.parametrize("bad", ["lost_cause", "new_false_flags", "both", "none"])
def test_correct_scope_of_support_gate_even_if_both_primary_losses_improve(bad):
    rows, pairs = [], []
    for g in ("powered", "structural", "control"):
        s = study()
        if g == "control":
            s = replace(
                s, modality="tabular_only", histories_ctx=None, histories_q=None
            )
        t = truth(s, g)
        info = {**tr.validate_case(s, t, "fiction", 0), "law": g}
        a = prediction(s, ate=0.05, held=g == "structural")
        b = prediction(s, ate=0.25, held=g == "structural")
        if g == "structural":
            for p in (a, b):
                p.extra["identification_bounds"]["manski_ate_bound"] = [-0.6, 0.65]
                p.extra["query_positivity_supported"][:20] = [False] * 20
            if bad in ("lost_cause", "both"):
                b.extra["query_positivity_supported"] = [True] * 200
                b.extra["followup_unsupported_query_mask"] = [True] * 20 + [False] * 180
        if bad in ("new_false_flags", "both"):
            b.extra["followup_unsupported_query_mask"] = [True] * 200
        rr, pair = sc.paired(info, s, t, {"reference": a, "candidate": b})
        rows.extend(rr)
        pairs.append(pair)
    d = sc.decision(rows, pairs, {"candidate": {"all_passed": True}})
    assert d["switch_under_combined_warning_rule"]
    assert d["provisional_switch"] is (bad == "none")
    assert d["gates"]["no_lost_correct_cause"] is (bad not in ("lost_cause", "both"))
    assert d["gates"]["no_new_false_flags"] is (bad not in ("new_false_flags", "both"))


def test_finite_null_advisory_counts_and_missing_joint_warning_rejected():
    s = study()
    t = truth(s, "null")
    p = prediction(s)
    p.extra.update(abstained=True, selected_alpha=1.0)
    r = sc.cell(tr.validate_case(s, t, "fiction", 0), s, t, "reference", p)
    d = sc.summarize([r])
    assert d["eligible_releases"] == 0
    assert d["null_advisories"] == d["nulls"] == d["null_opens"] == 1
    assert d["null_hits"] == 0
    p.extra["query_joint_warning"] = [True] * s.n_q
    with pytest.raises(ValueError, match="combined treatment"):
        sc._warnings(p, s.n_q)


def test_receipt_checks_effective_components_even_before_postfit_suppression():
    s = study()
    opts = {
        **f.BASE,
        "use_joint_support": True,
        "use_sparse_prior": True,
        "use_phrase_adjustment": True,
    }
    p = prediction(s, held=True)
    p.extra.update(
        abstention_reason="treatment_positivity_violation",
        support_screen={},
        neural_embedder_class="FrozenClinicalNoteEmbedder",
        neural_note_pooling="mean",
        neural_chunk_pooling="max",
        neural_patient_pooling="mean_max",
        neural_max_length=256,
        neural_max_chunks_per_note=16,
        neural_chunk_overlap=24,
        phrase_adjustment=[
            {
                "balance_enabled": False,
                "transfer_enabled": False,
                "transported_query": 0,
                "transported_validation": 0,
                "assignment_extra_columns": 0,
            }
            for _ in range(5)
        ],
        fold_activity=[
            {
                "numeric_columns": 0,
                "effect_attenuation": 0.0,
                "e_phrase": 0.5,
                "e_sparse_propensity": None,
                "m_phrase0": 0.7,
                "m_phrase1": 0.6,
                "sparse_score_r": None,
                "sparse_prior_r": 0.0,
            }
            for _ in range(5)
        ],
    )
    ev.check_fitted_components(s, p, opts)
    option = {**opts, "use_sparse_propensity": True}
    with pytest.raises(ValueError, match="weights"):
        ev.check_fitted_components(s, p, option)
    for r in p.extra["fold_activity"]:
        r["e_sparse_propensity"] = 0.1
    ev.check_fitted_components(s, p, option)
    with pytest.raises(ValueError, match="weights"):
        ev.check_fitted_components(s, p, opts)
    for r in p.extra["fold_activity"]:
        r["e_sparse_propensity"] = None
    for bad in (None, True, -0.5, 1.1, float("nan")):
        r = p.extra["fold_activity"][1]
        r["effect_attenuation"] = bad
        with pytest.raises(ValueError, match="activity"):
            ev.check_fitted_components(s, p, opts)
        del r["effect_attenuation"]
        with pytest.raises(ValueError, match="activity"):
            ev.check_fitted_components(s, p, opts)
        r["effect_attenuation"] = 1.0
    p.extra["fold_activity"][3]["sparse_prior_r"] = None
    with pytest.raises(ValueError, match="weights"):
        ev.check_fitted_components(s, p, opts)
    p.extra["fold_activity"][3]["sparse_prior_r"] = 0.5
    p.extra["neural_note_pooling"] = "max"
    with pytest.raises(ValueError, match="pooling"):
        ev.check_fitted_components(s, p, opts)


@pytest.mark.parametrize("outcome", ["binary", "continuous"])
def test_score_error_decomposition_is_algebra_and_uses_the_recorded_weights(outcome):
    s = replace(study(), outcome_type=outcome)
    t = truth(s)
    p = prediction(s)
    a = p.extra["_oof_audit_arrays"]
    x = np.arange(s.n_ctx)
    e = 0.25 + 0.5 * (x % 4 == 0)
    m0 = 0.15 + 0.1 * (x % 3 == 0)
    m1 = 0.2 + 0.5 * (x % 2 == 0)
    t.metadata.update(true_prop_ctx=e, true_y0_ctx=m0, true_y1_ctx=m1)
    a.update(alpha0_oof=1 / (1 - e), alpha1_oof=1 / e)
    audit = sc._drift(s, p, t)
    assert abs(audit["weight_product"]) < 1.0e-14
    assert abs(audit["inverse_product"]) > 0.001

    def reconstructed(d):
        return sum(
            d[k]
            for k in (
                "context_mix",
                "weight_product",
                "assignment_residual",
                "outcome_residual",
                "targeting_difference",
            )
        )

    assert reconstructed(audit) == pytest.approx(p.ate - t.ate_pop)
    a.update(alpha0_oof=1 / (1 - a["e_oof"]), alpha1_oof=1 / a["e_oof"])
    audit = sc._drift(s, p, t)
    assert audit["weight_product"] == pytest.approx(audit["inverse_product"])
    assert reconstructed(audit) == pytest.approx(p.ate - t.ate_pop)
    q = a["e_oof"]
    prediction0 = (1 - q) * a["mu0_oof"] + q * a["mu1_oof"]
    minimizer = (
        e * (1 - q) * (m1 - prediction0) - (1 - e) * q * (m0 - prediction0)
    ) / (e * (1 - q) ** 2 + (1 - e) * q**2)
    assert audit["r_loss_drift_sd"] == pytest.approx(np.std(minimizer - (m1 - m0)))
    a.update(mu0_oof=m0, mu1_oof=m1)
    audit = sc._drift(s, p, t)
    assert (
        audit["r_loss_drift_sd"]
        == audit["weight_product"]
        == audit["assignment_residual"]
        == 0
    )
    assert reconstructed(audit) == pytest.approx(p.ate - t.ate_pop)
    assert sc._drift(study(True), p, t) == {}
    t.metadata["identifiable"] = False
    assert sc._drift(s, p, t) == {}


@pytest.mark.parametrize("survival", [False, True])
def test_feasibility_of_reference_labels_and_conditional_means(survival):
    s = study(survival)
    t = replace(truth(s), horizon=s.rmst_horizon)
    tr.validate_case(s, t, "fiction", 0)
    shifted = replace(t, mu0_q=t.mu0_q + 2.0, mu1_q=t.mu1_q + 2.0)
    with pytest.raises(ValueError, match="bounded target"):
        tr.validate_case(s, shifted, "fiction", 0)
    for k, bad in (
        ("true_prop_ctx", -0.25),
        ("true_prop_ctx", 1.01),
        ("true_y0_ctx", -1.0),
        ("true_y1_ctx", 2.03),
    ):
        y = np.full(s.n_ctx, 0.5)
        y[-1] = bad
        with pytest.raises(ValueError, match="context"):
            tr.validate_case(s, replace(t, metadata={**t.metadata, k: y}), "fiction", 0)
    plain = replace(s, modality="tabular_only", histories_ctx=None, histories_q=None)
    t = replace(truth(plain, "null"), horizon=plain.rmst_horizon)
    t.metadata["evaluation_group"] = "control"
    tr.validate_case(plain, t, "fiction", 0)
    with pytest.raises(ValueError, match="control labels"):
        tr.validate_case(plain, replace(t, is_null_cate=False), "fiction", 0)


def test_receipt_rejects_undeclared_module_even_if_file_digest_is_null(monkeypatch):
    s = study()
    p = prediction(s)
    allowed = {"oci/swarm_pipeline/unified_v3.py": "x", ev.WORKER: "y"}
    seal = {"files": allowed, "lock": {"encoder": {}}}
    monkeypatch.setattr(tr, "read_prediction", lambda *a: (p, 0.2))
    monkeypatch.setattr(tr, "activation_check", lambda *a: None)
    monkeypatch.setattr(tr, "check_fitted_components", lambda *a: None)
    for value in (None, "x"):
        with pytest.raises(ValueError, match="Foreign worker imports"):
            tr._receipt(
                {"imports": {**allowed, "oci/fake.py": value}},
                {},
                "reference",
                s,
                None,
                seal,
            )


@pytest.mark.parametrize("offset", [0.0, 1.0e8])
def test_aipw_identity_does_not_lose_residual_on_large_location(offset):
    s = replace(study(), outcome_type="continuous", Y_ctx=np.full(800, offset + 1.0))
    t = truth(s)
    p = prediction(s)
    z = np.zeros(s.n_ctx)
    t.metadata.update(
        true_prop_ctx=z + 0.4, true_y0_ctx=z + offset, true_y1_ctx=z + offset
    )
    p.extra["_oof_audit_arrays"].update(
        e_oof=z + 0.3,
        mu0_oof=z + offset,
        mu1_oof=z + offset,
        alpha0_oof=z + 1 / 0.7,
        alpha1_oof=z + 1 / 0.3,
    )
    audit = sc._drift(s, p, t)
    assert audit["pre_aipw"] == pytest.approx(20.0 / 21.0, rel=1e-14)
    assert audit["pre_plugin"] == 0.0
    assert audit["outcome_residual"] == pytest.approx(20.0 / 21.0, rel=1e-14)


def test_primary_improvement_respects_permuted_tie_and_one_ulp_gain():
    before = [0.01, 0.02, 0.03, 0.04, 0.05]
    after = [0.03, 0.01, 0.02, 0.04, 0.05]
    for movement in (0, -1, 1):
        changed = list(after)
        if movement:
            changed[0] = np.nextafter(after[0], movement)
        pairs = [
            {
                "law": law,
                "group": "powered",
                "comparable": True,
                "reference_test": x,
                "candidate_test": y,
                "delta_test": y - x,
            }
            for law in "abc"
            for x, y in zip(before, changed, strict=True)
        ]
        result = sc.endpoint(pairs, {"powered"}, "test")
        assert result["complete"] and result["paired"] == 15
        assert np.sign(result["delta"]) == movement
        assert result["strictly_lower"] is (movement < 0)
        assert all(np.sign(r["delta"]) == movement for r in result["laws"])


def test_null_safety_tests_zero_and_the_union_of_gate_and_variation():
    s = study()
    t = replace(truth(s, "null"), ate_pop=1e-12)
    info = tr.validate_case(s, t, "fiction", 0)
    a = prediction(s, ate=0)
    d = np.linspace(-0.02, 0.02, s.n_q)
    b = replace(a, ate=1e-12, ate_ci_low=5e-13, mu1=a.mu1 + d, cate=d)
    rows, pair = sc.paired(info, s, t, {"reference": a, "candidate": b})
    assert rows[1]["hit"] and not rows[1]["zero_in_interval"]
    assert pair["new_null_miss"] and pair["new_null_open"]
    assert not pair["lost_hit"]
    summary = sc.summarize([rows[1]])
    assert summary["null_opens"] == summary["null_nonflat"] == 1
    assert summary["null_hits"] == summary["null_gate_opens"] == 0


def test_sd_of_constant_is_zero_even_with_large_offset():
    s = replace(study(), outcome_type="continuous")
    t = truth(s, "null")
    info = tr.validate_case(s, t, "fiction", 0)
    p = prediction(s, ate=1_000_000.1)
    r = sc.cell(info, s, t, "reference", p)
    assert not r["opened"] and r["pred_sd"] == r["centered_pehe"] == 0
    assert r["pearson"] is r["spearman"] is r["calibration_slope"] is None
    for value in (None, -1, float("nan"), float("inf"), False):
        p.extra["selected_alpha"] = value
        with pytest.raises(ValueError, match="gate coefficient"):
            sc.cell(info, s, t, "reference", p)


def test_support_truth_must_agree_with_assignment_chances():
    s = study()
    t = truth(s, "structural")
    tr.validate_case(s, t, "fiction", 0)
    with pytest.raises(ValueError, match="Assignment support"):
        tr.validate_case(s, replace(t, prop_q=np.full(s.n_q, 0.25)), "fiction", 0)
    s = study(True)
    t = replace(truth(s, "structural"), horizon=s.rmst_horizon)
    t.metadata.update(
        structural_positivity_violation=False, structural_followup_violation=True
    )
    with pytest.raises(ValueError, match="Assignment support"):
        tr.validate_case(s, t, "fiction", 0)
    t = replace(t, prop_q=np.full(s.n_q, 0.25))
    tr.validate_case(s, t, "fiction", 0)
    t.metadata["true_prop_ctx"] = np.zeros(s.n_ctx)
    with pytest.raises(ValueError, match="context probability"):
        tr.validate_case(s, t, "fiction", 0)


def test_individual_warning_cannot_disappear_into_another_mechanism():
    s = study()
    p = prediction(s)
    flag = [True] * s.n_q
    p.extra.update(query_empty_pair_warning=flag, followup_unsupported_query_mask=flag)
    with pytest.raises(ValueError, match="combined treatment"):
        sc._warnings(p, s.n_q)
    del p.extra["query_empty_pair_warning"]
    p.extra.update(support_screen={"lexical": {"query_ambiguous": flag}})
    with pytest.raises(ValueError, match="uncertain"):
        sc._warnings(p, s.n_q)
    p.extra.update(
        query_positivity_supported=[False] * s.n_q,
        followup_unsupported_query_mask=[False] * s.n_q,
        followup_support={"query_ambiguous": flag},
    )
    with pytest.raises(ValueError, match="uncertain"):
        sc._warnings(p, s.n_q)


@pytest.mark.parametrize(
    "values",
    [
        {"binary": 0.0},
        {"binary": 0.0, "continuous": -0.1},
        {"binary": 0.0, "continuous": np.nan},
        {"binary": 0.0, "continuous": True},
        {"binary": 0.0, "continuous": 0.0, "other": 0.0},
    ],
)
def test_reject_truncated_or_invalid_swap_record_even_if_maximum_passes(values):
    record = {
        "job": "reference.swap",
        "details": {"tol": 0.001, "max_norm_err": 0.0, "by_outcome": values},
    }
    with pytest.raises(ValueError, match="public components"):
        sc.checked_probes({"results": [record]})
