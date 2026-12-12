"""Tests for the shared CATE evaluation metrics (oci/evaluation/cate_metrics.py)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from oci.evaluation.cate_metrics import (
    ORACLE_CONSTANT_REFERENCE,
    PROGRAM_KEY,
    ZERO_REFERENCE,
    CohortPrediction,
    CohortTruth,
    _bootstrap_means,
    _bootstrap_ratios,
    _cluster_index,
    _program_cluster_index,
    aggregate,
    aggregate_pooled_skill,
    cohort_metrics,
    evaluate_pairs,
    legacy_summary,
    paired_difference,
    paired_pooled_skill_difference,
    records_to_pairs,
    reference_predictions,
    score_cohorts,
    summarize,
    to_markdown,
)


def _pair(pred, true, *, cohort="c0", method="m", **kwargs):
    return (
        CohortPrediction(cohort_id=cohort, method=method, cate=np.asarray(pred), **kwargs),
        CohortTruth(cohort_id=cohort, true_ite=np.asarray(true)),
    )


def test_hand_computed_metrics():
    prediction, truth = _pair([0.1, 0.2, 0.3], [0.0, 0.2, 0.4])
    m = cohort_metrics(prediction, truth)
    assert m["cate_rmse"] == pytest.approx(np.sqrt(0.02 / 3))
    assert m["centered_rmse"] == pytest.approx(np.sqrt(0.02 / 3))
    assert m["ate_bias"] == pytest.approx(0.0)
    assert m["het_skill"] == pytest.approx(1.0 - 0.02 / 0.08)
    assert m["pearson"] == pytest.approx(1.0)
    assert m["spearman"] == pytest.approx(1.0)
    assert not m["null_cohort"] and not m["collapsed"]


def test_ate_bias_is_separated_from_individual_error():
    true = np.array([-0.1, 0.0, 0.2, 0.3])
    prediction, truth = _pair(true + 0.1, true)
    m = cohort_metrics(prediction, truth)
    assert m["ate_bias"] == pytest.approx(0.1)
    assert m["cate_rmse"] == pytest.approx(0.1)
    assert m["centered_rmse"] == pytest.approx(0.0, abs=1e-12)
    assert m["het_skill"] == pytest.approx(1.0)


def test_collapsed_prediction_scores_zero_correlation_and_zero_skill():
    prediction, truth = _pair([0.05, 0.05, 0.05], [0.0, 0.1, 0.2])
    m = cohort_metrics(prediction, truth)
    assert m["collapsed"]
    assert m["pearson"] == 0.0 and m["spearman"] == 0.0
    assert m["het_skill"] == pytest.approx(0.0)


def test_null_cohort_reports_false_heterogeneity_only():
    prediction, truth = _pair([0.0, 0.1, -0.1], [0.02, 0.02, 0.02])
    m = cohort_metrics(prediction, truth)
    assert m["null_cohort"]
    assert m["het_skill"] is None and m["pearson"] is None and m["spearman"] is None
    assert m["false_het_sd"] == pytest.approx(np.std([0.0, 0.1, -0.1]))
    assert not m["collapsed"]


def test_reference_rows():
    truth = CohortTruth(cohort_id="c", true_ite=np.array([0.0, 0.1, 0.5]))
    refs = {r.method: cohort_metrics(r, truth) for r in reference_predictions(truth)}
    oracle = refs[ORACLE_CONSTANT_REFERENCE]
    assert oracle["ate_bias"] == pytest.approx(0.0)
    assert oracle["het_skill"] == pytest.approx(0.0)
    assert oracle["cate_rmse"] == pytest.approx(np.std([0.0, 0.1, 0.5]))
    zero = refs[ZERO_REFERENCE]
    assert zero["cate_rmse"] == pytest.approx(np.sqrt(np.mean(np.square([0.0, 0.1, 0.5]))))


def test_interval_and_ate_coverage():
    prediction = CohortPrediction(
        cohort_id="c",
        method="cf",
        cate=np.array([0.1, 0.2]),
        cate_lo=np.array([0.0, 0.25]),
        cate_hi=np.array([0.2, 0.4]),
        ate=0.15,
        ate_lo=0.1,
        ate_hi=0.2,
    )
    truth = CohortTruth(cohort_id="c", true_ite=np.array([0.1, 0.2]), ate_target=0.12)
    m = cohort_metrics(prediction, truth)
    assert m["cate_coverage"] == pytest.approx(0.5)
    assert m["cate_interval_width"] == pytest.approx(0.175)
    assert m["ate_covered"] == 1.0
    assert m["ate_estimate_bias"] == pytest.approx(0.03)


def test_validation_errors():
    with pytest.raises(ValueError, match="does not match"):
        cohort_metrics(
            CohortPrediction(cohort_id="a", method="m", cate=[0.0]),
            CohortTruth(cohort_id="b", true_ite=[0.0]),
        )
    with pytest.raises(ValueError, match="non-finite"):
        cohort_metrics(*_pair([np.nan, 0.0], [0.0, 0.1]))
    with pytest.raises(ValueError, match="rows"):
        CohortPrediction(cohort_id="a", method="m", cate=[0.0, 1.0], mu0=[0.0])
    with pytest.raises(ValueError, match="together"):
        CohortPrediction(cohort_id="a", method="m", cate=[0.0], cate_lo=[0.0])


def test_digest_changes_with_any_prediction():
    base = CohortPrediction(cohort_id="c", method="m", cate=[0.1, 0.2], prop=[0.4, 0.5])
    same = CohortPrediction(cohort_id="c", method="m", cate=[0.1, 0.2], prop=[0.4, 0.5])
    changed = CohortPrediction(cohort_id="c", method="m", cate=[0.1, 0.2], prop=[0.4, 0.51])
    assert base.digest() == same.digest()
    assert base.digest() != changed.digest()


def test_bootstrap_resamples_whole_clusters():
    records = []
    for i in range(20):
        records.append({"cohort_id": f"a{i}", "corpus_id": "A", "v": 0.0})
        records.append({"cohort_id": f"b{i}", "corpus_id": "B", "v": 1.0})
    clustered = aggregate(records, "v", n_boot=2000, seed=1)
    assert clustered["mean"] == pytest.approx(0.5)
    assert clustered["clusters"] == 2
    # With two clusters the draw is AA, AB, or BB, so the interval spans nearly [0, 1].
    assert clustered["ci_low"] <= 0.05 and clustered["ci_high"] >= 0.95
    unclustered = aggregate(
        [{**r, "corpus_id": r["cohort_id"]} for r in records], "v", n_boot=2000, seed=1
    )
    assert unclustered["ci_high"] - unclustered["ci_low"] < 0.5


def test_bootstrap_keeps_the_cohorts_of_a_draw_together():
    # One corpus, two draws of three context sizes each: a replicate draws two
    # draws, so its mean is 0, 1/2, or 1, never a mix of single cohorts.
    records = [
        {"cohort_id": f"{d}/n{n}", "corpus_id": "A", "dgp_id": d, "v": value}
        for d, value in (("d0", 0.0), ("d1", 1.0))
        for n in (100, 200, 400)
    ]
    means = _bootstrap_means(
        np.asarray([r["v"] for r in records]), _cluster_index(records), n_boot=500, seed=0
    )
    assert set(np.round(means, 12)) <= {0.0, 0.5, 1.0}
    # One cluster reports no interval; with two corpora a replicate still moves whole draws.
    assert aggregate(records, "v", n_boot=200, seed=0)["ci_low"] is None
    records = [dict(r, cohort_id=f"{c}/{r['cohort_id']}", corpus_id=c, dgp_id=f"{c}/{r['dgp_id']}")
               for c in ("A", "B") for r in records]
    out = aggregate(records, "v", n_boot=2000, seed=0)
    assert out["clusters"] == 2 and out["draws"] == 4
    assert out["ci_low"] == 0.0 and out["ci_high"] == 1.0
    # Without draw ids every cohort is its own draw and the interval narrows.
    loose = aggregate([{k: v for k, v in r.items() if k != "dgp_id"} for r in records], "v",
                      n_boot=2000, seed=0)
    assert loose["draws"] == 12 and loose["ci_high"] - loose["ci_low"] < 1.0


def test_bootstrap_weights_cohorts_equally_across_draws_of_different_size():
    records = [{"cohort_id": "a", "corpus_id": "A", "dgp_id": "a", "v": 0.0}]
    records += [{"cohort_id": f"b{i}", "corpus_id": "A", "dgp_id": "b", "v": 1.0} for i in range(3)]
    means = _bootstrap_means(
        np.asarray([r["v"] for r in records]), _cluster_index(records), n_boot=500, seed=0
    )
    assert set(np.round(means, 12)) <= {0.0, 0.75, 1.0}
    assert 0.75 in set(np.round(means, 12))


def test_paired_difference_resamples_draws():
    records = []
    for corpus in range(4):
        for draw in range(3):
            for n in (100, 800):
                cohort = f"c{corpus}/d{draw}/n{n}"
                for method, value in (("a", 0.2 + 0.1 * draw), ("b", 0.1)):
                    records.append({"cohort_id": cohort, "corpus_id": f"c{corpus}",
                                    "dgp_id": f"c{corpus}/d{draw}", "method": method,
                                    "cate_rmse": value})
    out = paired_difference(records, "a", "b", "cate_rmse", n_boot=500, seed=0)
    assert out["cohorts"] == 24 and out["clusters"] == 4 and out["draws"] == 12


def test_aggregate_counts_undefined_cohorts():
    records = [
        {"cohort_id": "a", "x": 1.0},
        {"cohort_id": "b", "x": None},
        {"cohort_id": "c", "x": 3.0},
    ]
    out = aggregate(records, "x", n_boot=100, seed=0)
    assert out["cohorts"] == 2 and out["undefined_cohorts"] == 1
    assert out["mean"] == pytest.approx(2.0)


def test_paired_difference_sign_and_pairing():
    rng = np.random.default_rng(0)
    preds, truths = [], {}
    for i in range(10):
        true = rng.normal(0.1, 0.1, size=50)
        cohort = f"c{i}"
        truths[cohort] = CohortTruth(cohort_id=cohort, true_ite=true)
        preds.append(CohortPrediction(cohort_id=cohort, method="good", cate=true + 0.01))
        preds.append(
            CohortPrediction(cohort_id=cohort, method="bad", cate=true + rng.normal(0, 0.2, 50))
        )
    records = score_cohorts(preds, truths)
    diff = paired_difference(records, "good", "bad", "cate_rmse", n_boot=500, seed=0)
    assert diff["cohorts"] == 10
    assert diff["mean"] < 0 and diff["ci_high"] < 0
    summary = summarize(records, n_boot=200, seed=0)
    assert set(summary) == {"good", "bad", ZERO_REFERENCE, ORACLE_CONSTANT_REFERENCE}
    assert summary[ORACLE_CONSTANT_REFERENCE]["reference"]
    table = to_markdown(summary)
    assert "het_skill" in table and "*reference:zero*" in table


def _old_summarize_multimodal_records(records):
    """Verbatim copy of the pre-harness scripts/eval_multimodal_suite.py implementation."""
    p0 = np.concatenate([r["p0"] for r in records])
    p1 = np.concatenate([r["p1"] for r in records])
    t0 = np.concatenate([r["t0"] for r in records])
    t1 = np.concatenate([r["t1"] for r in records])
    cate = p1 - p0
    tcate = t1 - t0
    e = np.concatenate([r["e"] for r in records])
    te = np.concatenate([r["te"] for r in records])
    within_rs, ate_errs = [], []
    for r in records:
        c = r["p1"] - r["p0"]
        tc = r["t1"] - r["t0"]
        ate_errs.append(float(c.mean() - tc.mean()))
        if len(c) > 1 and c.std() > 1e-8 and tc.std() > 1e-8:
            within_rs.append(float(np.corrcoef(c, tc)[0, 1]))
    pool_r = (
        float(np.corrcoef(cate, tcate)[0, 1])
        if len(cate) > 1 and cate.std() > 1e-8 and tcate.std() > 1e-8
        else 0.0
    )
    return {
        "cohorts": len(records),
        "query_patients": int(len(cate)),
        "cate_rmse": float(np.sqrt(np.mean((cate - tcate) ** 2))),
        "within_r": float(np.mean(within_rs)) if within_rs else 0.0,
        "pool_r": pool_r,
        "risk_rmse": float(np.sqrt(0.5 * (np.mean((p0 - t0) ** 2) + np.mean((p1 - t1) ** 2)))),
        "prop_rmse": float(np.sqrt(np.mean((e - te) ** 2))),
        "ate_rmse": float(np.sqrt(np.mean(np.square(ate_errs)))),
        "zero_cate_rmse": float(np.sqrt(np.mean(tcate**2))),
    }


def test_legacy_summary_reproduces_historical_pooled_metrics():
    rng = np.random.default_rng(3)
    records = []
    for i in range(6):
        n = 40
        records.append(
            {
                "cohort": f"c{i}",
                "p0": rng.uniform(0.1, 0.5, n),
                "p1": rng.uniform(0.1, 0.6, n),
                "t0": rng.uniform(0.1, 0.5, n),
                "t1": rng.uniform(0.1, 0.6, n),
                "e": rng.uniform(0.2, 0.8, n),
                "te": rng.uniform(0.2, 0.8, n),
            }
        )
    old = _old_summarize_multimodal_records(records)
    new = legacy_summary(records_to_pairs(records, method="m"))
    for key, value in old.items():
        new_key = "within_r_legacy" if key == "within_r" else key
        assert new[new_key] == pytest.approx(value), key


def test_evaluate_pairs_bundles_records_summary_and_legacy():
    pairs = [_pair([0.1, 0.2, 0.4], [0.0, 0.2, 0.3], cohort=f"c{i}") for i in range(3)]
    out = evaluate_pairs(pairs, n_boot=50, seed=0)
    assert {"records", "summary", "legacy"} <= set(out)
    assert out["summary"]["m"]["cohorts"] == 3
    assert out["legacy"]["m"]["cohorts"] == 3
    assert len(out["records"]) == 3 * 3  # method + two references per cohort


def test_bootstrap_p_value_and_holm():
    from oci.evaluation.cate_metrics import bootstrap_p_value, holm_adjust

    assert bootstrap_p_value(np.linspace(1.0, 2.0, 999), 0.0) == pytest.approx(2 / 1000)
    assert bootstrap_p_value(np.linspace(-1.0, 1.0, 1001), 0.0) == pytest.approx(1.0)
    adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert adjusted["a"] == pytest.approx(0.03)
    assert adjusted["c"] == pytest.approx(0.06)
    assert adjusted["b"] == pytest.approx(0.06)  # monotone step-down
    assert adjusted["d"] is None


def test_paired_difference_reports_p_value():
    from oci.evaluation.cate_metrics import paired_difference

    records = []
    for c in range(12):
        for method, value in (("a", 1.0 + 0.01 * c), ("b", 0.5)):
            records.append({"cohort_id": f"k{c}", "corpus_id": f"corp{c % 4}",
                            "method": method, "cate_rmse": value})
    out = paired_difference(records, "a", "b", "cate_rmse", n_boot=500)
    assert out["mean"] > 0.5
    assert out["p_value"] < 0.01


def _skill_record(cohort, method, sse, sst, *, corpus="k0", dgp=None):
    return {"cohort_id": cohort, "method": method, "corpus_id": corpus, "dgp_id": dgp or cohort,
            "het_sse": sse, "het_sst": sst, "het_skill": None if sst is None else 1.0 - sse / sst}


def test_cohort_metrics_report_the_pooled_skill_terms():
    m = cohort_metrics(*_pair([0.1, 0.3, 0.2, 0.4], [0.0, 0.4, 0.2, 0.2]))
    assert m["het_skill"] == pytest.approx(1.0 - m["het_sse"] / m["het_sst"])
    null = cohort_metrics(*_pair([0.1, 0.2], [0.05, 0.05]))
    assert null["het_sse"] is None and null["het_sst"] is None


def test_pooled_skill_is_a_ratio_of_sums_over_non_null_cohorts():
    records = [_skill_record("a", "m", 1.0, 2.0), _skill_record("b", "m", 0.1, 0.1, corpus="k1"),
               _skill_record("c", "m", None, None, corpus="k2")]
    out = aggregate_pooled_skill(records, n_boot=500, null_value=0.0)
    assert out["mean"] == pytest.approx(1.0 - 1.1 / 2.1)
    assert out["cohorts"] == 2 and out["undefined_cohorts"] == 1
    assert out["ci_low"] <= out["mean"] <= out["ci_high"]
    # The per-cohort mean would weight the low-variance cohort equally (0.5 and 0.0).
    assert aggregate(records, "het_skill", n_boot=0)["mean"] == pytest.approx(0.25)
    assert 0.0 <= out["p_value"] <= 1.0


def test_bootstrap_ratios_share_resamples_and_reduce_to_means():
    values = np.arange(8, dtype=float)
    records = [{"cohort_id": f"c{i}", "corpus_id": f"k{i % 3}", "dgp_id": f"d{i % 4}"} for i in range(8)]
    clusters = _cluster_index(records)
    means = _bootstrap_means(values, clusters, n_boot=300, seed=4)
    ratios = _bootstrap_ratios(np.vstack([values, 2 * values]), None, clusters, n_boot=300, seed=4)
    assert np.allclose(ratios[0], means) and np.allclose(ratios[1], 2 * means)


def test_paired_pooled_skill_difference_matches_the_difference_of_pooled_skills():
    a = [_skill_record("x", "a", 0.5, 2.0), _skill_record("y", "a", 0.2, 1.0, corpus="k1"),
         _skill_record("z", "a", 0.3, 0.5, corpus="k2")]
    b = [_skill_record(r["cohort_id"], "b", r["het_sse"] * 1.5, r["het_sst"], corpus=r["corpus_id"]) for r in a]
    diff = paired_pooled_skill_difference(a + b, "a", "b", n_boot=500)
    expected = aggregate_pooled_skill(a, n_boot=0)["mean"] - aggregate_pooled_skill(b, n_boot=0)["mean"]
    assert diff["mean"] == pytest.approx(expected)
    assert diff["mean"] > 0 and diff["cohorts"] == 3
    assert diff["ci_low"] <= diff["mean"] <= diff["ci_high"]


# ---------------------------------------------------------------------------
# Program-level uncertainty for programs reused across patient worlds


def _program_records(*, draws=3, method="m", skills=None, extra_draws=0):
    """Seven programs on each of 12 worlds, ``draws`` draws and six context sizes each; four
    programs have pooled skill +0.30 and three -0.25, with equal denominators."""

    skills = skills or [0.30] * 4 + [-0.25] * 3
    records = []
    for p, skill in enumerate(skills):
        sha = hashlib.sha256(f"program {p}".encode()).hexdigest()
        for w in range(12):
            for d in range(draws + extra_draws):
                for n in (100, 200, 400, 800, 2000, 5000):
                    dgp = f"test_iid/longitudinal/world{w:02d}/r01_{sha[:12]}_d{d:02d}"
                    records.append({"cohort_id": f"{dgp}/n{n}", "method": method, "corpus_id": f"test_iid/world{w:02d}",
                                    "dgp_id": dgp, PROGRAM_KEY: sha, "het_sst": 1.0, "het_sse": 1.0 - skill,
                                    "cate_rmse": 1.0 - skill})
    return records


def test_program_level_interval_counts_programs_not_worlds():
    records = _program_records()
    assert len(_program_cluster_index(records)) == 7
    out = aggregate_pooled_skill(records, n_boot=2000, null_value=0.0, program_key=PROGRAM_KEY)
    assert out["mean"] == pytest.approx((4 * 0.30 - 3 * 0.25) / 7)
    assert out["clusters"] == 12 and out["programs"] == 7 and out["program_clusters"] == 7
    # Every world holds every program, so the world-cluster interval treats the 252 program draws
    # as independent and excludes zero ...
    assert out["ci_low"] > 0.0 and out["p_value"] < 0.05
    # ... while the program-level interval reflects the spread between the seven programs.
    assert out["program_ci_low"] < 0.0 < out["program_ci_high"]
    assert out["program_p_value"] > 0.05
    assert out["program_ci_high"] - out["program_ci_low"] > 2 * (out["ci_high"] - out["ci_low"])
    # Duplicating identical draws adds cohorts but no independent program.
    more = aggregate_pooled_skill(_program_records(extra_draws=3), n_boot=2000, null_value=0.0,
                                  program_key=PROGRAM_KEY)
    assert more["cohorts"] == 2 * out["cohorts"] and more["programs"] == 7 and more["program_clusters"] == 7
    assert more["program_ci_low"] == pytest.approx(out["program_ci_low"], abs=1e-12)
    assert more["program_ci_high"] == pytest.approx(out["program_ci_high"], abs=1e-12)
    # Without program_key the result is the existing one.
    plain = aggregate_pooled_skill(records, n_boot=2000, null_value=0.0)
    assert "program_ci_low" not in plain
    assert {k: plain[k] for k in plain} == {k: out[k] for k in plain}


def test_program_level_fields_align_paired_methods_and_metrics():
    records = _program_records() + _program_records(method="base", skills=[0.0] * 7)
    e1 = aggregate_pooled_skill([r for r in records if r["method"] == "m"], n_boot=500, null_value=0.0,
                                program_key=PROGRAM_KEY)
    e2 = paired_pooled_skill_difference(records, "m", "base", n_boot=500, program_key=PROGRAM_KEY)
    assert e2["programs"] == 7 and e2["program_clusters"] == 7
    assert e2["program_ci_low"] == pytest.approx(e1["program_ci_low"], abs=1e-12)
    assert e2["program_ci_high"] == pytest.approx(e1["program_ci_high"], abs=1e-12)
    g2 = paired_difference(records, "m", "base", "cate_rmse", n_boot=500, program_key=PROGRAM_KEY)
    assert g2["programs"] == 7 and g2["program_ci_low"] < 0.0 < g2["program_ci_high"]
    summary = summarize(records, metrics=("pooled_het_skill", "cate_rmse"), n_boot=200, program_key=PROGRAM_KEY)
    assert summary["m"]["programs"] == 7 and summary["m"]["pooled_het_skill"]["programs"] == 7
    assert "programs" not in summarize(records, metrics=("cate_rmse",), n_boot=50)["m"]


def test_program_level_interval_equals_the_existing_one_without_programs():
    """Tabular cohorts (cluster = spec) and designed draws (cluster = world) keep their grouping."""

    rng = np.random.default_rng(3)
    records = []
    for c in range(6):
        for d in range(3):
            for n in (50, 100):
                records.append({"cohort_id": f"s{c}/d{d}/n{n}", "method": "m", "corpus_id": f"s{c}",
                                "dgp_id": f"s{c}/d{d}", "het_sse": float(rng.uniform(0.2, 1.2)), "het_sst": 1.0,
                                "x": float(rng.normal())})
    assert [list(map(list, c)) for c in _program_cluster_index(records)] == \
        [list(map(list, c)) for c in _cluster_index(records)]
    for out in (aggregate(records, "x", n_boot=300, null_value=0.0, program_key=PROGRAM_KEY),
                aggregate_pooled_skill(records, n_boot=300, null_value=0.0, program_key=PROGRAM_KEY)):
        assert out["programs"] == 0 and out["program_clusters"] == out["clusters"] == 6
        assert (out["program_ci_low"], out["program_ci_high"]) == (out["ci_low"], out["ci_high"])
        assert out["program_p_value"] == out["p_value"]


@pytest.mark.parametrize("draws", [1, 3])
def test_one_program_reports_no_program_level_interval(draws):
    """One program over six context sizes is one program cluster: no interval or p-value."""

    records = [r for r in _program_records(draws=draws) if r[PROGRAM_KEY] == _program_records(draws=1)[0][PROGRAM_KEY]]
    assert len(_program_cluster_index(records)) == 1
    out = aggregate_pooled_skill(records, n_boot=500, null_value=0.0, program_key=PROGRAM_KEY)
    assert out["programs"] == 1 and out["program_clusters"] == 1
    assert out["program_ci_low"] is None and out["program_ci_high"] is None and out["program_p_value"] is None
    out = aggregate(records, "cate_rmse", n_boot=500, null_value=0.0, program_key=PROGRAM_KEY)
    assert out["program_ci_low"] is None and out["program_p_value"] is None
    both = records + [dict(r, method="base", het_sse=1.0, cate_rmse=1.0) for r in records]
    for diff in (paired_pooled_skill_difference(both, "m", "base", n_boot=500, program_key=PROGRAM_KEY),
                 paired_difference(both, "m", "base", "cate_rmse", n_boot=500, program_key=PROGRAM_KEY)):
        assert diff["program_ci_low"] is None and diff["program_ci_high"] is None and diff["program_p_value"] is None


def test_one_cluster_reports_no_cluster_bootstrap_interval():
    records = [{"cohort_id": f"s0/d{d}/n{n}", "method": "m", "corpus_id": "s0", "dgp_id": f"s0/d{d}",
                "het_sse": 0.5 + 0.1 * d, "het_sst": 1.0, "x": float(d + n / 100)}
               for d in range(3) for n in (50, 100)]
    for out in (aggregate(records, "x", n_boot=300, null_value=0.0),
                aggregate_pooled_skill(records, n_boot=300, null_value=0.0)):
        assert out["clusters"] == 1 and out["mean"] is not None
        assert out["ci_low"] is None and out["ci_high"] is None and out["p_value"] is None
    both = records + [dict(r, method="base", het_sse=1.0, x=0.0) for r in records]
    for diff in (paired_pooled_skill_difference(both, "m", "base", n_boot=300),
                 paired_difference(both, "m", "base", "x", n_boot=300)):
        assert diff["ci_low"] is None and diff["ci_high"] is None and diff["p_value"] is None
    table = to_markdown(summarize(records, metrics=("pooled_het_skill", "x"), n_boot=50),
                        metrics=("pooled_het_skill", "x"))
    assert "None" not in table and "[" not in table


def test_tabular_programs_count_specs():
    records = []
    for s in range(4):
        spec = hashlib.sha256(f"spec {s}".encode()).hexdigest()
        for d in range(2):
            records.append({"cohort_id": f"{spec}/d{d}/n50", "method": "m", "corpus_id": spec,
                            "dgp_id": f"{spec}/d{d}", "dgp_spec_sha256": spec, "dgp_kind": "tabular",
                            "het_sse": 0.5, "het_sst": 1.0})
    out = aggregate_pooled_skill(records, n_boot=100, null_value=0.0, program_key=PROGRAM_KEY)
    assert out["programs"] == 4 and out["program_clusters"] == 4
    assert summarize(records, metrics=("pooled_het_skill",), n_boot=20, program_key=PROGRAM_KEY)["m"]["programs"] == 4
    # Paired endpoints count the same specs.
    both = records + [dict(r, method="base", het_sse=0.8, x=0.0) for r in records]
    for r in both:
        r["x"] = r.get("x", 1.0)
    for diff in (paired_pooled_skill_difference(both, "m", "base", n_boot=50, program_key=PROGRAM_KEY),
                 paired_difference(both, "m", "base", "x", n_boot=50, program_key=PROGRAM_KEY)):
        assert diff["programs"] == 4 and diff["program_clusters"] == 4
