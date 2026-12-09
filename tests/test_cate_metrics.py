"""Tests for the shared CATE evaluation metrics (oci/evaluation/cate_metrics.py)."""

from __future__ import annotations

import numpy as np
import pytest

from oci.evaluation.cate_metrics import (
    ORACLE_CONSTANT_REFERENCE,
    ZERO_REFERENCE,
    CohortPrediction,
    CohortTruth,
    _bootstrap_means,
    _bootstrap_ratios,
    _cluster_index,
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
    out = aggregate(records, "v", n_boot=2000, seed=0)
    assert out["clusters"] == 1 and out["draws"] == 2
    assert out["ci_low"] == 0.0 and out["ci_high"] == 1.0
    # Without draw ids every cohort is its own draw and the interval narrows.
    loose = aggregate([{k: v for k, v in r.items() if k != "dgp_id"} for r in records], "v",
                      n_boot=2000, seed=0)
    assert loose["draws"] == 6 and loose["ci_high"] - loose["ci_low"] < 1.0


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
