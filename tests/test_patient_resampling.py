"""Regression checks for the December patient-interval review."""

from collections import Counter
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from oci.longitudinal.note_numbers import (
    apply_context_robust_scaling,
    extract_dedup_tfidf_features,
)
from oci.tabular_pfn import intervals as iv
from oci.tabular_pfn.cli import predict_tabular
from oci.tabular_pfn.model import (
    SparseTabularCausalPFN,
    TabularModelConfig,
    _fit_ard_loo_cv_ridge,
    _PatientGroups,
)
from oci.tabular_pfn.preprocessing import TabularPreprocessor
from tests.test_multi_outcome_and_hints import _small_multi_cfg


@pytest.mark.parametrize("d", [3, 12])
def test_whole_patient_deletion_matches_brute_force(d):
    gen = torch.Generator().manual_seed(92017)
    design = torch.randn(8, d, dtype=torch.float64, generator=gen)
    design[:, 0] = 1.0
    # Two different patients can legitimately have the same covariates.
    design[2] = design[1]
    response = torch.randn(8, generator=gen, dtype=torch.float64)
    ids = np.array([7, 1, 4, 1, 3, 1, 3, 4, 0, 6, 2])
    a, y = design[ids], response[ids]
    groups = _PatientGroups.from_rows(ids, len(ids), a.device)
    grid = torch.tensor([0.5, 4.0, 25.0, 500.0], dtype=a.dtype)
    fit, pred = _fit_ard_loo_cv_ridge(
        a, y, grid, 3.0, loo_mode="exact", patient_groups=groups
    )
    per_penalty, full = [], []
    for lam in grid:
        eye = torch.eye(d, dtype=a.dtype) * lam
        eye[0, 0] = 1e-4

        def refit(mask):
            return torch.linalg.solve(a[mask].T @ a[mask] + eye, a[mask].T @ y[mask])

        per_penalty.append(
            torch.stack([a[i] @ refit(ids != j) for i, j in enumerate(ids)])
        )
        full.append(refit(np.ones(len(ids), bool)))
    per_penalty = torch.stack(per_penalty)
    mse = ((y[None, :] - per_penalty) ** 2).mean(1)
    alpha = (-3 * (mse - mse.min()) / mse.std(unbiased=False)).softmax(0)
    torch.testing.assert_close(fit.alpha, alpha)
    torch.testing.assert_close(fit.weights, alpha @ torch.stack(full))
    torch.testing.assert_close(pred, alpha @ per_penalty)
    assert _PatientGroups.from_rows(np.arange(8), 8, a.device) is None


@pytest.mark.parametrize("precision", ["original", "mixed"])
@pytest.mark.parametrize("hybrid", [False, True])
@torch.inference_mode()
def test_rmst_patient_resampling_matches_refitting_every_ridge(precision, hybrid):
    """Check the full prediction including the weighted censoring working fit."""
    from oci.longitudinal import multimodal_pfn as mm
    from oci.tabular_pfn import model as tab

    torch.manual_seed(84201)
    head = SparseTabularCausalPFN(_small_multi_cfg(
        enable_rmst=True, ridge_precision=precision, loo_max_leverage=1.0,
    )).eval()
    model = mm.MultimodalTabularPFN(
        torch.nn.Identity(), SimpleNamespace(pad_token="pad"), head,
        mm.MultimodalPFNConfig(learned_temporal_dim=3, event_width=32, event_layers=1, event_heads=4),
    ).eval()
    ids = torch.tensor([5, 0, 8, 7, 9, 2, 4, 3, 10, 5, 1, 6, 5, 2, 1, 9, 10, 3, 10, 10])
    x, q = torch.randn(12, 9)[ids], torch.randn(4, 9)
    t = ids % 2
    time = torch.tensor([.2, .3, .2, 1., .9, .7, .7, .8, .5, 1., .35, 1.])[ids]
    event = ((ids % 3 != 0) & (time < 1.)).float()
    kw = {"outcome_type": "rmst", "event_ctx": event, "bootstrap_rows": ids.numpy()}

    def predict():
        if hybrid:
            ol, prop, scale, _ = model._condition_and_query_hybrid(
                x[:, :-3], x[:, -3:], t, time, q[:, :-3], q[:, -3:], **kw,
            )
        else:
            ol, prop, scale, _ = head(x, t, time, q, **kw)
        mu = head.risks(ol, scale)
        return mu, mu.diff(dim=1), prop.sigmoid()

    def brute(a, y, grid, temperature, *, intercept_reg=1e-4, **kwargs):
        assert kwargs.get("patient_groups") is not None
        assert kwargs["max_leverage"] == 1.0  # all penalties participate
        a, y = a.double(), y.double()
        penalty = torch.diag_embed(grid.double()[:, None].expand(-1, a.shape[1]))
        penalty[:, 0, 0] = intercept_reg

        def solve(X, target):
            return torch.linalg.solve(X.T @ X + penalty, X.T @ target)

        # Retain the expanded sample weights throughout. Remove all copies
        # of one patient at a time, including in the Cox working regression.
        held = torch.empty(len(grid), len(ids), dtype=torch.float64)
        for patient in ids.unique():
            keep = ids != patient
            held[:, ~keep] = solve(a[keep], y[keep]) @ a[~keep].T
        mse = (held - y).square().mean(1)
        alpha = (-temperature * (mse - mse.min()) / mse.std(unbiased=False).clamp_min(1e-5)).softmax(0)
        fit = tab.RidgeFit(weights=(alpha @ solve(a, y)).float(),
                           chol=torch.linalg.cholesky(a.T @ a + penalty).float(), alpha=alpha.float())
        return fit, (alpha @ held).float()

    actual = predict()
    with patch.object(mm if hybrid else tab, "_fit_ard_loo_cv_ridge", side_effect=brute) as solve:
        expected = predict()
    assert solve.call_count == 5  # two propensities, working hazard, outcome and CATE
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=1e-4)


def test_grouped_penalty_does_not_reward_predicting_duplicate_white_noise():
    # Compare the direction over matched independent draws. The expected
    # optimal regularization can differ when effective sample size changes.
    grid = torch.tensor([1.0, 10.0, 100.0, 400.0, 2000.0, 10000.0, 100000.0])
    estimates = []
    for k in range(5):
        gen = torch.Generator().manual_seed(6481 + k)
        a = torch.randn(400, 300, generator=gen)
        a[:, 0] = 1
        y = torch.randn(400, generator=gen)
        idx = torch.randint(len(a), (len(a),), generator=gen)
        groups = _PatientGroups.from_rows(idx.numpy(), len(a), "cpu")
        penalties = []
        for x, z, patients in (
            (a, y, None),
            (a[idx], y[idx], None),
            (a[idx], y[idx], groups),
        ):
            fit, _ = _fit_ard_loo_cv_ridge(
                x,
                z,
                grid,
                3.0,
                loo_mode="exact",
                max_leverage=0.98,
                patient_groups=patients,
            )
            penalties.append(float(fit.alpha @ grid))
        estimates.append(penalties)
    base, duplicated, corrected = np.median(estimates, axis=0)
    assert min(base, corrected) > 10 * duplicated
    assert 0.5 < corrected / base < 2.0


def test_unsupported_horizon_skips_draws_and_validates_metadata():
    cfg = iv.BootstrapCI(400)
    k = dict(
        treatment=np.array([0, 1, 1, 0]),
        point=np.array([[10.0, 20.0]]),
        predict=lambda x: pytest.fail("should not call model"),
        ci=cfg,
        outcome="rmst",
        days=[90.0],
        at_risk=np.zeros((2, 1)),
    )
    result = iv.paired_intervals(**k)
    assert np.isnan(result["rmst_difference_days_ci_upper"]).all()
    assert not result["ci_degenerate"].any()
    for fail in ({"at_risk": [[1.5], [0]]}, {"fold": -1}, {"fold": 1.5}):
        with pytest.raises(ValueError):
            iv.paired_intervals(**{**k, **fail})


def test_disabled_checkpoint_endpoints_and_legacy_aliases():
    m = SparseTabularCausalPFN(_small_multi_cfg(enable_rmst=True))
    saved = dict(model=asdict(m.cfg), weights=m.state_dict())
    for p, disabled in (
        (
            {"continuous_outcome_prob": 0, "survival_outcome_prob": 0},
            ["continuous", "survival", "tte", "cox", "rmst"],
        ),
        (
            {"continuous_outcome_prob": 1.0, "survival_outcome_prob": 0},
            ["binary", "rmst"],
        ),
        ({"survival_outcome_prob": 0.5}, ["rmst"]),
        (
            {"survival_outcome_prob": 0.5, "survival_estimand": "rmst"},
            ["cox", "time-to-event"],
        ),
    ):
        head = SparseTabularCausalPFN.from_checkpoint(dict(saved, prior=p), "cpu")
        for key in disabled:
            with pytest.raises(ValueError):
                head.check_outcome_type(key)
    with pytest.raises(ValueError, match="rmst_full_support"):
        TabularModelConfig(rmst_full_support=True)


def test_preflight_ids_support_no_fold_leakage_and_constant_small_draws(tmp_path):
    m = SparseTabularCausalPFN(_small_multi_cfg(enable_rmst=True)).eval()
    with pytest.warns(UserWarning, match="tail"):
        cfg = iv.BootstrapCI(8, seed=78)
    c, q = tmp_path / "c.parquet", tmp_path / "q.parquet"
    ctx = pa.table(
        dict(
            patient_id=[101, 102, 103, 104, 105],
            treatment_indicator=[0, 1, 0, 1, 0],
            outcome_indicator=[1, 1, 0, 0, 1],
            event_time=[364.99999, 365.0, 50.0, 10.0, 100.0],
            event_indicator=[0, 0, 1, 1, 1],
            x=[1.0, 0.0, 0.0, 0.0, 0.0],
        )
    )
    pq.write_table(ctx, c)
    with patch.object(m, "condition", side_effect=AssertionError("premature scoring")):
        with pytest.raises(ValueError, match="two context"):
            predict_tabular(m, c, None, tmp_path / "folds", cv_folds=5, ci=cfg)
        for query in (
            pa.table({"x": [0]}),
            pa.table({"patient_id": [101.0], "x": [0]}),
        ):
            pq.write_table(query, q)
            with pytest.raises(ValueError, match="patient ID|disjoint"):
                predict_tabular(m, c, q, tmp_path / "fail", ci=cfg)
        with pytest.raises(ValueError, match="interval column"):
            predict_tabular(m, c, q, tmp_path / "fail", id_col="risk_control")
        with pytest.raises(ValueError, match="--time-col"):
            predict_tabular(m, c, q, tmp_path / "fail", event_col="anything")
    pq.write_table(pa.table({"patient_id": [106], "x": [0.0]}), q)
    predict_tabular(
        m, c, q, tmp_path / "ok", outcome_type="rmst", horizon_days=365.0, ci=cfg
    )
    out = pq.read_table(tmp_path / "ok")
    assert out["ci_at_risk_control"].to_pylist() == [0]
    assert out["ci_at_risk_treated"].to_pylist() == [1]
    assert out["rmst_difference_days_ci_lower"].null_count == 1


@pytest.mark.parametrize(
    "outcome,label,bad,reason",
    [("binary", "outcome_indicator", 2., "Binary outcome"),
     ("continuous", "outcome_indicator", np.nan, "finite"),
     ("rmst", "event_time", 0., "positive follow-up"),
     ("rmst", "event_indicator", 2, "binary event")],
)
def test_outcomes_invalid_only_in_first_validation_fold_fail_before_scoring(tmp_path, outcome, label, bad, reason):
    seed = 7381
    # The first shuffled control belongs to the first held-out fold.
    idx = np.random.default_rng(seed).permutation(np.arange(0, 16, 2))[0]
    data = {
        "band_id": np.arange(16), "treatment_indicator": np.arange(16) % 2,
        "outcome_indicator": (np.arange(16) // 2 % 2).astype(float),
        "event_time": np.full(16, 180.), "event_indicator": np.arange(16) // 3 % 2,
        "x": np.arange(16) / 10.,
    }
    data[label][idx] = bad
    c = tmp_path / "cohort.parquet"
    pq.write_table(pa.table(data), c)
    m = SparseTabularCausalPFN(_small_multi_cfg(enable_rmst=True)).eval()
    with pytest.warns(UserWarning, match="tail"):
        ci = iv.BootstrapCI(8)
    with (
        patch.object(m, "condition", side_effect=AssertionError("premature scoring")),
        pytest.raises(ValueError, match=reason),
    ):
        predict_tabular(
            m, c, None, tmp_path / "out", cv_folds=2, ci=ci, id_col="band_id",
            seed=seed, outcome_type=outcome, horizon_days=180. if outcome == "rmst" else None,
        )
    assert not (tmp_path / "out").exists()


def test_resampled_distinct_support_and_stable_coding():
    original = pa.table({"grade": ["A"] * 6 + ["B"] * 5})
    base = TabularPreprocessor(drop_reference_level=True)
    base.fit(original, ["grade"])
    assert base.feature_names == ["grade==B"]
    for rows, expected in (
        ([0, 1, 2, 6, 7, 8, 9, 10, 7, 8, 8], ["grade==B"]),
        ([0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6], []),
    ):
        pp = TabularPreprocessor(
            drop_reference_level=True,
            reference_levels=base.reference_levels,
            bootstrap_rows=np.array(rows),
        )
        pp.fit(original.take(rows), ["grade"], allow_empty=True)
        assert pp.feature_names == expected
    x, q = apply_context_robust_scaling(
        torch.tensor([[4.0], [4.0], [float("nan")]]),
        torch.tensor([[2.0]]),
        bootstrap_rows=np.array([0, 0, 1]),
    )
    assert x.isnan().all() and q.isnan().all()


def test_resampled_tfidf_counts_distinct_patients_and_weights_idf():
    from oci.longitudinal.multimodal_pfn import (
        ExplicitFeatureConfig,
        PrecomputedCohortFeatures,
        assemble_explicit_features_from_precomputed,
    )

    ids = np.array([0, 0, 0, 1, 2, 3, 4, 5])
    patients = [Counter(alpha=1, singleton=6), Counter(alpha=1, beta=1), Counter(beta=1),
                Counter(), Counter(), Counter()]
    queries = [Counter(alpha=1, beta=1, singleton=4), Counter(singleton=1)]
    n = len(ids)
    pre = PrecomputedCohortFeatures(
        x_struct=torch.empty(n + 2, 0), x_nadir_peak=None, code_raw=None, lex_raw=None,
        sb_all=None, sb_latest=None, note_ngrams=[patients[i] for i in ids] + queries,
    )
    cfg = ExplicitFeatureConfig(sent_km_k=0, num_km_k=0, lex_svd_dim=0, lex_tfidf_dim=3)
    x, q, names = assemble_explicit_features_from_precomputed(
        pre, 0, n, n, n + 2, cfg, include_struct=False, bootstrap_rows=ids,
    )
    assert set(names) == {"tfidf:alpha", "tfidf:beta", "tfidf_pad_0"}
    assert not q[1].any()
    torch.testing.assert_close(x[3], q[0])
    # Two distinct patients per term, but four vs two draws for IDF.
    ratio = q[0, names.index("tfidf:alpha")] / q[0, names.index("tfidf:beta")]
    assert ratio.item() == pytest.approx((1 + np.log(9 / 5)) / (1 + np.log(9 / 3)))


def test_tfidf_empty_vocabulary_never_falls_back_to_singleton_terms():
    for ids in (None, np.array([8, 8, 8, 3])):
        ctx = [Counter(a=1), Counter(b=1)] if ids is None else [Counter(a=1)] * 3 + [Counter(b=1)]
        c, q, names = extract_dedup_tfidf_features(
            ctx, [Counter(a=2)], "cpu", max_cols=2, bootstrap_rows=ids,
        )
        assert not c.any() and not q.any()
        assert names == ["tfidf_pad_0", "tfidf_pad_1"]
    for invalid in ([0], [-1, 0], [0.1, 1.0]):
        with pytest.raises(ValueError, match="index per context"):
            extract_dedup_tfidf_features([Counter(), Counter()], [], "cpu", bootstrap_rows=invalid)


def test_cached_tfidf_also_rejects_singletons_and_query_support():
    from oci.longitudinal.note_numbers import project_dedup_tfidf_from_dense
    from oci.longitudinal.rich_cache import tfidf_from_term_counts

    # Term 0 appears repeatedly in one context chart and in both queries.
    # Only a second context patient could qualify it.
    ctx = torch.tensor([[5., 0.], [0., 1.], [0., 0.]])
    query = torch.tensor([[1., 0.], [1., 1.]])

    def triples(x):
        rows, cols = x.nonzero(as_tuple=True)
        return rows.numpy(), cols.numpy(), x[rows, cols].numpy()

    for c, q in (
        project_dedup_tfidf_from_dense(ctx, query, max_cols=4),
        tfidf_from_term_counts(triples(ctx), triples(query), 3, 2, np.arange(2), "cpu", max_cols=4),
    ):
        assert c.shape == (3, 4) and q.shape == (2, 4)
        assert not c.any() and not q.any()
