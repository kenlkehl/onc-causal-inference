"""Coverage of the paired patient bootstrap interfaces and resampling invariants."""

from __future__ import annotations

import argparse
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from oci.evaluation import sealed_fm_methods as fm
from oci.longitudinal import multimodal_pfn as mm
from oci.tabular_pfn import intervals as iv
from oci.tabular_pfn.cli import predict_tabular
from oci.tabular_pfn.model import SparseTabularCausalPFN
from oci.tabular_pfn.survival_curve import CurveHead
from scripts import predict_survival_curves as curve
from tests.test_multi_outcome_and_hints import _make_mm_checkpoint, _small_multi_cfg
from tests.test_sealed_fm_methods import _rows


@pytest.fixture(scope="module")
def small_net():
    torch.manual_seed(132)
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield SparseTabularCausalPFN(_small_multi_cfg(enable_rmst=True)).eval()
    finally:
        torch.set_num_threads(n)


def tiny_ci(**kwargs):
    with pytest.warns(UserWarning, match="each tail"):
        return iv.BootstrapCI(7, **kwargs)


def test_normalized_args_and_reproducible_arm_sampling():
    p = argparse.ArgumentParser()
    iv.add_ci_arguments(p, curves=True)
    assert iv.ci_from_args(p.parse_args([])) is None
    for option in ("--ci-level 0.9", "--ci-seed 1", "--ci-simultaneous"):
        with pytest.raises(ValueError, match="--ci-resamples"):
            iv.ci_from_args(p.parse_args(option.split()))
    for invalid in (
        {"level": 1},
        {"level": float("nan")},
        {"seed": -1},
        {"resamples": 1},
    ):
        with pytest.raises(ValueError):
            iv.BootstrapCI(**invalid)
    cfg = iv.ci_from_args(
        p.parse_args(["--ci-resamples", "400", "--ci-seed", "0", "--ci-simultaneous"])
    )
    assert cfg == iv.BootstrapCI(400, seed=0, simultaneous=True)
    t = np.tile([0, 1], 10)
    idx = np.stack(list(cfg.indices(t, 0)))
    assert np.unique(idx[0]).size < len(t)
    assert np.array_equal(t[idx], np.tile(t, (400, 1)))
    for f, same in ((0, True), (1, False)):
        assert np.array_equal(idx, np.stack(list(cfg.indices(t, f)))) == same
    for bad in ([0, 0, 0, 1], [0, 1, 0, 3, 1], [[0, 1]]):
        with pytest.raises(ValueError):
            next(cfg.indices(np.array(bad), 0))


def test_bootstrap_takes_paired_differences_and_bounds_ram(monkeypatch):
    t = np.tile([0, 1], 18)
    x = np.arange(len(t)) / 50
    ci = iv.BootstrapCI(200, 0.90, seed=8)

    def arms(i):
        z = x[i].mean()
        return np.array([[z, 1.1 * z], [z - 0.09, 0.7 * z]])

    resampled = np.stack([arms(i) for i in ci.indices(t, 0)])
    expected = np.quantile(
        resampled[:, :, 1] - resampled[:, :, 0], [0.05, 0.95], axis=0
    )
    point = arms(np.arange(len(t)))
    reference = iv.paired_intervals(t, point, arms, ci, outcome="binary")
    monkeypatch.setattr(iv, "_WORK_BYTES", 1)
    actual = iv.paired_intervals(t, point, arms, ci, outcome="binary")
    for key in reference:
        np.testing.assert_array_equal(actual[key], reference[key])
    for side, values in zip(("lower", "upper"), expected, strict=True):
        np.testing.assert_allclose(actual["risk_difference_ci_" + side], values)
    assert actual["risk_difference_ci_lower"][0] > 0
    assert actual["risk_treated_ci_lower"][0] - actual["risk_control_ci_upper"][0] < 0
    with pytest.raises(ValueError, match="draw 1"):
        iv.paired_intervals(t, point, lambda i: point * np.nan, ci, outcome="binary")
    with pytest.raises(ValueError, match="unavailable"):
        iv.paired_intervals(t, point, arms, ci, outcome="survival")


def test_nonvarying_bounds_and_failed_resamples_are_explicit():
    ci = tiny_ci()
    t = np.tile([0, 1], 12)
    p = np.array([[0.2, 0.8]])
    bounds = iv.paired_intervals(t, p, lambda i: p, ci, outcome="binary")
    tab = iv.append_intervals(pa.table({"id": ["a"]}), ci, bounds)
    assert tab["ci_degenerate"].to_pylist() == [True]
    assert tab["risk_control_ci_lower"].null_count == 1
    assert tab["risk_difference_ci_upper"].null_count == 1
    assert tab["ci_level"][0].as_py() == 0.95


def test_curve_bands_use_supported_times_per_patient_and_keep_contrast_units():
    ci = iv.BootstrapCI(200, 0.90, seed=43, simultaneous=True)
    t = np.tile([0, 1], 5)
    days = np.array([47.0, 162.0, 730.0])
    shape = (2, 2, 3, 2)
    rng = np.random.default_rng(420)
    point = np.ones(shape) * np.array([0.5, 20.0])
    draws = point + rng.uniform(-1, 1, (200, *shape)) * np.array([0.12, 4.0])
    # A very unstable unsupported landmark must not inflate the contrast band.
    draws[:90, :, :, 2, 0] = 0.98
    iterator = iter(draws)
    support = np.array([[5, 3, 0], [5, 4, 1]])
    r = iv.paired_intervals(
        t,
        point,
        lambda i: next(iterator),
        ci,
        outcome="curve",
        days=days,
        at_risk=support,
    )
    diff = 100 * (draws[:, :, 1, :2, 0] - draws[:, :, 0, :2, 0])
    sd = diff.std(0, ddof=1)
    z = np.quantile((diff / sd).max(-1), 0.95, axis=0)
    np.testing.assert_allclose(
        r["survival_difference_pp_band_upper"].reshape(2, 3)[:, :2], z[:, None] * sd
    )
    np.testing.assert_allclose(
        r["survival_difference_pp_ci_lower"].reshape(2, 3)[:, :2],
        np.quantile(diff, 0.05, axis=0),
    )
    for k in (
        "survival_0",
        "rmst_0_days",
        "survival_difference_pp",
        "rmst_difference_days",
    ):
        assert np.isnan(r[k + "_ci_upper"][2::3]).all()
        assert np.isnan(r[k + "_band_lower"][2::3]).all()
    assert np.isfinite(r["survival_1_ci_lower"]).all()
    assert not r["ci_degenerate"].any()


def tables(n=54):
    rng = np.random.default_rng(124)
    a = np.arange(n) % 2
    return pa.table(
        {
            "patient_id": np.arange(n) + 100,
            "x": rng.normal(size=n),
            "group": np.where(rng.normal(size=n) < 0.5, "alpha", "beta"),
            "treatment_indicator": a,
            "outcome_indicator": (np.arange(n) // 2) % 2,
            "event_time": np.where(
                a == 0, rng.uniform(10, 220, n), rng.uniform(10, 680, n)
            ),
            "event_indicator": rng.integers(2, size=n),
        }
    )


@pytest.mark.parametrize(
    "otype,field",
    [
        ("binary", "risk_difference"),
        ("continuous", "treatment_effect"),
        ("rmst", "rmst_difference_days"),
    ],
)
def test_tabular_point_preserved_and_context_only_refitting(
    small_net, tmp_path, otype, field
):
    data = tables()
    c, q = tmp_path / "context.parquet", tmp_path / "queries.parquet"
    train = data.slice(0, 48)
    if otype == "continuous":
        train = train.set_column(
            4, "outcome_indicator", pa.array(40.0 + 5.0 * np.arange(48))
        )
    pq.write_table(train, c)
    pq.write_table(data.slice(48).select(["patient_id", "x", "group"]), q)
    opts = {
        "outcome_type": otype,
        "feature_cols": ["x", "group"],
        "modifier_cols": ["group"],
        "horizon_days": 180 if otype == "rmst" else None,
        "query_batch_size": 2,
    }
    p0, p1 = tmp_path / "default.parquet", tmp_path / "bootstrap.parquet"
    predict_tabular(small_net, c, q, p0, **opts)
    ci = tiny_ci(seed=17)
    with patch.object(small_net, "condition", wraps=small_net.condition) as calls:
        predict_tabular(small_net, c, q, p1, ci=ci, **opts)
    assert calls.call_count == 1 + ci.resamples
    assert all(c.kwargs["role_hints"] is not None for c in calls.call_args_list)
    original, actual = pq.read_table(p0), pq.read_table(p1)
    assert actual.select(original.column_names).equals(original)
    assert actual["ci_resamples"].to_pylist() == [7] * 6
    assert actual["ci_seed"].to_pylist() == [17] * 6
    hi, lo = [actual[field + "_ci_" + s].to_numpy() for s in ("upper", "lower")]
    assert (hi > lo).all()
    if otype == "continuous":
        assert (actual["outcome_control_ci_upper"].to_numpy() > 5).all()
    if otype == "rmst":
        assert (actual["rmst_control_days_ci_lower"].to_numpy() > 1).all()
        assert (actual["rmst_treated_days_ci_upper"].to_numpy() <= 180).all()
        assert actual["ci_at_risk_control"][0].as_py() == int(
            np.sum(
                (train["event_time"].to_numpy() >= 180)
                & (train["treatment_indicator"].to_numpy() == 0)
            )
        )
    with pytest.raises(ValueError, match="disjoint"):
        predict_tabular(small_net, c, c, tmp_path / "bad.parquet", ci=ci, **opts)


def test_single_cohort_split_matches_explicit_context_without_query_labels(
    small_net, tmp_path
):
    full = tables()
    seed, n = 73, 42
    chosen = np.zeros(len(full), dtype=bool)
    chosen[np.random.default_rng(seed).choice(len(full), n, replace=False)] = True
    source = tmp_path / "all.parquet"
    ctx, query = tmp_path / "train.parquet", tmp_path / "query.parquet"
    pq.write_table(full, source)
    pq.write_table(full.filter(chosen), ctx)
    q = full.filter(~chosen).select(["patient_id", "x", "group"])
    pq.write_table(q, query)
    ci = tiny_ci(seed=913)
    a, b, c = [tmp_path / name for name in ("a.parquet", "b.parquet", "c.parquet")]
    predict_tabular(small_net, source, None, a, context_size=n, seed=seed, ci=ci)
    predict_tabular(small_net, ctx, query, b, ci=ci)
    predict_tabular(
        small_net, source, None, c, context_size=n, seed=seed, ci=tiny_ci(seed=914)
    )
    x, y, z = map(pq.read_table, (a, b, c))
    assert x.equals(y)
    assert x["patient_id"].equals(q["patient_id"])
    for name in ("patient_id", "risk_control", "risk_treated", "risk_difference"):
        assert x[name].equals(z[name])
    assert not x["risk_difference_ci_upper"].equals(z["risk_difference_ci_upper"])


def test_cv_never_bootstraps_the_held_out_patient(monkeypatch, small_net, tmp_path):
    source = tmp_path / "source.parquet"
    pq.write_table(tables(), source)
    from oci.tabular_pfn import cli

    pp = cli.TabularPreprocessor
    original_fit = pp.fit_transform
    original_transform = pp.transform
    splits = []

    def fit(self, table, *args):
        self.fit_ids = table["patient_id"].to_pylist()
        return original_fit(self, table, *args)

    def transform(self, table, *args):
        q = table["patient_id"].to_pylist()
        if q != self.fit_ids:
            assert not set(self.fit_ids).intersection(q)
            splits.append((self.fit_ids, q))
        return original_transform(self, table, *args)

    monkeypatch.setattr(pp, "fit_transform", fit)
    monkeypatch.setattr(pp, "transform", transform)
    ci = tiny_ci()
    for i in range(2):
        predict_tabular(
            small_net,
            source,
            None,
            tmp_path / f"pred{i}.parquet",
            cv_folds=3,
            ci=ci,
            seed=1,
        )
    scored = pq.read_table(tmp_path / "pred0.parquet")
    assert set(scored["cv_fold"].to_pylist()) == {0, 1, 2}
    assert set(scored["ci_context_size"].to_pylist()) == {36}
    assert len(splits) == 2 * 3 * (ci.resamples + 1)
    for j in range(0, len(splits), 8):
        rows, query = splits[j]
        for resampled, qu in splits[j + 1 : j + 8]:
            assert set(resampled) <= set(rows) and qu == query
    a, b = [pq.read_table(tmp_path / f"pred{i}.parquet") for i in range(2)]
    assert (
        a.equals(b)
        and a["patient_id"].to_pylist() == tables()["patient_id"].to_pylist()
    )


def test_curve_cli_off_grid_ids_units_and_missing_tail(tmp_path, small_net):
    from oci.tabular_pfn.prior import PriorConfig
    from oci.tabular_pfn.training import save_tabular_checkpoint
    from scripts import pilot_survival_curves as pilot

    ctx, qr = tmp_path / "c.parquet", tmp_path / "q.parquet"
    data = tables()
    pq.write_table(data.slice(0, 48), ctx)
    pq.write_table(data.slice(48).select(["patient_id", "x", "group"]), qr)
    torch.manual_seed(4)
    head = CurveHead().eval()
    backbone, checkpoint = tmp_path / "mixed.pt", tmp_path / "head.pt"
    prior = PriorConfig(continuous_outcome_prob=.25, survival_outcome_prob=.25, survival_estimand="rmst")
    save_tabular_checkpoint(backbone, small_net, None, 1, {}, prior)
    info = {"sources": {pilot.ENCODER: pilot.digest(pilot.ROOT / pilot.ENCODER)},
            "backbone_sha256": pilot.digest(backbone)}
    pilot._save(checkpoint, head, pilot.TrainingConfig(mode="curve"), info, info, [])
    args = argparse.Namespace(
        backbone=backbone,
        checkpoint=checkpoint,
        device="cpu",
        context=ctx,
        queries=qr,
        features=["x", "group"],
        time_unit="days",
        landmarks=[47, 365, 547.5, 1825],
        landmark_unit="days",
        id_col="patient_id",
        treatment_col="treatment_indicator",
        time_col="event_time",
        event_col="event_indicator",
        output=tmp_path / "out.parquet",
        ci_resamples=7,
        ci_seed=3,
        ci_simultaneous=True,
    )
    with pytest.warns(UserWarning, match="each tail"):
        first = curve.predict(args)
    assert len(first) == 24
    assert first["horizon_days"].to_pylist() == args.landmarks * 6
    assert first["survival_0_ci_lower"].null_count == 18
    assert first["survival_1_ci_lower"].null_count == 6
    assert first["rmst_difference_days_band_upper"].null_count == 18
    assert first["survival_difference_pp_ci_lower"].null_count == 18
    assert first["band_method"].to_pylist()[0] == "two_sided_standardized_percentile_extrema"
    args.output = tmp_path / "partial.csv"
    args.landmarks = [47 / 7, 547.5 / 7]
    args.landmark_unit = "weeks"
    args.ci_simultaneous = False
    with pytest.warns(UserWarning, match="each tail"):
        second = curve.predict(args)
    assert "band_method" not in second.column_names
    for col in (
        "survival_0_ci_lower",
        "survival_1_ci_upper",
        "survival_difference_pp_ci_lower",
        "rmst_1_days_ci_upper",
    ):
        np.testing.assert_allclose(
            first[col].to_numpy()[::2],
            second[col].to_numpy(),
            equal_nan=True,
            rtol=2e-5,
            atol=3e-5,
        )
    assert "rmst_difference_days_ci_lower" in args.output.read_text().splitlines()[0]
    # Truncate follow-up exactly at month 1. 365/12 rounds down in float32.
    raw = data.slice(0, 48)
    u = np.minimum(raw["event_time"].to_numpy(), 365 / 12)
    raw = raw.set_column(5, "event_time", pa.array(u))
    raw = raw.set_column(6, "event_indicator", pa.array((u < 365 / 12).astype(int)))
    pq.write_table(raw, ctx)
    args.output = tmp_path / "months.parquet"
    args.landmarks = [1, 1.01]
    args.landmark_unit = "months"
    with pytest.warns(UserWarning, match="each tail"):
        months = curve.predict(args)
    assert (months["at_risk_0"].to_numpy()[::2] > 0).all()
    assert (months["at_risk_1"].to_numpy()[::2] > 0).all()
    actual = months["survival_difference_pp_ci_lower"].to_numpy()
    assert np.isfinite(actual[::2]).all() and np.isnan(actual[1::2]).all()
    args.output = tmp_path / "duplicates.parquet"
    args.landmarks = [1, 1.0000000001]
    with pytest.raises(ValueError, match="distinct positive landmarks"):
        curve.predict(args)


@pytest.mark.parametrize(
    "otype,field",
    [
        ("binary", "risk_difference"),
        ("continuous", "treatment_effect"),
        ("rmst", "rmst_difference_days"),
    ],
)
def test_multimodal_reuses_encodings_with_patient_level_resampling(
    tmp_path, small_net, monkeypatch, otype, field
):
    monkeypatch.setattr(fm, "enable_determinism", dict)
    run_dir, _, _ = _make_mm_checkpoint(
        tmp_path, multi_outcome=True, rmst=otype == "rmst"
    )
    data = _rows(11, 34)
    for j, row in enumerate(data):
        row["age"] = 50.0 + 0.2 * j
        if j < 28:
            row["treatment_indicator"] = j % 2
            if otype == "rmst":
                row["event_time"] = 10.0 + j
                row["event_indicator"] = j % 3 != 0
            else:
                row["outcome_indicator"] = (
                    (j // 2) % 2 if otype == "binary" else 3.0 + j / 7
                )
    c, q, out = (tmp_path / f"{name}.parquet" for name in ("c", "q", "o"))
    pq.write_table(pa.Table.from_pylist(data[:28]), c)
    pq.write_table(pa.Table.from_pylist(data[28:]), q)
    args = [
        "predict",
        "--run-dir",
        str(run_dir),
        "--device",
        "cpu",
        "--context",
        str(c),
        "--queries",
        str(q),
        "--output",
        str(out),
        "--outcome-type",
        otype,
        "--low-memory",
        "--batch-size",
        "8",
        "--notes-only",
        "--modifier-cols",
        "age",
        "--ci-resamples",
        "4",
    ]
    if otype == "rmst":
        args += ["--horizon-days", "20"]
    seen = []
    old = fm.PatientEncodingCache.encode_patient
    learned = fm.multimodal_pfn_learned_columns
    serialized = fm.cohort_rows
    count = {"temporal": 0, "serialize": 0, "retention": 0}
    retention = mm.check_chunk_retention

    def track(name, fun):
        def wrapper(*a, **kw):
            count[name] += 1
            return fun(*a, **kw)
        return wrapper

    monkeypatch.setattr(fm, "multimodal_pfn_learned_columns", track("temporal", learned))
    monkeypatch.setattr(fm, "cohort_rows", track("serialize", serialized))
    monkeypatch.setattr(mm, "check_chunk_retention", track("retention", retention))

    def encode(self, row):
        seen.append(row["patient_id"])
        return old(self, row)

    monkeypatch.setattr(fm.PatientEncodingCache, "encode_patient", encode)
    raw_predict = fm.MultimodalTabularPFNMethod.predict
    calls = []

    def check(self, inputs):
        ids = inputs.context.patient_id.to_list()
        assert tuple(ids) == inputs.spec.context_ids
        assert inputs.query.patient_id.to_list() == [r["patient_id"] for r in data[28:]]
        for j, pid in enumerate(ids):
            original = data[int(pid.split("_")[-1])]
            assert inputs.t_ctx[j] == original["treatment_indicator"]
            assert (
                inputs.y_ctx[j]
                == original["event_time" if otype == "rmst" else "outcome_indicator"]
            )
            if otype == "rmst":
                assert inputs.event_ctx[j] == original["event_indicator"]
        calls.append(len(set(ids)))
        return raw_predict(self, inputs)

    monkeypatch.setattr(fm.MultimodalTabularPFNMethod, "predict", check)
    with pytest.warns(UserWarning, match="each tail"):
        mm.main(args)
    assert count == {"temporal": 1, "serialize": 1, "retention": 1}
    assert len(seen) == len(set(seen)) == len(data)
    assert calls[0] == 28 and len(calls) == 5 and max(calls[1:]) < 28
    tab = pq.read_table(out)
    assert tab["ci_resamples"].to_pylist() == [4] * 6
    assert tab[field + "_ci_lower"].null_count == 0
    assert np.all(
        tab[field + "_ci_upper"].to_numpy() > tab[field + "_ci_lower"].to_numpy()
    )
