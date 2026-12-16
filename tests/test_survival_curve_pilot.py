"""Numerics, leakage barriers and invariants for the tabular curve experiment."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pytest
import scipy.integrate
import torch

from causal_programs import rmst
from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig
from oci.tabular_pfn.presets import get_preset
from oci.tabular_pfn.survival_curve import (
    ENDS,
    LANDMARKS,
    N_INPUTS,
    CurveHead,
    CurveInputs,
    CurvePilotPFN,
    as_days,
    curve_values,
    encode_study,
    followup_support,
    interval_data,
    observed_nll,
)
from scripts.pilot_survival_curves import (
    MODES,
    TrainingConfig,
    _tensor_data,
    fit,
    load_head,
    objective,
)
from scripts.predict_survival_curves import as_table, from_tables, predict
from scripts.prepare_survival_curves import digest, prepare, read_split, set_device
from scripts.survival_curve_data import (
    MAX_STUDIES,
    episode_seed,
    limit_context,
    make_episode,
    oracle_curves,
)


@pytest.fixture(scope="module")
def tiny_pfn():
    cfg = TabularModelConfig(
        **{
            **get_preset("SparseTabularCausalPFN")["model"],
            "col_dim": 32,
            "study_width": 32,
            "study_layers": 2,
            "col_attn_layers": 1,
            "heads": 4,
            "bins": 17,
            "top_k_nuis": 24,
            "top_k_cate": 16,
            "attn_slots": 12,
            "pair_top_k": 8,
            "epi_pair_k": 10,
            "ridge_grid_size": 5,
        }
    )
    torch.manual_seed(111)
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield SparseTabularCausalPFN(cfg).eval()
    finally:
        torch.set_num_threads(n)


@pytest.fixture
def context():
    rng = np.random.default_rng(211)
    x = rng.normal(size=(128, 4))
    x[::7, 0] = np.nan
    arm = np.tile([1, 0], 64)
    u = rng.exponential(700.0, 128)
    d = rng.integers(0, 2, 128)
    return CurveInputs(x, arm, u, d, rng.normal(size=(6, 4)))


def test_days_and_partial_censoring():
    np.testing.assert_allclose(as_days([0, 1, 5], "years"), [0, 365, 1825])
    np.testing.assert_allclose(as_days([12, 60], "months"), [365, 1825])
    np.testing.assert_allclose(as_days([1, 2], "weeks"), [7, 14])
    for values, unit in (([1], "h"), ([-1], "days"), ([float("nan")], "months")):
        with pytest.raises(ValueError):
            as_days(values, unit)
    u = torch.tensor([1, 30, 47, 60, 1825, 1826])
    d = torch.tensor([1, 1, 0, 1, 1, 1])
    exposure, fail = interval_data(u, d)
    torch.testing.assert_close(exposure.sum(-1), u.float().clamp(max=1825))
    assert fail.sum(-1).tolist() == [1, 1, 0, 1, 1, 0]
    assert fail[1, 0] == fail[3, 1] == fail[4, -1] == 1
    assert exposure[2, :3].tolist() == [30, 17, 0]
    for days, events in (([0], [1]), ([1], [0.1]), ([-1], [0]), ([float("inf")], [1])):
        with pytest.raises(ValueError):
            interval_data(torch.tensor(days), torch.tensor(events))


def test_observed_likelihood_and_exact_gradient_mask():
    rate = torch.full((3, 2, len(ENDS)), 2.0, requires_grad=True)
    a = torch.tensor([0, 1, 1])
    u = torch.tensor([47.0, 60.0, 1826.0])
    d = torch.tensor([0.0, 1.0, 1.0])
    val = observed_nll(rate, a, u, d)
    expected = np.array([2 * 47 / 365, 2 * 60 / 365 - np.log(2 / 365), 10.0])
    np.testing.assert_allclose(val.detach().numpy(), expected, rtol=1e-6)
    val.sum().backward()
    grad = rate.grad
    assert not torch.any(grad[torch.arange(3), 1 - a])
    np.testing.assert_allclose(grad[0, 0, :2], [30 / 365, 17 / 365], rtol=1e-6)
    assert not torch.any(grad[:2, :, 2:])
    assert grad[1, 1, 1].item() == pytest.approx(30 / 365 - 0.5)
    with pytest.raises(ValueError):
        observed_nll(rate, 2 * a, u, d)


def test_arbitrary_ordered_and_unordered_landmarks():
    r = torch.tensor([0.0, 1e-8, 0.5, 45.0]).view(-1, 1).expand(-1, len(ENDS)).requires_grad_()
    t = np.array([1825.0, 0.0, 31.0, 47.0, 730.0, 992.0, 31.0, 180.0])
    s, m = curve_values(r, t)
    h = np.array([0.0, 1e-8, 0.5, 45.0])[:, None] / 365.0
    np.testing.assert_allclose(s.detach(), np.exp(-h * t), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(
        m[1:].detach(), -np.expm1(-h[1:] * t) / h[1:], rtol=2e-6, atol=2.0e-5
    )
    np.testing.assert_allclose(m[0].detach(), t)
    (m.sum() + s.sum()).backward()
    assert torch.isfinite(r.grad).all()
    for times in ([-1], [float("nan")], [1825.01], []):
        with pytest.raises(ValueError):
            curve_values(r, times)


def test_piecewise_exact_area_and_no_proportionality():
    times = np.asarray([1, 72, 120, 121, 360, 600, 1500, 1825])
    hazards = torch.ones(1, 2, len(ENDS))
    hazards[0, 1, :4] = 4.0
    hazards[0, 1, 4:] = 0.1
    s, m = curve_values(hazards, times)
    exact = np.exp(-(4 * np.minimum(120, times) + 0.1 * np.maximum(times - 120, 0)) / 365.0)
    np.testing.assert_allclose(s[0, 1], exact, rtol=1e-6)
    target = 365 / 4 * (-np.expm1(-4 * np.minimum(times, 120) / 365)) + np.exp(
        -4 * 120 / 365
    ) * 365 / 0.1 * (-np.expm1(-0.1 * np.maximum(times - 120, 0) / 365))
    np.testing.assert_allclose(m[0, 1], target, rtol=1.0e-6)
    assert s[0, 1, 0] < s[0, 0, 0] and s[0, 1, -1] > s[0, 0, -1]


def test_monotonicity_and_coherence():
    torch.manual_seed(888)
    raw = torch.randn(9, 2, len(ENDS), requires_grad=True)
    s, m = curve_values(raw.exp())
    full = curve_values(raw.exp(), list(ENDS))
    torch.testing.assert_close(s, full[0], atol=5e-7, rtol=1e-6)
    torch.testing.assert_close(m, full[1], atol=2e-4, rtol=1e-6)
    assert ((s >= 0) & (s <= 1)).all()
    assert (s.diff() <= 0).all() and (m.diff() >= 0).all()
    widths = torch.tensor(ENDS).diff(prepend=torch.tensor([0]))
    slopes = m.diff(prepend=torch.zeros_like(m[..., :1])) / widths
    assert (slopes >= s - 3e-6).all() and (slopes <= 1.0 + 1.0e-6).all()
    assert (slopes.diff() <= 1.0e-5).all()


@pytest.mark.parametrize("pattern", rmst.PATTERNS)
def test_oracle_matches_inverse_event_law_and_quadrature(pattern):
    rng = np.random.default_rng(519)
    params = rmst.draw_parameters(rng, horizon=1825, pattern=pattern, held_out=True)
    eta = np.array([-1.0, 0.8])
    shift = np.array([0.45, -0.7])
    s, m = oracle_curves(eta, shift, params, LANDMARKS)

    def survival(time, person, arm):
        baseline = eta[person]
        offset = shift[person] * arm
        scale = params["scale_days"]
        a = np.exp(baseline + params["early"] * offset)
        b = np.exp(baseline + params["late"] * offset) * params["drift"]
        if pattern == "weibull":
            return np.exp(-a * (time / scale) ** params["shape"])
        cut = params["change_day"]
        return np.exp(-(a * min(time, cut) + b * max(time - cut, 0.0)) / scale)

    for person in (0, 1):
        for arm in (0, 1):
            inv = rmst.event_times(
                eta[person], arm * shift[person], params, -np.log(s[person, arm])
            )
            np.testing.assert_allclose(inv, LANDMARKS, rtol=1e-9)
            for i, h in enumerate(LANDMARKS):
                expected = scipy.integrate.quad(
                    survival, 0, h, args=(person, arm), points=[params["change_day"]]
                )[0]
                assert m[person, arm, i] == pytest.approx(expected, abs=2.0e-5)


def test_no_overlap_and_independent_dropout():
    seeds = [{episode_seed(k, i) for i in range(n)} for k, n in MAX_STUDIES.items()]
    assert len(set.union(*seeds)) == sum(MAX_STUDIES.values())
    assert all(seed % 2 == 0 for seed in seeds[0])
    assert all(seed % 2 for seed in seeds[1] | seeds[2])
    with pytest.raises(ValueError):
        episode_seed("sealed", 0)
    ep = make_episode("selection", 21)
    sub = ep.at_cutoff(365)
    np.testing.assert_array_equal(ep.survival, sub.survival)
    np.testing.assert_array_equal(ep.restricted, sub.restricted)
    np.testing.assert_array_equal(ep.observed.x, sub.observed.x)
    assert np.all(sub.observed.days <= 365)
    assert np.all(sub.query_days <= 365)
    assert not sub.observed.event[ep.observed.days > 365].any()
    again = make_episode("selection", 21)
    np.testing.assert_array_equal(again.observed.days, ep.observed.days)
    assert again.meta == ep.meta
    with pytest.raises(ValueError):
        sub.at_cutoff(730)


def test_followup_and_landmarks_share_fractional_time_precision(context):
    ends = as_days(np.ones(len(context.days)), "months")
    c = replace(context, days=ends, event=np.zeros_like(ends)).checked()
    times = as_days([1, 1.01], "months")
    n, outside = followup_support(c, times)
    np.testing.assert_array_equal(n[:, 0], np.bincount(c.treatment.astype(int)))
    np.testing.assert_array_equal(n[:, 1], 0)
    np.testing.assert_array_equal(outside, [[False, True], [False, True]])


def test_inputs_support_and_validation(context):
    c = limit_context(context, 730).checked()
    horizons = np.asarray([0, 365, 730, 731, 1825])
    at_risk, flag = followup_support(c, horizons)
    assert not flag[:, :3].any()
    assert flag[:, 3:].all()
    for a in (0, 1):
        assert at_risk[a, 0] == (c.treatment == a).sum()
        assert at_risk[a, 2] == ((c.treatment == a) & (context.days >= 730)).sum()
    for bad in (
        {"treatment": np.ones_like(c.days)},
        {"days": -c.days},
        {"event": np.full(len(c.x), 2)},
        {"missing": c.missing + 2},
        {"query": c.query[:, :1]},
        {"days": c.days[:, None]},
    ):
        with pytest.raises(ValueError):
            replace(c, **bad).checked()
    v = context.checked()
    assert v.days.max() <= 1825 and not v.event[context.days > 1825].any()


@pytest.mark.parametrize("mode", MODES)
def test_backprop_in_each_mode(mode):
    torch.manual_seed(123)
    head = CurveHead(direct=mode == "direct", width=8)
    random = torch.randn(8, 2, len(ENDS), N_INPUTS)
    pred = head(random)
    s, m = curve_values(torch.ones_like(pred))
    batch = {}
    if mode in ("observed", "curve", "risk_sets"):
        batch.update(
            treatment=torch.arange(8) % 2,
            days=torch.arange(8).float() + 42,
            event=(torch.arange(8) > 4).float(),
        )
    if mode != "observed":
        batch.update(rmst=m)
    if mode in ("curve", "risk_sets"):
        batch.update(survival=s)
    total, terms = objective(mode, pred, batch)
    if mode == "observed":
        assert list(terms) == ["observed"]
    total.backward()
    assert torch.isfinite(total)
    assert all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters())


def test_observed_only_inputs_arm_flip_landmark_invariance_and_no_imputation(context, tiny_pfn):
    model = CurvePilotPFN(tiny_pfn, CurveHead(width=16)).eval()
    c = limit_context(context, 730)
    with (
        patch("oci.tabular_pfn.model.rmst_conditional_working_time", side_effect=AssertionError),
        patch("oci.tabular_pfn.model.rmst_working_time", side_effect=AssertionError),
    ):
        first = model.predict_curve(c, [365])
        all_times = model.predict_curve(c, [365, 730, 1825])
        flip = model.predict_curve(replace(c, treatment=1 - c.treatment), [365, 730, 1825])
        single = model.predict_curve(replace(c, query=c.query[:1]), [365, 730, 1825])
        routed = model(
            c.x,
            c.treatment,
            c.days,
            c.query,
            outcome_type="curve",
            event_ctx=c.event,
            horizons=[365, 730, 1825],
        )
    assert all_times.survival.shape == (6, 2, 3)
    assert all_times.extrapolated.tolist() == [[False, False, True]] * 2
    torch.testing.assert_close(routed.survival, all_times.survival)
    torch.testing.assert_close(first.survival, all_times.survival[:, :, :1])
    torch.testing.assert_close(first.days_gained, all_times.days_gained[:, :1])
    torch.testing.assert_close(single.survival, all_times.survival[:1], atol=3e-6, rtol=1.0e-5)
    torch.testing.assert_close(flip.survival.flip(1), all_times.survival, atol=3e-6, rtol=1.0e-5)
    torch.testing.assert_close(flip.days_gained, -all_times.days_gained, atol=0.001, rtol=1.0e-5)
    tab = as_table(list("abcdef"), all_times)
    assert len(tab) == 18 and tab["patient_id"].to_pylist()[:4] == list("aaab")
    assert tab["extrapolation_1"].to_pylist()[:3] == [False, False, True]
    np.testing.assert_allclose(
        tab["survival_difference_pp"].to_numpy(),
        100 * (tab["survival_1"].to_numpy() - tab["survival_0"].to_numpy()),
    )
    with pytest.raises(ValueError):
        model.predict_curve(c, [1826])
    with pytest.raises(ValueError):
        model(c.x, c.treatment, c.days, c.query, outcome_type="curve")
    with pytest.raises(ValueError):
        model(
            c.x,
            c.treatment,
            c.days,
            c.query,
            outcome_type="curve",
            event_ctx=c.event,
            role_hints=[1],
        )


def test_empty_event_sets_and_missing_mask(tiny_pfn, context):
    c = replace(context, event=np.zeros_like(context.event))

    def forbidden(*_, **__):
        raise AssertionError("Flat response should bypass continuous channel")

    with patch.object(tiny_pfn, "forward", forbidden):
        encoded = encode_study(tiny_pfn, c)
        mask = np.isnan(c.x)
        changed = replace(c, x=np.nan_to_num(c.x, nan=9.0), missing=mask)
        assert np.isfinite(encoded).all()
        np.testing.assert_allclose(encode_study(tiny_pfn, changed), encoded)
    with pytest.raises(ValueError):
        encode_study(tiny_pfn.train(), c)
    tiny_pfn.eval()


@pytest.mark.parametrize("otype", ["binary", "continuous"])
@torch.no_grad()
def test_binary_continuous_no_change(tiny_pfn, context, otype):
    c = context.checked()
    model = CurvePilotPFN(tiny_pfn, CurveHead(width=12)).eval()
    y = c.event if otype == "binary" else np.log(c.days)
    args = tuple(map(torch.from_numpy, (c.x, c.treatment, y, c.query)))
    kwargs = {
        "M_ctx": torch.from_numpy(c.missing),
        "M_q": torch.from_numpy(c.query_missing),
        "outcome_type": otype,
    }
    ref = tiny_pfn(*args, **kwargs)
    got = model(*args, **kwargs)
    for j in (0, 1):
        assert torch.equal(got[j], ref[j])
    with pytest.raises(ValueError):
        model(*args, **kwargs, horizons=LANDMARKS)


def test_input_table_guards(tiny_pfn):
    con = pa.table(
        {
            "patient_id": ["0", "1", "2", "3"],
            "treatment_indicator": [1, 0, 1, 0],
            "event_time": [1, 4, 6, 6],
            "event_indicator": [1, 1, 1, 0],
            "x": [1.0, 3.0, 5.0, 4.0],
        }
    )
    q = pa.table({"patient_id": ["4", "5"], "x": [3.0, 2.0]})
    ids, data = from_tables(tiny_pfn.cfg, con, q, ["x"], "years")
    assert ids == ["4", "5"] and data.days.tolist() == [365, 1460, 1825, 1825]
    assert data.event.tolist() == [1, 1, 0, 0]
    for bad in (
        "patient_id",
        "event_time",
        "event_indicator",
        "treatment_indicator",
        "true_a",
        "oracle_test",
        "ground_truth",
        "outcome_indicator",
    ):
        with pytest.raises(ValueError):
            from_tables(tiny_pfn.cfg, con, q, [bad], "days")
    with pytest.raises(ValueError, match="disjoint"):
        from_tables(tiny_pfn.cfg, con, con, ["x"], "years")
    with pytest.raises(ValueError):
        from_tables(tiny_pfn.cfg, con, q, ["x", "x"], "hours")


def test_train_checkpoint_cache_and_table_roundtrip(tmp_path, monkeypatch, tiny_pfn):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    bb = tmp_path / "backbone.pt"
    torch.save(
        {
            "model": asdict(tiny_pfn.cfg),
            "weights": tiny_pfn.state_dict(),
            "prior": get_preset("SparseTabularCausalPFN")["prior"],
        },
        bb,
    )
    sha = digest(bb)
    set_device("cpu", 0.12)
    pack = []
    for name in ("train", "dev"):
        data = prepare(tiny_pfn, tmp_path, sha, name, 2)
        assert prepare(tiny_pfn, tmp_path, sha, name, 2) == data
        arrays, meta, cfg = read_split(tmp_path, name)
        assert len(meta) == 2
        pack.append((_tensor_data(arrays, "cpu"), cfg))
        with pytest.raises(ValueError):
            prepare(tiny_pfn, tmp_path, "other", name, 2)
    (train, info), (dev, dev_info) = pack
    fit(TrainingConfig("curve", epochs=1, width=8, batch=32), train, dev, info, dev_info, tmp_path)
    head = tmp_path / "curve.pt"
    with pytest.raises(ValueError):
        load_head(head, sha, "cpu", mode="direct")
    with pytest.raises(ValueError):
        load_head(head, "wrong", "cpu")
    ctx = tmp_path / "c.csv"
    query = tmp_path / "q.csv"
    ctx.write_text(
        "patient_id,treatment_indicator,event_time,event_indicator,subgroup\n"
        + "".join(
            f"c{i},{i % 2},{1 + i % 12},{int(i % 5 == 1)},{(i // 2) % 2}\n" for i in range(180)
        )
    )
    query.write_text("patient_id,subgroup\n001,1\n002,0\n")
    out = tmp_path / "predictions.csv"
    args = argparse.Namespace(
        backbone=bb,
        checkpoint=head,
        context=ctx,
        queries=query,
        features=["subgroup"],
        device="cpu",
        time_unit="months",
        landmarks=[1, 2, 5],
        landmark_unit="years",
        output=out,
        id_col="patient_id",
        treatment_col="treatment_indicator",
        time_col="event_time",
        event_col="event_indicator",
    )
    result = predict(args)
    assert out.exists() and result["patient_id"][0].as_py() == "001"
    assert result["horizon_days"].to_pylist() == [365, 730, 1825] * 2
    assert result["extrapolation_1"][2].as_py()
    with pytest.raises(FileExistsError):
        predict(args)
    (tmp_path / "dev" / "00000.npz").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Corrupted"):
        read_split(tmp_path, "dev")
