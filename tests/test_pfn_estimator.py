"""Check the pilot using raw likelihoods, algebraic reference fits and gradients."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from oci.longitudinal.model import ArmScale
from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig
from scripts.pfn_estimator.bayes import arm_slopes, bayes_gate, log_factors, posterior
from scripts.pfn_estimator.estimator import Estimator, split_labels, tilt_to_mean
from scripts.pfn_estimator.run import configure, factors


def test_evidence_matches_full_gaussian_integration():
    b = torch.tensor(
        [[0.02, -0.3], [0.2, 0.2], [1.0, 0.25], [-0.2, 0.3]], dtype=torch.float64
    )
    v = torch.tensor(
        [[0.02, 0.09], [0.0005, 0.001], [0.03, 0.0025], [0.15, 0.006]],
        dtype=torch.float64,
    )
    actual = log_factors(*b.T, *v.T)
    u = np.ones(2)
    d = np.array([-0.5, 0.5])
    for j, (y, var) in enumerate(zip(b.numpy(), v.numpy(), strict=True)):

        def logpdf(*slab, var=var, y=y):
            cov = np.diag(var)
            for x in slab:
                cov += np.outer(x, x)
            return multivariate_normal.logpdf(y, mean=np.zeros(2), cov=cov)

        def mix(*vectors):
            return logsumexp(
                [logpdf(*vectors[:-1], s * vectors[-1]) for s in (0.15, 0.4, 0.8)]
            ) - math.log(3)

        expected = (
            np.array(
                [
                    logpdf(),
                    logpdf(0.5 * u),
                    mix(np.eye(2)[0]),
                    mix(np.eye(2)[1]),
                    mix(0.5 * u, d),
                ]
            )
            - logpdf()
        )
        np.testing.assert_allclose(actual[j].numpy(), expected, rtol=1e-9, atol=1e-10)
    p = posterior(*b.T, *v.T, 500)
    swapped = posterior(*b.flip(1).T, *v.flip(1).T, 500)
    torch.testing.assert_close(swapped[:, [0, 1, 3, 2, 4]], p)
    torch.testing.assert_close(p.sum(-1), torch.ones_like(p[:, 0]))
    assert (posterior(*b.T, *v.T, 500)[:, 0] >= posterior(*b.T, *v.T, 5)[:, 0]).all()


def test_residualized_slopes_and_sandwich_variance():
    rng = np.random.default_rng(11)
    x1, x2 = rng.normal(size=(2, 700, 3))
    z = x1 * x2
    y = x1[:, 0] + 0.55 * z[:, 0] + 2 * rng.normal(size=700)
    mask = rng.random(z.shape) > 0.12
    slope, var, ok = arm_slopes(*map(torch.as_tensor, (x1, x2, z, y, mask)))
    assert ok.all()
    for j in range(3):
        design = np.stack((np.ones(len(y)), x1[:, j], x2[:, j], z[:, j]), axis=1)[
            mask[:, j]
        ]
        hat = np.linalg.pinv(design)
        coef = hat @ y[mask[:, j]]
        err = y[mask[:, j]] - design @ coef
        h = (design * hat.T).sum(1)
        hc3 = np.sum((hat[3] * err / (1 - h)) ** 2)
        floor = (4 + err @ err) / len(err) * np.sum(hat[3] ** 2)
        assert float(slope[j]) == pytest.approx(coef[3], abs=2e-6)
        assert float(var[j]) == pytest.approx(max(hc3, floor), rel=1e-4)


def test_pair_discriminates_prognosis_interaction_and_lower_order():
    rng = np.random.default_rng(312)
    x = torch.tensor(rng.integers(0, 2, size=(2000, 12)), dtype=torch.float32) * 2 - 1
    i, j = torch.tensor([0]), torch.tensor([1])
    z = x[:, i] * x[:, j]
    t = torch.tensor(rng.integers(0, 2, 2000), dtype=torch.float32)
    noise = torch.tensor(rng.normal(size=2000), dtype=torch.float32)

    def fit(y, msk=None, arm=t):
        return bayes_gate(
            x,
            torch.zeros_like(x) if msk is None else msk,
            arm,
            arm - 0.5,
            y,
            z,
            i,
            j,
            torch.tensor(2.0),
        )

    null = fit(noise)
    assert null[1][0, 0] > 0.9
    prognostic = fit(noise + 0.6 * z[:, 0])
    assert prognostic[1][0, 1] > 0.9 and prognostic[0].item() < 0.03
    assert fit(noise + 0.7 * t * x[:, 0])[0].item() < 0.02
    signal = noise + t * 0.6 * z[:, 0]
    pure = fit(signal)
    assert pure[1][0, 3] > 0.8 and pure[0].item() > 0.95
    torch.testing.assert_close(pure[0], fit(signal, arm=1 - t)[0])
    assert fit(noise + (0.7 - t * 0.95) * z[:, 0])[1][0, 4] > 0.95
    assert fit(signal, torch.ones_like(x))[0].item() == 0
    assert fit(signal, arm=torch.ones_like(t))[0].item() == 0


def test_tilt_mean_and_implicit_gradient():
    torch.manual_seed(33)
    grid = torch.linspace(0.0, 1.0, 13, dtype=torch.double)[None, :].expand(2, -1)
    values = grid ** torch.tensor([1.0, 2.0])[:, None]
    z = torch.randn((2, 2, 13), dtype=torch.double, requires_grad=True)
    target = torch.tensor(
        [[0.1, 0.2], [0.8, 0.9]], dtype=torch.double, requires_grad=True
    )

    def project(a, b):
        return tilt_to_mean(a, values, b).softmax(-1)

    prob = project(z, target)
    torch.testing.assert_close((prob * values).sum(-1), target, rtol=1e-8, atol=1e-8)
    assert torch.autograd.gradcheck(
        project, (z, target), fast_mode=True, eps=1e-4, atol=1e-5
    )


def small():
    return Estimator(
        TabularModelConfig(
            col_dim=32,
            study_width=32,
            study_layers=1,
            col_attn_layers=1,
            heads=2,
            bins=129,
            use_v3_solver_basis=True,
            use_v4_interactions=True,
            use_v5_epistasis=True,
            enable_multi_outcome=True,
            enable_rmst=True,
            rmst_full_support=True,
            cate_loss_type="rmse_mse",
            cate_loss_normalize=True,
            ard_cate_loss_weight=0.35,
        )
    )


@pytest.mark.parametrize("kind", ["binary", "continuous", "rmst"])
def test_final_distributions_preserve_means_and_coherent_labels(kind):
    torch.manual_seed(432)
    m = small()
    m.use_head = True
    t = torch.arange(480) % 2
    y = torch.rand(480)
    if kind == "continuous":
        y = 10 + 7 * y
    if kind == "binary":
        y = t.float()
    scale = ArmScale.from_context(
        t.float(), y, outcome_type=kind, rmst_full_support=True
    )
    values = m.levels(scale)
    margin = 1.0e-3
    assert (values.diff() > 0).all()
    if kind != "continuous":
        assert (values[:, 0] == 0).all() and (values[:, -1] == 1).all()
    target = torch.rand(72, 2) * (1 - 2 * margin) + margin
    target[:2] = torch.tensor([[0.001, 0.999], [0.999, 0.001]])
    if kind == "continuous":
        target = scale.global_mean + scale.grid_scale * (target - 0.5) * 10
    label = split_labels(values, torch.cat([values.T, torch.ones((1, 2))]))
    torch.testing.assert_close(label[:-1], torch.eye(129)[:, None, :].expand(-1, 2, -1))
    center = scale.to_grid_offsets(target).requires_grad_()
    logits = (
        (
            -0.5
            * (
                (m.centers[None, None, :] - center[..., None].clamp(-6, 6)) / 0.23
            ).square()
            + torch.randn(72, 2, 129) * 2
        )
        .detach()
        .requires_grad_()
    )
    result = m._final_arm_logits(logits, scale, center, torch.zeros_like(center))
    pred = m.risks(result, scale)
    torch.testing.assert_close(pred, target, atol=3e-5, rtol=1e-5)
    labels = m._arm_targets(target, scale)
    torch.testing.assert_close(labels.sum(-1), torch.ones_like(target))
    expected = scale.to_grid_offsets(target) if kind == "continuous" else target
    torch.testing.assert_close((labels * values).sum(-1), expected)
    g = torch.autograd.grad(pred.sum(), (logits, center))
    assert all(torch.isfinite(z).all() for z in g)
    assert g[0].abs().max() < 1.0e-5


def test_factorial_does_not_change_base():
    torch.manual_seed(22)
    m = small()
    reference = SparseTabularCausalPFN(m.cfg)
    reference.load_state_dict(m.state_dict())
    x = torch.randn(272, 8)
    t = (torch.rand(256) < 0.5).float()
    y = (torch.rand(256) < 0.35).float()
    with torch.no_grad():
        a = m(x[:256], t, y, x[256:])[0]
        b = reference(x[:256], t, y, x[256:])[0]
    torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)
    configure(m, "all", {"cate": 2.0, "ard_cate": 3.0})
    assert (
        m.cfg.cate_loss_type == "mse"
        and m.cfg.ard_cate_loss_weight == pytest.approx(1.05)
    )
    assert factors("all") == {"mse", "bayes", "head"}
    m.use_head = m.use_bayes = True
    for ot in ("binary", "continuous", "rmst"):
        logits, prop, scale, mem = m(
            x[:256],
            t,
            y if ot == "binary" else y * 0.5 + 0.2,
            x[256:],
            outcome_type=ot,
            event_ctx=y if ot == "rmst" else None,
        )
        loss, parts = m.loss_components(
            logits,
            prop,
            scale,
            torch.ones(16, 2) * 0.35,
            torch.ones(16) * 0.5,
            ard_tau=mem.last_ard_tau,
        )
        loss.backward()
        assert torch.isfinite(loss)
        assert all(
            torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None
        )
        torch.testing.assert_close(parts["cate_loss"], parts["cate_rmse_norm"].square())
        assert (
            m.mean_diagnostics["max_error"] < 1.0e-5
            and m.pair_diagnostics["tested"] > 0
        )
        m.zero_grad(set_to_none=True)


def test_structural_cases_have_correct_laws():
    from scipy.integrate import quad

    from scripts.pfn_estimator.panels import restricted_mean, structural

    for a, b in ((0.3, 1.0), (1.0, 1.0), (1.3, 0.4)):
        value = quad(
            lambda t, a=a, b=b: math.exp(-a * min(t, 0.4) - b * max(0, t - 0.4)),
            0,
            1,
            points=[0.4],
        )[0]
        np.testing.assert_allclose(restricted_mean(a, b), value)
    rows = list(structural(4103, n=1024, p=10))
    assert len(rows) == 18
    for meta, (x, t, y, event, base, effect, _) in rows:
        assert len(x) == len(t) + len(base) and len(y) == len(t)
        assert (event is not None) == (meta["ot"] == "rmst")
        if meta["law"] in ("shared", "main_obs"):
            assert effect.min() < 0 < effect.max()
        else:
            assert np.all(effect == 0)
        if meta["ot"] == "binary":
            assert (base + effect).min() > 0 and (base + effect).max() < 1


def test_law_and_mask_do_not_leak_into_scores():
    from scripts.pfn_estimator.evaluate import report_case
    from scripts.pfn_estimator.panels import structural

    m = small().eval()
    m.use_bayes = m.use_head = True
    meta, case = next(structural(2013, n=96, p=10))
    first = report_case(m, meta, case)
    second = report_case(
        m,
        dict(meta, law="other", seed=100),
        case[:4] + (np.zeros_like(case[4]), np.ones_like(case[5]), case[6]),
    )
    assert first["sha"] != second["sha"]
    assert first["pate"] == second["pate"] and first["pair_max"] == second["pair_max"]
    assert first["mse"] != second["mse"]


def test_calibration_uses_exact_effect_derivative():
    m = small()
    m.cfg = replace(m.cfg, cate_loss_type="mse")
    prob = torch.randn((10, 2, len(m.centers)), requires_grad=True)
    prediction = torch.randn(10, requires_grad=True)
    t = torch.arange(128) % 2
    scale = ArmScale.from_context(t.float(), torch.rand(128))
    args = (prob, torch.randn(10), scale, torch.rand(10, 2), torch.rand(10))
    a = m.loss_components(*args, ard_tau=prediction, return_attached=True)[1]
    m.cfg = replace(m.cfg, cate_loss_type="rmse_mse")
    b = m.loss_components(*args, ard_tau=prediction, return_attached=True)[1]
    for key, param in (("cate", prob), ("ard_cate", prediction)):
        grad_pure = torch.autograd.grad(a["attached"][key], param)[0]
        grad_mix = torch.autograd.grad(b["attached"][key], param)[0]
        multiplier = 1 + 0.25 / torch.sqrt(a[key + "_loss"] + 1e-4)
        torch.testing.assert_close(grad_mix, grad_pure * multiplier)


def test_pooled_decomposition_and_calibration():
    from scripts.pfn_estimator.analyze import METRICS, summarize, validate_moments

    # Full benefit varies by two on either side of the population mean.
    # The point estimates have half that spread and are shifted upward by one.
    original = np.array(
        [
            [2.0, 1.0, 0.25, 3.0, 2.0, 1.0, 4.0, 2.0],
            [2.0, 1.0, 0.25, 1.0, 0.0, 1.0, 4.0, 2.0],
        ]
    )
    validate_moments(original)
    with pytest.raises(AssertionError):
        validate_moments(original + 0.2)
    results = np.column_stack([original, np.ones(2), original[:, 4] ** 2])
    vals = dict(zip(METRICS, summarize(results.mean(0), 1.0), strict=True))
    np.testing.assert_allclose(
        [
            vals[k]
            for k in (
                "cate",
                "within",
                "average",
                "flat",
                "arm",
                "gain",
                "amplitude",
                "slope",
                "corr",
                "zero",
            )
        ],
        [math.sqrt(2), 1.0, 1.0, math.sqrt(5), 0.5, 75.0, 0.5, 2.0, 1.0, math.sqrt(6)],
    )
    # Null cases cannot yield a percentage personalization gain.
    assert np.isnan(summarize(np.zeros(10), 100.0)[METRICS.index("gain")])


def test_factor_contrasts_and_paired_population_resampling():
    from scripts.pfn_estimator.analyze import (
        METRICS,
        block_counts,
        contrast_weights,
        contrasts,
        pool_blocks,
    )
    from scripts.pfn_estimator.run import VARIANTS

    # Both studies in population 1 always move together.
    idx, w = block_counts([1, 1, 2], 256, np.random.default_rng(123))
    arr = np.zeros((len(VARIANTS), 3, 10))
    arr[VARIANTS.index("mse"), :, 0] = [1.0, 3.0, 9.0]
    arr[VARIANTS.index("unscaled"), :, 0] = [250.0, 350.0, 450.0]
    sampled = pool_blocks(arr, idx, w)
    assert set(np.round(sampled[:, VARIANTS.index("mse"), 0], 8)) == {
        2.0,
        round(13 / 3, 8),
        9.0,
    }
    weights = contrast_weights(VARIANTS)
    out = contrasts(sampled, 1.0, weights)
    j = METRICS.index("cate")
    main = out[:, list(weights).index("mse-base"), j]
    # MSE enters the exposed group of four, and the unexposed group for head.
    np.testing.assert_allclose(out[:, list(weights).index("factor_mse"), j], 0.5 * main)
    np.testing.assert_allclose(
        out[:, list(weights).index("factor_head"), j], -0.5 * main
    )
    np.testing.assert_allclose(out[:, list(weights).index("head-base"), j], 0.0)


def test_summary_uses_sequence_and_population_pairing():
    from scripts.pfn_estimator.analyze import compare

    meta = [
        {
            "split": "fresh",
            "panel": "clinical",
            "ot": "binary",
            "seed": s,
            "form": "pair",
            "link": "rr",
            "law": "zero",
            "obs": o,
            "p": 500,
        }
        for s in (7, 8)
        for o in (0, 1)
    ]
    stats = np.zeros((2, 2, 4, 11))
    stats[0, 0, :, 0] = 0.01
    stats[1, 0, :, 0] = 0.09
    stats[:, 1, :, 0] = 0.04
    diag = np.full((*stats.shape[:3], 7), np.nan)
    rows = compare(meta, stats, diag, (9, 111), ("base", "mse"), 100)["paired"]
    cate = next(r for r in rows if r["group"] == "all" and r["metric"] == "cate")
    assert cate["studies"] == 4 and cate["populations"] == 2
    assert cate["d9"] == 10 and cate["d111"] == -10
    delta = 20 - 100 * math.sqrt(0.05)
    np.testing.assert_allclose(
        [cate[k] for k in ("difference", "lower", "upper")], delta
    )
    assert all(r["metric"] != "gain" for r in rows)


def test_hoeffding_scan_matches_independent_tables_and_missingness():
    from scripts.pfn_estimator.assignment import alternatives, discover, product

    rng = np.random.default_rng(23167)
    x = rng.integers(0, 2, (2400, 61)).astype(float)
    t = rng.random(2400) < np.where(x[:, 23] == x[:, 48], 0.8, 0.2)
    x[:, 50] = rng.normal(size=len(t))
    x[rng.random(x.shape) < 0.15] = np.nan
    result = discover(x, t)
    assert {result["left"], result["right"]} == {23, 48}
    cells = [t[(x[:, 23] == a) & (x[:, 48] == b)] for a in (0, 1) for b in (0, 1)]
    contrast = np.dot([1, -1, -1, 1], [y.mean() for y in cells]) / 4
    bound = np.sqrt(np.log(61 * 60 / 0.01) * sum(1 / len(y) for y in cells) / 32)
    np.testing.assert_allclose([result["contrast"], result["bound"]], [contrast, bound])
    assert discover(x, np.zeros(len(x))) is None
    assert discover(np.ones_like(x), t) is None
    assert (
        np.isnan(product(x, result)).sum() == np.isnan(x[:, [23, 48]]).any(axis=1).sum()
    )
    values = np.vstack([x, x[:128]])
    native, exposed, sham = alternatives(values, t, result)
    np.testing.assert_array_equal(native[1], values)
    for s in (slice(0, len(t)), slice(len(t), None)):
        np.testing.assert_array_equal(
            np.sort(exposed[1][s, -1]), np.sort(sham[1][s, -1])
        )


def test_km_area_and_standardization_reference():
    from scripts.pfn_estimator.assignment import observed_mean, standardize

    y = np.array([0.1, 0.1, 0.4, 1.0])
    event = np.array([1, 0, 1, 0])
    np.testing.assert_allclose(observed_mean(y, event), 0.1 + 0.3 * 0.75 + 0.6 * 0.375)
    np.testing.assert_allclose(observed_mean(y, np.ones(4)), np.mean(y))
    assert np.isnan(observed_mean(y[:3], event[:3] * 0))
    t = np.array([0, 1, 0, 1])
    group = np.array([0, 0, 1, 1, 1, 1, 1, 0])
    assert standardize(group, t, np.array([0.0, 1.0, 1.0, 3.0]), None) == 1.75


def test_sham_and_product_use_frozen_network():
    from scripts.pfn_estimator.assignment import check_case, discover
    from scripts.pfn_estimator.panels import structural

    torch.manual_seed(42)
    m = small().eval()
    meta, data = next(
        row for row in structural(823, n=512, p=10) if row[0]["law"] == "confounder"
    )
    x, t = data[:2]
    found = discover(x[: len(t)], t)
    assert found
    state = {k: v.clone() for k, v in m.state_dict().items()}
    native, adjusted, sham = check_case(m, meta, data, found)
    assert [r["p"] for r in (native, adjusted, sham)] == [10, 11, 11]
    assert native["in_nuisance"] == native["in_effect"] == 1
    assert native["standardized"] == adjusted["standardized"] == sham["standardized"]
    for k, v in m.state_dict().items():
        torch.testing.assert_close(v, state[k])


def test_product_key_and_regression_trace_match_forward():
    from scripts.evaluate_pfn_v5_pilot import controls
    from scripts.pfn_estimator.assignment import structural_key
    from scripts.pfn_estimator.mechanism import Trace
    from scripts.pfn_estimator.panels import structural

    m = small().eval()
    probe = Trace(m.cfg).eval()
    probe.load_state_dict(m.state_dict())
    probe.use_bayes = m.use_bayes = True
    for meta, data in [
        next(controls(5111, n=512, width=12)),
        next(
            row
            for row in structural(5111, n=512, p=12)
            if row[0]["law"] == "shared" and row[0]["ot"] == "binary"
        ),
    ]:
        x, t, y, _, _, truth, _ = data
        a, b = sorted(structural_key(5111, n=512, p=12))
        np.testing.assert_allclose(
            truth, -0.12 * (2 * x[512:, a] - 1) * (2 * x[512:, b] - 1)
        )
        row = probe.inspect(meta, data)
        x = torch.as_tensor(x, dtype=torch.float)
        with torch.inference_mode():
            _, _, _, mem = m(
                x[:512],
                torch.as_tensor(t).float(),
                torch.as_tensor(y).float(),
                x[512:],
                outcome_type="binary",
            )
            reg = m._query_solver_stats(x[512:], None, mem)[10]
        np.testing.assert_allclose(
            row["regression_mse"], np.mean((reg.numpy() - truth) ** 2), atol=1.0e-6
        )
        assert row["shortlisted"] == 1 and row["nuisance"] == 1


def test_centered_recalibration_is_frozen_on_development_cases():
    from scripts.pfn_estimator.analyze import transported_scale

    meta = [
        {
            "panel": "clinical",
            "ot": "continuous",
            "seed": j,
            "split": "development" if j < 2 else "fresh",
        }
        for j in range(6)
    ]
    stats = np.zeros((1, 1, 6, 11))
    stats[0, 0, :, 5:8] = [4.0, 1.0, 2.0]
    stats[0, 0, :, 1] = 1.0
    stats[0, 0, :, 8] = 0.25

    def calculate():
        return next(transported_scale(meta, stats, [421], ["base"], 100))

    exact = calculate()
    assert (
        exact["scale_421"] == 0.5
        and exact["adjusted_gain"] == 100.0
        and exact["raw_gain"] == 0.0
    )
    assert exact["adjusted_cate"] == 0.5
    stats[0, 0, 2:, 7] = 1.0
    stats[0, 0, 2:, 1] = 3.0
    shifted = calculate()
    assert shifted["scale_421"] == 0.5
    assert shifted["adjusted_gain"] == 0.0 and shifted["optimistic_gain"] == 25.0
    meta[2]["seed"] = 0
    with pytest.raises(ValueError, match="leakage"):
        calculate()


def test_nested_populations_and_query_and_context_pairing():
    from collections import Counter

    from scripts.pfn_estimator.nested import cases, populations

    plan = populations()
    assert len(plan) == len({row["seed"] for row in plan}) == 24
    assert len({(r["form"], r["link"], r["p"]) for r in plan}) == 24
    assert set(Counter(r["baseline"] for r in plan).values()) == {8}
    assert all(r["seed"] % 3 == 1 for r in plan)
    assert sum(r["sign"] for r in plan) == 0
    rows = iter(cases(plan[:2]))
    for meta, a in rows:
        other, b = next(rows)
        assert meta["n"] == 1280 and other == dict(meta, n=5000)
        np.testing.assert_array_equal(a[0][:1280], b[0][:1280])
        np.testing.assert_array_equal(a[0][1280:], b[0][5000:])
        for j in (1, 2, 3):
            if a[j] is not None:
                np.testing.assert_array_equal(a[j], b[j][:1280])
        for j in (4, 5):
            np.testing.assert_array_equal(a[j], b[j])


def test_both_sample_sizes_resampled_together(tmp_path, monkeypatch):
    import csv

    from scripts.pfn_estimator import nested as ne

    # Baseline errors equal true SD for every size. The test model
    # predicts the exact effect at large N only.
    stats = np.zeros((2, 2, 3, 2, 2, 24, 10))
    stats[..., 6] = np.linspace(0.001, 0.2, 24)
    stats[..., 0] = stats[..., 1] = stats[..., 6]
    stats[:, 1, :, :, 1, :, 0:2] = 0.0
    stats[:, 1, :, :, 1, :, 5] = stats[:, 1, :, :, 1, :, 7] = stats[:, 1, :, :, 1, :, 6]
    plan = [{"form": ne.FORMS[j % 4], "p": ne.WIDTHS[j % 2]} for j in range(24)]
    monkeypatch.setattr(ne, "grid", lambda *args: (stats, plan))
    ne.analysis(tmp_path, (1, 2), ("base", "bayes"))
    with (tmp_path / "analysis/nested_paired.csv").open() as f:
        table = list(csv.DictReader(f))
    rows = [
        r
        for r in table
        if r["metric"] == "gain"
        and r["setting"] == "larger-smaller"
        and r["contrast"] == "bayes-base"
    ]
    assert len(rows) == 6
    for row in rows:
        np.testing.assert_allclose(
            [float(row[k]) for k in ("difference", "lower", "upper", "d1", "d2")], 100.0
        )


def test_all_pairs_outcome_scan_matches_cell_calculation():
    from scripts.pfn_estimator.prescreen import arm_contrasts, outcome_scan, thresholds

    rng = np.random.default_rng(347)
    x = rng.integers(0, 2, (1300, 9)).astype(float)
    y = 0.4 * x[:, 2] + 0.7 * x[:, 0] + (x[:, 2] == x[:, 8]) + rng.normal(size=len(x))
    x[rng.random(x.shape) < 0.05] = np.nan
    x[:, 4] = 1
    cuts = thresholds(x)
    assert cuts[2] == 0.5 and np.isnan(cuts[4])
    i, j = np.triu_indices(x.shape[1], 1)
    slope, var, ok = arm_contrasts(x, y, i, j)
    for b, (left, right) in enumerate(zip(i, j, strict=True)):
        if 4 in (left, right):
            assert not ok[b]
            continue
        assert ok[b]
        cells = [
            y[(x[:, left] == a) & (x[:, right] == c)] for a in (0, 1) for c in (0, 1)
        ]
        contrast = np.dot([1, -1, -1, 1], [z.mean() for z in cells]) / 4
        ref = (
            max(
                sum(z.var(ddof=1) / len(z) for z in cells),
                y.var(ddof=1) * sum(1 / len(z) for z in cells),
            )
            / 16
        )
        np.testing.assert_allclose([slope[b], var[b]], [contrast, ref])
    assert outcome_scan(x, np.zeros(len(x)), y, None) is None


def test_independent_routes_and_query_blind_cutpoints():
    from scripts.pfn_estimator.prescreen import augment, select

    rng = np.random.default_rng(301)
    full = rng.normal(size=(3200, 24))
    x = full[:3000]
    t = rng.random(len(x)) < np.where(x[:, 4] * x[:, 19] > 0, 0.8, 0.2)
    y = np.sign(x[:, 2] * x[:, 10]) + rng.normal(size=len(x))
    found = select(x, t, y, None)
    assert {found["t"]["left"], found["t"]["right"]} == {4, 19}
    assert {found["y"]["left"], found["y"]["right"]} == {2, 10}
    with pytest.raises(ValueError):
        select(full, t, y, None)
    expanded, sham = augment(full, len(x), found)
    assert expanded.shape == sham.shape == (3200, 26)
    assert (expanded[:, -2] == (full[:, 4] * full[:, 19] > 0)).mean() > 0.95
    assert 0.4 < (sham[:, -2] == (full[:, 4] * full[:, 19] > 0)).mean() < 0.6
    feature = {"t": found["t"], "y": found["t"]}
    full[-1, 4] = np.nan
    z, _ = augment(full, len(x), feature)
    assert z.shape == (3200, 25) and np.isnan(z[-1, -1])


def test_dense_projection_matches_explicit_pair_matrix():
    from scripts.pfn_estimator.dense_pairs import fraction

    x = np.random.default_rng(567).integers(0, 2, (12, 13))
    a, b = np.triu_indices(x.shape[1], 1)
    z = 2 * x - 1
    phi = z[:, a] * z[:, b]
    projector = np.linalg.pinv(phi) @ phi
    for k in (1, 2, 15):
        np.testing.assert_allclose(fraction(x, a[k], b[k]), projector[k, k])
    np.testing.assert_allclose(projector.trace(), len(x))


def test_binary_evidence_against_enumeration_and_posterior_projection():
    import itertools

    from scripts.pfn_estimator.soft_pairs import (
        AMPLITUDES,
        compare,
        likelihood,
        squared_risk,
    )

    n = 7
    bf, mean = likelihood(n)
    changes = np.array([s * d for s in (-1, 1) for d in AMPLITUDES])
    for k in range(n + 1):
        ratios = (1 + 2 * changes) ** k * (1 - 2 * changes) ** (n - k)
        np.testing.assert_allclose(bf[2 * k], ratios.mean())
        np.testing.assert_allclose(mean[2 * k], np.average(changes, weights=ratios))
    # An exact average over all independent binary queries reproduces the
    # coefficient-domain risk, including a sign flip.
    x = np.asarray(list(itertools.product([-1, 1], repeat=5)))
    i, j = np.triu_indices(5, 1)
    b = np.linspace(-0.18, 0.27, len(i))
    design = x[:, i] * x[:, j]
    np.testing.assert_allclose(
        squared_risk(b, 5, -0.12), np.mean((design @ b + 0.12 * design[:, 5]) ** 2)
    )
    rng = np.random.default_rng(124)
    z = rng.choice([-1.0, 1.0], (n, 24))
    y = rng.choice([-1.0, 1.0], n)
    i, j = np.triu_indices(24, 1)
    products = z[:, i] * z[:, j] * y[:, None]
    raw = np.prod(1 + 2 * changes * products[:, :, None], axis=0)
    expected = raw @ changes / (raw.sum() + len(i) * len(changes))
    r = compare(z, y, (i, j), 4, -0.08, (bf, mean))
    np.testing.assert_allclose(r["full"], squared_risk(expected, 4, -0.08))
    np.testing.assert_allclose(r["null_mass"], raw.size / (raw.size + raw.sum()))
    np.testing.assert_allclose(r["omitted32"], np.sort(expected**2)[:-32].sum())


def test_two_arm_product_posterior_by_direct_enumeration():
    from scipy.special import betaln

    from scripts.pfn_estimator.joint_pairs import (
        ASSIGNMENT_PRIOR,
        OUTCOME_PRIOR,
        PARTITIONS,
        counts,
        evidence,
        posterior,
    )

    rng = np.random.default_rng(411)
    n, p = 40, 7
    x = rng.choice([-1.0, 1.0], (n, p))
    t, y = rng.integers(0, 2, (2, n))
    i, j = np.triu_indices(p, 1)
    n1, s1 = counts(x, t, y, (i, j))
    pair = x[:, i] * x[:, j] > 0
    for k in range(len(i)):
        a = t * 2 + pair[:, k]
        np.testing.assert_array_equal(np.bincount(a, minlength=4), n1[:, k])
        np.testing.assert_array_equal(np.bincount(a, weights=y, minlength=4), s1[:, k])

    def integrate(groups, obs):
        likelihood = 1.0
        means = []
        for g in range(max(groups) + 1):
            sample = obs[groups == g]
            sa, sb = sample.sum() + 2, len(sample) - sample.sum() + 2
            likelihood *= np.exp(betaln(sa, sb) - betaln(2, 2))
            means.append(sa / (sa + sb))
        return likelihood, np.array(means)

    # The flat classes are repeated once per possible identity here. The
    # implementation collects their total probability in a single null.
    prob = np.zeros(len(i))
    effect = np.zeros(len(i))
    null = intercept = 0.0
    for k in range(len(i)):
        z = pair[:, k].astype(int)
        for has_t in (0, 1):
            odds = ASSIGNMENT_PRIOR if has_t else 1 - ASSIGNMENT_PRIOR
            e, _ = integrate(z * has_t, t)
            for h, (label, pi) in enumerate(
                zip(PARTITIONS, OUTCOME_PRIOR, strict=True)
            ):
                l = np.array(label)
                outcome, mu = integrate(l[2 * t + z], y)
                value = e * odds * outcome * pi
                tau = mu[l[2:]] - mu[l[:2]]
                intercept += value * tau.mean()
                effect[k] += value * (tau[1] - tau[0]) / 2
                if has_t or h >= 2:
                    prob[k] += value
                else:
                    null += value
    total = prob.sum() + null
    q, c, m, a, b = posterior(*evidence(n1, s1))
    np.testing.assert_allclose([q, c + a.sum()], [null / total, intercept / total])
    np.testing.assert_allclose(m, prob / total)
    np.testing.assert_allclose(b, effect / total, atol=1e-12)
    assert q + m.sum() == pytest.approx(1.0)


def test_two_pair_mixture_matches_exhaustive_prediction():
    import itertools

    from scipy.special import betaln

    from scripts.pfn_estimator.joint_pairs import (
        ASSIGNMENT_PRIOR,
        OUTCOME_PRIOR,
        PARTITIONS,
    )
    from scripts.pfn_estimator.multiple_pairs import mixture

    # With five features, all 10 pairs and all 15 disjoint pairs of pairs fit.
    rng = np.random.default_rng(40)
    x = rng.choice([-1.0, 1.0], (40, 5))
    t, y = rng.integers(0, 2, size=(2, len(x)))
    query = np.asarray(list(itertools.product([-1.0, 1.0], repeat=5)))
    i, j = np.triu_indices(5, 1)
    pair = (x[:, i] * x[:, j] > 0).astype(int)
    q = (query[:, i] * query[:, j] > 0).astype(int)

    def lm(groups, outcome, n_groups):
        ll = 0.0
        rates = []
        for g in range(n_groups):
            z = outcome[groups == g]
            a, b = z.sum() + 2, len(z) - z.sum() + 2
            ll += betaln(a, b) - betaln(2, 2)
            rates.append(a / (a + b))
        return np.exp(ll), np.array(rates)

    e0 = lm(t * 0, t, 1)[0]
    ts, ys, pred = [], [], []
    for k in range(len(i)):
        z = pair[:, k]
        ts.append((1 - ASSIGNMENT_PRIOR) * e0 + ASSIGNMENT_PRIOR * lm(z, t, 2)[0])
        y_mass = 0.0
        delta = 0.0
        for partition, prior in zip(PARTITIONS, OUTCOME_PRIOR, strict=True):
            part = np.array(partition)
            l, mu = lm(part[2 * t + z], y, max(partition) + 1)
            delta += l * prior * (mu[part[2 + q[:, k]]] - mu[part[q[:, k]]])
            y_mass += l * prior
        ys.append(y_mass)
        pred.append(delta)
    shared = np.mean(np.asarray(ts) * ys)
    split = np.mean(ts) * np.mean(ys)
    first = np.mean(np.asarray(ts)[:, None] * pred, axis=0) + np.mean(ts) * np.mean(
        pred, axis=0
    )
    dual = []
    second = []
    for a, b in itertools.combinations(range(len(i)), 2):
        if len({i[a], j[a], i[b], j[b]}) < 4:
            continue
        z = pair[:, a] + pair[:, b] * 2
        test = q[:, a] + q[:, b] * 2
        tlike = lm(z, t, 4)[0]
        pro = lm(z, y, 4)[0]
        sat, means = lm(4 * t + z, y, 8)
        dual.append(0.5 * tlike * (pro + sat))
        second.append(0.5 * tlike * sat * (means[4 + test] - means[test]))
    truth = (first + np.mean(second, axis=0)) / (shared + split + np.mean(dual))
    fits, _, _ = mixture(x, t, y, (i, j), budgets=(10,))
    intercept, beta = fits["multiple10"]
    four = np.array(
        [query[:, key].prod(1) for key in itertools.combinations(range(5), 4)]
    ).T
    pred = intercept + (2 * q - 1) @ beta[:10] + four @ beta[10:]
    np.testing.assert_allclose(pred, truth, atol=1e-12)


def test_closed_form_soft_residual_model_matches_columnwise_fit():
    from scripts.pfn_estimator.classical import signed, soft_effect

    rng = np.random.default_rng(95)
    x = rng.integers(0, 2, (80, 6)).astype(float)
    query = rng.integers(0, 2, (21, 6)).astype(float)
    x[:3, 2] = np.nan
    z, zq = signed(x, query)
    treated = rng.uniform(-0.8, 0.8, len(z))
    outcome = treated * (0.1 + 0.85 * z[:, 1] * z[:, 3]) + rng.normal(size=len(z))
    a, pred = soft_effect(x, query, z, zq, treated, outcome)
    weights = treated**2
    residual = outcome - a * treated
    i, j = np.triu_indices(x.shape[1], 1)
    x2 = np.column_stack([z, z[:, i] * z[:, j]])
    q2 = np.column_stack([zq, zq[:, i] * zq[:, j]])
    result = np.zeros(len(query))
    den = 0.50
    for k, feature in enumerate(x2.T):
        center = np.average(feature, weights=weights)
        design = treated * (feature - center)
        info = design @ design
        beta = design @ residual / info
        variance = max(
            np.mean(residual**2) / info, np.sum((residual * design) ** 2) / info**2
        )
        prior = 0.25 / (z.shape[1] if k < z.shape[1] else len(i))
        for factor in [0.1, 0.3, 0.6]:
            v = factor**2 * np.mean(residual**2)
            bf = np.sqrt(variance / (variance + v)) * np.exp(
                0.5 * beta**2 * (1 / variance - 1 / (variance + v))
            )
            den += prior / 3 * bf
            result += prior / 3 * bf * (q2[:, k] - center) * beta * v / (variance + v)
    np.testing.assert_allclose(pred, a + result / den, atol=1.0e-12)


def test_arm_km_imputation_holds_out_observed_outcomes():
    from oci.tabular_pfn.outcomes import rmst_working_time
    from scripts.pfn_estimator.classical import impute

    times = np.array([0.2, 0.2, 0.4, 1.0, 0.6, 0.1, 0.3, 1.0, 0.05, 0.65])
    events = np.array([1, 0, 1, 0, 1, 1, 0, 0, 0, 0])
    t = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1])
    train = np.arange(8)
    expected = rmst_working_time(*map(torch.as_tensor, (t[:8], times[:8], events[:8])))
    filled = impute(times, events, t, train)
    np.testing.assert_allclose(filled[:8], expected.numpy())
    times[8] = 0.83
    events[8] = 1
    np.testing.assert_allclose(impute(times, events, t, train)[:8], filled[:8])
    np.testing.assert_allclose(filled[-1], 1.0)


def test_non_neural_comparators_are_query_independent():
    from scripts.pfn_estimator.classical import METHODS, predict
    from scripts.pfn_estimator.panels import structural

    meta, (x, t, y, e, *_) = next(structural(929, n=180, p=9))
    out = predict(x[: len(t)], t, y, e, x[len(t) :], meta["ot"])
    check = predict(x[: len(t)], t, y, e, x[len(t) : len(t) + 3], meta["ot"])
    assert set(out) == set(METHODS)
    for k, v in out.items():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
        np.testing.assert_allclose(v[:3], check[k], atol=1.0e-10)
    z = out["sparse_constant"]
    assert (z[:, 1] - z[:, 0]).std() < 1.0e-12


def test_symmetric_r_prediction_brackets():
    from scripts.pfn_estimator.oracle_mlp import envelope

    randomized = envelope(2048, 500, 0.036)
    assert randomized == pytest.approx((0.000056545, 0.002276593), abs=2.0e-9)
    assert envelope(2048, 500, 0.12) == pytest.approx((0.6602636, 0.8352284), abs=1e-7)
    assert envelope(5000, 500, 0.12)[0] > 0.9968
    assert envelope(2048, 5000, 0.20)[0] > 0.995
    with pytest.raises(ValueError):
        envelope(2048, 500, 0.0)


def test_symmetric_posterior_matches_direct_enumeration():
    from itertools import product

    from scripts.pfn_estimator.oracle_mlp import STRENGTHS, coefficients, exact

    rng = np.random.default_rng(1633)
    x = 2 * rng.integers(0, 2, (18, 5)) - 1
    z = 2 * rng.integers(0, 2, 18) - 1
    i, j = np.triu_indices(5, 1)
    q = x[:, i] * x[:, j]
    ds = np.array([sign * a for sign in [-1, 1] for a in STRENGTHS[1:]])
    probs = (1 + ds[:, None, None] * z[None, :, None] * q[None, :, :]) / 2
    joint = 0.5 * probs.prod(axis=1) / len(ds) / len(i)
    weights = joint / (joint.sum() + 0.5 * 0.5 ** len(z))
    target = ds @ weights
    beta = coefficients(q.T @ z, len(z), STRENGTHS[1:], 0.5)[0]
    np.testing.assert_allclose(beta, target, atol=1.0e-13)
    query = np.asarray(list(product([-1.0, 1.0], repeat=5)))
    feats = query[:, i] * query[:, j]
    stats = exact(x, z, (i, j), 2, -0.12)
    expected = np.mean((feats @ target + 0.12 * feats[:, 2]) ** 2)
    assert stats["bayes"] == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize("ot", ["binary", "continuous", "rmst"])
def test_per_study_mlp_uses_no_query_information_for_fitting(ot):
    from scripts.pfn_estimator.mlp import predict
    from scripts.pfn_estimator.panels import structural

    data = next(data for meta, data in structural(28, n=150, p=9) if meta["ot"] == ot)
    x, t, y, event, *_ = data
    n = len(t)
    full, diagnostics, tau = predict(x[:n], t, y, event, x[n:], ot, (0, 1, 2))
    small, second, tiny = predict(x[:n], t, y, event, x[n : n + 5], ot, (0, 1, 2))
    assert diagnostics == second
    for name, values in full.items():
        np.testing.assert_allclose(values[:5], small[name], atol=5.0e-7)
        if ot != "continuous":
            assert np.all((values >= 0) & (values <= 1))
    np.testing.assert_allclose(tau[:5], tiny, atol=5.0e-7)
    test = full["mlp_constant"]
    assert np.ptp(test[:, 1] - test[:, 0]) < 1.0e-12


def test_neural_r_intercept_and_crossfit():
    from sklearn.model_selection import StratifiedKFold

    from scripts.pfn_estimator.mlp import effect, nuisance

    rng = np.random.default_rng(998)
    x = rng.standard_normal((256, 11))
    t = np.tile(np.array([0.0, 1.0]), 96)
    y = rng.standard_normal(192)
    r, s, _, _ = nuisance(x[:192], t, y, None, x[192:], "continuous", (0, 1))
    _, held = next(StratifiedKFold(3, shuffle=True, random_state=41).split(x[:192], t))
    changed = y.copy()
    changed[held] += 47.0
    r2, s2, _, _ = nuisance(x[:192], t, changed, None, x[192:], "continuous", (0, 1))
    np.testing.assert_allclose(s2[held] - s[held], 47.0, atol=1e-10)
    np.testing.assert_allclose(r2[held], r[held], atol=1e-10)
    tau, epochs = effect(x[:192], r, s, x[192:], checkpoints=(0,))
    assert epochs == [0, 0, 0]
    np.testing.assert_allclose(tau, (r @ s) / (r @ r), atol=1e-12)
    known, _ = effect(x[:192], r, s, x[192:], known_zero=True, checkpoints=(0,))
    np.testing.assert_allclose(known, 0.0, atol=1e-12)


def test_standalone_comparison_averages_losses_before_rooting():
    from scripts.pfn_estimator.classical import measures
    from scripts.pfn_estimator.standalone_report import match, moments, summary

    a = np.zeros(8)
    first = measures(np.column_stack([a, a + 0.1]), a, a, 1.0)
    second = measures(np.column_stack([a, a - 0.1]), a, a, 1.0)
    reference = measures(np.column_stack([a, a]), a, a, 1.0)
    stats = np.stack(
        [[moments([row] * 3), moments([reference] * 3)] for row in [first, second]]
    )
    meta = [
        {
            "seed": k,
            "ot": "binary",
            "law": "null",
            "obs": 0,
            "panel": "control",
            "split": "fresh",
            "sha": str(k),
        }
        for k in range(3)
    ]
    match(meta, meta)
    with pytest.raises(ValueError, match="mismatched"):
        match(meta, list(reversed(meta)))
    total, _, paired = summary(meta, stats, ["base", "mlp_r"], [1, 2], 30)
    row = next(r for r in total if r["method"] == "base" and r["group"] == "all")
    assert row["mean_error"] == pytest.approx(0.0)
    assert row["average"] == pytest.approx(10.0)
    difference = next(
        r for r in paired if r["metric"] == "cate" and r["group"] == "all"
    )
    assert difference["difference"] == pytest.approx(10.0)


def test_effect_loss_due_to_missing_signs_by_enumeration():
    from itertools import product

    from scripts.pfn_estimator.mask_bound import moments, sign_moments

    entries = np.array(
        [
            [1.0, -1.0],
            [np.nan, np.nan],
            [np.nan, np.nan],
            [np.nan, 1.0],
            [1.0, np.nan],
            [-1.0, np.nan],
        ]
    )
    hidden = []
    for source in entries.T:
        v = np.tile(source, (2 ** np.isnan(source).sum(), 1))
        v[:, np.isnan(source)] = np.asarray(
            list(product([-1.0, 1.0], repeat=np.isnan(source).sum()))
        )
        legal = v[v.sum(1) == 0]
        hidden.append(legal)
        mean, second = sign_moments(source)
        np.testing.assert_allclose(mean, legal.mean(0))
        np.testing.assert_allclose(second, legal.T @ legal / len(legal))
    q = np.array([a * b for a, b in product(*hidden)])
    intercept = np.array([0.05, -0.04, 0.06, 0.2, 0.1, 0.0])
    slope = np.array([0.12, 0.11, 0.02, -0.05, 0.01, 0.07])
    y = intercept + q * slope
    result = moments(entries, y[0], intercept - q[0] * slope, q[0])
    errors = y - y.mean(0)
    assert result["mse"] == pytest.approx(np.mean(errors**2))
    assert result["cmse"] == pytest.approx(errors.var(axis=1).mean())
    assert result["group_mean_mse"] == pytest.approx(np.mean(errors.mean(1) ** 2))
    assert result["expected_true_var"] == pytest.approx(y.var(axis=1).mean())
    with pytest.raises(ValueError):
        sign_moments(np.ones(4))


def test_cue_extremes_reduce_to_exact_posteriors():
    from scripts.pfn_estimator.oracle_mlp import coefficients, tables
    from scripts.pfn_estimator.side_information import cue_risk
    from scripts.pfn_estimator.soft_pairs import squared_risk

    n = 64
    scores = np.array([8, 12, -20, 30, 2, 10])
    mask = np.array([True, True, False, True, False, False])
    d = -0.12
    sizes = (0.036, 0.08, 0.12)
    mass, mu = tables(n, sizes)
    for rate, which in [(mask.mean(), np.ones(len(mask), dtype=bool)), (1.0, mask)]:
        b = np.zeros(len(scores))
        b[which] = coefficients(scores[which], n, sizes, 0.5)[0]
        observed = cue_risk(mass[scores + n], mu[scores + n], mask, d, rate)
        assert observed == pytest.approx(squared_risk(b, 0, d), abs=1.0e-14)


def test_symmetric_study_is_ordinary_randomized_table():
    from scripts.pfn_estimator.oracle_mlp import block_data

    sign, u, raw, query = block_data(462, nmax=400, pmax=16, nquery=512)
    q = raw[:, 0] * raw[:, 1]
    d = 0.12 * sign
    z = 2 * (u < 0.5 + 0.5 * d * q) - 1
    t = np.random.default_rng(532).integers(0, 2, len(z))
    y = (1 + (2 * t - 1) * z) / 2
    assert query.shape == (512, 16)
    np.testing.assert_array_equal((2 * t - 1) * (2 * y - 1), z)
    arbitrary = np.linspace(-0.31, 0.25, len(t))
    np.testing.assert_allclose(
        (y - 0.5 - (t - 0.5) * arbitrary) ** 2, (z - arbitrary) ** 2 / 4, atol=1.0e-14
    )


def test_oracle_report_distinguishes_fitted_and_exact_bayes(tmp_path, monkeypatch):
    import json

    import pandas as pd

    from scripts.pfn_estimator import oracle_pfn as panel

    monkeypatch.setattr(panel, "BLOCKS", 2)
    (tmp_path / "oracle_mlp").mkdir()
    folder = tmp_path / "41" / "bayes"
    folder.mkdir(parents=True)
    (folder / "evaluation.json").write_text(json.dumps({"weights": "constant"}))
    runs = []
    for block in range(2):
        rows = []
        for n, p in panel.CELLS:
            for j, d in enumerate(panel.STRENGTHS):
                keys = {"n": n, "p": p, "d": d, "block": block}
                moments = {k: 0.01 for k in panel.METHODS}
                moments.update(zero=d**2, bayes=0.0025)
                rows.append({**keys, **moments})
                runs.append(
                    dict(
                        **keys,
                        seed=41,
                        variant="bayes",
                        weights="constant",
                        sha=f"case_{n}_{p}_{block}_{j}",
                        mse=0.04,
                        cmse=0.018,
                        arm=0.025,
                        gate=0.4,
                        cov=0.0,
                        var=d**2,
                        pvar=0.006,
                        shortlisted=1,
                    )
                )
        pd.DataFrame(rows).to_csv(
            tmp_path / "oracle_mlp" / f"block_{block}.csv", index=False
        )
    (folder / "oracle_pair.jsonl").write_text(
        "".join(json.dumps(v) + "\n" for v in runs)
    )
    panel.summary(tmp_path, tmp_path, [41], ["bayes"])
    report = pd.read_csv(tmp_path / "oracle_pair_summary.csv")
    assert not report.duplicated(["n", "p", "d", "method"]).any()
    assert np.allclose(report.loc[report.method == "bayes", "rmse"], 5.0)
    assert np.allclose(report.loc[report.method == "pfn_bayes", "rmse"], 20.0)


def test_binary_optimizer_sensitivity_reproduces_original_mlp():
    from scripts.pfn_estimator import mlp
    from scripts.pfn_estimator.mlp_optimization import estimate
    from scripts.pfn_estimator.panels import structural

    _, (x, t, y, *_) = next(structural(72, n=210, p=8))
    n = len(t)
    fitted, _, _ = mlp.predict(x[:n], t, y, None, x[n:], "binary", (0, 1, 2))
    alt, pred, early = estimate(x[:n], t, y, x[n:], "adam", 0.003, (0, 1, 2))
    np.testing.assert_allclose(alt, fitted["mlp_r"], atol=1.0e-6)
    assert pred.shape == (len(t), 2)
    assert early["effect_epoch"] <= 2
    for name in ("dense", "scaled"):
        arms, ctx, _ = estimate(x[:n], t, y, x[n:], name, 0.03, (0, 1))
        assert np.all((arms >= 0) & (arms <= 1))
        assert np.all((ctx[:, 0] >= 0.05) & (ctx[:, 0] <= 0.95))


@pytest.mark.parametrize("ot", ["binary", "continuous", "rmst"])
def test_transfer_preserves_reference_adam_when_selected(ot):
    from scripts.pfn_estimator import mlp
    from scripts.pfn_estimator.mlp_optimization import estimate
    from scripts.pfn_estimator.panels import structural

    x, t, y, event, *_ = next(
        data for meta, data in structural(901, n=150, p=12) if meta["ot"] == ot
    )
    n = len(t)
    fitted, _, raw = mlp.predict(x[:n], t, y, event, x[n:], ot, (0, 1, 2))
    alt, flat, tau = estimate(
        x[:n],
        t,
        y,
        x[n:],
        "adam",
        0.003,
        (0, 1, 2),
        endpoint=ot,
        event=event,
        constant=True,
    )
    np.testing.assert_allclose(alt, fitted["mlp_r"], atol=1.0e-6)
    np.testing.assert_allclose(flat, fitted["mlp_constant"], atol=1.0e-6)
    np.testing.assert_allclose(tau, raw, atol=1.0e-6)
    changed, _, _ = estimate(
        x[:n],
        t,
        y,
        x[n:],
        "scaled",
        0.03,
        (0, 1, 2),
        endpoint=ot,
        event=event,
        constant=True,
    )
    assert np.isfinite(changed).all()
    if ot != "continuous":
        assert np.all((changed >= 0.0) & (changed <= 1.0))


def test_symmetric_transfer_applies_same_regression():
    from scripts.pfn_estimator import mlp
    from scripts.pfn_estimator.mlp_optimization import fit_effect

    rng = np.random.default_rng(2986)
    x = rng.normal(size=(230, 19))
    outcomes = np.sign(rng.standard_normal(180))
    r = np.ones(180)
    expected, _ = mlp.effect(
        x[:180], r, outcomes, x[180:], known_zero=True, seed=289, checkpoints=(0, 1, 2)
    )
    actual, _ = fit_effect(
        x[:180],
        np.column_stack([r, outcomes]),
        x[180:],
        "adam",
        0.003,
        (0, 1, 2),
        known_zero=True,
        seed=289,
    )
    np.testing.assert_allclose(expected, actual, atol=1e-6)


def test_dropout_comparison_preserves_batches_and_removes_training_mask():
    from scripts.pfn_estimator import mlp
    from scripts.pfn_estimator.dropout_check import unmasked

    x = torch.randn((64, 12))
    normal = mlp.model(12, 1, 1845)
    regular = normal[:-1](x)
    state = torch.random.get_rng_state()
    ablated = unmasked(12, 1, 1845)
    train = ablated[:-1](x)
    torch.testing.assert_close(torch.random.get_rng_state(), state)
    with torch.no_grad():
        val = normal.eval()[:-1](x)
        no_mask_val = ablated.eval()[:-1](x)
    torch.testing.assert_close(train, val)
    torch.testing.assert_close(val, no_mask_val)
    assert not torch.equal(train, regular)


@pytest.mark.parametrize(
    "name,rate", [("adam", 0.003), ("dense", 0.25), ("scaled", 0.03)]
)
def test_hidden_dropout_stays_off_during_every_prediction(name, rate, monkeypatch):
    from scripts.pfn_estimator import mlp
    from scripts.pfn_estimator.dropout_check import unmasked
    from scripts.pfn_estimator.mlp_optimization import estimate

    monkeypatch.setattr(mlp, "model", unmasked)
    rng = np.random.default_rng(41)
    x = rng.normal(size=(220, 8))
    t, y = rng.integers(0, 2, size=(2, 180))
    arms, _, _ = estimate(x[:180], t, y, x[180:], name, rate, epochs=(0, 1, 2))
    assert np.isfinite(arms).all()
    if name == "adam":
        result, _, _ = mlp.predict(x[:180], t, y, None, x[180:], "binary", (0, 1, 2))
        np.testing.assert_allclose(arms, result["mlp_r"], atol=1e-6)


def test_stopping_replay_preserves_predictions_and_centering():
    from scripts.pfn_estimator import mlp
    from scripts.pfn_estimator.mlp_path import replay

    rng = np.random.default_rng(912)
    x = rng.normal(size=(300, 18))
    z = rng.choice([-1.0, 1.0], size=270)
    epochs = (0, 1, 2)
    ref, early = mlp.effect(
        x[:270], np.ones(270), z, x[270:], known_zero=True, seed=512, checkpoints=epochs
    )
    result, chosen, path = replay(x[:270], z, x[270:], 512, epochs)
    np.testing.assert_array_equal(ref, result)
    assert chosen == early
    assert path[0][:3] == (0, 1.0, 1.0)
    np.testing.assert_array_equal(path[0][3], np.zeros(30))
    assert len(path) == len(epochs)


def test_binary_arm_evidence_is_symmetric_in_treatment_labels():
    from scripts.pfn_estimator.arm_evidence import contrasts

    rng = np.random.default_rng(930)
    x = rng.integers(0, 2, size=(1600, 19))
    t = rng.integers(0, 2, size=len(x))
    y = rng.standard_normal(len(x)) + 0.25 * t * (2 * x[:, 2] - 1) * (2 * x[:, 3] - 1)
    ij = np.triu_indices(x.shape[1], 1)
    ref, _ = contrasts(x, t, y, ij)
    swapped, _ = contrasts(x, 1 - t, y, ij)
    for name in ref:
        np.testing.assert_allclose(ref[name], swapped[name], rtol=1.0e-7, atol=1.0e-10)


def test_binary_arm_audit_reproduces_original_r_weighting():
    from scripts.evaluate_pfn_v5_pilot import controls
    from scripts.pfn_estimator.arm_evidence import RULES, audit

    data = next(controls(641311, n=800, width=18))[1]
    scores = audit(data, 641311)
    assert [row["rule"] for row in scores] == list(RULES)
    assert all(0 <= row["mass"] <= row["pair_mass"] <= 1 + 1.0e-10 for row in scores)
    assert len({row["oracle_mse"] for row in scores}) == 1


def test_symmetric_allocation_keeps_binary_pair_effect_and_randomization():
    from scripts.pfn_estimator.arm_evidence import families

    samples = iter(families(700531))
    _, one = next(samples)
    _, both = next(samples)
    for i in (0, 1, 5):
        np.testing.assert_array_equal(one[i], both[i])
    np.testing.assert_allclose(both[4] + 0.5 * both[5], one[4])
    assert np.any(one[2] != both[2])


def test_arm_comparison_checks_model_and_case_identity(tmp_path, monkeypatch):
    import csv
    import json

    from scripts.pfn_estimator import arm_pfn

    seeds = (100, 101, 102)
    blocks = (1, 2, 3, 4)
    monkeypatch.setattr(arm_pfn, "SEEDS", seeds)
    monkeypatch.setattr(arm_pfn, "BLOCKS", blocks)
    d = tmp_path / "arm_evidence"
    d.mkdir()
    all_rows = []
    for block in blocks:
        rows = []
        for law in [
            "treated",
            "symmetric",
            "observational",
            "weak",
            "single_null",
            "prognostic",
            "confounder",
            "instrument",
        ]:
            mse = 0.02 if law == "symmetric" else 0.01
            entry = {
                "law": law,
                "seed": block,
                "sha": f"{block}-{law}",
                "mse": mse,
                "cmse": mse,
                "pate": 0.0,
                "ate": 0.0,
                "var": 0.01,
            }
            all_rows.append(entry)
            rows.extend(dict(entry, rule=name) for name in arm_pfn.ae.RULES)
        (d / f"seed_{block}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    for s in seeds:
        for variant in arm_pfn.MODELS:
            folder = tmp_path / str(s) / variant
            folder.mkdir(parents=True)
            (folder / "evaluation.json").write_text(json.dumps({"weights": variant}))
            path = folder / "arm_placement.jsonl"
            path.write_text(
                "".join(
                    json.dumps(dict(r, weights=variant, train=s, variant=variant))
                    + "\n"
                    for r in all_rows
                )
            )
    arm_pfn.comparison(tmp_path)
    with (d / "matched.csv").open() as f:
        table = list(csv.DictReader(f))
    assert len(table) == 56
    by_law = [r for r in table if r["law"] == "symmetric"]
    assert all(
        float(r["vs_treated"]) == pytest.approx(100 * (0.02**0.5 - 0.1)) for r in by_law
    )
    assert all(float(r["arms_lo"]) == pytest.approx(0.0) for r in table)
    path.write_text(path.read_text().replace("1-treated", "wrong"))
    with pytest.raises(ValueError, match="unpaired"):
        arm_pfn.comparison(tmp_path)


def test_binary_assignment_intervention_holds_queries_and_restores_masks():
    from scripts.pfn_estimator.binary_diagnosis import patients

    examples = list(patients(1))
    assert len(examples) == 36
    for law in ["varying", "reversal"]:
        rows = {
            (m["assignment"], m["features"]): (data, idx)
            for m, data, idx in examples
            if m["law"] == law
        }
        reference, _ = rows["randomized", "eight"]
        for data, _ in rows.values():
            np.testing.assert_array_equal(reference[4], data[4])
            np.testing.assert_array_equal(reference[5], data[5])
        full, idx = rows["observational", "all"]
        np.testing.assert_array_equal(full[0][:, idx], reference[0])
        complete, _ = rows["balanced", "complete"]
        assert np.isnan(reference[0]).any()
        assert np.isfinite(complete[0]).all()
        assert np.mean(complete[1]) == pytest.approx(0.5, abs=0.06)
        assert abs(np.mean(reference[1]) - 0.5) > 0.3


def test_unsupported_arm_scores_use_residual_evidence():
    from scripts.pfn_estimator.binary_diagnosis import scoring_options

    rng = np.random.default_rng(423)
    x = rng.standard_normal((508, 8))
    x[rng.random(x.shape) < 0.1] = np.nan
    t = rng.permutation(np.r_[np.ones(28), np.zeros(352)])
    y = rng.integers(0, 2, len(t)).astype(float)
    _, valid, models = scoring_options(
        x[:380], x[380:], t, y, np.arange(8), "threshold"
    )
    assert not valid
    for key in ["arms", "symmetric_mix"]:
        np.testing.assert_array_equal(models["original"][0], models[key][0])


def test_representation_rotation_is_information_preserving():
    from scripts.pfn_estimator.representation import ALIGNED, DENSE, populations

    cases = iter(populations(6, (300,)))
    _, a = next(cases)
    _, b = next(cases)
    for i in [1, 2, 4, 5]:
        np.testing.assert_array_equal(a[i], b[i])
    np.testing.assert_allclose(
        a[0][:, 1:] @ ALIGNED.T, b[0][:, 1:] @ DENSE.T, atol=1e-11
    )
    for data in [a, b]:
        np.testing.assert_allclose(data[0][:, 1:].mean(1), 0.0, atol=1e-10)
        np.testing.assert_allclose(data[0][:, 1:].std(1), 1.0, atol=1e-10)


def test_group_estimators_preserve_rotations_without_changing_arm_labels():
    from scripts.pfn_estimator.representation import (
        candidate_predictions,
        joint_residuals,
        populations,
    )

    cases = iter(populations(7, (510,)))
    for _ in range(6):
        next(cases)
    _, a = next(cases)
    _, b = next(cases)

    def fit(data):
        x, t, y = data[:3]
        z, q = x[: len(t)], x[len(t) :]
        r, s, arms, _ = joint_residuals(z, t, y, q)
        return r, s, arms, candidate_predictions(z, r, s, q)

    for first, second in zip(fit(a), fit(b), strict=True):
        np.testing.assert_allclose(first, second, atol=1.0e-10)
