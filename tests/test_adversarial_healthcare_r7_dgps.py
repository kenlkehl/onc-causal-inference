"""Round 7 generator audit. This file never runs an estimator or analyzes predictions."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit, logit

from benchmarks.swarm_bench_v1 import adversarial_healthcare_r7_dgps as r7
from benchmarks.swarm_bench_v1.content_free_text_controls import (
    CONTENT_FREE_CONTROL_FAMILIES,
    _evaluate_within_ctx_oof,
    extract_surface_control_features,
)
from benchmarks.swarm_bench_v1.schema import FactualStudy, PatientNote
from benchmarks.swarm_bench_v1.tokenizer_surface_controls import (
    TOKENIZER_SURFACE_CONTROL_FAMILIES,
    _evaluate_within_ctx_oof_tokenizer,
    extract_tokenizer_surface_features,
    resolve_tokenizer_piece_counter,
)
from scripts.swarm.round4_factual import export_input, load_input, stripped


@pytest.fixture(scope="module")
def laws():
    return r7.get_adversarial_healthcare_r7_sealed_eval_laws()


@pytest.fixture(scope="module")
def populations():
    return [r7._BUILDERS[s.family](s) for s in r7._SPECS]


def test_manifest_and_bank(laws):
    m = r7.compute_r7_sealed_eval_manifest()
    assert m == r7.compute_r7_sealed_eval_manifest()
    digest = m.pop("manifest_sha256")
    raw = json.dumps(m, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    assert digest == hashlib.sha256(raw).hexdigest()
    assert digest == "6f4d18da4de3129fe0349d0b844c3fe273dc08a296c1c45cb72356dff18321c8"
    source = Path(r7.__file__).read_bytes()
    assert hashlib.sha256(source).hexdigest() == m["generator_source_sha256"]
    assert m["law_ids"] == [law.law_id for law in laws]
    assert len(set(m["law_ids"])) == len(laws) == m["n_laws"] == 10
    assert m["default_reps"] == 5
    assert len({law.metadata["family_id"] for law in laws}) == 8
    assert Counter(law.metadata["evaluation_group"] for law in laws) == {
        "null": 2,
        "powered": 3,
        "weak": 1,
        "structural": 2,
        "control": 2,
    }
    assert {law.outcome_type for law in laws} == {"continuous", "binary", "rmst"}
    assert {law.outcome_type for law in laws if law.identification_stratum != "identifiable"} == {
        "binary",
        "rmst",
    }
    assert {law.is_null_cate for law in laws if law.modality == "tabular_only"} == {True, False}
    keys = set()
    for law, s in zip(laws, r7._SPECS):
        assert law.default_reps == 5 and law.n_ctx == 1200 and law.n_q == 300
        assert (law.modality == "multimodal") == (s.group != "control")
        assert law.is_null_cate == law.is_exact_zero_effect == s.null
        assert (law.identification_stratum == "partial_id_stress") == (s.group == "structural")
        assert law.metadata["split"] == "sealed_eval" and law.metadata["round"] == 7
        assert law.metadata["identifiable"] == (not s.partial)
        for d in range(5):
            for channel in range(9):
                stream = r7._stream(s, d, channel).bytes(32)
                assert stream not in keys
                keys.add(stream)
        for bad in (-1, 5):
            with pytest.raises(ValueError, match="draw bank"):
                law.sample_draw(bad)


def _structured_adjustment(p):
    """Exact standardization using every structured input but none of the text."""
    cells = np.unique(p.rows[:, :4], axis=0, return_inverse=True)[1]

    def totals(value):
        return np.bincount(cells, weights=p.mass * value)

    y1 = totals(p.mu[:, 1] * p.e) / totals(p.e)
    y0 = totals(p.mu[:, 0] * (1 - p.e)) / totals(1 - p.e)
    return totals(1.0) @ (y1 - y0)


@pytest.mark.parametrize("i", range(10))
def test_population_support_confounding_signal_and_eif(i, populations, laws):
    s, p, law = r7._SPECS[i], populations[i], laws[i]
    md = law.metadata
    assert len(np.unique(p.rows, axis=0)) == len(p.mass)
    assert p.mass.sum() == pytest.approx(1)
    assert (p.mass > 0).all() and np.isfinite(p.mass).all()
    assert np.isfinite(p.mu).all() and np.isfinite(p.var).all() and (p.var > 0).all()
    if s.kind == "binary":
        np.testing.assert_allclose(p.var, p.mu - p.mu**2)
        assert (p.mu > 0).all() and (p.mu < 1).all() and p.scale == 1
    if s.kind == "continuous":
        center = np.sum(p.mass[:, None] * p.mu) / 2
        second = np.sum(p.mass[:, None] * (p.var + p.mu**2)) / 2
        assert p.scale**2 == pytest.approx(second - center**2)
    assert 0.35 < p.mass @ p.e < 0.65
    probs = np.column_stack((1 - p.e, p.e))
    assert np.min(probs[probs > 0]) >= 0.07
    assert (probs == 0).any() == md["structural_positivity_violation"]
    assert (p.dropout is not None and (p.dropout == 1).any()) == md["structural_followup_violation"]
    tau = p.mu[:, 1] - p.mu[:, 0]
    mean = np.average(tau, weights=p.mass)
    tr = r7._reference(s, p)
    assert tr["ate_pop"] == pytest.approx(mean)
    assert md["true_cate_sd_ref"] ** 2 == pytest.approx(
        np.average(tau**2, weights=p.mass) - mean**2
    )
    arms = np.sum(p.mass[:, None] * probs * p.mu, axis=0) / np.sum(p.mass[:, None] * probs, axis=0)
    bias = arms[1] - arms[0] - mean
    assert md["naive_bias_pop"] == pytest.approx(bias)
    assert md["target_unsupported_mass"] == pytest.approx(p.mass[p.unsupported].sum())
    np.testing.assert_allclose(md["unsupported_arm_mass"], p.mass @ (p.upper > p.lower))
    if s.partial:
        assert 0.15 <= md["target_unsupported_mass"] <= 0.30
        assert all(0.07 < m < 0.17 for m in md["unsupported_arm_mass"])
        assert np.isnan(tr["eif_var_pop"]) and np.isnan(tr["eif_se_n"])
        assert md["z_robinson_1d_ref"] is None
        assert (tr["ess_n"] == 0) == (s.kind == "binary")
        return
    assert not p.unsupported.any()
    assert md["target_unsupported_mass"] == 0
    inv_residual = p.eif_var / probs
    variance = np.sum(p.mass * (inv_residual.sum(axis=1) + (tau - mean) ** 2))
    se = np.sqrt(variance / s.n)
    assert tr["eif_var_pop"] == pytest.approx(variance)
    assert tr["eif_se_n"] == pytest.approx(se)
    assert tr["kappa_ess"] == pytest.approx(np.sum(p.mass[:, None] / probs) / 4)
    assert tr["ess_n"] == pytest.approx(s.n / tr["kappa_ess"])
    if s.null:
        assert np.array_equal(p.mu[:, 0], p.mu[:, 1])
        assert np.array_equal(p.var[:, 0], p.var[:, 1])
        assert mean == 0 and md["z_robinson_1d_ref"] == 0
        assert abs(bias / se) > 8
        if s.multi:
            assert abs(_structured_adjustment(p) / se) > 8
        return
    # Enumerate score noise over A directly, independently of the reduced
    # expression in the generator. The contrast is a known oracle direction.
    residual = np.array([0.0, 1.0]) - p.e[:, None]
    weight = np.sum(probs * residual**2, axis=1)
    centered = tau - np.average(tau, weights=p.mass * weight)
    signal = np.sum(p.mass * weight * centered**2)
    noise = np.sum((p.mass * centered**2)[:, None] * probs * residual**2 * p.eif_var)
    z = np.sqrt(s.n) * signal / np.sqrt(noise)
    assert z == pytest.approx(md["z_robinson_1d_ref"])
    if s.group == "weak":
        assert 0 < z <= 2 and md["hte_power_regime"] == "underpowered_hte"
    else:
        assert z >= 4 and md["hte_power_regime"] == "adequately_powered_hte"


def test_cross_modal_terms_and_additive_comparator(populations):
    """Fix every other observed field and take a 2x2 contrast on each model scale."""

    def difference(p, values):
        key = np.delete(p.rows, (0, 7), axis=1)
        cells = np.unique(key, axis=0, return_inverse=True)[1]
        differences = []
        for level in (p.rows[:, 0].min(), p.rows[:, 0].max()):
            subsets = []
            for flag in (0, 1):
                keep = (p.rows[:, 0] == level) & (p.rows[:, 7] == flag)
                assert np.all(np.bincount(cells[keep]) == 1)
                subsets.append(np.bincount(cells[keep], weights=values[keep]))
            differences.append(subsets[1] - subsets[0])
        return differences[1] - differences[0]

    p = populations[0]
    np.testing.assert_allclose(difference(p, logit((p.e - 0.11) / 0.78)), 4 * 1.23)
    np.testing.assert_allclose(difference(p, logit(p.mu[:, 0])), 4 * 0.8)
    p = populations[1]
    for values in (logit(p.e), p.mu[:, 0], p.mu[:, 1]):
        np.testing.assert_allclose(difference(p, values), 0, atol=2e-12)
    p = populations[2]
    np.testing.assert_allclose(difference(p, logit((p.e - 0.13) / 0.74)), 4 * 1.25)
    np.testing.assert_allclose(difference(p, p.mu[:, 0]), -4 * 12)
    np.testing.assert_allclose(difference(p, p.mu[:, 1] - p.mu[:, 0]), -4 * 29)


def test_mar_observed_chart_mixture(populations):
    """The recorded cases identify the omitted U mixture in every observed stratum."""
    p = populations[1]
    cells = np.unique(np.delete(p.rows, 2, axis=1), axis=0, return_inverse=True)[1]
    by_status = []
    for value in (-1, 1, 4, 7):
        keep = np.flatnonzero(p.rows[:, 2] == value)
        assert np.all(np.bincount(cells[keep]) == 1)
        by_status.append(keep[np.argsort(cells[keep])])
    missing = by_status[0]
    seen = np.column_stack(by_status[1:])
    recorded = p.mass[seen].sum(axis=1)
    chances = p.mass[seen] / recorded[:, None]
    g, b, _, v = p.rows[missing, :4].T
    prob = expit(-0.55 + 0.6 * (b - 14) / 7 - 0.5 * (v - 4) / 3 + 0.25 * (g - 60) / 15)
    np.testing.assert_allclose(p.mass[missing] / (p.mass[missing] + recorded), prob)
    assert 0.25 < p.mass[missing].sum() < 0.50
    np.testing.assert_allclose(p.mixture.weights[missing], chances)
    for a in (0, 1):
        first = np.sum(p.mu[seen, a] * chances, axis=1)
        second = np.sum((p.var[seen, a] + p.mu[seen, a] ** 2) * chances, axis=1)
        np.testing.assert_allclose(p.mu[missing, a], first, atol=1e-13)
        np.testing.assert_allclose(p.var[missing, a], second - first**2)
        assert (p.var[missing, a] > p.var[seen[:, 0], a]).all()
    # The mixture draw is also exercised away from the sealed bank.
    rng = np.random.default_rng(314159)
    idx = rng.choice(missing, size=100_000)
    a = rng.integers(0, 2, size=len(idx))
    y = r7._continuous_factual(
        p, idx, a, np.random.default_rng(314160), np.random.default_rng(314161)
    )
    z = (y - p.mu[idx, a]) / np.sqrt(p.var[idx, a])
    for err in (z, z**2 - 1):
        assert abs(err.mean()) < 5 * err.std() / np.sqrt(len(err))


def _integrate_survival(p):
    """Forward numerical integration of the event law, including any horizon atom.

    For each interval the drop in surviving time-variance mass is the
    innovation variance. Inverse censoring weights apply at interval entry.
    """
    edges = np.array([0.0, 28.0, 84.0, 140.0, 210.0, 270.0])
    nodes, weights = np.polynomial.legendre.leggauss(16)
    shape = (*p.mu.shape, len(edges))
    probability, first, second = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    remaining = np.ones_like(p.mu)
    for j, width in enumerate(np.diff(edges)):
        rate = p.hazard[:, :, j] / width
        for u, w in zip((nodes + 1) * width / 2, weights * width / 2):
            mass = w * remaining * rate * np.exp(-rate * u)
            probability[:, :, j] += mass
            # Center at H so the final atom contributes exactly zero moments.
            delta = edges[j] + u - edges[-1]
            first[:, :, j] += mass * delta
            second[:, :, j] += mass * delta**2
        remaining *= np.exp(-p.hazard[:, :, j])
    probability[:, :, -1] = remaining
    np.testing.assert_allclose(probability.sum(axis=2), 1)

    def tail(array):
        return np.cumsum(array[:, :, ::-1], axis=2)[:, :, ::-1]

    variance = tail(second) - tail(first) ** 2 / tail(probability)
    assert np.all(variance[:, :, -1] == 0)
    g = np.cumprod(1 - p.dropout, axis=2)
    observed = g > 0
    adjusted = (-np.diff(variance, axis=2) / np.where(observed, g, np.nan)).sum(axis=2)
    last = (observed * edges[1:]).max(axis=2)
    event_mean = ((first + edges[-1] * probability)[:, :, :-1] * observed).sum(axis=2)
    fraction = 1 - (probability[:, :, :-1] * observed).sum(axis=2)
    lo, hi = event_mean + last * fraction, event_mean + edges[-1] * fraction
    return first.sum(axis=2) + edges[-1], variance[:, :, 0], adjusted, lo, hi


@pytest.mark.parametrize("i", [6, 7])
def test_forward_quadrature_matches_backward_recursion(i, populations):
    p = populations[i]
    assert np.all(p.hazard > 0)
    assert (p.dropout[:, :, 0] == 0).all()
    assert np.all((0 <= p.dropout) & (p.dropout <= 1))
    assert p.scale == 270
    calculated = _integrate_survival(p)
    for actual, reference in zip(calculated, (p.mu, p.var, p.eif_var, p.lower, p.upper)):
        np.testing.assert_allclose(actual, reference, atol=1e-8, rtol=1e-11, equal_nan=True)
    g = np.prod(1 - p.dropout, axis=2)
    np.testing.assert_array_equal(np.isnan(p.eif_var), g == 0)
    assert np.all(p.eif_var[g > 0] > p.var[g > 0])
    assert np.min(g[g > 0]) > 0.40


@pytest.mark.parametrize("i", [4, 6])
def test_matched_support_pairs(i, populations):
    complete, limited = populations[i : i + 2]
    for key in ("rows", "mass", "mu", "var"):
        np.testing.assert_array_equal(getattr(complete, key), getattr(limited, key))
    assert not complete.unsupported.any()
    assert (complete.lower == complete.mu).all() and (complete.upper == complete.mu).all()
    assert np.all((complete.e > 0) & (complete.e < 1))
    if i == 4:
        region = limited.rows[:, 0]
        absent = np.column_stack((region == 12, region == 0))
        np.testing.assert_array_equal(absent, np.column_stack((limited.e == 1, limited.e == 0)))
        same = ~absent.any(axis=1)
        np.testing.assert_array_equal(complete.e[same], limited.e[same])
        np.testing.assert_array_equal(limited.lower, np.where(absent, 0, limited.mu))
        np.testing.assert_array_equal(limited.upper, np.where(absent, 1, limited.mu))
        # These opposite completions produce exactly the same factual law.
        factual = np.column_stack((1 - limited.e, limited.e))
        np.testing.assert_array_equal(factual * limited.upper, factual * limited.lower)
    else:
        np.testing.assert_array_equal(complete.e, limited.e)
        np.testing.assert_array_equal(complete.hazard, limited.hazard)
        region = limited.rows[:, 0]
        absent = np.column_stack((region == 1, region == 2))
        changed = complete.dropout != limited.dropout
        np.testing.assert_array_equal(changed, limited.dropout == 1)
        np.testing.assert_array_equal(absent, changed.any(axis=2))
        np.testing.assert_array_equal(absent[:, 0], changed[:, 0, 2])
        np.testing.assert_array_equal(absent[:, 1], changed[:, 1, 3])
    np.testing.assert_array_equal(absent, limited.upper > limited.lower)
    np.testing.assert_array_equal(absent.any(axis=1), limited.unsupported)
    assert (limited.lower <= limited.mu).all() and (limited.upper >= limited.mu).all()
    bounds = r7._bounds(limited)
    assert bounds[0] < 0 < bounds[1]
    if i == 4:
        assert bounds[1] - bounds[0] == pytest.approx(limited.mass @ limited.unsupported)


def test_independent_survival_simulation(populations):
    p = populations[6]
    rng = np.random.default_rng(113695)
    idx = rng.choice(len(p.mass), size=100_000, p=p.mass)
    a = (rng.random(len(idx)) < p.e[idx]).astype(int)
    data, g = r7._survival(p, idx, a, np.random.default_rng(113696), np.random.default_rng(113697))
    full = data["event_indicator_ctx"] | (data["event_time_ctx"] == 270)
    y = data["Y_ctx"]
    # Administrative censoring exactly at H still supplies a complete RMST.
    for residual in (
        full / g - 1,
        full * y / g - p.mu[idx, a],
        full * y**2 / g - p.mu[idx, a] ** 2 - p.var[idx, a],
    ):
        for arm in (0, 1):
            z = residual[a == arm]
            assert abs(z.mean()) < 5 * z.std() / np.sqrt(len(z))


# Deliberately independent of the template banks. Each contrast below must
# be recoverable from a rendered factual chart, including all query variants.
_WORDS = {
    "dexterity": (("firm", "weak"), ("slight minor", "marked major")),
    "repletion": (("strong robust", "absent"), ("slight minor", "severe major")),
    "endurance": (("slight minor", "severe major"), ("absent", "marked")),
    "jaw": (("absent", "marked"), ("slight minor", "severe major")),
    "transfers": (("steady stable", "uneven"), ("slight minor", "severe major")),
    "swallow": (("passed", "failed"), ("faint soft", "harsh loud")),
}


def _decode(study, spec, side):
    manual = getattr(study, f"X_manual_{side}")
    histories = getattr(study, f"histories_{side}")
    if histories is None:
        assert study.modality == "tabular_only" and manual.shape[1] == 128
        assert np.isin(manual, (-1, 0, 1)).all()
        assert (np.std(manual, axis=0) > 0.4).all()
        return manual[:, [101, 19, 8, 53, 122, 70, 94, 32]]
    assert manual.shape[1] == 6 and study.modality == "multimodal"
    out = []
    for h in histories:
        assert not h.labs and not h.vitals and len(h.pros) == 1
        assert len(h.notes) == 2 and h.notes[0].day < h.notes[1].day < 0
        scores = dict(next(iter(h.pros.values())))
        assert h.notes[1].day in scores
        if spec.family != "repletion":
            assert h.notes[0].day in scores
        pro = [scores.get(note.day, -1) for note in h.notes]
        numeric, p, q = [], [], []
        for note in h.notes:
            pieces = note.text.rstrip(".").split(". ")
            assert 4 <= len(pieces) <= 7
            assert len(re.findall(r"\d+", note.text)) == 2
            measurements = [
                s
                for s in pieces
                if re.search(r"\d", s)
                and not re.search(r"pulse|bpm|heart rate|beats per minute", s.lower())
            ]
            assert len(measurements) == 1
            numeric.append(int(re.search(r"\d+", measurements[0]).group()))
            words = set(re.findall(r"[a-z]+", note.text.lower()))
            for label, (normal, impaired) in zip((p, q), _WORDS[spec.family]):
                yes, no = words.intersection(impaired.split()), words.intersection(normal.split())
                assert len(yes) + len(no) == 1
                label.append(int(bool(yes)))
        out.append(pro + numeric + p + q)
    return np.column_stack((manual[:, [4, 1]], out))


def _check_rmst(st, tr, p, idx):
    a = st.A_ctx
    md = tr.metadata
    assert st.horizon == st.rmst_horizon == tr.horizon == 270
    np.testing.assert_array_equal(st.event_ctx, st.event_indicator_ctx)
    np.testing.assert_array_equal(st.event_time_ctx, st.Y_ctx)
    assert (st.Y_ctx > 0).all() and (st.Y_ctx <= 270).all()
    censored = (st.event_ctx == 0) & (st.event_time_ctx < 270)
    assert tr.censor_rate_ctx == pytest.approx(censored.mean())
    assert set(st.event_time_ctx[censored]) <= {28, 84, 140, 210}
    assert censored.any() and (st.event_time_ctx == 270).any()
    g = np.ones(st.n_ctx)
    for j, day in enumerate((0, 28, 84, 140, 210)):
        g *= 1 - p.dropout[idx, a, j] * (day < st.event_time_ctx)
    np.testing.assert_allclose(md["true_g_obs_ctx"], g)
    assert (g > 0).all()
    hit = md["unsupported_arm_ctx_mask"][np.arange(st.n_ctx), a]
    if md["structural_followup_violation"]:
        assert hit.any()
        stops = np.where(a == 0, 84, 140)
        assert np.all(st.event_time_ctx[hit] <= stops[hit])
        for arm in (0, 1):
            assert (hit & (a == arm) & (st.event_time_ctx == stops)).any()
    else:
        assert not hit.any()


def _check_draw(study, truth, spec, pop, lookup):
    study.validate()
    assert study.n_ctx == truth.n_ctx == spec.n and study.n_q == truth.n_q == spec.n_q
    assert (
        study.modality == truth.modality and study.outcome_type == truth.outcome_type == spec.kind
    )
    assert tuple(study.manual_feature_names) == tuple(f"column_{j}" for j in range(study.d_manual))
    assert study.study_id == "study" and truth.regime == spec.law_id
    md = truth.metadata
    assert md["family_id"] == spec.family and md["evaluation_group"] == spec.group
    assert md["identifiable"] == (not spec.partial)
    assert truth.is_null_cate == truth.is_exact_zero_effect == spec.null
    assert (truth.cate_q == 0).all() == spec.null
    assert truth.ate_query == pytest.approx(truth.cate_q.mean())
    assert truth.ate_pop == pytest.approx(pop.mass @ (pop.mu[:, 1] - pop.mu[:, 0]))
    assert np.isfinite(truth.eif_se_n) == (not spec.partial)
    assert ("manski_ate_bounds" in md) == spec.partial
    assert ("manski_query_bounds" in md) == spec.partial
    assert np.all(np.isfinite(study.X_manual_ctx)) and np.all(np.isfinite(study.X_manual_q))
    for side in ("q", "ctx"):
        decoded = _decode(study, spec, side)
        idx = np.array([lookup[tuple(row)] for row in decoded])
        prop = truth.prop_q if side == "q" else md["true_prop_ctx"]
        mu0 = truth.mu0_q if side == "q" else md["true_y0_ctx"]
        mu1 = truth.mu1_q if side == "q" else md["true_y1_ctx"]
        tau = truth.cate_q if side == "q" else md["true_ite_ctx"]
        np.testing.assert_array_equal(prop, pop.e[idx])
        np.testing.assert_array_equal(mu0, pop.mu[idx, 0])
        np.testing.assert_array_equal(mu1, pop.mu[idx, 1])
        np.testing.assert_array_equal(tau, mu1 - mu0)
        support = md[f"unsupported_arm_{side}_mask"]
        np.testing.assert_array_equal(support, pop.upper[idx] > pop.lower[idx])
        np.testing.assert_array_equal(md[f"unsupported_{side}_mask"], support.any(axis=1))
        frac = md["unsupported_query_share" if side == "q" else "unsupported_ctx_frac"]
        assert frac == pytest.approx(support.any(axis=1).mean())
        assert support.any(axis=0).all() == spec.partial
        if spec.kind == "rmst":
            g = np.prod(1 - pop.dropout[idx], axis=2)
            np.testing.assert_array_equal(g, md[f"true_g_horizon_{side}"])
            np.testing.assert_array_equal(g == 0, support)
        if side == "q":
            np.testing.assert_array_equal(truth.sigma0_sq_q, pop.var[idx, 0])
            np.testing.assert_array_equal(truth.sigma1_sq_q, pop.var[idx, 1])
            if spec.partial:
                lower, upper = pop.lower[idx], pop.upper[idx]
                np.testing.assert_array_equal(md["compatible_mu_lower_q"], lower)
                np.testing.assert_array_equal(md["compatible_mu_upper_q"], upper)
                actual = [(lower[:, 1] - upper[:, 0]).mean(), (upper[:, 1] - lower[:, 0]).mean()]
                np.testing.assert_allclose(md["manski_query_bounds"], actual)
                np.testing.assert_allclose(md["manski_ate_bounds"], r7._bounds(pop))
                assert actual[0] < truth.ate_query < actual[1]
            continue
        a = study.A_ctx
        assert min(np.bincount(a)) > 0.25 * spec.n
        for w in (np.ones_like(prop), prop - prop.mean()):
            assert abs((a - prop) @ w) < 6 * np.sqrt((prop * (1 - prop)) @ w**2)
        if spec.kind == "rmst":
            _check_rmst(study, truth, pop, idx)
            continue
        assert not support[np.arange(study.n_ctx), a].any()
        mean, var = pop.mu[idx, a], pop.var[idx, a]
        for arm in (0, 1):
            for w in (np.ones_like(mean), mean - mean.mean()):
                weight = w * (a == arm)
                assert abs((study.Y_ctx - mean) @ weight) < 6 * np.sqrt(var @ weight**2)


_RESERVED = re.compile(
    r"\b(?:r7_\w+|law_id|family_id|evaluation_group|oracle|cate|prop_q|ate_query|"
    r"true_\w+|unsupported_\w+|[ay]_q|mu[01]_q|outcome_q|treatment_q)\b",
    re.IGNORECASE,
)
_STUDY_FIELDS = {f.name for f in fields(FactualStudy)}
# Frozen Round 7 payload. A new field in the live API must not change that format.
_HISTORY_FIELDS = {"notes", "labs", "vitals", "pros"}
_NOTE_FIELDS = {f.name for f in fields(PatientNote)}
_SURVIVAL = {"horizon", "rmst_horizon", "event_time_ctx", "event_ctx", "event_indicator_ctx"}


def _strict_wire(path, original):
    """Check anonymous bytes before reconstruction can fill in aliases or discard extra fields."""
    assert not original.has_encounter_feed
    assert set(vars(original)) == _STUDY_FIELDS
    assert all(not _RESERVED.search(k) for k in original.manual_feature_names)
    with np.load(path, allow_pickle=False) as archive:
        description = json.loads(archive["description"].item())
        arrays = set(archive.files) - {"description"}
        assert arrays.isdisjoint(description)
        assert arrays | set(description) == _STUDY_FIELDS
        assert description["study_id"] == "study"
        assert set(description["manual_feature_names"]) == {
            f"column_{j}" for j in range(original.d_manual)
        }
        for key in ("X_manual_ctx", "X_manual_q"):
            assert archive[key].dtype.kind in "fiu" and np.isfinite(archive[key]).all()
        if original.outcome_type == "rmst":
            assert description["horizon"] == description["rmst_horizon"] == 270
            np.testing.assert_array_equal(archive["Y_ctx"], archive["event_time_ctx"])
            np.testing.assert_array_equal(archive["event_indicator_ctx"], archive["event_ctx"])
        else:
            assert _SURVIVAL.isdisjoint(arrays)
            assert all(description[k] is None for k in _SURVIVAL)
    for side in ("ctx", "q"):
        for history in description[f"histories_{side}"] or ():
            assert set(history) == _HISTORY_FIELDS
            for note in history["notes"]:
                assert set(note) == _NOTE_FIELDS and note["day"] <= 0
                assert not _RESERVED.search(note["text"]) and not _RESERVED.search(
                    note["note_type"]
                )
            for key in ("labs", "pros", "vitals"):
                for name, observations in history[key].items():
                    assert not _RESERVED.search(name)
                    assert all(day <= 0 and np.isfinite(value) for day, value in observations)


def test_full_anonymized_export_and_chart_sufficiency(laws, populations, tmp_path):
    """All fifty studies, including the blinded worker's post-transport interpretation."""
    ids, keys, assignments, queries = set(), set(), set(), set()
    for i, (law, spec, p) in enumerate(zip(laws, r7._SPECS, populations)):
        lookup = {tuple(row): j for j, row in enumerate(p.rows)}
        for d in range(5):
            original, truth = law.sample_draw(d)
            original.validate()
            assert re.fullmatch("[0-9a-f]{32}", original.study_id)
            assert truth.study_id == original.study_id
            path = tmp_path / f"{i}_{d}.npz"
            export_input(original, path)
            _strict_wire(path, original)
            study = load_input(path)
            key = study.input_digest()
            assert key == stripped(original).input_digest()
            ids.add(original.study_id)
            keys.add(key)
            assignments.add(study.A_ctx.tobytes())
            queries.add(study.X_manual_q.tobytes())
            _check_draw(study, truth, spec, p, lookup)
    assert len(ids) == len(keys) == len(assignments) == len(queries) == 50


@pytest.mark.parametrize("i", range(10))
def test_stable_replay_query_prefix_and_outcome_independent_rendering(i, laws, monkeypatch):
    stream = r7._stream

    def change_innovations(spec, draw, channel):
        return stream(spec, draw, channel + 10 if channel in (2, 3, 4) else channel)

    law = laws[i]
    for d in range(5):
        st, tr = law.sample_draw(d)
        second, repeat = law.sample_draw(d)
        assert second.input_digest() == st.input_digest()
        np.testing.assert_array_equal(repeat.cate_q, tr.cate_q)
        short, short_truth = law.sampler(d, n_q=1)
        np.testing.assert_array_equal(short.X_manual_q, st.X_manual_q[:1])
        np.testing.assert_array_equal(short_truth.cate_q, tr.cate_q[:1])
        if st.histories_q is not None:
            assert short.histories_q == st.histories_q[:1]
        assert (
            replace(
                short, n_q=st.n_q, X_manual_q=st.X_manual_q, histories_q=st.histories_q
            ).input_digest()
            == st.input_digest()
        )
        if d == 0:
            with monkeypatch.context() as patch:
                patch.setattr(r7, "_stream", change_innovations)
                altered, _ = law.sample_draw(d)
            assert not np.array_equal(altered.A_ctx, st.A_ctx)
            assert not np.array_equal(altered.Y_ctx, st.Y_ctx)
            np.testing.assert_array_equal(st.X_manual_ctx, altered.X_manual_ctx)
            np.testing.assert_array_equal(st.X_manual_q, altered.X_manual_q)
            assert (
                altered.histories_ctx == st.histories_ctx and altered.histories_q == st.histories_q
            )


@pytest.mark.parametrize("i", range(10))
def test_coupled_treatment_reversal(i, populations, laws, monkeypatch):
    p, spec = populations[i], r7._SPECS[i]
    updates = {}
    for field in ("mu", "var", "eif_var", "lower", "upper", "hazard", "dropout"):
        value = getattr(p, field)
        if value is not None:
            updates[field] = value[:, ::-1]
    if p.mixture is not None:
        updates["mixture"] = replace(p.mixture, means=p.mixture.means[:, ::-1])
    flipped = replace(p, e=1 - p.e, **updates)
    stream = r7._stream

    def reflected(s, d, channel):
        rng = stream(s, d, channel)
        if channel == 2:
            # Reflect the entire 53-bit uniform lattice onto itself.
            return SimpleNamespace(random=lambda n: np.nextafter(1.0, 0) - rng.random(n))
        return rng

    for d in range(5):
        st, tr = laws[i].sample_draw(d)
        with monkeypatch.context() as patch:
            patch.setattr(r7, "_stream", reflected)
            swap, rev = r7._sample(d, s=spec, p=flipped)
        swap.validate()
        np.testing.assert_array_equal(swap.A_ctx, 1 - st.A_ctx)
        assert replace(swap, A_ctx=st.A_ctx).input_digest() == st.input_digest()
        np.testing.assert_array_equal(rev.mu1_q, tr.mu0_q)
        np.testing.assert_array_equal(rev.mu0_q, tr.mu1_q)
        np.testing.assert_array_equal(rev.cate_q, -tr.cate_q)
        np.testing.assert_array_equal(rev.prop_q, 1 - tr.prop_q)
        np.testing.assert_array_equal(rev.sigma0_sq_q, tr.sigma1_sq_q)
        np.testing.assert_array_equal(rev.sigma1_sq_q, tr.sigma0_sq_q)
        assert rev.ate_pop == -tr.ate_pop and rev.ate_query == -tr.ate_query
        np.testing.assert_allclose(tr.eif_var_pop, rev.eif_var_pop, equal_nan=True)
        a, b = tr.metadata, rev.metadata
        np.testing.assert_array_equal(b["true_prop_ctx"], 1 - a["true_prop_ctx"])
        np.testing.assert_array_equal(b["true_y0_ctx"], a["true_y1_ctx"])
        np.testing.assert_array_equal(b["true_y1_ctx"], a["true_y0_ctx"])
        np.testing.assert_array_equal(b["true_ite_ctx"], -a["true_ite_ctx"])
        assert b["naive_bias_pop"] == pytest.approx(-a["naive_bias_pop"])
        for side in ("ctx", "q"):
            key = f"unsupported_arm_{side}_mask"
            np.testing.assert_array_equal(b[key], a[key][:, ::-1])
        if spec.partial:
            for key in ("manski_ate_bounds", "manski_query_bounds"):
                np.testing.assert_array_equal(b[key], -np.asarray(a[key])[::-1])
            for key in ("compatible_mu_lower_q", "compatible_mu_upper_q"):
                np.testing.assert_array_equal(b[key], a[key][:, ::-1])
        else:
            assert b["z_robinson_1d_ref"] == pytest.approx(a["z_robinson_1d_ref"])
        if spec.kind == "rmst":
            np.testing.assert_array_equal(a["true_g_obs_ctx"], b["true_g_obs_ctx"])
            for key in ("true_g_horizon_ctx", "true_g_horizon_q"):
                np.testing.assert_array_equal(b[key], a[key][:, ::-1])


def _pieces():
    try:
        counter, meta = resolve_tokenizer_piece_counter()
    except FileNotFoundError:
        pytest.skip("Frozen clinical tokenizer JSON unavailable")
    assert meta["tokenizer_sha256"] == r7._TOKENIZER_SHA
    assert not meta["uses_model_weights"] and not meta["uses_token_ids"]
    return counter


def _shape(text, counter):
    """Include digit-bearing sentences omitted by the frozen wordless feature sets."""
    return (
        tuple((len(w), counter(w) if counter else 0) for w in text.split()),
        re.sub("[a-z]", "a", re.sub("[A-Z]", "A", re.sub("[0-9]", "0", text))),
    )


@pytest.mark.parametrize("tokenizer", [False, True])
def test_all_slot_surfaces_and_clinical_alternatives(tokenizer):
    counter = _pieces() if tokenizer else None
    for family, (first, second, quantitative) in r7.R7_SEALED_LEXICON.items():
        sentences = set(r7._FILLER)
        for domain in (first, second):
            assert len(domain) == 8
            for normal, impaired in domain:
                assert normal != impaired
                assert _shape(normal, counter) == _shape(impaired, counter)
                assert not sentences.intersection([normal, impaired])
                sentences.update((normal, impaired))
        for choices, levels in (
            (quantitative, r7._CHARTS[family].note_levels),
            (r7._PULSE, range(57, 93)),
        ):
            assert len(choices) == 8
            for tpl in choices:
                bank = {tpl.format(v) for v in levels}
                assert len(bank) == len(levels)
                assert not bank.intersection(sentences)
                assert len({_shape(txt, counter) for txt in bank}) == 1
                sentences.update(bank)


@pytest.mark.parametrize("tokenizer", [False, True])
def test_every_text_state_at_identical_rendering(populations, tokenizer):
    counter = _pieces() if tokenizer else None

    def signature(history):
        notes = tuple((n.day, n.note_type, _shape(n.text, counter)) for n in history.notes)
        if tokenizer:
            features = tuple(
                extract_tokenizer_surface_features(history, f, counter)
                for f in TOKENIZER_SURFACE_CONTROL_FAMILIES
            )
        else:
            features = tuple(
                extract_surface_control_features(history, f) for f in CONTENT_FREE_CONTROL_FAMILIES
            )
        return notes, features

    rng = np.random.default_rng(72103)

    def fixed_style(shape):
        return np.broadcast_to(rng.random((1, shape[1])), shape)

    for i in (0, 1, 2, 3, 4, 6):
        rows = populations[i].rows[:256]
        assert len(np.unique(rows[:, 6:], axis=0)) == 16
        assert len(np.unique(rows[:, 4:], axis=0)) == 256
        assert len(np.unique(rows[:, :4], axis=0)) == 1
        for query in (False, True):
            histories = r7._histories(
                rows, r7._SPECS[i], SimpleNamespace(random=fixed_style), query
            )
            assert len({tuple(n.text for n in h.notes) for h in histories}) == 256
            same = signature(histories[0])
            assert all(signature(h) == same for h in histories[1:])


def _negative_control(st, tr, spec, counter):
    """Only content-free features and oracle labels. Neither A nor Y is used as a target."""
    decoded = _decode(st, spec, "ctx")
    labels = {f"finding_{j}": decoded[:, j + 6] for j in range(4)}
    for j in (0, 1):
        labels[f"number_{j}"] = (decoded[:, 4 + j] > np.mean(decoded[:, 4 + j])).astype(int)
    inputs = {
        "prop_ctx": tr.metadata["true_prop_ctx"],
        "cate_ctx": tr.metadata["true_ite_ctx"],
        "has_nonnull_cate": not tr.is_null_cate,
        "alpha": 5.0,
        "n_cv_splits": 5,
        "concept_labels_ctx": labels,
        "has_notes_ctx": np.ones(st.n_ctx),
        "include_note_presence_baseline": False,
    }
    if counter is None:
        features = [
            extract_surface_control_features(h, "combined_all_surface") for h in st.histories_ctx
        ]
        return _evaluate_within_ctx_oof(features, **inputs)
    features = [
        extract_tokenizer_surface_features(h, "word_len_and_subtoken_pieces", counter)
        for h in st.histories_ctx
    ]
    return _evaluate_within_ctx_oof_tokenizer(features, standardize_probes=False, **inputs)


@pytest.mark.parametrize("tokenizer", [False, True])
@pytest.mark.parametrize("i", range(8))
def test_within_context_wordless_probes(laws, i, tokenizer):
    counter = _pieces() if tokenizer else None
    for d in range(5):
        st, tr = laws[i].sample_draw(d)
        report = _negative_control(st, tr, r7._SPECS[i], counter)
        assert report["within_ctx_prop_r2"] <= 0.05, (i, d, report)
        if tr.is_null_cate:
            assert report["within_ctx_cate_r2"] is None
        else:
            assert report["within_ctx_cate_r2"] <= 0.05, (i, d, report)
        aucs = report["within_ctx_concept_auroc"]
        assert len(aucs) == 6
        assert all(0.38 <= a <= 0.62 for a in aucs.values()), (i, d, report)
