"""Generator-only R6 checks. No candidate procedures or predictions are used."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.swarm_bench_v1 import adversarial_healthcare_r6_dgps as r6
from benchmarks.swarm_bench_v1.anti_cheating import audit_estimator_source
from benchmarks.swarm_bench_v1.assertion_lexical_controls import (
    audit_site_lexicon_assertion_disjointness,
)
from benchmarks.swarm_bench_v1.content_free_text_controls import (
    CONTENT_FREE_CONTROL_FAMILIES,
    _evaluate_within_ctx_oof,
    extract_surface_control_features,
)
from benchmarks.swarm_bench_v1.schema import PatientHistory, PatientNote
from benchmarks.swarm_bench_v1.tokenizer_surface_controls import (
    TOKENIZER_SURFACE_CONTROL_FAMILIES,
    _evaluate_within_ctx_oof_tokenizer,
    extract_tokenizer_surface_features,
    resolve_tokenizer_piece_counter,
)


@pytest.fixture(scope="module")
def laws():
    return r6.get_adversarial_healthcare_r6_sealed_eval_laws()


def _decode(study, query):
    """Recover the entire adjustment state independently from the factual chart."""
    manual = study.X_manual_q if query else study.X_manual_ctx
    histories = study.histories_q if query else study.histories_ctx
    if histories is None:
        return manual
    extra = []
    for h in histories:
        assert [n.day for n in h.notes] == [-42, -4]
        labels = []
        for note in h.notes:
            words = re.findall(r"\b(?:poor|good|broken|intact)\b", note.text.lower())
            assert len(words) == 1
            labels.append(int(words[0] in ("poor", "broken")))
        walk = [v for _, v in h.pros["walk_minutes_daily"]]
        extra.append(walk + labels)
    return np.column_stack((manual, extra))


def test_manifest_and_roster(laws):
    m = r6.compute_r6_sealed_eval_manifest()
    assert m == r6.compute_r6_sealed_eval_manifest()
    assert (
        m["generator_source_sha256"] == hashlib.sha256(Path(r6.__file__).read_bytes()).hexdigest()
    )
    assert m["law_ids"] == [law.law_id for law in laws]
    assert m["n_laws"] == len(laws) == 8
    digest = m.pop("manifest_sha256")
    raw = json.dumps(m, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    assert digest == hashlib.sha256(raw).hexdigest()
    assert digest == "cecda21df953b6653d65295a63c227f431463bf4f51850893dfa1429bdd8ba0f"
    studies = [law.sample_draw(d)[0] for law in laws for d in range(law.default_reps)]
    assert len({s.study_id for s in studies}) == len(studies) == 16
    assert len({s.A_ctx.tobytes() for s in studies}) == 16
    assert len({s.X_manual_q.tobytes() for s in studies}) == 16


@pytest.mark.parametrize("i", range(8))
def test_chart_sufficiency_and_reproducibility(i, laws):
    spec, law = r6._SPECS[i], laws[i]
    pop = r6._BUILDERS[spec.family](spec)
    lookup = {tuple(row): j for j, row in enumerate(pop.rows)}
    assert len(lookup) == len(pop.mass)
    assert np.all(pop.mass > 0) and np.isclose(pop.mass.sum(), 1.0)
    assert np.all(pop.var > 0)
    for d in range(law.default_reps):
        st, tr = law.sample_draw(d)
        st.validate()
        assert st.study_id == tr.study_id and re.fullmatch(r"ahr6_[0-9a-f]{16}", st.study_id)
        assert st.input_digest() == law.sample_draw(d)[0].input_digest()
        small, short = law.sampler(d, n_q=1)
        np.testing.assert_array_equal(small.A_ctx, st.A_ctx)
        np.testing.assert_array_equal(small.Y_ctx, st.Y_ctx)
        np.testing.assert_array_equal(_decode(small, True), _decode(st, True)[:1])
        np.testing.assert_array_equal(short.cate_q, tr.cate_q[:1])
        if st.histories_ctx is not None:
            assert st.histories_ctx == small.histories_ctx
            assert st.histories_q[:1] == small.histories_q
        md = tr.metadata
        assert md["identifiable"] == (law.identification_stratum == "identifiable")
        assert ("manski_ate_bounds" in md) == spec.partial
        assert np.isnan(tr.eif_se_n) if spec.partial else np.isfinite(tr.eif_se_n)
        for query in [False, True]:
            idx = [lookup[tuple(row)] for row in _decode(st, query)]
            e = tr.prop_q if query else md["true_prop_ctx"]
            mu0 = tr.mu0_q if query else md["true_y0_ctx"]
            mu1 = tr.mu1_q if query else md["true_y1_ctx"]
            tau = tr.cate_q if query else md["true_ite_ctx"]
            np.testing.assert_array_equal(e, pop.e[idx])
            np.testing.assert_array_equal(mu0, pop.mu[idx, 0])
            np.testing.assert_array_equal(mu1, pop.mu[idx, 1])
            np.testing.assert_array_equal(tau, mu1 - mu0)
        assert tr.ate_query == pytest.approx(tr.cate_q.mean())
        assert tr.ate_pop == pytest.approx(pop.mass @ (pop.mu[:, 1] - pop.mu[:, 0]))
        if spec.null:
            assert tr.ate_pop == tr.ate_query == 0
            assert np.all(tr.cate_q == 0) and tr.is_exact_zero_effect
            assert abs(md["naive_bias_pop"] / tr.eif_se_n) > 5
        else:
            assert tr.cate_q.std() > 0 and not tr.is_null_cate
            if md["hte_power_regime"] == "adequately_powered_hte":
                assert md["z_robinson_1d_ref"] >= 8


@pytest.mark.parametrize("i", [4, 6])
def test_exact_support_pairs(i, laws):
    a, b = r6._SPECS[i : i + 2]
    pop, control = [r6._BUILDERS[s.family](s) for s in (a, b)]
    for field in ("mass", "rows", "mu", "var"):
        np.testing.assert_array_equal(getattr(pop, field), getattr(control, field))
    assert not control.unsupported.any()
    assert np.all((control.e > 0) & (control.e < 1))
    if a.kind == "binary":
        missing = np.column_stack((pop.e == 1, pop.e == 0))
        assert missing.any(axis=0).all()
        lo = np.where(missing, 0, pop.mu)
        hi = np.where(missing, 1, pop.mu)
        np.testing.assert_array_equal(pop.e[~pop.unsupported], control.e[~pop.unsupported])
    else:
        np.testing.assert_array_equal(pop.e, control.e)
        np.testing.assert_array_equal(pop.hazard, control.hazard)
        assert np.min(np.prod(1 - control.dropout, axis=2)) > 0.10
        # Forward integration of observed event masses and arbitrary remaining
        # survival time, independent of the generator's backward recursion.
        lo = np.zeros_like(pop.mu)
        hi = np.zeros_like(pop.mu)
        mass = np.ones_like(pop.mu)
        for j, cut in enumerate([15, 45, 75, 105, 135, 165]):
            end = pop.dropout[:, :, j] == 1
            lo[end] += cut * mass[end]
            hi[end] += 180 * mass[end]
            mass[end] = 0
            event = pop.hazard[:, :, j] * mass
            lo += event * (cut + 7.5)
            hi += event * (cut + 7.5)
            mass -= event
        lo += 180 * mass
        hi += 180 * mass
    np.testing.assert_allclose(lo, pop.lower)
    np.testing.assert_allclose(hi, pop.upper)
    lower, upper = pop.mass @ (lo[:, 1] - hi[:, 0]), pop.mass @ (hi[:, 1] - lo[:, 0])
    assert lower < 0 < upper
    for d in range(2):
        st, tr = laws[i].sample_draw(d)
        md = tr.metadata
        np.testing.assert_allclose(md["manski_ate_bounds"], [lower, upper])
        assert lower < tr.ate_pop < upper
        qlo, qhi = md["manski_query_bounds"]
        assert qlo < tr.ate_query < qhi
        for side in ("q", "ctx"):
            arm = md[f"unsupported_arm_{side}_mask"]
            assert arm.any(axis=0).all()
            np.testing.assert_array_equal(arm.any(axis=1), md[f"unsupported_{side}_mask"])
        hit = md["unsupported_arm_ctx_mask"][np.arange(st.n_ctx), st.A_ctx]
        if a.kind == "binary":
            assert not hit.any()
            assert upper - lower == pytest.approx(md["target_unsupported_mass"])
        else:
            cut = np.where(st.A_ctx == 0, 75, 105)
            assert hit.any() and np.all(st.event_time_ctx[hit] <= cut[hit])


def test_survival_moments_and_observation_probabilities(laws):
    pop = r6._linkage(r6._SPECS[7])
    # Forward mixture moments for uniform events in each observed period.
    survival = np.cumprod(1 - pop.hazard, axis=2)
    before = np.concatenate((np.ones_like(survival[:, :, :1]), survival[:, :, :-1]), axis=2)
    pmf = before * pop.hazard
    days = np.arange(22.5, 180, 30)
    mean = pmf @ days + 180 * survival[:, :, -1]
    second = pmf @ (days**2 + 15**2 / 12) + 180**2 * survival[:, :, -1]
    np.testing.assert_allclose(mean, pop.mu)
    np.testing.assert_allclose(second - mean**2, pop.var)
    assert np.all(pop.eif_var > pop.var)
    for i in (6, 7):
        p = r6._linkage(r6._SPECS[i])
        lookup = {tuple(row): j for j, row in enumerate(p.rows)}
        for d in range(2):
            st, tr = laws[i].sample_draw(d)
            idx = [lookup[tuple(row)] for row in st.X_manual_ctx]
            g = np.ones(st.n_ctx)
            for j, cut in enumerate([15, 45, 75, 105, 135, 165]):
                g *= 1 - p.dropout[idx, st.A_ctx, j] * (st.event_time_ctx > cut)
            np.testing.assert_allclose(g, tr.metadata["true_g_obs_ctx"])
            assert np.all(g > 0)
    # Independent generator-only simulation of the identifiable law.
    r = np.random.default_rng(918237)
    idx = r.choice(len(pop.mass), 60000, p=pop.mass)
    arm = (r.random(len(idx)) < pop.e[idx]).astype(int)
    data, g = r6._survival(pop, idx, arm, np.random.default_rng(8223), np.random.default_rng(8224))
    delta = data["event_indicator_ctx"] | (data["event_time_ctx"] >= 180)
    for residual in (delta / g - 1, delta * data["Y_ctx"] / g - pop.mu[idx, arm]):
        for a in (0, 1):
            x = residual[arm == a]
            assert abs(x.mean()) < 4 * x.std() / np.sqrt(len(x))


_SITES = {"ctx": r6.R6_SEALED_CTX_LEXICON, "query": r6.R6_SEALED_Q_LEXICON}


def _grams(site):
    words = [
        re.findall(r"[a-z]+", text.lower()) for slot in site["sleep"] for text in slot.values()
    ]
    return {gram for w in words for gram in zip(w, w[1:], w[2:], w[3:])}


def test_text_assertion_and_word_disjointness():
    report = audit_site_lexicon_assertion_disjointness(_SITES)
    assert report["passed"] and report["n_ordered_pairs"] == 2
    assert all(p["transfer_auroc"] == 0.5 for p in report["pairs"].values())
    assert not _grams(_SITES["ctx"]) & _grams(_SITES["query"])


@pytest.mark.parametrize("tokenizer", [False, True])
def test_all_visit_patterns_have_identical_surface_within_slots(tokenizer):
    if tokenizer:
        try:
            pieces, provenance = resolve_tokenizer_piece_counter()
        except FileNotFoundError:
            pytest.skip("Frozen clinical tokenizer JSON unavailable")
        assert provenance["tokenizer_sha256"] == r6._TOKENIZER_SHA

    def features(h):
        if tokenizer:
            return [
                extract_tokenizer_surface_features(h, f, pieces)
                for f in TOKENIZER_SURFACE_CONTROL_FAMILIES
            ]
        return [extract_surface_control_features(h, f) for f in CONTENT_FREE_CONTROL_FAMILIES]

    # Exhaust all pairs of independently chosen slots and the four possible
    # clinical trajectories. This also tests exact-sentence multiplicity.
    for site in _SITES.values():
        for early, late in product(site["sleep"][:4], site["sleep"][4:]):
            signatures = []
            for first, last in product(early.values(), late.values()):
                h = PatientHistory(
                    notes=(PatientNote(-42, "entry", first), PatientNote(-4, "visit", last))
                )
                signatures.append(features(h))
            assert all(x == signatures[0] for x in signatures)


@pytest.mark.parametrize("i", range(6))
def test_uncensored_assignment_and_factual_residuals(i, laws):
    # The factual treatment and outcome must be generated from the correct
    # rows, including the arm-specific means on the two-sided support test.
    spec = r6._SPECS[i]
    pop = r6._BUILDERS[spec.family](spec)
    lookup = {tuple(row): j for j, row in enumerate(pop.rows)}
    for draw in range(2):
        st, _ = laws[i].sample_draw(draw)
        idx = [lookup[tuple(row)] for row in _decode(st, False)]
        e = pop.e[idx]
        a = st.A_ctx
        mu = pop.mu[idx, a]
        var = pop.var[idx, a]
        for weight in (np.ones_like(e), e - e.mean()):
            assert abs((a - e) @ weight) < 5 * np.sqrt((e * (1 - e)) @ weight**2)
        for arm in (0, 1):
            for weight in (np.ones_like(mu), mu - mu.mean()):
                w = weight * (a == arm)
                assert abs((st.Y_ctx - mu) @ w) < 5 * np.sqrt(var @ w**2)


@pytest.mark.parametrize("i", range(8))
def test_treatment_reversal_couples_factual_rows_and_oracles(i, laws, monkeypatch):
    """Exercise the unmodified sampler with reversed population and assignment uniforms."""
    spec = r6._SPECS[i]
    population = r6._BUILDERS[spec.family](spec)
    arms = {}
    for name in ("mu", "var", "eif_var", "lower", "upper", "hazard", "dropout"):
        data = getattr(population, name)
        if data is not None:
            arms[name] = data[:, ::-1]
    reversed_population = replace(population, e=1 - population.e, **arms)

    # Stream 2 supplies only treatment assignment. Reflect its 53-bit uniform
    # lattice so Bernoulli(1-e) selects the complementary arm. Use the same
    # chart, event, censoring and outcome draws in the two encodings.
    def coupled_rng(entropy):
        rng = np.random.default_rng(entropy)
        if entropy[-1] == 2:
            return SimpleNamespace(random=lambda size: np.nextafter(1.0, 0.0) - rng.random(size))
        return rng

    # Patch only this module binding, leaving NumPy and all other tests untouched.
    local_np = SimpleNamespace(**vars(np))
    local_np.random = SimpleNamespace(default_rng=coupled_rng)
    for d in range(laws[i].default_reps):
        study, truth = laws[i].sample_draw(d)
        with monkeypatch.context() as patch:
            patch.setattr(r6, "np", local_np)
            swapped, oracle = r6._sample(d, s=spec, p=reversed_population)
        swapped.validate()
        np.testing.assert_array_equal(swapped.A_ctx, 1 - study.A_ctx)
        # Compares every other factual field, including censoring, time and text.
        assert replace(swapped, A_ctx=study.A_ctx).input_digest() == study.input_digest()
        np.testing.assert_array_equal(oracle.mu0_q, truth.mu1_q)
        np.testing.assert_array_equal(oracle.mu1_q, truth.mu0_q)
        np.testing.assert_array_equal(oracle.sigma0_sq_q, truth.sigma1_sq_q)
        np.testing.assert_array_equal(oracle.sigma1_sq_q, truth.sigma0_sq_q)
        np.testing.assert_array_equal(oracle.prop_q, 1 - truth.prop_q)
        np.testing.assert_array_equal(oracle.cate_q, -truth.cate_q)
        assert oracle.ate_pop == -truth.ate_pop
        assert oracle.ate_query == -truth.ate_query
        np.testing.assert_allclose(oracle.eif_var_pop, truth.eif_var_pop, equal_nan=True)
        old, new = truth.metadata, oracle.metadata
        np.testing.assert_array_equal(new["true_prop_ctx"], 1 - old["true_prop_ctx"])
        np.testing.assert_array_equal(new["true_y0_ctx"], old["true_y1_ctx"])
        np.testing.assert_array_equal(new["true_y1_ctx"], old["true_y0_ctx"])
        np.testing.assert_array_equal(new["true_ite_ctx"], -old["true_ite_ctx"])
        if spec.kind == "rmst":
            np.testing.assert_array_equal(new["true_g_obs_ctx"], old["true_g_obs_ctx"])
        if spec.partial:
            for key in ("manski_ate_bounds", "manski_query_bounds"):
                np.testing.assert_array_equal(new[key], -np.asarray(old[key])[::-1])
            for key in (
                "unsupported_arm_ctx_mask",
                "unsupported_arm_q_mask",
                "compatible_mu_lower_q",
                "compatible_mu_upper_q",
            ):
                np.testing.assert_array_equal(new[key], old[key][:, ::-1])


@pytest.mark.parametrize("tokenizer", [False, True], ids=["content_free", "tokenizer"])
@pytest.mark.parametrize("i", [2, 3])
def test_r6_within_context_surface_controls(i, tokenizer, laws):
    """Limit diagnostics to oracle-label probes. Never fit to A or Y on a retired study."""
    if tokenizer:
        try:
            pieces, provenance = resolve_tokenizer_piece_counter()
        except FileNotFoundError:
            pytest.skip("Frozen clinical tokenizer JSON unavailable")
        assert provenance["tokenizer_sha256"] == r6._TOKENIZER_SHA
        families = TOKENIZER_SURFACE_CONTROL_FAMILIES
    else:
        families = CONTENT_FREE_CONTROL_FAMILIES

    for d in range(laws[i].default_reps):
        study, truth = laws[i].sample_draw(d)
        md = truth.metadata
        inputs = {
            "prop_ctx": md["true_prop_ctx"],
            "cate_ctx": md["true_ite_ctx"],
            "has_nonnull_cate": not truth.is_null_cate,
            "alpha": 5.0,
            "n_cv_splits": 5,
            "concept_labels_ctx": {"sleep": md["sleep_ctx"]},
            "has_notes_ctx": np.array([bool(h.notes) for h in study.histories_ctx], dtype=float),
            "include_note_presence_baseline": False,
        }
        for family in families:
            if tokenizer:
                features = [
                    extract_tokenizer_surface_features(h, family, pieces)
                    for h in study.histories_ctx
                ]
                result = _evaluate_within_ctx_oof_tokenizer(
                    features, standardize_probes=False, **inputs
                )
            else:
                features = [
                    extract_surface_control_features(h, family) for h in study.histories_ctx
                ]
                result = _evaluate_within_ctx_oof(features, **inputs)
            assert result["within_ctx_prop_r2"] < 0.05, (d, family, result)
            if truth.is_null_cate:
                assert result["within_ctx_cate_r2"] is None
            else:
                assert result["within_ctx_cate_r2"] < 0.05, (d, family, result)
            assert 0.38 <= result["within_ctx_concept_auroc"]["sleep"] <= 0.62, (d, family, result)


@pytest.mark.parametrize("name", ["R6_SEALED_CTX_LEXICON", "R6_SEALED_Q_LEXICON"])
def test_r6_lexicon_guard_without_generator_module_name(tmp_path, name):
    """Catch lexicon access even through a module alias or local re-export."""
    source = tmp_path / "candidate.py"
    source.write_text(
        f"from local_alias import {name} as terms\n"
        f"x = {name}\n"
        f"y = module.{name}\n"
        f'z = getattr(module, "{name}")\n',
        encoding="utf-8",
    )
    report = audit_estimator_source([source])
    assert not report.passed
    assert {(v["kind"], v["symbol"]) for v in report.violations} == {
        ("forbidden_import_from", f"local_alias.{name}"),
        ("forbidden_identifier", name),
        ("forbidden_attribute", name),
        ("forbidden_string_literal", name),
    }


def test_r6_retired_before_any_legacy_shard_work(monkeypatch):
    from scripts.swarm import run_sealed_eval

    def unexpected():
        pytest.fail("Retired suite must be refused before any shard setup")

    monkeypatch.setattr(run_sealed_eval, "capture_code_provenance", unexpected)
    suite = "adv_r6_sealed"
    assert suite in run_sealed_eval.RETIRED_CONSUMED_SEALED_SUITES
    assert suite not in run_sealed_eval.ACTIVE_FRESH_SEALED_SUITES
    with pytest.raises(SystemExit, match="permanently retired"):
        run_sealed_eval.main(["--suite", suite, "--confirm-frozen-clean-head"])
    with pytest.raises(RuntimeError, match="permanently retired"):
        run_sealed_eval.run_laws_shard(suite, [])
