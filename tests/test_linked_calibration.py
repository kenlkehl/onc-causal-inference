from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from oci.representation_lab import linked_calibration as model
from scripts.estimator_lab import linked_conditions as sim
from scripts.estimator_lab import linked_studies as study
from scripts.estimator_lab.product_population import World


def cohort(seed=0, n=512):
    r = np.random.default_rng(seed)
    w = r.choice([-1.0, 1.0], (n, 7))
    x = np.clip(w * 0.71 + r.normal(size=w.shape) * 0.2, -1.0, 1.0)
    q = x[:17].copy()
    a = (r.random(n) < 0.5 + 0.22 * w[:, 0] * w[:, 1] * w[:, 4]).astype(float)
    y = (r.random(n) < 0.38 + 0.19 * w[:, 0] * w[:, 1] * w[:, 4] + 0.16 * a).astype(
        float
    )
    return x, a, y, q, w, model.folds(n, 9)


def population():
    r = np.random.default_rng(17)
    grade = r.random((540, 12, 3))
    grade[::80] = np.nan
    return World(grade, r.random((540, 12, 4)), r.permutation(36), 512)


def test_observation_directions_and_all_products():
    _, a, y, _, w, _ = cohort(n=4096)
    d = model.signs(a, y)
    np.testing.assert_allclose(d @ d.T / len(w), np.eye(3), atol=1e-10)
    expected = []
    for order in (1, 2, 3):
        terms = list(combinations(range(w.shape[1]), order))
        v = model.design(w, terms)
        v -= v.mean(0)
        s = ((d @ v) ** 2).sum(0) / ((v**2).sum(0) + 0.01 * len(v))
        expected.extend(
            terms[j] for j in np.argsort(-s)[:12] if s[j] >= model.cutoff(len(terms))
        )
    assert (0, 1, 4) in expected
    assert set(model.choose(w, a, y, "cpu")) == set(expected)


def test_single_observed_outcome_and_limits():
    a = np.array([0, 1, 1, 0], float)
    y = np.array([1, 0, 1, 0], float)
    e = np.array([0.1, 0.6, 0.3, 0.5])
    m = np.array([[0.8, 0.2], [0.23, 0.45], [0.3, 0.9], [0.5, 0.5]])
    d = model.augment(a, y, e, m)
    np.testing.assert_allclose(
        d,
        [
            [0.8 + 0.2 / 0.9, 0.2],
            [0.23, 0.45 - 0.45 / 0.6],
            [0.3, 0.9 + 0.1 / 0.3],
            [0.5 - 1, 0.5],
        ],
    )
    with pytest.raises(ValueError):
        model.augment(a, y, e * 0, m)
    with pytest.raises(ValueError):
        model.signs(a * 0, y)
    np.testing.assert_allclose(model.signs(a, y * 0)[1:], 0.0)


def test_correction_identity_by_exact_enumeration():
    r = np.random.default_rng(7)
    d, g = r.normal(size=(2, 6, 2))
    values = []
    for choice in combinations(range(len(d)), 3):
        rows = np.array(choice)
        values.append(model.correction(g, d[rows], rows))
    np.testing.assert_allclose(np.mean(values, 0), d.mean(0), atol=1e-12)
    np.testing.assert_allclose(model.correction(g, d, np.arange(6)), d.mean(0))
    np.testing.assert_allclose(model.correction(g, g[:2], np.arange(2)), g.mean(0))
    with pytest.raises(ValueError):
        model.correction(g, d[:2], np.array([1, 1]))


def test_linkage_is_nested_and_does_not_supply_unlinked_information():
    x, a, y, q, w, blocks = cohort()
    small = model.draw(w, blocks, 8)
    large = model.draw(w, blocks, 4)
    assert set(small.indices) < set(large.indices)
    assert len(np.unique(large.indices)) == len(w) // 4
    saved = model.fit(x, a, y, q, blocks, sample=small)
    new = w.copy()
    new[~np.isin(np.arange(len(w)), small.indices)] = 0.0
    again = model.fit(x, a, y, q, blocks, sample=model.draw(new, blocks, 8))
    np.testing.assert_allclose(saved.scores, again.scores)
    np.testing.assert_allclose(saved.queries, again.queries)
    with pytest.raises(ValueError):
        model.fit(
            x,
            a,
            y,
            q,
            blocks,
            sample=replace(small, indices=np.zeros_like(small.indices)),
        )
    with pytest.raises(ValueError):
        model.fit(
            x,
            a,
            y,
            q,
            blocks,
            sample=replace(small, indices=blocks[0, : len(small.indices)]),
        )
    with pytest.raises(ValueError):
        model.fit(x, a, y, q[:, :-1], blocks)


@pytest.mark.parametrize("use_panel", [False, True])
def test_predictions_are_out_of_fold_and_independent_of_other_queries(use_panel):
    x, a, y, q, w, blocks = cohort(n=1024)
    panel = model.draw(w, blocks, 4) if use_panel else None
    saved = model.fit(x, a, y, q, blocks, sample=panel)
    altered = y.copy()
    altered[blocks[1]] = 1 - altered[blocks[1]]
    rerun = model.fit(x, a, altered, q, blocks, sample=panel)
    np.testing.assert_allclose(saved.held[blocks[1]], rerun.held[blocks[1]])
    np.testing.assert_allclose(saved.queries[1], rerun.queries[1])
    solo = model.fit(x, a, y, q[3:4], blocks, sample=panel)
    np.testing.assert_allclose(solo.queries[:, 0], saved.queries[:, 3])
    np.testing.assert_allclose(solo.scores, saved.scores)


def test_clipped_shift_applicable_to_an_individual():
    held = np.array([[0, 0.2], [0.2, 0.3], [0.8, 0.95], [0.94, 0.999]])
    item = model.Predictions(held, held[None], held, (1,))
    for target in (np.array([0.98, 0.012]), np.array([0, 1]), np.array([0.44, 0.61])):
        got = model.center(item, target)
        np.testing.assert_allclose(got.predictions.mean(0), target, atol=1.0e-9)
        assert ((got.predictions >= 0) & (got.predictions <= 1)).all()
        smaller = replace(item, queries=held[None, :1])
        np.testing.assert_allclose(
            model.center(smaller, target).predictions, got.predictions[:1]
        )


def test_assignment_conditions_are_matched():
    pop = population()
    for i in range(20):
        for law in sim.BASE + sim.OTHER:
            real = sim.draw(pop, i, law, "observed")
            ref = sim.draw(pop, i, law, "random")
            assert np.all((real.prob >= 0.07999) & (real.prob <= 0.92001))
            assert np.isclose(real.prob.mean(), ref.prob.mean())
            assert np.ptp(ref.prob) == 0.0
            assert ((real.risks > 0) & (real.risks < 1)).all()
            np.testing.assert_array_equal(real.risks, ref.risks)
            same = real.a == ref.a
            np.testing.assert_array_equal(real.y[same], ref.y[same])
            tau = np.diff(real.risks, axis=1)
            if real.effect == "zero":
                np.testing.assert_array_equal(tau, 0.0)
            elif real.effect == "constant":
                assert tau.std() < 1e-12 and abs(tau.mean()) > 0.014
            else:
                assert tau.std() > 0.02


def test_scorer_only_receives_oracles_after_prediction(monkeypatch):
    x, a, y, q, w, b = cohort()

    def forecasts():
        return study.estimate(
            x, a, y, q, b, ((k, model.draw(w, b, k)) for k in study.DENOM), "cpu"
        )

    first = list(forecasts())
    for _, _, _, _, out in first:
        assert set(out) == set(study.METHODS)
        np.testing.assert_allclose(out["augmented"].target, out["transfer"].target)
        np.testing.assert_allclose(out["measured"].target, out["subset"].target)
    trial = sim.Draw(np.full(len(x), 0.5), np.zeros((len(x) + len(q), 2)), a, y, "zero")
    alternative = replace(trial, risks=trial.risks + 0.4)
    saved = study.collect(trial, first)
    changed = study.collect(alternative, first)
    assert changed["levels"]["4"]["scores"] != saved["levels"]["4"]["scores"]
    np.testing.assert_allclose(
        first[-1][-1]["augmented"].target, first[-1][-1]["measured"].target
    )
    for one, two in zip(first, forecasts(), strict=True):
        for method in one[-1]:
            np.testing.assert_array_equal(
                one[-1][method].predictions, two[-1][method].predictions
            )
    monkeypatch.setattr(study, "N", len(x))
    r = {"setup": ["abc", 0, "pair"], "panels": {"observed": saved, "random": saved}}
    study.validate(r, "abc", 0, "pair")
    r["panels"]["random"] = changed
    with pytest.raises(ValueError):
        study.validate(r, "abc", 0, "pair")


def test_aggregate_treatment_analysis(tmp_path, monkeypatch):
    from argparse import Namespace

    import pandas as pd

    from scripts.estimator_lab import linked_report as report

    x, _, _, _, w, _ = cohort()
    pop = population()
    q = x[: len(pop.grade) - len(x)]
    views = tmp_path / "inputs"
    views.mkdir()
    np.savez(views / "record.npz", values=w)
    monkeypatch.setattr(study, "N", len(x))
    monkeypatch.setattr(study, "DRAWS", 1)
    monkeypatch.setattr(study.product_population, "load", lambda _: pop)
    monkeypatch.setattr(study.product_trials, "load", lambda *_: (x, q))
    monkeypatch.setattr(
        study.product_records, "verify", lambda _: {"source": "synthetic"}
    )
    args = Namespace(
        out=tmp_path / "study", views=tmp_path, device="cpu", indices=[0], frozen=None
    )
    args.frozen = study.freeze(args)
    study.run(args)
    report.report(args)
    paired = pd.read_csv(args.out / "summary/paired.csv")
    assert len(paired) == 2 * 2 * 3 * 5 * 6
    np.testing.assert_allclose(paired.lower, paired.difference)
    total = pd.read_csv(args.out / "summary/overall.csv")
    assert len(total) == 2 * 2 * 3 * 7
    assert np.isfinite(total[["cate", "avg", "cal", "arm", "ate_context"]]).all().all()
    base = total[total.policy == "random"]
    assert base.slope_selection.isna().all()
    assert (base.unadjusted_shift < 1e-6).all()
    args.frozen = "incorrect"
    with pytest.raises(ValueError):
        study.freeze(args)
