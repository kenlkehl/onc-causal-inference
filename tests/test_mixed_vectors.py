import numpy as np
import pandas as pd
import pytest

from oci.estimator_lab.study import ENDPOINTS
from oci.representation_lab import residual_block as rb
from scripts.estimator_lab import mixed_vectors as gen
from scripts.estimator_lab.mixed_vector_check import alignment


@pytest.mark.parametrize("i", [0, 5, 10])
def test_new_patients_share_risk_and_assignment_draws(i):
    people = gen.patients(i, n=800, d=52, q=80)
    assert people.observed.shape == (880, 52)
    for law in gen.LAWS:
        case = gen.surface(people, law)
        assert case.p.min() > 0.04 and case.p.max() < 0.96
        assert np.mean(case.randomized != case.selected) > 0.01
        for ot in ENDPOINTS:
            first, second = [
                gen.observe(people, case, law, ot, k, 800) for k in gen.POLICIES
            ]
            tiny = gen.observe(people, case, law, ot, gen.POLICIES[0], 400)
            np.testing.assert_array_equal(first.study.y[:400], tiny.study.y)
            np.testing.assert_array_equal(first.study.a[:400], tiny.study.a)
            np.testing.assert_array_equal(first.study.query, tiny.study.query)
            np.testing.assert_array_equal(first.target, second.target)
            np.testing.assert_array_equal(tiny.target, second.target)
            same = first.study.a == second.study.a
            np.testing.assert_array_equal(first.study.y[same], second.study.y[same])
            if ot == "rmst":
                np.testing.assert_array_equal(
                    first.study.event[same], second.study.event[same]
                )
                assert first.target.max() < first.study.horizon
            if law in ("empty", "selected_cross", "confounded"):
                assert first.labels["effect_sd"] < 1.0e-10
            else:
                assert first.labels["effect_sd"] > 0.001


def test_paired_allocation_alignment():
    df = pd.DataFrame(
        [
            {
                "block": i,
                "n": 5000,
                "law": "zero",
                "ot": "binary",
                "method": "arm",
                "policy": policy,
                "effect_mean": 0.0,
                "effect_sd": 0.0,
                "bias_expected": 0.1 * sig,
                "dvar": 0.0,
                "cvar": 0.05,
                "tvar": 0.05,
                "dbias": 0.03 * sig if policy == "selected" else 0.0,
            }
            for i, sig in enumerate([1.0, -1.0, 1.0, -1.0])
            for policy in gen.POLICIES
        ]
    )
    table = alignment(df)
    np.testing.assert_allclose(table.slope, 0.3)
    np.testing.assert_allclose(table.allocation, 10.0)
    np.testing.assert_allclose(table.observed, 3.0)
    with pytest.raises(ValueError, match="unmatched"):
        alignment(df.iloc[1:])


def test_old_approach_reproduced_and_outcomes_are_hidden(monkeypatch):
    people = gen.patients(5, n=900, d=68, q=62)
    case = gen.surface(people, "cross")
    ex = gen.observe(people, case, "cross", "binary", "selected", people.n)
    s = ex.study

    def base(study, _model):
        m = np.array([study.y[study.a == j].mean() for j in (0, 1)])
        return np.tile(m, (len(study.query) + 1, 1)), np.linspace(
            0, study.n - 1, min(512, study.n), dtype=int
        )

    monkeypatch.setattr(rb.axes, "anchor_bank", base)
    context = rb.Context.fit(s.x, s.query)
    tail = context.fit_arms(s.a)
    first, diag = context.estimate(s, None, tail=tail)
    assert tuple(first) == rb.METHODS and np.isfinite(list(diag.values())).all()
    assert all(
        v.shape == ex.target.shape and v.min() >= 0.0 and v.max() <= 1.0
        for v in first.values()
    )
    compact = rb.replace(
        s, x=context.pc[: s.n], query=context.pc[s.n :], embedded=context.pc.shape[1]
    )
    expected, _ = rb.axes.compare(
        compact, context.design, context.exposed, context.residual, base(s, None)
    )
    for method in ("reference", "integrated", "combined"):
        np.testing.assert_allclose(first[method], expected[method])
    ex.target[:] = np.nan
    ex.labels.clear()
    short = rb.replace(s, query=s.query[:2])
    repeat, _ = rb.predict(short, None)
    for name, v in first.items():
        np.testing.assert_allclose(v[:2], repeat[name], atol=2.0e-8)
    with pytest.raises(ValueError, match="identical patients"):
        context.estimate(short, None)
    with pytest.raises(ValueError, match="another study"):
        context.estimate(rb.replace(s, a=1.0 - s.a), None, tail=tail)


def test_large_randomized_population_checks_absolute_rmst_targets():
    p = gen.patients(2, n=14000, d=40, q=20)
    z = gen.surface(p, "main")
    # Overwrite the conditional values to validate the late survival integral
    # independently of the covariate model.
    z.outcomes[:] = (0.9, 0.23)
    ex = gen.observe(p, z, "main", "rmst", "randomized", p.n)
    from oci.estimator_lab.pseudo import working_response

    inferred, support = working_response(ex.study)
    assert all(support)
    avg = [inferred[ex.study.a == j].mean() for j in (0, 1)]
    np.testing.assert_allclose(avg, ex.target.mean(0) / ex.unit, atol=0.02)
