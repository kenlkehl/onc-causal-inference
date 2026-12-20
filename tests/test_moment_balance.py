from itertools import combinations

import numpy as np
import pytest
import torch

from oci.representation_lab import moment_balance as ob


def data(n=39):
    r = np.random.default_rng(190)
    x = r.normal(size=(n, 8))
    a = r.integers(0, 2, size=(n, 4)).astype(float)
    a[:, 1] = a[:, 3]
    y = r.normal(size=a.shape)
    return x, a, y


def diagnostic(basis):
    """Project all full matrices using linear constraints on the edges."""
    h, l = basis
    n = len(h)
    H = h @ h.T / h.shape[1]
    L = l @ l.T / l.shape[1]
    kernels = np.stack(
        [np.prod([H if u == "H" else L for u in name], axis=0) for name in ob.NAMES]
    )
    ctr = np.eye(n) - np.ones((n, n)) / n
    trace = np.trace(kernels @ ctr, axis1=1, axis2=2)
    kernels *= ((n - 1) / trace)[:, None, None]
    rows, cols = np.triu_indices(n, 1)
    design = np.eye(n)[rows] + np.eye(n)[cols]
    values = kernels[:, rows, cols].T
    result = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    B = np.zeros_like(kernels)
    B[:, rows, cols] = result.T
    return kernels, B + B.transpose(0, 2, 1), trace


def test_bilinear_forms_by_hand():
    x, a, y = data()
    basis = ob.directions(x, head=3)
    K, B, tr = diagnostic(basis)
    terms = ob.project(basis, a, y, block=7)
    np.testing.assert_allclose(terms.trace, tr, atol=2.0e-10)
    np.testing.assert_allclose(B.sum(1), 0.0, atol=2.0e-12)
    np.testing.assert_allclose(B.diagonal(axis1=1, axis2=2), 0.0)
    spec = B.reshape(len(B), -1)
    gram = spec @ spec.T
    np.testing.assert_allclose(terms.gram, gram, atol=2.0e-10)
    np.testing.assert_allclose(spec @ K.reshape(len(B), -1).T, gram, atol=2.0e-10)
    np.testing.assert_allclose(terms.aa, (a * (B @ a)).sum(1), atol=2.0e-10)
    np.testing.assert_allclose(terms.ay, (a * (B @ y)).sum(1), atol=2.0e-10)


def test_covariance_null_space_and_penalized_residual():
    x, a, y = data(61)
    n = len(a)
    basis = ob.directions(x, head=3)
    K, B, _ = diagnostic(basis)
    t = ob.project(basis, a, y, block=11)
    coef = ob.coefficients(t, 3, scale=1.0e6)
    shape = np.eye(n) - np.ones((n, n)) / n
    H = shape - np.einsum("k,kij->ij", coef, B)
    np.testing.assert_allclose(H.sum(0), 0.0, atol=1.0e-10)
    np.testing.assert_allclose(H.diagonal(), 1.0 - 1.0 / n, atol=1.0e-10)
    np.testing.assert_allclose(np.einsum("ij,kij->k", H, K), 0.0, atol=1.0e-8)
    # Conditional expectation of the moment at the common slope, even
    # with a different residual assignment variance for each patient.
    var = np.diag(np.linspace(0.05, 0.24, n))
    strength = np.linspace(0.1, 0.3, len(K))
    cov = np.einsum("k,kij->ij", strength, K)
    aa = cov + var
    true_effect = -0.243
    ay = 0.67 * cov + true_effect * aa
    assert np.isclose(np.sum(H * ay) / np.sum(H * aa), true_effect)
    for order in (1, 2, 3):
        b = ob.coefficients(t, order, scale=0.07)
        v = t.gram @ b + b / 0.07**2
        take = [len(j) <= order for j in ob.NAMES]
        np.testing.assert_allclose(v[take], n - 1, atol=1.0e-9)


def test_permutation_scale_by_exact_enumeration():
    x, a, y = data(11)
    basis = ob.directions(x, head=2)
    _, B, _ = diagnostic(basis)
    terms = ob.project(basis, a, y, block=3)
    m = 4
    f = ob.coefficients(terms, 2) - ob.coefficients(terms, 1)
    q = np.einsum("k,kij->ij", f, B)
    values = np.array([q[np.ix_(i, i)].sum() for i in combinations(range(len(x)), m)])
    assert abs(np.mean(values)) < 1.0e-10
    np.testing.assert_allclose(
        ob.reference_sd(terms.gram, f, len(x), m), values.std(), atol=1.0e-10
    )


def test_invariance_and_distinct_observations():
    x, a, y = data(94)
    q = np.linalg.qr(np.random.default_rng(7).normal(size=(8, 8)))[0]
    before = ob.estimate(x, a, y, block=14)
    after = ob.estimate(x @ q, 1.0 - a, 2.3 * y - 0.7, block=40)
    k = 2
    solo = ob.estimate(x, a[:, [k]], y[:, [k]], block=26)
    np.testing.assert_allclose(before.test, after.test, atol=1.0e-9)
    for name in ob.METHODS:
        np.testing.assert_allclose(
            after.slope[name], -2.3 * before.slope[name], atol=1.0e-10
        )
        np.testing.assert_allclose(
            after.arms[name], 2.3 * before.arms[name][:, ::-1] - 0.7, atol=1.0e-10
        )
        np.testing.assert_allclose(
            solo.arms[name][0], before.arms[name][k], atol=1.0e-10
        )
    for j, t, yj in zip(before.arms["unadjusted"], a.T, y.T, strict=True):
        np.testing.assert_allclose(j, [yj[t == 0].mean(), yj[t == 1].mean()])


def test_constants_missing_values_and_edge_cases():
    x, a, y = data()
    x[::4, 0] = np.nan
    x[:, 1] = np.nan
    shift = np.array([0.1, -0.3, 0.6, 2.0])
    fit = ob.estimate(x, a, 2.0 + a * shift, standardize=True)
    for name in ob.METHODS:
        np.testing.assert_allclose(fit.slope[name], shift, atol=1.0e-9)
    with pytest.raises(ValueError):
        ob.estimate(x, a * 0, y)
    with pytest.raises(ValueError):
        ob.estimate(x, a, y[:, :2])
    with pytest.raises(ValueError):
        ob.estimate(x, a, y, block=0)
    with pytest.raises(ValueError):
        ob.directions(x[:, :1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="local GPU optional")
def test_device_moments():
    x, a, y = data(120)
    cpu = ob.estimate(x, a, y, block=25)
    gpu = ob.estimate(x, a, y, block=31, device="cuda")
    np.testing.assert_allclose(gpu.test, cpu.test, atol=1.0e-9)
    for name in ob.METHODS:
        np.testing.assert_allclose(gpu.arms[name], cpu.arms[name], atol=1.0e-9)


def test_study_interface_has_no_access_to_latent_answers():
    from dataclasses import replace

    from scripts.estimator_lab import interaction_moments as run

    population = run.vector.patients(0, n=192, p=55, q=12)
    cases = run.simulated(0, population, 160)
    before = run.observed(
        [c.example.study for c in cases], standardize=False, device="cpu"
    )
    saved = run.evaluate(cases, "vectors", "cpu")
    for i, case in enumerate(cases):
        outcomes = case.example.study
        if before[i] is None:
            assert outcomes.outcome == "rmst" and saved[i]["errors"] == {}
            continue
        expected = []
        for arm in (0, 1):
            use = outcomes.a == arm
            if outcomes.outcome == "rmst":
                values, _ = run.pseudo.working_response(outcomes)
                expected.append(outcomes.unit * values[use].mean())
            else:
                expected.append(outcomes.y[use].mean())
        np.testing.assert_allclose(before[i][0]["unadjusted"], expected, atol=1.0e-8)

    different = [
        replace(c, example=replace(c.example, target=c.example.target + 0.25))
        for c in cases
    ]
    changed = run.evaluate(different, "vectors", "cpu")
    assert saved[0]["errors"] != changed[0]["errors"]
    for one, two, case in zip(saved, changed, cases, strict=True):
        for k, v in one["errors"].items():
            np.testing.assert_allclose(
                np.array(v) - two["errors"][k], 0.25 / case.example.unit, atol=1.0e-10
            )


def test_report_uses_signed_errors(monkeypatch):
    import pandas as pd

    from scripts.estimator_lab import interaction_report as score

    errors = {"guarded": [-1.0, 1.0], "pair": [0.0, 2.0], "triple": [-2.0, 0.0]}
    monkeypatch.setattr(score, "earlier", lambda *args: [(1.0, -1.0, "reference", 1.0)])
    arm, gap = score.extend(None, None, None, {"errors": errors}, True)
    for j in errors:
        assert arm["half_" + j][0] == arm["half_" + j][1]
    assert gap == 1
    frame = pd.DataFrame(
        [
            {
                "panel": "notes",
                "n": 20,
                "ot": "binary",
                "policy": "test",
                "method": "linear",
                "gap": g,
                "control": 0.0,
                "treated": e,
                "change": e,
            }
            for g, e in [(0.2, 0.1), (-0.2, -0.1)]
        ]
    )
    r = score.summary(frame, []).iloc[0]
    assert r.avg == 10 and r.arm0 == 0 and r.arm1 == 10
    assert r.slope == pytest.approx(0.5) and r.bias == 0.0
    with pytest.raises(ValueError, match="signed"):
        score.check_baseline(
            {"dbias": -0.1, "dave": 0.01}, (-1.0, 1.0), "baseline", 0.0
        )
