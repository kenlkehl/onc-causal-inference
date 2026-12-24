"""Independent synthetic tests for the optional nonlinear phrase refit."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit

from oci.swarm_pipeline import phrase_adjustment as pa
from oci.swarm_pipeline.phrase_balance import assignment_curvature, bounded_products
from oci.swarm_pipeline.schema import PatientHistory, PatientNote
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35


def _fixture(
    seed: int, *, binary: bool, n: int = 720
) -> tuple[pa.PhraseInputs, pa.PhraseInputs, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    count = n + 128
    x = rng.normal(size=(count, 5))
    state = rng.choice([-1, 0, 1], count, p=[0.45, 0.10, 0.45])
    histories = [
        PatientHistory(
            notes=(PatientNote(-1.0, "record", "east" if s > 0 else "west"),)
        )
        if s
        else PatientHistory()
        for s in state
    ]
    x[:, 3] = rng.integers(0, 5, count)
    x[::11, 4] = np.nan
    product = state * np.arctan(5 * x[:, 0])
    p = 0.8 * expit(2 * product - 0.5 * x[:, 1]) + 0.1
    a = rng.binomial(1, p[:n]).astype(float)
    m = 1.4 * product + 0.45 * x[:, 1]
    tau = 0.4 + 0.15 * x[:, 2]
    m0, m1 = (expit(m), expit(m + tau)) if binary else (m, m + tau)
    factual = np.where(a > 0, m1[:n], m0[:n])
    y = (rng.binomial(1, factual) if binary else rng.normal(factual, 0.45)).astype(
        float
    )
    data = pa.prepare_phrase_inputs(histories, x)
    return (
        data.take(np.arange(n)),
        data.take(np.arange(n, count)),
        a,
        y,
        np.column_stack((p[n:], m0[n:], m1[n:])),
    )


def _columns(result: pa.PhrasePredictions) -> np.ndarray:
    return np.column_stack((result.propensity, result.mu0, result.mu1))


def test_orthogonal_curve_and_bounded_pair_use_training_rows_only() -> None:
    rng = np.random.default_rng(93)
    n = 80
    x = rng.normal(size=(n + 50, 4))
    x[:, 2:] = np.where(x[:, 2:] < 0.0, -1.0, 1.0)
    pairs = np.array([[0, 1], [2, 3], [0, 4], [-1, 5]])
    z = bounded_products(x, pairs, n)
    # The second product is unchanged up to a scalar. The last two include
    # lexical terms and are excluded from the compact-pair correction.
    assert z.shape == (len(x), 1)
    curve = assignment_curvature(x[:, 0], n)
    assert curve.shape == (len(x), 2)
    np.testing.assert_allclose(curve[:n].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(x[:n, 0] @ curve[:n], 0.0, atol=1e-11)
    assert assignment_curvature(np.ones(n + 1), n).shape == (n + 1, 0)
    for rows in (np.r_[:n, n + 4], np.r_[:n, n + 23, n + 4, n + 23]):
        np.testing.assert_array_equal(bounded_products(x[rows], pairs, n), z[rows])
        np.testing.assert_array_equal(assignment_curvature(x[rows, 0], n), curve[rows])


@pytest.mark.parametrize("binary", [False, True])
def test_nonlinear_refit_is_optional_symmetric_and_inductive(binary: bool) -> None:
    train, query, a, y, _ = _fixture(75, binary=binary)
    assert not UnifiedCausalPipelineV35().use_phrase_balance

    def fit(tr=train, ev=query, treatment=a, target=y, **kwargs):
        return pa.fit_phrase_candidates(
            tr, ev, treatment, target, binary=binary, **kwargs
        )

    plain = _columns(fit())
    np.testing.assert_array_equal(plain, _columns(fit(balance=False)))
    pred = _columns(fit(balance=True))
    assert np.linalg.norm(plain[:, 0] - pred[:, 0]) > 0.1
    assert np.linalg.norm(plain[:, 1:] - pred[:, 1:]) > 0.1
    swapped = _columns(fit(treatment=1 - a, balance=True))
    np.testing.assert_allclose(pred[:, 0], 1 - swapped[:, 0], atol=1e-14)
    np.testing.assert_array_equal(pred[:, 1:], swapped[:, [2, 1]])
    # No Y contact in assignment, including the RMST call with y=None.
    for changed in (None, y[::-1], np.zeros_like(y)):
        updated = fit(target=changed, balance=True)
        np.testing.assert_array_equal(pred[:, 0], updated.propensity)
        if changed is None:
            assert updated.mu0 is None and updated.mu1 is None
    if not binary:
        changed = _columns(fit(target=3.5 - 2.0 * y, balance=True))
        np.testing.assert_allclose(changed[:, 1:], 3.5 - 2.0 * pred[:, 1:], atol=1e-10)

    def recode(data):
        x = data.manual.copy()
        x[:, 3] = np.array([8, 0, -11, 100, 23])[x[:, 3].astype(int)]
        return replace(data, manual=x)

    recoded = _columns(fit(recode(train), recode(query), balance=True))
    np.testing.assert_array_equal(pred, recoded)
    for rows in (np.array([19]), np.arange(127, -1, -1), np.tile(np.arange(10), 30)):
        batched = _columns(fit(ev=query.take(rows), balance=True))
        np.testing.assert_array_equal(pred[rows], batched)
    # The unrelated queries include a new vocabulary, an unseen nominal level
    # and measurements well outside the training range.
    odd = pa.prepare_phrase_inputs(
        [PatientHistory(notes=(PatientNote(-1.0, "entry", "unseen words"),))] * 30,
        np.full((30, 5), 1e4),
    )
    longer = _columns(fit(ev=query.append(odd), balance=True))
    np.testing.assert_array_equal(pred, longer[: len(pred)])


def test_bounded_refit_reduces_error_on_a_saturating_shared_product() -> None:
    errors = []
    for seed in range(4):
        train, query, a, y, truth = _fixture(seed, binary=False)
        for enabled in (False, True):
            est = pa.fit_phrase_candidates(
                train, query, a, y, binary=False, balance=enabled
            )
            # Independent evaluation covariates. The arm means include a
            # nonzero, varying effect, so shrinkage to zero is not the task.
            errors.append(np.mean((_columns(est) - truth) ** 2, axis=0))
    mse = np.array(errors).reshape(-1, 2, 3).mean(axis=0)
    assert np.all(mse[1] < mse[0])


@pytest.mark.parametrize("size", [20, 80])
def test_tiny_or_rare_arm_fallback_is_unchanged(size: int) -> None:
    train, query, a, y, _ = _fixture(31, binary=False, n=size)
    if size >= 30:
        a = np.zeros_like(a)
        a[:2] = 1.0
    first = pa.fit_phrase_candidates(train, query, a, y, binary=False)
    second = pa.fit_phrase_candidates(train, query, a, y, binary=False, balance=True)
    np.testing.assert_array_equal(_columns(first), _columns(second))


def test_refit_when_signed_interaction_alone_brings_a_main_effect() -> None:
    # Every x has both polarities in each arm, with no assignment imbalance
    # and exactly zero marginal prognosis. The extra common term should not
    # corrupt the position or the ridge penalty of the signed coefficient.
    value = np.repeat(np.linspace(-2.0, 2.0, 161), 4)
    state = np.tile([-1.0, 1.0], len(value) // 2)
    a = np.tile([0.0, 0.0, 1.0, 1.0], len(value) // 4)
    notes = [
        PatientHistory(notes=(PatientNote(-1.0, "entry", "blue" if s > 0 else "red"),))
        for s in state
    ]
    y = (2 * a - 1) * value * state
    train = pa.prepare_phrase_inputs(notes, value[:, None])
    fit = pa.fit_phrase_candidates(train, train, a, y, binary=False, balance=True)
    np.testing.assert_allclose(fit.propensity, 0.5, atol=1e-12)
    np.testing.assert_allclose(fit.mu0 + fit.mu1, 0.0, atol=1e-10)
    assert np.corrcoef(fit.mu1 - fit.mu0, value * state)[0, 1] > 0.99


def test_no_varying_features_and_no_varying_target() -> None:
    row = PatientHistory(notes=(PatientNote(-1.0, "entry", "unchanged"),))
    train = pa.prepare_phrase_inputs([row] * 80, None)
    a = np.tile([0.0, 1.0], 40)
    q = train.take(np.arange(3))
    fit = pa.fit_phrase_candidates(train, q, a, np.ones(80), binary=True, balance=True)
    np.testing.assert_allclose(fit.propensity, 0.5, atol=1e-12)
    np.testing.assert_array_equal(fit.mu0, np.ones(3))
    np.testing.assert_array_equal(fit.mu1, np.ones(3))


def test_no_unpaired_manual_input_or_silent_noop():
    a = pa.PhraseInputs(None, ())
    b = pa.PhraseInputs(np.empty((0, 3)), ())
    for train, evaluate in ((a, b), (b, a)):
        with pytest.raises(ValueError, match="paired"):
            train.append(evaluate)
    with pytest.raises(ValueError, match="balance requires"):
        UnifiedCausalPipelineV35(use_phrase_balance=True)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("balance", (False, True))
def test_shared_product_cannot_buy_two_ridge_coefficients(monkeypatch, seed, balance):
    n = 720
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n + 9)
    sign = rng.choice([-1.0, 1.0], size=n + 9)
    base = np.column_stack((x, sign))
    text = np.empty((len(base), 0))
    g = (x * sign)[:n]
    a = rng.binomial(1, expit(1.5 * g)).astype(float)
    y = (g > 0).astype(float)
    z = pa._assignment(base, text, a, balance=balance)
    assert (0, 1) in set(map(tuple, z.pairs))
    original = pa._bank
    captured = []

    def inspect(*args, **kwargs):
        bank = original(*args, **kwargs)
        captured.append(bank)
        return bank

    monkeypatch.setattr(pa, "_bank", inspect)
    mu0, mu1 = pa._outcome(base, text, a, y, True, z)
    assert mu0.shape == mu1.shape == (9,)
    assert np.isfinite([mu0, mu1]).all()
    assert len(captured) == 1
    assert set(map(tuple, z.pairs)).isdisjoint(map(tuple, captured[0].pairs))


def test_excluding_raw_term_keeps_the_penalty_and_other_terms_eligible():
    rng = np.random.default_rng(912)
    base = rng.normal(size=(210, 6))
    text = rng.integers(0, 2, (210, 3))
    args = (base, text, [rng.normal(size=200)], [np.ones(200)])
    full = pa._bank(*args)
    restricted = pa._bank(*args, included=np.array([(-1, 6), (0, 2)]))
    before = dict(zip(map(tuple, full.pairs), full.threshold, strict=True))
    after = dict(zip(map(tuple, restricted.pairs), restricted.threshold, strict=True))
    assert set(before) - set(after) == {(-1, 6), (0, 2)}
    assert all(before[p] == after[p] for p in after)
