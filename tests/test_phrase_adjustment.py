"""Public synthetic checks for the V35 phrase adjustment candidate."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from oci.swarm_pipeline import phrase_adjustment as pa
from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.phrase_factors import (
    fit_sentence_factors,
    phrase_factor_axes,
    sentence_set,
)
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote


def _note(text: str, day: float = -1.0) -> PatientNote:
    return PatientNote(day, "record", text)


def _history(text: str) -> PatientHistory:
    return PatientHistory(notes=(_note(text),))


def test_factors_are_inductive_and_exactly_row_local() -> None:
    # Also exercise a one-row projection whose array can have either C or F
    # storage. A change of summation order used to move this by one ulp.
    train = [frozenset(["x" if i % 2 else "y", str(i % 4)]) for i in range(100)]
    hold = [frozenset(["x"]), frozenset(["y"]), frozenset(["new"]), frozenset()]
    z, w, present, known = fit_sentence_factors(train, hold, return_known=True)
    assert z.shape == (100, 1) and present.all()
    assert known.tolist() == [True, True, False, False]
    assert w[0, 0] * w[1, 0] < 0 and not w[~known].any()
    for batch, expected in [
        (hold[:1], w[:1]),
        (hold[::-1], w[::-1]),
        (hold + hold, np.vstack([w, w])),
        (hold + [frozenset(["new"])] * 200, np.vstack([w, np.zeros((200, 1))])),
    ]:
        z2, w2 = fit_sentence_factors(train, batch)
        np.testing.assert_array_equal(z, z2)
        np.testing.assert_array_equal(w2, expected)
    z0, w0, m0, q0 = fit_sentence_factors([], hold, return_known=True)
    assert z0.shape == (0, 0) and w0.shape == (len(hold), 0)
    assert not m0.any() and not q0.any()


def test_recurring_variants_and_note_order() -> None:
    rng = np.random.default_rng(78)
    state = rng.choice([-1, 1], size=640)
    phrases = [
        ["maple", "fir", "pine", "spruce", "cedar"],
        ["sole", "cod", "perch", "trout", "bass"],
    ]
    histories = []
    for i in state:
        s, t = rng.choice(phrases[int(i > 0)], size=2, replace=False)
        histories.append(PatientHistory(notes=(_note(s, -10), _note(t))))
    repeated = [replace(h, notes=h.notes[::-1] + h.notes) for h in histories]
    z, q = phrase_factor_axes(histories, repeated)
    np.testing.assert_array_equal(z, q)
    assert np.max(np.abs(z.T @ state / len(state))) > 0.95
    assert sentence_set(_history("Count 1.6 units.")) == sentence_set(
        _history("count 2.4 units")
    )


def _product_data(n: int = 640) -> tuple[pa.PhraseInputs, np.ndarray, np.ndarray]:
    # Balanced, centered product with exactly zero marginal associations.
    x = np.tile(np.array([-1.0, -1.0, 1.0, 1.0]), n // 4)
    state = np.tile(np.array([-1.0, 1.0]), n // 2)
    product = state * x
    a = (np.arange(n) // 4 % 10 < 5 + 3 * product).astype(float)
    histories = tuple(
        _history("direction north" if s > 0 else "direction south") for s in state
    )
    return pa.prepare_phrase_inputs(histories, x[:, None]), a, product


def test_assignment_and_prognosis_detect_pure_products() -> None:
    data, a, product = _product_data()
    p = pa.fit_phrase_candidates(data, data, a, product, binary=False)
    assert np.max(np.abs(p.propensity - (0.5 + 0.3 * product))) < 0.05
    np.testing.assert_allclose(p.mu1, product, atol=0.15)
    np.testing.assert_allclose(p.mu0, product, atol=0.15)
    # Y cannot affect assignment even when the outcome branch is absent.
    for y in (None, -product, np.zeros_like(product)):
        other = pa.fit_phrase_candidates(data, data, a, y, binary=False)
        np.testing.assert_array_equal(other.propensity, p.propensity)
        if y is None:
            assert other.mu0 is None and other.mu1 is None


def test_product_modifier_without_prognostic_heredity() -> None:
    data, _, product = _product_data()
    a = (np.arange(len(product)) // 4 % 2).astype(float)
    y = (2 * a - 1) * product
    pred = pa.fit_phrase_candidates(data, data, a, y, binary=False)
    np.testing.assert_allclose(pred.mu1 - pred.mu0, 2 * product, atol=0.2)
    np.testing.assert_allclose(pred.propensity, 0.5, atol=1e-12)


@pytest.mark.parametrize("binary", [False, True])
def test_swap_affine_categorical_and_query_independence(binary: bool) -> None:
    data, a, product = _product_data()
    rng = np.random.default_rng(71)
    category = rng.integers(0, 5, len(a))
    extra = rng.normal(size=len(a))
    extra[::13] = np.nan
    data = replace(data, manual=np.column_stack((data.manual, category, extra)))
    y = product + 0.4 * (category == 2) + rng.normal(size=len(a)) * 0.4
    if binary:
        y = (y > 0.4).astype(float)

    default_query = np.arange(25)

    def fit(d=data, aa=a, yy=y, query=default_query):
        return pa.fit_phrase_candidates(d, d.take(query), aa, yy, binary=binary)

    orig = fit()
    swap = fit(aa=1 - a)
    np.testing.assert_allclose(orig.propensity, 1.0 - swap.propensity, atol=1e-14)
    np.testing.assert_array_equal(orig.mu0, swap.mu1)
    np.testing.assert_array_equal(orig.mu1, swap.mu0)
    recoded = data.manual.copy()
    recoded[:, 1] = np.array([100, -4, 7, 0, 20])[category]
    relevelled = fit(d=replace(data, manual=recoded))
    for key in ("propensity", "mu0", "mu1"):
        np.testing.assert_array_equal(getattr(orig, key), getattr(relevelled, key))
    for order in (np.array([3]), np.arange(24, -1, -1), np.tile(np.arange(25), 3)):
        reordered = fit(query=order)
        for key in ("propensity", "mu0", "mu1"):
            np.testing.assert_array_equal(
                getattr(orig, key)[order], getattr(reordered, key)
            )
    if not binary:
        changed = fit(yy=7.0 - 3.5 * y)
        for key in ("mu0", "mu1"):
            np.testing.assert_allclose(
                getattr(changed, key), 7.0 - 3.5 * getattr(orig, key), atol=1e-10
            )


def test_numeric_and_temporal_channels_use_training_rows_only() -> None:
    rng = np.random.default_rng(419)
    y = rng.normal(size=320).round(3)
    h = [
        PatientHistory(
            notes=(_note("Reading 0.0 units.", -40), _note(f"Reading {v} units."))
        )
        for v in y
    ]
    data = pa.prepare_phrase_inputs(h, None)
    a = rng.integers(0, 2, len(h)).astype(float)
    val = data.take(np.arange(20))
    pred = pa.fit_phrase_candidates(data, val, a, y, binary=False)
    assert np.corrcoef(pred.mu1, y[:20])[0, 1] > 0.98
    unusual = pa.prepare_phrase_inputs(
        [_history(f"Unfamiliar {i} readings. New duration 3000.") for i in range(90)],
        None,
    )
    pred_plus = pa.fit_phrase_candidates(data, val.append(unusual), a, y, binary=False)
    for key in ("propensity", "mu0", "mu1"):
        np.testing.assert_array_equal(getattr(pred, key), getattr(pred_plus, key)[:20])
    row = PatientHistory(
        notes=(_note("open", -2), _note("open", -1), _note("close", 0))
    )
    enabled = pa.prepare_phrase_inputs([row], None).rows[0]
    disabled = pa.prepare_phrase_inputs([row], None, exclude_cadence=True).rows[0]
    assert enabled.latest == {"close"} and enabled.repeated == {"open"}
    assert not disabled.latest and not disabled.repeated


def _study() -> FactualStudy:
    rng = np.random.default_rng(852)
    n = 180
    x = rng.normal(size=(n + 8, 4))
    a = rng.integers(0, 2, n).astype(np.int8)
    y = 0.4 * x[:n, 0] + rng.normal(size=n)
    histories = tuple(_history("north" if t > 0 else "south") for t in x[:, 2])
    return FactualStudy(
        "fixture",
        "continuous",
        "multimodal",
        a,
        y,
        8,
        x[:n],
        x[n:],
        histories_ctx=histories[:n],
        histories_q=histories[n:],
    )


def _jobs(study, *, active=True, balance=False):
    class Captured(Exception):
        pass

    estimator = u.UnifiedCausalPipelineV35(
        n_folds=3,
        n_fold_jobs=1,
        use_neural_numeric=False,
        use_neural_text=False,
        use_phrase_adjustment=active,
        use_phrase_balance=balance,
    )
    with (
        patch.object(u, "_execute_outer_fold_universes", side_effect=Captured) as run,
        pytest.raises(Captured),
    ):
        estimator.fit_predict(study, seed=0)
    return run.call_args.args[0]


def test_no_text_or_disabled_is_inactive() -> None:
    study = _study()
    assert not u.UnifiedCausalPipelineV35().use_phrase_adjustment
    assert all(job["phrase_data"] is None for job in _jobs(study, active=False))
    missing = replace(study, histories_ctx=(PatientHistory(),) * study.n_ctx)
    assert all(job["phrase_data"] is None for job in _jobs(missing))
    assert all(
        job["phrase_data"] is None
        for job in _jobs(
            replace(
                study, modality="tabular_only", histories_ctx=None, histories_q=None
            )
        )
    )


@pytest.mark.parametrize("m", [2, 3])
@pytest.mark.parametrize("balance", [False, True])
def test_nested_phrase_candidates_isolate_all_training_complements(
    m: int, balance: bool
) -> None:
    study = _study()
    outer = u._swap_symmetric_folds(study.A_ctx, 3, seed=17)
    tr = np.flatnonzero(outer != 0)
    job = _jobs(study, balance=balance)[0]
    assert job["use_phrase_balance"] is balance
    train, held, query = job["phrase_data"]
    np.testing.assert_array_equal(train.manual, study.X_manual_ctx[tr])
    np.testing.assert_array_equal(held.manual, study.X_manual_ctx[outer == 0])
    np.testing.assert_array_equal(query.manual, study.X_manual_q)

    # Freeze partitions, perturb every outer held-out treatment and outcome.
    perturbed = replace(
        study,
        A_ctx=np.where(outer == 0, 1 - study.A_ctx, study.A_ctx),
        Y_ctx=study.Y_ctx + 1000 * (outer == 0),
    )
    with patch.object(u, "_swap_symmetric_folds", return_value=outer):
        other_job = _jobs(perturbed, balance=balance)[0]
    for key in ("A_tr_int", "Y_tr_raw"):
        np.testing.assert_array_equal(other_job[key], job[key])

    # Isolate the new candidate and real simplex/Platt code. Constant
    # comparators avoid fitting all the unrelated learners in this regression.
    def constant(_, validation, q, *args, **kw):
        return {
            "anchor": (
                np.full(validation.n_rows, 0.5),
                None if q is None else np.full(q.n_rows, 0.5),
            )
        }

    def weights(xtr, xva, *args, **kw):
        return np.ones(len(xva)), np.ones(len(xtr)), {}, float(len(xtr))

    indexes = {row[0]: i for i, row in enumerate(train.manual)}
    inner = u._swap_symmetric_folds(job["A_tr_int"], m, 101)
    job["in_folds_override"] = inner

    class StopBeforeTargeting(Exception):
        pass

    def capture(job):
        observed = {}
        subsets = {}
        first = True

        def candidate(sub, evaluation, a, y, **kw):
            assert kw["balance"] is balance
            fit_idx = [indexes[row[0]] for row in sub.manual]
            eval_idx = [indexes.get(row[0], -1) for row in evaluation.manual]
            assert set(fit_idx).isdisjoint(eval_idx)
            np.testing.assert_array_equal(job["A_tr_int"][fit_idx], a)
            np.testing.assert_array_equal(job["Y_tr_raw"][fit_idx], y)
            result = pa.fit_phrase_candidates(sub, evaluation, a, y, **kw)
            subsets[tuple(fit_idx), tuple(eval_idx)] = result
            return result

        def tmle(y, a, mu, e, **kw):
            nonlocal first
            if first:
                first = False
                observed["e"] = e[inner == 0]
                observed["m1"] = mu[inner == 0]
                return 0.0, mu, 0.0, False
            observed["m0"] = mu[inner == 0]
            raise StopBeforeTargeting

        with (
            patch.object(u, "_fit_propensity_models_set", constant),
            patch.object(u, "_fit_arm_outcome_models_set", constant),
            patch.object(u, "_fit_pooled_s_outcome_candidates", return_value=({}, {})),
            patch.object(u, "fit_calibrated_riesz_sl_arm", weights),
            patch.object(u, "fit_phrase_candidates", candidate),
            patch.object(u, "_tmle_arm_exact", tmle),
            pytest.raises(StopBeforeTargeting),
        ):
            u._fit_outer_fold_universe(**job)
        # All inner complements, the nested single-fold or sub-split fits,
        # and exactly one full refit for outer validation and query.
        for group in np.unique(inner):
            fit_idx = tuple(np.flatnonzero(inner != group))
            eval_idx = tuple(np.flatnonzero(inner == group))
            assert (fit_idx, eval_idx) in subsets
            if m == 3:
                assert (eval_idx, fit_idx) in subsets
            else:
                for seed in (313, 419):
                    nested = u._swap_symmetric_folds(
                        job["A_tr_int"][list(fit_idx)], 2, seed + group
                    )
                    for sub in range(2):
                        ii = tuple(np.asarray(fit_idx)[nested != sub])
                        jj = tuple(np.asarray(fit_idx)[nested == sub])
                        assert (ii, jj) in subsets
        assert (
            tuple(range(len(tr))),
            (-1,) * (len(held.rows) + len(query.rows)),
        ) in subsets
        return observed, subsets

    original, fits = capture(job)
    changed, altered_fits = capture(
        dict(
            job,
            A_tr_int=np.where(inner == 0, 1 - job["A_tr_int"], job["A_tr_int"]),
            Y_tr_raw=job["Y_tr_raw"] + 1000 * (inner == 0),
        )
    )
    for key in ("e", "m0", "m1"):
        np.testing.assert_array_equal(original[key], changed[key])
    for (ii, jj), pred in fits.items():
        if np.any(inner[list(ii)] == 0):
            continue
        for key in ("propensity", "mu0", "mu1"):
            np.testing.assert_array_equal(
                getattr(pred, key), getattr(altered_fits[ii, jj], key)
            )


def test_wide_manual_order_and_context_aliases():
    data, a, y = _product_data(320)
    rng = np.random.default_rng(777)
    x = rng.normal(size=(len(a), 124))
    x[:, 103] = x[:, 3]
    tr = replace(data, manual=x)
    q = tr.take(np.arange(5))
    q.manual[:, 103] = -q.manual[:, 3]
    b = pa.fit_phrase_candidates(tr, q, a, y, binary=False)
    for order in [np.arange(124)[::-1], rng.permutation(124)]:
        c = pa.fit_phrase_candidates(
            replace(tr, manual=x[:, order]),
            replace(q, manual=q.manual[:, order]),
            a,
            y,
            binary=False,
        )
        for k in ("propensity", "mu0", "mu1"):
            np.testing.assert_allclose(getattr(b, k), getattr(c, k), rtol=0, atol=1e-9)
