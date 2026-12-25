"""Wide treatment screens must not be the only entrance to an effect learner."""

import numpy as np
import pytest

from oci.swarm_pipeline import phrase_adjustment as pa
from oci.swarm_pipeline import sparse_prior as sp
from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import PatientHistory, PatientNote


def _wide():
    rng = np.random.default_rng(791)
    n = 600
    x = rng.normal(size=(n + 200, 130))
    a = (np.arange(n) % 2).astype(float)
    # Many variables predict treatment. The two effect modifiers are balanced
    # exactly by construction and carry no information on treatment assignment.
    x[:n, :100] += 0.48 * (2 * a[:, None] - 1)
    x[1:n:2, 120:122] = x[:n:2, 120:122]
    tau = 2 * x[:, 120] - 1.5 * x[:, 121]
    y = tau[:n] * (a - 0.5) + rng.normal(scale=0.05, size=n)
    histories = [PatientHistory((PatientNote(-1.0, "type", "routine"),))] * len(x)
    data = pa.prepare_phrase_inputs(histories, x)
    return x, data, a, y, tau


def test_pure_modifiers_survive_and_explain_effects():
    x, d, a, y, tau = _wide()
    n = len(a)
    basis, _ = pa._base_matrix(d, n, a)
    assert basis.shape[1] >= 130
    _, out, _ = sp.sparse_prior_effect(
        basis[:n], basis[n:], None, a - 0.5, y, np.ones(n), treatment=a, outcome=y
    )
    assert np.corrcoef(out, tau[n:])[0, 1] > 0.98
    assert np.std(out - tau[n:]) < 0.25
    train, val = d.take(np.arange(n)), d.take(np.arange(n, len(x)))
    pred = pa.fit_phrase_candidates(train, val, a, y, binary=False)
    assert np.corrcoef(pred.mu1 - pred.mu0, tau[n:])[0, 1] > 0.95
    assert np.std(pred.mu1 - pred.mu0 - tau[n:]) < 0.5


def test_outcome_screen_cannot_change_propensity_or_sparse_basis():
    x, d, a, y, _ = _wide()
    n = len(a)
    train, val = d.take(np.arange(n)), d.take(np.arange(n, len(x)))

    def fit(y):
        return pa.fit_phrase_candidates(train, val, a, y, binary=False, balance=True)

    control = fit(None)
    assert control.basis.shape[1] == 130
    for pred in (fit(y), fit(y[::-1]), fit(-100 * y)):
        np.testing.assert_array_equal(control.propensity, pred.propensity)
        np.testing.assert_array_equal(control.basis, pred.basis)
    q = pa.prepare_phrase_inputs([PatientHistory()] * 2, np.full((2, 130), -101.0))
    ext = pa.fit_phrase_candidates(
        train, val.append(q), a, y, binary=False, balance=True
    )
    np.testing.assert_array_equal(ext.basis[:-2], control.basis)
    np.testing.assert_array_equal(ext.propensity[:-2], control.propensity)


@pytest.mark.parametrize("has_q", [False, True])
def test_real_effect_route_appends_phrase_data_and_keeps_compact(monkeypatch, has_q):
    n, nv, nq = 120, 15, 8
    rng = np.random.default_rng(180)
    x = rng.normal(size=(n + nv + nq, 4))
    a = rng.integers(0, 2, n).astype(float)
    w = a - 0.5
    y = x[:n, 2] * w + rng.normal(size=n)

    def parts(arr):
        return (arr[:n], arr[n : n + nv], arr[n + nv :] if has_q else None)

    def bundle(arr):
        if arr is None:
            return None
        blocks = {
            k: arr[:, i : i + 1]
            for i, k in enumerate(("manual", "text_embed_sem", "text_num_neural"))
        }
        return u._BlockBundle(blocks, {k: [k] for k in blocks}, tuple(blocks))

    extra = x[:, [0, 3]].copy()
    # The first phrase column repeats a compact predictor in training. Holdout
    # disagreement must not determine how much prior mass it earns.
    extra[n:, 0] += 100.0

    class Reached(Exception):
        pass

    def intercept(train, valid, query, *args, **kwargs):
        for view, ref in zip((train, valid, query), parts(x), strict=True):
            if ref is None:
                assert view is None
            else:
                np.testing.assert_allclose(view, ref, atol=1e-12)
        raise Reached()

    monkeypatch.setattr(sp, "sparse_prior_effect", intercept)
    with pytest.raises(Reached):
        u._fit_cate_experts_set(
            *map(bundle, parts(x)),
            a,
            y,
            *parts(np.full(len(x), 0.5)),
            np.zeros(n),
            np.zeros(n),
            np.zeros(nv),
            np.zeros(nv),
            np.zeros(nq) if has_q else None,
            np.zeros(nq) if has_q else None,
            w,
            y,
            np.ones(n),
            4 * w * y,
            None,
            outcome_type="continuous",
            mode="full",
            is_refit=False,
            cf_trees=25,
            seed=11,
            fallbacks=[],
            stage_label="toy",
            v33_deep=True,
            v35_enhanced=True,
            use_sparse_prior=True,
            sparse_view=parts(extra),
        )


def test_outcome_only_expansion_keeps_lexical_pair_coordinates():
    x, _, a, y, _ = _wide()
    selected = np.arange(96)
    pairs = np.array([[-1, 96], [95, 97], [86, 94], [96, 98]])
    assn = pa._Assignment(np.zeros(0), a, np.ones(len(a)), np.zeros((len(x), 4)), pairs)
    out, extra = pa._outcome_view(x, 130, selected, a, y, assn)
    delta = out.shape[1] - len(selected)
    assert delta > 0
    np.testing.assert_array_equal(out[:, :96], x[:, :96])
    np.testing.assert_array_equal(
        extra.pairs,
        [[-1, 96 + delta], [95, 97 + delta], [86, 94], [96 + delta, 98 + delta]],
    )
    assert assn.pairs[0, 1] == 96


def test_conflicting_aliases_and_query_lengths_are_training_only():
    from oci.swarm_pipeline.sparse_score import augment_sparse_view

    x = np.array([1.0, 2.0, 5.0, 3.0, 2.0, 4.0])[:, None]
    tr, ev, q = x[:4], x[4:5], x[5:]
    other = np.column_stack((-2 * x + 5, x * x))
    other[4:, 0] = 100.0
    merged = augment_sparse_view((tr, ev, q), (other[:4], other[4:5], other[5:]))
    np.testing.assert_array_equal(np.vstack(merged), np.column_stack((x, x * x)))
    with pytest.raises(ValueError, match="align"):
        augment_sparse_view((tr, ev, q), (other[:4], other[4:], None))
