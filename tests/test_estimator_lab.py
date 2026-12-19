"""Checks on the factual interface and estimators. No dependency on parent weights."""

import itertools

import numpy as np
import pytest

from oci.estimator_lab.basis import basis
from oci.estimator_lab.candidates import make_library, search
from oci.estimator_lab.pseudo import km_influence
from oci.estimator_lab.sparse import fit, patterns, posterior_stats, update
from oci.estimator_lab.study import Study
from scripts.estimator_lab.development import panel
from scripts.estimator_lab.metrics import calibration, fingerprint, score


def test_reject_illegal_studies():
    rng = np.random.default_rng(5412)
    x = rng.normal(size=(40, 4))
    a = np.arange(40) % 2
    for y, out, kw in [
        (a + 0.1, "binary", {}),
        (a, "rmst", {}),
        (a, "rmst", {"event": np.ones(40), "horizon": 0}),
        (a, "binary", {"event": a}),
        (a, "binary", {"embedded": 5}),
        (a[:-1], "binary", {}),
    ]:
        with pytest.raises(ValueError):
            Study(x, a, y, x, out, **kw)
    with pytest.raises(ValueError):
        Study(x, np.zeros(40), a, x, "binary")
    with pytest.raises(ValueError):
        Study(x, a, a, x[:, :2], "binary")
    with pytest.raises(ValueError):
        Study(x, a, a, x, "rmst", horizon=1.0, event=np.full(40, 2.0))


def test_no_other_inputs_or_hidden_array_views():
    ex = next(panel(23, 320, 3))
    s = ex.study
    assert set(s.__slots__) == {"x", "a", "y", "query", "outcome", "event", "horizon", "embedded"}
    for value in (s.x, s.a, s.y, s.query):
        assert value.base is None
        assert not value.flags.writeable
    assert not hasattr(s, "__dict__")
    with pytest.raises(ValueError):
        s.y[0] = 42
    with pytest.raises(ValueError):
        s.split(np.arange(100), np.arange(99, 150))
    k = s.split(np.arange(200), np.arange(200, 320))
    assert k.n == 200 and len(k.query) == 120
    assert fingerprint(ex) == fingerprint(next(panel(23, 320, 3)))


def test_truncation():
    ev = np.array([0, 1, 1, 0, 1, 1, 1, 1])
    s = Study(
        np.ones((8, 1)),
        np.arange(8) % 2,
        np.arange(8),
        np.ones((1, 1)),
        "rmst",
        event=ev,
        horizon=4,
    )
    np.testing.assert_array_equal(s.event, [0, 1, 1, 0, 1, 0, 0, 0])
    assert max(s.y) == 4


def test_pseudo_uncensored_and_km_area():
    # Two deaths at day 1, a censoring at day 2 and one death at day 3 of 4.
    t = np.array([1, 1, 2, 3]) / 4.0
    ev = np.array([1, 1, 0, 1])
    w, ok = km_influence(t, ev)
    assert ok and w.mean() == pytest.approx(0.5)
    np.testing.assert_allclose(km_influence(t, np.ones(4))[0], t)
    assert not km_influence(t, np.zeros(4))[1]


@pytest.mark.parametrize("d", (2, 3))
def test_score_all_products(d):
    rng = np.random.default_rng(951)
    x = rng.normal(size=(50, 16))
    s = rng.normal(size=(50, 3))
    s = np.column_stack([s, (s[:, 2] - s[:, 1]) * 2**-0.5])
    result = search(x, s, d, 21)
    all_ix = np.array(list(itertools.combinations(range(16), d)))
    actual = np.max(np.abs(np.prod(x[:, all_ix], axis=-1).T @ s), axis=1)
    expected = all_ix[np.argsort(-actual)[:21]]
    assert set(map(tuple, expected)) == set(map(tuple, result.T))


def test_bivariate_update():
    rng = np.random.default_rng(341)
    info = rng.uniform(3.0, 12.0, (5, 2))
    score = rng.normal(size=(5, 2))
    p = np.full(5, 0.20)
    stats = posterior_stats(info, p, 1.31)
    b, post = update(stats, score, 0.1)
    weights, cov = patterns(1.31)
    prob = np.zeros(5)
    truth = np.zeros((5, 2))
    for j in range(5):
        for w, (v, t, c) in zip(weights, cov, strict=True):
            V = np.array([[v, c], [c, t]])
            B = np.eye(2) + V @ np.diag(info[j])
            beta = np.linalg.solve(B, V @ score[j])
            q = w * p[j] * np.exp(0.5 * (beta @ score[j])) / np.sqrt(np.linalg.det(B))
            prob[j] += q
            truth[j] += q * beta
    np.testing.assert_allclose(b, truth / (0.1 + prob.sum()))
    np.testing.assert_allclose(post, prob / (0.1 + prob.sum()))


def test_paired_views_preserve_patients():
    for a, b in zip(panel(78, 384, 2, view="axis"), panel(78, 384, 2, view="dense"), strict=True):
        np.testing.assert_array_equal(a.target, b.target)
        np.testing.assert_array_equal(a.study.y, b.study.y)
        np.testing.assert_array_equal(a.study.a, b.study.a)
        np.testing.assert_allclose(a.study.x @ a.study.x.T, b.study.x @ b.study.x.T, atol=1.0e-11)
        assert a.study.event is None or np.array_equal(a.study.event, b.study.event)


def test_embedding_whitening_rotation_and_bottleneck():
    a = next(panel(41, 600, 3, view="axis"))
    b = next(panel(41, 600, 3, view="dense"))
    u, v = [basis(ex.study, iterations=4) for ex in (a, b)]
    np.testing.assert_allclose(u.sources, v.sources, atol=1.0e-7)
    np.testing.assert_allclose(u.sources[:600].T @ u.sources[:600] / 600, np.eye(32), atol=1.0e-8)


def test_query_does_not_affect_fit():
    ex = next(panel(31, 620, 3, q=30, view="dense"))
    s = ex.study
    q = s.query.copy()
    q[3:] = 41.0
    altered = Study(s.x, s.a, s.y, q, s.outcome, embedded=s.embedded)
    (u, v) = [fit(make_library(k, k.y), k.a, k.y) for k in [s, altered]]
    np.testing.assert_allclose(u.arms[:3], v.arms[:3], atol=1.0e-10)
    np.testing.assert_allclose(u.slopes, v.slopes, atol=1.0e-10)
    assert np.isfinite(u.arms).all()


def test_constant_context():
    a = np.arange(50) % 2
    s = Study(np.ones((50, 2)), a, a, np.ones((8, 2)), "binary")
    est = fit(make_library(s, s.y), s.a, s.y)
    np.testing.assert_allclose(est.arms, np.broadcast_to([0.0, 1.0], (8, 2)))


def test_metrics():
    ex = next(panel(51, 160, 1))
    v = score(ex.target, ex)
    assert v["dmse"] == v["ccalsq"] == v["tmse"] == 0.0
    err = score(ex.target * 0.5, ex)
    assert err["dmse"] == pytest.approx(err["dave"] + err["dcmse"])
    huge = np.full_like(ex.target, 1.0e5)
    with pytest.raises(ValueError):
        score(huge, ex)
    val = calibration(np.full(6, 0.3), np.array([0.0, 0.0, 1.0, 1.0, 0.0, 1.0]))
    assert val["calsq"] == pytest.approx(0.04)
