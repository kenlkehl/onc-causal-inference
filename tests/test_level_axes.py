import numpy as np
import pytest

from oci.representation_lab import level_axes as orient


def test_level_error_equals_direct_search():
    x = np.random.default_rng(2480).normal(size=(14, 82))
    x[:, 3] = 3.1
    x[:, 15:19] = np.round(x[:, 15:19])
    x[:13, 18] = 0.0
    x[-1, 18] = 1.0
    cuts = orient.levels(x)
    fitted = cuts.assign(x)
    np.testing.assert_allclose(((x - fitted) ** 2).mean(0), cuts.loss, atol=1.0e-12)
    for j, v in enumerate(x.T):
        s = np.sort(v)
        oracle = min(
            (np.var(s[:k]) * k + np.var(s[k:]) * (len(v) - k)) / len(v)
            for k in range(1, len(v))
        )
        assert cuts.loss[j] == pytest.approx(oracle, abs=1.0e-12)


def example():
    rng = np.random.default_rng(1814)
    x = rng.uniform(size=(1638, 9)) < np.linspace(0.19, 0.8, 9)
    centered = x - x.mean(0)
    dense = centered @ np.linalg.qr(rng.normal(size=(9, 9)))[0]
    return centered, dense


def test_exact_discrete_example():
    original, x = example()
    a = orient.fit(x[:1400])
    fitted = a.apply(x[1400:])
    scale = np.logical_or(a.cuts.relative < 1.0e-9, a.cuts.relative == 0.0)
    assert scale.all()
    np.testing.assert_allclose(
        a.rotation.T @ a.rotation, np.eye(x.shape[1]), atol=1.0e-12
    )
    r = np.corrcoef(fitted.T, original[1400:].T)[:9, 9:]
    np.testing.assert_allclose(np.abs(r).max(1), 1.0, atol=1.0e-8)
    assert np.unique(np.argmax(abs(r), axis=1)).size == 9
    grouped = a.apply(x[1400:], merge=True)
    assert all(len(np.unique(y)) == 2 for y in grouped.T)


def test_query_batch_and_distance_invariance():
    rng = np.random.default_rng(38104)
    x = rng.normal(size=(572, 13))
    a = orient.fit(x[:450], updates=14)
    assert (np.diff(a.history) <= 2.0e-11).all()
    assert a.history[-1] < a.history[0]
    z = x[450:]
    for start in [False, True]:
        u = a.apply(z, start=start)
        np.testing.assert_allclose(u[:1], a.apply(z[:1], start=start), atol=1.0e-12)
        np.testing.assert_allclose(
            np.linalg.norm(z - z[0], axis=1), np.linalg.norm(u - u[0], axis=1)
        )
        r = a.initial if start else a.rotation
        np.testing.assert_allclose(u @ r.T + a.center, z, atol=1.0e-12)


def test_no_binary_appearance_in_noise():
    x = np.random.default_rng(351).normal(size=(2000, 7))
    a = orient.fit(x)
    assert np.all(a.cuts.relative > 0.22)
    np.testing.assert_allclose(a.apply(x, merge=True), a.apply(x))


def test_fit_transforms_under_a_fixed_rotation():
    rng = np.random.default_rng(108)
    x = rng.normal(size=(1821, 6))
    x[:, :4] = np.sign(x[:, :4])
    r = np.linalg.qr(rng.normal(size=(6, 6)))[0]
    first = orient.fit(x, start_steps=6, updates=3)
    second = orient.fit(x @ r, start_steps=6, updates=3)
    np.testing.assert_allclose(first.history, second.history, atol=5.0e-9)
    np.testing.assert_allclose(first.apply(x), second.apply(x @ r), atol=5.0e-7)


def test_domain():
    for x in (
        np.eye(3),
        np.ones((6, 2)),
        np.empty((0, 2)),
        np.ones(5),
        np.full((28, 2), np.inf),
    ):
        with pytest.raises(ValueError):
            orient.fit(x)
    _, x = example()
    fit = orient.fit(x)
    with pytest.raises(ValueError):
        fit.apply(x[:, :8])
    with pytest.raises(ValueError):
        fit.apply(x, start=True, merge=True)


def test_split_criterion_and_fit_for_skewed_inputs():
    rng = np.random.default_rng(431)
    raw = rng.standard_normal((2012, 16))
    raw[:, :9] = raw[:, :9] < np.linspace(-1.2, 1.5, 9)
    raw /= raw.std(0)
    x = raw @ np.linalg.qr(rng.normal(size=(16, 16)))[0]
    a = orient.checked(x[:-300])
    assert a.n_selected >= 8
    assert a.n_exact >= 8
    assert a.confirm.max() <= 0.20
    out = a.axes.apply(x[-300:], merge=True)
    mask = a.axes.cuts.relative < 1.0e-9
    aligned = abs(np.corrcoef(raw[-300:, :9].T, out[:, mask].T)[:9, 9:])
    np.testing.assert_allclose(aligned.max(0), 1.0, atol=1.0e-7)
    assert len(np.unique(np.argmax(aligned, axis=0))) == a.n_exact
    np.testing.assert_allclose(
        a.axes.rotation.T @ a.axes.rotation, np.eye(16), atol=1.0e-9
    )


def test_binary_projection_alternation():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(940, 11))
    x -= x.mean(0)
    z = x @ orient.whitener(x)
    u = orient.skew_rotation(z, 3)
    gain = []
    for _ in range(5):
        gain.append(orient.levels(z @ u).relative)
        u = orient.polish(z, u, 1)
    assert (np.diff(np.array(gain), axis=0) < 1.0e-11).all()


def test_no_axes_from_isotropic_noise():
    x = np.random.default_rng(710).normal(size=(1844, 26))
    start = orient.fit(x, updates=2).initial
    result = orient.checked(x, initial=start)
    assert result.n_selected == 0
    assert result.n_exact == 0
    np.testing.assert_allclose(result.axes.rotation, start)
    with pytest.raises(ValueError):
        orient.checked(x[:25])
    with pytest.raises(ValueError):
        orient.checked(x, initial=start[:, 1:])


def test_duplicates_are_excluded():
    v = np.eye(4)
    labels = np.column_stack([v[:, :2], -v[:, 0], v[:, 2], v[:, 3]])
    assert orient.choose(labels, np.array([0.02, 0.1, 0.005, 0.3, 0.8])).tolist() == [
        2,
        1,
    ]
    np.testing.assert_allclose(abs(orient.fill(v, v)), v, atol=1.0e-12)
