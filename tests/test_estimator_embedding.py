import numpy as np
import pytest

from oci.estimator_lab.api import Estimator
from oci.estimator_lab.embedding import Reduction, reduce_embedding, stable_rank


def low_rank(n, p, d):
    rng = np.random.default_rng(58653)
    q = np.linalg.qr(rng.normal(size=(p, d)))[0]
    signals = rng.normal(size=(n, d))
    return signals @ q.T + 0.03 * rng.normal(size=(n, p))


@pytest.mark.parametrize("n,p", [(260, 96), (170, 260)])
def test_signal_rank_and_basis_change(n, p):
    x = low_rank(n, p, 7)
    rotation = np.linalg.qr(np.random.default_rng(8761).normal(size=(p, p)))[0]
    fit = Reduction.fit(x, "auto")
    y = fit.transform(x)
    assert y.shape == (n, 7)
    y2 = Reduction.fit(x @ rotation, "auto").transform(x @ rotation)
    np.testing.assert_allclose(y @ y.T, y2 @ y2.T, rtol=1.0e-8, atol=1.0e-8)
    assert fit.retained < 1 and fit.retained > 0.9


def test_no_rank_information_can_be_detected():
    z = np.random.default_rng(72).normal(size=(1200, 130))
    assert stable_rank(z)[0] == 0
    with pytest.raises(ValueError, match="no directions"):
        Reduction.fit(z, "auto")
    with pytest.raises(ValueError):
        Reduction.fit(z, 0)
    with pytest.raises(ValueError):
        Reduction.fit(z, True)
    with pytest.raises(ValueError):
        Reduction.fit(z, 131)
    assert Reduction.fit(z, 16).transform(z).shape == (1200, 16)


def test_only_context_vectors_control_projection():
    x = low_rank(315, 80, 7)
    c = x[:-8].copy()
    q = x[-8:].copy()
    c[2] = np.nan
    q[3] = np.nan
    original = reduce_embedding(c, q, 78, 8)
    update = reduce_embedding(c, q[0:1], 78, 8)
    np.testing.assert_allclose(original[0], update[0])
    np.testing.assert_allclose(original[1][:1], update[1])
    np.testing.assert_allclose(original[0][:, :2], c[:, :2])
    np.testing.assert_allclose(original[1][:, :2], q[:, :2])
    assert np.isnan(original[0][2]).all() and np.isnan(original[1][3]).all()
    assert original[3] == update[3]
    assert original[2] == 8
    with pytest.raises(ValueError):
        reduce_embedding(c, q, 0, 2)
    c[4, 10] = np.nan
    with pytest.raises(ValueError, match="complete"):
        reduce_embedding(c, q, 78, "auto")


def test_public_interface_matches_direct_reduction():
    x = low_rank(330, 60, 9)
    z = np.random.default_rng(692)
    n = len(x) - 30
    a = z.binomial(1, 0.5, n)
    y = z.normal(size=n)
    s, info = Estimator({}).study(
        treatment=a,
        y=y,
        x=x[:n],
        query_x=x[n:],
        endpoint="continuous",
        embedded=60,
        embedding_rank="auto",
    )
    assert info["embedding"]["retained"] == s.embedded == 9
    q, _ = Estimator({}).study(
        treatment=1 - a,
        y=y[::-1],
        x=x[:n],
        query_x=x[n : n + 1],
        endpoint="continuous",
        embedded=60,
        embedding_rank="auto",
    )
    np.testing.assert_allclose(s.x, q.x)
    np.testing.assert_allclose(s.query[:1], q.query)


def test_wide_simulation_assignment_and_null():
    from scripts.estimator_lab.dense500 import labels, population

    z, meta, data = population(-2, d=60, q=80)
    assert data["rotated"][1] == meta["retained"] and data["measured"][1] == 0
    assert data["rotated"][0].shape == (meta["n"] + 80, meta["retained"])
    values = list(labels(-2, z, meta))
    assert len(values) == 18
    for item, a, y, e, h, target, unit in values:
        tau = target[:, 1] - target[:, 0]
        assert len(tau) == 80
        if item["law"] in ("null", "constant"):
            np.testing.assert_allclose(tau.std(), 0.0, atol=1.0e-8)
        else:
            assert tau.std() > 0.0
