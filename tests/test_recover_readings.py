import numpy as np
import pytest

from oci.representation_lab import recover_readings as rec
from scripts.estimator_lab import recovery_inputs as base


@pytest.mark.parametrize("m,p", [(80, 12), (25, 51), (42, 42)])
def test_ridge_by_reconstruction(m, p):
    rng = np.random.default_rng(408)

    x = rng.normal(size=(m, p))
    y = np.sign(x[:, :6] + rng.normal(size=(m, 6)))
    model = rec.estimate(x, y)
    z = x - x.mean(0)
    r = z.T @ z
    mu = np.trace(r) / p
    H = z @ np.linalg.solve(r + mu * model.penalty * np.eye(p), z.T)
    assert model.df == pytest.approx(1 + np.trace(H))
    np.testing.assert_allclose(
        model(x), (y.mean(0) + H @ (y - y.mean(0))).clip(-1, 1), atol=1e-7
    )

    def objective(v):
        h = z @ np.linalg.solve(r + v * mu * np.eye(p), z.T)
        return (
            np.sum(((np.eye(m) - h) @ (y - y.mean(0))) ** 2)
            / (m - 1 - np.trace(h)) ** 2
        )

    assert (
        objective(model.penalty)
        <= min(objective(k) for k in np.logspace(-5, 4, 37)) + 1e-7
    )


def test_direction_invariance_and_unknown_codes():
    rng = np.random.default_rng(4029)
    x = rng.normal(size=(180, 25))
    query = rng.normal(size=(70, 25))
    y = np.sign(x @ rng.normal(size=(25, 10)))
    y[15:78, 5] = 0
    u = np.linalg.qr(rng.normal(size=(25, 25)))[0]
    ref = rec.estimate(x, y)(query)
    order = rng.permutation(y.shape[1])
    result = rec.estimate(x @ u + 3, y[:, order])(query @ u + 3)
    np.testing.assert_allclose(result, ref[:, order], atol=1e-8)
    changed = query.copy()
    changed[-1] = 1000
    rerun = rec.estimate(x, y)(changed)
    np.testing.assert_array_equal(ref[:-1], rerun[:-1])
    assert abs(rerun).max() <= 1


def test_measured_pairs_and_sham():
    rng = np.random.default_rng(672)
    x = rng.choice([-1.0, 1.0], (256, 12))
    q = np.linalg.qr(rng.normal(size=(12, 12)))[0]
    site = rng.integers(0, 3, size=200)
    fake = rec.permute(x[:200], site, 512)
    for s in np.unique(site):
        np.testing.assert_array_equal(fake[site == s].sum(0), x[:200][site == s].sum(0))
    pred = rec.estimate(x[:200] @ q, x[:200])(x[200:] @ q)
    assert np.mean((pred - x[200:]) ** 2) < 1e-7
    sham = rec.estimate(x[:200] @ q, fake)(x[200:] @ q)
    assert np.mean((sham - x[200:]) ** 2) > 0.9
    np.testing.assert_allclose(
        rec.estimate(x[:200] * 0, x[:200])(x[200:])[0], x[:200].mean(0)
    )
    with pytest.raises(ValueError):
        rec.estimate(x[:200], x)
    with pytest.raises(ValueError):
        rec.estimate(x[:200], 2 * x[:200])
    with pytest.raises(ValueError):
        rec.estimate(x, x)(x[:, 1:])


def test_prepare_identical_to_rotated_trial_and_disjoint():
    rng = np.random.default_rng(45)
    blocks = []
    pfn = []
    for k in range(3):
        ids = np.arange(k * 21, k * 21 + 21)
        fields = {
            key: rng.uniform(-1, 1, (21, 8, 3)).astype("f")
            for key in ["soft", "hard", "rank", "motion", "distribution"]
        }
        blocks.append((ids, tuple(range(8)), fields))
        pfn.append(
            {
                "rows": ids,
                "view_linked_pfn_hidden": ids[:, None],
                "view_linked_masked_hidden": ids[:, None] + 300,
            }
        )
    out = base.reshape_views(blocks, pfn, 18, 40)
    original, _ = base.base.pool(blocks, 18, 40, 8258136)
    np.testing.assert_array_equal(out["rotated"]["trial"], original["rotate"])
    np.testing.assert_array_equal(out["original"]["trial"], original["soft"])
    linked = out["amount"]["historical"][:, 0]
    trial = out["amount"]["trial"][:, 0]
    assert len(linked) == 14 and len(trial) == 49
    assert sorted(np.r_[linked, trial]) == list(range(63))
    np.testing.assert_array_equal(linked // 21, out["pairs"]["site"])
    assert not set(linked) & set(trial)
    pfn[-1]["rows"] = pfn[-1]["rows"][::-1]
    with pytest.raises(ValueError, match="inconsistent"):
        base.reshape_views(blocks, pfn, 18, 40)


def test_recover_predict_requires_only_one_observed_response():
    from oci.estimator_lab.study import Study
    from oci.representation_lab import trial_products as learner
    from scripts.estimator_lab import linked_directions as alg

    rng = np.random.default_rng(786)
    x = rng.normal(size=(360, 7))
    q = rng.normal(size=(90, 7))
    a = rng.integers(0, 2, size=len(x)).astype(float)
    y = rng.integers(0, 2, size=len(x)).astype(float)
    data = Study(x, a, y, q, "binary")
    pool, bank = learner.Pool(x), learner.Dictionary(x)
    pred = alg.predict(data, pool, q, bank)
    assert pred.shape == (90, 2) and pred.min() >= 0 and pred.max() <= 1
    flip = Study(x, 1 - a, y, q, "binary")
    np.testing.assert_allclose(
        alg.predict(flip, pool, q, bank), pred[:, ::-1], atol=1e-9
    )
    before = alg.evaluate(data, pred, pred)
    zero = alg.evaluate(data, np.zeros_like(pred), pred)
    assert before["sample"] != zero["sample"]
    assert before["stats"]["cmse"] == 0.0
    np.testing.assert_allclose(alg.predict(data, pool, q, bank), pred, atol=1e-9)
