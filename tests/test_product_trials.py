import numpy as np
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab import product_population as pop
from scripts.estimator_lab import product_records as data
from scripts.estimator_lab import product_trials as trial


def prepared():
    rng = np.random.default_rng(414)
    blocks = []
    for i in range(3):
        keys = tuple(range(13))
        q = rng.uniform(size=(100, 13, 3))
        fields = {
            "distribution": q,
            "motion": rng.uniform(size=(100, 13, 2)),
            "rank": q * 2 - 1,
            "hard": pop.threshold(q),
            "soft": (q * 2 - 1) ** 3,
        }
        blocks.append((np.arange(100) + 100 * i, keys, fields))
    v, g = data.pool(blocks, 80, 180, 38)
    return blocks, v, pop.World(g["distribution"], g["motion"], g["order"], 180)


def test_rotation_keeps_information_and_pool_rejects_leakage():
    blocks, v, w = prepared()
    assert v["soft"].shape == (w.n + 60, 39)
    np.testing.assert_allclose(
        v["soft"] @ v["soft"].T, v["rotate"] @ v["rotate"].T, atol=5.0e-6
    )
    with pytest.raises(ValueError):
        data.pool(blocks + [blocks[0]], 80, 128, 827)


def test_shifted_trials_have_distinct_effect_laws_and_common_assignment():
    _, v, w = prepared()
    studies = {k: w.draw(2, k) for k in pop.LAWS}
    contrasts = {}
    for law, s in studies.items():
        np.testing.assert_array_equal(s.treatment, studies["zero"].treatment)
        np.testing.assert_allclose(s.target.mean(1), studies["zero"].target.mean(1))
        assert (s.target > 0.0).all() and (s.target < 1.0).all()
        d = np.diff(s.target, axis=1).ravel()
        contrasts[law] = d
        assert (np.std(d) < 1.0e-9) == (law in ("zero", "constant"))
        if law in pop.MATCHED:
            assert trial.alignment(v["record"][w.n :], s)["rho2"] == pytest.approx(1.0)
            assert len(s.indices) == pop.MATCHED[law]
        else:
            assert not s.indices
    for law in ("smooth", "progression", "offset", "mixed"):
        assert not np.allclose(contrasts[law], contrasts["triple"])


def test_estimator_sees_only_the_trial_and_anonymous_inputs():
    _, v, w = prepared()
    calls = []

    def scoring(s):
        assert isinstance(s, Study)
        assert s.x.shape == (170, 39) and s.query.shape == (60, 39)
        calls.append(s)
        return {"same": np.full((60, 2), 0.5)}, {}

    base = w.draw(3, "triple")
    x = v["soft"]
    trial.fit(base, x[:170], x[w.n :], "soft", scoring)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0].y, base.observed[:170])
    np.testing.assert_array_equal(calls[0].a, base.treatment[:170])
    np.testing.assert_array_equal(calls[0].x, x[:170])


def test_control_and_projections_run_end_to_end_and_results_are_verified():
    _, v, w = prepared()
    x = v["soft"][: w.n]
    q = v["soft"][w.n :]
    bank = trial.learner.Dictionary(x)
    pool = trial.learner.Pool(v["rank"][: w.n])

    def estimate(s):
        return trial.evaluate(bank, pool, v["rank"][w.n :], s)

    stamp = trial.header("unit", "soft", w.n, 1, False)
    data = {
        "design": stamp,
        "items": {
            law: trial.fit(w.draw(1, law), x, q, "soft", estimate) for law in pop.LAWS
        },
    }
    trial.validate(data, stamp)
    with pytest.raises(ValueError):
        trial.validate(data, {**stamp, "view": "rotate"})
    assert data["items"]["triple"]["stats"]["same"]["dpvar"] < 1.0e-20
    del data["items"]["pair"]["stats"]["raw"]
    with pytest.raises(ValueError):
        trial.validate(data, stamp)
