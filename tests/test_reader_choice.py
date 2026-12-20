"""Check the experiment boundary, trial replication and complete-site holdout."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from oci.representation_lab import reader_weights as combine
from scripts.estimator_lab import fit_reader_choice as train
from scripts.estimator_lab import learn_reader_choice as cases


def simulate(path, seed, count=2):
    rng = np.random.default_rng(seed)
    assigned = rng.integers(0, 2, (count, train.DRAWS, train.PILOT))
    forecasts = []
    values = []
    for a in assigned:
        b = rng.uniform(0.07, 0.74, (train.PILOT, 2))
        c = rng.uniform(0.1, 0.8, (train.PILOT, 2))
        forecasts.append(
            combine.candidates(b, c, combine.Evidence(*rng.random(4)), limit=1.0)
        )
        target = 0.3 * b + 0.7 * c
        values.append(rng.binomial(1, target[np.arange(train.PILOT), a]))
    np.savez(
        path,
        assignment=assigned,
        observed=values,
        forecasts=forecasts,
        scale=np.ones(count),
    )
    return train.digest(path)


def test_fitting_needs_only_the_four_arrays(tmp_path):
    assertions = []
    intermediate = tmp_path / "randomized"
    intermediate.mkdir()
    for i in range(train.SITES):
        assertions.append(simulate(intermediate / f"{i}.npz", 737 + i))
    train.write(
        intermediate / "inputs.json",
        {"version": "fake", "sites": assertions, "fit": train.libraries()},
    )
    with pytest.raises(ValueError):
        train.fit(intermediate, "other")
    train.fit(intermediate, "fake")
    table, weights = cases.fitted(SimpleNamespace(out=tmp_path, frozen="fake"))
    assert len(table) == 6 * train.DRAWS * len(cases.METHODS)
    assert len(weights) == len(table) * len(combine.RULES)
    assert weights.gap.max() < 2.0e-6
    for w in table.values():
        assert min(w) >= 0.0
        assert w.sum() == pytest.approx(1.0)


def test_forbid_oracle_information_and_changed_inputs(tmp_path):
    path = tmp_path / "pilot.npz"
    stamp = simulate(path, 2)
    with np.load(path, allow_pickle=False) as f:
        sample = {k: f[k] for k in f.files}
    np.savez(path, **sample, true_effect=np.zeros(train.PILOT))
    with pytest.raises(ValueError, match="changed"):
        train.site_moments(path, stamp)
    with pytest.raises(ValueError, match="factual"):
        train.site_moments(path, train.digest(path))
    np.savez(path, **{**sample, "observed": sample["forecasts"][:, :, :, 0]})
    with pytest.raises(ValueError, match="malformed"):
        train.site_moments(path, train.digest(path))


def test_excluded_population_cannot_influence_weights(tmp_path):
    items = []
    for i in range(train.SITES):
        path = tmp_path / f"test{i}.npz"
        mark = simulate(path, i + 310)
        items.append(train.site_moments(path, mark)[0])
    base = train.excluding(items, 2)
    items[2] = object()
    change = train.excluding(items, 2)
    for k, v in base.items():
        np.testing.assert_array_equal(v.weights, change[k].weights)


@pytest.mark.parametrize("ot", ["binary", "continuous", "rmst"])
def test_source_trials_are_independent_of_external_records(ot):
    rng = np.random.default_rng(423554)
    m = train.PILOT
    y = rng.uniform(0.12, 0.62, (m + 113, 2))
    obs = SimpleNamespace(target=y, unit=1.0)
    a1, t1 = cases.pilot_draws(0, 2, ot, obs)
    obs.target[m:] = np.nan
    a2, t2 = cases.pilot_draws(0, 2, ot, obs)
    np.testing.assert_array_equal(t1, t2)
    np.testing.assert_array_equal(a1, a2)
    assert t2.shape == a2.shape == (train.DRAWS, m)
    assert np.isfinite(t2).all()
    assert not np.array_equal(a2[0], a2[1])
    if ot != "continuous":
        assert 0.0 <= t2.min() <= t2.max() <= 1.0


def test_expected_original_estimators(tmp_path):
    rng = np.random.default_rng(39830)
    x = rng.uniform(0.18, 0.80, (90, 2))
    y = rng.uniform(0.1, 0.9, (90, 2))
    e = combine.Evidence(0.2, 0.4, 0.6, 0.7)
    spec = {"values": {"text": vars(e)}}
    p = Path(tmp_path) / "test.npz"
    np.savez(
        p,
        text_base=x,
        text_curves=y,
        text_half=(x + y) / 2,
        text_adaptive=0.3 * x + 0.7 * y,
    )
    cube = cases.load_cube(p, "text", spec, 1.0, slice(14, None))
    np.testing.assert_allclose(
        combine.combine(cube, combine.reference()), (0.5 * x + 0.5 * y)[14:]
    )
    with pytest.raises(AssertionError):
        np.savez(
            p,
            text_base=x,
            text_curves=y,
            text_half=(x + y) / 2,
            text_adaptive=0.33 * x + 0.67 * y,
        )
        cases.load_cube(p, "text", spec, 1.0, slice(14, None))
