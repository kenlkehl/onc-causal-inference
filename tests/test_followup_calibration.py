from dataclasses import replace

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold

from oci.estimator_lab import censor
from oci.estimator_lab.study import Study
from oci.representation_lab import followup


def study():
    rng = np.random.default_rng(318)
    n = 440
    x = rng.normal(size=(n, 7))
    a = (rng.random(n) < 0.5).astype(int)
    t = rng.exponential(size=n) * np.exp(0.45 * x[:, 0] - 0.1 * a)
    c = rng.exponential(size=n) * np.exp(-1.4 * x[:, 0] + 0.3 * a)
    return Study(x, a, 730 * np.minimum(t, c), x[-17:], "rmst", t <= c, 730.0)


def test_original_reproduced_and_complete_case_common():
    s = study()
    ref = censor.conditional(s)
    versions, f = followup.signals(s)
    assert set(versions) == set(followup.MODES)
    assert np.all((f >= 0) & (f <= 1)) and np.any(f > 0)
    for name in ("prediction", "signal", "low_followup", "max_weight"):
        np.testing.assert_allclose(
            getattr(versions["original"], name), getattr(ref, name), atol=2e-11
        )
    for p in versions.values():
        np.testing.assert_allclose(p.prediction, ref.prediction)
    assert versions["limited"].max_weight <= 5.0 + 1e-9
    all_seen = replace(s, event=np.ones(s.n))
    for p in followup.signals(all_seen)[0].values():
        np.testing.assert_allclose(p.signal, s.y / s.horizon)


def test_irrelevant_outer_outcomes_do_not_change_rates():
    s = study()
    _, test = next(
        StratifiedKFold(3, shuffle=True, random_state=207734).split(s.x, s.a)
    )
    y = s.y.copy()
    y[test] = 11.0
    event = s.event.copy()
    event[test] = 1 - s.event[test]
    base = followup.estimate(s)
    changed = followup.estimate(replace(s, y=y, event=event, query=-s.query))
    np.testing.assert_allclose(base.shrink[0], changed.shrink[0])
    for k in ("event", "marginal", "conditional", "calibrated"):
        np.testing.assert_allclose(getattr(base, k)[test], getattr(changed, k)[test])


def test_score_matches_direct_search_and_zero_in_both_arms():
    rng = np.random.default_rng(319)
    bins = 3
    times = rng.uniform(0, 1, 40)
    status = rng.integers(0, 2, 40)
    flat = np.ones((40, bins)) * 0.87
    rich = flat * np.exp(rng.normal(scale=0.8, size=flat.shape))
    exposure = np.clip(times[:, None] - np.arange(bins) / bins, 0, 1 / bins)
    j = (times * bins).astype(int)

    def objective(v):
        h = followup.blend(flat, rich, v)
        return np.log(h[np.arange(40), j]) @ status - (exposure * h).sum() - 2 * v * v

    z = followup.shrinkage(times, status, flat, rich)
    assert objective(z) >= max(objective(f) for f in np.linspace(0, 1, 501)) - 1.0e-10
    assert followup.shrinkage(times, status, flat * 0, rich * 0) == 0.0
    with pytest.raises(ValueError):
        followup.shrinkage(times, status, flat, rich * 0)


def test_no_loss_in_one_arm_and_outcome_support():
    s = study()
    a = np.where(s.a == 0, 1, s.event)
    variants, shrink = followup.signals(replace(s, event=a))
    assert (shrink[:, 0] == 0).all()
    for f in variants.values():
        np.testing.assert_allclose(
            f.signal[s.a == 0], s.y[s.a == 0] / 730.0, atol=1.0e-10
        )
    with pytest.raises(ValueError):
        followup.signals(replace(s, event=np.zeros(s.n), y=np.full(s.n, 3.0)))
