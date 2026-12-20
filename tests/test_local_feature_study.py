"""Treatment forecasts from local text features use neither latent labels nor device names."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.estimator_lab import local_feature_support as trial


def patients():
    g = np.random.default_rng(1052367)
    raw = g.normal(size=(trial.N + trial.Q, 5))
    raw[:, 3] = (g.random(len(raw)) < 0.07).astype(float)
    raw[:, 4] = 1.0
    names = ["age", "hemoglobin", "note_count_180", "minority", "constant"]
    return raw, names


def test_rare_treatment_effect_and_population_held_fixed():
    raw, lines = patients()
    altered = raw.copy()
    altered[trial.N :, 3] = 1.0 - raw[trial.N :, 3]
    u = list(trial.rare_cases(raw, lines, 1))
    v = list(trial.rare_cases(altered, lines, 1))
    for (a, first), (b, second) in zip(u, v, strict=True):
        np.testing.assert_array_equal(first[: trial.N], second[: trial.N])
        np.testing.assert_array_equal(a.study.a, b.study.a)
        np.testing.assert_array_equal(a.study.y, b.study.y)
        np.testing.assert_array_equal(
            np.diff(a.target).ravel() != 0.0, first[trial.N :]
        )
        assert (np.diff(a.target) <= 0.0).all()
        assert not np.array_equal(a.target, b.target)
        for n in trial.SIZES:
            assert trial.allowed(a.study, n)


def test_only_seen_history_is_used_for_filter_and_patient_alignment():
    rng = np.random.default_rng(5100)
    n = 80
    one = np.arange(trial.N + trial.Q)[:, None]
    fixed = np.column_stack((one, one + 1))
    local = rng.normal(size=(n + trial.Q, 3))
    local[:n, 0] = 0.0
    local[7, 0] = 12.0
    a = trial.assemble(fixed, one + 4, local, n, "guarded")
    np.testing.assert_array_equal(
        a[:, 0], np.r_[np.arange(n), trial.N + np.arange(trial.Q)]
    )
    assert a.shape == (n + trial.Q, 5)
    np.testing.assert_array_equal(a[:, 2:4], local[:, 1:])
    local[n:] = 1.0e8
    b = trial.assemble(fixed, one + 4, local, n, "guarded")
    np.testing.assert_array_equal(a[:n], b[:n])
    assert trial.assemble(fixed, one, local, n, "shared").shape[1] == 3


def test_solver_cannot_see_future_outcomes_and_skips_identical_inputs():
    raw, names = patients()
    ex, _ = next(trial.rare_cases(raw, names, 2))
    n = 256
    z = np.zeros((n + trial.Q, 2))
    s = trial.make(ex.study, z, n)
    seen = []

    def predictor(study, state):
        seen.append(study)
        return np.full((len(study.query), 2), state)

    result = trial.infer({"one": z, "two": z.copy()}, s, n, 0.45, predictor)
    assert len(seen) == 1
    assert set(result) == {"one", "two"}
    np.testing.assert_array_equal(result["one"], result["two"])
    assert seen[0].n == n and seen[0].query.shape == (trial.Q, 2)
    np.testing.assert_array_equal(seen[0].y, ex.study.y[:n])
    with pytest.raises(ValueError):
        trial.infer({"changed": z[1:]}, s, n, 0.45, predictor)
    changed = replace(s, a=np.r_[np.zeros(n - 4), np.ones(4)])
    assert not trial.allowed(changed, n)
