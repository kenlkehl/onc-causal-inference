"""Independent tests for the second clue generator, using negative blocks."""

import numpy as np

from scripts.estimator_lab.shift_clues import (
    DESIGNS,
    LAWS,
    generate,
    population,
    probabilities,
)


def test_all_probabilities_and_conditional_targets():
    for case in DESIGNS:
        pop = population(-3, case, n=60, q=17)
        assert len(pop.records) == 77
        np.testing.assert_allclose(pop.posterior.sum(1), 1.0)
        for law in LAWS:
            e, arms = probabilities(-3, law, pop.states)
            assert e.min() > 0 and e.max() < 1
            assert 0 <= arms.min() and arms.max() <= 1
            if law == "zero":
                np.testing.assert_array_equal(arms[:, 0], arms[:, 1])
            if law == "constant":
                assert np.std(np.diff(arms, axis=1)) < 1.0e-10
            for ot in ("binary", "continuous", "rmst"):
                left = generate(-3, pop, law, ot, True)
                right = generate(-3, pop, law, ot, False)
                if ot == "binary":
                    np.testing.assert_allclose(left[-1], pop.posterior[60:] @ arms)
                np.testing.assert_array_equal(left[-1], right[-1])
                assert left[-1].shape == (17, 2)
                if law == "zero":
                    np.testing.assert_allclose(left[-1][:, 0], left[-1][:, 1])
                if law == "constant":
                    assert np.std(np.diff(left[-1], axis=1)) < 1.0e-10
