import numpy as np

from scripts.estimator_lab.scramble_axes import SEEDS, fixed_rotation, scramble


def test_blind_coordinate_intervention_preserves_all_patient_information():
    x = np.random.default_rng(2).normal(size=(45, 80))
    separate = scramble(x[:20])
    for j, (key, y) in enumerate(scramble(x).items()):
        np.testing.assert_allclose(y[:20], separate[key], atol=1.0e-12)
        np.testing.assert_allclose(y @ fixed_rotation(80, SEEDS[j]).T, x, atol=1.0e-12)
        np.testing.assert_allclose(y @ y.T, x @ x.T, atol=1.0e-12)
        assert np.max(np.abs(y - x)) > 1.0
