import numpy as np
import pytest

from scripts.estimator_lab.combine_learned import variants


def test_same_subspace_and_unseen_query_traces():
    rng = np.random.default_rng(7248)
    x = rng.standard_t(6, size=(340, 10))
    z = rng.laplace(size=(340, 9))
    first = variants(x, z, n=300, width=5)
    joint = first["learned_joint_ica"]
    assert joint.shape == (340, 15)
    assert first["learned_local"].shape == (340, 5)
    assert first["learned_joint"].shape == (340, 15)
    for raw, rot in [(x, joint[:, :10]), (z[:, :5], joint[:, 10:])]:
        np.testing.assert_allclose(rot[:300].mean(0), 0.0, atol=1.0e-8)
        np.testing.assert_allclose(
            rot[:300].T @ rot[:300] / 300.0, np.eye(rot.shape[1]), atol=1.0e-8
        )
        design = raw - raw[:300].mean(0)
        b = np.linalg.lstsq(design[:300], rot[:300], rcond=None)[0]
        np.testing.assert_allclose(design @ b, rot, atol=1.0e-8)
    z[-4:] *= 100
    x[-4:] += 23.0
    after = variants(x, z, n=300, width=5)
    for key in first:
        np.testing.assert_allclose(first[key][:-4], after[key][:-4], atol=1.0e-9)
    with pytest.raises(ValueError):
        variants(x, z[:200], n=100, width=6)


def test_redundant_input_directions_are_removed():
    rng = np.random.default_rng(2815)
    x = rng.normal(size=(100, 4))
    values = np.column_stack([x, x, x[:, 1]])
    z = variants(values, values, n=90, width=8)
    assert z["learned_joint_ica"].shape[1] == 8
