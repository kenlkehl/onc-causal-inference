import numpy as np
import pytest

from oci.estimator_lab.study import Study
from oci.representation_lab import geometry
from scripts.estimator_lab.scramble_axes import fixed_rotation


@pytest.mark.parametrize("law", ["normal", "discrete", "mixture"])
def test_separation_and_principal_directions(law):
    rng = np.random.default_rng(64012)
    x = rng.normal(size=(4096, 6))
    if law != "normal":
        n = 6 if law == "discrete" else 3
        x[:, :n] = np.sign(x[:, :n]) + 0.14 * rng.normal(size=(len(x), n))
    x *= np.arange(1, 7)
    rotated = x @ fixed_rotation(6, 4918)
    before = geometry.fit(x)
    after = geometry.fit(rotated)
    if law == "normal":
        assert after.fraction == 0.0
    elif law == "discrete":
        assert after.fraction == 1.0
    else:
        assert 0.25 <= after.fraction <= 0.75
    np.testing.assert_allclose(
        np.abs(before.apply(x, "principal")),
        np.abs(after.apply(rotated, "principal")),
        rtol=1e-6,
        atol=1e-6,
    )
    assert after.accepted.sum() == before.accepted.sum()
    assert np.linalg.matrix_rank(after.directions) == x.shape[1]
    result = after.apply(rotated, "partial")
    restored = result @ np.linalg.inv(after.directions) + after.center
    np.testing.assert_allclose(restored, rotated, atol=1e-8)


def test_preserve_structured_part_and_no_dependence_on_other_queries():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(500, 9))
    a = rng.integers(0, 2, size=500)
    y = rng.normal(size=500)
    q = rng.normal(size=(12, 9))
    study = Study(x, a, y, q, "continuous", embedded=6)
    other = Study(x, 1 - a, 3 * y, q[:1], "continuous", embedded=6)
    shape = geometry.fit(x[:, -6:])
    for name in ["principal", "partial", "union"]:
        measured = shape.study(study, name)
        check = shape.study(other, name)
        np.testing.assert_array_equal(measured.x[:, :3], x[:, :3])
        np.testing.assert_allclose(measured.query[:1], check.query)
        np.testing.assert_allclose(measured.x, check.x)
        assert measured.embedded == (6 if name == "union" else 0)
        assert measured.x.shape[1] == (15 if name == "union" else 9)
    with pytest.raises(ValueError):
        geometry.fit(np.zeros((500, 6)))


def test_mixing_behavior():
    a, b = np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])
    np.testing.assert_allclose(geometry.average(a, b, 0.3), [[0.3, 0.7]])
    with pytest.raises(ValueError):
        geometry.average(a, b, 1.1)


def test_expected_labels_and_completeness():
    from oci.estimator_lab.study import ENDPOINTS
    from scripts.estimator_lab import dense500, shape_study

    raw = {k: 1.0 for k in ("dvar", "cvar", "tvar")}
    scores = {a: raw for a in shape_study.ARMS}
    trials = [
        {"ot": ot, "law": l, "scores": scores}
        for ot in ENDPOINTS
        for l in dense500.LAWS
    ]
    block = {"design": 2, "protocol": {}, "trials": trials}
    assert shape_study.validated(block, {}, 2) == block
    trials[0] = trials[-1]
    with pytest.raises(ValueError):
        shape_study.validated(block, {}, 2)
