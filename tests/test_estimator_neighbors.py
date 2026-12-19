import numpy as np
import pytest

from oci.estimator_lab.neighbors import (
    affinity,
    constrain,
    evidence,
    influence,
    layout,
    nearest,
)


def test_conditional_neighbors():
    a = affinity([[50, 40, 1], [40, 50, 0], [1, 0, 50]], 100)
    assert np.max(np.abs(a.diagonal())) == 0.0
    assert a[0, 1] > 0 and a[0, 2] < 0
    with pytest.raises(ValueError):
        affinity([[100, 4], [1, 30]], 100)
    with pytest.raises(ValueError):
        nearest(np.array([[0, np.inf]]))
    z = np.array([[0.1, 0.5, -0.3], [0.2, 0.1, 0.4]])
    cols, s = nearest(z, count=1)
    np.testing.assert_array_equal(cols, [[1], [2]])
    np.testing.assert_allclose(s, [[0.5], [0.4]])


def test_one_sentence_is_not_two_measurements():
    association = np.ones((3, 3))
    np.fill_diagonal(association, 0)
    cols = np.array([[1, 2], [0, 2], [2, 0]])
    a = np.array([[0.3, 0.6], [0.4, 0.2], [0.8, 0.1]])
    # First observation is alone. The second only sees the third.
    y = influence(np.array([0, 1, 1]), cols, a, 2, association)
    np.testing.assert_allclose(y, [[0, 0], [0.8, 0.1], [0.4, 0.2]], atol=1e-8)


def test_cannot_override_an_exact_report():
    m = np.array([[1, 0], [0, 1], [1, 0]])
    f = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    y = constrain(np.ones_like(f), f, m)
    np.testing.assert_allclose(y, [[1.0, 1.0, 0.0], [0.5, 1.0, 0.5]])


def test_every_patient_stands_alone():
    names = ["high", "low", "steady"]
    rows = [[["high", "new"], ["steady"]], [["new", "low"]]]
    aff = affinity([[50, 1, 40], [1, 50, 0], [40, 0, 50]], 100)
    exact = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    g = np.array([[1, 0], [1, 0], [0, 1]])

    def compare(rows, base):
        owners, which, text, unknown, idx, sim, known = layout(names, rows)
        assert unknown == ["new"]
        idx[3], sim[3] = nearest(np.array([[0.2, 0.3, 0.6]]))
        return next(evidence(owners, which, idx[text], sim[text], known, base, g, aff))

    out = compare(rows, exact)
    for j in range(2):
        np.testing.assert_allclose(out[[j]], compare(rows[j : j + 1], exact[[j]]))
    np.testing.assert_allclose(out[0], exact[0])
    assert out[1, 2] > 0 and out[1, 0] == 0


def test_document_reader_uses_existing_context_only():
    from oci.estimator_lab.neighbors import DocumentFactors
    from scripts.estimator_lab.oblique import simulate

    class Frozen:
        def __call__(self, items):
            # A deterministic, ignorant embedding exercises projection
            # and isolation without downloading pretrained weights.
            import hashlib

            return (
                np.array(
                    [
                        np.frombuffer(hashlib.sha256(s.encode()).digest(), dtype=np.uint8).astype(
                            float
                        )
                        - 127.5
                        for s in items
                    ]
                )
                / 410.0
            )

    pop = simulate(2, 1100, 8)
    fitted = DocumentFactors.fit(pop.context, encoder=Frozen())
    assert fitted is not None
    baseline = fitted.fitted.copy()
    terms = list(fitted.names)
    q = [pop.changed[0], pop.usual[1], None, pop.changed[3]]
    a = fitted.transform(q)
    for j in range(len(q)):
        np.testing.assert_allclose(a[j : j + 1], fitted.transform([q[j]]), atol=1.0e-6)
    np.testing.assert_allclose(fitted.fitted, baseline)
    assert terms == fitted.names and a.shape == (4, baseline.shape[1])
    assert np.isfinite(a).all()
    with pytest.raises(ValueError, match="pretreatment"):
        fitted.transform([[{"day_from_index": 2, "text": "leak"}]])
