import numpy as np
import pytest
from scipy.sparse import csr_matrix

from oci.note_learning.records import Histories
from oci.representation_lab.repeated import Panel, fit, measurement_noise
from scripts.estimator_lab.repeated import views


def test_measurement_noise_is_sample_covariance_of_averages():
    r = np.random.default_rng(134)
    docs = [r.normal(size=(j, 5)) for j in (2, 3, 8, 13)]
    ptr = np.r_[0, np.cumsum([len(x) for x in docs])]
    expected = np.mean([np.cov(x, rowvar=False) / len(x) for x in docs], axis=0)
    actual = measurement_noise(np.vstack(docs), ptr)
    np.testing.assert_allclose(expected, actual)
    with pytest.raises(ValueError):
        measurement_noise(np.vstack(docs), np.r_[0, 1, ptr[1:]])


def test_distinct_document_pair_identity():
    r = np.random.default_rng(1905)
    docs = [r.normal(size=(j, 4)) for j in (3, 4, 6, 7, 8, 9)]
    ptr = np.r_[0, np.cumsum([len(x) for x in docs])]
    raw = np.vstack(docs)
    x = np.stack([g.mean(0) for g in docs])
    n = len(x)
    observed = np.cov(x, rowvar=False) - measurement_noise(raw, ptr)
    pair = np.mean(
        [
            np.mean(
                [
                    np.outer(a, b)
                    for i, a in enumerate(g)
                    for j, b in enumerate(g)
                    if i != j
                ],
                axis=0,
            )
            for g in docs
        ],
        axis=0,
    )
    independent = np.mean(
        [np.outer(x[i], x[j]) for i in range(n) for j in range(n) if i != j], axis=0
    )
    np.testing.assert_allclose(observed, pair - independent, atol=1.0e-14)


def test_tokens_count_once_per_note_and_no_unseen_tokens():
    data = Histories(
        np.array([2, 3, 2, 4, 3, 5]),
        np.array([0, 3, 4, 6]),
        np.array([-2, -1, -3]),
        np.array([0, 2, 3]),
    )
    panel = Panel.from_notes(data, 6)
    np.testing.assert_array_equal(
        panel.mean(), [[0, 0, 0.5, 0.5, 0.5, 0], [0, 0, 0, 1, 0, 1]]
    )
    with pytest.raises(ValueError):
        Panel.from_notes(data, 5)


def test_repeat_direction_removes_within_patient_measurement_noise():
    r = np.random.default_rng(622)
    n = 600
    target = r.choice([0, 1], n)
    data = r.integers(2, size=(4 * n, 7))
    data[:, 0] = np.repeat(target, 4)
    p = Panel(csr_matrix(data.astype("f")), np.arange(0, 4 * n + 1, 4))
    model = fit(p, rank=6)
    read, values = model.project(1)
    assert values[0] > 0.8 and values[1] < 0.25
    assert abs(np.corrcoef(read.encode(p.mean()).ravel(), target)[0, 1]) > 0.92


def test_new_rows_cannot_change_other_patients():
    r = np.random.default_rng(721)

    def notes(n):
        return Histories(
            r.integers(2, 32, size=8 * n),
            np.arange(0, 8 * n + 1, 2),
            -np.ones(4 * n),
            np.arange(0, 4 * n + 1, 4),
        )

    training = notes(100)
    test = notes(7)
    a, settings = views(training, test, 32, [4], span=8)
    test.tokens[:8] = 3
    b, after = views(training, test, 32, [4], span=8)
    assert settings == after
    for name in a:
        np.testing.assert_allclose(a[name][:100], b[name][:100])
        np.testing.assert_allclose(a[name][101:], b[name][101:])
        assert not np.allclose(a[name][100], b[name][100])
