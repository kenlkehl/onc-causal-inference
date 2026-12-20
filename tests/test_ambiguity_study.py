import numpy as np
import pytest

from scripts.estimator_lab import ambiguity_study as study


def test_outcomes_and_assignment():
    x = np.random.default_rng(789).normal(size=(500, 7))
    labels = [study.fresh(19, x, key, 410) for key in study.CHANGES]
    for a, y, t in labels:
        assert np.array_equal(a, labels[0][0])
        assert t.shape == (90, 2)
        assert t.min() > 0 and t.max() < 1
        assert set(y) == {0.0, 1.0}
        np.testing.assert_allclose(t.mean(1), labels[0][2].mean(1))
    differences = [t[:, 1] - t[:, 0] for _, _, t in labels]
    np.testing.assert_allclose(differences[0], 0.0)
    assert differences[1].std() < 1e-12
    np.testing.assert_allclose(abs(differences[2]), 0.05)
    assert not np.allclose(differences[2], differences[3])
    assert len(np.unique(differences[-1])) > 80
    with pytest.raises(ValueError):
        study.fresh(20, x, "unknown", 410)


def test_reduced_run(monkeypatch):
    old = study.source.make_population
    monkeypatch.setattr(study.source, "SAMPLES", (160, 380))
    monkeypatch.setattr(study.source, "WIDTH", 6)
    monkeypatch.setattr(
        study.source,
        "make_population",
        lambda i, kind: old(i, kind, p=6, m=1024, n=380, q=75),
    )
    spec = study.identity("cpu")
    for i in [1, 19]:
        block = {"spec": spec, "scores": study.simulate(i, "cpu")}
        study.verify(block, spec, i)
        block["scores"].pop()
        with pytest.raises(ValueError):
            study.verify(block, spec, i)
