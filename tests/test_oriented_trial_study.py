import numpy as np
import pytest

from scripts.estimator_lab import oriented_trial as study


def test_matched_new_laws():
    rng = np.random.default_rng(8848)
    x = rng.normal(size=(525, 7))
    out = {law: study.additional(44, x, law, 400) for law in study.ALTERNATIVES}
    for law, (a, y, mu) in out.items():
        assert set(y) == {0.0, 1.0} and np.array_equal(a, out["zero"][0])
        assert mu.shape == (125, 2) and mu.min() > 0 and mu.max() < 1
        d = mu[:, 1] - mu[:, 0]
        if law == "ratio":
            ell = np.log(mu / (1.0 - mu))
            assert np.ptp(ell[:, 1] - ell[:, 0]) < 1e-12
            assert d.std() > 0.002
        elif law in ("zero", "common"):
            assert d.std() < 1e-12
        else:
            assert d.std() > 0.004


def test_blinded_pilot_and_checks(monkeypatch):
    make = study.source.make_population
    monkeypatch.setattr(
        study.source,
        "make_population",
        lambda i, kind: make(i, kind, m=512, p=8, n=160, q=50),
    )
    monkeypatch.setattr(study, "SIZES", (160,))
    spec = study.identities("cpu")
    for i in (20, 40):
        data = {"spec": spec, "rows": study.run_population(i, "cpu")}
        study.verify(data, i, spec)
        data["rows"][0]["n"] = 10
        with pytest.raises(ValueError):
            study.verify(data, i, spec)
