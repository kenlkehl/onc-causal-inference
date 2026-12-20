import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logit

from scripts.estimator_lab import risk_experiment as testbed
from scripts.estimator_lab import risk_profiles as sim


@pytest.mark.parametrize("i", [0, 1, 7, 11])
def test_matched_effects_identical_patients(i):
    x = sim.artificial(i, total=1100, query=87)
    s = sim.population(x, 1100, i, clinical=False, large=i % 2)
    for law in sim.LAWS:
        a, y, t, q, e = s.observations(law, "observed", s.n)
        b, v, w, p, h = s.observations(law, "random", s.n)
        np.testing.assert_array_equal(t, w)
        np.testing.assert_array_equal(p, q)
        assert e.mean() == pytest.approx(h.mean())
        np.testing.assert_array_equal(y[a == b], v[a == b])
        tiny = s.observations(law, "observed", 512)
        for sub, full in zip(tiny, (a, y, t, q, e), strict=True):
            np.testing.assert_array_equal(sub, full[:512])
        u = np.vstack([t, q])
        delta = np.diff(u, axis=1).ravel()
        assert delta[: s.n].mean() == pytest.approx(
            0 if law == "zero" else s.sign * s.amount
        )
        assert (delta.std() < 1e-10) == (law in ("zero", "additive"))
        if law == "odds":
            assert np.ptp(np.diff(logit(u))) < 1.0e-9
        if law == "relative":
            assert np.ptp(u[:, 0] / u[:, 1]) < 1.0e-9
        if law == "complement":
            assert np.ptp((1 - u[:, 0]) / (1 - u[:, 1])) < 1.0e-9


def test_query_changes_do_not_affect_context():
    x = sim.artificial(5, total=1200, query=32)
    s = sim.population(x, 1200, 5, clinical=False, large=True)
    x[1200:] = x[:32]
    alt = sim.population(x, 1200, 5, clinical=False, large=True)
    for law in sim.LAWS:
        args = law, "observed", 1200
        a, y, t, _, e = s.observations(*args)
        aa, yy, tt, _, ee = alt.observations(*args)
        np.testing.assert_array_equal([a, y, e], [aa, yy, ee])
        np.testing.assert_array_equal(t, tt)
    with pytest.raises(ValueError):
        sim.factors(np.ones_like(x), 1200, np.random.default_rng(1))


def test_every_cell():
    assert len(list(testbed.cases("formula", 2))) == 54
    assert len(list(testbed.cases("clinical", 1))) == 36
    assert len(testbed.readers("clinical")) == 8


def test_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(sim, "PANELS", 2)
    monkeypatch.setattr(sim, "SIZES", (432,))
    monkeypatch.setattr(sim, "LAWS", ("additive", "zero", "single"))
    original = sim.artificial
    monkeypatch.setattr(sim, "artificial", lambda i: original(i, total=432, query=35))

    def fake_fit(s, model):
        assert s.x.shape == (432, 24) and s.query.shape == (35, 24)
        return {name: np.ones((35, 2)) * 0.5 for name in testbed.METHODS}, {
            key: 0.25 for key in testbed.risk_shape.FAMILIES
        }

    monkeypatch.setattr(testbed.risk_shape, "predict", fake_fit)
    a = SimpleNamespace(
        panel="formula",
        out=tmp_path,
        frozen=None,
        model=Path("research_models/learned_history_large/regression.npz"),
        report=None,
        indices=[0, 1],
    )
    spec = testbed.key(a)
    a.frozen = testbed.extra_panel.checksum(spec)
    testbed.experiment(a)
    testbed.experiment(a)
    data, detail = testbed.parse(a)
    assert len(data) == 84 and len(detail) == 12
    a.report = tmp_path / "summary"
    testbed.experiment(a)
    assert (a.report / "omit.csv").is_file()
    item = next((tmp_path / "draws").rglob("*.json"))
    doc = json.loads(item.read_text())
    doc["scores"]["reference"]["dmse"] = 12345
    item.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="errors"):
        testbed.parse(a)
    a.frozen = "different"
    with pytest.raises(ValueError, match="frozen"):
        testbed.key(a)
