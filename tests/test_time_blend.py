from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from oci.estimator_lab import arrangement, network
from oci.estimator_lab.study import Study
from oci.representation_lab import curve_mixer
from oci.representation_lab import time_blend as blend
from scripts.estimator_lab import numeric_driver


def example(outcome="binary", source="notes", stream=0, embedded=0, no_time=False):
    g = np.random.default_rng(971102)
    n = 192
    z = g.normal(size=(n + 31, 0 if no_time else 8))
    left = g.normal(size=(len(z), 7))
    right = g.normal(size=(len(z), stream + embedded))
    a = g.integers(0, 2, n)
    y = g.normal(size=n) + 0.5 * left[:n, 2]
    event, horizon = None, None
    if outcome == "binary":
        y = (y > 0.0).astype(float)
    if outcome == "rmst":
        y = np.exp(y)
        event = np.ones_like(y)
        horizon = 1.25
    info = {
        "time_features": {
            "channels": z.shape[1] // 4,
            "columns": z.shape[1],
            "source": source,
        }
    }
    if stream:
        info["temporal_columns"] = stream
    base = np.column_stack([left, right])
    if source == "series":
        info["series_columns"] = 3
        offset = base.shape[1] - embedded
        x = np.column_stack((base[:, :offset], z, base[:, offset:]))
    else:
        x = np.column_stack([left, z, right])
    fit = Study(x[:n], a, y, x[n:], outcome, event, horizon, embedded)
    reference = replace(fit, x=base[:n], query=base[n:])
    return fit, info, reference, z[:n]


@pytest.mark.parametrize("source", ("notes", "series"))
@pytest.mark.parametrize("stream,embedded", [(0, 0), (5, 0), (4, 2), (0, 3)])
def test_removes_only_the_added_time_block(source, stream, embedded):
    s, detail, want, measure = example(source=source, stream=stream, embedded=embedded)
    got, z = blend.split(s, detail)
    np.testing.assert_array_equal(want.x, got.x)
    np.testing.assert_array_equal(want.query, got.query)
    np.testing.assert_array_equal(measure, z)
    assert got.embedded == embedded


def archived():
    return network.load(
        Path(__file__).resolve().parents[1]
        / "research_models/learned_history_large/regression.npz"
    )


@pytest.mark.parametrize("ot", ["binary", "continuous", "rmst"])
def test_active_matches_separate_fits_and_encodes_once(ot):
    s, info, base, z = example(ot)
    calls = []
    reg = archived()

    def build(**data):
        calls.append(data)
        return s, info

    wrapper = SimpleNamespace(study=build, model=reg)
    p = network.predict(base, reg)
    q = network.predict(s, reg)
    weight = curve_mixer.Support.fit(base.x, z).weight(base)
    got = blend.predict(wrapper, time_weight="adaptive")
    assert calls == [{}]
    assert got["time_weight"]["applied"] == pytest.approx(weight)
    for k in ("mu0", "mu1", "cate", "ate"):
        np.testing.assert_allclose(
            got[k], (1 - weight) * p[k] + weight * q[k], atol=1.0e-12
        )
    assert got["time_weight"]["base_ate"] == pytest.approx(p["ate"])
    assert got["time_weight"]["with_trajectories_ate"] == pytest.approx(q["ate"])


def test_fallback_does_not_duplicate_fit(monkeypatch):
    s, info, _, _ = example(no_time=True)
    est = SimpleNamespace(study=lambda **unused: (s, info), model=None)
    called = []

    def stub(study, model):
        called.append(study)
        return {"mu0": np.full(len(s.query), 0.3), "mu1": np.full(len(s.query), 0.6)}

    monkeypatch.setattr(network, "predict", stub)
    out = blend.predict(est, time_weight="0.75")
    assert len(called) == 1
    assert out["time_weight"]["applied"] == 0.0
    assert out["time_weight"]["cate_rms_change"] == 0.0


def test_spread_computes_each_order_first(monkeypatch):
    s, info, b, _ = example()
    est = SimpleNamespace(study=lambda **unused: (s, info), model=None)

    def fake(study, model):
        v = study.x[0, 0] + study.query[:, 0]
        return {"mu0": 0.3 * v, "mu1": 0.7 * v}

    monkeypatch.setattr(network, "predict", fake)
    out = blend.predict(
        est,
        order_repeats=4,
        time_weight=0.25,
        context_ids=[str(i) for i in range(s.n)],
        treatment=s.a,
    )

    def a(u, k):
        current = arrangement.permute(u, arrangement.columns(u)[0], k)
        p = fake(current, None)
        return p["mu1"] - p["mu0"]

    contrast = np.stack([0.75 * a(b, i) + 0.25 * a(s, i) for i in range(4)])
    np.testing.assert_allclose(out["cate"], contrast.mean(0))
    np.testing.assert_allclose(out["order_cate_sd"], contrast.std(0, ddof=1))
    assert out["order_ate_sd"] == pytest.approx(contrast.mean(1).std(ddof=1))


@pytest.mark.parametrize("bad", [-0.01, 1.9, "na", np.nan, True, np.inf, None])
def test_invalid_weights_rejected(bad):
    with pytest.raises(ValueError):
        blend.weight(bad)


def test_requires_timeline(monkeypatch, tmp_path):
    import scripts.estimator_lab.predict as cli

    monkeypatch.setattr(cli, "prepare", lambda *args, **kw: ({"notes": [[]]}, ["q"]))
    a = SimpleNamespace(
        context=None,
        query=None,
        out=tmp_path / "test",
        endpoint="binary",
        horizon=None,
        embedded=0,
        series_model=None,
        time_weight="adaptive",
    )
    with pytest.raises(ValueError, match="--time-features"):
        numeric_driver.infer(a)
    assert not a.out.exists()
