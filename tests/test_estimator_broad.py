"""Check versioned fitting, causal boundaries and predictor invariants."""

import dataclasses

import numpy as np
import pytest
import torch

from oci.estimator_lab import adaptive, experts, network
from oci.estimator_lab.study import Study
from scripts.estimator_lab import broad_data, broad_factual
from scripts.estimator_lab.factual import moments
from scripts.estimator_lab.fit import fit, gate, score


def make_study(endpoint="binary"):
    rng = np.random.default_rng(7012)
    n = 416
    x = rng.normal(size=(n + 43, 8))
    x[rng.random(x.shape) < 0.09] = np.nan
    x[:, 1] = np.sign(x[:, 1])
    a = rng.integers(0, 2, n)
    y = np.nan_to_num(x[:n, 1]) + 0.5 * a + rng.normal(size=n)
    if endpoint == "rmst":
        t = 0.7 * np.exp(y)
        c = np.minimum(rng.uniform(0.45, 1.35, n), 1.0)
        return Study(x[:n], a, 365 * np.minimum(t, c), x[n:], endpoint, t <= c, 365.0, 3)
    return Study(x[:n], a, y > 0 if endpoint == "binary" else y, x[n:], endpoint, embedded=3)


def test_broad_data_contains_only_independent_observations():
    assert len(broad_factual.fingerprint()) == 64
    observed = set()
    for j in range(11):
        e = broad_data.generate(j, query=65)
        b = broad_data.generate(j, query=65)
        assert set(e.__slots__) == {"context", "assigned", "response"}
        s = e.context
        observed.add(s.outcome)
        assert len(s.query) == 65 and len(e.assigned) == len(e.response) == 65
        np.testing.assert_equal(s.x, b.context.x)
        np.testing.assert_equal(e.response, b.response)
        assert set(e.assigned) == {0, 1}
        if s.outcome != "continuous":
            assert np.all((e.response >= 0) & (e.response <= s.unit))
    assert observed == {"binary", "continuous", "rmst"}


@pytest.mark.parametrize("endpoint", ["binary", "continuous", "rmst"])
def test_other_query_patients_cannot_affect_estimator(endpoint):
    s = make_study(endpoint)
    initial = adaptive.candidates(s, triples=6)
    subset = dataclasses.replace(s, query=np.vstack([s.query[:1], np.full((2, 8), -82)]))
    other = adaptive.candidates(subset, triples=6)
    np.testing.assert_allclose(initial.features, other.features, atol=1e-7)
    np.testing.assert_allclose(initial.output[:1], other.output[:1], atol=1e-6)
    assert initial.scanned[2] == 56
    assert initial.output.shape == (len(s.query), 2, len(adaptive.NAMES))
    assert all(initial.support)
    if endpoint != "continuous":
        assert initial.output.min() >= 0 and initial.output.max() <= s.unit


def test_reject_insufficient_arm():
    s = make_study()
    with pytest.raises(ValueError, match="five observations"):
        adaptive.candidates(dataclasses.replace(s, a=np.arange(s.n) < 4))


@pytest.mark.parametrize(
    "version,names,estimator",
    [
        ("arm_mixer_v1", experts.NAMES, experts.predict_all),
        ("arm_mixer_v2", adaptive.NAMES, adaptive.candidates),
    ],
)
def test_factual_fitting_and_inference_use_same_order(tmp_path, version, names, estimator):
    s = make_study()
    b = estimator(s)
    rng = np.random.default_rng(299)
    g, c = moments(b, s, rng.integers(0, 2, len(s.query)), rng.integers(0, 2, len(s.query)))
    k = len(names)
    d = len(b.features)
    assert g.shape == (2, 2, 2 * k, 2 * k)
    assert c.shape == (2, 2, 2 * k)
    x = torch.tensor(rng.normal(size=(20, d)), dtype=torch.float32)
    gram = torch.tensor(g, dtype=x.dtype).expand(20, -1, -1, -1, -1)
    rhs = torch.tensor(c, dtype=x.dtype).expand(20, -1, -1, -1)
    net, _, _ = fit(
        x, gram, rhs, torch.arange(14), torch.arange(14, 20), torch.ones(2, 2), 199, (), 3
    )
    w = gate(x, net)
    assert w.shape == (20, 4, k)
    assert score(w, gram, rhs).shape == (20, 2, 2)
    state = {
        "format": version,
        "names": np.array(names),
        "center": np.zeros(d),
        "sd": np.ones(d),
        "count": 1,
        "layers0": 1,
        "W0_0": net[0].weight.detach().numpy().T,
        "b0_0": net[0].bias.detach().numpy(),
    }
    path = tmp_path / "ok.npz"
    np.savez(path, **state)
    model = network.load(path)
    out = network.predict(s, model, diagnostics=True)
    assert out["order"] == names
    z = torch.tensor(b.features.clip(-4, 4), dtype=x.dtype)
    np.testing.assert_allclose(out["weights"], gate(z[None], net)[0].detach().numpy(), atol=1e-6)
    assert np.isfinite(out["cate"]).all()
    assert out["ate"] == pytest.approx((out["mu1"] - out["mu0"]).mean())
    state["names"] = state["names"][::-1]
    np.savez(path, **state)
    with pytest.raises(ValueError, match="order"):
        network.load(path)
