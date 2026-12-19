"""The hidden state and its documentation are separate random variables."""

import numpy as np
import pytest

from oci.estimator_lab.study import ENDPOINTS
from scripts.estimator_lab.oblique import simulate
from scripts.estimator_lab.report_panel import LAWS, N, cases, features, risks


def test_conditional_on_reading_equals_analytic_average():
    rng = np.random.default_rng(87)
    from itertools import product

    latent = np.array(list(product([-1.0, 1.0], repeat=8)))
    expected = rng.uniform(-0.95, 0.95, size=(20, 8))
    prob = np.prod((1.0 + latent[None, :, :] * expected[:, None, :]) * 0.5, axis=2)
    for law in LAWS:
        args = law, rng.permutation(8), 0.1, -0.19, 0.37, 0.15
        oracle = risks(latent, *args)
        np.testing.assert_allclose(risks(expected, *args), prob @ oracle, rtol=1e-12)
        assert 0.0 < oracle.min() and oracle.max() < 1.0


def test_reports_endpoints_and_unchanged_target():
    sample = simulate(3, N)
    for outcome in ENDPOINTS:
        for law in LAWS:
            a, y, t, u, e, h = cases(3, sample, outcome, law, 1)
            _, _, t0, u0, _, _ = cases(3, sample, outcome, law, 0)
            np.testing.assert_array_equal(t0, t)
            assert u == u0 and t.shape == (512, 2) and len(a) == len(y) == N and 0 < a.mean() < 1.0
            assert (e is None) == (h is None) == (outcome != "rmst")
            if law in ("zero", "constant"):
                assert np.ptp(t[:, 1] - t[:, 0]) < 1.0e-10
            if law == "zero":
                np.testing.assert_allclose(t[:, 0], t[:, 1])


def test_distinct_query_wording_layout():
    n = N + 1024
    x = np.arange(n)[:, None]
    source = {"default": x, "phrases": x * 2, "small": x * 2, "rows": np.arange(n), "whole": False}
    view = list(features(source, False, ["small"]))
    assert len(view) == 3
    for name, m, q, labels in view:
        assert len(m) == N and len(q) == len(labels) * 512 and labels[:2] == ["usual", "changed"]
        if name != "default":
            np.testing.assert_array_equal(q[-512:], q[-1024:-512])
    source["small"] = x * 4
    with pytest.raises(AssertionError):
        list(features(source, False, ["small"]))
