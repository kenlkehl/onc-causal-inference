from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from oci.representation_lab import local_support as guard


def test_leave_one_out_identity_with_missing_values_and_rescaling():
    rng = np.random.default_rng(8453)
    x = rng.normal(size=(120, 9))
    x[rng.random(size=x.shape) < 0.2] = np.nan
    peak, support = guard.concentration(x)
    before = np.nansum((x - np.nanmean(x, axis=0)) ** 2, axis=0)
    after = []
    for j in range(len(x)):
        remain = np.delete(x, j, axis=0)
        after.append(np.nansum((remain - np.nanmean(remain, 0)) ** 2, 0))
    np.testing.assert_allclose(peak, 1.0 - np.min(after, 0) / before, atol=2.0e-14)
    for variant in [x[::-1], x * 1.0e-111, 1.5 - x * 1.0e4]:
        a, b = guard.concentration(variant)
        np.testing.assert_allclose(a, peak)
        np.testing.assert_allclose(b, support)
    assert np.all((support >= 1) & (support <= np.isfinite(x).sum(0)))


def test_minority_signals_and_individual_patient_signatures():
    x = np.arange(80)[:, None] < np.arange(6)
    np.testing.assert_array_equal(
        guard.select(x, "guarded"), [False, False, False, False, True, True]
    )
    np.testing.assert_array_equal(guard.select(np.eye(80) - 1 / 80, "guarded"), False)
    v = np.column_stack([np.full(80, 0.3), np.full(80, np.nan), np.nan * np.ones(80)])
    v[1, 2] = 42.0
    peak, support = guard.concentration(v)
    np.testing.assert_array_equal(peak, 1.0)
    np.testing.assert_array_equal(support, 0.0)
    assert guard.rank_limit(64, 80) == 8
    assert guard.rank_limit(64, 4096) == 64
    assert not len(guard.select(np.empty((80, 0)), "guarded"))


def test_only_local_context_affects_selection():
    n = 80
    x = (np.arange(n)[:, None] < np.array([1, 1, 4, 2, 8, 2, 1])).astype(float)
    info = {"shared_columns": 2, "local_columns": 3, "local_status": "active"}
    q = 1.0e6 * np.ones((19, x.shape[1]))
    c, t, d = guard.screen(x, q, info, "guarded")
    np.testing.assert_array_equal(c, x[:, [0, 1, 2, 4, 5, 6]])
    np.testing.assert_array_equal(t, q[:, [0, 1, 2, 4, 5, 6]])
    assert d["local_columns"] == 2
    assert d["local_support"]["removed"] == 1
    assert info["local_columns"] == 3
    alt, _, new = guard.screen(x, q[:3] * 0.1, info, "guarded")
    np.testing.assert_array_equal(c, alt)
    assert d == new
    old, _, original = guard.screen(x, q, info, "original")
    assert old is x
    assert original["local_columns"] == 3
    shared, _, ds = guard.screen(x, q, info, "shared")
    assert ds["local_status"] == "disabled"
    np.testing.assert_array_equal(shared, x[:, [0, 1, 5, 6]])
    with pytest.raises(ValueError):
        guard.screen(x, q, info, "unknown")


def test_compact_mode_obeys_context_and_preserves_query_data():
    @dataclass
    class State:
        rank: int
        max_adaptation: int

    @dataclass
    class Fake:
        history: State

        def read(self, context, query):
            r = self.history.rank
            return (
                np.ones((len(context), 2 + r)),
                np.arange(len(query) * (2 + r)).reshape(len(query), -1),
                {"shared_columns": 2, "local_columns": r, "local_status": "active"},
            )

    fit = Fake(State(64, 4096))
    view = guard.CheckedReader(fit, "compact")
    records = [[{"text": "test", "day_from_index": -1}]] * 65 + [[]] * 4
    c, q, info = view.read(records, [[]] * 5)
    assert c.shape == (69, 2) and q.shape == (5, 2)
    assert fit.history.rank == 64 and info["local_support"]["input_columns"] == 8
    assert info["local_status"] == "insufficient_support"
    with pytest.raises(ValueError):
        guard.attach(SimpleNamespace(reader=fit), "compact")
