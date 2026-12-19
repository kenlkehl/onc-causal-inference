from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from oci.note_learning.records import Histories
from oci.representation_lab.each_visit import Visits
from scripts.estimator_lab import partial_compare as pc
from scripts.estimator_lab import partial_export as pe
from scripts.estimator_lab import visibility


def test_replay_original_redactions():
    rng = np.random.default_rng(507)
    sizes = rng.integers(2, 60, 32)
    n = sizes.sum()
    days = -rng.integers(1, 365, n).astype(float)
    starts = np.r_[0, sizes.cumsum()]
    lengths = np.ones(n, dtype=int)
    ids = rng.permutation(len(sizes)) + 240
    docs = Histories(np.arange(n), np.arange(n + 1), days, starts)
    z = Visits(rng.normal(size=(n, 12)), days, lengths, starts)
    for k in visibility.SCENARIOS:
        keep = pe.keep_mask(z, ids, k)
        old = visibility.visible(docs, k, ids)
        np.testing.assert_array_equal(old.tokens, np.flatnonzero(keep))
    with pytest.raises(ValueError):
        pe.keep_mask(z, ids * 0, "short")
    with pytest.raises(ValueError):
        pe.keep_mask(z, ids, "missing")
    longer = Visits(z.features, days, 1000 * lengths, starts)
    a = pe.keep_mask(z, ids, "short")
    b = pe.keep_mask(longer, ids, "short")
    assert a.mean() > 0.95 and b.mean() < 0.1
    assert np.all(~b | a)


def test_forecasts_use_only_visible_query_and_study_data():
    rng = np.random.default_rng(741551)
    x = rng.normal(size=(145, 9))
    y = (x[:, 3] + rng.normal(size=len(x)) > 0).astype(float)
    train = Study(x, rng.integers(0, 2, len(x)), y, rng.normal(size=(20, 9)), "binary")
    queries = {k: {m: rng.normal(size=(23, 9)) for m in pe.METHODS} for k in pe.MODES}
    queries["fragment"]["notes"][0] = np.nan
    weights = network.load(Path("research_models/learned_history_large/regression.npz"))
    p = pc.forecast(train, queries, weights)
    assert len(p) == 15
    fixed = queries["fragment"]["notes"].copy()
    for d in queries.values():
        for v in d.values():
            v[:] = rng.normal(size=v.shape) * 800
    queries["fragment"]["notes"] = fixed
    train = replace(train, query=np.full_like(train.query, 0.07))
    again = pc.forecast(train, queries, weights)
    np.testing.assert_allclose(
        p["fragment_notes"], again["fragment_notes"], atol=1.0e-7
    )
    assert not np.allclose(p["full_notes"], again["full_notes"])
    queries["lag"]["identity"] = fixed[:-1]
    with pytest.raises(ValueError):
        pc.forecast(train, queries, weights)
