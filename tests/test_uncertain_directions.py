from dataclasses import replace

import numpy as np
import pytest

from oci.estimator_lab import adaptive
from oci.estimator_lab.study import Study
from oci.representation_lab import uncertain_axes as axes
from scripts.estimator_lab import dense500
from scripts.estimator_lab import uncertain_directions as experiment


@pytest.mark.parametrize("i", [0, 10])
def test_matches_archived_rotation(i):
    _, meta, x = dense500.population(i, d=69, q=20)
    original = x["measured"][0]
    raw = experiment.replay_rotation(i, original, meta)
    np.testing.assert_allclose(
        raw[:24] @ raw[:24].T, original[:24] @ original[:24].T, atol=1.0e-10
    )
    n = meta["n"]
    design = axes.Design.fit(raw[:n])
    h, z, tail = design.blocks(raw)
    prior = {"design": i, "trials": [meta]}
    experiment.same_shape(prior, i, meta, x["rotated"][0], h)
    assert np.isfinite(z).all() and np.isfinite(tail).all()
    with pytest.raises(AssertionError):
        experiment.same_shape(prior, i, meta, x["rotated"][0], h[::-1])


def test_rejects_missing_or_changed_reference():
    stats = dict.fromkeys(("cmse", "tvar", "cvar", "dvar"), 0.056)
    src = {k: stats for k in axes.MODELS}
    experiment.verify(src, stats)
    for broken in [
        {"reference": dict(stats, cmse=0.012)},
        {"combined": dict(stats, tvar=0.3)},
        {"other": stats},
    ]:
        with pytest.raises(ValueError):
            experiment.verify(src | broken, stats)


def test_anchor_average_is_identical_with_compressed_bank(monkeypatch):
    rng = np.random.default_rng(790100)
    from oci.estimator_lab.experts import Predictions

    n = 700
    s = Study(
        rng.normal(size=(n, 6)),
        rng.integers(0, 2, n),
        rng.normal(size=n),
        rng.normal(size=(4, 6)),
        "continuous",
        embedded=6,
    )
    m = len(adaptive.NAMES)
    w = rng.random(size=(4, m))
    w /= w.sum(axis=1, keepdims=True)
    monkeypatch.setattr(axes.network, "channel_weights", lambda *args: w)
    bank = Predictions(
        np.ones(8),
        rng.normal(size=(4, 2, m)),
        rng.normal(size=(512, 2, m)),
        (True, True),
        (),
    )
    raw, ids = axes.anchor_bank(s, {"names": adaptive.NAMES}, bank)
    compact, other = axes.anchor_bank(
        s,
        {"names": adaptive.NAMES},
        replace(bank, anchors=bank.anchors.mean(axis=0, keepdims=True)),
    )
    np.testing.assert_allclose(raw, compact)
    np.testing.assert_array_equal(ids, other)
    assert len(other) == 512 and other[-1] == n - 1
