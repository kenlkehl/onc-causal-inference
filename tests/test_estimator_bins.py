"""Validation of signed and ranked calibration checks."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab.calibration_bins import groups, profiles, validate
from scripts.estimator_lab.metrics import score
from scripts.estimator_lab.ranked import tabulate
from scripts.estimator_lab.residual_notes import phrases, scrub


def test_ties_and_fractional_boundaries():
    assert np.allclose(groups([1, 1, 2], [3, 2, 0], 3), [[1, 2.5], [1, 2.5], [2, 0]])
    assert np.allclose(groups([1, 1, 2], [3, 2, 0], 2), [[1, 2.5], [5 / 3, 2.5 / 3]])
    assert np.allclose(groups([0.5, 0.5], [0, 1]), 0.5)
    with pytest.raises(ValueError):
        groups([1], [np.nan])


def test_arm_scores_and_curves():
    rng = np.random.default_rng(22)
    x = rng.normal(size=(384, 2))
    e = SimpleNamespace(
        unit=3.0,
        target=rng.normal(size=x.shape),
        study=SimpleNamespace(query=np.ones((len(x), 3)), outcome="continuous"),
    )
    p = profiles(x, e)
    validate(p, score(x, e))
    p["d"][-1][1] += 1.0
    with pytest.raises(ValueError):
        validate(p, score(x, e))


def test_resampling_pairs_all_deciles():
    f = pd.DataFrame(
        [
            {
                "ot": "binary",
                "view": "a",
                "component": "d",
                "decile": j,
                "block": i,
                "pred": i + j,
                "truth": i - j,
                "pred_relative": 2,
                "truth_relative": 2,
                "gap": 2 * j,
                "square": 4 * j * j,
            }
            for i in range(6)
            for j in range(1, 11)
            for _ in range(1 + i)
        ]
    )
    z = tabulate(f, draws=70)
    assert (z.studies == 21).all()
    np.testing.assert_allclose(z.gap, 2 * z.decile)
    np.testing.assert_allclose(z.rms, 2 * z.decile)
    np.testing.assert_allclose(z.pred_lo - z.decile, z.pred_lo[0] - 1)


def test_remove_whole_sentence_containing_either_form():
    terms = phrases([{"definition": "1 = Test shows progress. 0 = Test does not show progress."}])
    for mention in ["test shows progress", "TEST does not show   progress"]:
        original = {
            "day_from_index": -10,
            "text": f"History. On review {mention}, but also an incidental observation. Other sentence.",
        }
        rows, info = scrub([original], terms)
        assert rows[0]["text"] == "History.\nOther sentence."
        assert info == (1, 1, 1, 3)
        assert "incidental" in original["text"]
    with pytest.raises(ValueError):
        phrases([{"definition": "unknown"}])


def test_diagnostic_probe_cannot_fit_on_query_outcomes():
    from scipy import sparse

    from scripts.estimator_lab.remaining_probe import N, measure

    gen = np.random.default_rng(712)
    x = gen.integers(2, size=(N + 32, 24)).astype(float)
    y = x[:, [2, 5]]
    z, _ = measure(sparse.csr_matrix(x), y[:N])
    assert z.shape == (32, 2) and (np.mean((z - y[N:]) ** 2) < 0.01)
    with pytest.raises(ValueError, match="only context"):
        measure(sparse.csr_matrix(x), y)
