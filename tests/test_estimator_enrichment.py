"""Discovery is fitted to unlabeled text in context only."""

import numpy as np
import pytest

from oci.estimator_lab.enrichment import Enriched, fit
from oci.estimator_lab.phrases import Background, Reader
from scripts.estimator_lab.hints import alignment, histories


def test_study_enrichment_rotates_without_trait_names():
    n = 1500
    generic = [[{"text": "One background measurement.", "day_from_index": -12}]] * 100
    ref = Background.learn(generic)
    rec = histories(13912, n, 0.7, q=160, themes=5, clues=9, width=152, ragged=True)
    r = Enriched.fit(rec.notes[:n], ref, width=500)
    z = r.transform(rec.notes)
    recovered = alignment(rec.mean, z, n) ** 2
    assert np.mean(recovered) > 0.83
    assert np.isfinite(z).all() and np.max(abs(z)) <= 1
    alone = r.transform(rec.notes[n : n + 1])
    np.testing.assert_allclose(alone, z[n : n + 1], atol=1.0e-9)
    assert r.transform([]).shape[1] == z.shape[1]
    assert Enriched.fit(generic, ref) is None


def test_history_concatenation_preserves_document_statistics():
    x = [{"text": "The report. Other report 5.", "day_from_index": -1}]
    y = [{"text": "Other report. No concern.", "day_from_index": -2}]
    scan = Reader()
    s, a = scan(x)
    t, b = scan(y)
    merged, m = scan(y + x)
    np.testing.assert_array_equal(np.union1d(s, t), np.sort(merged))
    np.testing.assert_array_equal(
        np.unique(np.r_[s[a], t[b], np.intersect1d(s, t)]), np.sort(merged[m])
    )


def test_statistics_reference_and_constant_columns():
    x = np.zeros((80, 300))
    r = fit(x, np.full(300, 0.1))
    assert r.transform(x).shape == (80, 0)
    with pytest.raises(ValueError, match="background"):
        fit(x, np.zeros(300))
