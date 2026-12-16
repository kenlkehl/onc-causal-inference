"""Unsealed text features must reproduce the context-only reference exactly."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from oci.evaluation import reference_cache as cache
from oci.evaluation.heldout_data import CohortInputs, HeldoutInputReader
from oci.evaluation.sealed_featurizers import TextStreamFeaturizer
from oci.evaluation.tiers import TierViolation
from tests.test_sealed_eval import write_export


@pytest.mark.parametrize("cap", [2, 7, 20_000])
def test_cached_tfidf_matches_sklearn_with_ties_and_unseen_terms(cap):
    # Lexically early query-only terms would alter tie-breaking if the cap
    # were fitted before restricting to the selected context.
    texts = [
        "aa " * 100,
        "dog cat ball cat",
        "Lion fox dog",
        "dog fox",
        "bird fox cat",
        "dog bird",
        "bat ball lion",
        "tiger cat lion",
        "other " * 90,
        "",
    ]
    counts = cache._count_text(texts)
    for rows in (np.array([3, 6, 2, 4, 1, 0, 8]), np.array([7, 5, 1, 6, 3, 4, 0])):
        for low in (1, 2):
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=low, max_features=cap, sublinear_tf=True)
            ref = vec.fit_transform([texts[i] for i in rows[:5]]), vec.transform([texts[i] for i in rows[5:]])
            for want, got in zip(ref, cache._tfidf(counts, rows, 5, low, cap), strict=True):
                for key in ("shape", "data", "indices", "indptr"):
                    np.testing.assert_array_equal(getattr(want, key), getattr(got, key))
    assert cache._tfidf(counts, np.array([9, 2]), 1, 1, cap) is None
    with pytest.raises(ValueError, match="pruning"):
        cache._tfidf(counts, np.array([0, 8, 1]), 2, 2, cap)


@pytest.mark.parametrize("cap", [257, 20_000])
def test_cached_tfidf_matches_float_vectorizer_at_dense_frequency_ties(cap):
    # More than 20,000 tied features and a lexically earlier query-only term.
    words = [f"token{j:05d}" for j in np.random.default_rng(2).permutation(10500)]
    texts = ["aaaa bbbb", " ".join(words), " ".join(words), " ".join(words[::3])]
    rows = np.array([1, 2, 3, 0])
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=cap, sublinear_tf=True)
    expected = v.fit_transform(texts[1:3]), v.transform([texts[3], texts[0]])
    actual = cache._tfidf(cache._count_text(texts), rows, 2, 2, cap)
    for want, got in zip(expected, actual, strict=True):
        assert want.shape[1] == cap
        for key in ("shape", "indices", "indptr", "data"):
            np.testing.assert_array_equal(getattr(want, key), getattr(got, key))


@pytest.mark.parametrize("empty_context", [False, True])
def test_prepared_features_keep_query_terms_out_of_context(empty_context):
    rng = np.random.default_rng(7)
    rows = rng.permutation(31)
    texts = [f"office visit day {i} ANC 3.5 blood test {i % 5}" for i in range(len(rows))]
    frame = pd.DataFrame(
        {
            "patient_id": [f"p{i}" for i in range(len(rows))],
            "clinical_text": texts,
            "notes": [[{"day_from_index": -1, "text": t}, {"day_from_index": -2, "text": "ANC 7"}] for t in texts],
            "labs": [[] for _ in rows],
            "vitals": [[] for _ in rows],
            "pros": [[] for _ in rows],
            "encounters": [[{"day_from_index": -4}] if i % 2 and not empty_context else [] for i in rows],
            "age": rng.normal(60, 10, size=len(rows)),
        }
    )
    inputs = CohortInputs(
        SimpleNamespace(context_ids=rows[:24]),
        frame.iloc[rows].reset_index(drop=True),
        np.arange(24) % 2,
        np.zeros(24),
        tabular_cols=("age",),
    )

    def compare():
        data = cache._observe(frame)
        data["numbers"] = json.loads(data["numbers"].tobytes())
        ordered = replace(inputs, patients=frame.iloc[rows].reset_index(drop=True))
        expected = TextStreamFeaturizer().featurize(ordered)
        got = cache._ObservedFeaturizer(data, rows).featurize(ordered)
        for a, b in zip(expected[:2], got[:2], strict=True):
            np.testing.assert_array_equal(a, b)
        return got[0]

    ctx = compare()
    frame.loc[rows[24:], "clinical_text"] = "aa " * 200
    frame.loc[rows[24:], "age"] = 300.0
    frame.at[rows[-1], "encounters"] = [{"day_from_index": -1}]
    np.testing.assert_array_equal(compare(), ctx)


def test_cache_reuses_only_identical_patient_order_and_checks_files(tmp_path, monkeypatch):
    root, data = tmp_path / "input", tmp_path / "features"
    write_export(root, root, "validation", corpora=2, draws=1, sizes=(12, 18))
    args = {"root": root, "arms": ["validation"], "cache": data, "code": "trial"}
    with pytest.raises(ValueError, match="unsealed"):
        cache.ReferenceReader(root, ["test_iid"], cache=data, code="trial")
    original = HeldoutInputReader(root, ["validation"])
    reader = cache.ReferenceReader(**args)
    first, _, other, _ = reader.cohorts()
    expected = TextStreamFeaturizer().featurize(original.inputs(first))
    observed = reader.inputs(first)
    np.testing.assert_array_equal(observed.X_ctx, expected[0])
    np.testing.assert_array_equal(observed.X_q, expected[1])
    assert all("oracle" not in k for k in reader.hashes)
    reader.inputs(other)
    assert len(reader._patients) == len(reader._tabular) == 1
    reader.freeze()
    assert not reader._patients and reader._observed_data is None
    second = cache.ReferenceReader(**reader.worker_args()[1])
    with monkeypatch.context() as patch:
        patch.setattr(cache, "_observe", lambda *a: pytest.fail("cache miss"))
        np.testing.assert_array_equal(second.inputs(first).X_ctx, expected[0])
    third = replace(first, context_ids=tuple(reversed(first.context_ids)))
    np.testing.assert_array_equal(
        second.inputs(third).X_ctx, TextStreamFeaturizer().featurize(original.inputs(third))[0]
    )
    assert len(list((data / "patients").glob("*.npz"))) == 2
    assert len(list((data / "cohorts").glob("*.npz"))) == 3
    for p in (data / "cohorts").glob("*.npz"):
        p.write_bytes(b"interrupted")
    with pytest.raises(ValueError, match="Damaged"):
        second.inputs(first)
    (data / "SEALED").touch()
    with pytest.raises(TierViolation):
        cache.ReferenceReader(**args)
