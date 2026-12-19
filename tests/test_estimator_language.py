"""Controls for recording shift and portable text predictions."""

import numpy as np
import pytest

from oci.estimator_lab.clauses import clauses, compile_clauses
from oci.estimator_lab.meaning import anchors, polarity
from oci.estimator_lab.tokens import tokenize
from scripts.estimator_lab.coverage import remove_summary, variants, writer
from scripts.estimator_lab.language_shift import alter, catalogue


def rows(s):
    return [{"text": s, "day_from_index": -19}]


def test_synthetic_rewrite_does_not_fill_an_unmentioned_assessment():
    lookup = catalogue(
        [{"name": "brca2_mutation", "definition": "1 = Cue observed. 0 = Cue missing."}]
    )
    counts = np.zeros((2, 1), int)
    text = rows("Documented findings: Cue observed.\nUnrelated sentence.")
    changes = dict(alter(text, np.random.default_rng(15), lookup, True, counts))
    assert all(v[0]["text"].strip() == "Unrelated sentence." for v in changes.values())
    assert counts.sum() == 0
    changes = dict(
        alter(
            rows("Initial line. Cue observed. Cue observed."),
            np.random.default_rng(15),
            lookup,
            True,
            counts,
        )
    )
    assert counts[:, 0].tolist() == [2, 1]
    assert changes["omit"][0]["text"].strip() == "Initial line."
    assert changes["single"][0]["text"].upper().count("BRCA2") == 1
    assert len(list(variants(text, 47))) == 5
    assert "Cue observed" not in remove_summary(text)[0]["text"]


def test_deterministic_writer():
    data = {"kind": "patient_mixture_v1", "seed": 20261211, "gemma_share": 0.5}
    result = [writer(data, i) for i in range(100)]
    assert 30 < result.count("gemma") < 70
    assert result == [writer(data, i) for i in range(100)]


def test_clauses_use_context_only():
    left = clauses(rows("The opaque mass. Nothing remarkable."))
    right = clauses(rows("Finding negative. Nothing remarkable."))
    context = [left, right] * 10
    seen = clauses(rows("The opaque mass. New phrasing."))
    novel = clauses(rows("A new detail. Two lines."))
    keys = np.unique(
        tokenize(rows("the opaque mass finding negative new phrasing a new detail two lines"))[0][0]
    )
    w = np.ones(len(keys))
    x, a, k, _ = compile_clauses(context + [seen], 20, keys, w)
    y, b, l, _ = compile_clauses(context + [seen, novel], 20, keys, w)
    assert k == l and x == y[: len(x)]
    np.testing.assert_equal(a.toarray(), b[:21, : len(x)].toarray())
    assert b[:20, k:].nnz == 0
    with pytest.raises(ValueError):
        clauses([{"text": "later", "day_from_index": 1}])


def test_generic_polarity_requires_paired_prompts():
    items = anchors()
    d = np.zeros((len(items), 4))
    d[::2, 0] = 1
    d[1::2, 0] = -1
    mean, beta = polarity(d)
    assert np.all(((d - mean) @ beta)[::2] > 0.9)
    with pytest.raises(ValueError):
        polarity(d[:-1])
