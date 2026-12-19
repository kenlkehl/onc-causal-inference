"""Measurement discovery without a specified clinical variable or glossary."""

import numpy as np
import pytest
from scipy import sparse

from oci.estimator_lab.clauses import clauses
from oci.estimator_lab.quantize import Topics
from oci.estimator_lab.sentence_spectrum import Spectrum, scramble, whitening
from oci.estimator_lab.spans import FragmentFactors, Fragments, counts, sequence
from scripts.estimator_lab.hints import alignment
from scripts.estimator_lab.incidental import variation
from scripts.estimator_lab.oblique import simulate


def test_recurring_observation():
    # The preambles vary within a patient, the observation across patients.
    rows = [
        {
            f"{head} {obs} {end}"
            for head in ["at initial interview", "as related yesterday"]
            for end in ["by phone", "on arrival"]
        }
        for obs in ["rides alone", "needs help"]
    ] * 12
    learned = Fragments.fit(rows, minimum=0.10)
    assert learned.core("at initial interview needs help by phone") == "needs help"
    assert learned.core("new needs help wording") == "needs help"
    assert learned.core("novel phrasing") is None
    assert learned.project([set()]) == [set()]
    assert sequence("HOLD ... Patient’s 3 mg") == ("hold", "patient’s", "3", "mg")
    assert counts([{"a b c", "a b d"}, set()], 0.4, 2) == {
        ("a", "b"): 0.5,
        ("b", "c"): 0.5,
        ("b", "d"): 0.5,
    }
    with pytest.raises(ValueError):
        Fragments.fit(rows, maximum=1)
    assert FragmentFactors.fit([[]] * 32) is None


def test_varied_chart_reader():
    n = 1152
    pop = simulate(2, n, 48)
    rows = variation([clauses(patient) for patient in pop.context + pop.usual], 2)
    records = [[{"day_from_index": -25, "text": ". ".join(sorted(row)) + "."}] for row in rows]
    model = FragmentFactors.fit(records[:n])
    assert model is not None
    z = model.transform(records)
    assert np.mean(alignment(pop.estimate, z, n) ** 2) > 0.60
    np.testing.assert_allclose(z[-1:], model.transform(records[-1:]), atol=1e-8)
    s = model.reader.phrase("At intake, never seen before (clinic notes)", retain=True)
    assert s == "never seen before"
    with pytest.raises(ValueError, match="pretreatment"):
        model.transform([[{"text": "later", "day_from_index": 1}]])


def test_no_oriented_direction_without_evidence():
    x = sparse.csr_matrix(np.eye(40))
    z = np.ones((40, 3))
    assert Topics.fit(x, z) is None
    with pytest.raises(ValueError, match="constant"):
        Spectrum.fit(x, z)
    with pytest.raises(ValueError):
        Spectrum.fit(x * 0.5, z)
    with pytest.raises(ValueError):
        Topics.fit(x, z[:10])


def test_vector_measurement_context_and_projection():
    rng = np.random.default_rng(39920)
    n = 1536
    u = rng.binomial(1, 0.5, (n, 1))
    ids = rng.binomial(1, 0.11 + u * 0.78, (n, 6))
    hits = np.column_stack([ids, 1 - ids])
    x = sparse.csr_matrix(hits)
    z = np.eye(12)
    aug = sparse.hstack([x, np.zeros((n, 4))]).tocsr()
    extra = np.vstack([z, rng.normal(size=(4, 12))])
    for engine in (Spectrum, Topics):
        a = engine.fit(x, z)
        b = engine.fit(aug, extra)
        assert a is not None
        f = a.project(x, z)
        assert f.shape[1] and np.corrcoef(f[:, 0], u[:, 0])[0, 1] ** 2 > 0.5
        np.testing.assert_allclose(f, b.project(x, z), atol=1e-6)
        np.testing.assert_allclose(f[-1:], a.project(x[-1:], z), atol=1e-6)
        with pytest.raises(ValueError, match="different sentence"):
            b.project(x, z[:, :2])
    control = scramble(x, 783)
    for axis in (0, 1):
        np.testing.assert_array_equal(np.asarray(control.sum(axis)), np.asarray(x.sum(axis)))


def test_low_rank_whitener():
    z = np.random.default_rng(262).normal(size=(5, 20))
    p = np.full(5, 0.2)
    basis, weights = whitening(z, p, 0.3)
    w = z @ basis
    np.testing.assert_allclose((w.T * p) @ w, np.diag(weights), atol=1e-9)
