"""Test unlabeled vocabulary fitting and the independent clue scorer."""

from itertools import product

import numpy as np
import pytest

from oci.estimator_lab.incidence import Incidence, WordFactors, categorical_groups
from scripts.estimator_lab.hints import features, histories, match
from scripts.estimator_lab.hints_panel import surfaces


def test_no_query_vocabulary_or_new_labels():
    data = histories(127, 1100, 0.76, q=42, themes=4, clues=8, width=90)
    context, query = data.notes[:1100], data.notes[1100:]
    reader = WordFactors.fit(context, method="categorical")
    assert 3 <= reader.model.axes.shape[1] <= 9
    out = reader.transform(query)
    np.testing.assert_allclose(out, reader.transform(query[::-1])[::-1])
    np.testing.assert_allclose(out[0], reader.transform(query[:1])[0], atol=1.0e-12)
    modified = [dict(n, text="novelalias " + n["text"]) for n in query[0]]
    np.testing.assert_allclose(out[0], reader.transform([modified])[0], atol=1.0e-12)
    assert np.isnan(reader.transform([None])).all()
    with pytest.raises(ValueError):
        reader.transform([[{"text": "new", "day_from_index": 1}]])
    assert np.abs(out).max() <= 1.0
    assert match(data.truth[1100:], out).mean() > 0.6
    for name, x in features(data.notes, 1100, ["categorical"], cutoff=1.2):
        assert name == "categorical"
        np.testing.assert_allclose(x[1100:], out)


def test_empty_dimensions_and_exclusions():
    x = np.zeros((80, 4))
    x[::2, :2] = 1
    x[1::2, 2] = 1
    groups = categorical_groups(x)
    np.testing.assert_allclose(groups.sum(1), 1)
    assert (x @ groups <= 1).all()
    assert groups.shape[1] == 3
    for method in ["pca", "sparse", "smooth", "categorical"]:
        reader = Incidence.fit(np.zeros((48, 10)), method=method)
        assert reader.transform(np.zeros((5, 10))).shape == (5, 0)
    with pytest.raises(ValueError):
        reader.transform(np.zeros((5, 9)))
    with pytest.raises(ValueError):
        Incidence.fit(np.full((45, 5), 0.5))


def test_hidden_conditional_response_by_enumeration():
    x = np.asarray(list(product((-1.0, 1.0), repeat=6)))
    m = np.array([0.52, -0.8, 0.45, 0.07, 0.12, -0.51])
    prob = np.prod((1.0 + x * m) / 2.0, axis=1)
    for law in ("null", "constant", "one", "two", "three"):
        params = (law, 0.43, 0.2, -0.07, 0.03)
        np.testing.assert_allclose(
            prob @ surfaces(x, *params), surfaces(m[None, :], *params)[0], atol=2.0e-14
        )
