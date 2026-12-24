"""Exact score ties must not be resolved by manual column order."""

from itertools import product

import numpy as np

from oci.swarm_pipeline.phrase_adjustment import (
    fit_phrase_candidates,
    prepare_phrase_inputs,
)
from oci.swarm_pipeline.schema import PatientHistory, PatientNote


def _pred(x, a, y=None):
    notes = (PatientHistory(notes=(PatientNote(-1.0, "note", "routine"),)),) * len(x)
    data = prepare_phrase_inputs(notes, x)
    return fit_phrase_candidates(
        data, data.take(np.arange(0, 8, 2)), a, y, binary=False
    )


def test_signed_modifier_tie_manual_order():
    rows = np.tile(np.array(list(product([-1.0, 1.0], repeat=3))), (8, 1))
    x, a = rows[:, :2], (rows[:, 2] + 1.0) / 2
    y = rows[:, 2] * x.sum(axis=1)
    p, q = _pred(x, a, y), _pred(x[:, ::-1], a, y)
    np.testing.assert_allclose(p.mu1 - p.mu0, q.mu1 - q.mu0, atol=1e-10)


def test_assignment_product_tie_manual_order():
    rows = np.tile(np.array(list(product([-1.0, 1.0], repeat=4))), (3, 1))
    x = rows[:, :3]
    a = (x[:, 0] * (x[:, 1] + x[:, 2]) + rows[:, 3] > 0).astype(float)
    p, q = _pred(x, a), _pred(x[:, [0, 2, 1]], a)
    np.testing.assert_allclose(p.propensity, q.propensity, atol=1e-10)
