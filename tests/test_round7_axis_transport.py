"""An exact statement about one topic does not resolve another."""

import numpy as np
import pytest

from oci.swarm_pipeline import phrase_adjustment as pa
from oci.swarm_pipeline.phrase_factors import fit_sentence_factors
from oci.swarm_pipeline.phrase_transport import project_unseen_factors
from oci.swarm_pipeline.schema import PatientHistory, PatientNote


def _data():
    train, evaluation, vectors = [], [], {}
    for pole, names in enumerate(
        ("north ridge", "south shore", "joy calm", "tense scared")
    ):
        v = np.zeros(4)
        v[pole // 2] = 2.0
        v[2 + pole // 2] = (-1.0) ** pole
        for key in names.split():
            vectors[key] = v
    for loc in ("north ridge", "south shore"):
        for text, k in [("joy calm", 32), ("tense scared", 96)]:
            train.extend([frozenset((loc + " " + text).split())] * k)
    for text in (
        "north",
        "north cheerful",
        "north nervous",
        "north joy",
        "south scared",
        "",
        "north strange",
    ):
        evaluation.append(frozenset(text.split()))
    vectors.update(
        cheerful=vectors["joy"], nervous=vectors["tense"], strange=np.zeros(4)
    )
    return train, evaluation, vectors


def _fit(t, e):
    return fit_sentence_factors(t, e, return_known=True, axis_known=True)


def test_one_missing_axis_neutral_even_if_unequal_prevalence():
    t, e, _ = _data()
    t.extend([frozenset(("north", "ridge")), frozenset(("south", "shore"))] * 4)
    z, q, tr, qr = _fit(t, e)
    assert z.shape[1] >= 2 and qr[0].sum() == 1
    assert (~tr).any() and (~qr).any()
    np.testing.assert_array_equal(z[~tr], 0.0)
    np.testing.assert_array_equal(q[~qr], 0.0)
    simple = fit_sentence_factors(t, e, return_known=True)
    for a, b in zip(simple, (z, q, tr.any(axis=1), qr.any(axis=1))):
        np.testing.assert_array_equal(a, b)


def test_only_missing_axis_takes_a_vote():
    t, e, v = _data()
    z, q, tr, qr = _fit(t, e)
    q_dirty = np.where(qr, q, 777.0)

    def run(t, e):
        return project_unseen_factors(t, e, *_fit(t, e), encode=v.__getitem__)

    out = project_unseen_factors(t, e, z, q_dirty, tr, qr, encode=v.__getitem__)
    np.testing.assert_array_equal(out[qr], q[qr])
    j = np.flatnonzero(~qr[0]).item()
    assert out[1, j] * z[0, j] > 0.1 and out[2, j] * z[-1, j] > 0.1
    np.testing.assert_array_equal(out[[0, 5, 6], j], 0.0)
    np.testing.assert_array_equal(q_dirty[~qr], 777.0)
    np.testing.assert_array_equal(out, run(t[::-1], e[::-1])[::-1])
    for i, row in enumerate(e):
        np.testing.assert_array_equal(out[i], run(t, [row])[0])
    with pytest.raises(ValueError, match="Mismatched"):
        project_unseen_factors(t, e, z, q, tr, qr.any(axis=1), encode=v.__getitem__)


def test_phrase_adjustment_passes_axis_masks_and_counts_only_actual_change():
    t, e, v = _data()
    histories = [
        PatientHistory((PatientNote(-1, "visit", ". ".join(sorted(row))),))
        for row in t + e
    ]
    d = pa.prepare_phrase_inputs(histories, None)
    a = np.arange(len(t)) % 2
    basic, off = pa._base_matrix(d, len(t), a)
    transported, on = pa._base_matrix(d, len(t), a, v.__getitem__)
    assert not off.any()
    assert on.tolist() == [False, True, True, False, False, False, False]
    np.testing.assert_array_equal(basic[: len(t)], transported[: len(t)])
    np.testing.assert_array_equal(
        (basic[len(t) :] != transported[len(t) :]).sum(axis=1), on.astype(int)
    )
