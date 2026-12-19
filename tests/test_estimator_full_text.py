import numpy as np
import pytest
import torch

from oci.note_learning.full_text import (
    HALO,
    Architecture,
    FullReader,
    OutcomeReader,
    SequenceStore,
    batches,
)
from oci.note_learning.records import Histories
from oci.note_learning.response import objective


def sample():
    rng = np.random.default_rng(398)
    ptr = np.cumsum([0, 1, 31, 5, 100, 128, 259, 17, 9])
    return Histories(
        rng.integers(2, 58, int(ptr[-1]), dtype=np.uint16),
        ptr,
        np.array([0, -2, -3, -100, -30, -1, -4, -10], np.float32),
        np.array([0, 3, 6, 6, 8]),
    )


@pytest.mark.parametrize("cache", [True, False])
def test_complete_tokens_disjoint_documents(cache):
    data = sample()
    store = SequenceStore(data, 60, cache=cache)
    assert store.sizes(16)[2] == 0
    seq = np.array([1, 0, 3])
    tiles = store.pack(seq, 16)
    main = tiles.tokens.numpy()[:, HALO:-HALO]
    actual = main[main != 0]
    expected = data.subset(seq).tokens
    np.testing.assert_array_equal(actual, expected)
    for j in np.unique(tiles.segment.numpy()):
        ids = np.flatnonzero(tiles.segment.numpy() == j)
        assert (tiles.tokens[ids[0], :HALO] == 0).all()
        assert (tiles.tokens[ids[-1], -HALO:] == 0).all()
    assert sum(len(a) for a in batches(seq, store.sizes(16), patients=2, tiles=20)) == 3
    with pytest.raises(ValueError):
        store.pack([2])


def test_eval_independent_of_tiles_notes_and_other_patients():
    torch.manual_seed(927)
    model = FullReader(Architecture(vocab=59, width=16, dim=16))
    data = sample()
    store = SequenceStore(data, 59)
    with pytest.raises(ValueError):
        model.predict(store)
    model.eval()
    a = model.predict(store, rows=[0, 1, 2, 3], length=128, limit=3)
    b = model.predict(SequenceStore(data, 59, cache=True), length=7, limit=5, patients=1)
    assert np.all(np.isnan(a[2]))
    assert np.isfinite(a[[0, 1, 3]]).all()
    np.testing.assert_allclose(a, b, rtol=1.0e-5, atol=5.0e-6, equal_nan=True)
    q = SequenceStore(data.subset([3, 1]), 59)
    np.testing.assert_allclose(a[[3, 1]], model.predict(q, length=29), atol=5.0e-6)


def test_observed_responses_send_gradients_to_local_language_and_time():
    torch.manual_seed(481)
    model = OutcomeReader(Architecture(59, width=16, dim=16), 14)
    store = SequenceStore(sample(), 59, cache=True)
    predictions = model(store.pack([0, 1, 3], 16))
    loss, _ = objective(predictions, torch.randn_like(predictions))
    loss.backward()
    for p in (
        model.reader.tokens.weight,
        model.reader.local.first.weight,
        model.reader.notes[0].weight,
    ):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0.0
    assert torch.all(model.reader.tokens.weight.grad[0] == 0.0)
    assert model.reader.notes[0].weight.grad[:, -1].abs().sum() > 0.0
    with pytest.raises(ValueError):
        SequenceStore(sample(), 10)
