import numpy as np
import pytest
import torch

from oci.note_learning.cohort import Denoiser, counts, fit
from oci.note_learning.records import Histories


def test_counts_respect_patient_boundaries():
    data = Histories(
        np.asarray([2, 2, 3, 4, 5, 5, 4], np.uint16),
        np.asarray([0, 2, 3, 7]),
        np.array([0.0, 0.0, -1.0]),
        np.array([0, 2, 2, 3]),
    )
    rows = counts(data, 6)
    np.testing.assert_array_equal(
        rows, [[0, 0, 2, 1, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 2, 2]]
    )
    np.testing.assert_array_equal(counts(data.subset([2, 0]), 6), rows[[2, 0]])
    with pytest.raises(ValueError):
        counts(data, 5)


def test_model_does_not_get_the_withheld_feature():
    x = torch.randn((9, 6))
    mask = x > 0.5
    module = Denoiser(6, 3)
    torch.testing.assert_close(module(x, mask), module(x.masked_fill(mask, 999.0), mask))


def test_frozen_inputs_and_new_tokens():
    x = np.random.default_rng(484).poisson(1.0, size=(40, 36)).astype(np.float32)
    x[:30, 0] = 0.0
    state = torch.random.get_rng_state()
    module = fit(x[:30], width=4, steps=5, batch=8)
    torch.testing.assert_close(state, torch.random.get_rng_state())
    pred = module.predict(x[30:])
    x[30:, 0] = 1.0e6
    after = module.predict(x[30:33])
    missing = module.predict(np.zeros((3, 36)))
    for q, r, s in zip(pred, after, missing, strict=True):
        np.testing.assert_allclose(q[:3], r, atol=1.0e-6)
        assert np.isnan(s).all()
    with pytest.raises(ValueError):
        module.predict(-x)
    with pytest.raises(ValueError):
        fit(x[:30], width=35)


def test_lossless_segments_and_background():
    from oci.note_learning.segments import Segments

    # Repetition lets a training sequence become a merged symbol.
    data = Histories(
        np.tile(np.array([2, 3, 4], np.uint16), 40),
        np.arange(41) * 3,
        np.zeros(40),
        np.arange(21) * 2,
    )
    m = Segments.fit(data, 10, merges=3)
    counts = m.transform(data)
    lengths = np.array([len(m.tokenizer.id_to_token(i)) for i in range(counts.shape[1])])
    np.testing.assert_allclose(counts @ lengths, np.full(20, 6))
    assert counts.sum() < len(data.tokens)
    data.tokens[-1] = 9
    extra = m.transform(data)
    np.testing.assert_array_equal(counts[:-1], extra[:-1])
    assert (extra @ lengths)[-1] == 6
    model = fit(extra, width=3, steps=3, batch=4, background=counts)
    assert np.isfinite(model.predict(counts)[0]).all()
    with pytest.raises(ValueError):
        fit(extra, width=3, steps=3, background=counts[:, :-1])
