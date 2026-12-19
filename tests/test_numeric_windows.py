"""The PFN number parser and learned word model share exactly one window per match."""

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from oci.models.htr_number_summary import HTR_NUMBER_PATTERN
from oci.note_learning.records import Histories
from oci.representation_lab import windows


def vocabulary():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        [
            "Blood 100 mg/dL; temperature 1.0\n2.3 or 124,000.",
            "Score (17)\n54.25. Numeric: 12 or 10000.43"
        ]
        * 40,
        trainers.BpeTrainer(
            vocab_size=400,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<padding>", "<amount>"],
            show_progress=False,
        ),
    )
    return tok


def records(t, lines, counts):
    items = [
        np.asarray(t.encode(s, add_special_tokens=False).ids, dtype=np.uint16)
        for s in lines
    ]
    ptr = np.r_[0, np.cumsum(list(map(len, items)))]
    return Histories(
        np.concatenate(items),
        ptr,
        np.arange(-len(items), 0.0),
        np.r_[0, np.cumsum(counts)],
    )


def test_mask_whole_quantities_and_respect_note_boundaries():
    t = vocabulary()
    lines = [
        "⅔ 😇 测量 x 3.2mg; 61.",
        "17",
        "Nothing here",
        "Units 120,000/83 or 63.4",
        "Temp 33.45° and BRCA1 or R05.9 on T2N0 222222222222222.",
    ]
    h = records(t, lines, [2, 1, 2, 0])
    x = windows.recover(h, t, block=5)
    y = windows.recover(h, t, block=1)
    amounts = [
        min(1.0e12, float(m.group().replace(",", "")))
        for s in lines
        for m in HTR_NUMBER_PATTERN.finditer(s)
    ]
    np.testing.assert_allclose(x.amount, amounts)
    np.testing.assert_array_equal(x.words, y.words)
    np.testing.assert_array_equal(x.day, y.day)
    np.testing.assert_array_equal(x.patient, [0, 3, 3, 8, 8])
    assert not x.words[2].any()
    assert np.count_nonzero(x.words[0, 6:] == 1) == 1
    assert x.words.shape == (8, 12)
    z = x.subset(np.array([3, 1, 0, 0]))
    np.testing.assert_array_equal(z.patient, [0, 0, 0, 3, 6])
    np.testing.assert_array_equal(z.amount[3:], x.amount[:3])


def test_recoding_digits_does_not_add_slots():
    t = vocabulary()
    lines = [
        "Lab: 10 WBC 14.23/day",
        "Lab: 200000 WBC 7/day",
        "Lab: 2.00 WBC 5.09901/day",
    ]
    w = windows.recover(records(t, lines, [1, 1, 1]), t, block=2)
    assert len(w.amount) == 6
    for j in (0, 1):
        np.testing.assert_array_equal(w.words[j], w.words[2 + j])
        np.testing.assert_array_equal(w.words[j], w.words[4 + j])
    z = windows.recover(records(t, ["Nothing here"], [1]), t)
    assert z.words.shape == (0, 12)
    with pytest.raises(ValueError):
        windows.recover(records(t, lines, [3]), t, radius=0)
    all_units = windows.Windows.concatenate([w, z])
    np.testing.assert_array_equal(all_units.patient, [0, 2, 4, 6, 6])


def test_incompatible_byte_mapping_and_indices_fail_closed():
    t = vocabulary()
    x = records(t, ["Δ 174", "98"], [2])
    length = windows.widths(t)
    with pytest.raises(ValueError, match="byte correspondence"):
        windows.mentions(t, length + 1, x.tokens, x.ptr)
    view = windows.recover(x, t)
    view.day[0] = 1.0
    with pytest.raises(ValueError):
        view.validate(t.get_vocab_size())
