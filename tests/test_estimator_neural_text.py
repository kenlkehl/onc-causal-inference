from dataclasses import asdict
from hashlib import sha256

import numpy as np
import pytest
import torch

from oci.note_learning.neural import SelfSupervision, Settings
from oci.note_learning.reader import NeuralReader, read_vectors, reduce_attention
from oci.note_learning.records import Histories, encode_histories
from scripts.estimator_lab.raw_histories import tokenizer


def small():
    t = tokenizer(["common example text"] * 4, 512)
    docs = [
        None,
        [{"day_from_index": -200.0, "text": "a b"}],
        [
            {
                "day_from_index": -j - 1,
                "text": f"A clinical record. {j} " + "new α <pad> " * (2 + j),
            }
            for j in range(7)
        ],
        [{"day_from_index": -1, "text": " "}, {"day_from_index": 0, "text": "long." * 18}],
    ]
    data = encode_histories(docs, t)
    s = Settings(t.get_vocab_size(), dim=16, width=12, layers=1, heads=2, length=12)
    return t, docs, data, SelfSupervision(s)


def test_views_never_share_a_note_or_patient():
    data = Histories(np.arange(52), np.arange(53), np.zeros(52), np.array([0, 2, 5, 12, 52]))
    data.validate()
    rng = np.random.default_rng(50)
    for n in (1, 2, 9):
        for i in range(3):
            ix = rng.permutation(data.n)
            a, b = data.sample(rng, ix, n)
            assert not set(a.ravel()) & set(b.ravel())
            for k, j in enumerate(ix):
                assert set(a[k]) | set(b[k]) <= set(range(data.patient[j], data.patient[j + 1]))
        with pytest.raises(ValueError):
            data.sample(rng, [0, 0], n)


def test_every_input_token_is_used_once_and_no_future_data():
    t, _docs, data, m = small()
    subset = data.subset([3, 0, 1])
    np.testing.assert_array_equal(np.diff(subset.patient), [1, 0, 1])
    np.testing.assert_array_equal(
        subset.tokens, np.r_[data.tokens[data.ptr[-2] :], data.tokens[: data.ptr[1]]]
    )
    with pytest.raises(ValueError):
        data.subset([1, 1])
    j, k, patient = data.windows(12)
    w, days = data.take(j, k, 12)
    np.testing.assert_array_equal(w[w != 0], data.tokens)
    assert w.max() < t.get_vocab_size() and 1 not in w
    assert list(np.unique(patient)) == [1, 2, 3] and days.shape == (len(patient), 3)
    for i in np.unique(j):
        np.testing.assert_array_equal(days[j == i, 1], np.arange(np.sum(j == i)))
    with pytest.raises(ValueError):
        encode_histories([[{"day_from_index": 0.1, "text": "bad"}]], t)
    with pytest.raises(ValueError):
        read_vectors(m.reader, data)


def test_gradient_reaches_words_attention_and_acquisition_time():
    _, _, _, net = small()
    torch.manual_seed(3)
    ids = torch.randint(2, net.c.vocab, (2, 6, 3, 12), dtype=torch.int32)
    time = torch.ones(2, 6, 3, 3)
    time[..., 0] = torch.rand(2, 6, 3) * 500.0
    loss, stats = net(ids, time)
    assert torch.isfinite(stats).all()
    loss.backward()
    for w in (
        net.reader.words.weight,
        net.reader.blocks[0].qkv.weight,
        net.reader.clock[0].weight,
        net.reader.read.weight,
        net.reader.pool[1].weight,
        net.reader.project[1].weight,
    ):
        assert torch.isfinite(w.grad).all() and w.grad.norm() > 0


def test_segmented_inference_matches_direct_attention_and_preserves_missing_histories(tmp_path):
    t, docs, data, net = small()
    net.eval()
    j, k, owner = data.windows(12)
    w, when = data.take(j, k, 12)
    A, B, _ = net.reader.windows(torch.from_numpy(w), torch.from_numpy(when))
    expected = (
        net.reader.attend(
            A[owner == 2], B[owner == 2], -torch.from_numpy(when[owner == 2, 2]).log()
        )
        .detach()
        .numpy()
    )
    out = read_vectors(net.reader, data, batch=5, per_note=True)
    np.testing.assert_allclose(out["pooled"][2], expected, atol=1e-6)
    assert np.isnan(out["pooled"][0]).all()
    assert np.isfinite(out["projected"][1:]).all()
    vocab = tmp_path / "vocab.json"
    t.save(str(vocab))
    path = tmp_path / "test.pt"
    torch.save(
        {
            "settings": asdict(net.c),
            "reader": net.reader.state_dict(),
            "tokenizer": sha256(vocab.read_bytes()).hexdigest(),
        },
        path,
    )
    model = NeuralReader.load(path, vocab)
    one = model.features([docs[2]], batch=2)
    np.testing.assert_allclose(one["pooled"][0], expected, atol=2.0e-6)
    np.testing.assert_allclose(one["projected"][0], out["projected"][2], atol=2.0e-6)
    assert np.isnan(model.features([None, []])["pooled"]).all()
    vocab.write_bytes(vocab.read_bytes() + b" ")
    with pytest.raises(ValueError):
        NeuralReader.load(path, vocab)


def test_reduction_handles_extreme_finite_scores():
    x = np.array([[1000.0, -1000.0], [-1000.0, 1000.0], [0.0, 0.0]])
    v = np.array([[1.0, 2.0], [3.0, 4.0], [0.0, -5.0]])
    _, out = reduce_attention(x, v, [0, 2])
    np.testing.assert_array_equal(out, [[1.0, 4.0], [0.0, -5.0]])
