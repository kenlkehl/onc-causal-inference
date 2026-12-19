"""Unsupervised vocabulary discovery and optional semantic reading."""

import numpy as np
import pytest
import torch

from oci.estimator_lab.language import StatementReader
from oci.estimator_lab.phrases import Background
from oci.estimator_lab.tokens import Vocabulary
from scripts.estimator_lab.auto_read import construct
from scripts.estimator_lab.auto_targets import discover, ranks


def test_unsupervised_selection_strength_and_redundancy():
    torch.manual_seed(5714)
    x = torch.rand((160, 3, 16))
    x = (x > 0.5).float()
    hidden = (torch.arange(len(x)) % 2)[:, None]
    x[:, :, 3] = hidden
    x[:, :, 6] = 1 - hidden
    x[:, :, 7] = hidden
    group = np.repeat(np.arange(4), 40)
    chosen, weights = discover(x, group, "presence", 6)
    assert chosen[0] in (3, 6, 7)
    assert len(set(chosen) & {3, 6, 7}) == 1
    assert np.isfinite(weights).all()
    assert discover(x, group, "values", 4)[0].shape == (4,)
    with pytest.raises(ValueError):
        discover(x, group, "unknown", 2)


def test_count_and_numeric_channels():
    v = Vocabulary(np.arange(5), np.arange(2), 2)
    w, c, n = ranks(v)
    assert set(w) == set(range(5))
    assert set(n) == {8, 9, 10, 11, 13, 14, 15, 16}
    assert set(c).isdisjoint(n) and len(n) + len(c) == v.dimension
    x = np.arange(4 * v.dimension).reshape(4, -1)
    z = construct(x, {"presence": w, "counts": c, "values": n})
    assert z.shape == (4, v.dimension + 5) and z[1, 0] == 1 and z[0, 0] == 0


def test_semantic_trajectories_depend_only_on_context():
    def history(s):
        return [{"text": s, "day_from_index": -54}]

    base = Background.learn([history("Something unrelated.")] * 8)

    def fake_encoder(text):
        # Stub returns two topics with a negation axis.
        return np.asarray(
            [[int("change" in s), int("marker" in s), -0.2 if "no " in s else 0.2] for s in text],
            dtype=float,
        )

    model = StatementReader(fake_encoder, (np.zeros(3), np.array([0.0, 0.0, 5.0])))
    c = [
        history(s) for s in ["No change.", "Change observed.", "No marker.", "Marker detected."]
    ] * 25
    q = [history(s) for s in ["No change seen.", "That marker observed.", "No change."]]
    a, b = model.project(c, q, base, 3)
    d, e = model.project(c, q[:1], base, 3)
    assert a.shape == (100, 2) and b.shape == (3, 2)
    np.testing.assert_array_equal(a, d)
    np.testing.assert_allclose(b[0], e[0])
    np.testing.assert_allclose(b[2], e[0])
    assert model.project(c, [], base, 3)[1].shape == (0, 2)
    nothing = model.project([history("A")] * 100, q, base, 3)
    assert nothing[1].shape == (len(q), 0)

    model = StatementReader(fake_encoder, model.cues, 0.56, True)
    a, b = model.project(c, q, base, 3)
    d, e = model.project(c, q[1:2], base, 3)
    assert b.shape[0] == 3 and 0 < b.shape[1] <= 3
    np.testing.assert_array_equal(a, d)
    np.testing.assert_allclose(b[1], e[0])
    assert model.project(c, [], base, 3)[1].shape == (0, b.shape[1])
