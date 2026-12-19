import numpy as np
import pytest
import torch

from oci.note_learning.reference import Reference, identities
from oci.note_learning.similarity import FittedLanguage, Similarity, SimilarityConfig


def data(parts):
    z = np.zeros((3, len(parts), 2), dtype=np.float32)
    z[:, :, 0] = np.arange(1, len(parts) + 1)[None, :] * np.array([0.0, 0.25, 0.8])[:, None]
    return z


def test_merges_transfer_without_record_storage(tmp_path):
    a = np.array([[3, 0], [5, 0], [7, 2]], np.uint16)
    b = np.array([[7, 2, 0], [5, 0, 0], [9, 9, 5], [5, 2, 3]], np.uint16)
    u = Reference.collect("token", [(a, data(a))])
    v = Reference.collect("token", [(b, data(b))])
    marker = np.concatenate(
        [data(a)[:, :, 0], np.column_stack([np.zeros(3), data(b)[:, 1, 0], data(b)[:, 0, 0]])]
    )
    both = Reference.combine([u, v])
    np.testing.assert_allclose(both.stats(a)[:, 0], marker.mean(0), rtol=1.0e-6)
    np.testing.assert_allclose(both.stats(a)[:, 1], marker.var(0), rtol=1.0e-6)
    assert both.n == 6
    assert (v.stats(a)[0] == 0).all()
    path = tmp_path / "stats.npz"
    both.save(path)
    np.testing.assert_array_equal(Reference.load(path, "token").stats(a), both.stats(a))
    with pytest.raises(ValueError):
        Reference.load(path, "badtoken")
    with pytest.raises(ValueError):
        identities(np.array([[2, 0, 1]]))
    with pytest.raises(ValueError):
        identities(a[[0, 0, 1]])


def test_network_can_express_background_normalized_projections():
    u = torch.tensor([[3, 0], [5, 0], [7, 2]])
    ref = torch.tensor([[0.2, 0.10], [0.2, 0.0], [0.1, 1.0]])
    x = torch.as_tensor(data(u))
    model = Similarity(SimilarityConfig(8, novelty=True))
    model.eval()
    with torch.no_grad():
        model.block[-1].weight.zero_()
    with pytest.raises(ValueError):
        FittedLanguage.fit(model, x, u)
    h = FittedLanguage.fit(model, x, u, ref)
    z = h.transform(x)
    centered = x[:, :, 0] - x[:, :, 0].mean(0)
    expected = centered / (0.01 + ref[:, 1]).sqrt()
    torch.testing.assert_close(z / z.norm(), expected / expected.norm())
    model.train()
    for kind in [False, True]:
        m = Similarity(SimilarityConfig(8, identity=kind, novelty=True))
        s = h.statistics
        values = m(s.profile, u, s.active)
        (values * torch.randn_like(values)).sum().backward()
        assert m.block[0].weight.grad.abs().sum() > 0.0
