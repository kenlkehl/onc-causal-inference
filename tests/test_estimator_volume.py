import numpy as np
import pytest
import torch

from oci.note_learning.usage import LocalStudy
from oci.note_learning.volume import Coordinates, pivots


def test_volume_greedy_agrees_with_direct_determinants():
    torch.manual_seed(1077)
    x = torch.randn(31, 16, dtype=torch.float64)
    x -= x.mean(0)
    x[:, 4] = x[:, 0] * 0.99
    x[:, 2] = 0.0
    choices, gains = pivots(x, 15)
    assert len(choices) == 14
    sel = []
    det = 1.0
    for j, k in enumerate(choices.tolist()):
        scores = []
        for t in range(x.shape[1]):
            z = x[:, sel + [t]]
            scores.append(float(torch.linalg.det(z.T @ z) if t not in sel else 0))
        assert k == np.argmax(scores)
        assert gains[j] == pytest.approx(scores[k] / det)
        sel.append(k)
        det = scores[k]
    with pytest.raises(ValueError):
        pivots(torch.zeros_like(x), 3)
    with pytest.raises(ValueError):
        pivots(x, 0)


def test_features_can_be_applied_to_any_query_batch():
    torch.manual_seed(341)
    x = torch.log1p(torch.rand(125, 35, 2) * 4)
    ctx = LocalStudy.context(x[:112], torch.ones(35, 1, dtype=torch.long), torch.zeros(35, 2))

    class Prior:
        def predict(self, profile):
            return torch.eye(3).view(1, 1, 3, 3).expand(len(profile), 2, -1, -1)

    fitted = Coordinates.fit(ctx, Prior(), x[:112], rank=10)
    for soft in (False, True):
        y = fitted.apply(x, smooth=soft)
        q = x[112:].clone()
        q[1:] = 0
        values = fitted.apply(q, smooth=soft)
        torch.testing.assert_close(values[0], y[112])
        assert values[1:].isnan().all()
        assert y.isfinite().all()
        if not soft:
            torch.testing.assert_close(y[:112].std(0, correction=0), torch.ones(10))
