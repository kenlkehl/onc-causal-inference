import numpy as np
import pytest

from oci.representation_lab.partial_history import Bridge
from scripts.estimator_lab.paired_adapter import TECHNIQUES, blind


def test_marginalize_full_original_and_corrected_partial():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(15, 4))
    y = rng.uniform(size=(15, 2))
    truth = y + 0.2
    model = Bridge.fit(x, truth, y)
    raw = np.full_like(y, 0.5)
    w = np.tile([0.25, 0.75], (len(y), 1))
    w[0] = [1.0, 0.0]
    w[1] = [0.0, 1.0]
    ans = blind(raw, y, x, (model,), w, 1.0)
    target = raw * w[:, :1] + truth.clip(0, 1) * w[:, 1:]
    for k in TECHNIQUES:
        np.testing.assert_allclose(ans[k], target)
    np.testing.assert_allclose(
        blind(raw[:1], y[:1], x[:1], (model,), w[:1], 1.0)["projected"], raw[:1]
    )
    for v in (w * 2, w[:1], w - 0.5):
        with pytest.raises(ValueError):
            blind(raw, y, x, (model,), v, 1.0)
