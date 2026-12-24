"""The public width comparison keeps data and truths paired."""

import numpy as np
import pytest

from scripts.swarm.round7_development import WIDE, _overlap, width_draw, width_truth
from scripts.swarm.round7_public import _draws


@pytest.mark.parametrize("key", WIDE)
def test_width_targets_paired_under_added_noise(key):
    # Draw 0 is exposed. The post-selection panel starts at 3000.
    s, t = width_truth(key, 0, 0)
    z, u = width_truth(key, 0, 160)
    assert s.d_manual == 18 and z.d_manual == 178
    assert s.input_digest() != z.input_digest()
    for name in ("Y_ctx", "A_ctx"):
        np.testing.assert_array_equal(getattr(s, name), getattr(z, name))
    for name in ("prop_q", "cate_q", "mu0_q", "mu1_q"):
        np.testing.assert_array_equal(getattr(t, name), getattr(u, name))
    np.testing.assert_allclose(t.mu1_q - t.mu0_q, t.cate_q, atol=1.0e-14)
    np.testing.assert_equal(t.metadata, u.metadata)
    # Original columns are present in both matrices under the same permutation.
    narrow = np.vstack([s.X_manual_ctx, s.X_manual_q])
    wide = np.vstack([z.X_manual_ctx, z.X_manual_q])
    assert {v.tobytes() for v in narrow.T} <= {v.tobytes() for v in wide.T}
    assert t.ate_pop == (0.0 if key == "zero" else -0.20)
    assert t.ate_query == np.mean(t.cate_q)
    assert t.is_null_cate == (key == "zero")
    assert t.is_exact_zero_effect == (key == "zero")
    assert np.isclose(
        t.eif_se_n**2 * s.n_ctx, _overlap() + t.metadata["true_cate_sd_ref"] ** 2
    )
    x, target, tau, e, scale, mask = width_draw(key, 0, 0)
    assert x.input_digest() == s.input_digest()
    assert (target, scale, mask) == (t.ate_pop, 1.0, None)
    np.testing.assert_array_equal(tau, t.cate_q)
    np.testing.assert_array_equal(e, t.prop_q)


def test_width_population_variance_and_fixed_roster(monkeypatch):
    assert 4 < _overlap() < 1 / (0.06 * 0.94)
    assert abs(_overlap() - _overlap(152)) < 1.0e-10
    # Check the schedule without generating the post-selection data.
    seen = []
    s, t = width_truth("zero", 0, 0)

    def capture(key, draw, extra):
        seen.append((key, draw, extra))
        return s, t

    monkeypatch.setattr("scripts.swarm.round7_public.width_truth", capture)
    assert len(list(_draws("width_check"))) == 64
    assert seen == [
        (k, d, p) for d in range(3000, 3008) for k in WIDE for p in (0, 160)
    ]
    with pytest.raises(ValueError, match="panel"):
        list(_draws("custom"))
