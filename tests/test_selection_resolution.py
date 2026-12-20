"""The post hoc tie diagnostic preserves all original selection decisions."""

from types import SimpleNamespace

import numpy as np
import pytest

from oci.representation_lab import residual_block, selection_product
from scripts.estimator_lab import selection_resolution as sr


def option(tail, score):
    return selection_product.Choice(np.ones(5), "x", 2, score, tail)


def test_use_maximum_alignment_only_below_common_resolution():
    dense = option(sr.FLOOR, 0.08)
    fixed = option(3e-18, 0.03)
    weaker = option(2 * sr.FLOOR, 0.15)
    old, new = sr.resolution([fixed, dense, None, weaker])
    assert old is fixed
    assert new is dense
    assert sr.resolution([dense, dense])[1] is dense
    assert sr.resolution([fixed, weaker])[1] is fixed
    assert sr.resolution([weaker, option(0.023, 0.19)])[1] is weaker
    with pytest.raises(ValueError):
        sr.resolution([None])


def test_same_activation_outside_and_inside_floor():
    limit = selection_product.DEFAULT_LIMIT
    rng = np.random.default_rng(79)
    for _ in range(1000):
        a, b = sr.resolution(
            [option(10 ** rng.uniform(-7, 0), rng.random()) for _ in range(4)]
        )
        assert (4 * a.tail <= limit) == (4 * b.tail <= limit)
        if a is not b:
            assert max(a.tail, b.tail) <= sr.FLOOR
            assert b.score > a.score


@pytest.mark.parametrize("randomized", (True, False))
def test_replay_and_linear_algebra(randomized):
    n = 800
    rng = np.random.default_rng(7705)
    x = rng.normal(size=(n + 50, 7))
    raw = rng.normal(size=(n + 50, 30))
    z = residual_block.Remainder.fit(x[:n], raw[:n]).apply(x, raw)
    hidden = (x[:, 0] + x[:, 1] - x[:, 2]) * raw[:, 3]
    noise = rng.normal(size=n)
    a = (noise + (0 if randomized else hidden[:n]) > 0).astype(float)
    ctx = SimpleNamespace(n=n, exposed=x, whitened=z)
    old, best, major = sr.directions(ctx, a)
    y = 0.25 * a + hidden[:n] + rng.normal(size=n)
    fresh = selection_product.Projection.fit(x, z, a)
    again = sr.projection(old, major, z, a)
    assert fresh.choice.source == old.source
    np.testing.assert_allclose(
        fresh.adjust(y).regular, again.adjust(y).regular, atol=1e-10
    )
    np.testing.assert_allclose(
        fresh.adjust(y).prognosis, again.adjust(y).prognosis, atol=1e-10
    )
    revised = sr.projection(best, major, z, a)
    base = np.column_stack([a, revised.design[:n]])
    full = np.column_stack([base, revised.product[:n]])

    def direct(features):
        return np.linalg.lstsq(features, y, rcond=None)[0][0]

    np.testing.assert_allclose(
        revised.adjust(y).crude, direct(full) - direct(base), atol=1e-10
    )
    # The original covariance search and its tie resolution see no query outcomes.
    new_ctx = SimpleNamespace(n=n, exposed=x.copy(), whitened=z.copy())
    new_ctx.exposed[n:] = 0
    new_ctx.whitened[n:] = 0
    _, other, _ = sr.directions(new_ctx, a)
    assert other.source == best.source
    np.testing.assert_allclose(other.modulation[:n], best.modulation[:n], atol=1e-10)


def test_same_observed_choice_with_full_grid_and_failures():
    import pandas as pd

    frame = pd.MultiIndex.from_product(
        [
            range(len(sr.design.BLOCKS)),
            sr.design.SIZES,
            sr.design.LAWS,
            sr.design.POLICIES,
            sr.prior.ENDPOINTS,
        ],
        names=["block", "n", "law", "policy", "ot"],
    ).to_frame(index=False)
    frame = frame.assign(
        before="coordinate",
        after="dense",
        minimum=1,
        raw_old=0.02,
        raw_new=0.07,
        joint=1.0,
        old=1.0,
        new=0.5,
        clipped_old=0.99,
    )
    result = sr.summarize(frame)
    assert len(result) == 84
    assert (result.cases == 12).all() and (result.changed == 12).all()
    assert (result.new == 0.5).all()
    with pytest.raises(ValueError, match="incomplete"):
        sr.summarize(frame.iloc[1:])
    with pytest.raises(ValueError, match="lost alignment"):
        sr.summarize(frame.assign(raw_new=0.01))
    with pytest.raises(ValueError, match="common floor"):
        sr.summarize(frame.assign(minimum=0))
    frame.loc[0, "after"] = "coordinate"
    with pytest.raises(ValueError, match="depends on endpoint"):
        sr.summarize(frame)
