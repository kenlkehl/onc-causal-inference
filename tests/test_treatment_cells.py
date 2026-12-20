from itertools import combinations
from math import comb

import numpy as np
import pytest
import torch
from scipy.special import betaln, softmax

from oci.representation_lab import treatment_cells as t


def literal(x, a, j):
    """Independent implementation with one row per nonempty cell."""
    p = x.shape[1]
    q = a.mean()
    alpha = t.STRENGTH * q
    beta = t.STRENGTH - alpha

    def ll(k, h):
        return betaln(k + alpha, h + beta) - betaln(alpha, beta)

    _, inv = np.unique(x[:, j], axis=0, return_inverse=True)
    k = np.bincount(inv, weights=a)
    h = np.bincount(inv, weights=1 - a)
    return (
        np.sum(ll(k, h))
        - ll(a.sum(), len(a) - a.sum())
        - np.log(min(p, 3) * comb(p, len(j)))
    )


@pytest.mark.parametrize("p,batch", [(1, 1), (2, 8), (5, 1), (7, 61), (10, 7)])
def test_every_subset(p, batch):
    rng = np.random.default_rng(773)
    x = rng.integers(0, 4, (128, p))
    a = rng.integers(0, 2, len(x))
    scan = t.Assignment(x, batch=batch)
    expected = []
    for k, block in enumerate(scan.maps, 1):
        assert sorted(map(tuple, block)) == list(combinations(range(p), k))
        expected.extend(literal(x, a, j) for j in block)
    np.testing.assert_allclose(scan.scores(a).numpy(), expected, atol=2.0e-10)
    np.testing.assert_allclose(scan.scores(1 - a).numpy(), expected, atol=2.0e-10)
    mass = softmax([0.0, *expected])
    selected = scan.find(a)
    w = [mass[0]]
    for part in np.split(mass[1:], np.cumsum(scan.sizes)[:-1]):
        w.append(part.sum())
    np.testing.assert_allclose(w, selected.order, atol=2.0e-10)
    assert selected.proposals[0].probability == pytest.approx(mass[1:].max())
    assert bool(selected.winner) == bool(np.max(expected) > 0)


def test_adjustment_against_full_ridge():
    rng = np.random.default_rng(9362)
    x = rng.normal(size=(835, 19))
    x[::3, 1] = np.nan
    x[:, 4] = np.nan
    x[:, 15] = 0.0
    data = t.encode(x)
    a = (x[:, 0] + rng.normal(size=len(x)) > 0).astype(int)
    result = t.Result(
        (t.Subset((0, 1, 3), 0.8, 3.0), t.Subset((4, 18), 0.15, -1.0)),
        (0.05, 0, 0.15, 0.8),
    )
    w = t.weights(data, a, result)
    assert all(np.allclose(u.sum(1), 1) for u in w.values())
    for u in w.values():
        assert np.max(abs(u[1 - a, np.arange(len(a))])) == 0
    b = t.linear_matrix(data)

    def full(j, soft):
        c = t.group_block(data, j) if soft else t.pattern(data, j, False)
        d = np.column_stack([b, c])
        p = np.diag([b.shape[1]] * b.shape[1] + [4.0] * c.shape[1])
        z = d[a == 1] - d[a == 1].mean(0)
        return 1 / a.sum() + z @ np.linalg.solve(
            z.T @ z + p, d.mean(0) - d[a == 1].mean(0)
        )

    one = full(result.winner, True)
    np.testing.assert_allclose(w["interpolate"][1, a == 1], one, atol=1e-11)
    np.testing.assert_allclose(
        w["cell"][1, a == 1], full(result.winner, False), atol=1e-11
    )
    mix = 0.80 * one + 0.15 * full((4, 18), True) + 0.05 * w["linear"][1, a == 1]
    np.testing.assert_allclose(w["mixture"][1, a == 1], mix, atol=1e-11)


@pytest.mark.parametrize("active", [(0,), (3, 8), (1, 4, 9)])
def test_identify_balanced_pure_confounder(active):
    rng = np.random.default_rng([525, len(active)])
    x = rng.choice([-1.0, 1.0], (4096, 16))
    conf = x[:, active].prod(axis=1)
    a = (rng.random(len(x)) < 0.5 + 0.31 * conf).astype(int)
    data = t.encode(x)
    scan = t.Assignment(data.cells)
    proposal = scan.find(a)
    assert proposal.winner == active
    w = t.weights(data, a, proposal)
    y = 0.3 * a + 2.5 * conf
    m = t.means(w, y, False)
    assert abs(np.diff(m["unadjusted"]).item() - 0.3) > 1
    assert abs(np.diff(m["mixture"]).item() - 0.3) < 0.08
    for group in [False, True]:
        np.testing.assert_allclose(t.pattern(data, active, group).sum(1), 1)
    flipped = t.weights(data, 1 - a, scan.find(1 - a))
    for key in w:
        np.testing.assert_allclose(flipped[key][::-1], w[key], atol=1e-9)


def test_no_signal_and_missingness():
    x = np.full((74, 3), np.nan)
    x[:, 1] = 0.2
    features = t.encode(x)
    a = np.arange(len(x)) % 2
    scan = t.Assignment(features.cells)
    choice = scan.find(a)
    assert not choice.winner
    values = t.means(t.weights(features, a, choice), 3 * a, True)
    for r in values.values():
        np.testing.assert_allclose(r, [0.0, 1.0])
    with pytest.raises(ValueError, match="both arms"):
        scan.find(a * 0)
    with pytest.raises(ValueError):
        t.Assignment(np.array([[0, 4], [1, 2]]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_complete_likelihood():
    rng = np.random.default_rng(674)
    x = t.encode(rng.normal(size=(917, 28))).cells
    a = rng.integers(2, size=len(x))
    actual = t.Assignment(x, device="cuda")
    ref = t.Assignment(x)
    np.testing.assert_allclose(
        actual.scores(a).cpu().numpy(), ref.scores(a).numpy(), atol=5e-9
    )


@pytest.mark.parametrize("ot", ["binary", "continuous", "rmst"])
def test_assignment_score_conversion_to_original_units(ot):
    from types import SimpleNamespace

    from oci.estimator_lab.study import Study
    from scripts.estimator_lab import assignment_cells as experiment

    rng = np.random.default_rng(14993)
    x = rng.normal(size=(100, 3))
    a = rng.integers(0, 2, len(x))
    y = rng.integers(0, 2, len(x)).astype(float)
    unit = 1.0
    horizon = event = None
    if ot == "continuous":
        y = y * 4 + 11
        unit = 4.0
    if ot == "rmst":
        event = 1 - y
        horizon = unit = 365.0
        y = (1 - 0.4 * event) * unit
    study = Study(x, a, y, x[:5], ot, event, horizon)
    data = t.encode(x)
    w = t.weights(data, a, t.Assignment(data.cells).find(a))
    means = experiment.estimate(w, study)
    target = np.array([np.mean(y[a == j]) for j in [0, 1]])
    example = SimpleNamespace(
        event=event, horizon=horizon, target=np.tile(target, (5, 1)), unit=unit
    )
    ref = {
        "fits": {
            k: {"cbias": 0.1, "tbias": 0.4, "dbias": 0.3}
            for k in ("reference", "shift")
        }
    }
    scores = experiment.score(means, ref, example)
    np.testing.assert_allclose(scores["unadjusted"], [0, 0], atol=1.0e-11)
    np.testing.assert_allclose(scores["reference"], [0.1, 0.4], atol=1.0e-11)
