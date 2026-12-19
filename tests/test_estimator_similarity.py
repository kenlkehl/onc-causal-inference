import numpy as np
import pytest
import torch

from oci.note_learning.measurement import Measurement, prepare, units
from oci.note_learning.records import Histories
from oci.note_learning.segments import Segments
from oci.note_learning.similarity import (
    Similarity,
    SimilarityConfig,
    Statistics,
    align,
    centered,
    trial_targets,
)
from oci.note_learning.study_space import StudySpace


def test_diagonal_and_location_do_not_drive_target():
    rng = torch.Generator().manual_seed(1844)
    z = torch.randn((21, 5), generator=rng, dtype=torch.float64)
    x = z @ z.T
    other = x + torch.arange(21)[:, None] + torch.arange(21)[None, :] + 11 * torch.eye(21)
    torch.testing.assert_close(centered(x), centered(other))
    assert centered(x).diagonal().abs().max() == 0
    assert centered(x).sum(0).abs().max() < 1.0e-9
    assert align(z, z).item() == pytest.approx(1.0)
    assert align(z, torch.ones_like(z)).abs().item() < 1.0e-7
    with pytest.raises(ValueError):
        centered(x[:3, :3])


def test_kernel_target_in_expectation_matches_both_potential_means():
    # Enumerate four independent assignments on a tiny trial.
    a = ((torch.arange(16)[None, :] >> torch.arange(4)[:, None]) & 1).to(torch.uint8)
    m = torch.tensor([0.2, 0.6, 0.3, 0.5])[:, None]
    d = torch.tensor([-0.1, 0.2, -0.4, 0.25])[:, None]
    y = m + (a.float() - 0.5) * d
    ref = torch.tensor([-1.0, 1.0])[:, None].expand(2, 16)
    target = trial_targets(a, y, ref)
    expected = m @ m.T + 0.25 * d @ d.T
    torch.testing.assert_close(centered(target @ target.T / 16), centered(expected))
    with pytest.raises(ValueError):
        trial_targets(a, y, ref * 0)


def test_tokenization_learns_only_on_context_and_carries_dates():
    t = np.tile(np.array([2, 8, 7, 3, 4, 2, 2, 7, 6, 4, 9, 8]), 200)
    n = len(t) // 6
    docs = Histories(
        t, np.arange(0, len(t) + 1, 6), np.resize(np.array([-3.0, -6.0]), n), np.arange(0, n + 1, 2)
    )
    model = Segments.fit(docs, 15, sample=250, merges=50)
    obs = Measurement.transform(model, docs)
    np.testing.assert_array_equal(obs.counts, model.transform(docs))
    assert np.allclose(obs.days[obs.counts == 0], 0)
    assert obs.days.max() <= np.log(7) + 1.0e-5
    ids = units(model)
    assert ids.max() < 15
    p, x = prepare(docs, 100, 15, sample=200, merges=30)
    docs.tokens[len(t) // 2 :] = 14
    p2, x2 = prepare(docs, 100, 15, sample=200, merges=30)
    np.testing.assert_array_equal(p, p2)
    np.testing.assert_array_equal(x[:100], x2[:100])
    assert not np.array_equal(x[100:], x2[100:])


@pytest.mark.parametrize("identity", [True, False])
def test_population_model_trains_and_preserves_query_isolation(identity):
    torch.manual_seed(5)
    x = torch.rand((96, 64, 2)) * 3.0
    x[torch.rand(96, 64) < 0.6] = 0
    units = torch.randint(2, 12, (64, 3))
    geom = Statistics.fit(x[:64], units)
    model = Similarity(SimilarityConfig(14, dim=12, identity=identity))
    w = model(geom.profile, units, geom.active)
    vals = (geom.apply(x[:64]) * w).sum(-1)
    score = align(vals, torch.randn(64, 5))
    score.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.block[-1].weight.grad.abs().sum() > 1.0e-6
    with pytest.raises(ValueError):
        StudySpace.fit(model, x[:64], units, rank=8)
    model.eval()
    fit = StudySpace.fit(model, x[:64], units, rank=8)
    queries = x[64:].clone()
    y = fit.apply(queries)
    assert y.shape == (32, 8)
    queries[2:] = 0
    y2 = fit.apply(queries, batch=1)
    torch.testing.assert_close(y[:2], y2[:2])
    assert y2[2:].isnan().all()
    c = fit.apply(x[:64])
    torch.testing.assert_close(c.T @ c / 64, torch.eye(8), rtol=1.0e-5, atol=1.0e-5)
    with pytest.raises(ValueError):
        StudySpace.fit(model, x[:64], units, rank=64)
