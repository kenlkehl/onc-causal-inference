import itertools

import numpy as np
import pytest
import torch

from oci.note_learning.relative import packs, paired_arms, variation, within_risk
from scripts.estimator_lab.trial_mean import scores


def test_average_over_exact_randomizations_and_derivative():
    """Each assignment uses a single realized Y per trial and person."""
    rng = torch.Generator().manual_seed(3013)
    n = 5
    outcomes = torch.randn((n, 2, 3), generator=rng, dtype=torch.float64)
    f = torch.randn((n, 2, 3), generator=rng, dtype=torch.float64, requires_grad=True)
    mu = outcomes.mean(dim=1)
    diff = outcomes[:, 1] - outcomes[:, 0]
    truth = torch.stack([mu, diff], dim=1)
    lifted = (f - truth).var(dim=0, correction=1).mean(dim=-1) - truth.var(
        dim=0, correction=1
    ).mean(dim=-1)
    desired = lifted[0] + 0.25 * lifted[1]
    avg = []
    components = []
    for labels in itertools.product(range(2), repeat=n):
        a = torch.tensor(labels)[:, None].expand_as(mu)
        observed = torch.where(a.bool(), outcomes[:, 1], outcomes[:, 0])
        z = torch.stack([observed, 2 * (2 * a - 1) * observed], dim=1)
        value = paired_arms(f, z, a)
        components.append(variation(f, z))
        avg.append(value)
        offset = torch.tensor([5.0, 6.0])[None, :, None]
        torch.testing.assert_close(paired_arms(f + offset, z, a), value)
    score = torch.stack(avg).mean()
    torch.testing.assert_close(score, desired, atol=1.0e-10, rtol=1.0e-10)
    torch.testing.assert_close(torch.stack(components).mean(0), lifted)
    torch.testing.assert_close(torch.autograd.grad(score, f)[0], torch.autograd.grad(desired, f)[0])


def test_batches_no_crossing_sites_or_dropping_patients():
    site = np.repeat([0, 1, 2], [2, 65, 50])
    ix = np.arange(len(site))
    for batch_size in (3, 5, 32):
        groups = packs(ix, site, batch_size, seed=876)
        np.testing.assert_array_equal(np.sort(np.concatenate(groups)), ix)
        assert all(len(np.unique(site[k])) == 1 and 2 <= len(k) <= batch_size for k in groups)
    # The validation metric cannot be improved by learning site identity.
    x = torch.tensor(site).float()[:, None, None].expand(-1, 2, 5)
    torch.testing.assert_close(within_risk(x, torch.randn_like(x), site), torch.zeros(2))
    with pytest.raises(ValueError):
        packs(ix[1:], site, 3, seed=1)
    with pytest.raises(ValueError):
        variation(x[:1], x[:1])


def test_nonoverlapping_training_intercepts():
    z = np.arange(12.0).reshape(6, 2, 1)
    y = scores(z, np.array([0, 0, 0, 1, 1, 1]), np.array([0, 2, 3, 5]), np.array([1, 4]))
    np.testing.assert_allclose(y, -(z[[1, 4]] ** 2).mean((0, 2)))
    with pytest.raises(ValueError):
        scores(z, np.zeros(6), np.array([0, 1, 2, 3]), np.array([3, 5]))
