import numpy as np
import pytest
import torch

from oci.representation_lab import lexical_covariance as lc


def test_redundant_unlabeled_occurrences():
    rng = np.random.default_rng(903)
    z = rng.integers(2, size=(2500, 3))
    noise = rng.integers(2, size=(len(z), 40))
    x = torch.tensor(
        np.column_stack((z, np.tile(z, (1, 2)), 1 - z, noise)), dtype=torch.float32
    )
    reader = lc.fit(x[:2000], rank=3, minimum=20, background=0)
    values = reader.transform(x[2000:])
    for u in values.values():
        cor = np.corrcoef(z[2000:].T, u.numpy().T)[:3, 3:]
        assert np.all(np.abs(cor).max(1) > 0.999)
    alone = reader.transform(x[2000:2001])["grouped"]
    torch.testing.assert_close(alone, values["grouped"][:1])
    with pytest.raises(ValueError):
        reader.transform(x[:, :33])


def test_partition_check():
    rng = np.random.default_rng(104)
    z = rng.integers(2, size=(800, 5))
    x = torch.tensor(np.tile(z, (1, 2)), dtype=torch.float32)
    orig = torch.get_rng_state()
    fit = lc.fit(x, rank=2, background=1)
    torch.testing.assert_close(orig, torch.get_rng_state())
    assert fit.transform(x)["pivot"].shape == (800, 2)
    with pytest.raises(ValueError):
        lc.fit(x * 0, rank=3)
    with pytest.raises(ValueError):
        lc.fit(-x)
