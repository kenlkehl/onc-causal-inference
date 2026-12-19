import itertools

import numpy as np
import pytest
import torch

from oci.note_learning.full_text import Architecture, Packed
from oci.paired_records import spectrum as s
from oci.trajectory_learning.encoder import Config
from scripts.estimator_lab.series_teacher import recurrent


def test_exact_average_of_every_disjoint_pair_of_pairs():
    rng = torch.Generator().manual_seed(248)
    f = torch.randn(6, 4, dtype=torch.double, generator=rng, requires_grad=True)
    g = torch.randn(6, 4, dtype=torch.double, generator=rng, requires_grad=True)
    brute = torch.stack(
        [
            ((f[i] - f[j]) @ (g[k] - g[l])).square() / 4
            for i, j, k, l in itertools.permutations(range(len(f)), 4)
        ]
    ).mean()
    value = s.covariance_product(f, g)
    torch.testing.assert_close(value, brute)
    torch.testing.assert_close(
        torch.autograd.grad(value, (f, g)), torch.autograd.grad(brute, (f, g))
    )
    torch.testing.assert_close(s.criterion(f, g), s.criterion(-g + 3.0, -f - 2.0))
    with pytest.raises(ValueError):
        s.criterion(f[:3], g[:3])


def test_unpaired_people_cannot_supply_a_shared_signal():
    rng = torch.Generator().manual_seed(83)
    x = torch.randn(2500, 15, generator=rng)
    z = torch.randn(2500, 15, generator=rng)
    p = 0.7
    y = p * x + (1 - p * p) ** 0.5 * z
    alpha = (p - 0.05) ** 0.5
    a = s.criterion(alpha * x, alpha * y, 0.05)
    assert a.sum().item() == pytest.approx(-((p - 0.05) ** 2), abs=0.03)
    assert s.criterion(alpha * x, alpha * z, 0.05).sum() > 0.35


def test_groups_and_transformed_targets():
    rng = np.random.default_rng(772)
    site = np.repeat([0, 1, 2, 3], [31, 10, 24, 12])
    ix = np.flatnonzero(np.arange(len(site)) % 3 != 2)
    groups = s.indices(ix, site, 8, 71)
    assert all(4 <= len(i) <= 8 and len(np.unique(site[i])) == 1 for i in groups)
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), ix)
    x = rng.normal(size=(len(site), 9))
    one, ss = recurrent(x, site, ix, k=5)
    x[np.setdiff1d(np.arange(len(x)), ix)] += 100.0
    two, tt = recurrent(x, site, ix, k=5)
    np.testing.assert_array_equal(one[ix], two[ix])
    np.testing.assert_array_equal(ss, tt)
    with pytest.raises(ValueError):
        recurrent(x, site, ix[site[ix] != 0], k=5)


def test_train_gradients_and_single_person_inference():
    torch.manual_seed(1)
    model = s.Paired(Architecture(25, dim=12, width=24), Config(3, 1, width=24), k=8)
    tokens = torch.randint(2, 25, (12, 32 + 8))
    batch = Packed(tokens, torch.arange(12), torch.arange(12), -torch.arange(12).float(), 12)
    series = (torch.randn(24, 3), torch.arange(24) % 36, 12)
    f, g = model(batch, series)
    s.criterion(f, g).sum().backward()
    assert all(t.grad is not None and t.grad.isfinite().all() for t in model.parameters())
    model.eval()
    with torch.no_grad():
        f, g = model(batch, series)
        single = Packed(
            tokens[:1],
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1),
            1,
        )
        a, b = model(single, (series[0][:3], series[1][:3], 1))
        torch.testing.assert_close(a, f[:1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b, g[:1], atol=1e-5, rtol=1e-5)


def test_pair_links_different_record_orders(tmp_path):
    from oci.trajectory_learning.observations import Records
    from scripts.estimator_lab.paired_histories import pair

    name = "example"
    text = tmp_path / "indirect" / name
    numeric = tmp_path / "develop" / "example.npz"
    text.mkdir(parents=True)
    numeric.parent.mkdir(parents=True)
    ids = np.array([44, 78, 11, 63])
    expected = np.array([11, 63, 78, 44])
    np.savez(
        text / "records.npz",
        split="indirect",
        sha="test",
        tokens=np.arange(5),
        notes=np.arange(5),
        days=-np.arange(4),
        patients=ids,
    )
    ids.astype("<u2").tofile(text / "tokens.bin")
    record = Records.from_series([{"k": [(-2.0, int(val))]} for val in expected])
    record.save(numeric, expected, "other")
    history, time, perm = pair(tmp_path, tmp_path, "indirect", name, "test", expected)
    np.testing.assert_array_equal(history.tokens[perm], expected)
    np.testing.assert_array_equal(history.tokens[time.row], time.value)
    with pytest.raises(ValueError):
        pair(tmp_path, tmp_path, "indirect", name, "test", np.array([11, 63, 63, 44]))


def test_recovery_of_repeated_views_with_independent_noise():
    from scripts.estimator_lab.paired_read import axes

    rng = np.random.default_rng(591)
    z = rng.normal(size=(2000, 4))
    x = np.column_stack([z @ rng.normal(size=(4, 8)), rng.normal(size=(len(z), 4))])
    targets = np.tile(z, (1, 10)) + 0.4 * rng.normal(size=(len(z), 40))
    projection, _ = axes(x, targets, np.arange(len(z)) % 6, rank=4)
    y = projection.transform(x)
    assert np.abs(np.corrcoef(z.T, y.T)[:4, 4:]).max(1).min() > 0.90
