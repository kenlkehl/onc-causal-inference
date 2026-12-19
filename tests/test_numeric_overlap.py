import numpy as np
import pytest
import torch

from oci.longitudinal.note_numbers import _project_mentions_to_matrix
from scripts.estimator_lab.numeric_overlap import slots


def test_timing_and_identity_are_separate_ambiguities():
    x, c = slots(
        np.array([0, 0, 1, 1, 1, 2, 2, 3]),
        np.array([1.0, 0.95, 1.0, 1.0, 0.94, 1.0, 1.0, 1.0]),
        np.array([-9, -1, -10, -10, -10, -75, -1, 0]),
        np.array([3.0, 4.0, 1.0, 4.0, 1.0, 9.0, 9.0, 5.0]),
        np.array([0, 0, 0, 1, -1, -1, 1, -1]),
        5,
    )
    np.testing.assert_equal(x, [3.0, 2.5, 9.0, 5.0, np.nan])
    assert c["filled"] == 4
    assert c["ties"] == 2 and c["ties_different_values"] == 1
    assert c["older_than_latest_day"] == 1
    assert c["repeated"] == 3 and c["several_values"] == 2 and c["several_days"] == 2
    assert c["tagged"] == 3 and c["distinct_tags"] == 1
    assert c["same_day_different_values"] == 1


def test_no_hits_and_bad_targets():
    empty = np.array([], dtype="float32")
    index = empty.astype("int64")
    x, c = slots(index, empty, empty, empty, index, 3)
    assert np.isnan(x).all() and c["filled"] == 0
    with pytest.raises(ValueError):
        slots(np.array([3]), np.ones(1), np.zeros(1), np.ones(1), np.zeros(1, int), 3)


def test_match_pfn_priority_and_ties():
    gen = torch.Generator().manual_seed(3923)
    emb = torch.rand(301, 5, generator=gen)
    owners = torch.randint(8, (301,), generator=gen)
    pos = torch.rand(301, generator=gen)
    values = torch.rand(301, generator=gen)
    centers = torch.eye(5)
    emb[:2] = torch.tensor([1.0, 0, 0, 0, 0])
    pos[:2] = 1.0
    owners[:2] = 0
    x = _project_mentions_to_matrix(emb, values, owners, pos, 8, centers, tau=0.7)
    sim, cluster = (emb @ centers.T).max(1)
    idx = sim >= 0.7
    cells = owners * 5 + cluster
    actual, _ = slots(
        cells[idx].numpy(),
        (sim + 0.15 * pos)[idx].numpy(),
        pos[idx].numpy(),
        values[idx].numpy(),
        np.full(int(idx.sum()), -1),
        40,
    )
    np.testing.assert_allclose(
        x.numpy(), actual.reshape(8, 5), rtol=1e-6, equal_nan=True
    )


def test_grouped_values_can_survive_elsewhere_for_the_same_patient():
    from scripts.estimator_lab.numeric_overlap import verified_counts

    # Each of the first patient's two slots includes channel 1.
    # Patient two has two channels competing for one slot.
    counts = verified_counts(
        np.array([0, 0, 1, 2, 2, 3]),
        np.array([-2, -1, -2, -2, -3, -1]),
        np.array([3, 2, 8, 1, 1, 2]),
        np.array([1.0, 0.9, 1.0, 1.0, 0.7, 1.0]),
        np.array([0, 1, 1, 1, 0, -1]),
        4,
        2,
        ("a", "b"),
    )
    assert counts["verified"] == 3 and counts["several_verified"] == 2
    assert counts["several_verified_vary"] == 1
    assert counts["eligible"] == 4 and counts["represented"] == 3
    assert counts["last_present"] == 2 and counts["pair a & b"] == 2
