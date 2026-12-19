import numpy as np
import pytest

from scripts.estimator_lab.swap_projection import align, check, partitions, people


def panel():
    groups = [("a", np.arange(100, 140)), ("b", np.arange(40))]
    ids, site, r, tr, va = partitions(groups)
    rows = np.r_[np.arange(0, 40, 2), np.arange(139, 99, -2)]
    meta = {
        "order": people(rows),
        "train": people(rows[np.isin(rows, ids[tr])]),
        "valid": people(rows[np.isin(rows, ids[va])]),
    }
    labels = {
        "partitions": people(np.r_[tr, va, site]),
        "trials": None,
        "train_sha": people(ids[tr]),
        "valid_sha": people(ids[va]),
        "ref_sha": people(ids[r]),
    }
    return groups, rows, meta, labels


def test_historical_fold_order():
    g, h, m, l = panel()
    indices, site, tr, va, r = align(g, h, m, l)
    np.testing.assert_array_equal(np.r_[g[0][1], g[1][1]][indices], h)
    np.testing.assert_array_equal(site, (h < 100).astype(int))
    np.testing.assert_array_equal(
        np.sort(np.r_[tr, va, np.flatnonzero(r)]), np.arange(len(h))
    )


def test_fail_on_mismatched_historical_labels():
    g, h, m, l = panel()
    for changed in [dict(l, trials="responses"), dict(l, train_sha="new")]:
        with pytest.raises(ValueError):
            align(g, h, m, changed)
    for changed in [h[::-1], np.r_[h, h[:1]], h + 1]:
        with pytest.raises(ValueError):
            align(g, changed, m, l)


def test_replay_numerics():
    z = np.ones((6, 80))
    check(z, z + 1.0e-6)
    with pytest.raises(AssertionError):
        check(z, z + 0.01)
    with pytest.raises(ValueError):
        check(z[:, :-1], z)
