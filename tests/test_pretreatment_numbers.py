import numpy as np
import pytest

from scripts.estimator_lab import pretreatment_numbers as study


def test_only_reference_patients_can_define_targets():
    rng = np.random.default_rng(243)
    x = rng.normal(size=(4000, 20))
    site = np.arange(len(x)) % 4
    x[:, 0] = x[:, -1] + 0.02 * rng.normal(size=len(x))
    x[:, 1] = 5 + site
    tr = np.arange(3000)
    target = study.targets(x, site, tr, 3)
    assert abs(np.corrcoef(target[tr, 0], target[tr, -1])[0, 1]) < 0.3
    np.testing.assert_allclose(target[:, 1], 0.0)
    x[len(tr) :] = rng.normal(size=(1000, x.shape[1])) * 1e4
    check = study.targets(x, site, tr, 3)
    np.testing.assert_array_equal(target[tr], check[tr])
    assert np.isfinite(check).all() and abs(check).max() <= 5
    with pytest.raises(ValueError):
        study.targets(x, site, np.r_[tr, tr[0]], 3)


def test_shards_match_actual_patient_order(tmp_path):
    raw = tmp_path / "auxiliary" / "A"
    raw.mkdir(parents=True)
    rows = np.random.default_rng(131).permutation(310)
    np.savez(raw / "records.npz", patients=rows)
    idx = study.selected(tmp_path, [("A", np.sort(rows))], 4)
    np.testing.assert_array_equal(idx, np.r_[rows[:64], rows[256:]])
    with pytest.raises(AssertionError):
        study.selected(tmp_path, [("A", np.arange(310) + 1)], 4)
