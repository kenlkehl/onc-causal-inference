import json

import numpy as np
import pytest

from scripts.estimator_lab.reader_archive import checked


def test_reject_changed_patient_or_reader(tmp_path):
    dest = tmp_path / "cache.npz"
    ids = np.array([1, 0, 3, 2])
    x = np.arange(16).reshape(4, 4)
    spec = {"checkpoint": "net", "inputs": {"a": ["df", "xz"]}}
    np.savez(dest, features=x, version=json.dumps(spec), rows=ids)
    np.testing.assert_array_equal(checked(dest, spec, ids), x)
    with pytest.raises(ValueError):
        checked(dest, spec, ids[::-1])
    with pytest.raises(ValueError):
        checked(dest, spec | {"checkpoint": "other"}, ids)
    ids[1] = ids[2]
    np.savez(dest, features=x, version=json.dumps(spec), rows=ids)
    with pytest.raises(ValueError):
        checked(dest, spec, ids)


def test_reject_corrupt_transformed_state(tmp_path):
    dest = tmp_path / "features.npz"
    ids = np.array([1, 0])
    np.savez(dest, features=np.full((2, 4), np.nan), version="{}", rows=ids)
    with pytest.raises(ValueError):
        checked(dest, {}, ids)
