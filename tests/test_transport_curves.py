import numpy as np
import pytest

from scripts.estimator_lab.transport_curves import arrays


def test_checked_panel(tmp_path):
    f = tmp_path / "0.npz"
    data = {
        "pfn": np.ones((6, 80)),
        "text": np.full((6, 4), np.nan),
        "recorded": np.zeros((6, 128)),
    }
    rows = np.arange(6)
    np.savez(f, rows=rows, **data)
    assert set(arrays(f, rows)) == set(data)
    with pytest.raises(AssertionError):
        arrays(f, rows[::-1])
    for key, x in (
        ("text", np.ones((6, 5))),
        ("text", np.ones((7, 4))),
        ("pfn", np.full((6, 80), np.nan)),
        ("t", rows),
    ):
        np.savez(f, rows=rows, **{**data, key: x})
        with pytest.raises(ValueError):
            arrays(f, rows)
