import numpy as np
import pytest

from scripts.estimator_lab.history_overlap import compare, inventory


def build(path, label, ids, start):
    path.mkdir()
    records = np.array([np.arange(i, i + 65, dtype="<u2") for i in start])
    records.tofile(path / "tokens.bin")
    np.savez(
        path / "records.npz",
        sha="hash",
        patients=ids,
        days=[-1, 0],
        notes=[0, 1, 2],
        tokens=[0, 65, 130],
        split=label,
    )
    return (label, label, path, np.array(ids))


def test_detect_shared_text_with_distinct_people(tmp_path):
    work = [
        build(tmp_path / "a", "auxiliary", [0, 1], [3, 4]),
        build(tmp_path / "b", "extra", [2, 3], [4, 5]),
    ]
    assert inventory(list("abcd"), work) == 4
    result = compare(work, "hash")
    assert result[1]["repeated_history"] == 1
    assert result[1]["same_as_train"] == 1
    assert result[1]["patients_with_match"] == 1
    assert result[1]["on_index"] == 1
    with pytest.raises(ValueError):
        inventory(list("abca"), work)
    with pytest.raises(ValueError):
        inventory(list("abcd"), work + [work[1]])
    with pytest.raises(ValueError):
        compare(work, "different")
