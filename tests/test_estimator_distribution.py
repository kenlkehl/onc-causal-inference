from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from oci.estimator_lab.study import Study
from scripts.estimator_lab.distribution import describe, load


def episode():
    x = np.zeros((12, 2))
    y = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
    a = np.tile([0, 1], 3)
    s = Study(x, np.tile(a, 2), np.tile(y, 2), x[:6], "binary")
    return SimpleNamespace(context=s, response=y, assigned=a)


def test_distribution_uses_assigned_outcomes_only():
    ep = episode()
    d = describe(ep)
    assert d["contrast"] == pytest.approx(1 / 3)
    assert d["noise"] == pytest.approx(2 / 9)
    ep.assigned.fill(0)
    with pytest.raises(ValueError):
        describe(ep)


def test_replay_matches_fit_files(tmp_path):
    d = pd.DataFrame([{**describe(episode()), "index": j} for j in range(5)])
    info = np.tile([0, 12, 2, 0, 0.5, 0.5, 0.5, 1.0], (5, 1))
    info[2, -1] = 0
    np.savez(tmp_path / "block_000000.npz", info=info, index=np.arange(5), digest="ok")
    f = load(d, 5, tmp_path, "ok", 7102)
    assert f.role.iloc[2] == "unsupported"
    np.testing.assert_allclose(f["baseline"], 1 / 3)
    with pytest.raises(ValueError):
        load(d, 5, tmp_path, "other", 7102)
    d.loc[1, "observed"] = 0.6
    with pytest.raises(AssertionError):
        load(d, 5, tmp_path, "ok", 7102)
