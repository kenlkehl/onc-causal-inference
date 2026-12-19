from types import SimpleNamespace

import numpy as np
import pytest

from scripts.estimator_lab.open_studies import inputs, options, source


class ObservableOnly:
    def __init__(self):
        self.outcome_type = "binary"
        self.A_ctx = np.arange(20) % 2
        self.Y_ctx = (np.arange(20) // 2) % 2
        self.X_manual_ctx = np.ones((20, 3))
        self.X_manual_q = np.zeros((4, 3))
        row = SimpleNamespace(
            labs={"m": [(-3, 7)]},
            vitals={"m": [(-4, 9)]},
            pros={},
            notes=[SimpleNamespace(day=-4, text="example")],
        )
        self.histories_ctx = [row] * 20
        self.histories_q = [row] * 4

    def __getattr__(self, name):
        raise AssertionError("tried to access additional field " + name)


def test_other_development_adapter():
    base, data = inputs(ObservableOnly())
    assert set(base) == {"endpoint", "y", "treatment"}
    assert set(data) == {"x", "notes", "series"}
    runs = dict(options(base, data))
    assert set(runs) == {"all", "series", "x", "notes", "expanded"}
    assert set(runs["notes"]) == {"endpoint", "y", "treatment", "notes", "query_notes"}
    assert runs["series"]["query_series"][0] == {"0.m": [(-3, 7)], "1.m": [(-4, 9)]}
    assert runs["notes"]["notes"][0] == [{"day_from_index": -4, "text": "example"}]
    s = ObservableOnly()
    s.histories_ctx = s.histories_q = None
    assert set(dict(options(*inputs(s)))) == {"all"}


def test_read_only_explicit_suite_files(tmp_path):
    with pytest.raises(ValueError):
        source(tmp_path)
    d = tmp_path / "swarm_bench_v1"
    d.mkdir()
    for name in ("schema", "oracles", "tier1_dev", "dgp_core"):
        (d / (name + ".py")).write_text("raise AssertionError")
    with pytest.raises(ValueError):
        source(tmp_path)
