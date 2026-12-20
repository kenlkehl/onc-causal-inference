import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.estimator_lab import sequence_studies as seq


def test_sequence_sources_and_widths(monkeypatch, tmp_path):
    s = seq.DEVELOP[0]
    kw = SimpleNamespace(work=tmp_path, out=tmp_path)
    f = kw.work / "recorded/develop"
    f.mkdir(parents=True)
    np.savez(f / (s + ".npz"), rows=np.arange(17))
    m = {
        "view_large": np.full((17, 144), 1.0),
        "view_temporal": np.full((17, 108), 2.0),
        "view_longitudinal": np.full((17, 128), 2.0),
    }
    for k, v in seq.METHODS.items():
        width = 108 if k.startswith("notes") else 128
        m[v] = np.full((17, width * (2 if k.endswith("_wide") else 1)), 3.0)
    src = {k: "ok" for k in m}
    monkeypatch.setattr(seq.reader_panel, "load", lambda *_: (m, src))
    spec = {"inputs": {s: "ok"}}
    fitted, old, ids = seq.features(kw, 0, spec)
    assert len(fitted) == 4
    np.testing.assert_array_equal(ids, np.arange(17))
    for k, x in fitted.items():
        width = 108 if k.startswith("notes") else 128
        assert x.shape == (17, 144 + width * (2 if k.endswith("_wide") else 1))
        assert (old[:, :144] == x[:, :144]).all()
        assert (x[:, 144:] == 3).all()
        assert (old[:, 144:] == 2).all()
    m["view_notes_both_wide"][0, 0] = 2
    with pytest.raises(AssertionError):
        seq.features(kw, 0, spec)
    m["view_notes_both_wide"][0, 0] = 3
    m["view_temporal"][1, 0] = np.nan
    with pytest.raises(ValueError):
        seq.features(kw, 0, spec)
    m["view_temporal"][1, 0] = 2
    src["view_notes_both"] = "bad"
    with pytest.raises(ValueError):
        seq.features(kw, 0, spec)


def test_reject_numerical_disagreement():
    x = {"a": 0.1, "b": 0.2}
    assert seq.discrepancy(x, x) == 0
    for v in ({"a": 0.1}, {"a": 0.1, "b": 0.3}, {"a": 0.1, "b": np.nan}):
        with pytest.raises(ValueError):
            seq.discrepancy(x, v)


def test_reject_different_studies_even_after_reloading(tmp_path):
    ref = {"cohort": "s", "frozen": "key", "study": "abc", "supported": True}
    detail = {"law": "case", "ot": "binary", "policy": "random"}
    data = {"spec": ref, "details": detail, "scores": {"notes": {"dmse": 0.01}}}
    p = tmp_path / "replay.json"
    p.write_text(json.dumps(data))
    copy = json.loads(p.read_text())
    assert seq.ref.checked(copy, ref, detail, ["notes"]) == data["scores"]
    for new in ({**ref, "study": "def"}, {**ref, "supported": False}):
        with pytest.raises(ValueError):
            seq.ref.checked(copy, new, detail, ["notes"])
    with pytest.raises(ValueError):
        seq.ref.checked(copy, ref, detail, ["records"])
