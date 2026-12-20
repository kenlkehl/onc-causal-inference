"""One numeric encoding pass, two independent uses for each mention."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from oci.estimator_lab.api import Estimator
from oci.representation_lab import pairing, random_curves
from oci.representation_lab import study_time as time
from oci.representation_lab.number_inference import JoinedReader
from oci.trajectory_learning.inference import SeriesEstimator
from oci.trajectory_learning.observations import Records
from scripts.estimator_lab import portable_numbers

ROOT = Path(__file__).resolve().parents[1] / "research_models"


class Label(torch.nn.Module):
    channels = ("a", "b")

    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(3))

    def forward(self, x):
        return x + self.bias


def batch(rows):
    # Five dates per patient, two repeated measurements, a weak second
    # classification and an unrelated number on the same date.
    patient = np.repeat(np.asarray(rows), 5)
    offset = np.tile(np.arange(5), len(rows))
    units = np.column_stack(
        [patient + offset**2 + 0.5, patient - 2 * offset, patient, patient * 30]
    )
    score = [[0, 5, 0], [0, 0, 4], [0, 0.5, 0.5], [3, 0, 0]]
    return SimpleNamespace(
        anchors=torch.tensor(score * len(patient), dtype=torch.float32),
        days=(offset - 10).astype(np.float32),
        lengths=np.full(len(rows), 5),
        mention_note=torch.arange(len(patient)).repeat_interleave(4),
        values=torch.tensor(units.reshape(-1), dtype=torch.float32),
    )


@pytest.mark.parametrize("mode", time.MODES)
def test_batches_match_offline_extraction_and_do_not_fit_to_queries(mode):
    n = 27
    tagger = Label().eval()
    trace = time.Mentions(tagger, mode, "test")(n, 4)
    # One patient in each split has no notes.
    trace.context(np.arange(11), batch(np.arange(11)))
    trace.context(np.arange(11, n - 1), batch(np.arange(11, n - 1)))
    trace.query(np.arange(3), batch(np.arange(n, n + 3)))
    z, info = trace.finish()
    assert info["columns"] == 8 and info["context"]["with_data"] == 26
    assert info["query"]["with_data"] == 3 and info["query"]["readings"] == 30
    assert np.isnan(z[[n - 1, n + 3]]).all()
    source = batch(np.r_[0 : n - 1, n : n + 3])
    ref = pairing.predict(
        tagger,
        SimpleNamespace(
            rows=np.arange(n + 4),
            values=source.values.numpy(),
            anchors=source.anchors.numpy(),
            patient=np.r_[0, np.cumsum([5] * (n - 1) + [0, 5, 5, 5, 0])],
            mention_ptr=np.arange(len(source.days) + 1) * 4,
            days=source.days,
        ),
    )
    data, score = trace.measurements()
    for col in ("row", "day", "value", "channel"):
        np.testing.assert_array_equal(getattr(data, col), getattr(ref.records, col))
    np.testing.assert_array_equal(score, ref.score)
    alt = time.Mentions(tagger, mode, "test")(n, 2)
    alt.context(np.arange(n - 1), batch(np.arange(n - 1)))
    alt.query([0, 1], batch([n, 9000]))
    w, _ = alt.finish()
    np.testing.assert_allclose(
        w[: n + 1], z[: n + 1], rtol=1e-9, atol=1e-9, equal_nan=True
    )
    with pytest.raises(ValueError, match="out-of-range"):
        trace.context([n], batch([1]))
    with pytest.raises(ValueError, match="repeated"):
        trace.query([0], batch([9]))


def test_no_qualifying_measurements_works_without_borrowing_from_query():
    for mode in time.MODES:
        tr = time.Mentions(Label().eval(), mode, "test")(75, 22)
        tr.query(np.arange(22), batch(np.arange(22)))
        z, info = tr.finish()
        assert z.shape == (97, 0) and info["status"] == "insufficient_repeats"
        tr.context([0], batch([0]))
        assert tr.finish()[0].shape == (97, 0)
        raw, conf = tr.measurements()
        with pytest.raises(ValueError, match="probability"):
            time.paths(raw, 75, mode, conf + 2)
        empty = time.Mentions(Label().eval(), mode, "test")(5, 2)
        assert empty.finish()[0].shape == (7, 0)


def test_series_order_and_disjoint_inputs():
    class Series:
        def read(self, series, **kwargs):
            return np.full((len(series), 2), 5.0), {"channels": 1}

    m = SeriesEstimator({}, JoinedReader(None, None), Series())
    with pytest.raises(ValueError, match="separate series"):
        time.attach(m, None, mode="curves", tagger=ROOT)
    with pytest.raises(ValueError, match="mode|once"):
        time.attach(m, None, mode="invalid")
    n = 64
    x = np.random.default_rng(11).normal(size=(n + 3, 8))
    rows = [{"test": [(-t, i + t) for t in range(5)]} for i in range(n + 3)]
    rows[-1] = {"unknown": [(0, 10)]}
    z, _ = random_curves.features(Records.from_series(rows), n)
    model = time.attach(m, None, mode="curves")
    study, info = model.study(
        y=np.arange(n) % 2,
        treatment=np.arange(n) % 3 > 0,
        endpoint="binary",
        series=rows[:n],
        query_series=rows[n:],
        x=x[:n],
        query_x=x[n:],
        embedded=3,
    )
    ref = np.column_stack([x[:, :5], np.full((n + 3, 2), 5.0), z, x[:, -3:]])
    np.testing.assert_allclose(study.x, ref[:n])
    np.testing.assert_allclose(study.query, ref[n:], equal_nan=True)
    assert info["time_features"]["source"] == "series"
    assert info["time_features"]["query"]["with_data"] == 2
    assert study.embedded == 3


def test_tagger_is_anonymous_and_snapshot_bound(tmp_path):
    numbers = ROOT / "learned_numbers"
    model = Estimator({}, JoinedReader(None, SimpleNamespace(device="cpu")))
    folder = tmp_path / "learned_mentions"
    shutil.copytree(ROOT / "learned_mentions", folder)
    with pytest.raises(ValueError, match="require"):
        time.attach(model, numbers, mode="curves")
    rng = torch.random.get_rng_state()
    fitted = time.attach(model, numbers, mode="modes", tagger=folder)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert fitted.reader.timeline.tagger.channels == tuple(
        f"channel_{i:02}" for i in range(38)
    )
    assert model.reader.timeline is None
    with pytest.raises(ValueError, match="once"):
        time.attach(fitted, numbers, mode="modes", tagger=folder)
    with (folder / "mentions.pt").open("ab") as f:
        f.write(b"extra")
    with pytest.raises(ValueError, match="damaged"):
        time.attach(model, numbers, mode="curves", tagger=folder)
    spec = json.loads((folder / "model.json").read_text())
    spec["threshold"] = 0.3
    (folder / "model.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="mismatched"):
        time.attach(model, numbers, mode="curves", tagger=folder)


def test_offline_bundle_supports_time_options(tmp_path):
    archive = tmp_path / "trial.zip"
    portable_numbers.export(
        archive, ROOT / "learned_numbers", tagger=ROOT / "learned_mentions"
    )
    with ZipFile(archive) as zipped:
        assert {
            Path(i).name for i in zipped.namelist() if "/learned_mentions/" in i
        } == {"model.json", "mentions.pt"}
        zipped.extractall(tmp_path)
    base = tmp_path / "learned_study"
    command = "import sys; sys.path.insert(0,sys.argv[1]); from oci.representation_lab.study_time import Tagger, MODES; assert len(MODES)==2; Tagger(('x',)).eval()"
    subprocess.run(
        [sys.executable, "-I", "-c", command, str(base)], check=True, cwd=tmp_path
    )
