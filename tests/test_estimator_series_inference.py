import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oci.estimator_lab.api import Estimator
from oci.note_learning.directions import Projection
from oci.trajectory_learning import encoder as enc
from oci.trajectory_learning import inference as inf
from oci.trajectory_learning.panel import Scale
from scripts.estimator_lab import predict, series_bundle
from scripts.estimator_lab.confirm_models import digest


def build(tmp_path):
    model = enc.Encoder(enc.Config(channels=2, targets=3, width=8)).eval()
    scale = Scale(("k", "u"), (0.0, 1.0), (1.0, 2.0), 20.0)
    path = tmp_path / "fitted.pt"
    enc.save(model, scale, {}, path)
    proj = Projection(np.zeros(8), np.eye(8)[:, :4], np.eye(4), np.ones(4))
    basis = tmp_path / "proj.npz"
    proj.save(basis, digest(path))
    directory = tmp_path / "bundle"
    series_bundle.save(path, basis, directory)
    return directory


def test_schema_and_effect_of_other_query_patients(tmp_path):
    root = build(tmp_path)
    state = torch.random.get_rng_state()
    reader = inf.load(root)
    assert torch.equal(state, torch.random.get_rng_state())
    first = {"k": [(-3.0, 1.0), (-15.0, 3.0)]}
    z, info = reader.read([first, {"u": [(-7, 4)]}, {"unknown": [(0, 2)]}, None])
    assert np.isnan(z[2:]).all() and info == {
        "missing": 2,
        "matched": 3,
        "unrecognized": 1,
        "channels": 2,
    }
    np.testing.assert_allclose(z[:1], reader.read([first])[0], rtol=1.0e-5, atol=1.0e-6)
    assert np.isnan(reader.read([None])[0]).all()
    with pytest.raises(ValueError, match="no context"):
        reader.read([{"other": [(-2, 8)]}], context=True)
    for invalid in ([(1.0, 2.0)], [(1e-60, 4.0)], [(0, np.inf)], [(True, 2.0)], [(0, "0.3")]):
        with pytest.raises(ValueError):
            reader.read([{"k": invalid}])
    with (root / "basis.npz").open("ab") as broken:
        broken.write(b"xx")
    with pytest.raises(ValueError, match="damaged"):
        inf.load(root)


def test_same_study_and_preservation_of_embeddings(tmp_path):
    model = inf.attach(Estimator({}), build(tmp_path))
    n = 67
    quer = [{"u": [(-2, 6)]}, {"u": [(-23, 4)]}]
    left = [{"k": [(-3, i)]} for i in range(n)]
    args = {
        "treatment": np.arange(n) % 2,
        "y": np.arange(n) % 3,
        "endpoint": "continuous",
        "series": left,
        "query_series": quer,
    }
    s, info = model.study(**args)
    assert info["series_channels"] == 1 and info["series_columns"] == 4
    assert s.x.shape == (n, 4)
    x = np.random.default_rng(71).normal(size=(n + 2, 7))
    t, _ = model.study(x=x[:n], query_x=x[n:], embedded=3, **args)
    np.testing.assert_allclose(t.x, np.column_stack([x[:n, :4], s.x, x[:n, 4:]]))
    np.testing.assert_allclose(t.query, np.column_stack([x[n:, :4], s.query, x[n:, 4:]]))
    assert t.embedded == 3
    with pytest.raises(ValueError):
        model.study(embedded=1, **args)
    with pytest.raises(ValueError, match="query series"):
        model.study(x=x[:n], query_x=x[n : n + 1], **args)


def test_prediction_cli_with_released_model(tmp_path):
    root = Path(__file__).resolve().parents[1] / "research_models"
    args = SimpleNamespace(
        context=tmp_path / "ctx",
        query=tmp_path / "people",
        out=tmp_path / "out",
        horizon=None,
        embedded=0,
        language_model=None,
        device="cpu",
        endpoint="binary",
        model=root / "learned_history",
        series_model=root / "learned_series",
    )
    rng = np.random.default_rng(771)

    def sample(i, *, context):
        row = {
            "id": f"visit-{i}",
            "series": {"vital|weight_kg": [[-4, 69.0 + rng.normal()]], "other": [[-1, 1]]},
            "notes": [{"day_from_index": -4, "text": "A few days after discharge " + str(i % 4)}],
        }
        if context:
            row.update(treatment=i % 2, y=int(rng.uniform() < 0.46))
        return json.dumps(row) + "\n"

    args.context.write_text("".join(sample(i, context=True) for i in range(128)))
    args.query.write_text("".join(sample(i + 128, context=False) for i in range(5)))
    predict.study(args)
    result = json.loads(args.out.read_text())
    assert result["series"]["series_context"] == {
        "missing": 0,
        "channels": 1,
        "matched": 128,
        "unrecognized": 128,
    }
    assert result["text"]["reader"] == "learned_history"
    assert len(result["patients"]) == 5
    for p in result["patients"]:
        assert 0 <= p["mu0"] <= 1 and 0 <= p["mu1"] <= 1
        assert p["cate"] == pytest.approx(p["mu1"] - p["mu0"])
    assert result["ate"] == pytest.approx(np.mean([p["cate"] for p in result["patients"]]))
