import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from oci.note_learning.directions import Projection
from oci.note_learning.full_text import Architecture, FullReader
from oci.note_learning.inference import ARTIFACTS, load
from oci.note_learning.reference import Reference
from oci.note_learning.utility import WIDTH, Utility
from scripts.estimator_lab.confirm_models import digest
from scripts.estimator_lab.history_bundle import build


def make(tmp, local_method="rotation"):
    from tokenizers import Tokenizer, models

    torch.manual_seed(256)
    letters = list("abcdefg .")
    tokenizer = Tokenizer(
        models.BPE({v: i for i, v in enumerate(["<pad>", "<mask>"] + letters)}, [])
    )
    tokens = tmp / "tokenizer.json"
    tokenizer.save(str(tokens))
    sha = digest(tokens)
    n = len(letters) + 2
    config = Architecture(n, dim=8, width=12)
    torch.save(
        {"config": asdict(config), "tokenizer": sha, "reader": FullReader(config).state_dict()},
        tmp / "sequence.pt",
    )
    p = Projection(np.zeros(12), np.eye(12)[:, :5], np.eye(5), np.ones(5))
    p.save(tmp / "basis.npz", digest(tmp / "sequence.pt"))
    ref = Reference(sha, {(2,): (8.0, 14.0), (8,): (12.0, 30.0)}, 16)
    ref.save(tmp / "reference.npz")
    model = Utility(width=8)
    with torch.no_grad():
        model.net[-1].bias.fill_(0.75)
    meta = {
        "config": {"width": 8},
        "info": {"tokenizer": sha, "vocab": n, "background_sha": digest(tmp / "reference.npz")},
    }
    torch.save(
        {
            "meta": meta,
            "weights": model.state_dict(),
            "center": torch.zeros(WIDTH),
            "scale": torch.ones(WIDTH),
            "target_scale": torch.ones(2),
        },
        tmp / "utility.pt",
    )
    sources = {k: tmp / k for k in ARTIFACTS}
    sources["regression.npz"] = (
        Path(__file__).resolve().parents[1] / "research_models/study_effects/regression.npz"
    )
    folder = tmp / "reader"
    build(folder, sources, rank=5, local_method=local_method)
    return folder


def chart(i):
    return [
        {
            "text": "aa bbc " + "c" * int(i % 5 + 1) + " e. " + ("f" if i % 2 else "g"),
            "day_from_index": -float(i % 9),
        },
        {"text": "e d " + ("a" * int(i % 3 + 1)), "day_from_index": -float(i + 10)},
    ]


@pytest.mark.parametrize("method", ["rotation", "volume"])
def test_context_and_query_alignment(tmp_path, method):
    path = make(tmp_path, method)
    state = torch.get_rng_state()
    model = load(path)
    torch.testing.assert_close(torch.get_rng_state(), state)
    docs = [chart(i) for i in range(80)]
    docs[1] = None
    q = [chart(81), [], None, chart(99)]
    a, b, s = model.reader.read(docs, q)
    assert s["local_method"] == method
    assert s["local_status"] == "active" and s["missing_histories"] == 1
    assert s["missing_query_histories"] == 2 and s["local_columns"] == 5
    assert np.isnan(a[1]).all() and np.isnan(b[1:3]).all()
    h, c = model.reader.fit(docs)
    np.testing.assert_allclose(c, a, atol=1e-5)
    np.testing.assert_allclose(h.read(q[::-1]), b[::-1], atol=1.0e-5)
    np.testing.assert_allclose(h.read(q[:1]), b[:1], atol=1.0e-5)
    np.testing.assert_allclose(h.read([docs[5]]), a[5:6], atol=1.0e-5)
    query = h.read([None, []])
    assert query.shape == (2, 10) and np.isnan(query).all()
    d = load(path, max_adaptation=12)
    x, y, info = d.reader.read(docs, q)
    np.testing.assert_allclose(x[:, :5], a[:, :5], atol=1.0e-5)
    assert info["local_contexts"] == 12 and y.shape[0] == 4 and np.isnan(x[1]).all()
    with pytest.raises(ValueError):
        model.reader.fit([None, []])
    with pytest.raises(ValueError):
        h.read([[{"text": "a", "day_from_index": 0.1}]])
    with pytest.raises(ValueError):
        model.reader.read(docs, [])
    _, _, info = model.reader.read([chart(0)] * 6, q)
    assert info["local_columns"] == 0
    _, _, info = model.reader.read([chart(1), chart(2)], q)
    assert info["local_columns"] == 0


@pytest.mark.parametrize("endpoint", ["binary", "continuous", "rmst"])
def test_end_to_end_with_or_without_a_table(endpoint, tmp_path):
    model = load(make(tmp_path))
    rng = np.random.default_rng(500)
    n = 192
    a = rng.integers(0, 2, n)
    y = rng.normal(size=n)
    extras = {}
    if endpoint == "binary":
        y = (y > 0).astype(float)
    if endpoint == "rmst":
        y = 80 + 30 * np.tanh(y)
        extras = {"event": np.ones(n), "horizon": 95.0}
    inp = dict(
        endpoint=endpoint,
        treatment=a,
        y=y,
        notes=[chart(j) for j in range(n)],
        query_notes=[None, chart(40), chart(62)],
        **extras,
    )
    if endpoint == "continuous":
        inp.update(x=rng.normal(size=(n, 3)), query_x=rng.normal(size=(3, 3)))
    p = model.predict(**inp, diagnostics=True)
    for name in ("cate", "mu0", "mu1"):
        assert p[name].shape == (3,) and np.isfinite(p[name]).all()
    np.testing.assert_allclose(p["cate"], p["mu1"] - p["mu0"])
    assert p["ate"] == pytest.approx(np.mean(p["cate"]))


def test_load_integrity(tmp_path):
    root = make(tmp_path)
    f = root / "reference.npz"
    f.write_bytes(f.read_bytes() + b"more")
    with pytest.raises(ValueError, match="damaged"):
        load(root)
    spec = root / "model.json"
    d = json.loads(spec.read_text())
    d["sha256"]["reference.npz"] = digest(f)
    spec.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="background"):
        load(root)
