"""Verify the distributable learned reader directly from the file API."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.estimator_lab.confirm_models import digest
from scripts.estimator_lab.predict import study


def test_packaged_learned_reader(tmp_path):
    root = Path(__file__).resolve().parents[1] / "research_models" / "learned_history"
    assert (
        digest(root / "model.json")
        == "0e6df58eedc4e9ae72459f8945466d3f94b308990a03326c5d85a49a4eb43fdf"
    )
    gen = np.random.default_rng(8904)
    path = tmp_path / "c.jsonl"
    q = tmp_path / "q.jsonl"
    out = tmp_path / "pred.json"

    def chart(i):
        return [
            {
                "text": "Follow up. " + "Notes reviewed. " * int(i % 4 + 1) + str(i % 12),
                "day_from_index": -float(i % 60),
            }
        ]

    with path.open("w") as f:
        for i in range(140):
            f.write(
                json.dumps(
                    {
                        "id": str(i),
                        "notes": chart(i),
                        "treatment": int(gen.integers(2)),
                        "y": int(gen.integers(2)),
                    }
                )
                + "\n"
            )
    q.write_text(json.dumps({"id": "next", "notes": chart(400)}) + "\n")
    args = SimpleNamespace(
        model=root,
        context=path,
        query=q,
        out=out,
        device="cpu",
        endpoint="binary",
        embedded=0,
        horizon=None,
        language_model=None,
    )
    args.learn_numbers = True
    with pytest.raises(ValueError, match="additional text modes"):
        study(args)
    assert not out.exists()
    args.learn_numbers = False
    study(args)
    data = json.loads(out.read_text())
    assert data["text"]["reader"] == "learned_history"
    assert data["text"]["shared_columns"] == 64
    assert data["text"]["local_method"] == "rotation"
    assert data["patients"][0]["id"] == "next"
    p = data["patients"][0]
    assert 0 <= p["mu1"] <= 1 and 0 <= p["mu0"] <= 1
    assert data["ate"] == pytest.approx(p["mu1"] - p["mu0"])
    assert out.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        study(args)
