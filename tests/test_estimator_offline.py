"""End-to-end independent prediction without training files or a simulator."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.estimator_lab.portable import export


def test_explicit_payload_is_repeatable_and_has_no_simulation_source(tmp_path):
    z = tmp_path / "model.zip"
    first = export(z)
    assert export(tmp_path / "second.zip") == first
    with pytest.raises(FileExistsError):
        export(z)
    with ZipFile(z) as archive:
        names = set(archive.namelist())
        assert all(n.startswith("learned_study/") for n in names)
        assert not any(
            any(
                s in n
                for s in (
                    "synthetic",
                    "benchmark",
                    "simulate",
                    "training",
                    "lab/confirm",
                    "programs",
                    "phrase",
                    "semantic",
                    "lexical",
                    "history_episodes",
                    "outcomes",
                    "text_inputs",
                )
            )
            for n in names
        )
        for row in archive.read("learned_study/SHA256SUMS").decode().splitlines():
            ref, name = row.split("  ")
            assert ref == hashlib.sha256(archive.read("learned_study/" + name)).hexdigest()
        assert not any(Path(k).suffix in (".jsonl", ".csv", ".parquet") for k in names)


def examples(d, k):
    rng = np.random.default_rng(52019)
    c = d / "context.jsonl"
    q = d / "query.jsonl"

    def record(j, query):
        z = rng.normal()
        x = {"id": str(j)}
        if k == "binary":
            x.update(
                notes=[
                    {
                        "day_from_index": -2 - j % 16,
                        "text": "Presented with fatigue." if z > 0 else "Back at work.",
                    }
                ],
                series={"lab|albumin|g/dL": [[-10, 3.7 + 0.21 * z]]},
            )
        elif k == "continuous":
            x.update(x=[z])
        else:
            x.update(streams={"days": [-40, -1], "values": [[z, 5.4], [z + 1.0, 2.9]]})
        if not query:
            x["treatment"] = j % 2
            if k == "binary":
                x["y"] = int(z + 0.3 * (j % 2) + rng.normal() > 0)
            if k == "continuous":
                x["y"] = float(2 * z + rng.normal() + 0.6 * (j % 2))
            if k == "rmst":
                x.update(y=float(rng.uniform(10, 780)), event=int(j % 3 > 0))
        return json.dumps(x) + "\n"

    c.write_text("".join(record(i, False) for i in range(168)))
    q.write_text("".join(record(i, True) for i in range(171, 176)))
    return c, q


@pytest.mark.parametrize("reader", ["learned_history", "learned_history_large"])
def test_clean_interpreter_on_three_endpoints(tmp_path, reader):
    z = tmp_path / "test.zip"
    export(z, Path(__file__).resolve().parents[1] / "research_models" / reader)
    with ZipFile(z) as archive:
        archive.extractall(tmp_path)
    root = tmp_path / "learned_study"
    runner = root / "run.py"
    env = {
        **os.environ,
        "PYTHONPATH": "",
        "CUDA_VISIBLE_DEVICES": "",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    for k, extra in [("continuous", []), ("binary", ["--series"]), ("rmst", ["--horizon", "730"])]:
        c, q = examples(tmp_path, k)
        path = tmp_path / (k + ".json")
        subprocess.run(
            [sys.executable, "-I", str(runner), str(c), str(q), str(path), "--endpoint", k, *extra],
            cwd=tmp_path,
            env=env,
            check=True,
        )
        y = json.loads(path.read_text())
        assert y["context_by_arm"] == [84, 84]
        assert y["endpoint"] == k
        assert [r["id"] for r in y["patients"]] == list(map(str, range(171, 176)))
        stats = np.array([[r[f] for f in ("mu0", "mu1", "cate")] for r in y["patients"]])
        assert np.isfinite(stats).all()
        np.testing.assert_allclose(stats[:, 1] - stats[:, 0], stats[:, 2], atol=1e-5)
        assert y["ate"] == pytest.approx(stats[:, 2].mean(), abs=1.0e-5)
        if k != "continuous":
            assert np.min(stats[:, :2]) >= 0 and np.max(stats[:, :2]) <= (
                1.0 if k == "binary" else 730.0
            )
        if k == "binary":
            assert y["text"]["shared_columns"] > 0 and y["series"]["series_columns"] > 0
