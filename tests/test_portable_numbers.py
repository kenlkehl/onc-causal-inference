import json
import subprocess
import sys
from hashlib import sha256
from zipfile import ZipFile

import pytest

from scripts.estimator_lab import portable_numbers as pack


def artificial(tmp_path):
    d = tmp_path / "numbers"
    d.mkdir()
    bert = tmp_path / "bert"
    bert.mkdir()
    files = {}
    for dest, names in ((d, pack.HEAD), (bert, pack.BACKBONE)):
        digests = {}
        for k in sorted(names):
            (dest / k).write_text(k)
            digests[k] = sha256(k.encode()).hexdigest()
        files[dest] = digests
        (dest / "unlisted").write_text("must be excluded")
    history = json.loads(
        (pack.MODEL / "learned_history_large" / "model.json").read_text()
    )
    info = {
        "format": "research_note_numbers_v1",
        "sha256": files[d],
        "backbone": files[bert],
        "config": {"kind": "pfn"},
        "history_codec": history["sha256"]["tokenizer.json"],
    }
    (d / "model.json").write_text(json.dumps(info))
    return d, bert


def test_reader_stands_alone_and_archive_has_closed_file_list(tmp_path):
    d, bert = artificial(tmp_path)
    file = tmp_path / "small.zip"
    checksum = pack.export(file, d)
    assert checksum == pack.export(tmp_path / "other.zip", d)
    with ZipFile(file) as archive:
        assert not any("backbone/" in k for k in archive.namelist())
    large = tmp_path / "with.zip"
    pack.export(large, d, backbone=bert)
    with ZipFile(large) as archive:
        members = set(archive.namelist())
        assert all(k.startswith("learned_study/") for k in members)
        assert not any(
            fragment in k
            for k in members
            for fragment in (
                "unlisted",
                "/training",
                "simulat",
                "prior.py",
                "tabular_pfn/",
                "/scripts/",
                "/tests/",
            )
        )
        prefix = "learned_study/backbone/"
        assert {
            k.removeprefix(prefix) for k in members if k.startswith(prefix)
        } == pack.BACKBONE
        for row in archive.read("learned_study/SHA256SUMS").decode().splitlines():
            expected, k = row.split("  ")
            assert sha256(archive.read("learned_study/" + k)).hexdigest() == expected
        archive.extractall(tmp_path / "separate")
    path = tmp_path / "separate" / "learned_study"
    result = subprocess.run(
        [sys.executable, "-I", str(path / "run_numbers.py"), "--help"],
        cwd=tmp_path,
        check=True,
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert "--series" in result.stdout and "--backbone" in result.stdout
    file = tmp_path / "bad.zip"
    (bert / "tokenizer.json").write_text("wrong")
    with pytest.raises(ValueError, match="different model content"):
        pack.export(file, d, backbone=bert)
    assert not file.exists()
    (d / "axes.npz").write_text("different checkpoint")
    with pytest.raises(ValueError, match="different model content"):
        pack.export(file, d)
    assert not file.exists()


def test_slicing_failure(tmp_path):
    f = tmp_path / "module.py"
    f.write_text("def read(x): return 1\ndef read(x): return 2\n")
    with pytest.raises(ValueError):
        pack.declaration(f, "read")
    with pytest.raises(ValueError):
        pack.declaration(f, "read", member="missing")
    with pytest.raises(ValueError):
        pack.declaration(f, "unknown")
