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


def test_fictional_inputs_are_optional_and_have_no_query_outcomes(tmp_path):
    from scripts.estimator_lab.predict import prepare

    d, bert = artificial(tmp_path)
    for use in (False, True):
        name = tmp_path / ("with.zip" if use else "without.zip")
        pack.export(name, d, backbone=bert, with_examples=use)
        with ZipFile(name) as archive:
            present = {x for x in archive.namelist() if "/examples/" in x}
            assert len(present) == (5 if use else 0)
            if use:
                archive.extractall(tmp_path / "check")
    path = tmp_path / "check/learned_study/examples"
    for source, queries, ot in [
        ("notes", "new_notes", "binary"),
        ("continuous", "new_combined", "continuous"),
        ("followup", "new_combined", "rmst"),
    ]:
        x, ids = prepare(
            path / (source + ".jsonl"),
            path / (queries + ".jsonl"),
            ot,
            horizon=365.0 if ot == "rmst" else None,
        )
        assert len(ids) == 5 and len(x["y"]) == 80
        assert ("series" in x) == ("x" in x) == (ot != "binary")
        assert ("event" in x) == (ot == "rmst")
        assert all(
            note["day_from_index"] < 0
            for patient in x["query_notes"]
            for note in patient
        )
        if ot == "rmst":
            for arm in (0, 1):
                observed = [
                    (y, f)
                    for y, f, a in zip(x["y"], x["event"], x["treatment"], strict=True)
                    if a == arm
                ]
                assert (365, 0) in observed and any(f for _, f in observed)
                assert any(y < 365 and not f for y, f in observed)
