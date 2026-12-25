"""Live Round 8 code must not fit or score new private samples."""

import io
import tarfile
from pathlib import Path

import pytest

from scripts.swarm import round8_factual, round8_trial, verify_round8


@pytest.mark.parametrize(
    ("entry", "arguments"),
    [
        (round8_trial.cases, (None,)),
        (round8_trial.prepare, (None, None)),
        (round8_trial.load_launch, (None, None, None)),
        (round8_trial.copy_worker, (None, None)),
        (round8_trial.run_one, (None, None, None, None)),
        (round8_trial.claim, (None, None, None)),
        (round8_trial.execute, (None, None, 12)),
        (round8_trial.collect, (None, None)),
        (round8_trial.verified_pairs, (None, None, None)),
        (round8_trial.score, (None, None)),
        (round8_factual.run, ("sequence",)),
    ],
)
def test_retirement(entry, arguments):
    kwargs = {"check_runtime": False} if entry == round8_trial.load_launch else {}
    with pytest.raises(RuntimeError, match="permanently retired"):
        entry(*arguments, **kwargs)


def test_cli_retirement(monkeypatch):
    called = []
    monkeypatch.setattr(verify_round8, "main", called.append)
    for arg in ("run", "recover", "prepare", "collect", "score", "--repo", ""):
        monkeypatch.setattr(round8_trial.sys, "argv", ["trial", arg])
        with pytest.raises(SystemExit, match="permanently retired"):
            round8_trial.main()
    monkeypatch.setattr(round8_trial.sys, "argv", ["trial", "verify", "--full"])
    round8_trial.main()
    assert called == [["--full"]]


def test_published_bytes(tmp_path):
    original = tmp_path / "snapshot"
    repo = tmp_path / "repo"
    name = Path(verify_round8.DOC) / "report.md"
    for folder in (original, repo):
        (folder / name.parent).mkdir(parents=True)
        (folder / name).write_text("exact")
    verify_round8.check_published(repo, original)
    for change in ("modify", "unlink", "link"):
        path = repo / name
        if change == "modify":
            path.write_text("changed")
        if change == "unlink":
            path.unlink()
        if change == "link":
            path.symlink_to(original / name)
        with pytest.raises(ValueError, match="publication"):
            verify_round8.check_published(repo, original)


@pytest.mark.parametrize("mode", ("parent", "absolute", "link", "duplicate"))
def test_refuse_abnormal_export(tmp_path, monkeypatch, mode):
    def fake_git(command, *, stdout, **kwargs):
        with tarfile.open(mode="w", fileobj=stdout) as archive:
            member = tarfile.TarInfo(
                {"parent": "../other", "absolute": "/other"}.get(mode, "file")
            )
            if mode == "link":
                member.type = tarfile.SYMTYPE
                member.linkname = "target"
            else:
                member.size = 1
            archive.addfile(member, io.BytesIO(b"X"))
            if mode == "duplicate":
                archive.addfile(member, io.BytesIO(b"X"))

    monkeypatch.setattr(verify_round8.subprocess, "run", fake_git)
    with pytest.raises(ValueError, match="Unexpected archive"):
        verify_round8.export(tmp_path, "revision", tmp_path / "export", ["files"], {})


def test_replay_strips_git_overrides(monkeypatch):
    monkeypatch.setenv("GIT_DIR", "unrelated")
    monkeypatch.setenv("GIT_NO_REPLACE_OBJECTS", "0")
    env = verify_round8.environment()
    assert "GIT_DIR" not in env and env["GIT_NO_REPLACE_OBJECTS"] == "1"
