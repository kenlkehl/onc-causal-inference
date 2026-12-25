"""Exercise the read-only wrapper on stand-ins without a checkout or any fits."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.swarm import verify_round7 as verifier

FILES = (
    "independent.json",
    "manual_columns.csv",
    "error_breakdown.csv",
    "compare.html",
    "report.md",
)


@pytest.fixture
def publication(tmp_path, monkeypatch):
    repo = tmp_path.resolve()
    docs = repo / verifier.DOC
    docs.mkdir(parents=True)
    blobs = {name: (name + "\n").encode() for name in FILES}
    blobs["independent.json"] = b'{"draws": [], "total": 0}\n'
    for name, data in blobs.items():
        (docs / name).write_bytes(data)

    def cat_file(cmd, *, stdout, env, check):
        assert cmd[:-1] == ["git", "-C", str(repo), "cat-file", "blob"]
        prefix = "b2c242987201f4433df6446e5d7e92816b245153:docs/swarm/round7/"
        assert cmd[-1].startswith(prefix)
        assert env["GIT_NO_REPLACE_OBJECTS"] == "1" and check
        assert stdout == verifier.subprocess.PIPE
        return SimpleNamespace(stdout=blobs[cmd[-1][len(prefix) :]])

    monkeypatch.setattr(verifier.subprocess, "run", cat_file)
    monkeypatch.setattr(verifier, "REVISED_REPORT_SHA256", None)
    monkeypatch.setattr(verifier, "__file__", str(repo / "scripts/swarm/verify_round7.py"))
    return repo, docs, blobs


@pytest.mark.parametrize("name", FILES)
def test_default_wrapper_rejects_edits_before_replay(publication, name):
    _, docs, blobs = publication
    (docs / name).write_bytes(blobs[name].replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError, match=name):
        verifier.main([])


def test_reject_missing_and_linked_file(publication):
    repo, docs, blobs = publication
    record = docs / "manual_columns.csv"
    record.unlink()
    with pytest.raises(ValueError, match=record.name):
        verifier.main([])
    copy = repo / "copy.csv"
    copy.write_bytes(blobs[record.name])
    record.symlink_to(copy)
    with pytest.raises(ValueError, match=record.name):
        verifier.main([])


def test_revised_report_requires_its_own_digest(publication, monkeypatch):
    repo, docs, blobs = publication
    env = {"GIT_NO_REPLACE_OBJECTS": "1"}
    assert verifier.verify_publication(repo, env) == blobs["independent.json"]
    report = docs / "report.md"
    revised = b"updated report\n"
    monkeypatch.setattr(verifier, "REVISED_REPORT_SHA256", sha256(revised).hexdigest())
    report.write_bytes(revised)
    assert verifier.verify_publication(repo, env) == blobs["independent.json"]
    for data in (blobs["report.md"], revised + b" "):
        report.write_bytes(data)
        with pytest.raises(ValueError, match="report.md"):
            verifier.verify_publication(repo, env)


@pytest.mark.parametrize("changed", [False, True])
def test_recount_requires_published_bytes_even_if_numbers_agree(publication, monkeypatch, changed):
    repo, _, blobs = publication
    cat_file = verifier.subprocess.run
    calls = []

    def fake_run(cmd, *, stdout, env, check, cwd=None):
        if cmd[0] == "git":
            if cmd[3] == "cat-file":
                return cat_file(cmd, stdout=stdout, env=env, check=check)
            assert cmd[3:5] == ["archive", verifier.SOURCE]
            with verifier.tarfile.open(fileobj=stdout, mode="w"):
                pass
            return
        assert cmd[1:3] == ["-I", "-B"]
        script = Path(cmd[3]).name
        calls.append(script)
        if script == "round7_trial.py":
            assert cmd[4:] == ["--repo", str(repo), "verify", verifier.PREDICTIONS, verifier.SCORES]
        elif script == "recount.py":
            stdout.write(blobs["independent.json"] + (b" " if changed else b""))

    monkeypatch.setattr(verifier.subprocess, "run", fake_run)
    if changed:
        with pytest.raises(ValueError, match="Regenerated recount"):
            verifier.main(["--recount"])
    else:
        verifier.main(["--recount", "--also-public"])
    expected = ["round7_trial.py", "recount.py", "compare.py"]
    assert calls == expected + ([] if changed else ["public_replay.py"] * 2)
