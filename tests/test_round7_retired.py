"""The only allowed executions in this working tree use public inputs."""

import json
import sys

import pytest

from scripts.swarm import round7_trial as tr


@pytest.mark.parametrize(
    ("entry", "params"),
    [
        ("prepare", (None, None)),
        ("cases", (None,)),
        ("execute", (None, None, 4)),
        ("collect", (None, None)),
        ("score", (None, None)),
        ("run_one", ({"key": "unknown"}, "candidate", None, None)),
    ],
)
def test_consumed_suite_refuses_new_work(entry, params):
    with pytest.raises(RuntimeError, match="permanently retired"):
        getattr(tr, entry)(*params)


@pytest.mark.parametrize("mode", ["prepare", "run", "recover", "collect", "score"])
def test_closed_cli(monkeypatch, mode):
    monkeypatch.setattr(sys, "argv", ["trial", mode])
    with pytest.raises(SystemExit, match="permanently retired"):
        tr.main()


def test_public_worker_cannot_be_redirected(tmp_path, monkeypatch):
    path = tmp_path / tr.DOC / "public"
    path.mkdir(parents=True)
    data = {"key": "fixture", "payload": "fixed"}
    first = path / "first.json"
    first.write_text(json.dumps({"roster": [data]}))
    monkeypatch.setattr(tr, "ROOT", tmp_path)
    monkeypatch.setattr(tr, "PUBLIC_ROSTERS", {"first.json": tr.sha(first)})
    tr._public_input_only(data)
    with pytest.raises(RuntimeError, match="permanently retired"):
        tr._public_input_only({**data, "payload": "changed"})
    first.write_text(json.dumps({"roster": []}))
    with pytest.raises(ValueError, match="Changed public roster"):
        tr._public_input_only(data)
