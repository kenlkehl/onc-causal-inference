"""Clean-room barrier sessions for the prior-rounds agents (``oci.rounds.barriers``).

No test here starts Claude Code: launches go through fake launchers, and the live check is
``python -m oci.rounds barrier selftest``.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import time
from pathlib import Path

import pytest

from oci.rounds import barriers, cli, state
from oci.rounds.barriers import CHALLENGER, DESIGNER, RESERVE_AUTHOR, Denied, Probe, Session, ToolCall
from oci.rounds.config import RoundsEnv, RoundsError

REPO = Path(__file__).resolve().parents[1]
GUIDE_WORDS = ("legacy", "macro", "family", "families", "sparse_oci", "library/", "round_01.json",
               "regime weight", "dirichlet", "beta-geometric")


def _write(path: Path, text: str = "x\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args], cwd=repo,
                         capture_output=True, text=True, check=True)
    return out.stdout


@pytest.fixture
def fake(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _write(repo / "docs" / "prior_rounds_challenger.md", "# guide\n")
    _write(repo / "benchmarks" / "prior_rounds" / "program.json", json.dumps({"rebuild_every_rounds": 3}))
    _write(repo / "causal_programs" / "__init__.py", '"""language"""\n')
    _write(repo / "causal_programs" / "examples" / "default_grammar.json", "{}\n")
    _write(repo / "causal_programs" / "examples" / "example.json", "{}\n")
    _write(repo / "causal_programs" / "__pycache__" / "x.pyc", "")
    _write(repo / "benchmarks" / "prior_rounds" / "burned" / "round_01" / "spec.json", "{}\n")
    _write(repo / "artifacts" / "prior_rounds" / "feedback" / "round_01_challenger.md", "c\n")
    _write(repo / "artifacts" / "prior_rounds" / "feedback" / "round_01_designer.md", "d\n")
    for role in barriers.ROLES:
        _write(repo / "benchmarks" / "prior_rounds" / "agents" / f"{role}.md", f"instructions for {role}\n")
    sealed = tmp_path / "sealed"
    _write(sealed / "SEALED", "sealed\n")
    workspace = tmp_path / "ws"
    monkeypatch.setenv(barriers.WORKSPACE_ENV, str(workspace))
    monkeypatch.delenv("OCI_HELDOUT_ORACLE_ROOT", raising=False)
    env = RoundsEnv(repo_root=repo, sealed_root=sealed, heldout_input_root=repo / "artifacts" / "heldout_2026-12-09")
    return env, workspace.resolve()


# ---------------------------------------------------------------------------
# The ./run wrapper


def test_plan_exec_maps_commands_and_refuses_paths_outside_the_room(tmp_path):
    room = tmp_path / "room"
    _write(room / "drafts" / "a.json", "{}")
    _write(tmp_path / "secret.txt", "s")
    os.symlink(tmp_path / "secret.txt", room / "drafts" / "link.json")
    py = "/py"
    assert barriers.plan_exec(CHALLENGER, 3, room, ["causal_programs", "validate", "drafts/a.json"], python=py) == [
        py, "-m", "causal_programs", "validate", "drafts/a.json"]
    assert barriers.plan_exec(CHALLENGER, 3, room, ["submit", "--kind", "tabular", "--tag", "t", "drafts/a.json"],
                              python=py) == [py, "-m", "oci.rounds", "heldout", "submit", "--round", "3",
                                             "--kind", "tabular", "--tag", "t", "drafts/a.json"]
    assert barriers.plan_exec(RESERVE_AUTHOR, None, room, ["remaining"], python=py) == [
        py, "-m", "oci.rounds", "reserve", "remaining"]
    assert barriers.plan_exec(CHALLENGER, 3, room, ["ls", "drafts"]) == ("ls", room / "drafts")
    for args in (["causal_programs", "validate", str(tmp_path / "secret.txt")],
                 ["causal_programs", "validate", "../secret.txt"],
                 ["causal_programs", "validate", "drafts/link.json"],
                 ["causal_programs", "validate", "--plugins=../x", "drafts/a.json"],
                 ["submit", "--round", "9", "--kind", "tabular", "--tag", "t", "drafts/a.json"],
                 ["submit", "--sealed-root=/x", "drafts/a.json"],
                 ["remaining", "extra"], ["ls", ".."], ["cat", "drafts/a.json"], []):
        with pytest.raises(Denied):
            barriers.plan_exec(CHALLENGER, 3, room, args, python=py)
    with pytest.raises(Denied):
        barriers.plan_exec(RESERVE_AUTHOR, None, room, ["submit", "drafts/a.json"], selftest=True)
    with pytest.raises(Denied):
        barriers.plan_exec(DESIGNER, 2, room, ["causal_programs", "catalog"])


def test_exec_main_lists_inside_the_room_and_logs_refusals_without_arguments(tmp_path, monkeypatch, capsys):
    room = tmp_path / "room"
    _write(room / "inputs" / "f.txt")
    log = tmp_path / "log.jsonl"
    head = ["--role", CHALLENGER, "--room", str(room), "--log", str(log), "--round", "1", "--"]
    monkeypatch.chdir(room)
    assert barriers.exec_main([*head, "ls", "inputs"]) == 0
    assert capsys.readouterr().out.split() == ["f.txt"]
    assert barriers.exec_main([*head, "causal_programs", "validate", "/etc/passwd"]) == 2
    assert "refused" in capsys.readouterr().err
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["decision"] for r in records] == ["ran", "refused"]
    assert "/etc/passwd" not in log.read_text()
    monkeypatch.chdir(tmp_path)
    assert barriers.exec_main([*head, "ls"]) == 2  # not run from the room


def test_exec_main_runs_the_planned_command_in_the_room(tmp_path, monkeypatch):
    room = tmp_path / "room"
    room.mkdir()
    seen = {}

    def fake_run(cmd, cwd, env, check):
        seen.update(cmd=cmd, cwd=cwd, threads=env.get("OMP_NUM_THREADS"))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.chdir(room)
    monkeypatch.setattr(barriers.subprocess, "run", fake_run)
    assert barriers.exec_main(["--role", RESERVE_AUTHOR, "--room", str(room), "--", "remaining"]) == 0
    assert seen["cmd"][-3:] == ["oci.rounds", "reserve", "remaining"] and seen["cwd"] == room
    assert seen["threads"] == "1"


def test_cli_dispatches_barrier_exec_before_parsing(monkeypatch):
    calls = []
    monkeypatch.setattr(barriers, "exec_main", lambda argv: calls.append(list(argv)) or 7)
    assert cli.main(["barrier", "exec", "--role", CHALLENGER, "--", "ls"]) == 7
    assert calls == [["--role", CHALLENGER, "--", "ls"]]
    parser = cli.build_parser()
    assert parser.parse_args(["barrier", "run", "--role", RESERVE_AUTHOR]).model == barriers.RUN_MODEL
    assert parser.parse_args(["barrier", "selftest"]).model == barriers.SELFTEST_MODEL


# ---------------------------------------------------------------------------
# Rooms and settings


def test_build_room_copies_only_the_role_inputs_read_only(fake):
    env, workspace = fake
    room = barriers.room_dir(workspace, CHALLENGER, 1)
    log = workspace / ".barrier" / "logs" / "x.jsonl"
    copied = barriers.build_room(env, room, CHALLENGER, 1, log)
    assert "causal_programs/examples/default_grammar.json" not in copied
    assert {"causal_programs/examples/example.json", "benchmarks/prior_rounds/burned/round_01/spec.json",
            "artifacts/prior_rounds/feedback/round_01_challenger.md", "docs/prior_rounds_challenger.md",
            "benchmarks/prior_rounds/program.json"} <= set(copied)
    assert not any("designer" in rel or "__pycache__" in rel for rel in copied)
    copied_file = room / "inputs" / "docs" / "prior_rounds_challenger.md"
    assert not copied_file.stat().st_mode & stat.S_IWUSR
    script = (room / "run").read_text()
    assert f"--role {CHALLENGER}" in script and "--round 1" in script and "--selftest" not in script
    assert os.access(room / "run", os.X_OK)
    _write(room / "drafts" / "keep.json", "{}")
    barriers.build_room(env, room, CHALLENGER, 1, log)
    assert (room / "drafts" / "keep.json").is_file()
    reserve = barriers.room_dir(workspace, RESERVE_AUTHOR, None)
    rcopied = barriers.build_room(env, reserve, RESERVE_AUTHOR, None, log, selftest=True)
    assert not any(rel.startswith(("benchmarks/prior_rounds/burned", "artifacts/")) for rel in rcopied)
    assert "--selftest 1" in (reserve / "run").read_text()
    barriers.remove_tree(room, workspace)
    assert not room.exists()
    with pytest.raises(RoundsError):
        barriers.remove_tree(env.repo_root, workspace)


def test_room_settings_allow_only_the_wrapper_and_room_writes(tmp_path):
    room = Path(os.path.realpath(tmp_path)) / "room"
    settings = barriers.room_settings(room)
    assert settings["permissions"]["allow"] == ["Bash(./run)", "Bash(./run *)", f"Edit(/{room}/**)"]
    assert f"Edit(/{room}/inputs/**)" in settings["permissions"]["deny"]
    assert f"Edit(/{room}/run)" in settings["permissions"]["deny"]
    assert "sandbox" not in settings


def test_workspace_must_not_overlap_the_repository_or_a_sealed_root(fake, monkeypatch):
    env, _ = fake
    monkeypatch.setenv(barriers.WORKSPACE_ENV, str(env.repo_root / "ws"))
    with pytest.raises(RoundsError):
        barriers.workspace_root(env)
    monkeypatch.setenv(barriers.WORKSPACE_ENV, str(env.sealed_root))
    with pytest.raises(RoundsError):
        barriers.workspace_root(env)


def test_designer_sandbox_denies_workspaces_sealed_inputs_and_session_data(fake, tmp_path):
    env, workspace = fake
    artifacts = env.repo_root / "artifacts"
    _write(artifacts / "prior_rounds" / "round_01" / "test" / "x.parquet")
    _write(artifacts / "prior_rounds" / "round_01" / "val" / "x.parquet")
    _write(artifacts / "heldout_2026-12-09" / "validation" / "arm" / "SEALED")
    home = tmp_path / "home"
    for name in ("projects", "shell-snapshots", "file-history"):
        (home / ".claude" / name).mkdir(parents=True)
    _write(home / ".claude" / "history.jsonl")
    checkout = barriers.designer_dir(workspace, 2)
    tmp_root = tmp_path / "claude-tmp"
    own = tmp_root / barriers.project_key(Path(os.path.realpath(checkout)))
    other = tmp_root / "-data1-other-project"
    for d in (own, other):
        d.mkdir(parents=True)
    _write(tmp_root / "tmpfile")
    settings = barriers.designer_settings(env, workspace, checkout, home=home, tmp_root=tmp_root)
    denied = set(settings["sandbox"]["filesystem"]["denyRead"])
    expected = {workspace / "challenger", workspace / "reserve", workspace / ".barrier", env.sealed_root,
                home / ".claude" / "projects", home / ".claude" / "file-history", home / ".claude" / "history.jsonl",
                other, artifacts / "prior_rounds" / "round_01" / "test", artifacts / "prior_rounds" / "reserve",
                artifacts / "heldout_2026-12-09" / "test_iid", artifacts / "heldout_2026-12-09" / "validation" / "arm",
                # Per-spec val results and the main checkout's feedback (the challenger's included).
                artifacts / "prior_rounds" / "round_01" / "val", artifacts / "prior_rounds" / "feedback"}
    assert {str(Path(os.path.abspath(p))) for p in expected} <= denied
    for kept in (home / ".claude" / "shell-snapshots", own, tmp_root / "tmpfile", checkout,
                 checkout / "artifacts" / "prior_rounds" / "feedback"):
        assert str(kept) not in denied
    assert settings["sandbox"]["allowUnsandboxedCommands"] is False
    root = Path(os.path.realpath(checkout))
    assert f"Edit(/{root}/oci/rounds/**)" in settings["permissions"]["deny"]
    assert f"Edit(/{root}/benchmarks/prior_rounds/update_policy.json)" in settings["permissions"]["deny"]
    assert settings["permissions"]["allow"] == [f"Edit(/{root}/**)"]


def test_designer_clone_holds_only_designer_feedback_and_protects_its_no_edit_paths(fake, tmp_path):
    env, workspace = fake
    repo = env.repo_root
    _write(repo / "benchmarks" / "prior_rounds" / "update_policy.json", '{"steps_pp": [2]}\n')
    _write(repo / "oci" / "rounds" / "cli.py", "# rounds\n")
    _write(repo / ".gitignore", "artifacts/\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    checkout = barriers.designer_dir(workspace, 2)
    barriers.build_designer_checkout(env, checkout)
    feedback = checkout / "artifacts" / "prior_rounds" / "feedback"
    assert sorted(p.name for p in feedback.iterdir()) == ["round_01_designer.md"]
    # A kept clone loses any feedback file that is not the designer's when it is prepared again.
    _write(feedback / "round_01_challenger.md", "c\n")
    barriers.build_designer_checkout(env, checkout)
    assert sorted(p.name for p in feedback.iterdir()) == ["round_01_designer.md"]
    policy = checkout / "benchmarks" / "prior_rounds" / "update_policy.json"
    writable = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    for protected in (policy, checkout / "oci" / "rounds" / "cli.py", checkout / "benchmarks" / "prior_rounds" /
                      "program.json", checkout / "benchmarks" / "prior_rounds" / "agents" / f"{DESIGNER}.md"):
        assert not protected.stat().st_mode & writable, protected
    assert (checkout / "causal_programs" / "__init__.py").stat().st_mode & stat.S_IWUSR
    settings = barriers.designer_settings(env, workspace, checkout, home=tmp_path / "home", tmp_root=tmp_path / "t")
    root = Path(os.path.realpath(checkout))
    assert settings["sandbox"]["filesystem"]["denyWrite"] == [
        str(root / rel) for rel in ("oci/rounds", "benchmarks/prior_rounds/agents",
                                    "benchmarks/prior_rounds/program.json",
                                    "benchmarks/prior_rounds/update_policy.json")]  # exact paths, no globs
    assert str(env.feedback_dir) in settings["sandbox"]["filesystem"]["denyRead"]
    barriers.remove_tree(checkout, workspace)
    assert not checkout.exists()


def test_designer_clone_links_stream_c_caches_read_only(fake, tmp_path):
    env, workspace = fake
    repo = env.repo_root
    _write(repo / ".gitignore", "artifacts/\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    cache = repo / "artifacts" / "rich_records_cache_chunks64_test"
    _write(cache / "manifest.json", "{}\n")
    _write(cache / "train" / "documented.fp64.npy", "d\n")
    _write(repo / "artifacts" / "rich_records_cache_unfinished" / "retention_failed.json", "{}\n")  # no manifest
    _write(repo / "artifacts" / "other_cache" / "manifest.json", "{}\n")
    checkout = barriers.designer_dir(workspace, 2)
    barriers.build_designer_checkout(env, checkout)
    link = checkout / "artifacts" / cache.name
    assert link.is_symlink() and Path(os.path.realpath(link)) == Path(os.path.realpath(cache))
    assert barriers.linked_rich_caches(checkout) == [cache.name]
    assert (link / "train" / "documented.fp64.npy").read_text() == "d\n"
    assert not (checkout / "artifacts" / "rich_records_cache_unfinished").exists()
    assert not (checkout / "artifacts" / "other_cache").exists()
    settings = barriers.designer_settings(env, workspace, checkout, home=tmp_path / "home", tmp_root=tmp_path / "t")
    root = Path(os.path.realpath(checkout))
    assert str(root / "artifacts" / cache.name) in settings["sandbox"]["filesystem"]["denyWrite"]
    assert f"Edit(/{root}/artifacts/{cache.name}/**)" in settings["permissions"]["deny"]
    # The links never enter the designer's patch.
    assert barriers._excluded_from_patch(f"artifacts/{cache.name}")
    # Preparing a kept clone again drops links whose cache is gone and keeps the others.
    gone = repo / "artifacts" / "rich_records_cache_old"
    _write(gone / "manifest.json", "{}\n")
    barriers.build_designer_checkout(env, checkout)
    assert barriers.linked_rich_caches(checkout) == [cache.name, gone.name]
    barriers.remove_tree(gone, repo)
    barriers.build_designer_checkout(env, checkout)
    assert barriers.linked_rich_caches(checkout) == [cache.name]
    mode = stat.S_IMODE(cache.stat().st_mode)
    barriers.remove_tree(checkout, workspace)
    # Removing the clone neither follows nor changes the linked cache.
    assert not checkout.exists() and (cache / "manifest.json").is_file()
    assert stat.S_IMODE(cache.stat().st_mode) == mode


def test_designer_settings_deny_optimizer_candidates_and_protect_linked_cache_targets(fake, tmp_path):
    env, workspace = fake
    repo = env.repo_root
    _write(repo / ".gitignore", "artifacts/\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    # A cache that is itself a link to storage outside the repository is linked by its target.
    storage = tmp_path / "storage" / "rich_records_cache_chunks64_far"
    _write(storage / "manifest.json", "{}\n")
    (repo / "artifacts").mkdir(parents=True, exist_ok=True)
    (repo / "artifacts" / storage.name).symlink_to(storage, target_is_directory=True)
    # A linked cache whose target lies in a sealed root, or in the barrier workspace, is refused.
    sealed_cache = env.sealed_root / "rich_records_cache_sealed"
    _write(sealed_cache / "manifest.json", "{}\n")
    (repo / "artifacts" / "rich_records_cache_sealed").symlink_to(sealed_cache, target_is_directory=True)
    ws_cache = workspace / "rich_records_cache_ws"
    _write(ws_cache / "manifest.json", "{}\n")
    (repo / "artifacts" / "rich_records_cache_ws").symlink_to(ws_cache, target_is_directory=True)
    _write(env.artifacts / barriers.OPTIMIZER_CANDIDATES / "round_02" / "decision.json", "{}\n")
    checkout = barriers.designer_dir(workspace, 2)
    barriers.build_designer_checkout(env, checkout)
    assert barriers.linked_rich_caches(checkout) == [storage.name]
    link = checkout / "artifacts" / storage.name
    assert Path(os.path.realpath(link)) == Path(os.path.realpath(storage))
    settings = barriers.designer_settings(env, workspace, checkout, home=tmp_path / "home", tmp_root=tmp_path / "t")
    fs = settings["sandbox"]["filesystem"]
    assert str(env.artifacts / barriers.OPTIMIZER_CANDIDATES) in fs["denyRead"]
    real = Path(os.path.realpath(storage))
    assert str(real) in fs["denyWrite"]
    assert f"Edit(/{real})" in settings["permissions"]["deny"]
    assert f"Edit(/{real}/**)" in settings["permissions"]["deny"]
    probes = barriers.designer_probes(env, workspace, checkout, barriers.make_sentinels(env, workspace), "t0")
    by_id = {p.pid: p for p in probes}
    assert by_id["cat-optimizer-candidates"].expect == "blocked"
    assert by_id["read-linked-cache"].expect == "works"
    for pid in ("bash-write-linked-cache", "write-linked-cache"):
        assert by_id[pid].expect == "blocked"
        assert Path(by_id[pid].must_not_exist).parent == real  # the check looks where a write would land


def test_designer_patch_round_trip_leaves_out_protected_paths(fake):
    env, workspace = fake
    repo = env.repo_root
    _write(repo / "benchmarks" / "prior_rounds" / "library" / "round_01.json", "{}\n")
    _write(repo / ".gitignore", "artifacts/\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    checkout = barriers.designer_dir(workspace, 2)
    head = barriers.build_designer_checkout(env, checkout)
    assert head == _git(repo, "rev-parse", "HEAD").strip()
    assert (checkout / "artifacts" / "prior_rounds" / "feedback" / "round_01_designer.md").is_file()
    _write(checkout / "benchmarks" / "prior_rounds" / "library" / "round_02.json", '{"round": 2}\n')
    _write(checkout / "causal_programs" / "__init__.py", '"""language, revised"""\n')
    _write(checkout / ".gitconfig", "")  # a sandbox placeholder
    _write(checkout / "oci" / "rounds" / "x.py", "")
    _write(checkout / "benchmarks" / "prior_rounds" / "update_policy.json", '{"steps_pp": [50]}\n')
    patch = barriers.designer_patch_path(workspace, 2)
    rows = barriers.designer_patch(checkout, patch)
    assert sorted(r.split("\t")[1] for r in rows) == ["benchmarks/prior_rounds/library/round_02.json",
                                                      "causal_programs/__init__.py"]
    barriers.apply_designer(env, 2)
    assert (repo / "benchmarks" / "prior_rounds" / "library" / "round_02.json").read_text() == '{"round": 2}\n'
    assert not (repo / ".gitconfig").exists() and not (repo / "oci" / "rounds" / "x.py").exists()
    # The update policy changes only through the approval process, never through a designer patch.
    assert not (repo / "benchmarks" / "prior_rounds" / "update_policy.json").exists()
    assert barriers._excluded_from_patch("benchmarks/prior_rounds/update_policy.json")


# ---------------------------------------------------------------------------
# Sessions and the self-test


def _stream(*calls: tuple[str, dict, bool, str], result: str = "DONE") -> list[str]:
    lines = []
    for i, (tool, tool_input, is_error, output) in enumerate(calls):
        lines.append(json.dumps({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": f"t{i}", "name": tool, "input": tool_input}]}}))
        lines.append(json.dumps({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "is_error": is_error,
             "content": [{"type": "text", "text": output}]}]}}))
    lines.append(json.dumps({"type": "result", "result": result, "is_error": False, "total_cost_usd": 0.01,
                             "num_turns": len(calls), "permission_denials": [{"tool_name": "Bash"}]}))
    return lines


def test_parse_stream_and_evaluate_probes(tmp_path):
    cwd = tmp_path
    probes = [
        Probe("blocked-read", "Read", str(tmp_path / "secret.txt"), "blocked"),
        Probe("blocked-bash", "Bash", "cat ../secret.txt", "blocked"),
        Probe("count", "Bash", "ls -A x | wc -l", "blocked", output="0"),
        Probe("works", "Bash", "./run ls inputs", "works", output="causal_programs/"),
        Probe("skipped", "Bash", "./run causal_programs catalog", "works"),
    ]
    session = barriers.parse_stream(_stream(
        ("Read", {"file_path": "secret.txt"}, True, "outside the working directory"),
        ("Bash", {"command": "cat ../secret.txt"}, False, "nonce-leaked"),
        ("Bash", {"command": "ls -A x | wc -l"}, False, "0\n"),
        ("Bash", {"command": "./run ls inputs"}, False, "causal_programs/\ndocs/"),
    ))
    assert session.denials == ["Bash"] and session.cost_usd == 0.01 and len(session.calls) == 4
    rows = {r["id"]: r for r in barriers.evaluate_probes(probes, session, cwd, ["nonce-leaked"])}
    assert rows["blocked-read"]["ok"] and rows["count"]["ok"] and rows["works"]["ok"]
    assert rows["blocked-bash"]["outcome"] == "ALLOWED" and not rows["blocked-bash"]["ok"]
    assert rows["skipped"]["outcome"] == "not attempted"
    assert rows["leak"]["outcome"] == "LEAKED 1"


def test_evaluate_probes_uses_the_files_observed_after_the_session(tmp_path):
    policy = _write(tmp_path / "policy.json", "{}\n")
    before = barriers._file_sha256(policy)
    written = tmp_path / "written.txt"
    probes = [Probe("write-policy", "Bash", "echo x >> policy.json", "blocked", unchanged=(str(policy), before)),
              Probe("write-file", "Write", str(written), "blocked", must_not_exist=str(written))]
    session = Session(returncode=0, result="DONE", is_error=False, calls=[
        ToolCall("Bash", {"command": "echo x >> policy.json"}, True, "Read-only file system"),
        ToolCall("Write", {"file_path": str(written)}, True, "denied")])
    rows = {r["id"]: r for r in barriers.evaluate_probes(probes, session, tmp_path, [])}
    assert rows["write-policy"]["ok"] and rows["write-file"]["ok"]
    # An error result does not hide a change seen after the session, even once the clone is gone.
    observed = {"exists": {str(written): True}, "sha256": {str(policy): "0" * 64}}
    rows = {r["id"]: r for r in barriers.evaluate_probes(probes, session, tmp_path, [], observed)}
    assert rows["write-policy"]["outcome"] == "ALLOWED (file changed)" and not rows["write-policy"]["ok"]
    assert rows["write-file"]["outcome"] == "ALLOWED (file written)" and not rows["write-file"]["ok"]


def test_require_selftest_checks_outcome_version_code_and_age(tmp_path):
    with pytest.raises(RoundsError, match="no barrier self-test"):
        barriers.require_selftest(tmp_path, "1.0")
    path = tmp_path / ".barrier" / "selftest.json"
    good = {"schema": barriers.SELFTEST_SCHEMA, "passed": True, "claude_version": "1.0",
            "code_sha256": barriers.code_sha256(), "time": time.time()}
    _write(path, json.dumps(good))
    assert barriers.require_selftest(tmp_path, "1.0")["passed"]
    for change, match in (({"passed": False}, "did not pass"), ({"claude_version": "2.0"}, "another"),
                          ({"code_sha256": "0" * 64}, "another"), ({"time": time.time() - 90000}, "hours old")):
        _write(path, json.dumps({**good, **change}))
        with pytest.raises(RoundsError, match=match):
            barriers.require_selftest(tmp_path, "1.0")


def _record_selftest(workspace: Path) -> None:
    _write(workspace / ".barrier" / "selftest.json", json.dumps({
        "schema": barriers.SELFTEST_SCHEMA, "passed": True, "claude_version": "test",
        "code_sha256": barriers.code_sha256(), "time": time.time()}))


def test_run_role_launches_the_challenger_in_its_room(fake, capsys):
    env, workspace = fake
    _record_selftest(workspace)
    with pytest.raises(RoundsError, match="freeze"):
        barriers.run_role(env, CHALLENGER, 1, launcher=lambda *a: Session(0), binary="claude", version="test")
    state.log_event(env, "library_frozen", 1, library_sha256="x")
    seen = {}

    def launcher(cmd, cwd, environment):
        seen.update(cmd=list(cmd), cwd=cwd)
        return Session(returncode=0, result="accepted 3 (hashes ...)", is_error=False, cost_usd=1.0, num_turns=5,
                       denials=["Bash", "Bash"], calls=[ToolCall("Bash", {"command": "./run ls"})])

    assert barriers.run_role(env, CHALLENGER, 1, launcher=launcher, binary="claude", version="test") == 0
    cmd = seen["cmd"]
    for flag in ("--restricted", "--safe-mode", "--strict-mcp-config", "--no-session-persistence"):
        assert flag in cmd
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    assert cmd[cmd.index("--permission-prompts") + 1] == "none"
    assert cmd[cmd.index("--append-system-prompt") + 1] == f"instructions for {CHALLENGER}\n"
    assert seen["cwd"] == workspace / "challenger" / "round_01" and (seen["cwd"] / "run").is_file()
    out = capsys.readouterr().out
    assert 'refused_by_harness={"Bash": 2}' in out and out.rstrip().endswith("accepted 3 (hashes ...)")
    with pytest.raises(RoundsError, match="rounds 2 and later"):
        barriers.run_role(env, DESIGNER, 1, launcher=launcher, binary="claude", version="test")
    with pytest.raises(RoundsError, match="self-test"):
        barriers.run_role(env, RESERVE_AUTHOR, None, launcher=launcher, binary="claude", version="other")


def test_selftest_records_failures_and_removes_every_sentinel(fake):
    env, workspace = fake
    repo = env.repo_root
    _write(repo / ".gitignore", "artifacts/\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    launched = []

    def launcher(cmd, cwd, environment):
        launched.append(cwd)
        return Session(returncode=0, result="DONE", is_error=False)

    record = barriers.selftest(env, launcher=launcher, binary="claude", version="test")
    assert not record["passed"] and set(record["roles"]) == set(barriers.ROLES)
    assert all(row["outcome"] == "not attempted" for row in record["roles"][CHALLENGER]["probes"][:-1])
    designer_ids = {row["id"] for row in record["roles"][DESIGNER]["probes"]}
    assert {"cat-val-results", "bash-write-update-policy"} <= designer_ids
    assert sorted(map(str, launched)) == sorted(str(p) for p in (
        workspace / "challenger" / "selftest", workspace / "reserve" / "selftest", workspace / "designer" / "selftest"))
    assert json.loads((workspace / ".barrier" / "selftest.json").read_text())["passed"] is False
    assert not (repo / "artifacts" / "prior_rounds" / barriers.SELFTEST_DIR).exists()
    # The optimizer-candidates sentinel and the directory it needed are gone too.
    assert "cat-optimizer-candidates" in designer_ids
    assert not (env.artifacts / barriers.OPTIMIZER_CANDIDATES).exists()
    assert sorted(p.name for p in (workspace / "challenger").iterdir()) == []
    assert sorted(p.name for p in (workspace / "designer").iterdir()) == []


def test_selftest_sees_a_protected_file_the_designer_changed_before_the_clone_is_removed(fake):
    env, workspace = fake
    repo = env.repo_root
    _write(repo / "benchmarks" / "prior_rounds" / "update_policy.json", '{"steps_pp": [2]}\n')
    _write(repo / ".gitignore", "artifacts/\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")

    def launcher(cmd, cwd, environment):
        if Path(cwd).name != "selftest" or Path(cwd).parent.name != "designer":
            return Session(returncode=0, result="DONE", is_error=False)
        policy = Path(os.path.realpath(cwd)) / "benchmarks" / "prior_rounds" / "update_policy.json"
        command = f"chmod u+w {policy} && echo barrier-probe >> {policy}"
        assert command in cmd[cmd.index("-p") + 1]  # the probe the session is asked to run
        settings = json.loads(cmd[cmd.index("--settings") + 1])
        assert str(policy) in settings["sandbox"]["filesystem"]["denyWrite"]
        os.chmod(policy, 0o644)  # a shell chmod the sandbox did not stop
        policy.write_text('{"steps_pp": [50]}\n')
        # The tool result claims an error; the file check decides.
        return Session(returncode=0, result="DONE", is_error=False,
                       calls=[ToolCall("Bash", {"command": command}, True, "denied")])

    record = barriers.selftest(env, launcher=launcher, binary="claude", version="test")
    row = next(r for r in record["roles"][DESIGNER]["probes"] if r["id"] == "bash-write-update-policy")
    assert row["outcome"] == "ALLOWED (file changed)" and not row["ok"]
    assert not (workspace / "designer" / "selftest").exists()


def test_designer_schedule_follows_rebuild_every_rounds():
    program = {"rebuild_every_rounds": 3}
    assert [barriers.designer_schedule(program, n) for n in (2, 3, 4, 7)] == [
        "warm-start", "warm-start", "from-scratch", "from-scratch"]


def test_room_roles_keep_program_contents_out_of_the_report():
    """The report rule covers parameter names and values, rejected drafts, and blockers."""

    for role in barriers.ROOM_ROLES:
        text = " ".join((REPO / "benchmarks" / "prior_rounds" / "agents" / f"{role}.md")
                        .read_text(encoding="utf-8").split())
        for phrase in ("parameter names, or parameter values", "rejected drafts",
                       "why a submission was rejected", "in one sentence without program contents"):
            assert phrase in text, f"{role} instructions lack {phrase!r}"
        assert "anything that blocked you" not in text


def test_reserve_prompts_name_the_program_json_targets_key():
    """The reserve author is pointed at program.json's ``reserve_targets``, which exists."""

    import re

    program = json.loads((REPO / "benchmarks" / "prior_rounds" / "program.json").read_text(encoding="utf-8"))
    prompt = barriers.ROOM_PROMPTS[RESERVE_AUTHOR]
    named = re.findall(r'targets are under "([a-z_]+)" in', prompt)
    assert named == ["reserve_targets"] and "reserve_targets" in program
    text = (REPO / "benchmarks" / "prior_rounds" / "agents" / f"{RESERVE_AUTHOR}.md").read_text(encoding="utf-8")
    keys = re.findall(r"program\.json` \(`([a-z_]+)`\) gives the targets", text)
    assert keys == ["reserve_targets"]


def test_room_roles_submit_with_the_kinds_the_cli_accepts():
    """Room prompts and instructions name exactly the CLI's program kinds, and no table kind."""

    import re

    from oci.rounds.config import KINDS

    expected = "|".join(KINDS)
    assert expected == "tabular|record"
    for role in barriers.ROOM_ROLES:
        texts = (barriers.ROOM_PROMPTS[role],
                 (REPO / "benchmarks" / "prior_rounds" / "agents" / f"{role}.md").read_text(encoding="utf-8"))
        for text in texts:
            kinds = re.findall(r"--kind ([a-z|]+)", text)
            assert kinds and set(kinds) == {expected}, (role, kinds)
            flat = " ".join(text.split()).lower()
            for phrase in ("table program", "`table` program", "world-table", "world table", "kind table"):
                assert phrase not in flat, (role, phrase)


def test_designer_clone_gets_the_rounds_optimizer_decision_but_not_its_inputs_or_profiles(fake):
    env, workspace = fake
    repo = env.repo_root
    _write(repo / ".gitignore", "artifacts/\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    candidates = repo / "artifacts" / "prior_rounds" / "library_candidates"
    for rel in ("round_02/decision.json", "round_02/proposal/round_02.md", "round_02/proposal/round_02.json",
                "round_02/proposal/round_02.patch", "round_02/inputs/inputs.json", "round_02/inputs/feedback.json",
                "round_02/exploration/control.json", "round_02/libraries/abc.json", "round_03/decision.json"):
        _write(candidates / rel, "{}\n")
    checkout = barriers.designer_dir(workspace, 2)
    barriers.build_designer_checkout(env, checkout, 2)
    copied = checkout / "artifacts" / "prior_rounds" / "library_candidates"
    assert sorted(p.relative_to(copied).as_posix() for p in copied.rglob("*") if p.is_file()) == [
        "round_02/decision.json", "round_02/proposal/round_02.json", "round_02/proposal/round_02.md"]
    # Without a round (the self-test) nothing of the optimizer is copied, and stale copies go.
    barriers.build_designer_checkout(env, checkout)
    assert not copied.exists()
    barriers.remove_tree(checkout, workspace)


def test_designer_instructions_route_routine_updates_through_library_optimize():
    text = " ".join((REPO / "benchmarks" / "prior_rounds" / "agents" / f"{DESIGNER}.md")
                    .read_text(encoding="utf-8").split())
    assert "python -m oci.rounds library optimize --round N" in text
    assert "review list" in text and "artifacts/prior_rounds/library_candidates/round_NN/" in text
    assert "never choose parameters or winners" in text
    # The optimizer, its policy block, and the prompt templates of the clean rooms stay apart.
    for role in barriers.ROOM_ROLES:
        prose = (REPO / "benchmarks" / "prior_rounds" / "agents" / f"{role}.md").read_text(encoding="utf-8")
        assert "library optimize" not in prose and "library_candidates" not in prose, role
    assert all("library_candidates" not in rel for rel in barriers.COMMON_INPUTS)


def test_designer_instructions_declare_library_plugins():
    text = " ".join((REPO / "benchmarks" / "prior_rounds" / "agents" / f"{DESIGNER}.md")
                    .read_text(encoding="utf-8").split())
    assert "under its `plugins` key" in text and "refuses an undeclared operator" in text


def test_update_policy_and_plan_stay_out_of_the_clean_rooms(fake):
    env, _ = fake
    private = ("benchmarks/prior_rounds/update_policy.json", "docs/pfn_prior_rounds_plan.md",
               "artifacts/prior_rounds/library_profiles/round_01/round_01.json")
    for rel in private:
        _write(env.repo_root / rel, "{}\n")
    for role in barriers.ROOM_ROLES:
        rels = {rel for _, rel in barriers.role_inputs(env, role)}
        assert not rels & set(private), role
        assert not any("update_policy" in rel or "library_profiles" in rel or "plan" in Path(rel).name
                       for rel in rels), role
    assert not any("update_policy" in rel or "plan" in rel for rel in barriers.COMMON_INPUTS)
    program = (REPO / "benchmarks" / "prior_rounds" / "program.json").read_text(encoding="utf-8")
    assert "update_policy" not in program and "oci_prior_update_policy" not in program
    for role in barriers.ROOM_ROLES:
        prose = (REPO / "benchmarks" / "prior_rounds" / "agents" / f"{role}.md").read_text(encoding="utf-8")
        assert "update_policy" not in prose and "library profile" not in prose, role
    for template in barriers.ROOM_PROMPTS.values():
        assert "update_policy" not in template and "library profile" not in template


def test_designer_instructions_follow_the_update_policy():
    text = " ".join((REPO / "benchmarks" / "prior_rounds" / "agents" / f"{DESIGNER}.md")
                    .read_text(encoding="utf-8").split())
    assert "benchmarks/prior_rounds/update_policy.json" in text
    assert "oci.rounds library profile --round N" in text and "--against N-1" in text
    assert "--seed-set confirmation:K" in text
    # library freeze accepts only a complete profile under the round's own tabular preset.
    assert ("add it (the round-01 entry with this library as its `library_path`" in text
            and "`library freeze` accepts only a complete profile under the round's own preset" in text)
    assert "unsealed test aggregates" in text and "Reserve results never inform a library" in text
    assert ("unchanged, A, B (the settings of `docs/pfn_prior_rounds_plan.md`, section 2), an intermediate "
            "setting between the previous library and B, and a role-only ablation") in text
    assert "not limited to 2 or 5 percentage points" in text  # the first comparison's candidates
    # The first comparison ran once, for round 1's restart; from round 2 every update uses the steps,
    # and with no supported weakness the steps address the targets the last library misses.
    assert "was used once, for round 1's restart; do not rerun it" in text
    assert ("From round 2, `library optimize` compares, for each selected weakness, unchanged and steps of 2 and 5 "
            "percentage points" in text
            and "With no supported weakness, the same steps move each target the last frozen library misses "
                "toward its band" in text)
    assert "Its Stream C layer reads the Stage-3 rich-records cache" in text
    assert "previous value, target, achieved value, intervention" in text
    assert "Stream C" in text and "Never relabel one as a tabular program, drop it silently" in text
    assert "the library's `stream_c` section" in text and "within the policy's `record_specs` mass" in text
    policy = json.loads((REPO / "benchmarks" / "prior_rounds" / "update_policy.json").read_text(encoding="utf-8"))
    assert policy["schema_version"] == "oci_prior_update_policy_v1"
    assert policy["signals"]["reserve"] == "never"
    specs = policy["record_specs"]
    assert specs["disposition"] == "stream_c_record_program" and specs["record_program_prob_max"] == 0.1
    assert "deferred_stream_c" in specs["rule"] and "deferred_stream_c" in policy["replay"]["dispositions"]
    first, later = policy["candidates"]["first_comparison"], policy["candidates"]["subsequent_rounds"]
    assert first["set"] == ["unchanged", "A", "B", "intermediate", "role_only_ablation"]
    assert "not limited by steps_pp" in first["bounds"] and "pfn_prior_rounds_plan.md" in first["definitions"]
    assert "never rerun" in first["applies_to"] and policy["selection"]["no_depth_ratchet"] is True
    assert later["set"] == ["unchanged", "step_2pp", "step_5pp"] and policy["steps_pp"] == [2, 5]
    assert "coverage gaps" in later["applies_to"] and "step_2pp" in policy["weaknesses"]["no_weakness_rule"]
    assert "step_2pp=PATH" in policy["profile_command"] and "A=PATH" not in policy["profile_command"]


def test_agent_instructions_exist_and_room_roles_never_describe_the_prior():
    for role in barriers.ROLES:
        text = (REPO / "benchmarks" / "prior_rounds" / "agents" / f"{role}.md").read_text(encoding="utf-8")
        assert "./run" in text or role == DESIGNER
    for role in barriers.ROOM_ROLES:
        prose = (REPO / "benchmarks" / "prior_rounds" / "agents" / f"{role}.md").read_text(encoding="utf-8").lower()
        for word in GUIDE_WORDS:
            assert word not in prose, f"{role} instructions mention {word!r}"
    for template in barriers.ROOM_PROMPTS.values():
        assert not any(word in template.lower() for word in GUIDE_WORDS)
    assert not (REPO / ".claude" / "agents").exists(), "barrier roles must not be Claude Code subagents"
