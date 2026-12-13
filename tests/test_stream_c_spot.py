"""Exercise the A4 launcher without allocating cloud resources."""

import os
import subprocess
import sys
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from scripts import stream_c_b200_spot as spot


def test_preview_only_lists_machine_types(monkeypatch, capsys):
    commands = []

    def inventory(command):
        commands.append(command)
        return CompletedProcess(command, 0, "us-west2-c\neurope-west1-b\nus-east1-d\n", "")

    monkeypatch.setattr(spot, "run", inventory)
    monkeypatch.setattr(sys, "argv", ["preview"])
    spot.main()
    assert len(commands) == 1 and commands[0][2:4] == ["machine-types", "list"]
    preview = capsys.readouterr().out
    assert "us-east1-d us-west2-c" in preview and "europe-west" not in preview
    assert "--provisioning-model=SPOT" in preview and "--instance-termination-action=DELETE" in preview
    assert "--max-run-duration=60m" in preview and "--no-service-account" in preview
    assert "--machine-type=a4-highgpu-8g" in preview
    with pytest.raises(SystemExit, match="not listed"):
        spot.inventory("profile-notes", ["no-such-zone"])


def test_retry_capacity_only_and_stop_at_one_success(monkeypatch):
    creates, delays = [], []

    def simulate(command):
        if "list" in command:
            return CompletedProcess(command, 0, "", "")
        creates.append(next(arg for arg in command if arg.startswith("--zone=")))
        if len(creates) < 3:
            return CompletedProcess(command, 1, "", "ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS")
        return CompletedProcess(command, 0, "created", "")

    monkeypatch.setattr(spot, "run", simulate)
    monkeypatch.setattr(spot.time, "sleep", delays.append)
    assert spot.acquire("profile-notes", ["us-west2-c", "us-east1-d"], 5, 60) == "us-east1-d"
    assert creates == ["--zone=us-west2-c", "--zone=us-east1-d", "--zone=us-east1-d"]
    assert len(delays) == 1 and 30 <= delays[0] <= 45


@pytest.mark.parametrize("error", ["permission denied", "QUOTA_EXCEEDED", "operation timed out"])
def test_unknown_or_permanent_failure_does_not_try_another_zone(monkeypatch, error):
    calls = []
    monkeypatch.setattr(spot, "query", lambda command: "")

    def fail(command):
        calls.append(command)
        return CompletedProcess(command, 1, "", error)

    monkeypatch.setattr(spot, "run", fail)
    with pytest.raises(SystemExit, match=error):
        spot.acquire("profile-notes", ["us-west2-c", "us-east1-d"], 3, 60)
    assert len(calls) == 1


def test_existing_instance_and_exhaustion(monkeypatch):
    monkeypatch.setattr(spot, "query", lambda command: "us-east1-b RUNNING")
    monkeypatch.setattr(spot, "run", lambda command: pytest.fail("unexpected create"))
    with pytest.raises(SystemExit, match="already exists"):
        spot.acquire("profile-notes", ["us-west2-c"], 1, 60)
    monkeypatch.setattr(spot, "query", lambda command: "")
    monkeypatch.setattr(spot, "run", lambda command: CompletedProcess(
        command, 1, "", "The zone does not have enough resources available to fulfill the request."))
    with pytest.raises(SystemExit, match="No A4 Spot capacity"):
        spot.acquire("profile-notes", ["us-west2-c"], 1, 60)


def test_tunnel_matches_the_eight_writer_endpoints():
    tunnel = spot.tunnel("profile-notes", "us-west2-c")
    script = Path(__file__).resolve().parents[1] / "scripts/generate_stream_c.sh"
    # Print the invocation without running the generator or contacting any server.
    cmd = subprocess.check_output(["bash", str(script), "pilot"], text=True,
                                  env={**os.environ, "PYTHON": "echo", "STREAM_C_B200": "1"})
    for gpu in range(8):
        assert f"127.0.0.1:{18800 + gpu}:127.0.0.1:{8000 + gpu}" in tunnel
        flag = "--base-url" if gpu < 4 else "--gemma-base-url"
        assert f"{flag} http://127.0.0.1:{18800 + gpu}/v1" in cmd
