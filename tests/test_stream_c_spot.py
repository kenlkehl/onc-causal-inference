"""Exercise the A4 launcher without allocating cloud resources."""

import os
import subprocess
import sys
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from scripts import report_stream_c_b200 as metrics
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
                                  env={**os.environ, "PYTHON": "echo", "STREAM_C_B200": "1",
                                       "WORKERS": "", "STREAM_C_PROCESSES": ""})
    assert "--workers 1536 --processes 4 " in cmd
    override = subprocess.check_output(["bash", str(script), "production"], text=True,
                                       env={**os.environ, "PYTHON": "echo", "STREAM_C_B200": "1",
                                            "WORKERS": "256", "STREAM_C_PROCESSES": "2"})
    assert "--workers 256 --processes 2 " in override
    single = subprocess.check_output(["bash", str(script), "pilot"], text=True,
                                     env={**os.environ, "PYTHON": "echo", "STREAM_C_B200": "0",
                                          "WORKERS": "", "STREAM_C_PROCESSES": "",
                                          "GEMMA_URL": "gemma", "NEMOTRON_URL": "nemotron"})
    assert "--workers 48 --processes 1 " in single
    for gpu in range(8):
        assert f"127.0.0.1:{18800 + gpu}:127.0.0.1:{8000 + gpu}" in tunnel
        flag = "--base-url" if gpu < 4 else "--gemma-base-url"
        assert f"{flag} http://127.0.0.1:{18800 + gpu}/v1" in cmd


@pytest.mark.parametrize(("hostname", "replicas", "limit"), [
    ("stream-c-b200", 8, 256), ("stream-c-gemma", 1, 32), ("stream-c-nemotron", 1, 32),
])
def test_writer_concurrency_by_host(hostname, replicas, limit):
    # Exercise the model selection and service arguments in isolation. Skip
    # logging, installation and downloads, and substitute a dry-run launcher.
    script = spot.STARTUP.read_text()
    config = script[script.index("nemotron="):script.index("export DEBIAN_FRONTEND")]
    launch = script[script.index('for gpu in "${!models[@]}"'):]
    dry_run = """set -eu
hostname() { echo "$TEST_HOST"; }
systemd-run() { echo "$*"; }
"""
    lines = subprocess.check_output(["bash", "-c", dry_run + config + launch], text=True,
                                    env={**os.environ, "TEST_HOST": hostname}).splitlines()
    assert len(lines) == replicas
    for i, line in enumerate(lines):
        assert f"--port {8000 + i} " in line
        assert f"--max-num-seqs {limit} " in line


def test_replica_metrics_use_counter_deltas_and_per_gpu_gauges(monkeypatch):
    import io

    def handle(url, timeout):
        i = int(url.split(":")[-1].split("/")[0]) - 18800
        name = "nvidia/Nemotron" if i < 4 else "nvidia/Gemma"
        series = {**dict.fromkeys(metrics.COUNTERS, 10), "num_requests_running": i,
                  "num_requests_waiting": 0, "kv_cache_usage_perc": i / 100}
        return io.BytesIO("".join(f'vllm:{k}{{engine="0",model_name="{name}"}} {v}\n'
                                  for k, v in series.items()).encode())

    monkeypatch.setattr(metrics.urllib.request, "urlopen", handle)
    first = [metrics.read_gpu(i) for i in range(8)]
    last = [dict(r, generation_tokens_total=510, e2e_request_latency_seconds_count=20) for r in first]
    last[1]["num_requests_waiting"] = 8
    report = metrics.summarize([first, last], 10)
    assert report["nemotron"]["requests_per_s"] == 4
    assert report["gemma"]["completion_tokens_per_s"] == 200
    assert report["nemotron"]["running_per_gpu"] == 1.5
    assert report["nemotron"]["peak_running_per_gpu"] == 3
    assert report["nemotron"]["waiting_per_gpu"] == 1
    assert report["nemotron"]["queued_sample_percent"] == 12.5
    assert report["gemma"]["queued_sample_percent"] == 0
    assert report["gemma"]["mean_kv_percent"] == 5.5
    assert report["gemma"]["peak_kv_percent"] == 7
    assert [r["mean_waiting"] for r in report["nemotron"]["replicas"]] == [0, 4, 0, 0]
    assert report["gemma"]["replicas"][2] == {
        "gpu": 6, "mean_running": 6, "mean_waiting": 0, "peak_kv_percent": 6,
    }
    last[6]["generation_tokens_total"] = 0
    with pytest.raises(ValueError, match="counter reset"):
        metrics.summarize([first, last], 10)
    last[0]["model"] = "nvidia/Gemma"
    with pytest.raises(ValueError, match="Unexpected nemotron"):
        metrics.summarize([first, last], 10)
