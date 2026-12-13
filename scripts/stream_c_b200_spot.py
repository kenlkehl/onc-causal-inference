"""Preview or acquire one time-limited A4 Spot writer VM. Never starts corpus generation."""

from __future__ import annotations

import argparse
import fcntl
import random
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

NAME = "stream-c-b200"
MACHINE = "a4-highgpu-8g"
STARTUP = Path(__file__).resolve().with_name("stream_c_spot_startup.sh")
CAPACITY = re.compile(
    r"ZONE_RESOURCE_POOL_EXHAUSTED|resource pool exhausted|does not have enough resources"
    r"|not enough resources available|currently unavailable in (?:the )?zone", re.IGNORECASE
)


def compute(project, *args):
    return ["gcloud", "compute", *args, f"--project={project}", "--quiet"]


def run(command):
    return subprocess.run(command, capture_output=True, text=True, check=False)


def query(command):
    result = run(command)
    if result.returncode:
        raise SystemExit(result.stderr or "gcloud read failed")
    return result.stdout.strip()


def inventory(project, requested):
    output = query(compute(project, "machine-types", "list", f"--filter=name={MACHINE}",
                           "--format=value(zone.basename())"))
    offered = set(output.split())
    if requested:
        if missing := set(requested) - offered:
            raise SystemExit(f"{MACHINE} not listed for {sorted(missing)}")
        return list(dict.fromkeys(requested))
    zones = sorted(z for z in offered if z.startswith("us-"))
    if not zones:
        raise SystemExit(f"No US zones listed for {MACHINE}")
    return zones


def create(project, zone, minutes):
    return compute(
        project, "instances", "create", NAME, f"--zone={zone}", f"--machine-type={MACHINE}",
        "--provisioning-model=SPOT", "--instance-termination-action=DELETE",
        f"--max-run-duration={minutes}m", "--maintenance-policy=TERMINATE", "--no-restart-on-failure",
        "--image-project=advanced-compute-images", "--image-family=aci-gpu-u2404-cuda-132-nvidia-595-amd64",
        "--network-interface=nic-type=GVNIC,network=default",
        "--boot-disk-type=hyperdisk-balanced", "--boot-disk-size=500GB", "--boot-disk-auto-delete",
        "--no-service-account", "--no-scopes", "--labels=purpose=stream-c-b200",
        f"--metadata-from-file=startup-script={STARTUP}",
    )


def tunnel(project, zone):
    command = compute(project, "ssh", NAME, f"--zone={zone}")
    command.extend(["--", "-NT", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30"])
    for gpu in range(8):
        command.extend(["-L", f"127.0.0.1:{18800 + gpu}:127.0.0.1:{8000 + gpu}"])
    return command


def acquire(project, zones, sweeps, minutes):
    # Use synchronous creates. An ambiguous failure may have created a billable
    # instance, so only explicit capacity denials can advance to another zone.
    for sweep in range(sweeps):
        existing = query(compute(project, "instances", "list", f"--filter=name={NAME}",
                                 "--format=value(zone.basename(),status)"))
        if existing:
            raise SystemExit(f"{NAME} already exists in {project}: {existing}")
        for zone in zones:
            print(f"Pass {sweep + 1}/{sweeps}, trying {zone}", flush=True)
            result = run(create(project, zone, minutes))
            if result.returncode == 0:
                return zone
            if not CAPACITY.search(result.stderr):
                raise SystemExit(f"Stopped. Verify instance state before retrying.\n{result.stderr}")
            print(f"No Spot capacity in {zone}", file=sys.stderr)
        if sweep + 1 < sweeps:
            delay = min(300, 30 * 2 ** min(sweep, 4)) + random.randint(0, 15)
            print(f"Waiting {delay}s before rotating the starting zone", flush=True)
            time.sleep(delay)
            zones = zones[1:] + zones[:1]
    raise SystemExit("No A4 Spot capacity obtained within the requested passes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="profile-notes")
    parser.add_argument("--zones", nargs="+", help="Ordered zone allowlist. Defaults to US A4 zones.")
    parser.add_argument("--sweeps", type=int, default=12, help="Maximum complete passes over the zone list")
    parser.add_argument("--minutes", type=int, default=60, help="VM lifetime including startup")
    parser.add_argument("--launch", action="store_true", help="Request a paid VM. Default only lists and previews.")
    args = parser.parse_args()
    if args.minutes < 1 or args.sweeps < 1:
        parser.error("--minutes and --sweeps must be positive")
    zones = inventory(args.project, args.zones)
    print("Candidate zones", *zones)
    if not args.launch:
        print("Preview only. First candidate command follows.")
        print(shlex.join(create(args.project, zones[0], args.minutes)))
        return
    # Prevent two launchers in this checkout from racing across different zones.
    with Path(__file__).open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another A4 launcher is already running in this checkout") from None
        zone = acquire(args.project, zones, args.sweeps, args.minutes)
    print(f"Allocated {NAME} in {zone}. VM lifetime limit {args.minutes} minutes.")
    print("Forward the writer ports while the servers start")
    print(shlex.join(tunnel(args.project, zone)))
    print("Delete the VM when finished")
    print(shlex.join(compute(args.project, "instances", "delete", NAME, f"--zone={zone}")))


if __name__ == "__main__":
    main()
