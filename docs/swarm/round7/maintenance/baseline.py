"""After scoring, measure the starting pipeline on the exposed development roster.

Run this external analysis from a clean export of fb99b854. Workers get only
a single anonymous development input and the original OCI source. This
command accepts no study, method, revision or configuration overrides.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path.cwd().resolve()
sys.path.insert(0, str(ROOT))

from scripts.swarm import round7_public as public
from scripts.swarm.round7_evidence import (
    DOC,
    WORKER,
    WORKER_PATHS,
    dump,
    encoder,
    inventory,
    match,
)
from scripts.swarm.round7_factual import SETTINGS, canonical, export_input, require, sha
from scripts.swarm.round7_trial import _public_input_only, run_one

BASELINE = "ab45964ceb346c9382d7b875431e2d572ef4c799"
RUNNER = "fb99b854dd10aadc1819cd780d8e371cedb4ae91"
PANEL = ROOT / DOC / "public/development.json"


def archive(repo, revision, *paths):
    result = subprocess.check_output(
        [
            "git",
            "--no-replace-objects",
            "-C",
            str(repo),
            "archive",
            revision,
            "--",
            *paths,
        ]
    )
    with tarfile.open(fileobj=io.BytesIO(result)) as tar:
        for member in tar:
            if member.isdir():
                continue
            require(member.isreg(), "Unexpected source member")
            f = tar.extractfile(member)
            require(f is not None, "Missing source member")
            yield member.name, f.read()


def source(repo):
    base = dict(archive(repo, BASELINE, "oci"))
    allowed = {k: b for k, b in base.items() if k in WORKER_PATHS}
    runner = dict(
        archive(
            repo,
            RUNNER,
            "oci",
            "scripts/swarm",
            "benchmarks/swarm_bench_v1",
            f"{DOC}/public/development.json",
        )
    )
    for key, b in runner.items():
        if key.endswith((".py", "/development.json")):
            require((ROOT / key).read_bytes() == b, "Use the original public harness")
    for path in (
        "oci/swarm_pipeline/schema.py",
        "oci/swarm_pipeline/neural_text.py",
        "oci/swarm_pipeline/neural_numeric.py",
    ):
        require(allowed[path] == runner[path], f"Changed comparison dependency {path}")
    allowed[WORKER] = runner[WORKER]
    return allowed


def manifest(src):
    md = json.loads(PANEL.read_bytes())
    require(
        md["panel"] == "development"
        and md["settings"]["reference"] == SETTINGS["reference"]
        and len(md["roster"]) == 18,
        "Unexpected public panel",
    )
    for spec in md["roster"]:
        _public_input_only(spec)
    files = {k: hashlib.sha256(v).hexdigest() for k, v in src.items()}
    return {
        "estimator": BASELINE,
        "runner": RUNNER,
        "files": files,
        "roster": md["roster"],
        "settings": SETTINGS["reference"],
        "encoder": encoder(),
        "seed": 0,
    }


def prepare(repo, work):
    work.mkdir(parents=True, exist_ok=False)
    src = source(repo)
    m = manifest(src)
    for path, content in src.items():
        dest = work / "worker" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
    match(inventory(work / "worker"), m["files"], "starting code")
    inputs = work / "inputs"
    inputs.mkdir()
    for spec, (info, study, _) in zip(
        m["roster"], public._draws("development"), strict=True
    ):
        payload = inputs / (spec["key"] + ".npz")
        require(export_input(study, payload) == spec["key"], "Wrong public draw")
        require(
            canonical({**info, "payload": sha(payload)}) == canonical(spec),
            "Changed public pairing",
        )
    dump(work / "baseline.json", m)
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    a = p.parse_args()
    work = a.work.resolve()
    m = prepare(a.repo, work)
    print(
        "18 matched public inputs, starting code and worker hashes checked", flush=True
    )

    def execute(i):
        spec = m["roster"][i]
        record = run_one(spec, "reference", work, work / "jobs" / f"{i:02}_reference")
        print(i, spec["law"], spec["draw"], record["status"], flush=True)
        return record["status"]

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        require(
            set(pool.map(execute, range(18))) == {0}, "Starting version had a failure"
        )
    match(inventory(work / "worker"), m["files"], "source after execution")


if __name__ == "__main__":
    main()
