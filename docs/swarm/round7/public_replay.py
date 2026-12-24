"""Verify the two post-selection public panels without fitting.

Use a clean export of the estimator revision, including public tables and
archives. Requires the original frozen encoder files for fingerprint checks.
The archive supplies job records only. Regenerate all allowed factual inputs
and reference arrays, and reconstruct the exact local source inventory.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.swarm import round7_public as public
from scripts.swarm.round7_evidence import inventory, match, worker_files
from scripts.swarm.round7_factual import METHODS, export_input, require, sha

OUT = Path(__file__).resolve().parent / "public"
COUNTS = {"development": 18, "width_check": 64}


def expected(panel):
    return {"public.json"} | {
        f"jobs/{i:02}_{method}/{filename}"
        for i in range(COUNTS[panel])
        for method in METHODS
        for filename in ("job.json", "p.npz", "process.log", "receipt.json")
    }


def pack(work, path, panel):
    """Store original bytes with deterministic order and no user metadata."""
    members = expected(panel)
    require(
        {"jobs/" + p for p in inventory(work / "jobs")} == members - {"public.json"},
        "Unexpected attempt roster",
    )
    with tarfile.open(path, "x:xz", preset=3) as archive:
        for key in sorted(members):
            member = tarfile.TarInfo(key)
            data = (work / key).read_bytes()
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


def restore(work, path, panel):
    names = expected(panel)
    with tarfile.open(path, "r:xz") as archive:
        for member in archive:
            require(member.name in names and member.isreg(), "Unknown archive member")
            names.remove(member.name)
            dst = work / member.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            require(source is not None, "Missing archive member")
            with dst.open("xb") as out:
                shutil.copyfileobj(source, out)
    require(not names, "Missing job files")
    manifest = json.loads((work / "public.json").read_bytes())
    files = public._sources()
    match(manifest["files"], files, "original public source")
    if "worker_files" in manifest:
        files = worker_files(files)
        match(manifest["worker_files"], files, "stripped public source")
    for key in files:
        dst = work / "worker" / key
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / key, dst)
    inputs = work / "inputs"
    inputs.mkdir()
    for (info, study, _), spec in zip(
        public._draws(panel), manifest["roster"], strict=True
    ):
        payload = inputs / (info["key"] + ".npz")
        key = export_input(study, payload)
        require(
            key == spec["key"] and sha(payload) == spec["payload"],
            "Changed public payload",
        )


def verify(panel, out):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        restore(work, out / (panel + ".tar.xz"), panel)
        dest = work / "tables"
        public.collect(work, dest, panel)
        observed = inventory(dest)
        files = [panel + ext for ext in (".json", ".csv", "_pairs.csv")]
        match(observed, {p: sha(out / p) for p in files}, "replayed public tables")
        print(panel, COUNTS[panel] * len(METHODS), "individual fit records verified")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=tuple(COUNTS))
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument(
        "--publish-from",
        type=Path,
        help="Collect an existing finished public run first",
    )
    a = p.parse_args()
    if a.publish_from is not None:
        public.collect(a.publish_from, a.out, a.panel)
        pack(a.publish_from, a.out / (a.panel + ".tar.xz"), a.panel)
    verify(a.panel, a.out)


if __name__ == "__main__":
    main()
