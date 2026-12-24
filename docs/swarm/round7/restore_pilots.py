"""Recover public historical development sources, without running estimators.

Use only with a trusted project checkout and existing local Git objects.
Each source subdirectory can run its own round7_development driver.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
from pathlib import Path

DATA = Path(__file__).resolve().parent / "public"
MODULES = "oci/swarm_pipeline"
DRIVER = "scripts/swarm/round7_development.py"


def archive(repo: Path, revision: str, paths: list[str]) -> tarfile.TarFile:
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Expected a full local Git revision")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    raw = subprocess.check_output(
        ["git", "-C", str(repo), "archive", "--format=tar", revision, "--", *paths],
        env=env,
    )
    return tarfile.open(fileobj=io.BytesIO(raw))


def recover(source: bytes, changes: list, digest: str) -> bytes:
    lines = source.decode().splitlines(keepends=True)
    stop = len(lines)
    for i, j, addition in reversed(changes):
        if not 0 <= i <= j <= stop:
            raise ValueError("Overlapping changes")
        lines[i:j] = [addition]
        stop = i
    result = "".join(lines).encode()
    if hashlib.sha256(result).hexdigest() != digest:
        raise ValueError("Changed development file")
    return result


def snapshot(root: Path) -> str:
    h = hashlib.sha256()
    for f in [*sorted((root / MODULES).glob("*.py")), root / DRIVER]:
        h.update(f.name.encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def restore(repo: Path, dest: Path):
    plan = json.loads((DATA / "pilot_sources.json").read_bytes())
    files = plan["files"]
    prepared = {}
    for rev in sorted({item["rev"] for item in files.values()}):
        subset = {k: v for k, v in files.items() if v["rev"] == rev}
        paths = sorted({v["path"] for v in subset.values()})
        with archive(repo, rev, paths) as tar:
            for key, entry in subset.items():
                name = entry["path"]
                member = tar.getmember(name)
                if (
                    not member.isfile()
                    or not name.startswith(("benchmarks/", "scripts/", MODULES + "/"))
                    or ".." in Path(name).parts
                ):
                    raise ValueError("Unexpected source")
                data = tar.extractfile(member)
                if data is None:
                    raise FileNotFoundError(name)
                prepared[key] = recover(data.read(), entry.get("changes", []), key)

    dest.mkdir(parents=True, exist_ok=False)
    with archive(repo, plan["base"], ["oci", "benchmarks", "scripts"]) as tar:
        for spec in plan["stages"]:
            ident = spec["source"]
            if not re.fullmatch("[a-f0-9]{64}", ident):
                raise ValueError("Invalid snapshot label")
            out = dest / ident[:12]
            out.mkdir()
            tar.extractall(out, filter="data")
            for key in spec["files"]:
                (out / files[key]["path"]).write_bytes(prepared[key])
            if snapshot(out) != ident:
                raise ValueError("Different pipeline or driver")
            print(ident)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    a = parser.parse_args()
    restore(a.repo, a.dest)
