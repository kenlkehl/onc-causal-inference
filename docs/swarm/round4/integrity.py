"""Independent byte commitments from Git 10552928 and the original 82949bab archive.

These are retrospective publication checks, not additions to the historical seal.
A caller cannot substitute its own edited manifest for the trusted digests.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REVISION = "82949bab7955645065e5b016f7f3b068d9c0ab8a"
ARCHIVE = "ccad4a43ded23658cb604f618b1ea020055950e28e189768c13025af4f0555fd"
SEAL = "6429003a5c17ade88e9c097b9118dc3166c68f9aec4fdb137d8734a35fc1f3c5"
FROZEN = "f90423aeb44173169136f7d4fad9375e21e656593d4036625dbfb0cdb2f69435"

SUMMARIES = {
    "summary.json": "b605d11effcc68a9458a7048f3d7cfa4cea4430a99a245fb38f1a1610c1f0793",
    "draws.csv": "4925296dda6295113036438acfc20bcdd2f56f7db1a55e54d22733f0d4484a3b",
    "pilot.csv": "399433f4f24fbf34763dc94c45c5ca125f940987224b17041ad60503fe74b1b5",
    "corrected.csv": "299c8eb6c1221f6bdda79eda33ff9f047187847cc2d19f2ea5bd9e9f57807850",
}
FILES = {
    "seal.json": SEAL,
    "frozen.json": FROZEN,
    "scores.json": "9ba3d0e1a7e01c3b765e997c0564031bacf4ccab074e77d7099578493816975c",
    "attempt.json": "8b0a9e0d080be4c81cd8681da3d7f31691ece0b728d735aa745d798b58186109",
    "jobs.json": "6a5a51830520e4264ee19991438e35018deab6372cbec89d9790bca810845f83",
    "plan.md": "1f1f6e196cbbbad161661bc6d8622b621f6fb7dbdaecff09110392ca69780d9f",
    "protocol.md": "f0a1b2fa5877e31bb10f6252c51dfbad0797a60f038a7ff1adf2246cee41870f",
    "public_probes.py": "14b8fddf10c61c9e991c03b5ca8de54e7541264327b8f17e53a1d0abd69f9a6c",
    "inspect_roster.py": "80d520fe23947faf6ecb18d2cee614e8e706001919a2275469b1e108c48ba8c2",
    "inspect_truth.py": "35e41be94b63e4d244d22abd57e8b7b4a8eebfdb2fa0908821d0b7a6b73793c5",
    **SUMMARIES,
}
# Each hash binds relative paths and all bytes, including metadata and OOF arrays
# that the historical CausalPrediction.digest intentionally did not cover.
TREES = {
    "pilot": "15db963eb375e230b0334ac1df65b3b756e4fb334e8c768e50e6b470830e3782",
    "corrected": "95f7f55544c8a03eea41faaa6f3ad48b1fd9cc54e3597c08ab4c89a93f233522",
    "predictions": "0b99ee3c3b81b6510db8d8b2e55173a64a611f1f03fd484da2b5d61cd4e28ee5",
    "probes": "2629e923a10466b386f6ea23149f1e4da7c290df97cdea1728a51c92110e93d8",
}


def file_hash(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file at {path}")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(folder: Path) -> dict[str, str]:
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Expected an evidence directory at {folder}")
    files = {}
    for p in folder.rglob("*"):
        if p.is_symlink() or not p.is_dir():
            files[p.relative_to(folder).as_posix()] = file_hash(p)
    return files


def digest(files: dict[str, str]) -> str:
    raw = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def verify_tree(folder: Path, expected: str) -> None:
    if digest(inventory(folder)) != expected:
        raise ValueError(f"Unexpected file set or content in {folder}")


def verify_files(folder: Path, files: dict[str, str]) -> None:
    for filename, expected in files.items():
        if file_hash(folder / filename) != expected:
            raise ValueError(f"Historical digest mismatch for {filename}")


def verify_evidence(folder: Path) -> None:
    verify_files(folder, FILES)
    for name, expected in TREES.items():
        verify_tree(folder / name, expected)
