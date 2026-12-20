"""Export the learned prediction path and weights without a simulation runtime."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
MODULES = {
    "estimator_lab": (
        "adaptive adjustment api arrangement basis candidates censor embedding experts "
        "information interaction irregular joint network orient orthogonal packed "
        "projections pseudo pursuit signs sparse study temporal"
    ),
    "trajectory_learning": "encoder inference observations panel",
    "note_learning": (
        "directions full_text inference measurement neural reader records reference "
        "segments similarity study_space usage utility volume"
    ),
}
HISTORY = {
    "basis.npz",
    "reference.npz",
    "regression.npz",
    "sequence.pt",
    "tokenizer.json",
    "utility.pt",
}
SERIES = {"basis.npz", "trajectory.pt"}


def parts(archive, name, spec, expected):
    if set(spec["sha256"]) != expected or spec["format"] != name + "_v1":
        raise ValueError("unexpected prediction package")
    yield name + "/model.json", (archive / "model.json").read_bytes()
    for key in sorted(expected):
        data = (archive / key).read_bytes()
        if hashlib.sha256(data).hexdigest() != spec["sha256"][key]:
            raise ValueError(f"incorrect digest for {key}")
        yield name + "/" + key, data


def contents(history):
    yield "LICENSE", (ROOT / "LICENSE").read_bytes()
    yield (
        "README.md",
        (ROOT / "docs" / "pfn_estimator_portable_2026-12-19.md").read_bytes(),
    )
    yield "predict.py", (ROOT / "scripts" / "estimator_lab" / "predict.py").read_bytes()
    yield (
        "run.py",
        (ROOT / "scripts" / "estimator_lab" / "portable_run.py").read_bytes(),
    )
    # Avoid loading the repository's compatibility interface in an independent checkout.
    yield "oci/__init__.py", b""
    for pkg, files in MODULES.items():
        for mod in ["__init__", *files.split()]:
            key = f"oci/{pkg}/{mod}.py"
            yield key, (ROOT / key).read_bytes()
    series = ROOT / "research_models" / "learned_series"
    for name, folder, expected in [
        ("learned_history", history, HISTORY),
        ("learned_series", series, SERIES),
    ]:
        yield from parts(
            folder, name, json.loads((folder / "model.json").read_text()), expected
        )


def export(out, history=None):
    if history is None:
        history = ROOT / "research_models" / "learned_history"
    return write_archive(out, dict(contents(history)))


def write_archive(out, files):
    files = dict(files)
    manifest = "".join(
        f"{hashlib.sha256(b).hexdigest()}  {k}\n" for k, b in sorted(files.items())
    )
    files["SHA256SUMS"] = manifest.encode()
    with ZipFile(out, mode="x") as archive:
        for key, data in sorted(files.items()):
            entry = ZipInfo("learned_study/" + key)
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data)
    return hashlib.sha256(out.read_bytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "--history",
        type=Path,
        help="optional alternative trusted learned-history directory",
    )
    a = p.parse_args()
    print(export(a.out, a.history))
