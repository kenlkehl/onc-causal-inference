"""Verify and tabulate the earlier reference on public development data only.

Use the same fb99b854 export as baseline.py. Pass --publish-from exclusively
when packaging an already complete public run. Other calls are read-only.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import baseline

from scripts.swarm.round7_evidence import WORKER, inventory, match
from scripts.swarm.round7_factual import (
    activity,
    canonical,
    export_input,
    read_prediction,
    require,
    sha,
)
from scripts.swarm.round7_score import cell, write_csv

NAMES = {"baseline.json"} | {
    f"jobs/{i:02}_reference/{name}"
    for i in range(18)
    for name in ("process.log", "receipt.json", "p.npz", "job.json")
}


def publish(work, destination):
    require(
        {"jobs/" + f for f in inventory(work / "jobs")} == NAMES - {"baseline.json"},
        "Wrong public attempts",
    )
    m = json.loads((work / "baseline.json").read_bytes())
    match(inventory(work / "worker"), m["files"], "archived worker")
    match(
        inventory(work / "inputs"),
        {s["key"] + ".npz": s["payload"] for s in m["roster"]},
        "archived input payloads",
    )
    with tarfile.open(destination, "x:xz", preset=3) as t:
        for k in sorted(NAMES):
            f = work / k
            require(f.is_file() and not f.is_symlink(), "Expected regular file")
            data = f.read_bytes()
            info = tarfile.TarInfo(k)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))


def unpack(path, root):
    wanted = NAMES.copy()
    with tarfile.open(path, "r:xz") as t:
        for m in t:
            require(m.name in wanted and m.isreg(), "Unexpected public member")
            wanted.remove(m.name)
            target = root / m.name
            target.parent.mkdir(parents=True, exist_ok=True)
            f = t.extractfile(m)
            require(f is not None, "Missing public member")
            with target.open("xb") as out:
                out.write(f.read())
    require(not wanted, "Incomplete public archive")


def read_job(folder, spec, study, record):
    job = json.loads((folder / "job.json").read_bytes())
    hashes = inventory(folder)
    del hashes["job.json"]
    require(
        job["status"] == 0
        and job["method"] == "reference"
        and job["key"] == spec["key"]
        and hashes == job["files"],
        "Changed public job",
    )
    receipt = json.loads((folder / "receipt.json").read_bytes())
    path = folder / "p.npz"
    p, seconds = read_prediction(path, study, "reference")
    imports = receipt["imports"]
    allowed = record["files"]
    require(
        "oci/swarm_pipeline/unified_v3.py" in imports
        and WORKER in imports
        and all(k in allowed and v == allowed[k] for k, v in imports.items()),
        "Unexpected worker import",
    )
    expected = {
        "input": spec["key"],
        "payload": spec["payload"],
        "method": "reference",
        "settings": record["settings"],
        "seed": 0,
        "prediction": sha(path),
        "seconds": seconds,
        "activation": activity(p),
        "imports": imports,
        "executed": allowed[WORKER],
        "forbidden_events": [],
    }
    require(canonical(receipt) == canonical(expected), "Changed receipt")
    # The old implementation predates the extended per-fold activity record.
    extra = p.extra
    require(
        extra["neural_text_active"]
        and extra["neural_weights_sha256"] == record["encoder"]["text"]
        and extra["neural_device_used"] == "cpu"
        and extra["neural_fallback_reason"] is None
        and not extra.get("neural_mil_active"),
        "Unexpected encoder",
    )
    return p


def extract(repo, work):
    record = json.loads((work / "baseline.json").read_bytes())
    require(
        canonical(record) == canonical(baseline.manifest(baseline.source(repo))),
        "Changed baseline source or roster",
    )
    fields = (
        "law",
        "draw",
        "key",
        "group",
        "outcome",
        "n",
        "q",
        "scale",
        "null",
        "identifiable",
        "released",
        "withheld",
        "advisory",
        "reason",
        "ate_target",
        "ate",
        "hit",
        "abs_ate",
        "scaled_abs_ate",
        "scaled_signed",
        "low",
        "high",
        "scaled_width",
        "pehe",
        "scaled_pehe",
        "centered_pehe",
        "flat_pehe",
        "scaled_gain_vs_flat",
        "opened",
        "prop_rmse",
        "oof_prop_rmse",
        "unsupported",
        "tp",
        "fn",
        "fp",
        "tn",
        "contains_range",
        "fallbacks",
        "forest_fallbacks",
        "forest_errors",
    )
    studies = baseline.public._draws("development")
    for i, (spec, (info, study, truth)) in enumerate(
        zip(record["roster"], studies, strict=True)
    ):
        x = work / f"{i}.npz"
        require(
            export_input(study, x) == spec["key"]
            and canonical({**info, "payload": sha(x)}) == canonical(spec),
            "Wrong public input or target",
        )
        p = read_job(work / f"jobs/{i:02}_reference", spec, study, record)
        row = cell(info, study, truth, "reference", p)
        yield {
            **{k: row.get(k) for k in fields},
            "prediction": p.digest(study.study_id, "reference"),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--publish-from", type=Path)
    a = p.parse_args()
    archive = a.out / "baseline.tar.xz"
    dest = a.out / "baseline.csv"
    if a.publish_from:
        publish(a.publish_from, archive)
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        unpack(archive, work)
        data = list(extract(a.repo, work))
        table = work / "baseline.csv"
        write_csv(table, data)
        if a.publish_from:
            with dest.open("xb") as f:
                f.write(table.read_bytes())
        require(sha(table) == sha(dest), "Public baseline table changed")
        print(len(data), "starting estimator development records verified")


if __name__ == "__main__":
    main()
