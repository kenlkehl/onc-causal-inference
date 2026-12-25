"""Run or replay the exposed draw-zero comparison in development_plan.md.

Run from a source export as specified in the response. The factual program
runs on each public input in its own directory. Only its candidate settings
differ among the additional worker copies. No private payload is accepted.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

ROOT = Path.cwd().resolve()
sys.path.insert(0, str(ROOT))

from scripts.swarm import round7_factual as factual
from scripts.swarm import round7_public as public
from scripts.swarm import round7_score as score
from scripts.swarm import round7_trial as trial
from scripts.swarm.round7_evidence import (
    WORKER,
    dump,
    encoder,
    inventory,
    match,
    worker_files,
)
from scripts.swarm.round7_factual import BASE, SETTINGS, canonical, require, sha

VARIANTS = {
    "reference": BASE,
    "phrase": {**BASE, "use_phrase_adjustment": True},
    "transport": {**BASE, "use_phrase_adjustment": True, "use_phrase_transport": True},
    "propensity": {**BASE, "use_sparse_propensity": True},
    "effect": {**BASE, "use_sparse_prior": True},
    "joint": {**BASE, "use_joint_support": True},
    "followup": {**BASE, "use_followup_support": True},
    "combined": SETTINGS["candidate"],
}
BASE_FILES = ("job.json", "p.npz", "process.log", "receipt.json")


def method(label):
    return "reference" if label == "reference" else "candidate"


def worker(work, label, source, inputs):
    sub = work / label
    sub.mkdir(exist_ok=False)
    trial.copy_worker(sub / "worker", source)
    path = sub / "worker" / WORKER
    if label not in {"combined", "reference"}:
        # Override only the copied parameter table, leaving the estimator,
        # validation logic, factual guards and shared files untouched.
        code = path.read_text()
        require(code.count("\nSEED = 0\n") == 1, "Unexpected worker version")
        path.write_text(
            code.replace(
                "\nSEED = 0\n",
                f'\nSETTINGS["candidate"] = {VARIANTS[label]!r}\nSEED = 0\n',
            )
        )
    files = {**source, WORKER: sha(path)}
    match(inventory(sub / "worker"), worker_files(files), "development worker")
    shutil.copytree(inputs, sub / "inputs")
    return files


def prepare(work):
    inputs = work / "inputs"
    inputs.mkdir(parents=True, exist_ok=False)
    cases = {}
    roster = []
    for info, study, truth in public._draws("development"):
        if info["draw"] != 0:
            continue
        name = info["key"]
        x = inputs / (name + ".npz")
        require(factual.export_input(study, x) == name, "Changed development input")
        spec = trial._public_input_only({**info, "payload": sha(x)})
        require(name not in cases, "Duplicate development case")
        cases[name] = (info, study, truth)
        roster.append(spec)
    require(len(roster) == 9, "Unexpected public roster")
    source = public._sources()
    files = {k: worker(work, k, source, inputs) for k in VARIANTS}
    meta = {
        "roster": roster,
        "settings": VARIANTS,
        "worker": {k: v[WORKER] for k, v in files.items()},
        "source": public.source_id(),
        "encoder": encoder(),
        "harness": sha(Path(__file__)),
        "scorer": sha(Path(score.__file__)),
        "launcher": sha(Path(trial.__file__)),
    }
    jobs = {}
    for i, spec in enumerate(roster):
        for label in VARIANTS:
            if label == "followup" and cases[spec["key"]][1].outcome_type != "rmst":
                continue
            jobs[f"{i:02}_{label}"] = (label, spec)
    require(len(jobs) == 65, "Wrong development design")
    return jobs, meta, cases, files


def restore(path, work, names):
    with tarfile.open(path, "r:xz") as archive:
        pending = set(names)
        for item in archive:
            require(
                item.name in pending and item.isreg() and item.size < 50_000_000,
                "Unexpected archive entry",
            )
            pending.remove(item.name)
            member = archive.extractfile(item)
            require(member is not None, "Missing archive content")
            dest = work / item.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                shutil.copyfileobj(member, f)
        require(not pending, "Incomplete archive")


def collect(work, plan):
    jobs, expected, cases, files = plan
    match(json.loads((work / "plan.json").read_bytes()), expected, "design")
    require(
        {j.name for j in (work / "jobs").iterdir()} == set(jobs), "Missing or extra job"
    )
    for k, f in files.items():
        match(inventory(work / k / "worker"), worker_files(f), "executed worker")
    rows = []
    for key, (label, spec) in jobs.items():
        info, study, truth = cases[spec["key"]]
        job = work / "jobs" / key
        record = json.loads((job / "job.json").read_bytes())
        check = inventory(job)
        require(set(check) == set(BASE_FILES), "Incomplete attempt")
        del check["job.json"]
        m = method(label)
        require(
            record["status"] == 0
            and record["key"] == spec["key"]
            and record["method"] == m
            and record["files"] == check,
            "Failed or changed job",
        )
        seal = {"files": files[label], "lock": {"encoder": expected["encoder"]}}
        # Read the exact per-variant settings embedded in that worker's output.
        with patch.dict(SETTINGS, {m: VARIANTS[label]}):
            pred = trial._receipt(
                json.loads((job / "receipt.json").read_bytes()),
                spec,
                m,
                study,
                job / "p.npz",
                seal,
            )
            row = score.cell(info, study, truth, m, pred)
        row["variant"] = label
        row["prediction"] = pred.digest(study.study_id, m)
        row["joint_advisory"] = sum(pred.extra.get("query_joint_advisory") or [])
        row["followup_advisory"] = sum(
            (pred.extra.get("followup_support") or {}).get("query_advisory") or []
        )
        rows.append(row)
    return rows


def run(work, plan, workers):
    jobs, meta, _, _ = plan
    dump(work / "plan.json", meta)

    def one(key):
        label, spec = jobs[key]
        record = trial.run_one(spec, method(label), work / label, work / "jobs" / key)
        print(key, record["status"], flush=True)
        return record["status"]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        require(
            set(pool.map(one, jobs)) == {0}, "Failed public job. Inspect the attempts."
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["prepare", "run", "collect", "verify"])
    ap.add_argument("work", type=Path)
    ap.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    opts = ap.parse_args()
    base = opts.work.resolve()
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder) if opts.action == "verify" else base
        if opts.action == "collect":
            temp = Path(folder)
            plan = prepare(temp)
        else:
            plan = prepare(work)
        jobs, meta, _, _ = plan
        names = {"plan.json"} | {f"jobs/{j}/{k}" for j in jobs for k in BASE_FILES}
        path = base / "development.tar.xz"
        csv = base / "development.csv"
        if opts.action == "prepare":
            print(canonical({"count": len(jobs), "source": meta["source"]}))
            return
        if opts.action == "verify":
            restore(path, work, names)
            score.write_csv(work / csv.name, collect(work, plan))
            require(
                csv.read_bytes() == (work / csv.name).read_bytes(),
                "Changed development metrics",
            )
            print("Verified", len(jobs), "public fits", sha(path))
            return
        if opts.action == "run":
            run(work, plan, opts.workers)
        rows = collect(work, plan)
        with tarfile.open(path, "x:xz", preset=3) as archive:
            for name in sorted(names):
                item = tarfile.TarInfo(name)
                data = (work / name).read_bytes()
                item.size = len(data)
                archive.addfile(item, io.BytesIO(data))
        score.write_csv(csv, rows)
        print("Recorded", len(rows), "development fits", sha(path))


if __name__ == "__main__":
    main()
