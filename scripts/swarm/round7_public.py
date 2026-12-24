"""Recheck the chosen settings in isolated workers on public development cases.

Use a clean source export. No private generator is needed. This command accepts
only the nine development laws on two declared draws, or the supplemental
width exercise on draws 3000 to 3007 with 0 and 160 additional columns.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scripts.swarm import round7_trial as trial
from scripts.swarm.round7_development import ROSTER, WIDE, _public_draw, width_truth
from scripts.swarm.round7_evidence import (
    WORKER,
    dump,
    encoder,
    inventory,
    match,
    worker_files,
)
from scripts.swarm.round7_factual import (
    METHODS,
    ROOT,
    SETTINGS,
    canonical,
    export_input,
    fingerprint,
    require,
    sha,
)
from scripts.swarm.round7_probes import source_id
from scripts.swarm.round7_score import paired, write_csv


def _sources():
    # A reproducible source set in a clean export. Omit local bytecode.
    paths = [
        p
        for p in (ROOT / "oci").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    ]
    paths.append(ROOT / WORKER)
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def _draws(panel="development"):
    require(panel in ("width_check", "development"), "Unknown panel")
    if panel == "width_check":
        for d in range(3000, 3008):
            for key in WIDE:
                for additional in (0, 160):
                    s, t = width_truth(key, d, additional)
                    info = {
                        "law": f"{key}_{s.d_manual}",
                        "draw": d,
                        "family": key,
                        "group": panel,
                        "key": s.input_digest(),
                        "target": fingerprint(dataclasses.asdict(t)),
                    }
                    yield info, s, t
        return
    for key in ROSTER:
        for d in (0, 1):
            s, t = _public_draw(key, d)
            md = t.metadata.copy()
            # Older public studies may omit fields for the inapplicable
            # failure mechanism or for identifiable cases.
            require(md["split"] == "dev", "Unexpected development split")
            for k in (
                "structural_positivity_violation",
                "structural_followup_violation",
            ):
                md.setdefault(k, False)
            md.setdefault("unsupported_q_mask", np.zeros(s.n_q, dtype=bool))
            structural = (
                md["structural_positivity_violation"]
                or md["structural_followup_violation"]
            )
            require(md.get("identifiable", True) != structural, "Support mismatch")
            info = {
                "law": key,
                "draw": d,
                "family": md.get("family_id", key),
                "group": "structural" if structural else "development",
                "key": s.input_digest(),
                "target": fingerprint(dataclasses.asdict(t)),
            }
            yield info, s, dataclasses.replace(t, metadata=md)


def _prepare(work, panel):
    work.mkdir(exist_ok=False, parents=True)
    files = _sources()
    trial.copy_worker(work / "worker", files)
    inputs = work / "inputs"
    inputs.mkdir()
    roster = []
    for info, s, _ in _draws(panel):
        x = inputs / (info["key"] + ".npz")
        require(export_input(s, x) == info["key"], "Changed input")
        roster.append({**info, "payload": sha(x)})
    manifest = {
        "panel": panel,
        "roster": roster,
        "files": files,
        "worker_files": worker_files(files),
        "settings": SETTINGS,
        "lock": {"encoder": encoder()},
        "source": source_id(),
    }
    dump(work / "public.json", manifest)
    return manifest


def _launch(work, manifest, workers):
    jobs = [(i, spec, m) for i, spec in enumerate(manifest["roster"]) for m in METHODS]

    def one(arg):
        i, spec, m = arg
        record = trial.run_one(spec, m, work, work / "jobs" / f"{i:02}_{m}")
        print(i, m, record["status"], flush=True)
        return record["status"]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        require(
            set(pool.map(one, jobs)) == {0}, "Public job failed. Check process logs."
        )


def collect(work, out, panel):
    manifest = json.loads((work / "public.json").read_bytes())
    # The public launch at 1dca87c2 used all OCI files. Recollection checks
    # those exact bytes and still restricts observed imports to the new list.
    # New launches always record and use only the narrower tree.
    if "worker_files" in manifest:
        expected = worker_files(manifest["files"])
        match(manifest["worker_files"], expected, "public worker manifest")
    else:
        expected = manifest["files"]
    match(inventory(work / "worker"), expected, "public worker files")
    require(
        manifest["panel"] == panel
        and manifest["files"] == _sources()
        and manifest["source"] == source_id()
        and manifest["settings"] == SETTINGS
        and manifest["lock"]["encoder"] == encoder(),
        "Public execution drift",
    )
    jobs = work / "jobs"
    require(
        {p.name for p in jobs.iterdir()}
        == {f"{i:02}_{m}" for i in range(len(manifest["roster"])) for m in METHODS},
        "Wrong job roster",
    )
    cells, pairs = [], []
    for i, ((info, s, t), spec) in enumerate(
        zip(_draws(panel), manifest["roster"], strict=True)
    ):
        require(
            canonical({**info, "payload": spec["payload"]}) == canonical(spec),
            "Changed study",
        )
        trial.input_record(work / "inputs", spec)
        predictions = {}
        for m in METHODS:
            job = jobs / f"{i:02}_{m}"
            record = json.loads((job / "job.json").read_bytes())
            files = inventory(job)
            del files["job.json"]
            require(
                record["status"] == 0
                and record["key"] == spec["key"]
                and record["method"] == m
                and files == record["files"],
                "Changed public attempt",
            )
            predictions[m] = trial._receipt(
                json.loads((job / "receipt.json").read_bytes()),
                spec,
                m,
                s,
                job / "p.npz",
                manifest,
            )
        rows, pair = paired(info, s, t, predictions)
        for row in rows:
            m = row["method"]
            row["prediction"] = predictions[m].digest(s.study_id, m)
        cells.extend(rows)
        pairs.append(pair)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / f"{panel}.csv", cells)
    write_csv(out / f"{panel}_pairs.csv", pairs)
    dump(
        out / f"{panel}.json",
        {k: manifest[k] for k in ("panel", "settings", "source", "roster")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument(
        "--panel", choices=("development", "width_check"), default="development"
    )
    args = parser.parse_args()
    work = args.work.resolve()
    if not args.collect_only:
        _launch(work, _prepare(work, args.panel), args.workers)
    collect(work, args.out, args.panel)
