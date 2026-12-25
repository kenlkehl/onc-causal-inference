"""Exercise the actual isolated Round 8 worker on small invented examples.

Use only the pre-disclosure method snapshot. This is not a trial launch.
"""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts.swarm import round8_trial as trial
from scripts.swarm.round8_development import example
from scripts.swarm.round8_evidence import WORKER_PATHS, encoder
from scripts.swarm.round8_factual import (
    METHODS,
    ROOT,
    canonical,
    export_input,
    fingerprint,
    require,
    sha,
    stripped,
)

JOBS = (
    ("mixed", "sequence"),
    ("mixed", "off"),
    ("order", "bag"),
    ("recording", "presence"),
    ("survival", "sequence"),
    ("tail", "sequence"),
    ("manual", "sequence"),
    *((("manual", "wide"),) if "wide" in METHODS else ()),
)


def study(case):
    s = example(
        case if case in ("mixed", "order", "recording") else "order", 781, 112, 36
    )[0]
    rng = np.random.default_rng(192491)
    if case == "manual":
        x = rng.normal(size=(s.n_ctx + s.n_q, 64))
        x[::7, 2] = np.nan
        return stripped(
            replace(
                s,
                modality="tabular_only",
                histories_ctx=None,
                histories_q=None,
                X_manual_ctx=x[: s.n_ctx],
                X_manual_q=x[s.n_ctx :],
                manual_feature_names=(),
                outcome_type="binary",
                Y_ctx=(s.Y_ctx > 0).astype(int),
            )
        )
    if case in ("tail", "survival"):
        t = rng.uniform(1.0, 14.0, s.n_ctx)
        event = (t < 10.0).astype(int)
        t = np.minimum(t, 10.0)
        if case == "tail":
            t[s.A_ctx == 1] = 1.0
            event[s.A_ctx == 1] = 0
        return stripped(
            replace(
                s,
                outcome_type="rmst",
                Y_ctx=t,
                event_time_ctx=t,
                event_indicator_ctx=event,
                rmst_horizon=10.0,
            )
        )
    return s


def check(case, method, root):
    s = study(case)
    files = {k: sha(ROOT / k) for k in sorted(WORKER_PATHS)}
    seal = {"files": files, "lock": {"encoder": encoder()}}
    with tempfile.TemporaryDirectory(dir=root) as folder:
        work = Path(folder)
        trial.copy_worker(work / "worker", files)
        inputs = work / "inputs"
        inputs.mkdir()
        key = s.input_digest()
        payload = inputs / (key + ".npz")
        require(export_input(s, payload) == key, "Misbound study")
        info = {
            "key": key,
            "group": "control" if case == "manual" else "powered",
            "payload": sha(payload),
        }
        job = work / "first" / "0"
        entry = trial.run_one(info, method, work, job)
        require(entry["status"] == 0, (job / "process.log").read_text()[-2500:])
        receipt = json.loads((job / "receipt.json").read_bytes())
        p = trial._receipt(receipt, info, method, s, job / "p.npz", seal)
        require(
            p.extra["point_estimate_withheld"] == (case == "tail"),
            "Unexpected withdrawal",
        )
        # Exercise both the receipt binding and independent activity check.
        broken = copy.deepcopy(receipt)
        broken["payload"] = "0" * 64
        try:
            trial._receipt(broken, info, method, s, job / "p.npz", seal)
        except ValueError as exc:
            require("Receipt does not bind" in str(exc), "Unexpected refusal")
        else:
            raise ValueError("Read a corrupted receipt")
        record = {
            "worker": fingerprint(files),
            "case": case,
            "method": method,
            "key": key,
            "input_bytes": sha(payload),
            "prediction": p.digest(key, method),
            "encoder": seal["lock"]["encoder"],
            "receipt": receipt,
        }
        return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("index", type=int, choices=range(len(JOBS)))
    a = p.parse_args()
    a.directory.mkdir(exist_ok=True)
    record = check(*JOBS[a.index], a.directory.resolve())
    with (a.directory / f"{a.index}.json").open("x") as f:
        f.write(canonical(record) + "\n")
