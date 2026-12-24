"""Compare the 27 public legacy fixture outputs to the Round 7 starting code.

Use --fit in isolated processes with the two clean archives as respective
working directories. Run --compare on the two resulting JSON files. No
generator, prior benchmark law or estimator from a separate release is used
within a process.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np

CLASSES = (
    "NestedSmallBaseline",
    "UnifiedCausalPipelineV3",
    "UnifiedCausalPipelineV31",
    "UnifiedCausalPipelineV32",
)
VARIABLES = (
    "ate",
    "ate_se",
    "ate_ci_low",
    "ate_ci_high",
    "mu0",
    "mu1",
    "cate",
    "propensity_q",
)


def fit(dest):
    sys.path.insert(0, str(Path.cwd()))
    from oci.swarm_pipeline import unified_v3 as estimators

    if not Path(estimators.__file__).resolve().is_relative_to(Path.cwd()):
        raise ValueError("Foreign import")
    rows = []
    for version in (31, 32, 33):
        path = Path("tests") / f"test_unified_v{version}.py"
        fixture = runpy.run_path(str(path))["_bit_studies"]
        text = hashlib.sha256(path.read_bytes()).hexdigest()
        for cls in CLASSES[: version - 29]:
            settings = {"use_neural_text": False}
            if cls == CLASSES[-1]:
                settings["use_neural_numeric"] = False
            for s in fixture():
                print(version, cls, s.outcome_type, flush=True)
                before = s.input_digest()
                p = getattr(estimators, cls)(**settings).fit_predict(s, seed=0)
                if before != s.input_digest():
                    raise ValueError("Mutated legacy input")
                values = {
                    k: np.asarray(getattr(p, k), dtype=float).tolist()
                    for k in VARIABLES
                }
                rows.append(
                    {
                        "source": text,
                        "fixture": version,
                        "model": cls,
                        "outcome": s.outcome_type,
                        "study": before,
                        "keys": sorted(p.extra),
                        "alpha": float(p.extra["selected_alpha"]),
                        "values": values,
                    }
                )
    with dest.open("x") as f:
        json.dump(rows, f, sort_keys=True, allow_nan=False)


def compare(start, end):
    def load(path):
        data = json.loads(path.read_text())
        if len(data) != 27:
            raise ValueError("Incomplete fixture set")
        return data

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "fixture",
            "model",
            "outcome",
            "study",
            "keys_equal",
            "alpha_equal",
            "fields_equal",
            *("max_abs_change_" + x for x in VARIABLES),
        ]
    )
    for a, b in zip(load(start), load(end), strict=True):
        if any(
            a[k] != b[k] for k in ("fixture", "model", "outcome", "study", "source")
        ):
            raise ValueError("Unmatched fixture")
        changes = []
        for k in VARIABLES:
            u, v = [np.asarray(z["values"][k]) for z in (a, b)]
            if u.shape != v.shape:
                raise ValueError("Changed output shape")
            changes.append(float(np.max(np.abs(u - v))))
        writer.writerow(
            [
                a["fixture"],
                a["model"],
                a["outcome"],
                a["study"],
                a["keys"] == b["keys"],
                a["alpha"] == b["alpha"],
                not any(changes),
                *changes,
            ]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit", type=Path)
    mode.add_argument("--compare", type=Path, nargs=2)
    args = parser.parse_args()
    if args.fit:
        fit(args.fit)
    else:
        compare(*args.compare)
