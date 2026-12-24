"""Count manual columns exposed to the historical direct support scans.

Run only in the clean generator archive after score verification. The
calculation never invokes the estimator or tests an alternative release.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np


def features(x):
    width = 0 if x is None else x.shape[1]
    original = exact = missing = changed = 0
    for j in range(width):
        raw = np.asarray(x[:, j], dtype=np.float64)
        finite = np.isfinite(raw)
        missing += int(not finite.all())
        clean = np.where(finite, raw, 0.0)
        extent = clean.max() - clean.min()
        cells = (
            len(np.unique(np.round((clean - clean.min()) / extent, 6)))
            if extent > 0 and np.isfinite(extent)
            else 1
        )
        observed = len(np.unique(raw[finite]))
        groups = observed + int(not finite.all())
        before = cells if 2 <= cells <= 4 else 0
        now = groups if observed <= 4 and groups > 1 else 0
        original += int(before > 0)
        exact += int(now > 0)
        changed += int(now != before)
    return {
        "manual": width,
        "missing": missing,
        "original_low_cardinality": original,
        "original_beyond_32": max(0, original - 32),
        "exact_low_cardinality": exact,
        "different_level_counts": changed,
        "joint_pool_limited": original > 8 or exact > 8,
    }


def write(studies):
    writer = None
    for info, study, _, _ in studies:
        row = {
            "law": info["law"],
            "draw": info["draw"],
            "outcome": study.outcome_type,
            "separate_followup_design": study.outcome_type == "rmst"
            and study.histories_ctx is not None,
            **features(study.X_manual_ctx),
            "query_missing": int(np.count_nonzero(~np.isfinite(study.X_manual_q)))
            if study.X_manual_q is not None
            else 0,
        }
        if writer is None:
            writer = csv.DictWriter(
                sys.stdout, fieldnames=list(row), lineterminator="\n"
            )
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from scripts.swarm.round7_trial import DOC, EVIDENCE, verified_pairs

    repo = Path(sys.argv[1]).resolve()
    record = json.loads((repo / DOC / "results/summary.json").read_bytes())
    _, studies = verified_pairs(repo, record["prediction_commit"], repo / EVIDENCE)
    write(studies)
