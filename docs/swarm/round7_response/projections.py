"""Inspect one exposed projection discrepancy using only the context rows.

Run with a 5828850f export as working directory. This checks the feature map,
without fitting a causal estimator. The case was selected after seeing its
nonzero population contrast with no reported outer validation projections.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd().resolve()))
from oci.swarm_pipeline.neural_numeric import canonicalize_study_notes_units
from oci.swarm_pipeline.phrase_adjustment import _basis_parts, prepare_phrase_inputs
from oci.swarm_pipeline.phrase_transport import SentenceEncoder
from oci.swarm_pipeline.unified_v3 import _swap_symmetric_folds
from scripts.swarm import round7_public as public
from scripts.swarm.round7_factual import stripped


def main():
    info, study = next(
        (info, study)
        for info, study, _ in public._draws("development")
        if info["law"] == "r5_07" and info["draw"] == 0
    )
    s = stripped(study)
    if s.input_digest() != info["key"]:
        raise ValueError("Changed public input")
    s = canonicalize_study_notes_units(s)
    data = prepare_phrase_inputs(s.histories_ctx, s.X_manual_ctx)
    encode = SentenceEncoder()

    def count(i, j):
        inp = data.take(i).append(data.take(j))
        base, mask, _ = _basis_parts(inp, len(i), None)
        revised, changed, _ = _basis_parts(inp, len(i), encode)
        if (
            mask.any()
            or not np.array_equal(base[: len(i)], revised[: len(i)])
            or not np.array_equal(
                np.any(base[len(i) :] != revised[len(i) :], axis=1), changed
            )
        ):
            raise ValueError("Unexpected projected rows")
        return int(changed.sum())

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ("outer_fold", "outer_validation", "inner_validation", "single_fold_training")
    )
    folds = _swap_symmetric_folds(s.A_ctx, 5, seed=17)
    for k in range(5):
        tr = np.flatnonzero(folds != k)
        va = np.flatnonzero(folds == k)
        inner = _swap_symmetric_folds(s.A_ctx[tr], 3, seed=101 + 31 * k)
        pairs = [(tr[inner != m], tr[inner == m]) for m in range(3)]
        writer.writerow(
            (
                k,
                count(tr, va),
                sum(count(i, j) for i, j in pairs),
                sum(count(j, i) for i, j in pairs),
            )
        )


if __name__ == "__main__":
    main()
