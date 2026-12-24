"""Development-only operating characteristics of the empty-prefix rule.

Repeat assignments conditionally on independent, fixed X. Supply an oracle
text partition to isolate this component. This is a best-case representation
check. No learned treatment model or text extractor runs in this experiment.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from oci.swarm_pipeline.joint_support import _scan
from scripts.swarm.round7_evidence import dump


def operating_characteristics(n, draws):
    nq = 320
    rng = np.random.default_rng([75181, n])
    flags = rng.integers(2, size=(n + nq, 4)).astype(bool)
    values = rng.uniform(size=(n + nq, 10))
    groups = [(g[:n], g[n:]) for v in flags.T for g in (v, ~v)]
    axes = [(None, "numeric", col[:n], col[n:]) for col in values.T]
    mask = flags[:, 0] & (values[:, 0] < 0.30)
    unsupported = mask[n:]
    family = 2 * len(groups) * (1 + 2 * len(axes))
    cutoff = math.ceil(math.log(0.025 / family) / math.log(0.92))
    rows = []
    for label, p in (
        ("balanced", 0.5),
        ("floor", 0.08),
        ("near", 0.04),
        ("rare", 0.01),
        ("absent", 0.0),
        ("uniform_floor", 0.08),
    ):
        prob = (
            np.where(mask[:n], p, 0.30) if label != "uniform_floor" else np.full(n, p)
        )
        trials = np.random.default_rng([43121, n]).uniform(size=(draws, n))
        hard = 0
        matches = 0
        other = 0
        total = 0
        for uniforms in trials:
            a = (uniforms < prob).astype(np.int8)
            diag, q = _scan(groups, axes, a, nq, level=0.025)
            assert diag["min_run"] == cutoff and diag["tests"] == family
            hard += int(diag["hard"])
            matches += int(np.sum(unsupported & q))
            other += int(np.sum(~unsupported & q))
            total += int(np.sum(q))
        rows.append(
            {
                "n": n,
                "draws": draws,
                "scenario": label,
                "cell_p": p,
                "structural": p == 0.0,
                "cell_n": int(mask[:n].sum()),
                "min_run": cutoff,
                "tests": family,
                "hard": hard,
                "flagged": total,
                "flags_in_target": matches,
                "flags_outside": other,
                "query_in_target": int(unsupported.sum()) * draws,
                "query_total": nq * draws,
            }
        )
    return rows


def public_contexts():
    """Evaluate the added screen in isolation, after numeric unit harmonization."""
    from oci.swarm_pipeline.featurizer_v2 import MultimodalLongitudinalFeaturizerV2
    from oci.swarm_pipeline.joint_support import joint_assignment_screen
    from oci.swarm_pipeline.neural_numeric import canonicalize_study_notes_units
    from scripts.swarm.round7_development import ROSTER, _public_draw

    rows = []
    for key in sorted(ROSTER):
        for d in (0, 1):
            s, t = _public_draw(key, d)
            digest = s.input_digest()
            x = canonicalize_study_notes_units(s)
            cache = MultimodalLongitudinalFeaturizerV2(
                note_embedder=None
            ).prepare_cache(x)
            diag, q = joint_assignment_screen(x, cache)
            missing = np.zeros(s.n_q, dtype=bool)
            if t.metadata.get("structural_positivity_violation"):
                missing = np.asarray(t.metadata["unsupported_q_mask"], dtype=bool)
            record = {
                "key": key,
                "draw": d,
                "input": digest,
                "n": s.n_ctx,
                "n_query": s.n_q,
                "assignment_gap": int(missing.sum()),
                "hard": diag["hard"],
                "flags": int(q.sum()),
                "tp": int((q & missing).sum()),
                "fp": int((q & ~missing).sum()),
            }
            for family in ["lexical", "factors"]:
                a = diag[family]
                record[family] = {k: v for k, v in a.items() if k != "query_ambiguous"}
            rows.append(record)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--draws", type=int, default=250)
    parser.add_argument("--contexts", type=Path)
    a = parser.parse_args()
    if a.contexts is not None:
        dump(a.contexts, public_contexts())
    dump(
        a.out,
        [
            row
            for n in (600, 1200, 1600)
            for row in operating_characteristics(n, a.draws)
        ],
    )
