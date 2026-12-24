"""Independent synthetic validation panel for the supplemental RMST screen.

Run once from the source root with PYTHONPATH set to that root. This tests the
new component alone and uses no benchmark generators or full nuisance fits.
"""

from __future__ import annotations

import csv
import sys

import numpy as np
from scipy.special import expit

from oci.swarm_pipeline.followup_support import screen_followup_support
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote
from oci.swarm_pipeline.unified_v3 import _swap_symmetric_folds


N, NQ, REPS = 960, 240, 100
# The last field gives retention through H for a targeted subgroup. In the
# first two cases everyone has a smooth, strictly positive censor survival.
CASES = (
    ("smooth_heavy", "main", "smooth", None),
    ("strong_mortality", "main", "mortality", None),
    ("ties_25", "main", "ties", 0.25),
    ("window_25", "main", "window", 0.25),
    ("window_10", "main", "window", 0.10),
    ("window_05", "main", "window", 0.05),
    ("window_02", "main", "window", 0.02),
    ("accelerating_05", "main", "accelerating", 0.05),
    ("small_05", "small", "window", 0.05),
    ("phrases_05", "phrases", "window", 0.05),
    ("window_00", "main", "window", 0.0),
    ("small_00", "small", "window", 0.0),
    ("phrases_00", "phrases", "window", 0.0),
    ("late_00", "main", "late", 0.0),
    ("parity_00", "parity", "window", 0.0),
)


def make_fixture(case: int, draw: int):
    _, subgroup, process, retention = CASES[case]
    rng = np.random.default_rng([78301, case, draw])
    x = rng.normal(size=(N + NQ, 6))
    phrase = rng.binomial(1, 0.5, len(x))
    group = {
        "main": x[:, 0] > 0.30,
        "small": x[:, 0] > 1.10,
        "phrases": (x[:, 0] > 0) & (phrase == 1),
        "parity": (x[:, 0] > 0) ^ (x[:, 5] > 0),
    }[subgroup]
    arm = int(rng.integers(2))
    p = 0.05 + 0.90 * expit(1.7 * x[:N, 1] - 0.9 * x[:N, 2] - 0.8 * group[:N])
    a = np.where(rng.random(N) < p, arm, 1 - arm)
    target = group[:N] & (a == arm)
    death_rate = np.exp(-1.1 + 0.45 * x[:N, 2] + 0.3 * group[:N])
    if process == "mortality":
        death_rate[target] *= 12.0
    death = rng.exponential(1.0 / death_rate)
    shape = 0.6 + 3.4 * expit(x[:N, 4])
    cumulative = np.where(target, 3.5, 0.25) * np.exp(0.3 * x[:N, 3])
    censor = (rng.exponential(size=N) / cumulative) ** (1.0 / shape)
    if retention is not None:
        lost = target & (rng.random(N) >= retention)
        censor[target & ~lost] = 2.0
        if process == "accelerating":
            censor[lost] = 0.62 * rng.exponential(size=lost.sum()) ** (1.0 / 18)
        elif process == "ties":
            censor[lost] = 0.5625
        else:
            bounds = (0.88, 0.94) if process == "late" else (0.52, 0.60)
            censor[lost] = rng.uniform(*bounds, size=lost.sum())

    histories = None
    if subgroup == "phrases":
        # Half of the query records use two new codes, one for each sign.
        # The marker remains observable but the training vocabulary cannot
        # determine the mapping, so these are possible matches at prediction.
        unseen = np.r_[np.zeros(N, dtype=bool), rng.random(NQ) < 0.5]
        names = ("rose. lily.", "oak. elm.", "silver. gold.", "blue. green.")
        histories = tuple(
            PatientHistory(notes=(PatientNote(-1, "visit", names[i]),))
            for i in phrase + 2 * unseen
        )
    t = np.minimum(death, censor)
    factual = FactualStudy(
        "study", "rmst", "multimodal" if histories else "tabular_only",
        a, t, NQ, x[:N], x[N:],
        histories_ctx=histories[:N] if histories else None,
        histories_q=histories[N:] if histories else None,
        event_indicator_ctx=death <= censor, rmst_horizon=1.0,
    )
    return factual, group[N:] & (retention == 0.0)


def run(case: int):
    counts = dict(
        tested=0, warnings=0, held=0, true_positive=0, false_negative=0,
        false_positive=0, true_negative=0, ambiguous=0, solver_failures=0,
    )
    for draw in range(REPS):
        s, target = make_fixture(case, draw)
        s.validate()
        screen = screen_followup_support(
            s, s.A_ctx, s.event_time_ctx, s.event_indicator_ctx,
            folds=_swap_symmetric_folds(s.A_ctx, 5, 17),
        )
        w = screen.warning
        d = screen.diagnostics
        counts["tested"] += int(d["n_timing_tests"] > 0)
        counts["warnings"] += int(d["n_warning_landmarks"] > 0)
        counts["held"] += int(bool(screen.hits))
        counts["true_positive"] += int((w & target).sum())
        counts["false_negative"] += int((~w & target).sum())
        counts["false_positive"] += int((w & ~target).sum())
        counts["true_negative"] += int((~w & ~target).sum())
        counts["ambiguous"] += sum(d["query_ambiguous"])
        counts["solver_failures"] += d["n_solver_failures"]
    return {"case": CASES[case][0], "draws": REPS, **counts}


if __name__ == "__main__":
    writer = None
    for i in range(len(CASES)):
        row = run(i)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()
