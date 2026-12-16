"""Paired follow-up and treatment-timing checks on unsealed selection seeds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from causal_programs import rmst
from oci.tabular_pfn.survival_curve import ENDS, CurveInputs
from oci.tabular_pfn.training import selection_episode_seeds
from scripts.survival_curve_data import (
    MAX_STUDIES,
    limit_context,
    make_episode,
    oracle_curves,
)

PANELS = {"library": MAX_STUDIES["selection"], "risk_groups": 24, "timing": 24}
CUTOFFS = (180, 365, 730, 1825)
# The risk-group cases match the archived Cox working-time diagnostic.
EFFECTS = {
    "null": ("exponential", 1.0, 1.0, (0.0, 0.0)),
    "common": ("exponential", 1.0, 1.0, (-0.5, -0.5)),
    "delayed_common": ("delayed", 0.0, 1.0, (-0.5, -0.5)),
    "constant_interaction": ("exponential", 1.0, 1.0, (0.0, -1.7)),
    "delayed_interaction": ("delayed", 0.0, 1.0, (0.0, -1.7)),
    "crossing_interaction": ("crossing", -0.7, 1.2, (0.0, -1.7)),
}


@dataclass
class Case:
    data: CurveInputs
    survival: np.ndarray
    means: np.ndarray
    meta: dict
    scalar_horizons: tuple[int, ...]
    factual: tuple | None = None


def library_cases(index, *, randomized=False):
    ep = make_episode("selection", index, randomized=randomized)
    for cutoff in CUTOFFS:
        limited = ep.at_cutoff(cutoff)
        yield Case(
            limited.observed,
            ep.survival,
            ep.restricted,
            {**limited.meta, "panel": "randomized" if randomized else "library"},
            (730, 1825) if cutoff == 730 else (cutoff,),
            (limited.query_t, limited.query_days, limited.query_event),
        )


def _controlled(
    seed, group, arm, shock, censor, params, base, coef, panel, name, cutoff, dropout=None
):
    g = np.asarray(group)
    eta = np.asarray(base)
    effect = np.asarray(coef)
    time = rmst.event_times(eta[g], arm * effect[g], params, shock)
    u, d = rmst.observe(time, censor, ENDS[-1])
    # Query both groups in a fixed order, regardless of the sample's mix.
    inputs = CurveInputs(g[:, None], arm, u, d, np.array([[0.0], [1.0]]))
    data = limit_context(inputs, cutoff)
    s, m = oracle_curves(eta, effect, params)
    meta = {
        "panel": panel,
        "seed": int(seed),
        "pattern": name,
        "cutoff": cutoff,
        "dropout": dropout,
        "n_high_reach": int(((g == 1) & (arm == 1) & (data.days >= cutoff)).sum()),
    }
    return Case(data, s, m, meta, (cutoff,))


def _risk_groups(index):
    seed = selection_episode_seeds(112)[88 + index]
    rng = np.random.default_rng([seed, 269])
    n = 800
    g = rng.integers(0, 2, n)
    a = rng.integers(0, 2, n)
    z = rng.exponential(size=n)
    c = rng.exponential(size=n)
    base = [0.0, np.log(750.0 / 140.0)]
    high = (g == 1) & (a == 1)
    for name, (pattern, early, late, coef) in EFFECTS.items():
        params = {
            "pattern": pattern,
            "early": early,
            "late": late,
            "shape": 1.0,
            "scale_days": 750.0,
            "drift": 1.0,
            "change_day": 120.0,
        }
        for drop in (None, 1200.0, 250.0, 52.0):
            censor = np.inf if drop is None else np.where(high, drop, 1200.0) * c
            yield _controlled(
                seed, g, a, z, censor, params, base, coef, "risk_groups", name, 365, drop
            )


def _timing(index):
    seed = selection_episode_seeds(112)[88 + index]
    rng = np.random.default_rng([seed, 9887])
    n = 800
    g = rng.integers(0, 2, n)
    a = rng.integers(0, 2, n)
    z = rng.exponential(size=n)
    fixed = {"drift": 1.0, "shape": 1.0}
    # Identical pre-730 inputs. No predictor can infer which late law applies
    # from these two years of observations alone.
    law = {
        **fixed,
        "pattern": "delayed",
        "early": 0.0,
        "late": 1.0,
        "scale_days": 1400.0,
        "change_day": 730.0,
    }
    for name, beta in (("late_benefit", -1.0), ("late_harm", 1.0)):
        for cutoff in (730, 1825):
            yield _controlled(
                seed, g, a, z, np.inf, law, [0.0, np.log(2.0)], [0.0, beta], "timing", name, cutoff
            )
    # The early harm exactly cancels later benefit in one-year RMST. Both
    # query groups have the same law and the group feature is irrelevant.
    law = {
        **fixed,
        "pattern": "crossing",
        "early": 0.56,
        "late": -0.96,
        "scale_days": 500.0,
        "change_day": 88.19245719547816,
    }
    for name, beta in (("equal_year_one", 1.0), ("no_effect", 0.0)):
        for cutoff in CUTOFFS:
            yield _controlled(
                seed, g, a, z, np.inf, law, [0.0, 0.0], [beta, beta], "timing", name, cutoff
            )


def cases(panel: str, index: int):
    if panel not in PANELS or not 0 <= index < PANELS[panel]:
        raise ValueError("Outside the unsealed curve evaluation")
    return {"library": library_cases, "risk_groups": _risk_groups, "timing": _timing}[panel](index)
