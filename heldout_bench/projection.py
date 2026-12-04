"""Identified ITE for secondary cells (spec section 4).

``true_ite_identified`` is ``E[ITE | what the record documents]``. It is
estimated by a gradient-boosted regression of the draw's risk-difference ITE on
the documented representation (``world.documented_view``) plus the draw's
outcome linear predictor (itself a function of documented variables), fitted
on simulated patients of the same context world and never on the rendered
patients. Primary and positivity cells use only documented variables, so their
identified ITE is the true ITE and no projection is fitted.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from heldout_bench.mechanisms import Draw, modifier_value
from heldout_bench.world import documented_view, sample_world

PROJECTED_CELLS = ("secondary_mnar", "secondary_latent")
SIMULATED_PATIENTS = 200_000


#: Deterministic functions of documented values (they add no information; they
#: only make the regression easier).
DOCUMENTED_DERIVED = ("crcl", "frailty_count", "platelet_band", "bilirubin_band", "ecog_band",
                      "log_ldh_ratio", "calvert_term")


def _features(draw: Draw, table: pd.DataFrame) -> pd.DataFrame:
    context = draw.context_spec
    view = documented_view(table, context)
    for name in DOCUMENTED_DERIVED:
        view[name] = table[name].to_numpy(dtype=float)
    eta = draw.intercept + sum((t.value(table, context) for t in draw.outcome_terms), np.zeros(len(table)))
    view["outcome_linear_predictor"] = eta
    if draw.mechanism == "mnar":
        g = modifier_value(table, context, draw.modifier)
        documented = table[f"doc_{draw.modifier['source']}"].to_numpy(dtype=bool)
        view["modifier_if_documented"] = np.where(documented, g, np.nan)
    elif draw.mechanism != "latent":
        view["modifier"] = modifier_value(table, context, draw.modifier)
    return view


def default_simulator(draw: Draw) -> Callable[[int, np.random.Generator], pd.DataFrame]:
    def simulate(n: int, rng: np.random.Generator) -> pd.DataFrame:
        return sample_world(draw.context_spec, n, rng, with_visits=False).table

    return simulate


def projected_ite(
    draw: Draw,
    table: pd.DataFrame,
    rng: np.random.Generator,
    *,
    n_simulated: int = SIMULATED_PATIENTS,
    simulate: Callable[[int, np.random.Generator], pd.DataFrame] | None = None,
) -> np.ndarray:
    """``E[ITE | documented]`` for the rows of ``table`` (always fits the projection)."""

    simulate = simulate or default_simulator(draw)
    simulated = simulate(n_simulated, rng)
    target = draw.evaluate(simulated)["true_ite"]
    model = HistGradientBoostingRegressor(
        max_iter=500,
        learning_rate=0.08,
        max_leaf_nodes=31,
        min_samples_leaf=100,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=int(rng.integers(2**31 - 1)),
    )
    model.fit(_features(draw, simulated), target)
    return model.predict(_features(draw, table))


def identified_ite(
    draw: Draw,
    table: pd.DataFrame,
    rng: np.random.Generator,
    **kwargs,
) -> np.ndarray:
    """The identified ITE of a draw: projected for MNAR and latent cells, else the truth."""

    if draw.cell in PROJECTED_CELLS:
        return projected_ite(draw, table, rng, **kwargs)
    return draw.evaluate(table)["true_ite"]
