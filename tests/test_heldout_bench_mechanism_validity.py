"""Validity of heldout_2026-12-09 mechanism draws: bounded effect modifiers and live roles.

Simulation checks over many draws per informative-presence and SES class:

* continuous modifier forms read count and ratio sources on the ``log``/``log1p``
  scale, winsorize them at the corpus 5th/95th percentiles, and map them onto
  ``[0, 1]``, so the top 1% of patients rarely carry a quarter of the true-ITE
  variance under a continuous modifier (and never half of it under any modifier),
  and the logit-scale effect stays bounded;
* forced treatment-only columns (the instrument roles of ``P1_burst`` and
  ``P2_dropout``, and the treatment-only cadence case of ``E1``/``E2``) stay out
  of the outcome equation.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from heldout_bench.contexts import CONTEXTS
from heldout_bench.mechanisms import (
    MAX_EFFECT_SCALE,
    MODIFIER_WINSOR_PERCENTILES,
    Draw,
    _scaled,
    apply_robust,
    build_draw,
    modifier_value,
)
from heldout_bench.streams import sample_longitudinal
from heldout_bench.world import sample_world

CONTEXT = CONTEXTS["hnscc"]
PRESENCE_CLASSES = (
    ("notes_only", "E1"),
    ("notes_only", "E2"),
    ("notes_only", "P3_cross"),
    ("longitudinal", "E1"),
    ("longitudinal", "E2"),
    ("longitudinal", "P1_burst"),
    ("longitudinal", "P2_dropout"),
    ("longitudinal", "P3_cross"),
    ("longitudinal_no_pros", "P1_burst"),
    ("pros_only", "P2_pro_only"),
)
DRAWS_PER_CLASS = 10
#: The ``TOP1_SHARE`` count covers continuous modifiers only (tau with more than two distinct
#: values). A two-valued tau is a binary subgroup (a threshold or a conjunction); a rare one
#: (5-12% prevalence) legitimately holds much of the ITE variance in few patients, so it is held
#: only to ``MAX_TOP1_SHARE``. A class may have one continuous draw above ``TOP1_SHARE``.
TOP1_SHARE = 0.25
MAX_DRAWS_ABOVE_TOP1_SHARE = 1
MAX_TOP1_SHARE = 0.50
#: |tau| <= MAX_EFFECT_SCALE * (ratio + max g) with g in [0, 1] and ratio <= 1.
MAX_ABS_TAU_LOGIT = 2 * MAX_EFFECT_SCALE + 1e-6


@pytest.fixture(scope="module")
def tables():
    notes = sample_world(CONTEXT, 900, np.random.default_rng(501)).table
    longitudinal = sample_longitudinal(CONTEXT, 900, np.random.default_rng(502)).table
    return {"notes_only": notes, "longitudinal": longitudinal,
            "longitudinal_no_pros": longitudinal, "pros_only": longitudinal}


def _top1_share(ite: np.ndarray) -> float:
    dev = (ite - ite.mean()) ** 2
    total = float(dev.sum())
    if total <= 0:
        return 0.0
    k = max(1, int(np.ceil(0.01 * len(ite))))
    return float(np.sort(dev)[::-1][:k].sum() / total)


def _draw(table, generator, mechanism, regime, seed):
    return build_draw(table, CONTEXT, dgp="d00", mechanism=mechanism, cell="primary", regime=regime,
                      generator=generator, rng=np.random.default_rng([seed, sum(map(ord, mechanism))]))


@pytest.mark.parametrize("generator,mechanism", PRESENCE_CLASSES)
def test_modifier_tails_do_not_dominate_the_ite(tables, generator, mechanism):
    table = tables[generator]
    above = []
    for k in range(DRAWS_PER_CLASS):
        regime = ("benefit", "harm", "crossover")[k % 3]
        draw = _draw(table, generator, mechanism, regime, seed=k)
        out = draw.evaluate(table)
        tau = draw.tau(table)
        share = _top1_share(out["true_ite"])
        label = (generator, mechanism, regime, k, draw.modifier.get("form"), draw.modifier.get("source"),
                 round(share, 3))
        assert np.all(np.isfinite(tau)), label
        assert float(np.max(np.abs(tau))) <= MAX_ABS_TAU_LOGIT, label
        assert share < MAX_TOP1_SHARE, label
        two_valued = np.unique(np.round(tau, 9)).size <= 2
        if share >= TOP1_SHARE and not two_valued:
            above.append(label)
        # JSON round trip reproduces the stored robust constants exactly.
        again = Draw.from_json(json.loads(json.dumps(draw.to_json())))
        assert np.array_equal(again.tau(table), tau), label
    assert len(above) <= MAX_DRAWS_ABOVE_TOP1_SHARE, above


def test_continuous_modifier_forms_stay_in_the_unit_interval(tables):
    table = tables["longitudinal"]
    seen = set()
    for mechanism in ("P1_burst", "P2_dropout", "P3_cross", "L1", "L2"):
        for k in range(12):
            draw = _draw(table, "longitudinal", mechanism, "harm", seed=100 + k)
            stack = [draw.modifier]
            while stack:
                spec = stack.pop()
                if spec["form"] == "interact":
                    stack.extend([spec["left"], spec["right"]])
                if spec["form"] in ("scaled", "quadratic", "saturating", "interact"):
                    seen.add(spec["form"])
                    g = modifier_value(table, CONTEXT, spec)
                    assert g.min() >= -1e-12 and g.max() <= 1.0 + 1e-12, (mechanism, spec["form"])
    assert {"scaled", "interact"} <= seen


def test_count_and_ratio_sources_are_log_transformed_and_winsorized(tables):
    table = tables["longitudinal"]
    for source, transform, fn in (("lab_burst_14d", "log1p", np.log1p),
                                  ("lab_cadence_ratio", "log", np.log),
                                  ("albumin", "identity", lambda v: v)):
        x = table[source].to_numpy(dtype=float)
        spec = _scaled(x, {"source": source}, "ascending")
        robust = spec["robust"]
        assert robust["transform"] == transform
        lo, hi = robust["clip"]
        tx = fn(x)
        assert lo == pytest.approx(np.percentile(tx, MODIFIER_WINSOR_PERCENTILES[0]))
        assert hi == pytest.approx(np.percentile(tx, MODIFIER_WINSOR_PERCENTILES[1]))
        assert np.allclose(apply_robust(x, robust), np.clip(tx, lo, hi))
        g = modifier_value(table, CONTEXT, spec)
        assert np.allclose(g, (np.clip(tx, lo, hi) - lo) / (hi - lo))
        assert g.min() == 0.0 and g.max() == 1.0
    # A spec without stored robust constants (written before winsorizing) evaluates as before.
    x = table["lab_burst_14d"].to_numpy(dtype=float)
    legacy = {"source": "lab_burst_14d", "form": "scaled", "direction": "ascending", "lo": 1.0, "hi": 5.0}
    assert np.array_equal(modifier_value(table, CONTEXT, legacy), (x - 1.0) / 4.0)


@pytest.mark.parametrize("generator,mechanism,columns", [
    ("notes_only", "E1", {"note_count_180", "note_burst_14d"}),
    ("notes_only", "E2", {"note_count_180", "note_burst_14d"}),
    ("longitudinal", "P1_burst", {"lab_burst_14d", "lab_cadence_ratio"}),
    ("longitudinal", "P2_dropout", {"pro_dropoff_60d", "pro_completion_rate", "has_pro_stream"}),
])
def test_treatment_only_roles_stay_out_of_the_outcome(tables, generator, mechanism, columns):
    # These columns are never ordinary candidates, so they enter a draw only as forced columns.
    table = tables[generator]
    treatment_only = both = 0
    for seed in range(40):
        draw = _draw(table, generator, mechanism, ("benefit", "null")[seed % 2], seed=400 + seed)
        t_names = {t.name for t in draw.treatment_terms}
        y_names = {t.name for t in draw.outcome_terms}
        assert t_names & y_names, "every draw keeps at least one confounder"
        if (t_names & columns) - y_names:
            treatment_only += 1
        if t_names & y_names & columns:
            both += 1
    assert treatment_only > 0, f"{mechanism}: the treatment-only (instrument) role never occurs"
    assert both > 0, f"{mechanism}: the confounder role never occurs"
