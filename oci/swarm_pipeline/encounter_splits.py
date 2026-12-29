"""Diagnostics and strictly local encounter transforms for nested V3.5 fits.

The descriptive support view is label-free and uses all *context* patients.
Prediction views are rebuilt on the relevant training complement. Neither
the support map nor the queries reach the nested builder.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .encounter_features import (
    EncounterFeatureMap,
    EncounterMode,
    fit_encounter_features,
)
from .schema import PatientHistory

Histories = tuple[PatientHistory, ...]
_FEED_STATES = ("missing", "empty", "populated")


def _feed_state(history: PatientHistory | None) -> str:
    if history is None or history.encounters is None:
        return "missing"
    if history.encounters == ():
        return "empty"
    return "populated"


def _counts(histories: Sequence[PatientHistory] | None, n: int) -> dict[str, int]:
    hs = histories or ()
    empty = sum(h.encounters == () for h in hs)
    populated = sum(bool(h.encounters) for h in hs)
    return {
        "missing": n - empty - populated,
        "empty": empty,
        "populated": populated,
        "visits": sum(len(h.encounters or ()) for h in hs),
    }


def _widths(model: EncounterFeatureMap | None) -> dict[str, int]:
    groups = model.groups if model else ()
    return {tag: groups.count(tag) for tag in ("presence", "bag", "sequence")}


def _extract(histories: Histories | None) -> Histories:
    # Only carry the encounter tuples into a fold worker.
    return tuple(PatientHistory(encounters=h.encounters) for h in histories or ())


def _take(histories: Histories, indices: np.ndarray) -> Histories:
    return tuple(histories[i] for i in indices)


def _fit(
    train: Histories,
    mode: EncounterMode,
    *,
    rich: bool = False,
    max_terms: int | None = None,
) -> EncounterFeatureMap:
    if not rich and max_terms is None:
        return fit_encounter_features(train, mode=mode)
    return fit_encounter_features(train, mode=mode, rich=rich, max_terms=max_terms)


@dataclass(frozen=True)
class View:
    names: tuple[str, ...]
    values: np.ndarray

    @classmethod
    def transform(cls, model: EncounterFeatureMap, histories: Histories) -> View:
        return cls(model.names, model.transform(histories))


class NestedEncounters:
    """Memoize a map only for an identical, ordered training index vector."""

    def __init__(
        self,
        histories: Histories,
        mode: EncounterMode,
        *,
        rich: bool = False,
        max_terms: int | None = None,
    ) -> None:
        self.histories = histories
        self.mode = mode
        self.rich = rich
        self.max_terms = max_terms
        self._cache: dict[tuple[int, ...], tuple[EncounterFeatureMap, View]] = {}
        self._evaluation: dict[tuple[tuple[int, ...], tuple[int, ...]], View] = {}

    @property
    def fitted_maps(self) -> int:
        """Number of distinct ordered training subsets actually represented."""
        return len(self._cache)

    @property
    def widths(self) -> tuple[dict[str, int], ...]:
        """Ordered by first use. Smaller folds may admit different terms."""
        return tuple(_widths(model) for model, _ in self._cache.values())

    def pair(self, rows: np.ndarray, hold: np.ndarray) -> tuple[View, View]:
        key, ev = tuple(map(int, rows)), tuple(map(int, hold))
        if (key, ev) not in self._evaluation:
            if len(set(key)) != len(key) or set(key).intersection(ev):
                raise ValueError("Overlapping or repeated encounter training rows")
            if min((*key, *ev), default=0) < 0 or max((*key, *ev), default=-1) >= len(
                self.histories
            ):
                raise ValueError("Encounter subset outside outer training fold")
            if key not in self._cache:
                train = _take(self.histories, rows)
                model = _fit(
                    train,
                    self.mode,
                    rich=self.rich,
                    max_terms=self.max_terms,
                )
                self._cache[key] = model, View.transform(model, train)
            model = self._cache[key][0]
            self._evaluation[key, ev] = View.transform(
                model, _take(self.histories, hold)
            )
        return self._cache[key][1], self._evaluation[key, ev]


class EncounterSplits:
    """Single-call state. Never retained on a reusable estimator object."""

    def __init__(
        self,
        mode: EncounterMode,
        context: Histories | None,
        query: Histories | None,
        n: int,
        n_q: int,
        *,
        rich: bool = False,
        max_terms: int | None = None,
    ) -> None:
        if not isinstance(rich, bool):
            raise ValueError(f"rich must be a bool, got {rich!r}")
        if max_terms is not None and (
            isinstance(max_terms, bool)
            or not isinstance(max_terms, int)
            or max_terms < 1
        ):
            raise ValueError(
                f"max_terms must be a positive int or None, got {max_terms!r}"
            )
        self.mode = mode
        self.rich = rich
        self.max_terms = max_terms
        self.ctx = _extract(context) if mode != "off" else ()
        self.query = _extract(query) if mode != "off" else ()
        qs = query or ()
        self._query_states: tuple[str, ...] = tuple(
            _feed_state(qs[i] if i < len(qs) else None) for i in range(n_q)
        )
        self.available = any(h.encounters is not None for h in self.ctx)
        self.support: tuple[np.ndarray, np.ndarray] | None = None
        self.diagnostics: tuple[View, View] | None = None
        self.diagnostic_model: EncounterFeatureMap | None = None
        self.outer_models: dict[int, EncounterFeatureMap | None] = {}
        self.trace: dict[str, Any] = {
            "mode": mode,
            "context": _counts(context, n),
            "query": _counts(query, n_q),
            "diagnostic_widths": _widths(None),
            "folds": [],
        }

    def unseen_query_feed_states(self) -> dict[str, int]:
        """Query capture states present in query that had zero count in context."""
        ctx_counts = self.trace["context"]
        q_counts = self.trace["query"]
        return {
            state: int(q_counts[state])
            for state in _FEED_STATES
            if ctx_counts[state] == 0 and q_counts[state] > 0
        }

    def unseen_query_feed_mask(self) -> np.ndarray:
        """Boolean mask of shape (n_q,) flagging queries with unseen capture state."""
        ctx_counts = self.trace["context"]
        unseen = frozenset(state for state in _FEED_STATES if ctx_counts[state] == 0)
        return np.array([state in unseen for state in self._query_states], dtype=bool)

    def prepare_diagnostics(self) -> None:
        if not self.available:
            return
        model = _fit(
            self.ctx,
            self.mode,
            rich=self.rich,
            max_terms=self.max_terms,
        )
        self.diagnostic_model = model
        self.trace["diagnostic_widths"] = _widths(model)
        if model.names:
            # Preserve unknowns for exact categorical support. Prediction
            # uses training means, scaling and clipping instead.
            self.support = (
                model.support_values(self.ctx),
                model.support_values(self.query),
            )
            self.diagnostics = (
                View.transform(model, self.ctx),
                View.transform(model, self.query),
            )

    def outer(
        self, k: int, tr: np.ndarray, va: np.ndarray
    ) -> tuple[tuple[View, View, View] | None, NestedEncounters | None]:
        model = None
        local = None
        views = None
        if self.available:
            train = _take(self.ctx, tr)
            if any(h.encounters is not None for h in train):
                model = _fit(
                    train,
                    self.mode,
                    rich=self.rich,
                    max_terms=self.max_terms,
                )
                local = NestedEncounters(
                    train,
                    self.mode,
                    rich=self.rich,
                    max_terms=self.max_terms,
                )
                views = (
                    View.transform(model, train),
                    View.transform(model, _take(self.ctx, va)),
                    View.transform(model, self.query),
                )
        if self.mode != "off":
            counts = _counts(_take(self.ctx, tr) if self.ctx else (), len(tr))
            reason = None
            if model is None:
                reason = "no_training_feed"
            elif not model.names:
                reason = "no_variable_outer_features"
            self.trace["folds"].append(
                {
                    "fold": k,
                    "training": counts,
                    "widths": _widths(model),
                    "inactive_reason": reason,
                }
            )
        self.outer_models[int(k)] = model
        return views, local

    def report(self) -> dict[str, Any]:
        folds = self.trace["folds"]
        reason = None
        if self.mode == "off":
            reason = "disabled"
        elif not folds:
            reason = "withheld_before_fitting"
        elif not self.available:
            reason = "no_training_feed"
        elif not any(sum(f["widths"].values()) for f in folds):
            reason = "no_variable_outer_features"
        return {**self.trace, "inactive_reason": reason}
