"""Bounded, label-free encounter features for one training split.

The caller slices the training histories *before* fitting. Dates are service
dates of records known at baseline, as required by the schema. No learned
quantities are shared between splits or derived from a transform batch.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from heapq import nsmallest
from typing import Literal

import numpy as np

from .schema import PatientEncounter, PatientHistory

EncounterMode = Literal["off", "presence", "bag", "sequence"]
ENCOUNTER_MODES = frozenset(("off", "presence", "bag", "sequence"))

_PRESENCE = (
    "observed",
    "populated",
    "visits",
    "days",
    "age",
    "span",
    "last_gap",
    "within_30d",
    "setting_missing",
    "icd_missing",
    "cpt_missing",
    "icd_empty",
    "cpt_empty",
    "last_setting_missing",
    "last_icd_missing",
    "last_cpt_missing",
    "last_icd_empty",
    "last_cpt_empty",
    "both_systems_missing",
    "position_setting_missing",
    "position_icd_missing",
    "position_cpt_missing",
    "position_icd_empty",
    "position_cpt_empty",
)
_BURDEN = ("settings", "diagnoses", "procedures", "visit_diagnoses", "visit_procedures")
_SOURCES = ("setting", "icd", "cpt", "icd3")
_MAX_TERMS = 20
_GROUP_VARIANCE = {"presence": 6.0, "bag": 8.0, "sequence": 8.0}
_OVERLAP = ("adjacent_setting", "adjacent_icd", "adjacent_cpt")
_Day = tuple[float, list[PatientEncounter], int]
_Term = tuple[int, str]


def _channels(visit: PatientEncounter) -> tuple[set[str], ...]:
    """Deduplicate within visit and system only. Keep leading zeros."""
    diagnoses = {s.upper().replace(".", "") for s in visit.icd10cm or ()}
    return (
        {visit.setting} if visit.setting is not None else set(),
        diagnoses,
        {s.upper().replace(".", "") for s in visit.cpt or ()},
        {s[:3] for s in diagnoses if len(s) >= 3},
    )


def _vocabulary(train: Sequence[PatientHistory]) -> tuple[_Term, ...]:
    """Select supported terms using patient counts, independent of visit dates."""
    support: list[Counter[str]] = [Counter() for _ in _SOURCES]
    populated = 0
    for history in train:
        if not history.encounters:
            continue
        populated += 1
        seen: list[set[str]] = [set() for _ in _SOURCES]
        for visit in history.encounters:
            for source, values in enumerate(_channels(visit)):
                seen[source].update(values)
        for counts, values in zip(support, seen, strict=True):
            counts.update(values)

    # Use categories only when at least two distinct diagnoses were observed.
    variants = Counter(code[:3] for code in support[1] if len(code) >= 3)
    minimum = max(1, math.ceil(0.02 * populated))
    budget = min(_MAX_TERMS, max(8, math.ceil(math.sqrt(populated))))
    chosen: list[tuple[int, int, str]] = []
    reserve: list[tuple[int, int, str]] = []
    for source, counts in enumerate(support):
        candidates = [
            (-count, source, value)
            for value, count in counts.items()
            if count >= minimum and (source != 3 or variants[value] >= 2)
        ]
        top = nsmallest(budget, candidates)
        # Reserve capacity for both code systems. Within each, let at most
        # two slots cover distinct prevalence levels beyond the common head.
        quota = budget * (1, 2, 2, 1)[source] // 6
        spread = 2 if source in (1, 2) and quota >= 4 and len(candidates) > quota else 0
        selected = top[: quota - spread]
        for _ in range(spread):
            # Fill equal-frequency ties deterministically, independent of row order.
            nxt = min(
                (term for term in candidates if term not in selected),
                key=lambda term: (
                    -min(abs(term[0] - s[0]) for s in selected),
                    term,
                ),
            )
            selected.append(nxt)
        chosen.extend(selected)
        reserve.extend(t for t in top if t not in selected)
    chosen.extend(nsmallest(budget - len(chosen), reserve))
    return tuple((source, value) for _, source, value in sorted(chosen))


def _group_days(visits: tuple[PatientEncounter, ...]) -> list[_Day]:
    """Visit midranks as centered integers, with no order within a day."""
    grouped: dict[float, list[PatientEncounter]] = defaultdict(list)
    for visit in visits:
        grouped[visit.day].append(visit)
    earlier = 0
    days = []
    for day, tied in sorted(grouped.items()):
        # Twice the usual midrank minus (n+1).
        days.append((day, tied, 2 * earlier + len(tied) - len(visits)))
        earlier += len(tied)
    return days


def _presence(days: list[_Day], n: int) -> tuple[list[float], tuple[bool, ...]]:
    """Capture completeness and visit timing without using content identities."""
    last, last_visits, _ = days[-1]
    prior = days[-2][0] if len(days) > 1 else last
    totals = [0] * 5
    latest = [0] * 5
    positions = [0] * 5
    neither_system = 0
    for day, tied, rank in days:
        for visit in tied:
            status = (
                visit.setting is None,
                visit.icd10cm is None,
                visit.cpt is None,
                visit.icd10cm == (),
                visit.cpt == (),
            )
            neither_system += status[1] and status[2]
            for j, flag in enumerate(status):
                if flag:
                    totals[j] += 1
                    latest[j] += day == last
                    positions[j] += rank
    row = [
        1.0,
        1.0,
        math.log1p(n),
        math.log1p(len(days)),
        math.log1p(-last),
        math.log1p(last - days[0][0]),
        math.log1p(last - prior),
        sum(len(tied) for d, tied, _ in days if d >= -30.0) / n,
        *(count / n for count in totals),
        *(count / len(last_visits) for count in latest),
        neither_system / n,
        *(
            total / max(1, count * (n - 1))
            for total, count in zip(positions, totals, strict=True)
        ),
    ]
    return row, tuple(count < n for count in totals[:3])


def _raw(
    histories: Sequence[PatientHistory], mode: EncounterMode, terms: tuple[_Term, ...]
) -> np.ndarray:
    """Build a bounded dense view. Undefined cells receive neutral fold means later."""
    content = mode in ("bag", "sequence")
    timed = mode == "sequence"
    p = len(_PRESENCE)
    k = len(terms)
    first = p + len(_BURDEN) if content else p
    end = first + k
    raw = np.full(
        (len(histories), end + (2 * k + len(_OVERLAP) if timed else 0)), np.nan
    )
    indices = {term: j for j, term in enumerate(terms)}
    for i, history in enumerate(histories):
        visits = history.encounters
        if visits is None:
            raw[i, 0] = 0.0
            continue
        if not visits:
            raw[i, :4] = (1.0, 0.0, 0.0, 0.0)
            raw[i, p:end] = 0.0
            continue
        days = _group_days(visits)
        n = len(visits)
        presence, observed = _presence(days, n)
        raw[i, :p] = presence
        if not content:
            continue

        distinct: list[set[str]] = [set(), set(), set()]
        totals = [0, 0, 0]
        counts = [0] * k
        order = [0] * k
        last = [-math.inf] * k
        previous: list[set[str]] | None = None
        similarity = [0.0] * 3
        pairs = [0] * 3
        for day, tied, rank in days:
            current: list[set[str]] = [set(), set(), set()]
            for visit in tied:
                for source, values in enumerate(_channels(visit)):
                    if source < 3:
                        current[source].update(values)
                        totals[source] += len(values)
                    for value in values:
                        j = indices.get((source, value))
                        if j is None:
                            continue
                        counts[j] += 1
                        if timed:
                            order[j] += rank
                            last[j] = day

            for source, now in enumerate(current):
                distinct[source].update(now)
                if timed and previous is not None and now and previous[source]:
                    before = previous[source]
                    similarity[source] += len(before & now) / len(before | now)
                    pairs[source] += 1
            previous = current
        if timed:
            for source, denom in enumerate(pairs):
                if denom:
                    raw[i, end + 2 * k + source] = similarity[source] / denom
        for source, known in enumerate(observed):
            if known:
                raw[i, p + source] = math.log1p(len(distinct[source]))
                if source:
                    raw[i, p + source + 2] = math.log1p(totals[source])
        for j, (source, _) in enumerate(terms):
            if observed[1 if source == 3 else source]:
                raw[i, first + j] = math.log1p(counts[j])
            if timed and counts[j]:
                raw[i, end + j] = order[j] / (max(1, n - 1) * counts[j])
                raw[i, end + k + j] = math.log1p(-last[j])
    return raw


def _layout(mode: EncounterMode, terms: tuple[_Term, ...]) -> list[tuple[str, str]]:
    columns = [("presence", name) for name in _PRESENCE]
    if mode in ("bag", "sequence"):
        labels = [f"{_SOURCES[source]}_{j:02d}" for j, (source, _) in enumerate(terms)]
        columns.extend(("bag", name) for name in (*_BURDEN, *labels))
        if mode == "sequence":
            for kind in ("order", "age"):
                columns.extend(("sequence", f"{kind}_{label}") for label in labels)
            columns.extend(("sequence", name) for name in _OVERLAP)
    return columns


@dataclass(frozen=True, slots=True)
class EncounterFeatureMap:
    """Immutable split-specific map. Names identify slots without exposing codes."""

    names: tuple[str, ...]
    groups: tuple[str, ...]
    _mode: EncounterMode
    _terms: tuple[_Term, ...] = field(repr=False)
    _keep: tuple[int, ...] = field(repr=False)
    _means: tuple[float, ...] = field(repr=False)
    _scales: tuple[float, ...] = field(repr=False)

    def support_values(self, histories: Sequence[PatientHistory]) -> np.ndarray:
        """Unscaled columns for empirical support checks, with undefined cells as NaN."""
        if not self.names:
            return np.zeros((len(histories), 0), dtype=np.float64)
        return np.ascontiguousarray(
            _raw(histories, self._mode, self._terms)[:, self._keep]
        )

    def transform(self, histories: Sequence[PatientHistory]) -> np.ndarray:
        """Use neutral training means for undefined cells in the prediction view."""
        values = self.support_values(histories)
        if not self.names:
            return values
        values -= self._means
        values /= self._scales
        values[np.isnan(values)] = 0.0
        return np.ascontiguousarray(np.clip(values, -6.0, 6.0))


def fit_encounter_features(
    train: Sequence[PatientHistory], *, mode: EncounterMode
) -> EncounterFeatureMap:
    """Fit a cumulative representation using only the supplied training rows."""
    if not isinstance(mode, str) or mode not in ENCOUNTER_MODES:
        raise ValueError(f"Unknown encounter mode {mode!r}")
    if mode == "off" or not any(h.encounters is not None for h in train):
        return EncounterFeatureMap((), (), mode, (), (), (), ())

    terms = _vocabulary(train) if mode in ("bag", "sequence") else ()
    columns = _layout(mode, terms)
    raw = _raw(train, mode, terms)
    n_defined = np.maximum(1, np.isfinite(raw).sum(axis=0))
    means = np.nansum(raw, axis=0) / n_defined
    sd = np.sqrt(np.nansum((raw - means) ** 2, axis=0) / n_defined)
    keep = tuple(int(j) for j in np.flatnonzero(sd > 1e-10))
    # Cap the total training variance separately in each cumulative group so
    # dozens of uninformative columns do not dominate distance-based fits.
    scales = np.maximum(0.2, sd)
    for group, cap in _GROUP_VARIANCE.items():
        idx = [j for j in keep if columns[j][0] == group]
        variance = math.fsum(
            (sd[j] / scales[j]) ** 2 * n_defined[j] / len(train) for j in idx
        )
        scales[idx] *= math.sqrt(max(1.0, variance / cap))
    return EncounterFeatureMap(
        tuple(f"encounter__{columns[j][0]}__{columns[j][1]}" for j in keep),
        tuple(columns[j][0] for j in keep),
        mode,
        terms,
        keep,
        tuple(float(means[j]) for j in keep),
        tuple(float(scales[j]) for j in keep),
    )
