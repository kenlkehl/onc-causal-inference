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
_RICH_PRESENCE = ("mean_lag", "max_lag", "frac_lag_gt_7d", "any_lag_gt_0")
_BURDEN = ("settings", "diagnoses", "procedures", "visit_diagnoses", "visit_procedures")
_SOURCES = ("setting", "icd", "cpt", "icd3")
_MAX_TERMS = 20
_RICH_MAX_TERMS = 64
_RICH_MAX_PAIRS = 16
_RICH_MAX_ORDER_TERMS = 10
_RICH_MAX_RATE_TERMS = 16
_RICH_MAX_OBS_MULT = 4.0
_RICH_RATE_EB_M0 = 2.0
_RECENCY_WINDOWS = (
    ("w30", 30.0),
    ("w90", 90.0),
    ("w365", 365.0),
)
_GROUP_VARIANCE = {"presence": 6.0, "bag": 8.0, "sequence": 8.0}
_OVERLAP = ("adjacent_setting", "adjacent_icd", "adjacent_cpt")
_RICH_OVERLAP = ("observed_adjacent_icd", "observed_adjacent_cpt")
_Day = tuple[float, list[PatientEncounter], int]
_Term = tuple[int, str]
_Pair = tuple[str, str]
_OrderPair = tuple[int, int]


def _channels(visit: PatientEncounter) -> tuple[set[str], ...]:
    """Deduplicate within visit and system only. Keep leading zeros."""
    diagnoses = {s.upper().replace(".", "") for s in visit.icd10cm or ()}
    return (
        {visit.setting} if visit.setting is not None else set(),
        diagnoses,
        {s.upper().replace(".", "") for s in visit.cpt or ()},
        {s[:3] for s in diagnoses if len(s) >= 3},
    )


def _rich_min_support(populated: int) -> int:
    return max(2, math.ceil(0.01 * populated)) if populated >= 20 else 1


def _vocabulary(
    train: Sequence[PatientHistory],
    *,
    rich: bool = False,
    max_terms: int | None = None,
) -> tuple[_Term, ...]:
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
    if rich:
        cap = _RICH_MAX_TERMS if max_terms is None else max_terms
        minimum = _rich_min_support(populated)
        budget = cap
        weights = (1, 6, 5, 2)
        denom = 16
    else:
        cap = _MAX_TERMS if max_terms is None else max_terms
        minimum = max(1, math.ceil(0.02 * populated))
        budget = (
            min(cap, max(8, math.ceil(math.sqrt(populated))))
            if max_terms is None
            else cap
        )
        weights = (1, 2, 2, 1)
        denom = 6

    chosen: list[tuple[int, int, str]] = []
    reserve: list[tuple[int, int, str]] = []
    for source, counts in enumerate(support):
        candidates = [
            (-count, source, value)
            for value, count in counts.items()
            if count >= minimum and (source != 3 or variants[value] >= 2)
        ]
        top = nsmallest(budget, candidates)
        # Reserve capacity across code systems and spread slots across prevalence
        # levels so lower-prevalence codes are not crowded out by common ones.
        quota = budget * weights[source] // denom
        if rich:
            if source in (1, 2) and quota >= 4 and len(candidates) > quota:
                spread = min(6, max(2, quota // 4))
            elif source == 3 and quota >= 4 and len(candidates) > quota:
                spread = min(2, quota // 4)
            else:
                spread = 0
        else:
            spread = (
                2 if source in (1, 2) and quota >= 4 and len(candidates) > quota else 0
            )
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


def _pair_vocabulary(
    train: Sequence[PatientHistory],
    terms: tuple[_Term, ...],
    *,
    max_pairs: int = _RICH_MAX_PAIRS,
) -> tuple[_Pair, ...]:
    """Select bounded within-visit (icd, cpt) pairs using patient prevalence."""
    icd_terms = {code for source, code in terms if source == 1}
    cpt_terms = {code for source, code in terms if source == 2}
    if not icd_terms or not cpt_terms or max_pairs < 1:
        return ()

    support: Counter[_Pair] = Counter()
    populated = 0
    for history in train:
        if not history.encounters:
            continue
        populated += 1
        seen: set[_Pair] = set()
        for visit in history.encounters:
            if visit.icd10cm is None or visit.cpt is None:
                continue
            _, diagnoses, procedures, _ = _channels(visit)
            dxs = diagnoses & icd_terms
            if not dxs:
                continue
            procs = procedures & cpt_terms
            if not procs:
                continue
            for dx in dxs:
                for proc in procs:
                    seen.add((dx, proc))
        support.update(seen)

    minimum = _rich_min_support(populated)
    candidates = [
        (-count, dx, proc)
        for (dx, proc), count in support.items()
        if count >= minimum
    ]
    if len(candidates) <= max_pairs:
        selected = candidates
    else:
        top = nsmallest(max_pairs, candidates)
        spread = min(4, max_pairs // 4) if max_pairs >= 4 else 0
        selected = top[: max_pairs - spread]
        for _ in range(spread):
            nxt = min(
                (pair for pair in candidates if pair not in selected),
                key=lambda pair: (
                    -min(abs(pair[0] - s[0]) for s in selected),
                    pair,
                ),
            )
            selected.append(nxt)
    return tuple((dx, proc) for _, dx, proc in sorted(selected))


def _order_pairs(
    terms: tuple[_Term, ...], *, max_terms: int = _RICH_MAX_ORDER_TERMS
) -> tuple[_OrderPair, ...]:
    """Canonical index pairs among top frequent diagnosis and procedure terms."""
    icd_idx = [j for j, (source, _) in enumerate(terms) if source == 1]
    cpt_idx = [j for j, (source, _) in enumerate(terms) if source == 2]
    half = max_terms // 2
    picked = set(icd_idx[:half]) | set(cpt_idx[:half])
    for j, (source, _) in enumerate(terms):
        if len(picked) >= max_terms:
            break
        if source in (1, 2):
            picked.add(j)
    chosen = sorted(picked)
    return tuple(
        (chosen[a], chosen[b])
        for a in range(len(chosen))
        for b in range(a + 1, len(chosen))
    )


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


def _presence(
    days: list[_Day], n: int, *, rich: bool = False
) -> tuple[list[float], tuple[int, int, int], int]:
    """Capture completeness and visit timing without using content identities."""
    last, last_visits, _ = days[-1]
    prior = days[-2][0] if len(days) > 1 else last
    totals = [0] * 5
    latest = [0] * 5
    positions = [0] * 5
    neither_system = 0
    both_observed = 0
    lags: list[float] = []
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
            both_observed += (not status[1]) and (not status[2])
            for j, flag in enumerate(status):
                if flag:
                    totals[j] += 1
                    latest[j] += day == last
                    positions[j] += rank
            if rich:
                lag = (
                    0.0
                    if visit.available_day is None
                    else max(0.0, visit.available_day - visit.day)
                )
                lags.append(lag)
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
    if rich:
        lags.sort()
        row.extend(
            (
                math.log1p(math.fsum(lag / n for lag in lags)),
                math.log1p(lags[-1]),
                sum(lag > 7.0 for lag in lags) / n,
                1.0 if lags[-1] > 0.0 else 0.0,
            )
        )
    obs_visits = (n - totals[0], n - totals[1], n - totals[2])
    return row, obs_visits, both_observed


def _fit_rate_priors(
    histories: Sequence[PatientHistory],
    terms: tuple[_Term, ...],
) -> tuple[float, ...]:
    """Training-split observed-visit prevalence priors for EB-shrunk rich rates."""
    n_rates = min(len(terms), _RICH_MAX_RATE_TERMS)
    if n_rates == 0:
        return ()
    indices = {terms[j]: j for j in range(n_rates)}
    tot_counts = [0] * n_rates
    tot_obs = [0, 0, 0]
    for history in histories:
        if not history.encounters:
            continue
        for visit in history.encounters:
            if visit.setting is not None:
                tot_obs[0] += 1
            if visit.icd10cm is not None:
                tot_obs[1] += 1
            if visit.cpt is not None:
                tot_obs[2] += 1
            for source, values in enumerate(_channels(visit)):
                for value in values:
                    j = indices.get((source, value))
                    if j is not None:
                        tot_counts[j] += 1
    priors: list[float] = []
    for j in range(n_rates):
        source = terms[j][0]
        sys_idx = 1 if source == 3 else source
        obs = tot_obs[sys_idx]
        p_bar = (tot_counts[j] / obs) if obs > 0 else 0.0
        priors.append(min(1.0, max(0.0, float(p_bar))))
    return tuple(priors)


def _raw(
    histories: Sequence[PatientHistory],
    mode: EncounterMode,
    terms: tuple[_Term, ...],
    *,
    rich: bool = False,
    pairs: tuple[_Pair, ...] = (),
    rate_priors: tuple[float, ...] = (),
) -> np.ndarray:
    """Build a bounded dense view. Undefined cells receive neutral fold means later."""
    content = mode in ("bag", "sequence")
    timed = mode == "sequence"
    p = len(_PRESENCE) + (len(_RICH_PRESENCE) if rich else 0)
    k = len(terms)
    r = len(pairs) if (content and rich) else 0
    n_rates = min(k, _RICH_MAX_RATE_TERMS) if (content and rich) else 0
    first = p + len(_BURDEN) if content else p
    terms_end = first + k
    pairs_end = terms_end + r
    end = pairs_end + n_rates
    order_pairs = _order_pairs(terms) if (timed and rich) else ()
    q = len(order_pairs)

    seq_order = end
    seq_age = seq_order + k
    seq_overlap = seq_age + k
    total_cols = seq_overlap + len(_OVERLAP) if timed else end
    seq_win = total_cols
    seq_age2 = seq_win + len(_RECENCY_WINDOWS) * k
    seq_age3 = seq_age2 + k
    seq_pair_age = seq_age3 + k
    seq_after = seq_pair_age + r
    seq_rich_overlap = seq_after + q
    if timed and rich:
        total_cols = seq_rich_overlap + len(_RICH_OVERLAP)

    raw = np.full((len(histories), total_cols), np.nan)
    indices = {term: j for j, term in enumerate(terms)}
    pair_indices = {pair: m for m, pair in enumerate(pairs)} if r else {}
    pair_dx_set = {dx for dx, _ in pairs} if r else set()
    pair_proc_set = {proc for _, proc in pairs} if r else set()
    n_win_kinds = len(_RECENCY_WINDOWS)

    for i, history in enumerate(histories):
        visits = history.encounters
        if visits is None:
            raw[i, 0] = 0.0
            continue
        if not visits:
            raw[i, :4] = (1.0, 0.0, 0.0, 0.0)
            raw[i, p:end] = 0.0
            if timed and rich and k:
                raw[i, seq_win:seq_age2] = 0.0
            continue
        days = _group_days(visits)
        n = len(visits)
        presence, obs_visits, both_observed = _presence(days, n, rich=rich)
        raw[i, :p] = presence
        if not content:
            continue

        distinct: list[set[str]] = [set(), set(), set()]
        totals = [0, 0, 0]
        counts = [0] * k
        order = [0] * k
        last = [-math.inf] * k
        second_last = [-math.inf] * k
        third_last = [-math.inf] * k
        win_counts = [[0] * k for _ in range(n_win_kinds)] if (timed and rich) else []
        n_win = [0] * n_win_kinds if (timed and rich) else []
        obs_win = [[0, 0, 0] for _ in range(n_win_kinds)] if (timed and rich) else []
        pair_counts = [0] * r
        pair_last = [-math.inf] * r
        previous: list[set[str]] | None = None
        similarity = [0.0] * 3
        overlap_pairs = [0] * 3
        last_observed: list[set[str] | None] = [None, None, None]
        obs_similarity = [0.0, 0.0, 0.0]
        obs_overlap_pairs = [0, 0, 0]

        for day, tied, rank in days:
            current: list[set[str]] = [set(), set(), set()]
            day_obs = [False, False, False]
            active_wins = (
                [w for w, (_, horizon) in enumerate(_RECENCY_WINDOWS) if day >= -horizon]
                if (timed and rich)
                else ()
            )
            for visit in tied:
                if timed and rich:
                    v_obs = (
                        visit.setting is not None,
                        visit.icd10cm is not None,
                        visit.cpt is not None,
                    )
                    for src_idx, is_obs in enumerate(v_obs):
                        if is_obs:
                            day_obs[src_idx] = True
                    for w in active_wins:
                        n_win[w] += 1
                        for src_idx, is_obs in enumerate(v_obs):
                            if is_obs:
                                obs_win[w][src_idx] += 1

                channels = _channels(visit)
                for source, values in enumerate(channels):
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
                            if rich:
                                third_last[j] = second_last[j]
                                second_last[j] = last[j]
                                for w in active_wins:
                                    win_counts[w][j] += 1
                            last[j] = day

                if r and visit.icd10cm is not None and visit.cpt is not None:
                    dxs = channels[1] & pair_dx_set
                    if dxs:
                        procs = channels[2] & pair_proc_set
                        if procs:
                            for dx in dxs:
                                for proc in procs:
                                    m = pair_indices.get((dx, proc))
                                    if m is not None:
                                        pair_counts[m] += 1
                                        if timed:
                                            pair_last[m] = day

            for source, now in enumerate(current):
                distinct[source].update(now)
                if timed and previous is not None and now and previous[source]:
                    before = previous[source]
                    similarity[source] += len(before & now) / len(before | now)
                    overlap_pairs[source] += 1
                if timed and rich and source in (1, 2) and day_obs[source]:
                    prev_obs = last_observed[source]
                    if prev_obs and now:
                        obs_similarity[source] += len(prev_obs & now) / len(
                            prev_obs | now
                        )
                        obs_overlap_pairs[source] += 1
                    last_observed[source] = now
            previous = current

        if timed:
            for source, denom in enumerate(overlap_pairs):
                if denom:
                    raw[i, seq_overlap + source] = similarity[source] / denom
            if rich:
                for offset, source in enumerate((1, 2)):
                    denom = obs_overlap_pairs[source]
                    if denom:
                        raw[i, seq_rich_overlap + offset] = (
                            obs_similarity[source] / denom
                        )

        for source, obs in enumerate(obs_visits):
            if obs:
                raw[i, p + source] = math.log1p(len(distinct[source]))
                if source:
                    mult_s = min(n / obs, _RICH_MAX_OBS_MULT) if rich else (n / obs)
                    raw[i, p + source + 2] = math.log1p(totals[source] * mult_s)

        for j, (source, _) in enumerate(terms):
            sys_idx = 1 if source == 3 else source
            obs = obs_visits[sys_idx]
            if obs:
                mult_j = min(n / obs, _RICH_MAX_OBS_MULT) if rich else (n / obs)
                raw[i, first + j] = math.log1p(counts[j] * mult_j)
                if rich and j < n_rates:
                    p_prior = rate_priors[j] if j < len(rate_priors) else 0.0
                    raw[i, pairs_end + j] = (counts[j] + _RICH_RATE_EB_M0 * p_prior) / (
                        obs + _RICH_RATE_EB_M0
                    )
            if timed and counts[j]:
                raw[i, seq_order + j] = order[j] / (max(1, n - 1) * counts[j])
                raw[i, seq_age + j] = math.log1p(-last[j])
            if timed and rich:
                if obs:
                    for w in range(n_win_kinds):
                        if n_win[w] == 0:
                            raw[i, seq_win + w * k + j] = 0.0
                        elif obs_win[w][sys_idx]:
                            mult_w = min(n_win[w] / obs_win[w][sys_idx], _RICH_MAX_OBS_MULT)
                            raw[i, seq_win + w * k + j] = math.log1p(
                                win_counts[w][j] * mult_w
                            )
                if counts[j] >= 2:
                    raw[i, seq_age2 + j] = math.log1p(-second_last[j])
                if counts[j] >= 3:
                    raw[i, seq_age3 + j] = math.log1p(-third_last[j])

        if r:
            for m in range(r):
                if both_observed:
                    mult_p = min(n / both_observed, _RICH_MAX_OBS_MULT) if rich else (n / both_observed)
                    raw[i, terms_end + m] = math.log1p(pair_counts[m] * mult_p)
                if timed and pair_counts[m]:
                    raw[i, seq_pair_age + m] = math.log1p(-pair_last[m])

        if timed and rich and q:
            for idx_p, (a, b) in enumerate(order_pairs):
                if counts[a] and counts[b]:
                    if last[a] > last[b]:
                        raw[i, seq_after + idx_p] = 1.0
                    elif last[a] < last[b]:
                        raw[i, seq_after + idx_p] = 0.0
                    else:
                        raw[i, seq_after + idx_p] = 0.5
    return raw


def _layout(
    mode: EncounterMode,
    terms: tuple[_Term, ...],
    *,
    rich: bool = False,
    pairs: tuple[_Pair, ...] = (),
) -> list[tuple[str, str]]:
    columns = [("presence", name) for name in _PRESENCE]
    if rich:
        columns.extend(("presence", name) for name in _RICH_PRESENCE)
    if mode in ("bag", "sequence"):
        labels = [f"{_SOURCES[source]}_{j:02d}" for j, (source, _) in enumerate(terms)]
        pair_labels = [f"pair_{m:02d}" for m in range(len(pairs))] if rich else []
        rate_labels = (
            [f"rate_{labels[j]}" for j in range(min(len(labels), _RICH_MAX_RATE_TERMS))]
            if rich
            else []
        )
        columns.extend(
            ("bag", name) for name in (*_BURDEN, *labels, *pair_labels, *rate_labels)
        )
        if mode == "sequence":
            for kind in ("order", "age"):
                columns.extend(("sequence", f"{kind}_{label}") for label in labels)
            columns.extend(("sequence", name) for name in _OVERLAP)
            if rich:
                for wname, _ in _RECENCY_WINDOWS:
                    columns.extend(
                        ("sequence", f"{wname}_{label}") for label in labels
                    )
                columns.extend(("sequence", f"age2_{label}") for label in labels)
                columns.extend(("sequence", f"age3_{label}") for label in labels)
                columns.extend(("sequence", f"age_{plabel}") for plabel in pair_labels)
                for a, b in _order_pairs(terms):
                    columns.append(("sequence", f"after_{labels[a]}_{labels[b]}"))
                columns.extend(("sequence", name) for name in _RICH_OVERLAP)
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
    _rich: bool = field(default=False, repr=False)
    _pairs: tuple[_Pair, ...] = field(default=(), repr=False)
    _rate_priors: tuple[float, ...] = field(default=(), repr=False)

    def vocabulary_metadata(self) -> dict[str, tuple[str, str]]:
        """Ordered slot_name -> (source_name, code) mapping for cross-fold auditing."""
        meta: dict[str, tuple[str, str]] = {
            f"{_SOURCES[source]}_{j:02d}": (_SOURCES[source], code)
            for j, (source, code) in enumerate(self._terms)
        }
        for m, (dx, proc) in enumerate(self._pairs):
            meta[f"pair_{m:02d}"] = ("icd_cpt_pair", f"{dx}|{proc}")
        return meta

    def support_values(self, histories: Sequence[PatientHistory]) -> np.ndarray:
        """Unscaled columns for empirical support checks, with undefined cells as NaN."""
        if not self.names:
            return np.zeros((len(histories), 0), dtype=np.float64)
        return np.ascontiguousarray(
            _raw(
                histories,
                self._mode,
                self._terms,
                rich=self._rich,
                pairs=self._pairs,
                rate_priors=self._rate_priors,
            )[:, self._keep]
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
    train: Sequence[PatientHistory],
    *,
    mode: EncounterMode,
    rich: bool = False,
    max_terms: int | None = None,
) -> EncounterFeatureMap:
    """Fit a cumulative representation using only the supplied training rows."""
    if not isinstance(mode, str) or mode not in ENCOUNTER_MODES:
        raise ValueError(f"Unknown encounter mode {mode!r}")
    if not isinstance(rich, bool):
        raise ValueError(f"rich must be a bool, got {rich!r}")
    if max_terms is not None and (
        isinstance(max_terms, bool) or not isinstance(max_terms, int) or max_terms < 1
    ):
        raise ValueError(f"max_terms must be a positive int or None, got {max_terms!r}")
    if mode == "off" or not any(h.encounters is not None for h in train):
        return EncounterFeatureMap((), (), mode, (), (), (), (), _rich=rich)

    terms = (
        _vocabulary(train, rich=rich, max_terms=max_terms)
        if mode in ("bag", "sequence")
        else ()
    )
    pairs = (
        _pair_vocabulary(train, terms)
        if (rich and mode in ("bag", "sequence"))
        else ()
    )
    rate_priors = (
        _fit_rate_priors(train, terms)
        if (rich and mode in ("bag", "sequence"))
        else ()
    )
    columns = _layout(mode, terms, rich=rich, pairs=pairs)
    raw = _raw(
        train, mode, terms, rich=rich, pairs=pairs, rate_priors=rate_priors
    )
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
        _rich=rich,
        _pairs=pairs,
        _rate_priors=rate_priors,
    )
