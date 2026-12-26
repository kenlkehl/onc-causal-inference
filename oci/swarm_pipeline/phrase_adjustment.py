"""Sparse multimodal adjustment candidates for strictly nested cross-fitting.

The public feature cache contains baseline observations only. At each training
boundary we re-estimate the phrase vocabulary, latent axes, data scales,
assignment model and pooled outcome model. Products compete on their own score,
including products of predictors with no detectable marginal association.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit

from oci.swarm_pipeline.neural_numeric import _extract_masked_clause_mentions_full
from oci.swarm_pipeline.observed_variation import scale_observed
from oci.swarm_pipeline.phrase_balance import assignment_curvature, bounded_products
from oci.swarm_pipeline.phrase_factors import (
    _SENTENCE,
    fit_sentence_factors,
    sentence_set,
)
from oci.swarm_pipeline.schema import PatientHistory
from oci.swarm_pipeline.sparse_score import _strongest

# Keep numeric values separate from word incidence. Learn the useful channels
# from their occurrence in the fitting rows, without a clinical vocabulary.
_LENGTH = re.compile(r"(?<=\d)\s*(centi|milli)?met(?:er|re)s?\b", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]+\w*")
_KEY = tuple[str, str]


@dataclass(frozen=True)
class _Baseline:
    statements: frozenset[str]
    latest: frozenset[str]
    repeated: frozenset[str]
    series: dict[_KEY, tuple[float, ...]]
    earlier: frozenset[str] = frozenset()
    novel: frozenset[str] = frozenset()


def _series_summary(values: Sequence[tuple[float, float]]) -> tuple[float, ...]:
    # Collapse same-day ties without using the original row order.
    by_day: dict[float, list[float]] = defaultdict(list)
    for day, value in sorted(values):
        by_day[day].append(value)
    # Constant readings should not vary because of repeated same-day
    # copies or floating-point error from averaging different visit counts.
    vals = np.array([v[0] if v[0] == v[-1] else np.mean(v) for v in by_day.values()])
    if np.ptp(vals) == 0.0:
        return float(vals[0]), float(vals[0]), 0.0, 0.0
    return (
        float(vals.mean()),
        float(vals[-1]),
        float(vals[-1] - vals[0]),
        float(vals.std()),
    )


def _numeric_channels(segment: str):
    """Contextual aliases for a measured quantity, in canonical physical units.

    Preserve unit family and censoring comparator. Include nearby words as
    candidate anchors only for a single known-unit reading. A unit alone
    cannot tell which quantity a clause measured.
    """
    if not any(c.isdigit() for c in segment):
        return

    def length(match):
        prefix = (match.group(1) or "").casefold()
        return " " + {"centi": "cm", "milli": "mm", "": "m"}[prefix]

    segment = _LENGTH.sub(length, segment)
    marker = "\u241e"
    masked, vals, families, ops = _extract_masked_clause_mentions_full(
        segment, mask_token=marker
    )
    parts = [_WORD.findall(part.casefold()) for part in masked.split(marker)]
    for j, (value, family, op) in enumerate(zip(vals, families, ops, strict=True)):
        left, right = parts[j], parts[j + 1]
        tag = f"{family}/{op}"
        if left:
            yield ("before/" + tag, " ".join(left[-2:])), value
        if right or not left:
            yield ("after/" + tag, " ".join(right[:2])), value
        if len(vals) == 1 and family != "unknown":
            for word in sorted(set(left[-4:])):
                if len(word) >= 3:
                    yield ("anchor/" + tag, word), value


def _parse_row(
    history: PatientHistory,
    exclude_cadence: bool,
    *,
    use_copy_forward_dedup: bool = False,
) -> _Baseline:
    history.validate()
    numeric: dict[_KEY, list[tuple[float, float]]] = defaultdict(list)
    statements: dict[float, set[str]] = defaultdict(set)
    dedup_notes = sorted(set(history.notes), key=lambda n: (n.day, n.text, n.note_type))
    if use_copy_forward_dedup:
        from .neural_text import strip_copy_forward_blocks_for_numeric

        for note in dedup_notes:
            statements[note.day].update(sentence_set(PatientHistory(notes=(note,))))
        # Strip contiguous verbatim cross-visit copy-forward blocks on later days before numeric extraction
        num_notes = strip_copy_forward_blocks_for_numeric(
            [(float(note.day), str(note.text or "")) for note in dedup_notes],
            strip_markdown=True,
        )
        for d_num, txt_num in num_notes:
            for segment in _SENTENCE.split(txt_num):
                for key, value in _numeric_channels(segment):
                    numeric[key].append((d_num, value))
    else:
        for note in dedup_notes:
            statements[note.day].update(sentence_set(PatientHistory(notes=(note,))))
            for segment in _SENTENCE.split(str(note.text or "")):
                for key, value in _numeric_channels(segment):
                    numeric[key].append((note.day, value))
    series = {k: _series_summary(v) for k, v in numeric.items()}
    for stream in ("labs", "vitals", "pros"):
        for channel, points in getattr(history, stream).items():
            if points:
                series[stream, str(channel)] = _series_summary(points)
    counts = Counter(s for values in statements.values() for s in values)
    sorted_days = sorted(statements)
    novel_recent: set[str] = set()
    if use_copy_forward_dedup and len(sorted_days) >= 2 and not exclude_cadence:
        max_d = sorted_days[-1]
        seen_prev_s: set[str] = set()
        for d_i, d in enumerate(sorted_days):
            cur_s = statements[d]
            if d_i > 0 and d >= max_d - 30.0:
                novel_recent.update(cur_s - seen_prev_s)
            seen_prev_s.update(cur_s)
    return _Baseline(
        frozenset(counts),
        frozenset(statements[sorted_days[-1]])
        if sorted_days and not exclude_cadence
        else frozenset(),
        frozenset(s for s, n in counts.items() if n > 1 and not exclude_cadence),
        series,
        frozenset(s for d in sorted_days[:-1] for s in statements[d])
        if not exclude_cadence
        else frozenset(),
        frozenset(novel_recent),
    )


@dataclass(frozen=True)
class PhraseInputs:
    """Row-local data only. In particular there is no corpus-wide vocabulary."""

    manual: np.ndarray | None
    rows: tuple[_Baseline, ...]
    use_copy_forward_dedup: bool = False

    def take(self, indices: np.ndarray) -> PhraseInputs:
        return PhraseInputs(
            self.manual[indices] if self.manual is not None else None,
            tuple(self.rows[int(i)] for i in indices),
            use_copy_forward_dedup=self.use_copy_forward_dedup,
        )

    def append(self, other: PhraseInputs) -> PhraseInputs:
        manual = None
        if self.manual is not None and other.manual is not None:
            manual = np.vstack((self.manual, other.manual))
        elif self.manual is not None or other.manual is not None:
            raise ValueError("Training and evaluation manual arrays must be paired")
        return PhraseInputs(
            manual,
            self.rows + other.rows,
            use_copy_forward_dedup=bool(self.use_copy_forward_dedup or other.use_copy_forward_dedup),
        )

    @property
    def active(self) -> bool:
        return any(row.statements for row in self.rows)


def prepare_phrase_inputs(
    histories: Sequence[PatientHistory],
    manual: np.ndarray | None,
    *,
    exclude_cadence: bool = False,
    use_copy_forward_dedup: bool = False,
) -> PhraseInputs:
    return PhraseInputs(
        None if manual is None else np.asarray(manual, dtype=np.float64),
        tuple(_parse_row(h, exclude_cadence, use_copy_forward_dedup=use_copy_forward_dedup) for h in histories),
        use_copy_forward_dedup=bool(use_copy_forward_dedup),
    )


def _standardize(x: np.ndarray, n: int) -> np.ndarray:
    """Center observed values, mean-impute and clip by training scales only."""
    train, predicted = scale_observed(x[:n], x[n:], clip=5.0, indicators=False)
    assert train is not None and predicted is not None
    return np.vstack((train, predicted))


def _manual_columns(x: np.ndarray, n: int) -> list[np.ndarray]:
    """Low-cardinality columns are nominal. Order levels by membership."""
    columns = []
    for col in x.T:
        levels = np.unique(col[:n][np.isfinite(col[:n])])
        if len(levels) <= 12:
            # A previously unseen level carries no evidence favoring any of
            # the training levels. The missingness indicator is independent.
            known = np.isin(col, levels)
            indicators = [
                np.where(known, (col == lev).astype(float), np.nan) for lev in levels
            ]
            indicators.sort(key=lambda c: np.packbits(c[:n] == 1.0).tobytes())
            columns.extend(indicators)
        else:
            columns.append(col)
        if np.any(~np.isfinite(col[:n])):
            columns.append((~np.isfinite(col)).astype(float))
    return columns


def _base_matrix(
    data: PhraseInputs,
    n: int,
    assignment: np.ndarray,
    encode: Callable[[str], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The full outcome-free basis, before task-specific budgets."""
    if assignment.shape != (n,):
        raise ValueError("Unaligned assignments")
    base, changed, _ = _basis_parts(data, n, encode)
    return base, changed


def _basis_parts(
    data: PhraseInputs,
    n: int,
    encode: Callable[[str], np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, int]:
    rows = data.rows
    manual = _manual_columns(data.manual, n) if data.manual is not None else []
    coverage = Counter(k for row in rows[:n] for k in row.series)
    channels = [k for k, count in coverage.items() if count >= max(4, n * 0.02)]
    channels.sort(key=lambda k: (-coverage[k], k))
    obs = np.array([bool(row.statements) for row in rows], dtype=np.float64)
    raw = [obs, *manual]
    series: list[np.ndarray] = []
    for key in channels[:24]:
        vals = np.array([row.series.get(key, (np.nan,) * 4) for row in rows])
        if np.any(~np.isfinite(vals[:n, 0])):
            raw.append(np.isfinite(vals[:, 0]).astype(float))
        series.extend(vals.T)
    a = _standardize(np.column_stack(raw), n)
    if series:
        a = np.column_stack((a, 0.7 * _standardize(np.column_stack(series), n)))
    # Exact duplicate masks, in particular repeated missingness patterns, do
    # not merit a repeated ridge prior. Selection sees training columns only.
    groups: dict[bytes, list[int]] = defaultdict(list)
    for j, col in enumerate(a[:n].T):
        groups[np.ascontiguousarray(col).tobytes()].append(j)
    # All later top-score ties follow this order. It depends on training
    # values alone, never the caller's column order or an evaluation row.
    indices = [groups[key] for key in sorted(groups)]
    columns = a[:, [group[0] for group in indices]].copy()
    for j, group in enumerate(indices):
        if len(group) > 1:
            # Context ties can disagree on a new row. Avoid implicitly
            # trusting the first indicator or using evaluation agreement.
            columns[n:, j] = np.sort(a[n:, group], axis=1).mean(axis=1)
    # Keep the undated membership view. Additional views use visit dates
    # only if an earlier visit exists in this training complement. Pool
    # statements tied on a day and ignore duplicate training views.
    blocks = [columns]
    changed = np.zeros(len(rows) - n, bool)
    views = [[row.statements for row in rows]]
    if any(row.earlier for row in rows[:n]):
        cand_seqs = [
            [row.latest for row in rows],
            [row.earlier for row in rows],
        ]
        if data.use_copy_forward_dedup:
            cand_seqs.append([row.novel for row in rows])
        for seq in cand_seqs:
            if data.use_copy_forward_dedup:
                if any(seq[:n]) and all(seq[:n] != other[:n] for other in views):
                    views.append(seq)
            elif all(seq[:n] != other[:n] for other in views):
                views.append(seq)
    for axes in views:
        tr, va, known, seen = fit_sentence_factors(
            axes[:n], axes[n:], return_known=True, axis_known=True
        )
        if encode is not None:
            from .phrase_transport import project_unseen_factors

            va = project_unseen_factors(
                axes[:n], axes[n:], tr, va, known, seen, encode=encode
            )
        blocks.append(np.vstack((tr, va)))
        changed |= np.any(~seen & (va != 0), axis=1)
    return np.column_stack(blocks), changed, columns.shape[1]


def _lexical_matrix(rows: Sequence[_Baseline], n: int) -> np.ndarray:
    """Short phrases, complete statements, most recent and repeated findings."""
    cache: dict[str, tuple[str, ...]] = {}

    def tokens(row: _Baseline) -> set[str]:
        found = {"s" + s for s in row.statements}
        found.update("l" + s for s in row.latest)
        found.update("r" + s for s in row.repeated)
        if row.novel:
            found.update("n" + s for s in row.novel)
        for s in row.statements:
            if s not in cache:
                words = s.split()
                cache[s] = tuple(
                    str(k) + " ".join(words[j : j + k])
                    for k in (1, 2, 3)
                    for j in range(len(words) - k + 1)
                )
            found.update(cache[s])
        return found

    train = [tokens(row) for row in rows[:n]]
    counts = Counter(t for terms in train for t in terms)
    m = sum(bool(terms) for terms in train)
    support = max(4, int(np.ceil(m * 0.01)))
    vocab: dict[str, int] = {}
    for prefix in ("s", "1", "2", "3", "l", "r"):
        group = [
            t
            for t, c in counts.items()
            if t[0] == prefix and support <= c <= m - support
        ]
        group.sort(key=lambda t: (-min(counts[t], m - counts[t]), t))
        for t in group[:256]:
            vocab[t] = len(vocab)
    if not vocab:
        return np.zeros((len(rows), 0))

    occ: np.ndarray = np.zeros((n, len(vocab)), dtype=bool)
    for i, terms in enumerate(train):
        for t in terms:
            if t in vocab:
                occ[i, vocab[t]] = True
    # A high-frequency unigram may shadow many synonymous longer phrases.
    # Reserve representatives from every family before computing products.
    packed = np.packbits(occ.T, axis=1)
    seen: set[bytes] = set()
    kept: dict[str, int] = {}
    sizes: Counter[str] = Counter()
    for t, j in vocab.items():
        key = packed[j].tobytes()
        if key not in seen and sizes[t[0]] < 48:
            seen.add(key)
            kept[t] = len(kept)
            sizes[t[0]] += 1
    a: np.ndarray = np.zeros((len(rows), len(kept)), dtype=np.float64)
    a[:n] = occ[:, [vocab[t] for t in kept]]
    # Distinguish a documented absence from wholly unfamiliar text. A
    # familiar but invariant phrase (e.g. a shared section title) suffices
    # to recognize the documentation even though it gets no model column.
    familiar = {t for t, count in counts.items() if count >= support}
    known = [not terms.isdisjoint(familiar) for terms in train]
    for i, row in enumerate(rows[n:], n):
        terms = tokens(row)
        known.append(not terms.isdisjoint(familiar))
        for t in terms:
            if t in kept:
                a[i, kept[t]] = 1.0
    a[~np.asarray(known)] = np.nan
    return _standardize(a, n)


def _linear(x: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Fixed accumulation order for one or many evaluation patients."""
    predicted: np.ndarray = np.einsum(
        "ij,j->i", np.ascontiguousarray(x), coef, optimize=False
    )
    return predicted


def _fit_ridge(
    design: np.ndarray,
    y: np.ndarray,
    penalty: np.ndarray,
    binary: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return coefficients, training residuals and model-based variances."""
    if not binary:
        h = design.T @ design + np.diag(penalty)
        b = cho_solve(cho_factor(h, lower=True), design.T @ y)
        r = y - design @ b
        return b, r, np.full(len(y), max(float(np.mean(r * r)), 1e-10))

    pen = penalty * 0.25

    def objective(b: np.ndarray) -> tuple[float, np.ndarray]:
        eta = design @ b
        loss = float(np.sum(np.logaddexp(0.0, (1.0 - 2.0 * y) * eta)))
        return float(loss + 0.5 * (b * pen) @ b), design.T @ (expit(eta) - y) + pen * b

    result = minimize(
        objective,
        np.zeros(design.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-11, "maxiter": 160},
    )
    prob = expit(design @ result.x)
    return result.x, y - prob, np.maximum(prob * (1 - prob), 1e-8)


@dataclass(frozen=True)
class _Bank:
    """Product library screened by training scores, with no heredity filter."""

    values: np.ndarray
    threshold: np.ndarray
    # Zero-based factor pairs in the compact matrix. The raw incidence
    # dictionary and its intercept fall outside that range.
    pairs: np.ndarray


def _bank(
    base: np.ndarray,
    text: np.ndarray,
    residuals: Sequence[np.ndarray],
    variances: Sequence[np.ndarray],
    *,
    included: np.ndarray | None = None,
) -> _Bank:
    # Index 0 denotes the constant (so 0 x t is the raw incidence itself).
    # Retain the full Cartesian screen without allocating n x p x p.
    n = len(residuals[0])
    x = np.column_stack((np.ones(len(base)), base, text))
    train = x[:n]
    width = x.shape[1]
    p = base.shape[1] + 1
    i, j = np.triu_indices(width, k=0)
    keep = (i > 0) | (j >= p)
    i, j = i[keep], j[keep]
    if not len(i):
        return _Bank(np.zeros((len(x), 0)), np.zeros(0), np.zeros((0, 2), dtype=int))
    mean = (train.T @ train)[i, j] / n
    sq = train * train
    v = (sq.T @ sq)[i, j] / n - mean * mean
    # A nearly constant product should never be promoted by roundoff.
    good = v > 1e-8
    # The outcome fit already includes the treatment-selected terms.
    # Do not let the same unordered pair use a second slot or silently
    # split its ridge penalty across two coefficients. Keep the original
    # multiplicity when setting the threshold for the remaining terms.
    available: np.ndarray = np.ones(len(i), dtype=bool)
    if included is not None:
        for left, right in included:
            available &= (i != left + 1) | (j != right + 1)
    groups = (j < p, i == 0, (i > 0) & (j >= p))
    selected: np.ndarray = np.zeros(len(i), dtype=bool)
    limits = np.ones(len(i))
    scores = []
    for r, h in zip(residuals, variances, strict=True):
        num = (train.T @ (train * r[:, None]))[i, j] - mean * r.sum()
        den = (
            (sq.T @ (sq * h[:, None]))[i, j]
            - 2.0 * mean * (train.T @ (train * h[:, None]))[i, j]
            + mean**2 * h.sum()
        )
        scores.append(np.abs(num) / np.sqrt(np.maximum(den, 1e-8)))
    # The much wider lexical search gets a slightly higher hurdle than
    # the compact structured and latent axes. This regularization provides
    # no inferential multiple-testing guarantee.
    for group, multiplier in zip(groups, (1.0, 1.1, 1.1), strict=True):
        idx = np.flatnonzero(group & good)
        if not len(idx):
            continue
        limits[idx] = multiplier * max(3.0, math.sqrt(2.0 * math.log(len(idx))))
        idx = idx[available[idx]]
        for score in scores:
            best = np.argsort(-np.round(score[idx], 10), kind="stable")[:48]
            selected[idx[best]] = True
    prod = x[:, i[selected]] * x[:, j[selected]]
    standardized = (prod - mean[selected]) / np.sqrt(v[selected])
    pairs = np.column_stack((i[selected], j[selected])) - 1
    return _Bank(np.clip(standardized, -5.0, 5.0), limits[selected], pairs)


def _score(x: np.ndarray, r: np.ndarray, h: np.ndarray) -> np.ndarray:
    scores: np.ndarray = np.abs(x.T @ r) / np.sqrt(np.maximum((x * x).T @ h, 1e-8))
    return scores


@dataclass(frozen=True)
class _Assignment:
    predicted: np.ndarray
    residual: np.ndarray
    variance: np.ndarray
    selected: np.ndarray
    pairs: np.ndarray
    curved: np.ndarray | None = None
    extra_columns: int = 0


def _select_budget(structured: np.ndarray, target: np.ndarray, cap: int) -> np.ndarray:
    """A separate column budget per training task. Never split exact ties."""
    if structured.shape[1] <= cap:
        return np.arange(structured.shape[1])
    score = np.abs(
        np.einsum("ij,i->j", np.ascontiguousarray(structured), target - target.mean())
    )
    return _strongest(
        score / np.maximum(np.linalg.norm(structured, axis=0), 1e-10), cap
    )


def _outcome_view(
    base: np.ndarray,
    n_structured: int,
    selected: np.ndarray,
    a: np.ndarray,
    y: np.ndarray,
    assignment: _Assignment,
) -> tuple[np.ndarray, _Assignment]:
    """Add prognostic and signed outcome screens only after assignment fitting."""
    if len(selected) == base.shape[1]:
        return base, assignment
    n = len(a)
    structured = base[:n, :n_structured]
    centered = np.asarray(y, float).copy()
    for k in (0, 1):
        centered[a == k] -= centered[a == k].mean()
    more = np.union1d(
        _select_budget(structured, centered, 32),
        _select_budget(structured, (a - a.mean()) * centered, 32),
    )
    added = np.setdiff1d(more, selected)
    # Pair coordinates refer to [base, lexical] with -1 for an intercept.
    # New columns enter between these two blocks. Keep already selected
    # terms aligned so the product screen cannot select them a second time.
    moved = assignment.pairs + len(added) * (assignment.pairs >= len(selected))
    return base[:, np.r_[selected, added]], replace(assignment, pairs=moved)


def _assignment(
    base: np.ndarray, text: np.ndarray, a: np.ndarray, *, balance: bool = False
) -> _Assignment:
    """A and baseline predictors only. No outcomes even as a screening target."""
    n = len(a)
    x = np.column_stack((np.ones(len(base)), base))
    penalty = np.r_[1e-5, np.full(base.shape[1], 64.0)]
    b, r, h = _fit_ridge(x[:n], a, penalty, True)
    bank = _bank(base, text, [r], [h])
    selected: list[int] = []
    for _ in range(min(10, n // 30)):
        if bank.values.shape[1] == 0:
            break
        scores = _score(bank.values[:n], r, h) / bank.threshold
        scores[selected] = 0.0
        k = int(np.argmax(np.round(scores, 10)))
        if scores[k] < 1.0:
            break
        selected.append(k)
        x = np.column_stack((x, bank.values[:, k]))
        penalty = np.r_[penalty, 32.0]
        b, r, h = _fit_ridge(x[:n], a, penalty, True)
    curved = None
    if balance:
        # Preserve the screened residual r and variance h for the existing
        # outcome support search. Only the final prediction fit is enriched.
        curved = bounded_products(base, bank.pairs[selected], n)
        if curved.shape[1]:
            x = np.column_stack((x, curved))
            penalty = np.r_[penalty, np.full(curved.shape[1], 64.0)]
            b, _, _ = _fit_ridge(x[:n], a, penalty, True)
        bends = assignment_curvature(_linear(x, b), n)
        if bends.shape[1]:
            x = np.column_stack((x, bends))
            penalty = np.r_[penalty, np.full(bends.shape[1], 64.0)]
            b, _, _ = _fit_ridge(x[:n], a, penalty, True)
    e = expit(_linear(x[n:], b))
    added = x.shape[1] - (1 + base.shape[1] + len(selected))
    return _Assignment(
        e, r, h, bank.values[:, selected], bank.pairs[selected], curved, added
    )


def _outcome(
    base: np.ndarray,
    text: np.ndarray,
    a: np.ndarray,
    target: np.ndarray,
    binary: bool,
    assignment: _Assignment,
) -> tuple[np.ndarray, np.ndarray]:
    """Pooled prognosis with assignment-selected terms and signed modifiers."""
    n = len(a)
    loc, scale = (0.0, 1.0) if binary else (float(target.mean()), float(target.std()))
    if scale == 0.0 or np.ptp(target) == 0.0:
        const = np.full(len(base) - n, target[0])
        return const, const.copy()
    y = (target - loc) / scale
    signed = 2.0 * a - 1.0
    x = np.column_stack((base, assignment.selected))
    tr = np.column_stack((np.ones(n), signed, x[:n]))
    penalty = np.r_[
        1e-5,
        0.01,
        np.full(base.shape[1], 64.0),
        np.full(assignment.selected.shape[1], 32.0),
    ]
    b, r, h = _fit_ridge(tr, y, penalty, binary)
    penalty_scale = 1.0
    if not binary:
        # Scale the continuous ridge prior to residual noise. On a nearly
        # deterministic scale a fixed prior can attenuate a good linear
        # predictor enough to spuriously select its nonlinear proxies.
        residual_fraction = np.mean(r * r) / max(0.25, 1.0 - tr.shape[1] / n)
        penalty_scale = float(np.clip(residual_fraction, 0.1, 1.0))
        penalty[2:] *= penalty_scale
        b, r, h = _fit_ridge(tr, y, penalty, binary)
    w = assignment.residual
    bank = _bank(
        base,
        text,
        [r, w * r, w],
        [h, w * w * h, assignment.variance],
        included=assignment.pairs,
    )
    # Add the joint score of residual treatment imbalance and residual prognosis.
    # This lets a moderately predictive shared term survive either marginal test.
    z = bank.values[:n]
    ea = _score(z, w, assignment.variance)
    selected: list[int] = []
    for _ in range(min(10, n // 30)):
        if not z.shape[1]:
            break
        scores = (_score(z, r, h) ** 2 + ea**2) / (bank.threshold**2 + 2.0)
        scores[selected] = 0.0
        k = int(np.argmax(np.round(scores, 10)))
        if scores[k] < 1.0:
            break
        selected.append(k)
        tr = np.column_stack((tr, z[:, k]))
        penalty = np.r_[penalty, 32.0 * penalty_scale]
        b, r, h = _fit_ridge(tr, y, penalty, binary)
    main = np.column_stack((x, bank.values[:, selected]))
    # Screen the signed interactions independently. Orthogonalize the score
    # with the treatment residual to reduce false modifiers from confounding.
    # If a selected modifier is missing its main effect, include both.
    modifiers = np.column_stack((x, bank.values))
    # Require stronger evidence for a signed product than for a main
    # effect, to avoid extra heterogeneity from residual imbalance.
    cutoff = np.r_[np.full(x.shape[1], 3.5), 1.2 * bank.threshold]
    signed_idx: list[int] = []
    for _ in range(min(6, n // 45)):
        if not modifiers.shape[1]:
            break
        scores = _score(modifiers[:n], r * w, h * w * w) / cutoff
        scores[signed_idx] = 0.0
        k = int(np.argmax(np.round(scores, 10)))
        if scores[k] < 1.0:
            break
        signed_idx.append(k)
        if k >= x.shape[1] and k - x.shape[1] not in selected:
            main = np.column_stack((main, modifiers[:, k]))
        tr = np.column_stack(
            (np.ones(n), signed, main[:n], signed[:, None] * modifiers[:n, signed_idx])
        )
        pen = np.r_[penalty, np.full(tr.shape[1] - len(penalty), 32.0 * penalty_scale)]
        b, r, h = _fit_ridge(tr, y, pen, binary)

    if assignment.curved is not None:
        # A signed product brings its main effect even when the original
        # prognosis screen did not select it. Only enrich the common part.
        main_idx = selected + [
            k - x.shape[1]
            for k in signed_idx
            if k >= x.shape[1] and k - x.shape[1] not in selected
        ]
        extra = bounded_products(base, bank.pairs[main_idx], n)
        curved = np.column_stack((assignment.curved, extra))
        if curved.shape[1]:
            pad = main.shape[1] + 2 - len(penalty)
            main = np.column_stack((main, curved))
            tr = np.column_stack(
                (
                    np.ones(n),
                    signed,
                    main[:n],
                    signed[:, None] * modifiers[:n, signed_idx],
                )
            )
            pen = np.r_[
                penalty,
                np.full(pad, 32.0 * penalty_scale),
                np.full(curved.shape[1], 64.0 * penalty_scale),
                np.full(len(signed_idx), 32.0 * penalty_scale),
            ]
            b, _, _ = _fit_ridge(tr, y, pen, binary)

    cut = main.shape[1] + 2
    mid = b[0] + _linear(main[n:], b[2:cut])
    shift = b[1] + _linear(modifiers[n:, signed_idx], b[cut:])
    if binary:
        return expit(mid - shift), expit(mid + shift)
    return loc + scale * (mid - shift), loc + scale * (mid + shift)


@dataclass(frozen=True)
class PhrasePredictions:
    propensity: np.ndarray
    mu0: np.ndarray | None
    mu1: np.ndarray | None
    basis: np.ndarray | None = None
    transported: np.ndarray | None = None
    assignment_extra_columns: int = 0


def fit_phrase_candidates(
    train: PhraseInputs,
    evaluation: PhraseInputs,
    a: np.ndarray,
    y: np.ndarray | None,
    *,
    binary: bool,
    balance: bool = False,
    encode: Callable[[str], np.ndarray] | None = None,
) -> PhrasePredictions:
    """Fit one training complement. Pass y=None for assignment alone (RMST)."""
    n = len(train.rows)
    if n != len(a) or (y is not None and n != len(y)):
        raise ValueError("Unaligned phrase model training inputs")
    # Canonical arm orientation avoids a second, numerically different optimizer
    # path under treatment reversal. Only the training vector sets orientation.
    swap = bool(a[0] == 1)
    a = (1.0 - a if swap else a).astype(float)
    count = int(a.sum())
    base = transported = None
    added = 0
    if n < 30 or min(count, n - count) < 4 or not train.active:
        # Preserve the same candidate set even on tiny nested complements.
        size = len(evaluation.rows)
        e = np.full(size, (count + 0.5) / (n + 1.0))
        m0 = m1 = None
        if y is not None:
            m0, m1 = [
                np.full(
                    size,
                    float(y[a == arm].mean()) if np.any(a == arm) else float(y.mean()),
                )
                for arm in (0, 1)
            ]
    else:
        data = train.append(evaluation)
        base, transported, n_structured = _basis_parts(data, n, encode)
        text = _lexical_matrix(data.rows, n)
        # Bound the quadratic nuisance dictionaries without constraining
        # the effect expert to covariates that predict treatment.
        selected = np.r_[
            _select_budget(base[:n, :n_structured], a, 96),
            np.arange(n_structured, base.shape[1]),
        ]
        assignment_base = base if len(selected) == base.shape[1] else base[:, selected]
        assn = _assignment(assignment_base, text, a, balance=balance)
        e = assn.predicted
        added = assn.extra_columns
        m0 = m1 = None
        if y is not None:
            outcome_base, shifted = _outcome_view(
                base, n_structured, selected, a, y, assn
            )
            m0, m1 = _outcome(outcome_base, text, a, y, binary, shifted)
    if swap:
        return PhrasePredictions(1.0 - e, m1, m0, base, transported, added)
    return PhrasePredictions(e, m0, m1, base, transported, added)
