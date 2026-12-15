"""Shared CATE evaluation metrics for in-context causal models and classical baselines.

Every foundation-model evaluation path scores predictions with this module so
that metric definitions, reference rows, and uncertainty are identical across
suites. A cohort is one synthetic study: a context the method learns from and
query rows it predicts. The unit of analysis is the cohort. The bootstrap
resamples clusters (a record's ``corpus_id``: the sealed evaluator uses the
patient world, so corpora derived from one world form one cluster), then
data-generating draws within each cluster; the cohorts of one draw (its context
sizes, which share query patients and true effects) are resampled together.

CATE RMSE mixes two errors, ``RMSE^2 = (ATE error)^2 + centered MSE``, so the
module reports them separately: getting the cohort's average effect right
(``ate_bias``, ``ate_abs``) and getting individual deviations from it right
(``centered_rmse``, ``het_skill``, rank correlation). Reference rows (a zero
predictor and the oracle constant ATE) are yardsticks, not competitors.

``het_skill`` is a per-cohort ratio, unstable on cohorts whose true effects
barely vary. ``pooled_het_skill`` pools the ratio over non-null cohorts:
``1 - sum(centered squared error) / sum(true centered sum of squares)``, so a
cohort counts in proportion to its true heterogeneity; its interval comes from
the same two-stage bootstrap (``aggregate_pooled_skill``).

These intervals are conditional on the set of data-generating programs: a
program applied to several patient worlds (a prior round's record program,
drawn on every compatible heldout_bench corpus) contributes one draw per world,
and the worlds resample independently. With ``program_key`` (the record field
naming the program, :data:`PROGRAM_KEY` for scored records), the aggregation
functions add a program-level interval that also covers variation between
programs (``program_ci_low``, ``program_ci_high``, ``program_p_value``, and the
counts ``programs`` and ``program_clusters``; :func:`_program_cluster_index`).
Records without a program keep their cluster and draw, so for tabular cohorts
(whose cluster is already their program) and designed draws the program-level
interval equals the existing one. ``programs`` counts record programs and
tabular specs (:func:`count_programs`); designed draws count none.

The program-level index is nested: programs, then the patient worlds within
each. Where record programs and designed draws share patient worlds (a reserve
pool scored on ``test_shift``, whose worlds carry both the reserve's program
draws and the designed draws), the programs and the designed draws' world
clusters are resampled as independent top-level clusters, an approximation to
the crossed programs-by-worlds design that ignores the dependence through the
shared worlds.

An interval or p-value needs at least :data:`MIN_BOOTSTRAP_CLUSTERS` top-level
clusters (programs, for the program-level fields); with fewer it is ``None``,
because the bootstrap would resample only within one cluster (a single
program's draws and context sizes) and report within-cluster spread, or no
spread, as a between-cluster interval.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import hashlib
from typing import Any

import numpy as np
from scipy.stats import rankdata

#: Prediction standard deviation below which a cohort's CATE prediction is
#: treated as collapsed to a constant (its correlation is scored as zero).
COLLAPSE_TOL = 1e-6
#: True-ITE standard deviation at or below which a cohort has no heterogeneity.
NULL_TOL = 1e-4

#: Bootstrap replicates for every interval and p-value. The smallest two-sided
#: p-value is ``2 / (n_boot + 1)``, so this must stay large enough for Holm
#: adjustment over a whole endpoint family.
DEFAULT_N_BOOT = 10_000
#: Upper bound on the elements of one vectorized block of bootstrap replicates.
_BOOT_BLOCK_ELEMENTS = 4_000_000

ZERO_REFERENCE = "reference:zero"
ORACLE_CONSTANT_REFERENCE = "reference:oracle_constant_ate"
REFERENCE_METHODS = frozenset({ZERO_REFERENCE, ORACLE_CONSTANT_REFERENCE})
#: Scored-record field naming the causal program of a heldout_bench program draw (the oracle
#: metadata's ``program_sha256`` with the sealed scorer's ``dgp_`` prefix).
PROGRAM_KEY = "dgp_program_sha256"
#: Scored-record field naming a prior round's tabular spec (its program hash); counted by
#: :func:`count_programs`, never used for clustering (the cohort's cluster is already the spec).
TABULAR_SPEC_KEY = "dgp_spec_sha256"
#: Fewest top-level clusters (programs for the program-level fields) with which an interval or
#: p-value is reported; with one, the bootstrap would resample only within that cluster.
MIN_BOOTSTRAP_CLUSTERS = 2

#: Pre-specified primary metrics, in reporting order.
PRIMARY_METRICS: tuple[str, ...] = (
    "pooled_het_skill",
    "het_skill",
    "centered_rmse",
    "ate_abs",
    "cate_rmse",
    "spearman",
)
#: Secondary metrics, in reporting order.
SECONDARY_METRICS: tuple[str, ...] = (
    "pearson",
    "ate_bias",
    "pred_mean",
    "false_het_sd",
    "risk_rmse",
    "prop_rmse",
    "cate_nrmse",
    "centered_nrmse",
    "ate_nabs",
    "cate_coverage",
    "cate_interval_width",
    "ate_estimate_abs",
    "ate_covered",
    "ate_ci_width",
)
#: Metrics where larger values are better (all others are errors).
HIGHER_IS_BETTER = frozenset(
    {"pooled_het_skill", "het_skill", "spearman", "pearson", "cate_coverage", "ate_covered"}
)
#: Pooled metrics: a ratio of sums over cohorts, not a mean of per-cohort values.
POOLED_METRICS = frozenset({"pooled_het_skill"})


def _as_vector(values: Any, *, name: str, length: int | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if length is not None and array.shape[0] != length:
        raise ValueError(f"{name} has {array.shape[0]} rows; expected {length}")
    return array


def _optional_vector(values: Any, *, name: str, length: int) -> np.ndarray | None:
    return None if values is None else _as_vector(values, name=name, length=length)


@dataclass(frozen=True)
class CohortPrediction:
    """One method's frozen predictions for one cohort's query rows.

    ``cate`` is required. The per-arm risks (``mu0``/``mu1``), their posterior
    standard deviations, the propensity, pointwise CATE intervals, and a
    cohort-level ATE estimate with its interval are optional.
    """

    cohort_id: str
    method: str
    cate: np.ndarray
    corpus_id: str | None = None
    dgp_id: str | None = None
    mu0: np.ndarray | None = None
    mu1: np.ndarray | None = None
    mu0_sd: np.ndarray | None = None
    mu1_sd: np.ndarray | None = None
    prop: np.ndarray | None = None
    cate_lo: np.ndarray | None = None
    cate_hi: np.ndarray | None = None
    ate: float | None = None
    ate_lo: float | None = None
    ate_hi: float | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        cate = _as_vector(self.cate, name="cate")
        object.__setattr__(self, "cate", cate)
        n = cate.shape[0]
        for name in ("mu0", "mu1", "mu0_sd", "mu1_sd", "prop", "cate_lo", "cate_hi"):
            object.__setattr__(
                self, name, _optional_vector(getattr(self, name), name=name, length=n)
            )
        if (self.cate_lo is None) != (self.cate_hi is None):
            raise ValueError("cate_lo and cate_hi must be given together")
        if (self.ate_lo is None) != (self.ate_hi is None):
            raise ValueError("ate_lo and ate_hi must be given together")

    @property
    def cluster(self) -> str:
        """The bootstrap cluster: the text corpus, or the cohort itself."""

        return self.corpus_id if self.corpus_id is not None else self.cohort_id

    def digest(self) -> str:
        """SHA-256 over the method, cohort, and every prediction array and scalar."""

        hasher = hashlib.sha256()
        hasher.update(f"{self.method}\x00{self.cohort_id}\x00".encode())
        for name in ("cate", "mu0", "mu1", "mu0_sd", "mu1_sd", "prop", "cate_lo", "cate_hi"):
            value = getattr(self, name)
            hasher.update(name.encode())
            if value is None:
                hasher.update(b"\x00none")
            else:
                hasher.update(np.ascontiguousarray(value, dtype="<f8").tobytes())
        for name in ("ate", "ate_lo", "ate_hi"):
            value = getattr(self, name)
            hasher.update(f"{name}={'none' if value is None else repr(float(value))}".encode())
        return hasher.hexdigest()


@dataclass(frozen=True)
class CohortTruth:
    """Oracle quantities for one cohort's query rows.

    ``ate_target`` is the estimand of a cohort-level ATE estimate (for example
    the mean true ITE over the context rows an AIPW estimate is computed on);
    it defaults to the mean true ITE over the query rows.

    ``outcome_type`` is ``"binary"`` (default), ``"continuous"``, ``"rmst"`` (restricted
    mean survival time) or ``"survival"`` (Cox log-hazard). ``outcome_scale`` is an optional positive scale used for
    scale-normalized metrics (``cate_nrmse``, ``centered_nrmse``, ``ate_nabs``,
    and cross-scale ``pooled_het_skill``); defaults to ``1.0`` (exact legacy
    scale for binary and Cox log-hazard cohorts).
    """

    cohort_id: str
    true_ite: np.ndarray
    true_y0: np.ndarray | None = None
    true_y1: np.ndarray | None = None
    true_prop: np.ndarray | None = None
    ate_target: float | None = None
    outcome_type: str = "binary"
    outcome_scale: float | None = None

    def __post_init__(self) -> None:
        ite = _as_vector(self.true_ite, name="true_ite")
        object.__setattr__(self, "true_ite", ite)
        n = ite.shape[0]
        for name in ("true_y0", "true_y1", "true_prop"):
            object.__setattr__(
                self, name, _optional_vector(getattr(self, name), name=name, length=n)
            )
        otype = str(self.outcome_type)
        if otype not in ("binary", "continuous", "survival", "rmst"):
            raise ValueError(f"Unsupported outcome_type {otype!r}")
        object.__setattr__(self, "outcome_type", otype)
        if self.outcome_scale is not None:
            sc = float(self.outcome_scale)
            if not np.isfinite(sc) or sc <= 0.0:
                raise ValueError(f"outcome_scale must be positive and finite, got {self.outcome_scale!r}")
            object.__setattr__(self, "outcome_scale", sc)


def _correlation(left: np.ndarray, right: np.ndarray, *, rank: bool) -> float:
    if rank:
        left = rankdata(left)
        right = rankdata(right)
    return float(np.corrcoef(left, right)[0, 1])


def cohort_metrics(
    prediction: CohortPrediction,
    truth: CohortTruth,
    *,
    collapse_tol: float = COLLAPSE_TOL,
    null_tol: float = NULL_TOL,
) -> dict[str, Any]:
    """Score one method on one cohort.

    Correlations and ``het_skill`` are undefined (``None``) on null cohorts,
    whose true ITE has no variation; there ``false_het_sd`` (the spread of the
    predicted CATE) measures spurious heterogeneity instead. A collapsed
    (constant) prediction on a non-null cohort scores a correlation of zero.
    """

    if prediction.cohort_id != truth.cohort_id:
        raise ValueError(
            f"prediction cohort {prediction.cohort_id!r} does not match truth {truth.cohort_id!r}"
        )
    p = prediction.cate
    t = truth.true_ite
    if p.shape != t.shape:
        raise ValueError(f"cate has {p.shape[0]} rows but true_ite has {t.shape[0]}")
    if not np.all(np.isfinite(p)):
        raise ValueError(f"non-finite CATE prediction for cohort {prediction.cohort_id!r}")
    if not np.all(np.isfinite(t)):
        raise ValueError(f"non-finite true ITE for cohort {truth.cohort_id!r}")

    error = p - t
    centered_error = (p - p.mean()) - (t - t.mean())
    pred_sd = float(p.std())
    true_sd = float(t.std())
    scale = float(truth.outcome_scale) if truth.outcome_scale is not None else 1.0
    eff_null_tol = null_tol * scale if truth.outcome_type in ("continuous", "rmst") else null_tol
    eff_collapse_tol = collapse_tol * scale if truth.outcome_type in ("continuous", "rmst") else collapse_tol
    null_cohort = true_sd <= eff_null_tol
    collapsed = pred_sd < eff_collapse_tol
    cate_rmse = float(np.sqrt(np.mean(error**2)))
    centered_rmse = float(np.sqrt(np.mean(centered_error**2)))
    ate_abs = float(abs(p.mean() - t.mean()))
    out: dict[str, Any] = {
        "cohort_id": prediction.cohort_id,
        "method": prediction.method,
        "corpus_id": prediction.cluster,
        "dgp_id": prediction.dgp_id,
        "outcome_type": truth.outcome_type,
        "outcome_scale": scale,
        "n": int(p.shape[0]),
        "cate_mse": float(np.mean(error**2)),
        "cate_rmse": cate_rmse,
        "centered_rmse": centered_rmse,
        "cate_nrmse": float(cate_rmse / scale),
        "centered_nrmse": float(centered_rmse / scale),
        "ate_bias": float(p.mean() - t.mean()),
        "ate_abs": ate_abs,
        "ate_nabs": float(ate_abs / scale),
        "pred_mean": float(p.mean()),
        "pred_sd": pred_sd,
        "true_sd": true_sd,
        "true_ate": float(t.mean()),
        "null_cohort": bool(null_cohort),
        "collapsed": bool(collapsed and not null_cohort),
        "pearson": None,
        "spearman": None,
        "het_skill": None,
        "het_sse": None,
        "het_sst": None,
        "het_sse_norm": None,
        "het_sst_norm": None,
        "false_het_sd": None,
    }
    if null_cohort:
        out["false_het_sd"] = pred_sd
    else:
        denominator = float(np.sum((t - t.mean()) ** 2))
        out["het_sse"] = float(np.sum(centered_error**2))
        out["het_sst"] = denominator
        out["het_sse_norm"] = float(out["het_sse"] / (scale * scale))
        out["het_sst_norm"] = float(denominator / (scale * scale))
        out["het_skill"] = float(1.0 - out["het_sse"] / denominator)
        if collapsed:
            out["pearson"] = 0.0
            out["spearman"] = 0.0
        else:
            out["pearson"] = _correlation(p, t, rank=False)
            out["spearman"] = _correlation(p, t, rank=True)

    if prediction.mu0 is not None and prediction.mu1 is not None:
        if truth.true_y0 is not None and truth.true_y1 is not None:
            if truth.outcome_type == "survival":
                # Cox log-hazards are identifiable up to a global additive constant; compare
                # arm-averaged centered log-hazards so arbitrary baseline offsets do not penalize.
                p_center = 0.5 * (float(prediction.mu0.mean()) + float(prediction.mu1.mean()))
                t_center = 0.5 * (float(truth.true_y0.mean()) + float(truth.true_y1.mean()))
                e0 = (prediction.mu0 - p_center) - (truth.true_y0 - t_center)
                e1 = (prediction.mu1 - p_center) - (truth.true_y1 - t_center)
            else:
                e0 = prediction.mu0 - truth.true_y0
                e1 = prediction.mu1 - truth.true_y1
            out["risk_rmse"] = float(np.sqrt(0.5 * (np.mean(e0**2) + np.mean(e1**2))))
    if prediction.prop is not None and truth.true_prop is not None:
        out["prop_rmse"] = float(np.sqrt(np.mean((prediction.prop - truth.true_prop) ** 2)))
    if prediction.cate_lo is not None and prediction.cate_hi is not None:
        covered = (prediction.cate_lo <= t) & (t <= prediction.cate_hi)
        out["cate_coverage"] = float(np.mean(covered))
        out["cate_interval_width"] = float(np.mean(prediction.cate_hi - prediction.cate_lo))
    if prediction.ate is not None:
        target = float(truth.ate_target) if truth.ate_target is not None else float(t.mean())
        out["ate_target"] = target
        out["ate_estimate_bias"] = float(prediction.ate) - target
        out["ate_estimate_abs"] = abs(float(prediction.ate) - target)
        if prediction.ate_lo is not None and prediction.ate_hi is not None:
            out["ate_covered"] = float(prediction.ate_lo <= target <= prediction.ate_hi)
            out["ate_ci_width"] = float(prediction.ate_hi - prediction.ate_lo)
    return out


def reference_predictions(
    truth: CohortTruth, *, corpus_id: str | None = None, dgp_id: str | None = None
) -> list[CohortPrediction]:
    """The two yardsticks for a cohort: predict zero, and predict the true cohort ATE."""

    n = truth.true_ite.shape[0]
    true_ate = float(truth.true_ite.mean())
    return [
        CohortPrediction(
            cohort_id=truth.cohort_id,
            method=ZERO_REFERENCE,
            cate=np.zeros(n),
            corpus_id=corpus_id,
            dgp_id=dgp_id,
        ),
        CohortPrediction(
            cohort_id=truth.cohort_id,
            method=ORACLE_CONSTANT_REFERENCE,
            cate=np.full(n, true_ate),
            corpus_id=corpus_id,
            dgp_id=dgp_id,
        ),
    ]


def _cluster_index(records: Sequence[Mapping[str, Any]]) -> list[list[np.ndarray]]:
    """Record indices grouped by corpus, then by data-generating draw within it.

    A record's corpus is ``corpus_id`` (or, without one, its cohort) and its
    draw is ``dgp_id`` (or its cohort), so a record without either is its own
    cluster and draw.
    """

    corpora: dict[str, dict[str, list[int]]] = {}
    for index, record in enumerate(records):
        corpus = str(record.get("corpus_id") or record["cohort_id"])
        draw = str(record.get("dgp_id") or record["cohort_id"])
        corpora.setdefault(corpus, {}).setdefault(draw, []).append(index)
    return [
        [np.asarray(members, dtype=np.int64) for _, members in sorted(draws.items())]
        for _, draws in sorted(corpora.items())
    ]


def _program_cluster_index(
    records: Sequence[Mapping[str, Any]], program_key: str = PROGRAM_KEY
) -> list[list[np.ndarray]]:
    """Record indices grouped by program, then by patient world within it.

    A record naming a program (``record[program_key]``) is clustered by that
    program; within it, every cohort on one patient world (``corpus_id``: its
    draws, the corpora derived from the world, and its context sizes) stays
    together, so a program counts once however many worlds or draws it has. A
    record without a program keeps :func:`_cluster_index`'s grouping (cluster,
    then draw), so on records without programs both indices, and the bootstrap
    replicates drawn with one seed, are identical. Records of every method share
    the keys, so paired comparisons stay aligned.
    """

    groups: dict[str, dict[str, list[int]]] = {}
    for index, record in enumerate(records):
        program = record.get(program_key)
        if program:
            top = f"program:{program}"
            unit = str(record.get("corpus_id") or record["cohort_id"])
        else:
            top = f"cluster:{record.get('corpus_id') or record['cohort_id']}"
            unit = str(record.get("dgp_id") or record["cohort_id"])
        groups.setdefault(top, {}).setdefault(unit, []).append(index)
    return [
        [np.asarray(members, dtype=np.int64) for _, members in sorted(units.items())]
        for _, units in sorted(groups.items())
    ]


def _program_fields(
    records: Sequence[Mapping[str, Any]],
    numerators: np.ndarray,
    denominators: np.ndarray | None,
    *,
    program_key: str,
    n_boot: int,
    seed: int,
    ci: float,
    null_value: float | None,
    transform: Any = None,
) -> dict[str, Any]:
    """The program-level fields of an aggregate: counts, interval, and (with ``null_value``) p-value."""

    clusters = _program_cluster_index(records, program_key)
    out: dict[str, Any] = {
        "programs": count_programs(records, program_key),
        "program_clusters": len(clusters),
        "program_ci_low": None,
        "program_ci_high": None,
    }
    if null_value is not None:
        out["program_p_value"] = None
    if n_boot > 0 and len(clusters) >= MIN_BOOTSTRAP_CLUSTERS:
        values = _bootstrap_ratios(numerators[None, :], None if denominators is None else denominators[None, :],
                                   clusters, n_boot=n_boot, seed=seed)[0]
        if transform is not None:
            values = transform(values)
        tail = (1.0 - ci) / 2.0
        out["program_ci_low"] = float(np.quantile(values, tail))
        out["program_ci_high"] = float(np.quantile(values, 1.0 - tail))
        if null_value is not None:
            out["program_p_value"] = bootstrap_p_value(values, null_value)
    return out


def _program_tags(record: Mapping[str, Any], program_key: str | None) -> dict[str, Any]:
    """A paired row's program fields from method ``a``'s record: its program and, for a tabular cohort,
    its spec (:func:`count_programs` counts either)."""
    if not program_key:
        return {}
    tags = {program_key: record.get(program_key)}
    if record.get(TABULAR_SPEC_KEY):
        tags[TABULAR_SPEC_KEY] = record[TABULAR_SPEC_KEY]
    return tags


def count_programs(records: Sequence[Mapping[str, Any]], program_key: str = PROGRAM_KEY) -> int:
    """Distinct programs among ``records``: record programs (``record[program_key]``) and tabular
    specs (:data:`TABULAR_SPEC_KEY`, for records without a program; a tabular cohort's cluster is
    already its spec). Designed draws name no program and count none."""

    names = set()
    for record in records:
        if record.get(program_key):
            names.add(f"program:{record[program_key]}")
        elif record.get(TABULAR_SPEC_KEY):
            names.add(f"spec:{record[TABULAR_SPEC_KEY]}")
    return len(names)


def _bootstrap_ratios(
    numerators: np.ndarray,
    denominators: np.ndarray | None,
    clusters: list[list[np.ndarray]],
    *,
    n_boot: int,
    seed: int,
) -> np.ndarray:
    """Two-stage cluster bootstrap of ratios of sums over the cohorts drawn.

    Stage 1 resamples clusters (``corpus_id``) with replacement; stage 2
    resamples draws with replacement within each drawn cluster, keeping every cohort of a draw
    together. ``numerators`` is ``(k, n)``; a replicate of row ``j`` is the sum
    of its numerators over the cohorts drawn divided by the sum of
    ``denominators[j]`` (the cohort count when ``denominators`` is ``None``).
    Every row uses the same resamples. Returns ``(k, n_boot)``. With one
    corpus this resamples draws; with one cohort per draw, cohorts. The
    aggregation functions call it only with at least
    :data:`MIN_BOOTSTRAP_CLUSTERS` clusters.
    """

    rng = np.random.default_rng(seed)
    numerators = np.atleast_2d(np.asarray(numerators, dtype=np.float64))
    if denominators is None:
        denominators = np.ones_like(numerators)
    denominators = np.atleast_2d(np.asarray(denominators, dtype=np.float64))
    draws = [draw for corpus in clusters for draw in corpus]
    draw_sum = np.stack([numerators[:, draw].sum(axis=1) for draw in draws], axis=1)
    draw_count = np.stack([denominators[:, draw].sum(axis=1) for draw in draws], axis=1)
    sizes = np.asarray([len(corpus) for corpus in clusters], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
    n_clusters, width = len(clusters), int(sizes.max())
    block = max(1, _BOOT_BLOCK_ELEMENTS // (n_clusters * width))
    slots = np.arange(width)
    ratios = np.empty((numerators.shape[0], n_boot), dtype=np.float64)
    for low in range(0, n_boot, block):
        m = min(block, n_boot - low)
        drawn = rng.integers(0, n_clusters, size=(m, n_clusters))
        size = sizes[drawn][..., None]
        picks = starts[drawn][..., None] + rng.integers(0, size, size=(m, n_clusters, width))
        keep = slots < size
        for row in range(numerators.shape[0]):
            total = np.where(keep, draw_sum[row][picks], 0.0).sum(axis=(1, 2))
            count = np.where(keep, draw_count[row][picks], 0.0).sum(axis=(1, 2))
            ratios[row, low:low + m] = total / count
    return ratios


def _bootstrap_means(
    values: np.ndarray,
    clusters: list[list[np.ndarray]],
    *,
    n_boot: int,
    seed: int,
) -> np.ndarray:
    """Two-stage cluster bootstrap of the equal-weight cohort mean (``_bootstrap_ratios``)."""

    return _bootstrap_ratios(np.asarray(values, dtype=np.float64)[None, :], None, clusters,
                             n_boot=n_boot, seed=seed)[0]


def aggregate(
    records: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    ci: float = 0.95,
    null_value: float | None = None,
    program_key: str | None = None,
) -> dict[str, Any]:
    """Equal-weight mean of ``metric`` over cohorts with a cluster-bootstrap interval.

    Cohorts where the metric is undefined (``None``) are left out and counted.
    With ``null_value``, the result also holds a two-sided bootstrap p-value
    for the mean equalling it (``p_value``, with a +1 correction). With
    ``program_key``, it also holds the program-level fields (module docstring).
    With fewer than :data:`MIN_BOOTSTRAP_CLUSTERS` clusters the interval and
    p-value are ``None``.
    """

    usable = [r for r in records if r.get(metric) is not None]
    result: dict[str, Any] = {
        "metric": metric,
        "cohorts": len(usable),
        "undefined_cohorts": len(records) - len(usable),
        "mean": None,
        "median": None,
        "ci_low": None,
        "ci_high": None,
        "clusters": 0,
        "draws": 0,
    }
    if not usable:
        return result
    values = np.asarray([float(r[metric]) for r in usable], dtype=np.float64)
    clusters = _cluster_index(usable)
    result["mean"] = float(values.mean())
    result["median"] = float(np.median(values))
    result["clusters"] = len(clusters)
    result["draws"] = sum(len(corpus) for corpus in clusters)
    if null_value is not None:
        result["p_value"] = None
    if n_boot > 0 and len(clusters) >= MIN_BOOTSTRAP_CLUSTERS:
        means = _bootstrap_means(values, clusters, n_boot=n_boot, seed=seed)
        tail = (1.0 - ci) / 2.0
        result["ci_low"] = float(np.quantile(means, tail))
        result["ci_high"] = float(np.quantile(means, 1.0 - tail))
        if null_value is not None:
            result["p_value"] = bootstrap_p_value(means, null_value)
    if program_key is not None:
        result.update(_program_fields(usable, values, None, program_key=program_key, n_boot=n_boot, seed=seed,
                                      ci=ci, null_value=null_value))
    return result


def aggregate_pooled_skill(
    records: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    ci: float = 0.95,
    null_value: float | None = None,
    program_key: str | None = None,
) -> dict[str, Any]:
    """``pooled_het_skill`` over non-null cohorts, with a cluster-bootstrap interval.

    ``1 - sum(het_sse) / sum(het_sst)`` over cohorts where both are defined
    (null cohorts and records scored before these fields existed are left out
    and counted). With ``null_value``, a two-sided bootstrap p-value as in
    :func:`aggregate`; with ``program_key``, the program-level fields.
    """

    usable = [r for r in records if r.get("het_sse") is not None and r.get("het_sst") is not None]
    result: dict[str, Any] = {
        "metric": "pooled_het_skill",
        "cohorts": len(usable),
        "undefined_cohorts": len(records) - len(usable),
        "mean": None,
        "median": None,
        "ci_low": None,
        "ci_high": None,
        "clusters": 0,
        "draws": 0,
    }
    if not usable:
        return result
    use_norm = (
        len({str(r.get("outcome_type", "binary")) for r in usable}) > 1
        or any(float(r.get("outcome_scale", 1.0)) != 1.0 for r in usable)
    ) and all(r.get("het_sse_norm") is not None and r.get("het_sst_norm") is not None for r in usable)
    sse_key = "het_sse_norm" if use_norm else "het_sse"
    sst_key = "het_sst_norm" if use_norm else "het_sst"
    sse = np.asarray([float(r[sse_key]) for r in usable], dtype=np.float64)
    sst = np.asarray([float(r[sst_key]) for r in usable], dtype=np.float64)
    clusters = _cluster_index(usable)
    result["mean"] = float(1.0 - sse.sum() / sst.sum())
    result["clusters"] = len(clusters)
    result["draws"] = sum(len(corpus) for corpus in clusters)
    if null_value is not None:
        result["p_value"] = None
    if n_boot > 0 and len(clusters) >= MIN_BOOTSTRAP_CLUSTERS:
        skills = 1.0 - _bootstrap_ratios(sse[None, :], sst[None, :], clusters, n_boot=n_boot, seed=seed)[0]
        tail = (1.0 - ci) / 2.0
        result["ci_low"] = float(np.quantile(skills, tail))
        result["ci_high"] = float(np.quantile(skills, 1.0 - tail))
        if null_value is not None:
            result["p_value"] = bootstrap_p_value(skills, null_value)
    if program_key is not None:
        result.update(_program_fields(usable, sse, sst, program_key=program_key, n_boot=n_boot, seed=seed, ci=ci,
                                      null_value=null_value, transform=lambda ratios: 1.0 - ratios))
    return result


def paired_pooled_skill_difference(
    records: Sequence[Mapping[str, Any]],
    method_a: str,
    method_b: str,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    ci: float = 0.95,
    program_key: str | None = None,
) -> dict[str, Any]:
    """``pooled_het_skill(a) - pooled_het_skill(b)`` on shared non-null cohorts, with a cluster CI.

    Both methods are scored against the same truths, so the difference is
    ``(sum sse_b - sum sse_a) / sum sst`` and is resampled jointly. With
    ``program_key``, the program-level fields (the program of method ``a``'s record).
    """

    by_method: dict[str, dict[str, Mapping[str, Any]]] = {method_a: {}, method_b: {}}
    for record in records:
        method = record.get("method")
        if method in by_method:
            by_method[method][str(record["cohort_id"])] = record
    paired = []
    shared_pairs = []
    for cohort in sorted(set(by_method[method_a]) & set(by_method[method_b])):
        a, b = by_method[method_a][cohort], by_method[method_b][cohort]
        if a.get("het_sse") is None or b.get("het_sse") is None:
            continue
        shared_pairs.append((cohort, a, b))
    use_norm = (
        len({str(a.get("outcome_type", "binary")) for _, a, _ in shared_pairs}) > 1
        or any(float(a.get("outcome_scale", 1.0)) != 1.0 for _, a, _ in shared_pairs)
    ) and all(
        a.get("het_sse_norm") is not None and b.get("het_sse_norm") is not None and a.get("het_sst_norm") is not None
        for _, a, b in shared_pairs
    )
    sse_key = "het_sse_norm" if use_norm else "het_sse"
    sst_key = "het_sst_norm" if use_norm else "het_sst"
    for cohort, a, b in shared_pairs:
        paired.append({"cohort_id": cohort, "corpus_id": a.get("corpus_id"), "dgp_id": a.get("dgp_id"),
                       "gain": float(b[sse_key]) - float(a[sse_key]), "het_sst": float(a[sst_key]),
                       **_program_tags(a, program_key)})
    result: dict[str, Any] = {
        "metric": "pooled_het_skill", "method_a": method_a, "method_b": method_b,
        "cohorts": len(paired), "mean": None, "median": None, "ci_low": None, "ci_high": None,
        "clusters": 0, "draws": 0,
    }
    if not paired:
        return result
    gain = np.asarray([r["gain"] for r in paired], dtype=np.float64)
    sst = np.asarray([r["het_sst"] for r in paired], dtype=np.float64)
    clusters = _cluster_index(paired)
    result["mean"] = float(gain.sum() / sst.sum())
    result["clusters"] = len(clusters)
    result["draws"] = sum(len(corpus) for corpus in clusters)
    result["p_value"] = None
    if n_boot > 0 and len(clusters) >= MIN_BOOTSTRAP_CLUSTERS:
        diffs = _bootstrap_ratios(gain[None, :], sst[None, :], clusters, n_boot=n_boot, seed=seed)[0]
        tail = (1.0 - ci) / 2.0
        result["ci_low"] = float(np.quantile(diffs, tail))
        result["ci_high"] = float(np.quantile(diffs, 1.0 - tail))
        result["p_value"] = bootstrap_p_value(diffs, 0.0)
    if program_key is not None:
        result.update(_program_fields(paired, gain, sst, program_key=program_key, n_boot=n_boot, seed=seed, ci=ci,
                                      null_value=0.0))
    return result


def bootstrap_p_value(means: np.ndarray, null_value: float) -> float:
    """Two-sided bootstrap p-value: twice the smaller tail mass at ``null_value``."""

    means = np.asarray(means, dtype=np.float64)
    below = (1 + int(np.sum(means <= null_value))) / (1 + means.shape[0])
    above = (1 + int(np.sum(means >= null_value))) / (1 + means.shape[0])
    return float(min(1.0, 2.0 * min(below, above)))


def holm_adjust(p_values: Mapping[str, float | None]) -> dict[str, float | None]:
    """Holm step-down adjusted p-values (``None`` entries are left out and kept as ``None``)."""

    usable = sorted((float(p), key) for key, p in p_values.items() if p is not None)
    m = len(usable)
    adjusted: dict[str, float | None] = {key: None for key in p_values}
    running = 0.0
    for rank, (p, key) in enumerate(usable):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[key] = running
    return adjusted


def paired_difference(
    records: Sequence[Mapping[str, Any]],
    method_a: str,
    method_b: str,
    metric: str,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    ci: float = 0.95,
    program_key: str | None = None,
) -> dict[str, Any]:
    """Mean per-cohort difference ``metric(a) - metric(b)`` on shared cohorts, with a cluster CI
    (and, with ``program_key``, the program-level fields)."""

    by_method: dict[str, dict[str, Mapping[str, Any]]] = {method_a: {}, method_b: {}}
    for record in records:
        method = record.get("method")
        if method in by_method:
            by_method[method][str(record["cohort_id"])] = record
    shared = sorted(set(by_method[method_a]) & set(by_method[method_b]))
    paired = []
    for cohort in shared:
        a = by_method[method_a][cohort]
        b = by_method[method_b][cohort]
        if a.get(metric) is None or b.get(metric) is None:
            continue
        paired.append(
            {
                "cohort_id": cohort,
                "corpus_id": a.get("corpus_id"),
                "dgp_id": a.get("dgp_id"),
                "difference": float(a[metric]) - float(b[metric]),
                **_program_tags(a, program_key),
            }
        )
    out = aggregate(paired, "difference", n_boot=n_boot, seed=seed, ci=ci, null_value=0.0,
                    program_key=program_key)
    out.update(method_a=method_a, method_b=method_b, metric=metric)
    return out


def summarize(
    records: Sequence[Mapping[str, Any]],
    *,
    metrics: Sequence[str] = PRIMARY_METRICS + SECONDARY_METRICS,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    program_key: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Per-method aggregates of every metric, plus collapse and null-cohort counts (and, with
    ``program_key``, each aggregate's program-level fields and the method's ``programs`` count)."""

    methods: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        methods.setdefault(str(record["method"]), []).append(record)
    summary: dict[str, dict[str, Any]] = {}
    for method in sorted(methods):
        rows = methods[method]
        clusters = _cluster_index(rows)
        entry: dict[str, Any] = {
            "cohorts": len(rows),
            "clusters": len(clusters),
            "draws": sum(len(corpus) for corpus in clusters),
            "null_cohorts": int(sum(bool(r.get("null_cohort")) for r in rows)),
            "collapsed_fraction": float(np.mean([bool(r.get("collapsed")) for r in rows])),
            "reference": method in REFERENCE_METHODS,
        }
        if program_key is not None:
            entry["programs"] = count_programs(rows, program_key)
            entry["program_clusters"] = len(_program_cluster_index(rows, program_key))
        for metric in metrics:
            if metric == "pooled_het_skill":
                if any("het_sse" in r for r in rows):
                    entry[metric] = aggregate_pooled_skill(rows, n_boot=n_boot, seed=seed, program_key=program_key)
            elif any(metric in r for r in rows):
                entry[metric] = aggregate(rows, metric, n_boot=n_boot, seed=seed, program_key=program_key)
        summary[method] = entry
    return summary


def summarize_by_outcome_type(
    records: Sequence[Mapping[str, Any]],
    *,
    metrics: Sequence[str] = PRIMARY_METRICS + SECONDARY_METRICS,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    program_key: str | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Per-outcome-type :func:`summarize` tables so binary, continuous, and survival cohorts are
    always inspectable on their native scales without cross-scale pooling."""
    by_otype: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        by_otype.setdefault(str(record.get("outcome_type", "binary")), []).append(record)
    return {
        otype: summarize(rows, metrics=metrics, n_boot=n_boot, seed=seed, program_key=program_key)
        for otype, rows in sorted(by_otype.items())
    }


def _format_aggregate(value: Mapping[str, Any] | None) -> str:
    if not value or value.get("mean") is None:
        return "—"
    text = f"{value['mean']:.4f}"
    if value.get("ci_low") is not None:
        text += f" [{value['ci_low']:.4f}, {value['ci_high']:.4f}]"
    return text


def to_markdown(
    summary: Mapping[str, Mapping[str, Any]],
    *,
    metrics: Sequence[str] = PRIMARY_METRICS,
) -> str:
    """A Markdown table of mean [95% cluster CI] per method and metric."""

    header = "| Method | Cohorts | " + " | ".join(metrics) + " |"
    rule = "|---|---:|" + "---:|" * len(metrics)
    lines = [header, rule]
    for method, entry in summary.items():
        label = f"*{method}*" if entry.get("reference") else method
        cells = [_format_aggregate(entry.get(metric)) for metric in metrics]
        lines.append(f"| {label} | {entry.get('cohorts', 0)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def restrict_rows(
    prediction: CohortPrediction, truth: CohortTruth, keep: np.ndarray
) -> tuple[CohortPrediction, CohortTruth]:
    """A cohort's prediction and truth on a subset of its query rows.

    The cohort-level ATE estimate and its target are dropped: they refer to the
    whole cohort, not to the subset.
    """

    keep = np.asarray(keep, dtype=bool).reshape(-1)
    if keep.shape != truth.true_ite.shape or prediction.cate.shape != keep.shape:
        raise ValueError("the row mask must match the cohort's query rows")

    def cut(value: np.ndarray | None) -> np.ndarray | None:
        return None if value is None else value[keep]

    sub_prediction = replace(
        prediction,
        **{name: cut(getattr(prediction, name))
           for name in ("cate", "mu0", "mu1", "mu0_sd", "mu1_sd", "prop", "cate_lo", "cate_hi")},
        ate=None, ate_lo=None, ate_hi=None,
    )
    sub_truth = replace(
        truth,
        **{name: cut(getattr(truth, name)) for name in ("true_ite", "true_y0", "true_y1", "true_prop")},
        ate_target=None,
    )
    return sub_prediction, sub_truth


def score_cohorts(
    predictions: Iterable[CohortPrediction],
    truths: Mapping[str, CohortTruth],
    *,
    include_references: bool = True,
) -> list[dict[str, Any]]:
    """Score every prediction against its cohort's truth, adding reference rows once per cohort."""

    records: list[dict[str, Any]] = []
    referenced: set[str] = set()
    for prediction in predictions:
        truth = truths[prediction.cohort_id]
        records.append(cohort_metrics(prediction, truth))
        if include_references and prediction.cohort_id not in referenced:
            referenced.add(prediction.cohort_id)
            for reference in reference_predictions(
                truth, corpus_id=prediction.corpus_id, dgp_id=prediction.dgp_id
            ):
                records.append(cohort_metrics(reference, truth))
    return records


def legacy_summary(pairs: Sequence[tuple[CohortPrediction, CohortTruth]]) -> dict[str, Any]:
    """The historical pooled metrics, exactly as earlier evaluation scripts computed them.

    ``cate_rmse``, ``risk_rmse``, ``prop_rmse``, and ``zero_cate_rmse`` pool every
    query row; ``within_r_legacy`` averages Pearson r over cohorts whose predicted
    and true CATE both vary (collapsed cohorts are dropped rather than scored as
    zero); ``pool_r`` correlates across cohorts and so mostly reflects
    between-cohort ATE differences. Kept so new results can be compared with
    earlier tables; use :func:`summarize` for reporting.
    """

    if not pairs:
        return {}
    cate = np.concatenate([p.cate for p, _ in pairs])
    tcate = np.concatenate([t.true_ite for _, t in pairs])
    within_rs: list[float] = []
    ate_errors: list[float] = []
    for prediction, truth in pairs:
        c = prediction.cate
        tc = truth.true_ite
        ate_errors.append(float(c.mean() - tc.mean()))
        if c.shape[0] > 1 and c.std() > 1e-8 and tc.std() > 1e-8:
            within_rs.append(float(np.corrcoef(c, tc)[0, 1]))
    pool_r = (
        float(np.corrcoef(cate, tcate)[0, 1])
        if cate.shape[0] > 1 and cate.std() > 1e-8 and tcate.std() > 1e-8
        else 0.0
    )
    out: dict[str, Any] = {
        "cohorts": len(pairs),
        "query_patients": int(cate.shape[0]),
        "cate_rmse": float(np.sqrt(np.mean((cate - tcate) ** 2))),
        "within_r_legacy": float(np.mean(within_rs)) if within_rs else 0.0,
        "pool_r": pool_r,
        "ate_rmse": float(np.sqrt(np.mean(np.square(ate_errors)))),
        "zero_cate_rmse": float(np.sqrt(np.mean(tcate**2))),
    }
    if all(
        p.mu0 is not None and p.mu1 is not None and t.true_y0 is not None and t.true_y1 is not None
        for p, t in pairs
    ):
        p0 = np.concatenate([p.mu0 for p, _ in pairs])
        p1 = np.concatenate([p.mu1 for p, _ in pairs])
        t0 = np.concatenate([t.true_y0 for _, t in pairs])
        t1 = np.concatenate([t.true_y1 for _, t in pairs])
        out["risk_rmse"] = float(
            np.sqrt(0.5 * (np.mean((p0 - t0) ** 2) + np.mean((p1 - t1) ** 2)))
        )
    if all(p.prop is not None and t.true_prop is not None for p, t in pairs):
        e = np.concatenate([p.prop for p, _ in pairs])
        te = np.concatenate([t.true_prop for _, t in pairs])
        out["prop_rmse"] = float(np.sqrt(np.mean((e - te) ** 2)))
    return out


def evaluate_pairs(
    pairs: Sequence[tuple[CohortPrediction, CohortTruth]],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = 0,
    include_references: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper: per-cohort records, the per-method summary, and legacy pooled keys.

    ``pairs`` may contain several methods; legacy keys are computed per method.
    """

    truths = {truth.cohort_id: truth for _, truth in pairs}
    records = score_cohorts(
        [prediction for prediction, _ in pairs], truths, include_references=include_references
    )
    by_method: dict[str, list[tuple[CohortPrediction, CohortTruth]]] = {}
    for prediction, truth in pairs:
        by_method.setdefault(prediction.method, []).append((prediction, truth))
    return {
        "records": records,
        "summary": summarize(records, n_boot=n_boot, seed=seed),
        "legacy": {method: legacy_summary(rows) for method, rows in sorted(by_method.items())},
    }


def records_to_pairs(
    records: Sequence[Mapping[str, Any]],
    *,
    method: str,
    cohort_key: str = "cohort",
    corpus_key: str | None = None,
) -> list[tuple[CohortPrediction, CohortTruth]]:
    """Convert historical evaluation dicts (``p0, p1, t0, t1, e, te`` arrays) into pairs."""

    pairs = []
    for index, record in enumerate(records):
        cohort = str(record.get(cohort_key, index))
        corpus = str(record[corpus_key]) if corpus_key and record.get(corpus_key) else None
        p0 = _as_vector(record["p0"], name="p0")
        p1 = _as_vector(record["p1"], name="p1")
        t0 = _as_vector(record["t0"], name="t0")
        t1 = _as_vector(record["t1"], name="t1")
        prediction = CohortPrediction(
            cohort_id=cohort,
            method=method,
            cate=p1 - p0,
            corpus_id=corpus,
            mu0=p0,
            mu1=p1,
            prop=record.get("e"),
        )
        truth = CohortTruth(
            cohort_id=cohort,
            true_ite=t1 - t0,
            true_y0=t0,
            true_y1=t1,
            true_prop=record.get("te"),
        )
        pairs.append((prediction, truth))
    return pairs
