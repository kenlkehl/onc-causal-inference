"""Classical CATE baselines for in-context foundation-model evaluations.

Every baseline learns from a cohort's context rows ``(X, T, Y)`` and predicts
its query rows from ``X`` alone, on the feature matrix of the methods file's
featurizer (``oci.evaluation.sealed_featurizers:text_stream``, or
``oci.evaluation.sealed_fm_methods:explicit_multimodal``, the matrix
``SparseTabularCausalPFN`` receives). Preprocessing (imputation, missingness indicators,
standardization) is fitted on context rows only. Outcomes and treatments are
binary; CATEs are risk differences.

Hyperparameters come from a frozen specification
(``benchmarks/baseline_hparams.json``); they may be changed only on the
validation tier, and the specification's SHA-256 is recorded with results.
An integer setting may instead scale with the rows a learner is fitted on:
``{"coef": c, "power": p, "min": a, "max": b}`` resolves to
``clip(round(c * n ** p), a, b)`` for a fit on ``n`` rows (``max`` is
optional), so leaf sizes can follow the context size.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import StratifiedKFold

from oci.evaluation.cate_metrics import CohortPrediction
from oci.models.causal_forest_head import summarize_doubly_robust_scores
from oci.models.elastic_net_nuisance import ElasticNetLogisticClassifier

#: Default propensity clip of the doubly robust and R-learner baselines (``propensity_clip``).
PROPENSITY_CLIP = (0.02, 0.98)
DEFAULT_SPEC_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "baseline_hparams.json"


# ---------------------------------------------------------------------------
# Context-only preprocessing
# ---------------------------------------------------------------------------
#: Version of :class:`ContextPreprocessor`'s output, recorded in every baseline suite's identity.
#: ``context_preprocessor_v2``: missingness indicators for every column whose missingness varies over
#: the context rows (whatever its observed values), in the original column order, and one all-zero
#: column (intercept-only learners) when no value or indicator column remains. The first version
#: added indicators only for value columns that vary and returned zero columns in that case.
PREPROCESSING_VERSION = "context_preprocessor_v2"


@dataclass
class ContextPreprocessor:
    """Mean-impute, add missingness indicators, and standardize using context rows only.

    Value columns are kept when at least two context values are observed and they
    vary; kept values are standardized with the context mean and standard
    deviation and clipped to ``[-clip, clip]``. Missingness indicators are chosen
    separately: one for every input column whose missingness varies over the
    context rows, whether or not its observed values vary (a column observed with a
    single value still carries its missingness pattern). ``indicator_cols_`` holds
    their indices in the original feature space, and each indicator is
    standardized with its context rate. When neither a value column nor an
    indicator remains, :meth:`transform` returns one all-zero column
    (``intercept_only_``), so every learner fits an intercept-only model.
    """

    clip: float = 10.0
    keep_: np.ndarray | None = field(default=None, init=False)
    mean_: np.ndarray | None = field(default=None, init=False)
    sd_: np.ndarray | None = field(default=None, init=False)
    indicator_cols_: np.ndarray | None = field(default=None, init=False)
    indicator_mean_: np.ndarray | None = field(default=None, init=False)
    indicator_sd_: np.ndarray | None = field(default=None, init=False)
    n_features_in_: int | None = field(default=None, init=False)
    intercept_only_: bool = field(default=False, init=False)

    def fit(self, X: np.ndarray) -> "ContextPreprocessor":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("feature matrix must be two-dimensional")
        if X.shape[0] == 0:
            raise ValueError("cannot fit the preprocessor on zero context rows")
        observed = np.isfinite(X)
        counts = observed.sum(axis=0)
        filled = np.where(observed, X, 0.0)
        mean = filled.sum(axis=0) / np.maximum(counts, 1)
        centered = np.where(observed, X - mean, 0.0)
        var = (centered**2).sum(axis=0) / np.maximum(counts, 1)
        keep = (counts >= 2) & (var > 1e-12)
        self.keep_ = np.flatnonzero(keep)
        self.mean_ = mean[keep]
        self.sd_ = np.sqrt(var[keep])
        rate = (~observed).mean(axis=0)
        ind_sd = np.sqrt(rate * (1.0 - rate))
        usable = ind_sd > 1e-12
        self.indicator_cols_ = np.flatnonzero(usable)
        self.indicator_mean_ = rate[usable]
        self.indicator_sd_ = ind_sd[usable]
        self.n_features_in_ = int(X.shape[1])
        self.intercept_only_ = not (self.keep_.size or self.indicator_cols_.size)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.keep_ is None:
            raise RuntimeError("ContextPreprocessor must be fitted first")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"expected a two-dimensional matrix with {self.n_features_in_} columns, "
                             f"got shape {X.shape}")
        if self.intercept_only_:
            return np.zeros((X.shape[0], 1))
        kept = X[:, self.keep_]
        observed = np.isfinite(kept)
        values = np.where(observed, (np.where(observed, kept, 0.0) - self.mean_) / self.sd_, 0.0)
        values = np.clip(values, -self.clip, self.clip)
        missing = (~np.isfinite(X[:, self.indicator_cols_])).astype(np.float64)
        indicators = (missing - self.indicator_mean_) / self.indicator_sd_
        return np.hstack([values, indicators]) if indicators.size else values

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


# ---------------------------------------------------------------------------
# Learner factories
# ---------------------------------------------------------------------------
class _ConstantClassifier:
    """Smoothed constant probability, used when an arm has a single outcome class."""

    def __init__(self, y: np.ndarray) -> None:
        self.p = float((np.sum(y) + 0.5) / (len(y) + 1.0))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = np.full(X.shape[0], self.p)
        return np.column_stack([1.0 - p, p])


class _ConstantRegressor:
    """Weighted constant prediction, used when a continuous/survival arm has tiny N or zero variance."""

    def __init__(self, y: np.ndarray, sample_weight: np.ndarray | None = None) -> None:
        y_arr = np.asarray(y, dtype=np.float64)
        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=np.float64)
            w_sum = float(np.sum(w))
            self.value_ = float(np.sum(w * y_arr) / w_sum) if w_sum > 1e-12 else float(np.mean(y_arr))
        else:
            self.value_ = float(np.mean(y_arr))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.value_, dtype=np.float64)


_SCALED_KEYS = frozenset({"coef", "power", "min", "max"})


def is_scaled(value: Any) -> bool:
    """Whether a setting is a row-scaled integer (``{"coef", "power", "min"[, "max"]}``)."""

    return isinstance(value, Mapping) and {"coef", "power", "min"} <= set(value) <= _SCALED_KEYS


def resolve_params(params: Mapping[str, Any], n: int) -> dict[str, Any]:
    """``params`` with every row-scaled setting resolved for a fit on ``n`` rows."""

    out: dict[str, Any] = {}
    for key, value in params.items():
        if is_scaled(value):
            size = int(round(float(value["coef"]) * float(n) ** float(value["power"])))
            size = max(int(value["min"]), size)
            if value.get("max") is not None:
                size = min(int(value["max"]), size)
            out[key] = size
        elif isinstance(value, Mapping):
            raise ValueError(f"setting {key!r} is a mapping but not a row-scaled integer: {dict(value)!r}")
        else:
            out[key] = value
    return out


def _classifier_factory(kind: str, params: Mapping[str, Any], seed: int) -> Callable[[int], Any]:
    """``factory(n)``: a fresh classifier with row-scaled settings resolved for ``n`` training rows."""

    if kind == "enet":
        return lambda n: ElasticNetLogisticClassifier(random_state=seed, **resolve_params(params, n))
    if kind == "hgb":
        return lambda n: HistGradientBoostingClassifier(random_state=seed, **resolve_params(params, n))
    raise ValueError(f"unknown nuisance learner {kind!r}")


def _regressor_factory(kind: str, params: Mapping[str, Any], seed: int) -> Callable[[int], Any]:
    if kind == "enet":
        return lambda n: ElasticNetCV(random_state=seed, **resolve_params(params, n))
    if kind == "hgb":
        return lambda n: HistGradientBoostingRegressor(random_state=seed, **resolve_params(params, n))
    raise ValueError(f"unknown final learner {kind!r}")


def _nuisance_regressor_factory(kind: str, params: Mapping[str, Any], seed: int) -> Callable[[int], Any]:
    """Adapt nuisance learner settings (designed for classifiers) to a continuous/survival regressor."""
    if kind == "enet":
        def _make(n: int) -> Any:
            resolved = resolve_params(params, n)
            l1 = resolved.get("l1_ratio", 0.8)
            cv = int(resolved.get("cv_folds", resolved.get("cv", 3)))
            max_iter = int(resolved.get("max_iter", 2000))
            tol = float(resolved.get("tolerance", resolved.get("tol", 1e-3)))
            n_alphas = int(resolved.get("n_alphas", resolved.get("regularization_grid_size", 16)))
            return ElasticNetCV(
                l1_ratio=l1,
                cv=max(2, min(cv, max(2, n // 3))),
                n_alphas=max(5, n_alphas),
                max_iter=max_iter,
                tol=tol,
                random_state=seed,
                n_jobs=1,
            )
        return _make
    if kind == "hgb":
        return lambda n: HistGradientBoostingRegressor(random_state=seed, **resolve_params(params, n))
    raise ValueError(f"unknown nuisance learner {kind!r}")


def _fit_regression(
    factory: Callable[[int], Any],
    X: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> Any:
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.size == 0:
        raise ValueError("cannot fit a regression model on zero rows")
    if y_arr.size < 4 or float(np.std(y_arr)) < 1e-12:
        return _ConstantRegressor(y_arr, sample_weight)
    model = factory(y_arr.size)
    params = model.get_params() if hasattr(model, "get_params") else {}
    if params.get("early_stopping") is True:
        if int(np.ceil(float(params.get("validation_fraction") or 0.1) * y_arr.size)) < 2:
            model.set_params(early_stopping=False)
    if isinstance(model, ElasticNetCV):
        cv_val = int(params.get("cv") or 3)
        if cv_val > y_arr.size:
            model.set_params(cv=max(2, y_arr.size))
    if sample_weight is not None:
        return model.fit(X, y_arr, sample_weight=np.asarray(sample_weight, dtype=np.float64))
    return model.fit(X, y_arr)


def _cox_1step_pseudo(time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(z_cox, weights, H_na)`` for 1-step Cox IRLS partial-likelihood regression."""
    from oci.tabular_pfn.outcomes import breslow_baseline_curve

    t_arr = np.asarray(time, dtype=np.float64).reshape(-1)
    ev_arr = np.asarray(event, dtype=np.float64).reshape(-1)
    ev_times, cum_h0 = breslow_baseline_curve(t_arr, ev_arr, np.zeros_like(t_arr))
    if len(ev_times) == 0:
        H_na = np.full_like(t_arr, 0.5)
    else:
        idx = np.searchsorted(ev_times, t_arr, side="right") - 1
        H_na = np.where(idx >= 0, cum_h0[np.clip(idx, 0, len(cum_h0) - 1)], 0.0)
    w = np.clip(H_na, 0.05, 15.0)
    z_cox = np.clip((ev_arr - H_na) / w, -5.0, 5.0)
    return z_cox, w, H_na


def _cox_arm_centers(t: np.ndarray, time: np.ndarray, event: np.ndarray) -> tuple[float, float]:
    """Smoothed Nelson-Aalen arm log-hazard rates centered to the observed-arm mean."""
    _, _, H_na = _cox_1step_pseudo(time, event)
    ev = np.asarray(event, dtype=np.float64)
    rates = []
    for arm in (0, 1):
        m = t == arm
        rates.append(float(np.log((ev[m].sum() + 0.5) / (H_na[m].sum() + 0.5))))
    obs = np.where(t > 0.5, rates[1], rates[0])
    shift = float(obs.mean())
    return rates[0] - shift, rates[1] - shift


def _fit_probability(factory: Callable[[int], Any], X: np.ndarray, y: np.ndarray) -> Any:
    y = np.asarray(y, dtype=int)
    if y.size == 0:
        raise ValueError("cannot fit a nuisance model on zero rows")
    if np.unique(y).size < 2 or min(np.sum(y), np.sum(1 - y)) < 2:
        return _ConstantClassifier(y)
    model = factory(y.size)
    params = model.get_params() if hasattr(model, "get_params") else {}
    if params.get("early_stopping") is True:
        # A stratified validation split needs at least one row of each class.
        if int(np.ceil(float(params.get("validation_fraction") or 0.1) * y.size)) < 2:
            model.set_params(early_stopping=False)
    return model.fit(X, y)


def _proba(model: Any, X: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict_proba(X), dtype=np.float64)[:, 1]


def _folds(
    t: np.ndarray,
    y: np.ndarray,
    k: int,
    seed: int,
    *,
    outcome_type: str = "binary",
    event: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if outcome_type == "survival":
        ev = np.ones_like(y) if event is None else np.asarray(event, dtype=np.float64)
        strata = 2 * np.asarray(t, dtype=int) + (ev > 0.5).astype(int)
    elif outcome_type == "continuous":
        med = float(np.median(y))
        strata = 2 * np.asarray(t, dtype=int) + (y > med).astype(int)
    else:
        strata = 2 * np.asarray(t, dtype=int) + np.asarray(y, dtype=int)
    smallest = np.bincount(strata, minlength=4)
    smallest = smallest[smallest > 0].min()
    n_splits = int(max(2, min(k, smallest)))
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros_like(strata), strata))


def _crossfit_nuisances(
    X: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    factory: Callable[[int], Any],
    *,
    folds: int,
    seed: int,
    arm_models: bool,
    clip: tuple[float, float] = PROPENSITY_CLIP,
    outcome_type: str = "binary",
    event: np.ndarray | None = None,
    reg_factory: Callable[[int], Any] | None = None,
) -> dict[str, np.ndarray]:
    """Out-of-fold e(x) clipped to ``clip``, and either m(x) = E[Y|x] or per-arm mu0(x), mu1(x)."""

    n = X.shape[0]
    e = np.empty(n)
    m = np.empty(n)
    mu0 = np.empty(n)
    mu1 = np.empty(n)
    for train, held in _folds(t, y, folds, seed, outcome_type=outcome_type, event=event):
        e[held] = _proba(_fit_probability(factory, X[train], t[train]), X[held])
        if outcome_type == "binary":
            if arm_models:
                for arm, target in ((0, mu0), (1, mu1)):
                    rows = train[t[train] == arm]
                    target[held] = _proba(_fit_probability(factory, X[rows], y[rows]), X[held])
            else:
                m[held] = _proba(_fit_probability(factory, X[train], y[train]), X[held])
        elif outcome_type == "continuous":
            assert reg_factory is not None
            if arm_models:
                for arm, target in ((0, mu0), (1, mu1)):
                    rows = train[t[train] == arm]
                    target[held] = np.asarray(_fit_regression(reg_factory, X[rows], y[rows]).predict(X[held]), dtype=np.float64)
            else:
                m[held] = np.asarray(_fit_regression(reg_factory, X[train], y[train]).predict(X[held]), dtype=np.float64)
        else:
            assert reg_factory is not None and event is not None
            z_tr, w_tr, _ = _cox_1step_pseudo(y[train], event[train])
            if arm_models:
                for arm, target in ((0, mu0), (1, mu1)):
                    arm_mask = t[train] == arm
                    rows = train[arm_mask]
                    pred = _fit_regression(reg_factory, X[rows], z_tr[arm_mask], sample_weight=w_tr[arm_mask]).predict(X[held])
                    target[held] = np.clip(np.asarray(pred, dtype=np.float64), -5.5, 5.5)
            else:
                pred = _fit_regression(reg_factory, X[train], z_tr, sample_weight=w_tr).predict(X[held])
                m[held] = np.clip(np.asarray(pred, dtype=np.float64), -5.5, 5.5)
    e = np.clip(e, *clip)
    out = {"e": e}
    if arm_models:
        out.update(mu0=mu0, mu1=mu1)
    else:
        out["m"] = m
    return out


def _aipw_scores(
    t: np.ndarray, y: np.ndarray, e: np.ndarray, mu0: np.ndarray, mu1: np.ndarray
) -> np.ndarray:
    return mu1 - mu0 + t * (y - mu1) / e - (1.0 - t) * (y - mu0) / (1.0 - e)


def _clip_bounds(value: Any) -> tuple[float, float]:
    lo, hi = (float(v) for v in value)
    if not 0.0 < lo < 0.5 < hi < 1.0:
        raise ValueError(f"propensity_clip must satisfy 0 < low < 0.5 < high < 1, got {value!r}")
    return lo, hi


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
class CateBaseline(Protocol):
    """A classical CATE method fitted on context rows and evaluated on query rows."""

    name: str

    def fit(self, X: np.ndarray, t: np.ndarray, y: np.ndarray, *, seed: int) -> "CateBaseline":
        ...

    def predict(self, X: np.ndarray) -> dict[str, Any]:
        ...


def _validate_context(
    X: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    *,
    outcome_type: str = "binary",
    event: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    X = np.asarray(X, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or X.shape[0] != t.shape[0] or t.shape != y.shape:
        raise ValueError("context X, t, and y must be aligned")
    if not set(np.unique(t)).issubset({0.0, 1.0}):
        raise ValueError("treatment and outcome must be binary")
    if np.unique(t).size < 2:
        raise ValueError("context must contain both treatment arms")
    otype = str(outcome_type)
    if otype == "binary":
        if not set(np.unique(y)).issubset({0.0, 1.0}):
            raise ValueError("treatment and outcome must be binary")
        return X, t, y, None
    if otype == "continuous":
        if not np.all(np.isfinite(y)):
            raise ValueError("continuous outcome must be finite")
        return X, t, y, None
    if otype == "survival":
        if event is None:
            raise ValueError("survival outcome requires event indicator")
        ev = np.asarray(event, dtype=np.float64).reshape(-1)
        if ev.shape != y.shape:
            raise ValueError("context event must align with y")
        if not np.all(np.isfinite(y)) or not np.all(y > 0.0):
            raise ValueError("survival follow-up times must be strictly positive and finite")
        if not set(np.unique(ev)).issubset({0.0, 1.0}):
            raise ValueError("survival event indicator must be binary")
        return X, t, y, ev
    raise ValueError(f"unsupported outcome_type {outcome_type!r}")


@dataclass
class ArmMean:
    """Difference of smoothed arm event rates (binary), arm means (continuous), or Cox log-hazards (survival)."""

    name: str = "arm_mean"

    def fit(self, X, t, y, *, seed: int = 0, outcome_type: str = "binary", event: np.ndarray | None = None) -> "ArmMean":
        _, t, y, ev = _validate_context(X, t, y, outcome_type=outcome_type, event=event)
        self.outcome_type_ = str(outcome_type)
        if self.outcome_type_ == "binary":
            self.rate0_ = float((y[t == 0].sum() + 0.5) / ((t == 0).sum() + 1.0))
            self.rate1_ = float((y[t == 1].sum() + 0.5) / ((t == 1).sum() + 1.0))
        elif self.outcome_type_ == "continuous":
            self.rate0_ = float(np.mean(y[t == 0]))
            self.rate1_ = float(np.mean(y[t == 1]))
        else:
            assert ev is not None
            self.rate0_, self.rate1_ = _cox_arm_centers(t, y, ev)
        self.prop_ = float(t.mean())
        return self

    def predict(self, X) -> dict[str, Any]:
        n = np.asarray(X).shape[0]
        return {
            "cate": np.full(n, self.rate1_ - self.rate0_),
            "mu0": np.full(n, self.rate0_),
            "mu1": np.full(n, self.rate1_),
            "prop": np.full(n, self.prop_),
        }


@dataclass
class AIPWConstant:
    """A constant CATE equal to the cross-fitted AIPW / orthogonal Cox ATE of the context rows, with its CI."""

    nuisance: str = "enet"
    nuisance_params: Mapping[str, Any] = field(default_factory=dict)
    folds: int = 5
    propensity_clip: tuple[float, float] = PROPENSITY_CLIP
    name: str = "aipw_constant"

    def fit(self, X, t, y, *, seed: int = 0, outcome_type: str = "binary", event: np.ndarray | None = None) -> "AIPWConstant":
        X, t, y, ev = _validate_context(X, t, y, outcome_type=outcome_type, event=event)
        self.outcome_type_ = str(outcome_type)
        Z = ContextPreprocessor().fit_transform(X)
        factory = _classifier_factory(self.nuisance, self.nuisance_params, seed)
        reg_factory = (
            None
            if self.outcome_type_ == "binary"
            else _nuisance_regressor_factory(self.nuisance, self.nuisance_params, seed)
        )
        nuis = _crossfit_nuisances(
            Z, t, y, factory, folds=self.folds, seed=seed, arm_models=True,
            clip=_clip_bounds(self.propensity_clip),
            outcome_type=self.outcome_type_, event=ev, reg_factory=reg_factory,
        )
        if self.outcome_type_ == "survival":
            from oci.evaluation.pfn_inference import cox_orthogonal_scores

            assert ev is not None
            scores = cox_orthogonal_scores(
                y, ev, t, nuis["mu0"], nuis["mu1"], nuis["e"], clip=_clip_bounds(self.propensity_clip)
            )
        else:
            scores = _aipw_scores(t, y, nuis["e"], nuis["mu0"], nuis["mu1"])
        self.summary_ = summarize_doubly_robust_scores(scores)
        return self

    def predict(self, X) -> dict[str, Any]:
        n = np.asarray(X).shape[0]
        s = self.summary_
        otype = getattr(self, "outcome_type_", "binary")
        if otype == "binary":
            # A risk difference lies in [-1, 1]; tiny contexts can push the AIPW mean outside it.
            ate = float(np.clip(s["ate"], -1.0, 1.0))
            lo = float(np.clip(s["ate_ci_lower"], -1.0, 1.0))
            hi = float(np.clip(s["ate_ci_upper"], -1.0, 1.0))
        elif otype == "survival":
            ate = float(np.clip(s["ate"], -5.5, 5.5))
            lo = float(np.clip(s["ate_ci_lower"], -5.5, 5.5))
            hi = float(np.clip(s["ate_ci_upper"], -5.5, 5.5))
        else:
            ate = float(s["ate"])
            lo = float(s["ate_ci_lower"])
            hi = float(s["ate_ci_upper"])
        return {
            "cate": np.full(n, ate),
            "ate": ate,
            "ate_lo": lo,
            "ate_hi": hi,
        }


@dataclass
class TLearner:
    """Separate outcome models per arm; CATE = mu1(x) - mu0(x)."""

    nuisance: str = "enet"
    nuisance_params: Mapping[str, Any] = field(default_factory=dict)
    name: str = "t_learner"

    def fit(self, X, t, y, *, seed: int = 0, outcome_type: str = "binary", event: np.ndarray | None = None) -> "TLearner":
        X, t, y, ev = _validate_context(X, t, y, outcome_type=outcome_type, event=event)
        self.outcome_type_ = str(outcome_type)
        self.pre_ = ContextPreprocessor().fit(X)
        Z = self.pre_.transform(X)
        factory = _classifier_factory(self.nuisance, self.nuisance_params, seed)
        self.e_ = _fit_probability(factory, Z, t)
        if self.outcome_type_ == "binary":
            self.m0_ = _fit_probability(factory, Z[t == 0], y[t == 0])
            self.m1_ = _fit_probability(factory, Z[t == 1], y[t == 1])
        elif self.outcome_type_ == "continuous":
            rf = _nuisance_regressor_factory(self.nuisance, self.nuisance_params, seed)
            self.m0_ = _fit_regression(rf, Z[t == 0], y[t == 0])
            self.m1_ = _fit_regression(rf, Z[t == 1], y[t == 1])
        else:
            assert ev is not None
            rf = _nuisance_regressor_factory(self.nuisance, self.nuisance_params, seed)
            z_cox, w_cox, _ = _cox_1step_pseudo(y, ev)
            self.m0_ = _fit_regression(rf, Z[t == 0], z_cox[t == 0], sample_weight=w_cox[t == 0])
            self.m1_ = _fit_regression(rf, Z[t == 1], z_cox[t == 1], sample_weight=w_cox[t == 1])
        return self

    def predict(self, X) -> dict[str, Any]:
        Z = self.pre_.transform(X)
        otype = getattr(self, "outcome_type_", "binary")
        if otype == "binary":
            mu0 = _proba(self.m0_, Z)
            mu1 = _proba(self.m1_, Z)
        elif otype == "continuous":
            mu0 = np.asarray(self.m0_.predict(Z), dtype=np.float64)
            mu1 = np.asarray(self.m1_.predict(Z), dtype=np.float64)
        else:
            mu0 = np.clip(np.asarray(self.m0_.predict(Z), dtype=np.float64), -5.5, 5.5)
            mu1 = np.clip(np.asarray(self.m1_.predict(Z), dtype=np.float64), -5.5, 5.5)
        return {"cate": mu1 - mu0, "mu0": mu0, "mu1": mu1, "prop": _proba(self.e_, Z)}


@dataclass
class RLearner:
    """Robinson R-learner: cross-fitted e(x), m(x); weighted regression of the residual ratio."""

    nuisance: str = "enet"
    final: str = "enet"
    nuisance_params: Mapping[str, Any] = field(default_factory=dict)
    final_params: Mapping[str, Any] = field(default_factory=dict)
    folds: int = 5
    propensity_clip: tuple[float, float] = PROPENSITY_CLIP
    name: str = "r_learner"

    def fit(self, X, t, y, *, seed: int = 0, outcome_type: str = "binary", event: np.ndarray | None = None) -> "RLearner":
        X, t, y, ev = _validate_context(X, t, y, outcome_type=outcome_type, event=event)
        self.outcome_type_ = str(outcome_type)
        self.pre_ = ContextPreprocessor().fit(X)
        Z = self.pre_.transform(X)
        factory = _classifier_factory(self.nuisance, self.nuisance_params, seed)
        reg_factory = (
            None
            if self.outcome_type_ == "binary"
            else _nuisance_regressor_factory(self.nuisance, self.nuisance_params, seed)
        )
        nuis = _crossfit_nuisances(
            Z, t, y, factory, folds=self.folds, seed=seed, arm_models=False,
            clip=_clip_bounds(self.propensity_clip),
            outcome_type=self.outcome_type_, event=ev, reg_factory=reg_factory,
        )
        t_res = t - nuis["e"]
        if self.outcome_type_ == "survival":
            from oci.tabular_pfn.outcomes import breslow_baseline_curve

            assert ev is not None
            m_c = nuis["m"] - float(np.mean(nuis["m"]))
            ev_times, cum_h0 = breslow_baseline_curve(y, ev, m_c)
            if len(ev_times) > 0:
                idx = np.searchsorted(ev_times, y, side="right") - 1
                H0 = np.where(idx >= 0, cum_h0[np.clip(idx, 0, len(cum_h0) - 1)], 0.0)
            else:
                H0 = np.full_like(y, 0.5)
            expected = H0 * np.exp(np.clip(m_c, -15.0, 15.0))
            w_cox = np.clip(expected, 0.05, 15.0)
            y_res = (ev - expected) / w_cox
            weight = w_cox * (t_res**2)
            pseudo = np.clip(y_res / t_res, -15.0, 15.0)
        else:
            y_res = y - nuis["m"]
            weight = t_res**2
            pseudo = y_res / t_res
        self.tau_ = _fit_regression(
            _regressor_factory(self.final, self.final_params, seed),
            Z, pseudo, sample_weight=weight,
        )
        self.e_ = _fit_probability(factory, Z, t)
        return self

    def predict(self, X) -> dict[str, Any]:
        Z = self.pre_.transform(X)
        raw = np.asarray(self.tau_.predict(Z), dtype=np.float64)
        otype = getattr(self, "outcome_type_", "binary")
        if otype == "binary":
            cate = np.clip(raw, -1.0, 1.0)
        elif otype == "survival":
            cate = np.clip(raw, -5.5, 5.5)
        else:
            cate = raw
        return {"cate": cate, "prop": _proba(self.e_, Z)}


@dataclass
class DRLearner:
    """DR-learner: regress cross-fitted AIPW / orthogonal Cox pseudo-outcomes on x; also reports ATE."""

    nuisance: str = "enet"
    final: str = "enet"
    nuisance_params: Mapping[str, Any] = field(default_factory=dict)
    final_params: Mapping[str, Any] = field(default_factory=dict)
    folds: int = 5
    propensity_clip: tuple[float, float] = PROPENSITY_CLIP
    name: str = "dr_learner"

    def fit(self, X, t, y, *, seed: int = 0, outcome_type: str = "binary", event: np.ndarray | None = None) -> "DRLearner":
        X, t, y, ev = _validate_context(X, t, y, outcome_type=outcome_type, event=event)
        self.outcome_type_ = str(outcome_type)
        self.pre_ = ContextPreprocessor().fit(X)
        Z = self.pre_.transform(X)
        factory = _classifier_factory(self.nuisance, self.nuisance_params, seed)
        reg_factory = (
            None
            if self.outcome_type_ == "binary"
            else _nuisance_regressor_factory(self.nuisance, self.nuisance_params, seed)
        )
        nuis = _crossfit_nuisances(
            Z, t, y, factory, folds=self.folds, seed=seed, arm_models=True,
            clip=_clip_bounds(self.propensity_clip),
            outcome_type=self.outcome_type_, event=ev, reg_factory=reg_factory,
        )
        if self.outcome_type_ == "survival":
            from oci.evaluation.pfn_inference import cox_orthogonal_scores

            assert ev is not None
            psi = cox_orthogonal_scores(
                y, ev, t, nuis["mu0"], nuis["mu1"], nuis["e"], clip=_clip_bounds(self.propensity_clip)
            )
            psi_fit = np.clip(psi, -15.0, 15.0)
        else:
            psi = _aipw_scores(t, y, nuis["e"], nuis["mu0"], nuis["mu1"])
            psi_fit = psi
        self.summary_ = summarize_doubly_robust_scores(psi)
        self.tau_ = _fit_regression(_regressor_factory(self.final, self.final_params, seed), Z, psi_fit)
        self.e_ = _fit_probability(factory, Z, t)
        if self.outcome_type_ == "binary":
            self.m0_ = _fit_probability(factory, Z[t == 0], y[t == 0])
            self.m1_ = _fit_probability(factory, Z[t == 1], y[t == 1])
        elif self.outcome_type_ == "continuous":
            assert reg_factory is not None
            self.m0_ = _fit_regression(reg_factory, Z[t == 0], y[t == 0])
            self.m1_ = _fit_regression(reg_factory, Z[t == 1], y[t == 1])
        else:
            assert reg_factory is not None and ev is not None
            z_cox, w_cox, _ = _cox_1step_pseudo(y, ev)
            self.m0_ = _fit_regression(reg_factory, Z[t == 0], z_cox[t == 0], sample_weight=w_cox[t == 0])
            self.m1_ = _fit_regression(reg_factory, Z[t == 1], z_cox[t == 1], sample_weight=w_cox[t == 1])
        return self

    def predict(self, X) -> dict[str, Any]:
        Z = self.pre_.transform(X)
        s = self.summary_
        otype = getattr(self, "outcome_type_", "binary")
        raw = np.asarray(self.tau_.predict(Z), dtype=np.float64)
        if otype == "binary":
            cate = np.clip(raw, -1.0, 1.0)
            mu0 = _proba(self.m0_, Z)
            mu1 = _proba(self.m1_, Z)
        elif otype == "continuous":
            cate = raw
            mu0 = np.asarray(self.m0_.predict(Z), dtype=np.float64)
            mu1 = np.asarray(self.m1_.predict(Z), dtype=np.float64)
        else:
            cate = np.clip(raw, -5.5, 5.5)
            mu0 = np.clip(np.asarray(self.m0_.predict(Z), dtype=np.float64), -5.5, 5.5)
            mu1 = np.clip(np.asarray(self.m1_.predict(Z), dtype=np.float64), -5.5, 5.5)
        return {
            "cate": cate,
            "mu0": mu0,
            "mu1": mu1,
            "prop": _proba(self.e_, Z),
            "ate": s["ate"],
            "ate_lo": s["ate_ci_lower"],
            "ate_hi": s["ate_ci_upper"],
        }


@dataclass
class CausalForest:
    """EconML CausalForestDML with elastic-net nuisances (``CausalForestHead``).

    The forest is grown serially (``n_jobs=1``): threaded tree fitting adds the
    trees' contributions in a varying order, so its predictions differ from run
    to run in the last bits. Evaluations parallelize over cohorts instead.
    """

    forest_params: Mapping[str, Any] = field(default_factory=dict)
    name: str = "causal_forest"

    def fit(self, X, t, y, *, seed: int = 0, outcome_type: str = "binary", event: np.ndarray | None = None) -> "CausalForest":
        from oci.models.causal_forest_head import CausalForestHead

        X, t, y, ev = _validate_context(X, t, y, outcome_type=outcome_type, event=event)
        self.outcome_type_ = str(outcome_type)
        self.pre_ = ContextPreprocessor().fit(X)
        Z = self.pre_.transform(X)
        params = resolve_params(self.forest_params, Z.shape[0])
        if "n_jobs" in params:
            raise ValueError("causal_forest: n_jobs is fixed at 1 so that predictions are reproducible")
        if self.outcome_type_ == "survival":
            assert ev is not None
            y_fit, _, _ = _cox_1step_pseudo(y, ev)
            cf_otype = "continuous"
        else:
            y_fit = y
            cf_otype = self.outcome_type_
        self.head_ = CausalForestHead(random_state=seed, outcome_type=cf_otype, n_jobs=1, **params).fit(Z, t, y_fit)
        self.ate_ = self.head_.training_doubly_robust_ate()
        return self

    def predict(self, X) -> dict[str, Any]:
        Z = self.pre_.transform(X)
        pred = self.head_.predict(Z, return_ci=True)
        e_hat, _ = self.head_.nuisance_predictions(Z)
        out = {
            "cate": np.asarray(pred["tau_pred"], dtype=np.float64),
            "prop": np.clip(e_hat, *PROPENSITY_CLIP),
            "ate": self.ate_["ate"],
            "ate_lo": self.ate_["ate_ci_lower"],
            "ate_hi": self.ate_["ate_ci_upper"],
        }
        if "tau_lower" in pred and "tau_upper" in pred:
            out["cate_lo"] = np.asarray(pred["tau_lower"], dtype=np.float64)
            out["cate_hi"] = np.asarray(pred["tau_upper"], dtype=np.float64)
        return out


# ---------------------------------------------------------------------------
# Specification and cohort helpers
# ---------------------------------------------------------------------------
_BASELINE_TYPES: dict[str, type] = {
    "arm_mean": ArmMean,
    "aipw_constant": AIPWConstant,
    "t_learner": TLearner,
    "r_learner": RLearner,
    "dr_learner": DRLearner,
    "causal_forest": CausalForest,
}


def load_baseline_spec(path: str | Path = DEFAULT_SPEC_PATH) -> tuple[dict[str, Any], str]:
    """Read a baseline specification and return it with the SHA-256 of its bytes."""

    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def build_baselines(spec: Mapping[str, Any]) -> list[CateBaseline]:
    """Instantiate the baselines listed in ``spec["baselines"]``.

    Each entry has ``name`` (the method label), ``type`` (one of
    ``arm_mean``, ``aipw_constant``, ``t_learner``, ``r_learner``,
    ``dr_learner``, ``causal_forest``), and type-specific settings
    (``propensity_clip``, a ``[low, high]`` pair, for ``aipw_constant``,
    ``r_learner``, and ``dr_learner``). Named parameter blocks under
    ``spec["learners"]`` may be referenced by ``nuisance_params``,
    ``final_params``, or ``forest_params`` strings. Integer settings may be
    row-scaled (``resolve_params``).
    """

    learners = spec.get("learners", {})
    baselines: list[CateBaseline] = []
    for entry in spec["baselines"]:
        entry = dict(entry)
        kind = entry.pop("type")
        if kind not in _BASELINE_TYPES:
            raise ValueError(f"unknown baseline type {kind!r}")
        for key in ("nuisance_params", "final_params", "forest_params"):
            if isinstance(entry.get(key), str):
                entry[key] = dict(learners[entry[key]])
            if key in entry:
                resolve_params(entry[key], 100)  # reject malformed row-scaled settings now
        baselines.append(_BASELINE_TYPES[kind](**entry))
    return baselines


#: Share of the fit rows each causal-forest tree subsamples (EconML ``CausalForestDML``'s
#: ``max_samples`` default, which ``CausalForestHead`` keeps); an honest tree splits on half
#: of its subsample and estimates leaf effects on the other half.
FOREST_MAX_SAMPLES = 0.45


def _hgb_split_rows(params: Mapping[str, Any], rows: int, *, classifier: bool) -> tuple[int, int]:
    """``(training rows, min_samples_leaf)`` of a gradient-boosting fit on ``rows`` rows.

    Early stopping (``early_stopping`` true, or ``"auto"`` above 10,000 rows) holds out
    ``ceil(validation_fraction * rows)`` rows; a classifier whose holdout would have fewer
    than two rows fits without it (``_fit_probability``)."""

    resolved = resolve_params(params, rows)
    leaf = int(resolved.get("min_samples_leaf", 20))
    stopping = resolved.get("early_stopping", "auto")
    if stopping == "auto":
        stopping = rows > 10_000
    holdout = int(np.ceil(float(resolved.get("validation_fraction") or 0.1) * rows)) if stopping else 0
    if classifier and holdout < 2:
        holdout = 0
    return rows - holdout, leaf


def split_feasibility(spec: Mapping[str, Any], sizes: Sequence[int]) -> list[dict[str, Any]]:
    """Whether each tree-based stage of each baseline can make a single split, per context size.

    A split needs ``2 * min_samples_leaf`` rows (row-scaled settings resolved as in
    fitting): for the causal forest, rows of the split half of each honest tree's
    subsample (``floor(FOREST_MAX_SAMPLES * n) // 2``, the whole subsample for a
    non-honest forest); for gradient-boosting stages, the training rows left after the
    early-stopping holdout. Stage rows assume balanced arms: per-arm outcome models fit
    ``n // 2`` rows, cross-fitted nuisances ``n - ceil(n / folds)`` rows. Elastic-net
    stages have no leaf size and are not listed. Depends on the settings and sizes only,
    never on data. Returns one record per (baseline, stage, size): ``baseline``,
    ``stage``, ``n_ctx``, ``rows``, ``min_samples_leaf``, ``required``, ``feasible``.
    """

    learners = spec.get("learners", {})

    def block(entry: Mapping[str, Any], key: str) -> Mapping[str, Any]:
        value = entry.get(key, {})
        return dict(learners[value]) if isinstance(value, str) else dict(value or {})

    out: list[dict[str, Any]] = []
    for entry in spec.get("baselines", []):
        kind, name = entry.get("type"), str(entry.get("name", entry.get("type")))
        folds = int(entry.get("folds", 5))
        for n in sorted({int(s) for s in sizes}):
            stages: list[tuple[str, int, int]] = []
            if kind == "causal_forest":
                params = resolve_params(block(entry, "forest_params"), n)
                subsample = int(np.floor(FOREST_MAX_SAMPLES * n))
                rows = subsample // 2 if params.get("honest", True) else subsample
                stages.append(("forest", rows, int(params.get("min_samples_leaf", 5))))
            if kind in ("t_learner", "r_learner", "dr_learner", "aipw_constant") and entry.get("nuisance") == "hgb":
                nuisance = block(entry, "nuisance_params")
                fold_rows = n - int(np.ceil(n / folds))
                arm_rows = {"t_learner": n // 2, "dr_learner": fold_rows // 2, "aipw_constant": fold_rows // 2,
                            "r_learner": fold_rows}[kind]
                label = "nuisance" if kind == "r_learner" else "outcome_per_arm"
                stages.append((label, *_hgb_split_rows(nuisance, arm_rows, classifier=True)))
            if kind in ("r_learner", "dr_learner") and entry.get("final") == "hgb":
                stages.append(("final", *_hgb_split_rows(block(entry, "final_params"), n, classifier=False)))
            for stage, rows, leaf in stages:
                out.append({"baseline": name, "stage": stage, "n_ctx": n, "rows": int(rows),
                            "min_samples_leaf": int(leaf), "required": 2 * int(leaf),
                            "feasible": int(rows) >= 2 * int(leaf)})
    return out


def infeasible_splits(spec: Mapping[str, Any], sizes: Sequence[int]) -> list[str]:
    """``baseline:stage:nN`` labels of the stages :func:`split_feasibility` finds unable to split."""

    return [f"{c['baseline']}:{c['stage']}:n{c['n_ctx']}" for c in split_feasibility(spec, sizes) if not c["feasible"]]


def predict_cohort(
    baseline: CateBaseline,
    X_ctx: np.ndarray,
    t_ctx: np.ndarray,
    y_ctx: np.ndarray,
    X_q: np.ndarray,
    *,
    cohort_id: str,
    corpus_id: str | None = None,
    dgp_id: str | None = None,
    seed: int = 0,
    outcome_type: str = "binary",
    event_ctx: np.ndarray | None = None,
) -> CohortPrediction:
    """Fit ``baseline`` on a cohort's context rows and return its frozen query predictions."""

    if outcome_type != "binary" or event_ctx is not None:
        out = baseline.fit(
            X_ctx, t_ctx, y_ctx, seed=seed, outcome_type=outcome_type, event=event_ctx
        ).predict(X_q)
    else:
        out = baseline.fit(X_ctx, t_ctx, y_ctx, seed=seed).predict(X_q)
    return _as_prediction(baseline.name, out, cohort_id=cohort_id, corpus_id=corpus_id, dgp_id=dgp_id)


def predict_forest_family(
    forests: Sequence["CausalForest"],
    X_ctx: np.ndarray,
    t_ctx: np.ndarray,
    y_ctx: np.ndarray,
    X_q: np.ndarray,
    *,
    cohort_id: str,
    corpus_id: str | None = None,
    dgp_id: str | None = None,
    seed: int = 0,
    outcome_type: str = "binary",
    event_ctx: np.ndarray | None = None,
) -> list[CohortPrediction]:
    """``predict_cohort`` for causal forests that differ only in final-forest settings.

    The forests' resolved settings may differ only in ``min_samples_leaf`` and
    ``max_depth``. The nuisance models are fitted once (EconML caches their
    cross-fitted residuals) and each further forest refits only the final
    stage, which gives the same predictions as separate fits at about the cost
    of one.
    """

    from oci.models.causal_forest_head import CausalForestHead

    if not forests:
        return []
    final = CausalForestHead.FINAL_STAGE_PARAMETERS
    defaults = {name: inspect.signature(CausalForestHead).parameters[name].default for name in final}
    X, t, y, ev = _validate_context(X_ctx, t_ctx, y_ctx, outcome_type=outcome_type, event=event_ctx)
    resolved = [resolve_params(forest.forest_params, X.shape[0]) for forest in forests]
    for params in resolved:
        if "n_jobs" in params:
            raise ValueError("causal_forest: n_jobs is fixed at 1 so that predictions are reproducible")
    shared = [{k: v for k, v in params.items() if k not in final} for params in resolved]
    if any(other != shared[0] for other in shared[1:]):
        raise ValueError("forests in a family may differ only in " + ", ".join(final))
    pre = ContextPreprocessor().fit(X)
    Z = pre.transform(X)
    if outcome_type == "survival":
        assert ev is not None
        y_fit, _, _ = _cox_1step_pseudo(y, ev)
        cf_otype = "continuous"
    else:
        y_fit = y
        cf_otype = outcome_type
    head = CausalForestHead(random_state=seed, outcome_type=cf_otype, n_jobs=1, **resolved[0])
    head.fit(Z, t, y_fit, cache_values=True)
    out = []
    for index, (forest, params) in enumerate(zip(forests, resolved)):
        if index:
            head.refit_final_stage(**{name: params.get(name, defaults[name]) for name in final})
        forest.pre_, forest.head_ = pre, head
        forest.ate_ = head.training_doubly_robust_ate()
        out.append(_as_prediction(forest.name, forest.predict(X_q), cohort_id=cohort_id,
                                  corpus_id=corpus_id, dgp_id=dgp_id))
        del forest.head_  # the shared head is refitted for the next forest
    return out


def _as_prediction(name: str, out: Mapping[str, Any], *, cohort_id: str, corpus_id: str | None,
                   dgp_id: str | None) -> CohortPrediction:
    return CohortPrediction(
        cohort_id=cohort_id,
        method=name,
        corpus_id=corpus_id,
        dgp_id=dgp_id,
        cate=out["cate"],
        mu0=out.get("mu0"),
        mu1=out.get("mu1"),
        prop=out.get("prop"),
        cate_lo=out.get("cate_lo"),
        cate_hi=out.get("cate_hi"),
        ate=out.get("ate"),
        ate_lo=out.get("ate_lo"),
        ate_hi=out.get("ate_hi"),
    )
