"""Unsealed continuous-outcome point comparators, fitted on the context only."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold

from .reference_features import feature_identity, raw_matrices, reference_matrices
from .cate_metrics import CohortPrediction

_FEATURE_CLIP = 10.
_ALPHAS = (.1, 1., 10., 100., 1_000., 10_000., 100_000.)
_R_FOLDS = 3
_R_SEED = 41
_PROPENSITY_CLIP = (.05, .95)
_TREE = dict(learning_rate=.08, max_iter=80, max_leaf_nodes=9, l2_regularization=1.,
             early_stopping=False, random_state=41)


def _ridge_r(raw, x, q, t, y):
    """Robinson residual regression with out-of-fold linear nuisances.

    The unpenalized intercept in the last regression estimates a constant
    treatment contrast when there is no evidence for heterogeneity.
    """
    n_folds = min(_R_FOLDS, int(t.sum()), int((1 - t).sum()))
    if n_folds < 2:
        return np.full(len(q), y[t == 1].mean() - y[t == 0].mean())
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=_R_SEED)
    target = np.column_stack((t, y))
    nuisance = np.empty_like(target)
    for train, held in folds.split(raw, t):
        a, b = reference_matrices(raw[train], raw[held], _FEATURE_CLIP)
        model = RidgeCV(alphas=_ALPHAS, alpha_per_target=True).fit(a, target[train])
        nuisance[held] = model.predict(b)
    treatment = t - np.clip(nuisance[:, 0], *_PROPENSITY_CLIP)
    response = y - nuisance[:, 1]
    # Weighted least squares of the ratio gives exactly the R-loss.
    final = RidgeCV(alphas=_ALPHAS)
    return final.fit(x, response / treatment, sample_weight=treatment ** 2).predict(q)


class ContinuousReference:
    def __init__(self, name, *, model="mean"):
        if model not in ("mean", "ridge", "boosting", "ridge_r"):
            raise ValueError(f"Unsupported continuous comparator {model}")
        self.name = name
        self.model = model

    def identity(self):
        result = dict(kind="continuous_reference", version=2, model=self.model)
        if self.model != "mean":
            result["features"] = feature_identity(_FEATURE_CLIP)
        if self.model in ("ridge", "ridge_r"):
            result["alphas"] = list(_ALPHAS)
            if self.model == "ridge_r":
                result.update(folds=_R_FOLDS, seed=_R_SEED, propensity_clip=list(_PROPENSITY_CLIP))
        elif self.model == "boosting":
            result["params"] = _TREE
        return result

    def predict(self, inputs):
        if inputs.outcome_type != "continuous":
            raise ValueError("Continuous comparator requires continuous outcomes")
        t = np.asarray(inputs.t_ctx)
        y = np.asarray(inputs.y_ctx, dtype=np.float64)
        if t.shape != y.shape or t.ndim != 1 or not np.isin(t, [0, 1]).all() or not np.isfinite(y).all():
            raise ValueError("Expected a finite response and a binary treatment for every context patient")
        spec = inputs.spec
        if np.unique(t).size != 2:
            raise ValueError("Continuous reference requires both treatment arms")
        if self.model != "mean":
            raw, query = raw_matrices(inputs)
            x, q = reference_matrices(raw, query, _FEATURE_CLIP)
            if self.model == "ridge_r":
                cate = _ridge_r(np.asarray(raw), x, q, t.astype(np.float64), y)
                return [CohortPrediction(
                    cohort_id=spec.cohort_id, method=self.name, corpus_id=spec.cluster_key,
                    dgp_id=spec.dgp_key, cate=cate,
                )]
        means = []
        for a in (0, 1):
            mask = t == a
            n = int(mask.sum())
            if self.model == "mean" or n < 3 or np.ptp(y[mask]) == 0.:
                means.append(np.full(len(spec.query_ids), y[mask].mean()))
                continue
            if self.model == "ridge":
                reg = RidgeCV(alphas=_ALPHAS)
            else:
                reg = HistGradientBoostingRegressor(min_samples_leaf=max(3, min(40, int(np.sqrt(n)))), **_TREE)
            means.append(reg.fit(x[mask], y[mask]).predict(q))
        return [CohortPrediction(
            cohort_id=spec.cohort_id, method=self.name, corpus_id=spec.cluster_key,
            dgp_id=spec.dgp_key, cate=means[1] - means[0], mu0=means[0], mu1=means[1],
        )]
