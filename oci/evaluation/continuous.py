"""Unsealed continuous-outcome point comparators, fitted on the context only."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV

from .cate_baselines import ContextPreprocessor
from .cate_metrics import CohortPrediction

_ALPHAS = (.1, 1., 10., 100., 1000.)
_TREE = dict(learning_rate=.08, max_iter=80, max_leaf_nodes=9, l2_regularization=1.,
             early_stopping=False, random_state=41)


class ContinuousReference:
    def __init__(self, name, *, model="mean"):
        if model not in ("mean", "ridge", "boosting"):
            raise ValueError(f"Unsupported continuous comparator {model}")
        self.name = name
        self.model = model

    def identity(self):
        result = dict(kind="continuous_reference", version=1, model=self.model)
        if self.model == "ridge":
            result["alphas"] = list(_ALPHAS)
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
        if self.model != "mean":
            if hasattr(inputs, "X_ctx"):
                x, q = inputs.X_ctx, inputs.X_q
            else:
                from .sealed_featurizers import TextStreamFeaturizer
                x, q, _, _ = TextStreamFeaturizer().featurize(inputs)
            pre = ContextPreprocessor().fit(x)
            x, q = (np.asarray(pre.transform(z), dtype=np.float64) for z in (x, q))
        means = []
        for a in (0, 1):
            mask = t == a
            n = int(mask.sum())
            if not n:
                raise ValueError("Continuous reference requires both treatment arms")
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
