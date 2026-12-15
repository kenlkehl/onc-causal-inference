"""Point comparators for right-censored RMST validation in days."""
from __future__ import annotations

import numpy as np

from causal_programs.rmst import horizon_days
from .cate_metrics import CohortPrediction
from .cate_baselines import ContextPreprocessor


def km_area(time, event, horizon):
    """Integrate the arm Kaplan–Meier step curve, carrying its last level to h."""
    h = horizon_days(horizon)
    times, inv, counts = np.unique(time, return_inverse=True, return_counts=True)
    failures = np.bincount(inv, weights=event)
    at_risk = len(time) - np.cumsum(counts) + counts
    s = np.cumprod(1. - failures / at_risk)
    return float(np.diff(np.r_[0., np.minimum(times, h), h]) @ np.r_[1., s])


class RMSTReference:
    """Unadjusted arm KM or a regularized exponential outcome model in each arm."""

    def __init__(self, name, *, adjusted=False, alpha=1.0):
        self.name = name
        self.adjusted = adjusted
        self.alpha = float(alpha)

    def identity(self):
        return {"kind": "rmst_reference", "version": 1, "adjusted": self.adjusted, "alpha": self.alpha,
                "features": "raw_tabular_or_text_stream" if self.adjusted else "treatment_only"}

    def predict(self, inputs):
        if inputs.outcome_type != "rmst":
            raise ValueError("RMST comparator requires an RMST cohort")
        spec = inputs.spec
        h = horizon_days(spec.horizon_days)
        t, u, d = map(np.asarray, (inputs.t_ctx, inputs.y_ctx, inputs.event_ctx))
        if not (u.shape == d.shape == t.shape and np.isin(d, [0, 1]).all()
                and np.isin(t, [0, 1]).all() and ((u > 0) & (u <= h)).all()):
            raise ValueError("Expected horizon-truncated follow-up with treatment and event flags")
        if self.adjusted:
            from sklearn.linear_model import PoissonRegressor

            if hasattr(inputs, "X_ctx"):
                x, q = inputs.X_ctx, inputs.X_q
            else:
                from .sealed_featurizers import TextStreamFeaturizer

                x, q, _, _ = TextStreamFeaturizer().featurize(inputs)
            pre = ContextPreprocessor().fit(x)
            x, q = pre.transform(x), pre.transform(q)
        arms = []
        for arm in (0, 1):
            keep = t == arm
            if not np.any(keep):
                raise ValueError("RMST requires both treatment arms")
            if self.adjusted and d[keep].sum():
                # Weighted Poisson likelihood for event count with an exposure offset.
                exposure = u[keep] / h
                reg = PoissonRegressor(alpha=self.alpha, max_iter=500)
                reg.fit(x[keep], d[keep] / exposure, sample_weight=exposure)
                rate = np.maximum(reg.predict(q), 1e-12)
                arms.append(h * (-np.expm1(-rate) / rate))
            else:
                arms.append(np.full(len(spec.query_ids), km_area(u[keep], d[keep], h)))
        return [CohortPrediction(cohort_id=spec.cohort_id, method=self.name, corpus_id=spec.cluster_key,
                                 dgp_id=spec.dgp_key, cate=arms[1] - arms[0], mu0=arms[0], mu1=arms[1])]
