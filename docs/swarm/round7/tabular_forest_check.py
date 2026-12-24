#!/usr/bin/env python3
"""Diagnose the logged causal forest fallback on unrelated numerical arrays."""

from __future__ import annotations

import math
from importlib.metadata import version

import numpy as np
from econml.grf import CausalForest


def main():
    print("econml", version("econml"))
    for n, p in ((256, 8), (640, 24)):
        rng = np.random.default_rng([77554, n, p])
        x = rng.normal(size=(n, p))
        w = rng.binomial(1, 0.5, size=n).astype(float) - 0.5
        y = 0.5 * x[:, 0] * w + rng.normal(size=n)
        leaf = min(max(5, round(2.5 + 0.5 * math.sqrt(n))), max(5, n // 6))
        for refit in (False, True):
            # Preserve the current half-forest calculation for the default budget.
            budget = 100
            count = max(20, (budget if refit else max(40, budget // 2)) // 2)
            params = {
                "max_depth": 5,
                "min_samples_leaf": leaf,
                "honest": True,
                "max_features": 1.0,
                "n_jobs": 1,
                "random_state": 150,
            }
            existing = CausalForest(n_estimators=count, **params)
            group = existing.get_params()["subforest_size"]
            try:
                existing.fit(x, w[:, None], y)
            except ValueError as exc:
                print("rows", n, "columns", p, "trees", count, "error", str(exc))
                if "subforest_size" not in str(exc):
                    raise
            else:
                raise AssertionError("The default failure did not reproduce")
            # Keep all data and feature dimensions identical. Check the two
            # configurations separately, solely to diagnose the failed call.
            rounded = group * math.ceil(count / group)
            for settings in (
                {"n_estimators": count, "inference": False},
                {"n_estimators": rounded},
            ):
                test = CausalForest(**params, **settings).fit(x, w[:, None], y)
                values = test.predict(x[:6])
                assert values.shape == (6, 1) and np.isfinite(values).all()
                print("finite prediction", settings)


if __name__ == "__main__":
    main()
