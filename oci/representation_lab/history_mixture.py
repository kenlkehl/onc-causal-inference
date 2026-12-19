"""Learn how to mix calibrations using only the patient's visible note metadata."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from .partial_history import Bridge


def summaries(visible):
    """One row per patient using only the retained dates and lengths."""
    n = visible.n
    count = np.diff(visible.patients)
    owner = np.repeat(np.arange(n), count)
    ages = np.log1p(-visible.dates.astype(float))
    length = np.log1p(visible.lengths.astype(float))

    def stats(v):
        mean = np.bincount(owner, weights=v, minlength=n) / np.maximum(count, 1)
        var = np.bincount(
            owner, weights=(v - mean[owner]) ** 2, minlength=n
        ) / np.maximum(count, 1)
        first = np.full(n, np.inf)
        last = np.full(n, -np.inf)
        np.minimum.at(first, owner, v)
        np.maximum.at(last, owner, v)
        first[count == 0] = 0.0
        last[count == 0] = 0.0
        return first, last, mean, np.sqrt(var)

    x = np.column_stack((np.log1p(count), *stats(ages), *stats(length)))
    if not np.isfinite(x).all():
        raise ValueError("invalid visible metadata")
    return x


@dataclass(frozen=True)
class Gate:
    forest: ExtraTreesClassifier
    size: int

    @classmethod
    def fit(cls, examples):
        # Equal mass on each of the simulated recording patterns.
        if (
            len(examples) < 2
            or len({x.shape for x in examples}) != 1
            or examples[0].ndim != 2
            or len(examples[0]) < 5
        ):
            raise ValueError("need equal-size calibration samples")
        x = np.vstack(examples)
        if not np.isfinite(x).all():
            raise ValueError("invalid observation summaries")
        t = np.repeat(np.arange(len(examples)), len(examples[0]))
        model = ExtraTreesClassifier(
            n_estimators=96,
            max_depth=9,
            min_samples_leaf=6,
            max_features=None,
            random_state=507381,
            n_jobs=1,
        )
        model.fit(x, t)
        return cls(model, len(examples))

    def probabilities(self, x):
        if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
            raise ValueError("invalid metadata")
        p = self.forest.predict_proba(x)
        if p.shape != (len(x), self.size) or not np.array_equal(
            self.forest.classes_, np.arange(self.size)
        ):
            raise ValueError("wrong number of categories")
        return p


@dataclass(frozen=True)
class Mixture:
    models: tuple[Bridge, ...]

    @classmethod
    def fit(cls, reference, records, forecasts):
        if not len(records) or len(records) != len(forecasts):
            raise ValueError("need matching repeated forecasts")
        return cls(
            tuple(
                Bridge.fit(x, reference, p)
                for x, p in zip(records, forecasts, strict=True)
            )
        )

    def apply(self, record, forecast, probability, *, upper=None):
        """No class labels, richer version or other patients' data are needed."""
        if (
            record.ndim != 2
            or forecast.shape != (len(record), 2)
            or probability.shape != (len(record), 1 + len(self.models))
            or not np.isfinite(probability).all()
            or np.any(probability < 0)
            or not np.allclose(probability.sum(1), 1.0, rtol=1.0e-8, atol=1.0e-8)
        ):
            raise ValueError("incompatible predictions or mixing probabilities")
        values = [forecast]
        for model in self.models:
            values.append(model.apply(record, forecast, upper=upper)["projected"])
        return np.einsum("nk,nka->na", probability, np.stack(values, axis=1))
