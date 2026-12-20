"""Apply the product adjustment to the previous joint estimator on dense vectors."""

from dataclasses import dataclass, replace

import numpy as np

from . import residual_block as earlier
from . import selection_product as product


@dataclass(frozen=True)
class Model:
    """Cache only the representation and treatment fit, never any responses."""

    context: earlier.Context
    tail: earlier.TailRegression
    projection: product.Projection

    @classmethod
    def fit(cls, context, assignment):
        arms = context.fit_arms(assignment)
        projection = product.Projection.fit(
            context.exposed, context.whitened, assignment
        )
        return cls(context, arms, projection)

    def estimate(self, study, model, *, device="cpu"):
        # Context.estimate requires both feature arrays and assignments to match.
        answers, _ = self.context.estimate(study, model, device=device, tail=self.tail)
        x = self.context.exposed
        compact = replace(study, x=x[: study.n], query=x[study.n :], embedded=0)
        new, info = product.alternatives(compact, answers["joint"], self.projection)
        np.testing.assert_allclose(
            answers["joint"], new["joint"], rtol=1.0e-12, atol=1.0e-12
        )
        return {
            **new,
            **{key: answers[key] for key in ("core", "all", "reference")},
        }, info


def predict(study, model, *, device="cpu"):
    context = earlier.Context.fit(study.x, study.query)
    fit = Model.fit(context, study.a)
    return fit.estimate(study, model, device=device)
