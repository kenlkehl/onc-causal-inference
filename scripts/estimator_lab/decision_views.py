"""A separate check of decision-dependent ascertainment in a two-report model.

The caller must specify which stream can directly affect assignment. Neither
model selection nor these calculations can generally infer that from data.
"""

import numpy as np

from .two_views import joint, laws, mean, regular_inverse


def response(base, observed, *, decision, amount=1.0):
    """The other view must be independent of assignment given latent state.

    'left' denotes a decision that may use the first report, 'right' the
    second report. 'neither' averages the corrections under the stronger
    assumption that neither report is used directly.
    """
    if decision not in ("left", "right", "neither"):
        raise ValueError("the decision source must be specified")
    alive = base.copy()
    integral = np.zeros_like(base)
    for r, d, step in observed:
        if r.sum() <= 0:
            raise ValueError("no arm follow-up at this time")
        center = d.sum() / r.sum()
        delta = d - center * r
        solve = regular_inverse(r, amount)
        if decision == "left":
            adj = alive @ solve @ delta
        elif decision == "right":
            adj = delta @ solve @ alive
        else:
            adj = 0.5 * (alive @ solve @ delta + delta @ solve @ alive)
        lost = center * alive + adj
        if step is None:
            return lost
        alive -= lost
        integral += alive * step
    return integral


def predict(codes, k, query, a, y, *, event, horizon, endpoint):
    """Compare both source assumptions and their average on the same data."""
    names = ("left", "right", "neither", "reported")
    results = {key: np.zeros((len(query), 2)) for key in names}
    if not np.array_equal(np.unique(a), [0, 1]):
        raise ValueError("need both treatment arms")
    if endpoint == "rmst" and (event is None or horizon is None):
        raise ValueError("missing follow-up")
    base = joint(*codes.T, k)
    idx = tuple(query.T)
    for arm in (0, 1):
        marginal = mean(y, (a == arm)[:, None].astype(float), event, horizon)[0]
        table = list(laws(codes, k, a, y, arm, event, horizon))
        for side in names[:-1]:
            take = response(base, table, decision=side)
            results[side][:, arm] = ((take + 5.0 * marginal) / (base + 5.0))[idx]
        factual = np.zeros_like(base)
        alive = np.ones_like(base)
        for risk, fail, width in table:
            if width is None:
                factual = fail / np.maximum(1.0, risk)
            else:
                alive *= 1.0 - fail / np.maximum(1.0, risk)
                factual += width * alive
        n = table[0][0]
        results["reported"][:, arm] = ((n * factual + 3.0 * marginal) / (n + 3.0))[idx]
    if endpoint != "continuous":
        hi = 1.0 if endpoint == "binary" else horizon
        results = {name: v.clip(0.0, hi) for name, v in results.items()}
    return results
