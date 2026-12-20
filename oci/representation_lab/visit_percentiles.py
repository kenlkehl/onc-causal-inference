"""Use the observed ranks of dated histories in the research estimator."""

import numpy as np

from . import random_curves
from . import trajectory_posterior as tp

WIDTH = tp.WIDTH


def features(records, n, confidence=None):
    """Use only context to define channels, normal scores and reference ranks.

    Zero denotes the center or an unavailable coordinate. Resolve same-day
    conflicts before preparing the sequence. Each query can arrive alone.
    """
    ordered = random_curves.by_day(records, confidence)
    try:
        prepared = tp.prepare(ordered, n)
    except ValueError as exc:
        if str(exc) == "no supported measurement":
            raise ValueError("not enough repeated measurements") from exc
        raise
    x = prepared.plugin.reshape(records.n, WIDTH * len(prepared.keys))
    if not np.isfinite(x).all() or (np.abs(x) > 1).any():
        raise ValueError("invalid ranks")
    return x.astype(float), prepared.keys
