"""Shared cross-study weights for average levels and patient-level deviations."""

from pathlib import Path

import numpy as np

from .experts import NAMES, predict_all


def load(path):
    """Weights are plain numeric arrays. Never deserialize a Python object."""
    with np.load(Path(path), allow_pickle=False) as data:
        if data["format"].item() != "arm_mixer_v1" or tuple(data["names"]) != NAMES:
            raise ValueError("unsupported model or different predictor order")
        return {k: data[k].copy() for k in data.files}


def channel_weights(features, model):
    """Average independently fitted gates. There are four sets of convex weights."""
    z = np.clip((features - model["center"]) / model["sd"], -4.0, 4.0)
    if z.shape != (len(model["center"]),) or not np.isfinite(z).all():
        raise ValueError("wrong context statistics")
    pred = []
    for i in range(int(model["count"])):
        a = z
        for j in range(int(model[f"layers{i}"])):
            a = a @ model[f"W{i}_{j}"] + model[f"b{i}_{j}"]
            if j < int(model[f"layers{i}"]) - 1:
                a = np.tanh(a)
        a = a.reshape(4, len(NAMES))
        a = np.exp(a - a.max(axis=1, keepdims=True))
        pred.append(a / a.sum(axis=1, keepdims=True))
    return np.mean(pred, axis=0)


def combine(study, bank, weights):
    if (
        weights.shape != (4, len(NAMES))
        or not np.isfinite(weights).all()
        or np.min(weights) < 0
        or not np.allclose(weights.sum(1), 1.0)
    ):
        raise ValueError("invalid weights")
    values = np.einsum("nck,ck->nc", bank.design(), weights)
    base = values[:, 0] + values[:, 1]
    diff = values[:, 2] + values[:, 3]
    arms = base[:, None] + diff[:, None] * np.array([-0.5, 0.5])
    if study.outcome != "continuous":
        arms = arms.clip(0.0, study.unit)
    return arms


def predict(study, model, *, triples=84, diagnostics=False):
    """Predict both conditional means. Average effects target the supplied patients."""
    bank = predict_all(study, triples=triples)
    if not all(bank.support):
        raise ValueError("cannot support the RMST horizon within both treatment groups")
    w = channel_weights(bank.features, model)
    mu = combine(study, bank, w)
    tau = mu[:, 1] - mu[:, 0]
    out = {"mu0": mu[:, 0], "mu1": mu[:, 1], "cate": tau, "ate": float(tau.mean())}
    if diagnostics:
        out.update(weights=w, order=NAMES, scanned=bank.scanned)
    return out
