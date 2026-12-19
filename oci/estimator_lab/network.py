"""Shared cross-study weights for average levels and patient-level deviations."""

from pathlib import Path

import numpy as np

from . import information
from .experts import NAMES, predict_all


def predictors(version):
    if str(version) == "arm_mixer_v1":
        return NAMES, predict_all
    if str(version) == "arm_mixer_v2":
        from .adaptive import NAMES as expanded
        from .adaptive import candidates

        return expanded, candidates
    raise ValueError("unknown model version")


def load(path):
    """Weights are plain numeric arrays. Never deserialize a Python object."""
    with np.load(Path(path), allow_pickle=False) as data:
        order, _ = predictors(data["format"].item())
        if tuple(data["names"]) != order or int(data["count"]) < 1:
            raise ValueError("unsupported model or different predictor order")
        return {k: data[k].copy() for k in data.files}


def channel_weights(features, model):
    """Average independently fitted gates. There are four sets of convex weights."""
    if "evidence_scale" in model:
        if str(model.get("shrinkage", "free")) not in {"informed", "free"}:
            raise ValueError("cannot apply shrinkage twice")
        separate = information.attenuation(
            features,
            model["evidence_scale"],
            residual=bool(model.get("residual_check", False)),
            overlap=bool(model.get("overlap_adjustment", False)),
            wide=bool(model.get("wide_only", False)),
        )
    else:
        separate = None
    features, multiplier = information.transform(features, str(model.get("shrinkage", "free")))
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
        a = a.reshape(4, len(model["names"]))
        a = np.exp(a - a.max(axis=1, keepdims=True))
        pred.append(a / a.sum(axis=1, keepdims=True))
    return information.apply(
        np.mean(pred, axis=0), separate if separate is not None else multiplier
    )


def combine(study, bank, weights):
    if (
        weights.shape != (4, bank.output.shape[2])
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
    names, build = predictors(model["format"])
    if tuple(model["names"]) != names:
        raise ValueError("different predictor order")
    bank = build(study, triples=triples)
    if not all(bank.support):
        raise ValueError("cannot support the RMST horizon within both treatment groups")
    w = channel_weights(bank.features, model)
    mu = combine(study, bank, w)
    tau = mu[:, 1] - mu[:, 0]
    out = {"mu0": mu[:, 0], "mu1": mu[:, 1], "cate": tau, "ate": float(tau.mean())}
    if diagnostics:
        out.update(weights=w, order=names, scanned=bank.scanned)
    return out
