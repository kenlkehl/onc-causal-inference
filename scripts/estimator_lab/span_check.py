"""Post-prediction diagnostics. No parameters, adjusted values or fitted model leave here."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.network import channel_weights, combine, load

from .banks import predictions, strategy, studies
from .metrics import fingerprint


def center(x):
    return x - x.mean(axis=0)


def span_energy(target, components):
    """In-sample upper bound on within-study squared-error improvement in this span.

    Compute the angle to a subspace with no access to study inputs. Include
    a purely geometric reference for random alignment in a small query set.
    Deliberately return neither projections nor model coefficients.
    """
    y = np.asarray(target, dtype=np.float64)
    a = np.asarray(components, dtype=np.float64)
    if y.ndim != 1 or len(y) < 2 or a.ndim != 2 or a.shape[0] != len(y):
        raise ValueError("expected aligned patient vectors")
    if not np.isfinite(a).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite value")
    z = center(y)
    x = center(a)
    u, sigma, _ = np.linalg.svd(x, full_matrices=False)
    keep = sigma > max(1.0, sigma.max(initial=0.0)) * np.finfo(float).eps * max(x.shape)
    average = np.sum((u[:, keep].T @ z) ** 2) / len(z)
    return float(average), int(keep.sum())


def diagnose(target, candidates, final):
    t = center(target)
    p = center(final)
    dvar = np.mean(t * t)
    signal, rank = span_energy(t, candidates)
    return {
        "dvar": dvar,
        "dpvar": np.mean(p * p),
        "dcov": np.mean(t * p),
        "dcmse": np.mean((t - p) ** 2),
        "rank": rank,
        "aligned": signal,
        "chance": rank / (len(p) - 1) * dvar,
        "size": len(p),
    }


def summarize(records, keys):
    vals = []
    for k, g in records.groupby(keys, dropna=False):
        a = g.mean(numeric_only=True)
        scale = 1 if g.ot.iloc[0] == "continuous" else 100
        line = {
            **dict(zip(keys, k, strict=True)),
            "cases": len(g),
            "rank": a["rank"],
            "sd": scale * np.sqrt(a.dvar),
            "pred": scale * np.sqrt(a.dpvar),
        }
        if a.dvar > 1e-10:
            line.update(
                gain=100 * (1 - a.dcmse / a.dvar),
                scalar=100 * a.dcov**2 / (a.dpvar * a.dvar) if a.dpvar > 1e-17 else 0.0,
                span=100 * a.aligned / a.dvar,
                chance=100 * a.chance / a.dvar,
                corr=a.dcov / np.sqrt(a.dvar * a.dpvar) if a.dpvar > 1e-17 else 0.0,
            )
        vals.append(line)
    return pd.DataFrame(vals)


def run(a):
    model = load(a.model)
    names, method, digest = strategy(True)
    if tuple(model["names"]) != names or str(model["digest"]) != digest:
        raise ValueError("incompatible model")
    rows = []
    for i in range(a.blocks):
        sub = a.banks / a.panel / str(i)
        for ex in studies(a.panel, i):
            if not (sub / (fingerprint(ex) + ".npz")).is_file():
                raise ValueError("requires a complete set of frozen predictions")
            bank = predictions(ex, sub, 84, digest, method)
            if not all(bank.support):
                continue
            pred = combine(ex.study, bank, channel_weights(bank.features, model))
            stats = diagnose(
                (ex.target[:, 1] - ex.target[:, 0]) / ex.unit,
                (bank.output[:, 1, :] - bank.output[:, 0, :]) / ex.unit,
                (pred[:, 1] - pred[:, 0]) / ex.unit,
            )
            rows.append({**ex.labels, **stats})
    a.out.mkdir(exist_ok=False, parents=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(a.out / "details.csv", index=False)
    if a.panel == "clinical":
        groups = [("law", ["ot", "law"]), ("spread", ["ot", "obs", "p", "law"])]
    elif a.panel == "dose":
        from .dose import equalize

        frame = equalize(frame)
        groups = [
            ("law", ["ot", "policy", "p", "n", "law"]),
            ("form", ["ot", "form", "n", "law"]),
            ("spread", ["ot", "p", "n", "law"]),
        ]
    else:
        groups = [("reader", ["ot", "view"]), ("law", ["ot", "view", "law"])]
    for label, keys in groups:
        summarize(frame, keys).to_csv(a.out / (label + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "panel", choices=("clinical", "dose", "clean", "ablation", "lexical", "remainder")
    )
    p.add_argument("blocks", type=int)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--banks", type=Path, default=Path("lab/banks2"))
    run(p.parse_args())
