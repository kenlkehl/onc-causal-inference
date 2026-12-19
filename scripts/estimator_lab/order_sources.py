"""Account for arbitrary order sensitivity without using the true answers.

For two fits, split the change in a linear combination exactly between
changes in the predictions and changes in how much each prediction is
weighted. Credit clipping separately. Average the covariance contribution
of each term over all pairs of fits and over the new patients.
"""

import argparse
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.arrangement import columns, permute
from oci.estimator_lab.network import channel_weights, combine, load

from .banks import predictions, strategy
from .invariance import cases
from .metrics import fingerprint


def decomposition(design, weights, values, channel):
    """Yield population variance and its signed covariance allocations.

    design[r,p,c,k] is the candidate design for shuffle r, patient p,
    channel c, method k. Weights are per shuffle and channel. The
    channel coefficients convert midpoint and contrast to the outcome
    of interest, or a treatment difference. values includes clipping.
    """
    if (
        design.ndim != 4
        or len(design) < 2
        or weights.shape != design.shape[:1] + design.shape[2:]
        or values.shape != design.shape[:2]
    ):
        raise ValueError("misaligned shuffles")
    factors = np.asarray(channel)
    if factors.shape != (design.shape[2],):
        raise ValueError("wrong channels")
    baseline = design * factors[None, None, :, None]
    n = len(design)
    v = float(values.var(0).mean())
    p = np.zeros_like(weights[0])
    w = np.zeros_like(weights[0])
    residual = 0.0
    for i, j in combinations(range(n), 2):
        d = values[i] - values[j]
        pred = (baseline[i] - baseline[j]) * ((weights[i] + weights[j]) / 2)
        shift = (baseline[i] + baseline[j]) * ((weights[i] - weights[j]) / 2)

        def credit(z, d=d):
            return np.einsum("p,pck->ck", d, z) / (len(d) * n * n)

        p += credit(pred)
        w += credit(shift)
        residual += d @ (d - (pred + shift).sum((1, 2))) / (len(d) * n * n)
    np.testing.assert_allclose(v, p.sum() + w.sum() + residual, atol=1.0e-11, rtol=1.0e-8)
    return v, p, w, residual


def contributions(d, weights, arm, names):
    average = arm.mean(1)
    delta = arm[:, :, 1] - arm[:, :, 0]
    for quantity, features, y, coefficient in [
        ("arm0", d, arm[:, :, 0], [1, 1, -0.5, -0.5]),
        ("arm1", d, arm[:, :, 1], [1, 1, 0.5, 0.5]),
        ("cate", d, delta, [0, 0, 1, 1]),
        ("ate", d.mean(1, keepdims=True), average[:, 1:] - average[:, :1], [0, 0, 1, 1]),
    ]:
        v, p, w, r = decomposition(features, weights, y, coefficient)
        yield {
            "quantity": quantity,
            "source": "clipping",
            "part": "clipping",
            "expert": "clipping",
            "value": r,
            "total": v,
        }
        for source, z in (("fits", p), ("weighting", w)):
            for j, part in enumerate(
                ("mean baseline", "baseline deviation", "mean effect", "effect deviation")
            ):
                if coefficient[j] == 0:
                    continue
                for k, name in enumerate(names):
                    yield {
                        "quantity": quantity,
                        "source": source,
                        "part": part,
                        "expert": name,
                        "value": z[j, k],
                        "total": v,
                    }


def estimate(i, base, repeats, model, engine):
    names, method, digest = engine
    for ex in cases(i):
        s = ex.study
        cols, _ = columns(s)
        raw = []
        gains = []
        estimates = []
        for j in range(repeats):
            z = permute(s, cols, j)
            case = replace(ex, study=z)
            if not (base / (fingerprint(case) + ".npz")).exists():
                raise ValueError("fit the order comparison first")
            bank = predictions(case, base, 84, digest, method)
            if not all(bank.support):
                raise ValueError("unsupported horizon")
            gain = channel_weights(bank.features, model)
            raw.append(bank.design())
            gains.append(gain)
            estimates.append(combine(z, bank, gain))
        scale = (1.0 if s.outcome == "continuous" else 100.0) / ex.unit
        for row in contributions(
            np.stack(raw) * scale, np.stack(gains), np.stack(estimates) * scale, names
        ):
            yield {**ex.labels, "block": i, **row}


def run(a):
    model = load(a.model)
    engine = strategy(True)
    if tuple(model["names"]) != engine[0] or str(model["digest"]) != engine[2]:
        raise ValueError("model mismatch")
    data = []
    for i in range(a.count):
        data.extend(estimate(i, a.cache / f"block_{i}", a.repeats, model, engine))
    frame = pd.DataFrame(data)
    a.out.mkdir(parents=True, exist_ok=False)
    for label, group in [
        ("sources", ["source"]),
        ("experts", ["source", "expert"]),
        ("parts", ["source", "part"]),
        ("views", ["view", "source"]),
        ("per_study", ["view", "block", "source"]),
    ]:
        ids = ["ot", "quantity", *group]
        tmp = frame.groupby(ids).agg(value=("value", "sum"), total=("total", "mean")).reset_index()
        n = (
            1
            if label == "per_study"
            else a.count
            if label == "views"
            else a.count * frame.view.nunique()
        )
        tmp["value"] /= n
        tmp["percent"] = 100 * tmp["value"] / tmp["total"].where(tmp.total > 1.0e-15)
        np.testing.assert_allclose(
            tmp.groupby([u for u in ids if u not in ("expert", "source", "part")]).value.sum(),
            tmp.groupby([u for u in ids if u not in ("expert", "source", "part")]).total.first(),
            atol=1.0e-10,
        )
        tmp.to_csv(a.out / (label + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=18)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--cache", type=Path, default=Path("lab/orders"))
    run(p.parse_args())
