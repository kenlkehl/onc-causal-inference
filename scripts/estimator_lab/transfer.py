"""Recreate the bound example and supply independent auxiliary tasks.

The estimator gets an aggregate vector per auxiliary population and one
observed binary trial with new patients. A new set of patients is simulated
for *every* task. Nothing identifies which clinical directions drove it.
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab.orient import signature
from oci.estimator_lab.signs import estimate


def aux(rng, frame, m=256, n=2048, mode="sparse"):
    d = len(frame)
    vectors = np.empty((m, d))
    for j in range(m):
        x = rng.standard_normal((n, d))
        k = d if mode == "isotropic" else int(rng.integers(1, 4))
        idx = rng.choice(d, k, replace=False)
        coef = rng.standard_normal(k)
        beta = coef / np.linalg.norm(coef)
        prob = 0.5 + rng.uniform(0.24, 0.46) * np.tanh(x[:, idx] @ beta)
        y = (rng.random(n) < prob).astype(float)
        # Equivalent to taking the average covariance of x @ frame with y,
        # without retaining a single patient's auxiliary record.
        vectors[j] = ((y - y.mean()) @ x @ frame) / n
    return vectors


def trial(seed, tag="standard"):
    n, p, q = 20000, 32, 4096
    generator = np.random.default_rng([976284, seed])
    transfer = np.random.default_rng([146856, seed])
    frame = np.linalg.qr(generator.normal(size=(p, p)))[0]
    x = generator.normal(size=(n + q, p))
    z = x @ frame
    target = np.prod(
        np.sign(x[:, generator.choice(p, 3, replace=False)]), axis=1
    ) * generator.choice([-1, 1])
    amplitudes = np.array([0.05, 0.08, 0.12])
    arm = generator.integers(2, size=(n, 1))
    prob = 0.5 + (arm - 0.5) * amplitudes * target[:n, None]
    response = generator.random(prob.shape) < prob
    score = (2 * arm - 1) * (2 * response.astype(float) - 1)
    output = {"axes": x, "unknown": z}
    if tag in ("standard", "refined"):
        methods = (
            ("fourth", "logcosh", "polar")
            if tag == "standard"
            else ("unscaled", "mixture", "polar")
        )
        for k, size, style in [
            (256, 256, "sparse"),
            (256, 2048, "sparse"),
            (256, 2048, "isotropic"),
        ]:
            name = f"{k}_{size}_{style}"
            cov = aux(transfer, frame, k, size, style)
            for metric in methods:
                output[name + "_" + metric] = z @ signature(cov, metric=metric)
            if style == "sparse" and size == 2048:
                # Deliberately discard the alignment across tasks.
                newframe = np.linalg.qr(transfer.normal(size=(p, p)))[0]
                output["incompatible"] = x @ newframe @ signature(cov, metric=methods[1])
    elif tag == "large":
        cov = aux(transfer, frame, 768, 2048, "sparse")
        for metric in ("fourth", "logcosh", "polar"):
            output["768_2048_sparse_" + metric] = z @ signature(cov, metric=metric)
    else:
        raise ValueError("invalid panel")
    for name, features in output.items():
        effect = estimate(features[:n], score, features[n:])
        for j, amp in enumerate(amplitudes):
            true = target[n:] * amp
            err = effect[:, j] - true
            yield {
                "seed": seed,
                "method": name,
                "amplitude": amp,
                "gain": 1.0 - np.mean(err**2) / amp**2,
                "selected": int(bool(np.any(effect[:, j]))),
                "mean_error": err.mean(),
                "mse": np.mean(err**2),
            }


def run(out, part, parts, count, tag="standard"):
    start = time.monotonic()
    path = out / f"rows_{part}.csv"
    out.mkdir(exist_ok=True, parents=True)
    table = None
    with path.open("x", newline="") as f:
        for j, i in enumerate(range(part, count, parts)):
            for row in trial(i + (5000 if tag == "refined" else 0), tag):
                if table is None:
                    table = csv.DictWriter(f, fieldnames=row.keys())
                    table.writeheader()
                table.writerow(row)
            if j % 10 == 0:
                print(i, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--count", type=int, default=120)
    p.add_argument("--out", type=Path, default=Path("lab/transfer"))
    p.add_argument("--tag", default="standard")
    a = p.parse_args()
    run(a.out, a.part, a.parts, a.count, a.tag)
