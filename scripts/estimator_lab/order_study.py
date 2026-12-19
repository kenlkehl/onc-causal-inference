"""Score repeated full fits with the same patients in different orders.

Compare the average with a randomly selected single fit by averaging the
squared loss of each of the possible fits. Use cached factual predictions
before scoring, with the identical frozen weight file for all methods.
"""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.arrangement import columns, permute
from oci.estimator_lab.network import channel_weights, combine, load

from .banks import predictions, strategy
from .invariance import cases
from .metrics import score, summary


def run(a):
    start = time.monotonic()
    names, method, digest = strategy(True)
    model = load(a.model) if a.model else None
    if model and (str(model["digest"]) != digest or tuple(model["names"]) != names):
        raise ValueError("model has changed")
    out = []
    for i in range(a.index, a.count, a.parts):
        path = a.cache / f"block_{i}"
        path.mkdir(exist_ok=True, parents=True)
        for ex in cases(i):
            # The synthetic context order plays the role of an order
            # established by stable arbitrary identifiers.
            cols, tied = columns(ex.study)
            support = True
            raw = []
            for j in range(a.repeats):
                s = permute(ex.study, cols, j)
                bank = predictions(replace(ex, study=s), path, 84, digest, method)
                if model is not None:
                    support = support and all(bank.support)
                    raw.append(combine(s, bank, channel_weights(bank.features, model)))
            if model is None:
                continue
            vals = np.stack(raw)
            avg = vals.mean(0)
            unit = 1.0 if ex.study.outcome == "continuous" else 100.0
            tau = vals[:, :, 1] - vals[:, :, 0]
            differences = np.ptp(tau, axis=0)
            factor = unit / ex.unit
            info = dict(
                **ex.labels,
                block=i,
                support=support,
                tied=tied,
                variation=float(tau.var(0).mean() * factor**2),
                order_sd=float(np.mean(tau.std(0, ddof=1)) * factor),
                any_reversal=float(np.mean((tau.min(0) < 0) & (tau.max(0) > 0))),
                large_reversal=float(
                    np.mean(
                        (tau.min(0) * factor < (-0.05 if unit == 1 else -1.0))
                        & (tau.max(0) * factor > (0.05 if unit == 1 else 1.0))
                    )
                ),
                range_p95=float(np.quantile(differences, 0.95) * factor),
                arm_variation=float(vals.var(0).mean() * factor**2),
                mean_variation=float(tau.mean(1).var() * factor**2),
                largest=float(differences.max() * factor),
            )
            out.append(dict(**info, method="average", **score(avg, ex)))
            individual = [score(z, ex) for z in vals]
            single = {key: np.mean([r[key] for r in individual]) for key in individual[0]}
            out.append(dict(**info, method="single", **single))
            # Mechanical identity, independent of the estimator's bias.
            np.testing.assert_allclose(
                unit**2 * (single["dmse"] - out[-2]["dmse"]), info["variation"], atol=1.0e-8
            )
        print(i, round(time.monotonic() - start, 2), flush=True)
    if model is None:
        return
    f = pd.DataFrame(out)
    a.out.mkdir(exist_ok=False, parents=True)
    f.to_csv(a.out / "cases.csv", index=False)
    for name, extra in [("overall", []), ("by_source", ["view"]), ("by_size", ["n"])]:
        cols = ["ot", "method", *extra]
        g = f.groupby(cols)
        variability = np.sqrt(g[["variation", "mean_variation", "arm_variation"]].mean())
        variability["max_range"] = g.largest.max()
        for k in ["order_sd", "range_p95", "any_reversal", "large_reversal"]:
            variability[k] = g[k].mean()
        variability["unsupported"] = g.support.apply(lambda x: int((~x).sum()))
        values = summary(f, keys=cols)
        values.merge(variability.reset_index(), on=cols, validate="one_to_one").to_csv(
            a.out / f"{name}.csv", index=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int)
    p.add_argument("--count", type=int, default=18)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--cache", type=Path, default=Path("lab/orders"))
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if (args.model is None) != (args.out is None) or (args.out and (args.index or args.parts != 1)):
        p.error("score all blocks with both a model and output")
    run(args)
