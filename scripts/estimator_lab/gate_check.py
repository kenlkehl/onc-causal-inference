"""Compare gate fits on new randomized factual episodes only.

The score is a difference in expected errors before bounding final predictions.
Every label-dependent term is linear in a factual validation response. The
inputs are summary statistics from simulations, with no patient-level truths.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.network import channel_weights, load

from .fit import load as data


def losses(weights, g, c):
    v = weights.reshape(len(weights), 2, -1)
    risk = np.einsum("bdj,bdkij,bdi->bdk", v, g, v) - 2 * np.einsum("bdi,bdki->bdk", v, c)
    midpoint = risk[:, 0, :]
    effect = risk[:, 1, :]
    return np.column_stack(
        [
            midpoint[:, 0] + 0.25 * effect[:, 0],
            effect[:, 0],
            effect[:, 1],
            effect[:, 0] - effect[:, 1],
            midpoint[:, 0],
            midpoint[:, 1],
            risk[:, 0] @ np.array([1.0, 0.45]) + risk[:, 1] @ np.array([1.0, 0.8]),
        ]
    )


def weights(features, model):
    return np.stack([channel_weights(x, model) for x in features])


def report(g, c, features, info, models):
    minority = info[:, 1] * np.minimum(info[:, 4], 1.0 - info[:, 4])
    groups = {"all": np.ones(len(features), bool), "low": minority < 125, "other": minority >= 125}
    for j, endpoint in enumerate(("binary", "continuous", "rmst")):
        groups[endpoint] = info[:, 0] == j
        groups[endpoint + "_low"] = groups[endpoint] & groups["low"]
    ref = None
    tables = []
    for name, m in models.items():
        values = losses(weights(features, m), g, c)
        if ref is None:
            ref = values
            baseline = name
            continue
        for group, use in groups.items():
            x = values[use] - ref[use]
            if len(x) < 2:
                continue
            row = {"candidate": name, "reference": baseline, "section": group, "n": len(x)}
            for i, field in enumerate(
                ["arm", "cate", "ate", "within", "mid", "mean_mid", "objective"]
            ):
                row[field] = x[:, i].mean()
                row[field + "_se"] = x[:, i].std(ddof=1) / np.sqrt(len(x))
            tables.append(row)
    return pd.DataFrame(tables)


def load_fit(file, *, upto, limited):
    m = load(file)
    spec = json.loads(file.with_suffix(".json").read_text())
    if (
        hashlib.sha256(file.read_bytes()).hexdigest() != spec["weight_sha256"]
        or spec["initial"] > upto
        or spec["limited"] > limited
        or str(m["format"]) != "arm_mixer_v2"
    ):
        raise ValueError("wrong fit or training overlaps the new examples")
    return m


def run(a):
    models = {file.stem: load_fit(file, upto=a.start, limited=a.extra_start) for file in a.models}
    if len(models) != len(a.models) or len(models) < 2:
        raise ValueError("need distinct models")
    # Generate these variants from the verified parent rather than trust
    # that files with a matching suffix share the same model weights.
    if getattr(a, "binary_variants", False):
        from .shrink import apply_scale

        name, base = next(iter(models.items()))
        for scale, overlap in ((1.0, False), (1.0, True), (0.80, True)):
            prefix = "or" if overlap else "r"
            child = f"{name}_{prefix}{round(scale * 100)}_0_0"
            if child in models:
                raise ValueError("duplicate model")
            models[child] = apply_scale(base, [scale, 0.0, 0.0], residual=True, overlap=overlap)
    if getattr(a, "wide", False):
        from .shrink import apply_scale

        name, base = next(iter(models.items()))
        child = name + "_wor100_0_0"
        if child in models:
            raise ValueError("duplicate model")
        models[child] = apply_scale(base, [1.0, 0.0, 0.0], residual=True, overlap=True, wide=True)
    if not 0 <= a.start < a.end or not 0 <= a.extra_start <= a.extra_end:
        raise ValueError("invalid ranges")
    primary = data(a.broad, a.end, broad=True)
    pack = {k: v[a.start :] for k, v in primary.items()}
    if a.extra_end > a.extra_start:
        second = data(a.support, a.extra_end, broad=True, limited=True)
        pack = {k: np.concatenate([v, second[k][a.extra_start :]]) for k, v in pack.items()}
    valid = pack["info"][:, -1] > 0
    print("supported", valid.sum(), "of", len(valid), flush=True)
    result = report(*(pack[k][valid] for k in ["gram", "rhs", "features", "info"]), models)
    result.to_csv(a.out, index=False, mode="x")
    print(result[result.section == "all"].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--broad", type=Path, default=Path("lab/broad"))
    p.add_argument("--support", type=Path, default=Path("lab/support"))
    p.add_argument("--start", type=int, default=8192)
    p.add_argument(
        "--wide",
        action="store_true",
        help="test extra binary shrinkage only if treatment information is below width",
    )
    p.add_argument("--end", type=int, default=12288)
    p.add_argument("--extra-start", type=int, default=2048)
    p.add_argument("--extra-end", type=int, default=4096)
    p.add_argument(
        "--binary-variants",
        action="store_true",
        help="also test prespecified attenuation of the first fitted model",
    )
    run(p.parse_args())
