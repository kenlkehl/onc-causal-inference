"""Check treatment study equivalence and aggregate linked-direction results."""

import json

import numpy as np
import pandas as pd

from . import linked_directions as study
from . import metrics
from . import product_population as sim
from . import product_report as analysis

COMPARISONS = (
    *[
        (name, "rotated")
        for name, (basis, n) in study.READERS.items()
        if basis == "rotated" and name != "rotated"
    ],
    ("link4096", "original"),
    ("link4096", "sham"),
    ("link4096", "link512"),
    ("learn_amount", "amount"),
    ("learn_masked", "masked"),
    ("learn_amount", "learn_masked"),
    ("amount", "masked"),
)


def summarize_by(data, key):
    mass = np.vstack([np.ones(sim.NUM), analysis.boot_counts()]) / sim.NUM
    rows = []
    for fam, group in data.groupby(key):
        parts = {
            name: analysis.resample(b, mass) for name, b in group.groupby("method")
        }
        for new, base in COMPARISONS:
            for metric, v in parts[new].items():
                diff = v - parts[base][metric]
                lo, hi = np.quantile(diff[1:], [0.025, 0.975])
                rows.append(
                    {
                        key: fam,
                        "method": new,
                        "base": base,
                        "metric": metric,
                        "change": diff[0],
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return pd.DataFrame(rows)


def trial_ids(a):
    # Reconstruct all observations and answers in the scorer. No prediction
    # function is called with either the target means or a selected identity.
    world = sim.load(a.product / "inputs/generation.npz")
    result = {}
    for seed in range(sim.NUM):
        for law in sim.LAWS:
            trial = world.draw(seed, law)
            result[seed, law] = (
                study.matrix_signature(trial.treatment, trial.observed, trial.target),
                trial.tag,
            )
    return result


def read(a):
    path = a.out / "inputs"
    ids = trial_ids(a)
    rows = []
    rec = []
    with np.load(a.product / "inputs" / "record.npz", allow_pickle=False) as z:
        query = z["values"][study.N :].astype(float)
    for name, (_, m) in study.READERS.items():
        level, features, info = study.prepare(path, name)
        sha = study.matrix_signature(level, features)
        if m or name == "original":
            pred = features[study.N :].astype(float)
            if pred.shape != query.shape:
                raise ValueError("different measurement count")
            score = 1 - np.mean((pred - query) ** 2) / np.mean(query**2)
            rec.append(
                {
                    "method": name,
                    "m": abs(m),
                    "measurement_gain": score,
                    "sd_target": query.std(),
                    "sd_fit": pred.std(),
                    **info,
                }
            )
        for seed in range(sim.NUM):
            data = json.loads(study.trial_path(a.out, name, seed).read_text())
            stamp = {
                "method": name,
                "key": a.frozen,
                "seed": seed,
                "representation": sha,
                **info,
            }
            study.validate(data, stamp)
            for law, item in data["results"].items():
                expected, tag = ids[seed, law]
                if item["sample"] != expected:
                    raise ValueError("different patient outcomes")
                rows.append(
                    {
                        "method": name,
                        "category": analysis.category(law),
                        "ot": "binary",
                        **tag,
                        **item["stats"],
                    }
                )
    d = pd.DataFrame(rows)
    if (
        len(d) != len(study.READERS) * len(ids)
        or d.duplicated(["seed", "law", "method"]).any()
        or d.groupby(["seed", "law"])[["cvar", "tvar", "dvar"]].nunique().max().max()
        != 1
    ):
        raise ValueError("mismatched trial")
    return d, pd.DataFrame(rec)


def main(a):
    if not a.frozen:
        raise ValueError("need prior protocol")
    study.protocol(a)
    d, rec = read(a)
    out = a.out / "summary"
    out.mkdir(exist_ok=True, parents=True)

    def emit(k, fr):
        fr.to_csv(out / (k + ".csv"), index=False)
        print(k, len(fr), flush=True)

    emit("observations", rec)
    for name, keys in [
        ("overall", []),
        ("category", ["category"]),
        ("law", ["law"]),
        ("strength", ["law", "band"]),
    ]:
        emit(name, metrics.summary(d, ["method", *keys]))
    emit("paired", summarize_by(d, "category"))
    emit("paired_law", summarize_by(d, "law"))


if __name__ == "__main__":
    main(study.parser().parse_args())
