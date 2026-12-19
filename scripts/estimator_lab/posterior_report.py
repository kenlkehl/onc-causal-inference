"""Paired analysis for discovery and adjustment from weak, unlabeled clues."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .assess import paired, validate
from .hints_panel import COUNT, LAWS
from .metrics import summary


def load(root, method=None):
    joint = []
    statuses = []
    paths = sorted(root.glob("block_*.jsonl"))
    if len(paths) != COUNT:
        raise ValueError("incomplete panel")
    for f in paths:
        i = int(f.stem.split("_")[-1])
        lines = f.read_text().splitlines()
        if len(lines) != 60:
            raise ValueError("missing or duplicate study")
        for line in lines:
            a = json.loads(line)
            info = a["labels"].copy()
            if info["population"] != i or info["law"] not in LAWS:
                raise ValueError("wrong population or response")
            if method is None:
                info.update(block=i, view="categorical", obs=info["scenario"], policy=a["assumed"])
                if set(a["scores"]) != {"reports", "adaptive", "latent"}:
                    raise ValueError("unexpected method")
                for name, row in a["scores"].items():
                    validate(row)
                    joint.append({**info, "method": name, "sha": a["sha"], **row})
                    exact = a["given_state"][name]
                    validate(exact)
                    statuses.append({**info, "method": name, "sha": a["sha"], **exact})
            else:
                if not a["supported"]:
                    raise ValueError("unsupported horizon")
                info.update(block=i, obs="hidden" if info["obs"] else "random")
                row = a["scores"][method]
                validate(row)
                joint.append({**info, "method": info["view"], "sha": a["sha"], **row})
    return pd.DataFrame(joint), pd.DataFrame(statuses)


def compare(df):
    if df.duplicated(["block", "ot", "obs", "law", "method"]).any() or set(df.block) != set(
        range(COUNT)
    ):
        raise ValueError("inconsistent rows")
    rows = []
    for (ot, obs), g in df.groupby(["ot", "obs"]):
        pairs = [("latent", "reports"), ("adaptive", "reports"), ("adaptive", "latent")]
        if "pca" in set(g.method):
            pairs.extend(
                [("categorical", "pca"), ("adaptive", "categorical"), ("reports", "categorical")]
            )
        for name, ref in pairs:
            left = g[g.method == name]
            right = g[g.method == ref]
            if len(left) != COUNT * len(LAWS) or len(right) != len(left):
                raise ValueError("inconsistent methods")
            stats = paired(left, right, views=ref == "pca")
            if stats["pairs"] != len(left):
                raise ValueError("incomplete matched comparison")
            rows.append(dict(ot=ot, scenario=obs, model=name, reference=ref, **stats))
    return pd.DataFrame(rows)


def analyze(a):
    dest = a.out
    data, complete = load(a.posterior)
    out = {"state": summary(complete, ["ot", "obs", "method"])}
    out["mixture"] = (
        data[data.method == "adaptive"]
        .groupby(["obs", "n", "ot"])
        .policy.agg(["min", "mean", "max"])
        .reset_index()
    )
    if a.fitted is not None:
        other, _ = load(a.fitted, a.method)
        data = pd.concat([data, other], ignore_index=True)
        info = other.drop_duplicates(["block", "view"])
    else:
        info = data.drop_duplicates(["block", "view"])
    out["profiles"] = info[
        [
            "block",
            "n",
            "strength",
            "ragged",
            "view",
            "themes",
            "clues",
            "width",
            "latent",
            "measured",
            "recoverable",
        ]
    ].sort_values(["block", "view"])
    out["comparison"] = compare(data)
    for tag, columns in (
        ("overall", []),
        ("sizes", ["n"]),
        ("laws", ["law"]),
        ("reliability", ["strength"]),
        ("by_population", ["block"]),
    ):
        out[tag] = summary(data, ["ot", "obs", "method", *columns])
    dest.mkdir(exist_ok=False, parents=True)
    for k, v in out.items():
        v.to_csv(dest / (k + ".csv"), index=False)
    print(
        out["overall"][["ot", "obs", "method", "cate", "avg", "gain", "arm", "cal"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--posterior", type=Path, default=Path("lab/posterior"))
    p.add_argument("--fitted", type=Path)
    p.add_argument("--method")
    a = p.parse_args()
    if bool(a.fitted) != bool(a.method):
        p.error("provide both fitted panel and method")
    analyze(a)
