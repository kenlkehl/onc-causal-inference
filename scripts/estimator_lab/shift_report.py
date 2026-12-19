"""Contrast adjustment assumptions and resample entire settings together."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .assess import paired, validate
from .metrics import summary
from .shift_clues import COUNT, DESIGNS, ENDPOINTS, LAWS


def verify(root):
    rows = []
    for i in range(COUNT):
        file = root / f"block_{i}.jsonl"
        for text in file.read_text().splitlines():
            x = json.loads(text)
            info = x["labels"]
            if (
                info["block"] != i
                or info["design"] not in DESIGNS
                or info["law"] not in LAWS
                or info["ot"] not in ENDPOINTS
                or info["obs"] not in ("visible", "hidden")
            ):
                raise ValueError("inconsistent label")
            if set(x["scores"]) != {"reports", "latent", "adaptive"}:
                raise ValueError("missing prediction")
            for method, v in x["scores"].items():
                validate(v)
                rows.append(
                    dict(
                        **info,
                        view="categorical",
                        method=method,
                        sha=x["sha"],
                        share=x["assumed"],
                        **v,
                    )
                )
    df = pd.DataFrame(rows)
    if (
        len(df) != COUNT * 96 * 3
        or df.duplicated(["block", "design", "law", "ot", "obs", "method"]).any()
    ):
        raise ValueError("incomplete comparison")
    return df


def assess(data):
    for name, rows in [("all", data), *data.groupby("design")]:
        x = rows.assign(law=rows.design + "_" + rows.law)
        for (ot, obs), g in x.groupby(["ot", "obs"]):
            for left, right in [
                ("adaptive", "reports"),
                ("adaptive", "latent"),
                ("latent", "reports"),
            ]:
                values = paired(g[g.method == left], g[g.method == right])
                if values["pairs"] * 3 != len(g):
                    raise ValueError("inconsistent comparison")
                yield dict(design=name, ot=ot, obs=obs, method=left, reference=right, **values)


def run(a):
    df = verify(a.root)
    a.out.mkdir(exist_ok=False, parents=True)
    for tag, fields in (
        ("main", []),
        ("observation", ["design"]),
        ("outcome", ["law"]),
        ("blocks", ["block", "design"]),
    ):
        result = summary(df, ["ot", "obs", "method", *fields])
        result.to_csv(a.out / (tag + ".csv"), index=False)
    learn = df.drop_duplicates(["block", "design"])
    learn[["block", "design", "themes", "width", "retained"]].to_csv(
        a.out / "reader.csv", index=False
    )
    df[df.method == "adaptive"].groupby(["ot", "obs", "design"]).share.mean().to_csv(
        a.out / "assignment.csv"
    )
    pd.DataFrame(assess(df)).to_csv(a.out / "paired.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/word_shift"))
    run(p.parse_args())
