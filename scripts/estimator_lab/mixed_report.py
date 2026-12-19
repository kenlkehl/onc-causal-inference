"""Compare in-study word factors on original and augmented development records."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .assess import paired, validate
from .hints import alignment
from .history import DEVELOP
from .metrics import summary
from .mixed_inputs import N, added, fingerprint
from .mixed_panel import features


def scores(root, panel, tag, method):
    for i in range(len(DEVELOP)):
        f = root / (panel + "_b" + tag) / f"block_{i}.jsonl"
        for line in f.read_text().splitlines():
            item = json.loads(line)
            d = item["labels"].copy()
            d.update(block=i, obs=1, ok=item["supported"])
            if d["cohort"] != DEVELOP[i] or d["seed"] != i:
                raise ValueError("inconsistent panel")
            if panel == "clean":
                if d["view"] != "large+pairs+visits":
                    continue
                d["view"] = "default"
            elif panel == "augmented":
                d["view"] = "augmented"
            d.setdefault("version", "mixed" if panel == "mixed" else "ordinary")
            score = item["scores"][method]
            validate(score)
            yield {**d, **score}


def diagnostic(root, model):
    digest = fingerprint(model)
    for i, name in enumerate(DEVELOP):
        with np.load(root / (name + ".npz"), allow_pickle=False) as d:
            if str(d["digest"]) != digest:
                raise ValueError("different reader")
        records = added(i)
        a, b, _ = features(i, root)
        with np.load(root.parent / "weighted" / (name + ".npz")) as items:
            w = items["combined"]
        with np.load(root.parent / "within" / (name + ".npz")) as items:
            c = items["combined"]
        for view, x in [("default", a), ("augmented", b), ("weighted", w), ("within", c)]:
            yield {
                "block": i,
                "cohort": name,
                "view": view,
                "columns": x.shape[1],
                "k": records.mean.shape[1],
                "recoverable": np.mean(records.mean[N:] ** 2),
                "measured": np.mean(alignment(records.mean, x, N) ** 2),
                "latent": np.mean(alignment(records.truth, x, N) ** 2),
            }


def run(a):
    df = pd.DataFrame(
        [
            row
            for panel in ["clean", "augmented", "mixed", "weighted", "within"]
            for row in scores(a.root, panel, a.tag, a.method)
        ]
    )
    df["unsupported"] = ~df.ok
    pairs = []
    for (version, endpoint), g in df.groupby(["version", "ot"]):
        for view in ("augmented", "weighted", "within"):
            x = paired(g[g.view == view], g[g.view == "default"], views=True)
            if x["pairs"] * 4 != len(g) or x["pairs"] != len(DEVELOP) * (
                6 if version == "mixed" else 5
            ):
                raise ValueError("incomplete pairing")
            pairs.append(dict(version=version, ot=endpoint, view=view, **x))
    report = pd.DataFrame(diagnostic(a.root / "mixed_words", a.bundle))
    a.out.mkdir(exist_ok=False, parents=True)
    df.to_csv(a.out / "cases.csv", index=False)
    report.to_csv(a.out / "recovery.csv", index=False)
    pd.DataFrame(pairs).to_csv(a.out / "paired.csv", index=False)
    for key, plus in [("main", []), ("laws", ["law"]), ("population", ["cohort"])]:
        stats = summary(df, keys=["ot", "version", "view", *plus])
        stats.to_csv(a.out / (key + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("method")
    p.add_argument("--tag", default="full")
    p.add_argument("--root", type=Path, default=Path("lab"))
    run(p.parse_args())
