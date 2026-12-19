"""Matched development evidence for predicting responses from unlabelled text."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .assess import paired, validate
from .metrics import summary

SOURCES = {
    "clean": (6, 5),
    "ablation": (6, 4),
    "fused": (6, 3),
    "rewritten": (9, 6),
    "dialog": (9, 4),
    "novel": (6, 5),
}
COMPARISONS = {
    "unaltered": [
        ("denoise64_words_logcosh+phrase_contrast_24", "denoise64_words_logcosh"),
        ("denoise64_words_logcosh+phrase_contrast_24+table", "table"),
    ],
    "clean": [
        ("large+pairs+visits", "random+pairs+visits"),
        ("large+pairs+visits", "pairs+visits"),
        ("large+pairs+visits", "unrotated+pairs+visits"),
        ("large+pairs+visits", "large+visits"),
        ("large+pairs+visits", "large+pairs"),
        ("large+pairs+visits+table", "large+pairs+visits"),
        ("fused_logcosh+pairs+visits", "large+pairs+visits"),
        ("standard+pairs+visits", "large+pairs+visits"),
        ("fused_logcosh+pairs+visits+table", "large+pairs+visits+table"),
    ],
    "wording": [
        ("denoise64+local", "denoise64"),
        ("denoise64+semantic", "denoise64+local"),
        ("denoise64+wide", "denoise64+semantic"),
        ("denoise64+graph", "denoise64+semantic"),
        ("denoise64+set", "denoise64+semantic"),
        ("denoise64+bigset", "denoise64+wide"),
        ("denoise64+bigset", "denoise64+set"),
        ("denoise64+bigset", "denoise64+local"),
        ("table+denoise64+semantic", "table+denoise64+local"),
    ],
}


def read_scores(root, folder, tag, selected):
    files, views = SOURCES[folder]
    rows = []
    for i in range(files):
        path = root / (folder + "_b" + tag) / f"block_{i}.jsonl"
        lines = path.read_text().splitlines()
        if len(lines) != views * 15:
            raise ValueError("incomplete panel")
        for line in lines:
            item = json.loads(line)
            score = item["scores"][selected]
            validate(score)
            fields = item["labels"].copy()
            if "wording" in fields:
                study, section = "wording", fields.pop("wording")
            elif folder == "novel":
                study = section = "unaltered"
            else:
                study = section = "clean"
            fields.setdefault("obs", 1)
            if fields["law"] == "null" and (score["dvar"] > 1.0e-12):
                raise ValueError("invalid null study")
            rows.append(
                dict(
                    **fields,
                    **score,
                    study=study,
                    section=section,
                    block=fields["seed"],
                    sha=item["sha"],
                    ok=item["supported"],
                )
            )
    return pd.DataFrame(rows)


def validate_panel(df):
    key = ["section", "block", "law", "ot"]
    if df.duplicated([*key, "view"]).any():
        raise ValueError("duplicate score")
    g = df.groupby(key)
    if (g.cohort.nunique() != 1).any() or not np.all(g.ot.nunique() == 1):
        raise ValueError("mismatched patients")
    for v in ("cvar", "tvar", "dvar"):
        if (g[v].max() - g[v].min() > 1e-10).any():
            raise ValueError("different outcome surfaces")
    for view in df.study.unique():
        expected = sum(
            n
            for tag, (_, n) in SOURCES.items()
            if tag
            in (
                {"clean", "ablation", "fused"}
                if view == "clean"
                else {"rewritten", "dialog"}
                if view == "wording"
                else {"novel"}
            )
        )
        if (df[df.study == view].groupby(key).size() != expected).any():
            raise ValueError("missing representations")
    return df[g.ok.transform("all")].copy()


def comparisons(df):
    for (study, section, ot), v in df.groupby(["study", "section", "ot"]):
        for method, ref in COMPARISONS[study]:
            stats = paired(v[v.view == method], v[v.view == ref], views=True)
            if stats["pairs"] != int((v.view == method).sum()):
                raise ValueError("incomplete pairs")
            yield dict(section=section, ot=ot, exposure=method, reference=ref, **stats)


def run(a):
    frames = [read_scores(a.root, name, a.tag, a.method) for name in SOURCES if name not in a.skip]
    data = pd.concat(frames, ignore_index=True)
    keep = validate_panel(data)
    for i in ("overall", "by_law", "by_cancer"):
        keys = ["section", "ot", "view"]
        if i == "by_law":
            keys.append("law")
        if i == "by_cancer":
            keys.append("cohort")
        stats = summary(keep, keys)
        a.out.mkdir(exist_ok=True, parents=True)
        stats.to_csv(a.out / (i + ".csv"), index=False, mode="x")
    pd.DataFrame(comparisons(keep)).to_csv(a.out / "comparisons.csv", index=False, mode="x")
    data.groupby(["section", "ot", "view"]).ok.agg(["sum", "size"]).to_csv(
        a.out / "support.csv", mode="x"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("method")
    p.add_argument("--tag", default="full")
    p.add_argument("--skip", nargs="+", default=[], choices=list(SOURCES))
    p.add_argument("--root", type=Path, default=Path("lab"))
    run(p.parse_args())
