"""Build a self-contained view from aggregate tables of a frozen evaluation."""

import argparse
import json
from pathlib import Path

import pandas as pd

REQUIRED = {
    "ot",
    "view",
    "cases",
    "cate",
    "avg",
    "arm",
    "pred",
    "sd",
    "gain",
    "cal",
    "slope",
    "cslope",
    "tslope",
    "cerr",
    "terr",
    "clevel",
    "tlevel",
    "cbias",
    "tbias",
    "ccal",
    "tcal",
    "bias",
}
PAIR = ["cate_delta", "ate_delta", "arm_delta", "cal_delta", "gain_delta"]


def paired_views(contrasts):
    """Let readers ask a paired input question from either input setting."""
    reverse = contrasts[contrasts.against == "selected"].copy()
    reverse["view"], reverse["reference_view"] = reverse.reference_view, reverse.view
    for k in PAIR:
        lo, hi = k + "_lo", k + "_hi"
        reverse[k] = -reverse[k]
        reverse[lo], reverse[hi] = -reverse[hi], -reverse[lo]
    return pd.concat((contrasts, reverse), ignore_index=True)


def tables(root, expected):
    experiment = (root / "experiment.txt").read_text().strip()
    if (
        len(experiment) != 64
        or expected != experiment
        or not set(experiment) <= set("0123456789abcdef")
    ):
        raise ValueError("unexpected experiment")
    payload = {}
    for family in ("chart", "external"):

        def read(name, family=family):
            return pd.read_csv(
                root / (family + "_" + name + ".csv"), keep_default_na=False, na_values=[""]
            )

        base = read("all").query("method=='selected'").copy()
        contrasts = paired_views(read("paired"))
        laws = read("law")
        by_arms = read("obs")
        curves = read("decile")
        columns = sorted(REQUIRED)
        if not REQUIRED.issubset(base) or base.duplicated(["view", "ot"]).any():
            raise ValueError("unexpected treatment summary")
        if set(base.ot) != {"binary", "rmst", "continuous"}:
            raise ValueError("missing endpoint")

        def records(t, cols):
            return json.loads(t[cols].to_json(orient="records", double_precision=6))

        for ot, view in base[["ot", "view"]].itertuples(index=False):

            def chosen(t, ot=ot, view=view):
                return t[(t.ot == ot) & (t.view == view)]

            p, c, l, o = map(chosen, (contrasts, curves, laws, by_arms))
            if p.empty or len(c) != 30 or len(l) != (8 if family == "chart" else 5) or len(o) != 2:
                raise ValueError("missing panels")
            if (
                c.duplicated(["component", "decile"]).any()
                or (c.studies != chosen(base).cases.iat[0]).any()
            ):
                raise ValueError("inconsistent decile summaries")
            comparisons = ["against", "reference_view", "pairs", "populations"] + [
                k + s for k in PAIR for s in ("", "_lo", "_hi")
            ]
            data_columns = [
                "component",
                "decile",
                "pred",
                "truth",
                "pred_relative",
                "truth_relative",
                "gap",
                "gap_lo",
                "gap_hi",
                "rms",
                "populations",
            ]
            payload[f"{family}|{ot}|{view}"] = {
                "total": records(chosen(base), columns)[0],
                "laws": records(l, ["law", *columns]),
                "regime": records(o, ["obs", *columns]),
                "paired": records(p, comparisons),
                "curve": records(c, data_columns),
            }
    return payload


def build(data, code, path):
    page = Path(__file__).with_name("scorecard.html").read_text()
    if page.count("<!--DATA-->") != 1:
        raise ValueError("missing placeholder")
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    result = page.replace("<!--DATA-->", encoded).replace("@EXPERIMENT@", code)
    with path.open("x") as output:
        output.write(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--frozen", required=True)
    a = p.parse_args()
    build(tables(a.summary, a.frozen), a.frozen, a.out)
