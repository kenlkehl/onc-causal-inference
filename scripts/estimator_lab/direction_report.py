"""Recheck matches and compare group estimates from disjoint discovery samples."""

import json

import numpy as np
import pandas as pd

from . import interaction_report as control
from . import repeated_directions as run

base = run.base


def collect(a):
    rows = []
    eligibility = []
    for panel in base.PANELS:
        for i in range(base.sites(panel)):
            for view, n in base.groups(panel):
                tag = base.header(a, panel, i, view, n)
                previous = run.control(a, panel, i, view, n)
                file = base.path(a, panel, i, view, n)
                pairs = run.validate(json.loads(file.read_text()), tag, previous)
                for item, old in zip(pairs, previous, strict=True):
                    _, repeat, law, policy, ot = item["key"]
                    mark = {
                        "site": i,
                        "repeat": repeat if panel == "histories" else 0,
                        "n": n,
                        "panel": view,
                        "law": law,
                        "ot": ot,
                        "policy": "random"
                        if policy in ("randomized", "random")
                        else "selected",
                    }
                    eligibility.append(
                        {
                            **mark,
                            "available": bool(old["errors"]),
                            "usable": bool(item["error"]),
                        }
                    )
                    if not item["error"]:
                        continue
                    arms = item["error"].copy()
                    arms.update({"moment_" + k: v for k, v in old["errors"].items()})
                    gap = np.nan
                    if not a.initial or panel == "histories":
                        for u, v, k, gap in control.earlier(a, panel, view, old):
                            arms[k] = [u, v]
                        # Paired forecasts of the arm means. Average signed
                        # errors within a study before taking any squares.
                        for name in ("adaptive", "pair_corrected", "triple_corrected"):
                            arms["half_" + name] = 0.5 * (
                                np.array(arms[name]) + arms["reference"]
                            )
                    for k, (u, v) in arms.items():
                        rows.append(
                            {
                                **mark,
                                "method": k,
                                "control": u,
                                "treated": v,
                                "change": v - u,
                                "gap": gap,
                                "pair": item["agreement"][0],
                                "triple": item["agreement"][1],
                                "first": item["weight"][0],
                                "second": item["weight"][1],
                            }
                        )
    return pd.DataFrame(rows), pd.DataFrame(eligibility)


def check_repeats(check):
    # A clinical population contributes four separate mechanism draws per law.
    # The same field in a vector study is n, already included in KEYS.
    keys = [*control.KEYS, "law", "site"]
    if check.duplicated([*keys, "repeat"]).any() or len(check) != 2736:
        raise ValueError("incomplete panel")
    for panel, group in check.groupby("panel"):
        required = set(range(1 if panel == "vector" else 4))
        if any(set(g) != required for _, g in group.groupby(keys)["repeat"]):
            raise ValueError("wrong mechanism draws")


def summarize(df, check):
    check_repeats(check)
    yield (
        "support",
        check.groupby(control.KEYS, as_index=False).agg(
            planned=("usable", "size"),
            available=("available", "sum"),
            used=("usable", "sum"),
        ),
    )
    yield "overall", control.summary(df, [])
    yield "law", control.summary(df, ["law"])
    active = df[df.method == "adaptive"].copy()
    active["some"] = active[["first", "second"]].max(axis=1) > 0.0
    yield (
        "agreement",
        active.groupby([*control.KEYS, "law"], as_index=False).agg(
            cases=("site", "size"),
            pair=("pair", "mean"),
            triple=("triple", "mean"),
            pair_weight=("first", "mean"),
            triple_weight=("second", "mean"),
            used=("some", "sum"),
        ),
    )
    # The leave-one-population table concerns the main vector comparison.
    focus = df[
        (df.panel == "vector")
        & (df.n == 20000)
        & (df.law == "pair")
        & (df.policy == "selected")
    ]
    yield (
        "omit",
        pd.concat(
            [
                control.summary(focus[focus.site != s], []).assign(omit=s)
                for s in sorted(focus.site.unique())
            ],
            ignore_index=True,
        ),
    )


def report(a):
    run.protocol(a)
    df, check = collect(a)
    folder = a.out / ("initial" if a.initial else "summary")
    folder.mkdir(exist_ok=True)
    for name, x in summarize(df, check):
        x.to_csv(folder / (name + ".csv"), index=False)
        print(name, len(x))


if __name__ == "__main__":
    p = base.parser()
    p.add_argument("--initial", action="store_true")
    args = p.parse_args()
    if not args.frozen:
        p.error("requires frozen comparison")
    report(args)
