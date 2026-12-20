"""Score average effects and both arm means in paired moment experiments."""

import json

import numpy as np
import pandas as pd

from . import interaction_moments as run


def check_baseline(fits, arm, key, gap):
    if abs((arm[1] - arm[0]) - fits["dbias"]) > 1.0e-8:
        raise ValueError("signed errors disagree")
    if not np.isclose(fits["dave"], fits["dbias"] ** 2, atol=1.0e-10):
        raise ValueError("invalid average effect")
    return (*arm, key, gap)


def earlier(a, panel, view, item):
    i, j, law, policy, ot = item["key"]
    if panel == "histories":
        path = (
            a.work
            / "clinical_adjust"
            / "studies"
            / run.clinical.DEVELOP[i]
            / f"{j}_{law}_{policy}.json"
        )
        data = json.loads(path.read_text())
        info = data["meta"]
        if (
            run.extra_panel.checksum(info) != item["signature"]
            or info["version"] != run.CLINICAL
            or (info["site"], info["trial"], info["interaction"], info["policy"])
            != (run.clinical.DEVELOP[i], j, law, policy)
        ):
            raise ValueError("clinical study mismatch")
        fits = data["arm"][view][ot]["fits"]
        gap = info["unadjusted_gap"][ot]
        records = ("reference", "shift")
    else:
        key = (i, j, law, policy, ot)
        file = run.reference.file(a.work / "selection", key)
        data = run.reference.verify(json.loads(file.read_text()), key, run.VECTORS)
        if item["signature"] != data["sample"]:
            raise ValueError("different vector study")
        fits = data["scores"]
        gap = data["labels"]["bias_expected"]
        records = ("reference", "shift", "joint")
    if policy in ("random", "randomized"):
        gap = 0.0
    return [
        check_baseline(fits[k], (fits[k]["cbias"], fits[k]["tbias"]), k, gap)
        for k in records
    ]


def extend(a, panel, view, item, include):
    arms = item["errors"].copy()
    gap = np.nan
    if include:
        for left, right, name, gap in earlier(a, panel, view, item):
            arms[name] = [left, right]
        # Equal-weight combinations of predictions have the corresponding
        # combination of signed errors, exactly for each arm.
        for name in ("guarded", "pair", "triple"):
            arms["half_" + name] = 0.5 * (np.asarray(arms[name]) + arms["reference"])
    return arms, gap


def collect(a, panels, include):
    rows = []
    support = []
    for panel in panels:
        for i in range(run.sites(panel)):
            for view, n in run.groups(panel):
                file = run.path(a, panel, i, view, n)
                info = run.validate(
                    json.loads(file.read_text()), run.header(a, panel, i, view, n)
                )
                for item in info:
                    _, _, law, policy, ot = item["key"]
                    label = {
                        "panel": view,
                        "n": n,
                        "site": i,
                        "law": law,
                        "ot": ot,
                        "policy": "random"
                        if policy in ("random", "randomized")
                        else "selected",
                    }
                    support.append({**label, "supported": int(bool(item["errors"]))})
                    if not item["errors"]:
                        continue
                    d = item["diagnostic"]
                    arms, gap = extend(a, panel, view, item, include)
                    for method, (u, v) in arms.items():
                        rows.append(
                            {
                                **label,
                                "method": method,
                                "control": u,
                                "treated": v,
                                "gap": gap,
                                "change": v - u,
                                "z2": d["test"][0],
                                "z3": d["test"][1],
                                "active": int(d["weight"][0] > 0),
                                "third": int(d["weight"][1] > 0),
                                "capped": max(d["limited"]),
                            }
                        )
    return pd.DataFrame(rows), pd.DataFrame(support)


KEYS = ["panel", "n", "ot", "policy"]


def summary(frame, extra):
    rows = []
    keys = KEYS + list(extra) + ["method"]
    for k, f in frame.groupby(keys):
        a = 1.0 if f.ot.iloc[0] == "continuous" else 100.0
        err = f.change.to_numpy() * a
        gap = f.gap.to_numpy() * a
        rows.append(
            {
                **dict(zip(keys, k, strict=True)),
                "cases": len(err),
                "avg": np.sqrt(np.mean(err**2)),
                "bias": err.mean(),
                "mae": np.mean(abs(err)),
                "worst": abs(err).max(),
                "arm0": a * np.sqrt(np.mean(f.control**2)),
                "arm1": a * np.sqrt(np.mean(f.treated**2)),
                "slope": gap @ err / (gap @ gap) if (gap @ gap) > 1.0e-10 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def write(a, panels, include):
    df, coverage = collect(a, panels, include)
    if len(panels) == 1:
        df, coverage = df[df.panel != "vector"], coverage[coverage.panel != "vector"]
    out = a.out / (
        "summary"
        if include and len(panels) > 1
        else ("clinical" if include else "initial")
    )
    out.mkdir(exist_ok=True)

    def emit(name, frame):
        print(name, len(frame))
        frame.to_csv(out / (name + ".csv"), index=False)

    emit(
        "support",
        coverage.groupby(KEYS, as_index=False).agg(
            total=("supported", "size"), supported=("supported", "sum")
        ),
    )
    emit("overall", summary(df, []))
    emit("law", summary(df, ["law"]))
    one = df[df.method == "guarded"]
    rates = one.groupby([*KEYS, "law"], as_index=False).agg(
        cases=("active", "size"),
        active=("active", "sum"),
        cubic=("third", "sum"),
        limited=("capped", "sum"),
        pair_score=("z2", "mean"),
        cubic_score=("z3", "mean"),
    )
    emit("activation", rates)
    primary = df[(df.policy == "selected") & (df.law == "pair")]
    omitted = []
    for _, d in primary.groupby("panel"):
        for site in sorted(d.site.unique()):
            omitted.append(summary(d[d.site != site], []).assign(excluded=site))
    emit("omit", pd.concat(omitted))


if __name__ == "__main__":
    p = run.parser()
    p.add_argument("--scope", choices=("initial", "clinical", "final"), default="final")
    args = p.parse_args()
    if not args.frozen:
        p.error("require a fitted study")
    run.protocol(args)
    write(
        args,
        ("histories",) if args.scope == "clinical" else run.PANELS,
        args.scope != "initial",
    )
