"""Paired, destination-aware scoring of fixed and factual trajectory combinations."""

import json

import numpy as np

from . import crossover_trial, metrics, reader_trials
from .confirm_models import digest

METHODS = (
    "means",
    *(
        k + "_" + m
        for k in ("text", "combined")
        for m in ("base", "curves", "half", "adaptive")
    ),
)
MEASURES = ("cate", "avg", "arm", "ccal", "tcal", "gain")


def validate(case, expected, *, file=None):
    if case["info"] != expected or not expected["sample"]:
        raise ValueError("mismatched trial")
    if any(
        case["details"][k] != expected[k] for k in ("ot", "policy", "law", "repeat")
    ):
        raise ValueError("incorrect study labels")
    if (
        file is not None
        and case["supported"]
        and digest(file.with_suffix(".npz")) != case["forecasts"]
    ):
        raise ValueError("different forecasts")
    if not case["supported"]:
        if case["rows"] or case["weights"]:
            raise ValueError("unsupported follow-up included")
        return
    if set(case["weights"]) != {"text", "combined"} or any(
        not 0 <= x <= 1 for x in case["weights"].values()
    ):
        raise ValueError("invalid study weights")
    a = case["rows"]
    if len(a) != 2 * len(METHODS) or {(z["method"], z["origin"]) for z in a} != {
        (m, o) for m in METHODS for o in ("internal", "external")
    }:
        raise ValueError("incomplete comparison")
    for z in a:
        if not all(
            np.isfinite(v) for k, v in z.items() if k not in ("method", "origin")
        ):
            raise ValueError("nonfinite score")
        if abs(z["dmse"] - z["dave"] - z["dcmse"]) > 1.0e-9:
            raise ValueError("incorrect error decomposition")
    for origin in ("internal", "external"):
        for column in ("cvar", "tvar", "dvar"):
            if np.ptp([z[column] for z in a if z["origin"] == origin]) > 1.0e-12:
                raise ValueError("unpaired targets")


def retrieve(folder, key, groups, destination, samples):
    import pandas as pd

    cases = []
    records = []
    for i, s in enumerate(groups):
        for protocol in crossover_trial.design():
            name, rep, law = protocol
            for ot in reader_trials.ENDPOINTS:
                for policy in reader_trials.POLICIES:
                    d = json.loads(
                        destination(folder, i, protocol, ot, policy).read_text()
                    )
                    expect = {
                        "lock": key,
                        "index": i,
                        "setting": name,
                        "repeat": rep,
                        "law": law,
                        "ot": ot,
                        "policy": policy,
                        "sample": samples[i, protocol, ot, policy],
                    }
                    validate(
                        d, expect, file=destination(folder, i, protocol, ot, policy)
                    )
                    tags = {
                        "family": s.family,
                        "site": i,
                        "setting": name,
                        "law": law,
                        "repeat": rep,
                        "ot": ot,
                        "policy": policy,
                        "censor": d["details"]["censor"],
                        "n": s.n,
                        "horizon": d["details"]["horizon"],
                    }
                    cases.append(
                        {
                            **tags,
                            "supported": d["supported"],
                            "sample": expect["sample"],
                            **d["weights"],
                        }
                    )
                    for v in d["rows"]:
                        records.append({**tags, **v})
    df = pd.DataFrame(cases)
    if df["sample"].duplicated().any():
        raise ValueError("duplicate trial")
    return df, pd.DataFrame(records)


def balanced(frame):
    """Give a third of the pooled squared-error weight to each source family."""
    import pandas as pd

    result = []
    for (ot, origin, method), df in frame.groupby(["ot", "origin", "method"]):
        means = df.groupby("setting").mean(numeric_only=True)
        if set(means.index) != set(crossover_trial.FAMILIES):
            raise ValueError("missing study setting")
        results = metrics.metrics(means.mean(), 1.0 if ot == "continuous" else 100.0)
        result.append(
            {"ot": ot, "origin": origin, "method": method, "cases": len(df), **results}
        )
    return pd.DataFrame(result)


def paired(frame):
    """Contrast with the corresponding base, outcome by outcome."""
    import pandas as pd

    changes = []
    for (ot, origin, setting), g in frame.groupby(["ot", "origin", "setting"]):
        for k in ("text", "combined"):
            ref = k + "_base"
            key = ["site", "law", "repeat", "policy"]
            base = g[g.method == ref].set_index(key).sort_index()
            for extension in ("curves", "half", "adaptive"):
                method = k + "_" + extension
                new = g[g.method == method].set_index(key).sort_index()
                if not new.index.equals(base.index) or not base.index.is_unique:
                    raise ValueError("unmatched study rows")
                result = {
                    "ot": ot,
                    "origin": origin,
                    "setting": setting,
                    "method": method,
                    "reference": ref,
                    "cases": len(base),
                    "win": float(np.mean(new.dmse < base.dmse)),
                }
                scale = 1.0 if ot == "continuous" else 100.0
                diffs = []
                for omit in [None, *sorted(g.site.unique())]:
                    keep = base.index.get_level_values("site") != omit
                    a, b = [
                        metrics.metrics(x[keep].mean(numeric_only=True), scale)
                        for x in (new, base)
                    ]
                    diffs.append([a[v] - b[v] for v in MEASURES])
                for j, col in enumerate(MEASURES):
                    v = np.asarray(diffs)[:, j]
                    result.update(
                        {
                            col: v[0],
                            col + "_min": v[1:].min(),
                            col + "_max": v[1:].max(),
                        }
                    )
                changes.append(result)
    return pd.DataFrame(changes)


def report(folder, key, groups, destination, samples):
    cases, frame = retrieve(folder, key, groups, destination, samples)
    out = folder / "summary"
    out.mkdir(exist_ok=True, parents=True)
    cases.groupby(["setting", "ot", "policy", "censor"]).supported.agg(
        ["count", "sum"]
    ).to_csv(out / "coverage.csv")
    cases.loc[cases.supported].groupby(["setting", "ot", "policy"])[
        ["text", "combined"]
    ].mean().reset_index().to_csv(out / "weights.csv", index=False)
    for f, cols in (
        ("overall", []),
        ("setting", ["setting"]),
        ("site", ["site", "setting"]),
        ("law", ["setting", "law"]),
        ("policy", ["setting", "policy"]),
        ("censor", ["setting", "censor"]),
    ):
        rows = frame[frame.ot == "rmst"] if f == "censor" else frame
        metrics.summary(rows, ["origin", "ot", "method", *cols]).to_csv(
            out / f"{f}.csv", index=False
        )
    balanced(frame).to_csv(out / "balanced.csv", index=False)
    paired(frame).to_csv(out / "paired.csv", index=False)
    print(
        "conditions",
        len(cases),
        "supported",
        cases.supported.sum(),
        "scores",
        len(frame),
        flush=True,
    )
