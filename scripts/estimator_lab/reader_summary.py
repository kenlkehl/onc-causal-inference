"""Check pairing, completeness and units for the independent mechanism study."""

import json
from itertools import product

import numpy as np
import pandas as pd

from . import metrics, reader_outputs
from . import reader_trials as sim

# Chosen by chart membership before simulating any responses. See
# reader_membership for the check against the earlier repeated sampling.
NEW_PATIENTS = ("kidney_q04", "melanoma_q03")


def eligible(frame):
    keep = frame[frame.cohort.isin(NEW_PATIENTS)]
    if set(keep.cohort) != set(NEW_PATIENTS):
        raise ValueError("missing the independent patient populations")
    return keep


def score_frame(a, protocol, path_for):
    rows = []
    labels = []
    seen = set()
    choices = set(protocol["plan"]["methods"]) | {
        "routine",
        "documented",
        "both_routine",
        "means",
    }
    sites = protocol["groups"]
    for i, r, law, policy, endpoint in product(
        range(len(sites)), range(sim.REPEATS), sim.LAWS, sim.POLICIES, sim.ENDPOINTS
    ):
        path = path_for(a, i, r, law, policy, endpoint)
        data = json.loads(path.read_text())
        if protocol.get("forecasts"):
            reader_outputs.verify(path, data["scores"], data.get("forecasts", {}))
        elif data.get("forecasts"):
            raise ValueError("unexpected prediction archive")
        spec = data["spec"]
        label = spec["labels"]
        key = (
            spec["cohort"],
            label["repeat"],
            label["law"],
            label["policy"],
            label["ot"],
        )
        if (
            spec["frozen"] != a.frozen
            or key != (sites[i], r, law, policy, endpoint)
            or set(data["scores"]) != (choices if label["supported"] else set())
            or (not label["supported"] and endpoint != "rmst")
            or spec["digest"] in seen
        ):
            raise ValueError("missing, duplicate or different study")
        seen.add(spec["digest"])
        meta = {"cohort": spec["cohort"], **label, "oracle": spec["oracle"]}
        labels.append(meta)
        for method, d in data["scores"].items():
            if not np.isfinite(list(d.values())).all():
                raise ValueError("invalid measure")
            for k in ("c", "t", "d"):
                if not np.isclose(
                    d[k + "mse"], d[k + "ave"] + d[k + "cmse"], rtol=1e-10, atol=1.0e-10
                ):
                    raise ValueError("wrong error decomposition")
            if not (
                np.isclose(d["dbias"], d["tbias"] - d["cbias"])
                and np.isclose(d["dvar"], label["variation"] ** 2)
            ):
                raise ValueError("inconsistent patient effects or arms")
            rows.append({**meta, "method": method, **d})
    cases = pd.DataFrame(labels)
    both = cases.groupby(["cohort", "law", "repeat", "ot"])
    if (
        both.size().min() != 2
        or not both["oracle"].nunique(dropna=False).eq(1).all()
        or both[["ate", "variation", "risk", "risk_sd", "psmean"]].std().max().max()
        > 1.0e-8
    ):
        raise ValueError("policies do not share the same target population")
    df = pd.DataFrame(rows)
    if len(df) != cases.supported.sum() * len(choices) or df.columns.has_duplicates:
        raise ValueError("missing scores")
    return cases, df


def paired(df, ref):
    """Equal study weights. Leave out whole populations to show sensitivity."""
    entries = []
    keys = ["ot", "cohort", "law", "repeat", "policy"]
    columns = [
        "cate",
        "avg",
        "arm",
        "cal",
        "cerr",
        "terr",
        "ccal",
        "tcal",
        "gain",
        "bias",
        "pred",
    ]
    for endpoint, group in df.groupby("ot"):
        baseline = group[group.method == ref].set_index(keys).sort_index()
        other = group[group.method != ref]
        for method, rows in other.groupby("method"):
            variant = rows.set_index(keys).sort_index()
            if not baseline.index.equals(variant.index) or not baseline.index.is_unique:
                raise ValueError("unpaired rows")
            diff = []
            for excluded in [None, *sorted(group.cohort.unique())]:
                take = baseline.index.get_level_values("cohort") != excluded
                units = 1.0 if endpoint == "continuous" else 100.0
                a, b = [
                    metrics.metrics(x[take].mean(numeric_only=True), units)
                    for x in (baseline, variant)
                ]
                diff.append([b[k] - a[k] for k in columns])
            results = {
                "ot": endpoint,
                "reference": ref,
                "method": method,
                "win": float((variant.dmse < baseline.dmse).mean()),
            }
            for j, k in enumerate(columns):
                numbers = np.array(diff)[:, j]
                results[k] = numbers[0]
                results[k + "_lo"] = numbers[1:].min()
                results[k + "_hi"] = numbers[1:].max()
            entries.append(results)
    return pd.DataFrame(entries)


def report(a, protocol, path_for):
    cases, df = score_frame(a, protocol, path_for)
    summarize(cases, df, a.report)
    summarize(eligible(cases), eligible(df), a.report / "eligible")


def summarize(cases, df, out):
    out.mkdir(exist_ok=True, parents=True)
    cases.to_csv(out / "draws.csv", index=False)
    cases.groupby(["ot", "policy", "censor"]).supported.agg(["count", "sum"]).to_csv(
        out / "coverage.csv"
    )
    common = cases.groupby(["cohort", "law", "repeat", "ot"]).supported.transform("all")
    eligible = cases[common][["cohort", "law", "repeat", "ot", "policy"]]
    paired_policy = df.merge(eligible, how="inner", validate="many_to_one")
    metrics.summary(paired_policy, ["ot", "method", "policy"]).to_csv(
        out / "paired_policy.csv", index=False
    )
    df.to_csv(
        out / "scores.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    for name, cols in (
        ("overall", []),
        ("site", ["cohort"]),
        ("law", ["law"]),
        ("assignment", ["policy"]),
        ("strength", ["size"]),
        ("detail", ["law", "size", "policy"]),
    ):
        metrics.summary(df, ["ot", "method", *cols]).to_csv(
            out / (name + ".csv"), index=False
        )
    metrics.summary(df[df.ot == "rmst"], ["ot", "method", "policy", "censor"]).to_csv(
        out / "censor.csv", index=False
    )
    pd.concat([paired(df, k) for k in ("large", "both")]).to_csv(
        out / "paired.csv", index=False
    )
    print("conditions", len(cases), "scores", len(df), "methods", df.method.nunique())
