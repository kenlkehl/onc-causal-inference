"""Match predictions on the same trials and evaluate learned orientations."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import (
    blind_outcomes as study,
)
from . import (
    group_design,
    group_studies,
    metrics,
    product_population,
    product_records,
    product_report,
    product_trials,
)


def trial_scores(a, plan):
    rows = []
    choices = [
        ("mixed", "rotate", False),
        ("original", "soft", False),
        *((name, name, True) for name in study.NEW),
    ]
    for n in product_records.CONTEXT:
        for i in range(product_population.NUM):
            ref = None
            for method, view, fresh in choices:
                path = a.out / "search" if fresh else a.root / "product_trials"
                record = json.loads(
                    product_trials.path(path, view, n, i, False).read_text()
                )
                source = a.frozen if fresh else plan["trials"]
                product_trials.validate(
                    record, product_trials.header(source, view, n, i, False)
                )
                if ref is None:
                    ref = record["items"]
                for law, entry in record["items"].items():
                    values = entry["stats"]["adjusted"]
                    if entry["labels"] != ref[law]["labels"]:
                        raise ValueError("different factual draw")
                    study.paired(
                        ref[law]["stats"]["adjusted"],
                        [values],
                        ["cvar", "tvar", "dvar"],
                    )
                    study.paired(
                        ref[law]["stats"]["same"],
                        [entry["stats"]["same"]],
                        list(values),
                    )
                    rows.append(
                        {
                            **entry["labels"],
                            **values,
                            "method": method,
                            "n": n,
                            "ot": "binary",
                            "category": product_report.category(law),
                        }
                    )
    df = pd.DataFrame(rows)
    if df.duplicated(["n", "seed", "law", "method"]).any():
        raise ValueError("duplicated input")
    return df


def intervals(data):
    mass = (
        np.vstack([np.ones(product_population.NUM), product_report.boot_counts()])
        / product_population.NUM
    )
    rows = []
    for (n, law), by in data.groupby(["n", "law"]):
        scores = {k: product_report.resample(b, mass) for k, b in by.groupby("method")}
        for method, values in scores.items():
            if method == "check":
                continue
            for metric, reference in values.items():
                diff = scores["check"][metric] - reference
                lo, hi = np.quantile(diff[1:], [0.025, 0.975])
                rows.append(
                    {
                        "n": n,
                        "law": law,
                        "method": method,
                        "metric": metric,
                        "delta": diff[0],
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return pd.DataFrame(rows)


def vector_scores(a, plan):
    old = a.root / "group_vectors/device"
    check = argparse.Namespace(panel="vectors", frozen=plan["groups"])
    output = []
    for i in range(group_design.SITES):
        for label in study.labels(i):
            ref = json.loads(study.group_file(old, label).read_text())
            group_studies.inspect(check, label, ref)
            node = json.loads(study.group_file(a.out / "studies", label).read_text())
            study.group_check(ref, node, label, a.frozen)
            estimates = node["stats"].copy()
            for x in ref["fits"][-1]["reports"]:
                name = x["view"]
                estimates[name] = x["scores"]["reference"]
                estimates[name + "_guard"] = x["scores"]["guarded"]
            for method, row in estimates.items():
                output.append({**label, "method": method, **row})
    d = pd.DataFrame(output)
    if (
        d.duplicated(["site", "ot", "policy", "law", "method"]).any()
        or d.groupby(["site", "ot", "policy", "law"]).method.nunique().ne(7).any()
    ):
        raise ValueError("unpaired groups")
    return d


def combined(frame, by):
    rows = []
    keys = ["ot", "method", *by]
    for key, rows0 in frame.groupby(keys):
        avg = rows0.mean(numeric_only=True)
        unit = 1.0 if key[0] == "continuous" else 100.0
        scores = metrics.metrics(avg, unit)
        if "inside" in avg and np.isfinite(avg.inside):
            if not rows0.inside.notna().all():
                raise ValueError("mixed groups and overall")
            scores.update(
                inside=unit * np.sqrt(avg.inside),
                outside=unit * np.sqrt(avg.outside),
                fraction=avg.separated,
                proportion=avg.proportion,
            )
        rows.append(
            {**dict(zip(keys, key, strict=True)), **scores, "cases": len(rows0)}
        )
    return pd.DataFrame(rows)


def report(a, plan):
    out = a.out / "summary"
    out.mkdir(exist_ok=True)

    def emit(name, b):
        print(name, len(b), flush=True)
        b.to_csv(out / (name + ".csv"), index=False)

    if a.panel == "trials":
        x = trial_scores(a, plan)
        for table, keys in [
            ("trials", []),
            ("categories", ["category"]),
            ("effects", ["law"]),
            ("strength", ["law", "band"]),
        ]:
            emit(table, metrics.summary(x, ["n", "method", *keys]))
        emit("uncertainty", intervals(x))
    else:
        x = vector_scores(a, plan)
        groups = x[x.law.isin(group_design.CELLS)]
        for table, keys in [
            ("subgroups", []),
            ("subgroup_inputs", ["source"]),
            ("subgroup_policy", ["source", "policy"]),
        ]:
            emit(table, combined(groups, keys))
        emit("subgroup_laws", combined(x, ["source", "law"]))
        emit("subgroup_cases", combined(x, ["source", "policy", "law"]))
        emit("subgroup_sites", combined(groups, ["source", "site"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/reader_work"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--frozen", required=True)
    p.add_argument("--panel", choices=["trials", "groups"], required=True)
    a = p.parse_args()
    _, plan = study.protocol(a)
    report(a, plan)
