"""Paired product corrections on development cases with unchanged inputs."""

import argparse
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from oci.estimator_lab import network
from oci.representation_lab import contrast_search, threshold_products

from . import device_subgroups, extra_panel, group_studies, metrics, reader_eval
from . import projection_studies as trial
from . import projection_summary as report
from .development import Example

SOURCE = "a4028f954246121411786936eef2335731edfa9e5207de15ee382f54252d8091"


def protocol(a):
    original = a.work / "projection"
    if original.resolve() == a.out.resolve():
        raise ValueError("use a separate comparison output")
    trial.protocol(
        SimpleNamespace(
            out=original, work=a.work, model=a.model, device="cuda", frozen=SOURCE
        )
    )
    design = {
        "comparison": SOURCE,
        "methods": list(contrast_search.METHODS),
        "implementation": reader_eval.file_sha(
            [
                Path(__file__),
                Path(contrast_search.__file__),
                Path(report.__file__),
                Path(threshold_products.__file__),
            ]
        ),
        "dtype": "float32",
        "device": "cuda",
    }
    key = extra_panel.checksum(design)
    path = a.out / "protocol.json"
    if not path.exists() and not a.frozen:
        a.out.mkdir(parents=True, exist_ok=True)
        extra_panel.put(path, design)
    if (a.frozen and a.frozen != key) or json.loads(path.read_text()) != design:
        raise ValueError("changed comparison")
    return key


def check(record, prior, frozen):
    old = prior["result"]
    if (
        record["protocol"] != frozen
        or record["labels"] != prior["labels"]
        or record["condition"] != old["condition"]
        or set(record["views"]) != set(old["estimates"])
    ):
        raise ValueError("unpaired inputs")
    for key, d in record["views"].items():
        ref = old["estimates"][key]
        if d["features"] != ref["features"] or set(d["estimates"]) != set(
            contrast_search.METHODS
        ):
            raise ValueError("inconsistent forecasts")
        m = np.asarray(d["mass"])
        if (
            m.shape != (4,)
            or (m < 0).any()
            or not np.isclose(m.sum(), 1.0, atol=1.0e-5)
        ):
            raise ValueError("invalid interaction evidence")
        expected = ref["scores"]["reference"]
        for name, values in d["estimates"].items():
            if (
                set(values) != set(expected)
                or not np.isfinite(list(values.values())).all()
                or any(
                    values[k] != expected[k]
                    for k in ("cvar", "tvar", "dvar", "local_n", "others_n")
                )
                or not np.isclose(
                    values["dmse"] * old["query"],
                    values["local_total"] + values["others_total"],
                )
            ):
                raise ValueError("different patients")
            if name == "hybrid":
                np.testing.assert_allclose(
                    [values[k] for k in expected],
                    list(expected.values()),
                    atol=1.0e-7,
                    rtol=1.0e-7,
                )


def read_parent(a, q):
    previous = json.loads(trial.path(a.work / "projection", q).read_text())
    trial.validate(previous, q, SOURCE)
    return previous


def fit(a):
    start = monotonic()
    model = network.load(a.model)
    for i in a.indices:
        plans, sources = trial.patient_inputs(a, i)
        for q in trial.identities(a.panel, i, a.outcomes):
            dest = trial.path(a.out, q)
            previous = read_parent(a, q)
            if dest.is_file():
                check(json.loads(dest.read_text()), previous, a.frozen)
                continue
            case, e, member, _ = trial.generate(plans, q, a.work)
            record = {
                "protocol": a.frozen,
                "condition": group_studies.case_hash(case),
                "labels": q,
                "views": {},
            }
            for key, x in sources.items():
                s = group_studies.fit_inputs(x, len(e), case, q["ot"])
                if not trial.support(s):
                    continue
                forecasts, change = contrast_search.predict(
                    s, model, device="cuda", dtype=torch.float32
                )
                example = Example(s, case.target, case.unit, {})
                record["views"][key] = {
                    "features": metrics.fingerprint(example),
                    "mass": change.mass.tolist(),
                    "terms": change.terms,
                    "estimates": {
                        k: trial.score(v, example, member) for k, v in forecasts.items()
                    },
                }
            check(record, previous, a.frozen)
            reader_eval.write(dest, record)
            print(
                i,
                q["ot"],
                q["family"],
                q["law"],
                q["step"],
                q["policy"],
                round(monotonic() - start, 2),
                flush=True,
            )
            if a.smoke:
                return


def summarize(a):
    support = []
    frames = []
    for panel, number in trial.COUNTS.items():
        for i in range(number):
            for q in trial.identities(panel, i):
                prev = read_parent(a, q)
                record = json.loads(trial.path(a.out, q).read_text())
                check(record, prev, a.frozen)
                details = prev["result"]
                desc = {**q, **{k: details[k] for k in ("eligible", "n", "censor")}}
                support.append(desc)
                for view, info in record["views"].items():
                    for key, scores in info["estimates"].items():
                        frames.append(
                            {
                                **desc,
                                "method": key,
                                "view": view,
                                "terms": info["terms"],
                                **{f"mass{j}": v for j, v in enumerate(info["mass"])},
                                **scores,
                            }
                        )
    cases = pd.DataFrame(support)
    rows = pd.DataFrame(frames)
    if cases.duplicated(
        ["panel", "site", "ot", "family", "law", "step", "policy"]
    ).any() or len(rows) != 2 * cases.eligible.sum() * len(contrast_search.METHODS):
        raise ValueError("incomplete paired design")
    out = a.out / "summary"
    out.mkdir(exist_ok=True)

    def emit(name, df):
        df.to_csv(out / (name + ".csv"), index=False)
        print(name, len(df))

    emit(
        "support",
        cases.groupby(["panel", "ot", "policy", "censor"], as_index=False).agg(
            planned=("eligible", "size"), used=("eligible", "sum")
        ),
    )
    rows["effect"] = np.where(rows.law.isin(["zero", "common"]), "constant", "varied")
    for key, by in [
        ("overall", []),
        ("status", ["effect", "policy"]),
        ("law", ["law", "step", "policy"]),
        ("site", ["site", "policy"]),
        ("family", ["family", "effect", "policy"]),
    ]:
        emit(key, report.summarize(rows, [*report.BASE, *by, "method"]))
    mass = rows[rows.method == "project"]
    emit(
        "evidence",
        mass.groupby([*report.BASE, "law", "step", "policy"], as_index=False)[
            ["terms", *[f"mass{i}" for i in range(4)]]
        ].mean(),
    )
    # Keep method names explicit outside the generic paired-resampling helper.
    names = {"project": "project", "reference": "hybrid", "bag": "half"}
    selected = rows[rows.method.isin(names.values())].copy()
    selected["method"] = selected["method"].map({v: k for k, v in names.items()})
    pairs = report.paired(selected, [*report.BASE, "policy", "effect"])
    pairs["reference"] = pairs["reference"].map(names)
    emit("paired", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    parser.add_argument("--panel", choices=tuple(trial.COUNTS))
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument(
        "--outcomes", nargs="+", choices=trial.OUTCOMES, default=trial.OUTCOMES
    )
    parser.add_argument("--frozen")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if (
        bool(args.indices) != bool(args.panel)
        or bool(args.frozen) != (bool(args.panel) ^ args.report)
        or (args.report and args.panel)
    ):
        parser.error("specify either a frozen study subset or the full report")
    key = protocol(args)
    if not args.frozen:
        print(key)
    elif args.report:
        summarize(args)
    else:
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(0.105)
        with device_subgroups.isolated_solver("cuda"):
            fit(args)
