"""Factual prediction study of subgroups with unusual treatment effects.

The two panels are exploratory and have no reserved patients. Build one
study per condition and verify that every reader saw the identical cohort.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from oci.representation_lab import group_effect as ge
from oci.representation_lab import risk_shape, thresholds

from . import (
    binary_information,
    clean_panel,
    extra_panel,
    metrics,
    reader_eval,
    reader_panel,
    reader_trials,
)
from . import group_design as design
from .confirm_models import digest
from .development import Example
from .history import DEVELOP
from .transport_eval import PROJECTION

LOCATIONS = ("recorded", "whole/pfn/values", "foreground", "language/graph")
VIEWS = {
    "history": "view_large",
    "amount": "view_large+view_pfn",
    "series": "view_large+view_series",
    "words": "view_unlabeled_phrase+view_graph_grouped",
}
TARGETS = ("binary", "continuous", "rmst")
METHODS = ("means", *ge.METHODS)


def names(panel):
    if panel == "clinical":
        return list(DEVELOP)
    if panel == "vectors":
        return [f"design{i:02d}" for i in range(design.SITES)]
    raise ValueError("invalid set of studies")


def versions(panel):
    return ("table", *(VIEWS if panel == "clinical" else ("rotation",)))


def sources(panel, i):
    return design.SOURCES if panel == "clinical" else (design.SOURCES[i % 2],)


def protocol(a):
    model = digest(a.model)
    if model != PROJECTION:
        raise ValueError("unknown baseline model")
    modules = [
        ge,
        risk_shape,
        thresholds,
        binary_information,
        design,
        clean_panel,
        extra_panel,
        metrics,
        reader_eval,
        reader_panel,
        reader_trials,
    ]
    spec = {
        "version": 1,
        "panel": a.panel,
        "model": model,
        "outcomes": list(TARGETS),
        "populations": names(a.panel),
        "assignment": list(reader_trials.POLICIES),
        "approaches": list(METHODS),
        "views": list(versions(a.panel)),
        "contrasts": [list(v) for v in design.conditions()],
        "device": a.device,
        "implementation": reader_eval.file_sha(
            [
                Path(__file__),
                *[Path(m.__file__) for m in modules],
                *sorted(Path(network.__file__).parent.glob("*.py")),
            ]
        ),
    }
    if a.panel == "clinical":
        spec.update(
            views_clinical=VIEWS,
            sources=list(LOCATIONS),
            table=digest(Path("lab/rich_arrays/train/documented.fp64.npy")),
            inputs={
                k: [
                    digest(a.work / source / "develop" / (k + ".npz"))
                    for source in LOCATIONS
                ]
                for k in DEVELOP
            },
        )
    lock = a.out / "protocol.json"
    key = extra_panel.checksum(spec)
    if a.frozen is None and not lock.exists():
        reader_eval.write(lock, spec)
    if (a.frozen is not None and a.frozen != key) or json.loads(
        lock.read_text()
    ) != spec:
        raise ValueError("protocol changed")
    if a.frozen is None:
        print(key)
    return spec


def load(a, i, spec):
    if a.panel == "clinical":
        x = clean_panel.inputs(i)[0]
        roots = [a.work / key / "develop" for key in LOCATIONS]
        matrices, tag = reader_panel.payload(i, roots, list(VIEWS.values()))
        if set(spec["inputs"][DEVELOP[i]]) != {
            v for group in tag.values() for v in group
        }:
            raise ValueError("feature source changed")
        inputs = {k: matrices[v] for k, v in VIEWS.items()}
        n = clean_panel.N
    else:
        x, rot = design.synthetic(i)
        n = design.SIZES[-1]
        inputs = {"rotation": rot}
    order = np.random.default_rng([351668, i]).permutation(x.shape[1])
    return x, n, {"table": x[:, order], **inputs}


def labels(panel, i, source, ot):
    for law, level in design.conditions():
        for policy in reader_trials.POLICIES:
            yield {
                "site": names(panel)[i],
                "source": source,
                "ot": ot,
                "law": law,
                "step": level,
                "policy": policy,
            }


def location(a, info):
    return (
        a.out
        / "conditions"
        / info["site"]
        / info["source"]
        / info["ot"]
        / (info["law"] + "-" + info["step"] + "-" + info["policy"] + ".json")
    )


def subset(case, n):
    return replace(
        case,
        treatment=case.treatment[:n],
        response=case.response[:n],
        event=None if case.event is None else case.event[:n],
    )


def fit_inputs(matrix, nfull, case, ot):
    n = len(case.treatment)
    return Study(
        matrix[:n],
        case.treatment,
        case.response,
        matrix[nfull:],
        ot,
        case.event,
        case.horizon,
    )


def case_hash(case):
    import hashlib

    h = hashlib.sha256()
    for x in (
        case.treatment,
        case.response,
        case.event,
        case.target,
        case.horizon,
        case.unit,
    ):
        if x is not None:
            a = np.asarray(x, dtype="<f8")
            h.update(np.asarray(a.shape, dtype="<i8").tobytes())
            h.update(a.tobytes())
    return h.hexdigest()


def score(out, ex, members):
    result = metrics.score(out, ex)
    tau = np.diff(ex.target, axis=1).ravel() / ex.unit
    estimate = np.diff(out, axis=1).ravel() / ex.unit
    # Treat the higher outcome as preferred, splitting ties.
    utility_loss = abs(tau) * ((1 - np.sign(tau) * np.sign(estimate)) / 2)
    result["regret"] = float(utility_loss.mean())
    if members is not None:
        if (
            members.dtype != bool
            or members.shape != tau.shape
            or members.all()
            or not members.any()
        ):
            raise ValueError("need both groups")
        gap = tau[members].mean() - tau[~members].mean()
        recovered = estimate[members].mean() - estimate[~members].mean()
        if (
            abs(gap) < 1.0e-9
            or np.ptp(tau[members]) > 1.0e-9
            or np.ptp(tau[~members]) > 1.0e-9
        ):
            raise ValueError("not a two-group contrast")
        result.update(
            inside=float(((estimate - tau)[members] ** 2).mean()),
            outside=float(((estimate - tau)[~members] ** 2).mean()),
            minority_loss=float(utility_loss[members].mean()),
            separated=float(recovered / gap),
            gap=float(abs(gap)),
            predicted_gap=float(np.sign(gap) * recovered),
            proportion=float(members.mean()),
        )
    return result


def sizes(panel):
    return (clean_panel.N,) if panel == "clinical" else design.SIZES


def fit(a, plan, info, case, e, matrices, model):
    ot = info["ot"]
    law = info["law"]
    members = plan.levels[law][plan.n :] if law in design.CELLS else None
    runs = []
    for n in sizes(a.panel):
        c = subset(case, n)
        base = {
            "n": n,
            "draw": case_hash(c),
            "censor": c.description["censor"],
            "supported": reader_eval.supported(c),
        }
        fitted = []
        if base["supported"]:
            for view, matrix in matrices.items():
                s = fit_inputs(matrix, plan.n, c, ot)
                outputs, facts = ge.predict(s, model, device=a.device)
                outputs["means"] = extra_panel.means(s)
                ex = Example(s, case.target, case.unit, {})
                scores = {k: score(pred, ex, members) for k, pred in outputs.items()}
                fitted.append(
                    {
                        "view": view,
                        "features": metrics.fingerprint(ex),
                        "diagnostics": facts,
                        "scores": scores,
                    }
                )
        if ot == "binary":
            means, _ = design.risks(plan, law, info["step"], ot)
            base["nats"] = binary_information.distance(means[:n], e[:n])[0]
        runs.append({"meta": base, "reports": fitted})
    return runs


def run(a, spec):
    start = time.monotonic()
    model = network.load(a.model)
    for i in a.indices:
        x, n, matrices = load(a, i, spec)
        for source in sources(a.panel, i):
            plan = design.design(x, n, i, source, a.panel == "clinical")
            for ot in a.outcomes:
                for info in labels(a.panel, i, source, ot):
                    path = location(a, info)
                    case, e = design.observe(
                        plan, info["law"], info["step"], ot, info["policy"]
                    )
                    header = {
                        "labels": info,
                        "case": case_hash(case),
                        "protocol": a.frozen,
                    }
                    if path.exists():
                        report = json.loads(path.read_text())
                        if report["header"] != header:
                            raise ValueError("changed simulation")
                        inspect(a, info, report)
                        continue
                    runs = fit(a, plan, info, case, e, matrices, model)
                    report = {"header": header, "fits": runs}
                    inspect(a, info, report)
                    reader_eval.write(path, report)
                    print(
                        i,
                        source,
                        ot,
                        info["law"],
                        info["step"],
                        info["policy"],
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )


def inspect(a, info, data):
    header = data["header"]
    fits = data["fits"]
    if (
        header["protocol"] != a.frozen
        or header["labels"] != info
        or [r["meta"]["n"] for r in fits] != list(sizes(a.panel))
        or header["case"] != fits[-1]["meta"]["draw"]
    ):
        raise ValueError("invalid study metadata")
    reference = None
    for rec in fits:
        methods = rec["reports"]
        expected = versions(a.panel) if rec["meta"]["supported"] else ()
        if tuple(m["view"] for m in methods) != expected:
            raise ValueError("unpaired comparison")
        for m in methods:
            if set(m["scores"]) != set(METHODS):
                raise ValueError("missing method")
            facts = m["diagnostics"]
            if not np.isclose(
                sum(facts[f"probability{k}"] for k in range(4)), 1.0, atol=1.0e-5
            ):
                raise ValueError("unmatched diagnostic probabilities")
            for key, values in m["scores"].items():
                if not np.isfinite(list(values.values())).all():
                    raise ValueError("nonfinite result")
                if reference is None:
                    reference = values
                for c in "ctd":
                    if (
                        abs(reference[c + "var"] - values[c + "var"]) > 1.0e-9
                        or abs(
                            values[c + "mse"] - values[c + "cmse"] - values[c + "ave"]
                        )
                        > 1.0e-8
                    ):
                        raise ValueError("different true outcome or averaging error")
                if info["law"] in design.CELLS:
                    p = values["proportion"]
                    if (
                        not 0 < p < 1
                        or abs(
                            p * values["inside"]
                            + (1 - p) * values["outside"]
                            - values["dmse"]
                        )
                        > 1.0e-9
                    ):
                        raise ValueError("subgroup errors inconsistent")
                if key in ("common", "means") and values["dpvar"] > 1.0e-9:
                    raise ValueError("expected a constant contrast")
                if (
                    facts["weight"] == 0.0
                    and key == "guarded"
                    and values != m["scores"]["reference"]
                ):
                    raise ValueError("zero weight changed predictions")


def collect(a):
    import pandas as pd

    coverage = []
    fits = []
    for i in range(len(names(a.panel))):
        for source in sources(a.panel, i):
            for ot in TARGETS:
                for info in labels(a.panel, i, source, ot):
                    record = json.loads(location(a, info).read_text())
                    inspect(a, info, record)
                    category = (
                        "group"
                        if info["law"] in design.CELLS
                        else (
                            "common" if info["law"] in ("zero", "common") else "other"
                        )
                    )
                    for rec in record["fits"]:
                        row = {**info, "category": category, **rec["meta"]}
                        coverage.append(row)
                        for v in rec["reports"]:
                            for method, values in v["scores"].items():
                                fits.append(
                                    {
                                        **row,
                                        "view": v["view"],
                                        "method": method,
                                        **v["diagnostics"],
                                        **values,
                                    }
                                )
    return pd.DataFrame(fits), pd.DataFrame(coverage)


def grouped(data, by):
    import pandas as pd

    keys = ["ot", "n", *by, "view", "method"]
    reference = data[data.method == "reference"]
    pair = ["site", "source", "draw", "n", "ot", "law", "step", "policy", "view"]
    data = data.merge(
        reference[pair + ["dmse"]].rename(columns={"dmse": "base_mse"}),
        how="left",
        on=pair,
        validate="many_to_one",
    )
    data["better"] = (data.dmse < data.base_mse - 1.0e-12).astype(float)
    data["worse"] = (data.dmse > data.base_mse + 1.0e-12).astype(float)
    if len(data) == 0 or data["base_mse"].isna().any():
        raise ValueError("missing comparator")
    agg = data.groupby(keys)
    m = agg.mean(numeric_only=True)
    sizes = agg.size()
    rows = []
    for groups, s in m.iterrows():
        v = dict(zip(keys, groups, strict=True))
        scale = 1.0 if v["ot"] == "continuous" else 100.0
        result = {
            **v,
            "cases": int(sizes[groups]),
            **metrics.metrics(s, scale),
            "regret": s.regret * scale,
            "guard_weight": s.weight,
            "better": s.better,
            "worse": s.worse,
            "delta_cate": scale * (np.sqrt(s.dmse) - np.sqrt(s.base_mse)),
        }
        if "inside" in s and np.isfinite(s.inside):
            # Equal weight to studies in all subgroup-specific summaries.
            result.update(
                inside=scale * np.sqrt(s.inside),
                outside=scale * np.sqrt(s.outside),
                true_gap=s.gap * scale,
                estimated_gap=s.predicted_gap * scale,
                fraction=s.separated,
                proportion=s.proportion,
                minority_regret=scale * s.minority_loss,
            )
        rows.append(result)
    return pd.DataFrame(rows)


def report(a):
    data, coverage = collect(a)
    d = a.report
    d.mkdir(exist_ok=True, parents=True)
    coverage.to_csv(d / "coverage.csv", index=False)
    cells = data[data.category == "group"].copy()
    # Primary comparison pools all designed intersections.
    for key, by in {
        "overall": [],
        "scale": ["step"],
        "factors": ["source", "step"],
        "assignment": ["policy", "step"],
        "case": ["law", "step"],
        "setting": ["source", "law", "step", "policy"],
        "site": ["site", "step"],
    }.items():
        grouped(cells, by).to_csv(d / (key + ".csv"), index=False)
    rest = data[data.category != "group"]
    grouped(rest, ["law", "step", "policy"]).to_csv(d / "controls.csv", index=False)
    grouped(data, ["category"]).to_csv(d / "category.csv", index=False)
    grouped(data, []).to_csv(d / "all.csv", index=False)
    info = cells[cells.ot == "binary"].copy()
    info["signal"] = np.select(
        [info.nats < 3, info.nats < 12, info.nats < 24],
        ["under3", "3to12", "12to24"],
        default="atLeast24",
    )
    grouped(info, ["signal"]).to_csv(d / "information.csv", index=False)
    print(
        "studies",
        len(coverage),
        "supported",
        coverage.supported.sum(),
        "predictions",
        len(data),
    )


def main(a):
    torch.set_num_threads(1)
    spec = protocol(a)
    if not a.frozen:
        return
    if a.report:
        report(a)
        return
    if (
        not a.indices
        or any(i not in range(len(names(a.panel))) for i in a.indices)
        or len(a.indices) != len(set(a.indices))
        or len(a.outcomes) != len(set(a.outcomes))
    ):
        raise ValueError("use distinct supported designs")
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.10)
    run(a, spec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=["vectors", "clinical"])
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    parser.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    parser.add_argument("--frozen")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--indices", nargs="+", type=int)
    parser.add_argument("--outcomes", nargs="+", choices=TARGETS, default=TARGETS)
    parser.add_argument("--report", type=Path)
    main(parser.parse_args())
