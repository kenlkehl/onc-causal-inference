"""Does learning a relative risk pattern from factual responses improve benefit?

Use independent mathematical simulations and new mechanisms on the six
development cohorts. These are entirely separate from the reserved study.
"""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from oci.representation_lab import risk_shape

from . import (
    binary_information,
    clean_panel,
    extra_panel,
    metrics,
    reader_eval,
    reader_panel,
)
from . import risk_profiles as sim
from .confirm_models import digest
from .development import Example
from .history import DEVELOP
from .transport_eval import PROJECTION

SOURCES = (
    "recorded",
    "foreground",
    "anonymous/values",
    "tree/values",
    "language/graph",
    "language/occupancy",
)
VIEWS = {
    "phrases": "view_unlabeled_phrase",
    "correlated": "view_graph_grouped",
    "context": "view_unlabeled_phrase+view_graph_grouped",
    "occurrence": "view_graph_grouped+view_uncovered",
    "visits": "view_unlabeled_phrase+view_clock+view_cut",
    "complete": "view_unlabeled_phrase+view_clock+view_cut+view_graph_grouped+view_uncovered",
    "historical": "view_large",
}
METHODS = ("reference", "constant", "bounded", "profile", "separated", "half")
READERS = (*VIEWS, "documented")


def sites(panel):
    if panel == "clinical":
        return list(DEVELOP)
    if panel != "formula":
        raise ValueError("unknown panel")
    return [f"draw{i:02d}" for i in range(sim.PANELS)]


def roots(a):
    return [a.work / label / "develop" for label in SOURCES]


def key(a):
    code = [
        Path(m.__file__)
        for m in (
            risk_shape,
            sim,
            reader_panel,
            reader_eval,
            metrics,
            binary_information,
            clean_panel,
            extra_panel,
        )
    ]
    model = digest(a.model)
    if model != PROJECTION:
        raise ValueError("expected the trained hybrid")
    locations = sites(a.panel)
    spec = {
        "panel": a.panel,
        "model": model,
        "version": 1,
        "ot": "binary",
        "sites": locations,
        "laws": list(sim.LAWS),
        "assignments": list(sim.POLICIES),
        "methods": list(METHODS),
        "program": reader_eval.file_sha(
            [Path(__file__), *code, *sorted(Path(network.__file__).parent.glob("*.py"))]
        ),
    }
    if a.panel == "clinical":
        spec.update(
            readers=VIEWS,
            sources=list(SOURCES),
            data={
                site: [digest(p / (site + ".npz")) for p in roots(a)]
                for site in locations
            },
            table=digest(Path("lab/rich_arrays/train/documented.fp64.npy")),
        )
    result = extra_panel.checksum(spec)
    lock = a.out / "protocol.json"
    if not a.frozen:
        if not lock.exists():
            reader_eval.write(lock, spec)
        if json.loads(lock.read_text()) != spec:
            raise ValueError("different previous plan")
        print(result, flush=True)
    elif a.frozen != result or json.loads(lock.read_text()) != spec:
        raise ValueError("frozen design differs")
    return spec


def inputs(a, i, spec):
    if a.panel == "formula":
        x = sim.artificial(i)
        values = {}
        n = max(sim.SIZES)
    else:
        x, _, _ = clean_panel.inputs(i)
        matrices, tags = reader_panel.payload(i, roots(a), list(VIEWS.values()))
        valid = spec["data"][DEVELOP[i]]
        if {v for t in tags.values() for v in t} != set(valid):
            raise ValueError("different clinical features")
        values = {k: matrices[tag] for k, tag in VIEWS.items()}
        n = reader_panel.N
    order = np.random.default_rng([809034, i]).permutation(x.shape[1])
    return x, n, {**values, "documented": x[:, order]}


def cases(panel, i):
    clinical = panel == "clinical"
    strengths = (
        ("small", "large") if clinical else (("large",) if i % 2 else ("small",))
    )
    for strength, law, policy, n in product(
        strengths, sim.LAWS, sim.POLICIES, (reader_panel.N,) if clinical else sim.SIZES
    ):
        yield {
            "cohort": sites(panel)[i],
            "size": strength,
            "law": law,
            "policy": policy,
            "n": n,
        }


def readers(panel):
    return READERS if panel == "clinical" else ("documented",)


def title(a, labels, view):
    name = "-".join(str(labels[k]) for k in ("size", "law", "policy", "n"))
    return a.out / "draws" / labels["cohort"] / (name + "-" + view + ".json")


def hash_data(*xs):
    import hashlib

    h = hashlib.sha256()
    for x in xs:
        x = np.asarray(x, dtype="<f8")
        h.update(np.asarray(x.shape, dtype="<i8").tobytes())
        h.update(x.tobytes())
    return h.hexdigest()


def experiment(a):
    spec = key(a)
    if not a.frozen:
        return
    if a.report:
        report(a)
        return
    start = time.monotonic()
    if (
        a.indices is None
        or not a.indices
        or any(i < 0 or i >= len(sites(a.panel)) for i in a.indices)
        or len(set(a.indices)) != len(a.indices)
    ):
        raise ValueError("supply distinct population indices")
    model = network.load(a.model)
    for i in a.indices:
        x, total, views = inputs(a, i, spec)
        if set(views) != set(readers(a.panel)):
            raise ValueError("missing feature views")
        for step, labels in enumerate(cases(a.panel, i)):
            s = sim.population(
                x,
                total,
                i,
                clinical=a.panel == "clinical",
                large=labels["size"] == "large",
            )
            n = labels["n"]
            arm, y, truth, target, e = s.observations(
                labels["law"], labels["policy"], n
            )
            tag = hash_data(arm, y, truth, target, e)
            # No target, assignment probability or simulation parameter is
            # passed as a feature or as an input to the treatment estimator.
            for view, value in views.items():
                path = title(a, labels, view)
                meta = {"frozen": a.frozen, "labels": labels, "view": view, "draw": tag}
                if path.exists():
                    if json.loads(path.read_text())["meta"] != meta:
                        raise ValueError("changed cached result")
                    continue
                study = Study(value[:n], arm, y, value[total:], "binary")
                forecasts, prob = risk_shape.predict(study, model)
                ex = Example(study, target, 1.0, {})
                scores = {k: metrics.score(out, ex) for k, out in forecasts.items()}
                unadjusted = metrics.score(extra_panel.means(study), ex)
                dist = binary_information.distance(truth, e)[0]
                diagnostics = {
                    "nats": dist,
                    "level": float(truth.mean()),
                    "context_ate": float(np.diff(truth).mean()),
                    "frequency": float(arm.mean()),
                    "prevalence": float(e.mean()),
                }
                data = {
                    "meta": meta,
                    "target": hash_data(target),
                    "scores": scores,
                    "means": unadjusted,
                    "family": prob,
                    "diagnostics": diagnostics,
                }
                reader_eval.write(path, data)
                print(
                    i,
                    step + 1,
                    view,
                    labels["law"],
                    n,
                    round(time.monotonic() - start, 2),
                    flush=True,
                )


def parse(a):
    rows = []
    design = []
    for i in range(len(sites(a.panel))):
        for labels in cases(a.panel, i):
            seen = None
            for view in readers(a.panel):
                payload = json.loads(title(a, labels, view).read_text())
                meta = payload["meta"]
                if meta != {
                    "labels": labels,
                    "view": view,
                    "frozen": a.frozen,
                    "draw": meta["draw"],
                }:
                    raise ValueError("wrong condition")
                match = (
                    meta["draw"],
                    payload["target"],
                    payload["means"],
                    payload["diagnostics"],
                )
                if seen is None:
                    seen = match
                if match != seen:
                    raise ValueError("different assignments or targets")
                scores = payload["scores"]
                family = payload["family"]
                if (
                    set(scores) != set(METHODS)
                    or set(family) != set(risk_shape.FAMILIES)
                    or not np.isclose(sum(family.values()), 1)
                    or min(family.values()) < 0
                ):
                    raise ValueError("missing method or profile")
                base = {**labels, "view": view, "ot": "binary"}
                design.append(
                    {
                        **base,
                        "target": payload["target"],
                        **payload["diagnostics"],
                        **family,
                    }
                )
                for method, m in {**scores, "means": payload["means"]}.items():
                    if not np.isfinite(list(m.values())).all() or any(
                        not np.isclose(
                            m[k + "mse"], m[k + "ave"] + m[k + "cmse"], atol=1e-11
                        )
                        or not np.isclose(
                            m[k + "var"], payload["means"][k + "var"], atol=1e-11
                        )
                        for k in "ctd"
                    ):
                        raise ValueError("inconsistent errors")
                    if method == "constant" and m["dpvar"] > 1.0e-13:
                        raise ValueError("constant forecast varied")
                    if labels["law"] in ("zero", "additive") and m["dvar"] > 1.0e-13:
                        raise ValueError("common difference varied")
                    rows.append({**base, "method": method, **m})
    return rows, design


def report(a):
    import pandas as pd

    cases, design = parse(a)
    tab = pd.DataFrame(cases)
    details = pd.DataFrame(design)
    if (details.groupby(["cohort", "size", "law"]).target.nunique() != 1).any():
        raise ValueError("query targets changed with study size or policy")
    if not np.allclose(
        details.groupby(["cohort", "size", "law", "n", "policy"])
        .prevalence.std()
        .fillna(0.0),
        0,
    ):
        raise ValueError("different assignment across readers")
    # Context population averaged risks can vary across response links.
    # The mean differences match at the maximum nested sample size.
    full = max(details.n)
    contrasts = (
        details[(details.law != "zero") & (details.n == full)]
        .groupby(["cohort", "size"])
        .context_ate
    )
    if (contrasts.max() - contrasts.min()).max() > 1e-9:
        raise ValueError("unmatched effects")
    out = a.report
    out.mkdir(exist_ok=True, parents=True)
    details.drop(columns="target").to_csv(out / "conditions.csv", index=False)
    keys = ["ot", "view", "method"]
    tab["group"] = tab.law.map(
        {
            "zero": "constant",
            "additive": "constant",
            "odds": "links",
            "relative": "links",
            "complement": "links",
            "threshold": "threshold",
            "single": "interactions",
            "pair": "interactions",
            "triple": "interactions",
        }
    )
    for folder, by in [
        ("overall", []),
        ("law", ["law"]),
        ("panel", ["group", "policy"]),
        ("cohort", ["group", "cohort"]),
        ("strength", ["size", "group"]),
        ("detailed", ["n", "policy", "law"]),
        ("sample", ["n", "group"]),
        ("sample_law", ["n", "law"]),
        ("assignment", ["policy"]),
    ]:
        metrics.summary(tab, keys + by).to_csv(out / (folder + ".csv"), index=False)
    omit = pd.concat(
        [
            metrics.summary(tab[tab.cohort != k], keys).assign(omitted=k)
            for k in sites(a.panel)
        ]
    )
    omit.to_csv(out / "omit.csv", index=False)
    print(len(tab), len(details), "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=["formula", "clinical"])
    p.add_argument("out", type=Path)
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--indices", nargs="+", type=int)
    p.add_argument("--frozen")
    p.add_argument("--report", type=Path)
    experiment(p.parse_args())
