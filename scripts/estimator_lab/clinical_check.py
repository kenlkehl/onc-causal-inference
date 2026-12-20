"""Paired activation and error study on simulated cancer records in development."""

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch

from oci.estimator_lab import network
from oci.representation_lab import repeatable_selection as check
from oci.representation_lab import residual_block, selection_product, tensor_arms

from . import clinical_selection as design
from . import device_subgroups, extra_panel, metrics, reader_eval, reader_panel
from . import reader_trials as sim
from .confirm_models import digest
from .development import Example
from .history import DEVELOP
from .transport_eval import PROJECTION

VIEWS = ("notes", "measured")
FILES = ("recorded/develop", "whole/pfn/values/develop")
N = reader_panel.N
WIDTH = 24


def signature(a):
    if digest(a.model) != PROJECTION or N != 4096 or N != reader_eval.CONTEXT:
        raise ValueError("different estimator or cohort size")
    code = [
        Path(m.__file__)
        for m in (
            check,
            selection_product,
            residual_block,
            tensor_arms,
            design,
            device_subgroups,
            extra_panel,
            metrics,
            reader_eval,
            reader_panel,
            sim,
        )
    ]
    code.extend(sorted(Path(network.__file__).parent.glob("*.py")))
    code.append(Path(__file__))
    return {
        "code": {"/".join(x.parts[-2:]): digest(x) for x in code},
        "model": PROJECTION,
        "device": a.device,
        "folders": list(FILES),
        "cohorts": list(DEVELOP),
        "table": digest(a.root / "train" / "documented.fp64.npy"),
        "inputs": {
            site: [digest(a.work / folder / (site + ".npz")) for folder in FILES]
            for site in DEVELOP
        },
        "n": N,
        "query": 512,
        "principal": WIDTH,
        "methods": list(check.METHODS),
        "views": list(VIEWS),
        "threshold": check.LIMIT,
        "repeats": design.REPEATS,
        "mechanisms": list(design.LAWS),
        "policies": list(sim.POLICIES),
        "outcomes": list(sim.ENDPOINTS),
    }


def protocol(a):
    spec = signature(a)
    key = extra_panel.checksum(spec)
    file = a.out / "plan.json"
    if not a.frozen and not file.exists():
        a.out.mkdir(parents=True, exist_ok=True)
        extra_panel.put(file, spec)
    if (a.frozen and key != a.frozen) or json.loads(file.read_text()) != spec:
        raise ValueError("different data, algorithms or study")
    return key


def patients(a, i):
    item = DEVELOP[i] + ".npz"
    with np.load(a.work / FILES[0] / item, allow_pickle=False) as f:
        rows, large = f["rows"], f["view_large"]
    with np.load(a.work / FILES[1] / item, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["rows"], rows)
        if str(f["group"]) != "develop":
            raise ValueError("unexpected set of patients")
        numbers = f["view_pfn"]
    table = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")[rows]
    if (
        len(rows) != N + 512
        or len(np.unique(rows)) != len(rows)
        or table.shape != (len(rows), 78)
        or large.shape != (len(rows), 144)
        or numbers.shape != (len(rows), 80)
    ):
        raise ValueError("different representation")
    mixed = np.column_stack([large, numbers]).astype(float)
    reference = table[:, np.random.default_rng([150874, i]).permutation(table.shape[1])]
    return sim.ranks(table, N), {"notes": mixed, "measured": reference}


def cases(i):
    return product([i], range(design.REPEATS), design.LAWS, sim.POLICIES)


def source(case):
    return {
        **case.description,
        "hash": reader_eval.study_id(case),
        "patient_means": reader_eval.oracle_id(case),
        "supported": int(reader_eval.supported(case)),
    }


def verify(row, spec):
    meta = row["meta"]
    if meta != spec or set(row["arm"]) != set(VIEWS):
        raise ValueError("different clinical study")
    used = [ot for ot in sim.ENDPOINTS if meta["draws"][ot]["supported"]]
    for label in VIEWS:
        results = row["arm"][label]
        if sorted(results) != sorted(used) or "binary" not in results:
            raise ValueError("different support by method")
        main = results["binary"]["check"]
        fixed = (
            "selected",
            "checked",
            "intersection",
            "criterion",
            "test",
            "basis",
            "strength",
            "r2",
            "degree",
        )
        for ot in used:
            data = results[ot]
            fits = data["fits"]
            report = data["check"]
            if (
                set(fits) != set(check.METHODS)
                or any(main[k] != report[k] for k in fixed)
                or any(not np.isfinite(z) for k, z in report.items() if k != "basis")
                or main["checked"] != int(main["test"] <= check.LIMIT)
                or main["selected"] != int(main["criterion"] <= check.LIMIT)
                or main["intersection"] != main["checked"] * main["selected"]
            ):
                raise ValueError("different search across endpoints")
            for name, guard in (
                ("shift", "selected"),
                ("prognosis", "selected"),
                ("repeat", "checked"),
                ("repeat_prognosis", "checked"),
                ("intersect", "intersection"),
            ):
                if not main[guard] and fits["reference"] != fits[name]:
                    raise ValueError("inactive correction changed predictions")
            for result in fits.values():
                if not np.isfinite(list(result.values())).all() or not np.isclose(
                    result["dvar"], meta["draws"][ot]["variation"] ** 2, atol=1.0e-10
                ):
                    raise ValueError("unmatched patient targets")
                for term in "ctd":
                    if not np.isclose(
                        result[term + "mse"],
                        result[term + "ave"] + result[term + "cmse"],
                        atol=1.0e-10,
                    ):
                        raise ValueError("invalid error decomposition")
    return row


def scenario(a, index, u):
    i, rep, law, policy = index
    path = a.out / "studies" / DEVELOP[i] / f"{rep}_{law}_{policy}.json"
    surface = design.mechanism(u, N, i, law, rep)
    study = {ot: sim.observe(surface, ot, policy) for ot in sim.ENDPOINTS}
    label = {
        "version": a.frozen,
        "site": DEVELOP[i],
        "trial": rep,
        "interaction": law,
        "policy": policy,
        "draws": {k: source(v) for k, v in study.items()},
        "unadjusted_gap": {
            ot: design.expected_bias(surface, ot) for ot in sim.ENDPOINTS
        },
    }
    for case in study.values():
        np.testing.assert_array_equal(case.treatment, study["binary"].treatment)
    return path, label, study


def run(a):
    model = network.load(a.model)
    start = monotonic()
    for i in a.indices:
        u, views = patients(a, i)
        prepared = {
            key: check.Consistency.fit(x[:N], x[N:], width=WIDTH)
            for key, x in views.items()
        }
        previous = {}
        for index in cases(i):
            dest, spec, study = scenario(a, index, u)
            if dest.exists():
                verify(json.loads(dest.read_text()), spec)
                continue
            results = {}
            for label, x in views.items():
                treatment = study["binary"].treatment
                key = label, sha256(treatment.tobytes()).digest()
                if key not in previous:
                    previous[key] = prepared[label].search(treatment)
                fitted = previous[key]
                forecasts = {}
                for ot, case in study.items():
                    if not reader_eval.supported(case):
                        continue
                    # The only information available for prediction is Study.
                    s = reader_eval.observed(x, case, ot)
                    baseline = extra_panel.predict(s, model)
                    alternatives, info = fitted.alternatives(s, baseline)
                    ex = Example(s, case.target, case.unit, {})
                    scores = {k: metrics.score(v, ex) for k, v in alternatives.items()}
                    forecasts[ot] = {"fits": scores, "check": info}
                results[label] = forecasts
            reader_panel.atomic(dest, verify({"meta": spec, "arm": results}, spec))
            print(*index, round(monotonic() - start, 2), flush=True)
            if index[2:] == (design.LAWS[-1], sim.POLICIES[-1]):
                previous.clear()


def collect(a):
    stats = []
    choices = []
    coverage = []
    for i in range(len(DEVELOP)):
        u, _ = patients(a, i)
        for index in cases(i):
            path, spec, _ = scenario(a, index, u)
            record = verify(json.loads(path.read_text()), spec)
            header = {k: spec[k] for k in ("site", "trial", "interaction", "policy")}
            for ot, entry in spec["draws"].items():
                coverage.append({**header, **entry, "gap": spec["unadjusted_gap"][ot]})
            for view, data in record["arm"].items():
                choices.append({**header, "view": view, **data["binary"]["check"]})
                for ot, fit in data.items():
                    for method, scores in fit["fits"].items():
                        stats.append(
                            {
                                **header,
                                "view": view,
                                "ot": ot,
                                "method": method,
                                **scores,
                            }
                        )
    rows = pd.DataFrame(stats)
    detail = pd.DataFrame(choices)
    cov = pd.DataFrame(coverage)
    terms = ["site", "trial", "interaction", "ot"]
    paired = cov.groupby(terms)
    if (paired.size() != 2).any() or (paired.patient_means.nunique() != 1).any():
        raise ValueError("invalid pairing")
    pair = cov[(cov.policy == "random") & cov.interaction.isin(["pair", "separate"])]
    if (pair.groupby(["site", "trial", "ot"])["hash"].nunique() != 1).any():
        raise ValueError("unpaired controls")
    if len(rows) != len(VIEWS) * len(check.METHODS) * cov.supported.sum():
        raise ValueError("missing scores")
    return rows, detail, cov


def report(a):
    frame, detail, cov = collect(a)
    out = a.out / "summary"
    out.mkdir(exist_ok=True)
    cov.to_csv(out / "inventory.csv", index=False)
    detail.to_csv(out / "details.csv", index=False)
    choice = detail.groupby(["view", "policy", "interaction"]).agg(
        studies=("test", "size"),
        selected=("selected", "sum"),
        repeat=("checked", "sum"),
        intersection=("intersection", "sum"),
        r2=("r2", "mean"),
    )
    choice.to_csv(out / "activation.csv")
    # All randomized controls in a given draw have identical assignment. Count
    # only distinct choices when checking activation on those controls.
    distinct = detail[detail.policy == "random"]
    keep = ["site", "trial", "view"]
    if (distinct.groupby(keep)[["test", "criterion"]].nunique() > 1).any().any():
        raise ValueError("changed random assignment across a matched set")
    distinct.drop_duplicates(keep).groupby("view").agg(
        studies=("test", "size"),
        selected=("selected", "sum"),
        repeat=("checked", "sum"),
        intersection=("intersection", "sum"),
    ).to_csv(out / "randomized.csv")
    for k, terms in (
        ("overall", []),
        ("policy", ["policy"]),
        ("conditional", ["interaction", "policy"]),
        ("population", ["site", "interaction", "policy"]),
    ):
        metrics.summary(frame, ["ot", "view", "method", *terms]).to_csv(
            out / (k + ".csv"), index=False
        )
    focus = frame[
        (frame.policy == "observed") & frame.interaction.isin(["pair", "triple"])
    ]
    omit = [
        metrics.summary(
            focus[focus.site != site], ["ot", "view", "method", "interaction"]
        ).assign(removed=site)
        for site in DEVELOP
    ]
    pd.concat(omit).to_csv(out / "omit.csv", index=False)
    print(len(cov), len(frame), len(cov) - cov.supported.sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    parser.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    parser.add_argument("--indices", type=int, nargs="+", choices=range(len(DEVELOP)))
    parser.add_argument("--frozen")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    key = protocol(args)
    if not args.frozen:
        if args.indices or args.report:
            parser.error("freeze a signature first")
        print(key)
    elif bool(args.indices) == args.report:
        parser.error("provide indices or request a report")
    elif args.report:
        report(args)
    else:
        torch.set_num_threads(1)
        if args.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.10)
        with device_subgroups.isolated_solver(args.device):
            run(args)
