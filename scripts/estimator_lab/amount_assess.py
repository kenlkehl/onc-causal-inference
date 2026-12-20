"""Frozen extension of the raw-path study to text-only measurement grouping."""

import argparse
import json
import time
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from oci.estimator_lab import network
from oci.trajectory_learning.observations import Records

from . import (
    extra_panel,
    metrics,
    path_panel,
    path_study,
    reader_eval,
    reader_panel,
    reader_trials,
)
from .confirm_models import digest
from .history import DEVELOP

VIEWS = {
    "words": "view_large+view_bins_word",
    "distribution": "view_large+view_bins_density",
    "both": "view_large+view_bins_joint",
    "grouped": "view_large+view_cut",
    "unlabeled": "view_unlabeled_phrase+view_bins_joint",
}


def roots(a):
    return (
        a.work / "recorded/develop",
        a.work / "foreground/develop",
        a.work / "tree/values/develop",
        a.out / "values/develop",
    )


def lock(a):
    source = path_panel.protocol(
        SimpleNamespace(
            out=a.work / "pathway", work=a.work, model=a.model, series=a.series
        )
    )
    if source != json.loads((a.work / "pathway/protocol.json").read_text()):
        raise ValueError("different original experiment")
    data = {
        "reference": extra_panel.checksum(source),
        "program": digest(Path(__file__)),
        "version": 1,
        "views": VIEWS,
        "inputs": {
            key: [digest(r / (key + ".npz")) for r in roots(a)] for key in DEVELOP
        },
    }
    tag = extra_panel.checksum(data)
    mark = a.out / "path_protocol.json"
    if a.frozen is None:
        if not mark.exists():
            extra_panel.put(mark, data)
        if json.loads(mark.read_text()) != data:
            raise ValueError("changed secondary data")
        print(tag, flush=True)
    elif a.frozen != tag or json.loads(mark.read_text()) != data:
        raise ValueError("store changed after freezing")
    return data


def run(a, info):
    start = time.monotonic()
    model = network.load(a.model)
    for i in a.indices:
        key = DEVELOP[i]
        raw, tags = reader_panel.payload(i, roots(a), tuple(VIEWS.values()))
        values = {k: raw[v] for k, v in VIEWS.items()}
        for name, view in VIEWS.items():
            s = info["inputs"][key]
            if tags[view] != [
                s[int(name == "unlabeled")],
                s[2 if name == "grouped" else 3],
            ]:
                raise ValueError("unmatched inputs")
        with np.load(roots(a)[0] / (key + ".npz"), allow_pickle=False) as f:
            rows = f["rows"]
        paths = path_study.Paths.collect(
            Records.load(a.series / (key + ".npz"), rows), reader_panel.N
        )
        dest = a.out / "paths" / key
        for law in path_study.LAWS:
            surface = path_study.mechanism(paths, i, law)
            for ot, policy in product(reader_trials.ENDPOINTS, reader_trials.POLICIES):
                case = reader_trials.observe(surface, ot, policy)
                target = dest / f"{law}_{ot}_{policy}.json"
                spec = {
                    "frozen": a.frozen,
                    "cohort": key,
                    "study": reader_eval.study_id(case),
                    "supported": reader_eval.supported(case),
                }
                if target.exists():
                    if json.loads(target.read_text())["spec"] != spec:
                        raise ValueError("different observations")
                    continue
                scores = (
                    {
                        k: reader_eval.estimate(x, case, ot, model, False)
                        for k, x in values.items()
                    }
                    if spec["supported"]
                    else {}
                )
                reader_eval.write(
                    target,
                    {"spec": spec, "details": case.description, "scores": scores},
                )
                print(
                    key, law, ot, policy, round(time.monotonic() - start, 1), flush=True
                )
        diagnostic = {
            name: path_panel.component_probe(x, paths.z, paths.n).tolist()
            for name, x in values.items()
        }
        reader_eval.write(
            dest / "probes.json",
            {
                "frozen": a.frozen,
                "diagnostic": diagnostic,
                "channels": paths.z.shape[1],
            },
        )


def verified(older, newer, old_key, new_key):
    a, b = older["spec"], newer["spec"]
    if (
        a["frozen"] != old_key
        or b != {**a, "frozen": new_key}
        or older["details"] != newer["details"]
    ):
        raise ValueError("unpaired simulated conditions")
    for row, names in [(older, {"means", *path_panel.VIEWS}), (newer, set(VIEWS))]:
        if set(row["scores"]) != (names if a["supported"] else set()):
            raise ValueError("incomplete result")
    if set(older["scores"]) & set(newer["scores"]):
        raise ValueError("overlapping conditions")
    return {**older["scores"], **newer["scores"]}


def measurements(folder):
    rows = []
    for key in DEVELOP:
        stats = json.loads((folder / (key + ".json")).read_text())
        if set(stats) != {"word", "density", "joint"}:
            raise ValueError("missing measurement condition")
        for k, entry in stats.items():
            if not (
                0
                <= entry["kept_correct"]
                <= entry["correct"]
                <= entry["tested"]
                <= entry["mentions"]
                and entry["kept_correct"] <= entry["selected"] <= entry["tested"]
                and 0 <= entry["mixed"] <= entry["occupied"] <= entry["mentions"]
            ):
                raise ValueError("impossible measurement counts")
            rows.append({"cohort": key, "method": k, **entry})
    return pd.DataFrame(rows)


def report(a, data):
    cases = []
    probes = []
    for key in DEVELOP:
        first = a.work / "pathway/studies" / key
        second = a.out / "paths" / key
        for law, ot, policy in product(
            path_study.LAWS, reader_trials.ENDPOINTS, reader_trials.POLICIES
        ):
            name = f"{law}_{ot}_{policy}.json"
            x, y = [
                json.loads((folder / name).read_text()) for folder in (first, second)
            ]
            v = verified(x, y, data["reference"], a.frozen)
            d = x["details"]
            if (d["ot"], d["policy"], d["law"], x["spec"]["cohort"]) != (
                ot,
                policy,
                law,
                key,
            ):
                raise ValueError("unexpected observations")
            for method, val in v.items():
                cases.append(
                    {
                        "cohort": key,
                        "method": method,
                        "family": "individual" if law in path_study.LAWS[:4] else law,
                        **d,
                        **val,
                    }
                )
        for f, tag, names in [
            (first, data["reference"], path_panel.VIEWS),
            (second, a.frozen, VIEWS),
        ]:
            z = json.loads((f / "probes.json").read_text())
            if z["frozen"] != tag or set(z["diagnostic"]) != set(names):
                raise ValueError("missing measurement probe")
            for k, v in z["diagnostic"].items():
                probes.append(
                    {
                        "cohort": key,
                        "method": k,
                        "channels": z["channels"],
                        **dict(zip(path_study.LAWS[:4], v, strict=True)),
                    }
                )
    fr = pd.DataFrame(cases)
    if not np.isfinite(fr.dmse).all():
        raise ValueError("nonfinite scores")
    a.report.mkdir(parents=True, exist_ok=True)
    measurements(roots(a)[-1]).to_csv(a.report / "recognition.csv", index=False)
    pd.DataFrame(probes).to_csv(a.report / "probes.csv", index=False)
    for by in ("overall", "cohort", "law", "family", "policy", "size"):
        metrics.summary(
            fr, ("ot", "method", *([by] if by != "overall" else []))
        ).to_csv(a.report / (by + ".csv"), index=False)
    pd.concat(
        [metrics.summary(fr[fr.cohort != key]).assign(omit=key) for key in DEVELOP],
        ignore_index=True,
    ).to_csv(a.report / "omit.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--series", type=Path, default=Path("lab/series/data/develop"))
    p.add_argument("--frozen")
    p.add_argument("--report", type=Path)
    p.add_argument("--indices", type=int, nargs="+", choices=range(6))
    args = p.parse_args()
    if not args.frozen and (args.report or args.indices):
        p.error("freeze first")
    info = lock(args)
    if args.frozen:
        if args.report:
            report(args, info)
        elif args.indices:
            run(args, info)
        else:
            p.error("specify the cohort indices to run")
