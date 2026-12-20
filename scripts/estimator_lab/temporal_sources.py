"""Compare anonymous numeric training objectives on the same temporal study.

No trajectory identities or measurements enter the model fitting interface.
The additional study conditions are joined by exact hashes and scored after
the forecasts have been formed.
"""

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
    amount_assess,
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

# Values added to an identical 144-coordinate shared/local text input.
READINGS = {
    "trial": ("whole/pfn", "view_pfn", 80),
    "trial_without": ("whole/masked", "view_masked", 80),
    "paired": ("paired_numbers", "view_linked_pfn", 128),
    "paired_without": ("paired_numbers", "view_linked_masked", 128),
    "dates": ("hidden_dates", "view_day_pfn", 128),
    "dates_without": ("hidden_dates", "view_day_masked", 128),
    "separate": ("hidden_dates", "view_day_separate", 128),
}
SCENARIOS = tuple(
    product(path_study.LAWS, reader_trials.ENDPOINTS, reader_trials.POLICIES)
)


def reference(a):
    params = SimpleNamespace(
        out=a.work / "pathway", work=a.work, model=a.model, series=a.series
    )
    data = path_panel.protocol(params)
    if data != json.loads((params.out / "protocol.json").read_text()):
        raise ValueError("initial trajectory studies differ")
    return extra_panel.checksum(data)


def folders(work):
    return (
        work / "recorded/develop",
        *sorted({work / v[0] / "values/develop" for v in READINGS.values()}),
    )


def lock(a):
    files = folders(a.work)
    spec = {
        "protocol": reference(a),
        "models": {k: list(v) for k, v in READINGS.items()},
        "inputs": {key: [digest(p / (key + ".npz")) for p in files] for key in DEVELOP},
        "method": digest(Path(__file__)),
        "second": digest(a.work / "discovered/path_protocol.json"),
    }
    key = extra_panel.checksum(spec)
    dest = a.out / "protocol.json"
    if not a.frozen and not dest.exists():
        dest.parent.mkdir(exist_ok=True, parents=True)
        extra_panel.put(dest, spec)
    if (a.frozen and a.frozen != key) or spec != json.loads(dest.read_text()):
        raise ValueError("different historical readers or protocols")
    return key, spec


def matrices(a, i, spec):
    files = folders(a.work)
    version = spec["inputs"][DEVELOP[i]]
    values, tags = reader_panel.load(i, files)
    if tags["view_large"] != version[0]:
        raise ValueError("different common text inputs")
    result = {}
    for name, (folder, k, p) in READINGS.items():
        if tags[k] != version[
            files.index(a.work / folder / "values/develop")
        ] or values[k].shape != (len(values["view_large"]), p):
            raise ValueError("different amount projection")
        result[name] = np.column_stack((values["view_large"], values[k]))
    return result


def identity(case, key, version):
    return {
        "cohort": key,
        "frozen": version,
        "study": reader_eval.study_id(case),
        "supported": reader_eval.supported(case),
    }


def checked(result, expected, description, names):
    if result["spec"] != expected or result["details"] != description:
        raise ValueError("observations differ")
    support = expected["supported"]
    if set(result["scores"]) != (set(names) if support else set()):
        raise ValueError("missing estimate")
    if any(not np.isfinite(list(r.values())).all() for r in result["scores"].values()):
        raise ValueError("nonfinite estimate")
    return result["scores"]


def original(work, key, name):
    primary = work / "pathway/studies" / key / name
    extension = work / "discovered/paths" / key / name
    return [json.loads(p.read_text()) for p in (primary, extension)]


def run(a, spec):
    start = time.monotonic()
    model = network.load(a.model)
    for i in a.indices:
        key = DEVELOP[i]
        x = matrices(a, i, spec)
        with np.load(folders(a.work)[0] / (key + ".npz"), allow_pickle=False) as f:
            rows = f["rows"]
        paths = path_study.Paths.collect(
            Records.load(a.series / (key + ".npz"), rows), reader_panel.N
        )
        folder = a.out / "forecasts" / key
        for law, ot, policy in SCENARIOS:
            surface = path_study.mechanism(paths, i, law)
            case = reader_trials.observe(surface, ot, policy)
            context = identity(case, key, a.frozen)
            file = f"{law}_{ot}_{policy}.json"
            target = folder / file
            before = json.loads((a.work / "pathway/studies" / key / file).read_text())
            checked(
                before,
                {**context, "frozen": spec["protocol"]},
                case.description,
                {"means", *path_panel.VIEWS},
            )
            if target.exists():
                checked(json.loads(target.read_text()), context, case.description, x)
                continue
            scores = (
                {
                    k: reader_eval.estimate(v, case, ot, model, False)
                    for k, v in x.items()
                }
                if context["supported"]
                else {}
            )
            item = {"spec": context, "scores": scores, "details": case.description}
            checked(item, context, case.description, x)
            reader_eval.write(target, item)
            print(key, law, ot, policy, round(time.monotonic() - start, 1), flush=True)
        probes = {
            k: path_panel.component_probe(z, paths.z, paths.n).tolist()
            for k, z in x.items()
        }
        reader_eval.write(
            folder / "probes.json",
            {"frozen": a.frozen, "diagnostic": probes, "channels": paths.z.shape[1]},
        )


def comparisons(frame):
    by = ["ot", "method"]
    if (
        frame.duplicated(["ot", "law", "policy", "cohort", "method"]).any()
        or frame.groupby(["ot", "law", "policy", "cohort"]).size().min()
        != frame.method.nunique()
    ):
        raise ValueError("unpaired methods")
    for tag in ("overall", "cohort", "family", "law", "policy", "size"):
        yield tag, metrics.summary(frame, by + ([] if tag == "overall" else [tag]))
    yield (
        "omit",
        pd.concat(
            [
                metrics.summary(frame[frame.cohort != key]).assign(omit=key)
                for key in sorted(set(frame.cohort))
            ],
            ignore_index=True,
        ),
    )


def report(a, spec):
    previous = json.loads((a.work / "discovered/path_protocol.json").read_text())
    if (
        previous["program"] != digest(Path(amount_assess.__file__))
        or previous["reference"] != spec["protocol"]
    ):
        raise ValueError("different second protocol")
    second = extra_panel.checksum(previous)
    results = []
    probes = []
    for key in DEVELOP:
        for law, ot, policy in SCENARIOS:
            filename = f"{law}_{ot}_{policy}.json"
            older, newer = original(a.work, key, filename)
            scores = amount_assess.verified(older, newer, spec["protocol"], second)
            here = json.loads((a.out / "forecasts" / key / filename).read_text())
            expect = {**older["spec"], "frozen": a.frozen}
            d = older["details"]
            if (d["law"], d["ot"], d["policy"], expect["cohort"]) != (
                law,
                ot,
                policy,
                key,
            ):
                raise ValueError("wrong path")
            further = checked(here, expect, d, READINGS)
            if set(scores) & set(further):
                raise ValueError("method names overlap")
            for k, r in {**scores, **further}.items():
                results.append(
                    {
                        "cohort": key,
                        "method": k,
                        "family": "single" if law in path_study.LAWS[:4] else law,
                        **d,
                        **r,
                    }
                )
        for folder, names, stamp in [
            (a.out / "forecasts", READINGS, a.frozen),
            (a.work / "pathway/studies", path_panel.VIEWS, spec["protocol"]),
            (a.work / "discovered/paths", amount_assess.VIEWS, second),
        ]:
            q = json.loads((folder / key / "probes.json").read_text())
            if q["frozen"] != stamp or set(q["diagnostic"]) != set(names):
                raise ValueError("different measurement estimates")
            for m, z in q["diagnostic"].items():
                probes.append(
                    {
                        "cohort": key,
                        "method": m,
                        "channels": q["channels"],
                        **dict(zip(path_study.LAWS[:4], z, strict=True)),
                    }
                )
    dest = a.out / "summary"
    dest.mkdir(parents=True, exist_ok=True)
    for k, df in comparisons(pd.DataFrame(results)):
        df.to_csv(dest / (k + ".csv"), index=False)
    pd.DataFrame(probes).to_csv(dest / "probes.csv", index=False)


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
    p.add_argument("--indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--frozen")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    k, data = lock(a)
    if not a.frozen:
        if a.report or a.indices:
            p.error("supply the locked hash")
        print(k, flush=True)
    elif a.report:
        report(a, data)
    elif a.indices:
        run(a, data)
    else:
        p.error("indices required")
