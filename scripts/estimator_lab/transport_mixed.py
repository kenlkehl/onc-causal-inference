"""One set of arm predictors across tables, time-dependent and mixed effects."""

import argparse
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from oci.estimator_lab import network
from oci.estimator_lab.pseudo import working_response
from oci.estimator_lab.study import Study
from oci.representation_lab import curve_mixer
from oci.trajectory_learning.observations import Records

from . import (
    crossover_summary,
    crossover_trial,
    metrics,
    path_study,
    reader_eval,
    reader_trials,
    transport_curves,
    transport_eval,
    transport_records,
    transport_replay,
)
from .confirm_models import digest
from .development import Example
from .extra_panel import checksum, means, predict, put


@dataclass(frozen=True)
class Design:
    base: np.ndarray
    paths: np.ndarray
    support: curve_mixer.Support

    @classmethod
    def prepare(cls, n, base, paths):
        if not 1 < n < len(base) or len(paths) != len(base):
            raise ValueError("invalid history counts")
        return cls(base, paths, curve_mixer.Support.fit(base[:n], paths[:n]))


def designs(n, raw, new):
    words = np.column_stack([raw["large"], new["pfn"]])
    return {
        "text": Design.prepare(n, words, new["text"]),
        "combined": Design.prepare(
            n, np.column_stack([words, raw["numeric"]]), new["recorded"]
        ),
    }


def infer(data, study, model, *, estimator=predict):
    """Return predictions from factual inputs only. No group label reaches a fit."""
    if (
        len(data.base) != study.n + len(study.query)
        or data.support.basis.shape[0] != study.n
    ):
        raise ValueError("misaligned trial")
    order = np.random.default_rng([201015, study.n, len(study.query)]).permutation(
        len(study.query)
    )
    original = replace(study, x=data.base[: study.n], query=data.base[study.n :][order])
    curves = replace(
        original,
        x=np.column_stack((original.x, data.paths[: study.n])),
        query=np.column_stack((original.query, data.paths[study.n :][order])),
    )
    w = data.support.weight(original)
    first = estimator(original, model)[np.argsort(order)]
    second = estimator(curves, model)[np.argsort(order)]
    return {
        "base": first,
        "curves": second,
        "half": curve_mixer.blend(first, second, 0.5),
        "adaptive": curve_mixer.blend(first, second, w),
    }, w


def evaluate(data, n, internal, obs, ot, model, *, estimator=predict, retain=None):
    """The scorer alone uses target means, units of evaluation and cohort labels."""
    x = data["text"].base
    base = Study(x[:n], obs.treatment, obs.response, x[n:], ot, obs.event, obs.horizon)
    supported = all(working_response(base)[1])
    out = {"supported": supported, "rows": [], "weights": {}}
    if not supported:
        return out
    values = {"means": means(base)}
    for label, views in data.items():
        predictions, weight = infer(views, base, model, estimator=estimator)
        out["weights"][label] = weight
        for method, v in predictions.items():
            values[label + "_" + method] = v
    if retain is not None:
        retain.update(values)
    if not 0 < internal < len(base.query) or len(obs.target) != len(base.query):
        raise ValueError("wrong number of patients")
    for origin, sl in (
        ("internal", slice(None, internal)),
        ("external", slice(internal, None)),
    ):
        ex = Example(replace(base, query=base.query[sl]), obs.target[sl], obs.unit, {})
        for method, p in values.items():
            out["rows"].append(
                {"origin": origin, "method": method, **metrics.score(p[sl], ex)}
            )
    return out


def protocol(a, groups):
    old = transport_eval.protocol(a, groups)
    if checksum(old) != transport_replay.HISTORICAL or old != json.loads(
        (a.home / "protocol.json").read_text()
    ):
        raise ValueError("unmatched original exercise")
    features = [
        transport_curves.checked(a.out / "features", i, s, a.home)[1]
        for i, s in enumerate(groups)
    ]
    if any(
        row["models"] != features[0]["models"] or row["code"] != features[0]["code"]
        for row in features
    ):
        raise ValueError("different models or feature generation")
    files = [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                curve_mixer,
                transport_curves,
                crossover_trial,
                crossover_summary,
                reader_trials,
                reader_eval,
                path_study,
            )
        ),
    ]
    return {
        "version": "crossover-1-save-forecasts",
        "baseline": checksum(old),
        "features": features,
        "panel": [list(z) for z in crossover_trial.design()],
        "methods": list(crossover_summary.METHODS),
        "analysis": {p.name: digest(p) for p in files},
    }, old


def destination(folder, i, design, ot, policy):
    name, r, k = design
    return folder / "studies" / str(i) / f"{name}_{r}_{k}_{ot}_{policy}.json"


def save_forecasts(file, values):
    if set(values) != set(crossover_summary.METHODS):
        raise ValueError("missing forecast")
    tmp = file.with_suffix(".hold")
    file.parent.mkdir(exist_ok=True, parents=True)
    with tmp.open("wb") as f:
        np.savez(f, **values)
    path = file.with_suffix(".npz")
    tmp.replace(path)
    return digest(path)


def simulate(a, s, i, old, table, weights):
    raw, meta = transport_eval.read(a, i, s, old["representation"])
    if checksum(meta) != old["features"][i]:
        raise ValueError("different readers")
    new, _ = transport_curves.checked(a.out / "features", i, s, a.home)
    data = designs(s.n, raw, new)
    exact = Records.load(a.home / "data" / str(i) / "numeric.npz", s.rows)
    paths = path_study.Paths.collect(exact, s.n)
    start = time.monotonic()
    print("population", i, s.family, s.n, paths.z.shape, flush=True)
    for j, design in enumerate(crossover_trial.design()):
        if j % a.parts != a.part:
            continue
        for ot, policy, obs in crossover_trial.generate(*design, i, table, paths):
            file = destination(a.out, i, design, ot, policy)
            info = {
                "lock": a.frozen,
                "index": i,
                "setting": design[0],
                "repeat": design[1],
                "law": design[2],
                "ot": ot,
                "policy": policy,
                "sample": reader_eval.study_id(obs),
            }
            if file.exists():
                crossover_summary.validate(
                    json.loads(file.read_text()), info, file=file
                )
                continue
            forecasts = {}
            values = evaluate(data, s.n, s.internal, obs, ot, weights, retain=forecasts)
            block = {"info": info, "details": obs.description, **values}
            if forecasts:
                block["forecasts"] = save_forecasts(file, forecasts)
            crossover_summary.validate(block, info, file=file)
            reader_eval.write(file, block)
            print(
                i, *design, ot, policy, round(time.monotonic() - start, 1), flush=True
            )


def rebuild(a, groups):
    """Reconstruct all trial hashes independently when producing the report."""
    matrix = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    samples = {}
    for i, s in enumerate(groups):
        table = matrix[s.rows, :70]
        exact = Records.load(a.home / "data" / str(i) / "numeric.npz", s.rows)
        paths = path_study.Paths.collect(exact, s.n)
        for design in crossover_trial.design():
            for ot, policy, obs in crossover_trial.generate(*design, i, table, paths):
                samples[i, design, ot, policy] = reader_eval.study_id(obs)
    return samples


def run(a):
    if not 0 <= a.part < a.parts:
        raise ValueError("invalid partition")
    groups = transport_records.populations(a.root)
    info, old = protocol(a, groups)
    lock = a.out / "forecast_protocol.json"
    if a.frozen is None:
        if a.report or a.indices:
            raise ValueError("lock the full design first")
        if lock.exists():
            if json.loads(lock.read_text()) != info:
                raise ValueError("different design already locked")
        else:
            put(lock, info)
        print(checksum(info), flush=True)
        return
    if checksum(info) != a.frozen or json.loads(lock.read_text()) != info:
        raise ValueError("modified design")
    if bool(a.report) == bool(a.indices):
        raise ValueError("specify either site indices or report")
    if a.report:
        return crossover_summary.report(
            a.out, a.frozen, groups, destination, rebuild(a, groups)
        )
    weights = network.load(transport_eval.projection(a.models))
    matrix = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    for i in a.indices:
        s = groups[i]
        simulate(a, s, i, old, matrix[s.rows, :70], weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--indices", type=int, choices=range(6), nargs="+")
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--frozen")
    p.add_argument("--report", action="store_true")
    run(p.parse_args())
