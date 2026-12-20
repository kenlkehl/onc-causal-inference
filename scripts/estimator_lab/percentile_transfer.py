"""Paired transfer tests for the representation using continuous visit percentiles."""

import argparse
import copy
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from oci.trajectory_learning.observations import Records

from . import (
    crossover_trial,
    device_subgroups,
    distribution_inputs,
    extra_panel,
    lagged_laws,
    lagged_transfer,
    path_study,
    percentile_inputs,
    reader_eval,
    transport_eval,
    transport_records,
)
from .confirm_models import digest

KINDS = ("text", "both")
FAMILIES = ("table", "series", "mixed", "windows")
CONTROL = ("text_curve", "both_curve")
NEW = ("text_rank", "both_rank")


def protocol(a, groups):
    previous = copy.copy(a)
    previous.out = a.previous
    spec, raw = lagged_transfer.protocol(previous, groups)
    if spec != json.loads((a.previous / "protocol.json").read_text()):
        raise ValueError("previous protocol has changed")
    previous.frozen = extra_panel.checksum(spec)
    current = {
        "parent": previous.frozen,
        "earlier": spec["parent"],
        "features": [
            percentile_inputs.checked(a, i, s)[1] for i, s in enumerate(groups)
        ],
        "forecast": digest(Path(__file__)),
        "families": list(FAMILIES),
        "controls": list(CONTROL),
        "methods": list(NEW),
        "device": a.device,
    }
    return current, previous, raw


def views(a, previous, source, site, i):
    original = lagged_transfer.features(previous, i, site, source)
    new, _ = percentile_inputs.checked(a, i, site)
    return {
        **{key: original[key] for key in CONTROL},
        **{
            key + "_rank": np.column_stack([original[key + "_base"], new[name]])
            for key, name in zip(KINDS, percentile_inputs.FEATURES, strict=True)
        },
    }


def cases(a, site, i):
    """Regenerate controls in their original order. Replay the first block per panel."""
    matrix = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    table = matrix[site.rows, :70]
    data = Records.load(a.home / "data" / str(i) / "numeric.npz", site.rows)
    paths = path_study.Paths.collect(data, site.n)
    for j, design in enumerate(crossover_trial.design()):
        for ot, policy, case in crossover_trial.generate(*design, i, table, paths):
            yield design, case, None, j == 0
    histories = lagged_laws.Histories.collect(data, site.n)
    for j, (shared, case) in enumerate(lagged_laws.generate(histories, i)):
        d = case.description
        yield ("windows", d["repeat"], d["law"]), case, shared, j < 6


def marker(a, i, design, case, control):
    group, repeat, law = design
    label = case.description
    if label["repeat"] != repeat or label["law"] != law or group not in FAMILIES:
        raise ValueError("inconsistent labeling")
    spec = {
        "lock": a.frozen,
        "index": i,
        "setting": group,
        "repeat": repeat,
        "law": law,
        "ot": label["ot"],
        "policy": label["policy"],
        "sample": reader_eval.study_id(case),
        "supported": reader_eval.supported(case),
        "control": control,
    }
    name = "_".join(str(spec[k]) for k in ("setting", "repeat", "law", "ot", "policy"))
    return a.out / "studies" / str(i) / (name + ".json"), spec


def observed(x, n, case):
    return Study(
        x[:n],
        case.treatment,
        case.response,
        x[n:],
        case.description["ot"],
        case.event,
        case.horizon,
    )


def forecast(study, matrices, order, model, *, estimator=extra_panel.predict):
    """Accept only normal study inputs. Apply the same patient permutation to each view."""
    n, q = study.n, len(study.query)
    if order.shape != (q,) or not np.array_equal(np.sort(order), np.arange(q)):
        raise ValueError("invalid query permutation")
    out = {}
    undo = np.argsort(order)
    for label, x in matrices.items():
        if x.ndim != 2 or len(x) != n + q or np.isinf(x).any():
            raise ValueError("misaligned records")
        blind = replace(study, x=x[:n], query=x[n:][order])
        out[label] = estimator(blind, model)[undo]
    return out


def validate(values, spec, q):
    expected = (
        {*NEW, *(CONTROL if spec["control"] else ())} if spec["supported"] else set()
    )
    if set(values) != expected or any(
        p.shape != (q, 2) or not np.isfinite(p).all() for p in values.values()
    ):
        raise ValueError("incomplete or invalid forecasts")


def read(file, spec, q):
    record = json.loads(file.read_text())
    if record["meta"] != spec or record["digest"] != digest(file.with_suffix(".npz")):
        raise ValueError("different patients, comparison or forecasts")
    with np.load(file.with_suffix(".npz"), allow_pickle=False) as f:
        values = dict(f)
    validate(values, spec, q)
    return values


def simulate(a, groups, previous, source):
    model = network.load(transport_eval.projection(a.models))
    start = time.monotonic()
    for i in a.indices:
        site = groups[i]
        all_views = views(a, previous, source, site, i)
        q = len(site.rows) - site.n
        for j, (design, case, _, check) in enumerate(cases(a, site, i)):
            if j % a.parts != a.part:
                continue
            file, spec = marker(a, i, design, case, check)
            if file.is_file():
                read(file, spec, q)
                continue
            values = {}
            if spec["supported"]:
                study = observed(all_views[NEW[0]], site.n, case)
                # Replay the specific order of each reference trial.
                seed = 9113625 if design[0] == "windows" else 201015
                order = np.random.default_rng([seed, study.n, q]).permutation(q)
                data = {k: x for k, x in all_views.items() if check or k in NEW}
                values = forecast(study, data, order, model)
            validate(values, spec, q)
            file.parent.mkdir(exist_ok=True, parents=True)
            temp = file.with_suffix(".hold")
            with temp.open("wb") as f:
                np.savez(f, **values)
            path = file.with_suffix(".npz")
            temp.replace(path)
            reader_eval.write(file, {"meta": spec, "digest": digest(path)})
            print(
                i,
                j,
                *design,
                spec["ot"],
                spec["policy"],
                round(time.monotonic() - start, 2),
                flush=True,
            )


def verified(a, groups):
    current, previous, raw = protocol(a, groups)
    path = a.out / "protocol.json"
    if (
        not path.exists()
        or extra_panel.checksum(current) != a.frozen
        or json.loads(path.read_text()) != current
    ):
        raise ValueError("changed comparison")
    return previous, raw, current


def main(a):
    if not 0 <= a.part < a.parts or bool(a.frozen) != bool(a.indices):
        raise ValueError("supply study indices with a locked design")
    groups = transport_records.populations(a.root)
    if not a.frozen:
        current, _, _ = protocol(a, groups)
        path = a.out / "protocol.json"
        if not path.exists():
            extra_panel.put(path, current)
        if json.loads(path.read_text()) != current:
            raise ValueError("different design on disk")
        print(extra_panel.checksum(current))
        return
    previous, raw, _ = verified(a, groups)
    torch.set_num_threads(1)
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.085)
    with device_subgroups.isolated_solver(a.device):
        simulate(a, groups, previous, raw)


def options(p):
    distribution_inputs.options(p)
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--frozen")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    main(p.parse_args())
