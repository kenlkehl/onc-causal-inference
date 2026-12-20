"""Learn on disjoint groups and compare adjustments with repeated scores."""

import copy
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.estimator_lab import pseudo
from oci.representation_lab import repeated_directions as fit

from . import extra_panel, reader_eval
from . import interaction_moments as base

CONTROL = "8baafce41721cba81536af8e4fde9ee85e0e3de6cd4e499e0818455df269d3b7"


def primary(a):
    previous = copy.copy(a)
    previous.out = a.work / "moments"
    previous.device = "cuda"
    previous.frozen = CONTROL
    return previous


def protocol(a):
    source = base.protocol(primary(a))
    spec = {
        "parent": source,
        "device": a.device,
        "methods": list(fit.METHODS),
        "steps": fit.STEPS,
        "seed": fit.SEED,
        "leading": fit.HEAD,
        "files": reader_eval.file_sha(
            [Path(__file__), Path(fit.__file__), Path(base.__file__)]
        ),
    }
    key = extra_panel.checksum(spec)
    file = a.out / "protocol.json"
    if not a.frozen and not file.exists():
        reader_eval.write(file, spec)
    if (a.frozen and a.frozen != key) or json.loads(file.read_text()) != spec:
        raise ValueError("different comparison")
    return key


def fold_response(s):
    """Make sure no label from another scoring fold enters a pseudo-response."""
    if s.outcome != "rmst":
        return s.y
    vals = np.empty(s.n)
    for chunk in fit.split(s.n):
        for arm in (0, 1):
            ix = chunk[s.a[chunk] == arm]
            if not len(ix):
                return None
            vals[ix], ok = pseudo.km_influence(s.y[ix] / s.unit, s.event[ix])
            if not ok:
                return None
    return vals


def infer(studies, *, standardize, device):
    x = studies[0].x
    if any(not np.array_equal(s.x, x, equal_nan=True) for s in studies):
        raise ValueError("changed population")
    outcomes = [fold_response(s) for s in studies]
    ix = [i for i, v in enumerate(outcomes) if v is not None]
    result = [None] * len(studies)
    if not ix:
        return result
    scores = fit.fit(
        x,
        np.column_stack([studies[i].a for i in ix]),
        np.column_stack([outcomes[i] for i in ix]),
        standardize=standardize,
        device=device,
    )
    for j, i in enumerate(ix):
        s = studies[i]
        arm = {k: v[j].copy() for k, v in scores.arm.items()}
        if s.outcome != "continuous":
            arm = {k: v.clip(0.0, 1.0) * s.unit for k, v in arm.items()}
        result[i] = (arm, scores.correlation[:, j], scores.weight[:, j])
    return result


def study(cases, panel, device):
    pred = infer(
        [c.example.study for c in cases],
        standardize=panel == "histories",
        device=device,
    )
    rows = []
    for item, forecast in zip(cases, pred, strict=True):
        entry = {"key": list(item.key), "signature": item.signature, "error": {}}
        if forecast is not None:
            arm, agreement, weight = forecast
            target = item.example.target.mean(0)
            entry.update(
                agreement=agreement.tolist(),
                weight=weight.tolist(),
                error={
                    k: ((v - target) / item.example.unit).tolist()
                    for k, v in arm.items()
                },
            )
        rows.append(entry)
    return rows


def control(a, panel, i, view, n):
    prior = primary(a)
    file = base.path(prior, panel, i, view, n)
    return base.validate(
        json.loads(file.read_text()), base.header(prior, panel, i, view, n)
    )


def validate(blob, tag, previous):
    if blob["id"] != tag or len(blob["rows"]) != len(previous):
        raise ValueError("unmatched comparison")
    for now, old in zip(blob["rows"], previous, strict=True):
        if now["key"] != old["key"] or now["signature"] != old["signature"]:
            raise ValueError("different population or outcomes")
        if not now["error"]:
            if now["key"][-1] != "rmst":
                raise ValueError("missing outcomes")
            continue
        if (
            not old["errors"]
            or set(now["error"]) != set(fit.METHODS)
            or any(
                len(v) != 2 or not np.isfinite(v).all() for v in now["error"].values()
            )
        ):
            raise ValueError("missing or invalid forecast")
        for field in ("agreement", "weight"):
            if len(now[field]) != 2 or not all(0.0 <= x <= 1.0 for x in now[field]):
                raise ValueError("invalid stability statistic")
    return blob["rows"]


def run(a, panel):
    start = monotonic()
    for i in a.indices:
        if not 0 <= i < base.sites(panel):
            raise ValueError("invalid population")
        if panel == "histories":
            u, views = base.clinical.patients(a, i)
        else:
            data = base.vector.patients(i)
        for view, n in base.groups(panel):
            tag = base.header(a, panel, i, view, n)
            file = base.path(a, panel, i, view, n)
            previous = control(a, panel, i, view, n)
            if file.exists():
                validate(json.loads(file.read_text()), tag, previous)
                continue
            samples = (
                base.chart_cases(a, i, u, views[view])
                if panel == "histories"
                else base.simulated(i, data, n)
            )
            rows = study(samples, panel, a.device)
            out = {"id": tag, "rows": rows}
            validate(out, tag, previous)
            reader_eval.write(file, out)
            print(
                panel, i, view, n, len(rows), round(monotonic() - start, 2), flush=True
            )


if __name__ == "__main__":
    p = base.parser()
    p.add_argument("--panel", choices=base.PANELS)
    p.add_argument("--indices", type=int, nargs="+")
    args = p.parse_args()
    if bool(args.frozen) != bool(args.panel) or bool(args.panel) != bool(args.indices):
        p.error("fit a complete locked design by population")
    key = protocol(args)
    if not args.frozen:
        print(key)
    else:
        torch.set_num_threads(1)
        if args.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.10)
        run(args, args.panel)
