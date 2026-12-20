"""Evaluate learned orientations on exactly matched synthetic observations.

The source controls here are frozen evaluations, used in scoring only.
"""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.estimator_lab import network
from oci.representation_lab import group_effect, level_axes, tensor_arms, trial_products

from . import (
    blind_axes,
    device_subgroups,
    extra_panel,
    group_design,
    group_studies,
    metrics,
    product_population,
    product_records,
    product_trials,
    reader_eval,
)
from .confirm_models import digest
from .development import Example
from .transport_eval import PROJECTION

SUBSET = ("zero", "one", "two", "three", "parity", "smooth")
NEW = ("start", "rotate", "check")
SIZE = group_design.SIZES[-1]


def key(file):
    return extra_panel.checksum(json.loads(file.read_text()))


def protocol(a):
    before = json.loads((a.out / "axes.json").read_text())
    axes = blind_axes.protocol(
        argparse.Namespace(out=a.out, root=a.root, frozen=extra_panel.checksum(before))
    )
    if (
        digest(a.model) != PROJECTION
        or key(a.root / "product_trials/protocol.json") != before["trials"]
    ):
        raise ValueError("different reference")
    group = a.root / "group_vectors"
    group_ref = json.loads((group / "device/protocol.json").read_text())
    if (
        key(group / "protocol.json") != group_ref["reference"]
        or group_ref["device"] != "cuda"
        or group_ref["torch"] != str(torch.__version__)
    ):
        raise ValueError("different group comparator")
    paths = [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                blind_axes,
                level_axes,
                group_effect,
                tensor_arms,
                trial_products,
                group_studies,
                group_design,
                device_subgroups,
                product_population,
                product_records,
                product_trials,
                metrics,
                extra_panel,
                reader_eval,
            )
        ),
        *sorted(Path(network.__file__).parent.glob("*.py")),
    ]
    code = reader_eval.file_sha(paths)
    for source in (
        group_ref["code"],
        json.loads((group / "protocol.json").read_text())["implementation"],
        json.loads((a.root / "product_trials/protocol.json").read_text())["code"],
    ):
        if any(code[k] != v for k, v in source.items() if k in code):
            raise ValueError("different comparison code")
    plan = {
        "axes": axes,
        "trials": before["trials"],
        "groups": extra_panel.checksum(group_ref),
        "subset": list(SUBSET),
        "n": SIZE,
        "methods": list(NEW),
        "model": PROJECTION,
        "code": code,
    }
    file = a.out / "predictions.json"
    stamp = extra_panel.checksum(plan)
    if not a.frozen and not file.exists():
        reader_eval.write(file, plan)
    if (a.frozen and a.frozen != stamp) or json.loads(file.read_text()) != plan:
        raise ValueError("outcome protocol changed")
    return stamp, plan


def trials(a, plan):
    clock = monotonic()
    prior = a.root / "product_trials"
    world = product_population.load(prior / "inputs/generation.npz")
    for n in product_records.CONTEXT:
        x, q = product_trials.load(prior, "rotate", n)
        mx, mq = product_trials.load(prior, "rank", n)
        pool = trial_products.Pool(mx)
        fit, _ = blind_axes.restore(a.out, ("soft", 0, n), plan["axes"])
        for name in a.trials:
            z = blind_axes.apply(x, fit, name)
            query = blind_axes.apply(q, fit, name)
            bank = trial_products.Dictionary(
                z, device="cuda", dtype=torch.float32, chunk=512
            )
            estimate = partial(product_trials.evaluate, bank, pool, mq)
            for i in range(product_population.NUM):
                path = product_trials.path(a.out / "search", name, n, i, False)
                tag = product_trials.header(a.frozen, name, n, i, False)
                if path.exists():
                    product_trials.validate(json.loads(path.read_text()), tag)
                    continue
                data = {"design": tag, "items": {}}
                for law in product_population.LAWS:
                    # Skip scorer's named-coordinate diagnostic on all mixed inputs.
                    data["items"][law] = product_trials.fit(
                        world.draw(i, law), z, query, "rotate", estimate
                    )
                product_trials.validate(data, tag)
                reader_eval.write(path, data)
                print(n, name, i, round(monotonic() - clock, 1), flush=True)
            del bank, estimate


def labels(i):
    for source in group_studies.sources("vectors", i):
        for ot in group_studies.TARGETS:
            for entry in group_studies.labels("vectors", i, source, ot):
                if entry["law"] in SUBSET and entry["step"] in ("large", "zero"):
                    yield entry


def group_file(base, info):
    return group_studies.location(argparse.Namespace(out=base), info)


def paired(original, conditions, keys):
    fields = np.array([[values[k] for k in keys] for values in [original, *conditions]])
    if not np.isfinite(fields).all() or not np.allclose(
        fields, fields[:1], atol=1.0e-10, rtol=1.0e-10
    ):
        raise ValueError("mismatched study targets")


def group_check(reference, data, info, stamp):
    if (
        reference["header"]["labels"] != info
        or data["labels"] != info
        or reference["header"]["case"] != data["draw"]
        or data["protocol"] != stamp
        or reference["fits"][-1]["meta"]["n"] != SIZE
        or not reference["fits"][-1]["meta"]["supported"]
    ):
        raise ValueError("mismatched subgroup study")
    estimates = data["stats"]
    if set(estimates) != {"dense", "check", "guarded"}:
        raise ValueError("incomplete estimates")
    control = reference["fits"][-1]["reports"][-1]
    wanted = control["scores"]["reference"]
    fields = ["dvar", "cvar", "tvar"]
    rare = info["law"] in group_design.CELLS
    if rare:
        fields += ["proportion", "gap"]
    paired(wanted, list(estimates.values()), fields)
    for values in estimates.values():
        if set(values) != set(wanted) or not np.isfinite(list(values.values())).all():
            raise ValueError("unmatched group scores")
        if rare:
            p = values["proportion"]
            if not np.isclose(
                values["dmse"], p * values["inside"] + (1 - p) * values["outside"]
            ):
                raise ValueError("incompatible group size")


def predict(raw, checked, model):
    dense = extra_panel.predict(replace(raw, embedded=raw.x.shape[1]), model)
    outputs, _ = group_effect.predict(checked, model, device="cuda")
    return {
        "dense": dense,
        "check": outputs["reference"],
        "guarded": outputs["guarded"],
    }


def groups(a, plan):
    clock = monotonic()
    model = network.load(a.model)
    for i in a.groups:
        x, rot = group_design.synthetic(i)
        fit, _ = blind_axes.restore(a.out, ("artificial", i, SIZE), plan["axes"])
        oriented = blind_axes.apply(rot, fit, "check", merge=True)
        for info in labels(i):
            ot, law = info["ot"], info["law"]
            setting = group_design.design(x, SIZE, i, info["source"], False)
            case, _ = group_design.observe(
                setting, law, info["step"], ot, info["policy"]
            )
            draw = group_studies.case_hash(case)
            if not reader_eval.supported(case):
                raise ValueError("unsupported study")
            path = group_file(a.out / "studies", info)
            if path.exists():
                row = json.loads(path.read_text())
            else:
                raw = group_studies.fit_inputs(rot, SIZE, case, ot)
                new = group_studies.fit_inputs(oriented, SIZE, case, ot)
                predictions = predict(raw, new, model)
                members = (
                    setting.levels[law][SIZE:] if law in group_design.CELLS else None
                )
                ex = Example(new, case.target, case.unit, {})
                row = {
                    "labels": info,
                    "draw": draw,
                    "protocol": a.frozen,
                    "stats": {
                        k: group_studies.score(v, ex, members)
                        for k, v in predictions.items()
                    },
                }
            original = json.loads(
                group_file(a.root / "group_vectors/device", info).read_text()
            )
            if row["draw"] != draw or original["header"]["protocol"] != plan["groups"]:
                raise ValueError("different treatment draw")
            group_check(original, row, info, a.frozen)
            if not path.exists():
                reader_eval.write(path, row)
                print(
                    i,
                    info["source"],
                    ot,
                    law,
                    info["policy"],
                    round(monotonic() - clock, 1),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/reader_work"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--frozen")
    p.add_argument("--groups", type=int, nargs="+", choices=range(group_design.SITES))
    p.add_argument("--trials", choices=NEW, nargs="+")
    a = p.parse_args()
    stamp, plan = protocol(a)
    if not a.frozen:
        if a.groups or a.trials:
            p.error("freeze first")
        print(stamp)
    elif bool(a.groups) == bool(a.trials):
        p.error("supply exactly one family")
    else:
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(0.12)
        if a.trials:
            trials(a, plan)
        else:
            with device_subgroups.isolated_solver("cuda"):
                groups(a, plan)
