"""Run the frozen threshold comparison on randomized synthetic development studies."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.estimator_lab.study import Study
from oci.representation_lab import threshold_products as crossed
from oci.representation_lab import trial_products as scores

from . import conditional_thresholds as inputs
from . import extra_panel, metrics, reader_eval
from . import product_population as sim
from . import product_records as base
from . import product_trials as parent
from .development import Example

REFERENCE = "cf84348aa5698d449a627f2d4d606bcc176c52104c9f45abb4c513a7882aa22b"
METHODS = ("median", "cut", "second")
CUTS = (0.25, 0.50, 0.25)


def protocol(a):
    source = inputs.verify(a.out)
    ref = json.loads((a.product / "protocol.json").read_text())
    if (
        source["source"] != extra_panel.checksum(base.verify(a.product / "inputs"))
        or source["source"] != ref["reader"]
        or extra_panel.checksum(ref) != REFERENCE
    ):
        raise ValueError("different reference studies")
    files = [scores, crossed, reader_eval, metrics, sim, parent, base, inputs]
    design = {
        "input": extra_panel.checksum(source),
        "studies": sim.NUM,
        "laws": list(sim.LAWS),
        "reference": REFERENCE,
        "methods": list(METHODS),
        "priors": list(CUTS),
        "counts": list(base.CONTEXT),
        "code": reader_eval.file_sha(
            [Path(__file__), *[Path(file.__file__) for file in files]]
        ),
        "dtype": "float32",
        "device": "cuda",
    }
    key = extra_panel.checksum(design)
    doc = a.out / "protocol.json"
    if not doc.exists() and not a.frozen:
        extra_panel.put(doc, design)
    if (a.frozen and a.frozen != key) or json.loads(doc.read_text()) != design:
        raise ValueError("different design")
    return key


def reference(a, i, n):
    file = parent.path(a.product, "soft", n, i, False)
    ref = json.loads(file.read_text())
    parent.validate(ref, parent.header(REFERENCE, "soft", n, i, False))
    return ref["items"]


def fit(bank, observed, model, new, context, q):
    """No target simulation data are used to search terms or choose widths."""
    held, level = model.predict(observed.y, new)
    _, y = scores.scores(observed.a, observed.y, held)
    one = bank.posterior(y)
    forecast = bank.predict(one, q)
    used = bank.predict(one, context)
    # Fixed one-step residual fit. Any empirical gain needs to be assessed
    # on patients outside the study used for both fits.
    more = bank.posterior(y - used)
    second = forecast + bank.predict(more, q)
    predictions = {
        "cut": scores.arms(level, forecast),
        "second": scores.arms(level, second),
    }
    info = {
        "first": one.probabilities.cpu().tolist(),
        "second": more.probabilities.cpu().tolist(),
    }
    return predictions, info


def name(folder, n, i):
    return folder / "trials" / str(n) / f"{i:03d}.json"


def validate(data, stamp, old):
    if data["design"] != stamp or set(data["cases"]) != set(sim.LAWS):
        raise ValueError("unknown experiment")
    for law, row in data["cases"].items():
        if (
            row["identity"] != old[law]["feature"]
            or row["values"]["median"] != old[law]["stats"]["adjusted"]
            or row["tag"] != old[law]["labels"]
            or set(row["values"]) != set(METHODS)
        ):
            raise ValueError("different patients or simulation")
        for values in row["values"].values():
            if (
                len(values) != 24
                or not np.all(np.isfinite(list(values.values())))
                or any(
                    old[law]["stats"]["adjusted"][k] != values[k]
                    for k in ("dvar", "cvar", "tvar")
                )
            ):
                raise ValueError("different targets")
        if set(row["mass"]) != {"first", "second"} or any(
            len(p) != 4 or min(p) < 0 or not np.isclose(sum(p), 1, atol=1.0e-5)
            for p in row["mass"].values()
        ):
            raise ValueError("invalid posterior probabilities")


def header(key, n, i):
    return {"protocol": key, "n": n, "index": i}


def run(a):
    then = monotonic()
    world = sim.load(a.product / "inputs/generation.npz")
    x = np.load(a.out / "values.npy", allow_pickle=False)
    for n in a.sizes:
        context = x[:n]
        query = x[base.CONTEXT[-1] :]
        bank = crossed.Terms(context, prior=CUTS, device="cuda", dtype=torch.float32)
        rank, new = parent.load(a.product, "rank", n)
        pool = scores.Pool(rank)
        for i in a.indices:
            old = reference(a, i, n)
            stamp = header(a.frozen, n, i)
            dest = name(a.out, n, i)
            if dest.exists():
                validate(json.loads(dest.read_text()), stamp, old)
                continue
            cases = {}
            for law in sim.LAWS:
                trial = world.draw(i, law)
                study = Study(
                    context[:, :, 1],
                    trial.treatment[:n],
                    trial.observed[:n],
                    query[:, :, 1],
                    "binary",
                )
                estimates, aux = fit(bank, study, pool, new, context, query)
                ex = Example(study, trial.target, 1.0, {})
                values = {k: metrics.score(v, ex) for k, v in estimates.items()}
                values["median"] = old[law]["stats"]["adjusted"]
                cases[law] = {
                    "values": values,
                    "mass": aux,
                    "tag": trial.tag,
                    "identity": metrics.fingerprint(ex),
                }
            data = {"design": stamp, "cases": cases}
            validate(data, stamp, old)
            reader_eval.write(dest, data)
            print(n, i, round(monotonic() - then, 2), flush=True)
        del bank, pool


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--product", type=Path, default=Path("lab/reader_work/product_trials")
    )
    p.add_argument("--frozen")
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--indices", nargs="+", type=int)
    p.add_argument(
        "--sizes", nargs="+", type=int, choices=base.CONTEXT, default=base.CONTEXT
    )
    a = p.parse_args()
    if bool(a.frozen) != bool(a.indices):
        p.error("need indices and digest to run")
    key = protocol(a)
    if not a.indices:
        print(key)
    else:
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(0.085)
        run(a)
