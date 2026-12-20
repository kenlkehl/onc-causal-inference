"""Test a full product search on observed measurements in new randomized trials.

No direct mapping from a simulated response surface to the estimator. A
separate diagnostic measures the alignment with the true product after
scoring. It supplies no fitted parameters or selected terms.
"""

import argparse
import json
from functools import partial
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from oci.representation_lab import tensor_arms
from oci.representation_lab import trial_products as learner

from . import (
    device_subgroups,
    extra_panel,
    metrics,
    reader_eval,
)
from . import (
    product_population as sim,
)
from . import (
    product_records as inputs,
)
from .confirm_models import digest
from .development import Example
from .transport_eval import PROJECTION

METHODS = ("same", "raw", "adjusted")
HYBRID = ("soft", "rank")
UNITS = 12


def protocol(a):
    meta = inputs.verify(a.out / "inputs")
    if digest(a.model) != PROJECTION:
        raise ValueError("different comparator")
    files = [
        sim,
        inputs,
        learner,
        metrics,
        reader_eval,
        extra_panel,
        device_subgroups,
        tensor_arms,
    ]
    paths = [
        Path(__file__),
        *[Path(m.__file__) for m in files],
        *sorted(Path(network.__file__).parent.glob("*.py")),
    ]
    info = {
        "counts": list(inputs.CONTEXT),
        "views": list(inputs.VIEWS),
        "studies": sim.NUM,
        "laws": list(sim.LAWS),
        "strengths": list(sim.BANDS),
        "comparisons": list(METHODS),
        "hybrid": list(HYBRID),
        "hybrid_count": UNITS,
        "reader": extra_panel.checksum(meta),
        "backend": a.device,
        "code": reader_eval.file_sha(paths),
        "model": PROJECTION,
    }
    f = a.out / "protocol.json"
    key = extra_panel.checksum(info)
    if not f.exists() and not a.frozen:
        extra_panel.put(f, info)
    if (a.frozen and a.frozen != key) or json.loads(f.read_text()) != info:
        raise ValueError("unexpected protocol")
    return key


def load(folder, view, n):
    if view not in inputs.VIEWS or n not in inputs.CONTEXT:
        raise ValueError("unrecognized study")
    with np.load(folder / "inputs" / (view + ".npz"), allow_pickle=False) as data:
        x = data["values"]
    if (
        len(x) != inputs.CONTEXT[-1] + inputs.Q * len(inputs.DEVELOP)
        or not np.isfinite(x).all()
    ):
        raise ValueError("inconsistent study size")
    return x[:n], x[inputs.CONTEXT[-1] :]


def evaluate(dictionary, pool, level_query, study):
    """Predict risks using the assigned arm, factual response and measurements."""
    if (
        study.outcome != "binary"
        or study.n != dictionary.n
        or len(study.query) != len(level_query)
        or len(pool.x) != study.n
    ):
        raise ValueError("invalid randomized trial")
    held, new = pool.predict(study.y, level_query)
    first, second = learner.scores(study.a, study.y, held)
    results = {"same": learner.arms(new, np.full(len(new), second.mean()))}
    info = {}
    for name, signal in zip(("raw", "adjusted"), (first, second), strict=True):
        item = dictionary.regress(signal)
        contrast = dictionary.predict(item, study.query)
        results[name] = learner.arms(new, contrast)
        info[name] = {
            "scale": float(np.std(signal)),
            "clipped": float((abs(contrast) > 1.0).mean()),
            **{
                f"prob{k}": float(v)
                for k, v in enumerate(item.mass.detach().cpu().tolist())
            },
        }
    return results, info


def hybrid(model, study):
    ans = network.predict(study, model)
    return {"hybrid": np.column_stack((ans["mu0"], ans["mu1"]))}, {}


def alignment(x, trial):
    """Scoring only. Use identities of the true factors to measure fidelity."""
    if not trial.indices:
        return {}
    measured = x[:, trial.indices].astype(float).prod(1)
    effect = np.diff(trial.target, axis=1).ravel()
    y = effect - effect.mean()
    z = measured - measured.mean()
    den = np.linalg.norm(y) * np.linalg.norm(z)
    return {"rho2": float(((y @ z) / den) ** 2) if den > 1.0e-12 else 0.0}


def fit(trial, x, q, view, estimator):
    s = Study(x, trial.treatment[: len(x)], trial.observed[: len(x)], q, "binary")
    predictions, info = estimator(s)
    # No truth or identity of a measurement accessed until predictions exist.
    ex = Example(s, trial.target, 1.0, {})
    stats = {k: metrics.score(pred, ex) for k, pred in predictions.items()}
    diagnostics = alignment(q, trial) if view != "rotate" else {}
    return {
        "stats": stats,
        "details": info,
        "feature": metrics.fingerprint(ex),
        "alignment": diagnostics,
        "labels": trial.tag,
    }


def path(folder, view, n, i, comparator):
    name = "control" if comparator else "model"
    return folder / name / view / str(n) / f"{i:03d}.json"


def validate(data, header):
    if data["design"] != header or set(data["items"]) != set(sim.LAWS):
        raise ValueError("stale or incomplete comparison")
    ref = ("hybrid",) if header["control"] else METHODS
    for law, item in data["items"].items():
        if (
            item["labels"]["law"] != law
            or item["labels"]["seed"] != header["seed"]
            or not item["feature"]
            or set(item["stats"]) != set(ref)
        ):
            raise ValueError("wrong assignment or learner")
        for k in ref:
            if not np.isfinite(list(item["stats"][k].values())).all():
                raise ValueError("nonfinite prediction errors")
            if k in ("raw", "adjusted"):
                m = item["details"][k]
                if not np.isclose(
                    sum(m[f"prob{j}"] for j in range(4)), 1.0, atol=0.001
                ):
                    raise ValueError("inconsistent weights")


def header(frozen, view, n, i, control):
    return {"frozen": frozen, "view": view, "n": n, "seed": i, "control": control}


def run(a):
    base = monotonic()
    world = sim.load(a.out / "inputs/generation.npz")
    model = network.load(a.model) if a.hybrid else None
    for n in a.sizes:
        for name in a.views:
            if a.hybrid and name not in HYBRID:
                raise ValueError("unknown hybrid input")
            x, q = load(a.out, name, n)
            if not a.hybrid:
                baseline = "record" if name == "record" else "rank"
                mx, mq = load(a.out, baseline, n)
                pool = learner.Pool(mx)
                dtype = torch.float32 if a.device == "cuda" else torch.float64
                bank = learner.Dictionary(x, device=a.device, dtype=dtype, chunk=512)

                estimator = partial(evaluate, bank, pool, mq)
            else:
                estimator = partial(hybrid, model)

            for i in a.indices:
                if not 0 <= i < (UNITS if a.hybrid else sim.NUM):
                    raise ValueError("different planned trials")
                dest = path(a.out, name, n, i, a.hybrid)
                stamp = header(a.frozen, name, n, i, a.hybrid)
                if dest.exists():
                    validate(json.loads(dest.read_text()), stamp)
                    continue
                data = {"design": stamp, "items": {}}
                for law in sim.LAWS:
                    data["items"][law] = fit(world.draw(i, law), x, q, name, estimator)
                validate(data, stamp)
                reader_eval.write(dest, data)
                print(n, name, i, round(monotonic() - base, 2), flush=True)
            del estimator
            if not a.hybrid:
                del bank, pool


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--views", nargs="+", choices=inputs.VIEWS)
    p.add_argument(
        "--sizes", type=int, nargs="+", choices=inputs.CONTEXT, default=inputs.CONTEXT
    )
    p.add_argument("--indices", type=int, nargs="+")
    p.add_argument("--hybrid", action="store_true")
    p.add_argument("--frozen")
    a = p.parse_args()
    if bool(a.frozen) != bool(a.indices) or bool(a.frozen) != bool(a.views):
        p.error("need --frozen, --indices and --views together")
    stamp = protocol(a)
    if not a.frozen:
        print(stamp)
    else:
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        if a.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.075)
        if a.hybrid:
            with device_subgroups.isolated_solver(a.device):
                run(a)
        else:
            run(a)
