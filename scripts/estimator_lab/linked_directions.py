"""Vary historical cross-supervision while replaying randomized development trials."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.estimator_lab.study import Study
from oci.representation_lab import recover_readings as maps
from oci.representation_lab import trial_products as learner

from . import extra_panel, metrics, reader_eval
from . import product_population as sim
from . import product_records as source
from . import recovery_inputs as inputs
from .development import Example

N = source.CONTEXT[-1]
READERS = {
    "original": ("rotated", 0),
    "rotated": ("rotated", 0),
    "sham": ("rotated", -inputs.FULL),
    **{f"link{m}": ("rotated", m) for m in (128, 512, 2048, 4096)},
    "amount": ("amount", 0),
    "masked": ("masked", 0),
    "learn_amount": ("amount", inputs.FULL),
    "learn_masked": ("masked", inputs.FULL),
}
REF = "rotated"
SIDE = 478805


def protocol(a):
    labels = inputs.check(a.out / "inputs")
    if labels["upstream"] != extra_panel.checksum(source.verify(a.product / "inputs")):
        raise ValueError("different trials")
    files = [sim, source, learner, maps, inputs, metrics, reader_eval, extra_panel]
    data = {
        "inputs": extra_panel.checksum(labels),
        "code": reader_eval.file_sha(
            [Path(__file__), *[Path(f.__file__) for f in files]]
        ),
        "n": N,
        "device": a.device,
        "readers": {k: list(v) for k, v in READERS.items()},
        "laws": list(sim.LAWS),
        "studies": sim.NUM,
        "bands": list(sim.BANDS),
    }
    f = a.out / "protocol.json"
    key = extra_panel.checksum(data)
    if not f.exists() and not a.frozen:
        extra_panel.put(f, data)
    if (a.frozen and a.frozen != key) or json.loads(f.read_text()) != data:
        raise ValueError("unexpected experiment")
    return key


def matrix_signature(*arrays):
    s = hashlib.sha256()
    for x in arrays:
        s.update(str(x.shape).encode())
        s.update(np.asarray(x, dtype="<f8", order="C").tobytes())
    return s.hexdigest()


def prepare(folder, method):
    basis, count = READERS[method]
    with np.load(folder / (basis + ".npz"), allow_pickle=False) as f:
        hist, raw = f["historical"], f["trial"]
    if len(hist) != inputs.FULL or len(raw) != N + source.Q * len(source.DEVELOP):
        raise ValueError("different study sizes")
    info = {}
    if count:
        with np.load(folder / "pairs.npz", allow_pickle=False) as pair:
            labels = pair["target"]
            if count < 0:
                labels = maps.permute(labels, pair["site"], SIDE)
        k = abs(count)
        model = maps.estimate(hist[:k], labels[:k])
        info = {"df": model.df, "penalty": model.penalty}
        vals = model(raw).astype(np.float32)
    elif method == "original":
        with np.load(folder / "original.npz", allow_pickle=False) as f:
            vals = f["trial"]
    elif basis == "rotated":
        vals = raw
    else:
        # One scale for the entire representation. Both direct and mapped
        # variants use this same centered embedding for prognosis.
        vals = normalized(raw)
    level = raw if basis == "rotated" else normalized(raw)
    return level, vals, info


def normalized(x):
    train = x[:N].astype(float)
    scale = max(np.sqrt(np.var(train, axis=0).mean()), 1e-8)
    return ((x - train.mean(0)) / scale).astype(np.float32)


def predict(study, pool, level_query, bank):
    """Predict from the observed randomized study, with no simulation parameters."""
    held, new = pool.predict(study.y, level_query)
    _, score = learner.scores(study.a, study.y, held)
    fit = bank.regress(score)
    return learner.arms(new, bank.predict(fit, study.query))


def evaluate(study, target, arm):
    ex = Example(study, target, 1.0, {})
    stats = metrics.score(arm, ex)
    return {"sample": matrix_signature(study.a, study.y, target), "stats": stats}


def trial_path(out, method, seed):
    return out / "results" / method / f"{seed:03d}.json"


def validate(data, stamp):
    if data["meta"] != stamp or set(data["results"]) != set(sim.LAWS):
        raise ValueError("missing or stale replay")
    for detail in data["results"].values():
        if (
            len(detail["sample"]) != 64
            or len(detail["stats"]) != 24
            or not np.all(np.isfinite(list(detail["stats"].values())))
        ):
            raise ValueError("incomplete trial")


def run(a):
    start = monotonic()
    world = sim.load(a.product / "inputs/generation.npz")
    for method in a.methods:
        level, x, info = prepare(a.out / "inputs", method)
        sha = matrix_signature(level, x)
        pool = learner.Pool(level[:N])
        bank = learner.Dictionary(
            x[:N],
            device=a.device,
            dtype=torch.float32 if a.device == "cuda" else torch.float64,
            chunk=512,
        )
        for seed in a.indices:
            path = trial_path(a.out, method, seed)
            stamp = {
                "method": method,
                "key": a.frozen,
                "seed": seed,
                "representation": sha,
                **info,
            }
            if path.exists():
                validate(json.loads(path.read_text()), stamp)
                continue
            results = {}
            for law in sim.LAWS:
                trial = world.draw(seed, law)
                study = Study(x[:N], trial.treatment, trial.observed, x[N:], "binary")
                forecast = predict(study, pool, level[N:], bank)
                results[law] = evaluate(study, trial.target, forecast)
            data = {"meta": stamp, "results": results}
            validate(data, stamp)
            reader_eval.write(path, data)
            print(method, seed, round(monotonic() - start, 2), flush=True)
        del pool, bank


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--product", type=Path, default=Path("lab/reader_work/product_trials")
    )
    p.add_argument("--frozen")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--methods", nargs="+", choices=READERS)
    p.add_argument("--indices", nargs="+", type=int)
    a = p.parse_args()
    if bool(a.frozen) != bool(a.methods) or bool(a.frozen) != bool(a.indices):
        p.error("frozen key and both method and seed required to run")
    key = protocol(a)
    if not a.frozen:
        print(key)
    else:
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        if a.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.075)
        run(a)
